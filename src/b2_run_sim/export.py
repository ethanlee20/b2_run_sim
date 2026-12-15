from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from .model import (
    PARQUET_COMPRESSIONS,
    ParquetCompression,
    RunPaths,
    Trial,
    TrialPaths,
    atomic_target,
)
from .runner import refresh_run

SKIP_TREES = frozenset({"persistent"})


def _require_parquet_deps():
    try:
        import awkward as ak
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq
        import uproot
    except ImportError as exc:
        raise RuntimeError(
            "Parquet export requires optional dependencies:"
            " pip install 'b2_run_sim[parquet]'"
        ) from exc
    return ak, np, pa, pq, uproot


def _parse_columns(columns: list[str] | None) -> list[str] | None:
    if columns is None:
        return None
    parsed: list[str] = []
    seen: set[str] = set()
    for item in columns:
        for raw in item.split(","):
            tok = raw.strip()
            if tok and tok not in seen:
                seen.add(tok)
                parsed.append(tok)
    if not parsed:
        raise ValueError(
            "columns must contain at least one branch name or pattern"
        )
    return parsed


def _select_columns(tree, patterns: list[str] | None) -> list[str] | None:
    if patterns is None:
        return None
    available = list(tree.keys())
    selected: list[str] = []
    seen: set[str] = set()
    unmatched: list[str] = []
    for pattern in patterns:
        matches = [name for name in available if fnmatchcase(name, pattern)]
        if not matches:
            unmatched.append(pattern)
            continue
        for name in matches:
            if name not in seen:
                seen.add(name)
                selected.append(name)
    if unmatched:
        preview = available[:20]
        suffix = "..." if len(available) > 20 else ""
        raise ValueError(
            f"Column(s) not found in tree {tree.name!r} of"
            f" {tree.file.file_path}: {unmatched}"
            f" (available: {preview}{suffix})"
        )
    return selected


def _check_overwrite(path: Path, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Parquet file already exists: {path}."
            " Pass overwrite=True / --overwrite to replace."
        )


class _MergedParquetPool:
    """Manages atomic ParquetWriter instances for --merge exports."""

    def __init__(
        self,
        dest: Path,
        pq,
        *,
        compression: str | None,
        overwrite: bool,
    ) -> None:
        self._dest = dest
        self._pq = pq
        self._compression = compression
        self._overwrite = overwrite
        self._writers: dict[str, tuple[Any, Path, Path]] = {}

    def check_target(self, tree_name: str) -> None:
        if tree_name not in self._writers:
            _check_overwrite(
                self._dest / f"{tree_name}.parquet", overwrite=self._overwrite
            )

    def write(self, tree_name: str, table, *, trial_num: int, subtrial: int) -> None:
        if tree_name not in self._writers:
            out_file = self._dest / f"{tree_name}.parquet"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{out_file.name}.", suffix=".tmp", dir=out_file.parent
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                writer = self._pq.ParquetWriter(
                    tmp_path, table.schema, compression=self._compression
                )
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
            self._writers[tree_name] = (writer, tmp_path, out_file)
        else:
            writer, _, _ = self._writers[tree_name]
            if not table.schema.equals(writer.schema):
                raise ValueError(
                    f"Schema mismatch while merging tree {tree_name!r}"
                    f" at trial {trial_num} subtrial {subtrial}"
                )
        writer.write_table(table)

    def commit(self) -> list[str]:
        committed: list[str] = []
        for tree_name in sorted(self._writers):
            writer, tmp_path, out_file = self._writers[tree_name]
            writer.close()
            os.replace(tmp_path, out_file)
            committed.append(str(out_file))
        self._writers.clear()
        return committed

    def abort(self) -> None:
        for writer, tmp_path, _ in self._writers.values():
            try:
                writer.close()
            finally:
                tmp_path.unlink(missing_ok=True)
        self._writers.clear()


def _tree_to_table(
    tree,
    *,
    trial: Trial,
    subtrial: int,
    columns: list[str] | None,
    float32: bool,
    ak,
    np,
    pa,
):
    selected_cols = _select_columns(tree, columns)
    if selected_cols is None:
        arrays = tree.arrays(library="ak")
    else:
        selected_set = set(selected_cols)
        arrays = tree.arrays(
            filter_name=lambda name: name in selected_set,
            library="ak",
        )
    table = ak.to_arrow_table(
        arrays,
        extensionarray=False,
    )
    if selected_cols is not None:
        table = table.select(selected_cols)
    nested = [f.name for f in table.schema if pa.types.is_nested(f.type)]
    if nested:
        raise ValueError(
            f"Tree {tree.name!r} has nested/jagged branches: {nested}"
        )

    if float32:
        cols = [
            table.column(i).cast(pa.float32())
            if pa.types.is_float64(field.type)
            else table.column(i)
            for i, field in enumerate(table.schema)
        ]
        table = pa.table(cols, names=table.column_names)

    param_dtype = np.float32 if float32 else np.float64
    meta_cols: list[tuple[str, object, object]] = [
        ("trial_num", trial.trial_num, np.int32),
        ("subtrial", subtrial, np.int32),
        *(
            (name, val, param_dtype)
            for name, val in sorted(trial.parameter_values.items())
        ),
    ]
    existing = set(table.column_names)
    for col, val, dtype in meta_cols:
        if col in existing:
            raise ValueError(
                f"Tree {tree.name!r} already has column {col!r}"
            )
        arr = pa.array(np.full(table.num_rows, val, dtype=dtype))
        table = table.append_column(col, arr)
    return table


def _safe_tree_name(name: str) -> str:
    if (
        not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or Path(name).name != name
    ):
        raise ValueError(f"Unsafe TTree name: {name!r}")
    return name


def _select_trees(root_file, requested: list[str] | None) -> list[str]:
    available = {
        name: cls
        for name, cls in root_file.classnames(cycle=False).items()
        if cls in ("TTree", "ROOT::RNTuple")
    }
    if requested is not None:
        missing = [name for name in requested if name not in available]
        if missing:
            raise ValueError(
                f"TTree(s) not found in {root_file.file_path}: {missing}"
                f" (available: {sorted(available)})"
            )
        selected = list(dict.fromkeys(requested))
    else:
        selected = sorted(name for name in available if name not in SKIP_TREES)
    return [_safe_tree_name(name) for name in selected]


def export_run(
    run_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    trees: list[str] | None = None,
    columns: list[str] | None = None,
    float32: bool = True,
    compression: ParquetCompression = "snappy",
    merge: bool = False,
    allow_incomplete: bool = False,
    overwrite: bool = False,
    query_lsf: bool = True,
) -> dict:
    if compression not in PARQUET_COMPRESSIONS:
        raise ValueError(
            f"Unsupported compression {compression!r};"
            f" expected one of {list(PARQUET_COMPRESSIONS)}"
        )
    col_patterns = _parse_columns(columns)
    pq_compression = None if compression == "none" else compression

    ak, np, pa, pq, uproot = _require_parquet_deps()
    run_paths = RunPaths(Path(run_dir))
    status = refresh_run(run_paths.root, query_lsf_queue=query_lsf)
    if not allow_incomplete and status.state != "complete":
        return {
            "ok": False,
            "issues": [
                f"run is {status.state!r}, not 'complete'."
                " Pass allow_incomplete=True / --allow-incomplete to export."
            ],
            "status": status.model_dump(),
        }

    dest = Path(out_dir) if out_dir is not None else run_paths.root / "parquet"
    rows_by_tree: dict[str, int] = defaultdict(int)
    files: list[str] = []
    pool = _MergedParquetPool(
        dest, pq, compression=pq_compression, overwrite=overwrite
    )

    try:
        for trial_dir in run_paths.trial_dirs():
            trial = Trial.load(trial_dir)
            tpaths = TrialPaths(trial_dir)
            for job in trial.jobs:
                recon = tpaths.recon(job.subtrial)
                if allow_incomplete and (
                    job.state != "complete" or not recon.is_file()
                ):
                    continue
                if not recon.is_file():
                    raise FileNotFoundError(
                        f"Missing recon output for trial {trial.trial_num}"
                        f" subtrial {job.subtrial}: {recon}"
                    )
                with uproot.open(recon) as root_file:
                    selected = _select_trees(root_file, trees)
                    if not selected:
                        raise ValueError(f"No data TTrees found in {recon}")
                    for tree_name in selected:
                        if merge:
                            pool.check_target(tree_name)
                        else:
                            out_file = (
                                dest
                                / tree_name
                                / f"trial_{trial.trial_num}"
                                / f"subtrial_{job.subtrial}.parquet"
                            )
                            _check_overwrite(out_file, overwrite=overwrite)
                        table = _tree_to_table(
                            root_file[tree_name],
                            trial=trial,
                            subtrial=job.subtrial,
                            columns=col_patterns,
                            float32=float32,
                            ak=ak,
                            np=np,
                            pa=pa,
                        )
                        if merge:
                            pool.write(
                                tree_name,
                                table,
                                trial_num=trial.trial_num,
                                subtrial=job.subtrial,
                            )
                        else:
                            with atomic_target(out_file) as tmp:
                                pq.write_table(
                                    table, tmp, compression=pq_compression
                                )
                            files.append(str(out_file))
                        rows_by_tree[tree_name] += table.num_rows
        if merge:
            files.extend(pool.commit())
    except BaseException:
        pool.abort()
        raise

    if not files:
        raise ValueError(f"No completed recon ROOT files found in {run_dir}")

    return {
        "ok": True,
        "run_dir": str(run_paths.root),
        "out_dir": str(dest),
        "columns": col_patterns,
        "compression": compression,
        "float32": float32,
        "merge": merge,
        "trees": sorted(rows_by_tree),
        "files_written": len(files),
        "rows_written": dict(sorted(rows_by_tree.items())),
        "files": files,
    }
