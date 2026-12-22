from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from .model import (
    PARQUET_COMPRESSIONS,
    ParquetCompression,
    RunPaths,
    Trial,
    atomic_target,
)
from .runner import refresh_run_status

SKIP_TREES = frozenset({"persistent"})


@dataclass(frozen=True)
class _ParquetDeps:
    ak: Any
    np: Any
    pa: Any
    pq: Any
    uproot: Any


def _require_parquet_deps() -> _ParquetDeps:
    """Import optional Parquet/ROOT export libraries or raise a clear error."""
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
    return _ParquetDeps(ak=ak, np=np, pa=pa, pq=pq, uproot=uproot)


def _parse_columns(columns: list[str] | None) -> list[str] | None:
    """Normalize repeatable/comma-separated column glob filters."""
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
    """Resolve branch name globs against ``tree``, failing on unmatched names."""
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
    """Raise FileExistsError if ``path`` exists and ``overwrite`` is False."""
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Parquet file already exists: {path}."
            " Pass overwrite=True / --overwrite to replace."
        )


class _ParquetSink:
    """Writes exported Arrow tables atomically (merged or per-subtrial)."""

    def __init__(
        self,
        dest: Path,
        pq,
        *,
        compression: str | None,
        merge: bool,
        overwrite: bool,
    ) -> None:
        self._dest = dest
        self._pq = pq
        self._compression = compression
        self._merge = merge
        self._overwrite = overwrite
        self._stack = ExitStack()
        self._writers: dict[str, tuple[Any, Path]] = {}
        self._files: list[str] = []

    def __enter__(self) -> _ParquetSink:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stack.__exit__(exc_type, exc, tb)

    def _target_path(
        self, tree_name: str, trial_num: int, subtrial: int
    ) -> Path:
        if self._merge:
            return self._dest / f"{tree_name}.parquet"
        return (
            self._dest
            / tree_name
            / f"trial_{trial_num}"
            / f"subtrial_{subtrial}.parquet"
        )

    def check_target(
        self, tree_name: str, trial_num: int, subtrial: int
    ) -> None:
        if self._merge and tree_name in self._writers:
            return
        _check_overwrite(
            self._target_path(tree_name, trial_num, subtrial),
            overwrite=self._overwrite,
        )

    def write(
        self, tree_name: str, table, *, trial_num: int, subtrial: int
    ) -> None:
        out_file = self._target_path(tree_name, trial_num, subtrial)
        if not self._merge:
            with atomic_target(out_file) as tmp:
                self._pq.write_table(
                    table, tmp, compression=self._compression
                )
            self._files.append(str(out_file))
            return

        if tree_name not in self._writers:
            tmp = self._stack.enter_context(atomic_target(out_file))
            writer = self._stack.enter_context(
                self._pq.ParquetWriter(
                    tmp, table.schema, compression=self._compression
                )
            )
            self._writers[tree_name] = (writer, out_file)
        else:
            writer, _ = self._writers[tree_name]
            if not table.schema.equals(writer.schema):
                raise ValueError(
                    f"Schema mismatch while merging tree {tree_name!r}"
                    f" at trial {trial_num} subtrial {subtrial}"
                )
        writer.write_table(table)

    @property
    def output_files(self) -> list[str]:
        if self._merge:
            return [
                str(self._writers[name][1]) for name in sorted(self._writers)
            ]
        return list(self._files)


def _tree_to_table(
    tree,
    *,
    trial: Trial,
    subtrial: int,
    columns: list[str] | None,
    float32: bool,
    deps: _ParquetDeps,
):
    """Convert one ROOT TTree into a flat Arrow table with trial metadata."""
    ak, np, pa = deps.ak, deps.np, deps.pa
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
    nested = [
        field.name for field in table.schema if pa.types.is_nested(field.type)
    ]
    if nested:
        raise ValueError(
            f"Tree {tree.name!r} has nested/jagged branches: {nested}"
        )

    if float32:
        cols = [
            table.column(idx).cast(pa.float32())
            if pa.types.is_float64(field.type)
            else table.column(idx)
            for idx, field in enumerate(table.schema)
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
    """Validate that a TTree name is a single safe path component."""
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
    """Return validated TTree/RNTuple names to export from ``root_file``."""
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


def _export_recon_file(
    recon: Path,
    *,
    trial: Trial,
    subtrial: int,
    trees: list[str] | None,
    col_patterns: list[str] | None,
    float32: bool,
    sink: _ParquetSink,
    rows_by_tree: dict[str, int],
    deps: _ParquetDeps,
) -> None:
    """Export all selected TTrees from one recon ROOT file into ``sink``."""
    with deps.uproot.open(recon) as root_file:
        selected = _select_trees(root_file, trees)
        if not selected:
            raise ValueError(f"No data TTrees found in {recon}")
        for tree_name in selected:
            sink.check_target(tree_name, trial.trial_num, subtrial)
            table = _tree_to_table(
                root_file[tree_name],
                trial=trial,
                subtrial=subtrial,
                columns=col_patterns,
                float32=float32,
                deps=deps,
            )
            sink.write(
                tree_name,
                table,
                trial_num=trial.trial_num,
                subtrial=subtrial,
            )
            rows_by_tree[tree_name] += table.num_rows


def export_run(
    run_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    trees: list[str] | None = None,
    columns: list[str] | None = None,
    float32: bool = False,
    compression: ParquetCompression = "zstd",
    merge: bool = False,
    allow_incomplete: bool = False,
    overwrite: bool = False,
    query_lsf: bool = True,
) -> dict:
    """Export recon ROOT trees from a run directory into Parquet files."""
    if compression not in PARQUET_COMPRESSIONS:
        raise ValueError(
            f"Unsupported compression {compression!r};"
            f" expected one of {list(PARQUET_COMPRESSIONS)}"
        )
    col_patterns = _parse_columns(columns)
    pq_compression = None if compression == "none" else compression

    deps = _require_parquet_deps()
    run_paths = RunPaths(Path(run_dir))
    status = refresh_run_status(run_paths.root, query_lsf_queue=query_lsf)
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
    with _ParquetSink(
        dest,
        deps.pq,
        compression=pq_compression,
        merge=merge,
        overwrite=overwrite,
    ) as sink:
        for trial_paths, trial, job in run_paths.iter_jobs():
            recon = trial_paths.recon(job.subtrial)
            if allow_incomplete and (
                job.state != "complete" or not recon.is_file()
            ):
                continue
            if not recon.is_file():
                raise FileNotFoundError(
                    f"Missing recon output for trial {trial.trial_num}"
                    f" subtrial {job.subtrial}: {recon}"
                )
            _export_recon_file(
                recon,
                trial=trial,
                subtrial=job.subtrial,
                trees=trees,
                col_patterns=col_patterns,
                float32=float32,
                sink=sink,
                rows_by_tree=rows_by_tree,
                deps=deps,
            )
        files = sink.output_files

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
