from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

from .model import RunPaths, Trial, TrialPaths
from .runner import refresh_run

SKIP_TREES = frozenset({"persistent"})


def _require_parquet_deps():
    try:
        import numpy as np
        import pandas as pd
        import pyarrow  # noqa: F401
        import uproot
    except ImportError as exc:
        raise RuntimeError(
            "Parquet export requires optional dependencies:"
            " pip install 'b2_run_sim[parquet]'"
        ) from exc
    return np, pd, uproot


def _write_parquet_atomic(df, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        df.to_parquet(tmp, index=False, engine="pyarrow")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _tree_to_dataframe(
    tree,
    *,
    trial: Trial,
    subtrial: int,
    float32: bool,
    np,
    pd,
):
    df = tree.arrays(library="pd")
    if not isinstance(df, pd.DataFrame):
        raise ValueError(
            f"Tree {tree.name!r} produced {type(df).__name__};"
            " jagged branches are not supported"
        )
    df = df.copy()
    if float32:
        for col in df.columns:
            if df[col].dtype == np.float64:
                df[col] = df[col].astype(np.float32)

    param_dtype = np.float32 if float32 else np.float64
    meta_cols: list[tuple[str, object]] = [
        ("trial_num", np.int32(trial.trial_num)),
        ("subtrial", np.int32(subtrial)),
        *(
            (name, param_dtype(val))
            for name, val in sorted(trial.parameter_values.items())
        ),
    ]
    for col, val in meta_cols:
        if col in df.columns:
            raise ValueError(
                f"Tree {tree.name!r} already has column {col!r}"
            )
        df[col] = val
    return df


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
        return list(dict.fromkeys(requested))
    return sorted(name for name in available if name not in SKIP_TREES)


def export_run(
    run_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    trees: list[str] | None = None,
    float32: bool = True,
    allow_incomplete: bool = False,
    overwrite: bool = False,
    query_lsf: bool = True,
) -> dict:
    np, pd, uproot = _require_parquet_deps()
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
                    out_file = (
                        dest
                        / tree_name
                        / f"trial_{trial.trial_num}"
                        / f"subtrial_{job.subtrial}.parquet"
                    )
                    if out_file.exists() and not overwrite:
                        raise FileExistsError(
                            f"Parquet file already exists: {out_file}."
                            " Pass overwrite=True / --overwrite to replace."
                        )
                    df = _tree_to_dataframe(
                        root_file[tree_name],
                        trial=trial,
                        subtrial=job.subtrial,
                        float32=float32,
                        np=np,
                        pd=pd,
                    )
                    _write_parquet_atomic(df, out_file)
                    rows_by_tree[tree_name] += len(df)
                    files.append(str(out_file))

    if not files:
        raise ValueError(f"No completed recon ROOT files found in {run_dir}")

    return {
        "ok": True,
        "run_dir": str(run_paths.root),
        "out_dir": str(dest),
        "float32": float32,
        "trees": sorted(rows_by_tree),
        "files_written": len(files),
        "rows_written": dict(sorted(rows_by_tree.items())),
        "files": files,
    }
