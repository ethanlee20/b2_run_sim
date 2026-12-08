# TODO(major): Keep this package a deterministic executor for humans and LLM
# agents—no model calls here. Agents plan parameters and invoke tools; this
# library validates, sets up, submits, polls, and reports.
# TODO(major): Expose a campaign-config + CLI (or thin tool/MCP API) with
# structured JSON status and clear exit codes. Prefer verbs that match an
# autonomous loop: validate → plan (dry-run) → setup → submit → poll → report
# / retry-failed. Optional submitter-only deps (e.g. PyYAML, click/typer) are
# fine; keep basf2 steering scripts free of extra pip requirements.

from .util import Interval
from .config import RunMetadata
from .setup import RandomSampler, GridSampler, setup_run_dir
from .submit import submit_jobs
