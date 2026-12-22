# b2_run_sim

Agent-first Belle II (`basf2`) Monte Carlo campaign executor for IBM Spectrum LSF (with local `bash` mode for smoke tests).

- **Primary operator (AI agent):** runs parameter-scan campaigns remotely over a restricted SSH gate via `GateClient` or `b2-run-sim remote`. Every command emits pure JSON on `stdout` (`{"ok": true|false, ...}`) and exits non-zero on error. The package itself never calls an LLM.
- **Admin (human physicist):** initializes the KEKCC guardhouse once, registers human-reviewed steering profiles (optionally parameterized with strict typed schemas), and unlocks a dedicated SSH key for bounded windows.

## Security Model: Guardhouse vs. Sandbox

```text
~/b2_ai_gate/  (Guardhouse — human-only, chmod 700; AI can never write here)
├── dispatch.sh       # SSH forced-command bouncer (3-tier env loading)
├── gate.yaml         # Guardrails (work_dir, job/event/disk caps, queues, basf2/LSF)
├── profiles/<name>/  # Read-only (0444) steer_sim.py, steer_recon.py, optional params_schema.yaml
└── audit.log         # Append-only JSON log of every allowed & blocked command

~/ai_work/     (Sandbox — the ONLY directory the AI key may read or write)
└── <campaign>/
    ├── dec.dec
    ├── campaign_<split>.yaml
    ├── data/<split>/...      # frozen campaign.yaml, steer_params.json, trials, logs, ROOT
    └── exports/<split>/*.parquet
```

1. **No shell:** `SSH_ORIGINAL_COMMAND` is split with `shlex` and matched against a fixed 11-verb allowlist in `src/b2_run_sim/gate.py`.
2. **No AI-supplied code:** steering scripts live read-only (`0444`, SHA-256 pinned) under `gate_dir/profiles/`. Agents inspect approved scripts/schemas via `show-profile` and pass only schema-validated data (`sim_params`/`recon_params`), never Python code.
3. **Confinement:** every AI path is validated with a strict identifier regex, `is_relative_to`, and symlink rejection; `gate init` refuses overlapping `gate_dir` and `work_dir`.
4. **Guardrails & audit:** enforces job, active-job, event, retry, queue, campaign/split, and disk caps; `cancel` kills only job IDs recorded in that split; every call is logged to `audit.log`.

---

## For Agents: Operating Campaigns

### Local Client (`GateClient` & `b2-run-sim remote`)

`GateClient` automatically retries transient SSH exit-255 drops (never gate errors) and writes fetched Parquet/JSON files atomically:

```python
from b2_run_sim import GateClient

client = GateClient("kekcc-ai", transport="wsl")  # or transport="ssh"
info = client.info()  # profiles, param schemas, guardrails, disk %, campaigns
client.put_dec("demo", dec_text)
client.put_campaign("demo", "train", "btokstll", campaign_dict)
client.setup("demo", "train", exist_ok=True)
client.submit("demo", "train")  # compact counts by default (verbose=True for per-job list)
client.wait("demo", "train", poll_sec=30)
client.export("demo", "train", merge=True)
client.fetch("demo", "train/gen.parquet", "local/gen.parquet")
```

Shell pass-through (supports all 11 verbs): `b2-run-sim remote --host kekcc-ai --wsl -- info` (add `--stdin FILE` for uploads or `--out FILE` for `fetch`).

### Allowed Gate Verbs (`ssh <alias> <verb> ...`)

| Verb | Env tier | Action |
|---|---|---|
| `info` | Fast | `b2_release`, profiles (descriptions, hashes, `params_schema`), limits, disk %, campaigns/exports |
| `show-profile <profile>` | Fast | Read-only view of approved `steer_sim.py`, `steer_recon.py`, and `params_schema` |
| `put-dec <camp>` | Fast | Upload `dec.dec` via `stdin` (forbids `Include` and path/shell syntax) |
| `put-campaign <camp> <split> <profile>` | Fast | Upload physics YAML via `stdin`; server pins steer paths, `keep_sim: false`, and validates `sim_params`/`recon_params` |
| `setup <camp> <split> [--exist-ok]` | Fast | Create trials, decays, metadata, and frozen `steer_params.json` |
| `submit <camp> <split> [--dry-run] [--failed] [--verbose]` | LSF (`--dry-run`) / `basf2` | Submit or retry jobs (compact counts unless `--verbose`) |
| `status <camp> <split> [--no-bjobs]` | LSF | Job counts, disk %, and failed-job log tails |
| `cancel <camp> <split>` | LSF | Cancel only jobs recorded in this split |
| `export <camp> <split> [--merge] [--float32] [--allow-incomplete] [--no-bjobs]` | LSF | Export ROOT trees to `exports/<split>/` (`zstd`, `float64` by default) |
| `fetch <camp> <relpath>` | Fast | Stream an exported `.parquet`/`.json` to `stdout` |
| `clean <camp> <split> [--exports]` | LSF | Delete split data/exports (blocked while jobs are active) |

### Campaign YAML & Parameterized Profiles

Uploaded via `put-campaign` (unknown keys rejected; server pins paths/profile):

```yaml
total_num_events: 1000       # divisible by num_trials * num_subtrials_per_trial
num_trials: 5
num_subtrials_per_trial: 1
sampling_type: grid          # "grid", "random", or "ccd" (weighted face-centered CCD)
seed: 42                     # required for "random" and weighted "ccd"
parameter_bounds:
  dC_7: [-0.12, 0.15]
  dC_9: [-2.0, 1.0]
parameter_grid_counts:       # required for "grid" only (product == num_trials)
  dC_7: 1
  dC_9: 5
# ccd: {corner_weight: 1, face_weight: 4, center_weight: 8, half_fraction: false}
# sim_params: {detector_sim: true, lepton: "e", q2_vetoes: [[7.3, 11.0]]}
# recon_params: {mode: "det", lepton: "e"}
queue: s                     # optional; must be in gate allowed_queues
```

- **Steering & seed contract:** decay `{name}` placeholders match `parameter_bounds` 1-to-1. Wrappers run `basf2 <sim_steer> <decay> <sim_out> <n_events>` then `basf2 <recon_steer> <sim_out> <recon_out>`. When `seed` is set, `B2_RUN_SIM_SEED` is a positive 31-bit integer in `[1, 2^31 - 1]` derived via SHA-256 of `(seed, split, trial, subtrial)` (parameter draws hash `(seed, split)`), so adjacent or shared seeds across splits never collide.
- **Typed parameters (`params_schema.yaml`):** profiles may declare strict zero-regex schemas (`bool`, `int`, `float`, `enum`, `intervals`, `str_list` with explicit `choices`). Validated values are frozen to `steer_params.json` and passed via `B2_RUN_SIM_PARAMS_JSON`. Profiles without a schema reject `sim_params`/`recon_params`.
- **Job states:** `ready` → `submitted` → `running` → `complete` (exit `0` + non-empty `recon_<i>.root`) | `failed`.

---

## For Human Admins: KEKCC Setup & Daily Ops

Run all setup steps yourself (never share your private key or passphrase). Requires Python ≥ 3.11; on KEKCC, build `.venv` from an official CVMFS `basf2` release (system Python is 3.9, while CVMFS Python 3.12 works standalone without sourcing `b2setup` later).

```bash
# 1. Local / WSL: create dedicated passphrase-protected AI key
chmod 700 ~/.ssh && ssh-keygen -t ed25519 -f ~/.ssh/id_kekcc_ai -C "kekcc-ai"

# 2. KEKCC: clone and install editable with Parquet export support
git clone https://github.com/ethanlee20/b2_run_sim.git ~/b2_run_sim
( source /cvmfs/belle.cern.ch/tools/b2setup release-11-00-01 </dev/null
  python3 -m venv ~/b2_run_sim/.venv
  ~/b2_run_sim/.venv/bin/pip install -e "$HOME/b2_run_sim[parquet]"
)

# 3. KEKCC: initialize gate (auto-detects profile.lsf + verifies) and add a profile
GATE_CLI=~/b2_run_sim/.venv/bin/b2-run-sim
"$GATE_CLI" gate init --gate-dir ~/b2_ai_gate --work-dir ~/ai_work --b2-release release-11-00-01
"$GATE_CLI" gate add-profile btokstll --gate-dir ~/b2_ai_gate \
  --sim ~/b2_steering/steer_sim_btokstll.py \
  --recon ~/b2_steering/steer_recon_btokstll.py \
  --params-schema ~/b2_steering/btokstll_params_schema.yaml \
  --description "Universal parameterized B0 -> K*0 l+ l-"

# 4. KEKCC: print ready-to-paste ~/.ssh/config and authorized_keys prefixes, then run doctor
"$GATE_CLI" gate ssh-config --user "$USER" --host login.cc.kek.jp \
  --jump-host sshcc1.kek.jp --alias kekcc-ai --gate-dir ~/b2_ai_gate --raw
"$GATE_CLI" gate doctor --gate-dir ~/b2_ai_gate

# 5. Local / WSL: unlock key in a fixed IdentityAgent socket for 8h and verify lockdown
chmod 700 ~/.ssh && rm -f ~/.ssh/b2_ai_agent.sock
ssh-agent -a ~/.ssh/b2_ai_agent.sock >/dev/null
SSH_AUTH_SOCK=~/.ssh/b2_ai_agent.sock ssh-add -t 8h ~/.ssh/id_kekcc_ai
ssh -o BatchMode=yes kekcc-ai info
ssh -o BatchMode=yes kekcc-ai "bash -c id" || true   # must return ok=false
```

### Daily Admin Operations

- **Revoke AI access immediately:** `SSH_AUTH_SOCK=~/.ssh/b2_ai_agent.sock ssh-add -D`
- **Inspect audit log (KEKCC):** `tail -n 30 ~/b2_ai_gate/audit.log`
- **Review & apply rare steering updates (KEKCC):** dry-run unified diff by default, `--apply` writes read-only (`0444`):
  ```bash
  "$GATE_CLI" gate update-profile btokstll --gate-dir ~/b2_ai_gate --sim new_sim.py --raw
  "$GATE_CLI" gate update-profile btokstll --gate-dir ~/b2_ai_gate --sim new_sim.py --apply --raw
  ```
- **Re-verify after updates (KEKCC):** `"$GATE_CLI" gate doctor --gate-dir ~/b2_ai_gate`

---

## Standalone Local Mode (Secondary)

For direct runs without the SSH gate, see [`examples/btokstll/`](examples/btokstll/) (run `b2-run-sim <cmd> --help` for full flags):

```bash
pip install -e ".[dev]"   # or "." / ".[parquet]"
cd examples/btokstll
b2-run-sim setup campaign_train.yaml
b2-run-sim submit campaign_train.yaml --no-dry-run --yes --limit 1  # add --backend local to skip LSF
b2-run-sim report --campaign campaign_train.yaml
b2-run-sim export --campaign campaign_train.yaml --merge
```

## Development & Module Map

```bash
pytest -v && flake8 src tests
```

- `model.py`: Pydantic `Campaign`/`Trial`/`RunStatus` schemas, atomic I/O, decay formatting
- `params.py`: Zero-regex Pydantic v2 `ProfileParamsSchema` validation & `steer_params.json`
- `runner.py`: Job wrappers, LSF/local submission, `bjobs` polling, `active_job_ids`
- `export.py`: Optional `uproot`/`pyarrow` ROOT → Parquet exporter (`--merge`, `--column`)
- `api.py`: Core campaign workflow (`validate`, `plan`, `setup`, `submit`, `poll`, `report`, `export`) & SHA-256 seeding
- `gate.py`: Restricted SSH forced-command dispatcher (`gate_init`, `gate_add_profile`, `gate_dispatch`)
- `gate_admin.py`: Human-only diagnostics & review tools (`gate_doctor`, `gate_ssh_config`, `gate_update_profile`)
- `client.py`: Retry-safe local `GateClient` over `ssh` / `wsl ssh`
- `cli.py`: Typer JSON CLI (`b2-run-sim`, `b2-run-sim gate`, `b2-run-sim remote`)
