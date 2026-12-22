# b2_run_sim

Agent-first Belle II (`basf2`) MC campaign executor for IBM Spectrum LSF (and local `bash`), built so AI agents can assist with running `basf2` jobs while constraining them to safe, bounded behavior.

- **AI agent (primary operator):** runs campaigns over a restricted SSH gate via `GateClient` or `b2-run-sim remote`. Commands emit pure JSON on `stdout` and exit non-zero on error; the package never calls an LLM.
- **Human admin:** initializes the guardhouse on the server once, registers reviewed steering profiles, and unlocks the dedicated SSH key for bounded windows.

## Security Model

```text
~/b2_ai_gate/  (Guardhouse — human-only, chmod 700; AI cannot write)
├── dispatch.sh       # SSH forced-command bouncer
├── gate.yaml         # Caps (work_dir, jobs, events, disk, queues, basf2/LSF)
├── profiles/<name>/  # Read-only (0444) steer_sim.py, steer_recon.py, optional params_schema.yaml
└── audit.log         # Append-only JSON log of allowed & blocked commands

~/ai_work/     (Sandbox — the ONLY directory the AI key may read or write)
└── <campaign>/
    ├── dec.dec
    ├── campaign_<split>.yaml
    ├── data/<split>/...      # frozen campaign.yaml, steer_params.json, trials, logs, ROOT
    └── exports/<split>/*.parquet
```

Enforced by `dispatch.sh` + `gate.py`: no shell (11-verb `shlex` allowlist), no AI-supplied Python (read-only `0444` profiles + typed params), strict sandbox confinement, and resource caps logged to `audit.log`.

---

## For Agents

### Client

`GateClient` retries transient SSH drops and writes fetched files atomically:

```python
from b2_run_sim import GateClient

client = GateClient("b2-ai", transport="wsl")  # or transport="ssh"
info = client.info()
client.put_dec("demo", dec_text)
client.put_campaign("demo", "train", "btokstll", campaign_dict)
client.setup("demo", "train", exist_ok=True)
client.submit("demo", "train")
client.wait("demo", "train", poll_sec=30)
client.export("demo", "train", merge=True)
client.fetch("demo", "train/gen.parquet", "local/gen.parquet")
```

Shell pass-through: `b2-run-sim remote --host b2-ai --wsl -- info` (add `--stdin FILE` or `--out FILE`).

### Allowed Gate Verbs (`ssh <alias> <verb> ...`)

| Verb | Action |
|---|---|
| `info` | Profiles, param schemas, limits, disk %, campaigns |
| `show-profile <profile>` | Read-only view of approved steering scripts & schema |
| `put-dec <camp>` | Upload `dec.dec` via `stdin` (no `Include`) |
| `put-campaign <camp> <split> <profile>` | Upload campaign YAML via `stdin` (pins profile & validates params) |
| `setup <camp> <split> [--exist-ok]` | Build trials, decays, and frozen `steer_params.json` |
| `submit <camp> <split> [--dry-run] [--failed] [--verbose]` | Submit or retry jobs |
| `status <camp> <split> [--no-bjobs]` | Job counts, disk %, and failed-job log tails |
| `cancel <camp> <split>` | Cancel jobs recorded in this split |
| `export <camp> <split> [--merge] [--float32] [--allow-incomplete] [--no-bjobs]` | Export ROOT → Parquet in `exports/<split>/` |
| `fetch <camp> <relpath>` | Stream an exported `.parquet`/`.json` to `stdout` |
| `clean <camp> <split> [--exports]` | Delete split data/exports (blocked while jobs are active) |

### Campaign YAML & Contracts

```yaml
total_num_events: 1000       # divisible by num_trials * num_subtrials_per_trial
num_trials: 5
num_subtrials_per_trial: 1
sampling_type: grid          # "grid", "random", or "ccd"
seed: 42                     # required for "random" and weighted "ccd"
parameter_bounds:
  dC_7: [-0.12, 0.15]
  dC_9: [-2.0, 1.0]
parameter_grid_counts:       # "grid" only (product == num_trials)
  dC_7: 1
  dC_9: 5
# ccd: {corner_weight: 1, face_weight: 4, center_weight: 8, half_fraction: false}
# sim_params: {detector_sim: true, lepton: "e", q2_vetoes: [[7.3, 11.0]]}
# recon_params: {mode: "det", lepton: "e"}
queue: s                     # optional; must be in allowed_queues
```

- Decay `{name}` placeholders must match `parameter_bounds` 1-to-1.
- Steering args: `basf2 <sim> <dec> <sim_out> <n_events>` and `basf2 <recon> <sim_out> <recon_out>`, receiving `B2_RUN_SIM_SEED` (deterministic per split/trial/subtrial) and `B2_RUN_SIM_PARAMS_JSON`.
- Profiles with `params_schema.yaml` accept validated `sim_params`/`recon_params`; profiles without one reject them.

---

## For Human Admins: Server Setup

Run setup yourself (never share your private key). Requires Python ≥ 3.11; if the server's system Python is older, create `.venv` using CVMFS `basf2` Python.

```bash
# 1. Clone and install on the server
git clone https://github.com/ethanlee20/b2_run_sim.git ~/b2_run_sim
( source /cvmfs/belle.cern.ch/tools/b2setup release-11-00-01 </dev/null
  python3 -m venv ~/b2_run_sim/.venv
  ~/b2_run_sim/.venv/bin/pip install -e "$HOME/b2_run_sim[parquet]"
)

# 2. Initialize gate and register a reviewed steering profile
GATE_CLI=~/b2_run_sim/.venv/bin/b2-run-sim
"$GATE_CLI" gate init --gate-dir ~/b2_ai_gate --work-dir ~/ai_work --b2-release release-11-00-01
"$GATE_CLI" gate add-profile btokstll --gate-dir ~/b2_ai_gate \
  --sim /path/to/steer_sim.py \
  --recon /path/to/steer_recon.py \
  --params-schema /path/to/params_schema.yaml \
  --description "Parameterized B0 -> K*0 l+ l-"

# 3. Print SSH keygen, ~/.ssh/config, authorized_keys, and agent-unlock commands
"$GATE_CLI" gate ssh-config --user "$USER" --host compute.example.edu \
  --jump-host jump.example.edu --alias b2-ai --gate-dir ~/b2_ai_gate --raw

# 4. After applying the printed SSH setup, verify end-to-end
"$GATE_CLI" gate doctor --gate-dir ~/b2_ai_gate
```

### Daily Ops

- **Revoke AI access:** `SSH_AUTH_SOCK=~/.ssh/b2_ai_agent.sock ssh-add -D`
- **Audit log (server):** `tail -n 30 ~/b2_ai_gate/audit.log`
- **Update steering (server, dry-run diff by default; add `--apply` to write):**
  `"$GATE_CLI" gate update-profile btokstll --gate-dir ~/b2_ai_gate --sim new_sim.py [--apply] --raw`

---

## Local Mode & Development

- **Standalone local mode (no SSH gate):** see [`examples/btokstll/`](examples/btokstll/) and `b2-run-sim --help`.
- **Test & lint:** `pip install -e ".[dev]"` then `pytest -v && flake8 src tests`.
