# Restricted SSH AI Gate (`b2-run-sim gate`)

Run autonomous `b2_run_sim` Monte Carlo campaigns over a dedicated SSH key with **no shell**, **no AI-supplied code**, and **no filesystem access outside `work_dir`**.

## Security Model: Guardhouse vs. Sandbox

```text
~/b2_ai_gate/  (Guardhouse — human-only, chmod 700; AI can never write here)
├── dispatch.sh       # SSH forced-command bouncer (3-tier env loading)
├── gate.yaml         # Guardrails (work_dir, job/event/disk caps, queues, basf2/LSF)
├── profiles/<name>/  # Human-reviewed steer_sim.py & steer_recon.py (read-only 0444)
└── audit.log         # Append-only JSON log of every allowed & blocked AI command

~/ai_work/     (Sandbox — the ONLY directory the AI key may read/write)
└── <campaign>/
    ├── dec.dec
    ├── campaign_<split>.yaml
    ├── data/<split>/...
    └── exports/<split>/*.parquet
```

* **No shell:** `SSH_ORIGINAL_COMMAND` is split with `shlex` and matched against a fixed `ALLOWED_VERBS` allowlist in `src/b2_run_sim/gate.py`.
* **No AI-supplied code:** steering scripts are human-registered into `gate_dir/profiles/` (read-only `0444`, SHA-256 pinned). The AI can inspect approved scripts via `show-profile`, never edit them.
* **Confinement:** every AI path is validated with a strict identifier regex, `is_relative_to`, and symlink rejection; `gate init` refuses overlapping `gate_dir` and `work_dir`.
* **Guardrails & audit:** caps jobs, events, retries, queues, and disk usage; `cancel` kills only job IDs recorded in that split; every call is logged to `audit.log`.

---

## KEKCC + Jump-Host Quickstart

> Run all setup steps below yourself (never share your private SSH key or passphrase).

### 1. Create a dedicated SSH key locally (or in WSL)
Keep this key separate from your personal login key and protect it with a passphrase:

```bash
chmod 700 ~/.ssh
ssh-keygen -t ed25519 -f ~/.ssh/id_kekcc_ai -C "kekcc-ai"
```

### 2. Install `b2_run_sim` on KEKCC (Python 3.12 via CVMFS)
KEKCC's system `python3` is 3.9, so build `.venv` from an official `basf2` CVMFS release (which ships Python 3.12 and works standalone without sourcing `b2setup` later):

```bash
git clone https://github.com/ethanlee20/b2_run_sim.git ~/b2_run_sim
( source /cvmfs/belle.cern.ch/tools/b2setup release-11-00-01 </dev/null
  python3 -m venv ~/b2_run_sim/.venv
  ~/b2_run_sim/.venv/bin/pip install --upgrade pip
  ~/b2_run_sim/.venv/bin/pip install -e "$HOME/b2_run_sim[parquet]"
)
```

### 3. Initialize the gate and register reviewed steering profiles on KEKCC
`gate init` automatically detects `/opt/lsf/conf/profile.lsf`, builds a 3-tier `dispatch.sh` (fast ~3s path for non-`submit` commands; full `b2setup` only on real `submit`), and runs fast self-checks (`--verify`):

```bash
GATE_CLI=~/b2_run_sim/.venv/bin/b2-run-sim

# Official CVMFS release (or pass --setup-script ~/setup.bash for a custom local build)
"$GATE_CLI" gate init \
  --gate-dir ~/b2_ai_gate \
  --work-dir ~/ai_work \
  --b2-release release-11-00-01

# Keep your editable master scripts in ~/b2_steering/ and register read-only snapshots:
"$GATE_CLI" gate add-profile det_mumu --gate-dir ~/b2_ai_gate \
  --sim ~/b2_steering/steer_sim_det.py \
  --recon ~/b2_steering/steer_recon_det_mumu.py \
  --description "Full-Geant4 detector sim + B->K*mumu recon"
```

### 4. Print SSH config & `authorized_keys` prefixes, paste them, and run `gate doctor`
`gate ssh-config` is strictly read-only (it prints ready-to-paste blocks and never edits `~/.ssh/`):

```bash
"$GATE_CLI" gate ssh-config \
  --user "$USER" \
  --host login.cc.kek.jp \
  --jump-host sshcc1.kek.jp \
  --alias kekcc-ai \
  --gate-dir ~/b2_ai_gate \
  --raw
```

1. Paste the printed `Host kekcc-ai-jump` + `Host kekcc-ai` blocks into your local/WSL `~/.ssh/config` (`chmod 600 ~/.ssh/config`). Using a dedicated jump alias ensures `ProxyJump` never touches your personal key, and `ConnectTimeout 10` avoids stalls on slow round-robin nodes.
2. On the **jump host** (`sshcc1.kek.jp`), prepend the printed jump prefix (`restrict,port-forwarding,permitopen="login.cc.kek.jp:22",command="/bin/false"`) to your `id_kekcc_ai.pub` line in `~/.ssh/authorized_keys`.
3. On **KEKCC**, prepend the printed target prefix (`command=".../dispatch.sh",no-port-forwarding,no-X11-forwarding,no-agent-forwarding,no-pty,no-user-rc`) to your `id_kekcc_ai.pub` line in `~/.ssh/authorized_keys`.
4. Verify the entire server stack in one command on KEKCC:

```bash
"$GATE_CLI" gate doctor --gate-dir ~/b2_ai_gate
```

### 5. Unlock for a bounded window and verify lockdown (local / WSL)
Using a fixed `IdentityAgent` socket (`~/.ssh/b2_ai_agent.sock`) lets fresh non-interactive `wsl ssh kekcc-ai ...` calls reuse your 8-hour unlocked key cleanly:

```bash
# Unlock for 8 hours
chmod 700 ~/.ssh && rm -f ~/.ssh/b2_ai_agent.sock
ssh-agent -a ~/.ssh/b2_ai_agent.sock >/dev/null
SSH_AUTH_SOCK=~/.ssh/b2_ai_agent.sock ssh-add -t 8h ~/.ssh/id_kekcc_ai

# Verify allowed verb succeeds and shell / jump access are blocked
ssh -o BatchMode=yes kekcc-ai info
ssh -o BatchMode=yes kekcc-ai "bash -c id" || true   # must return ok=false
ssh -o BatchMode=yes kekcc-ai-jump id || true       # must fail cleanly (/bin/false)
```

---

## Allowed Commands (`ssh kekcc-ai <verb> ...`)

| Command | Env tier | Action |
|---|---|---|
| `info` | Fast | Show `b2_release`, approved profiles (descriptions + SHA-256), limits, disk usage, campaigns, and exports |
| `show-profile <profile>` | Fast | Read-only view of an approved profile's `steer_sim.py` and `steer_recon.py` |
| `put-dec <camp>` | Fast | Upload `dec.dec` via `stdin` |
| `put-campaign <camp> <split> <profile>` | Fast | Upload physics-only YAML via `stdin` (server pins steer/paths and `keep_sim: false`) |
| `setup <camp> <split> [--exist-ok]` | Fast | Run `b2-run-sim setup` |
| `status <camp> <split> [--no-bjobs]` | LSF | Job counts, disk usage, and failed-job log tails |
| `cancel <camp> <split>` | LSF | Cancel only jobs recorded in this split |
| `export <camp> <split> [--merge] [--float32] [--allow-incomplete] [--no-bjobs]` | LSF | Export ROOT trees to `exports/<split>/` (zstd, float64 by default) |
| `fetch <camp> <relpath>` | Fast | Stream an exported `.parquet`/`.json` file to `stdout` |
| `clean <camp> <split> [--exports]` | LSF | Delete split data/exports (blocked if jobs are active) |
| `submit <camp> <split> [--dry-run] [--failed]` | LSF (`--dry-run`) / Full `basf2` | Submit or retry jobs within gate limits |

## Daily Operation

* **Revoke AI access immediately:** `SSH_AUTH_SOCK=~/.ssh/b2_ai_agent.sock ssh-add -D`
* **Inspect audit trail (on KEKCC):** `tail -n 30 ~/b2_ai_gate/audit.log`
* **Update a steering script (on KEKCC):** edit your master copy in `~/b2_steering/`, then promote it with `b2-run-sim gate add-profile <name> --gate-dir ~/b2_ai_gate --sim ... --recon ... --overwrite`
* **Re-verify after updates (on KEKCC):** `b2-run-sim gate doctor --gate-dir ~/b2_ai_gate`

## Parameterized Profiles (Zero AI Code Uploads)

Instead of reviewing a new steering script for every mode or cut tweak, attach an optional typed `params_schema.yaml` to a human-audited profile:

```bash
b2-run-sim gate add-profile btokstll \
  --gate-dir ~/b2_ai_gate \
  --sim ~/b2_steering/steer_sim_btokstll.py \
  --recon ~/b2_steering/steer_recon_btokstll.py \
  --params-schema ~/b2_steering/btokstll_params_schema.yaml \
  --description "Universal parameterized B0 -> K*0 l+ l- profile"
```

* Supported parameter types (zero free-form strings or regexes): `bool`, `int`, `float` (optional `min`/`max`, `nullable`), `enum` (`choices`), `intervals` (`[[lo, hi], ...]`), and `str_list` (explicit `choices` allowlist).
* `info` and `show-profile` expose each profile's `params_schema` and SHA-256 so agents can self-configure without guessing.
* Agents pass pure data under `sim_params` / `recon_params` in `campaign.yaml`. The gate validates every value strictly against the profile's schema (rejecting unknown keys or out-of-range values), freezes `steer_params.json` into the run directory, verifies it before submission, and exports `B2_RUN_SIM_PARAMS_JSON` to the steering scripts.
* `submit` returns compact counts by default (pass `--verbose` to include the full per-job list).

## Reviewing Rare Steering Updates (`update-profile`)

When a steering script or schema genuinely needs a code change, preview the unified diff (dry-run by default) before passing `--apply`:

```bash
# Preview unified diff + SHA-256 delta (dry-run, no files modified)
b2-run-sim gate update-profile btokstll --gate-dir ~/b2_ai_gate --sim new_sim.py --raw

# Apply only the reviewed file(s) atomically as read-only (0444)
b2-run-sim gate update-profile btokstll --gate-dir ~/b2_ai_gate --sim new_sim.py --apply --raw
```

## Local Retry-Safe Client (`GateClient` & `b2-run-sim remote`)

```python
from b2_run_sim import GateClient

client = GateClient("kekcc-ai", transport="wsl")  # or transport="ssh"
info = client.info()
client.put_dec("demo", dec_text)
client.put_campaign("demo", "train", "btokstll", campaign_dict)
client.setup("demo", "train", exist_ok=True)
client.submit("demo", "train")
client.wait("demo", "train", poll_sec=30)
client.export("demo", "train", merge=True)
client.fetch("demo", "train/gen.parquet", "local/gen.parquet")
```

Or from the shell (supports any gate verb): `b2-run-sim remote --host kekcc-ai --wsl -- info`.
