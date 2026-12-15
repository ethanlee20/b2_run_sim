# Restricted SSH AI Gate (`b2-run-sim gate`)

Run autonomous `b2_run_sim` Monte Carlo campaigns over a dedicated SSH key with **no shell**, **no AI-supplied code**, and **no filesystem access outside `work_dir`**.

* Only declarative `dec.dec` files and physics-only campaign YAMLs can be uploaded.
* Steering scripts (`steer_sim.py`, `steer_recon.py`) are human-registered and stored read-only under `gate_dir/profiles/` (never writable through the gate).
* Caps jobs, events, queues, and disk usage; `cancel` kills only that split's job IDs; every call is logged to `audit.log`.

## Setup

1. **Create a dedicated passphrase-protected SSH key locally** (keep your normal key separate):
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_b2_ai -C "b2-ai"
   ```

2. **Initialize the gate and register reviewed steering scripts on the compute server:**
   ```bash
   # Official CVMFS basf2 release (auto-detects /opt/lsf/conf/profile.lsf):
   b2-run-sim gate init --gate-dir ~/b2_ai_gate --work-dir ~/ai_work --b2-release release-11-00-01
   # Or use --setup-script ~/setup.bash for a custom local basf2 build.

   b2-run-sim gate add-profile my_profile \
     --sim ./steer_sim.py --recon ./steer_recon.py \
     --description "Reviewed MC steering scripts"

   b2-run-sim gate doctor --gate-dir ~/b2_ai_gate
   ```
   `gate init` prints the `authorized_keys_prefix` to prepend to your `.pub` key in `~/.ssh/authorized_keys` on the compute server:
   ```text
   command="/path/to/b2_ai_gate/dispatch.sh",no-port-forwarding,no-X11-forwarding,no-agent-forwarding,no-pty,no-user-rc ssh-ed25519 AAAA...
   ```
   If using a jump host, restrict the key there too:
   ```text
   restrict,port-forwarding,permitopen="<work-host>:22",command="/bin/false" ssh-ed25519 AAAA...
   ```

3. **Configure your local `~/.ssh/config`** (use `IdentitiesOnly yes`, `ControlMaster no`, `ControlPath none`), unlock the key for a bounded window, and test:
   ```bash
   ssh-add -t 8h ~/.ssh/id_b2_ai
   ssh b2-ai info
   ```

## Allowed Commands (`ssh b2-ai <verb> ...`)

| Command | Action |
|---|---|
| `info` | Show approved profiles (descriptions + SHA-256), limits, disk usage, campaigns, and exports |
| `show-profile <profile>` | Read-only view of an approved profile's `steer_sim.py` and `steer_recon.py` |
| `put-dec <camp>` | Upload `dec.dec` via `stdin` |
| `put-campaign <camp> <split> <profile>` | Upload physics-only YAML via `stdin` (server pins steer/paths) |
| `setup <camp> <split> [--exist-ok]` | Run `b2-run-sim setup` |
| `submit <camp> <split> [--dry-run] [--failed]` | Submit or retry jobs within gate limits |
| `status <camp> <split>` | Job counts, disk usage, and failed-job log tails |
| `cancel <camp> <split>` | Cancel only jobs recorded in this split |
| `export <camp> <split> [--merge] [--float32] [--allow-incomplete]` | Export ROOT trees to `exports/<split>/` (zstd, float64 by default) |
| `fetch <camp> <relpath>` | Stream an exported `.parquet`/`.json` file to `stdout` |
| `clean <camp> <split> [--exports]` | Delete split data/exports (blocked if jobs are active) |
