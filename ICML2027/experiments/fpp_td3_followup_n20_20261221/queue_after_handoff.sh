#!/bin/bash
# Queue for the FPP TD3 follow-up runs (PROTOCOL_ko.md section 7.2). Started once, detached, from the repository root:
#
#   setsid nohup bash ICML2027/experiments/fpp_td3_followup_n20_20261221/queue_after_handoff.sh \
#     > ICML2027/experiments/fpp_td3_followup_n20_20261221/outputs/queue.log 2>&1 < /dev/null &
#
# It waits for the collaborator's DrawerOpen SAC cohort (handoff package, launcher pid HPID) to finish, then
#   1. requires that the cohort left report.json;
#   2. checks the machine (no trainers, no handoff workers, no GPU compute process, no vLLM container, memory);
#   3. runs `launch.py verify` (five short runs);
#   4. runs `launch.py timing` (three short runs, one at a time; a failure here does not stop the queue);
#   5. starts `launch.py run --max-total 18` (80 runs).
#
# The queue only reads the handoff cohort's files. It never stops or changes anything that belongs to that cohort.
# It stops itself and writes outputs/QUEUE_STOPPED (nothing is started) when
#   - the handoff launcher is gone and report.json does not exist;
#   - the machine is not in the expected state;
#   - verify fails.
# To cancel the queue, stop this script's process (its id is the first line of outputs/queue.log).
set -u

REPO=/home/mimiclab-gigabyte-gen5/Hyunwoo/saber-rl
HERE=$REPO/ICML2027/experiments/fpp_td3_followup_n20_20261221
HAND=/home/mimiclab-gigabyte-gen5/Hyunwoo/saber-drawer-assignment/handoff/drawer_assignment/snapshot/outputs
HREPORT=$HAND/draweropen_sac/report.json
HPID=946789                       # the handoff launcher (launch.py run draweropen_sac), started 2026-12-21 04:30:20 UTC
HMARK=draweropen_sac
OUT=$HERE/outputs
PY=$REPO/.venv/bin/python
CAP=18                            # trainers on this machine, shared
MIN_GB_RUN=60
POLL=120

cd "$REPO" || exit 1
mkdir -p "$OUT"

now()      { date -u +%Y-%m-%dT%H:%M:%S; }
log()      { echo "$(now) $*"; }
state()    { echo "$(now) $*" > "$OUT/queue_state.txt"; log "$*"; }
stop()     { echo "$(now) $*" > "$OUT/QUEUE_STOPPED"; state "STOPPED: $*"; exit 1; }
trainers() { pgrep -fc 'train_.*_lite_v0[.]py'; }
workers()  { pgrep -fc 'worker[.]py (draweropen|drawerclose)_'; }
mem_gb()   { awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo; }
h_alive()  { [ -r "/proc/$HPID/cmdline" ] && tr '\0' ' ' < "/proc/$HPID/cmdline" | grep -q "launch.py run $HMARK"; }

log "queue pid $$"
[ -e "$OUT/QUEUE_STOPPED" ] && { log "outputs/QUEUE_STOPPED exists from an earlier queue; remove it first"; exit 1; }
[ -e "$OUT/runs" ] && { log "outputs/runs already exists; the queue only starts runs that have not been started"; exit 1; }
if ! h_alive && [ ! -e "$HREPORT" ]; then
  log "the handoff launcher (pid $HPID) is not running and report.json does not exist; nothing to wait for"; exit 1
fi
"$PY" - "$HERE" > "$OUT/queue_metadata.json" <<'PYEOF'
import hashlib, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
here = Path(sys.argv[1])
files = ("PROTOCOL_ko.md", "analyze.py", "launch.py", "queue_after_handoff.sh")
print(json.dumps(dict(
    queued=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    git=subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip(),
    file_sha256={f: hashlib.sha256((here / f).read_bytes()).hexdigest() for f in files}), indent=2))
PYEOF
log "file hashes at queue time written to outputs/queue_metadata.json"

# ---- wait for the handoff cohort ---------------------------------------------------------------------------------
state "queued: waiting for the DrawerOpen SAC handoff cohort (launcher pid $HPID) to finish"
while h_alive; do
  sleep "$POLL"
done
log "the handoff launcher has exited"
sleep 120                         # let its last processes exit and its report be written
[ -e "$HREPORT" ] || stop "the handoff cohort ended without report.json; the follow-up runs were not started"
log "handoff report found: $HREPORT"

# ---- machine check -----------------------------------------------------------------------------------------------
n=$(trainers); w=$(workers); gb=$(mem_gb)
names=$(docker ps --format '{{.Names}}' 2>&1 | tr '\n' ' ')
gpu=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
log "machine: trainers=$n handoff_workers=$w MemAvailable=${gb}GB containers=[$names] gpu_compute_processes=$gpu"
[ "$n" -eq 0 ] || stop "$n trainers are running; the follow-up runs were not started"
[ "$w" -eq 0 ] || stop "$w handoff workers are running; the follow-up runs were not started"
[ "$gpu" -eq 0 ] || stop "$gpu GPU compute processes are running; the follow-up runs were not started"
case "$names" in *vllm*|*vLLM*|*VLLM*) stop "a vLLM container is up ($names); the follow-up runs were not started";; esac
[ "$gb" -ge "$MIN_GB_RUN" ] || stop "MemAvailable ${gb} GB is below ${MIN_GB_RUN} GB; the follow-up runs were not started"

# ---- verify ------------------------------------------------------------------------------------------------------
state "verify: five short runs"
"$PY" "$HERE/launch.py" verify > "$OUT/verify.log" 2>&1
rc=$?
log "verify exit code $rc"
tail -n 8 "$OUT/verify.log"
[ "$rc" -eq 0 ] || stop "verify failed (exit $rc); see outputs/verify.log and outputs/verify_report.json; the follow-up runs were not started"

# ---- timing (descriptive; does not gate the launch) --------------------------------------------------------------
state "timing: three short runs, one at a time"
"$PY" "$HERE/launch.py" timing > "$OUT/timing.log" 2>&1
rc=$?
log "timing exit code $rc"
tail -n 5 "$OUT/timing.log"
[ "$rc" -eq 0 ] || log "timing failed; continuing (PROTOCOL section 3.4: measure later on an idle machine)"

# ---- launch ------------------------------------------------------------------------------------------------------
n=$(trainers); gpu=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
[ "$n" -eq 0 ] || stop "$n trainers are running after verify/timing; the follow-up runs were not started"
[ "$gpu" -eq 0 ] || stop "$gpu GPU compute processes are running after verify/timing; the follow-up runs were not started"
state "starting the launcher (pid $$, log outputs/launcher.log)"
exec "$PY" "$HERE/launch.py" run --max-total "$CAP" > "$OUT/launcher.log" 2>&1
