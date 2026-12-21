#!/bin/bash
# Queue for the lambda batch (PROTOCOL_ko.md section 7). Started once, detached, from the repository root:
#
#   setsid nohup bash ICML2027/experiments/fpp_td3_setting_sensitivity_lambda_n20_20261215/queue_after_k.sh \
#     > ICML2027/experiments/fpp_td3_setting_sensitivity_lambda_n20_20261215/outputs/queue.log 2>&1 < /dev/null &
#
# Stage 1 (verify): when the K launcher has nothing left to start and three of the 18 trainer slots are free,
#                   run `launch.py verify` (three short runs). A failed verify stops the queue; it is not retried.
# Stage 2 (launch): when the K batch has written DONE_k, check the machine and start `launch.py run --batch lambda`.
#
# The queue reads the K batch's status files and never stops or changes anything that belongs to the K batch.
# It stops itself and writes outputs/QUEUE_STOPPED (the lambda batch is then NOT started) when
#   - a K run fails, the K batch writes FAILED_k, or the K launcher disappears without DONE_k;
#   - verify fails;
#   - after DONE_k the machine is not in the expected state: other trainers are running, a vLLM container is up,
#     or MemAvailable is below MIN_GB_RUN.
# To cancel the queue, stop this script's process (its id is the first line of outputs/queue.log).
set -u

REPO=/home/mimiclab-gigabyte-gen5/Hyunwoo/saber-rl
HERE=$REPO/ICML2027/experiments/fpp_td3_setting_sensitivity_lambda_n20_20261215
KOUT=$REPO/ICML2027/experiments/fpp_td3_setting_sensitivity_k_n20_20261214/outputs
KPID=2236078                      # the K launcher, started 2026-12-14 05:50:29 UTC
KMARK=fpp_td3_setting_sensitivity_k_n20_20261214/launch.py
OUT=$HERE/outputs
PY=$REPO/.venv/bin/python
CAP=18                            # trainers on this machine, shared
VERIFY_RUNS=3
MIN_GB_VERIFY=20
MIN_GB_RUN=60
POLL=60

cd "$REPO" || exit 1
mkdir -p "$OUT"

now()      { date -u +%Y-%m-%dT%H:%M:%S; }
log()      { echo "$(now) $*"; }
state()    { echo "$(now) $*" > "$OUT/queue_state.txt"; log "$*"; }
stop()     { echo "$(now) $*" > "$OUT/QUEUE_STOPPED"; state "STOPPED: $*"; exit 1; }
trainers() { pgrep -fc 'train_.*_lite_v0\.py'; }
mem_gb()   { awk '/MemAvailable/{print int($2/1e6)}' /proc/meminfo; }
k_alive()  { grep -qa "$KMARK" "/proc/$KPID/cmdline" 2>/dev/null; }
# prints "<pending> <running> <failed>" of the K launcher, or "? ? ?" when the status file cannot be read
k_status() {
  "$PY" - "$KOUT/launcher_status_k.json" <<'PYEOF'
import json, sys
try:
    s = json.load(open(sys.argv[1]))
    print(len(s["pending"]), len(s["running"]), len(s["failed"]))
except Exception:
    print("? ? ?")
PYEOF
}
# stops the queue when the K batch is not running normally
k_guard() {
  [ -e "$KOUT/FAILED_k" ] && stop "the K batch failed (FAILED_k exists); the lambda batch was not started"
  read -r _kp _kr kf <<< "$(k_status)"
  if [ "$kf" != "?" ] && [ "$kf" != "0" ]; then
    stop "a K run failed (launcher_status_k.json lists $kf failed); the lambda batch was not started"
  fi
  if [ ! -e "$KOUT/DONE_k" ] && ! k_alive; then
    sleep 90
    [ -e "$KOUT/DONE_k" ] || stop "the K launcher is gone without DONE_k; the lambda batch was not started"
  fi
  return 0
}

log "queue pid $$"
[ -e "$OUT/QUEUE_STOPPED" ] && { log "outputs/QUEUE_STOPPED exists from an earlier queue; remove it first"; exit 1; }
[ -e "$OUT/runs" ] && { log "outputs/runs already exists; the queue only starts a batch that has not been started"; exit 1; }
"$PY" - "$HERE" > "$OUT/queue_metadata.json" <<'PYEOF'
import hashlib, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
here = Path(sys.argv[1])
files = ("PROTOCOL_ko.md", "analyze.py", "launch.py", "queue_after_k.sh")
print(json.dumps(dict(
    queued=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    git=subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip(),
    file_sha256={f: hashlib.sha256((here / f).read_bytes()).hexdigest() for f in files}), indent=2))
PYEOF
log "file hashes at queue time written to outputs/queue_metadata.json"

# ---- stage 1: verify -------------------------------------------------------------------------------------------
state "queued: waiting for $VERIFY_RUNS free trainer slots to run verify"
while true; do
  k_guard
  read -r kp _kr _kf <<< "$(k_status)"
  n=$(trainers); gb=$(mem_gb)
  if { [ -e "$KOUT/DONE_k" ] || [ "$kp" = "0" ]; } && [ "$n" -le $((CAP - VERIFY_RUNS)) ] && [ "$gb" -ge "$MIN_GB_VERIFY" ]; then
    break
  fi
  sleep "$POLL"
done
state "verify: running $VERIFY_RUNS short runs (trainers before start: $n, MemAvailable ${gb} GB)"
"$PY" "$HERE/launch.py" verify > "$OUT/verify.log" 2>&1
rc=$?
log "verify exit code $rc"
tail -n 6 "$OUT/verify.log"
[ "$rc" -eq 0 ] || stop "verify failed (exit $rc); see outputs/verify.log and outputs/verify_report.json; the lambda batch was not started"

# ---- stage 2: launch after the K batch -------------------------------------------------------------------------
state "verify passed: waiting for the K batch to finish (DONE_k)"
while [ ! -e "$KOUT/DONE_k" ]; do
  k_guard
  sleep "$POLL"
done
k_guard
log "DONE_k found: $(cat "$KOUT/DONE_k")"
sleep 60                          # let the last K processes exit
n=$(trainers); gb=$(mem_gb)
names=$(docker ps --format '{{.Names}}' 2>&1 | tr '\n' ' ')
gpu=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
log "machine before launch: trainers=$n MemAvailable=${gb}GB containers=[$names] gpu_compute_processes=$gpu"
[ "$n" -eq 0 ] || stop "$n trainers that are not part of this batch are running; the lambda batch was not started"
case "$names" in *vllm*|*vLLM*|*VLLM*) stop "a vLLM container is up ($names); the lambda batch was not started";; esac
[ "$gb" -ge "$MIN_GB_RUN" ] || stop "MemAvailable ${gb} GB is below ${MIN_GB_RUN} GB; the lambda batch was not started"
state "starting the lambda launcher (pid $$, log outputs/launcher_lambda.log)"
exec "$PY" "$HERE/launch.py" run --batch lambda --max-total "$CAP" > "$OUT/launcher_lambda.log" 2>&1
