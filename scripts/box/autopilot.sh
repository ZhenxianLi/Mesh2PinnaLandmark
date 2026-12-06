#!/usr/bin/env bash
# Unattended runs on a rented machine that is reached only through the repository it was cloned from: the
# machine reads the branch box-control and writes the branch box-results (scripts/box/push_results.sh). Start
# it once from the clone; it keeps running when the terminal closes:
#   setsid nohup bash scripts/box/autopilot.sh > /dev/null 2>&1 &
# Every POLL seconds (default 300) it fetches main and box-control and
#   - runs every new request script requests/<name>.sh of box-control once, in name order (15 minutes at most),
#     and keeps its output for the next status;
#   - while scripts/box/run_all.sh does not run: brings the code to origin/main, runs scripts/box/setup.sh and
#     scripts/box/speedtest.py once each, and starts run_all.sh when control.env of box-control says MODE=run;
#     a step or run that failed starts again only when the code or RUN_ID has changed;
#   - stops a running run_all.sh when control.env says MODE=stop.
# control.env holds KEY=VALUE lines; the keys read are MODE (hold, run or stop; default hold), GPU_SLOTS,
# IMAGE_SLOTS, CPUS, SKIP_PHASES and RUN_ID. A status (scripts/box/status_report.py, the request outputs, the
# end of this script's log) is pushed under the label "status" after every change and at least every
# STATUS_EVERY seconds (default 1800). The state lives in P205_HOME/autopilot/.
set -uo pipefail
P205_HOME=${P205_HOME:-$HOME/p205}
AP="$P205_HOME/autopilot"
mkdir -p "$AP/requests"
if [ -z "${AUTOPILOT_HERE:-}" ]; then
  # run from a copy, so that bringing the code up to date never rewrites the script being executed
  AUTOPILOT_HERE=$(cd "$(dirname "$0")/../.." && pwd)
  export AUTOPILOT_HERE
  cp "$0" "$AP/autopilot.sh"
  exec bash "$AP/autopilot.sh"
fi
HERE=$AUTOPILOT_HERE
cd "$HERE" || exit 1
exec >> "$AP/autopilot.log" 2>&1
exec 8> "$AP/autopilot.lock"
if ! flock -n 8; then
  echo "== $(date -u +%FT%TZ) another autopilot is running; this one ends"
  exit 0
fi
PY=${PY:-python3}
POLL=${POLL:-300}
STATUS_EVERY=${STATUS_EVERY:-1800}
SETUP_CMD=${SETUP_CMD:-bash scripts/box/setup.sh}
SPEEDTEST_CMD=${SPEEDTEST_CMD:-$PY scripts/box/speedtest.py}
RUN_ALL=${RUN_ALL:-scripts/box/run_all.sh}
DIRTY=1
LAST_STATUS=0

say() { echo "== $(date -u +%FT%TZ) $*"; }
commit() { git rev-parse --short HEAD; }

# ctl KEY DEFAULT: the value of KEY in control.env of box-control, without quotes, else DEFAULT
ctl() {
  local v
  v=$(git show origin/box-control:control.env 2> /dev/null | tr -d '\r' | sed -n "s/^[[:space:]]*$1=//p" | tail -1)
  v=${v#\"}
  v=${v%\"}
  echo "${v:-$2}"
}

fetch() {
  git fetch -q origin main || say "fetch of main failed"
  git fetch -q origin box-control 2> /dev/null || true
}

requests() {
  local f name out
  for f in $(git ls-tree --full-tree -r --name-only origin/box-control -- requests 2> /dev/null | sort); do
    name=$(basename "$f")
    case "$name" in *.sh) ;; *) continue ;; esac
    grep -qxF "$name" "$AP/requests/done.txt" 2> /dev/null && continue
    git show "origin/box-control:$f" > "$AP/requests/$name"
    out="$AP/requests/${name%.sh}.out"
    say "request $name"
    { echo "# $(date -u +%FT%TZ) $name on $(hostname), code $(commit)"
      timeout 900 bash "$AP/requests/$name"
      echo "# exit $?"; } > "$out" 2>&1 < /dev/null
    echo "$name" >> "$AP/requests/done.txt"
    DIRTY=1
  done
}

running() { [ -f "$AP/run.pid" ] && kill -0 "$(cat "$AP/run.pid")" 2> /dev/null; }

# reap: once run_all has ended, record how ("<commit> <RUN_ID> <exit code or killed>")
reap() {
  [ -f "$AP/run.pid" ] || return 0
  local code
  code=$(cat "$AP/run.exit" 2> /dev/null || echo killed)
  echo "$(cat "$AP/run.started") $code" > "$AP/run.last"
  rm -f "$AP/run.pid"
  say "run_all ended: $code"
  DIRTY=1
}

step_state() {
  if [ -f "$AP/$1.done" ]; then echo done
  elif [ -f "$AP/$1.failed" ]; then echo "failed on $(cat "$AP/$1.failed")"
  else echo pending; fi
}

# step NAME COMMAND...: a one-time step; skipped once done, and after a failure until the code or RUN_ID changes
step() {
  local name=$1
  shift
  [ -f "$AP/$name.done" ] && return 0
  [ "$(cat "$AP/$name.failed" 2> /dev/null)" = "$(commit) $(ctl RUN_ID 0)" ] && return 1
  say "$name"
  status "running $name"
  if "$@" > "$AP/$name.out" 2>&1 < /dev/null; then
    touch "$AP/$name.done"
    rm -f "$AP/$name.failed"
    say "$name done"
    DIRTY=1
    return 0
  fi
  echo "$(commit) $(ctl RUN_ID 0)" > "$AP/$name.failed"
  say "$name failed; see $name.out"
  DIRTY=1
  return 1
}

start_run() {
  local cpus
  cpus=$(ctl CPUS "")
  rm -f "$AP/run.exit"
  echo "$(commit) $(ctl RUN_ID 0)" > "$AP/run.started"
  say "start run_all: GPU_SLOTS=$(ctl GPU_SLOTS 4) IMAGE_SLOTS=$(ctl IMAGE_SLOTS 2) CPUS=${cpus:-auto}" \
      "SKIP_PHASES=$(ctl SKIP_PHASES '')"
  env PUSH_RESULTS=1 GPU_SLOTS="$(ctl GPU_SLOTS 4)" IMAGE_SLOTS="$(ctl IMAGE_SLOTS 2)" \
      SKIP_PHASES="$(ctl SKIP_PHASES '')" ${cpus:+CPUS=$cpus} \
      setsid bash -c 'echo $$ > "$1/run.pid"; bash "$2"; echo $? > "$1/run.exit"' _ "$AP" "$RUN_ALL" \
      > /dev/null 2>&1 < /dev/null &
  sleep 3
  DIRTY=1
}

stop_run() {
  say "stop run_all"
  kill -TERM -- "-$(cat "$AP/run.pid")" 2> /dev/null
  sleep 10
  DIRTY=1
}

# status [NOTE]: push the state of the machine and of the runs under the label "status"
status() {
  local d="$AP/status" run
  if running; then
    run="running since $(date -u -r "$AP/run.started" +%FT%TZ), started on $(cat "$AP/run.started")"
  elif [ -f "$AP/run.last" ]; then
    run="not running; last run on $(cat "$AP/run.last") (commit, RUN_ID, exit code)"
  else
    run="not started"
  fi
  rm -rf "$d"
  mkdir -p "$d"
  local auto="autopilot: ${1:-polling every ${POLL}s}; code $(commit), origin/main $(git rev-parse --short origin/main)"
  local control="control: MODE=$(ctl MODE hold) GPU_SLOTS=$(ctl GPU_SLOTS 4) IMAGE_SLOTS=$(ctl IMAGE_SLOTS 2)"
  control+=" CPUS=$(ctl CPUS auto) RUN_ID=$(ctl RUN_ID 0) SKIP_PHASES=$(ctl SKIP_PHASES none)"
  $PY scripts/box/status_report.py "$d" --state "$auto" --state "$control" \
      --state "setup: $(step_state setup); speedtest: $(step_state speedtest)" \
      --state "run_all: $run" || echo "status_report.py failed" >> "$d/status.txt"
  cp "$AP"/requests/*.out "$d"/ 2> /dev/null
  for f in setup speedtest; do
    [ -f "$AP/$f.out" ] && tail -n 40 "$AP/$f.out" > "$d/${f}_out_tail.txt"
  done
  tail -n 60 "$AP/autopilot.log" > "$d/autopilot_tail.txt"
  bash scripts/box/push_results.sh status "$d" > /dev/null || say "status push failed"
  LAST_STATUS=$(date +%s)
  DIRTY=0
}

say "autopilot started on $(hostname), code $(commit), polling every ${POLL}s"
while true; do
  fetch
  requests
  if running; then
    [ "$(ctl MODE hold)" = stop ] && stop_run
  else
    reap
    git merge -q --ff-only origin/main || say "code not brought up to date (local changes?)"
    if ! cmp -s scripts/box/autopilot.sh "$AP/autopilot.sh"; then
      say "autopilot changed; restarting it"
      unset AUTOPILOT_HERE
      exec bash scripts/box/autopilot.sh
    fi
    # shellcheck disable=SC2086                            # the commands are split into words on purpose
    if step setup $SETUP_CMD && step speedtest $SPEEDTEST_CMD && [ "$(ctl MODE hold)" = run ]; then
      now="$(commit) $(ctl RUN_ID 0)"
      case "$(cat "$AP/run.last" 2> /dev/null)" in
        "$now "*) ;;                    # ended on this code and RUN_ID, finished or failed: wait for a change
        *) start_run ;;
      esac
    fi
  fi
  if [ "$DIRTY" = 1 ] || [ $(( $(date +%s) - LAST_STATUS )) -ge "$STATUS_EVERY" ]; then
    status
  fi
  sleep "$POLL"
done
