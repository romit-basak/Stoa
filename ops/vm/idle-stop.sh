#!/usr/bin/env bash
# Power the ops VM off once nothing needs it (systemd timer stoa-idle-stop, every 5 minutes).
#
# The VM counts as busy while it has been up under 30 minutes, an Airflow DAG run is queued or
# running, anyone is connected over SSH (which includes `vm.sh tunnel`), or a deploy, training
# start or backup holds the busy lock. After 3 idle checks in a row (about 15 minutes) it shuts
# down; a stopped VM costs only its disk.
#
# Shutting down races with a command arriving over SSH (on 23 November a CI deploy connected
# seconds after the last check and the VM powered off under it). So the final check runs under
# the busy lock: it waits for no one, re-counts SSH sessions, and writes the shutdown marker
# before powering off. deploy.sh, train.sh and backup.sh take the lock shared and refuse with
# exit 75 once the marker is there; vm.sh then waits for the VM to stop, starts it and retries.
set -u

MIN_UPTIME=${STOA_IDLE_MIN_UPTIME:-1800}
CHECKS=${STOA_IDLE_CHECKS:-3}
RUN_DIR=${STOA_RUN_DIR:-/run}
STOA_DIR=${STOA_DIR:-/srv/stoa}
COUNT_FILE=$RUN_DIR/stoa-idle-count
LOCK_FILE=$RUN_DIR/stoa-busy.lock
SHUTDOWN_MARKER=$RUN_DIR/stoa-shutting-down
log() { logger -t stoa-idle "$*"; }
ssh_count() { ss -Htn state established '( sport = :22 )' | wc -l | tr -d ' '; }

uptime_s=$(cut -d. -f1 /proc/uptime)
ssh_sessions=$(ssh_count)
runs=$(cd "$STOA_DIR" && docker compose exec -T postgres psql -U airflow -d airflow -tAc \
  "SELECT count(*) FROM dag_run WHERE state IN ('queued', 'running')" 2>/dev/null) || runs=unknown

# Held from here to the end of the script; jobs hold it shared while they run (see above).
exec 9>>"$LOCK_FILE"

busy=""
if [ "$uptime_s" -lt "$MIN_UPTIME" ]; then
  busy="up ${uptime_s}s"
elif [ "$ssh_sessions" -gt 0 ]; then
  busy="$ssh_sessions SSH session(s)"
elif ! flock -n -x 9; then
  busy="a deploy, training start or backup is running"
elif [ "$runs" = unknown ] && [ "$uptime_s" -lt 7200 ]; then
  # Postgres not answering (still starting, or the stack is down): wait, but not forever.
  busy="Airflow database not answering"
elif [ "$runs" != unknown ] && [ "$runs" -gt 0 ]; then
  busy="$runs DAG run(s) active"
fi

if [ -n "$busy" ]; then
  # Log only when this ends an idle streak, so the journal shows why the VM stayed up.
  [ "$(cat "$COUNT_FILE" 2>/dev/null || echo 0)" != 0 ] && log "busy ($busy): idle count reset"
  echo 0 > "$COUNT_FILE"
  exit 0
fi

count=$(( $(cat "$COUNT_FILE" 2>/dev/null || echo 0) + 1 ))
echo "$count" > "$COUNT_FILE"
log "idle check $count of $CHECKS"
if [ "$count" -ge "$CHECKS" ]; then
  # Still holding the lock exclusively, so no job can start in between: anyone who connected
  # since the first look keeps the VM up, and anyone after it sees the marker.
  ssh_sessions=$(ssh_count)
  if [ "$ssh_sessions" -gt 0 ]; then
    log "busy ($ssh_sessions SSH session(s) just connected): not shutting down"
    echo 0 > "$COUNT_FILE"
    exit 0
  fi
  touch "$SHUTDOWN_MARKER"
  log "idle for $CHECKS checks: shutting down"
  systemctl poweroff
fi
