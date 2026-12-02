# One deploy or rollback of a Cloud Run service at a time, across machines (sourced by
# deploy_api.sh and rollback_api.sh).
#
# deploy-api.yml's `concurrency` group only queues GitHub runs. A teammate running
# deploy_api.sh or rollback_api.sh at the same time would otherwise race it: both tag their
# own revision `candidate`, one run's cleanup removes the other's tag mid-test, and each
# records a different "previous" revision to roll back to.
#
# The lock is an object, gs://<bucket>/serving/locks/<service>, created only if it doesn't
# exist (a generation precondition, so exactly one creator wins) and holding who has it.
# It's deleted on exit, and only at the generation this run created, so a run never removes
# another's lock. A lock older than STOA_DEPLOY_LOCK_STALE seconds (default 3600; the workflow
# times out at 45 minutes) is left over from a killed run and is broken. Otherwise the run
# waits up to STOA_DEPLOY_LOCK_WAIT seconds (default 1800; a deploy takes ~5 minutes), then
# gives up without changing anything.
#
# Needs: PROJECT, BUCKET, SERVICE set, and a g() wrapper for gcloud. Writing the lock needs
# object create/delete on serving/locks/ (stoa-ci-trigger has it through a conditional
# binding; docs/api/deployment.md, step 1).

LOCK_URL="" LOCK_GEN=""

# lock_acquire <what>: take the lock or exit 1.
lock_acquire() {
  local what=$1 url="gs://$BUCKET/serving/locks/$SERVICE"
  local wait=${STOA_DEPLOY_LOCK_WAIT:-1800} stale=${STOA_DEPLOY_LOCK_STALE:-3600}
  local poll=${STOA_DEPLOY_LOCK_POLL:-15} deadline=$(($(date +%s) + wait)) said=""
  local me tmp err holder started gen
  me="$what by ${account:-$(gcloud auth list --filter=status:ACTIVE --format='value(account)' 2>/dev/null | head -1)}"
  if [ -n "${GITHUB_RUN_ID:-}" ]; then me+=" in GitHub Actions run $GITHUB_RUN_ID"
  else me+=" on $(hostname)"; fi
  tmp=$(mktemp)
  while true; do
    printf 'started=%s\nholder=%s\n' "$(date +%s)" "$me" > "$tmp"
    if err=$(g storage cp --if-generation-match=0 "$tmp" "$url" 2>&1); then
      LOCK_GEN=$(g storage objects describe "$url" --format='value(generation)' 2>/dev/null) || LOCK_GEN=""
      LOCK_URL=$url
      rm -f "$tmp"
      echo "==> took the deploy lock ($url)"
      return 0
    fi
    # Someone holds it, or the write failed for another reason (permissions, network).
    gen=$(g storage objects describe "$url" --format='value(generation)' 2>/dev/null) || {
      rm -f "$tmp"
      echo "$err" >&2
      echo "deploy_lock: couldn't create $url (see above)" >&2
      exit 1
    }
    holder=$(g storage cat "$url" 2>/dev/null || true)
    started=$(sed -n 's/^started=//p' <<<"$holder")
    holder=$(sed -n 's/^holder=//p' <<<"$holder")
    if [[ "$started" =~ ^[0-9]+$ ]] && [ $(($(date +%s) - started)) -gt "$stale" ]; then
      echo "==> breaking a stale deploy lock ($holder, $(( ($(date +%s) - started) / 60 )) min old)"
      g storage rm --if-generation-match="$gen" "$url" >/dev/null 2>&1 || true
      continue
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      rm -f "$tmp"
      echo "deploy_lock: $SERVICE is still being changed ($holder) after ${wait}s; nothing was" \
        "changed here. Try again when it's done." >&2
      exit 1
    fi
    [ -n "$said" ] || echo "==> waiting: $SERVICE is being changed ($holder)"
    said=1
    sleep "$poll"
  done
}

# lock_release: delete the lock if this run holds it (call from an EXIT trap).
lock_release() {
  [ -n "$LOCK_URL" ] || return 0
  local gen=()
  [ -n "$LOCK_GEN" ] && gen=(--if-generation-match="$LOCK_GEN")
  g storage rm ${gen[@]+"${gen[@]}"} "$LOCK_URL" >/dev/null 2>&1 \
    || echo "warning: couldn't remove the deploy lock $LOCK_URL" >&2
  LOCK_URL=""
}
