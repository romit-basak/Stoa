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
# times out at 45 minutes), by the bucket's own creation time rather than the holder's clock,
# is left over from a killed run and is broken. Otherwise the run
# waits up to STOA_DEPLOY_LOCK_WAIT seconds (default 1800; a deploy takes ~5 minutes), then
# gives up without changing anything. A lock call that fails for another reason (a network
# blip) is retried twice, STOA_DEPLOY_LOCK_RETRY seconds apart (default 2).
#
# Needs: PROJECT, BUCKET, SERVICE set, and a g() wrapper for gcloud. Writing the lock needs
# object create/delete on serving/locks/ (stoa-ci-trigger has it through a conditional
# binding; docs/api/deployment.md, step 1).

LOCK_URL="" LOCK_GEN="" LOCK_BODY=""

# lock_acquire <what>: take the lock or exit 1.
lock_acquire() {
  local what=$1 url="gs://$BUCKET/serving/locks/$SERVICE"
  local wait=${STOA_DEPLOY_LOCK_WAIT:-1800} stale=${STOA_DEPLOY_LOCK_STALE:-3600}
  local poll=${STOA_DEPLOY_LOCK_POLL:-15} retry=${STOA_DEPLOY_LOCK_RETRY:-2}
  local deadline=$(($(date +%s) + wait)) said=""
  local me tmp err holder info created gen missing=0 i
  # --limit=1 and `|| true`, not `| head -1`: under pipefail that can stop the script silently.
  local who=${account:-}
  [ -n "$who" ] || who=$(gcloud auth list --filter=status:ACTIVE --format='value(account)' \
    --limit=1 2>/dev/null || true)
  me="$what by ${who%%$'\n'*}"
  if [ -n "${GITHUB_RUN_ID:-}" ]; then me+=" in GitHub Actions run $GITHUB_RUN_ID"
  else me+=" on $(hostname)"; fi
  tmp=$(mktemp)
  while true; do
    printf 'started=%s\nholder=%s\n' "$(date +%s)" "$me" > "$tmp"
    if err=$(g storage cp --if-generation-match=0 "$tmp" "$url" 2>&1); then
      LOCK_URL=$url LOCK_BODY=$(cat "$tmp") LOCK_GEN=""
      # The generation lets lock_release delete exactly this lock. If it can't be read,
      # lock_release falls back to checking the content (see there).
      for i in 1 2 3; do
        LOCK_GEN=$(g storage objects describe "$url" --format='value(generation)' 2>/dev/null) && break
        LOCK_GEN=""
        if [ "$i" -lt 3 ]; then sleep "$retry"; fi
      done
      rm -f "$tmp"
      echo "==> took the deploy lock ($url)"
      return 0
    fi
    # Someone holds it, or the write failed for another reason (permissions, network). No lock
    # there can also mean its holder released it just now: try again, and only call it an error
    # when creating fails three times in a row with no lock present.
    info=$(g storage objects describe "$url" \
      --format='value(generation,creation_time.date("%s"))' 2>/dev/null) || {
      missing=$((missing + 1))
      # A pause between tries, so a short network blip doesn't use up all three.
      [ "$missing" -lt 3 ] && { sleep "$retry"; continue; }
      rm -f "$tmp"
      echo "$err" >&2
      echo "deploy_lock: couldn't create $url (see above)" >&2
      exit 1
    }
    missing=0
    gen=${info%%[[:space:]]*}
    created=${info##*[[:space:]]}
    created=${created%%.*} # the bucket's clock, not the holder's
    holder=$(g storage cat "$url" 2>/dev/null | sed -n 's/^holder=//p' || true)
    if [[ "$created" =~ ^[0-9]+$ ]] && [ $(($(date +%s) - created)) -gt "$stale" ]; then
      echo "==> breaking a stale deploy lock ($holder, $(( ($(date +%s) - created) / 60 )) min old)"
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
  local gen=$LOCK_GEN
  if [ -z "$gen" ]; then
    # The generation was never read: delete only if the lock still holds what this run wrote,
    # at the generation it has now (so a lock retaken in between survives the rm).
    gen=$(g storage objects describe "$LOCK_URL" --format='value(generation)' 2>/dev/null) || gen=""
    if [ -z "$gen" ] || [ "$(g storage cat "$LOCK_URL" 2>/dev/null)" != "$LOCK_BODY" ]; then
      echo "warning: the deploy lock $LOCK_URL isn't this run's any more; left it" >&2
      LOCK_URL=""
      return 0
    fi
  fi
  g storage rm --if-generation-match="$gen" "$LOCK_URL" >/dev/null 2>&1 \
    || echo "warning: couldn't remove the deploy lock $LOCK_URL" >&2
  LOCK_URL=""
}
