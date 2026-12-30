#!/usr/bin/env bash
# Deploy this checkout on the host it is on: build the image and start the
# compose stack. A deploy job runs it after updating the checkout; its
# arguments are ignored.
#
# Another compose stack can run the same code and image, for example a second
# instance that serves only Parakeet. `docker compose up` here does not reach
# it, so such a stack keeps the old code and image. It asks to be recreated
# with a file named whisper-api-deploy.env in its own folder, when that folder
# lies beside this checkout; DEPLOY_SETTINGS=<file> names one elsewhere.
# README.md, "Deploying", lists the settings. Without the file, only this
# checkout's own stack is deployed.
#
# With the file, nothing is restarted until the GPU scheduler reports no
# request, job or queue. If that does not happen within IDLE_TIMEOUT seconds
# the deploy fails and everything keeps running as it was.
set -euo pipefail
set +x # a token passes through the environment below
exec </dev/null # the caller may be a shell that reads its script from stdin
cd "$(dirname "${BASH_SOURCE[0]}")/.."

fail() {
  echo "deploy: $*" >&2
  exit 1
}

prune() {
  # Each build leaves the previous image untagged. Remove this project's only,
  # and never fail a deploy over it.
  local project
  project="$(docker compose config --format json | python3 -c 'import json, sys; print(json.load(sys.stdin)["name"])')" || return 0
  docker image prune -f --filter "label=com.docker.compose.project=$project" >/dev/null || true
}

settings="${DEPLOY_SETTINGS:-}"
if [ -z "$settings" ]; then
  found=(../*/whisper-api-deploy.env)
  [ "${#found[@]}" -eq 1 ] || fail "more than one stack asks to be recreated: ${found[*]}"
  [ -e "${found[0]}" ] && settings="${found[0]}"
fi

if [ -z "$settings" ]; then
  docker compose up -d --build --remove-orphans
  prune
  exit 0
fi

# --- settings of the stack that shares this checkout ---

[ -r "$settings" ] || fail "cannot read $settings"
setting() { # NAME [DEFAULT]; read as text, never run
  local value
  value="$(sed -n "s/^$1=//p" "$settings" | sed 's/#.*$//; s/[[:space:]]*$//' | tail -n 1)"
  value="${value:-${2-}}"
  [ -n "$value" ] || fail "$settings does not set $1"
  printf '%s' "$value"
}
stack="$(cd "$(dirname "$settings")" && pwd)"
service="$(setting SERVICE)"
container="$(setting CONTAINER)"
token_variable="$(setting TOKEN_VARIABLE)"
token_file="$(setting TOKEN_FILE "$stack/.env")"
check_url="$(setting CHECK_URL)"
[[ "$check_url" =~ ^https?://[^/]+ ]] || fail "CHECK_URL is not an http address: $check_url"
health_url="$(setting HEALTH_URL "${BASH_REMATCH[0]}/health")"
scheduler="$(setting SCHEDULER_URL)"
unit="$(setting SCHEDULER_UNIT)"
idle_timeout="$(setting IDLE_TIMEOUT 1800)"
start_timeout="$(setting START_TIMEOUT 300)"
poll="$(setting POLL_SECONDS 5)"
[[ "$idle_timeout" =~ ^[0-9]+$ && "$start_timeout" =~ ^[0-9]+$ ]] || fail "timeouts must be whole seconds"
# Bash prints the whole assignment, token included, when the name is not valid.
[[ "$token_variable" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || fail "TOKEN_VARIABLE is not a variable name: $token_variable"

# --- the GPU scheduler (gpusched's admin interface); replace these three
#     functions to use another one ---

scheduler_idle() { # succeeds when no request, job or queue is on the GPU
  curl -fsS --max-time 10 "$scheduler/status" | python3 -c '
import json, sys
status = json.load(sys.stdin)
busy = [s["name"] for s in status["services"]
        if s["in_flight"] or s["state"] not in ("stopped", "parked", "idle")]
if busy or status["queue"]:
    sys.exit("busy: " + ", ".join(busy + [q["service"] + " (queued)" for q in status["queue"]]))
'
}

scheduler_unload() { # 0 stopped, 1 busy, 2 failed
  local code
  code="$(curl -sS --max-time 120 -o /dev/null -w '%{http_code}' -X POST "$scheduler/services/$unit/unload")" || return 2
  case "$code" in 200) return 0 ;; 409) return 1 ;; *) return 2 ;; esac
}

scheduler_start() { # returns once the service answers
  curl -fsS --max-time "$start_timeout" -o /dev/null -X POST "$scheduler/services/$unit/start"
}

# --- the stack that shares this checkout ---

# Compose reads the token from its environment: not from a command line, which
# other users can see, and not from a file this script writes.
container_token() {
  docker inspect "$container" --format '{{json .Config.Env}}' |
    python3 -c 'import json, sys; print(next((e.split("=", 1)[1] for e in json.load(sys.stdin) if e.startswith("AUTH_TOKEN=")), ""))'
}
if [ -r "$token_file" ]; then
  env_file="$token_file"
else
  # Compose records this path on the container, and later deploys of that
  # stack may reuse it if it exists. So use an empty file that is gone
  # afterwards, not /dev/null: they then read the stack's own .env again.
  env_file="$(mktemp)"
  trap 'rm -f "$env_file"' EXIT
  token="$(container_token)" || token=""
  [ -n "$token" ] || fail "no token for $container: $token_file is not readable and the container has none"
  export "$token_variable=$token"
  unset token
fi
sharing_compose() {
  docker compose --project-directory "$stack" --env-file "$env_file" "$@"
}

# The same settings give the same hash, so a wrong token, a value this user
# cannot read or an edit that is not deployed yet stops here, before anything
# is restarted. Only the image and the code may differ.
wanted="$(sharing_compose config --hash "$service" | awk '{print $2}')"
running="$(docker inspect "$container" --format '{{index .Config.Labels "com.docker.compose.config-hash"}}' 2>/dev/null)" || running=""
[ -n "$wanted" ] && [ "$wanted" = "$running" ] ||
  fail "$container does not run with the settings in $stack; nothing was restarted"

docker compose build

# --- wait until nothing uses the GPU, then swap ---

deadline=$((SECONDS + idle_timeout))
wait_idle() { # two looks in a row, so a client between two requests is seen
  local quiet=0 why
  while :; do
    if why="$(scheduler_idle 2>&1)"; then quiet=$((quiet + 1)); else quiet=0; fi
    [ "$quiet" -ge 2 ] && return 0
    [ "$SECONDS" -lt "$deadline" ] ||
      fail "the GPU did not become idle within $idle_timeout s (${why:-just now idle}); $1"
    sleep "$poll"
  done
}

wait_idle "nothing was restarted; the next deploy tries again"
docker compose up -d --remove-orphans
# This stack is new now, so give the other one time even if the wait was long.
[ "$deadline" -ge $((SECONDS + start_timeout)) ] || deadline=$((SECONDS + start_timeout))

while :; do
  wait_idle "$container still runs the old version; the next deploy tries again"
  result=0
  scheduler_unload || result=$?
  case "$result" in
    0) break ;;
    1) continue ;; # a request came in between
    *) fail "the scheduler could not unload $unit" ;;
  esac
done
# The service is down now, so it is started even if it could not be recreated.
recreated=0
sharing_compose up --no-start "$service" || recreated=$?
scheduler_start || fail "$container did not start; its next request tries again"
[ "$recreated" -eq 0 ] || fail "$container could not be recreated; the old one was started again"

# --- check the new container ---

image="$(docker inspect "$container" --format '{{.Image}}')"
latest="$(docker image inspect "$(docker inspect "$container" --format '{{.Config.Image}}')" --format '{{.Id}}')"
[ "$image" = "$latest" ] || fail "$container still uses the old image"
end=$((SECONDS + start_timeout))
while :; do
  health="$(docker inspect "$container" --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}')" || health="missing"
  case "$health" in
    unhealthy | missing) fail "$container is $health" ;;
    healthy | none) # without a health check of its own, the address decides
      code="$(curl -sS --max-time 60 -o /dev/null -w '%{http_code}' "$health_url")" || code="none"
      [ "$code" != 200 ] || break
      health="$health, but $health_url answered $code"
      ;;
  esac
  [ "$SECONDS" -lt "$end" ] || fail "$container is not ready after $start_timeout s: $health"
  sleep "$poll"
done
code="$(curl -sS --max-time 60 -o /dev/null -w '%{http_code}' -X POST "$check_url")" || code="none"
[ "$code" = 401 ] || fail "$check_url answered $code to a request without a token, not 401"
prune
echo "deploy: $container recreated, healthy, and refuses requests without a token"
