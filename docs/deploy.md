# Deploying

`scripts/deploy.sh` builds the image and starts the Compose stack; a deploy
job can run it after it updates the checkout. By default it does what
`docker compose up -d --build` does.

## Recreating a second stack that shares the checkout

Another Compose stack can run the same checkout and image — for example one
that serves only Parakeet with its own token and port. `docker compose up`
here does not reach it, so such a stack would keep running the old version.
It asks to be recreated with a file named `whisper-api-deploy.env` in its own
folder, when that folder lies beside this checkout; `DEPLOY_SETTINGS=<file>`
names one elsewhere.

```sh
SERVICE=parakeet                 # its compose service
CONTAINER=parakeet-api           # its container
TOKEN_VARIABLE=PARAKEET_TOKEN    # the variable its compose file reads the token from
SCHEDULER_URL=http://127.0.0.1:9400   # the GPU scheduler's admin address
SCHEDULER_UNIT=parakeet          # its name in the scheduler
CHECK_URL=http://127.0.0.1:8003/v1/audio/transcriptions
IDLE_TIMEOUT=1800                # optional: seconds to wait for an idle GPU
```

With the file, nothing is restarted until the GPU scheduler reports no
request, job or queue. If the GPU stays busy for `IDLE_TIMEOUT` seconds the
deploy fails and both services keep running as they were; the deploy job's
own time limit must be longer than that plus the time of a build. Optional
too: `START_TIMEOUT` (300), `POLL_SECONDS` (5), `HEALTH_URL` (`/health` at
the host of `CHECK_URL`) and `TOKEN_FILE` (the stack's `.env` by default; if
the deploying user cannot read it, the token is taken from the running
container). The three `scheduler_*` functions in the script talk to one
scheduler's admin interface; replace them to use another one.