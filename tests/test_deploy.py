"""scripts/deploy.sh, with a stand-in docker command and a stand-in scheduler.

The docker stand-in records each call and its environment and keeps the state
of one container in a folder. The scheduler is a real HTTP server.
"""

import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "deploy.sh"
TOKEN = "stack-secret"

DOCKER = r"""#!/bin/bash
S=$FAKE_STATE
echo "$*" >> "$S/calls"
case "$*" in
  "compose config --format json") echo '{"name": "speech"}' ;;
  *"config --hash"*)
    args="$*"; file=${args#*--env-file }; file=${file%% *}
    echo "$file" > "$S/env-file"
    [ -f "$file" ] && . "$file"
    echo "sharing hash-of-${SHARING_TOKEN:-nothing}" ;;
  *"up --no-start"*) [ -e "$S/broken" ] && exit 1; echo new > "$S/image" ;;
  *"Config.Env"*) cat "$S/env" ;;
  *"config-hash"*) [ -e "$S/hash" ] || { echo "raw docker error" >&2; exit 1; }; cat "$S/hash" ;;
  *"State.Health"*) cat "$S/health" ;;
  "image inspect"*) echo new ;;
  *"Config.Image"*) echo speech:latest ;;
  *"{{.Image}}"*) cat "$S/image" ;;
esac
"""


class Scheduler(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.in_flight = 0
        self.busy_unloads = 0
        self.posts = []
        self.queue = []
        self.state = "idle"
        self.status = None  # (code, body) in place of the real answer
        self.health = [200]  # answers in turn; the last one stays
        self.without_token = 401


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self, code, body=b"{}"):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            health = self.server.health
            return self.answer(health.pop(0) if len(health) > 1 else health[0])
        if self.server.status:
            return self.answer(*self.server.status)
        services = [
            {"name": "sharing", "state": self.server.state, "in_flight": self.server.in_flight},
            {"name": "other", "state": "stopped", "in_flight": 0},
        ]
        self.answer(200, json.dumps({"services": services, "queue": self.server.queue}).encode())

    def do_POST(self):
        self.server.posts.append(self.path)
        if self.path == "/transcribe":
            self.answer(self.server.without_token)
        elif self.path.endswith("/unload") and self.server.busy_unloads:
            self.server.busy_unloads -= 1
            self.answer(409)
        else:
            self.answer(200)


@pytest.fixture
def scheduler():
    server = Scheduler()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


@pytest.fixture
def host(tmp_path):
    """A checkout and a docker command, with one container of another stack."""
    script = tmp_path / "stacks" / "checkout" / "scripts" / "deploy.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(SCRIPT, script)
    docker = tmp_path / "bin" / "docker"
    docker.parent.mkdir()
    docker.write_text(DOCKER)
    docker.chmod(0o755)
    state = tmp_path / "state"
    state.mkdir()
    (state / "calls").write_text("")
    (state / "image").write_text("old\n")
    (state / "health").write_text("healthy\n")
    (state / "env").write_text(json.dumps(["AUTH_TOKEN=" + TOKEN]))
    (state / "hash").write_text(f"hash-of-{TOKEN}\n")
    return tmp_path


def share(host, scheduler, **changes):
    url = f"http://127.0.0.1:{scheduler.server_port}"
    values = {
        "SERVICE": "sharing", "CONTAINER": "sharing-api",
        "TOKEN_VARIABLE": "SHARING_TOKEN", "SCHEDULER_URL": url,
        "SCHEDULER_UNIT": "sharing", "CHECK_URL": url + "/transcribe",
        "IDLE_TIMEOUT": "20", "POLL_SECONDS": "0.05", **changes,
    }
    folder = host / "stacks" / "sharing"
    folder.mkdir()
    (folder / "whisper-api-deploy.env").write_text(
        "".join(f"{name}={value}\n" for name, value in values.items())
    )


def deploy(host):
    result = subprocess.run(
        [host / "stacks" / "checkout" / "scripts" / "deploy.sh", "--no-pull"],
        env={"PATH": f"{host / 'bin'}:{os.environ['PATH']}",
             "FAKE_STATE": str(host / "state")},
        capture_output=True, text=True, timeout=60,
    )
    calls = (host / "state" / "calls").read_text()
    assert TOKEN not in result.stdout + result.stderr + calls
    return result, calls.splitlines()


def test_without_settings_only_this_stack_is_deployed(host):
    result, calls = deploy(host)
    assert result.returncode == 0, result.stderr
    assert calls[0] == "compose up -d --build --remove-orphans"
    assert not any("sharing" in call for call in calls)


def test_the_sharing_container_is_recreated(host, scheduler):
    share(host, scheduler)
    result, calls = deploy(host)
    assert result.returncode == 0, result.stderr
    assert (host / "state" / "image").read_text() == "new\n"
    assert scheduler.posts == [
        "/services/sharing/unload", "/services/sharing/start", "/transcribe",
    ]
    build = calls.index("compose build")
    assert build < calls.index("compose up -d --remove-orphans")


def test_a_busy_gpu_restarts_nothing(host, scheduler):
    scheduler.in_flight = 1
    share(host, scheduler, IDLE_TIMEOUT="1")
    result, calls = deploy(host)
    assert result.returncode == 1
    assert "did not become idle within 1 s (busy: sharing)" in result.stderr
    assert not any(" up " in call for call in calls)
    assert scheduler.posts == []


def test_a_request_just_before_the_unload_is_waited_for(host, scheduler):
    scheduler.busy_unloads = 2
    share(host, scheduler)
    result, _ = deploy(host)
    assert result.returncode == 0, result.stderr
    assert scheduler.posts.count("/services/sharing/unload") == 3


def test_no_token_restarts_nothing(host, scheduler):
    share(host, scheduler)
    (host / "state" / "env").write_text("[]")
    result, calls = deploy(host)
    assert result.returncode == 1
    assert "no token for sharing-api" in result.stderr
    assert not any(" up " in call or "build" in call for call in calls)


def test_other_settings_restart_nothing(host, scheduler):
    share(host, scheduler)
    (host / "state" / "hash").write_text("hash-of-something-else\n")
    result, calls = deploy(host)
    assert result.returncode == 1
    assert "nothing was restarted" in result.stderr
    assert not any(" up " in call for call in calls)


def test_the_old_container_starts_again_if_it_cannot_be_recreated(host, scheduler):
    share(host, scheduler)
    (host / "state" / "broken").write_text("")
    result, _ = deploy(host)
    assert result.returncode == 1
    assert "could not be recreated" in result.stderr
    assert scheduler.posts[-1] == "/services/sharing/start"


def test_no_token_file_path_stays_behind(host, scheduler):
    """Later deploys of that stack reuse the recorded path if it exists."""
    share(host, scheduler)
    result, _ = deploy(host)
    assert result.returncode == 0, result.stderr
    used = (host / "state" / "env-file").read_text().strip()
    assert used.startswith("/") and not Path(used).exists()


def test_a_readable_token_file_comes_first(host, scheduler):
    share(host, scheduler)
    token_file = host / "stacks" / "sharing" / ".env"
    token_file.write_text(f"SHARING_TOKEN={TOKEN}\n")
    (host / "state" / "env").write_text("[]")
    result, _ = deploy(host)
    assert result.returncode == 0, result.stderr
    assert (host / "state" / "env-file").read_text().strip() == str(token_file)


def test_a_missing_container_is_reported_plainly(host, scheduler):
    share(host, scheduler)
    (host / "stacks" / "sharing" / ".env").write_text(f"SHARING_TOKEN={TOKEN}\n")
    (host / "state" / "hash").unlink()
    result, _ = deploy(host)
    assert result.returncode == 1
    assert "nothing was restarted" in result.stderr
    assert "raw docker error" not in result.stderr


@pytest.mark.parametrize("name", ["BAD-NAME", "1BAD", "TWO WORDS"])
def test_a_bad_variable_name_does_not_show_the_token(host, scheduler, name):
    share(host, scheduler, TOKEN_VARIABLE=name)
    result, calls = deploy(host)  # deploy() looks for the token in the output
    assert result.returncode == 1
    assert "TOKEN_VARIABLE is not a variable name" in result.stderr
    assert calls == []


def test_spaces_and_line_ends_after_a_value_are_ignored(host, scheduler):
    share(host, scheduler, TOKEN_VARIABLE="SHARING_TOKEN  \r", SERVICE="sharing # x")
    result, _ = deploy(host)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("answer", [
    {"status": (500, b"{}")},
    {"status": (200, b"not json")},
    {"queue": [{"service": "other"}]},
    {"state": "starting"},
    {"state": "unloading"},
])
def test_only_a_clear_idle_answer_counts(host, scheduler, answer):
    for name, value in answer.items():
        setattr(scheduler, name, value)
    share(host, scheduler, IDLE_TIMEOUT="0")
    result, calls = deploy(host)
    assert result.returncode == 1
    assert "nothing was restarted" in result.stderr
    assert not any(" up " in call for call in calls)


def test_a_long_first_wait_leaves_time_for_the_second(host, scheduler):
    """The first wait uses up IDLE_TIMEOUT; the swap must still happen."""
    share(host, scheduler, IDLE_TIMEOUT="2", POLL_SECONDS="0.2")
    docker = host / "bin" / "docker"
    docker.write_text(docker.read_text().replace(
        'case "$*" in\n',
        'case "$*" in\n  "compose up -d --remove-orphans") sleep 3 ;;\n', 1))
    result, _ = deploy(host)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("code", [200, 400, 503])
def test_an_open_service_fails_the_deploy(host, scheduler, code):
    scheduler.without_token = code
    share(host, scheduler)
    result, _ = deploy(host)
    assert result.returncode == 1
    assert f"answered {code} to a request without a token, not 401" in result.stderr


def test_an_unhealthy_container_fails_at_once(host, scheduler):
    share(host, scheduler)
    (host / "state" / "health").write_text("unhealthy\n")
    result, _ = deploy(host)
    assert result.returncode == 1
    assert "sharing-api is unhealthy" in result.stderr


def test_the_health_address_is_waited_for(host, scheduler):
    scheduler.health = [503, 503, 200]
    share(host, scheduler)
    (host / "state" / "health").write_text("none\n")
    result, _ = deploy(host)
    assert result.returncode == 0, result.stderr
    assert scheduler.health == [200]


def test_a_health_address_that_stays_down_fails(host, scheduler):
    scheduler.health = [503]
    share(host, scheduler, START_TIMEOUT="1")
    result, _ = deploy(host)
    assert result.returncode == 1
    assert "/health answered 503" in result.stderr
