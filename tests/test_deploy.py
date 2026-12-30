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
  *"config --hash"*) echo "sharing hash-of-${SHARING_TOKEN:-nothing}" ;;
  *"up --no-start"*) [ -e "$S/broken" ] && exit 1; echo new > "$S/image" ;;
  *"Config.Env"*) cat "$S/env" ;;
  *"config-hash"*) cat "$S/hash" ;;
  *"State.Health"*) echo healthy ;;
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


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self, code, body=b"{}"):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        services = [
            {"name": "sharing", "state": "idle", "in_flight": self.server.in_flight},
            {"name": "other", "state": "stopped", "in_flight": 0},
        ]
        self.answer(200, json.dumps({"services": services, "queue": []}).encode())

    def do_POST(self):
        self.server.posts.append(self.path)
        if self.path == "/transcribe":
            self.answer(401)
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
