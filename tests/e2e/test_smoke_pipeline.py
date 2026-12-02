"""
End-to-end smoke run: a real backend and a real worker run a small pipeline.

Skipped unless ``LANDSEER_E2E=1``. Meant for the self-hosted GPU runner
(``.github/workflows/tests.yml``, job ``e2e-smoke``), not for laptops or
GitHub-hosted runners: it pulls tool images, trains a model and uploads
artifacts to MinIO.

It catches what the unit tests cannot: a dependency output not reaching the
next task, evaluations running without ``model.pt``, a metrics CSV full of
``missing`` / -1, and runs that never finish.

Environment:
    LANDSEER_E2E=1                 enable
    LANDSEER_E2E_CONFIG            pipeline config id (default config_noop_celeba)
    LANDSEER_E2E_GPU               GPU index for the worker (default 0)
    LANDSEER_E2E_RUNTIME           docker | apptainer (default docker)
    LANDSEER_E2E_DATA_DIR          backend --data-dir (optional)
    LANDSEER_E2E_WORKER_DATA_PATH  worker --data-path (optional)
    LANDSEER_E2E_TIMEOUT_MIN       give up after this many minutes (default 180)
    LANDSEER_E2E_ALLOW_FAILED      comma-separated evaluators allowed to fail
                                   (default fingerprinting_llm, which has no
                                   non-LLM skip yet)
    MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY, MINIO_BUCKET
                                   MinIO for artifacts. MINIO_BUCKET must not be
                                   the production bucket.
"""

from __future__ import annotations

import csv
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(os.environ.get("LANDSEER_E2E") != "1", reason="set LANDSEER_E2E=1 to run"),
]

REPO = Path(__file__).resolve().parents[2]
PRODUCTION_BUCKET = "landseer-artifacts"
BAD_LOG_LINES = (
    "Dependency output missing",
    "Ancestor/dependency output not found",
    "model.pt not found",
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(cmd, log_path: Path, env) -> subprocess.Popen:
    log = open(log_path, "w")
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)


@pytest.fixture
def stack(tmp_path):
    bucket = os.environ.get("MINIO_BUCKET", "")
    if not bucket or bucket == PRODUCTION_BUCKET:
        pytest.fail(f"set MINIO_BUCKET to a CI bucket (got {bucket!r}); never use {PRODUCTION_BUCKET}")

    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env.pop("LANDSEER_PIPELINE_KEYS", None)  # local backend, no API key needed
    env.update({
        "LANDSEER_DB_PATH": str(tmp_path / "e2e.db"),
        "LANDSEER_CACHE_DIR": str(tmp_path / "cache"),
        "PYTHONUNBUFFERED": "1",
    })
    backend_cmd = [sys.executable, "-m", "src.backend.cli", "--host", "127.0.0.1", "--port", str(port)]
    if os.environ.get("LANDSEER_E2E_DATA_DIR"):
        backend_cmd += ["--data-dir", os.environ["LANDSEER_E2E_DATA_DIR"]]
    backend = _start(backend_cmd, tmp_path / "backend.log", env)

    deadline = time.time() + 300
    while time.time() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=5).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if backend.poll() is not None:
            pytest.fail(f"backend exited:\n{(tmp_path / 'backend.log').read_text()[-3000:]}")
        time.sleep(2)
    else:
        _stop(backend)
        pytest.fail("backend did not become healthy in 5 minutes")

    worker_cmd = [
        sys.executable, "-m", "src.worker", "--backend-url", url,
        "--worker-id", "ci-e2e", "--gpu", os.environ.get("LANDSEER_E2E_GPU", "0"),
        "--runtime", os.environ.get("LANDSEER_E2E_RUNTIME", "docker"),
        "--workspace", str(tmp_path / "workspace"), "--cache-dir", str(tmp_path / "cache"),
    ]
    if os.environ.get("LANDSEER_E2E_WORKER_DATA_PATH"):
        worker_cmd += ["--data-path", os.environ["LANDSEER_E2E_WORKER_DATA_PATH"]]

    yield {"url": url, "env": env, "tmp": tmp_path, "worker_cmd": worker_cmd}

    _stop(backend)


def test_smoke_pipeline_runs_end_to_end(stack):
    url, tmp = stack["url"], stack["tmp"]
    config_id = os.environ.get("LANDSEER_E2E_CONFIG", "config_noop_celeba")
    timeout_s = int(os.environ.get("LANDSEER_E2E_TIMEOUT_MIN", "180")) * 60
    allowed_failed = {e for e in os.environ.get("LANDSEER_E2E_ALLOW_FAILED", "fingerprinting_llm").split(",") if e}

    resp = httpx.post(f"{url}/api/pipeline-configs/{config_id}/runs", json={"use_cache": True}, timeout=120)
    assert resp.status_code == 200, resp.text
    run_id = resp.json()["id"]

    worker = _start(stack["worker_cmd"], tmp / "worker.log", stack["env"])
    try:
        deadline = time.time() + timeout_s
        status = None
        while time.time() < deadline:
            status = httpx.get(f"{url}/api/pipeline-runs/{run_id}", timeout=30).json()["status"]
            if status in ("completed", "failed", "cancelled"):
                break
            if worker.poll() is not None and status == "running":
                pytest.fail(f"worker exited early:\n{(tmp / 'worker.log').read_text()[-3000:]}")
            time.sleep(30)
    finally:
        _stop(worker)

    worker_log = (tmp / "worker.log").read_text(errors="replace")
    backend_log = (tmp / "backend.log").read_text(errors="replace")
    assert status is not None and status != "running", f"run {run_id} still running after {timeout_s // 60} min"
    for line in BAD_LOG_LINES:
        assert line not in worker_log, f"worker log contains {line!r}"
    assert "readonly database" not in backend_log

    csv_path = REPO / "results" / config_id / run_id / "metrics_summary.csv"
    assert csv_path.exists(), f"no metrics CSV at {csv_path}"
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    assert rows, "metrics CSV has no rows"

    for row in rows:
        statuses = {k[: -len(".status")]: v for k, v in row.items() if k.endswith(".status")}
        missing = [e for e, s in statuses.items() if s == "missing"]
        failed = [e for e, s in statuses.items() if s == "failed" and e not in allowed_failed]
        assert not missing, f"{row['workflow_name']}: evaluators with no result: {missing}"
        assert not failed, f"{row['workflow_name']}: evaluators failed: {failed}"
        if "clean.status" in row:
            assert row["clean.status"] == "ok"
            assert float(row["clean.clean_accuracy"]) > 0.5, "clean accuracy looks untrained"
