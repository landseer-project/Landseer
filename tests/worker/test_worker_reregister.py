"""
A worker must survive a backend restart.

The backend keeps registered workers in memory only, so after it restarts every
claim from an already-running worker gets ``404 Worker not found``. The worker
registers once at startup, so today it keeps polling and never gets work.
"""

from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.worker.cli import Worker


def _not_found() -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://backend/workers/w1/claim")
    response = httpx.Response(404, request=request, json={"detail": "Worker 'w1' not found"})
    return httpx.HTTPStatusError("404 Not Found", request=request, response=response)


@pytest.mark.xfail(strict=True, reason="worker registers only once; a 404 on claim does not re-register")
def test_worker_reregisters_after_backend_forgets_it():
    worker = Worker.__new__(Worker)
    worker._running = True
    worker.poll_interval = 0
    worker._send_heartbeat = MagicMock()
    worker._register = MagicMock(return_value=True)

    calls = {"n": 0}

    def claim():
        calls["n"] += 1
        if calls["n"] == 1:
            raise _not_found()
        worker._running = False
        return None

    worker._client = MagicMock()
    worker._client.claim_task.side_effect = claim
    worker._client.get_progress.return_value = {"is_complete": False}

    with patch("src.worker.cli.time.sleep"):
        worker._work_loop()

    worker._register.assert_called()
