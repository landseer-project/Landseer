"""
Cross-component tests for several runs loaded at once and for restarting a run.

These cover the failure modes seen on the CelebA runs (Oct 2026):
- per-run metrics CSV when another run was added later
- workflow / pipeline-metrics / run-metrics endpoints for a run that is not
  the most recently added one
- restarting a run must prepare its dataset the same way starting it does,
  or every cache key changes (regression test for 9018ac5)

Tests for bugs that are not fixed yet are marked ``xfail(strict=True)``: they
pass CI today and start failing the moment the bug is fixed, which is the cue
to delete the marker.
"""

from __future__ import annotations

import csv
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.backend.api import _export_run_metrics_csv, _scheduler_state, app
from src.pipeline.pipeline import DefenseEvaluationPipeline
from src.pipeline.tasks import TaskType
from src.pipeline.tools import ContainerConfig, ToolDefinition
from src.pipeline.workflow import WorkflowFactory

from .conftest import create_task_with_id

pytestmark = pytest.mark.integration


def _tool(name: str) -> ToolDefinition:
    return ToolDefinition(name=name, container=ContainerConfig(image=f"test/{name}:v1", command="python main.py"))


def _run(run_id: str, defense: str) -> DefenseEvaluationPipeline:
    """One workflow: <defense> (in_training) -> clean (evaluation)."""
    train = create_task_with_id(
        task_id=f"{run_id}-train", tool=_tool(defense), task_type=TaskType.IN_TRAINING,
        priority=100, config={"stage": "in_training", "tool_name": defense},
    )
    ev = create_task_with_id(
        task_id=f"{run_id}-clean", tool=_tool("clean"), task_type=TaskType.EVALUATION,
        priority=50, config={"metrics": ["clean_accuracy"]},
    )
    ev.dependencies = [train]
    for t in (train, ev):
        t.pipeline_id = run_id
        t.run_id = run_id
        t.workflows = {f"{run_id}-comb_001"}
    wf = WorkflowFactory.create_workflow(name="comb_001", tasks=[train, ev])
    wf.id = f"{run_id}-comb_001"
    wf.pipeline_id = run_id
    pipeline = DefenseEvaluationPipeline(name=f"cfg ({run_id})", workflows=[wf])
    pipeline.id = run_id
    return pipeline


@pytest.fixture
def two_runs():
    """run_a added first, run_b second: run_b is what scheduler.pipeline points at."""
    _scheduler_state.pipelines = {}
    a, b = _run("run_a", "in_trades"), _run("run_b", "in_teaching")
    _scheduler_state.add_run(a)
    _scheduler_state.add_run(b)
    yield a, b
    _scheduler_state.pipelines = {}


@pytest.fixture
def client():
    return TestClient(app)


# --------------------------------------------------------------------------- CSV


def _empty_db_scope():
    session = MagicMock()
    session.query.return_value.filter.return_value.first.return_value = None
    session.query.return_value.join.return_value.filter.return_value.all.return_value = []

    @contextmanager
    def scope():
        yield session

    return scope


def test_csv_export_is_per_run_with_two_runs_loaded(two_runs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    meta = {
        "run_a-clean": {"result": {"evaluation_result": {"success": True, "metrics": {"clean_accuracy": 0.91}}}},
        "run_b-clean": {"result": {"evaluation_result": {"success": True, "metrics": {"clean_accuracy": 0.88}}}},
    }
    with patch("src.db.session_scope", _empty_db_scope()):
        path_a = _export_run_metrics_csv("run_a", _scheduler_state.scheduler, meta)
        path_b = _export_run_metrics_csv("run_b", _scheduler_state.scheduler, meta)

    rows_a = list(csv.DictReader(open(path_a, newline="", encoding="utf-8")))
    rows_b = list(csv.DictReader(open(path_b, newline="", encoding="utf-8")))
    assert [r["workflow_id"] for r in rows_a] == ["run_a-comb_001"]
    assert [r["workflow_id"] for r in rows_b] == ["run_b-comb_001"]
    assert rows_a[0]["in"] == "in_trades" and rows_b[0]["in"] == "in_teaching"
    assert float(rows_a[0]["clean.clean_accuracy"]) == pytest.approx(0.91)
    assert float(rows_b[0]["clean.clean_accuracy"]) == pytest.approx(0.88)


# ---------------------------------------------------------------------- endpoints


@pytest.mark.xfail(strict=True, reason="workflows.py looks only in scheduler.pipeline (the newest run)")
def test_workflow_endpoint_finds_a_non_latest_run(two_runs, client):
    resp = client.get("/workflows/run_a-comb_001")
    assert resp.status_code == 200
    assert resp.json()["id"] == "run_a-comb_001"


@pytest.mark.xfail(strict=True, reason="get_pipeline_metrics compares against scheduler.pipeline only")
def test_pipeline_metrics_endpoint_for_a_non_latest_run(two_runs, client):
    resp = client.get("/pipelines/run_a/metrics")
    assert resp.status_code == 200
    assert resp.json()["pipeline_id"] == "run_a"


def test_workflow_endpoint_still_finds_the_latest_run(two_runs, client):
    assert client.get("/workflows/run_b-comb_001").status_code == 200


@pytest.fixture
def run_db(tmp_path, two_runs):
    """Temp SQLite with run_a persisted the way the start route does it."""
    from src.backend.db_service import DatabaseService
    from src.db import DatabaseConfig, ExperimentRepository, ExperimentRunRepository, ExperimentRunStatus, session_scope

    service = DatabaseService(DatabaseConfig(db_type="sqlite", sqlite_path=str(tmp_path / "runs.db")))
    assert service.initialize()
    with session_scope() as s:
        ExperimentRepository(s).create({
            "id": "config_x", "name": "config_x", "description": "",
            "config_path": "/tmp/x.yaml", "attack_config_path": None, "config_hash": "h",
        })
        ExperimentRunRepository(s).create({
            "id": "run_a", "experiment_id": "config_x", "run_number": 1,
            "use_cache": True, "status": ExperimentRunStatus.RUNNING,
        })
    service.sync_pipeline_to_db(two_runs[0])
    yield service
    from src.db import get_database
    get_database().close()


@pytest.mark.xfail(strict=True, reason="run metrics reads TaskModel.tool_is_baseline, which lives on ToolModel")
def test_run_metrics_endpoint_reads_persisted_workflows(run_db, client):
    resp = client.get("/api/pipeline-runs/run_a/metrics")
    assert resp.status_code == 200, resp.text
    assert [w["workflow_id"] for w in resp.json()["workflows"]] == ["run_a-comb_001"]


# ------------------------------------------------------------------------ restart


def test_restart_prepares_dataset_like_start(run_db, client):
    """
    Restart must prepare the new run's dataset, as start does.

    Before 9018ac5 the restart route skipped this; on a freshly started backend
    the dataset was then unknown, workers hashed {"available": False} into every
    cache key, and the whole run re-executed instead of hitting the cache.
    """
    from src.db import ExperimentRunRepository, ExperimentRunStatus, session_scope

    with session_scope() as s:
        ExperimentRunRepository(s).update_status("run_a", ExperimentRunStatus.CANCELLED)

    config = SimpleNamespace(id="config_x", name="config_x", config_path="/tmp/x.yaml", attack_config_path=None)
    with patch("src.backend.config_discovery.get_config_by_id", return_value=config), \
         patch("src.pipeline.config_loader.load_attack_config"), \
         patch("src.pipeline.config_loader.create_pipeline_from_config", return_value=_run("run_new", "in_trades")), \
         patch("src.backend.api.routes.pipeline_configs._prepare_run_dataset") as prepare:
        resp = client.post("/api/pipeline-runs/run_a/restart", json={"use_cache": True})

    assert resp.status_code == 200, resp.text
    new_run_id = resp.json()["id"]
    prepare.assert_called_once()
    assert prepare.call_args.args[1] == new_run_id
