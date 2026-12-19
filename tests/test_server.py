import asyncio
import json
from datetime import datetime
from pathlib import Path
from unittest import mock

import httpx

import server


def _get(path: str) -> httpx.Response:
    async def _request() -> httpx.Response:
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get(path)

    return asyncio.run(_request())


def test_import_and_app_instance():
    assert server.app is not None
    assert server.app.title == "Debris Flow Monitoring API"


def test_healthz():
    resp = _get("/healthz")
    assert resp.status_code == 200
    assert resp.text == "ok"


def test_root_console():
    resp = _get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")


def test_existing_api_health_and_status():
    health_resp = _get("/api/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "healthy"

    status_resp = _get("/api/status")
    assert status_resp.status_code == 200
    assert isinstance(status_resp.json(), dict)


def test_metrics_without_status_file(tmp_path: Path):
    missing = tmp_path / "camera_status.json"
    with mock.patch.object(server, "CAMERA_STATUS_FILE", missing):
        resp = _get("/metrics")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    text = resp.text
    assert "debris_flow_server_up 1" in text
    assert "debris_flow_cameras_total 0" in text
    assert 'debris_flow_cameras_by_alert{alert="green"} 0' in text
    assert 'debris_flow_cameras_by_alert{alert="yellow"} 0' in text
    assert 'debris_flow_cameras_by_alert{alert="red"} 0' in text
    assert "debris_flow_last_inference_timestamp_seconds 0" in text


def test_metrics_with_status_file(tmp_path: Path):
    status_file = tmp_path / "camera_status.json"
    sample = {
        "Station A": {"alert": "green", "timestamp": "2026-01-15 10:00:00"},
        "Station B": {"alert": "yellow", "timestamp": "2026-01-15 10:05:30"},
        "Station C": {"alert": "red", "timestamp": "2026-01-15 10:02:00"},
        "Station D": {"alert": "green", "timestamp": "2026-01-15 09:59:00"},
    }
    status_file.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
    expected_latest = int(datetime.strptime("2026-01-15 10:05:30", "%Y-%m-%d %H:%M:%S").timestamp())

    with mock.patch.object(server, "CAMERA_STATUS_FILE", status_file):
        resp = _get("/metrics")

    assert resp.status_code == 200
    text = resp.text
    assert "debris_flow_server_up 1" in text
    assert "debris_flow_cameras_total 4" in text
    assert 'debris_flow_cameras_by_alert{alert="green"} 2' in text
    assert 'debris_flow_cameras_by_alert{alert="yellow"} 1' in text
    assert 'debris_flow_cameras_by_alert{alert="red"} 1' in text
    assert f"debris_flow_last_inference_timestamp_seconds {expected_latest}" in text
