import asyncio
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import httpx

import server


MINIMAL_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


def _request(method: str, path: str, **kwargs) -> httpx.Response:
    async def _run() -> httpx.Response:
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(_run())


def _get(path: str, **kwargs) -> httpx.Response:
    return _request("GET", path, **kwargs)


def _post(path: str, **kwargs) -> httpx.Response:
    return _request("POST", path, **kwargs)


ACK_KEY = "test-ack-key"
ACK_HEADERS = {"X-API-Key": ACK_KEY}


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
    assert resp.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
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


def test_metrics_corrupt_and_nondict_status_file(tmp_path: Path):
    corrupt = tmp_path / "camera_status.json"
    corrupt.write_text("{broken json", encoding="utf-8")
    with mock.patch.object(server, "CAMERA_STATUS_FILE", corrupt):
        resp = _get("/metrics")
    assert resp.status_code == 200
    assert "debris_flow_cameras_total 0" in resp.text

    corrupt.write_text('["not", "a", "dict"]', encoding="utf-8")
    with mock.patch.object(server, "CAMERA_STATUS_FILE", corrupt):
        resp = _get("/metrics")
    assert resp.status_code == 200
    assert "debris_flow_cameras_total 0" in resp.text


# ===== POST /api/acks =====

def test_post_acks_valid_and_unack(tmp_path: Path):
    acks_file = tmp_path / "logs" / "acks.jsonl"
    with mock.patch.object(server, "ACKS_FILE", acks_file), \
            mock.patch.object(server, "ACK_API_KEY", ACK_KEY):
        resp = _post(
            "/api/acks",
            headers=ACK_HEADERS,
            json={
                "action": "ack",
                "camera": "Station A",
                "by": "Alice",
                "reason": "fp_noise",
                "alert": "red",
                "eventKey": "2026-01-15 10:00:00",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["success"] is True

        got = _get("/api/acks")
        assert got.status_code == 200
        assert got.json()["acks"]["Station A"]["by"] == "Alice"

        unack = _post(
            "/api/acks",
            headers=ACK_HEADERS,
            json={"action": "unack", "camera": "Station A", "by": "Alice"},
        )
        assert unack.status_code == 200
        assert "Station A" not in _get("/api/acks").json()["acks"]


def test_post_acks_validation_errors(tmp_path: Path):
    acks_file = tmp_path / "logs" / "acks.jsonl"
    with mock.patch.object(server, "ACKS_FILE", acks_file), \
            mock.patch.object(server, "ACK_API_KEY", ACK_KEY):
        # Missing required fields
        assert _post("/api/acks", headers=ACK_HEADERS, json={"action": "ack", "by": "Alice", "reason": "fp_noise"}).status_code == 400
        assert _post("/api/acks", headers=ACK_HEADERS, json={"action": "ack", "camera": "Cam", "reason": "fp_noise"}).status_code == 400
        assert _post("/api/acks", headers=ACK_HEADERS, json={"action": "ack", "camera": "Cam", "by": "Alice"}).status_code == 400
        # Invalid action / reason
        assert _post("/api/acks", headers=ACK_HEADERS, json={"action": "bogus", "camera": "Cam", "by": "Alice", "reason": "fp_noise"}).status_code == 400
        assert _post("/api/acks", headers=ACK_HEADERS, json={"action": "ack", "camera": "Cam", "by": "Alice", "reason": "invalid"}).status_code == 400
        # reason=other requires reasonText
        assert _post("/api/acks", headers=ACK_HEADERS, json={"action": "ack", "camera": "Cam", "by": "Alice", "reason": "other"}).status_code == 400


def test_post_acks_auth(tmp_path: Path):
    acks_file = tmp_path / "logs" / "acks.jsonl"
    payload = {"action": "ack", "camera": "Cam", "by": "Alice", "reason": "fp_noise"}
    with mock.patch.object(server, "ACKS_FILE", acks_file), \
            mock.patch.object(server, "ACK_API_KEY", ACK_KEY):
        assert _post("/api/acks", json=payload).status_code == 401
        assert _post("/api/acks", headers={"X-API-Key": "wrong"}, json=payload).status_code == 401
        assert _post("/api/acks", headers=ACK_HEADERS, json=payload).status_code == 200
    # No key configured at all -> 500, like the sync endpoints.
    with mock.patch.object(server, "ACKS_FILE", acks_file), \
            mock.patch.object(server, "ACK_API_KEY", ""):
        assert _post("/api/acks", headers=ACK_HEADERS, json=payload).status_code == 500


# ===== POST /api/sync/status =====

def test_sync_status_auth_and_validation(tmp_path: Path):
    status_file = tmp_path / "camera_status.json"
    with mock.patch.object(server, "CAMERA_STATUS_FILE", status_file), \
         mock.patch.object(server, "API_KEY", ""):
        assert _post("/api/sync/status", data={"status_data": "{}"}).status_code == 500

    with mock.patch.object(server, "CAMERA_STATUS_FILE", status_file), \
         mock.patch.object(server, "API_KEY", "secret-key"):
        # Invalid or missing API key
        assert _post("/api/sync/status", data={"status_data": "{}"}).status_code == 401
        assert _post("/api/sync/status", data={"status_data": "{}"}, headers={"X-API-Key": "wrong"}).status_code == 401

        # Malformed / non-dict JSON
        assert _post("/api/sync/status", data={"status_data": "{bad"}, headers={"X-API-Key": "secret-key"}).status_code == 400
        assert _post("/api/sync/status", data={"status_data": "[]"}, headers={"X-API-Key": "secret-key"}).status_code == 400

        # Valid upload writes atomically (no leftover .tmp file)
        payload = {"Demo Cam": {"alert": "green", "timestamp": "2026-01-15 12:00:00"}}
        ok = _post(
            "/api/sync/status",
            data={"status_data": json.dumps(payload)},
            headers={"X-API-Key": "secret-key"},
        )
        assert ok.status_code == 200
        assert ok.json()["cameras"] == 1
        assert json.loads(status_file.read_text(encoding="utf-8")) == payload
        assert not status_file.with_name(status_file.name + ".tmp").exists()

        # Internal OSError must not leak str(e)
        with mock.patch("server.os.replace", side_effect=OSError("disk secret path /var/private")):
            err = _post(
                "/api/sync/status",
                data={"status_data": json.dumps(payload)},
                headers={"X-API-Key": "secret-key"},
            )
        assert err.status_code == 500
        assert "/var/private" not in err.text


# ===== POST /api/sync/image =====

def test_sync_image_auth_validation_and_sanitization(tmp_path: Path):
    images_dir = tmp_path / "saved_images"
    with mock.patch.object(server, "SAVED_IMAGES_DIR", images_dir), \
         mock.patch.object(server, "API_KEY", "secret-key"):
        # Invalid key
        r_auth = _post(
            "/api/sync/image",
            data={"camera": "Demo Cam", "filename": "a.jpg"},
            files={"image": ("a.jpg", MINIMAL_JPEG, "image/jpeg")},
            headers={"X-API-Key": "wrong"},
        )
        assert r_auth.status_code == 401

        # Invalid JPEG magic bytes
        r_magic = _post(
            "/api/sync/image",
            data={"camera": "Demo Cam", "filename": "bad.jpg"},
            files={"image": ("bad.jpg", b"not-a-jpeg-file", "image/jpeg")},
            headers={"X-API-Key": "secret-key"},
        )
        assert r_magic.status_code == 400
        assert not images_dir.exists()

        # Exceeds 10 MB limit
        oversized = MINIMAL_JPEG + (b"\x00" * (server.MAX_UPLOAD_IMAGE_BYTES + 1))
        r_big = _post(
            "/api/sync/image",
            data={"camera": "Demo Cam", "filename": "big.jpg"},
            files={"image": ("big.jpg", oversized, "image/jpeg")},
            headers={"X-API-Key": "secret-key"},
        )
        assert r_big.status_code == 413

        # Valid JPEG with spaces & traversal attempt stays safely contained
        r_ok = _post(
            "/api/sync/image",
            data={"camera": "Demo Cam 1 - Taipei", "filename": "../../frame_01.jpg"},
            files={"image": ("frame_01.jpg", MINIMAL_JPEG, "image/jpeg")},
            headers={"X-API-Key": "secret-key"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["path"] == "/saved_images/DemoCam1-Taipei/frame_01.jpg"
        saved = images_dir / "DemoCam1-Taipei" / "frame_01.jpg"
        assert saved.is_file()
        assert saved.read_bytes() == MINIMAL_JPEG


# ===== POST /api/cleanup =====

def test_cleanup_skips_demo_directory(tmp_path: Path):
    images_dir = tmp_path / "saved_images"
    demo_dir = images_dir / "demo"
    cam_dir = images_dir / "StationA"
    demo_dir.mkdir(parents=True)
    cam_dir.mkdir(parents=True)
    demo_img = demo_dir / "demo_red.jpg"
    old_img = cam_dir / "old.jpg"
    demo_img.write_bytes(MINIMAL_JPEG)
    old_img.write_bytes(MINIMAL_JPEG)

    old_mtime = time.time() - 48 * 3600
    os.utime(demo_img, (old_mtime, old_mtime))
    os.utime(old_img, (old_mtime, old_mtime))

    with mock.patch.object(server, "SAVED_IMAGES_DIR", images_dir), \
         mock.patch.object(server, "API_KEY", "secret-key"):
        resp = _post("/api/cleanup", data={"max_age_hours": "24"}, headers={"X-API-Key": "secret-key"})

    assert resp.status_code == 200
    assert resp.json()["deleted"] == 1
    assert demo_img.exists()
    assert not old_img.exists()


# ===== GET /api/metrics/{camera} =====

def test_metrics_path_traversal_rejected(tmp_path: Path):
    import pytest
    from fastapi import HTTPException

    metrics_dir = tmp_path / "logs" / "metrics"
    metrics_dir.mkdir(parents=True)
    with mock.patch.object(server, "METRICS_DIR", metrics_dir):
        # Direct helper check covers raw traversal inputs before HTTP URL normalization
        for raw_bad in ("..", "../secrets", "..\\secrets", "a..b", "cam\x00x"):
            with pytest.raises(HTTPException) as exc:
                server._metrics_path(raw_bad)
            assert exc.value.status_code == 400

        # HTTP-level checks: single-segment '..' substring returns 400;
        # encoded slashes or literal '/..' are rejected by router (404) or handler (400)
        assert _get("/api/metrics/a..b").status_code == 400
        for bad in ("..", "..%2fsecrets", "..%5csecrets"):
            assert _get(f"/api/metrics/{bad}").status_code in (400, 404)


def test_metrics_downsampling_preserves_transitions_and_caps_max_points(tmp_path: Path):
    metrics_dir = tmp_path / "logs" / "metrics"
    metrics_dir.mkdir(parents=True)
    csv_path = metrics_dir / "Cam1.csv"
    base = datetime.now() - timedelta(minutes=120)
    lines = ["timestamp,clear_water_prop,muddy_water_prop,debris_flow_prop,large_rock_prop,clear_water_conf,muddy_water_conf,debris_flow_conf,large_rock_conf,alert,yellowReason,redReason"]
    for i in range(50):
        ts = (base + timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S")
        alert = "yellow" if i == 25 else "green"
        lines.append(f"{ts},0.1,0.0,0.0,0.0,0.7,0.0,0.0,0.0,{alert},,")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with mock.patch.object(server, "METRICS_DIR", metrics_dir):
        resp = _get("/api/metrics/Cam1?hours=24&max_points=10")
        assert resp.status_code == 200
        body = resp.json()
        assert body["truncated"] is True
        assert any(p["alert"] == "yellow" for p in body["points"])

        # Very large max_points is clamped safely without error
        resp_big = _get("/api/metrics/Cam1?hours=24&max_points=99999999")
        assert resp_big.status_code == 200


# ===== GET /api/events =====

def test_events_skips_bad_json_and_clamps_tail_bytes(tmp_path: Path):
    events_file = tmp_path / "logs" / "events.jsonl"
    events_file.parent.mkdir(parents=True)
    valid = json.dumps({"ts": "2026-01-15T10:00:00Z", "event": "alert_change", "camera": "Cam1", "prev": "green", "curr": "yellow", "yellowReason": "muddy_dominant"})
    events_file.write_text(f"{{corrupt line\n{valid}\nnot-json\n", encoding="utf-8")

    with mock.patch.object(server, "EVENTS_FILE", events_file):
        resp = _get("/api/events?tail_bytes=999999999")

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["events"]) == 1
    assert data["events"][0]["camera"] == "Cam1"
    assert data["events"][0]["curr"] == "yellow"



def test_cctv_urls_filtered_by_default(monkeypatch):
    monkeypatch.delenv("EXPOSE_CCTV_URLS", raising=False)
    resp = _get("/api/cctv")
    assert resp.status_code == 200
    rows = resp.json()
    assert rows, "demo cctv list should be served"
    for row in rows:
        assert "影像連結網址" not in row
        assert "攝影機名稱" in row


def test_cctv_urls_exposed_only_when_opted_in(monkeypatch):
    monkeypatch.setenv("EXPOSE_CCTV_URLS", "1")
    resp = _get("/cctv.json")
    assert resp.status_code == 200
    assert any("影像連結網址" in row for row in resp.json())


def test_no_cors_allow_all_by_default():
    resp = _get("/api/cctv", headers={"Origin": "https://evil.example"})
    assert resp.headers.get("access-control-allow-origin") != "*"


def test_metrics_stale_cameras_and_read_error_counter(tmp_path: Path):
    now = datetime.now()
    fresh_ts = (now - timedelta(seconds=30)).strftime("%Y-%m-%d %H:%M:%S")
    stale_ts = (now - timedelta(seconds=900)).strftime("%Y-%m-%d %H:%M:%S")

    status_file = tmp_path / "camera_status.json"
    sample = {
        "FreshA": {"alert": "green", "timestamp": fresh_ts},
        "StaleB": {"alert": "yellow", "timestamp": stale_ts},
        "MissingTsC": {"alert": "green"},
        "BadTsD": {"alert": "green", "timestamp": "not-a-timestamp"},
    }
    status_file.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")

    with mock.patch.object(server, "CAMERA_STATUS_FILE", status_file), \
         mock.patch.object(server, "CAMERA_STALE_SECONDS", 300), \
         mock.patch.dict(server.stats, {"status_read_errors": 0}):
        resp = _get("/metrics")
        assert resp.status_code == 200
        text = resp.text
        assert "debris_flow_cameras_total 4" in text
        assert "debris_flow_cameras_stale 3" in text
        assert "debris_flow_status_read_errors_total 0" in text

        # Corrupt JSON increments status_read_errors_total
        status_file.write_text("{broken json", encoding="utf-8")
        resp_corrupt = _get("/metrics")
        assert resp_corrupt.status_code == 200
        assert "debris_flow_status_read_errors_total 1" in resp_corrupt.text

        # Non-dict JSON also increments status_read_errors_total
        status_file.write_text('["not", "a", "dict"]', encoding="utf-8")
        resp_nondict = _get("/metrics")
        assert resp_nondict.status_code == 200
        assert "debris_flow_status_read_errors_total 2" in resp_nondict.text

        # Missing file does NOT increment status_read_errors_total
        status_file.unlink()
        resp_missing = _get("/metrics")
        assert resp_missing.status_code == 200
        assert "debris_flow_status_read_errors_total 2" in resp_missing.text
        assert "debris_flow_cameras_stale 0" in resp_missing.text


def test_alerts_yml_contains_stale_ratio_and_no_data_rules():
    alerts_text = (Path(server.BASE_DIR) / "monitoring" / "alerts.yml").read_text(encoding="utf-8")
    for expected in (
        "alert: DebrisFlowServerDown",
        "alert: DebrisFlowRedAlert",
        "alert: DebrisFlowInferenceStale",
        "alert: DebrisFlowNoInferenceData",
        "alert: DebrisFlowHighStaleRatio",
        "debris_flow_cameras_stale / debris_flow_cameras_total",
        "debris_flow_last_inference_timestamp_seconds == 0",
    ):
        assert expected in alerts_text
