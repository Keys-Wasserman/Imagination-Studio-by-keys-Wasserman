"""Blockout beside the Studio (app/blockout.py): its exports are found in its own folder layout and taken in through
the Import tab's reader, and it is only started or asked about from this computer. Every sample is synthetic."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("STUDIO_HOME", str(Path(tempfile.mkdtemp()) / "TensorFoldStudio"))
os.environ.setdefault("STUDIO_GPU_LOCK", str(Path(tempfile.mkdtemp()) / "studio-gpu.lock.d"))
sys.path.insert(0, str(ROOT / "app"))
import blockout  # noqa: E402
import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(server.app)
META = {"generator": {"app": "Blockout", "schema": 1}, "profile": {"id": "seedance-2", "name": "Seedance 2.0"},
        "shot": {"name": "1A", "duration": 10.5, "fps": 24, "aspect": "16:9", "sensor": "fullFrame", "rig": "crane"},
        "cameraMarks": [{"index": 1, "time": 2, "focalLength": 35}],
        "subjects": [{"name": "THIEF", "asset": "person.man", "marks": [{"index": 1, "time": 0, "gait": "walk"}]}],
        "warnings": []}


def export(project: Path, scene: str, shot: str, stamp: str, when: float) -> Path:
    """One shot export in Blockout's layout: <project>.blockout/exports/<scene>/Shot-<shot>/export-<stamp>/."""
    folder = project / "exports" / scene / f"Shot-{shot}" / f"export-{stamp}"
    (folder / "stills").mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({**META, "shot": {**META["shot"], "name": shot}}))
    (folder / "prompt.txt").write_text("A thief crosses the yard at night.\n")
    (folder / f"{shot}_reference.mp4").write_bytes(b"\0" * 64)
    (folder / "stills" / f"{shot}_first.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    for path in [folder, *folder.rglob("*")]:
        os.utime(path, (when, when))
    return folder


def test_the_newest_export_is_found_in_blockouts_own_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("BLOCKOUT_PROJECTS", str(tmp_path))
    now = time.time()
    older = export(tmp_path / "films" / "Heist.blockout", "Scene-1", "1A", "2026-12-01-10-00-00", now - 3600)
    newer = export(tmp_path / "films" / "Heist.blockout", "Scene-2", "2B", "2026-12-01-11-00-00", now)
    export(tmp_path / ".hidden" / "Old.blockout", "Scene-1", "9Z", "2026-12-01-12-00-00", now + 60)  # never looked in
    found = blockout.exports()
    assert [one["folder"] for one in found] == [str(newer), str(older)]
    assert found[0] | {"modified": 0} == {"folder": str(newer), "project": "Heist", "scene": "Scene-2", "shot": "2B", "modified": 0}


def test_the_latest_export_is_taken_in_as_a_dropped_zip_would_be(tmp_path, monkeypatch):
    monkeypatch.setenv("BLOCKOUT_PROJECTS", str(tmp_path))
    export(tmp_path / "Heist.blockout", "Scene-1", "1A", "2026-12-01-10-00-00", time.time())
    got = client.post("/api/suite/blockout/latest", json={})
    assert got.status_code == 200, got.text
    found = got.json()
    assert found["app"] == "blockout" and found["motion"] is True
    one = found["shots"][0]
    assert one["seconds"] == 10.5 and one["reference_video"].endswith("1A_reference.mp4")
    assert one["image"].endswith("stills/1A_first.png") and (server.HOME / one["image"]).is_file()
    assert any(m["id"] == found["id"] for m in client.get("/api/suite/imports").json())


def test_no_export_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("BLOCKOUT_PROJECTS", str(tmp_path))
    got = client.post("/api/suite/blockout/latest", json={})
    body = got.json()
    assert got.status_code == 404 and "Deliver" in (body.get("detail") or body.get("error") or "")
    named = client.post("/api/suite/blockout/latest", json={"folder": str(tmp_path / "elsewhere")})
    assert named.status_code == 404   # only a folder from its own list, never a path sent to it


def test_blockout_not_installed_says_how(tmp_path, monkeypatch):
    monkeypatch.setenv("BLOCKOUT_DIR", str(tmp_path / "none"))
    monkeypatch.setenv("BLOCKOUT_PROJECTS", str(tmp_path))
    state = client.get("/api/suite/blockout").json()
    assert state["installed"] is False and "setup-blockout.sh" in state["why"]
    opened = client.post("/api/suite/blockout/open", json={}).json()
    assert opened["started"] is False and "setup-blockout.sh" in opened["why"]


def test_it_is_asked_about_and_started_only_from_this_computer(monkeypatch, tmp_path):
    monkeypatch.setenv("BLOCKOUT_PROJECTS", str(tmp_path))
    away = TestClient(server.app, base_url="http://192.168.1.10:7870")
    assert away.get("/api/suite/blockout").status_code in (401, 403)
    assert away.post("/api/suite/blockout/open", json={}).status_code in (401, 403)
    # a form post from another site cannot start it either
    assert client.post("/api/suite/blockout/open", data={"x": "1"}).status_code == 415
