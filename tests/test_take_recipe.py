"""A finished clip's line in sparks/takes.jsonl keeps its whole recipe, so Remake in the Library loads it into Create."""

import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import sparks


def test_a_take_keeps_its_whole_prompt_and_references(tmp_path):
    hub = sparks.Hub(tmp_path, tmp_path, True, {}, [], threading.Lock(), threading.Event(), lambda: {},
                     lambda p: Path(p), lambda job, worker: None, enabled=False)
    prompt = "subject_definitions:\n" + "a long prompt " * 100
    params = {"prompt": prompt, "preset": "small", "seconds": 15, "steps": 8, "seed": 7,
              "references": ["uploads/a.png", "uploads/b.png"], "ref_turbo": False, "output": "renders/x.mp4"}
    hub.record({"kind": "video", "id": "1125-030221-ff0679", "outputs": ["renders/x.mp4"], "params": params,
                "title": "The Ditch", "started": 1.0})
    take = hub.takes()["renders/x.mp4"]
    assert take["recipe"]["prompt"] == prompt                 # uncut, unlike the 500-character summary
    assert take["recipe"]["references"] == ["uploads/a.png", "uploads/b.png"]
    assert take["recipe"]["seed"] == 7 and take["recipe"]["steps"] == 8
    assert "output" not in take["recipe"]   # only what Create sets
