"""A crashed ComfyUI server's log is kept: comfy.sh start rotates the last run's log to comfy.log.1 (up to
STUDIO_COMFY_LOGS of them) instead of truncating it, and a render the server died under copies the log aside at once
(comfy-crash-<time>.log) and puts the fault's first lines in the job's log."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "spark"))
sys.path.insert(0, str(ROOT / "app"))
SCRIPT = (ROOT / "spark/comfy.sh").read_text()


def rotate(tmp_path, keep=None):
    block = re.search(r'    KEEP="\$\{STUDIO_COMFY_LOGS:-5\}"\n.*?\n    fi\n', SCRIPT, re.S)
    assert block, "comfy.sh start no longer rotates its log"
    env = {"PATH": "/usr/bin:/bin", "COMFY_LOG": str(tmp_path / "comfy.log")}
    if keep is not None:
        env["STUDIO_COMFY_LOGS"] = str(keep)
    done = subprocess.run(["bash", "-euo", "pipefail", "-c", block.group(0)], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr


def test_the_start_rotates_before_it_writes_the_new_log():
    start = SCRIPT[SCRIPT.index("  start)"):]
    assert start.index('KEEP="${STUDIO_COMFY_LOGS:-5}"') < start.index('nohup setsid bash "$0" run > "$COMFY_LOG"')


def test_the_last_five_runs_are_kept(tmp_path):
    for run in range(1, 9):
        (tmp_path / "comfy.log").write_text(f"run {run}\n")
        rotate(tmp_path)
    assert not (tmp_path / "comfy.log").exists()
    assert [(tmp_path / f"comfy.log.{i}").read_text() for i in range(1, 6)] == [f"run {r}\n" for r in (8, 7, 6, 5, 4)]
    assert not (tmp_path / "comfy.log.6").exists()


def test_an_empty_log_is_not_rotated_and_zero_keeps_the_old_behaviour(tmp_path):
    (tmp_path / "comfy.log").write_text("")
    rotate(tmp_path)
    assert not (tmp_path / "comfy.log.1").exists()
    (tmp_path / "comfy.log").write_text("x")
    rotate(tmp_path, keep=0)
    assert not (tmp_path / "comfy.log.1").exists()
    rotate(tmp_path, keep="junk")  # not a number: the default
    assert (tmp_path / "comfy.log.1").read_text() == "x"


CRASH = """[INFO] got prompt
Fatal Python error: Segmentation fault

Thread 0x00007f (most recent call first):
  File "/x/torch/nn/modules/conv.py", line 730 in _conv_forward
  File "/x/ComfyUI/comfy/ops.py", line 644 in _conv_forward
  File "/x/ComfyUI/comfy/text_encoders/qwen35.py", line 481 in forward
"""


def test_a_crash_keeps_the_log_and_names_the_fault(tmp_path, monkeypatch, capsys):
    import spark_generate as sg
    monkeypatch.setattr(sg, "PREFIX", tmp_path)
    monkeypatch.delenv("SPARK_COMFY_PORT", raising=False)
    sg.side("log").write_text(CRASH)
    kept = sg.keep_crash_log(now=1796237747.0)
    assert kept.parent == tmp_path and re.fullmatch(r"comfy-crash-\d{8}-\d{6}\.log", kept.name)
    assert kept.read_text() == CRASH
    out = capsys.readouterr().out
    assert "the ComfyUI server crashed: Fatal Python error: Segmentation fault" in out
    assert "qwen35.py\", line 481 in forward" in out


def test_crash_copies_are_bounded(tmp_path, monkeypatch):
    import spark_generate as sg
    monkeypatch.setattr(sg, "PREFIX", tmp_path)
    monkeypatch.delenv("SPARK_COMFY_PORT", raising=False)
    monkeypatch.setenv("STUDIO_COMFY_CRASH_LOGS", "3")
    sg.side("log").write_text("[INFO] got prompt\n")
    for i in range(6):
        sg.keep_crash_log(now=1796237747.0 + 60 * i)
    assert len(list(tmp_path.glob("comfy-crash-*.log"))) == 3


def test_no_log_no_copy(tmp_path, monkeypatch):
    import spark_generate as sg
    monkeypatch.setattr(sg, "PREFIX", tmp_path)
    assert sg.keep_crash_log() is None


GUARD = """[INFO] got prompt
[tensorfold] memory floor: 29732 MB available and falling by 26701 MB a second, which is under 4146 MB within a second (the floor is 12440 MB): stopping ComfyUI
"""


def test_a_memory_guard_stop_is_kept_as_a_guard_copy_not_a_crash(tmp_path, monkeypatch):
    import spark_generate as sg
    monkeypatch.setattr(sg, "PREFIX", tmp_path)
    monkeypatch.delenv("SPARK_COMFY_PORT", raising=False)
    sg.side("log").write_text(GUARD)
    why = sg.stopped()
    assert "protect the machine" in why
    assert sg.copy_kind(why) == "guard"
    kept = sg.keep_crash_log(now=1796237747.0, kind=sg.copy_kind(why))
    assert re.fullmatch(r"comfy-guard-\d{8}-\d{6}\.log", kept.name)
    assert kept.read_text() == GUARD
    assert not list(tmp_path.glob("comfy-crash-*.log"))


def test_a_fault_is_still_a_crash_copy(tmp_path, monkeypatch):
    import spark_generate as sg
    monkeypatch.setattr(sg, "PREFIX", tmp_path)
    monkeypatch.delenv("SPARK_COMFY_PORT", raising=False)
    sg.side("log").write_text(CRASH)
    assert sg.copy_kind(sg.stopped()) == "crash"
    kept = sg.keep_crash_log(now=1796237747.0)
    assert re.fullmatch(r"comfy-crash-\d{8}-\d{6}\.log", kept.name)


def test_guard_copies_do_not_evict_crash_copies(tmp_path, monkeypatch):
    import spark_generate as sg
    monkeypatch.setattr(sg, "PREFIX", tmp_path)
    monkeypatch.delenv("SPARK_COMFY_PORT", raising=False)
    monkeypatch.setenv("STUDIO_COMFY_CRASH_LOGS", "2")
    sg.side("log").write_text("log\n")
    for i in range(3):
        sg.keep_crash_log(now=1796237747.0 + 60 * i, kind="crash")
        sg.keep_crash_log(now=1796237747.0 + 60 * i, kind="guard")
    assert len(list(tmp_path.glob("comfy-crash-*.log"))) == 2
    assert len(list(tmp_path.glob("comfy-guard-*.log"))) == 2
