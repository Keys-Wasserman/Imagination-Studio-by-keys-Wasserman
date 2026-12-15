"""Voice on an AMD GPU (Linux, a ROCm torch in the studio venv): the ROCm engine is the default there, it is looked
for where the CUDA engine is, it runs spark/drama3_rocm.py in the studio venv, and it says what is missing."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import voice  # noqa: E402

SPARK = Path(__file__).resolve().parent.parent / "spark"


def venv(prefix: Path, hip: str = "'7.2.53211'") -> None:
    folder = prefix / "venv/lib/python3.12/site-packages/torch"
    folder.mkdir(parents=True)
    (folder / "version.py").write_text(f"cuda: Optional[str] = None\nhip: Optional[str] = {hip}\n")
    python = prefix / "venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)


def checkpoint(folder: Path, codec: bool = True) -> None:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "model.safetensors.index.json").write_text("{}")
    if codec:
        (folder / "codec.pth").write_bytes(b"x")


@pytest.fixture
def linux(monkeypatch, tmp_path):
    monkeypatch.setattr(voice, "SPARK", True)
    monkeypatch.setattr(voice, "WINCUDA", False)
    monkeypatch.setattr(voice.sys, "platform", "linux")
    monkeypatch.setattr(voice, "_backend", None)
    monkeypatch.setattr(voice, "discover", None)
    monkeypatch.setattr(voice, "mem_available_gb", lambda: 100.0)
    for name in ("DRAMA3_BACKEND", "DRAMA3_CUDA_BIN", "DRAMA3_ROCM_PYTHON"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PREFIX", str(tmp_path / "prefix"))
    monkeypatch.setenv("DRAMA3_CUDA_MODEL", str(tmp_path / "drama-3"))
    return tmp_path


def test_rocm_is_the_default_on_a_rocm_torch(linux, monkeypatch):
    monkeypatch.setattr(voice, "rocm_torch", lambda prefix=None: True)
    assert voice.default_backend() == "rocm"
    assert isinstance(voice.backend(), voice.Rocm)


def test_cuda_stays_the_default_without_rocm(linux, monkeypatch):
    monkeypatch.setattr(voice, "rocm_torch", lambda prefix=None: False)
    assert voice.default_backend() == "cuda"


def test_a_named_cuda_engine_or_backend_wins(linux, monkeypatch):
    monkeypatch.setattr(voice, "rocm_torch", lambda prefix=None: True)
    monkeypatch.setenv("DRAMA3_CUDA_BIN", "/opt/drama3-generate")
    assert voice.default_backend() == "cuda"
    monkeypatch.delenv("DRAMA3_CUDA_BIN")
    monkeypatch.setenv("DRAMA3_BACKEND", "cuda")
    assert voice.backend().name == "cuda"


def test_mac_keeps_mlx(monkeypatch):
    monkeypatch.setattr(voice, "SPARK", False)
    assert voice.default_backend() == "mlx"


def test_ready_and_command(linux):
    venv(linux / "prefix")
    checkpoint(linux / "drama-3")
    one = voice.Rocm()
    assert one.look() == ""
    assert one.name == "rocm" and one.label == "PyTorch ROCm · AMD GPU"
    assert one.argv() == [str(linux / "prefix/venv/bin/python"), "-I", str(SPARK / "drama3_rocm.py"),
                          "--model", str(linux / "drama-3"), "--serve", "1"]
    assert (SPARK / "drama3_rocm.py").is_file() and (SPARK / "drama3_rocm_fast.py").is_file()
    assert one.checks is False and one.serving()  # the app checks the words, and the server protocol is used


def test_says_what_is_missing(linux):
    one = voice.Rocm()
    assert "No Python" in one.look()
    venv(linux / "prefix", hip="None")
    assert "no ROCm build of torch" in voice.Rocm().look()


def test_missing_checkpoint_and_codec(linux):
    venv(linux / "prefix")
    assert "No Drama 3 checkpoint" in voice.Rocm().look()
    checkpoint(linux / "drama-3", codec=False)
    assert "No codec.pth" in voice.Rocm().look()


def test_memory(linux, monkeypatch):
    venv(linux / "prefix")
    checkpoint(linux / "drama-3")
    monkeypatch.setattr(voice, "mem_available_gb", lambda: 20.0)
    monkeypatch.setattr(voice, "comfy_up", lambda port=None: False)
    assert "needs about" in voice.Rocm().look()


def test_engine_prompt_rows():
    """The engine's prompt builder (TensorFold's prompt.py layout) with a stand-in tokenizer."""
    sys.path.insert(0, str(SPARK))
    import numpy as np
    import drama3_rocm as engine

    class Tok:
        def encode(self, text):
            return type("E", (), {"ids": [len(text)]})()

    rows = engine.build_rows("Hello.", [("Hi.", np.array([[5, 6]] + [[1, 2]] * 9))], Tok(), 100)
    assert rows.shape[1] == 11
    reference = rows[(rows[:, 0] >= 100)]
    assert reference[:, 0].tolist() == [105, 106] and reference[:, 1].tolist() == [5, 6]
    with pytest.raises(ValueError):
        engine.build_rows("<|im_start|> no", [], Tok(), 100)
    assert engine.turns_on_lines("<|speaker:0|> A. <|speaker:1|> B.") == "<|speaker:0|> A.\n<|speaker:1|> B."
    assert engine.spoken_chars("<|speaker:0|> [sighs] Hi there") == 8


def test_stop_rule():
    sys.path.insert(0, str(SPARK))
    import drama3_rocm as engine

    rule = engine.StopRule(min_frames=10)
    assert not rule(5, 0.5)  # before the floor: not a candidate
    assert not rule(12, 0.2) and rule.hold_from == 11
    assert not rule(75, 0.0) and rule(76, 0.0) and rule.cut_frames == 25


def test_a_take_keeps_the_engines_peak_memory(linux, monkeypatch, tmp_path):
    """The engine's peak_memory_gb (largest of the parts) reaches the take, as its frames and timings do."""
    one = voice.Rocm()
    monkeypatch.setattr(one, "start", lambda job: True)
    monkeypatch.setattr(one, "unstalled", lambda job, request, out, answer, index: answer)
    peaks = iter([40.5, 41.25])
    monkeypatch.setattr(one, "ask", lambda job, request, timeout: {"frames": 100, "audio_s": 4.65, "fps": 21.5, "eos": True,
                                                                     "total_ms": 4700, "peak_memory_gb": next(peaks)})
    monkeypatch.setattr(voice, "join_wavs", lambda files, wav, gap: None)
    text = " ".join(["Five more words are here."] * (voice.Rocm.CHUNK_WORDS // 5 + 2))
    measured = one.make({"id": "t"}, text, tmp_path / "take.wav", None, 1, {"temperature": 1.0, "top_k": 30, "top_p": 0.9}, live=False)
    assert measured["chunks"] == 2 and measured["peak_memory_gb"] == 41.25
