"""FastH3's attention on an AMD GPU: sparse 0.8 at every size (what it was trained with, and what the Spark's engine
runs), so a 480p draft that starts from text is not darker than its keeper. Elsewhere the size rule stays."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "spark"))
sys.path.insert(0, str(ROOT / "app"))
import spark_generate as sg  # noqa: E402


def args(width=1120, height=480, sparsity=None, engine="comfy"):
    return SimpleNamespace(width=width, height=height, sparsity=sparsity, engine=engine)


def test_a_rocm_draft_is_sparse(monkeypatch):
    monkeypatch.setattr(sg, "rocm_torch", lambda prefix=None: True)
    assert sg.default_sparsity(args(), False) == 0.8
    assert sg.default_sparsity(args(1536, 672), False) == 0.8
    assert sg.default_sparsity(args(sparsity=0.0), False) == 0.0  # asked for: kept
    assert sg.default_sparsity(args(), True) == 0.0  # a LoRA keeps the size rule


def test_elsewhere_the_size_rule_stays(monkeypatch):
    monkeypatch.setattr(sg, "rocm_torch", lambda prefix=None: False)
    assert sg.default_sparsity(args(), False) == 0.0
    assert sg.default_sparsity(args(1536, 672), False) == 0.8
    assert sg.default_sparsity(args(engine="tensorfold"), False) == 0.8
