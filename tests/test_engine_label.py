"""The engine a job's log names follows the studio venv's torch: rocm on a ROCm build (an AMD GPU), cuda otherwise, mps
on a Mac. Read from torch/version.py, never by importing torch."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "spark"))
sys.path.insert(0, str(ROOT / "app"))
import spark_generate as sg  # noqa: E402


def torch_file(prefix: Path, hip: str) -> None:
    folder = prefix / "venv/lib/python3.12/site-packages/torch"
    folder.mkdir(parents=True)
    (folder / "version.py").write_text(f"__version__ = '2.14.1'\ncuda: Optional[str] = None\nhip: Optional[str] = {hip}\n")


def test_a_rocm_torch_is_found(tmp_path):
    torch_file(tmp_path, "'7.2.53211'")
    assert sg.rocm_torch(tmp_path)


def test_a_cuda_torch_or_none_is_not(tmp_path):
    torch_file(tmp_path / "cuda", "None")
    assert not sg.rocm_torch(tmp_path / "cuda")
    assert not sg.rocm_torch(tmp_path / "none")


def test_no_log_line_names_cuda_by_hand():
    text = (ROOT / "spark/spark_generate.py").read_text() + (ROOT / "spark/spark_swap.py").read_text()
    assert "engine: cuda" not in text and '"engine": "cuda"' not in text


def test_the_label_matches_this_machine():
    expected = "mps" if sg.MAC else ("rocm" if not sg.WINDOWS and sg.rocm_torch() else "cuda")
    assert sg.ENGINE == expected
