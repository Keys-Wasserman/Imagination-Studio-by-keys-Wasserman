"""On Linux with a ROCm build of torch in the studio venv, the ComfyUI music route names the AMD GPU and uses the
ROCm measurement for its estimate; a CUDA torch keeps the Spark's label and rate."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import music  # noqa: E402


def torch_file(prefix: Path, hip: str) -> None:
    folder = prefix / "venv/lib/python3.12/site-packages/torch"
    folder.mkdir(parents=True)
    (folder / "version.py").write_text(f"cuda: Optional[str] = None\nhip: Optional[str] = {hip}\n")


def test_rocm_torch_found(tmp_path):
    torch_file(tmp_path, "'7.2.53211'")
    assert music.rocm_torch(tmp_path)


def test_cuda_torch_not_rocm(tmp_path):
    torch_file(tmp_path, "None")
    assert not music.rocm_torch(tmp_path)


def test_no_torch(tmp_path):
    assert not music.rocm_torch(tmp_path)


def test_comfy_label_on_rocm(monkeypatch):
    monkeypatch.setattr(music, "SPARK", True)
    monkeypatch.setattr(music, "WINCUDA", False)
    monkeypatch.setattr(music, "rocm_torch", lambda prefix=None: True)
    one = music.Comfy()
    assert one.label == "ComfyUI · AMD GPU (ROCm)" and one.RTF == 9.4
    monkeypatch.setattr(music, "rocm_torch", lambda prefix=None: False)
    two = music.Comfy()
    assert two.label == "ComfyUI · DGX Spark (CUDA)" and two.RTF == 4.4
