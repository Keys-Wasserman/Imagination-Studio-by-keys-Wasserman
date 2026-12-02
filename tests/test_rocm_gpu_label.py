"""An AMD GPU on a ROCm torch has no nvidia-smi: the machine banner names it from rocminfo instead of falling back to
the DGX Spark banner, and does not start with "CUDA · " (so the page keeps its unified-memory face)."""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("STUDIO_HOME", str(Path(tempfile.mkdtemp()) / "TensorFoldStudio"))
os.environ.setdefault("STUDIO_GPU_LOCK", str(Path(tempfile.mkdtemp()) / "studio-gpu.lock.d"))
sys.path.insert(0, str(ROOT / "app"))
import server  # noqa: E402

ROCMINFO = """\
*******
Agent 1
*******
  Name:                    AMD RYZEN AI MAX+ 395 w/ Radeon 8060S
  Marketing Name:          AMD RYZEN AI MAX+ 395 w/ Radeon 8060S
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1151
  Marketing Name:          AMD Radeon 8060S Graphics
  Device Type:             GPU
*******
Agent 3
*******
  Name:                    aie2p
  Marketing Name:          NPU Strix Halo
  Device Type:             DSP
"""


def fake_run(rocminfo_out=ROCMINFO):
    def run(cmd, **options):
        if "nvidia-smi" in " ".join(str(part) for part in cmd):
            raise FileNotFoundError("nvidia-smi")
        return SimpleNamespace(stdout=rocminfo_out)
    return run


def reset(monkeypatch, rocminfo_out=ROCMINFO):
    monkeypatch.setattr(server, "AMD_NAME", [])
    monkeypatch.setattr(server, "GPU_NAME", [])
    monkeypatch.setattr(server.shutil, "which", lambda name: "/opt/rocm/bin/rocminfo" if name == "rocminfo" else None)
    monkeypatch.setattr(server.subprocess, "run", fake_run(rocminfo_out))


def test_the_gpu_agent_is_named_not_the_cpu_or_the_npu(monkeypatch):
    reset(monkeypatch)
    assert server.amd_gpu_name() == "AMD Radeon 8060S Graphics"


def test_no_rocminfo_means_no_name(monkeypatch):
    reset(monkeypatch)
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    monkeypatch.setattr(server.os.path, "exists", lambda path: False)
    assert server.amd_gpu_name() == ""


def test_a_machine_without_nvidia_smi_but_with_an_amd_gpu_is_a_rocm_machine(monkeypatch):
    reset(monkeypatch)
    monkeypatch.setattr(server, "SPARK", True)
    monkeypatch.setattr(server, "WINDOWS", False)
    monkeypatch.setattr(server, "WIN32", False)
    platform, label = server.machine()
    assert platform == "spark"
    assert label == "ROCM · AMD RADEON 8060S GRAPHICS · H3-ROCM"
    assert not label.startswith("CUDA · ")


def test_without_either_tool_the_old_fallback_banner_stays(monkeypatch):
    reset(monkeypatch, rocminfo_out="")
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    monkeypatch.setattr(server.os.path, "exists", lambda path: False)
    monkeypatch.setattr(server, "SPARK", True)
    monkeypatch.setattr(server, "WINDOWS", False)
    monkeypatch.setattr(server, "WIN32", False)
    assert server.machine() == ("spark", "DGX SPARK · CUDA · H3-CUDA")


def test_a_busy_nvidia_driver_is_not_mistaken_for_an_amd_machine(monkeypatch):
    reset(monkeypatch)

    def run(cmd, **options):
        if "nvidia-smi" in " ".join(str(part) for part in cmd):
            raise server.subprocess.TimeoutExpired(cmd, 5)
        return SimpleNamespace(stdout=ROCMINFO)
    monkeypatch.setattr(server.subprocess, "run", run)
    monkeypatch.setattr(server, "SPARK", True)
    monkeypatch.setattr(server, "WINDOWS", False)
    monkeypatch.setattr(server, "WIN32", False)
    assert server.machine() == ("spark", "DGX SPARK · CUDA · H3-CUDA")
