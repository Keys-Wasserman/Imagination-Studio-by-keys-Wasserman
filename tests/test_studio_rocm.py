"""spark/studio_rocm: on a ROCm torch the Qwen vision patch embedding runs as a matmul instead of MIOpen's Conv3d (which
crashed image-start jobs on a Radeon 8060S). The matmul must be the Conv3d's own result; comfy.sh installs the node only
on a ROCm torch."""
import importlib.util
import re
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parent.parent
SCRIPT = (ROOT / "spark/comfy.sh").read_text()


def load():
    spec = importlib.util.spec_from_file_location("studio_rocm_under_test", ROOT / "spark/studio_rocm/__init__.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # apply() runs; without ComfyUI importable it patches nothing
    return mod


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-5), (torch.float64, 1e-12)])
@pytest.mark.parametrize("bias", [True, False])
def test_the_matmul_is_the_conv3d(dtype, tol, bias):
    mod = load()
    torch.manual_seed(0)
    c, t, p, e = 3, 2, 16, 1152  # Qwen3.5 / MiniMax H3's vision tower
    conv = torch.nn.Conv3d(c, e, (t, p, p), stride=(t, p, p), bias=bias).to(dtype)
    x = torch.randn(257 * c * t * p * p, dtype=dtype)  # ComfyUI hands the patches over flat
    want = conv(x.view(-1, c, t, p, p)).view(-1, e)
    got = mod.patch_embed_linear(x, conv.weight, conv.bias, c, t, p, e)
    assert got.shape == want.shape == (257, e)
    assert torch.allclose(got, want, rtol=tol, atol=tol), (got - want).abs().max()


def test_small_shapes_too():
    mod = load()
    conv = torch.nn.Conv3d(3, 8, (2, 4, 4), stride=(2, 4, 4)).double()
    x = torch.randn(5, 3, 2, 4, 4, dtype=torch.float64)
    assert torch.allclose(mod.patch_embed_linear(x, conv.weight, conv.bias, 3, 2, 4, 8), conv(x).view(-1, 8))


def test_nothing_is_patched_off_rocm_or_when_turned_off(monkeypatch):
    mod = load()
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert mod.apply() == []
    monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
    monkeypatch.setenv("STUDIO_ROCM_FIXES", "0")
    assert mod.apply() == []


def test_the_patch_replaces_forward_on_rocm(monkeypatch):
    """A stand-in comfy package with the class and the ops it calls: forward becomes the matmul, keeps working, and a
    second apply() does not wrap twice."""
    import sys
    import types
    mod = load()
    ops = types.ModuleType("comfy.ops")
    ops.run_every_op = lambda: None

    class Ctx:
        def __init__(self, s, x, offloadable=True):
            self.s, self.x = s, x

        def __enter__(self):
            return self.s.weight.to(self.x.dtype), self.s.bias.to(self.x.dtype)

        def __exit__(self, *a):
            return None
    ops.CastBiasWeightContext = Ctx

    class PatchEmbed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_channels, self.temporal_patch_size, self.patch_size, self.embed_dim = 3, 2, 4, 8
            self.proj = torch.nn.Conv3d(3, 8, (2, 4, 4), stride=(2, 4, 4)).half()
            self.proj.comfy_cast_weights, self.proj.weight_function, self.proj.bias_function = True, [], []

        def forward(self, x):
            x = x.view(-1, 3, 2, 4, 4)
            return torch.nn.functional.conv3d(x, self.proj.weight.to(x.dtype), self.proj.bias.to(x.dtype),
                                              stride=(2, 4, 4)).view(-1, 8)
    comfy = types.ModuleType("comfy")
    te = types.ModuleType("comfy.text_encoders")
    q35 = types.ModuleType("comfy.text_encoders.qwen35")
    q35.Qwen35VisionPatchEmbed = PatchEmbed
    comfy.ops, comfy.text_encoders, te.qwen35 = ops, te, q35
    for name, m in (("comfy", comfy), ("comfy.ops", ops), ("comfy.text_encoders", te), ("comfy.text_encoders.qwen35", q35)):
        monkeypatch.setitem(sys.modules, name, m)
    monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
    monkeypatch.delenv("STUDIO_ROCM_FIXES", raising=False)
    one = PatchEmbed()
    x = torch.randn(6 * 96)
    want = one(x)
    assert mod.apply() == ["Qwen35VisionPatchEmbed"]  # qwen_vl is absent from the stand-in: skipped, not an error
    assert PatchEmbed.forward is not PatchEmbed._studio_rocm_conv3d_forward
    assert torch.allclose(one(x), want, atol=1e-5)
    assert mod.apply() == ["Qwen35VisionPatchEmbed"] and PatchEmbed._studio_rocm_conv3d_forward.__name__ == "forward"
    assert not getattr(PatchEmbed._studio_rocm_conv3d_forward, "_studio_rocm", False)


def install(tmp_path, hip: bool) -> bool:
    """Run comfy.sh's probe and studio_rocm block against a stand-in venv and ComfyUI."""
    probe = re.search(r'    ROCM=0\n.*?ROCM=1; fi\n', SCRIPT, re.S).group(0)
    block = re.search(r'    NODE="\$PREFIX/ComfyUI/custom_nodes/studio_rocm"\n.*?\n    fi\n', SCRIPT, re.S).group(0)
    python = tmp_path / "venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f"#!/bin/sh\nexit {0 if hip else 1}\n")
    python.chmod(0o755)
    (tmp_path / "ComfyUI/custom_nodes").mkdir(parents=True)
    done = subprocess.run(["bash", "-c", probe + block], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PREFIX": str(tmp_path), "HERE": str(ROOT / "spark")})
    assert done.returncode == 0, done.stderr
    return (tmp_path / "ComfyUI/custom_nodes/studio_rocm/__init__.py").exists()


def test_comfy_sh_installs_the_node_on_rocm_only(tmp_path):
    assert install(tmp_path / "rocm", hip=True)
    node = (tmp_path / "rocm/ComfyUI/custom_nodes/studio_rocm/__init__.py").read_text()
    assert node == (ROOT / "spark/studio_rocm/__init__.py").read_text()
    assert not install(tmp_path / "cuda", hip=False)
