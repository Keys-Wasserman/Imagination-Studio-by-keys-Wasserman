"""spark/comfy.sh picks ComfyUI's attention flag by the torch in the venv: --use-ck-attention is a CUDA kernel, so a ROCm
build of torch (torch.version.hip set) gets PyTorch's own attention instead. SPARK_COMFY_ARGS still wins."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = (ROOT / "spark/comfy.sh").read_text()


def default_args(tmp_path, hip: bool) -> str:
    """Run the script's own DEFAULT_ARGS lines against a stand-in venv python that answers the torch probe."""
    block = re.search(r'    DEFAULT_ARGS="--use-ck-attention"\n.*?\n    fi\n', SCRIPT, re.S)
    assert block, "comfy.sh no longer sets DEFAULT_ARGS"
    python = tmp_path / "venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f"#!/bin/sh\nexit {0 if hip else 1}\n")
    python.chmod(0o755)
    done = subprocess.run(["bash", "-c", block.group(0) + '\necho "$DEFAULT_ARGS"'], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PREFIX": str(tmp_path)})
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_a_cuda_torch_keeps_the_ck_attention_default(tmp_path):
    assert default_args(tmp_path, hip=False) == "--use-ck-attention"


def test_a_rocm_torch_gets_pytorch_cross_attention(tmp_path):
    assert default_args(tmp_path, hip=True) == "--use-pytorch-cross-attention"


def test_the_flags_still_come_from_spark_comfy_args_first():
    assert SCRIPT.count("${SPARK_COMFY_ARGS:-$DEFAULT_ARGS}") == 2
    assert "${SPARK_COMFY_ARGS:---use-ck-attention}" not in SCRIPT
