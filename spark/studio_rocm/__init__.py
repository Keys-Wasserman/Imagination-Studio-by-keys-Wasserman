"""ROCm-only fixes the Studio applies to its ComfyUI. spark/comfy.sh copies this node in when the venv's torch is a ROCm
build (torch.version.hip set); on any other torch it does nothing. It adds no nodes. STUDIO_ROCM_FIXES=0 turns it off.

The Qwen vision patch embedding (Qwen35VisionPatchEmbed, which MiniMax H3 uses to read an image-start frame, and
VisionPatchEmbed in qwen_vl) is a Conv3d whose kernel equals its stride, without padding or dilation: every output is
one patch's 3x2x16x16 values times the weight, plus the bias. On a Radeon 8060S (gfx1151, ROCm 7.2, torch 2.14.1) that
Conv3d goes to MIOpen in fp32 (ComfyUI casts the fp16 weight to the image's dtype), and the server died there with a
SIGSEGV in about half the image-start jobs, 4-9 s after the prompt. The same sum as a matrix product (F.linear on the
flattened patches, which is rocBLAS/hipBLASLt, not MIOpen) gives the same result to float rounding (tests/
test_studio_rocm.py checks it against Conv3d on the CPU) and never reaches MIOpen.
"""
import logging
import os

import torch
import torch.nn.functional as F

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
PATCHED = []


def patch_embed_linear(x, weight, bias, in_channels, temporal_patch_size, patch_size, embed_dim):
    """Conv3d(in_channels, embed_dim, kernel=stride=(t, p, p)) over x viewed as (-1, in_channels, t, p, p), as a matmul:
    the weight (embed_dim, in_channels, t, p, p) flattened to (embed_dim, in_channels*t*p*p) in the same C-order."""
    k = in_channels * temporal_patch_size * patch_size * patch_size
    out = F.linear(x.reshape(-1, k), weight.reshape(embed_dim, k), bias)
    return out.view(-1, embed_dim)


def make_forward():
    import comfy.ops

    def forward(self, x):
        proj = self.proj
        comfy.ops.run_every_op()
        args = (self.in_channels, self.temporal_patch_size, self.patch_size, self.embed_dim)
        if getattr(proj, "comfy_cast_weights", False) or len(getattr(proj, "weight_function", [])) > 0 \
                or len(getattr(proj, "bias_function", [])) > 0:
            with comfy.ops.CastBiasWeightContext(proj, x, offloadable=True) as (weight, bias):
                return patch_embed_linear(x, weight, bias, *args)
        return patch_embed_linear(x, proj.weight, proj.bias, *args)

    return forward


def apply():
    """Patch the classes in place (instances already built pick it up too). Returns the names patched."""
    if os.environ.get("STUDIO_ROCM_FIXES", "1") == "0" or not getattr(torch.version, "hip", None):
        return []
    import importlib
    try:
        forward = make_forward()
    except ImportError:  # not inside ComfyUI
        return []
    done = []
    for module, name in (("comfy.text_encoders.qwen35", "Qwen35VisionPatchEmbed"),
                         ("comfy.text_encoders.qwen_vl", "VisionPatchEmbed")):
        try:
            cls = getattr(importlib.import_module(module), name)
        except Exception as error:  # an older or newer ComfyUI without the class: nothing to do
            logging.info("[studio_rocm] %s.%s not patched: %s", module, name, error)
            continue
        if getattr(cls.forward, "_studio_rocm", False):
            done.append(name)
            continue
        cls._studio_rocm_conv3d_forward = cls.forward
        cls.forward = forward
        cls.forward._studio_rocm = True
        done.append(name)
    if done:
        print("[studio_rocm] ROCm: Qwen vision patch embedding as a matmul, not MIOpen's Conv3d (" + ", ".join(done) + ")",
              flush=True)
    PATCHED[:] = done
    return done


apply()
