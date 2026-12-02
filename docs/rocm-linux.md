# Imagination Studio on an AMD GPU (ROCm, Linux)

Pictures and FastH3 video with sound run on an AMD GPU through ROCm. This page records one tested machine, the
install steps that worked on it, what is different from the CUDA build, and measured times. It is a port in progress:
read [What is not supported](#what-is-not-supported) before you start.

## Tested machine

| | |
|---|---|
| APU | AMD Ryzen AI Max+ 395 with Radeon 8060S (Strix Halo, `gfx1151`), unified memory |
| Memory | 128 GB shared; the kernel's GPU-visible pool (GTT) was set to 96 GiB with `amdgpu.gttsize=98304` |
| OS | Arch Linux, kernel 7.2, ROCm 7.2.4 in `/opt/rocm` |
| Python and torch | Python 3.12, PyTorch 2.14.1 and torchvision 0.29.1 from PyTorch's ROCm 7.2 wheels |
| ComfyUI | the commit the CUDA installer pins, `b9b290e4` |

Other AMD GPUs and ROCm releases are untested. The Studio's memory arithmetic treats a unified-memory machine like a
DGX Spark; a discrete AMD card with its own VRAM has not been tried.

## What works

- Pictures (Qwen-Image 2.1) through the Studio's queue: a 1344x768 picture in about 37 to 40 seconds at 8 steps.
- FastH3 text to video with sound through `POST /api/jobs` (`"kind": "video"`), on ComfyUI's own transformer blocks.
- Sparse attention (`BlockSparseAttention`, FastH3's VSA selection) runs on ROCm through comfy-kitchen's `hip` backend.
  The Studio already turns it on at 700,000 pixels and above and leaves it off below.
- The int8 text encoder and video VAE (`*_int8_convrot`) load and run through comfy-kitchen.

## What is not supported

- **TensorFold's H3 engine (`libtf_h3.so`).** It is built with NVIDIA's CUDA and cuBLASLt and takes CUDA device
  pointers. No HIP or Vulkan build of it exists. Without it the Studio renders video on ComfyUI's blocks
  (`--engine comfy` is chosen on its own when the library is absent), which is slower: see [Measured times](#measured-times).
  TensorFold's separate Vulkan engine (`engines/vulkan_tf` in `ashhart/TensorFold`) runs language and vision models only,
  not H3 video.
- `--use-ck-attention`, ComfyUI's CUDA attention kernel, which is the Studio's default flag on Linux. `spark/comfy.sh`
  now switches to `--use-pytorch-cross-attention` when the venv's torch is a ROCm build.
- `oneshot-setup.sh` on Linux installs the CUDA 13 build of PyTorch and builds the CUDA engines. Do not run it on an AMD
  machine; use the steps below.
- Not tried on ROCm: reference-picture video (`--ref2va`), LoRAs, the video upsampler, SAM, music, voice and the Nemotron
  Bolt brain.

## Install

Needs `git`, `ffmpeg`, [`uv`](https://docs.astral.sh/uv/), a working ROCm install (`rocminfo` lists your GPU) and about
75 GB for the FastH3 files plus 24 GB for the picture model.

```bash
export PREFIX=$HOME/.local/opt/tensorfold-studio SPARK_MODELS=$HOME/spark-studio-models
mkdir -p "$PREFIX" "$SPARK_MODELS"

# 1. Python 3.12 and the ROCm build of PyTorch. The constraints file keeps later installs from swapping it for a CPU or CUDA build.
uv venv "$PREFIX/venv" --python 3.12 --seed
printf 'torch==2.14.1+rocm7.2\ntorchvision==0.29.1+rocm7.2\n' > "$PREFIX/rocm-constraints.txt"
pipi() { uv pip install --python "$PREFIX/venv/bin/python" --index-url https://download.pytorch.org/whl/rocm7.2 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match -c "$PREFIX/rocm-constraints.txt" "$@"; }
pipi torch==2.14.1 torchvision==0.29.1 torchaudio

# 2. ComfyUI at the commit the Studio pins, and the packages the Studio's own server imports
git clone https://github.com/comfyanonymous/ComfyUI "$PREFIX/ComfyUI"
git -C "$PREFIX/ComfyUI" checkout b9b290e43f1eb379946dfeb013faf9bbefa1a618
pipi -r "$PREFIX/ComfyUI/requirements.txt" huggingface_hub==1.33.0 fastapi==0.142.2 uvicorn==0.54.0 \
  python-multipart==0.0.32 pillow==12.3.0
pipi faster-whisper cryptography pywebpush
"$PREFIX/venv/bin/python" -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))'
```

The last line must print a `+rocm` version, a HIP version and your GPU's name.

3. Copy the model folder list the CUDA installer writes, so ComfyUI finds the models under `$SPARK_MODELS`: take the
   `extra_model_paths.yaml` heredoc from `oneshot-setup-cuda.sh` (the `cat > "$PREFIX/ComfyUI/extra_model_paths.yaml"`
   block), with `base_path:` set to your `$SPARK_MODELS`, and save it as `$PREFIX/ComfyUI/extra_model_paths.yaml`.

4. Download the models from their official repositories (read their licences first, as for the CUDA install):

```bash
cd "$SPARK_MODELS"
HF="$PREFIX/venv/bin/hf"
"$HF" download Comfy-Org/Qwen-Image-2.1 --local-dir Qwen-Image-2.1-Comfy          # pictures, 24 GB
"$HF" download FastVideo/FastVideo-FastH3-Comfy \
  diffusion_models/fastvideo_fasth3_8step_v2_pruned_bf16.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors vae/minimax_h3_audio_vae_fp32.safetensors \
  --local-dir FastH3-Comfy                                                         # video, 75 GB
```

5. Run the Studio from the clone. A user service keeps it up (`systemctl --user enable --now imagination-studio`);
   `bash spark/comfy.sh stop` frees the models' memory after rendering.

```ini
[Service]
WorkingDirectory=%h/Imagination-Studio-by-keys-Wasserman
Environment=PREFIX=%h/.local/opt/tensorfold-studio
Environment=SPARK_MODELS=%h/spark-studio-models
Environment=STUDIO_HOME=%h/ImaginationStudio
Environment=HOST=127.0.0.1
Environment=PORT=7870
Environment=PATH=/usr/local/bin:/usr/bin:/opt/rocm/bin
ExecStart=%h/.local/opt/tensorfold-studio/venv/bin/python %h/Imagination-Studio-by-keys-Wasserman/app/server.py
ExecStopPost=-/bin/bash %h/Imagination-Studio-by-keys-Wasserman/spark/comfy.sh stop
Restart=on-failure
```

Do not set `SPARK_COMFY_ARGS`: with a ROCm torch the default is already `--use-pytorch-cross-attention`. Check
`curl -s http://127.0.0.1:7870/api/state` (its `platform_label` reads `ROCM · <GPU NAME> · H3-ROCM`), then queue a
picture and a short clip from the page or with `POST /api/jobs`.

## Measured times

All runs went through the Studio's queue (`POST /api/jobs`), FastH3 at 8 steps, seed 43, on the tested machine above.
The GPU peaked at 82 to 84 °C and free memory stayed above 30 GB.

| Job | ROCm, ComfyUI blocks | Reference |
|---|---|---|
| Picture, 1344x768, 8 steps | about 37 to 40 s | |
| Clip 864x480, 2 s (56 frames), first run after a start | 183 s total, 13.3 s a step | |
| Clip 864x480, 5 s (124 frames), dense attention, models loaded | 389 s total, 36.7 s a step | |
| Clip 864x480, 5 s, sparse attention 0.8, first run after a start | 370 s total, 35.8 s a step | |
| Clip 1344x768, 3 s (73 frames), sparse attention 0.8, first run after a start | 480 s total, 53.0 s a step | |
| The same 864x480, 5 s clip on a DGX Spark | | 118 s on ComfyUI's blocks and 73 s on the TensorFold engine (the Studio's own estimates, `app/server.py`) |

So on this APU video takes about three times as long as a DGX Spark's ComfyUI blocks, and five times as long as its
TensorFold engine. Sparse attention saves about 3% at 864x480. For the same prompt and seed, sparse and dense produce
different but equally clean clips.

For scale, PyTorch measured on this GPU: bf16 matrix multiply 25 to 28 TFLOPS, fp16 29 TFLOPS, int8 (`torch._int_mm`)
21 TOPS (slower than bf16 here), and scaled-dot-product attention 21 to 22 TFLOPS at 8,000 to 16,000 tokens. A FastH3 step
at 864x480 and 124 frames is about 21 s of matrix multiplication plus about 11 s of attention at those rates, which is
close to the measured 36 s: the step is limited by the GPU's compute.

## Memory and temperature

A FastH3 clip held about 70 to 77 GB of GPU-visible memory (the 42 GB transformer, the 26 GB text encoder and
activations). Keep the GTT pool above that. The Studio's memory guard works as on a Spark (`docs/memory-guard.md`);
`POST /api/memory/release` unloaded everything and returned about 105 GB free after the runs above.

## Follow-ups

- An installer script for this platform that repeats the steps above (and a `--verify` mode).
- A HIP or Vulkan port of the H3 engine's int8 blocks. On this GPU PyTorch's own matrix multiply is already about
  twice the speed of the Vulkan engine's, so a port needs kernels better than those to pay off.
- Profile the attention step and try AMD's experimental attention options.
