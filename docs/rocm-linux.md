# Imagination Studio on an AMD GPU (ROCm, Linux)

Pictures, FastH3 video with sound, MiniMax Music 3 songs and Fish Audio Drama 3 voices run on an AMD GPU through ROCm. This page records one tested machine, the
install steps that worked on it, what is different from the CUDA build, and measured times. It is a port in progress:
read [What is not supported](#what-is-not-supported) before you start.

## Tested machine

| | |
|---|---|
| APU | AMD Ryzen AI Max+ 395 with Radeon 8060S (Strix Halo, `gfx1151`), unified memory |
| Memory | 128 GB shared (the OS sees 121 GiB). Dedicated VRAM carve-out 4 GiB (`mem_info_vram_total`); the GPU-visible pool (GTT) set to 96 GiB with the kernel parameters below |
| OS | Arch Linux (Omarchy), kernel 7.2.15, ROCm 7.2.4 in `/opt/rocm` |
| Python and torch | Python 3.12, PyTorch 2.14.1 and torchvision 0.29.1 from PyTorch's ROCm 7.2 wheels |
| ComfyUI | the commit the CUDA installer pins, `b9b290e4` |

Other AMD GPUs and ROCm releases are untested. The Studio's memory arithmetic treats a unified-memory machine like a
DGX Spark; a discrete AMD card with its own VRAM has not been tried.

## What works

- Pictures (Qwen-Image 2.1 Turbo, the Studio's default picture model) work as shipped, with no code change beyond the
  attention default: a 1344x768 picture at 8 steps takes about 31 seconds with the models loaded and about 50 seconds
  for the first one after ComfyUI starts. See [Pictures](#pictures).
- FastH3 text to video with sound through `POST /api/jobs` (`"kind": "video"`), on ComfyUI's own transformer blocks.
- Sparse attention (`BlockSparseAttention`, FastH3's VSA selection) runs on ROCm through comfy-kitchen's `hip` backend.
  The Studio already turns it on at 700,000 pixels and above and leaves it off below.
- The int8 text encoder and video VAE (`*_int8_convrot`) load and run through comfy-kitchen.
- MiniMax Music 3 songs (lyrics with section tags and a style caption, sung vocals, 44.1 kHz stereo) through the Music
  tab and `POST /api/music/takes`. With no TensorFold CUDA binary the Studio already falls back to ComfyUI's own
  MiniMax Music 3 nodes, and those run on ROCm unchanged. About 9 seconds of work per second of song, tested on songs
  up to 45 seconds. See [Music](#music).
- Fish Audio Drama 3 voices (the Voice tab, `POST /api/jobs` with `"kind": "voice"`) through the PyTorch engine in
  #312. A 42-word narration line of about 22 to 26 s took 33 to 69 s, and the Studio's Whisper check heard 42 of 42
  words on all four takes. See [Voice](#voice).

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
- Not tried on ROCm: reference-picture video (`--ref2va`), LoRAs, the video upsampler, SAM, the Nemotron Bolt
  brain, the YuE2 song engine, and sound effects and Foley. Music was tested only up to 45 seconds (the app allows 300),
  and not through the Music tab's page in a browser, only through its API. Long videos (several clips chained from
  Segment blocks) were not run on ROCm.
- Cosmetic: without #310 and #316 the Music tab names its route "ComfyUI · DGX Spark (CUDA)" and the job log prints
  `"engine": "cuda"` on an AMD machine. The songs and timings are real; only the text is wrong. #310 fixes the tab's
  label and #316 the job log's engine name.

## Install

Needs `git`, `ffmpeg`, [`uv`](https://docs.astral.sh/uv/), a working ROCm install (`rocminfo` lists your GPU) and about
75 GB for the FastH3 files plus 24 GB for the picture model (and 22 GB more if you want music).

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
# optional, for the Music tab (MiniMax-Music3 Community License: read it first, and keep the "MiniMax-Music3" credit in any product UI)
"$HF" download Comfy-Org/MiniMax-Music-3 \
  diffusion_models/minimax_music3_dit_fp16.safetensors \
  text_encoders/minimax_music3_text_encoder_pruned_bf16.safetensors \
  vae/minimax_music3_dav.safetensors --local-dir MiniMax-Music3-Comfy              # music, 22 GB
```

Kernel parameters. A FastH3 clip maps about 70 to 80 GB at once, more than the default GTT pool. The tested machine
boots with these on the kernel command line (both are 96 GiB; changing them needs root and a reboot):

```text
amdgpu.gttsize=98304 ttm.pages_limit=25165824
```

Check after boot: `cat /sys/class/drm/card*/device/mem_info_gtt_total` prints `103079215104`.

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
| Picture, 1344x768, 8 steps (see [Pictures](#pictures)) | about 31 s warm, about 50 s first after a start | |
| Clip 864x480, 2 s (56 frames), first run after a start | 183 s total, 13.3 s a step | |
| Clip 864x480, 5 s (124 frames), dense attention, models loaded | 389 s total, 36.7 s a step | |
| Clip 864x480, 5 s, sparse attention 0.8, first run after a start | 370 s total, 35.8 s a step | |
| Clip 1344x768, 3 s (73 frames), sparse attention 0.8, first run after a start | 480 s total, 53.0 s a step | |
| The same 864x480, 5 s clip on a DGX Spark | | 118 s on ComfyUI's blocks and 73 s on the TensorFold engine (the Studio's own estimates, `app/server.py`) |

The 118 s and 73 s figures are the Studio's own estimates, not runs on a Spark. Recent ComfyUI logs from a real DGX Spark
show 864x480 segments of 362 frames (15 s) on the TensorFold engine at about 30 s a step. This APU's 36.7 s a step is for
a 124-frame clip, so per step the two are within about 1.2x, but the Spark was doing about three times as many frames
per step: this is not a same-clip comparison, and per frame the Spark is well ahead. Compare like with like (same
frames, same engine) before quoting a ratio. Sparse attention saves about 3% at 864x480. For the same prompt and seed, sparse and dense produce
different but equally clean clips.

For scale, PyTorch measured on this GPU: bf16 matrix multiply 25 to 28 TFLOPS, fp16 29 TFLOPS, int8 (`torch._int_mm`)
21 TOPS (slower than bf16 here), and scaled-dot-product attention 21 to 22 TFLOPS at 8,000 to 16,000 tokens. A FastH3 step
at 864x480 and 124 frames is about 21 s of matrix multiplication plus about 11 s of attention at those rates, which is
close to the measured 36 s: the step is limited by the GPU's compute.

### A production run: a 60-second trailer

On 4 December 2026 the same 15-shot trailer (16 clips) was made on this machine and on a DGX Spark from the same
Slate sheet, prompts and seeds: 41 video jobs here, all done on the first submit, every job log showing
`engine: rocm` and `sparse attention 0.8`. FastH3 on ComfyUI's blocks, times are the Studio's `gpu_s`:

| Clip | Frames | Jobs | ROCm, median (range) |
|---|---|---|---|
| Draft 1120x480, 4 passes | 90 | 13 | 202 s (187 to 251) |
| Draft 1120x480, 4 passes | 124 | 6 | 275 s (270 to 284) |
| Draft 1120x480, 4 passes, starting picture | 158 | 2 | 426 s |
| Keeper 1536x672, 8 passes | 73 | 4 | 544 s (538 to 546) |
| Keeper 1536x672, 8 passes | 90 | 11 | 698 s (662 to 891; 839 to 891 with a starting picture) |
| Keeper 1536x672, 8 passes | 124 | 4 | 1,040 s (1,006 to 1,043) |
| Keeper 1536x672, 8 passes, starting picture | 158 | 1 | 1,583 s |

The 16 keepers took 13,135 s here and 2,844 s on the Spark (4.6x); the 15 first drafts 3,612 s and 878 s (4.1x). The
Spark ran the TensorFold H3 engine, so this is the whole-platform difference, not the same code path on two GPUs. A job
held 71 to 80 GB of GTT and MemAvailable stayed at 24.7 GB or more.

**The same seed is not the same picture across CUDA and ROCm.** The same prompt and seed give a matching composition
on both, but not identical detail: one shot (seed 503) had an extra figure in a wagon's opening here and not on the
Spark. A seed approved on one machine has to be checked on the other.

## Voice

Fish Audio Drama 3 (`fishaudio/drama-3`, about 39 GB) through #312's PyTorch engine, one continuous 42-word narration
with ellipses and pause tags, temperature 1.0, top_p 0.9, top_k 30:

| Take | Audio | Time | Whisper check |
|---|---|---|---|
| Seed 11 (first after a start) | 22.2 s | 68 s | 42 of 42 words |
| Seed 41 | 21.8 s | 33 s | 42 of 42 words |
| Seed 83 | 24.3 s | 37 s | 42 of 42 words |
| Seed 11, delivery tags | 26.3 s | 69 s | 42 of 42 words |

Voice is not slower than on the Spark (138 s against 156 s for the first three). A take held about 39 to 46 GB of GTT.

## Pictures

Qwen-Image 2.1 Turbo through the queue (`POST /api/jobs`, `"kind": "scout"`, `"image_model": "qwen"`), 1344x768, 8 steps:

| | Time | Notes |
|---|---|---|
| First picture after ComfyUI starts (models load) | 49.5 s | |
| Next pictures, models loaded | about 31 s | about 3.1 to 3.4 s a step |
| After a MiniMax Music 3 song (ComfyUI restarted to start from an empty server) | 61 s | first picture of a fresh server |

The GPU peaked at 79 °C and the job held about 25 to 30 GB of GPU-visible memory. The pictures matched their prompts
(checked by eye). Qwen-Image 2.1 Full (40 steps) is not installed on the tested machine and was not run.

## Music

MiniMax Music 3 through the queue (`POST /api/music/takes`, engine `music3`, the defaults: 30 steps, DiT guidance 1.7),
with the Comfy-Org weights above. The Studio picks ComfyUI's nodes by itself when TensorFold's CUDA music binary is not
built (`music.choose`), so there is no setting to change.

| Song | Length made | Total | Work per second of song | Stages |
|---|---|---|---|---|
| Lyrics with `[Verse]` and `[Chorus]` tags, asked for up to 45 s (the model ended it) | 43.8 s | 410.6 s | 9.4 | text encoder's autoregressive pass 216.5 s, DiT 173.5 s (5.8 s a step), decode 8.2 s, load 3.3 s |
| Instrumental, 20 s | 20.0 s | 180.5 s | 9.0 | autoregressive pass 98.4 s, DiT 77.5 s, decode 3.8 s |
| Short sung line, 12 s, after restarting the Studio | 12.0 s | 106.5 s | 8.9 | |
| Score, 40 s, seed 7 (two parts of the trailer above) | 40.0 s each | 380 s and 377 s | 9.5 | the Spark: 84 s and 83 s |

The Studio's own figure for a DGX Spark on the same route is 4.4 seconds of work per second of song (its README), so
this APU is about 2.1 times slower there; that is the Studio's measurement, not a Spark run of ours. The GPU-visible
memory peaked at about 30.6 GB, MemAvailable never fell below 77 GB of the 128 GB, and the GPU peaked at 87 °C (the CPU
sensor reached 95 °C).

Lyric check, with the Studio's own Whisper check (`large-v3-turbo`): the 43.8 s song scored 97 (38 of 39 sung words
heard; "AMD" came out as "Ada" or "80" and "silicon" as "silicone"), with an ad-lib "Oh, yeah" intro the model added
before the verse; the 12 s line heard 4 of 5 words ("tab" as "tap"). The instrumental had no lyrics to check (Whisper
printed only its usual "Thank you." on non-speech). None of the songs was silent or noise: levels between -20 and -24 dBFS,
stereo, and a music-like spectrum. A listener's judgement of musical quality is not part of these checks.

Limits: songs were tested up to 45 seconds, one at a time; five-minute songs, other styles and languages, YuE2 and the
sound-effects and Foley add-ons were not tried. The Studio's memory estimate for music (about 28 GB) is the Spark's and
is close to the 30.6 GB seen here.

## Memory and temperature

A FastH3 clip held about 70 to 80 GB of GPU-visible memory (the 42 GB transformer, the 26 GB text encoder and
activations). Keep the GTT pool above that. The Studio's memory guard works as on a Spark (`docs/memory-guard.md`): it
stops ComfyUI under one tenth of the machine (12,440 MB here). `POST /api/memory/release` or `bash spark/comfy.sh stop`
gives the memory back after rendering. A video job that follows a cancelled music job in the same ComfyUI server
starts with the music models still loaded (in the trailer run the lowest MemAvailable, 18 GiB, came at the end of such a
clip, and the guard released ComfyUI at 15 GB); restart ComfyUI between a song and a clip if memory is tight.

Temperature sets the pace on this APU, not memory. In the trailer run, video keepers held the GPU edge sensor at 79 to
84 °C; MiniMax Music 3 sits at 83 to 84 °C from about two minutes in and touches 85 to 86 °C. The APU's Tctl reached
95 °C in a few 2-second samples. An outside rule that cancels a job at an edge of 85 °C cancelled music four times
(about 450 s of work lost); a 40 s song finished when it started with the edge under 60 °C and Tctl under 75 °C. The
Studio's own wait before a job reads the hottest ACPI zone (`acpitz`, which follows Tctl within a degree or two here),
not the GPU's edge sensor.

## Follow-ups

- An installer script for this platform that repeats the steps above (and a `--verify` mode).
- A HIP or Vulkan port of the H3 engine's int8 blocks. On this GPU PyTorch's own matrix multiply is already about
  twice the speed of the Vulkan engine's, so a port needs kernels better than those to pay off.
- Profile the attention step and try AMD's experimental attention options.
- Music: profile the autoregressive pass (about half of a song's time), and try longer songs.
- Temperature: pace music and long jobs on the GPU's own sensor (`amdgpu` edge) as well as `acpitz`.
