"""CodecOPSD on a reference clip (spark/spark_generate.py `reference`, --ref-mode codec): no GPU, no ComfyUI.
`--ref-mode codec` is the Turbo adapter with CodecOPSD's LoRA and its encode node in place of ComfyUI's own."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spark"))


def workflow(mode: str, videos: int = 1, missing: str = "") -> dict:
    import spark_generate as G

    args = SimpleNamespace(ref=[], ref_video=["clip.mp4"] * videos, ref_audio=[], first_frame="", last_frame="",
                           width=864, height=480, frames=124, ref_video_size="match", seed=3, ref_mode=mode, steps=None,
                           lora=[], ref_plain=True, ref_size="match", ref_video_sound=False, crop="", output="out.mp4")
    seen, keep = {}, {name: getattr(G, name) for name in (
        "probe_media", "check_clip_lengths", "reference_video_size", "hub_loras", "side", "up", "fits_or_exit",
        "ensure_server", "installed", "node_loaded", "prompt_of", "upload", "prepared_video", "save_sound",
        "crop_frames", "progress_file", "render", "fetch", "finish_sound", "forget_uploads", "importlib")}
    real_path = G.Path
    G.Path = lambda path: SimpleNamespace(is_file=lambda: True, stat=lambda: SimpleNamespace(st_size=1)) if path == "clip.mp4" else real_path(path)
    try:
        G.importlib = SimpleNamespace(util=SimpleNamespace(find_spec=lambda name: True))  # the codec reader: a Spark's venv has it
        G.probe_media = lambda path: {"video": (864, 480), "audio": None, "seconds": 5.0, "audio_seconds": None}
        G.check_clip_lengths = lambda *a, **k: None
        G.reference_video_size = lambda *a: (864, 480)
        G.hub_loras = lambda specs: []
        G.side = lambda ext: SimpleNamespace(exists=lambda: False, read_text=lambda: "")
        G.up = lambda: False
        G.fits_or_exit = lambda *a, **k: None
        G.ensure_server = lambda kind: None
        G.installed = lambda kind, name: name != missing
        G.node_loaded = lambda name: True
        G.prompt_of = lambda args: "<Picture 1> as Kai. He turns."
        G.upload = lambda path: "u.mp4"
        G.prepared_video = lambda path, size, frames, folder: (folder / "ref.mp4", 124)
        G.save_sound = lambda *a, **k: None
        G.crop_frames = lambda *a: True
        G.progress_file = SimpleNamespace(begin=lambda *a: None, done=lambda *a: None)
        G.render = lambda w, node: (seen.__setitem__("w", w), ({"filename": "a.mp4"}, 1.0))[1]
        G.fetch = lambda item, target: None
        G.finish_sound = lambda *a: None
        G.forget_uploads = lambda: None
        G.reference(args)
    finally:
        G.Path = real_path
        for name, value in keep.items():
            setattr(G, name, value)
    return seen["w"]


def test_codec_is_the_turbo_clip_with_codecopsds_lora_and_encode_node():
    turbo, codec = workflow("turbo"), workflow("codec")
    assert codec["6"]["class_type"] == "CodecOPSDRef2VAEncode" and turbo["6"]["class_type"] == "MiniMaxH3ReferenceToVideo"
    # the same references and seed; the node's own defaults from its README. It sizes the references itself and takes
    # no ref_image_size: ComfyUI refuses a prompt that names an input a node does not have
    assert "ref_image_size" not in codec["6"]["inputs"]
    assert {k: v for k, v in codec["6"]["inputs"].items() if k not in ("codec_pruning",)} == {
        **{k: v for k, v in turbo["6"]["inputs"].items() if k != "ref_image_size"}, "drop_rate": 66, "vlm_drop": True}
    assert codec["6"]["inputs"]["codec_pruning"] == "default"
    # Turbo adapter, then CodecOPSD's: the sampler reads the last one
    assert codec["2"]["inputs"]["lora_name"] == "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
    assert codec["90"] == {"class_type": "CodecOPSDLoRA", "inputs": {
        "model": ["2", 0], "lora_name": "codecopsd_minimax_h3_ref2va.safetensors", "strength": 1.0}} and "90" not in turbo
    assert codec["11"]["inputs"]["model"] == ["90", 0] and turbo["11"]["inputs"]["model"] == ["2", 0]
    assert codec["10"]["inputs"]["steps"] == 4 and codec["9"]["inputs"]["sampler_name"] == "euler"


def test_full_keeps_comfyuis_node_and_the_20_passes():
    full = workflow("full")
    assert full["6"]["class_type"] == "MiniMaxH3ReferenceToVideo" and full["10"]["inputs"]["steps"] == 20
    assert full["9"]["inputs"]["sampler_name"] == "res_multistep" and "90" not in full


def test_a_missing_file_is_named_with_where_it_comes_from():
    with pytest.raises(SystemExit) as codec:
        workflow("codec", missing="codecopsd_minimax_h3_ref2va.safetensors")
    assert "not installed: codecopsd_minimax_h3_ref2va.safetensors" in codec.value.code and "HikariDawn" in codec.value.code
    for mode in ("codec", "turbo"):  # the setup's files name the setup, with or without CodecOPSD
        with pytest.raises(SystemExit) as turbo:
            workflow(mode, missing="minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors")
        assert "(bash oneshot-setup-spark.sh --ref2va)" in turbo.value.code


def test_the_app_passes_the_switch_and_refuses_what_is_not_installed(monkeypatch):
    import server

    def upload(name: str, content: bytes) -> str:  # a real file under the studio folder: the build checks for it
        (server.HOME / "uploads").mkdir(parents=True, exist_ok=True)
        (server.HOME / "uploads" / name).write_bytes(content)
        return f"uploads/{name}"

    monkeypatch.setattr(server, "ref2va_codec_ready", lambda: False)
    monkeypatch.setattr(server, "ref2va_ready", lambda: True)
    monkeypatch.setattr(server, "ref2va_turbo_ready", lambda: True)
    try:
        server.references({"references": ["a.png"], "reference_videos": ["a.mp4"], "ref_codec": True, "ref_turbo": True})
        raise AssertionError("it was not refused")
    except Exception as stop:
        assert getattr(stop, "status_code", None) == 400 and "CodecOPSD" in str(stop.detail)
    # installed: the switch reaches the render's environment, and only when it is asked for
    monkeypatch.setattr(server, "ref2va_codec_ready", lambda: True)
    job = "1111-111111-abcdef"
    face, clip = upload("face.png", b"png"), upload("a.mp4", b"mp4")
    for asked, expected in (({"ref_codec": True}, "1"), ({}, None)):
        _, env, _ = server.build("video", {"prompt": "x", "preset": next(iter(server.PRESETS)), "quality": next(iter(server.QUALITIES)),
                                           "seconds": 5, "references": [face], "reference_videos": [clip],
                                           "ref_turbo": True, **asked}, job, room=False)  # the memory guard is not this test's
        assert env.get("REF_CODEC") == expected and env["REF_TURBO"] == "1"
