"""Blockout (Sam Wasserman's grey-box previs, Apache-2.0) beside the Studio: is it installed, start it on this
computer's desktop, and find its newest shot export so the Import tab can take it in without a ZIP made by hand.

Blockout is installed by scripts/setup-blockout.sh into ``BLOCKOUT_DIR`` (default ~/Projects/blockout, where the
agents' MCP list looks for it, app/agents.py). It is an Electron app run from that checkout; nothing of it is
imported here. A project is a folder ``<name>.blockout`` (new ones default to ~/Documents) and every shot export is
``<project>.blockout/exports/<scene>/Shot-<shot>/export-<time>/`` with metadata.json, prompt.txt, the passes and
stills (Blockout's src/renderer/export/exporter.ts). ``BLOCKOUT_PROJECTS`` (folders, separated by ``os.pathsep``)
says where to look for projects; by default a few folders of the home, never hidden ones, three levels at most.
"""

from __future__ import annotations

import json
import os
import subprocess
import zipfile
from pathlib import Path

DEPTH = 3                 # folders below a search root a project may be in
SKIP = {"node_modules", "venv", ".venv", "__pycache__"}
EXPORT_LIMIT = 2 * 1024 ** 3   # the suite's own upload limit (suite.UPLOAD_LIMIT)
_started: subprocess.Popen | None = None   # the Blockout this Studio started, while it runs


def folder() -> Path:
    return Path(os.environ.get("BLOCKOUT_DIR") or Path.home() / "Projects" / "blockout").expanduser()


def electron() -> Path:
    return folder() / "node_modules" / "electron" / "dist" / ("electron.exe" if os.name == "nt" else "electron")


def installed() -> str:
    """'' when Blockout can be started, else why not."""

    if os.name == "nt":
        return "Starting Blockout from the Studio is for Linux; on Windows and macOS install its own release."
    if not (folder() / "package.json").is_file():
        return "Blockout is not installed: run bash scripts/setup-blockout.sh, then open this again."
    if not electron().is_file():
        return "Blockout's Electron is missing: run bash scripts/setup-blockout.sh again."
    if not (folder() / "out" / "main" / "index.js").is_file():
        return "Blockout is not built yet: run bash scripts/setup-blockout.sh again."
    return ""


def running() -> bool:
    return _started is not None and _started.poll() is None


def start(log: Path) -> dict:
    """Start Blockout on this computer's desktop, once: a second press while it runs says so instead."""

    global _started
    why = installed()
    if why:
        return {"started": False, "why": why}
    if running():
        return {"started": False, "running": True, "why": "Blockout is already open on this computer."}
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return {"started": False, "why": "The Studio was not started from a desktop session, so it cannot open a window."}
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as out:
        # its own session, so it outlives neither more nor less than itself: closing the Studio leaves it open
        _started = subprocess.Popen([str(electron()), str(folder())], cwd=folder(), stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    return {"started": True, "running": True, "why": ""}


def roots() -> list[Path]:
    given = os.environ.get("BLOCKOUT_PROJECTS")
    if given:
        return [Path(p).expanduser() for p in given.split(os.pathsep) if p.strip()]
    home = Path.home()
    return [home / name for name in ("Documents", "Desktop", "Projects", "Videos")] + [home]


def projects() -> list[Path]:
    """Every ``*.blockout`` folder under the search roots (not inside another project, never in a hidden folder)."""

    found, seen = [], set()

    def walk(at: Path, depth: int) -> None:
        try:
            entries = list(os.scandir(at))
        except OSError:
            return
        for entry in entries:
            if entry.name.startswith(".") or entry.name in SKIP:
                continue
            try:
                if not entry.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            path = Path(entry.path)
            if entry.name.endswith(".blockout"):
                if path not in seen:
                    seen.add(path)
                    found.append(path)
            elif depth < DEPTH:
                walk(path, depth + 1)

    for root in roots():
        # the home itself is looked through one level only: the named folders above are its deep search
        walk(root, DEPTH - 1 if root == Path.home() and not os.environ.get("BLOCKOUT_PROJECTS") else 1)
    return found


def exports() -> list[dict]:
    """Shot exports, newest first: the folder, its project, scene and shot, and when it was written."""

    out = []
    for project in projects():
        for meta in (project / "exports").glob("*/Shot-*/export-*/metadata.json"):
            try:
                data = json.loads(meta.read_text())
                when = meta.stat().st_mtime
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or not isinstance(data.get("shot"), dict):
                continue
            out.append({"folder": str(meta.parent), "project": project.name[:-len(".blockout")],
                        "scene": meta.parent.parent.parent.name, "shot": str(data["shot"].get("name") or meta.parent.parent.name[5:]),
                        "modified": when})
    return sorted(out, key=lambda one: -one["modified"])


def pack(export: Path, target: Path) -> None:
    """One export folder as the ZIP the Import tab reads: paths kept from the scene down (<scene>/Shot-x/export-y/),
    as a hand-made ZIP of the exports folder has them. Links are left out; the total is the suite's upload limit."""

    base = export.parent.parent.parent
    total = 0
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as bundle:
        for path in sorted(export.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            total += path.stat().st_size
            if total > EXPORT_LIMIT:
                raise ValueError(f"this export is over {EXPORT_LIMIT // 1024 ** 3} GB")
            bundle.write(path, path.relative_to(base).as_posix())


def state() -> dict:
    newest = exports()[:5]
    return {"installed": not installed(), "why": installed(), "folder": str(folder()), "running": running(),
            "exports": newest}
