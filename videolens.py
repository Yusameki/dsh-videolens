#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
videolens — give a text-only AI a pair of eyes for video.

Pipeline:
  1. resolve the URL (b23.tv / youtu.be short links welcome)
  2. pull metadata, audio, optional video, optional danmaku with yt-dlp
  3. decode audio to raw 16 kHz mono PCM with ffmpeg
  4. transcribe with faster-whisper (CPU int8 by default)
  5. build a contact sheet of frames with ffmpeg
  6. write context.md — the pack an AI actually reads

The point is NOT to hand a human a transcript. The point is to let a model
understand what is in the video. Everything here feeds context.md.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SAMPLE_RATE = 16000
DEFAULT_SR = 16000


# ---------------------------------------------------------------- utilities

def log(msg: str) -> None:
    print(f"[videolens] {msg}", flush=True)


def which(name: str) -> str | None:
    return shutil.which(name)


def run(cmd: list[str], *, cwd: Path | None = None, timeout: int = 900) -> subprocess.CompletedProcess:
    """Run an external command, capturing text, raising on failure."""
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-6:]
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd[:3])}\n" + "\n".join(tail))
    return proc


def prepare_env(workdir: Path) -> None:
    """Redirect every temp/cache path into the workdir.

    Windows sandboxes commonly deny writes to %LOCALAPPDATA%; yt-dlp then dies
    with "Could not create temporary directory" and playwright/npm with EPERM.
    """
    tmp = workdir / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for key in ("TMPDIR", "TEMP", "TMP"):
        os.environ[key] = str(tmp)


# ---------------------------------------------------------------- fetch

def resolve_url(url: str) -> str:
    """b23.tv and friends redirect; yt-dlp handles it, but bilibili metadata wants the BV id."""
    if "b23.tv" in url or "bili2233" in url:
        try:
            proc = run(["curl", "-sL", "-m", "20", "-o", os.devnull, "-w", "%{url_effective}", url], timeout=40)
            target = proc.stdout.strip()
            if target:
                return target
        except Exception:
            pass
    return url


def fetch(url: str, workdir: Path, *, want_video: bool, want_danmaku: bool) -> dict:
    if not which("yt-dlp"):
        raise SystemExit("yt-dlp not found in PATH")

    meta_path = workdir / "meta.json"
    # --dump-single-json prints the whole entry as JSON on stdout
    proc = run([
        "yt-dlp", "-q", "--no-warnings", "--dump-single-json", url,
    ], timeout=180)
    meta = json.loads(proc.stdout)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    info = {
        "title": meta.get("title") or "",
        "uploader": meta.get("uploader") or meta.get("channel") or "",
        "duration": meta.get("duration") or 0,
        "upload_date": meta.get("upload_date") or "",
        "view_count": meta.get("view_count"),
        "like_count": meta.get("like_count"),
        "description": (meta.get("description") or "")[:800],
        "webpage_url": meta.get("webpage_url") or url,
        "id": meta.get("id") or "",
        "extractor": meta.get("extractor_key") or "",
    }

    audio = workdir / "audio.m4a"
    log("downloading audio ...")
    run([
        "yt-dlp", "-q", "--no-warnings", "-f", "bestaudio/best",
        "-o", str(audio), url,
    ], timeout=1800)
    if not audio.exists():
        candidates = list(workdir.glob("audio.*"))
        if not candidates:
            raise RuntimeError("audio download produced no file")
        audio = candidates[0]

    video = None
    if want_video:
        log("downloading video (720p cap) ...")
        video = workdir / "video.mp4"
        try:
            run([
                "yt-dlp", "-q", "--no-warnings",
                "-f", "bv*[height<=720]+ba/b[height<=720]/b",
                "--merge-output-format", "mp4",
                "-o", str(video), url,
            ], timeout=3600)
        except Exception as exc:  # video is optional
            log(f"video download failed, continuing without frames: {exc}")
            video = None
        if video and not video.exists():
            video = None

    danmaku = None
    if want_danmaku:
        log("fetching danmaku ...")
        try:
            run([
                "yt-dlp", "-q", "--no-warnings", "--skip-download",
                "--write-subs", "--sub-langs", "danmaku", "--sub-format", "xml",
                "-o", str(workdir / "danmaku"), url,
            ], timeout=300)
            hits = list(workdir.glob("danmaku*.xml"))
            if hits:
                danmaku = hits[0]
        except Exception as exc:
            log(f"danmaku unavailable: {exc}")

    return {"info": info, "audio": audio, "video": video, "danmaku": danmaku}


# ---------------------------------------------------------------- audio

def to_raw(audio: Path, workdir: Path) -> Path:
    if not which("ffmpeg"):
        raise SystemExit("ffmpeg not found in PATH")
    raw = workdir / "audio.raw"
    run([
        "ffmpeg", "-y", "-v", "error", "-i", str(audio),
        "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "s16le", str(raw),
    ])
    return raw


def find_model(name: str) -> str | None:
    """Look for an already-downloaded faster-whisper snapshot before hitting the network."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface" / "hub"))
    pattern = f"models--Systran--faster-whisper-{name}"
    root = hub / pattern / "snapshots"
    if root.is_dir():
        snaps = sorted(p for p in root.iterdir() if p.is_dir())
        if snaps:
            return str(snaps[-1])
    return None


def transcribe(raw: Path, outdir: Path, *, model_name: str, model_dir: str | None, lang: str | None) -> list[dict]:
    try:
        import numpy as np
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SystemExit(f"pip install faster-whisper numpy  ({exc})")

    target = model_dir or find_model(model_name) or model_name
    log(f"loading whisper model: {target}")
    model = WhisperModel(target, device="cpu", compute_type="int8", local_files_only=bool(model_dir or find_model(model_name)))

    samples = np.fromfile(raw, dtype=np.int16).astype(np.float32) / 32768.0
    log(f"transcribing {len(samples) / SAMPLE_RATE:.1f}s of audio ...")
    segments, info = model.transcribe(
        samples,
        language=lang,
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=False,
    )

    rows = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            rows.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": text})

    (outdir / "transcript.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    with io.open(outdir / "transcript.md", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(f"[{row['start']:7.1f}] {row['text']}\n")
    log(f"transcribed {len(rows)} segments")
    return rows


# ---------------------------------------------------------------- danmaku

def parse_danmaku(path: Path | None) -> list[dict]:
    if not path or not path.exists():
        return []
    xml = path.read_text(encoding="utf-8", errors="replace")
    rows = []
    for match in re.finditer(r'<d p="([^"]+)"[^>]*>(.*?)</d>', xml, re.S):
        head, text = match.group(1), match.group(2)
        parts = head.split(",")
        try:
            t = float(parts[0])
        except (ValueError, IndexError):
            continue
        text = re.sub(r"<[^>]+>", "", text).strip()
        if text:
            rows.append({"t": round(t, 1), "text": text})
    rows.sort(key=lambda r: r["t"])
    return rows


# ---------------------------------------------------------------- frames

def frames(video: Path | None, workdir: Path, *, count: int) -> Path | None:
    if not video or not which("ffmpeg"):
        return None
    out = workdir / "grid.png"
    # tile a contact sheet: pick fps so total frames ≈ count, tile 6 wide
    try:
        duration = float(run([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", str(video),
        ]).stdout.strip())
    except Exception:
        duration = 0.0
    if duration <= 0:
        fps = "1/10"
    else:
        fps = f"1/{max(1.0, round(duration / max(1, count), 1))}"
    cols = 6
    rows = max(1, (count + cols - 1) // cols)
    try:
        run([
            "ffmpeg", "-y", "-v", "error", "-i", str(video),
            "-vf", f"fps={fps},scale=440:-1,tile={cols}x{rows}",
            "-frames:v", "1", str(out),
        ])
    except Exception as exc:
        log(f"frame sheet failed: {exc}")
        return None
    return out if out.exists() else None


# ---------------------------------------------------------------- digest

def build_context(info: dict, tr: list[dict], dm: list[dict], grid: Path | None, outdir: Path) -> Path:
    """Write the pack a model reads: what it is, what is said, what the room thinks."""
    lines: list[str] = []
    lines.append(f"# {info['title']}\n")
    lines.append(f"- 来源 / source: {info['webpage_url']}")
    lines.append(f"- 作者 / uploader: {info['uploader']}")
    dur = int(info.get("duration") or 0)
    lines.append(f"- 时长 / duration: {dur // 60}:{dur % 60:02d}")
    if info.get("upload_date"):
        d = info["upload_date"]
        lines.append(f"- 发布 / published: {d[:4]}-{d[4:6]}-{d[6:8]}")
    if info.get("view_count") is not None:
        lines.append(f"- 播放 / views: {info['view_count']}")
    lines.append("")

    if info.get("description"):
        lines.append("## 简介 / description\n")
        lines.append(info["description"].strip() + "\n")

    if tr:
        lines.append("## 口播全文 / transcript\n")
        for row in tr:
            lines.append(f"[{row['start']:7.1f}] {row['text']}")
        lines.append("")

    if dm:
        lines.append("## 弹幕 / danmaku (audience voice)\n")
        for row in dm:
            lines.append(f"[{row['t']:6.1f}] {row['text']}")
        lines.append("")

    if grid:
        lines.append("## 画面 / frames\n")
        lines.append(f"contact sheet: `{grid.name}` (frames evenly sampled across the timeline)")
        lines.append("")

    path = outdir / "context.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="videolens", description="Give an AI eyes for a video.")
    ap.add_argument("url", help="video URL (bilibili / youtube / anything yt-dlp supports)")
    ap.add_argument("-o", "--out", default=None, help="output directory (default: ./<video id>)")
    ap.add_argument("--lang", default="zh", help="transcription language, 'auto' to detect")
    ap.add_argument("--model", default="medium", help="faster-whisper model name (tiny/base/small/medium/large-v3)")
    ap.add_argument("--model-dir", default=None, help="explicit path to a faster-whisper snapshot")
    ap.add_argument("--frames", type=int, default=24, help="how many frames in the contact sheet (0 = skip)")
    ap.add_argument("--no-video", action="store_true", help="audio only, no frame sheet")
    ap.add_argument("--no-danmaku", action="store_true", help="skip danmaku")
    args = ap.parse_args(argv)

    url = resolve_url(args.url)
    workdir = Path(args.out) if args.out else Path.cwd() / "out" / re.sub(r"[^0-9A-Za-z_-]+", "_", args.url)[-40:]
    workdir.mkdir(parents=True, exist_ok=True)
    prepare_env(workdir)

    log(f"source: {url}")
    bundle = fetch(url, workdir, want_video=not args.no_video and args.frames > 0, want_danmaku=not args.no_danmaku)
    info = bundle["info"]

    raw = to_raw(bundle["audio"], workdir)
    lang = None if args.lang == "auto" else args.lang
    tr = transcribe(raw, workdir, model_name=args.model, model_dir=args.model_dir, lang=lang)

    dm = parse_danmaku(bundle["danmaku"])
    if dm:
        with io.open(workdir / "danmaku.txt", "w", encoding="utf-8") as fh:
            for row in dm:
                fh.write(f"[{row['t']:6.1f}] {row['text']}\n")

    grid = frames(bundle["video"], workdir, count=args.frames)
    ctx = build_context(info, tr, dm, grid, workdir)

    log(f"done -> {ctx}")
    print()
    print(f"  context : {ctx}")
    print(f"  segments: {len(tr)}   danmaku: {len(dm)}   frames: {'yes' if grid else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
