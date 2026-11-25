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
        "yt-dlp", "-q", "--no-warnings", "--no-playlist", "--dump-single-json", url,
    ], timeout=180)
    meta = json.loads(proc.stdout)
    # bilibili sometimes wraps the entry in a single-item playlist
    if meta.get("_type") == "playlist" and meta.get("entries"):
        meta = meta["entries"][0]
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
        "yt-dlp", "-q", "--no-warnings", "--no-playlist", "-f", "bestaudio/best",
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
                "yt-dlp", "-q", "--no-warnings", "--no-playlist",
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
                "yt-dlp", "-q", "--no-warnings", "--no-playlist", "--skip-download",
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


def _add_cuda_dlls() -> None:
    """Windows: pip 装的 nvidia-cublas-cu12 / nvidia-cudnn-cu12 自带 DLL, 加进搜索路径。"""
    if not hasattr(os, "add_dll_directory"):
        return
    for sp in [p for p in sys.path if p.endswith("site-packages")]:
        for sub in ("cublas", "cudnn"):
            for pat in ("bin", "lib"):
                d = os.path.join(sp, "nvidia", sub, pat)
                if not os.path.isdir(d):
                    continue
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
                os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


def transcribe(raw: Path, outdir: Path, *, model_name: str, model_dir: str | None, lang: str | None, device: str = "auto") -> list[dict]:
    try:
        import numpy as np
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SystemExit(f"pip install faster-whisper numpy  ({exc})")

    target = model_dir or find_model(model_name) or model_name
    local_only = bool(model_dir or find_model(model_name))

    want_gpu = device in ("auto", "cuda")
    if want_gpu:
        _add_cuda_dlls()
        try:
            log(f"loading whisper model on gpu: {target}")
            model = WhisperModel(target, device="cuda", compute_type="float16", local_files_only=local_only)
        except Exception as exc:  # 缺 cublas/cudnn、显存不够等, 一律退回 CPU
            if device == "cuda":
                raise
            log(f"cuda unavailable ({type(exc).__name__}: {exc}); falling back to cpu")
            want_gpu = False
    if not want_gpu:
        log(f"loading whisper model on cpu: {target}")
        model = WhisperModel(target, device="cpu", compute_type="int8", local_files_only=local_only)

    samples = np.fromfile(raw, dtype=np.int16).astype(np.float32) / 32768.0
    log(f"transcribing {len(samples) / SAMPLE_RATE:.1f}s of audio ...")
    segments, info = model.transcribe(
        samples,
        language=lang,
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=False,
        word_timestamps=True,
    )

    # 简繁统一（t2s），避免日语腔中文等场景出现简繁混杂
    try:
        from opencc import OpenCC
        cc = OpenCC("t2s")
    except ImportError:
        cc = None

    rows = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if cc is not None:
            text = cc.convert(text)
        words = getattr(seg, "words", None) or []
        probs = [float(w.probability) for w in words if getattr(w, "probability", None) is not None]
        confidence = round(sum(probs) / len(probs), 3) if probs else 0.0
        low_confidence = bool(confidence < 0.75)
        rows.append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": text,
            "confidence": confidence,
            "low_confidence": low_confidence,
        })

    (outdir / "transcript.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    with io.open(outdir / "transcript.md", "w", encoding="utf-8") as fh:
        for row in rows:
            mark = " ⚠️" if row["low_confidence"] else ""
            fh.write(f"[{row['start']:7.1f}] {row['text']}{mark}\n")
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


def _fmt_mmss(seconds: float) -> str:
    sec = max(0, int(seconds))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def aggregate_danmaku(dm: list[dict]) -> dict:
    """弹幕去重聚合 + 15 秒分时段高频词统计；总数少于 20 条时保留原样。"""
    if len(dm) < 20:
        return {"raw_mode": True, "merged": dm, "windows": []}

    # 全片去重合并（按小写归一化，保留首次出现的时间和展示文本）
    merged_map: dict[str, dict] = {}
    for row in dm:
        key = row["text"].strip().lower()
        if key not in merged_map:
            merged_map[key] = {"t": row["t"], "text": row["text"].strip(), "count": 1}
        else:
            merged_map[key]["count"] += 1
    merged = sorted(merged_map.values(), key=lambda r: r["t"])

    # 按 15 秒切分，统计出现 >= 2 次的高频词
    bins: dict[int, dict[str, dict]] = {}
    for row in dm:
        idx = int(max(0.0, row["t"]) // 15)
        key = row["text"].strip().lower()
        bucket = bins.setdefault(idx, {})
        if key not in bucket:
            bucket[key] = {"text": row["text"].strip(), "count": 1, "first_t": row["t"]}
        else:
            bucket[key]["count"] += 1

    windows: list[dict] = []
    for idx in sorted(bins):
        items = [v for v in bins[idx].values() if v["count"] >= 2]
        if not items:
            continue
        items.sort(key=lambda x: (-x["count"], x["first_t"]))
        windows.append({
            "start": idx * 15,
            "end": (idx + 1) * 15,
            "items": [{"text": it["text"], "count": it["count"]} for it in items],
        })

    return {"raw_mode": False, "merged": merged, "windows": windows}


# ---------------------------------------------------------------- frames

def frames(video: Path | None, workdir: Path, *, count: int) -> dict | None:
    if not video or not which("ffmpeg") or count <= 0:
        return None
    out = workdir / "grid.png"
    try:
        duration = float(run([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", str(video),
        ]).stdout.strip())
    except Exception:
        duration = 0.0

    step = max(1.0, round(duration / max(1, count), 1)) if duration > 0 else 10.0
    fps = f"1/{step}"

    # 先抽出单帧供 OCR 和统计实际帧数
    frame_dir = workdir / ".tmp" / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old in frame_dir.glob("frame_*.png"):
        old.unlink()
    try:
        run([
            "ffmpeg", "-y", "-v", "error", "-i", str(video),
            "-vf", f"fps={fps}",
            str(frame_dir / "frame_%04d.png"),
        ])
    except Exception as exc:
        log(f"frame extraction failed: {exc}")
        return None

    frame_files = sorted(frame_dir.glob("frame_*.png"))
    if not frame_files:
        return None

    cols = 6
    rows = max(1, (len(frame_files) + cols - 1) // cols)

    # 在每格左下角烧上 mm:ss 时间戳并拼成 contact sheet
    font_opt = "fontfile='C\\:/Windows/Fonts/arialbd.ttf':" if Path("C:/Windows/Fonts/arialbd.ttf").exists() else ""
    drawtext = (
        f"drawtext={font_opt}"
        "text='%{eif\\:trunc(t/60)\\:d\\:2}\\:%{eif\\:mod(trunc(t)\\,60)\\:d\\:2}':"
        "fontcolor=white:fontsize=18:box=1:boxcolor=black@0.65:boxborderw=4:x=6:y=h-th-6"
    )
    try:
        run([
            "ffmpeg", "-y", "-v", "error", "-i", str(video),
            "-vf", f"fps={fps},scale=440:-1,{drawtext},tile={cols}x{rows}",
            "-frames:v", "1", str(out),
        ])
    except Exception as exc:
        log(f"frame sheet failed: {exc}")
        return None

    if not out.exists():
        return None

    timestamps = [(i + 1, i * step, _fmt_mmss(i * step)) for i in range(len(frame_files))]
    index_lines = ["## 帧索引 / frame index", ""]
    for idx, _, ts in timestamps:
        index_lines.append(f"- [{ts}] 第 {idx} 格")
    (workdir / "frames.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    return {
        "grid": out,
        "cols": cols,
        "rows": rows,
        "step": step,
        "timestamps": timestamps,
        "frame_files": frame_files,
    }


_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _is_ocr_noise(text: str) -> bool:
    """判断 OCR 结果是不是颜文字/装饰符号一类的噪音。

    只按「符号占比」判，不按长度判：`/(v0v)1`、`(i·m.`、`.m.` 这类整条都是
    括号尖角波浪号，符号占比远超四成；而 `GPT`、`PV`、`opus 5.5`、`[Intro]`
    这些正常短词占比很低，不该被误杀。带中日韩文字的文本一律保留。
    """
    if _CJK_RE.search(text):
        return False
    return len(_PUNCT_RE.findall(text)) / max(len(text), 1) >= 0.4


def ocr_frames(frame_info: dict | None) -> list[dict]:
    """对抽帧得到的每一格跑 OCR，提取画面花字与字幕条。"""
    if not frame_info or not frame_info.get("frame_files"):
        return []
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        log("rapidocr_onnxruntime not installed; skipping on-screen OCR")
        return []

    log(f"running OCR on {len(frame_info['frame_files'])} frames ...")
    ocr = RapidOCR()
    rows: list[dict] = []
    prev_texts: set[str] = set()

    for frame_path, (_, t_sec, ts_str) in zip(frame_info["frame_files"], frame_info["timestamps"]):
        result, _ = ocr(str(frame_path))
        if not result:
            prev_texts = set()
            continue
        curr_set: set[str] = set()
        seen_in_frame: set[str] = set()
        for item in result:
            text = str(item[1]).strip()
            score = float(item[2])
            if score < 0.5 or len(text) < 2:
                continue
            # 丢掉纯数字/纯符号（如计时器）
            if not re.search(r"[^\W\d_]", text):
                continue
            # 丢掉颜文字/装饰符号（如 `/(v0v)1`、`(i·m.`）
            if _is_ocr_noise(text):
                continue
            curr_set.add(text)
            if text not in prev_texts and text not in seen_in_frame:
                seen_in_frame.add(text)
                rows.append({"t": round(t_sec, 1), "ts": ts_str, "text": text})
        prev_texts = curr_set

    log(f"OCR extracted {len(rows)} on-screen text lines")
    return rows


# ---------------------------------------------------------------- digest

def build_context(
    info: dict,
    tr: list[dict],
    dm: list[dict],
    frame_info: dict | None,
    ocr_rows: list[dict],
    outdir: Path,
) -> Path:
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
        low_count = sum(1 for r in tr if r.get("low_confidence"))
        if low_count > len(tr) / 2:
            lines.append("## 口播（识别不可靠，仅供参考） / transcript (unreliable)\n")
            lines.append("> ⚠️ 警告：超过一半的片段识别可信度低（多为演唱/BGM/多人抢话），以下内容极可能包含大量误识别，请勿当作原话引用，请结合画面文字与弹幕判断。\n")
        else:
            lines.append("## 口播全文 / transcript\n")
            if low_count > 0:
                lines.append("> 标 ⚠️ 的段落识别可信度低（多为演唱/BGM/多人抢话），请勿当作原话引用。\n")
        for row in tr:
            mark = " ⚠️" if row.get("low_confidence") else ""
            lines.append(f"[{row['start']:7.1f}] {row['text']}{mark}")
        lines.append("")

    if ocr_rows:
        lines.append("## 画面文字 / on-screen text\n")
        for row in ocr_rows:
            lines.append(f"- [{row['ts']}] {row['text']}")
        lines.append("")

    if dm:
        agg = aggregate_danmaku(dm)
        lines.append("## 弹幕 / danmaku (audience voice)\n")
        for row in agg["merged"]:
            cnt = row.get("count", 1)
            if cnt > 1:
                lines.append(f"[{row['t']:6.1f}] 「{row['text']}」×{cnt}")
            else:
                lines.append(f"[{row['t']:6.1f}] {row['text']}")
        lines.append("")

        if agg["windows"]:
            lines.append("## 高频弹幕 / danmaku spikes\n")
            for w in agg["windows"]:
                lines.append(f"### [{_fmt_mmss(w['start'])}-{_fmt_mmss(w['end'])}] 高频弹幕")
                for it in w["items"]:
                    lines.append(f"- 「{it['text']}」×{it['count']}")
                lines.append("")

    if frame_info:
        grid = frame_info["grid"]
        lines.append("## 画面 / frames\n")
        lines.append(
            f"contact sheet: `{grid.name}`"
            f"（{frame_info['rows']} 行 × {frame_info['cols']} 列，每格间隔约 {frame_info['step']} 秒，共 {len(frame_info['timestamps'])} 格，索引见 `frames.md`）"
        )
        lines.append("")
        lines.append("## 帧索引 / frame index\n")
        for idx, _, ts in frame_info["timestamps"]:
            lines.append(f"- [{ts}] 第 {idx} 格")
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
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="auto = try GPU (needs nvidia-cublas-cu12 + nvidia-cudnn-cu12), fall back to CPU")
    ap.add_argument("--frames", type=int, default=30, help="how many frames in the contact sheet (0 = skip)")
    ap.add_argument("--no-video", action="store_true", help="audio only, no frame sheet")
    ap.add_argument("--no-danmaku", action="store_true", help="skip danmaku")
    ap.add_argument("--no-ocr", action="store_true", help="skip on-screen text OCR")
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
    tr = transcribe(raw, workdir, model_name=args.model, model_dir=args.model_dir, lang=lang, device=args.device)

    dm = parse_danmaku(bundle["danmaku"])
    if dm:
        with io.open(workdir / "danmaku.txt", "w", encoding="utf-8") as fh:
            for row in dm:
                fh.write(f"[{row['t']:6.1f}] {row['text']}\n")

    frame_info = frames(bundle["video"], workdir, count=args.frames)
    ocr_rows = [] if args.no_ocr else ocr_frames(frame_info)
    ctx = build_context(info, tr, dm, frame_info, ocr_rows, workdir)

    log(f"done -> {ctx}")
    print()
    print(f"  context : {ctx}")
    print(f"  segments: {len(tr)}   danmaku: {len(dm)}   frames: {'yes' if frame_info else 'no'}   ocr: {len(ocr_rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
