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
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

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
    # 必须 resolve：yt-dlp 是 PyInstaller 打包的 exe，TMP 给相对路径时
    # 它会拿相对路径去 LoadLibrary 自己的 python310.dll，直接崩
    tmp = (workdir / ".tmp").resolve()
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


def _default_out_name(url_or_path: str, *, is_local: bool = False) -> str:
    """Derive a clean default output directory name from a URL or local path."""
    if is_local:
        stem = Path(url_or_path).stem
        clean = re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff-]+", "_", stem).strip("_")
        return clean[:60] or "local_video"

    # Bilibili: BV id or av id, plus optional ?p=N (N > 1)
    parsed = urlparse(url_or_path)
    qs = parse_qs(parsed.query)
    p_vals = qs.get("p") or qs.get("P") or []
    p_suffix = ""
    if p_vals and p_vals[0].isdigit() and int(p_vals[0]) > 1:
        p_suffix = f"_p{int(p_vals[0])}"

    bv_match = re.search(r"\b(BV[0-9A-Za-z]{10,12})\b", url_or_path)
    if bv_match:
        return f"{bv_match.group(1)}{p_suffix}"

    av_match = re.search(r"\bav(\d+)\b", url_or_path, flags=re.IGNORECASE)
    if av_match:
        return f"av{av_match.group(1)}{p_suffix}"

    # YouTube: 11-char video id
    yt_match = re.search(
        r"(?:[?&]v=|youtu\.be/|youtube\.com/shorts/)([0-9A-Za-z_-]{11})",
        url_or_path,
    )
    if yt_match:
        return yt_match.group(1)

    # Generic fallback: strip scheme & www prefix noise
    stripped = re.sub(r"^https?://(?:www\.)?", "", url_or_path, flags=re.IGNORECASE)
    clean = re.sub(r"[^0-9A-Za-z_-]+", "_", stripped).strip("_")
    return clean[-40:] or "video"


def _info_from_meta(meta: dict, fallback_url: str) -> dict:
    return {
        "title": meta.get("title") or "",
        "uploader": meta.get("uploader") or meta.get("channel") or "",
        "duration": meta.get("duration") or 0,
        "upload_date": meta.get("upload_date") or "",
        "view_count": meta.get("view_count"),
        "like_count": meta.get("like_count"),
        "description": (meta.get("description") or "")[:800],
        "webpage_url": meta.get("webpage_url") or fallback_url,
        "id": meta.get("id") or "",
        "extractor": meta.get("extractor_key") or "",
        "chapters": meta.get("chapters") or [],
    }


def _load_cache_meta(workdir: Path) -> dict:
    path = workdir / "cache_meta.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache_meta(workdir: Path, cache_meta: dict) -> None:
    path = workdir / "cache_meta.json"
    path.write_text(json.dumps(cache_meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _find_cached_audio(workdir: Path) -> Path | None:
    preferred = workdir / "audio.m4a"
    if preferred.is_file() and preferred.stat().st_size > 0:
        return preferred
    for cand in sorted(workdir.glob("audio.*")):
        if cand.name == "audio.raw":
            continue
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def _find_cached_danmaku(workdir: Path) -> Path | None:
    hits = sorted(workdir.glob("danmaku*.xml"))
    return hits[0] if hits else None


def _load_frame_info_from_cache(workdir: Path, *, ocr_raw: dict | None = None) -> dict | None:
    """Reconstruct frame_info metadata from existing grid*.png, frames.md, and/or ocr_raw.json."""
    grids: list[Path] = []
    single_grid = workdir / "grid.png"
    if single_grid.is_file():
        grids = [single_grid]
    else:
        grids = sorted(
            workdir.glob("grid_*.png"),
            key=lambda p: int(p.stem.split("_")[1]) if len(p.stem.split("_")) > 1 and p.stem.split("_")[1].isdigit() else 0,
        )
    if not grids:
        return None

    timestamps: list[tuple[int, float, str]] = []
    step = 0.0
    if ocr_raw and isinstance(ocr_raw.get("timestamps"), list):
        for item in ocr_raw["timestamps"]:
            if isinstance(item, list) and len(item) >= 3:
                timestamps.append((int(item[0]), float(item[1]), str(item[2])))
        step = float(ocr_raw.get("step") or 0.0)

    if not timestamps:
        frames_md = workdir / "frames.md"
        if frames_md.is_file():
            ts_re = re.compile(r"^\s*-\s*\[(\d{1,3}):(\d{2})\]\s*第\s*(\d+)\s*格")
            for line in frames_md.read_text(encoding="utf-8", errors="replace").splitlines():
                m = ts_re.match(line)
                if m:
                    mm, ss, idx = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    timestamps.append((idx, float(mm * 60 + ss), f"{mm:02d}:{ss:02d}"))

    if not timestamps:
        return None

    if step <= 0.0 and len(timestamps) >= 2:
        step = round(timestamps[1][1] - timestamps[0][1], 1)

    layout = _plan_grid_layout(len(timestamps))
    return {
        "grid": grids[0],
        "grids": grids,
        "cols": layout["cols"],
        "rows": layout["rows"],
        "tile_w": layout["tile_w"],
        "per_sheet": layout["per_sheet"],
        "step": step,
        "timestamps": timestamps,
        "frame_files": [],
    }


def fetch(
    url: str,
    workdir: Path,
    *,
    want_video: bool,
    want_danmaku: bool,
    force: bool = False,
    cache_meta: dict | None = None,
) -> dict:
    meta_path = workdir / "meta.json"
    meta: dict | None = None
    if not force and meta_path.is_file() and meta_path.stat().st_size > 0:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            log("cache hit: meta.json (skip yt-dlp metadata)")
        except Exception:
            meta = None

    if meta is None:
        if not which("yt-dlp"):
            raise SystemExit("yt-dlp not found in PATH")
        # --dump-single-json prints the whole entry as JSON on stdout
        proc = run([
            "yt-dlp", "-q", "--no-warnings", "--no-playlist", "--dump-single-json", url,
        ], timeout=180)
        meta = json.loads(proc.stdout)
        # bilibili sometimes wraps the entry in a single-item playlist
        if meta.get("_type") == "playlist" and meta.get("entries"):
            meta = meta["entries"][0]
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    info = _info_from_meta(meta, url)

    audio = None if force else _find_cached_audio(workdir)
    if audio is not None:
        log(f"cache hit: {audio.name} (skip audio download)")
    else:
        if not which("yt-dlp"):
            raise SystemExit("yt-dlp not found in PATH")
        audio = workdir / "audio.m4a"
        log("downloading audio ...")
        run([
            "yt-dlp", "-q", "--no-warnings", "--no-playlist", "-f", "bestaudio/best",
            "-o", str(audio), url,
        ], timeout=1800)
        if not audio.exists():
            candidates = [c for c in workdir.glob("audio.*") if c.name != "audio.raw"]
            if not candidates:
                raise RuntimeError("audio download produced no file")
            audio = candidates[0]

    video = None
    if want_video:
        cached_vid = workdir / "video.mp4"
        if not force and cached_vid.is_file() and cached_vid.stat().st_size > 0:
            video = cached_vid
            log("cache hit: video.mp4 (skip video download)")
        else:
            if not which("yt-dlp"):
                raise SystemExit("yt-dlp not found in PATH")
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
        cached_dm = None if force else _find_cached_danmaku(workdir)
        if cached_dm is not None:
            danmaku = cached_dm
            log(f"cache hit: {cached_dm.name} (skip danmaku fetch)")
            if cache_meta is not None:
                cache_meta["danmaku_fetched"] = True
        elif not force and cache_meta and cache_meta.get("danmaku_fetched"):
            log("cache hit: danmaku previously checked (empty, skip fetch)")
        else:
            if not which("yt-dlp"):
                raise SystemExit("yt-dlp not found in PATH")
            log("fetching danmaku ...")
            try:
                run([
                    "yt-dlp", "-q", "--no-warnings", "--no-playlist", "--skip-download",
                    "--write-subs", "--sub-langs", "danmaku", "--sub-format", "xml",
                    "-o", str(workdir / "danmaku"), url,
                ], timeout=300)
                danmaku = _find_cached_danmaku(workdir)
                if cache_meta is not None:
                    cache_meta["danmaku_fetched"] = True
            except Exception as exc:
                log(f"danmaku unavailable: {exc}")

    return {"info": info, "audio": audio, "video": video, "danmaku": danmaku}


def load_local_video(video_path: Path, *, want_video: bool) -> dict:
    """Build a fetch-compatible bundle from a local video file without invoking yt-dlp."""
    resolved = video_path.resolve()
    duration = 0.0
    if which("ffprobe"):
        try:
            duration = float(run([
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=nw=1:nk=1", str(resolved),
            ]).stdout.strip())
        except Exception:
            duration = 0.0
    info = {
        "title": resolved.stem,
        "uploader": "",
        "duration": duration,
        "upload_date": "",
        "view_count": None,
        "like_count": None,
        "description": "",
        "webpage_url": str(resolved),
        "id": resolved.stem,
        "extractor": "local",
    }
    return {
        "info": info,
        "audio": resolved,
        "video": resolved if want_video else None,
        "danmaku": None,
    }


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


def _is_chinese_lang(lang: str | None) -> bool:
    """仅当 whisper 检测到的语种为中文（zh）时才允许跑 opencc 简繁转换。"""
    code = (lang or "").strip().lower().replace("_", "-").split("-")[0]
    return code == "zh"


def maybe_to_simplified(text: str, lang: str | None, cc=None) -> str:
    """按语种决定是否做 t2s 简繁统一；非中文（如 ja/en）原样返回，避免把日语汉字转坏。"""
    if not _is_chinese_lang(lang):
        return text
    if cc is None:
        try:
            from opencc import OpenCC
            cc = OpenCC("t2s")
        except ImportError:
            return text
    return cc.convert(text)


_PROMO_LINE_RE = re.compile(
    r"(?:一键三连|点赞|投币|收藏|转发|关注|QQ群|微信群|公众号|商务合作|下载链接|网盘|粉丝群|加群|交流群|联系方式|充电|赞赏|求三连|三连支持)",
    flags=re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+", flags=re.IGNORECASE)
_TIMESTAMP_INLINE_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_BRACKET_PHRASE_RE = re.compile(r"[《「【\[]([^》」】\]]{2,20})[》」】\]]")
_EMOJI_STRIP_RE = re.compile(r"[\U00010000-\U0010ffff]+", flags=re.UNICODE)


def _clean_prompt_text(text: str) -> str:
    s = _URL_RE.sub(" ", text)
    s = _TIMESTAMP_INLINE_RE.sub(" ", s)
    s = _EMOJI_STRIP_RE.sub("", s)
    s = re.sub(r"[!！?？~～·•=*#_]{2,}", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


_LOCAL_PLACEHOLDER_STEMS = {"video", "audio", "clip", "output", "out", "test", "sample", "movie", "record"}


def _build_initial_prompt(info: dict, *, max_len: int = 140) -> str:
    """Build a compact Whisper initial_prompt (<=140 chars) from title + description."""
    title = _clean_prompt_text(str(info.get("title") or ""))
    if info.get("extractor") == "local" and title.lower() in _LOCAL_PLACEHOLDER_STEMS:
        title = ""
    desc_raw = str(info.get("description") or "")[:400]
    desc_lines = [
        _clean_prompt_text(ln)
        for ln in desc_raw.splitlines()
        if ln.strip() and not _PROMO_LINE_RE.search(ln)
    ]
    desc_clean = " ".join(ln for ln in desc_lines if ln)

    extras: list[str] = []
    seen_lower: set[str] = set()
    title_lower = title.lower()

    def _add_extra(tok: str) -> None:
        t = tok.strip(" \t\r\n.,;:!?()[]{}'\"/\\")
        if len(t) < 2 or len(t) > 24:
            return
        tl = t.lower()
        if tl in seen_lower or tl in title_lower or tl in _COMMON_NON_PROPER_EN:
            return
        if re.search(r"\.(?:com|org|net|cn|io|tv)$", tl):
            return
        if _PROMO_LINE_RE.search(t):
            return
        seen_lower.add(tl)
        extras.append(t)

    # Extract technical/English proper nouns from description
    for m in _TECH_PROPER_RE.finditer(desc_clean):
        _add_extra(m.group(0))
    # Extract bracketed key phrases from description
    for m in _BRACKET_PHRASE_RE.finditer(desc_clean):
        _add_extra(m.group(1))

    if not title and not extras:
        return ""

    parts: list[str] = []
    if title:
        parts.append(title)
    if extras:
        parts.append("关键词：" + "、".join(extras))
    prompt = "。".join(parts) if len(parts) > 1 else parts[0]

    if len(prompt) <= max_len:
        return prompt
    # Truncate cleanly at punctuation/space boundary
    cut = prompt[:max_len]
    for sep in ("、", "。", "，", " ", "/"):
        idx = cut.rfind(sep)
        if idx >= int(max_len * 0.65):
            return cut[:idx].rstrip("、。， /")
    return cut.rstrip("、。， /")


def _hash_prompt(prompt: str) -> str:
    if not prompt:
        return ""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def _build_hotwords(info: dict, *, max_terms: int = 12) -> str:
    """Extract concise space-separated proper nouns from title+description for Whisper hotwords."""
    title = _clean_prompt_text(str(info.get("title") or ""))
    if info.get("extractor") == "local" and title.lower() in _LOCAL_PLACEHOLDER_STEMS:
        title = ""
    desc_raw = str(info.get("description") or "")[:400]
    desc_clean = " ".join(
        _clean_prompt_text(ln)
        for ln in desc_raw.splitlines()
        if ln.strip() and not _PROMO_LINE_RE.search(ln)
    )
    combined = f"{title}\n{desc_clean}"
    terms: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip(" \t\r\n.,;:!?()[]{}'\"/\\|·•")
        if len(t) < 2 or len(t) > 24:
            return
        tl = t.lower()
        if tl in seen or tl in _COMMON_NON_PROPER_EN or tl in _GLOSSARY_STOPWORDS:
            return
        if re.search(r"\.(?:com|org|net|cn|io|tv)$", tl):
            return
        seen.add(tl)
        terms.append(t)

    # Collect bracketed phrases first so individual words inside them aren't duplicated
    for m in _BRACKET_PHRASE_RE.finditer(combined):
        _add(m.group(1))
    phrase_words: set[str] = set()
    for term in terms:
        for w in re.findall(r"[A-Za-z0-9._-]+", term.lower()):
            phrase_words.add(w)
    # ASCII / tech proper nouns (CJK-boundary safe), skipping words already covered by collected phrases
    for m in re.finditer(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9._-]{1,23}(?![A-Za-z0-9])", combined):
        tok = m.group(0)
        if tok.lower() in phrase_words:
            continue
        _add(tok)
    # Short CJK brand tokens immediately before 启动器/整合包/工作台/引擎/插件/模型
    for m in re.finditer(r"([\u4e00-\u9fff]{2,4})(?=启动器|整合包|工作台|引擎|插件|模型)", title):
        _add(m.group(1))

    return " ".join(terms[:max_terms])


def transcribe(
    raw: Path,
    outdir: Path,
    *,
    model_name: str,
    model_dir: str | None,
    lang: str | None,
    device: str = "auto",
    initial_prompt: str | None = None,
    hotwords: str | None = None,
) -> tuple[list[dict], dict]:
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
    transcribe_kwargs: dict = {
        "language": lang,
        "vad_filter": True,
        "beam_size": 5,
        "condition_on_previous_text": False,
        "word_timestamps": True,
    }
    if initial_prompt and initial_prompt.strip():
        clean_p = initial_prompt.strip()
        transcribe_kwargs["initial_prompt"] = clean_p
        log(f"whisper initial_prompt ({len(clean_p)} chars): {clean_p[:80]}{'...' if len(clean_p) > 80 else ''}")
    if hotwords and hotwords.strip():
        clean_hw = hotwords.strip()
        transcribe_kwargs["hotwords"] = clean_hw
        log(f"whisper hotwords: {clean_hw}")
    segments, info = model.transcribe(samples, **transcribe_kwargs)

    detected_lang = (getattr(info, "language", None) or lang or "").strip()
    detected_prob = round(float(getattr(info, "language_probability", 0.0) or 0.0), 2)
    lang_info = {"language": detected_lang, "probability": detected_prob}
    log(f"detected language: {detected_lang or 'unknown'} (p={detected_prob:.2f})")

    # 仅在检测语种为中文时做简繁统一（t2s），避免把日语等非中文汉字改坏
    cc = None
    if _is_chinese_lang(detected_lang):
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
            text = maybe_to_simplified(text, detected_lang, cc=cc)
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
    return rows, lang_info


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


_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_EMOTION_SINGLE_CHARS = set("？?!！唉哎哇啊牛强绝赞哭惨痛燃神草")


def _is_danmaku_noise(text: str) -> bool:
    """过滤无意义的极短弹幕（如 `.`、`11`、`hd`、`zx`、`.0`、`；【】`），保留情绪明确的短弹幕（如 `？`、`啊？`、`唉`）。"""
    s = text.strip()
    if not s:
        return True
    # 含问号/感叹号视为明确情绪表达（如 `？`、`啊？`、`！`）
    if re.search(r"[?？!！]", s):
        return False
    # 纯符号（不含问号/感叹号）
    if re.fullmatch(r"[\W_]+", s):
        return True
    # 长度 <= 2 且不含中日韩字符（如 `1`、`11`、`hd`、`zx`、`.0`）
    if len(s) <= 2 and not _CJK_RE.search(s):
        return True
    # 去掉标点后仅剩 1 个非情绪单字（如 `我`、`雨`、`看，`）
    core = re.sub(r"[\W_]+", "", s)
    if len(core) == 1 and core not in _EMOTION_SINGLE_CHARS:
        return True
    return False


def _danmaku_info_score(text: str) -> tuple[int, int]:
    """评估单条弹幕的信息量（去标点后不同字数 + 截断字长），避免长串问号/重复符号霸榜。"""
    core = re.sub(r"[\W_]+", "", text.strip())
    return (len(set(core)), min(len(core), 40))


def aggregate_danmaku(dm: list[dict], *, max_lines: int | None = None) -> dict:
    """弹幕去重聚合 + 15 秒分时段高频 + 长片时间分桶采样与总行数预算控制。

    - 总数 < 20 条：保留原样（避免过度处理丢信息）。
    - 总数 >= 20 条：过滤极短噪音；全片去重保留所有 count>=2 的共识弹幕；
      当唯一条数过多或触发 max_lines 预算时，对 count==1 按 1–2 分钟时间桶采样，
      每桶优先挑信息量高（长且有实质内容）的条目，确保全片时间均匀覆盖，
      并由 max_lines 兜底控制弹幕节 + 高频弹幕节不超过全文 25%。
    """
    if len(dm) < 20:
        return {
            "raw_mode": True,
            "total_raw": len(dm),
            "merged": dm,
            "windows": [],
            "sampled": False,
            "consensus_count": 0,
            "single_count": len(dm),
            "bucket_sec": 0,
        }

    clean = [row for row in dm if not _is_danmaku_noise(row["text"])]
    if not clean:
        clean = dm

    # 全片去重合并（按小写归一化，保留首次出现的时间和展示文本）
    merged_map: dict[str, dict] = {}
    for row in clean:
        txt = row["text"].strip()
        key = txt.lower()
        if key not in merged_map:
            merged_map[key] = {"t": row["t"], "text": txt, "count": 1}
        else:
            merged_map[key]["count"] += 1
    all_merged = sorted(merged_map.values(), key=lambda r: r["t"])
    consensus = [r for r in all_merged if r["count"] >= 2]
    singles = [r for r in all_merged if r["count"] == 1]

    # 按 15 秒切分，统计出现 >= 2 次的高频词
    bins: dict[int, dict[str, dict]] = {}
    for row in clean:
        idx = int(max(0.0, row["t"]) // 15)
        txt = row["text"].strip()
        key = txt.lower()
        bucket = bins.setdefault(idx, {})
        if key not in bucket:
            bucket[key] = {"text": txt, "count": 1, "first_t": row["t"]}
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

    def _window_lines(ws: list[dict]) -> int:
        return 0 if not ws else 2 + sum(2 + len(w["items"]) for w in ws)

    # 若指定了总行数预算，先为高频弹幕分配不超过 35% 的预算，按爆发总次数挑最具代表性的时段
    if max_lines is not None and windows:
        spikes_budget = max(12, int(max_lines * 0.35))
        if _window_lines(windows) > spikes_budget:
            ranked = sorted(
                windows,
                key=lambda w: (-sum(it["count"] for it in w["items"]), w["start"]),
            )
            chosen: list[dict] = []
            used = 2  # "## 高频弹幕..." + 空行
            for w in ranked:
                trimmed = {
                    "start": w["start"],
                    "end": w["end"],
                    "items": w["items"][:4],
                }
                cost = 2 + len(trimmed["items"])
                if used + cost <= spikes_budget:
                    chosen.append(trimmed)
                    used += cost
            chosen.sort(key=lambda w: w["start"])
            windows = chosen

    spikes_lines = _window_lines(windows)
    # 留出 "## 弹幕" 标题、说明行、空行共 4 行开销
    list_budget = None if max_lines is None else max(10, max_lines - spikes_lines - 4)

    need_sample = (len(all_merged) > 60) or (list_budget is not None and len(all_merged) > list_budget)
    span = max((r["t"] for r in clean), default=0.0)
    bucket_sec = 120 if span >= 600 else 60

    if not need_sample:
        selected_consensus = consensus
        selected_singles = singles
        sampled = False
    else:
        sampled = True
        # 共识弹幕全部保留；仅当连共识本身都超过总预算时才按频次兜底截断
        if list_budget is not None and len(consensus) > list_budget:
            selected_consensus = sorted(
                sorted(consensus, key=lambda r: (-r["count"], r["t"]))[:list_budget],
                key=lambda r: r["t"],
            )
        else:
            selected_consensus = consensus

        if list_budget is not None:
            singles_budget = max(0, list_budget - len(selected_consensus))
        else:
            singles_budget = 48

        # 对 count==1 按 1-2 分钟时间分桶采样，优先留信息量高的条目
        s_buckets: dict[int, list[dict]] = {}
        for row in singles:
            b_idx = int(max(0.0, row["t"]) // bucket_sec)
            s_buckets.setdefault(b_idx, []).append(row)

        selected_singles = []
        if singles_budget > 0 and s_buckets:
            bucket_keys = sorted(s_buckets)
            n_buckets = len(bucket_keys)
            if singles_budget < n_buckets:
                # 预算极紧时等间隔选桶，确保从片头到片尾都有代表
                step_b = n_buckets / singles_budget
                picked_keys = [bucket_keys[min(n_buckets - 1, int(i * step_b))] for i in range(singles_budget)]
                for bk in picked_keys:
                    best = max(s_buckets[bk], key=lambda r: (_danmaku_info_score(r["text"]), -r["t"]))
                    selected_singles.append(best)
            else:
                per_bucket = min(5, max(1, singles_budget // n_buckets))
                for bk in bucket_keys:
                    ranked_items = sorted(
                        s_buckets[bk],
                        key=lambda r: (_danmaku_info_score(r["text"]), -r["t"]),
                        reverse=True,
                    )
                    selected_singles.extend(ranked_items[:per_bucket])

    merged = sorted(selected_consensus + selected_singles, key=lambda r: r["t"])
    return {
        "raw_mode": False,
        "total_raw": len(dm),
        "merged": merged,
        "windows": windows,
        "sampled": sampled,
        "consensus_count": len(selected_consensus),
        "single_count": len(selected_singles),
        "bucket_sec": bucket_sec,
    }


# ---------------------------------------------------------------- frames

def _plan_grid_layout(n_frames: int) -> dict:
    """根据抽帧总数动态规划拼图列数、单格宽度、时间戳字号与拆图张数（>120 格拆多张）。"""
    if n_frames <= 36:
        cols, tile_w, font_size, sheets = 6, 440, 18, 1
    elif n_frames <= 64:
        cols, tile_w, font_size, sheets = 8, 360, 16, 1
    elif n_frames <= 120:
        cols, tile_w, font_size, sheets = 10, 320, 15, 1
    else:
        cols, tile_w, font_size = 10, 320, 15
        sheets = math.ceil(n_frames / 120)

    per_sheet_target = math.ceil(n_frames / sheets)
    rows = max(1, math.ceil(per_sheet_target / cols))
    return {
        "cols": cols,
        "rows": rows,
        "tile_w": tile_w,
        "font_size": font_size,
        "sheets": sheets,
        "per_sheet": cols * rows,
    }


def _calc_frame_step(duration: float, count: int, max_gap: float) -> float:
    """结合目标帧数与最大间隔上限计算抽帧步长（秒）。"""
    if duration <= 0:
        return 10.0
    target_count = max(1, count)
    if max_gap > 0:
        target_count = max(target_count, math.ceil(duration / max_gap))
    step = max(1.0, round(duration / target_count, 1))
    if max_gap > 0 and step > max_gap:
        step = float(max_gap)
    return step


def _load_pil_font(font_size: int):
    """Load a bold sans-serif font for contact sheet timestamps, falling back to default."""
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, font_size)
            except OSError:
                continue
    return ImageFont.load_default()


def _build_sheets_pil(
    frame_files: list[Path],
    timestamps: list[tuple[int, float, str]],
    outdir: Path,
    *,
    layout: dict,
    single_name: str | None = "grid.png",
    multi_prefix: str = "grid",
) -> list[Path]:
    """Assemble contact sheets with PIL and burn real mm:ss timestamps on each tile."""
    from PIL import Image, ImageDraw

    if not frame_files:
        return []

    with Image.open(frame_files[0]) as sample:
        orig_w, orig_h = sample.size

    tile_w = layout["tile_w"]
    tile_h = max(1, round(orig_h * tile_w / max(orig_w, 1)))
    cols = layout["cols"]
    per_sheet = layout["per_sheet"]
    font_size = layout["font_size"]
    n_sheets = max(1, math.ceil(len(frame_files) / per_sheet))
    font = _load_pil_font(font_size)
    resample = getattr(Image, "Resampling", Image).BILINEAR

    grids: list[Path] = []
    for s_idx in range(n_sheets):
        start = s_idx * per_sheet
        end = start + per_sheet
        chunk_files = frame_files[start:end]
        chunk_ts = timestamps[start:end]
        sheet_rows = max(1, math.ceil(len(chunk_files) / cols))
        canvas = Image.new("RGB", (cols * tile_w, sheet_rows * tile_h), (0, 0, 0))

        for local_i, (fp, (_, _, ts_str)) in enumerate(zip(chunk_files, chunk_ts)):
            with Image.open(fp) as im:
                tile = im.convert("RGBA").resize((tile_w, tile_h), resample)

            overlay = Image.new("RGBA", (tile_w, tile_h), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            bbox = draw.textbbox((0, 0), ts_str, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            pad = 4
            tx = 6
            ty = max(pad, tile_h - th - 6)
            box = (
                max(0, tx - pad),
                max(0, ty - pad),
                min(tile_w, tx + tw + pad),
                min(tile_h, ty + th + pad),
            )
            draw.rectangle(box, fill=(0, 0, 0, 166))
            draw.text((tx - bbox[0], ty - bbox[1]), ts_str, font=font, fill=(255, 255, 255, 255))

            tile_rgb = Image.alpha_composite(tile, overlay).convert("RGB")
            gx = (local_i % cols) * tile_w
            gy = (local_i // cols) * tile_h
            canvas.paste(tile_rgb, (gx, gy))

        if n_sheets == 1 and single_name:
            out_path = outdir / single_name
        else:
            out_path = outdir / f"{multi_prefix}_{s_idx + 1}.png"
        canvas.save(out_path, format="PNG")
        grids.append(out_path)

    return grids


def _detect_scene_timestamps(
    video: Path,
    *,
    scene_threshold: float = 0.35,
    timeout: int = 600,
) -> list[float]:
    """Run ffmpeg scene-change detection and return real pts_time values."""
    vf = f"select='gt(scene,{scene_threshold})',showinfo"
    cmd = [
        "ffmpeg", "-hide_banner", "-i", str(video),
        "-vf", vf, "-fps_mode", "vfr", "-f", "null", "-",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        # Fallback for older ffmpeg without -fps_mode
        cmd_legacy = [
            "ffmpeg", "-hide_banner", "-i", str(video),
            "-vf", vf, "-vsync", "vfr", "-f", "null", "-",
        ]
        proc = subprocess.run(
            cmd_legacy,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg scene detection failed ({proc.returncode})")
    pts = [float(m.group(1)) for m in re.finditer(r"pts_time:(\d+(?:\.\d+)?)", proc.stderr or "")]
    return sorted(set(round(t, 2) for t in pts if t >= 0.0))


def _plan_hybrid_timestamps(
    scene_pts: list[float],
    duration: float,
    *,
    count: int,
    max_gap: float,
    min_scene_gap: float = 2.0,
    hard_cap: int = 180,
) -> list[float]:
    """Merge scene-change timestamps with min-scene-gap suppression, cap, and uniform max-gap fill."""
    dur = max(float(duration or 0.0), 0.0)
    # 1. Suppress rapid-cut bursts closer than min_scene_gap
    filtered: list[float] = []
    for t in sorted(scene_pts):
        if dur > 0 and t > dur - 0.1:
            continue
        if not filtered or (t - filtered[-1]) >= min_scene_gap:
            filtered.append(t)

    # 2. Cap raw scene frames before gap-filling so fast-cut MVs don't explode
    if max_gap > 0 and dur > 0:
        soft_cap = min(hard_cap, max(count * 2, int(math.ceil(dur / max_gap) * 1.5)))
    else:
        soft_cap = min(hard_cap, max(count * 2, 60))

    if len(filtered) > soft_cap:
        # Uniformly subsample preserving first & last
        idxs = [round(i * (len(filtered) - 1) / (soft_cap - 1)) for i in range(soft_cap)]
        filtered = [filtered[i] for i in sorted(set(idxs))]

    # Always include t=0.0 anchor
    anchors = sorted(set([0.0] + filtered))

    # 3. Uniform gap-filling for any span > max_gap (including [last, duration])
    eff_gap = max_gap if max_gap > 0 else (_calc_frame_step(dur, count, 0) if dur > 0 else 15.0)
    filled: list[float] = [anchors[0]]
    boundaries = anchors + ([dur] if dur > anchors[-1] + 0.5 else [])
    for a, b in zip(boundaries, boundaries[1:]):
        span = b - a
        if span > eff_gap and eff_gap > 0:
            n_insert = int(math.ceil(span / eff_gap)) - 1
            step = span / (n_insert + 1)
            for k in range(1, n_insert + 1):
                filled.append(round(a + k * step, 2))
        if b < dur - 0.1 or b in anchors:
            filled.append(round(b, 2))

    # 4. If static/short video still has fewer frames than target count, top up with uniform anchors
    if dur > 0 and count > 1 and len(filled) < min(count, hard_cap):
        u_step = _calc_frame_step(dur, count, max_gap)
        t_cur = 0.0
        while t_cur < dur - 0.1 and len(filled) < hard_cap:
            if all(abs(t_cur - x) >= min(min_scene_gap, u_step * 0.5) for x in filled):
                filled.append(round(t_cur, 2))
            t_cur += u_step

    result = sorted(set(round(t, 2) for t in filled if 0.0 <= t <= max(dur, 0.0)))
    if len(result) > hard_cap:
        idxs = [round(i * (len(result) - 1) / (hard_cap - 1)) for i in range(hard_cap)]
        result = [result[i] for i in sorted(set(idxs))]
    return result or [0.0]


def _extract_frames_at_timestamps(
    video: Path,
    frame_dir: Path,
    timestamps_sec: list[float],
) -> tuple[list[Path], list[tuple[int, float, str]]]:
    """Extract individual frames at exact timestamps using fast ffmpeg input seeking."""
    frame_files: list[Path] = []
    ts_tuples: list[tuple[int, float, str]] = []
    for idx, t_sec in enumerate(timestamps_sec, start=1):
        out_path = frame_dir / f"frame_{idx:04d}.png"
        try:
            run([
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{t_sec:.3f}",
                "-i", str(video),
                "-frames:v", "1",
                str(out_path),
            ], timeout=60)
        except Exception as exc:
            log(f"hybrid frame seek at {t_sec:.2f}s failed: {exc}")
            continue
        if out_path.is_file() and out_path.stat().st_size > 0:
            frame_files.append(out_path)
            ts_tuples.append((len(frame_files), float(t_sec), _fmt_mmss(float(t_sec))))
    return frame_files, ts_tuples


def frames(
    video: Path | None,
    workdir: Path,
    *,
    count: int,
    max_gap: float = 15.0,
    sheet_engine: str = "pil",
    frame_strategy: str = "uniform",
    scene_threshold: float = 0.35,
    min_scene_gap: float = 2.0,
) -> dict | None:
    if not video or not which("ffmpeg") or count <= 0:
        return None
    try:
        duration = float(run([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", str(video),
        ]).stdout.strip())
    except Exception:
        duration = 0.0

    # 先抽出单帧供 OCR 和统计实际帧数
    frame_dir = workdir / ".tmp" / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old in frame_dir.glob("frame_*.png"):
        old.unlink()

    if frame_strategy == "hybrid":
        if sheet_engine == "ffmpeg":
            log("hybrid frame strategy requires PIL sheet for accurate non-uniform timestamps; switching sheet_engine to pil")
            sheet_engine = "pil"
        log(f"detecting scene changes (threshold={scene_threshold}, min_gap={min_scene_gap}s) ...")
        try:
            scene_pts = _detect_scene_timestamps(video, scene_threshold=scene_threshold)
        except Exception as exc:
            log(f"scene detection failed ({exc}); falling back to uniform sampling")
            scene_pts = []
        planned_ts = _plan_hybrid_timestamps(
            scene_pts,
            duration,
            count=count,
            max_gap=max_gap,
            min_scene_gap=min_scene_gap,
        )
        log(f"hybrid frame plan: {len(scene_pts)} scene cuts -> {len(planned_ts)} frames (max_gap={max_gap}s)")
        frame_files, timestamps = _extract_frames_at_timestamps(video, frame_dir, planned_ts)
        if not frame_files:
            return None
        step = round(duration / max(len(frame_files), 1), 1) if duration > 0 else max_gap
    else:
        step = _calc_frame_step(duration, count, max_gap)
        fps = f"1/{step}"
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
        timestamps = [(i + 1, i * step, _fmt_mmss(i * step)) for i in range(len(frame_files))]

    layout = _plan_grid_layout(len(frame_files))
    cols, rows = layout["cols"], layout["rows"]
    tile_w, font_size = layout["tile_w"], layout["font_size"]
    sheets = layout["sheets"]

    # 在每格左下角烧上 mm:ss 时间戳并拼成 contact sheet（超过 120 格自动拆成 grid_1.png / grid_2.png）
    grids: list[Path] = []
    use_ffmpeg = sheet_engine == "ffmpeg"
    if not use_ffmpeg:
        try:
            grids = _build_sheets_pil(
                frame_files,
                timestamps,
                workdir,
                layout=layout,
                single_name="grid.png",
                multi_prefix="grid",
            )
        except ImportError:
            log("Pillow not installed; falling back to ffmpeg contact sheet")
            use_ffmpeg = True
        except Exception as exc:
            log(f"PIL frame sheet failed: {exc}")
            return None

    if use_ffmpeg:
        font_opt = "fontfile='C\\:/Windows/Fonts/arialbd.ttf':" if Path("C:/Windows/Fonts/arialbd.ttf").exists() else ""
        drawtext = (
            f"drawtext={font_opt}"
            "text='%{eif\\:trunc(t/60)\\:d\\:2}\\:%{eif\\:mod(trunc(t)\\,60)\\:d\\:2}':"
            f"fontcolor=white:fontsize={font_size}:box=1:boxcolor=black@0.65:boxborderw=4:x=6:y=h-th-6"
        )
        vf = f"fps={fps},scale={tile_w}:-1,{drawtext},tile={cols}x{rows}"
        try:
            if sheets == 1:
                out = workdir / "grid.png"
                run([
                    "ffmpeg", "-y", "-v", "error", "-i", str(video),
                    "-vf", vf, "-frames:v", "1", str(out),
                ])
                grids = [out] if out.exists() else []
            else:
                out_pattern = workdir / "grid_%d.png"
                run([
                    "ffmpeg", "-y", "-v", "error", "-i", str(video),
                    "-vf", vf, str(out_pattern),
                ])
                grids = sorted(
                    workdir.glob("grid_*.png"),
                    key=lambda p: int(p.stem.split("_")[1]) if p.stem.split("_")[1].isdigit() else 0,
                )
        except Exception as exc:
            log(f"frame sheet failed: {exc}")
            return None

    if not grids:
        return None
    per_sheet = layout["per_sheet"]
    index_lines = ["## 帧索引 / frame index", ""]
    for idx, _, ts in timestamps:
        if len(grids) > 1:
            s_idx = (idx - 1) // per_sheet
            local_idx = (idx - 1) % per_sheet + 1
            sheet_name = grids[min(s_idx, len(grids) - 1)].name
            index_lines.append(f"- [{ts}] 第 {idx} 格（`{sheet_name}` 第 {local_idx} 格）")
        else:
            index_lines.append(f"- [{ts}] 第 {idx} 格")
    (workdir / "frames.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    return {
        "grid": grids[0],
        "grids": grids,
        "cols": cols,
        "rows": rows,
        "tile_w": tile_w,
        "per_sheet": per_sheet,
        "step": step,
        "timestamps": timestamps,
        "frame_files": frame_files,
    }


def _is_ocr_noise(text: str) -> bool:
    """判断 OCR 结果是不是颜文字/装饰符号一类的噪音。

    只按「符号占比」判，不按长度判：`/(v0v)1`、`(i·m.`、`.m.` 这类整条都是
    括号尖角波浪号，符号占比远超四成；而 `GPT`、`PV`、`opus 5.5`、`[Intro]`
    这些正常短词占比很低，不该被误杀。带中日韩文字的文本一律保留。
    """
    if _CJK_RE.search(text):
        return False
    return len(_PUNCT_RE.findall(text)) / max(len(text), 1) >= 0.4


def _box_rect(box) -> tuple[float, float, float, float] | None:
    """把 RapidOCR 的四点框 [ [x,y], [x,y], [x,y], [x,y] ] 压成 (x, y, w, h)。"""
    try:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
    except (TypeError, ValueError, IndexError):
        return None
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def _detect_watermarks(rows: list[dict], *, total_frames: int) -> set[str]:
    """找出画面里「像水印」的文字块，返回要丢弃的 row id 集合。

    判据是「行为」而不是「文字」，换个 UP 主不用改代码。先按**位置**聚类
    （同一块地方反复出现的文字），再逐簇判断：

      1. 位置固定   —— 簇内中心点漂移 < 画面宽高的 3%
      2. 长时间存在 —— 出现在 >= 30% 的帧里
      3. 贴边       —— 落在顶部 / 底部 / 左右两侧的窄带，或四角
      4. 内容是同一串字 —— 簇内文本互相高度相似（平均 >= 0.6）

    第 4 条是分水岭，也是 Rion 指出的关键补丁：底边硬字幕同样「位置固定、
    长期存在、贴边」，光靠前三条会把正文误杀。区别在于**字幕在换句**（簇内
    文本互不相似），**水印只是 OCR 在抖**（同一串字认成几十种写法，相似度高）。

    注意不能按文本聚组 —— 水印恰恰因为抖动，每种写法只出现在少数帧里，
    按文本分组会漏掉它。
    """
    if not rows or total_frames <= 0:
        return set()

    fw = rows[0].get("frame_w") or 1
    fh = rows[0].get("frame_h") or 1
    band_x = fw * 0.18   # 左右窄带宽度
    band_y = fh * 0.14   # 上下窄带高度
    row_tol = fh * 0.05  # 同一行的 y 容差

    # 按「同一行 + x 区间重叠」聚类。
    # 不能用中心点距离：OCR 框的 x 起点随字数抖动（「对着骷髅弹吉他」比
    # 「对着骷弹吉他」宽），中心点差上百像素，会把同一块水印拆成几簇，
    # 每簇帧数都够不到门槛。区间重叠才稳。
    #
    # 但光看「有交集」会把顶部偶尔飘过的横幅大字并进来（Rion 指出的边界），
    # 所以加两条约束：IoU >= 0.35，且两框宽度差不超过 2.5 倍。
    clusters: list[dict] = []
    for r in sorted(rows, key=lambda x: (x["y"] + x["h"] / 2, x["x"])):
        cy = r["y"] + r["h"] / 2
        for c in clusters:
            if abs(cy - c["cy"]) > row_tol:
                continue
            lo, hi = r["x"], r["x"] + r["w"]
            clo, chi = c["x"], c["x"] + c["w"]
            inter = min(hi, chi) - max(lo, clo)
            if inter <= 0:
                continue
            union = max(hi, chi) - min(lo, clo)
            if union <= 0 or inter / union < 0.35:
                continue
            # 宽度差太多 → 不是一个东西（大字横幅 vs 小水印）
            if max(r["w"], c["w"]) > min(r["w"], c["w"]) * 2.5:
                continue
            c["items"].append(r)
            n = len(c["items"])
            c["cy"] += (cy - c["cy"]) / n
            c["x"] = min(c["x"], r["x"])
            c["w"] = max(c["x"] + c["w"], hi) - c["x"]
            break
        else:
            clusters.append({"cy": cy, "x": r["x"], "w": r["w"], "items": [r]})

    drop: set[str] = set()
    # 门槛不再单卡帧数占比（Rion 指出：暗场多、OCR 偶尔扫不到水印的片子，
    # 总检出帧数可能刚好卡在 30% 线下）。改成「帧数占比」或「时间跨度」任一够就进：
    # 水印的特征是贯穿全片，不是「每一帧都在」。
    span_total = max((r["t"] for r in rows), default=0.0)
    min_ratio = 0.15
    min_span = span_total * 0.50

    for c in clusters:
        items = c["items"]
        frames_hit = len({it["t"] for it in items})
        t_lo = min(it["t"] for it in items)
        t_hi = max(it["t"] for it in items)
        span = t_hi - t_lo
        # 帧数够多 或 时间跨度够长（贯穿全片）都算「长时间存在」
        if frames_hit < max(3, int(total_frames * min_ratio)) and span < min_span:
            continue

        cx = [it["x"] + it["w"] / 2 for it in items]
        cy = [it["y"] + it["h"] / 2 for it in items]
        if (max(cx) - min(cx)) > fw * 0.20 or (max(cy) - min(cy)) > fh * 0.06:
            continue  # 位置在漂 → 游走的字幕/花字

        # 3：贴边
        x, y, w, h = items[0]["x"], items[0]["y"], items[0]["w"], items[0]["h"]
        in_top = y < band_y
        in_bottom = (y + h) > fh - band_y
        in_side = x < band_x or (x + w) > fw - band_x
        near_edge = in_top or in_bottom or in_side
        if not near_edge:
            continue

        # 捷径（Rion 提的）：顶部 / 四角 + 位置极稳 + 贯穿全片 → 直接判水印。
        # 这类位置本来就不该有正文，不必再看文本相似度 —— 水印在花背景上被
        # OCR 认成几十种写法是常态，拿相似度判反而漏。
        #
        # 但边界要死守：**只认顶部带和四角**，底部一律不进捷径。
        # 常规视频底边会从头到尾出字幕，加上时间跨度门槛后，底部正文很容易
        # 被当成长跨度水印一锅端掉。
        #
        # ⚠️ 改这里之前先想清楚：下面的「文本一致性」检查（第 4 条）是底部
        # 唯一的闸。若把捷径放宽到覆盖底部，底部就只剩相似度判据 —— 遇到
        # 识别率差的花背景水印会漏、遇到换字字幕会误杀，两头都不安全。
        drift_ok = (max(cx) - min(cx)) < fw * 0.04 and (max(cy) - min(cy)) < fh * 0.02
        top_corner = in_top or (in_side and y < fh * 0.20 and (y + h) < fh * 0.30)
        if drift_ok and top_corner and not in_bottom and span >= span_total * 0.60:
            drop.update(it["id"] for it in items)
            continue

        # 4：簇内文本是不是同一串字的不同认法
        texts = [it["text"] for it in items]
        uniq = list(dict.fromkeys(texts))
        if len(uniq) <= 3:
            same_text = True          # 只有两三种写法，基本是同一串字
        else:
            from difflib import SequenceMatcher
            sample = uniq[:80]
            pairs = [(sample[i], sample[i + 1]) for i in range(len(sample) - 1)]
            avg = sum(SequenceMatcher(None, a, b).ratio() for a, b in pairs) / max(len(pairs), 1)
            same_text = avg >= 0.55
        if not same_text:
            continue  # 簇内互不相似 → 是在换句的字幕，留着

        drop.update(it["id"] for it in items)

    return drop



_FULLWIDTH_TRANS = str.maketrans({
    "（": "(", "）": ")", "：": ":", "，": ",", "。": ".",
    "／": "/", "！": "!", "？": "?", "【": "[", "】": "]",
    "「": "[", "」": "]", "『": "[", "』": "]", "—": "-",
    "－": "-", "　": " ", "·": ".", "•": ".",
})
_NON_WORD_NORM_RE = re.compile(r"[\W_]+", flags=re.UNICODE)
_DATA_SIGNAL_RE = re.compile(
    r"(?:"
    r"\d+(?:\.\d+)?\s*%"
    r"|\b\d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?\b"
    r"|\b\d+(?:\.\d+)?\s*[xX×倍]\b"
    r"|\bvs\.?\b"
    r"|\d+(?:\.\d+)?\s*(?:GB|MB|KB|TB|ms|fps|Hz|kHz|MHz|GHz|tok/s|tokens?/s|元|美元|万|亿|个百分点|个点|次)\b"
    r"|[¥$]\s*\d+(?:\.\d+)?"
    r")",
    flags=re.IGNORECASE,
)
_PATH_OR_FLAG_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s]+|--[A-Za-z0-9][A-Za-z0-9_-]*|\b[A-Za-z0-9_-]+\.(?:json|py|exe|cpp|h|ts|tsx|js|md|yaml|yml|toml|png|mp4|gguf|safetensors|ckpt)\b)",
    flags=re.IGNORECASE,
)
_TECH_PROPER_RE = re.compile(
    r"\b(?:[A-Za-z][A-Za-z0-9]*(?:[._-][A-Za-z0-9]+)+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[0-9A-Za-z]*|[A-Za-z]{4,})\b"
)
_COMMON_NON_PROPER_EN = {
    "this", "that", "with", "from", "have", "will", "your", "more", "open",
    "next", "back", "home", "menu", "file", "edit", "view", "help", "save",
    "load", "copy", "auto", "mode", "info", "list", "show", "hide", "stop",
    "start", "close", "click", "error", "warning", "master", "default",
    "local", "online", "status", "running", "active", "ready", "done",
}


def _norm_ocr_for_sim(text: str) -> str:
    """Lightweight normalization for OCR similarity: full-width -> half-width, collapse spaces, lowercase."""
    s = text.translate(_FULLWIDTH_TRANS)
    s = re.sub(r"\s+", "", s)
    return s.lower()


def _norm_for_transcript(text: str) -> str:
    return _NON_WORD_NORM_RE.sub("", text.translate(_FULLWIDTH_TRANS)).lower()


def _has_data_signal(text: str) -> bool:
    """Return True if text carries concrete numeric metrics, ratios, comparisons, or units."""
    return bool(_DATA_SIGNAL_RE.search(text.translate(_FULLWIDTH_TRANS)))


def _extract_protected_tokens(text: str) -> list[str]:
    """Extract paths, CLI flags, filenames, and English/tech proper nouns that must not be folded if missing from transcript."""
    norm = text.translate(_FULLWIDTH_TRANS)
    tokens: list[str] = []
    for m in _PATH_OR_FLAG_RE.finditer(norm):
        tokens.append(m.group(0))
    for m in _TECH_PROPER_RE.finditer(norm):
        tok = m.group(0)
        if tok.lower() in _COMMON_NON_PROPER_EN:
            continue
        tokens.append(tok)
    return list(dict.fromkeys(tokens))


def _save_ocr_raw(
    path: Path,
    *,
    mode: str,
    frame_strategy: str,
    step: float,
    total_frames: int,
    timestamps: list[tuple[int, float, str]],
    rows: list[dict],
) -> None:
    fw = rows[0].get("frame_w", 0) if rows else 0
    fh = rows[0].get("frame_h", 0) if rows else 0
    payload = {
        "version": 4,
        "mode": mode,
        "frame_strategy": frame_strategy,
        "step": round(float(step), 3),
        "total_frames": int(total_frames),
        "frame_w": int(fw),
        "frame_h": int(fh),
        "timestamps": [[int(i), round(float(t), 3), str(ts)] for i, t, ts in timestamps],
        "rows": rows,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def _load_ocr_raw(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("rows"), list):
            return data
    except Exception:
        pass
    return None


def _join_in_frame(rows: list[dict], *, mode: str = "normal") -> list[dict]:
    """帧内拼接：把同一帧里被 OCR 切成几块的同一行文字拼回去。

    - lyrics 模式保留 v3 原有按 x 排序拼接逻辑，确保零回归。
    - normal 模式先按 y 中心聚行，再按 x 排序拼接（防多栏 UI / 多行 PPT 交错），
      英文词块间自动补空格，并对同帧重复块去重。
    """
    if not rows:
        return []
    fw = rows[0].get("frame_w") or 1
    fh = rows[0].get("frame_h") or 1

    by_t: dict[float, list[dict]] = {}
    for r in rows:
        by_t.setdefault(r["t"], []).append(r)

    if mode == "lyrics":
        out: list[dict] = []
        for t in sorted(by_t):
            items = sorted(by_t[t], key=lambda r: r["x"])
            cur: dict | None = None
            for r in items:
                if cur is None:
                    cur = dict(r)
                    continue
                same_row = abs((r["y"] + r["h"] / 2) - (cur["y"] + cur["h"] / 2)) < max(cur["h"], r["h"]) * 0.8
                gap = r["x"] - (cur["x"] + cur["w"])
                adjacent = gap < fw * 0.08
                if same_row and adjacent:
                    cur["text"] = cur["text"] + r["text"]
                    right = max(cur["x"] + cur["w"], r["x"] + r["w"])
                    cur["y"] = min(cur["y"], r["y"])
                    cur["h"] = max(cur["y"] + cur["h"], r["y"] + r["h"]) - cur["y"]
                    cur["w"] = right - cur["x"]
                    cur["score"] = min(cur.get("score", 1), r.get("score", 1))
                else:
                    out.append(cur)
                    cur = dict(r)
            if cur is not None:
                out.append(cur)
        return out

    # normal mode: cluster into visual rows first, then sort each row by x
    out = []
    for t in sorted(by_t):
        frame_items = sorted(by_t[t], key=lambda r: (r["y"] + r["h"] / 2, r["x"]))
        row_groups: list[dict] = []
        for r in frame_items:
            cy = r["y"] + r["h"] / 2
            best_g = None
            best_dy = float("inf")
            for g in row_groups:
                dy = abs(cy - g["cy"])
                if dy < max(g["h"], r["h"]) * 0.75 and dy < best_dy:
                    best_dy = dy
                    best_g = g
            if best_g is not None:
                best_g["items"].append(r)
                n = len(best_g["items"])
                best_g["cy"] += (cy - best_g["cy"]) / n
                best_g["h"] = max(best_g["h"], r["h"])
            else:
                row_groups.append({"cy": cy, "h": r["h"], "items": [r]})

        frame_joined: list[dict] = []
        for g in sorted(row_groups, key=lambda x: x["cy"]):
            items = sorted(g["items"], key=lambda r: r["x"])
            cur = None
            for r in items:
                if cur is None:
                    cur = dict(r)
                    continue
                gap = r["x"] - (cur["x"] + cur["w"])
                adjacent = gap < fw * 0.08
                if adjacent:
                    left_t = cur["text"]
                    right_t = r["text"]
                    need_space = (
                        bool(left_t) and bool(right_t)
                        and left_t[-1].isascii() and left_t[-1].isalnum()
                        and right_t[0].isascii() and right_t[0].isalnum()
                    )
                    cur["text"] = f"{left_t} {right_t}" if need_space else (left_t + right_t)
                    right = max(cur["x"] + cur["w"], r["x"] + r["w"])
                    cur["y"] = min(cur["y"], r["y"])
                    cur["h"] = max(cur["y"] + cur["h"], r["y"] + r["h"]) - cur["y"]
                    cur["w"] = right - cur["x"]
                    cur["score"] = round(min(cur.get("score", 1.0), r.get("score", 1.0)), 3)
                else:
                    frame_joined.append(cur)
                    cur = dict(r)
            if cur is not None:
                frame_joined.append(cur)

        # In-frame dedup: collapse exact normalized duplicates or near-position containment
        dedup_frame: list[dict] = []
        for r in frame_joined:
            r_norm = _norm_ocr_for_sim(r["text"])
            rcx = r["x"] + r["w"] / 2
            rcy = r["y"] + r["h"] / 2
            matched = None
            for prev in dedup_frame:
                p_norm = _norm_ocr_for_sim(prev["text"])
                if r_norm == p_norm:
                    matched = prev
                    break
                if (len(r_norm) >= 4 and len(p_norm) >= 4) and (r_norm in p_norm or p_norm in r_norm):
                    pcx = prev["x"] + prev["w"] / 2
                    pcy = prev["y"] + prev["h"] / 2
                    if abs(rcx - pcx) <= fw * 0.15 and abs(rcy - pcy) <= fh * 0.10:
                        matched = prev
                        break
            if matched is None:
                dedup_frame.append(r)
            else:
                if (len(r["text"]) > len(matched["text"]) and r.get("score", 0) >= matched.get("score", 0) - 0.1) or (
                    len(r["text"]) == len(matched["text"]) and r.get("score", 0) > matched.get("score", 0)
                ):
                    matched["text"] = r["text"]
                    matched["score"] = max(matched.get("score", 0), r.get("score", 0))
        out.extend(dedup_frame)
    return out


def _similar(a: str, b: str, *, normalize: bool = False) -> bool:
    """两段 OCR 文本是不是「同一句的不同认法」。"""
    if normalize:
        a = _norm_ocr_for_sim(a)
        b = _norm_ocr_for_sim(b)
    if a == b:
        return True
    if a and b and (a in b or b in a):
        return True
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a, b).ratio() >= 0.7


def _merge_ocr_rows(
    rows: list[dict],
    *,
    mode: str = "normal",
    max_gap: float = 2.0,
    frame_timestamps: list[float] | None = None,
) -> list[dict]:
    """跨帧合并同一块文字的不同 OCR 版本。

    - lyrics 模式保留 v3 原有实现（回看 8 条 + 2.0s 窗口），确保零回归。
    - normal 模式修复两处结构性 bug：
      1. 取消 merged[-8:] 截断，扫描所有时间窗内活跃候选；
      2. 用 last_t（而非首次出现 t）判窗口，持续多帧文本可完整合并为 [t - last_t]；
      3. 支持非均匀采样帧间隔，并做轻量标点/空格归一化后比对相似度。
    """
    if not rows:
        return []
    fw = rows[0].get("frame_w") or 1
    fh = rows[0].get("frame_h") or 1

    if mode == "lyrics":
        merged: list[dict] = []
        for r in sorted(rows, key=lambda x: x["t"]):
            hit = None
            for m in reversed(merged[-8:]):
                if r["t"] - m["t"] > max_gap:
                    break
                if len(r["text"]) <= 3 and len(m["text"]) <= 3 and r["text"] != m["text"]:
                    continue
                if not _similar(r["text"], m["text"]):
                    continue
                dx = abs((r["x"] + r["w"] / 2) - (m["x"] + m["w"] / 2))
                dy = abs((r["y"] + r["h"] / 2) - (m["y"] + m["h"] / 2))
                if dx > fw * 0.15 or dy > fh * 0.15:
                    continue
                hit = m
                break
            if hit is None:
                merged.append(dict(r))
            else:
                if len(r["text"]) > len(hit["text"]):
                    hit["text"] = r["text"]
                hit["last_t"] = r["t"]
        return merged

    # Build adjacent-frame lookup for non-uniform frame schedules
    sorted_fts = sorted({round(float(t), 1) for t in frame_timestamps}) if frame_timestamps else []
    next_ft_gap: dict[float, float] = {}
    for i in range(len(sorted_fts) - 1):
        next_ft_gap[sorted_fts[i]] = sorted_fts[i + 1] - sorted_fts[i]

    merged = []
    for r in sorted(rows, key=lambda x: (x["t"], x["y"], x["x"])):
        rt = r["t"]
        r_norm = _norm_ocr_for_sim(r["text"])
        hit = None
        for m in reversed(merged):
            m_last_t = m.get("last_t", m["t"])
            dt = rt - m_last_t
            if dt < 0:
                continue
            eff_gap = max_gap
            adj_gap = next_ft_gap.get(round(float(m_last_t), 1))
            if adj_gap is not None and adj_gap * 1.2 + 0.5 > eff_gap:
                eff_gap = adj_gap * 1.2 + 0.5
            if dt > eff_gap:
                continue
            m_norm = _norm_ocr_for_sim(m["text"])
            if len(r_norm) <= 3 and len(m_norm) <= 3 and r_norm != m_norm:
                continue
            if _has_data_signal(r["text"]) and _has_data_signal(m["text"]):
                if re.findall(r"\d+(?:\.\d+)?", r["text"]) != re.findall(r"\d+(?:\.\d+)?", m["text"]):
                    continue
            if not _similar(r_norm, m_norm, normalize=False):
                continue
            dx = abs((r["x"] + r["w"] / 2) - (m["x"] + m["w"] / 2))
            dy = abs((r["y"] + r["h"] / 2) - (m["y"] + m["h"] / 2))
            if dx > fw * 0.15 or dy > fh * 0.15:
                continue
            hit = m
            break

        if hit is None:
            item = dict(r)
            item["last_t"] = rt
            item["last_ts"] = r["ts"]
            item["_hit_frames"] = {rt}
            item["_scores"] = [float(r.get("score", 1.0))]
            merged.append(item)
        else:
            hit["_hit_frames"].add(rt)
            r_score = float(r.get("score", 1.0))
            hit["_scores"].append(r_score)
            cur_best = max(hit["_scores"])
            if (len(r["text"]) > len(hit["text"]) and r_score >= hit.get("score", 0.0) - 0.10) or (
                len(r["text"]) == len(hit["text"]) and r_score > hit.get("score", 0.0)
            ):
                hit["text"] = r["text"]
            hit["score"] = round(cur_best, 3)
            if rt >= hit.get("last_t", hit["t"]):
                hit["last_t"] = rt
                hit["last_ts"] = r["ts"]

    for m in merged:
        m["hit_count"] = len(m.pop("_hit_frames", {m["t"]}))
        m.pop("_scores", None)
    return merged


def _fold_static_ui(rows: list[dict], *, total_frames: int) -> tuple[list[dict], list[str]]:
    """Fold short, non-data UI labels that recur at similar positions across >=40% of frames."""
    if not rows or total_frames < 10:
        return rows, []
    fw = rows[0].get("frame_w") or 1
    fh = rows[0].get("frame_h") or 1
    min_frames = max(3, int(math.ceil(total_frames * 0.40)))

    groups: list[dict] = []
    for idx, r in enumerate(rows):
        norm = _norm_ocr_for_sim(r["text"])
        rcx = r["x"] + r["w"] / 2
        rcy = r["y"] + r["h"] / 2
        placed = False
        for g in groups:
            if g["norm"] == norm and abs(rcx - g["cx"]) <= fw * 0.18 and abs(rcy - g["cy"]) <= fh * 0.15:
                g["indices"].append(idx)
                g["hits"] += int(r.get("hit_count", 1))
                placed = True
                break
        if not placed:
            groups.append({
                "norm": norm,
                "cx": rcx,
                "cy": rcy,
                "text": r["text"],
                "indices": [idx],
                "hits": int(r.get("hit_count", 1)),
            })

    drop_indices: set[int] = set()
    folded_labels: list[str] = []
    seen_labels: set[str] = set()
    for g in groups:
        if g["hits"] < min_frames:
            continue
        rep = g["text"].strip()
        if len(rep) > 14 or _has_data_signal(rep):
            continue
        drop_indices.update(g["indices"])
        if g["norm"] not in seen_labels:
            seen_labels.add(g["norm"])
            folded_labels.append(rep)

    kept = [r for i, r in enumerate(rows) if i not in drop_indices]
    return kept, folded_labels


def _fold_transcript_subtitles(
    rows: list[dict],
    transcript: list[dict] | None,
    *,
    pad: float = 2.5,
) -> tuple[list[dict], int]:
    """Fold bottom-region, short-lived hard-coded subtitles that duplicate transcript in [t-pad, last_t+pad].

    Guards against folding PPT body labels / persistent diagrams:
      - Must sit in the bottom subtitle band: y + h/2 >= frame_h * 0.68
      - Must be transient: last_t - t <= 2.0s
      - Must not carry concrete numeric data/comparisons/metrics/units
      - Must not carry paths/flags/tech proper nouns missing verbatim from transcript window
    """
    if not rows or not transcript:
        return rows, 0

    from difflib import SequenceMatcher

    kept: list[dict] = []
    folded_count = 0
    for r in rows:
        fh = float(r.get("frame_h") or 0.0)
        cy = float(r.get("y", 0.0)) + float(r.get("h", 0.0)) / 2.0
        span = float(r.get("last_t", r["t"])) - float(r["t"])
        if (fh > 0 and cy < fh * 0.68) or span > 2.0:
            kept.append(r)
            continue

        text = r["text"].strip()
        t0 = float(r["t"]) - pad
        t1 = float(r.get("last_t", r["t"])) + pad
        win_segs = [s["text"] for s in transcript if float(s.get("end", 0.0)) >= t0 and float(s.get("start", 0.0)) <= t1]
        if not win_segs:
            kept.append(r)
            continue

        win_raw = " ".join(win_segs)
        ocr_norm = _norm_for_transcript(text)
        win_norm = _norm_for_transcript(win_raw)
        if len(ocr_norm) < 4 or not win_norm:
            kept.append(r)
            continue

        sm = SequenceMatcher(None, ocr_norm, win_norm)
        sim = sm.ratio()
        matched_chars = sum(b.size for b in sm.get_matching_blocks())
        cov = matched_chars / max(len(ocr_norm), 1)
        is_dup = (sim >= 0.75) or (len(ocr_norm) >= 6 and cov >= 0.85)
        if not is_dup:
            kept.append(r)
            continue

        # Hard protection 1: concrete numbers / comparisons / metrics
        if _has_data_signal(text):
            kept.append(r)
            continue

        # Hard protection 2: paths / flags / tech proper nouns missing from transcript window
        win_lower = win_raw.translate(_FULLWIDTH_TRANS).lower()
        protected_missing = False
        for tok in _extract_protected_tokens(text):
            if tok.lower() not in win_lower:
                protected_missing = True
                break
        if protected_missing:
            kept.append(r)
            continue

        folded_count += 1

    return kept, folded_count


def _pack_same_row_normal(rows: list[dict], *, max_line_len: int = 180) -> list[dict]:
    """Pack blocks sharing the exact same [t, last_t] span and horizontal y-row with ' | '.

    Preserves multi-column UI cards and tabular PPT slides on single readable lines
    without dropping any text or numeric data.
    """
    if not rows:
        return []
    by_span: dict[tuple, list[dict]] = {}
    span_order: list[tuple] = []
    for r in rows:
        key = (r["t"], r.get("last_t", r["t"]), r["ts"], r.get("last_ts", r["ts"]))
        if key not in by_span:
            by_span[key] = []
            span_order.append(key)
        by_span[key].append(r)

    out: list[dict] = []
    for key in sorted(span_order, key=lambda k: (k[0], k[1])):
        items = sorted(by_span[key], key=lambda r: (r["y"] + r["h"] / 2, r["x"]))
        row_groups: list[dict] = []
        for r in items:
            cy = r["y"] + r["h"] / 2
            best_g = None
            best_dy = float("inf")
            for g in row_groups:
                dy = abs(cy - g["cy"])
                if dy < max(g["h"], r["h"]) * 0.9 and dy < best_dy:
                    best_dy = dy
                    best_g = g
            if best_g is not None:
                best_g["items"].append(r)
                n = len(best_g["items"])
                best_g["cy"] += (cy - best_g["cy"]) / n
                best_g["h"] = max(best_g["h"], r["h"])
            else:
                row_groups.append({"cy": cy, "h": r["h"], "items": [r]})

        for g in sorted(row_groups, key=lambda x: x["cy"]):
            g_items = sorted(g["items"], key=lambda r: r["x"])
            cur: dict | None = None
            for r in g_items:
                if cur is None:
                    cur = dict(r)
                    continue
                cand = cur["text"] + " | " + r["text"]
                if len(cand) <= max_line_len:
                    cur["text"] = cand
                    cur["score"] = round(min(float(cur.get("score", 1.0)), float(r.get("score", 1.0))), 3)
                else:
                    out.append(cur)
                    cur = dict(r)
            if cur is not None:
                out.append(cur)
    return out


def _ocr_collect(frame_info: dict) -> list[dict]:
    """全量收集：每帧每块文字都记下来，**不做任何去重**。

    水印判据必须在全量上跑。水印连续出现在几百帧里，如果先去重，它只会被
    记一次，帧数永远够不到门槛，判据就失效了。
    """
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        log("rapidocr_onnxruntime not installed; skipping on-screen OCR")
        return []

    frame_files = frame_info["frame_files"]
    log(f"running OCR on {len(frame_files)} frames ...")

    # 先拿一帧的尺寸，用来算相对坐标（水印判据按比例走，跟分辨率解耦）
    fw = fh = 0
    try:
        from PIL import Image
        with Image.open(frame_files[0]) as im:
            fw, fh = im.size
    except Exception:
        pass

    ocr = RapidOCR()
    all_rows: list[dict] = []
    seq = 0

    for frame_path, (_, t_sec, ts_str) in zip(frame_files, frame_info["timestamps"]):
        result, _ = ocr(str(frame_path))
        if not result:
            continue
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
            rect = _box_rect(item[0]) or (0.0, 0.0, 0.0, 0.0)
            x, y, w, h = rect
            seq += 1
            all_rows.append({
                "id": f"r{seq:05d}",
                "t": round(t_sec, 1),
                "ts": ts_str,
                "text": text,
                "x": round(x, 1),
                "y": round(y, 1),
                "w": round(w, 1),
                "h": round(h, 1),
                "score": round(score, 3),
                "frame_w": fw,
                "frame_h": fh,
            })
    return all_rows


def _ocr_postprocess(
    all_rows: list[dict],
    *,
    total_frames: int,
    mode: str = "normal",
    frame_step: float | None = None,
    frame_timestamps: list[float] | None = None,
    transcript: list[dict] | None = None,
    return_meta: bool = False,
):
    """判水印 → 帧内拼接 → 跨帧合并 → (normal 模式) 常驻 UI 折叠 + 口播重合硬字幕折叠。"""
    if not all_rows:
        if return_meta:
            return {
                "rows": [],
                "raw_count": 0,
                "folded_ui": [],
                "folded_subtitles": 0,
                "low_conf_count": 0,
                "review_items": [],
            }
        return []
    total = len(all_rows)
    fw = all_rows[0].get("frame_w") or 1

    rows = all_rows
    if fw and all_rows[0].get("frame_h"):
        drop = _detect_watermarks(all_rows, total_frames=total_frames)
        if drop:
            rows = [r for r in all_rows if r["id"] not in drop]
            log(f"watermark filter dropped {len(drop)}/{total} rows (position-locked, edge, same text)")

    joined = _join_in_frame(rows, mode=mode)

    if mode == "lyrics":
        by_t: dict[float, list[dict]] = {}
        for r in joined:
            by_t.setdefault(r["t"], []).append(r)
        prev_texts = set()
        deduped: list[dict] = []
        for t in sorted(by_t):
            curr = {r["text"] for r in by_t[t]}
            for r in by_t[t]:
                if r["text"] not in prev_texts:
                    deduped.append(r)
            prev_texts = curr
        merged = _merge_ocr_rows(deduped, mode="lyrics", max_gap=2.0)
        log(f"OCR (lyrics): {total} blocks -> {len(joined)} joined -> {len(deduped)} changed -> {len(merged)} merged")
        if return_meta:
            return {
                "rows": merged,
                "raw_count": total,
                "folded_ui": [],
                "folded_subtitles": 0,
                "low_conf_count": sum(1 for r in merged if r.get("score", 1.0) < 0.75),
                "review_items": [],
            }
        return merged

    # normal mode: unified adaptive merge without prev_texts truncation
    effective_gap = max(2.0, float(frame_step or 15.0) * 1.5)
    merged = _merge_ocr_rows(
        joined,
        mode="normal",
        max_gap=effective_gap,
        frame_timestamps=frame_timestamps,
    )
    after_ui, folded_ui = _fold_static_ui(merged, total_frames=total_frames)
    after_subs, folded_subs = _fold_transcript_subtitles(after_ui, transcript)

    # Collect review items before row-packing so individual low-conf/short fragments stay accurate.
    # Short words (<=2 chars) only enter review when score < 0.85; sort by score ascending.
    review_items: list[dict] = []
    for r in after_subs:
        sc = float(r.get("score", 1.0))
        txt = r["text"].strip()
        reasons: list[str] = []
        if sc < 0.75:
            reasons.append("低置信")
        if len(txt) <= 2 and sc < 0.85:
            reasons.append("短词")
        if reasons:
            review_items.append({
                "ts": r["ts"],
                "last_ts": r.get("last_ts", r["ts"]),
                "text": txt,
                "score": round(sc, 3),
                "reason": "/".join(reasons),
            })
    review_items.sort(key=lambda item: (item["score"], item["ts"]))

    final_rows = _pack_same_row_normal(after_subs)
    low_conf_count = sum(1 for r in final_rows if float(r.get("score", 1.0)) < 0.75)

    log(
        f"OCR (normal): {total} blocks -> {len(joined)} joined -> {len(merged)} merged "
        f"-> {len(after_subs)} filtered -> {len(final_rows)} packed "
        f"(ui_folded={len(folded_ui)}, sub_folded={folded_subs}, low_conf={low_conf_count})"
    )
    if return_meta:
        return {
            "rows": final_rows,
            "raw_rows": all_rows,
            "raw_count": total,
            "folded_ui": folded_ui,
            "folded_subtitles": folded_subs,
            "low_conf_count": low_conf_count,
            "review_items": review_items,
        }
    return final_rows


def ocr_frames(
    frame_info: dict | None,
    *,
    mode: str = "normal",
    workdir: Path | None = None,
    frame_strategy: str = "uniform",
    transcript: list[dict] | None = None,
    return_meta: bool = False,
):
    """对抽帧得到的每一格跑 OCR，提取画面花字与字幕条并落盘 ocr_raw*.json。"""
    if not frame_info or not frame_info.get("frame_files"):
        if return_meta:
            return {
                "rows": [],
                "raw_count": 0,
                "folded_ui": [],
                "folded_subtitles": 0,
                "low_conf_count": 0,
                "review_items": [],
            }
        return []
    all_rows = _ocr_collect(frame_info)
    if workdir is not None:
        raw_name = "ocr_raw_lyrics.json" if mode == "lyrics" else "ocr_raw.json"
        _save_ocr_raw(
            workdir / raw_name,
            mode=mode,
            frame_strategy=frame_strategy,
            step=float(frame_info.get("step") or 0.0),
            total_frames=len(frame_info["frame_files"]),
            timestamps=frame_info.get("timestamps") or [],
            rows=all_rows,
        )
    if not all_rows:
        if return_meta:
            return {
                "rows": [],
                "raw_count": 0,
                "folded_ui": [],
                "folded_subtitles": 0,
                "low_conf_count": 0,
                "review_items": [],
            }
        return []
    fts = [float(t) for _, t, _ in (frame_info.get("timestamps") or [])]
    return _ocr_postprocess(
        all_rows,
        total_frames=len(frame_info["frame_files"]),
        mode=mode,
        frame_step=float(frame_info.get("step") or 15.0),
        frame_timestamps=fts,
        transcript=transcript,
        return_meta=return_meta,
    )


# ---------------------------------------------------------------- lyrics

def _filter_frames_by_diff(
    frame_files: list[Path],
    timestamps: list[tuple[int, float, str]],
    *,
    threshold: float,
) -> tuple[list[Path], list[tuple[int, float, str]]]:
    """Filter frames via 64x36 grayscale mean absolute diff against the last kept frame."""
    if not frame_files:
        return [], []
    if threshold <= 0:
        log(f"lyrics diff filter disabled (threshold={threshold}): OCR {len(frame_files)}/{len(frame_files)} frames")
        return list(frame_files), list(timestamps)

    from PIL import Image, ImageChops, ImageStat

    resample = getattr(Image, "Resampling", Image).BILINEAR
    kept_files: list[Path] = []
    kept_ts: list[tuple[int, float, str]] = []
    ref_thumb = None

    for fp, ts_item in zip(frame_files, timestamps):
        with Image.open(fp) as im:
            thumb = im.convert("L").resize((64, 36), resample)
        if ref_thumb is None:
            keep = True
        else:
            diff = ImageStat.Stat(ImageChops.difference(thumb, ref_thumb)).mean[0] / 255.0
            keep = diff >= threshold
        if keep:
            kept_files.append(fp)
            kept_ts.append(ts_item)
            ref_thumb = thumb

    skipped = len(frame_files) - len(kept_files)
    log(f"lyrics diff filter (threshold={threshold}): OCR {len(kept_files)}/{len(frame_files)} frames (skipped {skipped})")
    return kept_files, kept_ts


def _extract_lyrics_frames(video: Path | None, workdir: Path, *, fps: float = 2.0) -> dict | None:
    """Extract dense frames at fixed fps (default 2fps) for lyrics OCR."""
    if not video or not which("ffmpeg"):
        return None
    tmp_root = workdir / ".tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    frame_dir = Path(tempfile.mkdtemp(prefix="frames_lyrics_", dir=str(tmp_root)))
    try:
        run([
            "ffmpeg", "-y", "-v", "error", "-i", str(video),
            "-vf", f"fps={fps}",
            str(frame_dir / "frame_%05d.png"),
        ])
    except Exception as exc:
        log(f"lyrics frame extraction failed: {exc}")
        return None

    frame_files = sorted(frame_dir.glob("frame_*.png"))
    if not frame_files:
        return None

    timestamps = [(i + 1, i / fps, _fmt_mmss(i / fps)) for i in range(len(frame_files))]
    return {
        "frame_files": frame_files,
        "timestamps": timestamps,
        "fps": fps,
        "step": 1.0 / fps,
    }


def _build_lyrics_outputs(
    lyrics_rows: list[dict],
    frame_files: list[Path],
    timestamps: list[tuple[int, float, str]],
    outdir: Path,
    *,
    total_frames: int,
    ocr_frames_count: int,
) -> dict:
    """Write lyrics.txt, deduplicated keyframe PIL sheets (lyrics_sheet_N.png), and lyrics_index.md."""
    ordered_rows = sorted(lyrics_rows, key=lambda r: r["t"])
    lyrics_txt = outdir / "lyrics.txt"
    with io.open(lyrics_txt, "w", encoding="utf-8") as fh:
        for row in ordered_rows:
            fh.write(f"[{row['ts']}] {row['text']}\n")

    t_to_frame: dict[float, tuple[Path, float, str]] = {}
    for fp, (_, t_sec, ts_str) in zip(frame_files, timestamps):
        key_t = round(float(t_sec), 1)
        if key_t not in t_to_frame:
            t_to_frame[key_t] = (fp, float(t_sec), ts_str)

    key_t_list: list[float] = []
    seen_t: set[float] = set()
    for row in ordered_rows:
        rt = round(float(row["t"]), 1)
        if rt not in seen_t and rt in t_to_frame:
            seen_t.add(rt)
            key_t_list.append(rt)

    key_files = [t_to_frame[rt][0] for rt in key_t_list]
    key_timestamps = [(idx + 1, t_to_frame[rt][1], t_to_frame[rt][2]) for idx, rt in enumerate(key_t_list)]

    sheets: list[Path] = []
    t_to_cell: dict[float, tuple[int, str, int]] = {}
    if key_files:
        layout = _plan_grid_layout(len(key_files))
        sheets = _build_sheets_pil(
            key_files,
            key_timestamps,
            outdir,
            layout=layout,
            single_name=None,
            multi_prefix="lyrics_sheet",
        )
        per_sheet = layout["per_sheet"]
        for idx, rt in enumerate(key_t_list, start=1):
            s_idx = (idx - 1) // per_sheet
            local_idx = (idx - 1) % per_sheet + 1
            sheet_name = sheets[min(s_idx, len(sheets) - 1)].name
            t_to_cell[rt] = (idx, sheet_name, local_idx)
    else:
        layout = _plan_grid_layout(1)

    lyrics_index = outdir / "lyrics_index.md"
    sheet_desc = ", ".join(f"`{s.name}`" for s in sheets) if sheets else "无"
    index_lines = [
        "# 歌词索引 / lyrics index",
        "",
        f"- 歌词条目：{len(ordered_rows)} 行（`{lyrics_txt.name}`）",
        f"- 去重关键帧：{len(key_files)} 格（OCR {ocr_frames_count}/{total_frames} 帧）",
        f"- 拼图文件：{sheet_desc}",
        "",
        "| # | 时间 | 拼图 | 格号 | 歌词 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for i, row in enumerate(ordered_rows, start=1):
        rt = round(float(row["t"]), 1)
        cell = t_to_cell.get(rt)
        sheet_cell = f"`{cell[1]}`" if cell else "-"
        local_cell = f"第 {cell[2]} 格" if cell else "-"
        safe_text = str(row["text"]).replace("|", "\\|").replace("\r", " ").replace("\n", " ")
        index_lines.append(f"| {i} | [{row['ts']}] | {sheet_cell} | {local_cell} | {safe_text} |")
    lyrics_index.write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    return {
        "lyrics_txt": lyrics_txt,
        "lyrics_index": lyrics_index,
        "sheets": sheets,
        "rows": ordered_rows,
        "key_frame_count": len(key_files),
        "total_frames": total_frames,
        "ocr_frames": ocr_frames_count,
        "layout": layout,
    }


def lyrics_pipeline(
    video: Path | None,
    workdir: Path,
    *,
    diff_threshold: float = 0.03,
    fps: float = 2.0,
    no_ocr: bool = False,
) -> dict | None:
    """Run dense 2fps extraction, frame-diff filtering, OCR, and lyrics sheet generation."""
    raw_frames = _extract_lyrics_frames(video, workdir, fps=fps)
    if not raw_frames:
        return None
    total_frames = len(raw_frames["frame_files"])
    kept_files, kept_ts = _filter_frames_by_diff(
        raw_frames["frame_files"],
        raw_frames["timestamps"],
        threshold=diff_threshold,
    )
    if no_ocr:
        lyrics_rows: list[dict] = []
        ocr_count = 0
    else:
        ocr_count = len(kept_files)
        lyrics_rows = ocr_frames(
            {"frame_files": kept_files, "timestamps": kept_ts, "step": 1.0 / fps},
            mode="lyrics",
            workdir=workdir,
            frame_strategy="lyrics_2fps",
        )

    return _build_lyrics_outputs(
        lyrics_rows,
        kept_files,
        kept_ts,
        workdir,
        total_frames=total_frames,
        ocr_frames_count=ocr_count,
    )


# ---------------------------------------------------------------- digest

_GLOSSARY_STOPWORDS = {
    "点击", "打开", "下载", "设置", "视频", "确定", "启动", "全部", "运行", "操作",
    "返回", "关闭", "保存", "取消", "搜索", "默认", "本机", "在线", "支持", "使用",
    "查看", "模式", "管理", "配置", "环境", "文件", "版本", "工具", "系统", "插件",
    "应用", "模型", "节点", "目录", "内容", "信息", "功能", "界面", "任务", "状态",
    "一键", "自动", "安装", "更新", "修复", "简介", "来源", "作者", "时长", "整合包",
    "http", "https", "www", "com", "cn", "org", "net", "io", "pan", "quark",
    "bilibili", "youtube", "youtu", "github", "master", "main", "default", "local",
    "online", "offline", "open", "close", "start", "stop", "save", "load", "edit",
    "view", "help", "info", "list", "auto", "mode", "error", "warning", "true",
    "false", "none", "null", "test", "demo", "file", "files", "path", "scripts",
    "python.exe", "windows", "linux", "macos", "apple", "silicon", "nvidia", "intel",
    "amd", "cpu", "gpu", "ram", "vram", "ssd", "hdd", "gb", "mb", "kb", "tb", "gib",
    "mib", "ms", "fps", "hz", "khz", "mhz", "ghz", "vs", "ai", "ui", "os", "id",
    "ctrl", "alt", "shift", "enter", "esc", "tab", "face", "stable", "harness",
    "loop", "live", "compact", "context", "agent", "token", "billion", "dense",
    "workflow", "va", "sd", "ds", "web", "app", "apps", "tag", "git", "pip",
}
_GLOSSARY_TECH_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"[A-Za-z][A-Za-z0-9]*(?:[._-][A-Za-z0-9]+)+"
    r"|[A-Z][a-z]+[A-Z][A-Za-z0-9]*"
    r"|[A-Z]{2,}[0-9A-Za-z]*"
    r"|[A-Z][a-z]{3,}"
    r")(?![A-Za-z0-9])"
)
_GLOSSARY_COMPOUND_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*){1,2})(?![A-Za-z0-9])"
)
_ACT_TITLE_RE = re.compile(
    r"^(?:"
    r"0\d(?:\s|[\u4e00-\u9fff.、:：/／·\-])"
    r"|[1-9][\s.、:：/／·\-]\s*[\u4e00-\u9fffA-Za-z]"
    r"|Part\s*\d+"
    r"|第[一二三四五六七八九十\d]+[章节幕步点]"
    r")",
    flags=re.IGNORECASE,
)


def _is_valid_glossary_term(term: str) -> bool:
    t = term.strip(" \t\r\n.,;:!?()[]{}'\"/\\|·•")
    if len(t) < 2 or len(t) > 28:
        return False
    tl = t.lower()
    if tl in _GLOSSARY_STOPWORDS or tl in _COMMON_NON_PROPER_EN:
        return False
    if re.fullmatch(r"[\d.\-_/%\s]+", t):
        return False
    if re.fullmatch(r"v\d+(?:\.\d+)*", tl):
        return False
    if re.search(r"^\d+(?:gb|mb|kb|tb|gib|ms|fps|px)$", tl):
        return False
    if t.startswith("http") or "://" in t:
        return False
    if re.search(r"\.(?:com|org|net|cn|io|tv|gov|edu)$", tl):
        return False
    if _PROMO_LINE_RE.search(t):
        return False
    return True


def _build_glossary(
    info: dict,
    ocr_raw_rows: list[dict] | None,
    tr: list[dict] | None,
    *,
    max_items: int = 20,
) -> list[str]:
    """Extract non-destructive glossary terms from title/description + high-conf OCR, with optional ASR typo hints."""
    # key (lower) -> {"forms": Counter, "from_meta": bool, "frames": set, "is_tech": bool}
    cands: dict[str, dict] = {}

    def _add_cand(raw_term: str, *, from_meta: bool, frame_t: float | None = None, is_tech: bool = False) -> None:
        t = raw_term.strip(" \t\r\n.,;:!?()[]{}'\"/\\|·•")
        if not _is_valid_glossary_term(t):
            return
        # Skip overly long CJK sentences
        if _CJK_RE.search(t) and len(t) > 12:
            return
        # Normalize dedup key: collapse spaces/underscores/hyphens so LiveCompact / LIVE_COMPACT / Live Compact merge
        key = re.sub(r"[\s_-]+", "", t).lower()
        # Fold common OCR I/l confusion on dotted tech names (e.g. Ilama.cpp -> llama.cpp) if lowercase 'l' variant exists
        if key.startswith("i") and "." in key and ("l" + key[1:]) in cands:
            key = "l" + key[1:]
        elif key.startswith("l") and "." in key and ("i" + key[1:]) in cands:
            old_ent = cands.pop("i" + key[1:])
            ent = cands.setdefault(key, {"forms": {}, "from_meta": False, "frames": set(), "is_tech": False})
            for fm, cnt in old_ent["forms"].items():
                ent["forms"][fm] = ent["forms"].get(fm, 0) + cnt
            ent["from_meta"] = ent["from_meta"] or old_ent["from_meta"]
            ent["frames"].update(old_ent["frames"])
            ent["is_tech"] = ent["is_tech"] or old_ent["is_tech"]
        ent = cands.get(key)
        if ent is None:
            ent = {"forms": {}, "from_meta": False, "frames": set(), "is_tech": False}
            cands[key] = ent
        ent["forms"][t] = ent["forms"].get(t, 0) + (3 if from_meta else 1)
        if from_meta:
            ent["from_meta"] = True
        if frame_t is not None:
            ent["frames"].add(frame_t)
        if is_tech:
            ent["is_tech"] = True

    meta_text = _clean_prompt_text(str(info.get("title") or "")) + "\n" + _clean_prompt_text(str(info.get("description") or "")[:600])
    for m in _GLOSSARY_COMPOUND_RE.finditer(meta_text):
        _add_cand(m.group(1), from_meta=True, is_tech=True)
    for m in _GLOSSARY_TECH_TOKEN_RE.finditer(meta_text):
        _add_cand(m.group(0), from_meta=True, is_tech=True)
    for m in _BRACKET_PHRASE_RE.finditer(meta_text):
        _add_cand(m.group(1), from_meta=True, is_tech=False)

    # Extract high-confidence OCR terms (score >= 0.90; dotted tech terms allowed at >= 0.85)
    for r in (ocr_raw_rows or []):
        sc = float(r.get("score", 0.0))
        if sc < 0.85:
            continue
        txt = str(r.get("text") or "").translate(_FULLWIDTH_TRANS)
        t_val = float(r.get("t", 0.0))
        if sc >= 0.90:
            for m in _GLOSSARY_COMPOUND_RE.finditer(txt):
                _add_cand(m.group(1), from_meta=False, frame_t=t_val, is_tech=True)
        for m in _GLOSSARY_TECH_TOKEN_RE.finditer(txt):
            tok = m.group(0)
            is_dotted = "." in tok and not re.search(r"\.(?:png|jpg|mp4|txt|exe)$", tok, re.I)
            if sc < 0.90 and not is_dotted:
                continue
            # Filter obvious OCR gibberish (mixed weird digits inside short word)
            if re.search(r"[A-Za-z][01][A-Za-z]", tok) and not re.search(r"(?:3D|2D|4K|1080|v\d)", tok, re.I):
                continue
            _add_cand(tok, from_meta=False, frame_t=t_val, is_tech=True)

    # Keep candidates that come from meta OR appear in >= 2 distinct frames OR are clear dotted/camelCase tech terms
    filtered: list[tuple[tuple, str, dict]] = []
    for key, ent in cands.items():
        # Pick canonical display form
        best_form = sorted(ent["forms"].items(), key=lambda kv: (-kv[1], -sum(c.isupper() for c in kv[0]), kv[0]))[0][0]
        frame_cnt = len(ent["frames"])
        is_strong_tech = bool(re.search(r"[._-]|[a-z][A-Z]", best_form)) and len(best_form) >= 4
        if not (ent["from_meta"] or frame_cnt >= 2 or is_strong_tech):
            continue
        # Drop single-frame all-lowercase or plain capitalized generic words not in meta
        if not ent["from_meta"] and frame_cnt < 2 and not is_strong_tech:
            continue
        rank = (
            1 if ent["from_meta"] else 0,
            min(frame_cnt, 10),
            1 if is_strong_tech else 0,
            len(best_form),
        )
        filtered.append((rank, best_form, ent))

    if not filtered:
        return []

    filtered.sort(key=lambda x: (-x[0][0], -x[0][1], -x[0][2], -x[0][3], x[1].lower()))
    # Prefer intact compound phrases (e.g., "Live Compact", "Penro Loop") over their split single-word fragments
    compound_parts: set[str] = set()
    for _, form, _ in filtered:
        if " " in form:
            for part in form.split():
                compound_parts.add(part.lower())
    selected: list[str] = []
    for _, form, ent in filtered:
        if " " not in form and form.lower() in compound_parts and not re.search(r"[._-]|[a-z][A-Z]", form):
            continue
        selected.append(form)
        if len(selected) >= max_items:
            break
    selected_keys = {re.sub(r"[\s_-]+", "", s).lower() for s in selected}

    # Lightweight non-destructive ASR typo alignment (CJK-boundary safe)
    tr_tokens: list[str] = []
    if tr:
        tr_seen: set[str] = set()
        ascii_word_re = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9._-]{2,24}(?![A-Za-z0-9])")
        ascii_pair_re = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{2,12})\s+([A-Za-z]{2,8})(?![A-Za-z0-9])")
        for seg in tr:
            st = str(seg.get("text") or "")
            for m in ascii_word_re.finditer(st):
                w = m.group(0)
                wl = w.lower()
                if wl not in tr_seen:
                    tr_seen.add(wl)
                    tr_tokens.append(w)
            for m in ascii_pair_re.finditer(st):
                pair = f"{m.group(1)} {m.group(2)}"
                pl = pair.lower()
                if pl not in tr_seen:
                    tr_seen.add(pl)
                    tr_tokens.append(pair)

    from difflib import SequenceMatcher

    lines: list[str] = ["## 术语对照 / glossary\n"]
    for term in selected:
        hints: list[str] = []
        if tr_tokens and term.isascii() and len(term) >= 4:
            t_norm = re.sub(r"[\s._-]+", "", term).lower()
            is_short_acronym = term.isupper() and len(t_norm) <= 4
            for cand in tr_tokens:
                cl = cand.lower()
                c_key = re.sub(r"[\s_-]+", "", cand).lower()
                if c_key in selected_keys or cl == term.lower():
                    continue
                # Exclude pure filename/extension suffixes (e.g. Python -> Python.exe)
                if cl.startswith(term.lower() + "."):
                    continue
                c_norm = re.sub(r"[\s._-]+", "", cand).lower()
                if not c_norm or c_norm == t_norm:
                    continue
                if abs(len(c_norm) - len(t_norm)) > max(3, len(t_norm) // 2):
                    continue
                ratio = SequenceMatcher(None, t_norm, c_norm).ratio()
                same_head = t_norm[0] == c_norm[0]
                if is_short_acronym:
                    if not (same_head and ratio >= 0.85):
                        continue
                elif not ((same_head and ratio >= 0.70) or ratio >= 0.80):
                    continue
                hints.append(cand)
                if len(hints) >= 3:
                    break
        if hints:
            lines.append(f"- {term}（口播疑似识别为：{'、'.join(hints)}）")
        else:
            lines.append(f"- {term}")
    lines.append("")
    return lines


def _build_overview(
    info: dict,
    ocr_raw_rows: list[dict] | None,
    ocr_rows: list[dict] | None,
    dm_windows: list[dict] | None,
    *,
    max_lines: int = 35,
) -> list[str]:
    """Build a pure-rule overview section strictly bounded to <= max_lines."""
    blocks: list[tuple[str, list[str]]] = []

    # 1. Chapters from meta.json (priority 1)
    chapters = info.get("chapters") or []
    ch_items: list[str] = []
    if isinstance(chapters, list) and chapters:
        for ch in chapters:
            if not isinstance(ch, dict):
                continue
            title = str(ch.get("title") or "").strip()
            start = ch.get("start_time")
            if title and start is not None:
                ch_items.append(f"- [{_fmt_mmss(float(start))}] {title}")
    if ch_items:
        blocks.append(("### 章节目录 / chapters", ch_items[:15]))
    else:
        # 2. Act / section titles from OCR when chapters is empty
        act_items: list[str] = []
        seen_act: set[str] = set()
        raw_list = ocr_raw_rows or []
        hs = sorted(float(r.get("h", 0.0)) for r in raw_list if float(r.get("h", 0.0)) > 0)
        med_h = hs[len(hs) // 2] if hs else 20.0
        fh = float(raw_list[0].get("frame_h") or 720) if raw_list else 720.0

        # Scan compressed ocr_rows first (already joined & merged), skip low-confidence (< 0.75)
        scan_rows = list(ocr_rows or [])
        for r in scan_rows:
            if float(r.get("score", 1.0)) < 0.75:
                continue
            txt = str(r.get("text") or "").strip()
            if " | " in txt:
                # Check first segment if packed
                txt = txt.split(" | ", 1)[0].strip()
            if len(txt) < 3 or len(txt) > 36:
                continue
            is_numbered = bool(_ACT_TITLE_RE.match(txt))
            h_val = float(r.get("h", 0.0))
            y_val = float(r.get("y", 0.0))
            is_big_title = (
                h_val >= med_h * 1.45
                and y_val < fh * 0.65
                and float(r.get("score", 1.0)) >= 0.85
                and 4 <= len(txt) <= 24
                and not _has_data_signal(txt)
                and not re.fullmatch(r"[\d.\s%/+-]+", txt)
            )
            if not (is_numbered or is_big_title):
                continue
            norm_k = _norm_ocr_for_sim(txt)
            if norm_k in seen_act:
                continue
            seen_act.add(norm_k)
            act_items.append(f"- [{r['ts']}] {txt}")
            if len(act_items) >= 12:
                break
        if act_items:
            blocks.append(("### 画面幕标题 / visual outline", act_items))

    # 3. Danmaku spikes (top 3-5)
    if dm_windows:
        ranked_w = sorted(
            dm_windows,
            key=lambda w: sum(int(it.get("count", 1)) for it in (w.get("items") or [])),
            reverse=True,
        )[:5]
        ranked_w.sort(key=lambda w: float(w.get("start", 0.0)))
        spike_items: list[str] = []
        for w in ranked_w:
            top_terms = [f"「{it['text']}」×{it['count']}" for it in (w.get("items") or [])[:3]]
            if top_terms:
                spike_items.append(
                    f"- [{_fmt_mmss(w['start'])}-{_fmt_mmss(w['end'])}] {' / '.join(top_terms)}"
                )
        if spike_items:
            blocks.append(("### 观众热议峰值 / danmaku spikes", spike_items))

    # 4. Key data / comparison snapshots (up to 8, deduplicating near-identical lines)
    from difflib import SequenceMatcher
    data_items: list[str] = []
    seen_data_norms: list[str] = []
    for r in (ocr_rows or []):
        if float(r.get("score", 1.0)) < 0.75:
            continue
        txt = str(r.get("text") or "").strip()
        if not _has_data_signal(txt):
            continue
        # Prioritize rich comparison/metric lines (%, VS, a/b, currency/units)
        if not re.search(r"(?:%|\bvs\.?\b|\d+\s*/\s*\d+|\d+(?:\.\d+)?\s*(?:GB|MB|ms|fps|美元|元|个百分点|个点))", txt, re.I):
            continue
        norm_k = _norm_ocr_for_sim(txt)
        if any(norm_k == prev or SequenceMatcher(None, norm_k, prev).ratio() >= 0.78 for prev in seen_data_norms):
            continue
        seen_data_norms.append(norm_k)
        short_txt = txt if len(txt) <= 100 else (txt[:97] + "...")
        data_items.append(f"- [{r['ts']}] {short_txt}")
        if len(data_items) >= 8:
            break
    if data_items:
        blocks.append(("### 关键数据快照 / key metrics", data_items))

    if not blocks:
        return []

    # Render and strictly enforce <= max_lines total
    def _render(blk_list: list[tuple[str, list[str]]]) -> list[str]:
        res = ["## 速览 / overview", ""]
        for heading, items in blk_list:
            if not items:
                continue
            res.append(heading)
            res.extend(items)
            res.append("")
        return res

    rendered = _render(blocks)
    # Trim from the lowest-priority block backwards if over budget
    while len(rendered) > max_lines and blocks:
        trimmed = False
        for i in range(len(blocks) - 1, -1, -1):
            if len(blocks[i][1]) > 1:
                blocks[i][1].pop()
                trimmed = True
                break
        if not trimmed:
            blocks.pop()
        rendered = _render(blocks)
    return rendered


def build_context(
    info: dict,
    tr: list[dict],
    dm: list[dict],
    frame_info: dict | None,
    ocr_rows: list[dict],
    outdir: Path,
    *,
    lyrics_info: dict | None = None,
    ocr_meta: dict | None = None,
    ocr_raw_rows: list[dict] | None = None,
) -> Path:
    """Write the pack a model reads: what it is, what is said, what the room thinks."""
    header_lines: list[str] = []
    header_lines.append(f"# {info['title']}\n")
    header_lines.append(f"- 来源 / source: {info['webpage_url']}")
    header_lines.append(f"- 作者 / uploader: {info['uploader']}")
    dur = int(info.get("duration") or 0)
    header_lines.append(f"- 时长 / duration: {dur // 60}:{dur % 60:02d}")
    if info.get("upload_date"):
        d = info["upload_date"]
        header_lines.append(f"- 发布 / published: {d[:4]}-{d[4:6]}-{d[6:8]}")
    if info.get("view_count") is not None:
        header_lines.append(f"- 播放 / views: {info['view_count']}")
    if info.get("detected_language"):
        prob = info.get("language_probability")
        prob_str = f" (p={float(prob):.2f})" if prob is not None else ""
        header_lines.append(f"- 识别语种 / language: {info['detected_language']}{prob_str}")
    header_lines.append("")

    if info.get("description"):
        header_lines.append("## 简介 / description\n")
        header_lines.append(info["description"].strip() + "\n")

    raw_rows_for_meta = ocr_raw_rows if ocr_raw_rows is not None else ((ocr_meta.get("raw_rows") if ocr_meta else None) or [])
    dm_preview_windows = aggregate_danmaku(dm, max_lines=None)["windows"] if dm else []
    overview_lines = _build_overview(info, raw_rows_for_meta, ocr_rows, dm_preview_windows, max_lines=35)
    glossary_lines = _build_glossary(info, raw_rows_for_meta, tr, max_items=20)

    tr_lines: list[str] = []
    if tr:
        total = len(tr)
        low_count = sum(1 for r in tr if r.get("low_confidence"))
        high_count = total - low_count
        high_pct = round(high_count * 100 / total)
        low_pct = 100 - high_pct
        tr_lines.append("## 口播全文 / transcript\n")
        tr_lines.append(
            f"> 可信度分布：高可信 {high_count} 段（{high_pct}%）/ 低可信 {low_count} 段（{low_pct}%）。"
            "标 ⚠️ 的段落请勿当作原话引用。\n"
        )
        for row in tr:
            mark = " ⚠️" if row.get("low_confidence") else ""
            tr_lines.append(f"[{row['start']:7.1f}] {row['text']}{mark}")
        tr_lines.append("")

    ocr_lines: list[str] = []
    if ocr_rows or (ocr_meta and ocr_meta.get("raw_count", 0) > 0):
        ocr_lines.append("## 画面文字 / on-screen text\n")
        if ocr_meta is not None:
            raw_count = ocr_meta.get("raw_count", len(ocr_rows))
            folded_ui = ocr_meta.get("folded_ui") or []
            folded_subs = int(ocr_meta.get("folded_subtitles", 0))
            low_conf = int(ocr_meta.get("low_conf_count", 0))
            ocr_lines.append(
                f"> 原始 {raw_count} 块 → 压缩后 {len(ocr_rows)} 条"
                f"（已折叠常驻界面 {len(folded_ui)} 项、口播重合硬字幕 {folded_subs} 条；"
                f"低置信度 ⚠️ {low_conf} 条，完整坐标见 `ocr_raw.json`）。"
            )
            if folded_ui:
                ocr_lines.append(f"> 常驻界面元素（已折叠）：{'、'.join(folded_ui)}")
            ocr_lines.append("")
        for row in ocr_rows:
            ts = row["ts"]
            last_ts = row.get("last_ts", ts)
            span_str = f"{ts}-{last_ts}" if (last_ts and last_ts != ts) else ts
            mark = " ⚠️" if float(row.get("score", 1.0)) < 0.75 else ""
            ocr_lines.append(f"- [{span_str}] {row['text']}{mark}")
        ocr_lines.append("")
        review_items = (ocr_meta.get("review_items") or []) if ocr_meta else []
        if review_items:
            ocr_lines.append("### 待核对 / low-confidence OCR\n")
            max_review = 15
            for item in review_items[:max_review]:
                span_str = f"{item['ts']}-{item['last_ts']}" if (item.get("last_ts") and item["last_ts"] != item["ts"]) else item["ts"]
                ocr_lines.append(f"- [{span_str}] {item['text']} (score={item['score']:.2f}, {item['reason']})")
            if len(review_items) > max_review:
                ocr_lines.append(f"> 其余 {len(review_items) - max_review} 条待核对记录见 `ocr_raw.json`。")
            ocr_lines.append("")

    lyrics_lines: list[str] = []
    if lyrics_info is not None:
        sheets = lyrics_info.get("sheets") or []
        sheet_names = ", ".join(f"`{s.name}`" for s in sheets) if sheets else "无"
        lyrics_lines.append("## 歌词 / lyrics\n")
        lyrics_lines.append(
            f"- 逐句歌词：`{lyrics_info['lyrics_txt'].name}`（共 {len(lyrics_info.get('rows') or [])} 行）"
        )
        lyrics_lines.append(
            f"- 拼图索引：`{lyrics_info['lyrics_index'].name}`"
            f"（去重关键帧 {lyrics_info.get('key_frame_count', 0)} 格，"
            f"OCR {lyrics_info.get('ocr_frames', 0)}/{lyrics_info.get('total_frames', 0)} 帧）"
        )
        lyrics_lines.append(f"- 歌词拼图：{sheet_names}")
        lyrics_lines.append("")

    frame_lines: list[str] = []
    if frame_info:
        grids = frame_info.get("grids") or [frame_info["grid"]]
        tile_w = frame_info.get("tile_w", 440)
        per_sheet = frame_info.get("per_sheet", frame_info["rows"] * frame_info["cols"])
        frame_lines.append("## 画面 / frames\n")
        if len(grids) > 1:
            names = ", ".join(f"`{g.name}`" for g in grids)
            frame_lines.append(
                f"contact sheets: {names}"
                f"（共 {len(grids)} 张，每张 {frame_info['rows']} 行 × {frame_info['cols']} 列，每格 {tile_w}px，间隔约 {frame_info['step']} 秒，共 {len(frame_info['timestamps'])} 格，索引见 `frames.md`）"
            )
        else:
            frame_lines.append(
                f"contact sheet: `{grids[0].name}`"
                f"（{frame_info['rows']} 行 × {frame_info['cols']} 列，每格 {tile_w}px，间隔约 {frame_info['step']} 秒，共 {len(frame_info['timestamps'])} 格，索引见 `frames.md`）"
            )
        frame_lines.append("")
        frame_lines.append("## 帧索引 / frame index\n")
        for idx, _, ts in frame_info["timestamps"]:
            if len(grids) > 1:
                s_idx = (idx - 1) // per_sheet
                local_idx = (idx - 1) % per_sheet + 1
                sheet_name = grids[min(s_idx, len(grids) - 1)].name
                frame_lines.append(f"- [{ts}] 第 {idx} 格（`{sheet_name}` 第 {local_idx} 格）")
            else:
                frame_lines.append(f"- [{ts}] 第 {idx} 格")
        frame_lines.append("")

    dm_lines: list[str] = []
    if dm:
        # 计算非弹幕正文总行数，按 D <= other // 3 兜底保证弹幕（含高频弹幕）占比 <= 25%
        other_line_count = sum(
            s.count("\n") + 1 for s in (header_lines + overview_lines + glossary_lines + tr_lines + ocr_lines + lyrics_lines + frame_lines)
        )
        max_dm_lines = (other_line_count // 3) if len(dm) >= 100 else None
        agg = aggregate_danmaku(dm, max_lines=max_dm_lines)

        dm_lines.append("## 弹幕 / danmaku (audience voice)\n")
        if agg.get("sampled"):
            b_min = agg["bucket_sec"] // 60
            dm_lines.append(
                f"> 原始 {agg['total_raw']} 条弹幕 → 保留共识（≥2次）{agg['consensus_count']} 条"
                f" + 按每 {b_min} 分钟分桶采样 {agg['single_count']} 条（完整版见 `danmaku.txt`）。\n"
            )
        for row in agg["merged"]:
            cnt = row.get("count", 1)
            if cnt > 1:
                dm_lines.append(f"[{row['t']:6.1f}] 「{row['text']}」×{cnt}")
            else:
                dm_lines.append(f"[{row['t']:6.1f}] {row['text']}")
        dm_lines.append("")

        if agg["windows"]:
            dm_lines.append("## 高频弹幕 / danmaku spikes\n")
            for w in agg["windows"]:
                dm_lines.append(f"### [{_fmt_mmss(w['start'])}-{_fmt_mmss(w['end'])}] 高频弹幕")
                for it in w["items"]:
                    dm_lines.append(f"- 「{it['text']}」×{it['count']}")
                dm_lines.append("")

    lines = header_lines + overview_lines + glossary_lines + tr_lines + ocr_lines + lyrics_lines + dm_lines + frame_lines
    path = outdir / "context.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="videolens", description="Give an AI eyes for a video.")
    ap.add_argument("url", help="video URL (bilibili / youtube / anything yt-dlp supports) or local video path")
    ap.add_argument("-o", "--out", default=None, help="output directory (default: ./<video id>)")
    ap.add_argument("--lang", default="auto", help="transcription language (default: auto detect; e.g. zh/en/ja)")
    ap.add_argument("--model", default="medium", help="faster-whisper model name (tiny/base/small/medium/large-v3)")
    ap.add_argument("--model-dir", default=None, help="explicit path to a faster-whisper snapshot")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="auto = try GPU (needs nvidia-cublas-cu12 + nvidia-cudnn-cu12), fall back to CPU")
    ap.add_argument("--frames", type=int, default=30, help="target frame count in the contact sheet (0 = skip)")
    ap.add_argument("--max-gap", type=float, default=15.0,
                    help="max seconds between sampled frames; long videos auto-increase frame count (0 = no cap)")
    ap.add_argument("--no-video", action="store_true", help="audio only, no frame sheet")
    ap.add_argument("--no-danmaku", action="store_true", help="skip danmaku")
    ap.add_argument("--no-ocr", action="store_true", help="skip on-screen text OCR")
    ap.add_argument("--lyrics", action="store_true", help="lyrics mode: 2fps extraction, frame-diff OCR filter, lyrics.txt and paged PIL sheets")
    ap.add_argument("--lyrics-diff", type=float, default=0.015,
                    help="mean abs grayscale diff threshold (0-1) to trigger OCR in --lyrics mode. "
                         "default 0.015 keeps near-complete recall; raise to 0.03+ for speed, "
                         "use 0 to OCR every frame (static-background MVs)")
    ap.add_argument("--sheet-engine", default="pil", choices=["pil", "ffmpeg"],
                    help="contact sheet rendering engine (default: pil)")
    ap.add_argument("--frame-strategy", default="uniform", choices=["uniform", "hybrid"],
                    help="frame sampling strategy: uniform (default) or hybrid (scene-change + max-gap fill)")
    ap.add_argument("--scene-threshold", type=float, default=0.35,
                    help="ffmpeg scene-change threshold for --frame-strategy hybrid (default: 0.35)")
    ap.add_argument("--min-scene-gap", type=float, default=2.0,
                    help="minimum seconds between scene-change frames in hybrid mode (default: 2.0)")
    ap.add_argument("--force", action="store_true",
                    help="ignore cached artifacts and force a full pipeline rerun")
    ap.add_argument("--rebuild", action="store_true",
                    help="offline rebuild: read existing meta/transcript/danmaku/ocr_raw from output dir and rewrite context.md")
    ap.add_argument("--no-initial-prompt", action="store_true",
                    help="disable auto Whisper initial_prompt built from title/description")
    ap.add_argument("--initial-prompt", default=None,
                    help="explicit Whisper initial_prompt override")
    args = ap.parse_args(argv)

    raw_source = args.url
    source_path = Path(raw_source)
    is_local_dir = source_path.is_dir()
    is_local_file = source_path.is_file()

    if args.rebuild:
        if args.out:
            workdir = Path(args.out)
        elif is_local_dir:
            workdir = source_path
        else:
            workdir = Path.cwd() / "out" / _default_out_name(raw_source, is_local=is_local_file)
        if not workdir.is_dir():
            raise SystemExit(f"--rebuild target directory does not exist: {workdir}")
        prepare_env(workdir)
        cache_meta = _load_cache_meta(workdir)
        meta_path = workdir / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            info = _info_from_meta(meta, raw_source)
        else:
            info = {
                "title": workdir.name,
                "uploader": "",
                "duration": 0,
                "upload_date": "",
                "view_count": None,
                "like_count": None,
                "description": "",
                "webpage_url": raw_source,
                "id": workdir.name,
                "extractor": "local",
            }
        tr_meta = cache_meta.get("transcript") or {}
        if tr_meta.get("detected_language"):
            info["detected_language"] = tr_meta["detected_language"]
            info["language_probability"] = tr_meta.get("language_probability")

        tr_path = workdir / "transcript.json"
        tr: list[dict] = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.is_file() else []
        log(f"rebuild: loaded transcript.json ({len(tr)} segments)")

        dm_file = _find_cached_danmaku(workdir)
        dm = parse_danmaku(dm_file)
        if dm and not (workdir / "danmaku.txt").is_file():
            with io.open(workdir / "danmaku.txt", "w", encoding="utf-8") as fh:
                for row in dm:
                    fh.write(f"[{row['t']:6.1f}] {row['text']}\n")

        ocr_raw = _load_ocr_raw(workdir / "ocr_raw.json")
        frame_info = _load_frame_info_from_cache(workdir, ocr_raw=ocr_raw)
        if args.no_ocr or not ocr_raw:
            ocr_meta = None
            ocr_rows: list[dict] = []
            if not args.no_ocr and not ocr_raw:
                log("rebuild: ocr_raw.json not found; skipping on-screen OCR section")
        else:
            fts = [float(item[1]) for item in (ocr_raw.get("timestamps") or []) if isinstance(item, list) and len(item) >= 2]
            ocr_meta = _ocr_postprocess(
                ocr_raw["rows"],
                total_frames=int(ocr_raw.get("total_frames") or len(fts) or 1),
                mode="normal",
                frame_step=float(ocr_raw.get("step") or (frame_info["step"] if frame_info else 15.0)),
                frame_timestamps=fts,
                transcript=tr,
                return_meta=True,
            )
            ocr_rows = ocr_meta["rows"]

        ctx = build_context(
            info, tr, dm, frame_info, ocr_rows, workdir,
            ocr_meta=ocr_meta,
            ocr_raw_rows=(ocr_raw["rows"] if ocr_raw else []),
        )
        log(f"rebuild done -> {ctx}")
        print()
        print(f"  context : {ctx}")
        print(f"  segments: {len(tr)}   danmaku: {len(dm)}   frames: {'yes' if frame_info else 'no'}   ocr: {len(ocr_rows)}")
        return 0

    skip_resolve = is_local_file or (
        bool(args.out) and not args.force and (Path(args.out) / "meta.json").is_file()
    )
    resolved_url = raw_source if skip_resolve else resolve_url(raw_source)
    workdir = Path(args.out) if args.out else Path.cwd() / "out" / _default_out_name(resolved_url, is_local=is_local_file)
    workdir.mkdir(parents=True, exist_ok=True)
    prepare_env(workdir)
    cache_meta = {} if args.force else _load_cache_meta(workdir)

    want_video = not args.no_video and (args.lyrics or args.frames > 0)
    if is_local_file:
        log(f"local source: {source_path.resolve()}")
        bundle = load_local_video(source_path, want_video=want_video)
    else:
        log(f"source: {resolved_url}")
        bundle = fetch(
            resolved_url,
            workdir,
            want_video=want_video,
            want_danmaku=not args.no_danmaku,
            force=args.force,
            cache_meta=cache_meta,
        )
    info = bundle["info"]

    if args.no_initial_prompt:
        initial_prompt = ""
        hotwords = ""
    elif args.initial_prompt is not None:
        initial_prompt = args.initial_prompt.strip()
        hotwords = ""
    else:
        initial_prompt = _build_initial_prompt(info)
        hotwords = _build_hotwords(info)
    initial_prompt_hash = _hash_prompt(f"{initial_prompt}|{hotwords}" if (initial_prompt or hotwords) else "")

    tr_path = workdir / "transcript.json"
    tr_cache = cache_meta.get("transcript") or {}
    tr_hit = (
        not args.force
        and tr_path.is_file()
        and tr_cache.get("model") == args.model
        and tr_cache.get("lang") == args.lang
        and tr_cache.get("initial_prompt_hash", "") == initial_prompt_hash
    )
    if tr_hit:
        tr = json.loads(tr_path.read_text(encoding="utf-8"))
        log(f"cache hit: transcript.json ({len(tr)} segments, skip whisper)")
        if tr_cache.get("detected_language"):
            info["detected_language"] = tr_cache["detected_language"]
            info["language_probability"] = tr_cache.get("language_probability")
    else:
        raw = to_raw(bundle["audio"], workdir)
        lang = None if args.lang == "auto" else args.lang
        tr, lang_info = transcribe(
            raw,
            workdir,
            model_name=args.model,
            model_dir=args.model_dir,
            lang=lang,
            device=args.device,
            initial_prompt=initial_prompt or None,
            hotwords=hotwords or None,
        )
        if lang_info.get("language"):
            info["detected_language"] = lang_info["language"]
            info["language_probability"] = lang_info["probability"]
        cache_meta["transcript"] = {
            "model": args.model,
            "lang": args.lang,
            "initial_prompt": initial_prompt,
            "initial_prompt_hash": initial_prompt_hash,
            "detected_language": lang_info.get("language") or "",
            "language_probability": lang_info.get("probability"),
        }

    dm = parse_danmaku(bundle["danmaku"])
    if dm:
        with io.open(workdir / "danmaku.txt", "w", encoding="utf-8") as fh:
            for row in dm:
                fh.write(f"[{row['t']:6.1f}] {row['text']}\n")

    ocr_meta: dict | None = None
    if args.lyrics:
        frame_info = None
        ocr_rows = []
        lyrics_info = lyrics_pipeline(
            bundle["video"],
            workdir,
            diff_threshold=args.lyrics_diff,
            no_ocr=args.no_ocr,
        )
    else:
        lyrics_info = None
        frame_strategy = args.frame_strategy
        ocr_raw_path = workdir / "ocr_raw.json"
        fr_cache = cache_meta.get("frames") or {}
        cached_frame_info = _load_frame_info_from_cache(workdir) if not args.force else None
        ocr_raw_cached = _load_ocr_raw(ocr_raw_path) if (not args.force and not args.no_ocr) else None
        effective_sheet_engine = "pil" if frame_strategy == "hybrid" else args.sheet_engine
        frames_params_match = (
            fr_cache.get("frames") == args.frames
            and float(fr_cache.get("max_gap", -1)) == float(args.max_gap)
            and fr_cache.get("frame_strategy") == frame_strategy
            and fr_cache.get("sheet_engine") == effective_sheet_engine
            and (
                frame_strategy != "hybrid"
                or (
                    float(fr_cache.get("scene_threshold", -1)) == float(args.scene_threshold)
                    and float(fr_cache.get("min_scene_gap", -1)) == float(args.min_scene_gap)
                )
            )
        )
        if (
            not args.force
            and args.frames > 0
            and not args.no_video
            and frames_params_match
            and cached_frame_info is not None
            and (args.no_ocr or ocr_raw_cached is not None)
        ):
            frame_info = _load_frame_info_from_cache(workdir, ocr_raw=ocr_raw_cached)
            if args.no_ocr:
                log("cache hit: frames (skip frame extraction)")
                ocr_rows = []
            else:
                log("cache hit: ocr_raw.json + frames (skip frame extraction and rapidocr)")
                fts = [float(item[1]) for item in (ocr_raw_cached.get("timestamps") or []) if isinstance(item, list) and len(item) >= 2]
                ocr_meta = _ocr_postprocess(
                    ocr_raw_cached["rows"],
                    total_frames=int(ocr_raw_cached.get("total_frames") or len(fts) or 1),
                    mode="normal",
                    frame_step=float(ocr_raw_cached.get("step") or (frame_info["step"] if frame_info else 15.0)),
                    frame_timestamps=fts,
                    transcript=tr,
                    return_meta=True,
                )
                ocr_rows = ocr_meta["rows"]
        else:
            frame_info = frames(
                bundle["video"],
                workdir,
                count=args.frames,
                max_gap=args.max_gap,
                sheet_engine=args.sheet_engine,
                frame_strategy=frame_strategy,
                scene_threshold=args.scene_threshold,
                min_scene_gap=args.min_scene_gap,
            )
            if args.no_ocr or not frame_info:
                ocr_rows = []
            else:
                ocr_meta = ocr_frames(
                    frame_info,
                    mode="normal",
                    workdir=workdir,
                    frame_strategy=frame_strategy,
                    transcript=tr,
                    return_meta=True,
                )
                ocr_rows = ocr_meta["rows"]
            if frame_info is not None:
                cache_meta["frames"] = {
                    "frames": args.frames,
                    "max_gap": float(args.max_gap),
                    "frame_strategy": frame_strategy,
                    "scene_threshold": float(args.scene_threshold),
                    "min_scene_gap": float(args.min_scene_gap),
                    "sheet_engine": effective_sheet_engine,
                    "step": float(frame_info.get("step") or 0.0),
                    "total_frames": len(frame_info.get("timestamps") or []),
                }

    _save_cache_meta(workdir, cache_meta)
    ocr_raw_rows_final = (ocr_meta.get("raw_rows") if ocr_meta else None) or []
    ctx = build_context(
        info, tr, dm, frame_info, ocr_rows, workdir,
        lyrics_info=lyrics_info,
        ocr_meta=ocr_meta,
        ocr_raw_rows=ocr_raw_rows_final,
    )

    log(f"done -> {ctx}")
    print()
    print(f"  context : {ctx}")
    if lyrics_info is not None:
        print(
            f"  segments: {len(tr)}   danmaku: {len(dm)}   lyrics: {len(lyrics_info['rows'])} "
            f"(ocr {lyrics_info['ocr_frames']}/{lyrics_info['total_frames']})"
        )
    else:
        print(f"  segments: {len(tr)}   danmaku: {len(dm)}   frames: {'yes' if frame_info else 'no'}   ocr: {len(ocr_rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
