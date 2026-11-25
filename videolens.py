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
import math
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


def transcribe(
    raw: Path,
    outdir: Path,
    *,
    model_name: str,
    model_dir: str | None,
    lang: str | None,
    device: str = "auto",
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
    segments, info = model.transcribe(
        samples,
        language=lang,
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=False,
        word_timestamps=True,
    )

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


def frames(video: Path | None, workdir: Path, *, count: int, max_gap: float = 15.0) -> dict | None:
    if not video or not which("ffmpeg") or count <= 0:
        return None
    try:
        duration = float(run([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", str(video),
        ]).stdout.strip())
    except Exception:
        duration = 0.0

    step = _calc_frame_step(duration, count, max_gap)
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

    layout = _plan_grid_layout(len(frame_files))
    cols, rows = layout["cols"], layout["rows"]
    tile_w, font_size = layout["tile_w"], layout["font_size"]
    sheets = layout["sheets"]

    # 在每格左下角烧上 mm:ss 时间戳并拼成 contact sheet（超过 120 格自动拆成 grid_1.png / grid_2.png）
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

    timestamps = [(i + 1, i * step, _fmt_mmss(i * step)) for i in range(len(frame_files))]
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
    if ocr_rows:
        ocr_lines.append("## 画面文字 / on-screen text\n")
        for row in ocr_rows:
            ocr_lines.append(f"- [{row['ts']}] {row['text']}")
        ocr_lines.append("")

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
        other_line_count = sum(s.count("\n") + 1 for s in (header_lines + tr_lines + ocr_lines + frame_lines))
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

    lines = header_lines + tr_lines + ocr_lines + dm_lines + frame_lines
    path = outdir / "context.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="videolens", description="Give an AI eyes for a video.")
    ap.add_argument("url", help="video URL (bilibili / youtube / anything yt-dlp supports)")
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
    tr, lang_info = transcribe(raw, workdir, model_name=args.model, model_dir=args.model_dir, lang=lang, device=args.device)
    if lang_info.get("language"):
        info["detected_language"] = lang_info["language"]
        info["language_probability"] = lang_info["probability"]

    dm = parse_danmaku(bundle["danmaku"])
    if dm:
        with io.open(workdir / "danmaku.txt", "w", encoding="utf-8") as fh:
            for row in dm:
                fh.write(f"[{row['t']:6.1f}] {row['text']}\n")

    frame_info = frames(bundle["video"], workdir, count=args.frames, max_gap=args.max_gap)
    ocr_rows = [] if args.no_ocr else ocr_frames(frame_info)
    ctx = build_context(info, tr, dm, frame_info, ocr_rows, workdir)

    log(f"done -> {ctx}")
    print()
    print(f"  context : {ctx}")
    print(f"  segments: {len(tr)}   danmaku: {len(dm)}   frames: {'yes' if frame_info else 'no'}   ocr: {len(ocr_rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
