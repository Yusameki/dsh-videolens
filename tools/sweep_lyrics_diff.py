#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sweep --lyrics-diff thresholds using extracted frames and an offline OCR cache."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from typing import Any


def _load_module(name: str, path: Path) -> Any:
    """Load a sibling Python module from an explicit file path."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_thresholds(raw: str) -> list[float]:
    values: list[float] = []
    for part in raw.split(","):
        s = part.strip()
        if s:
            values.append(float(s))
    if not values:
        raise ValueError("at least one threshold must be provided")
    return values


def _normalize_cache_rows(raw_rows: list[dict], frame_files: list[Path]) -> list[dict]:
    """Ensure cached OCR rows have id/ts/frame_w/frame_h fields expected by _ocr_postprocess."""
    fw = fh = 0
    if frame_files:
        try:
            from PIL import Image
            with Image.open(frame_files[0]) as im:
                fw, fh = im.size
        except Exception:
            fw = fh = 0

    normalized: list[dict] = []
    for idx, row in enumerate(raw_rows, start=1):
        item = dict(row)
        t_val = float(item.get("t", 0.0))
        item["t"] = round(t_val, 1)
        if "id" not in item:
            item["id"] = f"r{idx:05d}"
        if "ts" not in item:
            sec = max(0, int(t_val))
            item["ts"] = f"{sec // 60:02d}:{sec % 60:02d}"
        if "frame_w" not in item and fw:
            item["frame_w"] = fw
        if "frame_h" not in item and fh:
            item["frame_h"] = fh
        normalized.append(item)
    return normalized


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Sweep --lyrics-diff thresholds offline using cached OCR.")
    ap.add_argument("--frames", type=Path, required=True, help="directory containing 2fps extracted *.png frames")
    ap.add_argument("--cache", type=Path, required=True, help="JSON array of cached OCR blocks with t, text, and box coords")
    ap.add_argument("--ref", type=Path, required=True, help="human-verified reference transcript path")
    ap.add_argument("--thresholds", default="0.03,0.02,0.015,0.01,0", help="comma-separated diff thresholds")
    ap.add_argument("--window", type=float, default=3.0, help="matching time window in seconds (default: 3.0)")
    ap.add_argument("--threshold", type=float, default=0.55, help="SequenceMatcher ratio threshold (default: 0.55)")
    args = ap.parse_args(argv)

    tools_dir = Path(__file__).resolve().parent
    repo_dir = tools_dir.parent
    vl = _load_module("videolens", repo_dir / "videolens.py")
    el = _load_module("eval_lyrics", tools_dir / "eval_lyrics.py")

    frame_files = sorted(args.frames.glob("*.png"))
    if not frame_files:
        raise SystemExit(f"no *.png frames found in {args.frames}")

    # Assumes 2fps dense extraction (videolens.py --lyrics convention): frame index i maps to i * 0.5 seconds.
    timestamps = [(i + 1, i * 0.5, vl._fmt_mmss(i * 0.5)) for i in range(len(frame_files))]
    total_frames = len(frame_files)

    raw_cache = json.loads(args.cache.read_text(encoding="utf-8"))
    if not isinstance(raw_cache, list):
        raise SystemExit(f"cache must be a JSON array: {args.cache}")
    cache_rows = _normalize_cache_rows(raw_cache, frame_files)
    ref_rows = el.parse_timestamped_lines(args.ref)
    thresholds = _parse_thresholds(args.thresholds)

    print("| 阈值 | OCR 帧数 | 占比 | 歌词行数 | 时间点召回 | 内容级召回 |")
    print("| --- | --- | --- | --- | --- | --- |")

    for th in thresholds:
        with contextlib.redirect_stdout(io.StringIO()):
            kept_files, kept_ts = vl._filter_frames_by_diff(frame_files, timestamps, threshold=th)
            kept_t = {round(float(t_sec), 1) for _, t_sec, _ in kept_ts}
            filtered_rows = [dict(r) for r in cache_rows if round(float(r["t"]), 1) in kept_t]
            merged = vl._ocr_postprocess(filtered_rows, total_frames=len(kept_files))

        ordered = sorted(merged, key=lambda r: r["t"])
        pred_rows = [(float(r["t"]), str(r.get("ts") or vl._fmt_mmss(float(r["t"]))), str(r["text"])) for r in ordered]
        res = el.evaluate_rows(pred_rows, ref_rows, window=args.window, threshold=args.threshold)

        ocr_count = len(kept_files)
        pct = f"{(ocr_count * 100 / total_frames):.0f}%"
        th_label = str(int(th)) if th == 0 else f"{th:g}"
        print(
            f"| {th_label} | {ocr_count}/{total_frames} | {pct} | {len(pred_rows)} "
            f"| {res['time_hits']}/{res['total']} | {res['content_hits']}/{res['total']} |"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
