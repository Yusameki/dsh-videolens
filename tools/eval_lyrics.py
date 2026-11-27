#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate lyrics.txt against a human-verified reference transcript."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
from pathlib import Path
import re
import sys

_LINE_RE = re.compile(r"^\s*\[(\d{1,3}):(\d{2})(?:\.(\d+))?\]\s*(.+?)\s*$")
_NON_WORD_RE = re.compile(r"[\W_]+", flags=re.UNICODE)


def parse_timestamped_lines(path: Path) -> list[tuple[float, str, str]]:
    """Parse `[mm:ss] text` lines from a text file, ignoring other lines."""
    rows: list[tuple[float, str, str]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _LINE_RE.match(raw_line)
        if not match:
            continue
        mm = int(match.group(1))
        ss = int(match.group(2))
        frac = float("0." + match.group(3)) if match.group(3) else 0.0
        seconds = mm * 60 + ss + frac
        ts_str = f"{mm:02d}:{ss:02d}"
        text = match.group(4).strip()
        if text:
            rows.append((seconds, ts_str, text))
    return rows


def normalize_text(text: str) -> str:
    """Strip punctuation/whitespace and lowercase for similarity comparison."""
    return _NON_WORD_RE.sub("", text).lower()


def line_similarity(ref_norm: str, cand_norm: str, threshold: float) -> tuple[bool, float]:
    """Return (is_hit, score) using SequenceMatcher ratio or >=2-char containment."""
    if not ref_norm or not cand_norm:
        return False, 0.0
    ratio = SequenceMatcher(None, ref_norm, cand_norm).ratio()
    contained = min(len(ref_norm), len(cand_norm)) >= 2 and (
        ref_norm in cand_norm or cand_norm in ref_norm
    )
    if contained:
        return True, 1.0
    return ratio >= threshold, ratio


def evaluate_rows(
    pred_rows: list[tuple[float, str, str]],
    ref_rows: list[tuple[float, str, str]],
    *,
    window: float = 3.0,
    threshold: float = 0.55,
) -> dict:
    """Compute time-point recall and content-level recall within +-window seconds."""
    total = len(ref_rows)
    time_hits = 0
    content_hits = 0
    missed: list[dict] = []

    pred_normed = [(t, ts, text, normalize_text(text)) for t, ts, text in pred_rows]

    for ref_t, ref_ts, ref_text in ref_rows:
        ref_norm = normalize_text(ref_text)
        candidates = [item for item in pred_normed if abs(item[0] - ref_t) <= window]
        if candidates:
            time_hits += 1

        hit = False
        best_score = 0.0
        for _, _, _, cand_norm in candidates:
            cand_hit, score = line_similarity(ref_norm, cand_norm, threshold)
            if score > best_score:
                best_score = score
            if cand_hit:
                hit = True

        if hit:
            content_hits += 1
        else:
            missed.append({
                "t": ref_t,
                "ts": ref_ts,
                "text": ref_text,
                "best_score": round(best_score, 2),
            })

    time_recall = (time_hits / total) if total else 0.0
    content_recall = (content_hits / total) if total else 0.0
    return {
        "total": total,
        "time_hits": time_hits,
        "content_hits": content_hits,
        "time_recall": time_recall,
        "content_recall": content_recall,
        "missed": missed,
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Evaluate lyrics.txt recall against a reference transcript.")
    ap.add_argument("lyrics", type=Path, help="generated lyrics.txt path")
    ap.add_argument("reference", type=Path, help="human-verified reference transcript path")
    ap.add_argument("--window", type=float, default=3.0, help="matching time window in seconds (default: 3.0)")
    ap.add_argument("--threshold", type=float, default=0.55, help="SequenceMatcher ratio threshold (default: 0.55)")
    ap.add_argument("--min-recall", type=float, default=0.90, help="minimum recall for exit code 0 (default: 0.90)")
    args = ap.parse_args(argv)

    pred_rows = parse_timestamped_lines(args.lyrics)
    ref_rows = parse_timestamped_lines(args.reference)
    result = evaluate_rows(pred_rows, ref_rows, window=args.window, threshold=args.threshold)

    total = result["total"]
    print(f"Predicted lines : {len(pred_rows)}")
    print(f"Reference lines : {total}")
    print(f"Time recall     : {result['time_hits']}/{total} ({result['time_recall'] * 100:.1f}%)")
    print(f"Content recall  : {result['content_hits']}/{total} ({result['content_recall'] * 100:.1f}%)")

    if result["missed"]:
        print(f"\nMissed lines ({len(result['missed'])}):")
        for item in result["missed"]:
            print(f"- [{item['ts']}] {item['text']} (best={item['best_score']:.2f})")

    passed = (
        total > 0
        and result["time_recall"] >= args.min_recall
        and result["content_recall"] >= args.min_recall
    )
    status = "PASS" if passed else "FAIL"
    print(
        f"\nSUMMARY time_recall={result['time_hits']}/{total} ({result['time_recall'] * 100:.1f}%) "
        f"content_recall={result['content_hits']}/{total} ({result['content_recall'] * 100:.1f}%) "
        f"min_recall={args.min_recall * 100:.1f}% status={status}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
