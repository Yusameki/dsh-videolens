#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline evaluator for dsh-videolens context.md quality and v3->v4 compression."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys

_SECTION_RE = re.compile(r"^##\s+(.+?)\s*$")
_OCR_LINE_RE = re.compile(
    r"^\s*-\s*\[(\d{1,3}):(\d{2})(?:-(\d{1,3}):(\d{2}))?\]\s*(.+?)\s*$"
)
_TR_LINE_RE = re.compile(r"^\s*\[\s*(\d+(?:\.\d+)?)\]\s*(.+?)\s*$")
_FULLWIDTH_TRANS = str.maketrans({
    "（": "(", "）": ")", "：": ":", "，": ",", "。": ".",
    "／": "/", "！": "!", "？": "?", "【": "[", "】": "]",
    "「": "[", "」": "]", "『": "[", "』": "]", "—": "-",
    "－": "-", "　": " ", "·": ".", "•": ".",
})
_NON_WORD_RE = re.compile(r"[\W_]+", flags=re.UNICODE)
_DATA_TOKEN_RE = re.compile(
    r"(?:"
    r"\d+(?:\.\d+)?\s*%"
    r"|\b\d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?\b"
    r"|\b\d+(?:\.\d+)?\s*(?:GB|MB|KB|TB|ms|fps|Hz|GHz|tok/s|美元|元)\b"
    r"|[¥$]\s*\d+(?:\.\d+)?"
    r")",
    flags=re.IGNORECASE,
)


def _norm(text: str) -> str:
    return _NON_WORD_RE.sub("", text.translate(_FULLWIDTH_TRANS)).lower()


def _canon_section(raw_title: str) -> str:
    head = raw_title.split("/")[0].strip()
    if "速览" in head or "overview" in raw_title.lower():
        return "速览"
    if "术语" in head or "glossary" in raw_title.lower():
        return "术语对照"
    if "口播" in head or "transcript" in raw_title.lower():
        return "口播全文"
    if "画面文字" in head or "on-screen" in raw_title.lower():
        return "画面文字"
    if "高频弹幕" in head or "spikes" in raw_title.lower():
        return "弹幕"
    if "弹幕" in head or "danmaku" in raw_title.lower():
        return "弹幕"
    if "帧索引" in head or "frame index" in raw_title.lower():
        return "帧索引"
    if "画面" in head or "frames" in raw_title.lower():
        return "画面"
    if "简介" in head or "description" in raw_title.lower():
        return "简介"
    return head


def parse_context(path: Path) -> dict:
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines()
    total_bytes = path.stat().st_size
    total_lines = len(lines)

    sec_lines: dict[str, list[str]] = {}
    cur_sec = "头部"
    for line in lines:
        m = _SECTION_RE.match(line)
        if m:
            cur_sec = _canon_section(m.group(1))
        sec_lines.setdefault(cur_sec, []).append(line)

    # Parse OCR bullet entries (stop at ### 待核对 subsection)
    ocr_entries: list[dict] = []
    in_review = False
    for line in sec_lines.get("画面文字", []):
        if line.strip().startswith("###"):
            in_review = True
            continue
        if in_review:
            continue
        m = _OCR_LINE_RE.match(line)
        if not m:
            continue
        t0 = int(m.group(1)) * 60 + int(m.group(2))
        t1 = (int(m.group(3)) * 60 + int(m.group(4))) if m.group(3) else t0
        txt = m.group(5).strip()
        if txt.endswith("⚠️"):
            txt = txt[:-2].strip()
        ocr_entries.append({"t0": float(t0), "t1": float(t1), "text": txt})

    # Parse transcript entries from context.md as fallback when transcript.json not provided
    tr_entries: list[dict] = []
    for line in sec_lines.get("口播全文", []):
        m = _TR_LINE_RE.match(line)
        if not m:
            continue
        t = float(m.group(1))
        txt = m.group(2).strip()
        if txt.endswith("⚠️"):
            txt = txt[:-2].strip()
        tr_entries.append({"start": t, "end": t + 3.0, "text": txt})

    sec_counts = {k: len(v) for k, v in sec_lines.items()}
    ocr_section_text = "\n".join(sec_lines.get("画面文字", []))
    return {
        "path": path,
        "bytes": total_bytes,
        "lines": total_lines,
        "raw_text": raw_text,
        "ocr_section_text": ocr_section_text,
        "sec_counts": sec_counts,
        "ocr_entries": ocr_entries,
        "tr_entries": tr_entries,
    }


def load_transcript(path: Path | None, fallback: list[dict]) -> list[dict]:
    if path and path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return fallback


def compute_overlap_residual(ocr_entries: list[dict], transcript: list[dict], *, pad: float = 2.5) -> tuple[int, int, float]:
    """Return (overlap_count, total_ocr_entries, ratio) for OCR lines matching transcript window."""
    if not ocr_entries or not transcript:
        return 0, len(ocr_entries), 0.0
    hits = 0
    for row in ocr_entries:
        t0 = row["t0"] - pad
        t1 = row["t1"] + pad
        win = " ".join(
            s["text"]
            for s in transcript
            if float(s.get("end", s.get("start", 0.0))) >= t0 and float(s.get("start", 0.0)) <= t1
        )
        o_norm = _norm(row["text"])
        w_norm = _norm(win)
        if len(o_norm) < 4 or not w_norm:
            continue
        sm = SequenceMatcher(None, o_norm, w_norm)
        sim = sm.ratio()
        cov = sum(b.size for b in sm.get_matching_blocks()) / max(len(o_norm), 1)
        if sim >= 0.75 or (len(o_norm) >= 6 and cov >= 0.85):
            hits += 1
    return hits, len(ocr_entries), hits / max(len(ocr_entries), 1)


def extract_data_tokens(ocr_entries: list[dict]) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for row in ocr_entries:
        txt = row["text"].translate(_FULLWIDTH_TRANS)
        for m in _DATA_TOKEN_RE.finditer(txt):
            tok = re.sub(r"\s+", "", m.group(0))
            key = tok.lower()
            if key not in seen:
                seen.add(key)
                tokens.append(tok)
    return tokens


def check_retention(tokens: list[str], target_text: str) -> tuple[int, int, list[str]]:
    if not tokens:
        return 0, 0, []
    norm_target = re.sub(r"\s+", "", target_text.translate(_FULLWIDTH_TRANS)).lower()
    missed: list[str] = []
    hits = 0
    for tok in tokens:
        key = re.sub(r"\s+", "", tok.translate(_FULLWIDTH_TRANS)).lower()
        if key in norm_target:
            hits += 1
        else:
            missed.append(tok)
    return hits, len(tokens), missed


def load_must_keep(path: Path | None) -> list[str]:
    if not path or not path.is_file():
        return []
    items: list[str] = []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            items.append(s)
    return items


def _pct(part: int, total: int) -> str:
    return f"{(part * 100.0 / total):.1f}%" if total else "0.0%"


def report_single(sample_dir: Path, *, must_keep: list[str]) -> None:
    ctx_path = sample_dir / "context.md" if sample_dir.is_dir() else sample_dir
    if not ctx_path.is_file():
        raise SystemExit(f"context.md not found: {ctx_path}")
    info = parse_context(ctx_path)
    tr_path = ctx_path.parent / "transcript.json"
    tr = load_transcript(tr_path, info["tr_entries"])
    ov_hits, ov_total, ov_ratio = compute_overlap_residual(info["ocr_entries"], tr)

    print(f"=== Context Diagnosis: {ctx_path} ===")
    print(f"Total size   : {info['bytes']} B / {info['lines']} lines")
    for sec in ("速览", "术语对照", "口播全文", "画面文字", "弹幕", "帧索引"):
        cnt = info["sec_counts"].get(sec, 0)
        if cnt:
            print(f"  {sec:<6} : {cnt:4d} lines ({_pct(cnt, info['lines'])})")
    print(f"OCR entries  : {len(info['ocr_entries'])}")
    print(f"OCR/TR dup   : {ov_hits}/{ov_total} ({ov_ratio * 100:.1f}%)")
    if must_keep:
        hits, total, missed = check_retention(must_keep, info["ocr_section_text"])
        print(f"Must-keep    : {hits}/{total} ({_pct(hits, total)}) [in 画面文字]")
        if missed:
            print(f"  Missed     : {', '.join(missed)}")


def report_compare(
    before_path: Path,
    after_path: Path,
    *,
    ocr_raw_path: Path | None,
    transcript_path: Path | None,
    must_keep: list[str],
) -> None:
    b = parse_context(before_path)
    a = parse_context(after_path)
    tr = load_transcript(transcript_path or (after_path.parent / "transcript.json"), a["tr_entries"])

    b_ov_hits, b_ov_tot, b_ov_rat = compute_overlap_residual(b["ocr_entries"], tr)
    a_ov_hits, a_ov_tot, a_ov_rat = compute_overlap_residual(a["ocr_entries"], tr)

    b_ocr_sec = b["sec_counts"].get("画面文字", 0)
    a_ocr_sec = a["sec_counts"].get("画面文字", 0)
    sec_comp = ((b_ocr_sec - a_ocr_sec) * 100.0 / b_ocr_sec) if b_ocr_sec else 0.0

    b_ocr_n = len(b["ocr_entries"])
    a_ocr_n = len(a["ocr_entries"])
    entry_comp = ((b_ocr_n - a_ocr_n) * 100.0 / b_ocr_n) if b_ocr_n else 0.0

    auto_tokens = extract_data_tokens(b["ocr_entries"])
    auto_hits, auto_tot, auto_missed = check_retention(auto_tokens, a["ocr_section_text"])

    raw_blocks = None
    if ocr_raw_path and ocr_raw_path.is_file():
        try:
            raw_blocks = len(json.loads(ocr_raw_path.read_text(encoding="utf-8")).get("rows") or [])
        except Exception:
            raw_blocks = None

    print(f"=== Context Comparison ===")
    print(f"Before : {before_path}")
    print(f"After  : {after_path}")
    if raw_blocks is not None:
        print(f"Raw OCR: {raw_blocks} blocks ({ocr_raw_path})")
    print()
    print("| Metric | Before (v3) | After (v4) | Delta |")
    print("| --- | ---: | ---: | ---: |")
    print(f"| Total bytes | {b['bytes']} | {a['bytes']} | {((a['bytes'] - b['bytes']) * 100.0 / max(b['bytes'], 1)):+.1f}% |")
    print(f"| Total lines | {b['lines']} | {a['lines']} | {((a['lines'] - b['lines']) * 100.0 / max(b['lines'], 1)):+.1f}% |")
    print(f"| 画面文字 section lines | {b_ocr_sec} ({_pct(b_ocr_sec, b['lines'])}) | {a_ocr_sec} ({_pct(a_ocr_sec, a['lines'])}) | -{sec_comp:.1f}% |")
    print(f"| 画面文字 bullet entries | {b_ocr_n} | {a_ocr_n} | -{entry_comp:.1f}% |")
    print(f"| OCR/TR overlap residual | {b_ov_hits}/{b_ov_tot} ({b_ov_rat * 100:.1f}%) | {a_ov_hits}/{a_ov_tot} ({a_ov_rat * 100:.1f}%) | {(a_ov_rat - b_ov_rat) * 100:+.1f} pp |")
    if auto_tot:
        print(f"| Auto numeric/metric retention | {auto_tot}/{auto_tot} | {auto_hits}/{auto_tot} ({_pct(auto_hits, auto_tot)}) | - |")
    if must_keep:
        mk_hits, mk_tot, mk_missed = check_retention(must_keep, a["ocr_section_text"])
        print(f"| Must-keep retention (画面文字) | {mk_tot}/{mk_tot} | {mk_hits}/{mk_tot} ({_pct(mk_hits, mk_tot)}) | - |")
        if mk_missed:
            print(f"\nMissed must-keep items: {', '.join(mk_missed)}")
    if auto_missed:
        print(f"\nMissed auto numeric tokens ({len(auto_missed)}): {', '.join(auto_missed[:20])}")


def report_batch(root_dir: Path, *, baseline_dir: Path | None) -> None:
    rows: list[str] = []
    rows.append("| Sample | Bytes | Lines | 口播 | 画面文字 | 画面文字占比 | OCR条目 | OCR/口播重合 | 基线压缩率 |")
    rows.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    dirs = sorted(
        (d for d in root_dir.iterdir() if d.is_dir() and (d / "context.md").is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for d in dirs:
        info = parse_context(d / "context.md")
        tr = load_transcript(d / "transcript.json", info["tr_entries"])
        ov_hits, ov_tot, ov_rat = compute_overlap_residual(info["ocr_entries"], tr)
        tr_cnt = info["sec_counts"].get("口播全文", 0)
        ocr_cnt = info["sec_counts"].get("画面文字", 0)
        comp_str = "-"
        if baseline_dir and baseline_dir.is_dir():
            bv_match = re.search(r"(BV[0-9A-Za-z]{10,12})", d.name)
            cand_names = [f"{d.name}_context.md"]
            if bv_match:
                cand_names.insert(0, f"{bv_match.group(1)}_context.md")
            for cname in cand_names:
                bp = baseline_dir / cname
                if bp.is_file():
                    b_info = parse_context(bp)
                    b_ocr = b_info["sec_counts"].get("画面文字", 0)
                    if b_ocr:
                        comp_str = f"-{((b_ocr - ocr_cnt) * 100.0 / b_ocr):.1f}%"
                    break
        rows.append(
            f"| {d.name} | {info['bytes']} | {info['lines']} | {tr_cnt} | {ocr_cnt} | "
            f"{_pct(ocr_cnt, info['lines'])} | {len(info['ocr_entries'])} | "
            f"{ov_hits}/{ov_tot} ({ov_rat * 100:.1f}%) | {comp_str} |"
        )
    print("\n".join(rows))


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Evaluate dsh-videolens context.md quality and compression.")
    ap.add_argument("target", nargs="?", type=Path, help="sample dir (out/<id>), context.md path, or batch root (out/)")
    ap.add_argument("--before", type=Path, default=None, help="v3 baseline context.md path")
    ap.add_argument("--after", type=Path, default=None, help="v4 context.md path")
    ap.add_argument("--ocr-raw", type=Path, default=None, help="optional ocr_raw.json path")
    ap.add_argument("--transcript", type=Path, default=None, help="optional transcript.json path")
    ap.add_argument("--must-keep", type=Path, default=None, help="optional file with one required keyword/metric per line")
    ap.add_argument("--baseline-dir", type=Path, default=None, help="optional dir of <id>_context.md baselines for batch mode")
    args = ap.parse_args(argv)

    must_keep = load_must_keep(args.must_keep)

    if args.before and args.after:
        report_compare(
            args.before,
            args.after,
            ocr_raw_path=args.ocr_raw,
            transcript_path=args.transcript,
            must_keep=must_keep,
        )
        return 0

    if not args.target:
        ap.error("provide either a target path or --before and --after")

    if args.target.is_dir() and not (args.target / "context.md").is_file():
        bdir = args.baseline_dir or (args.target / "_v3_baseline")
        report_batch(args.target, baseline_dir=bdir if bdir.is_dir() else None)
    else:
        report_single(args.target, must_keep=must_keep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
