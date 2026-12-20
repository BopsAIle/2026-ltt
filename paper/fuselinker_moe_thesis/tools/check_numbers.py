#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kiem tra moi con so trong ban do an deu truy duoc ve nguon goc.

Day la "bai kiem thu" cua du an LaTeX nay. No lam ba viec:

(a) Trich moi so thap phan kieu Viet (``0{,}6009``) va moi so nguyen co dau
    phan nhom (``1\\,200``) trong cac file .tex cua ban do an.
(b) Dung tap nguon tu bai bao FL-MoE, bao cao MoE va cac file ket qua
    ``results_*.jsonl``.
(c) In ra moi so co trong do an ma khong co trong tap nguon, kem file va dong.
(d) Canh bao khi mot gia tri cua PrismLink/FL++ v2 xuat hien tren mot dong
    khong noi ve PrismLink/FL++ v2 -- tuc la bi gan nham cho FL-MoE.

Ma thoat 1 neu co bat ky muc nao o (c) hoac (d).

Dung:
    python3 tools/check_numbers.py                 # quet ca ban do an
    python3 tools/check_numbers.py chapters/01_tongquan.tex
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

THESIS = Path(__file__).resolve().parent.parent
REPO = THESIS.parent.parent

SCAN_DIRS = ("chapters", "frontmatter", "appendix", "figures", "bib")

PAPER_TEX = sorted((REPO / "paper" / "fuselinker_moe_vi" / "sections").glob("*.tex"))
PAPER_MAIN = REPO / "paper" / "fuselinker_moe_vi" / "main.tex"
REPORT_MD = REPO / "fuselinker_moe" / "BAO_CAO_FUSELINKER_MOE.md"
RESULTS = sorted((REPO / "fuselinker_moe" / "results").glob("results_*.jsonl"))
ALLOW_FILE = THESIS / "tools" / "allow_numbers.txt"
# Gia tri so trich tu ban do an PrismLink: thiet ke cho phep dung lam nguon
# cho Chuong 1-2 (kiem toan du lieu, dac ta bo chuan, co che OOF).
REF_NUMBERS = THESIS / "tools" / "sources" / "numbers_from_prismlink_thesis.txt"

# Gia tri cua PrismLink / FL++ v2 -- khong duoc gan cho FL-MoE.
PRISMLINK_VALUES = {"0.5954": "KEGG50k", "0.3529": "PrimeKG",
                    "0.1196": "Hetionet", "0.0945": "SuppKG"}
PRISMLINK_CONTEXT = ("PrismLink", "FL++", "v2", "tiền nhiệm", "tien nhiem")

# 12{,}34  hoac  1\,234{,}5  -> so thap phan kieu Viet
RE_TEX_DEC = re.compile(r"(\d{1,3}(?:\\,\d{3})+|\d+)\{,\}(\d+)")
# 84,4  -> so thap phan viet bang dau phay thuong (bai bao co dung kieu nay)
RE_TEX_DEC_BARE = re.compile(r"(?<![\d.,])(\d+),(\d{1,6})(?![\d])")
# 1\,401,1 -> so thap phan co dau phan nhom nhung dung dau phay thuong
RE_TEX_DEC_GROUPED_BARE = re.compile(r"(\d{1,3}(?:\\,\d{3})+),(\d{1,6})(?![\d])")
# 1\,200 -> so nguyen co dau phan nhom
RE_TEX_INT = re.compile(r"\d{1,3}(?:\\,\d{3})+")
# 0.6009 trong markdown / text
RE_PLAIN_DEC = re.compile(r"\d+\.\d+")
# 1,200 hoac 57,080 trong markdown
RE_PLAIN_GROUPED = re.compile(r"\d{1,3}(?:,\d{3})+")
RE_PLAIN_INT = re.compile(r"\d{3,}")


def norm(value: float | str) -> str:
    """Chuan hoa mot so ve chuoi khong co so 0 thua o duoi."""
    s = f"{float(value):.10f}".rstrip("0").rstrip(".")
    return s if s else "0"


def roundings(value: float) -> set[str]:
    """Moi cach lam tron hop ly cua mot gia tri nguon (0..6 chu so)."""
    out = {norm(value)}
    for d in range(7):
        out.add(norm(round(value, d)))
    return out


def is_negated(text: str, start: int) -> bool:
    """True neu so tai vi tri start dung ngay sau dau tru ($-$ hoac -)."""
    before = text[:start].rstrip()
    return before.endswith("$-$") or before.endswith("-") or before.endswith("\u2212")


def tex_numbers(text: str, with_pos: bool = False):
    """Sinh (chuoi_goc, gia_tri_chuan_hoa[, vi_tri]) cho moi so kieu TeX."""
    def out(m, value):
        return (m.group(0), value, m.start()) if with_pos else (m.group(0), value)

    for m in RE_TEX_DEC.finditer(text):
        whole = m.group(1).replace("\\,", "")
        yield out(m, norm(f"{whole}.{m.group(2)}"))
    for m in RE_TEX_DEC_BARE.finditer(text):
        yield out(m, norm(f"{m.group(1)}.{m.group(2)}"))
    for m in RE_TEX_DEC_GROUPED_BARE.finditer(text):
        whole = m.group(1).replace("\\,", "")
        yield out(m, norm(f"{whole}.{m.group(2)}"))
    for m in RE_TEX_INT.finditer(text):
        # bo qua phan nguyen cua mot so thap phan da bat o tren
        tail = text[m.end():m.end() + 3]
        if tail[:3] == "{,}":
            continue
        if tail[:1] == "," and tail[1:2].isdigit():
            continue
        yield out(m, norm(m.group(0).replace("\\,", "")))


def build_sources() -> set[str]:
    src: set[str] = set()

    def add(value: float) -> None:
        src.update(roundings(value))

    for path in [*PAPER_TEX, PAPER_MAIN]:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for _, value in tex_numbers(text):
            add(float(value))
        # Toa do pgfplots trong bai bao viet bang dau cham (0.4661), khong
        # phai kieu Viet 0{,}4661 -> van la so goc, phai nhan la nguon.
        for m in RE_PLAIN_DEC.finditer(text):
            add(float(m.group(0)))

    if REPORT_MD.exists():
        text = REPORT_MD.read_text(encoding="utf-8")
        for m in RE_PLAIN_DEC.finditer(text):
            add(float(m.group(0)))
        for m in RE_PLAIN_GROUPED.finditer(text):
            add(float(m.group(0).replace(",", "")))
        for m in RE_PLAIN_INT.finditer(text):
            add(float(m.group(0)))
        for _, value in tex_numbers(text):
            add(float(value))

    def walk(obj) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)
        elif isinstance(obj, bool):
            pass
        elif isinstance(obj, (int, float)):
            add(float(obj))

    if REF_NUMBERS.exists():
        for line in REF_NUMBERS.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            try:
                add(float(line))
            except ValueError:
                continue

    for path in RESULTS:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                walk(json.loads(line))
            except json.JSONDecodeError:
                continue

    return src


def load_allowed() -> set[str]:
    allowed: set[str] = set()
    if not ALLOW_FILE.exists():
        return allowed
    for line in ALLOW_FILE.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        token = line.split()[0]
        try:
            allowed.update(roundings(float(token.replace("{,}", ".").replace("\\,", ""))))
        except ValueError:
            continue
    return allowed


def targets(argv: list[str]) -> list[Path]:
    if argv:
        return [Path(a) if Path(a).is_absolute() else Path.cwd() / a for a in argv]
    found: list[Path] = []
    for d in SCAN_DIRS:
        found.extend(sorted((THESIS / d).glob("*.tex")))
    return found


def main(argv: list[str]) -> int:
    sources = build_sources()
    allowed = load_allowed()
    unsourced: list[tuple[Path, int, str]] = []
    misattributed: list[tuple[Path, int, str, str]] = []

    files = targets(argv)
    for path in files:
        if not path.exists():
            print(f"BO QUA (khong co file): {path}")
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("%"):
                continue
            has_context = any(k in line for k in PRISMLINK_CONTEXT)
            for raw, value, pos in tex_numbers(line, with_pos=True):
                if value not in sources and value not in allowed:
                    unsourced.append((path, lineno, raw))
                # Gia tri PrismLink deu duong: mot lan xuat hien mang dau tru
                # la bien duoi cua khoang tin cay, khong phai so cua PrismLink.
                if (value in PRISMLINK_VALUES and not has_context
                        and not is_negated(line, pos)):
                    misattributed.append((path, lineno, raw, PRISMLINK_VALUES[value]))

    print(f"Da quet {len(files)} file; tap nguon co {len(sources)} gia tri.")

    if unsourced:
        print(f"\n[1] {len(unsourced)} so KHONG truy duoc nguon:")
        for path, lineno, raw in unsourced:
            try:
                shown = path.relative_to(THESIS)
            except ValueError:
                shown = path
            print(f"    {shown}:{lineno}: {raw}")

    if misattributed:
        print(f"\n[2] {len(misattributed)} so cua PrismLink/FL++ v2 tren dong "
              f"khong nhac toi PrismLink/FL++ v2:")
        for path, lineno, raw, which in misattributed:
            try:
                shown = path.relative_to(THESIS)
            except ValueError:
                shown = path
            print(f"    {shown}:{lineno}: {raw} (gia tri PrismLink tren {which})")

    if unsourced or misattributed:
        return 1
    print("OK: moi con so deu truy duoc nguon.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
