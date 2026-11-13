#!/usr/bin/env python3
"""Portable SVG font and glyph sanitization helper for vector figure exports."""
from __future__ import annotations

from pathlib import Path


def sanitize_svg_file(svg_path: str | Path) -> None:
    """Replace STIX Private Use Area (PUA) glyphs and normalize font names in SVG."""
    path = Path(svg_path)
    if not path.exists():
        return
    txt = path.read_text(encoding="utf-8")
    pua_map = {chr(0xE22D + i): chr(ord("A") + i) for i in range(26)}
    pua_map["\xa0"] = " "
    for k, v in pua_map.items():
        txt = txt.replace(k, v)
    txt = txt.replace("'STIXNonUnicode'", "'Arial', 'Helvetica', sans-serif")
    txt = txt.replace("'DejaVu Sans'", "'Arial', 'Helvetica', sans-serif")
    path.write_text(txt, encoding="utf-8")
