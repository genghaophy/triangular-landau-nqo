#!/usr/bin/env python3
"""
Export all manuscript figures into a dual-mode editable PowerPoint presentation:
  figures/editable_figures_manuscript_nqo.pptx

Contents of the generated .pptx:
  - Slide 1: Figure 1 (4-column Flagship Mechanism, Option C + strict color discipline)
             built as 100% NATIVE, PRE-UNGROUPED PowerPoint DrawingML Vector Shapes
             & Native Editable Rich TextBoxes directly from `plot_fig1_landau_mechanism.py`.
  - Slides 2-4: All 3 main manuscript SVG figures (Fig. 1, Fig. 2, Fig. 3) embedded
             via the official Office Open XML <asvg:svgBlip> vector SVG extension, so
             right-clicking -> "Convert to Shape (转换为形状 / 取消组合)" in PowerPoint
             converts any figure into native shapes.
"""
from __future__ import annotations

from copy import copy
import io
from pathlib import Path
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Circle as MplCircle, FancyArrowPatch
from matplotlib.collections import LineCollection
from matplotlib.text import Text as MplText

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
import plot_fig1_landau_mechanism as fig1_mod

ROOT = SRC_DIR.parent
CACHE = ROOT / "src-code" / "data" / "fig1_landau_orbit_cache.npz"
FIG_DIR = ROOT / "figures"
OUT_PPTX = FIG_DIR / "editable_figures_manuscript_nqo.pptx"

LATEX_SYMBOL_MAP = {
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\Delta": "Δ",
    r"\Gamma": "Γ",
    r"\theta": "θ",
    r"\phi": "ϕ",
    r"\varphi": "φ",
    r"\chi": "χ",
    r"\eta": "η",
    r"\Psi": "Ψ",
    r"\psi": "ψ",
    r"\sigma": "σ",
    r"\rho": "ρ",
    r"\omega": "ω",
    r"\pm": "±",
    r"\mp": "∓",
    r"\perp": "⊥",
    r"\parallel": "∥",
    r"\propto": "∝",
    r"\times": "×",
    r"\cdot": "·",
    r"\langle": "⟨",
    r"\rangle": "⟩",
    r"\ell": "ℓ",
    r"\sin": "sin",
    r"\cos": "cos",
}


def mm(val: float) -> int:
    """Convert millimeters to EMU."""
    return int(round(val * 36000))


def _rgba_to_rgb_alpha(rgba) -> tuple[RGBColor, float]:
    r, g, b, a = matplotlib.colors.to_rgba(rgba)
    return RGBColor(int(round(r * 255)), int(round(g * 255)), int(round(b * 255))), float(a)


def _set_fill_alpha(shape, alpha: float) -> None:
    if alpha >= 0.995:
        return
    val = int(round(max(0.0, min(1.0, alpha)) * 100000))
    spPr = shape._element.spPr
    solidFill = spPr.find(qn("a:solidFill"))
    if solidFill is not None and len(solidFill) > 0:
        color_el = solidFill[0]
        for old in color_el.findall(qn("a:alpha")):
            color_el.remove(old)
        color_el.append(parse_xml(f'<a:alpha {nsdecls("a")} val="{val}"/>'))


def _set_line_alpha(shape, alpha: float) -> None:
    if alpha >= 0.995:
        return
    val = int(round(max(0.0, min(1.0, alpha)) * 100000))
    spPr = shape._element.spPr
    ln = spPr.find(qn("a:ln"))
    if ln is not None:
        solidFill = ln.find(qn("a:solidFill"))
        if solidFill is not None and len(solidFill) > 0:
            color_el = solidFill[0]
            for old in color_el.findall(qn("a:alpha")):
                color_el.remove(old)
            color_el.append(parse_xml(f'<a:alpha {nsdecls("a")} val="{val}"/>'))


def _apply_dash(shape, ls) -> None:
    if ls is None or ls in ("-", "solid", "None", "none"):
        return
    ln = shape.line
    if isinstance(ls, tuple):
        _, on_off = ls
        if on_off and len(on_off) >= 2 and on_off[0] <= 2.05 and on_off[1] >= 1.9:
            ln.dash_style = MSO_LINE_DASH_STYLE.ROUND_DOT
        else:
            ln.dash_style = MSO_LINE_DASH_STYLE.DASH
    elif ls in ("--", "dashed"):
        ln.dash_style = MSO_LINE_DASH_STYLE.DASH
    elif ls in (":", "dotted"):
        ln.dash_style = MSO_LINE_DASH_STYLE.ROUND_DOT
    elif ls in ("-.", "dashdot"):
        ln.dash_style = MSO_LINE_DASH_STYLE.DASH_DOT


def _set_arrowheads(shape, head: bool = False, tail: bool = True, size: str = "med") -> None:
    ln_el = shape.line._get_or_add_ln()
    for tag in ("a:headEnd", "a:tailEnd"):
        for old in ln_el.findall(qn(tag)):
            ln_el.remove(old)
    if head:
        ln_el.append(parse_xml(f'<a:headEnd {nsdecls("a")} type="triangle" w="{size}" len="{size}"/>'))
    if tail:
        ln_el.append(parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="{size}" len="{size}"/>'))


def _strip_group_braces(s: str, pos: int) -> tuple[str, int]:
    if pos < len(s) and s[pos] == "{":
        depth = 1
        j = pos + 1
        while j < len(s) and depth > 0:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        return s[pos + 1 : j - 1], j
    if pos < len(s) and s[pos] == "\\":
        m = re.match(r"\\[A-Za-z]+", s[pos:])
        if m:
            tok = m.group(0)
            return LATEX_SYMBOL_MAP.get(tok, tok[1:]), pos + len(tok)
    if pos < len(s):
        return s[pos], pos + 1
    return "", pos


def _clean_latex_fragment(frag: str) -> str:
    t = frag.replace(r"\,", " ").replace(r"\!", "").replace(r"\;", " ")
    for cmd in (r"\mathrm", r"\text", r"\operatorname"):
        t = re.sub(re.escape(cmd) + r"\{([^{}]*)\}", r"\1", t)
    for k, v in sorted(LATEX_SYMBOL_MAP.items(), key=lambda kv: -len(kv[0])):
        t = t.replace(k, v)
    t = t.replace("{", "").replace("}", "")
    return t


def _parse_latex_runs(raw: str, default_bold: bool = False) -> list[tuple[str, bool, bool, bool, bool]]:
    """Return list of (text, bold, italic, is_sub, is_sup) runs from Matplotlib string."""
    if "$" not in raw:
        return [(raw, default_bold, False, False, False)]

    runs: list[tuple[str, bool, bool, bool, bool]] = []
    parts = re.split(r"(\$[^$]+\$)", raw)
    roman_words = {"sin", "cos", "Re", "Im", "net", "side", "loss", "Short", "Long", "damped", "low"}

    for part in parts:
        if not part:
            continue
        if not (part.startswith("$") and part.endswith("$")):
            runs.append((part, default_bold, False, False, False))
            continue

        mstr = part[1:-1]
        mstr = mstr.replace(r"\,", " ").replace(r"\!", "")
        i = 0
        while i < len(mstr):
            if mstr.startswith(r"\mathbf", i) or mstr.startswith(r"\bm", i):
                cmd_len = 7 if mstr.startswith(r"\mathbf", i) else 3
                inner, i = _strip_group_braces(mstr, i + cmd_len)
                runs.append((_clean_latex_fragment(inner), True, False, False, False))
            elif mstr.startswith(r"\mathrm", i) or mstr.startswith(r"\text", i):
                cmd_len = 7 if mstr.startswith(r"\mathrm", i) else 5
                inner, i = _strip_group_braces(mstr, i + cmd_len)
                runs.append((_clean_latex_fragment(inner), default_bold, False, False, False))
            elif mstr[i] in ("_", "^"):
                is_sub = mstr[i] == "_"
                inner, i = _strip_group_braces(mstr, i + 1)
                txt_clean = _clean_latex_fragment(inner)
                is_it = bool(re.fullmatch(r"[A-Za-z]+", txt_clean)) and txt_clean not in roman_words and len(txt_clean) <= 2
                runs.append((txt_clean, default_bold, is_it, is_sub, not is_sub))
            elif mstr[i] == "\\":
                m = re.match(r"\\[A-Za-z]+", mstr[i:])
                if m:
                    tok = m.group(0)
                    mapped = LATEX_SYMBOL_MAP.get(tok, tok[1:])
                    is_it = mapped in ("α", "β", "γ", "δ", "θ", "ϕ", "φ", "χ", "η", "σ", "ρ", "ω", "ℓ")
                    runs.append((mapped, default_bold, is_it, False, False))
                    i += len(tok)
                else:
                    runs.append((mstr[i], default_bold, False, False, False))
                    i += 1
            elif mstr[i].isalpha():
                m = re.match(r"[A-Za-z]+", mstr[i:])
                word = m.group(0)
                is_it = word not in roman_words
                runs.append((word, default_bold, is_it, False, False))
                i += len(word)
            else:
                ch = "−" if mstr[i] == "-" else mstr[i]
                runs.append((ch, default_bold, False, False, False))
                i += 1
    return [r for r in runs if r[0]]


def build_slide1_native_fig1(prs: Presentation, d: dict) -> None:
    """Convert the live 4-column Option-C Figure 1 into 100% native PowerPoint shapes & text."""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)

    # Banner header
    tb_hdr = slide.shapes.add_textbox(mm(10.0), mm(3.0), mm(234.0), mm(7.5))
    tf_hdr = tb_hdr.text_frame
    tf_hdr.word_wrap = False
    p_hdr = tf_hdr.paragraphs[0]
    p_hdr.alignment = PP_ALIGN.CENTER
    r_hdr = p_hdr.add_run()
    r_hdr.text = "Fig. 1 (Native Pre-Ungrouped PowerPoint Vector Shapes & Rich TextBoxes — Click Any Element to Edit Directly)"
    r_hdr.font.name = "Arial"
    r_hdr.font.size = Pt(10.5)
    r_hdr.font.bold = True
    r_hdr.font.color.rgb = RGBColor(0x52, 0x60, 0x71)

    import inspect
    sig = inspect.signature(fig1_mod.build_figure)
    fig = fig1_mod.build_figure(d) if len(sig.parameters) > 0 else fig1_mod.build_figure()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    fig_w_in, fig_h_in = fig.get_size_inches()

    slide_w_in = prs.slide_width.inches
    slide_h_in = prs.slide_height.inches
    scale = min((slide_w_in - 0.55) / fig_w_in, (slide_h_in - 0.85) / fig_h_in)
    x0_in = 0.5 * (slide_w_in - fig_w_in * scale)
    y0_in = 0.48 + 0.5 * ((slide_h_in - 0.55) - fig_h_in * scale)

    def disp_to_ppt(xy_disp: np.ndarray) -> np.ndarray:
        pts = np.asarray(xy_disp, dtype=float)
        single = pts.ndim == 1
        if single:
            pts = pts.reshape(1, 2)
        x_ppt = x0_in + (pts[:, 0] / dpi) * scale
        y_ppt = y0_in + (fig_h_in - (pts[:, 1] / dpi)) * scale
        out = np.column_stack([x_ppt, y_ppt])
        return out[0] if single else out

    def add_poly(pts_ppt: np.ndarray, closed: bool, fc_rgba, ec_rgba, lw_pt: float, ls):
        if len(pts_ppt) < 2:
            return None
        diffs = np.linalg.norm(np.diff(pts_ppt, axis=0), axis=1)
        pts_ppt = pts_ppt[np.concatenate([[True], diffs > 1e-4])]
        if len(pts_ppt) < 2:
            return None

        if not closed and len(pts_ppt) == 2:
            conn = slide.shapes.add_connector(
                MSO_CONNECTOR.STRAIGHT,
                Inches(pts_ppt[0, 0]), Inches(pts_ppt[0, 1]),
                Inches(pts_ppt[1, 0]), Inches(pts_ppt[1, 1]),
            )
            if ec_rgba is not None and ec_rgba[3] > 0.01 and lw_pt > 0:
                rgb_e, a_e = _rgba_to_rgb_alpha(ec_rgba)
                conn.line.color.rgb = rgb_e
                conn.line.width = Pt(lw_pt * scale)
                _apply_dash(conn, ls)
                _set_line_alpha(conn, a_e)
            else:
                conn.line.fill.background()
            return conn

        fb = slide.shapes.build_freeform(Inches(pts_ppt[0, 0]), Inches(pts_ppt[0, 1]))
        fb.add_line_segments([(Inches(p[0]), Inches(p[1])) for p in pts_ppt[1:]], close=closed)
        shp = fb.convert_to_shape()

        if closed and fc_rgba is not None and fc_rgba[3] > 0.01:
            rgb_f, a_f = _rgba_to_rgb_alpha(fc_rgba)
            shp.fill.solid()
            shp.fill.fore_color.rgb = rgb_f
            _set_fill_alpha(shp, a_f)
        else:
            shp.fill.background()

        if ec_rgba is not None and ec_rgba[3] > 0.01 and lw_pt > 0:
            rgb_e, a_e = _rgba_to_rgb_alpha(ec_rgba)
            shp.line.color.rgb = rgb_e
            shp.line.width = Pt(lw_pt * scale)
            _apply_dash(shp, ls)
            _set_line_alpha(shp, a_e)
        else:
            shp.line.fill.background()
        return shp

    def add_text_artist(text_obj: MplText) -> None:
        raw = text_obj.get_text()
        if not text_obj.get_visible() or not raw or not raw.strip():
            return
        rb = MplText.get_window_extent(text_obj, renderer)
        unrot = copy(text_obj)
        unrot.set_rotation(0)
        pb = MplText.get_window_extent(unrot, renderer)
        if not np.isfinite([*rb.extents, *pb.extents]).all():
            return
        centre = disp_to_ppt(rb.get_points().mean(axis=0))
        w_in = max(pb.width / dpi * scale * 1.12, 0.18)
        h_in = max(pb.height / dpi * scale * 1.16, 0.14)
        ha = text_obj.get_ha()
        if ha == "left":
            left_in = disp_to_ppt([rb.x0, rb.y0])[0]
        elif ha == "right":
            left_in = disp_to_ppt([rb.x1, rb.y0])[0] - w_in
        else:
            left_in = centre[0] - 0.5 * w_in
        top_in = centre[1] - 0.5 * h_in

        tb = slide.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in))
        tf = tb.text_frame
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.word_wrap = False
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE

        props = text_obj.get_fontproperties()
        wt = props.get_weight()
        if isinstance(wt, str):
            wt = matplotlib.font_manager.weight_dict.get(wt.lower(), 400)
        is_bold = float(wt) >= 600
        rgb_t, a_t = _rgba_to_rgb_alpha(matplotlib.colors.to_rgba(text_obj.get_color(), alpha=text_obj.get_alpha()))
        fsize_pt = float(text_obj.get_fontsize()) * scale

        p = tf.paragraphs[0]
        p.alignment = {"left": PP_ALIGN.LEFT, "right": PP_ALIGN.RIGHT}.get(ha, PP_ALIGN.CENTER)
        p.space_before = p.space_after = Pt(0)
        for txt, b_flag, i_flag, sub_flag, sup_flag in _parse_latex_runs(raw, default_bold=is_bold):
            run = p.add_run()
            run.text = txt
            run.font.name = "Times New Roman"
            run.font.size = Pt(fsize_pt)
            run.font.bold = bool(b_flag)
            run.font.italic = bool(i_flag)
            run.font.color.rgb = rgb_t
            rPr = run._r.get_or_add_rPr()
            if sub_flag or sup_flag:
                rPr.set("baseline", "-26000" if sub_flag else "30000")
            if a_t < 0.995:
                sfill = rPr.find(qn("a:solidFill"))
                if sfill is not None and len(sfill) > 0:
                    sfill[0].append(parse_xml(f'<a:alpha {nsdecls("a")} val="{int(round(a_t * 100000))}"/>'))

    # Figure-level divider & swatch lines
    for fline in fig.lines:
        if not fline.get_visible():
            continue
        xy = np.column_stack([fline.get_xdata(), fline.get_ydata()]).astype(float)
        pts_ppt = disp_to_ppt(fline.get_transform().transform(xy))
        rgba = matplotlib.colors.to_rgba(fline.get_color(), alpha=fline.get_alpha())
        add_poly(pts_ppt, False, None, rgba, float(fline.get_linewidth()), fline.get_linestyle())

    # Traverse each Axes in figure order
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        bbox = ax.bbox

        # 1. Raster density images (ax.images in Panel (a))
        for im in ax.images:
            ext = im.get_extent()  # [x0, x1, y0, y1]
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            fig_tmp = plt.figure(figsize=(2.2, 2.2), dpi=300)
            ax_tmp = fig_tmp.add_axes([0, 0, 1, 1])
            ax_tmp.axis("off")
            ax_tmp.imshow(im.get_array(), extent=ext, origin=im.origin,
                          cmap=im.get_cmap(), norm=im.norm, interpolation="bilinear")
            ax_tmp.set_xlim(xlim)
            ax_tmp.set_ylim(ylim)
            buf = io.BytesIO()
            fig_tmp.savefig(buf, format="png", dpi=300, facecolor="white")
            plt.close(fig_tmp)
            buf.seek(0)
            p_tl = disp_to_ppt([bbox.x0, bbox.y1])
            p_br = disp_to_ppt([bbox.x1, bbox.y0])
            slide.shapes.add_picture(
                buf, Inches(p_tl[0]), Inches(p_tl[1]),
                Inches(p_br[0] - p_tl[0]), Inches(p_br[1] - p_tl[1]),
            )

        # 2. Spines (when ax.axison is True)
        if ax.axison and ax.get_frame_on():
            p_tl = disp_to_ppt([bbox.x0, bbox.y1])
            p_br = disp_to_ppt([bbox.x1, bbox.y0])
            sp0 = next(iter(ax.spines.values()))
            rect = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE,
                Inches(p_tl[0]), Inches(p_tl[1]),
                Inches(p_br[0] - p_tl[0]), Inches(p_br[1] - p_tl[1]),
            )
            rect.fill.background()
            rgb_s, a_s = _rgba_to_rgb_alpha(sp0.get_edgecolor())
            rect.line.color.rgb = rgb_s
            rect.line.width = Pt(float(sp0.get_linewidth()) * scale)
            _set_line_alpha(rect, a_s)

        # 3. Filled polygons & Circle nodes (before lines/arrows)
        for patch in ax.patches:
            if isinstance(patch, MplPolygon):
                pts_ppt = disp_to_ppt(patch.get_transform().transform(patch.get_xy()))
                add_poly(
                    pts_ppt, True,
                    patch.get_facecolor(), patch.get_edgecolor(),
                    float(patch.get_linewidth()), patch.get_linestyle(),
                )
            elif isinstance(patch, MplCircle):
                c_xy = patch.center
                r_val = patch.radius
                p_c = disp_to_ppt(patch.get_transform().transform(c_xy))
                p_rx = disp_to_ppt(patch.get_transform().transform([c_xy[0] + r_val, c_xy[1]]))
                r_in = abs(p_rx[0] - p_c[0])
                oval = slide.shapes.add_shape(
                    MSO_SHAPE.OVAL,
                    Inches(p_c[0] - r_in), Inches(p_c[1] - r_in),
                    Inches(2 * r_in), Inches(2 * r_in),
                )
                fc = patch.get_facecolor()
                ec = patch.get_edgecolor()
                lw = float(patch.get_linewidth())
                if fc[3] > 0.01:
                    rgb_f, a_f = _rgba_to_rgb_alpha(fc)
                    oval.fill.solid()
                    oval.fill.fore_color.rgb = rgb_f
                    _set_fill_alpha(oval, a_f)
                else:
                    oval.fill.background()
                if ec[3] > 0.01 and lw > 0:
                    rgb_e, a_e = _rgba_to_rgb_alpha(ec)
                    oval.line.color.rgb = rgb_e
                    oval.line.width = Pt(lw * scale)
                    _set_line_alpha(oval, a_e)
                else:
                    oval.line.fill.background()

        # 4. LineCollections (e.g. Option C tapering & fading dissipative return path!)
        for coll in ax.collections:
            if isinstance(coll, LineCollection):
                segs = coll.get_segments()
                cols = coll.get_colors()
                lws = coll.get_linewidths()
                trans = coll.get_transform()
                for idx_s, seg in enumerate(segs):
                    pts_ppt = disp_to_ppt(trans.transform(seg))
                    c_i = cols[idx_s % len(cols)] if len(cols) > 0 else (0, 0, 0, 1)
                    lw_i = float(lws[idx_s % len(lws)]) if len(lws) > 0 else 1.0
                    add_poly(pts_ppt, False, None, c_i, lw_i, "-")

        # 5. Lines & point markers (ax.lines)
        for line in ax.lines:
            if not line.get_visible():
                continue
            xy = np.column_stack([line.get_xdata(), line.get_ydata()]).astype(float)
            valid = np.isfinite(xy).all(axis=1)
            ls = line.get_linestyle()
            mk = line.get_marker()

            # Point markers (e.g., vertex & origin dots)
            if mk in ("o", ".") and ls in ("None", "none", "", " "):
                ms_pt = float(line.get_markersize())
                r_in = 0.5 * (ms_pt / 72.0) * scale
                rgba_m = matplotlib.colors.to_rgba(line.get_markerfacecolor(), alpha=line.get_alpha())
                rgb_m, a_m = _rgba_to_rgb_alpha(rgba_m)
                for pt in xy[valid]:
                    p_c = disp_to_ppt(line.get_transform().transform(pt))
                    dot = slide.shapes.add_shape(
                        MSO_SHAPE.OVAL,
                        Inches(p_c[0] - r_in), Inches(p_c[1] - r_in),
                        Inches(2 * r_in), Inches(2 * r_in),
                    )
                    dot.fill.solid()
                    dot.fill.fore_color.rgb = rgb_m
                    _set_fill_alpha(dot, a_m)
                    dot.line.fill.background()
                continue

            # Split across NaNs (e.g., polar rose lobes)
            nan_breaks = np.where(~valid)[0]
            chunks = np.split(xy, nan_breaks)
            rgba_l = matplotlib.colors.to_rgba(line.get_color(), alpha=line.get_alpha())
            lw_l = float(line.get_linewidth())
            for chunk in chunks:
                c_valid = chunk[np.isfinite(chunk).all(axis=1)]
                if len(c_valid) < 2:
                    continue
                pts_ppt = disp_to_ppt(line.get_transform().transform(c_valid))
                add_poly(pts_ppt, False, None, rgba_l, lw_l, ls)

        # 6. FancyArrowPatch arrows (straight, double-headed, and curved H_w arch)
        for patch in ax.patches:
            if isinstance(patch, FancyArrowPatch):
                pos_ab = getattr(patch, "_posA_posB", None)
                if pos_ab is None:
                    continue
                pA_disp = patch.get_transform().transform(pos_ab[0])
                pB_disp = patch.get_transform().transform(pos_ab[1])
                conn_style = patch.get_connectionstyle()
                rad = getattr(conn_style, "rad", 0.0) if conn_style is not None else 0.0
                if abs(rad) > 1e-4 and conn_style is not None:
                    cpath = conn_style(pA_disp, pB_disp)
                    verts_disp = cpath.interpolated(28).vertices
                    pts_ppt = disp_to_ppt(verts_disp)
                else:
                    pts_ppt = disp_to_ppt(np.vstack([pA_disp, pB_disp]))

                ec = patch.get_edgecolor()
                if ec[3] < 0.01:
                    ec = patch.get_facecolor()
                lw_a = float(patch.get_linewidth()) or 1.0
                shp_a = add_poly(pts_ppt, False, None, ec, lw_a, patch.get_linestyle())
                if shp_a is not None:
                    astyle = patch.get_arrowstyle()
                    has_head = bool(getattr(astyle, "beginarrow", False) or getattr(astyle, "_beginarrow_head", False))
                    has_tail = bool(getattr(astyle, "endarrow", True) or getattr(astyle, "_endarrow_head", True))
                    sz = "med" if lw_a >= 1.15 else "sm"
                    _set_arrowheads(shp_a, head=has_head, tail=has_tail, size=sz)

        # 7. Axes texts
        for txt in ax.texts:
            add_text_artist(txt)

    # Figure-level texts (headers, rose headers, swatch labels)
    for ftxt in fig.texts:
        add_text_artist(ftxt)

    # Strip default Office drop shadows from all shapes
    for shape in slide.shapes:
        spPr = shape._element.find(qn("p:spPr"))
        if spPr is not None:
            for tag in ("a:effectLst", "a:effectDag"):
                for old in spPr.findall(qn(tag)):
                    spPr.remove(old)
            spPr.append(parse_xml(f'<a:effectLst {nsdecls("a")}/>'))
        style_el = shape._element.find(qn("p:style"))
        if style_el is not None:
            eref = style_el.find(qn("a:effectRef"))
            if eref is not None:
                eref.set("idx", "0")

    plt.close(fig)


def add_svg_slide(prs: Presentation, svg_path: Path, pdf_path: Path, png_fallback_path: Path, title_str: str) -> None:
    """Embed a sanitized vector .svg via Office Open XML <asvg:svgBlip>."""
    import pymupdf

    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)

    tb = slide.shapes.add_textbox(mm(10.0), mm(3.0), mm(234.0), mm(7.5))
    tf = tb.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = f'{title_str} — Right-Click Image in PowerPoint → "Convert to Shape (转换为形状 / 取消组合)" to Unpack SVG'
    r.font.name = "Arial"
    r.font.size = Pt(10.0)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x52, 0x60, 0x71)

    doc = pymupdf.open(str(pdf_path))
    rect = doc[0].rect
    aspect = rect.width / rect.height

    max_w_mm, max_h_mm = 236.0, 145.0
    if max_w_mm / aspect <= max_h_mm:
        w_mm = max_w_mm
        h_mm = w_mm / aspect
    else:
        h_mm = max_h_mm
        w_mm = h_mm * aspect

    x_mm = 0.5 * (254.0 - w_mm)
    y_mm = 13.0 + 0.5 * (max_h_mm - h_mm)

    pic = slide.shapes.add_picture(str(png_fallback_path), mm(x_mm), mm(y_mm), mm(w_mm), mm(h_mm))

    svg_bytes = svg_path.read_bytes()
    package = slide.part.package
    svg_partname = PackURI(f"/ppt/media/{svg_path.name}")
    svg_part = Part(svg_partname, "image/svg+xml", package, svg_bytes)
    rId_svg = slide.part.relate_to(
        svg_part, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
    )

    blip = pic._element.find(".//" + qn("a:blip"))
    if blip is not None:
        ext_lst = blip.find(qn("a:extLst"))
        if ext_lst is None:
            ext_lst = parse_xml(f'<a:extLst {nsdecls("a")}/>')
            blip.append(ext_lst)
        svg_ext = parse_xml(
            f'<a:ext {nsdecls("a")} uri="{{96DAC541-7B7A-43D3-8B79-37D633B846F1}}">'
            f'<asvg:svgBlip xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main" '
            f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            f'r:embed="{rId_svg}"/>'
            f"</a:ext>"
        )
        ext_lst.append(svg_ext)


def main() -> None:
    import pymupdf

    with np.load(CACHE, allow_pickle=False) as archive:
        d = dict(archive)

    prs = Presentation()
    prs.slide_width = mm(254.0)
    prs.slide_height = mm(165.0)

    # 1. Slide 1: 100% Native Un-grouped PowerPoint Shapes & Editable Rich TextBoxes for Figure 1
    build_slide1_native_fig1(prs, d)

    # 2. Slides 2-5: Embed vector SVGs for all 4 main-text / End Matter figures
    import tempfile
    figs_info = [
        (FIG_DIR / "fig1_landau_mechanism.svg", FIG_DIR / "fig1_landau_mechanism.pdf", "Fig. 1 (Vector SVG)"),
        (FIG_DIR / "fig2_dirac_exp.svg", FIG_DIR / "fig2_dirac_exp.pdf", "Fig. 2 (Vector SVG)"),
        (FIG_DIR / "fig3_bilayer_graphene.svg", FIG_DIR / "fig3_bilayer_graphene.pdf", "Fig. 3 (Vector SVG)"),
        (FIG_DIR / "fig4_quantum_rho_evolution.svg", FIG_DIR / "fig4_quantum_rho_evolution.pdf", "Fig. 4 (End Matter, Vector SVG)"),
    ]
    tmp_dir = Path(tempfile.gettempdir()) / "pptx_svg_previews"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for svg_p, pdf_p, title in figs_info:
        if svg_p.exists() and pdf_p.exists():
            png_p = tmp_dir / f"{pdf_p.stem}.png"
            doc = pymupdf.open(str(pdf_p))
            doc[0].get_pixmap(dpi=300).save(str(png_p))
            add_svg_slide(prs, svg_p, pdf_p, png_p, title)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Successfully generated editable PowerPoint presentation: {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
