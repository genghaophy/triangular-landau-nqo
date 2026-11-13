#!/usr/bin/env python3
"""
Export all manuscript figures into an editable PowerPoint presentation:
  manuscript_triangular_nqo/figures/editable_figures_manuscript_nqo.pptx

Contents of the generated .pptx:
  - Slide 1: Figure 1 built as 100% NATIVE, UNGROUPED PowerPoint DrawingML Vector Shapes
             & Native Editable TextBoxes (every curve, petal, arrow, axis, and text label
             can be clicked, dragged, recolored, or restyled directly upon opening!).
  - Slides 2-5: All 4 main manuscript SVG figures (Fig. 1, Fig. 2, Fig. 3, Fig. 4) embedded
             via the official Office Open XML <asvg:svgBlip> vector SVG extension (with
             editable <text> preserved in the embedded SVG), so right-clicking -> "Convert to Shape"
             (转换为形状 / 取消组合 Cmd+Shift+G) in PowerPoint converts any figure into native shapes.
"""
import io
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / 'src-code' / 'data' / 'fig1_landau_orbit_cache.npz'
FIG_DIR = ROOT / 'figures'
OUT_PPTX = FIG_DIR / 'editable_figures_manuscript_nqo.pptx'

# Colors matching plot_fig1_landau_mechanism.py
INK_RGB = RGBColor(0x14, 0x1A, 0x24)
MUTED_RGB = RGBColor(0x5A, 0x65, 0x75)
AXIS_RGB = RGBColor(0xB8, 0xC4, 0xD4)
BORDER_RGB = RGBColor(0xD0, 0xD7, 0xE2)
GRID_RGB = RGBColor(0xE5, 0xEB, 0xF2)
ODD_RGB = RGBColor(0xB5, 0x38, 0x1A)   # B_z-odd  (rust-crimson)
EVEN_RGB = RGBColor(0x28, 0x1E, 0x68)  # B_z-even (deep indigo)
KBASE_RGB = RGBColor(0xF8, 0xF1, 0xED)
KLOBE_RGB = RGBColor(0xF5, 0xD4, 0xC6)
WHITE_RGB = RGBColor(0xFF, 0xFF, 0xFF)

DENS_CMAP = LinearSegmentedColormap.from_list(
    'dens_indigo', ['#FFFFFF', '#F2F1FA', '#D6D3EE', '#948EC9', '#4E4498', '#281E68'])


def mm(val):
    """Convert millimeters to EMU."""
    return int(round(val * 36000))


def style_line(shape, color_rgb, width_pt=1.0, dash=None, arrow_end=False, arrow_start=False):
    """Apply stroke color, width, dash pattern, and optional native PowerPoint arrowheads."""
    shape.fill.background()
    ln = shape.line
    ln.color.rgb = color_rgb
    ln.width = Pt(width_pt)
    ln_el = ln._get_or_add_ln()
    # Remove any existing prstDash / headEnd / tailEnd
    for tag in ('a:prstDash', 'a:custDash', 'a:headEnd', 'a:tailEnd'):
        for old in ln_el.findall(qn(tag)):
            ln_el.remove(old)
    if dash:
        prst = parse_xml(f'<a:prstDash {nsdecls("a")} val="{dash}"/>')
        ln_el.append(prst)
    if arrow_start:
        he = parse_xml(f'<a:headEnd {nsdecls("a")} type="triangle" w="med" len="med"/>')
        ln_el.append(he)
    if arrow_end:
        te = parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="med" len="med"/>')
        ln_el.append(te)


def style_filled_polygon(shape, fill_rgb, line_rgb=None, width_pt=1.0, alpha=1.0, dash=None):
    """Apply solid fill (with optional transparency) and stroke to a closed freeform."""
    if fill_rgb is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_rgb
        if alpha < 1.0:
            srgb = shape._element.find('.//' + qn('a:solidFill') + '/' + qn('a:srgbClr'))
            if srgb is not None:
                alpha_val = int(round(alpha * 100000))
                srgb.append(parse_xml(f'<a:alpha {nsdecls("a")} val="{alpha_val}"/>'))
    else:
        shape.fill.background()

    if line_rgb is not None and width_pt > 0:
        shape.line.color.rgb = line_rgb
        shape.line.width = Pt(width_pt)
        if dash:
            ln_el = shape.line._get_or_add_ln()
            ln_el.append(parse_xml(f'<a:prstDash {nsdecls("a")} val="{dash}"/>'))
    else:
        shape.line.fill.background()


def add_polyline_mm(slide, pts_mm, close=False):
    """Build a native PowerPoint Freeform shape from a sequence of (x_mm, y_mm) coordinates."""
    pts_emu = [(mm(x), mm(y)) for x, y in pts_mm]
    x0, y0 = pts_emu[0]
    fb = slide.shapes.build_freeform(x0, y0)
    fb.add_line_segments(pts_emu[1:], close=close)
    return fb.convert_to_shape()


def add_circle_mm(slide, cx_mm, cy_mm, r_mm, line_rgb= None, fill_rgb=None, width_pt=0.75, dash=None):
    """Add a native PowerPoint oval/circle centered at (cx_mm, cy_mm)."""
    shp = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, mm(cx_mm - r_mm), mm(cy_mm - r_mm), mm(2*r_mm), mm(2*r_mm))
    style_filled_polygon(shp, fill_rgb=fill_rgb, line_rgb=line_rgb, width_pt=width_pt, dash=dash)
    return shp


def add_rich_textbox(slide, x_mm, y_mm, w_mm, h_mm, runs_spec, align=PP_ALIGN.CENTER):
    """
    Add a zero-margin native PowerPoint TextBox with rich runs.
    Each item in runs_spec is a dict:
      {'text': str, 'size': float, 'color': RGBColor, 'bold': bool, 'italic': bool, 'sub': bool, 'sup': bool}
    """
    tb = slide.shapes.add_textbox(mm(x_mm), mm(y_mm), mm(w_mm), mm(h_mm))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    for spec in runs_spec:
        r = p.add_run()
        r.text = spec['text']
        r.font.name = spec.get('font', 'Times New Roman')
        r.font.size = Pt(spec.get('size', 11.0))
        r.font.color.rgb = spec.get('color', INK_RGB)
        r.font.bold = spec.get('bold', False)
        r.font.italic = spec.get('italic', False)
        rPr = r._r.get_or_add_rPr()
        if spec.get('sub'):
            rPr.set('baseline', '-25000')
        elif spec.get('sup'):
            rPr.set('baseline', '30000')
    return tb


def render_density_png_bytes(xy, rho, density_norm):
    """Render the smooth r-space density heatmap to a high-DPI PNG byte stream."""
    fig = plt.figure(figsize=(2.2, 2.2), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')
    lim = 4.82
    half_px = 0.5 * (xy[1] - xy[0])
    extent = [xy[0] - half_px, xy[-1] + half_px, xy[0] - half_px, xy[-1] + half_px]
    ax.imshow(rho, extent=extent, origin='lower', cmap=DENS_CMAP,
              norm=density_norm, interpolation='bilinear')
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=300, facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return buf


def build_slide1_native_fig1(prs, d):
    """
    Build Slide 1: Figure 1 at 1.6x magnified physical scale on a spacious canvas
    using 100% NATIVE PowerPoint vector shapes & editable text boxes!
    """
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)

    # Use a 1.6x scale factor so that 85 mm x 118 mm becomes 136 mm x 188.8 mm centered on the slide
    S = 1.55
    OX = 22.0   # left offset in mm
    OY = 12.0   # top offset in mm

    def X(xm):
        return OX + xm * S

    def Y(ym):
        return OY + ym * S

    def L(lm):
        return lm * S

    def pt_s(p):
        return p * 1.35

    # Title banner at top of slide instructing user that everything is directly editable
    add_rich_textbox(
        slide, 10, 2.5, 160, 7,
        [{'text': 'Fig. 1 (Native Editable PowerPoint Vector Shapes & TextBoxes — Click Any Element to Edit Directly)',
          'size': 10.5, 'color': MUTED_RGB, 'bold': True, 'font': 'Arial'}],
        align=PP_ALIGN.CENTER
    )

    W_MM, H_MM = 85.0, 122.0
    pw_mm = 31.0
    xk_mm = 2.5
    xr_mm = 51.5
    xb_mm = xk_mm + pw_mm
    bw_mm = xr_mm - xb_mm

    # Note: In matplotlib y goes bottom->top; in PowerPoint y goes top->bottom
    y_top_mm = H_MM * (1.0 - 0.672) - pw_mm
    y_mid_mm = H_MM * (1.0 - 0.392) - pw_mm
    density_norm = Normalize(vmin=0.0, vmax=float(np.max(d['density'])) * 1.15)

    # Column headers: (a) k-space, (b) r-space
    add_rich_textbox(slide, X(0.5), Y(1.5), L(8), L(5),
                     [{'text': '(a)', 'size': pt_s(9.6), 'bold': True, 'color': INK_RGB}], align=PP_ALIGN.LEFT)
    add_rich_textbox(slide, X(xk_mm), Y(1.5), L(pw_mm + 2), L(5),
                     [{'text': 'k', 'size': pt_s(9.4), 'bold': True, 'color': INK_RGB},
                      {'text': '-space', 'size': pt_s(9.4), 'color': INK_RGB}], align=PP_ALIGN.CENTER)

    add_rich_textbox(slide, X(xr_mm - 2.0), Y(1.5), L(8), L(5),
                     [{'text': '(b)', 'size': pt_s(9.6), 'bold': True, 'color': INK_RGB}], align=PP_ALIGN.LEFT)
    add_rich_textbox(slide, X(xr_mm), Y(1.5), L(pw_mm + 2), L(5),
                     [{'text': 'r', 'size': pt_s(9.4), 'bold': True, 'color': INK_RGB},
                      {'text': '-space', 'size': pt_s(9.4), 'color': INK_RGB}], align=PP_ALIGN.CENTER)

    th = d['angle'][::2]  # 361 points for smooth native freeform curves

    for i, ym_panel, b_sign in [(0, y_top_mm, '> 0'), (1, y_mid_mm, '< 0')]:
        # Row header: B_z > 0 / B_z < 0
        add_rich_textbox(
            slide, X(32.5), Y(ym_panel - 4.8), L(20), L(4.5),
            [{'text': 'B', 'size': pt_s(8.8), 'italic': True, 'color': INK_RGB},
             {'text': 'z', 'size': pt_s(8.8), 'italic': True, 'sub': True, 'color': INK_RGB},
             {'text': f' {b_sign}', 'size': pt_s(8.8), 'color': INK_RGB}],
            align=PP_ALIGN.CENTER
        )

        # =====================================================================
        # Left Panel: k-space (native PowerPoint shapes)
        # =====================================================================
        cx_k = xk_mm + 0.5 * pw_mm
        cy_k = ym_panel + 0.5 * pw_mm
        lim_k = 1.58
        scale_k = (0.5 * pw_mm) / lim_k

        def map_k(kx, ky):
            return (X(cx_k + kx * scale_k), Y(cy_k - ky * scale_k))

        # Panel border rectangle
        rect_k = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, mm(X(xk_mm)), mm(Y(ym_panel)), mm(L(pw_mm)), mm(L(pw_mm)))
        style_filled_polygon(rect_k, fill_rgb=WHITE_RGB, line_rgb=BORDER_RGB, width_pt=pt_s(0.50))

        k_full = d['fermi_k'][i][::2]
        kn = k_full / np.mean(d['fermi_k'][i][:-1])

        # Protruding lobe fill polygon (where kn > 1)
        kn_prot = np.maximum(kn, 1.0)
        pts_prot = [map_k(r * np.cos(a), r * np.sin(a)) for r, a in zip(kn_prot, th)]
        shp_prot = add_polyline_mm(slide, pts_prot, close=True)
        style_filled_polygon(shp_prot, fill_rgb=KLOBE_RGB, line_rgb=None)

        # Base Fermi contour fill polygon
        pts_base = [map_k(r * np.cos(a), r * np.sin(a)) for r, a in zip(kn, th)]
        shp_base = add_polyline_mm(slide, pts_base, close=True)
        style_filled_polygon(shp_base, fill_rgb=KBASE_RGB, line_rgb=None)
        # Re-add protruding lobe fill on top of base fill, then inner unit circle in KBASE_RGB
        shp_prot2 = add_polyline_mm(slide, pts_prot, close=True)
        style_filled_polygon(shp_prot2, fill_rgb=KLOBE_RGB, line_rgb=None)
        add_circle_mm(slide, X(cx_k), Y(cy_k), L(1.0 * scale_k), line_rgb=None, fill_rgb=KBASE_RGB)

        # Coordinate axes k_x, k_y (above fill!)
        ax_hx = add_polyline_mm(slide, [map_k(-0.92*lim_k, 0), map_k(0.95*lim_k, 0)])
        style_line(ax_hx, AXIS_RGB, width_pt=pt_s(0.58), arrow_end=True)
        ax_vy = add_polyline_mm(slide, [map_k(0, -0.92*lim_k), map_k(0, 0.95*lim_k)])
        style_line(ax_vy, AXIS_RGB, width_pt=pt_s(0.58), arrow_end=True)

        if i == 0:
            add_rich_textbox(slide, X(xk_mm + pw_mm - 5.2), Y(cy_k + 0.4), L(5.0), L(3.8),
                             [{'text': 'k', 'size': pt_s(8.2), 'italic': True, 'color': MUTED_RGB},
                              {'text': 'x', 'size': pt_s(8.2), 'italic': True, 'sub': True, 'color': MUTED_RGB}],
                             align=PP_ALIGN.RIGHT)
            add_rich_textbox(slide, X(cx_k + 0.6), Y(ym_panel + 0.4), L(5.0), L(3.8),
                             [{'text': 'k', 'size': pt_s(8.2), 'italic': True, 'color': MUTED_RGB},
                              {'text': 'y', 'size': pt_s(8.2), 'italic': True, 'sub': True, 'color': MUTED_RGB}],
                             align=PP_ALIGN.LEFT)

        # Dotted reference circle |k| = k_bar_F
        add_circle_mm(slide, X(cx_k), Y(cy_k), L(1.0 * scale_k),
                      line_rgb=MUTED_RGB, fill_rgb=None, width_pt=pt_s(0.55), dash='sysDot')

        # Lorentz-shifted curve (B_z-even, indigo dashed — directly editable in PPT!)
        kn_rot = 1.0 + 0.145 * np.sin(3.0 * th)
        pts_rot = [map_k(r * np.cos(a), r * np.sin(a)) for r, a in zip(kn_rot, th)]
        shp_rot = add_polyline_mm(slide, pts_rot, close=True)
        style_line(shp_rot, EVEN_RGB, width_pt=pt_s(0.95), dash='dash')

        # Equilibrium warped Fermi contour (B_z-odd, rust-crimson solid)
        shp_fermi = add_polyline_mm(slide, pts_base, close=True)
        style_line(shp_fermi, ODD_RGB, width_pt=pt_s(1.20))

        # Three radial lobe arrows in k-space
        apex0 = 0.0 if i == 0 else np.pi
        for j, a in enumerate(apex0 + np.deg2rad([0, 120, 240])):
            kk = float(np.interp(a % (2*np.pi), d['angle'], d['fermi_k'][i] / np.mean(d['fermi_k'][i][:-1])))
            r_start = 0.58 if j == 0 else 0.72
            arr_k = add_polyline_mm(slide, [map_k(r_start*np.cos(a), r_start*np.sin(a)),
                                            map_k(kk*np.cos(a), kk*np.sin(a))])
            style_line(arr_k, ODD_RGB, width_pt=pt_s(1.05 if j == 0 else 0.80), arrow_end=True)

        # Tangential Lorentz advection arc arrow
        t_lor = np.deg2rad(np.linspace(3, 35, 25) if i == 0 else np.linspace(177, 145, 25))
        pts_lor = [map_k(1.24*np.cos(a), 1.24*np.sin(a)) for a in t_lor]
        shp_lor = add_polyline_mm(slide, pts_lor)
        style_line(shp_lor, EVEN_RGB, width_pt=pt_s(0.92), arrow_end=True)

        # Origin dot
        add_circle_mm(slide, X(cx_k), Y(cy_k), L(0.42), line_rgb=None, fill_rgb=INK_RGB)

        # =====================================================================
        # Central Bridge: +/- 90 deg geometric rotation
        # =====================================================================
        cx_b = xb_mm + 0.5 * bw_mm
        cy_b = ym_panel + 0.5 * pw_mm
        sc_b = (0.42 * bw_mm) / 1.15

        def map_b(bx, by):
            return (X(cx_b + bx * sc_b), Y(cy_b - by * sc_b))

        cw = (i == 0)
        x_init = 0.86 if cw else -0.86
        ray_h = add_polyline_mm(slide, [map_b(0, 0), map_b(x_init, 0)])
        style_line(ray_h, ODD_RGB, width_pt=pt_s(1.0), dash='dash')
        add_circle_mm(slide, *map_b(x_init, 0), L(0.45), line_rgb=None, fill_rgb=ODD_RGB)

        ray_v = add_polyline_mm(slide, [map_b(0, 0), map_b(0, -0.90)])
        style_line(ray_v, EVEN_RGB, width_pt=pt_s(1.15), arrow_end=True)
        add_circle_mm(slide, *map_b(0, 0), L(0.38), line_rgb=None, fill_rgb=INK_RGB)

        t_br = np.deg2rad(np.linspace(0, -86, 25) if cw else np.linspace(180, 266, 25))
        pts_br = [map_b(0.62*np.cos(a), 0.62*np.sin(a)) for a in t_br]
        shp_br = add_polyline_mm(slide, pts_br)
        style_line(shp_br, INK_RGB, width_pt=pt_s(0.88), arrow_end=True)

        add_rich_textbox(slide, X(xb_mm), Y(cy_b - 9.2), L(bw_mm), L(4.2),
                         [{'text': '−90°' if cw else '+90°', 'size': pt_s(8.6), 'color': INK_RGB}],
                         align=PP_ALIGN.CENTER)

        # =====================================================================
        # Right Panel: r-space (background density PNG + native vector shapes)
        # =====================================================================
        cx_r = xr_mm + 0.5 * pw_mm
        cy_r = ym_panel + 0.5 * pw_mm
        lim_r = 4.82
        scale_r = (0.5 * pw_mm) / lim_r

        def map_r(rx, ry):
            return (X(cx_r + rx * scale_r), Y(cy_r - ry * scale_r))

        # Background density heatmap image
        png_buf = render_density_png_bytes(d['xy'], d['density'][i], density_norm)
        slide.shapes.add_picture(png_buf, mm(X(xr_mm)), mm(Y(ym_panel)), mm(L(pw_mm)), mm(L(pw_mm)))

        # Panel border rectangle (unfilled)
        rect_r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, mm(X(xr_mm)), mm(Y(ym_panel)), mm(L(pw_mm)), mm(L(pw_mm)))
        style_filled_polygon(rect_r, fill_rgb=None, line_rgb=BORDER_RGB, width_pt=pt_s(0.50))

        # Coordinate axes x, y
        ax_rx = add_polyline_mm(slide, [map_r(-0.92*lim_r, 0), map_r(0.95*lim_r, 0)])
        style_line(ax_rx, AXIS_RGB, width_pt=pt_s(0.58), arrow_end=True)
        ax_ry = add_polyline_mm(slide, [map_r(0, -0.92*lim_r), map_r(0, 0.95*lim_r)])
        style_line(ax_ry, AXIS_RGB, width_pt=pt_s(0.58), arrow_end=True)

        if i == 0:
            add_rich_textbox(slide, X(xr_mm + pw_mm - 4.5), Y(cy_r + 0.4), L(4.2), L(3.8),
                             [{'text': 'x', 'size': pt_s(8.2), 'italic': True, 'color': MUTED_RGB}],
                             align=PP_ALIGN.RIGHT)
            add_rich_textbox(slide, X(cx_r + 0.6), Y(ym_panel + 0.4), L(4.2), L(3.8),
                             [{'text': 'y', 'size': pt_s(8.2), 'italic': True, 'color': MUTED_RGB}],
                             align=PP_ALIGN.LEFT)

        # Unwarped reference circle r_max^(0) = 2.7523 ell_B
        r0_unw = float(d['r0_unwarped'])
        add_circle_mm(slide, X(cx_r), Y(cy_r), L(r0_unw * scale_r),
                      line_rgb=MUTED_RGB, fill_rgb=None, width_pt=pt_s(0.55), dash='sysDot')

        # Warped Landau density ridge (white halo + deep indigo solid curve)
        rr = d['ridge_r'][i][::2]
        pts_ridge = [map_r(r * np.cos(a), r * np.sin(a)) for r, a in zip(rr, th)]
        shp_halo = add_polyline_mm(slide, pts_ridge, close=True)
        style_line(shp_halo, WHITE_RGB, width_pt=pt_s(1.90))
        shp_ridge = add_polyline_mm(slide, pts_ridge, close=True)
        style_line(shp_ridge, EVEN_RGB, width_pt=pt_s(1.20))

        # Three radial apex arrows in r-space
        for j, a in enumerate(np.deg2rad([270, 30, 150])):
            r_ap = float(np.interp(a, d['angle'], d['ridge_r'][i]))
            r_start = 1.55 if j == 0 else 1.95
            arr_r = add_polyline_mm(slide, [map_r(r_start*np.cos(a), r_start*np.sin(a)),
                                            map_r(r_ap*np.cos(a), r_ap*np.sin(a))])
            style_line(arr_r, EVEN_RGB, width_pt=pt_s(1.05 if j == 0 else 0.80), arrow_end=True)

        # Three tangential chiral current arcs along the three flat sides
        r_arc = 3.30
        for base_deg in (90, 210, 330):
            a0, a1 = (base_deg + 22, base_deg - 22) if cw else (base_deg - 22, base_deg + 22)
            t_arc = np.deg2rad(np.linspace(a0, a1, 25))
            pts_arc = [map_r(r_arc*np.cos(a), r_arc*np.sin(a)) for a in t_arc]
            shp_arc = add_polyline_mm(slide, pts_arc)
            style_line(shp_arc, ODD_RGB, width_pt=pt_s(1.00 if base_deg == 90 else 0.82), arrow_end=True)

        add_circle_mm(slide, X(cx_r), Y(cy_r), L(0.42), line_rgb=None, fill_rgb=INK_RGB)

    # =========================================================================
    # Mid-section Legend Swatches + Editable TextBoxes
    # =========================================================================
    def add_native_legend(xc_norm, y_norm, label_str, col_rgb, dashed=False):
        ym = H_MM * (1.0 - y_norm)
        x0 = (xc_norm - 0.175) * W_MM
        x1 = (xc_norm - 0.115) * W_MM
        sw = add_polyline_mm(slide, [(X(x0), Y(ym)), (X(x1), Y(ym))])
        style_line(sw, col_rgb, width_pt=pt_s(1.25), dash='dash' if dashed else None)
        add_rich_textbox(slide, X((xc_norm - 0.100)*W_MM), Y(ym - 2.0), L(24), L(4.0),
                         [{'text': label_str, 'size': pt_s(8.2), 'color': col_rgb}],
                         align=PP_ALIGN.LEFT)

    add_native_legend(0.24, 0.360, 'Fermi contour', ODD_RGB, dashed=False)
    add_native_legend(0.24, 0.328, 'Lorentz shift', EVEN_RGB, dashed=True)
    add_native_legend(0.76, 0.360, 'Orbit density', EVEN_RGB, dashed=False)
    add_native_legend(0.76, 0.328, 'Chiral current', ODD_RGB, dashed=False)

    # Horizontal divider line
    y_div_mm = H_MM * (1.0 - 0.298)
    div_ln = add_polyline_mm(slide, [(X(0.04*W_MM), Y(y_div_mm)), (X(0.96*W_MM), Y(y_div_mm))])
    style_line(div_ln, BORDER_RGB, width_pt=pt_s(0.65))

    # =========================================================================
    # Bottom Module: Polar Roses (c) and (d) as Independent Editable Petals!
    # =========================================================================
    y_hdr_pol = H_MM * (1.0 - 0.282)
    add_rich_textbox(slide, X(0.5), Y(y_hdr_pol), L(8), L(4.5),
                     [{'text': '(c)', 'size': pt_s(9.6), 'bold': True, 'color': INK_RGB}], align=PP_ALIGN.LEFT)
    add_rich_textbox(slide, X(xk_mm), Y(y_hdr_pol), L(pw_mm), L(4.5),
                     [{'text': 'B', 'size': pt_s(8.8), 'italic': True, 'color': ODD_RGB},
                      {'text': 'z', 'size': pt_s(8.8), 'italic': True, 'sub': True, 'color': ODD_RGB},
                      {'text': '-odd (cos 3ϕ)', 'size': pt_s(8.8), 'color': ODD_RGB}], align=PP_ALIGN.CENTER)

    add_rich_textbox(slide, X(xr_mm - 2.0), Y(y_hdr_pol), L(8), L(4.5),
                     [{'text': '(d)', 'size': pt_s(9.6), 'bold': True, 'color': INK_RGB}], align=PP_ALIGN.LEFT)
    add_rich_textbox(slide, X(xr_mm), Y(y_hdr_pol), L(pw_mm), L(4.5),
                     [{'text': 'B', 'size': pt_s(8.8), 'italic': True, 'color': EVEN_RGB},
                      {'text': 'z', 'size': pt_s(8.8), 'italic': True, 'sub': True, 'color': EVEN_RGB},
                      {'text': '-even (sin 3ϕ)', 'size': pt_s(8.8), 'color': EVEN_RGB}], align=PP_ALIGN.CENTER)

    pw_pol_mm = 24.5
    y_pol_mm = H_MM * (1.0 - 0.036) - pw_pol_mm
    xk_pol_mm = xk_mm + 0.5 * (pw_mm - pw_pol_mm)
    xr_pol_mm = xr_mm + 0.5 * (pw_mm - pw_pol_mm)
    lim_p = 1.26
    sc_p = (0.5 * pw_pol_mm) / lim_p

    for mode, x0_p in [('odd', xk_pol_mm), ('even', xr_pol_mm)]:
        cx_p = x0_p + 0.5 * pw_pol_mm
        cy_p = y_pol_mm + 0.5 * pw_pol_mm

        def map_p(px, py):
            return (X(cx_p + px * sc_p), Y(cy_p - py * sc_p))

        # Reference circles & crosshair axes
        for r_ref in (0.5, 1.0):
            add_circle_mm(slide, X(cx_p), Y(cy_p), L(r_ref * sc_p),
                          line_rgb=GRID_RGB, fill_rgb=None, width_pt=pt_s(0.50))
        ax_px = add_polyline_mm(slide, [map_p(-1.08, 0), map_p(1.08, 0)])
        style_line(ax_px, AXIS_RGB, width_pt=pt_s(0.55))
        ax_py = add_polyline_mm(slide, [map_p(0, -1.08), map_p(0, 1.08)])
        style_line(ax_py, AXIS_RGB, width_pt=pt_s(0.55))

        col = ODD_RGB if mode == 'odd' else EVEN_RGB
        # Build each of the 6 lobes as an INDEPENDENT editable PowerPoint petal shape!
        if mode == 'odd':
            # cos(3 phi): centers at 0, 60, 120, 180, 240, 300 deg (width 60 deg = +/- 30 deg)
            lobe_specs = [(c_deg, (k % 2 == 0)) for k, c_deg in enumerate((0, 60, 120, 180, 240, 300))]
        else:
            # sin(3 phi): centers at 30, 90, 150, 210, 270, 330 deg
            lobe_specs = [(c_deg, (k % 2 == 0)) for k, c_deg in enumerate((30, 90, 150, 210, 270, 330))]

        for c_deg, is_pos in lobe_specs:
            t_lobe = np.deg2rad(np.linspace(c_deg - 30.0, c_deg + 30.0, 45))
            r_lobe = np.abs(np.cos(3.0 * t_lobe) if mode == 'odd' else np.sin(3.0 * t_lobe))
            pts_lobe = [map_p(r * np.cos(a), r * np.sin(a)) for r, a in zip(r_lobe, t_lobe)]
            shp_lobe = add_polyline_mm(slide, pts_lobe, close=True)
            if is_pos:
                style_filled_polygon(shp_lobe, fill_rgb=col, line_rgb=col, width_pt=pt_s(1.22), alpha=0.22)
            else:
                style_filled_polygon(shp_lobe, fill_rgb=None, line_rgb=col, width_pt=pt_s(0.92), dash='dash')

    # Bottom shared key
    add_rich_textbox(
        slide, X(10.0), Y(H_MM - 4.5), L(65.0), L(4.2),
        [{'text': 'Solid lobe: +        Dashed lobe: −', 'size': pt_s(8.2), 'color': MUTED_RGB}],
        align=PP_ALIGN.CENTER
    )


def add_svg_slide(prs, svg_path: Path, pdf_path: Path, png_fallback_path: Path, title_str: str):
    """
    Add a slide with an embedded vector SVG using Office Open XML <asvg:svgBlip>.
    In PowerPoint (macOS/Windows), right-click -> "Convert to Shape" (转换为形状)
    decomposes the SVG into native editable PowerPoint shapes and text!
    """
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)

    add_rich_textbox(
        slide, 10, 2.5, 160, 7,
        [{'text': f'{title_str} — Right-Click Image in PowerPoint → "Convert to Shape (转换为形状 / 取消组合)" to Unpack SVG',
          'size': 10.0, 'color': MUTED_RGB, 'bold': True, 'font': 'Arial'}],
        align=PP_ALIGN.CENTER
    )

    # Fit image nicely inside (15 mm .. 165 mm) x (12 mm .. 198 mm)
    import pymupdf
    doc = pymupdf.open(str(pdf_path))
    rect = doc[0].rect
    aspect = rect.width / rect.height

    max_w_mm, max_h_mm = 155.0, 184.0
    if max_w_mm / aspect <= max_h_mm:
        w_mm = max_w_mm
        h_mm = w_mm / aspect
    else:
        h_mm = max_h_mm
        w_mm = h_mm * aspect

    x_mm = 0.5 * (180.0 - w_mm)
    y_mm = 12.0 + 0.5 * (max_h_mm - h_mm)

    pic = slide.shapes.add_picture(str(png_fallback_path), mm(x_mm), mm(y_mm), mm(w_mm), mm(h_mm))

    # Attach the vector .svg binary part via <asvg:svgBlip> so PowerPoint treats it as a native vector SVG!
    svg_bytes = svg_path.read_bytes()
    package = slide.part.package
    svg_partname = PackURI(f'/ppt/media/{svg_path.name}')
    svg_part = Part(svg_partname, 'image/svg+xml', package, svg_bytes)
    rId_svg = slide.part.relate_to(svg_part, 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/image')

    blip = pic._element.find('.//' + qn('a:blip'))
    if blip is not None:
        ext_lst = blip.find(qn('a:extLst'))
        if ext_lst is None:
            ext_lst = parse_xml(f'<a:extLst {nsdecls("a")}/>')
            blip.append(ext_lst)
        svg_ext = parse_xml(
            f'<a:ext {nsdecls("a")} uri="{{96DAC541-7B7A-43D3-8B79-37D633B846F1}}">'
            f'<asvg:svgBlip xmlns:asvg="http://schemas.microsoft.com/office/drawing/2016/SVG/main" '
            f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            f'r:embed="{rId_svg}"/>'
            f'</a:ext>'
        )
        ext_lst.append(svg_ext)


def main():
    with np.load(CACHE, allow_pickle=False) as archive:
        d = dict(archive)

    prs = Presentation()
    prs.slide_width = mm(180.0)
    prs.slide_height = mm(205.0)

    # 1. Slide 1: 100% Native Un-grouped PowerPoint Shapes & Editable TextBoxes for Figure 1
    build_slide1_native_fig1(prs, d)

    # 2. Embed vector SVGs for all 3 main-text figures on Slides 2-4
    import pymupdf
    figs_info = [
        (FIG_DIR / 'fig1_landau_mechanism.svg', FIG_DIR / 'fig1_landau_mechanism.pdf', 'Fig. 1 (Vector SVG)'),
        (FIG_DIR / 'fig2_dirac_exp.svg', FIG_DIR / 'fig2_dirac_exp.pdf', 'Fig. 2 (Vector SVG)'),
        (FIG_DIR / 'fig3_bilayer_graphene.svg', FIG_DIR / 'fig3_bilayer_graphene.pdf', 'Fig. 3 (Vector SVG)'),
    ]
    tmp_dir = Path('/tmp/pptx_svg_previews')
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for svg_p, pdf_p, title in figs_info:
        if svg_p.exists() and pdf_p.exists():
            png_p = tmp_dir / f'{pdf_p.stem}.png'
            doc = pymupdf.open(str(pdf_p))
            doc[0].get_pixmap(dpi=300).save(str(png_p))
            add_svg_slide(prs, svg_p, pdf_p, png_p, title)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f'Successfully generated editable PowerPoint presentation: {OUT_PPTX} ({len(prs.slides)} slides)')


if __name__ == '__main__':
    main()
