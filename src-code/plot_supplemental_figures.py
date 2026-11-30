#!/usr/bin/env python3
"""Reproduce Supplemental Figures S1, S2, S3, S4, S6, S7, and S8 with layout audits.

Run from any directory:
    python3 src-code/plot_supplemental_figures.py
    python3 src-code/plot_supplemental_figures.py --figures S3 --recompute
"""
from __future__ import annotations
import os
from pathlib import Path
import argparse
import hashlib
import inspect
import json
import shutil
import time
import platform

for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS',
             'MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import tempfile
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'supplemental-mpl'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.legend import Legend
import pymupdf as fitz
plt.rcParams['legend.frameon']=False

SRC=Path(__file__).resolve().parent
ROOT=SRC.parent
OUT=ROOT/'figures'
PREVIEW=OUT/'supplemental_previews'
STEMS={
    'S1':'figS1_boltzmann_channels',
    'S2':'figS2_triangular_orbit_parity',
    'S3':'figS3_nllk_zeeman_phase',
    'S4':'figS4_hall_rotation_scba',
    'S6':'figS6_blg_valleys_parity',
    'S7':'figS7_blg_impurity_ldos',
    'S8':'figS8_blg_quantum_rho',
}


def set_style():
    """Standard 7: global setting AND explicit frameon=False at every legend."""
    plt.rcParams.update({
        'font.family':'STIXGeneral',
        'mathtext.fontset':'stix','font.size':9.8,'axes.labelsize':10.2,
        'axes.titlesize':10.4,'xtick.labelsize':9.2,'ytick.labelsize':9.2,
        'legend.fontsize':8.6,'legend.frameon':False,'axes.linewidth':.90,
        'xtick.direction':'in','ytick.direction':'in','xtick.top':True,
        'ytick.right':True,'xtick.major.size':3.6,'ytick.major.size':3.6,
        'xtick.major.width':.80,'ytick.major.width':.80,
        'xtick.minor.size':2.0,'ytick.minor.size':2.0,
        'xtick.minor.width':.60,'ytick.minor.width':.60,
        'xtick.major.pad':3.2,'ytick.major.pad':3.2,
        'axes.spines.top':True,'axes.spines.right':True,
        'axes.edgecolor':'#141A24','text.color':'#141A24',
        'axes.labelcolor':'#141A24','xtick.color':'#141A24','ytick.color':'#141A24',
        'savefig.facecolor':'white','figure.facecolor':'white',
        'figure.dpi':120,'savefig.dpi':300,'pdf.fonttype':42,
        'ps.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':True,
    })


def visible_text_boxes(fig):
    """Logical Matplotlib labels, in the same points as the PDF page.

    Each math expression is one logical label. Superscripts, fractions and
    italic glyph bearings inside a label are intentionally not independent
    labels and must not be falsely reported as text collisions.
    """
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    factor=72/fig.dpi
    H=fig.get_figheight()*72
    result=[]
    excluded=set()
    for ax in fig.axes:
        for axis,limits in ((ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())):
            lo,hi=sorted(limits)
            for tick in [*axis.get_major_ticks(),*axis.get_minor_ticks()]:
                # Locators also instantiate ticks beyond the visible limits;
                # Matplotlib's Axis.draw deliberately does not draw them.
                if not lo-1e-10<=tick.get_loc()<=hi+1e-10:
                    excluded.update((tick.label1,tick.label2))
    for t in fig.findobj(Text):
        if t in excluded or not t.get_visible() or not t.get_text().strip():
            continue
        if t.axes is not None and not t.axes.get_visible():
            continue
        b=t.get_window_extent(renderer)
        if b.width<.1 or b.height<.1:
            continue
        result.append({'text':t.get_text(),
                       'rect':[b.x0*factor,H-b.y1*factor,b.x1*factor,H-b.y0*factor]})
    return result


def inspect_pdf(pdf,labels):
    """PyMuPDF checks for page clipping and inter-label text overlaps.

    PDF glyphs are associated with logical labels using their positions.  Only
    glyph collisions between different labels count; mathematical typesetting
    inside a label is checked as a whole against other labels and page bounds.
    A Matplotlib renderer check supplements PDF text extraction (which can
    split one math label into many overlapping spans). Every check is saved.
    """
    doc=fitz.open(pdf)
    fitz.TOOLS.set_small_glyph_heights(True)
    assert len(doc)==1
    page=doc[0]
    glyphs=[]
    clipped=[]
    for block in page.get_text('rawdict')['blocks']:
        for line in block.get('lines',[]):
            for span in line['spans']:
                for c in span['chars']:
                    r=fitz.Rect(c['bbox'])
                    if not c['c'].isspace():
                        glyphs.append((c['c'],r))
                        if r.x0<.25 or r.y0<.25 or r.x1>page.rect.width-.25 or r.y1>page.rect.height-.25:
                            clipped.append({'char':c['c'],'rect':list(r)})
    # Check independent full labels, including math labels and rotated y labels.
    logical_overlaps=[]
    outside=[]
    for i,a in enumerate(labels):
        ra=fitz.Rect(a['rect'])
        if not page.rect.contains(ra):
            outside.append(a)
        aa=fitz.Rect(ra.x0+.35,ra.y0+.35,ra.x1-.35,ra.y1-.35)
        for b in labels[i+1:]:
            rb=fitz.Rect(b['rect'])
            bb=fitz.Rect(rb.x0+.35,rb.y0+.35,rb.x1-.35,rb.y1-.35)
            inter=aa&bb
            if not inter.is_empty and inter.get_area()>.4:
                logical_overlaps.append({'first':a['text'],'second':b['text'],
                                         'intersection_pt2':inter.get_area()})
    # Independently reconstruct each label's ink envelope from PDF glyphs.
    # The positional association is needed because a single mathematical label
    # may be emitted in many PDF spans, with no semantic parent in the PDF.
    pdf_boxes={}
    unmatched=[]
    # Texttrace uses the actual font size per glyph rather than a font-wide
    # ascender/descender box. The latter can be twice as high as calligraphic
    # glyph ink and would falsely mark adjacent equation/legend rows.
    trace_glyphs=[]
    for span in page.get_texttrace():
        for code,_,_,bounds in span['chars']:
            if not chr(code).isspace():
                trace_glyphs.append((chr(code),fitz.Rect(bounds)))
    for char,r in trace_glyphs:
        center=fitz.Point((r.x0+r.x1)/2,(r.y0+r.y1)/2)
        candidates=[]
        for i,label in enumerate(labels):
            box=fitz.Rect(label['rect'])
            expanded=fitz.Rect(box.x0-6.,box.y0-6.,box.x1+6.,box.y1+6.)
            if expanded.contains(center):
                dx=max(box.x0-center.x,0.,center.x-box.x1)
                dy=max(box.y0-center.y,0.,center.y-box.y1)
                candidates.append((dx*dx+dy*dy,box.get_area(),i))
        if candidates:
            _,_,idx=min(candidates)
            pdf_boxes[idx]=(pdf_boxes[idx]|r) if idx in pdf_boxes else r
        else:
            unmatched.append({'char':char,'rect':list(r)})
    pdf_overlaps=[]
    for i,ra in pdf_boxes.items():
        aa=fitz.Rect(ra.x0+.35,ra.y0+.35,ra.x1-.35,ra.y1-.35)
        for j,rb in pdf_boxes.items():
            if j<=i:
                continue
            bb=fitz.Rect(rb.x0+.35,rb.y0+.35,rb.x1-.35,rb.y1-.35)
            inter=aa&bb
            if not inter.is_empty and inter.get_area()>.4:
                pdf_overlaps.append({'first':labels[i]['text'],'second':labels[j]['text'],
                                     'intersection_pt2':inter.get_area()})
    missing_labels=[labels[i]['text'] for i in range(len(labels)) if i not in pdf_boxes]
    # PDF text extraction itself must see text, not a flattened page bitmap.
    assert len(glyphs)>100, f'Unexpectedly little PDF text in {pdf}'
    result={'pdf':str(pdf.relative_to(ROOT)),'pages':1,'glyph_count':len(glyphs),
            'logical_label_count':len(labels),'clipped_pdf_glyphs':clipped,
            'labels_outside_page':outside,'overlapping_logical_labels':logical_overlaps,
            'overlapping_pdf_label_envelopes':pdf_overlaps,
            'unmatched_pdf_glyphs':unmatched,
            'labels_without_pdf_glyphs':missing_labels,
            'method':'PyMuPDF raw glyph page bounds + texttrace font-size envelopes per logical label, supplemented by renderer label geometry; math glyphs grouped under their parent expression',
            'passed':not(clipped or outside or logical_overlaps or pdf_overlaps or unmatched or missing_labels)}
    doc.close()
    return result


def export(fig,key,preview_dir):
    """Save vector outputs, raster previews, and inspect the saved PDF."""
    for legend in fig.findobj(Legend):
        if legend.get_frame_on():
            raise AssertionError(f'{key}: framed legend')
    for text in fig.findobj(Text):
        if text.get_bbox_patch() is not None:
            raise AssertionError(f'{key}: boxed text: {text.get_text()}')
    labels=visible_text_boxes(fig)
    stem=OUT/STEMS[key]
    fig.savefig(stem.with_suffix('.pdf'),dpi=300)
    fig.savefig(stem.with_suffix('.svg'),dpi=300)
    local=OUT/'supplemental_previews'/f'sm_fig{key}.png'
    local.parent.mkdir(parents=True,exist_ok=True)
    # Preview from the delivered PDF, so QA sees precisely the vector export.
    with fitz.open(stem.with_suffix('.pdf')) as doc:
        doc[0].get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).save(local)
    status={'local':str(local.relative_to(ROOT))}
    target=preview_dir/local.name
    try:
        preview_dir.mkdir(parents=True,exist_ok=True)
        if local.resolve() != target.resolve():
            shutil.copy2(local,target)
        status['requested']=str(target)
        status['copied']=True
    except PermissionError as exc:
        status.update(copied=False,error=str(exc),requested=str(target))
        print(f'Preview destination restricted; retained {local}: {exc}',flush=True)
    report=inspect_pdf(stem.with_suffix('.pdf'),labels)
    plt.close(fig)
    return report,status


def source_hashes():
    files=[ROOT/'manuscript_triangular_nqo.tex',
           *sorted((ROOT/'nqo_core').glob('*.py')),
           *sorted(SRC.glob('plot_figS*.py')),
           Path(__file__),*sorted(SRC.glob('solver_*.py')),
           SRC/'plot_fig1_landau_mechanism.py',
           SRC/'plot_fig2_dirac_exp.py',SRC/'plot_fig3_bilayer_graphene.py',
           SRC/'plot_fig4_endmatter_rho.py',
           *sorted(SRC.glob('data/fig*.npz'))]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files if p.exists()}


def json_value(value):
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,Path):
        return str(value)
    raise TypeError(f'Nonserializable diagnostics value: {type(value).__name__}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures',nargs='+',choices=list(STEMS),default=list(STEMS))
    parser.add_argument('--preview-dir',type=Path,default=PREVIEW)
    parser.add_argument('--recompute',action='store_true',help='Recompute section-module caches when supported.')
    args=parser.parse_args()
    from plot_figS1_S2_boltzmann_bridge import build_figS1,build_figS2
    from plot_figS3_nllk_zeeman_phase import build_figS3
    from plot_figS4_hall_rotation_scba import build_figS4
    from plot_figS6_blg_valleys_parity import build_figS6
    from plot_figS7_blg_impurity_ldos import build_figS7
    from plot_figS8_blg_quantum_rho import build_figS8
    builders=dict(S1=build_figS1,S2=build_figS2,S3=build_figS3,S4=build_figS4,S6=build_figS6,S7=build_figS7,S8=build_figS8)
    OUT.mkdir(exist_ok=True)
    diagnostics={}; layouts={}; previews={}
    start=time.monotonic()
    for key in args.figures:
        set_style()  # Existing source imports may change rcParams.
        print(f'Building {key}',flush=True)
        builder=builders[key]
        kwargs={'recompute':args.recompute} if 'recompute' in inspect.signature(builder).parameters else {}
        fig,diagnostics[key]=builder(**kwargs)
        layouts[key],previews[key]=export(fig,key,args.preview_dir)
        print(f'{key}: layout passed={layouts[key]["passed"]}',flush=True)
    report={'source_sha256':source_hashes(),'figures':diagnostics,'layout':layouts,
            'previews':previews,'elapsed_seconds':time.monotonic()-start,
            'runtime':{'python':platform.python_version(),'numpy':np.__version__,
                       'matplotlib':matplotlib.__version__,'PyMuPDF':fitz.VersionBind},
            'all_layout_checks_passed':all(x['passed'] for x in layouts.values())}
    target=OUT/'supplemental_figures_audit.json'
    # Preserve section reports when regenerating a subset.
    if target.exists() and len(args.figures)<len(STEMS):
        old=json.loads(target.read_text())
        for name in ('figures','layout','previews'):
            old.setdefault(name,{}).update(report[name]);report[name]=old[name]
        report['all_layout_checks_passed']=len(report['layout'])==len(STEMS) and all(x['passed'] for x in report['layout'].values())
    artifacts=[*OUT.glob('figS[1-8]_*.pdf'),*OUT.glob('figS[1-8]_*.svg'),
               *(OUT/'supplemental_previews').glob('sm_figS[1-8].png')]
    report['artifact_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in artifacts}
    target.write_text(json.dumps(report,indent=2,default=json_value,allow_nan=False)+'\n')
    if not all(value['passed'] for value in layouts.values()):
        bad={key:value for key,value in layouts.items() if not value['passed']}
        print(json.dumps(bad,indent=2))
        raise SystemExit('Layout defects detected; see figures/supplemental_figures_audit.json')
    print(f'Saved {len(args.figures)} PDF/SVG pairs; layout report: {target}',flush=True)


if __name__=='__main__':
    main()
