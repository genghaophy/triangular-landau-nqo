#!/usr/bin/env python3
"""
Master figure reproduction pipeline for:
  "Nonlinear Quantum Oscillations from Triangular Landau Orbits"

Regenerates all 4 main-text / End Matter figures (`figures/fig1_landau_mechanism.pdf`,
`figures/fig2_dirac_exp.pdf`, `figures/fig3_bilayer_graphene.pdf`,
`figures/fig4_quantum_rho_evolution.pdf`), all 8 Supplemental Material figures
(`figures/figS1_*.pdf` .. `figures/figS8_*.pdf`), and the editable vector PowerPoint deck
(`figures/editable_figures_manuscript_nqo.pptx`) from the self-contained numerical
archives inside `src-code/data/`.

Usage:
  python3 src-code/reproduce_all_figures.py           # reproduce all 12 figures + PPTX
  python3 src-code/reproduce_all_figures.py --main    # reproduce only the 4 PRL main-text / End Matter figures
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys
import time

SRC_DIR = Path(__file__).resolve().parent


def run_step(label: str, cmd: list[str]) -> None:
    t0 = time.perf_counter()
    print(f"\n==> [{label}] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=SRC_DIR, check=True)
    print(f"    completed in {time.perf_counter() - t0:.1f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", action="store_true", help="Regenerate only the 4 main-text / End Matter figures.")
    args = parser.parse_args()

    py = sys.executable
    run_step("Main Fig. 1 (Guiding-Center Scattering Mechanism)", [py, "plot_fig1_landau_mechanism.py"])
    run_step("Main Fig. 2 (Warped Dirac Surface & alpha-Sn Validation)", [py, "plot_fig2_dirac_exp.py"])
    run_step("Main Fig. 3 (Bernal Bilayer Graphene Real-Space & Disordered Torus)", [py, "plot_fig3_bilayer_graphene.py"])
    run_step("End Matter Fig. 4 (Real-Space Local-Filling & Steady-State Evolution)", [py, "plot_fig4_endmatter_rho.py"])

    if not args.main:
        run_step("SM Fig. S5 (Bernal BLG Peierls Lattice & Hoppings)", [py, "plot_figS5_blg_lattice_hopping.py"])
        run_step("SM Figs. S1-S4, S6-S8 (Calculated Supplemental Figures)", [py, "plot_supplemental_figures.py"])
        if importlib.util.find_spec("pptx") is not None:
            run_step("Editable Vector PowerPoint Master", [py, "export_editable_pptx.py"])
        else:
            print("\n==> [Skipped] Editable Vector PowerPoint Master (optional package 'python-pptx' not installed).", flush=True)

    print("\nAll requested figures reproduced cleanly.")


if __name__ == "__main__":
    main()
