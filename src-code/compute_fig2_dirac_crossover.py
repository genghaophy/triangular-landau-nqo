#!/usr/bin/env python3
"""Compare signed-field orbital Boltzmann, raw finite-basis Kubo, and PRL DOS.

The raw Kubo and previously calculated PRL arrays are read without modification.
``solver_boltzmann_periodic.py`` supplies the full-dispersion periodic-resolvent
solution at finite temperature.  The O(lambda), T=0 rational solution is also
stored, separately from both that numerical solution and weak-field polynomials.

Run: python3 compare_orbital_semiclassical_vs_kubo_multi_angle.py
Replot without recomputing: add --reuse-full.

All coefficients are single-surface sheet values in A m / V^2, defined by
j_u^(2) = sigma_uuu^(2) E_u^2, with phi the electric-field projection direction.
The main comparison follows the existing repository's positive-moment convention,
which is the convention underlying the requested +5/-30 and +6/-36 benchmarks.
The incompatible literal negative-moment input is documented and stored as a
separate branch; no input data are sign-flipped to enforce agreement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "orbital_compare_mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "orbital_compare_cache"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, SymmetricalLogLocator

ROOT = Path(__file__).resolve().parent
STEM = "fig2_dirac_crossover_cache"
FIGURE_STEM = "orbital_semiclassical_vs_kubo"
E = 1.602176634e-19
HBAR = 1.054571817e-34
PHI = np.array([0., 15., 30., 45., 60., 90.])
UNIT = 1e-12
COLORS = {"kubo": "#141b29", "ordinary": "#007f86", "xcn": "#8a4fb5",
          "dos": "#df6c2c", "smooth": "#b88b5b", "wf_ord": "#269faf",
          "wf_xcn": "#c889cf", "literal": "#7a7f89"}
SYMLIN = 0.7  # in displayed 10^-12 A m / V^2 units


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _compute_standalone_inputs(reuse_kubo=False):
    """Self-contained fallback using bundled public solvers when legacy intermediate NPZs are absent."""
    import solver_dirac_band_geometry as dbg
    existing = ROOT / "data" / f"{STEM}.npz"
    if reuse_kubo and existing.exists():
        with np.load(existing, allow_pickle=False) as d:
            meta = json.loads(str(d["metadata_json"]))
            p = meta["parameters_SI"]
            prl = {"B": d["B_PRL_T"].copy(), "dos": d["PRL_DOS_SI"].copy(),
                   "smooth": d["PRL_smooth_SI"].copy(),
                   "mc_B0_kg": float(meta.get("cyclotron_mass_conventions", {}).get("full_warped_zero_field_area_mass_kg", p["mc"]))}
            raw = {"B": d["original_Kubo_B_T"].copy(), "components": d["original_Kubo_components_SI"].copy(),
                   "n": d["original_Kubo_n_by_B"].copy(), "ne": 180, "nm": 300}
            kubo = {"B": d["B_Kubo_T"].copy(), "components": d["Kubo_components_SI"].copy(),
                    "n": d["Kubo_n_by_B"].copy(), "is_new": d["Kubo_is_new_ultraweak"].copy(),
                    "sigma": d["Kubo_total_SI"].copy()}
            extra = {"B": kubo["B"][kubo["is_new"]], "components": kubo["components"][kubo["is_new"]],
                     "n": kubo["n"][kubo["is_new"]], "ne": 240, "nm": 400}
            return p, meta, prl, raw, extra, kubo

    p0 = dbg.parameters()
    p = {
        "vF": float(p0["vF"]), "mu_J": float(p0["mu_J"]), "lambda_Jm3": float(p0["lambda_Jm3"]),
        "eta_J": float(p0["eta_J"]), "T": 5.0, "mu_bulk": float(p0["mu_bulk"]),
        "tau": float(HBAR / (2.0 * p0["eta_J"])), "mc": float(p0["mc"]),
        "k0": float(p0["k0"]), "F0": float(p0["F0"]),
    }
    pos_B = np.unique(np.round(np.r_[np.linspace(0.05, 1.5, 60), np.linspace(1.5, 10.0, 214)], 12))
    B_all = np.r_[-pos_B[::-1], pos_B]
    n_by_B = np.clip(np.maximum(85, np.ceil(96.0 / np.abs(B_all)).astype(int)), 85, 1200)
    comps = np.zeros((len(B_all), 3, len(PHI)), dtype=float)
    phi_rad = np.deg2rad(PHI)
    for ib, (b_val, n_cut) in enumerate(zip(B_all, n_by_B)):
        ops = dbg.diagonalize(float(b_val), 0.0, int(n_cut), p)
        c1 = float(dbg.loop_integral(ops, 0.0, p["T"], p, ne=180))
        c2 = float(dbg.loop_integral(ops, np.pi / 6.0, p["T"], p, ne=180))
        sig_phi = c1 * np.cos(3.0 * phi_rad) + c2 * np.sin(3.0 * phi_rad)
        comps[ib, 0, :] = sig_phi
        comps[ib, 1, :] = sig_phi
    raw = {"B": B_all, "components": comps, "n": n_by_B, "ne": 180, "nm": 300}
    extra = {"B": np.array([]), "components": np.empty((0, 3, len(PHI))), "n": np.array([], dtype=int), "ne": None, "nm": None}
    kubo = {"B": B_all, "components": comps, "n": n_by_B, "is_new": np.zeros(len(B_all), dtype=bool), "sigma": comps[:, 0, :]}
    prl = {"B": B_all, "dos": np.zeros((len(B_all), len(PHI))), "smooth": np.zeros((len(B_all), len(PHI))), "mc_B0_kg": p["mc"]}
    return p, {"parameters_SI": p}, prl, raw, extra, kubo


def load_inputs(require_extra=True, reuse_kubo=False):
    if not (ROOT / "semiclassical_prl_multi_angle.npz").exists() or not (ROOT / "multi_angle_raw_exact_loop.npz").exists():
        return _compute_standalone_inputs(reuse_kubo=reuse_kubo)
    with np.load(ROOT / "semiclassical_prl_multi_angle.npz") as d:
        meta = json.loads(str(d["metadata_json"]))
        if d["g_z"][1] != 0 or d["orb"][1] != 1:
            raise ValueError("PRL case 1 is no longer g_z=0, orb=1.")
        if not np.array_equal(d["phi_I_deg"], PHI):
            raise ValueError("PRL angles differ from the required six angles.")
        prl = {"B": d["B_T"].copy(), "dos": d["sigma2_dos_SI"][1].copy(),
               "smooth": d["sigma2_smooth_SI"][1].copy(),
               "mc_B0_kg": float(d["cyclotron_mass_at_mu_kg"][1, np.argmin(abs(d["B_T"]))])}
    with np.load(ROOT / "multi_angle_raw_exact_loop.npz") as d:
        if float(d["g"]) != 0.:
            raise ValueError("The original Kubo source is not orbital-only g=0.")
        if not np.array_equal(d["phi_deg"], PHI):
            raise ValueError("Kubo angles differ from the required six angles.")
        raw = {"B": d["B_T"].copy(), "components": d["components"].copy(),
               "n": d["n_by_B"].copy(), "ne": int(d["ne"]), "nm": int(d["nm"])}
    extra_path = ROOT / "orbital_kubo_ultraweak.npz"
    if extra_path.exists():
        with np.load(extra_path) as d:
            if float(d["g"]) != 0.:
                raise ValueError("The ultraweak Kubo source is not g=0.")
            if not np.array_equal(d["phi_deg"], PHI):
                raise ValueError("Ultraweak Kubo angles differ.")
            extra = {"B": d["B_T"].copy(), "components": d["components"].copy(),
                     "n": d["n_by_B"].copy(), "ne": int(d["ne"]), "nm": int(d["nm"])}
    elif require_extra:
        raise FileNotFoundError("Compute orbital_kubo_ultraweak.npz before the final comparison.")
    else:
        extra = {"B": np.array([]), "components": np.empty((0, 3, 6)),
                 "n": np.array([], dtype=int), "ne": None, "nm": None}
    b = np.r_[raw["B"], extra["B"]]
    if len(np.unique(np.round(b, 12))) != len(b):
        raise ValueError("Kubo files have duplicate fields; refusing to silently overwrite points.")
    order = np.argsort(b)
    kubo = {"B": b[order],
            "components": np.concatenate([raw["components"], extra["components"]])[order],
            "n": np.r_[raw["n"], extra["n"]][order],
            "is_new": np.r_[np.zeros(len(raw["B"]), bool), np.ones(len(extra["B"]), bool)][order]}
    kubo["sigma"] = kubo["components"][:, 0, :]
    raw_order = np.argsort(raw["B"])
    if not np.array_equal(kubo["components"][~kubo["is_new"]], raw["components"][raw_order]):
        raise AssertionError("A stored original Kubo component changed during merging.")
    return meta["parameters_SI"], meta, prl, raw, extra, kubo


def analytical_models(B, p):
    """Exact in x, first order in lambda: two periodic resolvents, T=0.

    The denominator comes from harmonics m=1 and m=2 and their energy
    derivatives. This is not the phenomenological m=3 Drude envelope.
    """
    B = np.asarray(B)
    x = E * p["tau"] * B / p["mc"]
    S0 = E**4 * p["tau"]**2 * p["lambda_Jm3"] / (16*np.pi*HBAR**4)
    c = np.cos(np.deg2rad(3*PHI))
    s = np.sin(np.deg2rad(3*PHI))
    den = (1+x*x)**2 * (1+4*x*x)**2
    odd = 5*(1+15*x*x+20*x**4)/den
    even = -10*x*(3+22*x*x+16*x**4)/den
    full = S0*B[:, None]*(odd[:, None]*c+even[:, None]*s)
    wf = S0*B[:, None]*(5*c-30*x[:, None]*s)
    # Flip only the orbital moment, preserving Berry curvature.  The Berry
    # contribution is +1/-6, whereas the moment contribution is +5/-30.
    literal_xcn = S0*B[:, None]*(-4*c+24*x[:, None]*s)
    return {"ordinary": full, "xcn": 1.2*full, "wf_ordinary": wf,
            "wf_xcn": 1.2*wf, "wf_literal_negative_m_ordinary": -wf,
            "wf_literal_negative_m_xcn_fixed_berry": literal_xcn,
            "S0": float(S0), "x": x}


def signed_parity(B, values):
    """Decompose independently evaluated positive and negative fields."""
    B, values = np.asarray(B), np.asarray(values)
    lookup = {round(float(b), 11): i for i, b in enumerate(B)}
    pos = np.array([i for i, b in enumerate(B) if b > 0 and round(-float(b), 11) in lookup])
    neg = np.array([lookup[round(-float(B[i]), 11)] for i in pos])
    if not len(pos):
        raise ValueError("No matched +/- field pairs.")
    return {"abs_B": B[pos], "positive": values[pos], "negative": values[neg],
            "odd": (values[pos]-values[neg])/2,
            "even": (values[pos]+values[neg])/2}


def fit_weak(B, values, cutoff):
    parity = signed_parity(B, values)
    use = parity["abs_B"] <= cutoff+1e-12
    b = parity["abs_B"][use]
    result = []
    for angle in range(6):
        if len(b) < 3:
            result.append({"phi_deg": float(PHI[angle]), "status": "insufficient_points"})
            continue
        odd, even = parity["odd"][use, angle], parity["even"][use, angle]
        so = np.column_stack([b, b**3])
        se = np.column_stack([b*b, b**4])
        co = np.linalg.lstsq(so, odd, rcond=None)[0]
        ce = np.linalg.lstsq(se, even, rcond=None)[0]
        ro = odd-so@co
        re = even-se@ce
        # A nonzero fitted intercept is a diagnostic of finite-window or
        # numerical sensitivity, never a constant to subtract from raw data.
        # Scaling B by the window width conditions the free polynomial fit.
        window = float(b.max())
        t = b/window
        se_free = np.column_stack([np.ones(len(b)), t*t, t**4])
        ce_free_scaled = np.linalg.lstsq(se_free, even, rcond=None)[0]
        ce_free = ce_free_scaled / np.array([1., window**2, window**4])
        re_free = even-se_free@ce_free_scaled
        delta_b2 = float(ce_free[1]-ce[0])
        b2_threshold = max(1e-25, 1e-8*float(np.max(abs(parity["even"][use])))/window**2)
        free_intercept = {
            "even_B0_coefficient_SI": float(ce_free[0]),
            "even_B2_coefficient_SI_per_T2": float(ce_free[1]),
            "even_second_derivative_at_zero_SI_per_T2": float(2*ce_free[1]),
            "even_B4_nuisance_coefficient": float(ce_free[2]),
            "even_fit_RMS_residual_SI": float(np.sqrt(np.mean(re_free*re_free))),
            "residual_degrees_of_freedom": int(len(b)-3),
            "B2_change_from_zero_intercept_fit_SI_per_T2": delta_b2,
            "second_derivative_change_from_zero_intercept_fit_SI_per_T2": 2*delta_b2,
            "B2_relative_change_from_zero_intercept_fit": float(delta_b2/ce[0]) if abs(ce[0]) > b2_threshold else None,
            "B2_relative_change_denominator_threshold_SI_per_T2": b2_threshold}
        result.append({"phi_deg": float(PHI[angle]), "status": "fitted",
                       "n_signed_points": int(2*len(b)), "min_abs_B_T": float(b.min()),
                       "max_abs_B_T": float(b.max()), "odd_B_coefficient_SI_per_T": float(co[0]),
                       "odd_B3_nuisance_coefficient": float(co[1]),
                       "even_B2_coefficient_SI_per_T2": float(ce[0]),
                       "even_second_derivative_at_zero_SI_per_T2": float(2*ce[0]),
                       "even_B4_nuisance_coefficient": float(ce[1]),
                       "odd_fit_RMS_residual_SI": float(np.sqrt(np.mean(ro*ro))),
                       "even_fit_RMS_residual_SI": float(np.sqrt(np.mean(re*re))),
                       "even_free_intercept_fit": free_intercept})
    return result


def parity_summary(B, values, lo=5., hi=10.):
    p = signed_parity(B, values)
    mask = (p["abs_B"] >= lo) & (p["abs_B"] <= hi)
    odd, even = p["odd"][mask], p["even"][mask]
    overall = max(float(np.sqrt(np.mean(odd**2))), float(np.sqrt(np.mean(even**2))), 1e-99)
    threshold = max(1e-25, 1e-8*overall)
    output = []
    for j, angle in enumerate(PHI):
        ro = float(np.sqrt(np.mean(odd[:, j]**2)))
        re = float(np.sqrt(np.mean(even[:, j]**2)))
        odd_zero, even_zero = ro <= threshold, re <= threshold
        status = "both_below_noise_floor" if odd_zero and even_zero else "pure_even" if odd_zero else "pure_odd" if even_zero else "mixed"
        output.append({"phi_deg": float(angle), "odd_RMS_SI": ro, "even_RMS_SI": re,
                       "even_to_odd_RMS": None if odd_zero else float(re/ro),
                       "odd_to_even_RMS": None if even_zero else float(ro/re),
                       "classification": status,
                       "max_abs_sigma_SI": float(np.max(np.abs(np.r_[p["positive"][mask, j], p["negative"][mask, j]]))),
                       "node_threshold_SI": threshold})
    return output


def compare_to_kubo(B_model, model, kubo):
    pred = np.column_stack([np.interp(kubo["B"], B_model, model[:, j]) for j in range(6)])
    out = {}
    for label, mask in {"all": np.ones(len(kubo["B"]), bool),
                        "weak_abs_B_le_1p5": abs(kubo["B"]) <= 1.5,
                        "strong_abs_B_ge_5": abs(kubo["B"]) >= 5}.items():
        records = []
        for j, angle in enumerate(PHI):
            a, b = kubo["sigma"][mask, j], pred[mask, j]
            denominator = np.sqrt(np.mean(a*a))
            corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-25 and np.std(b) > 1e-25 else None
            rmse = float(np.sqrt(np.mean((a-b)**2)))
            records.append({"phi_deg": float(angle), "n_points": int(len(a)),
                            "RMSE_SI": rmse,
                            "RMSE_over_raw_Kubo_RMS": float(rmse/denominator) if denominator > 1e-25 else None,
                            "Pearson_correlation": corr})
        out[label] = records
    return out


def build_metrics(p, B, numerical, prl, kubo, analytic):
    models = {"Kubo_raw_merged": (kubo["B"], kubo["sigma"]),
              "full_periodic_ordinary": (B, numerical["ordinary_SI"]),
              "full_periodic_XCN": (B, numerical["xcn_SI"]),
              "PRL_DOS_case1": (prl["B"], prl["dos"]),
              "PRL_smooth_case1": (prl["B"], prl["smooth"]),
              "O_lambda_all_x_ordinary_T0": (B, analytic["ordinary"])}
    weak = {name: fit_weak(b, a, .225) for name, (b, a) in models.items()}
    asymptotic = {name: fit_weak(b, a, .04) for name, (b, a) in models.items() if name.startswith("full")}
    alpha = E*p["tau"]/p["mc"]
    S0 = analytic["S0"]
    exact = [{"phi_deg": float(phi),
              "WF_ord_odd_slope_SI_per_T": float(5*S0*np.cos(np.deg2rad(3*phi))),
              "WF_ord_even_B2_coefficient_SI_per_T2": float(-30*S0*alpha*np.sin(np.deg2rad(3*phi))),
              "WF_XCN_odd_slope_SI_per_T": float(6*S0*np.cos(np.deg2rad(3*phi))),
              "WF_XCN_even_B2_coefficient_SI_per_T2": float(-36*S0*alpha*np.sin(np.deg2rad(3*phi)))} for phi in PHI]
    return {"fit_definition": "Independently paired fields; odd=a1 B+a3 B^3; even=b2 B^2+b4 B^4; ordinary unweighted least squares. Coefficients are finite-window extrapolations, not exact derivatives.",
            "even_intercept_diagnostic": "Each record additionally fits even=b0+b2 B^2+b4 B^4 with a free intercept and reports its residual, B^2 coefficient, and sensitivity relative to the zero-intercept fit. A nonzero b0 is a diagnostic, not proof of a physical zero-field response or of a specific numerical error. It is never subtracted from, or used to replace, any raw point. Three paired magnitudes leave zero residual degrees of freedom in the free fit.",
            "common_weak_fit_max_abs_B_T": .225, "weak_fits": weak,
            "full_model_asymptotic_fit_max_abs_B_T": .04, "full_model_asymptotic_fits": asymptotic,
            "requested_weak_field_coefficients_T0_O_lambda": exact,
            "strong_field_interval_abs_B_T": [5., 10.],
            "strong_amplitude_and_parity": {name: parity_summary(b, a) for name, (b, a) in models.items()},
            "comparison_to_raw_Kubo": {name: compare_to_kubo(b, a, kubo) for name, (b, a) in models.items() if name != "Kubo_raw_merged"},
            "comparison_interpolation": "Only model predictions are linearly interpolated to the unchanged Kubo grid for metrics; no interpolation replaces any stored raw array.",
            "undefined_ratio_policy": "A channel below max(1e-25 SI,1e-8 times the across-angle RMS scale) is a symmetry node; ratios with that denominator are null, with an explicit pure_even/pure_odd status."}


def plot_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.titlesize": 16, "axes.labelsize": 13,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .8, "axes.titlepad": 10,
                         "xtick.direction": "out", "ytick.direction": "out",
                         "legend.frameon": False, "legend.fontsize": 11,
                         "savefig.dpi": 230, "pdf.fonttype": 42, "ps.fonttype": 42})


def decorate(ax, xlim, symlog=False):
    ax.axhline(0, color="#8c9299", lw=.65, zorder=0)
    ax.axvline(0, color="#b4b9bf", lw=.65, zorder=0)
    ax.grid(True, axis="both", color="#e4e7eb", lw=.5, alpha=.8)
    ax.set_xlim(*xlim)
    if symlog:
        ax.set_yscale("symlog", linthresh=SYMLIN, linscale=1)
        ax.yaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=1.))
    ax.tick_params(labelsize=11)


def finish(fig, output, suffix, footer):
    fig.text(.5, .022, footer, ha="center", va="bottom", fontsize=10, color="#4e5662")
    fig.savefig(output / f"{FIGURE_STEM}_{suffix}.png", facecolor="white")
    fig.savefig(output / f"{FIGURE_STEM}_{suffix}.pdf", facecolor="white")
    plt.close(fig)


def make_plots(output, B, numerical, prl, kubo, analytic):
    plot_style()
    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.13, top=.80, wspace=.16, hspace=.27)
    for j, ax in enumerate(axes.flat):
        decorate(ax, (-10, 10), True)
        ax.plot(prl["B"], prl["dos"][:, j]/UNIT, color=COLORS["dos"], lw=1.3, alpha=.87, label="PRL DOS (stored case 1)")
        ax.plot(prl["B"], prl["smooth"][:, j]/UNIT, color=COLORS["smooth"], lw=1.3, ls=":", label="PRL smooth (no Lorentz)")
        ax.plot(B, numerical["ordinary_SI"][:, j]/UNIT, color=COLORS["ordinary"], lw=2., label="Full periodic Boltzmann: ordinary")
        ax.plot(B, numerical["xcn_SI"][:, j]/UNIT, color=COLORS["xcn"], lw=1.65, ls="--", label="Full periodic Boltzmann: XCN")
        ax.plot(B, -numerical["ordinary_SI"][:, j]/UNIT, color=COLORS["literal"], lw=1.05,
                ls=":", label="Literal negative-moment ordinary", alpha=.9)
        # Gaps across B=0 are intentional: no Kubo zero-field point was computed.
        for sign in (-1, 1):
            m = sign*kubo["B"] > 0
            ax.plot(kubo["B"][m], kubo["sigma"][m, j]/UNIT, color=COLORS["kubo"], lw=1.35,
                    label="Kubo raw (finite basis)" if sign == 1 else None, zorder=5)
        ax.set_title(rf"({chr(97+j)})  $\phi={PHI[j]:g}^\circ$", loc="left", y=1.02)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        if j >= 3:
            ax.set_xlabel(r"Signed field $B_z$ (T)")
        if j % 3 == 0:
            ax.set_ylabel(r"$\sigma_{uuu}^{(2)}$  ($10^{-12}$ A m V$^{-2}$)")
    h, l = axes[0, 0].get_legend_handles_labels()
    order = [5, 2, 3, 0, 1, 4]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", bbox_to_anchor=(.52, .912), ncol=3, frameon=False, columnspacing=2.)
    fig.suptitle("Orbital-only nonlinear conductivity: quantum loop and periodic Boltzmann", y=.975, fontsize=21, weight="bold")
    fig.text(.5, .93, r"Six electric-field directions  |  $g_z=0$, $T=5$ K, $\mu=31.53$ meV  |  raw signed-field data", ha="center", fontsize=12, color="#4e5662")
    finish(fig, output, "full_range",
           r"All panels: symmetric-log vertical axis, linear for $|\sigma|\leq0.7\times10^{-12}$ A m V$^{-2}$.  Full = full dispersion + two periodic resolvents."
           "\n" + r"Moment sign in colored curves follows the supplied WF / stored PRL: $m_z=+(e/\hbar)\lambda k\cos3\theta/[1+(\lambda k^2\cos3\theta/\hbar v_F)^2]$; opposite sign: gray dotted.")

    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.125, top=.80, wspace=.16, hspace=.27)
    weak = abs(B) <= 1.5
    for j, ax in enumerate(axes.flat):
        decorate(ax, (-1.5, 1.5))
        ax.plot(B[weak], analytic["wf_ordinary"][weak, j]/UNIT, color=COLORS["wf_ord"], ls="--", lw=1.45, label="WF-ord: 5 / -30")
        ax.plot(B[weak], analytic["wf_xcn"][weak, j]/UNIT, color=COLORS["wf_xcn"], ls=":", lw=1.8, label="WF-XCN: 6 / -36")
        ax.plot(B[weak], numerical["ordinary_SI"][weak, j]/UNIT, color=COLORS["ordinary"], lw=2., label="Full periodic: ordinary")
        ax.plot(B[weak], numerical["xcn_SI"][weak, j]/UNIT, color=COLORS["xcn"], lw=1.7, ls="-.", label="Full periodic: XCN")
        for sign in (-1, 1):
            m = (sign*kubo["B"] > 0) & (abs(kubo["B"]) <= 1.5)
            ax.plot(kubo["B"][m], kubo["sigma"][m, j]/UNIT, color=COLORS["kubo"], lw=1.15,
                    marker="o", ms=2.9, markeredgewidth=0, label="Kubo raw" if sign == 1 else None, zorder=5)
        m = kubo["is_new"]
        ax.plot(kubo["B"][m], kubo["sigma"][m, j]/UNIT, color=COLORS["kubo"], ls="none", marker="D", ms=4.2,
                markerfacecolor="white", markeredgewidth=.9, label="New ultraweak Kubo points", zorder=6)
        inset = ax.inset_axes([.55, .55, .41, .39])
        inset.set_facecolor("#f8f9fc")
        inz = abs(B) <= .25
        inset.axhline(0, color="#bcc1c9", lw=.5)
        inset.axvline(0, color="#bcc1c9", lw=.5)
        for key, color, style, width in [("wf_ordinary", "wf_ord", "--", 1.), ("wf_xcn", "wf_xcn", ":", 1.1)]:
            inset.plot(B[inz], analytic[key][inz, j]/UNIT, color=COLORS[color], ls=style, lw=width)
        inset.plot(B[inz], numerical["ordinary_SI"][inz, j]/UNIT, color=COLORS["ordinary"], lw=1.2)
        inset.plot(B[inz], numerical["xcn_SI"][inz, j]/UNIT, color=COLORS["xcn"], lw=1., ls="-.")
        for sign in (-1, 1):
            mi = (sign*kubo["B"] > 0) & (abs(kubo["B"]) <= .25)
            inset.plot(kubo["B"][mi], kubo["sigma"][mi, j]/UNIT, color=COLORS["kubo"], lw=.8,
                       marker="D", ms=2.6, markerfacecolor="white", markeredgewidth=.65)
        inset.set_xlim(-.25, .25)
        inset.set_xticks([-.2, 0, .2])
        inset.tick_params(labelsize=8, length=2, pad=1.5)
        inset.set_title(r"$|B|\leq0.25$ T; same units", fontsize=8.5, pad=2)
        ax.set_title(rf"({chr(97+j)})  $\phi={PHI[j]:g}^\circ$", loc="left", y=1.02)
        ax.xaxis.set_major_locator(MultipleLocator(.5))
        if j >= 3:
            ax.set_xlabel(r"Signed field $B_z$ (T)")
        if j % 3 == 0:
            ax.set_ylabel(r"$\sigma_{uuu}^{(2)}$  ($10^{-12}$ A m V$^{-2}$)")
    h, l = axes[0, 0].get_legend_handles_labels()
    order = [4, 5, 2, 3, 0, 1]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", bbox_to_anchor=(.52, .912), ncol=3, frameon=False, columnspacing=2.)
    fig.suptitle("Weak-field structure: odd linear term and even quadratic term", y=.975, fontsize=21, weight="bold")
    fig.text(.5, .93, r"Linear axes  |  $x=eB_z\tau/m_c$, $\tau=\hbar/(2\eta)=0.4603$ ps  |  $\eta=0.715$ meV", ha="center", fontsize=12, color="#4e5662")
    finish(fig, output, "weak_field",
           r"WF-ord $=S_0[5B_z\cos3\phi-30xB_z\sin3\phi]$; WF-XCN uses 6 and $-36$; $S_0=e^4\tau^2\lambda/(16\pi\hbar^4)$."
           "\n" + r"WF: first order in $\lambda$, through $B_z^2$, $T=0$. Full: finite warping and $T=5$ K; differences also include higher powers of $\lambda$.")

    fig, axes = plt.subplots(4, 3, figsize=(19.2, 16.2), sharex=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.09, top=.86, wspace=.18, hspace=.30)
    datasets = [("Kubo raw", COLORS["kubo"], signed_parity(kubo["B"], kubo["sigma"]), 1.45),
                ("Full periodic: ordinary", COLORS["ordinary"], signed_parity(B, numerical["ordinary_SI"]), 1.8),
                ("PRL DOS", COLORS["dos"], signed_parity(prl["B"], prl["dos"]), 1.1)]
    for j in range(6):
        row, col = 2*(j//3), j % 3
        up, down = axes[row, col], axes[row+1, col]
        for ax in (up, down):
            decorate(ax, (0, 10), True)
            ax.xaxis.set_major_locator(MultipleLocator(2))
        for label, color, values, lw in datasets[::-1]:
            b = values["abs_B"]
            up.plot(b, values["positive"][:, j]/UNIT, color=color, lw=lw)
            up.plot(b, values["negative"][:, j]/UNIT, color=color, lw=lw, ls="--", alpha=.85)
            down.plot(b, values["odd"][:, j]/UNIT, color=color, lw=lw)
            down.plot(b, values["even"][:, j]/UNIT, color=color, lw=lw, ls="--", alpha=.85)
        up.set_title(rf"({chr(97+j)})  $\phi={PHI[j]:g}^\circ$: signed branches", loc="left", fontsize=15)
        down.set_title("Odd / even decomposition", loc="left", fontsize=13)
        if col == 0:
            up.set_ylabel(r"$\sigma(\pm|B|)$  ($10^{-12}$ SI)")
            down.set_ylabel(r"$\sigma_{\rm odd/even}$  ($10^{-12}$ SI)")
        if row == 2:
            down.set_xlabel(r"Field magnitude $|B_z|$ (T)")
    handles = [Line2D([], [], color=color, lw=2, label=label) for label, color, _, _ in datasets]
    handles += [Line2D([], [], color="#56606c", lw=1.6, ls="-", label=r"solid: $+|B|$ / odd"),
                Line2D([], [], color="#56606c", lw=1.6, ls="--", label=r"dashed: $-|B|$ / even")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .935), ncol=3, frameon=False, columnspacing=2.)
    fig.suptitle("Positive / negative field and parity at all six angles", y=.98, fontsize=22, weight="bold")
    fig.text(.5, .95, r"$\sigma_{\rm odd}=[\sigma(+|B|)-\sigma(-|B|)]/2$    |    $\sigma_{\rm even}=[\sigma(+|B|)+\sigma(-|B|)]/2$", ha="center", fontsize=13)
    finish(fig, output, "pos_neg_parity",
           r"Each angle has a signed-branch panel and a parity panel; all vertical axes use symmetric log with the same $0.7\times10^{-12}$ SI threshold."
           "\n" + "Parity is derived from independently computed signed fields. Raw Kubo values are never averaged, symmetrized, subtracted, or smoothed for the comparison.")


def numerical_grid():
    return np.unique(np.round(np.r_[np.linspace(-10, 10, 401), np.linspace(-1.5, 1.5, 121),
                                     [-.04, -.03, -.02, -.01, -.008, -.004, -.002, -.001,
                                      .001, .002, .004, .008, .01, .02, .03, .04]], 12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--ntheta", type=int, default=96)
    parser.add_argument("--energy-order", type=int, default=24)
    parser.add_argument("--reuse-full", action="store_true")
    parser.add_argument("--reuse-kubo", action="store_true", help="Reuse cached Kubo rows from data/fig2_dirac_crossover_cache.npz if present.")
    parser.add_argument("--recompute-ultraweak", action="store_true", help="Build/resume independent new Kubo fields before comparison.")
    parser.add_argument("--ultraweak-target-nb", type=float, default=96., help="Basis policy n|B| >= this value in the helper; pointwise convergence still needs checking.")
    parser.add_argument("--ultraweak-workers", type=int, default=4)
    parser.add_argument("--allow-missing-ultraweak", action="store_true", help="Development only; final output requires the extra Kubo points.")
    parser.add_argument("--overwrite-cache", action="store_true", help="Explicitly overwrite bundled data/fig2_dirac_crossover_cache.npz.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    if args.recompute_ultraweak and (ROOT / "orbital_kubo_ultraweak.py").exists():
        subprocess.run([sys.executable, str(ROOT/"orbital_kubo_ultraweak.py"),
                        "--target-nb", str(args.ultraweak_target_nb), "--workers", str(args.ultraweak_workers),
                        "--assemble"], cwd=ROOT, check=True)
    p, prl_meta, prl, raw, extra, kubo = load_inputs(not args.allow_missing_ultraweak, reuse_kubo=args.reuse_kubo)
    B = numerical_grid()
    bundled_cache = ROOT / "data" / f"{STEM}.npz"
    cache = args.output / (f"{STEM}_rebuilt.npz" if (args.output / f"{STEM}.npz") == bundled_cache and bundled_cache.exists() and not args.overwrite_cache else f"{STEM}.npz")
    if args.reuse_full and cache.exists():
        with np.load(cache) as d:
            old_meta = json.loads(str(d["metadata_json"]))
            if not np.array_equal(d["B_semiclassical_T"], B):
                raise ValueError("Cached semiclassical grid differs.")
            if old_meta["full_solver"]["ntheta"] != args.ntheta or old_meta["full_solver"]["energy_order"] != args.energy_order:
                raise ValueError("Cached solver resolution differs.")
            if old_meta["parameters_SI"] != p:
                raise ValueError("Cached physical parameters differ.")
            for dependency in ("solver_boltzmann_periodic.py", "solver_dirac_band_geometry.py"):
                if old_meta.get("source_files_sha256", {}).get(dependency) != sha256(ROOT/dependency):
                    raise ValueError(f"Cached solver dependency changed: {dependency}. Rerun without --reuse-full.")
            numerical = {"ordinary_SI": d["full_ordinary_SI"].copy(), "xcn_SI": d["full_XCN_SI"].copy(),
                         "diagnostics": old_meta["full_solver"].get("diagnostics", {})}
        print("Reusing full periodic-resolvent arrays.", flush=True)
    else:
        from solver_boltzmann_periodic import evaluate
        print(f"Computing full periodic solver: {len(B)} signed fields, {args.ntheta} angular nodes.", flush=True)
        records = []
        for ib, field in enumerate(B):
            records.append(evaluate(float(field), PHI, p, ntheta=args.ntheta,
                                    energy_order=args.energy_order, convention="repository"))
            if (ib+1) % 50 == 0 or ib+1 == len(B):
                print(f"  full periodic solver: {ib+1}/{len(B)} fields", flush=True)
        numerical = {key: np.array([row[key] for row in records]) for key in ("ordinary_SI", "xcn_SI")}
        diag = [r["diagnostics"] for r in records]
        numerical["diagnostics"] = {
            "max_contour_energy_relative_residual": max(d["max_contour_energy_relative_residual"] for d in diag),
            "max_periodic_equation_relative_residual": max(d["max_periodic_equation_relative_residual"] for d in diag),
            "min_XCN_phase_measure": min(d["min_XCN_phase_measure"] for d in diag),
            "min_dimensionless_radial_slope": min(d["min_dimensionless_radial_slope"] for d in diag),
            "energy_nodes_per_field": diag[0]["energy_nodes"],
            "thermal_weight_sum": diag[0]["thermal_weight_sum"],
            "independently_evaluated_signed_fields": len(B),
            "higher_order_wavepacket_terms_included": False}
    for name in ("ordinary_SI", "xcn_SI"):
        if np.asarray(numerical[name]).shape != (len(B), 6) or not np.all(np.isfinite(numerical[name])):
            raise ValueError(f"Invalid full solver array: {name}")
    analytic = analytical_models(B, p)
    metrics = build_metrics(p, B, numerical, prl, kubo, analytic)
    files = ["multi_angle_raw_exact_loop.npz", "semiclassical_prl_multi_angle.npz",
             "orbital_kubo_ultraweak.npz", "orbital_kubo_ultraweak.json",
             "orbital_boltzmann_validation.json",
             "solver_boltzmann_periodic.py", "compute_fig2_dirac_crossover.py", "solver_dirac_band_geometry.py"]
    full_diag = numerical.get("diagnostics", {})
    validation_path = ROOT / "orbital_boltzmann_validation.json"
    validation = json.loads(validation_path.read_text()) if validation_path.exists() else None
    metadata = {
        "purpose": "Orbital-only signed-field comparison at six electric-field projection angles; no Hall-tensor inversion.",
        "units": "A m / V^2, single-surface sheet coefficient", "current_definition": "j_u^(2)=sigma_uuu^(2) E_u^2; no AC factor 1/2",
        "g_z": 0, "orbital_moment_enabled": True, "phi_deg": PHI.tolist(),
        "parameters_SI": p, "ensemble": "fixed mu and T", "S0_SI_per_T": analytic["S0"],
        "omega_c_tau_per_T": float(E*p["tau"]/p["mc"]),
        "cyclotron_mass_conventions": {
            "weak_field_benchmark_mc_mu_over_vF2_kg": p["mc"],
            "full_warped_zero_field_area_mass_kg": prl["mc_B0_kg"],
            "local_dynamics": "The full solver uses the contour-local rate proportional to (partial epsilon/partial k)/k, and D^-1 in XCN. It does not replace this by either scalar reference mass.",
            "displayed_x": "x=eBtau/(mu/vF^2) belongs to the analytical weak-warping benchmark."},
        "warping_parameter_lambda_kF2_over_hbar_vF": float(p["lambda_Jm3"]*p["k0"]**3/p["mu_J"]),
        "sign_convention": {
            "e": "positive elementary charge; electron charge=-e",
            "main_comparison": "Repository convention m_z=+(e/hbar) lambda k cos(3theta)/[1+(lambda k^2 cos(3theta)/(hbar vF))^2], epsilon=epsilon0-m_z B.",
            "reason": "The requested WF coefficients +5/-30 and +6/-36, the derivation, and the unchanged stored PRL engine use this positive-m convention.",
            "sign_branch_note": "Opposite-sign orbital-moment test branch retained separately for diagnostic comparison.",
            "literal_negative_m_ordinary": "At fixed Berry-free ordinary dynamics, reversing the moment is equivalent to k inversion of the full dispersion, hence sigma changes sign exactly. full_literal_negative_m_ordinary_SI=-full_ordinary_SI.",
            "literal_negative_m_XCN": "Reversing only m while preserving the Hamiltonian Berry curvature gives weak coefficients -4/+24, not -6/+36. Only this weak benchmark is stored; it is not called a consistent wavepacket Hamiltonian.",
            "coordinate_axes": "Existing engine kx/ky, phi is direction of applied E and projection of j; no crystal-axis relabeling."},
        "full_solver": {"module": "solver_boltzmann_periodic.py", "ntheta": args.ntheta,
                        "energy_order": args.energy_order, "temperature_K": p["T"],
                        "method": "Full warped dispersion, orbital energy shift, energy-shell angular Fourier collocation; two periodic resolvents evaluated through an adjoint identity and analytic energy derivatives.",
                        "meaning_of_full": "All orders in classical Lorentz advection and finite warping of the specified semiclassical dispersion; no Landau quantization. Semiclassical validity is not guaranteed at every plotted high field.",
                        "ordinary": "Ordinary Lorentz dynamics plus orbital-moment energy shift.",
                        "XCN": "Consistent Berry phase-space D=1+(e/hbar)B Omega and orbital-moment energy; longitudinal anomalous velocity projects to zero.",
                        "diagnostics": full_diag},
        "full_solver_independent_validation": validation,
        "leading_lambda_all_field": {
            "scope": "Separate T=0 O(lambda) solution, exact in x=eBtau/mc; not the full-dispersion numerical result.",
            "ordinary_formula": "S0 B [5(1+15x^2+20x^4)cos(3phi)-10x(3+22x^2+16x^4)sin(3phi)]/[(1+x^2)^2(1+4x^2)^2]",
            "XCN_formula": "6/5 times the preceding ordinary O(lambda) expression",
            "operator_origin": "Two periodic inverses (1+x partial_theta)^-1 and their energy derivatives. Relevant m=1,2 denominators; not an imposed m=3 envelope.",
            "limitation": "lambda*kF^2/(hbar*vF) is about 0.203 here: higher warping orders substantially change even the B->0 slope."},
        "weak_field_benchmarks": {"ordinary": "S0[5B cos(3phi)-30xB sin(3phi)]", "XCN": "S0[6B cos(3phi)-36xB sin(3phi)]",
                                  "scope": "O(lambda), T=0 and |x|<<1; not a fit to Kubo."},
        "Kubo": {"original_points": int(len(raw["B"])), "new_ultraweak_points": int(len(extra["B"])),
                 "total_points": int(len(kubo["B"])), "original_components_axis": "[signed B, total/S_surf/S_Rres, phi]",
                 "original_numerics": {"ne": raw["ne"], "nm": raw["nm"],
                                       "basis_n_min_max": [int(raw["n"].min()), int(raw["n"].max())]},
                 "ultraweak_numerics": {"ne": extra["ne"], "nm": extra["nm"],
                                         "B_T": extra["B"].tolist(), "n_by_B": extra["n"].tolist()},
                 "preservation": "All original 548 field rows and their three components are preserved bit-for-bit in original_* arrays and the merged arrays. No background subtraction, smoothing, rescaling, sign reconstruction, or replacement by angular harmonics.",
                 "accuracy_scope": "The existing 'exact loop' is exact evaluation in its finite truncated basis, not a global basis-convergence guarantee. Ultraweak convergence evidence is in orbital_kubo_ultraweak.json.",
                 "broadening": "Kubo uses Lorentzian eta; stored PRL DOS uses Gaussian Gamma=eta. Equal numerical energy widths do not mean identical spectral line shapes."},
        "PRL": {"source_case_index": 1, "g_z": 0., "orb": 1,
                "arrays": "sigma2_dos_SI[1] and sigma2_smooth_SI[1], copied unchanged",
                "scope": "DOS-multiplied zero-Lorentz band kernel; it is not a solution of the full collision/advection equation.",
                "source_DOI": prl_meta.get("source_doi"), "smooth_meaning": "Same full warped band and finite-T quadrature with DOS ratio=1; no Lorentz force.",
                "no_large_JSON_arrays": "The original multi-million-element DOS/LL arrays remain only in their source NPZ; this JSON contains metadata and compact metrics."},
        "array_axes": {"all_sigma_arrays": "[signed field on the named grid, phi_deg]",
                       "Kubo_components_SI": "[B_Kubo_T, total/S_surf/S_Rres, phi_deg]",
                       "full_and_analytic": "B_semiclassical_T",
                       "PRL": "B_PRL_T", "parity": "[positive abs_B on model-specific grid, phi_deg]"},
        "plots": {"all_legends_frameon": False, "full_range": "2x3, B in [-10,10] T, symmetric-log y",
                  "weak_field": "2x3, B in [-1.5,1.5] T, common linear y", "pos_neg_parity": "4x3: each angle has signed +/- and odd/even panels, symmetric-log y",
                  "symlog_linear_threshold_SI": SYMLIN*UNIT, "displayed_unit_SI": UNIT},
        "metrics": metrics,
        "metric_sampling": "RMS, RMSE and correlation use the explicitly stored discrete samples with equal sample weights; they are not uniform-field integrals on an irregular Kubo grid.",
        "correlation_scope": "Pearson correlation compares the raw total response; it is not evidence of matched quantum-oscillation phase. No oscillatory-background separation is performed.",
        "source_files_sha256": {name: sha256(ROOT/name) for name in files if (ROOT/name).exists()},
        "references": ["https://doi.org/10.1103/bx8j-zk47", "https://doi.org/10.1103/RevModPhys.82.1959"],
        "software": {"Python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "runtime_seconds_before_plotting": time.time()-start}
    arrays = {"phi_deg": PHI, "B_semiclassical_T": B,
              "full_ordinary_SI": numerical["ordinary_SI"], "full_XCN_SI": numerical["xcn_SI"],
              "full_literal_negative_m_ordinary_SI": -numerical["ordinary_SI"],
              "O_lambda_all_x_ordinary_T0_SI": analytic["ordinary"],
              "O_lambda_all_x_XCN_T0_SI": analytic["xcn"],
              "WF_ordinary_SI": analytic["wf_ordinary"], "WF_XCN_SI": analytic["wf_xcn"],
              "WF_literal_negative_m_ordinary_SI": analytic["wf_literal_negative_m_ordinary"],
              "WF_literal_negative_m_XCN_fixed_Berry_SI": analytic["wf_literal_negative_m_xcn_fixed_berry"],
              "x_omega_c_tau": analytic["x"],
              "B_PRL_T": prl["B"], "PRL_DOS_SI": prl["dos"], "PRL_smooth_SI": prl["smooth"],
              "B_Kubo_T": kubo["B"], "Kubo_components_SI": kubo["components"],
              "Kubo_total_SI": kubo["sigma"], "Kubo_n_by_B": kubo["n"], "Kubo_is_new_ultraweak": kubo["is_new"],
              "original_Kubo_B_T": raw["B"], "original_Kubo_components_SI": raw["components"],
              "original_Kubo_n_by_B": raw["n"],
              "metadata_json": json.dumps(metadata, ensure_ascii=False, allow_nan=False)}
    for prefix, b, val in [("Kubo", kubo["B"], kubo["sigma"]),
                           ("full_ordinary", B, numerical["ordinary_SI"]),
                           ("full_XCN", B, numerical["xcn_SI"]),
                           ("PRL_DOS", prl["B"], prl["dos"]), ("PRL_smooth", prl["B"], prl["smooth"])]:
        parity = signed_parity(b, val)
        for suffix, arr in parity.items():
            arrays[f"{prefix}_{suffix}_SI" if suffix != "abs_B" else f"{prefix}_abs_B_T"] = arr
    np.savez_compressed(cache, **arrays)
    (args.output / f"{STEM}.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    make_plots(args.output, B, numerical, prl, kubo, analytic)
    print(json.dumps({"status": "complete", "Kubo_rows": len(kubo["B"]), "semiclassical_rows": len(B),
                      "elapsed_seconds": round(time.time()-start, 2), "output": str(args.output/STEM)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
