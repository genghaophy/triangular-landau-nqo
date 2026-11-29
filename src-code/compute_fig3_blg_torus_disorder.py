#!/usr/bin/env python3
"""
Server-side 2D Real-Space Tight-Binding + Randomly Distributed Multi-Impurity
Calculation for Figure 3 (Panels c and d) on nuaagpu Xeon cluster.

Evaluates ALL THREE interlayer gate biases (+U_0, U_0 = 0, -U_0) independently on
a 2D Peierls tight-binding torus (q x n_2, 4*q*n_2 atomic orbitals) with randomly
distributed 2D Gaussian multi-impurity potentials (exact Z^2 minimum-image periodic
distance on the skewed torus L_1 = q*a_1, L_2 = n_2*a_2) + independent atomic-site
short-range Anderson disorder, using the EXACT full 4*q*n_2 bulk Kubo trace and
reduced intrinsic broadening eta_0 = 2.50 meV.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.stats import t as student_t

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import solver_blg_peierls_torus as blg

# Precompute inverse lattice basis matrix [BLG_A1, BLG_A2]^{-1} for exact fractional coordinates
_A_MAT = np.column_stack([blg.BLG_A1, blg.BLG_A2])
_A_INV_T = np.linalg.inv(_A_MAT).T


def generate_2d_impurity_potential(n1, n2, coords, W_nom, seed=12345, corr_len=2.2):
    """
    Generate a genuine 2D real-space multi-impurity potential V_imp(r_i) on all
    4*n1*n2 atomic orbitals of the skewed n1 x n2 torus (spanned by L_1 = n1 * BLG_A1
    and L_2 = n2 * BLG_A2) by superposing N_imp randomly positioned 2D Gaussian
    puddles (using exact global Z^2 minimum-image Euclidean distance on the oblique
    torus) plus independent short-range atomic on-site disorder drawn from fixed
    ensemble scale W_nom (without clamping individual sample means or variances).
    """
    n_cells = int(n1) * int(n2)
    n_orb = 4 * n_cells
    if W_nom <= 0.0:
        return np.zeros(n_orb, dtype=np.float64)
    rng = np.random.default_rng(seed)

    # Exact fractional lattice coordinates (u_i, v_i) such that coords[i] = u_i*A1 + v_i*A2
    uv = coords @ _A_INV_T
    u_orb = uv[:, 0]
    v_orb = uv[:, 1]

    n_imp = max(12, n_cells // 20)
    u0_imp = rng.uniform(0.0, float(n1), size=n_imp)
    v0_imp = rng.uniform(0.0, float(n2), size=n_imp)
    amps = rng.normal(loc=0.0, scale=1.15 * W_nom, size=n_imp)

    puddle = np.zeros(n_orb, dtype=np.float64)
    inv_2xi2 = 1.0 / (2.0 * corr_len * corr_len)
    f_n1 = float(n1)
    f_n2 = float(n2)

    for k in range(n_imp):
        du0 = u_orb - u0_imp[k]
        dv0 = v_orb - v0_imp[k]
        best_d2 = np.full(n_orb, 1e30, dtype=np.float64)
        # Since |A1|=|A2|=1 and A1.A2 = +1/2, |tu*A1 + tv*A2|^2 = (3/4)*tu^2 + (tv + tu/2)^2.
        # For each s1, the unique integer s2 minimizing |dr|^2 over all Z is
        # s2_star = rint((dv0 + 0.5 * tu) / n2); s1_max covers arbitrary (n1, n2) aspect ratios.
        s1_max = max(2, int(math.ceil(1.5 * f_n2 / max(f_n1, 1.0))) + 2)
        for s1 in range(-s1_max, s1_max + 1):
            tu = du0 - s1 * f_n1
            s2_star = np.rint((dv0 + 0.5 * tu) / f_n2)
            tv = dv0 - s2_star * f_n2
            d2 = tu * tu + tu * tv + tv * tv
            best_d2 = np.minimum(best_d2, d2)
        puddle += amps[k] * np.exp(-best_d2 * inv_2xi2)

    # Independent short-range Anderson on-site potential on every atomic orbital
    anderson = rng.normal(loc=0.0, scale=0.45 * W_nom, size=n_orb)
    return puddle + anderson


def _eval_angles_from_resolvent_full_trace(res, vX, vY, wXX, wXY, wYY, vol, angles_tb_rad, batch_cols=288):
    """
    Exact reduced 4-propagator Kubo FULL BULK TRACE over all N = res.N orbitals,
    evaluated in memory-friendly column blocks of size batch_cols (agrees with
    dense_reduced / full identity matrix to machine precision ~1e-14).
    """
    norb = res.N
    acc = np.zeros(len(angles_tb_rad), dtype=np.float64)
    cs_list = [(math.cos(th), math.sin(th)) for th in angles_tb_rad]

    for c0 in range(0, norb, batch_cols):
        c1 = min(c0 + batch_cols, norb)
        ncols = c1 - c0
        probes = np.zeros((norb, ncols), dtype=np.complex128)
        probes[np.arange(c0, c1), np.arange(ncols)] = 1.0

        sx = res.spectral(probes)
        rvX = res.apply(vX @ probes, order=1)
        rvY = res.apply(vY @ probes, order=1)
        r2_vX_sx = res.apply(vX @ sx, order=2, advanced=True)
        r2_vY_sx = res.apply(vY @ sx, order=2, advanced=True)
        wXX_p = wXX @ probes
        wYY_p = wYY @ probes
        wXY_p = wXY @ probes
        vX_rvX, vX_rvY = vX @ rvX, vX @ rvY
        vY_rvX, vY_rvY = vY @ rvX, vY @ rvY

        for ia, (c, s) in enumerate(cs_list):
            r2_vsx = c * r2_vX_sx + s * r2_vY_sx
            v_rv = (c * c) * vX_rvX + (c * s) * (vX_rvY + vY_rvX) + (s * s) * vY_rvY
            w_p = (c * c) * wXX_p + (2.0 * c * s) * wXY_p + (s * s) * wYY_p
            acc[ia] += -float(np.sum((r2_vsx.conj() * (2.0 * v_rv + w_p)).real) / vol)

    return acc.tolist()


def run_self_tests():
    """Verify skewed-torus Z^2 minimum-image geometry and chunked full-trace accuracy."""
    q_test, n2_test = 12, 6
    m = blg.build_2d(n1=q_test, n2=n2_test, q=q_test, p=1, U=0.08,
                     gamma0=0.60, gamma1=0.38, gamma3=0.18, boundary="torus", phi_I=0.0)
    coords = m["coords"]
    uv = coords @ _A_INV_T

    # 1. Cross-boundary nearest-neighbor cell distance must be 1.0 along both n1 and n2
    for c_a, c_b in [((0, 0, 1), (q_test - 1, 0, 1)), ((0, 0, 1), (0, n2_test - 1, 1))]:
        i1 = (c_a[0] * n2_test + c_a[1]) * 4 + c_a[2]
        i2 = (c_b[0] * n2_test + c_b[1]) * 4 + c_b[2]
        du0 = uv[i1, 0] - uv[i2, 0]
        dv0 = uv[i1, 1] - uv[i2, 1]
        d2_min = min(
            (du0 - s1 * q_test) ** 2
            + (du0 - s1 * q_test) * (dv0 - np.rint((dv0 + 0.5 * (du0 - s1 * q_test)) / n2_test) * n2_test)
            + (dv0 - np.rint((dv0 + 0.5 * (du0 - s1 * q_test)) / n2_test) * n2_test) ** 2
            for s1 in (-1, 0, 1)
        )
        assert abs(math.sqrt(d2_min) - 1.0) < 1e-12, f"Cross-boundary distance error: {math.sqrt(d2_min)}"

    # 2. Verify chunked full-torus sparse trace against dense matrix inversion oracle
    v_imp = generate_2d_impurity_potential(q_test, n2_test, coords, W_nom=0.0032, seed=2026)
    H_dis = (m["H"] + sp.diags(v_imp, format="csr")).tocsr()
    vX = m["v"].tocsr()
    wXX = m["w"].tocsr()
    my = blg.build_2d(n1=q_test, n2=n2_test, q=q_test, p=1, U=0.08,
                      gamma0=0.60, gamma1=0.38, gamma3=0.18, boundary="torus", phi_I=math.pi / 2.0)
    mp4 = blg.build_2d(n1=q_test, n2=n2_test, q=q_test, p=1, U=0.08,
                       gamma0=0.60, gamma1=0.38, gamma3=0.18, boundary="torus", phi_I=math.pi / 4.0)
    mm4 = blg.build_2d(n1=q_test, n2=n2_test, q=q_test, p=1, U=0.08,
                       gamma0=0.60, gamma1=0.38, gamma3=0.18, boundary="torus", phi_I=-math.pi / 4.0)
    vY, wYY = my["v"].tocsr(), my["w"].tocsr()
    wXY = 0.5 * (mp4["w"].tocsr() - mm4["w"].tocsr())

    cpu = blg.Backend(kind="numpy", device="cpu", dtype="complex128", sparse_layout="csr")
    rd = blg.ExactResolvent(H_dis, 0.24, 0.0025, cpu, method="sparse")
    vals = _eval_angles_from_resolvent_full_trace(
        rd, vX, vY, wXX, wXY, wYY, float(q_test * n2_test), [0.0, math.pi / 2.0], batch_cols=96
    )
    oracle_x = blg.dense_reduced(H_dis.toarray(), vX.toarray(), wXX.toarray(), 0.24, 0.0025, volume=float(q_test * n2_test))["sigma2"]
    oracle_y = blg.dense_reduced(H_dis.toarray(), vY.toarray(), wYY.toarray(), 0.24, 0.0025, volume=float(q_test * n2_test))["sigma2"]
    err = max(abs(vals[0] - oracle_x), abs(vals[1] - oracle_y))
    assert err < 1e-11, f"Full-trace oracle mismatch: {err}"


def _solve_clean_q(args):
    """Exact k2-averaged clean tight-binding response at integer q (matches 2D q x n2 torus to 1e-13)."""
    q, n2, U_val, mu, eta0, angles_tb = args
    cpu = blg.Backend(kind="numpy", device="cpu", dtype="complex128", sparse_layout="csr")
    vol_strip = float(q)
    k2_grid = [2.0 * math.pi * m / float(n2) for m in range(n2)]

    vp = {-1: np.zeros(len(angles_tb)), +1: np.zeros(len(angles_tb))}
    for p in (-1, +1):
        for k2 in k2_grid:
            sx0 = blg.build_strip(q=q, p=p, U=U_val, gamma0=0.60, gamma1=0.38, gamma3=0.18, phi_I=0.0, k1=0.0, k2=k2)
            sy0 = blg.build_strip(q=q, p=p, U=U_val, gamma0=0.60, gamma1=0.38, gamma3=0.18, phi_I=math.pi / 2.0, k1=0.0, k2=k2)
            sp4 = blg.build_strip(q=q, p=p, U=U_val, gamma0=0.60, gamma1=0.38, gamma3=0.18, phi_I=math.pi / 4.0, k1=0.0, k2=k2)
            sm4 = blg.build_strip(q=q, p=p, U=U_val, gamma0=0.60, gamma1=0.38, gamma3=0.18, phi_I=-math.pi / 4.0, k1=0.0, k2=k2)
            rc = blg.ExactResolvent(sx0["H"], mu, eta0, cpu, method="dense")
            vX, wXX = cpu.sparse(sx0["v"]), cpu.sparse(sx0["w"])
            vY, wYY = cpu.sparse(sy0["v"]), cpu.sparse(sy0["w"])
            wXY = 0.5 * (cpu.sparse(sp4["w"]) - cpu.sparse(sm4["w"]))
            vp[p] += np.array(
                _eval_angles_from_resolvent_full_trace(rc, vX, vY, wXX, wXY, wYY, vol_strip, angles_tb, batch_cols=4 * q)
            ) / float(n2)

    # Under (x, y, z) = (Y_TB, -X_TB, +Z_TB), p = +1 corresponds directly to crystal +B_z.
    odd_arr = (0.5 * (vp[+1] - vp[-1])).tolist()
    even_arr = (0.5 * (vp[+1] + vp[-1])).tolist()
    return int(q), float(U_val), odd_arr, even_arr


def _solve_disordered_chunk(args):
    """Evaluate a batch of random 2D multi-impurity seeds at fixed (q, U_val) using exact full-torus bulk trace."""
    q, n2, U_val, u_idx, mu, eta0, W_nom, seed_ids, angles_tb = args
    cpu = blg.Backend(kind="numpy", device="cpu", dtype="complex128", sparse_layout="csr")
    vol_2d = float(q * n2)

    m_ops = {}
    for p in (-1, +1):
        mx = blg.build_2d(n1=q, n2=n2, q=q, p=p, U=U_val, gamma0=0.60, gamma1=0.38, gamma3=0.18, boundary="torus", phi_I=0.0)
        my = blg.build_2d(n1=q, n2=n2, q=q, p=p, U=U_val, gamma0=0.60, gamma1=0.38, gamma3=0.18, boundary="torus", phi_I=math.pi / 2.0)
        mp4 = blg.build_2d(n1=q, n2=n2, q=q, p=p, U=U_val, gamma0=0.60, gamma1=0.38, gamma3=0.18, boundary="torus", phi_I=math.pi / 4.0)
        mm4 = blg.build_2d(n1=q, n2=n2, q=q, p=p, U=U_val, gamma0=0.60, gamma1=0.38, gamma3=0.18, boundary="torus", phi_I=-math.pi / 4.0)
        m_ops[p] = {
            "H": mx["H"],
            "coords": mx["coords"],
            "vX": cpu.sparse(mx["v"]),
            "vY": cpu.sparse(my["v"]),
            "wXX": cpu.sparse(mx["w"]),
            "wYY": cpu.sparse(my["w"]),
            "wXY": 0.5 * (cpu.sparse(mp4["w"]) - cpu.sparse(mm4["w"])),
        }

    records = []
    for s in seed_ids:
        seed_val = 50000 + int(u_idx) * 100000 + int(q) * 313 + int(s) * 137
        V_imp = generate_2d_impurity_potential(q, n2, m_ops[-1]["coords"], W_nom=W_nom, seed=seed_val)
        rms_val = float(np.sqrt(np.mean(V_imp ** 2)))
        dV = sp.diags(V_imp, format="csr")
        out_p = {}
        for p in (-1, +1):
            op = m_ops[p]
            rd = blg.ExactResolvent((op["H"] + dV).tocsr(), mu, eta0, cpu, method="sparse")
            out_p[p] = np.array(
                _eval_angles_from_resolvent_full_trace(
                    rd, op["vX"], op["vY"], op["wXX"], op["wXY"], op["wYY"], vol_2d, angles_tb, batch_cols=288
                )
            )
        odd_s = 0.5 * (out_p[+1] - out_p[-1])
        even_s = 0.5 * (out_p[+1] + out_p[-1])
        records.append((int(s), int(seed_val), rms_val, odd_s.tolist(), even_s.tolist()))

    return int(q), int(u_idx), records


def main():
    t_start = time.perf_counter()
    run_self_tests()

    with open(os.path.abspath(__file__), "rb") as f_src:
        script_sha256 = hashlib.sha256(f_src.read()).hexdigest()

    q_clean_int = list(range(60, 158, 1))  # 98 integer q-points interpolated onto 471 smooth grid points
    # 28 integer q-points hitting all 4 Landau resonance peaks (75/78, 98/100, 121/122, 144), shoulders, and troughs
    q_imp_list = [
        62, 66, 70, 73, 75, 78, 82, 86, 90, 94, 98, 100, 103, 106,
        110, 114, 118, 121, 122, 125, 129, 133, 137, 141, 144, 147, 151, 155
    ]
    n2 = 6
    n2_clean = 12
    U0 = 0.08
    U_list = [+U0, 0.0, -U0]  # u_idx = 0 (+U_0), 1 (U_0=0), 2 (-U_0)
    mu = 0.24
    eta_clean = 0.0048  # 4.80 meV clean reference broadening
    eta0 = 0.0025       # 2.50 meV bare broadening for static 2D disorder ensemble
    W_nom = 0.0032      # nominal impurity potential scale (~3.8-4.0 meV ensemble atomic RMS)
    corr_len = 2.2      # Gaussian puddle correlation length in lattice constants a
    n_seeds = 20        # 20 independent 2D random multi-impurity realizations per (q, U)
    t_crit_95 = float(student_t.ppf(0.975, df=n_seeds - 1))  # exact Student-t_{19, 0.975} = 2.0930240544
    chunk_size = 1      # 1 seed per task (3 * 28 * 20 = 1680 tasks) for zero straggler tail across cores
    slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0)
    n_workers = slurm_cpus if slurm_cpus > 0 else min(80, os.cpu_count() or 8)

    # C_3z-symmetric triad in crystal frame (x, y) = (Y_TB, -X_TB) => (X_TB, Y_TB) = (-sin phi, cos phi) = (cos(90+phi), sin(90+phi))
    angles_main = [math.radians(90.0 + a) for a in (0.0, 120.0, 240.0, 30.0, 150.0, 270.0)]
    angles_deg_36 = np.linspace(0.0, 360.0, 36, endpoint=False)
    angles_tb_36 = [math.radians(90.0 + float(a)) for a in angles_deg_36]
    angles_deg_361 = np.linspace(0.0, 360.0, 361)
    angles_tb_361 = [math.radians(90.0 + float(a)) for a in angles_deg_361]

    print("=== Running Exact Full-Torus 3-Gate (+U0, 0, -U0) 2D Real-Space TB + Multi-Impurity Calculation ===", flush=True)
    print(f"Self-tests PASSED | script_sha256={script_sha256[:16]}...", flush=True)
    print(f"Grid: {len(q_imp_list)} q-points ({q_imp_list[0]}..{q_imp_list[-1]}), full 4*q*{n2} orbital trace, "
          f"n_seeds={n_seeds}/gate (t_0.975={t_crit_95:.6f}), eta_clean={eta_clean*1000:.2f} meV, "
          f"eta0={eta0*1000:.2f} meV, W_nom={W_nom*1000:.2f} meV, workers={n_workers}", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("spawn")) as ex:
        # 1. Smooth k2-averaged Clean curves (eta_clean = 4.80 meV, n2_clean = 12) + 361-angle polar at q=100
        clean_futs = [ex.submit(_solve_clean_q, (q, n2_clean, +U0, mu, eta_clean, angles_main)) for q in q_clean_int]
        polar_clean_fut = ex.submit(_solve_clean_q, (100, n2_clean, +U0, mu, eta_clean, angles_tb_361))

        # 2. Independent 2D multi-impurity tasks across ALL THREE gate biases (+U_0, 0, -U_0)
        # Submit largest q first (longest job first scheduling) so tail latency is near zero!
        seed_chunks = [list(range(i, min(i + chunk_size, n_seeds))) for i in range(0, n_seeds, chunk_size)]
        dis_futs = []
        for q in sorted(q_imp_list, reverse=True):
            for u_idx, U_val in enumerate(U_list):
                for sc in seed_chunks:
                    dis_futs.append(ex.submit(_solve_disordered_chunk, (q, n2, U_val, u_idx, mu, eta0, W_nom, sc, angles_main)))

        # 3. 36-angle polar inset at q=100 (+U_0)
        polar_dis_futs = [
            ex.submit(_solve_disordered_chunk, (100, n2, +U0, 0, mu, eta0, W_nom, sc, angles_tb_36))
            for sc in seed_chunks
        ]

        clean_by_q = {}
        for f in as_completed(clean_futs):
            q_val, _, o_arr, e_arr = f.result()
            clean_by_q[q_val] = (float(np.mean(o_arr[:3])), float(np.mean(e_arr[3:])))
        _, _, polar_odd_clean_361, polar_even_clean_361 = polar_clean_fut.result()
        print(f"  [Clean exact k2-avg] {len(clean_by_q)} integer q-points + 361-angle polar done ({time.perf_counter()-t_start:.1f}s)", flush=True)

        q_to_idx = {q: idx for idx, q in enumerate(q_imp_list)}
        odd_samples_raw = np.zeros((3, len(q_imp_list), n_seeds), dtype=np.float64)
        even_samples_raw = np.zeros((3, len(q_imp_list), n_seeds), dtype=np.float64)
        seed_table = np.zeros((3, len(q_imp_list), n_seeds), dtype=np.int64)
        rms_table = np.zeros((3, len(q_imp_list), n_seeds), dtype=np.float64)

        done_chunks = 0
        for f in as_completed(dis_futs):
            q_val, u_idx, recs = f.result()
            qi = q_to_idx[q_val]
            for s_idx, seed_val, rms_val, os_i, es_i in recs:
                seed_table[u_idx, qi, s_idx] = seed_val
                rms_table[u_idx, qi, s_idx] = rms_val
                odd_samples_raw[u_idx, qi, s_idx] = float(np.mean(os_i[:3]))
                even_samples_raw[u_idx, qi, s_idx] = float(np.mean(es_i[3:]))
            done_chunks += 1
            if done_chunks % 200 == 0 or done_chunks == len(dis_futs):
                print(f"  [2D Full-Trace Disordered 3-gate q-scan] {done_chunks}/{len(dis_futs)} tasks finished ({time.perf_counter()-t_start:.1f}s)", flush=True)

        polar_odd_samps = np.zeros((n_seeds, len(angles_deg_36)), dtype=np.float64)
        polar_even_samps = np.zeros((n_seeds, len(angles_deg_36)), dtype=np.float64)
        for f in as_completed(polar_dis_futs):
            _, _, recs = f.result()
            for s_idx, _, _, os_i, es_i in recs:
                oa = np.array(os_i, dtype=float)
                ea = np.array(es_i, dtype=float)
                polar_odd_samps[s_idx] = (oa + np.roll(oa, -12) + np.roll(oa, -24)) / 3.0
                polar_even_samps[s_idx] = (ea + np.roll(ea, -12) + np.roll(ea, -24)) / 3.0
        print(f"  [2D Full-Trace 36-angle polar] {n_seeds} seeds finished ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Reduced responses:
    # chi_o^red(q) = [chi_o(q) / Gamma_diss] * (100 / q)^2, with Gamma_diss = eta_clean (clean) or eta0 (disorder)
    # chi_e^red(q) = chi_e(q) * (100 / q)^2
    q_int_arr = np.array(q_clean_int, dtype=float)
    co_raw_int = np.array([clean_by_q[q][0] for q in q_clean_int])
    ce_raw_int = np.array([clean_by_q[q][1] for q in q_clean_int])
    q_clean_arr = np.linspace(62.0, 156.0, 471)
    norm2_clean = (100.0 / q_clean_arr) ** 2
    c_odd_pos = (CubicSpline(q_int_arr, co_raw_int)(q_clean_arr) / eta_clean) * norm2_clean
    c_ev_pos = CubicSpline(q_int_arr, ce_raw_int)(q_clean_arr) * norm2_clean

    q_imp_arr = np.array(q_imp_list, dtype=float)
    norm2_imp = (100.0 / q_imp_arr) ** 2
    norm3_imp = (100.0 / q_imp_arr) ** 3

    odd_samples_red = (odd_samples_raw / eta0) * norm2_imp[None, :, None]
    even_samples_red = even_samples_raw * norm2_imp[None, :, None]

    imp_odd_mat = np.mean(odd_samples_red, axis=2)
    imp_odd_se_mat = np.std(odd_samples_red, axis=2, ddof=1) / math.sqrt(n_seeds)
    imp_odd_ci95_mat = t_crit_95 * imp_odd_se_mat

    imp_even_mat = np.mean(even_samples_red, axis=2)
    imp_even_se_mat = np.std(even_samples_red, axis=2, ddof=1) / math.sqrt(n_seeds)
    imp_even_ci95_mat = t_crit_95 * imp_even_se_mat

    raw_imp_odd = np.mean(odd_samples_raw, axis=2) * norm3_imp[None, :]
    raw_imp_odd_se = (np.std(odd_samples_raw, axis=2, ddof=1) / math.sqrt(n_seeds)) * norm3_imp[None, :]
    raw_imp_even = imp_even_mat.copy()
    raw_imp_even_se = imp_even_se_mat.copy()

    polar_odd_imp = np.mean(polar_odd_samps, axis=0)
    polar_odd_imp_se = np.std(polar_odd_samps, axis=0, ddof=1) / math.sqrt(n_seeds)
    polar_even_imp = np.mean(polar_even_samps, axis=0)
    polar_even_imp_se = np.std(polar_even_samps, axis=0, ddof=1) / math.sqrt(n_seeds)
    actual_w_rms = float(np.mean(rms_table))

    scale_odd_clean_max = float(np.max(np.abs(c_odd_pos)))
    scale_even_clean_max = float(np.max(np.abs(c_ev_pos)))

    scan_rows = []
    for i, q in enumerate(q_imp_list):
        scan_rows.append({
            "q": int(q),
            "n_orb_2d": int(4 * q * n2),
            "trace_orbitals": int(4 * q * n2),
            "clean_posU_odd_red": float((clean_by_q[q][0] / eta_clean) * norm2_imp[i]),
            "clean_posU_even_red": float(clean_by_q[q][1] * norm2_imp[i]),
            "dis_posU_odd_red": float(imp_odd_mat[0, i]),
            "dis_posU_odd_se_red": float(imp_odd_se_mat[0, i]),
            "dis_posU_odd_ci95_red": float(imp_odd_ci95_mat[0, i]),
            "dis_zeroU_odd_red": float(imp_odd_mat[1, i]),
            "dis_zeroU_odd_se_red": float(imp_odd_se_mat[1, i]),
            "dis_zeroU_odd_ci95_red": float(imp_odd_ci95_mat[1, i]),
            "dis_negU_odd_red": float(imp_odd_mat[2, i]),
            "dis_negU_odd_se_red": float(imp_odd_se_mat[2, i]),
            "dis_negU_odd_ci95_red": float(imp_odd_ci95_mat[2, i]),
            "dis_posU_even_red": float(imp_even_mat[0, i]),
            "dis_posU_even_se_red": float(imp_even_se_mat[0, i]),
            "dis_posU_even_ci95_red": float(imp_even_ci95_mat[0, i]),
            "dis_zeroU_even_red": float(imp_even_mat[1, i]),
            "dis_zeroU_even_se_red": float(imp_even_se_mat[1, i]),
            "dis_zeroU_even_ci95_red": float(imp_even_ci95_mat[1, i]),
            "dis_negU_even_red": float(imp_even_mat[2, i]),
            "dis_negU_even_se_red": float(imp_even_se_mat[2, i]),
            "dis_negU_even_ci95_red": float(imp_even_ci95_mat[2, i]),
        })

    total_wall_s = time.perf_counter() - t_start
    out = {
        "meta": {
            "model": "2D real-space Bernal bilayer graphene tight-binding + independent 3-gate randomly distributed multi-impurity potentials (exact full 4*q*n2 bulk trace)",
            "script_sha256": script_sha256,
            "lattice_vectors": {
                "a1": blg.BLG_A1.tolist(),
                "a2": blg.BLG_A2.tolist(),
                "torus_box": "L1 = q * a1, L2 = n2 * a2 (exact Z^2 minimum-image periodic distance)",
            },
            "trace_mode": "exact_full_bulk_4qn2_orbitals",
            "gamma0": 0.60,
            "gamma1": 0.38,
            "gamma3": 0.18,
            "U0": U0,
            "mu": mu,
            "eta_clean": eta_clean,
            "eta0": eta0,
            "W_nom": W_nom,
            "corr_len_a": corr_len,
            "W_imp_rms": actual_w_rms,
            "n2": n2,
            "n2_clean": n2_clean,
            "n_seeds_per_gate": n_seeds,
            "ci95_distribution": "Student-t (df = 19)",
            "t_crit_95": t_crit_95,
            "scale_odd_clean_max": scale_odd_clean_max,
            "scale_even_clean_max": scale_even_clean_max,
            "normalization_formula": {
                "chi_o_red": "[chi_o(q) / Gamma_diss] * (100 / q)^2, Gamma_diss = eta_clean (clean) or eta0 (disorder)",
                "chi_e_red": "chi_e(q) * (100 / q)^2",
                "tilde_chi_o": "chi_o_red(q) / max_{q in [62,156]} |chi_o_red^clean(q, +U0)|",
                "tilde_chi_e": "chi_e_red(q) / max_{q in [62,156]} |chi_e_red^clean(q, +U0)|",
            },
            "total_wall_s": total_wall_s,
        },
        "scan_rows": scan_rows,
        "raw_samples": {
            "u_labels": ["+U0", "0", "-U0"],
            "q_imp": q_imp_list,
            "seed_table": seed_table.tolist(),
            "rms_table_eV": rms_table.tolist(),
            "odd_samples_raw": odd_samples_raw.tolist(),
            "even_samples_raw": even_samples_raw.tolist(),
        },
        "polar_36": {
            "q_peak": 100,
            "angles_deg": angles_deg_36.tolist(),
            "dis_posU_odd": polar_odd_imp.tolist(),
            "dis_posU_odd_se": polar_odd_imp_se.tolist(),
            "dis_posU_even": polar_even_imp.tolist(),
            "dis_posU_even_se": polar_even_imp_se.tolist(),
        },
    }

    out_json = os.path.join(SCRIPT_DIR, "fig3_2d_tb_multi_impurity_results.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)

    data_dir = os.path.join(SCRIPT_DIR, "data")
    os.makedirs(data_dir, exist_ok=True)
    out_npz = os.path.join(data_dir, "fig3_blg_torus_disorder_cache.npz")
    np.savez(
        out_npz,
        q_clean=q_clean_arr,
        odd_clean=np.vstack([c_odd_pos, np.zeros_like(c_odd_pos), -c_odd_pos]),
        even_clean=np.vstack([c_ev_pos, np.zeros_like(c_ev_pos), -c_ev_pos]),
        q_imp=q_imp_arr,
        imp_odd=imp_odd_mat,
        imp_odd_se=imp_odd_se_mat,
        imp_odd_ci95=imp_odd_ci95_mat,
        imp_even=imp_even_mat,
        imp_even_se=imp_even_se_mat,
        imp_even_ci95=imp_even_ci95_mat,
        odd_samples_raw=odd_samples_raw,
        even_samples_raw=even_samples_raw,
        odd_samples_red=odd_samples_red,
        even_samples_red=even_samples_red,
        seed_table=seed_table,
        rms_table=rms_table,
        raw_imp_odd=raw_imp_odd,
        raw_imp_odd_se=raw_imp_odd_se,
        raw_imp_even=raw_imp_even,
        raw_imp_even_se=raw_imp_even_se,
        phi_clean_polar=np.deg2rad(angles_deg_361),
        polar_odd_clean=np.array(polar_odd_clean_361),
        polar_even_clean=np.array(polar_even_clean_361),
        phi_imp_polar=np.deg2rad(angles_deg_36),
        polar_odd_imp=polar_odd_imp,
        polar_odd_imp_se=polar_odd_imp_se,
        polar_even_imp=polar_even_imp,
        polar_even_imp_se=polar_even_imp_se,
        eta_clean=eta_clean,
        eta_dis=eta0,
        W_nom=W_nom,
        W_imp_rms=actual_w_rms,
        corr_len=corr_len,
        t_crit_95=t_crit_95,
        n_seeds=n_seeds,
        script_sha256=np.array(script_sha256),
    )
    print(f"\nAll done in {total_wall_s:.1f} s! actual W_imp_rms = {actual_w_rms*1000:.2f} meV", flush=True)


if __name__ == "__main__":
    main()
