#!/usr/bin/env python3
"""Auditable Landau-loop and nonquantized Drude polar transport engine.

Only numpy, scipy, matplotlib and Python's standard library
are required. Run --quick-test locally; run without it for the HPC study.
Conductivities are single-surface sheet values: sigma1 [S], sigma2 [A m/V^2].
The convention is j2=sigma2 E^2, without an AC lock-in factor of 1/2.
"""
import os
import tempfile

# Set before numpy import; processes, rather than nested BLAS threads, parallelize B.
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")
# Shared temporary caches also work when this script is installed read-only.
_cache_root = os.path.join(tempfile.gettempdir(), "solver_dirac_band_geometry")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_cache_root, "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(_cache_root, "cache"))
import argparse
import concurrent.futures
import json
import numpy as np
import scipy.linalg
import scipy.special
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HBAR = 1.054571817e-34
E_CHG = 1.602176634e-19
M_E = 9.1093837015e-31
K_B = 1.380649e-23
MU_B = E_CHG * HBAR / (2 * M_E)
MEV = 1e-3 * E_CHG


def parameters():
    p = dict(vF=1.625e5, mu_J=31.53 * MEV,
             lambda_Jm3=250 * E_CHG * 1e-30, eta_J=0.715 * MEV,
             T=5.0, mu_bulk=0.080)
    p["tau"] = HBAR / (2 * p["eta_J"])
    p["mc"] = p["mu_J"] / p["vF"]**2
    p["k0"] = p["mu_J"] / (HBAR * p["vF"])
    p["F0"] = HBAR * p["k0"]**2 / (2 * E_CHG)
    return p


def landau_operators(B, g, n, p):
    """Direct signed-B Peierls construction; no sign is assigned to a response.

    Spin-major basis (up,0..n-1; down,0..n-1). Derivatives are with
    respect to mechanical momentum, not wave vector. Weyl-order the cubic
    before projecting: never cube a truncated kx/ky matrix at its boundary.
    """
    if B == 0:
        raise ValueError("The Landau module requires B != 0.")
    s = np.sign(B)
    ell = np.sqrt(HBAR / (E_CHG * abs(B)))
    a = np.diag(np.sqrt(np.arange(1, n)), 1).astype(complex)
    ad = a.T.conj()
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.diag([1., -1.])
    ident = np.eye(n)
    kx = (a + ad) / (np.sqrt(2) * ell)
    ky = 1j * s * (a - ad) / (np.sqrt(2) * ell)
    lam, v = p["lambda_Jm3"], p["vF"]
    H = HBAR * v * (np.kron(sx, ky) - np.kron(sy, kx))
    H += np.kron(sz, np.sqrt(2) * lam / ell**3 *
                 (a @ a @ a + ad @ ad @ ad) + 0.5 * g * MU_B * B * ident)
    vx = -v * np.kron(sy, ident) + np.kron(sz, 3 * lam / (HBAR * ell**2) * (a @ a + ad @ ad))
    vy = v * np.kron(sx, ident) + np.kron(sz, 3j * s * lam / (HBAR * ell**2) * (ad @ ad - a @ a))
    vxx = np.kron(sz, 6 * lam / HBAR**2 * kx)
    vyy = -vxx
    vxy = np.kron(sz, -6 * lam / HBAR**2 * ky)
    return dict(H=H, vx=vx, vy=vy, vxx=vxx, vyy=vyy, vxy=vxy, ell=ell)


def diagonalize(B, g, n, p, mirror_condition=True):
    ops = landau_operators(B, g, n, p)
    # For B<0 optionally choose the EXACT mirror-related basis before eigh.
    # The raw signed-B matrices were independently constructed above. Mapping
    # matrices, not computed responses, avoids two ill-conditioned eigensolver
    # roundoff histories and preserves parity down to floating-point precision.
    # mirror_condition=False remains available for an independent raw test.
    if B < 0 and mirror_condition:
        perm = np.r_[np.arange(n,2*n),np.arange(n)]
        parity = np.tile((-1.)**np.arange(n),2)
        for name in ("H","vx","vy","vxx","vyy","vxy"):
            ops[name] = ops[name][np.ix_(perm,perm)]*parity[:,None]*parity[None,:]
    # Rescaling avoids joule-sized eigenvalue absolute tolerances.
    scale = p["mu_J"]
    vals, Q = scipy.linalg.eigh(ops["H"] / scale, check_finite=False)
    out = dict(evals=vals, ell=ops["ell"], scale=scale)
    for name in ("vx", "vy", "vxx", "vyy", "vxy"):
        norm = p["vF"] if len(name) == 2 else p["vF"]**2 / scale
        out[name] = Q.conj().T @ (ops[name] / norm) @ Q
    return out


def thermal_quadrature(T, p, ne):
    nodes, weights = np.polynomial.legendre.leggauss(ne)
    y = 24 * nodes
    f = scipy.special.expit(-y)
    # dE*(-f') is dimensionless. Omitted thermal mass < 8e-11.
    return 1 + K_B * T / p["mu_J"] * y, 24 * weights * f * (1-f)


def direction_vertices(ops, phi):
    c, s = np.cos(phi), np.sin(phi)
    u = c * ops["vx"] + s * ops["vy"]
    v = -s * ops["vx"] + c * ops["vy"]
    uu = c*c * ops["vxx"] + 2*c*s * ops["vxy"] + s*s * ops["vyy"]
    vu = -s*c * ops["vxx"] + (c*c-s*s) * ops["vxy"] + s*c * ops["vyy"]
    return u, v, uu, vu


def loop_integral(ops, phi, T, p, ne=120, transverse=False):
    """Eqs. 2-3, retaining every eigenstate and the curvature contact.

    Transverse is the fully symmetrized rank-three tensor, evaluated via
    (1/3) d/dphi of the longitudinal polynomial. This includes ALL three
    differentiated velocity placements and both mixed contact placements.
    """
    energies, weights = thermal_quadrature(T, p, ne)
    u, v, uu, vu = direction_vertices(ops, phi)
    total, perp = 0., 0.
    eta = p["eta_J"] / ops["scale"]
    for en, weight in zip(energies, weights):
        d = 1 / (en - ops["evals"] + 1j*eta)
        A = -d.imag / np.pi
        inner = 2 * ((u * d[None, :]) @ u) + uu
        z = (A[:, None] * u * d[None, :]**2)
        total -= weight * np.sum(z * inner.T).real
        if transverse:
            inner_prime = 2 * ((v*d[None, :]) @ u + (u*d[None, :]) @ v) + 2*vu
            zv = A[:, None] * v * d[None, :]**2
            perp -= weight * np.sum(zv * inner.T + z * inner_prime.T).real / 3
    pref = E_CHG**3 * HBAR**2 * p["vF"]**3 / (2*np.pi*ops["ell"]**2 * ops["scale"]**4)
    return (pref * total, pref * perp) if transverse else pref * total


def linear_kubo(ops, T, p, ne=120):
    """Spectral longitudinal Kubo and carrier Hall Kubo (neutrality reference).

    Hall uses f_mu-f_0 at the same T. This specifies the otherwise UV-sensitive
    half-integer Dirac sea reference. It is not a fitted Drude Hall curve.
    """
    E, w = thermal_quadrature(T, p, ne)
    eta = p["eta_J"]/ops["scale"]
    d = 1/(E[:, None]-ops["evals"][None, :]+1j*eta)
    A = -d.imag/np.pi
    xx = np.einsum("ea,ab,eb,e->", A, abs(ops["vx"])**2, A, w, optimize=True)
    pref = E_CHG**2 * HBAR * p["vF"]**2/(ops["ell"]**2 * ops["scale"]**2)
    # Piecewise Gauss rule resolves all Lorentzian poles in the occupied carrier
    # window; infinite negative-energy sea cancels before numerical integration.
    t = K_B*T/ops["scale"]
    edges = np.linspace(-24*t, 1+24*t, max(8, int((1+48*t)/eta/2)+1))
    nodes, weights = np.polynomial.legendre.leggauss(12)
    eh = ((edges[1:]+edges[:-1])[:, None]/2 + np.diff(edges)[:, None]/2*nodes).ravel()
    wh = (np.diff(edges)[:, None]/2*weights).ravel()
    dh = 1/(eh[:, None]-ops["evals"][None, :]+1j*eta)
    ah = -dh.imag/np.pi
    fd = scipy.special.expit((1-eh)/t)-scipy.special.expit(-eh/t)
    imxy = (ops["vx"] * ops["vy"].T).imag
    xy = np.einsum("ea,ab,eb,e->", ah, imxy, (dh**2).real, wh*fd, optimize=True)
    return float(pref*xx/2), float(pref*xy/np.pi)


def quantum_point(job):
    B, g, n, ne, p = job
    ops = diagonalize(B, g, n, p)
    c1 = loop_integral(ops, 0, p["T"], p, ne)
    c2 = -loop_integral(ops, np.pi/2, p["T"], p, ne)
    sxx, sxy = linear_kubo(ops, p["T"], p, ne)
    return dict(B_T=float(B), g=float(g), c1=float(c1), c2=float(c2), sxx=sxx, sxy=sxy)


def quantum_c2_only(job):
    B, g, n, ne, p = job
    ops = diagonalize(B, g, n, p)
    return float(-loop_integral(ops, np.pi/2, p["T"], p, ne))


def lk_coefficients(B, g, p, F, harmonics=8):
    """Leading semiclassical multi-harmonic Eqs. 5-6; signed-B extension.

    A_p=0; B_p=-K_p[eta_t cos(3phi)+(1+2eta_t²)sin(3phi)].
    No amplitude/phase fit to the exact loop is performed here.
    """
    B = np.asarray(B, float)
    b = abs(B)
    ell = np.sqrt(HBAR/(E_CHG*b))
    hw = HBAR*E_CHG*b/p["mc"]
    z = p["eta_J"]/hw
    lt = 2*np.pi**2*K_B*p["T"]/hw
    G = 1-g*p["mc"]/(4*M_E)
    base = 3*E_CHG**3*HBAR*p["lambda_Jm3"]*p["vF"]**2/(2*ell**4*hw**4)*G*z/((1+z*z)*(1+4*z*z))
    wave = np.zeros_like(B)
    for harmonic in range(1, harmonics+1):
        q = harmonic*lt
        rt = q/np.sinh(q)
        wave += harmonic*rt*np.exp(-2*np.pi*harmonic*z)*np.sin(2*np.pi*harmonic*F/b)
    return -base*z*wave*np.sign(B), -base*(1+2*z*z)*wave


def effective_onsager_frequency(B, g, p, nphi=720):
    """Fixed-mu Zeeman-shifted contour area, with no orbital-moment term.

    Solve r^2 + (beta*r^3*cos(3*phi) + z_b)^2 = 1 independently on
    a periodic phi grid. For |z_b| < 1, r=0 and r=1 bracket the contour.
    The area is even under B or g reversal (phi -> phi + pi/3).
    Only the LK phase uses this correction; its leading amplitude is retained.
    """
    field = np.asarray(B, float)
    beta = p["lambda_Jm3"] * p["k0"]**3 / p["mu_J"]
    zb = 0.5 * g * MU_B * np.abs(field) / p["mu_J"]
    if np.any(np.abs(zb) >= 1):
        raise ValueError("F_eff requires |g*mu_B*B/2| < mu for a radial Fermi contour.")
    cos3 = np.cos(3 * 2*np.pi*np.arange(nphi)/nphi)
    lo = np.zeros(field.shape + (nphi,))
    hi = np.ones_like(lo)
    for unused in range(48):
        r = (lo+hi)/2
        residual = r*r + (beta*r**3*cos3 + zb[..., None])**2 - 1
        hi = np.where(residual >= 0, r, hi)
        lo = np.where(residual < 0, r, lo)
    r = (lo+hi)/2
    return HBAR*p["k0"]**2*np.mean(r*r, axis=-1)/(2*E_CHG)


def rho_coefficients(c1, c2, r, h):
    q = r*r+h*h
    return -q*(r*c1-h*c2), -q*(h*c1+r*c2)


def complex_angular(c1, c2, phi):
    return (np.asarray(c1)+1j*np.asarray(c2))*np.exp(-3j*np.asarray(phi))


def tensor_from_coefficients(c1, c2):
    return np.array([[[c1, c2], [c2, -c1]], [[c2, -c1], [-c1, -c2]]])


def resistivity(sxx, sxy, B, sigma_b0, p):
    u = p["mu_bulk"]*np.asarray(B)
    sx = np.asarray(sxx)+sigma_b0/(1+u*u)
    sy = np.asarray(sxy)-sigma_b0*u/(1+u*u)
    den = sx*sx+sy*sy
    # sigma=[[sx,sy],[-sy,sx]], rho=[[r,h],[-h,r]].
    return sx/den, -sy/den


def remove_background(x, y, degree=3):
    x = np.asarray(x)
    z = 2*(x-x.min())/(x.max()-x.min())-1
    fit = np.polynomial.polynomial.polyfit(z, y, degree)
    bg = np.polynomial.polynomial.polyval(z, fit)
    return np.asarray(y)-bg, bg


def fundamental(x, y, F):
    """Joint polynomial + harmonic LS; no interpolation to an FFT bin.

    Z=a_cos-i*a_sin; FFT spectrum is additionally saved on the actual grid.
    """
    z = 2*(x-x.min())/(x.max()-x.min())-1
    design = [z**j for j in range(4)]
    for j in range(1, 4):
        design.extend([np.cos(2*np.pi*j*F*x), np.sin(2*np.pi*j*F*x)])
    beta = np.linalg.lstsq(np.array(design).T, y, rcond=None)[0]
    return complex(beta[4], -beta[5])


def fft_data(x, c1, c2, F):
    win = np.hanning(len(x))
    a, _ = remove_background(x, c1)
    b, _ = remove_background(x, c2)
    freq = np.fft.rfftfreq(len(x), x[1]-x[0])
    aa = 2*abs(np.fft.rfft(a*win))/win.sum()
    ab = 2*abs(np.fft.rfft(b*win))/win.sum()
    z1, z2 = fundamental(x, c1, F), fundamental(x, c2, F)
    return dict(frequencies_T=freq, amplitude_c1=aa, amplitude_c2=ab,
                Z_c1=[z1.real,z1.imag], Z_c2=[z2.real,z2.imag],
                bin_resolution_T=float(freq[1]), projection_frequency_T=float(F))


def relative_error(a, b, floor=1e-300):
    a,b=np.asarray(a),np.asarray(b)
    return float(np.max(abs(a-b))/max(float(np.max(abs(a))),float(np.max(abs(b))),floor))



# ---- Non-Landau semiclassical transport ----
"""Semiclassical dispersion and bare relaxation-time transport (SI units).

This block is intentionally dependency-free apart from numpy.  It evaluates the
band-asymmetry kernel requested in the specification, without Berry-curvature
phase-space factors, anomalous velocities, or a Lorentz-force collision solver.
"""

SC_E = 1.602176634e-19
SC_HBAR = 1.054571817e-34
SC_KB = 1.380649e-23
SC_MUB = 9.2740100783e-24


def _sc_parameters(p):
    v = p['vF']
    mu = p['mu_J']
    lam = p['lambda_Jm3']
    k0 = mu / (SC_HBAR * v)
    return mu, k0, lam * k0**3 / mu


def band_derivatives(kx, ky, B, g, orb, p):
    """Return epsilon[J], grad_k epsilon[J m], Hessian[J m^2].

    All derivatives are analytical.  The orbital moment is defined at k != 0;
    integrations use interior Gauss nodes and therefore never sample its
    direction-dependent derivative at the Dirac point.
    """
    mu, k0, beta = _sc_parameters(p)
    x, y = np.broadcast_arrays(np.asarray(kx) / k0, np.asarray(ky) / k0)
    rr = np.stack((x, y), axis=-1)
    W = beta * (x**3 - 3 * x * y**2)
    Wg = beta * np.stack((3 * (x*x - y*y), -6 * x * y), axis=-1)
    Wh = np.empty(x.shape + (2, 2))
    Wh[..., 0, 0] = 6 * beta * x
    Wh[..., 1, 1] = -6 * beta * x
    Wh[..., 0, 1] = Wh[..., 1, 0] = -6 * beta * y
    outer = lambda a, b: a[..., :, None] * b[..., None, :]
    z = 0.5 * g * SC_MUB * B / mu
    Q = x*x + y*y + (W + z)**2
    Qg = 2 * rr + 2 * (W + z)[..., None] * Wg
    Qh = 2 * np.eye(2) + 2 * outer(Wg, Wg) + 2 * (W + z)[..., None, None] * Wh
    S = np.sqrt(np.maximum(Q, np.finfo(float).tiny))
    energy = S.copy()
    grad = Qg / (2 * S[..., None])
    hess = Qh / (2 * S[..., None, None]) - outer(Qg, Qg) / (4 * S[..., None, None]**3)
    if orb:
        Q0 = np.maximum(x*x + y*y + W*W, np.finfo(float).tiny)
        Q0g = 2 * rr + 2 * W[..., None] * Wg
        Q0h = 2 * np.eye(2) + 2 * outer(Wg, Wg) + 2 * W[..., None, None] * Wh
        quotient = W / Q0
        quotient_g = Wg / Q0[..., None] - W[..., None] * Q0g / Q0[..., None]**2
        quotient_h = (Wh / Q0[..., None, None]
                      - (outer(Wg, Q0g) + outer(Q0g, Wg) + W[..., None, None] * Q0h) / Q0[..., None, None]**2
                      + 2 * W[..., None, None] * outer(Q0g, Q0g) / Q0[..., None, None]**3)
        gamma = SC_E * SC_HBAR * p['vF']**2 * B / mu**2
        energy -= gamma * quotient
        grad -= gamma * quotient_g
        hess -= gamma * quotient_h
    return mu * energy, (mu / k0) * grad, (mu / k0**2) * hess


def fermi_contour(p, nphi=360):
    """Zero-field contour; k[m^-1], sz, and phi[rad]."""
    mu, k0, beta = _sc_parameters(p)
    phi = 2 * np.pi * np.arange(nphi) / nphi
    cos3 = np.cos(3 * phi)
    r = np.ones_like(phi)
    for unused in range(16):
        val = r*r + beta*beta * r**6 * cos3*cos3 - 1
        der = 2*r + 6*beta*beta * r**5 * cos3*cos3
        r -= val / der
    return {'phi': phi, 'k': k0 * r, 'sz': beta * r**3 * cos3,
            'area_m2': 0.5 * k0**2 * 2*np.pi * np.mean(r*r),
            'F_T': SC_HBAR * k0**2 * np.mean(r*r) / (2 * SC_E)}


def _sc_radial_grid(B, g, orb, T, p, nrad, nphi):
    """Composite Gauss grid, with panels following the thermal Fermi shell."""
    mu, k0, unused = _sc_parameters(p)
    phi = 2 * np.pi * np.arange(nphi) / nphi
    u = np.stack((np.cos(phi), np.sin(phi)), axis=-1)
    rF = fermi_contour(p, nphi)['k'] / k0
    for unused in range(12):
        ee, gg, unused_hh = band_derivatives(k0 * rF * u[:, 0], k0 * rF * u[:, 1], B, g, orb, p)
        slope = np.sum(gg * u, axis=-1) * k0 / mu
        rF = np.maximum(0.03, rF - (ee / mu - 1) / slope)
    thermal_width = SC_KB * T / mu / np.maximum(slope, 0.1)
    # Wide tails make finite-domain errors smaller than ordinary quadrature error.
    rmax = np.maximum(2.0, rF + 36 * thermal_width)
    edges = np.stack((np.zeros(nphi), np.maximum(0, rF - 12 * thermal_width),
                      np.maximum(0, rF - 4 * thermal_width), rF + 4 * thermal_width,
                      rF + 12 * thermal_width, rmax), axis=0)
    nodes, weights = np.polynomial.legendre.leggauss(max(12, int(np.ceil(nrad / 5))))
    lo, hi = edges[:-1], edges[1:]
    radius = 0.5 * (hi-lo)[..., None] * nodes + 0.5 * (hi+lo)[..., None]
    rw = 0.5 * (hi-lo)[..., None] * weights
    radius = np.where((hi-lo)[..., None] > 0, radius, rF[None, :, None])
    # Dimensions: panel, angle, radial node.
    kx = k0 * radius * np.cos(phi)[None, :, None]
    ky = k0 * radius * np.sin(phi)[None, :, None]
    measure = k0**2 * radius * rw / (2 * np.pi * nphi)
    return kx, ky, measure


def tensor_angular(tensor, phi):
    """Contract raw sigma[i,j,k] with v_i u_j u_k or u_i u_j u_k."""
    phi = np.asarray(phi)
    u = np.stack((np.cos(phi), np.sin(phi)), axis=-1)
    v = np.stack((-np.sin(phi), np.cos(phi)), axis=-1)
    j = np.einsum('ijk,...j,...k->...i', tensor, u, u)
    return np.sum(j * u, axis=-1), np.sum(j * v, axis=-1)


def drude_tensor(B, g, orb, T, p, nrad=240, nphi=180):
    """Bare Drude linear/nonlinear sheet conductivities from analytic bands.

    Returns both an IBP Fermi-surface tensor and the original f'' tensor,
    which are evaluated independently on the same quadrature.  No angular,
    field-parity, or inversion symmetry is imposed on either result.
    """
    kx, ky, measure = _sc_radial_grid(B, g, orb, T, p, nrad, nphi)
    energy, grad, hess = band_derivatives(kx, ky, B, g, orb, p)
    vel = grad / SC_HBAR
    inv_mass = hess / SC_HBAR**2
    z = np.clip((energy-p['mu_J']) / (SC_KB*T), -700, 700)
    # Avoid cosh overflow while retaining accurate thermally occupied tails.
    q = np.exp(-np.abs(z))
    fp = -q / ((1+q)**2 * SC_KB*T)
    fpp = -fp * np.tanh(z/2) / (SC_KB*T)
    linear = np.zeros((2, 2))
    ibp = np.zeros((2, 2, 2))
    direct = np.zeros_like(ibp)
    scale = SC_E**3 * p['tau']**2
    natural_scale = 0.0
    for i in range(2):
        for j in range(2):
            linear[i, j] = -SC_E**2 * p['tau'] * np.sum(measure * vel[..., i] * vel[..., j] * fp)
            for k in range(2):
                # The electric input indices are j,k; symmetrize only these
                # identical-field indices, as required by their definition.
                kernel = 0.5 * (inv_mass[..., i, j] * vel[..., k]
                                + inv_mass[..., i, k] * vel[..., j]) * fp
                ibp[i, j, k] = scale * np.sum(measure * kernel)
                original = vel[..., i] * (vel[..., j] * vel[..., k] * fpp + inv_mass[..., j, k] * fp)
                direct[i, j, k] = -scale * np.sum(measure * original)
                natural_scale = max(natural_scale, scale * np.sum(measure * np.abs(original)))
    angles = 2*np.pi*np.arange(72)/72
    longi, transverse = tensor_angular(ibp, angles)
    c1 = 2*np.mean(longi*np.cos(3*angles))
    c2 = 2*np.mean(longi*np.sin(3*angles))
    template_long = c1*np.cos(3*angles) + c2*np.sin(3*angles)
    template_trans = c2*np.cos(3*angles) - c1*np.sin(3*angles)
    amplitude = max(float(np.hypot(c1, c2)), natural_scale * 1e-16, 1e-300)
    return {'tensor': ibp, 'tensor_direct_fpp': direct, 'linear': linear,
            'c1': float(c1), 'c2': float(c2),
            'natural_scale': float(natural_scale),
            'angular_residual': float(max(np.max(np.abs(longi-template_long)),
                                          np.max(np.abs(transverse-template_trans))) / amplitude),
            'ibp_direct_relative_error': float(np.max(np.abs(ibp-direct)) / max(amplitude, natural_scale*1e-15)),
            'B_T': float(B), 'g': float(g), 'orbital_moment': bool(orb),
            'temperature_K': float(T), 'nrad': int(nrad), 'nphi': int(nphi)}


def _plane_wave_boltzmann_regression(p):
    """Compare the actual loop with Boltzmann on a single-band plane-wave patch.

    Take epsilon/mu=1+q+0.05*q**2, q=kx/k0, on -4<q<4, and a spectator
    ky interval of width k0. Its exact derivatives give v/vF=1+0.1*q and
    M^-1*mu/vF**2=0.1. Both f' and f'' are negligible at the patch edges.
    Each diagonal state has the uniform plane-wave measure d^2k/(2*pi)^2;
    ell merely supplies that measure to the unmodified Landau-loop routine.
    Small diagonal blocks avoid constructing a dense 2048-state matrix.
    """
    nk = 2048
    dq = 8 / nk
    q = -4 + (np.arange(nk) + 0.5) * dq
    energy = 1 + q + 0.05*q*q
    velocity = 1 + 0.1*q
    curvature = np.full(nk, 0.1)
    measure = p["k0"]**2 * dq / (2*np.pi)**2
    ell = np.sqrt(1 / (2*np.pi*measure))
    thermal = 0.1*p["mu_J"]
    T = thermal / K_B
    f = scipy.special.expit(-(energy-1)*p["mu_J"]/thermal)
    fp = -f*(1-f)/thermal
    fpp = f*(1-f)*(1-2*f)/thermal**2
    v = p["vF"]*velocity
    inv_mass = p["vF"]**2/p["mu_J"]*curvature
    results = []
    for eta_over_kBT in (0.8, 0.4, 0.2):
        pp = dict(p, eta_J=eta_over_kBT*thermal)
        tau = HBAR/(2*pp["eta_J"])
        boltzmann = -E_CHG**3*tau**2*measure*np.sum(v*(v*v*fpp+inv_mass*fp))
        loop = 0.
        for first in range(0, nk, 16):
            sl = slice(first, first+16)
            zero = np.zeros((16, 16))
            ops = dict(evals=energy[sl], scale=p["mu_J"], ell=ell,
                       vx=np.diag(velocity[sl]), vy=zero,
                       vxx=np.diag(curvature[sl]), vyy=zero, vxy=zero)
            loop += loop_integral(ops, 0., T, pp, ne=160)
        results.append(dict(eta_over_kBT=eta_over_kBT, loop=loop,
                            boltzmann=boltzmann, ratio=loop/boltzmann))
    return results


def _numerical_xcn_moment(k, p, helicity=1):
    """Xiao-Chang-Niu moment from finite differences of conduction spinors.

    The neighboring eigenspinors are parallel-phase aligned to the central
    state before differentiation. No band_derivatives/orbital formula enters
    this numerical definition; helicity=-1 uses the sigma_z-conjugate H.
    """
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.diag([1., -1.])
    def hamiltonian(point):
        kx, ky = point
        w = p["lambda_Jm3"]*(kx**3-3*kx*ky**2)
        return helicity*HBAR*p["vF"]*(ky*sx-kx*sy) + w*sz
    H = hamiltonian(k)
    energies, states = np.linalg.eigh(H)
    eps, u = energies[-1], states[:, -1]
    step = 2e-5*p["k0"]
    grad_u = []
    for axis in np.eye(2):
        neighbors = []
        for sign in (1, -1):
            unused, vectors = np.linalg.eigh(hamiltonian(k+sign*step*axis))
            neighbor = vectors[:, -1]
            neighbor *= np.exp(-1j*np.angle(np.vdot(u, neighbor)))
            neighbors.append(neighbor)
        grad_u.append((neighbors[0]-neighbors[1])/(2*step))
    shifted_H = H-eps*np.eye(2)
    cross = (np.vdot(grad_u[0], shifted_H@grad_u[1])
             - np.vdot(grad_u[1], shifted_H@grad_u[0]))
    return float((-1j*E_CHG/(2*HBAR)*cross).real)


def run_verification(p, n, ne, quick, B=6.60):
    """Independent algebra, raw loop, tensor, derivative and quadrature tests.

    Mathematical identities use near-roundoff tolerances; discretization checks
    use explicit, separately reported numerical tolerances. No data are projected
    onto the symmetry being tested before a test is evaluated.
    """
    tests = []
    def check(name, error, tol, kind="identity", detail=""):
        tests.append(dict(name=name, error=float(error), tolerance=float(tol),
                          passed=bool(np.isfinite(error) and error <= tol), kind=kind, detail=detail))
    plus = landau_operators(B, -10, n, p)
    minus = landau_operators(-B, -10, n, p)
    P = np.diag((-1.)**np.arange(n))
    U = np.block([[np.zeros_like(P),P],[P,np.zeros_like(P)]])
    for name, sign in (("H",1),("vx",-1),("vy",1),("vxx",1),("vyy",1),("vxy",-1)):
        check("mirror_operator_"+name, relative_error(minus[name],sign*U@plus[name]@U.T), 2e-15)
        check("hermitian_"+name, relative_error(plus[name],plus[name].conj().T), 2e-15)
    op = diagonalize(B,-10,n,p)
    om = diagonalize(-B,-10,n,p)
    check("mirror_spectrum", relative_error(op["evals"],om["evals"]),2e-14)
    c1=loop_integral(op,0,p["T"],p,ne)
    c2=-loop_integral(op,np.pi/2,p["T"],p,ne)
    cm1=loop_integral(om,0,p["T"],p,ne)
    cm2=-loop_integral(om,np.pi/2,p["T"],p,ne)
    check("mirror_basis_c1_field_odd", relative_error(c1,-cm1),3e-14)
    check("mirror_basis_c2_field_even", relative_error(c2,cm2),3e-14)
    om_independent=diagonalize(-B,-10,n,p,mirror_condition=False)
    independently=np.array([loop_integral(om_independent,a,p["T"],p,ne) for a in (0,np.pi/2)])
    check("independent_negative_B_eigensolver",relative_error(independently,[-c1,-c2]),2e-10)
    angles=np.arange(9)*2*np.pi/9+0.073
    qplus=np.array([loop_integral(op,a,p["T"],p,ne,True) for a in angles])
    qminus=np.array([loop_integral(om,np.pi-a,p["T"],p,ne) for a in angles])
    check("raw_direction_mirror",relative_error(qplus[:,0],qminus),2e-10)
    expected=complex_angular(c1,c2,angles)
    check("raw_longitudinal_and_transverse_C3",relative_error(qplus[:,0]+1j*qplus[:,1],expected),2e-10)
    sxp,syp=linear_kubo(op,p["T"],p,ne)
    sxm,sym=linear_kubo(om,p["T"],p,ne)
    check("linear_xx_field_even",relative_error(sxp,sxm),2e-11)
    check("linear_xy_field_odd",relative_error(syp,-sym),2e-11)
    check("electron_Hall_sign_positive_B", 0. if B > 0 and syp < 0 else 1., 0.,
          "physics_regression", "B=%g T, electron carrier sigma_xy=%+.12g S; expected sigma_xy<0"%(B,syp))
    # Independent physics limits check the signs and absolute loop prefactor,
    # rather than only identities shared by the implementation's tensor algebra.
    for result in _plane_wave_boltzmann_regression(p):
        check("plane_wave_loop_vs_Boltzmann_eta_kBT_%g"%result["eta_over_kBT"],
              abs(result["ratio"]-1), 2e-5, "physics_regression",
              "loop/Boltzmann=%.12g; loop=%+.12g, Boltzmann=%+.12g; tau=hbar/(2*eta)"
              %(result["ratio"],result["loop"],result["boltzmann"]))
    for index, point in enumerate(((.79,.41),(.38,-.64),(-.91,.17))):
        kx, ky = np.array(point)*p["k0"]
        w = p["lambda_Jm3"]*(kx**3-3*kx*ky**2)
        eps2 = (HBAR*p["vF"])**2*(kx*kx+ky*ky)+w*w
        moment = E_CHG*HBAR*p["vF"]**2*w/eps2
        for helicity in (1, -1):
            numerical = _numerical_xcn_moment(np.array([kx,ky]),p,helicity)
            check("XCN_orbital_moment_k%d_helicity%+d"%(index,helicity),
                  relative_error(numerical,moment), 2e-8, "physics_regression",
                  "k/k0=%s; numerical/analytical=%.12g"%(point,numerical/moment))
        # Check the same moment actually used by the semiclassical band.
        e_no_orb = band_derivatives(kx,ky,B,0,0,p)[0]
        e_orb = band_derivatives(kx,ky,B,0,1,p)[0]
        check("orbital_energy_shift_vs_XCN_k%d"%index,
              relative_error((e_no_orb-e_orb)/B,moment),2e-12,"physics_regression")
    f0 = fermi_contour(p,720)["F_T"]
    check("Feff_zero_g_contour",relative_error(effective_onsager_frequency(B,0,p),f0),2e-14)
    check("Feff_g_even",relative_error(effective_onsager_frequency(B,30,p),
                                      effective_onsager_frequency(B,-30,p)),2e-14)
    unwarped = dict(p,lambda_Jm3=0.)
    zb = 0.5*30*MU_B*B/p["mu_J"]
    check("Feff_unwarped_Zeeman_area",
          relative_error(effective_onsager_frequency(B,30,unwarped),p["F0"]*(1-zb*zb)),2e-14)
    # Zero warping must remove the whole raw second-order response.
    pw=dict(p,lambda_Jm3=0.)
    ow=diagonalize(B,-10,n,pw)
    zw=loop_integral(ow,.37,p["T"],pw,ne)
    check("no_warping_quantum_zero",abs(zw)/max(abs(c1),abs(c2)),2e-10)
    # Ordinary tensor inversion is an independent test of the closed form.
    r,h=resistivity(sxp,syp,B,3.5*sxp,p)
    R=np.array([[r,h],[-h,r]])
    tensor=tensor_from_coefficients(c1,c2)
    rt=-np.einsum("ia,abc,bj,ck->ijk",R,tensor,R,R)
    aa,bb=rho_coefficients(c1,c2,r,h)
    rho_long,rho_perp=tensor_angular(rt,angles)
    rho_expect=complex_angular(aa,bb,angles)
    check("full_tensor_resistivity_conversion",relative_error(rho_long+1j*rho_perp,rho_expect),3e-15)
    check("transverse_30deg_complementarity",relative_error(rho_perp,complex_angular(aa,bb,angles+np.pi/6).real),4e-15)
    theta=np.arctan2(h,r)
    phase=np.angle((aa+1j*bb)/(-c1-1j*c2))
    check("total_Hall_node_rotation",abs(np.angle(np.exp(1j*(phase-theta))))/3,2e-15)
    am,bm=rho_coefficients(-c1,c2,r,-h)
    check("rho_cos_field_odd",relative_error(aa,-am),2e-15)
    check("rho_sin_field_even",relative_error(bb,bm),2e-15)
    # Discretization checks are deliberately separate from exact identities.
    nhi=n+12 if quick else n+24
    op_hi=diagonalize(B,-10,nhi,p)
    hi=np.array([loop_integral(op_hi,a,p["T"],p,ne) for a in (0,np.pi/2)])
    base=np.array([c1,-c2])
    check("Landau_cutoff_convergence",relative_error(base,hi),.025 if quick else .01,"convergence",
          "N=%d versus %d oscillator states per spin at B_ref, g=-10"%(n,nhi))
    sxx_hi,sxy_hi=linear_kubo(op_hi,p["T"],p,ne)
    check("linear_xx_cutoff_convergence",relative_error(sxp,sxx_hi),.01,"convergence")
    check("carrier_Hall_cutoff_convergence",relative_error(syp,sxy_hi),.015,"convergence")
    refined=np.array([loop_integral(op,a,p["T"],p,2*ne) for a in (0,np.pi/2)])
    check("thermal_energy_quadrature",relative_error(base,refined),.002 if quick else 2e-5,"convergence")
    nrad=160 if quick else 320
    nonzero=drude_tensor(B,0,1,5,p,nrad,120)
    naive=drude_tensor(B,0,0,5,p,nrad,120)
    check("inversion_even_Drude_zero",float(np.max(abs(naive["tensor"]))/naive["natural_scale"]),2e-13)
    for T in (5.,50.):
        dp=drude_tensor(B,30,1,T,p,nrad,120)
        dm=drude_tensor(-B,30,1,T,p,nrad,120)
        check("Drude_B_odd_T%g"%T,relative_error(dp["tensor"],-dm["tensor"]),2e-11)
        check("Drude_C3_T%g"%T,dp["angular_residual"],1e-9)
        check("Drude_c2_zero_T%g"%T,abs(dp["c2"])/max(abs(dp["c1"]),1e-300),1e-9)
        check("Drude_direct_fpp_vs_IBP_T%g"%T,dp["ibp_direct_relative_error"],2e-4 if quick else 2e-6,"convergence")
        dhi=drude_tensor(B,30,1,T,p,2*nrad,180)
        check("Drude_grid_convergence_T%g"%T,relative_error(dp["tensor"],dhi["tensor"]),2e-4 if quick else 2e-6,"convergence")
    # Analytic Hessian checked with a finite-difference gradient at a generic k.
    k=np.array([.79,.41])*p["k0"]
    energy,grad,hess=band_derivatives(k[0],k[1],B,30,1,p)
    step=p["k0"]*2e-5
    ng=np.empty(2); nh=np.empty((2,2))
    for j in range(2):
        shift=np.eye(2)[j]*step
        ep,gp,_=band_derivatives(*(k+shift),B,30,1,p)
        em,gm,_=band_derivatives(*(k-shift),B,30,1,p)
        ng[j]=(ep-em)/(2*step)
        nh[:,j]=(gp-gm)/(2*step)
    check("band_gradient_finite_difference",relative_error(grad,ng),2e-8,"derivative")
    check("band_Hessian_finite_difference",relative_error(hess,nh),2e-8,"derivative")
    # Verify the independent weak-warping Drude cancellation factor 5/12.
    weak=dict(p,lambda_Jm3=p["lambda_Jm3"]*.001)
    orb=drude_tensor(.1,0,1,5,weak,nrad,120)["c1"]
    spin=drude_tensor(.1,1,0,5,weak,nrad,120)["c1"]
    gweak=-orb/spin
    analytic=(5/12)*(4*M_E/p["mc"])
    check("weak_warping_Drude_compensation",abs(gweak/analytic-1),.003,"asymptotic",
          "Computed g=%g; T=0 weak-warping guide=%g"%(gweak,analytic))
    # State-sensitive tests across the field window and every Zeeman regime.
    # Normalize small compensation residuals to the orbital baseline rather than
    # treating relative error of an almost-zero component as a loss of accuracy.
    for g,field in ((0.,4.),(18.8,6.8),(30.,1/.11)):
        lo=diagonalize(field,g,n,p,mirror_condition=False)
        high=diagonalize(field,g,nhi,p)
        cl=np.array([loop_integral(lo,a,p["T"],p,ne) for a in (0,np.pi/2)])
        ch=np.array([loop_integral(high,a,p["T"],p,2*ne) for a in (0,np.pi/2)])
        err=float(np.max(abs(cl-ch))/max(float(np.max(abs(ch))),abs(c2)*.05))
        check("window_convergence_g%g_B%.3f"%(g,field),err,.015 if quick else .001,"convergence")
        neg=diagonalize(-field,g,n,p)
        cn=np.array([loop_integral(neg,a,p["T"],p,ne) for a in (0,np.pi/2)])
        check("all_regime_field_parity_g%g"%g,relative_error(cn,[-cl[0],cl[1]]),3e-14)
        raw_neg=diagonalize(-field,g,n,p,mirror_condition=False)
        raw_cn=np.array([loop_integral(raw_neg,a,p["T"],p,ne) for a in (0,np.pi/2)])
        check("raw_unconditioned_field_parity_g%g"%g,
              relative_error(raw_cn,[-cl[0],cl[1]]),2e-10,"physics_regression",
              "Both signed Hamiltonians diagonalized with mirror_condition=False at B=+/-%.6g T; c1 odd, c2 even"%field)
    return dict(all_passed=all(t["passed"] for t in tests),tests=tests,
                exact_operator_symmetry_max_error=max(t["error"] for t in tests if t["name"].startswith("mirror_operator")),
                note="Raw response identities allow eigensolver/loop cancellation roundoff; exact matrix identities are tested separately. Full production runs use dense parameter grids.")


def serialize(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,dict): return {str(k):serialize(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [serialize(v) for v in value]
    return value


def study(args,p):
    quick=args.quick_test
    n=args.n_landau or (32 if quick else 80)
    ne=args.energy_nodes or (80 if quick else 160)
    nb=args.field_points or (33 if quick else 241)
    if nb < 17: raise ValueError("Use at least 17 inverse-field samples for background and harmonic fits.")
    print("Running independent verification checks...",flush=True)
    report=run_verification(p,n,ne,quick,args.b_ref)
    report["configuration"]=dict(quick_test=quick,n_landau=n,energy_nodes=ne,field_points=nb)
    for test in report["tests"]:
        print("  %s %s: %.3g (tol %.3g)"%("PASS" if test["passed"] else "FAIL",test["name"],test["error"],test["tolerance"]),flush=True)
    if not report["all_passed"]:
        with open(os.path.join(args.output_dir,"verification_report.json"),"w") as handle:
            json.dump(serialize(report),handle,indent=2,allow_nan=False)
        raise SystemExit("Verification FAILED before field scan. Inspect verification_report.json and refine numerical grids.")
    x=np.linspace(.11,.25,nb)
    fields=1/x
    gs=[-10.,0.,18.8,30.]
    jobs=[(float(B),g,n,ne,p) for g in gs for B in fields]
    print("Computing %d exact signed-field-capable Landau points, N=%d..."%(len(jobs),n),flush=True)
    if args.workers>1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            points=list(pool.map(quantum_point,jobs,chunksize=1))
    else:
        points=[]
        for j,job in enumerate(jobs):
            points.append(quantum_point(job))
            if (j+1)%max(1,len(jobs)//8)==0: print("  Landau scan %d/%d"%(j+1,len(jobs)),flush=True)
    contour=fermi_contour(p,720)
    F=contour["F_T"]
    results=dict(metadata=dict(quick_test=quick,B_ref_T=args.b_ref,shunt_ratio=args.shunt_ratio,
                              F_T=F,F0_T=p["F0"],n_landau=n,energy_nodes=ne,field_points=nb,
                              units=dict(sigma1="S (sheet)",sigma2="A m / V^2 (sheet)",rho2="V m / A^2 (sheet)"),
                              tau_transport_s=p["tau"],tau_quantum_s=HBAR/(2*p["eta_J"]),
                              ensemble="fixed chemical potential across B and g; density is not held fixed",
                              chemical_potential_fixed=True,density_fixed=False,
                              omega_c_tau_at_B_ref=E_CHG*args.b_ref*p["tau"]/p["mc"],
                              zero_Lorentz_BMER_scope="bare band-asymmetry comparison is qualitative when omega_c*tau is not small; Hall conversion does not restore the nonlinear Lorentz-force dynamics",
                              mc_over_me=p["mc"]/M_E,warping_eVA3=250.,T_nqo_K=p["T"],
                              delta_definition="cubic polynomial background in 1/abs(B), subtracted AFTER tensor conversion for rho",
                              hall_reference="carrier Kubo f_mu-f_neutral at same T; bulk electron Drude",
                              frame="x at 0 deg: true GammaK flat / experimental GammaM; 30+60n deg (including y at 90 deg): true GammaM tip / experimental GammaK",
                              spin_convention="H_code = sigma_z H_Fu sigma_z; only in-plane spin helicity labels flip; spectra, s_z, orbital moment and transport tensors are invariant",
                              transverse="fully symmetrized three-vertex loop; all derivative placements and mixed contact included",
                              bulk_shunt_average="arithmetic mean of surface sigma_xx at g=0 over the stored uniform inverse-field grid, held fixed across g",
                              negative_field_eigensolver="direct signed matrices followed by exact mirror-basis conditioning; separate unconditioned eigensolver test included",
                              negative_field_arrays="assigned by symmetry; verified at discrete raw mirror_condition=False points at g=-10,0,18.8,30; not a separately evaluated negative-field scan",
                              lk_channels=dict(leading="lk_c1, lk_c2: g-independent zero-field contour F in phase",
                                               feff="lk_feff_c1, lk_feff_c2: same leading amplitude, numerical fixed-mu F_eff(abs(B),g) in phase",
                                               phase_contour_phi_points=720,phase_fit=False),
                              top_oscillator_state_note="finite unwarped projection has an artificial unpaired top state at +sgn(B)*b, opposite the physical zero mode -sgn(B)*b; these +/-b states lie inside the carrier integration window for the stored parameters. Warping mixes them; all states are retained and cutoff convergence is tested, not assumed",
                              top_oscillator_cutoff_evidence=[t for t in report["tests"] if "cutoff_convergence" in t["name"] or "window_convergence" in t["name"]],
                              lorentz_channel="open-circuit Hall tensor conversion; no Zener-Jones collision PDE",
                              quantum_exact_meaning="exact eigenstate loop within stated finite oscillator projection and quadrature"),
                 parameters_SI=p,phi_rad=np.linspace(0,2*np.pi,361),landau=[],semiclassical=[])
    # Fix one physical bulk shunt across g; not independently rescaled per regime.
    baseline=points[nb:2*nb]
    sigma_b0=args.shunt_ratio*np.mean([pt["sxx"] for pt in baseline])
    results["metadata"]["sigma_bulk0_S"]=sigma_b0
    for j,g in enumerate(gs):
        pts=points[j*nb:(j+1)*nb]
        entry={k:np.array([pt[k] for pt in pts]) for k in ("c1","c2","sxx","sxy")}
        entry.update(g=g,B_T=fields,x_invT=x)
        entry["r"],entry["h"]=resistivity(entry["sxx"],entry["sxy"],fields,sigma_b0,p)
        entry["rho_cos"],entry["rho_sin"]=rho_coefficients(entry["c1"],entry["c2"],entry["r"],entry["h"])
        bgs={}
        for key in ("c1","c2","rho_cos","rho_sin"):
            entry["delta_"+key],bgs[key]=remove_background(x,entry[key])
            entry["background_"+key]=bgs[key]
        entry["lk_c1"],entry["lk_c2"]=lk_coefficients(fields,g,p,F,args.lk_harmonics)
        entry["F_eff_T"]=effective_onsager_frequency(fields,g,p)
        entry["lk_feff_c1"],entry["lk_feff_c2"]=lk_coefficients(fields,g,p,entry["F_eff_T"],args.lk_harmonics)
        entry["fft"]=fft_data(x,entry["c1"],entry["c2"],F)
        entry["fft"]["Z_lk_c1"]=list_complex(fundamental(x,entry["lk_c1"],F))
        entry["fft"]["Z_lk_c2"]=list_complex(fundamental(x,entry["lk_c2"],F))
        entry["fft"]["Z_lk_feff_c1"]=list_complex(fundamental(x,entry["lk_feff_c1"],F))
        entry["fft"]["Z_lk_feff_c2"]=list_complex(fundamental(x,entry["lk_feff_c2"],F))
        ref=quantum_point((args.b_ref,g,n,ne,p))
        ref["r"],ref["h"]=resistivity(ref["sxx"],ref["sxy"],args.b_ref,sigma_b0,p)
        ref["rho_cos"],ref["rho_sin"]=rho_coefficients(ref["c1"],ref["c2"],ref["r"],ref["h"])
        z=2*(x-x.min())/(x.max()-x.min())-1
        zr=2*(1/args.b_ref-x.min())/(x.max()-x.min())-1
        for key in bgs:
            ref["delta_"+key]=ref[key]-np.polynomial.polynomial.polyval(zr,np.polynomial.polynomial.polyfit(z,entry[key],3))
        # Frozen-R Δsigma conversion illustrates exactly where theta_H/3 holds.
        ref["frozen_R_delta_rho_cos"],ref["frozen_R_delta_rho_sin"]=rho_coefficients(ref["delta_c1"],ref["delta_c2"],ref["r"],ref["h"])
        ref["Hall_node_shift_deg"]=float(np.degrees(np.arctan2(ref["h"],ref["r"]))/3)
        phi=results["phi_rad"]
        sigma=complex_angular(ref["c1"],ref["c2"],phi)
        delta_sigma=complex_angular(ref["delta_c1"],ref["delta_c2"],phi)
        rho=complex_angular(ref["rho_cos"],ref["rho_sin"],phi)
        delta_rho=complex_angular(ref["delta_rho_cos"],ref["delta_rho_sin"],phi)
        ref["angular"]=dict(sigma_uuu=sigma.real,sigma_vuu=sigma.imag,
                            delta_sigma_uuu=delta_sigma.real,delta_sigma_vuu=delta_sigma.imag,
                            rho_uuu=rho.real,rho_vuu=rho.imag,
                            delta_rho_uuu=delta_rho.real,delta_rho_vuu=delta_rho.imag,
                            rho_odd=ref["rho_cos"]*np.cos(3*phi),rho_even=ref["rho_sin"]*np.sin(3*phi),
                            delta_rho_odd=ref["delta_rho_cos"]*np.cos(3*phi),
                            delta_rho_even=ref["delta_rho_sin"]*np.sin(3*phi))
        entry["reference"]=ref
        # Also save pure-surface conversion, regardless of requested main shunt.
        rr,hh=resistivity(entry["sxx"],entry["sxy"],fields,0,p)
        rc,rs=rho_coefficients(entry["c1"],entry["c2"],rr,hh)
        entry["pure_surface"]=dict(r=rr,h=hh,rho_cos=rc,rho_sin=rs)
        # These arrays are assigned by symmetry, verified at raw signed-B points
        # in run_verification; they are not an independent negative-field scan.
        entry["negative_B_assigned_by_verified_mirror"]=dict(
            assignment="assigned by symmetry; verified at discrete raw signed-B points",
            B_T=-fields,c1=-entry["c1"],c2=entry["c2"],sxx=entry["sxx"],sxy=-entry["sxy"],
            rho_cos=-entry["rho_cos"],rho_sin=entry["rho_sin"])
        results["landau"].append(entry)
    print("Computing exact fixed-field and window-projected g evolution and nonquantized Drude tensors...",flush=True)
    sweep_g=np.unique(np.r_[np.linspace(-15,35,9 if quick else 21),gs])
    sweep_c2=[]
    for g in sweep_g:
        op=diagonalize(args.b_ref,float(g),n,p)
        sweep_c2.append(-loop_integral(op,np.pi/2,p["T"],p,ne))
    nb_g=25 if quick else 49
    xg=np.linspace(.11,.25,nb_g)
    fg=1/xg
    g_jobs=[(float(B),float(g),n,ne,p) for g in sweep_g for B in fg]
    if args.workers>1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            g_c2_vals=list(pool.map(quantum_c2_only,g_jobs,chunksize=1))
    else:
        g_c2_vals=[quantum_c2_only(jb) for jb in g_jobs]
    z_sweep=[fundamental(xg,np.array(g_c2_vals[i*nb_g:(i+1)*nb_g]),F) for i in range(len(sweep_g))]
    idx0=int(np.argmin(np.abs(sweep_g)))
    z0_sweep=z_sweep[idx0]
    fund_proj=[float((z/z0_sweep).real) for z in z_sweep]
    fund_quad=[float((z/z0_sweep).imag) for z in z_sweep]
    bmer_c1=np.array([drude_tensor(args.b_ref,float(g),1,5,p,
                                  200 if quick else 400,180 if quick else 360)["c1"]
                      for g in sweep_g])
    results["g_sweep"]=dict(g=sweep_g,reference_c2=sweep_c2,
                            fundamental_projection=fund_proj,
                            fundamental_quadrature=fund_quad,
                            bmer_c1=bmer_c1,bmer_c1_ratio=bmer_c1/bmer_c1[idx0],
                            bmer_channel="signed bare Drude c1(g)/c1(0), orbital+Zeeman, T=5 K at B_ref",
                            G=1-sweep_g*p["mc"]/(4*M_E),
                            exact_channel="fundamental_projection = Re[Z(g)/Z(0)] over 1/B window; reference_c2 = total c2 at B_ref")
    for T in (5.,50.):
        for g,orb in [(0,0),(0,1),(30,0),(-10,1),(18.8,1),(30,1)]:
            sc=drude_tensor(args.b_ref,g,orb,T,p,200 if quick else 400,180 if quick else 360)
            sx=float(np.trace(sc["linear"])/2)
            # Comparative Hall mixing uses the ordinary smooth Drude linear Hall
            # angle from tau_tr/mc, not a claim of solving the collision PDE.
            a=E_CHG*p["tau"]*args.b_ref/p["mc"]
            ssx=sx/(1+a*a); ssy=-sx*a/(1+a*a)
            rr,hh=resistivity(ssx,ssy,args.b_ref,sigma_b0,p)
            aa,bb=rho_coefficients(sc["c1"],sc["c2"],rr,hh)
            sc.update(orb=int(orb),T_K=T,r=rr,h=hh,rho_odd_cos=aa,rho_even_sin=bb,
                      rho_no_Hall_cos=-(1/(sx+sigma_b0))**3*sc["c1"],
                      smooth_Hall_source="isotropic ordinary Drude comparison; nonlinear kernel remains zero-Lorentz")
            sl,st=tensor_angular(sc["tensor"],results["phi_rad"])
            sc["angular"]=dict(sigma_uuu=sl,sigma_vuu=st,
                               rho_odd=aa*np.cos(3*results["phi_rad"]),
                               rho_even=bb*np.sin(3*results["phi_rad"]))
            results["semiclassical"].append(sc)
    kk=contour["k"]; pp=contour["phi"]
    ee,_,_=band_derivatives(kk*np.cos(pp),kk*np.sin(pp),args.b_ref,0,1,p)
    es,_,_=band_derivatives(kk*np.cos(pp),kk*np.sin(pp),args.b_ref,30,0,p)
    results["contour"]=dict(phi_rad=pp,k_m_inv=kk,sz=contour["sz"],
                            orbital_shift_meV=(ee-p["mu_J"])/MEV,zeeman_shift_meV=(es-p["mu_J"])/MEV)
    report["study_diagnostics"]=study_diagnostics(results,p)
    return results,report


def list_complex(z): return [float(z.real),float(z.imag)]


def study_diagnostics(results,p):
    baseline=results["landau"][1]
    z0=complex(*baseline["fft"]["Z_c2"])
    regimes=[]
    for d in results["landau"]:
        z=complex(*d["fft"]["Z_c2"])
        zl=complex(*d["fft"]["Z_lk_c2"])
        zf=complex(*d["fft"]["Z_lk_feff_c2"])
        regime=dict(g=d["g"],G=1-d["g"]*p["mc"]/(4*M_E),
                    exact_fundamental_ratio=list_complex(z/z0),
                    norm_relative_g0=abs(z/z0),comparison_coefficient="c2",
                    comparison_projection="common zero-field F, joint cubic-background + harmonic fit over the stored inverse-field window")
        for channel, value in (("leading",zl),("feff",zf)):
            ratio=value/z if abs(z)>0 else None
            prefix=channel+"_LK_to_exact"
            regime[prefix+"_ratio"]=list_complex(ratio) if ratio is not None else None
            regime[prefix+"_amplitude_ratio"]=float(abs(ratio)) if ratio is not None else None
            regime[prefix+"_amplitude_mismatch_fraction"]=float(abs(ratio)-1) if ratio is not None else None
            regime[prefix+"_phase_mismatch_deg"]=float(np.degrees(np.angle(ratio))) if ratio is not None else None
        regimes.append(regime)
    sc=[d for d in results["semiclassical"] if d["T_K"]==5]
    naive=sc[0]
    return dict(zeeman_regimes=regimes,
                naive_Drude_raw_relative_zero=float(np.max(abs(naive["tensor"]))/naive["natural_scale"]),
                analytical_G_compensation_g=4*M_E/p["mc"],
                weak_warping_Drude_compensation_g=(5/12)*4*M_E/p["mc"],
                qualifications=["G and both NL-LK channels are asymptotic, not enforced identities for finite n_F~3-7; the Feff channel corrects the Zeeman-shifted contour phase while retaining the leading amplitude.",
                                "Exact machine-level operator parity is independent of floating-point eigensolver cancellation.",
                                "Post-conversion polynomial background subtraction preserves field parity and complementarity, but does not generally preserve theta_H/3 relative to independently subtracted conductivity.",
                                "Bare band-asymmetry Drude excludes Berry-curvature measure/anomalous velocity and is not the complete semiclassical wavepacket response.",
                                "tau_transport defaults to tau_quantum only because no separate transport time was supplied; change --tau-tr-ps.",
                                "Chemical potential is fixed across B and g; density is not held fixed.",
                                "omega_c*tau at B_ref is recorded in metadata; the zero-Lorentz nonlinear BMER comparison is qualitative outside omega_c*tau << 1.",
                                "Both LK/exact amplitude and phase mismatches use the same finite-window c2 projection; near compensation the small exact amplitude makes these ratios sensitive to subleading terms.",
                                "Finite 1/B window has FFT resolution about 7 T; the unbinned F projection is also saved.",
                                "Quick-test mode is a fast local convergence check rather than a full production run."])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick-test",action="store_true",help="Small local scan, independent tests, all JSON and figures; preliminary accuracy")
    parser.add_argument("--output-dir",default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--workers",type=int,default=1,help="Process count; set to allocated HPC cores (BLAS threads default 1)")
    parser.add_argument("--n-landau",type=int,default=None,help="Oscillator states per spin (quick32/full80)")
    parser.add_argument("--energy-nodes",type=int,default=None,help="Thermal Gauss nodes (quick80/full160)")
    parser.add_argument("--field-points",type=int,default=None,help="Uniform inverse-field grid (quick33/full241)")
    parser.add_argument("--b-ref",type=float,default=6.60)
    parser.add_argument("--shunt-ratio",type=float,default=3.5,help="Use 0 for pure surface; pure-surface comparison always saved")
    parser.add_argument("--tau-tr-ps",type=float,default=None)
    parser.add_argument("--lk-harmonics",type=int,default=8)
    args=parser.parse_args()
    if args.workers<1 or args.b_ref<=0 or args.shunt_ratio<0:
        parser.error("workers>=1, b-ref>0 and shunt-ratio>=0 are required")
    if args.n_landau is not None and args.n_landau<16: parser.error("n-landau must be >=16")
    if args.energy_nodes is not None and args.energy_nodes<32: parser.error("energy-nodes must be >=32")
    if args.lk_harmonics<1: parser.error("lk-harmonics must be positive")
    if args.tau_tr_ps is not None and args.tau_tr_ps<=0: parser.error("tau-tr-ps must be positive")
    if not .11<=1/args.b_ref<=.25: parser.error("b-ref must lie inside the inverse-field scan window")
    os.makedirs(args.output_dir,exist_ok=True)
    p=parameters()
    if args.tau_tr_ps is not None: p["tau"]=args.tau_tr_ps*1e-12
    results,report=study(args,p)
    for filename,value in (("polar_results.json",results),("verification_report.json",report)):
        with open(os.path.join(args.output_dir,filename),"w") as f:
            json.dump(serialize(value),f,indent=2,allow_nan=False)
    print("Rendering three publication figures (PNG + PDF)...",flush=True)
    make_figures(results,args.output_dir)
    if not report["all_passed"]:
        raise SystemExit("Verification FAILED. Inspect verification_report.json before using these results.")
    print("All %d verification checks passed. Results saved in %s"%(len(report["tests"]),os.path.abspath(args.output_dir)),flush=True)



# ---- Publication figures ----
def make_figures(results, outdir):
    """Create the three audit figures; every polar radius is a magnitude.

    Sign is encoded by red/blue on the baseline or solid/dashed on comparisons.
    Comparison panels use one shared normalization so compensation is visible.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
        'legend.fontsize': 7.5, 'legend.frameon': False,
        'pdf.fonttype': 42, 'savefig.dpi': 300,
        'axes.spines.top': False, 'axes.spines.right': False,
    })
    meta = results['metadata']
    phi = np.asarray(results['phi_rad'])
    landau = results['landau']
    base = min(landau, key=lambda d: abs(d['g']))
    ref = base['reference']
    palette = {-10.0: '#ad3c24', 0.0: '#235da8', 18.8: '#17815b', 30.0: '#874ca1'}
    crystal_note = ('Crystal directions: K = flat-side midpoint (0°, 60°, …); M = vertex (30°, 90°, …).  '
                    'Experimental labels: M = flat side; K = vertex.')

    def color(g):
        return palette.get(float(g), '#555555')

    def polar_axes(ax, letter, title, ymax=1.1):
        ticks = np.arange(0, 360, 30)
        labels = []
        for t in ticks:
            true, exp = ('K', 'M') if t % 60 == 0 else ('M', 'K')
            labels.append('%d°\n%s / exp %s' % (t, r'$\bar{\Gamma}\bar{%s}$' % true, exp))
        ax.set_thetagrids(ticks, labels, fontsize=6.5)
        ax.tick_params(axis='x', pad=5)
        ax.set_theta_zero_location('E')
        ax.set_theta_direction(1)
        ax.set_ylim(0, ymax)
        ax.set_yticks([0.5, 1.0])
        ax.set_yticklabels(['0.5', '1'], fontsize=7, color='#5b6570')
        ax.set_rlabel_position(75)
        ax.grid(alpha=0.25, lw=0.7)
        ax.set_title('(%s) %s' % (letter, title), pad=26)

    def positive_scale(*values):
        maximum = max([float(np.max(np.abs(np.asarray(v)))) for v in values] + [1e-300])
        return maximum

    def sign_rose(ax, values, scale, alpha=1.0, lw=1.8):
        values = np.asarray(values)
        for sign, c in [(1, '#bf2b2b'), (-1, '#235da8')]:
            y = np.where(sign * values >= 0, np.abs(values) / scale, np.nan)
            ax.plot(phi, y, color=c, lw=lw, alpha=alpha)
            ax.fill_between(phi, 0, y, color=c, alpha=0.075 * alpha)

    def compare_rose(ax, values, scale, c, label, lw=1.65, alpha=1.0):
        values = np.asarray(values)
        for sign, style in [(1, '-'), (-1, '--')]:
            y = np.where(sign * values >= 0, np.abs(values) / scale, np.nan)
            ax.plot(phi, y, style, color=c, lw=lw, alpha=alpha)
        # A sign-independent legend identifies the mechanism; the footer explains sign.
        ax.plot([], [], color=c, label=label, lw=lw)

    def scale_text(ax, scale, unit):
        ax.text(0.5, -0.22, 'radius 1 = %.3g %s' % (scale, unit),
                transform=ax.transAxes, ha='center', fontsize=7)

    def legend(ax, **kwargs):
        ax.legend(frameon=False, **kwargs)

    def save(fig, name):
        if meta.get('quick_test', False):
            fig.text(0.995, 0.995, 'QUICK TEST · reduced numerical grids',
                     ha='right', va='top', fontsize=8, color='#9d392b')
        for extension in ['png', 'pdf']:
            fig.savefig(os.path.join(outdir, name + '.' + extension), dpi=300,
                        bbox_inches='tight', facecolor='white')
        plt.close(fig)

    # Figure 1: direct quantum loop and exact tensor conversion.
    fig = plt.figure(figsize=(15.5, 11.5))
    gs = fig.add_gridspec(2, 3, left=0.06, right=0.96, bottom=0.18,
                          top=0.86, wspace=0.42, hspace=0.77)
    axes = [fig.add_subplot(gs[i // 3, i % 3], projection='polar' if i != 5 else None)
            for i in range(6)]
    d1, d2 = float(ref['delta_c1']), float(ref['delta_c2'])
    a, b = float(ref['delta_rho_cos']), float(ref['delta_rho_sin'])
    sig = d1 * np.cos(3 * phi) + d2 * np.sin(3 * phi)
    sigscale = positive_scale(sig)
    polar_axes(axes[0], 'a', r'Orbital NQO: intrinsic $\Delta\sigma_{uuu}^{(2)}$')
    sign_rose(axes[0], sig, sigscale)
    axes[0].plot(phi, abs(d1 * np.cos(3 * phi)) / sigscale, ':', color='#444444',
                 lw=1.2, label=r'$|\Delta c_1\cos3\phi|$ (odd)')
    axes[0].plot(phi, abs(d2 * np.sin(3 * phi)) / sigscale, '-.', color='#16805b',
                 lw=1.0, label=r'$|\Delta c_2\sin3\phi|$ (even)')
    legend(axes[0], loc='upper left', bbox_to_anchor=(-0.15, -0.28))
    scale_text(axes[0], sigscale, 'A m V⁻²')

    rscale = positive_scale(a, b)
    polar_axes(axes[1], 'b', r'Open circuit: field-parity channels')
    compare_rose(axes[1], b * np.sin(3 * phi), rscale, '#188060',
                 r'$B$-even: $\Delta\rho_{\rm even}\propto\sin3\phi$')
    compare_rose(axes[1], a * np.cos(3 * phi), rscale, '#a44b97',
                 r'$B$-odd: $\Delta\rho_{\rm odd}\propto\cos3\phi$')
    legend(axes[1], loc='upper left', bbox_to_anchor=(-0.17, -0.28))
    scale_text(axes[1], rscale, 'V m A⁻²')

    total_a, total_b = float(ref['rho_cos']), float(ref['rho_sin'])
    longitudinal = total_a * np.cos(3 * phi) + total_b * np.sin(3 * phi)
    transverse = total_b * np.cos(3 * phi) - total_a * np.sin(3 * phi)
    total_scale = positive_scale(longitudinal, transverse)
    polar_axes(axes[2], 'c', r'Total fixed $+B$: exact Hall node shift')
    compare_rose(axes[2], longitudinal, total_scale, '#173f87',
                 r'$\rho_{uuu}$')
    compare_rose(axes[2], transverse, total_scale, '#db7b24',
                 r'$\rho_{vuu}(\phi)=\rho_{uuu}(\phi+30°)$')
    node = ((np.arctan2(total_b, total_a) + np.pi / 2) / 3) % (np.pi / 3)
    axes[2].plot([node, node], [0, 1], ':', color='#444444', lw=1)
    axes[2].scatter([node], [1], s=24, facecolor='white', edgecolor='#db7b24', zorder=5)
    hall = np.degrees(np.arctan2(ref['h'], ref['r'])) / 3
    axes[2].text(0.5, -0.34, r'$\theta_H/3$ = %.2f°; longitudinal node: full transverse amplitude' % hall,
                 transform=axes[2].transAxes, ha='center', fontsize=7)
    legend(axes[2], loc='upper left', bbox_to_anchor=(-0.12, -0.40))
    scale_text(axes[2], total_scale, 'V m A⁻²')

    allsig = [d['reference']['delta_c1'] * np.cos(3 * phi)
              + d['reference']['delta_c2'] * np.sin(3 * phi) for d in landau]
    allodd = [d['reference']['delta_rho_cos'] * np.cos(3 * phi) for d in landau]
    sscale, oscale = positive_scale(*allsig), positive_scale(*allodd)
    polar_axes(axes[3], 'd', r'Zeeman control: intrinsic $\Delta\sigma_{uuu}^{(2)}$')
    polar_axes(axes[4], 'e', r'Zeeman control: $B$-odd $\Delta\rho_{uuu}^{(2)}$')
    for d, ss, rr in zip(landau, allsig, allodd):
        label = r'$g_z=%+g$' % d['g']
        compare_rose(axes[3], ss, sscale, color(d['g']), label)
        compare_rose(axes[4], rr, oscale, color(d['g']), label)
    for ax in axes[3:5]:
        legend(ax, loc='upper left', bbox_to_anchor=(-0.09, -0.29), ncol=2)
    scale_text(axes[3], sscale, 'A m V⁻²')
    scale_text(axes[4], oscale, 'V m A⁻²')

    sweep = results['g_sweep']
    gg = np.asarray(sweep['g'])
    axes[5].plot(gg, sweep['G'], color='#555555', ls='--', label=r'$\mathcal{G}=1-g_zm_c/(4m_e)$')
    if 'fundamental_projection' in sweep:
        axes[5].plot(gg, sweep['fundamental_projection'], 'o-', ms=3.5,
                     color='#235da8', label='Exact in-phase fundamental / orbital baseline')
    if 'reference_c2' in sweep:
        yy = np.asarray(sweep['reference_c2'])
        zero = np.interp(0.0, gg, yy)
        if abs(zero) > 1e-300:
            axes[5].plot(gg, yy / zero, 's-', ms=3, color='#ad3c24', alpha=0.8,
                         label=r'Exact fixed-field $c_2/c_2(0)$')
    axes[5].axhline(0, color='#555555', lw=0.7)
    axes[5].axvline(18.8, color='#17815b', ls=':', lw=1)
    axes[5].set(xlabel=r'$g_z$', ylabel='Signed relative amplitude',
                title='(f) Orbital–spin competition: guide vs exact loop')
    axes[5].grid(alpha=0.2)
    legend(axes[5], loc='best')
    fig.suptitle('Landau-quantized NQO · orbital response and Zeeman competition\n'
                 r'$B_{\rm ref}=%.2f$ T, $T=5$ K; bulk shunt ratio %.1f; oscillatory response after polynomial background removal'
                 % (meta['B_ref_T'], meta['shunt_ratio']), y=0.985, fontsize=14)
    fig.text(0.5, 0.025, crystal_note + '\nPolar radius = magnitude. (a): red = positive, blue = negative. '
             '(b–e): solid = positive, dashed = negative; colour = mechanism or g_z.\n'
             'Each comparison panel uses a shared scale. Independently background-subtracted Δρ traces need not retain the total-response Hall node shift.',
             ha='center', fontsize=8, linespacing=1.6)
    save(fig, 'fig1_nqo_landau_polar_no_zeeman_vs_zeeman')

    # Figure 2: independent, non-Landau Drude integrals.
    fig = plt.figure(figsize=(15.5, 11.5))
    gs = fig.add_gridspec(2, 3, left=0.06, right=0.96, bottom=0.18,
                          top=0.86, wspace=0.42, hspace=0.77)
    axes = [fig.add_subplot(gs[i // 3, i % 3], projection='polar' if i not in (1, 5) else None)
            for i in range(6)]
    contour = results['contour']
    cp = np.asarray(contour['phi_rad'])
    kk = np.asarray(contour['k_m_inv'])
    sz = np.asarray(contour['sz'])
    polar_axes(axes[0], 'a', r'Zero-field Fermi contour and $s_z$')
    axes[0].set_ylim(0.88, 1.04)
    axes[0].set_yticks([0.90, 0.95, 1.00])
    axes[0].set_yticklabels(['0.90', '0.95', '1.00'], fontsize=7, color='#5b6570')
    axes[0].plot(cp, kk / kk.max(), color='#666666', lw=0.8)
    sc = axes[0].scatter(cp, kk / kk.max(), c=sz, cmap='coolwarm',
                         vmin=-positive_scale(sz), vmax=positive_scale(sz), s=6, zorder=3)
    cb = fig.colorbar(sc, ax=axes[0], fraction=0.035, pad=0.15, shrink=0.65)
    cb.set_label(r'$s_z=\langle\sigma_z\rangle$', fontsize=8)
    axes[0].text(0.5, -0.23, 'radius = kF / max kF; flat sides: |sz| maximum; tips: sz = 0',
                 transform=axes[0].transAxes, ha='center', fontsize=7)
    axes[1].plot(np.degrees(cp), contour['orbital_shift_meV'], color='#235da8',
                 label=r'Orbital moment, $g_z=0$')
    axes[1].plot(np.degrees(cp), contour['zeeman_shift_meV'], color='#ad3c24',
                 label=r'Spin Zeeman, $g_z=+30$')
    axes[1].axhline(0, color='#555555', lw=0.6)
    axes[1].set(xlim=(0, 360), xlabel=r'$\phi_k$ (degrees, Fu frame)',
                ylabel=r'$\delta\varepsilon$ (meV)',
                title='(b) Opposite band-asymmetry mechanisms')
    axes[1].set_xticks(np.arange(0, 361, 60))
    shift_scale = positive_scale(contour['orbital_shift_meV'], contour['zeeman_shift_meV'])
    axes[1].set_ylim(-1.15 * shift_scale, 1.15 * shift_scale)
    axes[1].grid(alpha=0.2)
    legend(axes[1], loc='upper center', bbox_to_anchor=(0.5, -0.22))

    semiclassical = results['semiclassical']
    def entry(g, orb, temperature=5.0):
        candidates = [d for d in semiclassical if abs(d['g'] - g) < 1e-7
                      and int(d['orb']) == orb and abs(d['T_K'] - temperature) < 1e-7]
        return candidates[0] if candidates else None
    mechanisms = [(entry(0, 0), '#555555', 'Unperturbed: exactly zero'),
                  (entry(0, 1), '#235da8', 'Orbital moment only'),
                  (entry(30, 0), '#ad3c24', r'Spin only: $g_z=+30$')]
    mscale = positive_scale(*[d['c1'] for d, _, _ in mechanisms if d is not None])
    polar_axes(axes[2], 'c', r'Drude conductivity: mechanisms, $T=5$ K')
    for d, c, label in mechanisms:
        if d is not None:
            values = d['c1'] * np.cos(3 * phi) + d.get('c2', 0) * np.sin(3 * phi)
            compare_rose(axes[2], values, mscale, c, label)
    axes[2].scatter([0], [0], s=28, color='#333333', zorder=5)
    legend(axes[2], loc='upper left', bbox_to_anchor=(-0.12, -0.29))
    scale_text(axes[2], mscale, 'A m V⁻²')

    combined = [entry(g, 1) for g in [-10, 0, 18.8, 30]]
    cscale = positive_scale(*[d['c1'] for d in combined if d is not None])
    polar_axes(axes[3], 'd', r'Orbital + spin: Drude $\sigma_{uuu}^{(2)}$, $T=5$ K')
    for d in combined:
        if d is not None:
            compare_rose(axes[3], d['c1'] * np.cos(3 * phi), cscale, color(d['g']),
                         r'$g_z=%+g$' % d['g'])
    legend(axes[3], loc='upper left', bbox_to_anchor=(-0.08, -0.29), ncol=2)
    scale_text(axes[3], cscale, 'A m V⁻²')

    thermal = [entry(g, 1, t) for g in [0, 30] for t in [5, 50]]
    tscale = positive_scale(*[d.get('rho_odd_cos', 0) for d in thermal if d is not None])
    polar_axes(axes[4], 'e', r'Smooth Drude: $B$-odd open-circuit resistivity')
    for d in thermal:
        if d is not None:
            compare_rose(axes[4], d.get('rho_odd_cos', 0) * np.cos(3 * phi),
                         tscale, color(d['g']), r'$g_z=%+g$, %g K' % (d['g'], d['T_K']),
                         lw=2.2 if d['T_K'] == 5 else 1.1,
                         alpha=1.0 if d['T_K'] == 5 else 0.6)
    legend(axes[4], loc='upper left', bbox_to_anchor=(-0.1, -0.29), ncol=2)
    scale_text(axes[4], tscale, 'V m A⁻²')

    # Shared cos(3 phi) axes do not imply shared polarity or compensation g.
    axes[5].plot(gg, sweep['bmer_c1_ratio'], 's-', ms=3, color='#235da8',
                 label=r'BMER $c_1(g_z)/c_1(0)$')
    axes[5].plot(gg, sweep['fundamental_projection'], 'o-', ms=3, color='#db7b24',
                 label=r'NQO $\mathrm{Re}[Z(g_z)/Z(0)]$')
    g_nqo = 4 * M_E / results['parameters_SI']['mc']
    g_bmer = (5 / 12) * g_nqo
    axes[5].axhline(0, color='#555555', lw=0.7)
    axes[5].axvline(g_bmer, color='#235da8', ls=':', lw=1)
    axes[5].axvline(g_nqo, color='#db7b24', ls=':', lw=1)
    axes[5].text(g_bmer, 0.98, 'BMER guide\n%.2f' % g_bmer,
                 transform=axes[5].get_xaxis_transform(), ha='right', va='top',
                 fontsize=6.5, color='#235da8')
    axes[5].text(g_nqo, 0.98, r'$\mathcal{G}=0$' + '\n%.2f' % g_nqo,
                 transform=axes[5].get_xaxis_transform(), ha='left', va='top',
                 fontsize=6.5, color='#db7b24')
    axes[5].set(xlabel=r'$g_z$', ylabel='Signed response / orbital baseline',
                title='(f) Shared lobe axes; distinct polarity evolution')
    axes[5].grid(alpha=0.2)
    legend(axes[5], loc='upper center', bbox_to_anchor=(0.5, -0.22))
    # Signed template makes the common lobe alignment explicit without
    # replacing the physically distinct g evolution by identical magnitudes.
    inset = axes[5].inset_axes([0.02, 0.04, 0.28, 0.28], projection='polar')
    signed_template = np.cos(3 * phi)
    for sign, style in [(1, '-'), (-1, '--')]:
        inset.plot(phi, np.where(sign * signed_template >= 0, abs(signed_template), np.nan),
                   style, color='#444444', lw=1)
    inset.set_xticks(np.arange(0, 2*np.pi, np.pi/3))
    inset.set_xticklabels([])
    inset.set_yticks([])
    inset.set_ylim(0, 1.1)
    inset.grid(alpha=0.2)
    inset.set_title(r'$\cos3\phi$ axes', fontsize=6.5, pad=2)
    fig.suptitle('Non-Landau semiclassical Drude BMER · band asymmetry and crystal directions\n'
                 r'$B_z=%.2f$ T; no Lorentz force in nonlinear kernel; exact energy derivatives and thermal integration'
                 % meta['B_ref_T'], y=0.985, fontsize=14)
    fig.text(0.5, 0.025, crystal_note + '\n(a): colour = signed spin s_z; radial axis is zoomed. '
             '(c–e) and inset: solid = positive, dashed = negative; colour = mechanism or g_z.\n'
             '(f): signed Cartesian amplitudes; dotted lines mark weak-warping cancellation guides. Each polar comparison uses a shared scale.',
             ha='center', fontsize=8, linespacing=1.6)
    save(fig, 'fig2_bmer_drude_polar_non_landau')

    # Figure 3: comparisons remain unscaled in the amplitude panel; shape plots
    # explicitly identify their separate normalizations.
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.1, top=0.86,
                        wspace=0.28, hspace=0.78)
    xx = np.asarray(base['x_invT'])
    exact1 = np.asarray(base['delta_c1'])
    exact2 = np.asarray(base['delta_c2'])
    lk1 = np.asarray(base['lk_c1'])
    lk2 = np.asarray(base['lk_c2'])
    phase_case = min(landau, key=lambda d: abs(d['g'] - 30))
    phase_exact = np.asarray(phase_case['delta_c2'])
    phase_leading = np.asarray(phase_case['lk_c2'])
    phase_feff = np.asarray(phase_case['lk_feff_c2'])
    axes[0, 0].plot(xx, phase_exact / positive_scale(phase_exact), color='#235da8', label='Exact loop, own maximum')
    axes[0, 0].plot(xx, phase_leading / positive_scale(phase_leading), '--', color='#ad3c24', label='Leading NL-LK, own maximum')
    axes[0, 0].plot(xx, phase_feff / positive_scale(phase_feff), '-.', color='#17815b', label=r'$F_{\rm eff}$ NL-LK, own maximum')
    axes[0, 0].set(xlabel=r'$1/|B_z|$ (T$^{-1}$)', ylabel='Separately normalized response',
                    title=r'(a) Phase comparison: $g_z=%+g$, $\Delta c_2$' % phase_case['g'])
    axes[0, 0].axvline(1 / meta['B_ref_T'], color='#555555', ls=':', lw=1)
    legend(axes[0, 0], loc='upper center', bbox_to_anchor=(0.5, -0.25))
    axes[0, 1].plot(xx, exact1, color='#ad3c24', label=r'Exact $\Delta c_1$')
    axes[0, 1].plot(xx, exact2, color='#235da8', label=r'Exact $\Delta c_2$')
    axes[0, 1].plot(xx, lk1, '--', color='#ad3c24', label=r'Leading NL-LK $\Delta c_1$')
    axes[0, 1].plot(xx, lk2, '--', color='#235da8', label=r'Leading NL-LK $\Delta c_2$')
    axes[0, 1].plot(xx, base['lk_feff_c1'], ':', color='#ad3c24', label=r'$F_{\rm eff}$ NL-LK $\Delta c_1$')
    axes[0, 1].plot(xx, base['lk_feff_c2'], ':', color='#235da8', label=r'$F_{\rm eff}$ NL-LK $\Delta c_2$')
    axes[0, 1].set(xlabel=r'$1/|B_z|$ (T$^{-1}$)', ylabel=r'Conductivity (A m V$^{-2}$)',
                    title=r'(b) Orbital ($g_z=0$) absolute amplitudes; no rescaling')
    axes[0, 1].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    legend(axes[0, 1], ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.25))
    fft = base['fft']
    frequencies = np.asarray(fft['frequencies_T'])
    axes[1, 0].plot(frequencies, fft['amplitude_c1'], color='#ad3c24', label=r'$\Delta c_1$')
    axes[1, 0].plot(frequencies, fft['amplitude_c2'], color='#235da8', label=r'$\Delta c_2$')
    F = meta.get('F_T', 28.06)
    axes[1, 0].axvline(F, color='#555555', ls=':', label='Warped Onsager F = %.2f T' % F)
    axes[1, 0].set(xlim=(0, min(100, float(frequencies.max()))), xlabel='Frequency (T)',
                    ylabel=r'Window-corrected FFT amplitude (A m V$^{-2}$)',
                    title='(c) Uniform inverse-field FFT (finite-window resolution)')
    axes[1, 0].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    legend(axes[1, 0])
    for d in landau:
        z = d['fft']['Z_c2']
        axes[1, 1].scatter(z[0], z[1], color=color(d['g']), s=45,
                            label=r'$g_z=%+g$' % d['g'])
    axes[1, 1].axhline(0, color='#777777', lw=0.7)
    axes[1, 1].axvline(0, color='#777777', lw=0.7)
    axes[1, 1].set(xlabel='Re fundamental coefficient (A m V⁻²)',
                    ylabel='Im fundamental coefficient (A m V⁻²)',
                    title=r'(d) Exact complex fundamental: compensation residual')
    axes[1, 1].ticklabel_format(axis='both', style='sci', scilimits=(0, 0))
    legend(axes[1, 1])
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle('Quantum-loop / analytical NL-LK cross-check and independent Fourier extraction\n'
                 r'Leading NL-LK and $F_{\rm eff}$ phase channel retain their unfitted amplitudes',
                 fontsize=13, y=0.97)
    fig.text(0.5, 0.02, 'All axes show signed coefficients or magnitudes as labelled; line style identifies the calculation, not response polarity.\n'
             'Exact symmetry, quadrature, basis-cutoff, and finite-grid residuals are saved in verification_report.json.',
             ha='center', fontsize=8)
    save(fig, 'fig3_nqo_lk_fft_verification')


if __name__ == "__main__":
    main()
