"""Analytic constant-tau, electron-like circular-sheet transport coefficients.

SI units; no spin degeneracy; j^(2)=sigma^(2):EE without a factorial.
The optional intrinsic linear Hall terms use the smooth two-band/Fermi-line
reference discussed in derivation.tex. They are not a claim of a UV-complete
surface Hall conductivity. The nonlinear functions describe the intraband
SN sector, linear in the anisotropic geometry/Zeeman insertions, with the
isotropic Lorentz operator resummed to all orders.
"""
import numpy as np
from scipy.constants import elementary_charge as e, hbar, physical_constants

MU_B = physical_constants['Bohr magneton'][0]


def F(beta, eta):
    x = np.asarray(beta)
    t = np.asarray(eta)
    den = (1+x*x)**2*(1+4*x*x)**2
    f1 = -((16*t*t-84*t+100)*x**4+(10*t*t-45*t+75)*x*x+3*t+5)/(8*den)
    f1 = f1+1j*x*((12*t*t-60*t+80)*x**4+(17*t*t-87*t+110)*x*x+2*t*t-9*t+15)/(4*den)
    f2 = -((16*t*t-100*t+144)*x**4+(10*t*t-55*t+120)*x*x+3*t+12)/(8*den)
    f2 = f2+1j*x*((12*t*t-72*t+120)*x**4+(17*t*t-104*t+162)*x*x+2*t*t-11*t+24)/(4*den)
    fd = ((20-8*t)*x**4+15*x*x+2*t+1)/(8*den)
    fd = fd+1j*x*((4*t-16)*x**4+(7*t-22)*x*x-3)/(4*den)
    return f1, f2, fd


def sheet(kf, a, b, tau, B, lam, g_s=0., band=1, intrinsic_hall_reference=False):
    """a=hbar**2/(2*m*), b=hbar*vF>0, lambda in J m^3, kf in m^-1.

    band=+/-1; requires q=2*a*kf+band*b>0. For a low-energy single upper
    sheet use band=1. For a two-sheet perturbative completion with mu>0,
    sum both sheets and specify the ultraviolet cutoff: the nonzero-lambda
    unbounded lower continuum band has divergent particle density.
    """
    if band not in (-1, 1) or min(kf,b,tau)<=0:
        raise ValueError('Require band=+/-1 and positive kf,b,tau.')
    q=2*a*kf+band*b
    if q<=0:
        raise ValueError('This closed form requires an electron-like sheet q>0.')
    beta=e*B*tau*q/(hbar*hbar*kf)
    eta=2*a*kf/q
    delta=.5*g_s*MU_B*B
    f1,f2,fd=F(beta,eta)
    scale=e**3*tau*tau/(2*np.pi*hbar**3)
    pieces={'orbital_moment':scale*(-e*lam*B/hbar)*f1,
            'phase_space':scale*(band*e*lam*B/(hbar*b))*q*fd,
            'spin_zeeman':scale*(band*lam*delta/b)*kf*f2}
    sigma0=e*e*tau*kf*q/(4*np.pi*hbar*hbar)
    sigma_yx=sigma0*beta/(1+beta*beta)
    hall_gyn=hall_z=0.
    if intrinsic_hall_reference:
        hall_gyn=e**3*B/(16*np.pi*hbar*hbar)*(1/kf**2-4*band*a/(b*kf))
        hall_z=band*e*e*delta/(4*np.pi*hbar*b*kf)
        sigma_yx+=hall_gyn+hall_z
    return {'beta':beta,'eta':eta,'sigma_xx':sigma0/(1+beta*beta),
            'sigma_yx':sigma_yx,'sigma_yx_GYN_reference':hall_gyn,
            'sigma_yx_Z_reference':hall_z,'K_channels':pieces,'K':sum(pieces.values())}


def angular(K, phi):
    """Return sigma_parallel^(2), sigma_perp^(2), for real DC E."""
    rotated=K*np.exp(-3j*np.asarray(phi))
    return rotated.real, rotated.imag
