"""Constant-current inversion of a C3-covariant quadratic conductivity.

Conventions: sigma1=[[S,-H],[H,S]], j_+=z E_+ + K E_-**2,
z=S+iH.  No factorial is included in the quadratic coefficient.
The general functions accept the total H, including intrinsic Hall terms.
"""
import numpy as np


def nonlinear_resistivity(K, S, H):
    """Return R with E_+^(2)=R J_-**2, exact to second order in J."""
    S, H = np.asarray(S), np.asarray(H)
    norm2 = S*S+H*H
    if np.any(norm2 == 0):
        raise ValueError('The linear conductivity must be invertible.')
    return -np.asarray(K)*(S+1j*H)/norm2**2


def angular_resistivity(K, S, H, phi):
    """Linear/quadratic longitudinal and transverse coefficients for J at phi.

    E_parallel=rho1_parallel J+rho2_parallel J**2; likewise perpendicular.
    The transverse unit vector is (-sin(phi),cos(phi)).
    """
    norm2 = np.asarray(S)**2+np.asarray(H)**2
    R = nonlinear_resistivity(K,S,H)
    projected = R*np.exp(-3j*np.asarray(phi))
    return {'rho1_parallel':np.asarray(S)/norm2,
            'rho1_perp':-np.asarray(H)/norm2,
            'rho2_parallel':projected.real,
            'rho2_perp':projected.imag,
            'R':R,
            'theta_H':np.arctan2(H,S)}


def drude_nonlinear_resistivity(K, sigma0, beta):
    """Pure-Drude linear tensor only; use general form if extra Hall is kept."""
    if np.any(np.asarray(sigma0) == 0):
        raise ValueError('sigma0 must be nonzero.')
    beta=np.asarray(beta)
    return -np.asarray(K)*(1+beta*beta)*(1+1j*beta)/np.asarray(sigma0)**3
