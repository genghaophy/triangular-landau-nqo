#!/usr/bin/env python3
"""Independent, read-only numerical audit of plot_figS3_nllk_zeeman_phase.py.

Rebuilds the manuscript TI Hamiltonian in spin-major Pauli blocks and evaluates
literal Eq. (5) with all three indices, independently of the source matrix
contraction. Independently transcribes literal Eq. (6). No sign/phase/amplitude
correction is applied to either curve. Only this script's JSON is written.
"""
from pathlib import Path
import os
import sys
import tempfile
import json
import hashlib
import numpy as np

SRC = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'nqo-mplconfig'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'nqo-cache'))
sys.path.insert(0, str(SRC))
import plot_figS3_nllk_zeeman_phase as source


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independent_spin_major(n, B, lambda_w):
    a = np.diag(np.sqrt(np.arange(1, n)), 1).astype(complex)
    pplus = np.sqrt(2*B)*a.T
    pminus = pplus.T
    warping = .5*lambda_w*(pplus@pplus@pplus+pminus@pminus@pminus)
    # H=Pi_x sigma_y-Pi_y sigma_x+lambda(Pi_+^3+Pi_-^3)sigma_z/2.
    H = np.block([[warping, -1j*pminus], [1j*pplus, -warping]])
    # eta_x=Pi_y/B for B>0; [eta_x,Pi_x]=i.
    eta_x = np.kron(np.eye(2), -1j*(pplus-pminus)/(2*B))
    energies, coefficients = np.linalg.eigh(H)
    return energies, coefficients.conj().T@eta_x@coefficients


def independent_literal_eq5(energies, eta, B, mu, gamma):
    epsilon = mu-energies+1j*gamma
    propagator = 1/epsilon
    result = 0.
    for alpha in range(len(energies)):
        # Each array element is one explicit beta,gamma term of the literal sum.
        weight = (2*epsilon[alpha]*propagator[None, :]
                  -2*epsilon[alpha]**2*propagator[:, None]*propagator[None, :]
                  +epsilon[alpha]**2*propagator[:, None]**2)
        dipoles = eta[alpha, :, None]*eta*eta[:, alpha][None, :]
        result += (-propagator[alpha].imag/np.pi)*np.sum(weight*dipoles).imag
    return float(B/(2*np.pi)*result)


def independent_literal_eq6(inverse_field, mu, lambda_w, temperature, gamma):
    B = 1/inverse_field
    hbar_omega = B/mu
    broadening = gamma/hbar_omega
    value = np.zeros_like(B)
    for p in range(1, 25):
        argument = p*2*np.pi**2*temperature/hbar_omega
        rt = (np.ones_like(B) if temperature == 0
              else argument/np.sinh(argument))
        prefactor = (3*B**2/2*p*broadening
                     /(hbar_omega**4*(1+broadening**2)*(1+4*broadening**2)))
        amplitude = lambda_w*(1+2*broadening**2-2*np.pi*p*broadening**3)
        phase = 2*np.pi*p*(mu*mu/2)*inverse_field
        value += (-1)**p*rt*np.exp(-2*np.pi*p*broadening)*prefactor*amplitude*np.cos(phase)
    return value


def main():
    source_path = SRC/'plot_figS3_nllk_zeeman_phase.py'
    before = sha(source_path)
    mu, lambda_w, n, inverse_field, gamma = np.sqrt(80.), 2.e-5, 100, .95, .04
    assert source.MU == mu and source.LAMBDA == lambda_w and source.NLL == n
    B = 1/inverse_field
    energies, eta = independent_spin_major(n, B, lambda_w)
    literal = independent_literal_eq5(energies, eta, B, mu, gamma)
    source_E, source_eta = source.ti_dipoles(B, n)
    contracted = float(source.spectral_loop(source_E, source_eta, B, [mu], gamma)[0])
    quadrature = []
    for T in (.008, .016):
        values = {}
        for count in (48, 96, 192):
            u, w = np.polynomial.legendre.leggauss(count)
            u, w = 16*u, 16*w
            w = w/(4*np.cosh(u/2)**2)
            values[str(count)] = float(w@source.spectral_loop(
                source_E, source_eta, B, mu+T*u, gamma))
        quadrature.append(dict(temperature=T, values=values,
            relative_48_to_192=float(abs(values['48']-values['192'])/abs(values['192']))))
    with np.load(source.CACHE, allow_pickle=False) as raw:
        cache = {k: raw[k] for k in raw.files}
    cases = [(T, .04) for T in (0., .008, .016)]+[(0., G) for G in (.025, .04, .065)]
    independent_analytic = np.array([independent_literal_eq6(cache['invB'], mu, lambda_w, T, G)
                                    for T, G in cases])
    mismatches = []
    interior = slice(50, -50)
    for (T, G), exact, model in zip(cases, cache['osc'], cache['model']):
        e, m = exact[interior], model[interior]
        mismatches.append(dict(temperature=T, gamma=G,
            correlation=float(np.corrcoef(e, m)[0, 1]),
            norm_ratio=float(np.linalg.norm(e)/np.linalg.norm(m)),
            relative_difference_norm=float(np.linalg.norm(e-m)/np.linalg.norm(m))))
    after = sha(source_path)
    result = dict(
        audit='Independent implementation checks; this does not certify Eq5/Eq6 agreement',
        source_path=str(source_path), source_sha256_before=before,
        source_sha256_after=after, source_unchanged=before == after,
        cache_path=str(source.CACHE), cache_sha256=sha(source.CACHE),
        script_sha256=sha(__file__),
        parameters=dict(mu=float(mu), lambda_w=lambda_w, N_LL=n,
                        full_state_count=2*n, inverse_field=inverse_field, gamma=gamma),
        eq5=dict(independent='spin-major Hamiltonian and explicit alpha,beta,gamma sum',
                 literal_value=literal, source_contraction_value=contracted,
                 absolute_difference=abs(literal-contracted),
                 relative_difference=abs(literal-contracted)/abs(literal),
                 maximum_energy_difference=float(np.max(abs(energies-source_E)))),
        eq6=dict(independent='literal manuscript Eq6 at phi=0, zeta=0; 24 harmonics',
                 maximum_difference_all_six_cases=float(np.max(abs(independent_analytic-cache['analytic'])))),
        cached_exact_midpoint_difference=float(contracted-cache['exact'][0, 120]),
        eq5_eq6_interior_comparison=mismatches,
        thermal_quadrature=quadrature,
        limitations=['The Eq5 implementation check is at one field with all 200 states.',
                     'Quadrature convergence is checked at one field for both nonzero temperatures.',
                     'The discrepancy is retained; no fit or convention change has been used to align curves.'])
    path = Path(__file__).with_suffix('.json')
    path.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
