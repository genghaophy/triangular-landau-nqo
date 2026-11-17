"""Independent, nonperturbative energy-contour BTE check (e=hbar=tau=1).

The actual warped energy contours and D enter an angular collocation solve.
Central differences in the warping amplitude are compared with the analytic
linearized result; two-temperature Richardson extrapolation removes T**2.
No analytic Fourier recursion from derive_beta.py is used in this solver.
"""
from pathlib import Path
import json
import numpy as np
import sympy as sp
from scipy.special import expit
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline


def coefficients():
    data = json.loads((Path(__file__).resolve().parent / 'data' / 'boltzmann_collocation_reference.json').read_text())
    beta, eta = sp.symbols('beta eta', real=True)
    return {name: sp.lambdify((beta, eta), sp.sympify(row['complex'],
            locals={'beta': beta, 'eta': eta}), 'numpy') for name, row in data.items()}


def current(a, b, kf, beta, amp, channel, temperature, phi=0., ne=401, nt=48):
    """Return j1,j2 with unit e*tau/hbar, using exact perturbed contours."""
    mu = a*kf*kf+b*kf
    qf = b+2*a*kf
    c = beta*kf/qf
    energy = np.linspace(mu-20*temperature, mu+20*temperature, ne)
    if energy[0] <= 0:
        raise ValueError('The energy mesh must stay away from the Dirac point.')
    theta = 2*np.pi*np.arange(nt)/nt
    harmonic = np.fft.fftfreq(nt, 1/nt)
    diff = np.fft.ifft(1j*harmonic[:, None]*np.fft.fft(np.eye(nt), axis=0), axis=0).real
    co, si, co3, si3 = np.cos(theta), np.sin(theta), np.cos(3*theta), np.sin(3*theta)
    aa = a + (amp*co3 if channel == 'w2' else np.zeros(nt))
    bb = b + (amp*co3 if channel == 'w1' else np.zeros(nt))
    # Stable positive root of aa*k**2+bb*k=energy, including aa=0.
    kr = 2*energy[:, None]/(bb+np.sqrt(bb*bb+4*aa*energy[:, None]))
    qr = 2*aa*kr+bb
    w = kr if channel == 'w1' else kr*kr if channel == 'w2' else np.zeros_like(kr)
    eth = -3*amp*w*si3
    vx = qr*co-eth*si/kr
    vy = qr*si+eth*co/kr
    ve = vx*np.cos(phi)+vy*np.sin(phi)
    d = 1+(amp*co3 if channel == 'D' else np.zeros(nt))
    operator = np.eye(nt)[None, :, :] + (c*qr/(kr*d))[:, :, None]*diff[None, :, :]
    occupation = expit((mu-energy)/temperature)
    fprime = -occupation*(1-occupation)/temperature
    f1 = np.linalg.solve(operator, (ve*fprime[:, None]/d)[..., None])[..., 0]
    radial = CubicSpline(energy, f1, axis=0)(energy, 1)
    angular = f1 @ diff.T
    source2 = (ve*radial+np.sin(phi-theta)*angular/kr)/d
    f2 = np.linalg.solve(operator, source2[..., None])[..., 0]
    jac = kr/qr
    # D cancels against D^{-1} in dot r, exactly, for the normal current.
    def integrate(f):
        angle = np.mean((vx+1j*vy)*f*jac, axis=1)/(2*np.pi)
        return -simpson(angle, x=energy)
    return integrate(f1), integrate(f2)


def linearized_numeric(a,b,kf,beta,channel,T,phi=0.,amp=2e-5,ne=401):
    plus = current(a,b,kf,beta,amp,channel,T,phi,ne)
    minus = current(a,b,kf,beta,-amp,channel,T,phi,ne)
    return (plus[1]-minus[1])/(2*amp)


def run():
    fun = coefficients()
    records=[]
    # The cases cover positive/negative B, beta=0, beta>1, both dispersions,
    # all three channels and a non-axis measurement angle.
    cases=[(0.,1.,1.2,0.,0.),(0.,1.,1.2,.7,0.),
           (.27,1.1,.9,-.45,0.),(.27,1.1,.9,1.6,.371),
           (.7,-.8,2.,.6,.293)]
    for a,b,kf,beta,phi in cases:
        q=b+2*a*kf
        eta=2*a*kf/q
        mu=a*kf*kf+b*kf
        T=mu*.009
        for channel,scale in [('w1',1.),('w2',kf),('D',q)]:
            expected=fun[channel](beta,eta)*scale/(2*np.pi)*np.exp(-2j*phi)
            warm=linearized_numeric(a,b,kf,beta,channel,T,phi)
            cold=linearized_numeric(a,b,kf,beta,channel,T/2,phi)
            extrap=(4*cold-warm)/3
            relative=float(abs(extrap-expected)/max(abs(expected),1e-14))
            row={'a':a,'b':b,'kf':kf,'beta':beta,'phi':phi,'channel':channel,
                 'analytic':[float(expected.real),float(expected.imag)],
                 'numeric_extrapolated':[float(extrap.real),float(extrap.imag)],
                 'relative_error':relative}
            records.append(row)
            print(f'{channel:2s} beta={beta:5.2f} eta={eta:.3f} phi={phi:.3f}: relerr={relative:.3e}',flush=True)
            assert relative < 1e-4, row
        # Independent unperturbed linear Drude tensor check.
        lin,_=current(a,b,kf,beta,0.,'D',T/2,phi)
        expected_lin=kf*q/(4*np.pi)/(1-1j*beta)*np.exp(1j*phi)
        assert abs(lin-expected_lin)/abs(expected_lin)<1e-3
    output={'method':'full contour angular collocation; amplitude central difference; T^2 extrapolation',
            'max_relative_error':max(r['relative_error'] for r in records),'checks':records}
    Path('contour_validation.json').write_text(json.dumps(output,indent=2))
    return output


if __name__=='__main__':
    run()
