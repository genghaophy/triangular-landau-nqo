"""Finite-basis TI dipole-loop calculations and analytical NLLK benchmark [Eq. (6)].

All calculations in this module use dimensionless units e=hbar=v_F=1.
No amplitude, frequency, phase, or sign is fitted to the exact calculation.
"""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import savgol_filter
plt.rcParams['legend.frameon']=False

SRC = Path(__file__).resolve().parent
_REPO_ROOT = str(SRC.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from nqo_core.models import build_warped_dirac_system
from nqo_core.nllk import lifshitz_kosevich_thermal as thermal
from nqo_core.nllk import nllk_dirac_dimensionless
from nqo_core.quantum_kinetic import dipole_loop_sigma2
CACHE = SRC / 'data' / 'figS3_nllk_zeeman_cache.npz'
MU = np.sqrt(80.)
FREQUENCY = MU**2/2
LAMBDA = 2.e-5
NLL = 100
TEMPERATURES = (0., .008, .016)
GAMMAS = (.025, .04, .065)
INK = '#141A24'
GRID = '#CBD5E1'
INDIGO, TEAL, RED = '#281E68', '#0F766E', '#B5381A'
ROYAL_BLUE, CRIMSON = '#1E40AF', '#B91C1C'
HOUSE_DIV_CMAP = LinearSegmentedColormap.from_list(
    'house_div',
    ['#1E3A8A', '#2563EB', '#93C5FD', '#FFFFFF', '#FCA5A5', '#DC2626', '#991B1B'],
)


def nllk(invB, temperature=0., gamma=.04, zeta=0., phi=0., pmax=24):
    """Exact Main Text Eqs. (6) & (9) in e=hbar=vF=1, delegated to ``nqo_core``."""
    return nllk_dirac_dimensionless(
        invB, mu=float(MU), lam_w=LAMBDA, temperature=temperature,
        gamma=gamma, zeta=zeta, phi=phi, pmax=pmax,
    )


def ti_dipoles(B, nll=NLL):
    """Full two-band Peierls Hamiltonian [Main Text Eq. (8)], delegated to ``nqo_core``."""
    sys_d = build_warped_dirac_system(
        n_osc=nll, lam_w=LAMBDA, sB=+1, B=float(B), paired_cutoff=False
    )
    return sys_d.evals, sys_d.eta_eigenbasis(0.0)


def spectral_loop(E, eta, B, nodes, gamma):
    """Complete finite-basis Main Text Eq. (3) loop, delegated to ``nqo_core``."""
    return np.asarray(dipole_loop_sigma2(E, eta, float(B), nodes, float(gamma)))


def exact_at_field(B, nll=NLL):
    E,eta = ti_dipoles(B,nll)
    u,w = np.polynomial.legendre.leggauss(48)
    u = 16*u
    w = 16*w/(4*np.cosh(u/2)**2)
    out = []
    for T,G in [(T,.04) for T in TEMPERATURES]+[(0.,G) for G in GAMMAS]:
        nodes,weights = (MU+T*u,w) if T>0 else (np.array([MU]),np.ones(1))
        out.append(float(np.dot(weights,spectral_loop(E,eta,B,nodes,G))))
    return out


def compute():
    invB = np.linspace(.8,1.1,241)
    values=[]
    for i,x in enumerate(invB):
        values.append(exact_at_field(1/x))
        if i%40==0:
            print(f'S3 full two-band Eq. (3): {i+1}/{len(invB)} fields',flush=True)
    values=np.asarray(values).T
    # Common linear high-pass operator: five oscillation periods, cubic smooth
    # background, applied identically to numerical and analytical traces.
    # This is background removal, never a fitted amplitude or phase alignment.
    analytic=np.array([nllk(invB,T,.04) for T in TEMPERATURES]+
                      [nllk(invB,0.,G) for G in GAMMAS])
    osc=values-savgol_filter(values,101,3,axis=1)
    model=analytic-savgol_filter(analytic,101,3,axis=1)
    convergence=[]
    for x in invB[[50,120,190]]:
        a=exact_at_field(1/x,100)[0]
        b=exact_at_field(1/x,128)[0]
        convergence.append(abs(a-b)/max(abs(b),1e-30))
    np.savez_compressed(CACHE,invB=invB,exact=values,osc=osc,analytic=analytic,
                        model=model,convergence=np.array(convergence))
    return dict(np.load(CACHE))


def build_s3(recompute=False):
    d=compute() if recompute or not CACHE.exists() else dict(np.load(CACHE))
    x=d['invB']
    d['analytic']=np.array([nllk(x,T,.04) for T in TEMPERATURES]+
                           [nllk(x,0.,G) for G in GAMMAS])
    d['model']=d['analytic']-savgol_filter(d['analytic'],101,3,axis=1)
    scale=max(abs(d['model'][0]))
    style={'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9.8,
           'axes.labelsize':10.2,'axes.titlesize':10.4,'xtick.labelsize':9.2,
           'ytick.labelsize':9.2,'legend.fontsize':8.5,'legend.frameon':False,
           'axes.linewidth':.90,'axes.edgecolor':INK,'text.color':INK,
           'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
           'xtick.direction':'in','ytick.direction':'in','xtick.top':True,
           'ytick.right':True,'xtick.major.size':3.6,'ytick.major.size':3.6,
           'xtick.major.width':.80,'ytick.major.width':.80,
           'xtick.major.pad':3.2,'ytick.major.pad':3.2,
           'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':True}
    with plt.rc_context(style):
        fig,axs=plt.subplots(2,2,figsize=(10,8))
        fig.subplots_adjust(left=.10,right=.97,bottom=.095,top=.93,hspace=.43,wspace=.46)
        titles=['Thermal damping: NLLK vs. full loop',
                'Disorder damping: NLLK vs. full loop',
                'Orbital–Zeeman phase diagram',
                'Distinct compensation thresholds']
        for ax,label,title in zip(axs.flat,'abcd',titles):
            ax.set_title(title,loc='left',fontsize=10.4,pad=7,color=INK)
            ax.text(-.14,1.03,f'({label})',transform=ax.transAxes,
                    fontsize=11.2,fontweight='bold',va='bottom',ha='left',color=INK)
        colors=(INDIGO,TEAL,RED)
        for j,(T,col) in enumerate(zip(TEMPERATURES,colors)):
            offset=3.2*(2-j)
            axs[0,0].axhline(offset,color=GRID,lw=.6,zorder=0)
            axs[0,0].plot(x,d['model'][j]/scale+offset,color=col,lw=1.6,
                          label=rf'$k_BT={T:g}$')
            axs[0,0].plot(x[::4],d['osc'][j,::4]/scale+offset,'o',mfc='white',
                          mec=col,ms=3.0,mew=.85)
        axs[0,0].set(xlabel=r'$1/B_z$ (natural units)',ylabel=r'$\Delta\sigma^{(2)}$ / common scale + offset',
                     xlim=(.8,1.1),ylim=(-1.4,10.9))
        axs[0,0].set_xticks([.85,.95,1.05])
        axs[0,0].set_yticks([0,3,6,9])
        axs[0,0].legend(frameon=False,fontsize=8.5,loc='upper center',ncol=3,
                        columnspacing=.9,handlelength=1.4,handletextpad=.4)
        for j,(G,col) in enumerate(zip(GAMMAS,colors)):
            idx=3+j
            local=max(abs(d['model'][idx]));offset=3.2*(2-j)
            axs[0,1].axhline(offset,color=GRID,lw=.6,zorder=0)
            axs[0,1].plot(x,d['model'][idx]/local+offset,color=col,lw=1.6,label=rf'$\Gamma={G:g}$')
            axs[0,1].plot(x[::4],d['osc'][idx,::4]/local+offset,'o',mfc='white',mec=col,ms=3.0,mew=.85)
        axs[0,1].set(xlabel=r'$1/B_z$ (natural units)',ylabel=r'$\Delta\sigma^{(2)}$ / NLLK scale + offset',
                     xlim=(.8,1.1),ylim=(-1.4,10.9))
        axs[0,1].set_xticks([.85,.95,1.05])
        axs[0,1].set_yticks([0,3,6,9])
        axs[0,1].legend(frameon=False,loc='upper center',fontsize=8.5,ncol=3,
                        columnspacing=.9,handlelength=1.4,handletextpad=.4)
        z=np.linspace(0,1.8,181)
        mapdata=(1-z[:,None])*nllk(x)[None,:]/scale
        im=axs[1,0].pcolormesh(x,z,mapdata,cmap=HOUSE_DIV_CMAP,vmin=-1,vmax=1,shading='auto',rasterized=True)
        axs[1,0].axhline(1,color=INK,ls='--',lw=1.35)
        axs[1,0].set(xlabel=r'$1/B_z$ (natural units)',ylabel=r'$\zeta=g_zm_c/(4m_e)$',
                     xlim=(.8,1.1),ylim=(0,1.8))
        axs[1,0].set_xticks([.85,.95,1.05])
        axs[1,0].set_yticks([0.0,0.5,1.0,1.5])
        cb=fig.colorbar(im,ax=axs[1,0],pad=.028,fraction=.045,ticks=[-1,0,1])
        cb.ax.tick_params(direction='in',length=2.8,width=.75,labelsize=8.8)
        cb.outline.set_linewidth(.85)
        cb.ax.set_title('norm.',fontsize=9.2,pad=7,color=INK)
        axs[1,1].axvspan(.5,1,color='#E2E8F0',alpha=0.75,zorder=0)
        axs[1,1].axhline(0,color=GRID,lw=.7,zorder=1)
        axs[1,1].plot(z,1-2*z,color=RED,lw=1.9,label=r'Weak field: $1-2\zeta$')
        axs[1,1].plot(z,1-z,color=INDIGO,lw=1.9,label=r'NLLK: $1-\zeta$')
        axs[1,1].plot([.5,1],[0,0],'o',color=INK,ms=4.3,zorder=4)
        axs[1,1].set(xlabel=r'$\zeta=g_zm_c/(4m_e)$',ylabel='Signed amplitude / orbital value',
                     xlim=(0,1.8),ylim=(-2.7,1.25))
        axs[1,1].set_xticks([0.0,0.5,1.0,1.5])
        axs[1,1].set_yticks([-2,-1,0,1])
        axs[1,1].legend(frameon=False,fontsize=8.6,loc='lower left')
    interior=slice(50,-50)
    errors=[]
    for a,b in zip(d['osc'],d['model']):
        errors.append(float(np.linalg.norm((a-b)[interior])/np.linalg.norm(b[interior])))
    diagnostics={
        'method':'full two-band Peierls eigenstates; complete finite-basis dipole Eq5; finite-T Gauss quadrature; closed-form Eq6',
        'units':'e=hbar=vF=1; kBT and Gamma in the same energy units',
        'parameters':{'mu':float(MU),'F':float(FREQUENCY),'lambda_w':LAMBDA,'N_LL':NLL,
                      'temperatures_kBT':TEMPERATURES,'Gamma':GAMMAS,'pmax':24},
        'background_filter':'same 101-point cubic Savitzky-Golay subtraction for both formulae',
        'interior_relative_RMS_difference':errors,
        'N100_N128_relative_difference_3_fields':d['convergence'].tolist(),
        'compensation_node_zeta':1.,'weak_field_zero_zeta':.5}
    return fig,diagnostics


build_figS3 = build_s3
