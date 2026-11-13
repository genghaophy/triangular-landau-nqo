"""Finite-basis TI dipole-loop calculations and literal manuscript NL-LK formula.

All calculations in this module use e=hbar=v_F=1.  This makes the comparison
independent of the dimensional-prefactor ambiguity in the manuscript Eq. (6).
No amplitude, frequency, phase, or sign is fitted to the exact calculation.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import savgol_filter
plt.rcParams['legend.frameon']=False

SRC = Path(__file__).resolve().parent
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


def thermal(x):
    x = np.asarray(x)
    return np.divide(x, np.sinh(np.clip(x, 0., 700.)),
                     out=np.ones_like(x, dtype=float), where=abs(x)>1e-10)


def nllk(invB, temperature=0., gamma=.04, zeta=0., phi=0., pmax=24):
    """Exact Eq. (6) in e=hbar=vF=1, with kappa=0 and lambda fixed."""
    invB = np.asarray(invB)
    B = 1/invB
    sB = np.sign(B)
    hw = np.abs(B)/MU
    g = gamma/hw
    lamT = 2*np.pi**2*temperature/hw
    value = np.zeros_like(B, dtype=float)
    for p in range(1, pmax+1):
        kp = 1.5*B**2*p*LAMBDA*(1-zeta)*g/(hw**4*(1+g*g)*(1+4*g*g))
        ang = sB*g*np.cos(3*phi)+(1+2*g*g)*np.sin(3*phi)
        phase = 2*np.pi*p*FREQUENCY*np.abs(invB)
        value -= thermal(p*lamT)*np.exp(-2*np.pi*p*g)*kp*ang*np.sin(phase)
    return value


def ti_dipoles(B, nll=NLL):
    """Full two-band Peierls Hamiltonian; no intraband projection."""
    a = np.diag(np.sqrt(np.arange(1,nll)),1).astype(complex)
    pp, pm = np.sqrt(2*B)*a.conj().T, np.sqrt(2*B)*a
    px, py = (pp+pm)/2, (pp-pm)/(2j)
    sx = np.array([[0,1],[1,0]],complex)
    sy = np.array([[0,-1j],[1j,0]],complex)
    sz = np.diag([1.,-1.])
    H = np.kron(px,sy)-np.kron(py,sx)+.5*LAMBDA*np.kron(pp@pp@pp+pm@pm@pm,sz)
    ep = -1j*np.sqrt(2/B)*a.conj().T
    E,U = np.linalg.eigh(H)
    ex = U.conj().T@np.kron((ep+ep.conj().T)/2,np.eye(2))@U
    return E,ex


def spectral_loop(E, eta, B, nodes, gamma):
    """Complete finite-basis Eq. (5), contracted before the energy integral."""
    P = (eta@eta)*eta.T
    result = []
    for energy in nodes:
        eps = energy-E+1j*gamma
        d = 1/eps
        R = eta*d[None,:]
        loop = (2*eps*(P@d)-2*eps**2*np.sum((R@R)*eta.T,axis=1)
                +eps**2*(P.T@(d*d)))
        result.append(B/(2*np.pi)*np.dot(-d.imag/np.pi,loop.imag))
    return np.asarray(result)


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
            print(f'S3 full two-band Eq. (5): {i+1}/{len(invB)} fields',flush=True)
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
    np.savez_compressed(CACHE,**d)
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
        titles=['Thermal damping: Eqs. (2) and (3)',
                'Disorder damping: Eqs. (2) and (3)',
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
        axs[0,1].set(xlabel=r'$1/B_z$ (natural units)',ylabel=r'$\Delta\sigma^{(2)}$ / Eq. (3) scale + offset',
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
        axs[1,1].plot(z,1-z,color=INDIGO,lw=1.9,label=r'NL-LK: $1-\zeta$')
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
