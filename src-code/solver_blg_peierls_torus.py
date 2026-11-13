#!/usr/bin/env python3
"""Self-contained BLG real-space A/B/C benchmark.

Zero temperature, spinless, e=hbar=a_lattice=1. Constant broadening eta.
Signed hopping amplitudes: -gamma0,+gamma1,-gamma3. Onsites +/-U/2.
The default is per-cell normalization. Use --normalization area for a sheet
response in the stated natural units. Static j=sigma1 E+sigma2 E^2;
the adiabatic 2omega amplitude for E0 cos(omega t) is sigma2*E0^2/2.

All A/B/C paths evaluate the SAME reduced longitudinal bulk kernel, with
S=-Im(GR)/pi on the LEFT of the local trace. Finite torus and OBC windows
are finite-size bulk estimators, not a claim of exact edge removal.
Run --help and --self-test. NumPy/SciPy required; PyTorch and Matplotlib optional.
"""
from __future__ import annotations

"""Exact Bernal-BLG Peierls geometry shared by strip and 2D benchmarks.

Length unit: triangular-lattice constant. Energy bias U means +U/2 and -U/2.
The real hopping amplitudes are (-gamma0, +gamma1, -gamma3).
H[target, source] carries the electron Peierls phase. Bloch factors in the
strip matrix use +i k_code.dr, so physical plane waves use -i k_code.r.

On a torus, v and w are derivatives with respect to a uniform vector potential
using SHORT UNWRAPPED bonds. They are not commutators with wrapped coordinates.
For OBC these bond definitions equal v=i[H,r_u], w=-[[H,r_u],r_u] exactly.
"""
import numpy as np
import scipy.sparse as sp

BLG_A1 = np.array([np.sqrt(3.0) / 2.0, 0.5])
BLG_A2 = np.array([np.sqrt(3.0) / 2.0, -0.5])
BLG_SUB_UV = np.array([[-1/3, -1/3], [0., 0.], [0., 0.], [1/3, 1/3]])
BLG_CELL_AREA = np.sqrt(3.0) / 2.0


def _blg_integer(value, name, positive=False):
    ivalue = int(value)
    if isinstance(value, (bool, np.bool_)) or ivalue != value:
        raise ValueError(f"{name} must be an integer")
    if positive and ivalue <= 0:
        raise ValueError(f"{name} must be positive")
    return ivalue


def _blg_bonds(gamma0, gamma1, gamma3):
    bonds = []
    for dn, dm in ((0, 0), (-1, 0), (0, -1)):
        bonds.append((0, dn, dm, 1, -float(gamma0)))
        bonds.append((2, dn, dm, 3, -float(gamma0)))
    bonds.append((1, 0, 0, 2, float(gamma1)))
    for dn, dm in ((-1, -1), (0, -1), (-1, 0)):
        bonds.append((0, dn, dm, 3, -float(gamma3)))
    return bonds


def _blg_bond_geometry(n, s1, dn, dm, s2, beta, direction):
    u1, v1 = BLG_SUB_UV[s1]
    u2, v2 = BLG_SUB_UV[s2]
    du = dn + u2 - u1
    dv = dm + v2 - v1
    dr = du * BLG_A1 + dv * BLG_A2
    phase = beta * ((n + 0.5 * (dn + u1 + u2)) * dm
                    + 0.5 * (u1 + u2) * (v2 - v1)
                    - 0.5 * dn * (v1 + v2))
    return du, dv, dr, float(dr @ direction), phase


def _blg_finish(norb, rows, cols, hvals, vvals, wvals):
    result = {}
    for name, values in (("H", hvals), ("v", vvals), ("w", wvals)):
        matrix = sp.coo_matrix((np.asarray(values, dtype=np.complex128),
                               (np.asarray(rows), np.asarray(cols))),
                              shape=(norb, norb)).tocsr()
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        result[name] = matrix
    return result


def _blg_append(rows, cols, hvals, vvals, wvals, source, target, hop, dru):
    # Both directions are written once. This also handles distinct bonds that
    # become parallel matrix entries for very small periodic cells.
    vh = -1j * dru * hop
    wh = -(dru * dru) * hop
    rows.extend((target, source)); cols.extend((source, target))
    hvals.extend((hop, np.conj(hop)))
    vvals.extend((vh, np.conj(vh)))
    wvals.extend((wh, np.conj(wh)))


def build_strip(q, p=1, U=0.08, gamma0=0.60, gamma1=0.38,
                gamma3=0.18, k1=0.0, k2=0.0, phi_I=np.pi/6):
    """Return one 4q magnetic Bloch block and its physical current vertices.

    k1,k2 are oblique CODE momenta k.a1 and k.a2, with periods 2pi/q,2pi.
    The matrices v,w use e=hbar=a_lattice=1. Spin is omitted.
    """
    q = _blg_integer(q, "q", positive=True)
    p = _blg_integer(p, "p")
    values = np.asarray([U, gamma0, gamma1, gamma3, k1, k2, phi_I], float)
    if not np.all(np.isfinite(values)):
        raise ValueError("All model parameters must be finite")
    norb = 4 * q
    rows = list(range(norb)); cols = list(range(norb))
    hvals = list(np.tile([U/2, U/2, -U/2, -U/2], q).astype(complex))
    vvals = [0j] * norb; wvals = [0j] * norb
    beta = 2 * np.pi * p / q
    direction = np.array([np.cos(phi_I), np.sin(phi_I)])
    for n in range(q):
        for s1, dn, dm, s2, amp in _blg_bonds(gamma0, gamma1, gamma3):
            du, dv, _, dru, phase = _blg_bond_geometry(n, s1, dn, dm, s2, beta, direction)
            hop = amp * np.exp(1j * (phase + k1 * du + k2 * dv))
            _blg_append(rows, cols, hvals, vvals, wvals,
                        4*n+s1, 4*((n+dn) % q)+s2, hop, dru)
    result = _blg_finish(norb, rows, cols, hvals, vvals, wvals)
    cells = np.repeat(np.column_stack((np.arange(q), np.zeros(q, int))), 4, axis=0)
    sub = np.tile(np.arange(4), q)
    uv = cells + BLG_SUB_UV[sub]
    result.update(coords=uv[:, :1]*BLG_A1 + uv[:, 1:]*BLG_A2,
                  cell_indices=cells, sublattice=sub, area_cells=q,
                  area=q*BLG_CELL_AREA, n_orb=norb, n1=q, n2=1,
                  q=q, p=p, boundary="strip", U=U, gamma0=gamma0,
                  gamma1=gamma1, gamma3=gamma3, phi_I=phi_I,
                  k1=k1, k2=k2, theta1=0.0, theta2=0.0)
    return result


def build_2d(n1, n2, q, p=1, U=0.08, gamma0=0.60, gamma1=0.38,
             gamma3=0.18, boundary="torus", phi_I=np.pi/6,
             theta1=0.0, theta2=0.0):
    """Build a genuinely two-dimensional real-space magnetic lattice.

    Ordering is ((n*N2 + m)*4+s). Torus requires q|N1. The two twists multiply
    a boundary-crossing hopping by exp[i(theta1*winding1+theta2*winding2)].
    No Bloch transform is used by this builder. OBC drops crossing bonds.
    Assembly is vectorized over all cells for each of the ten bond types;
    contiguous COO buffers are allocated once, without per-cell Python lists.
    """
    n1 = _blg_integer(n1, "n1", positive=True)
    n2 = _blg_integer(n2, "n2", positive=True)
    q = _blg_integer(q, "q", positive=True)
    p = _blg_integer(p, "p")
    boundary = str(boundary).lower()
    if boundary not in ("torus", "obc"):
        raise ValueError("boundary must be 'torus' or 'obc'")
    if boundary == "torus" and n1 % q:
        raise ValueError("The seamless periodic gauge requires q to divide n1")
    if boundary == "obc" and (theta1 != 0 or theta2 != 0):
        raise ValueError("Boundary twists do not apply to an open flake")
    values = np.asarray([U, gamma0, gamma1, gamma3, phi_I, theta1, theta2], float)
    if not np.all(np.isfinite(values)):
        raise ValueError("All model parameters must be finite")
    ncell = n1*n2; norb = 4*ncell
    beta = 2*np.pi*p/q
    direction = np.array([np.cos(phi_I), np.sin(phi_I)])
    bonds = _blg_bonds(gamma0, gamma1, gamma3)

    # All bonds have dn,dm in {0,-1}; the counting formula also handles
    # more general fixed integer shifts without materializing masks first.
    if boundary == "torus":
        nbonds = len(bonds)*ncell
    else:
        nbonds = sum(max(0, n1-abs(dn))*max(0, n2-abs(dm))
                     for _, dn, dm, _, _ in bonds)
    nentries = norb + 2*nbonds
    index_dtype = np.int32 if max(norb, nentries) < 2**31 else np.int64
    rows = np.empty(nentries, dtype=index_dtype)
    cols = np.empty(nentries, dtype=index_dtype)
    hvals = np.empty(nentries, dtype=np.complex128)
    vvals = np.empty(nentries, dtype=np.complex128)
    wvals = np.empty(nentries, dtype=np.complex128)
    diagonal = np.arange(norb, dtype=index_dtype)
    rows[:norb] = diagonal; cols[:norb] = diagonal
    hvals[:norb] = np.tile([U/2, U/2, -U/2, -U/2], ncell)
    vvals[:norb] = 0.; wvals[:norb] = 0.
    del diagonal

    nn = np.repeat(np.arange(n1, dtype=index_dtype), n2)
    mm = np.tile(np.arange(n2, dtype=index_dtype), n1)
    cell_ids = np.arange(ncell, dtype=index_dtype)
    offset = norb
    for s1, dn, dm, s2, amp in bonds:
        nt = nn + dn; mt = mm + dm
        if boundary == "obc":
            keep = ((nt >= 0) & (nt < n1) & (mt >= 0) & (mt < n2))
            source = 4*cell_ids[keep]+s1
            target = 4*(nt[keep]*n2+mt[keep])+s2
            phase_n = nn[keep]
            twist = 0.0
        else:
            nr = nt % n1; mr = mt % n2
            source = 4*cell_ids+s1
            target = 4*(nr*n2+mr)+s2
            phase_n = nn
            twist = theta1*((nt-nr)//n1) + theta2*((mt-mr)//n2)
        _, _, _, dru, phase = _blg_bond_geometry(
            phase_n % q, s1, dn, dm, s2, beta, direction)
        hop = amp*np.exp(1j*(phase+twist))
        count = len(source)
        forward = slice(offset, offset+count)
        reverse = slice(offset+count, offset+2*count)
        rows[forward] = target; cols[forward] = source
        rows[reverse] = source; cols[reverse] = target
        hvals[forward] = hop; hvals[reverse] = hop.conj()
        vh = -1j*dru*hop
        vvals[forward] = vh; vvals[reverse] = vh.conj()
        wh = -(dru*dru)*hop
        wvals[forward] = wh; wvals[reverse] = wh.conj()
        offset += 2*count
    if offset != nentries:
        raise RuntimeError("Internal BLG bond-counting error")
    # Each sparse matrix is converted once; entries that merge on a small
    # torus are summed by COO->CSR rather than treated as overwritten bonds.
    result = _blg_finish(norb, rows, cols, hvals, vvals, wvals)
    del rows, cols, hvals, vvals, wvals
    cells = np.repeat(np.column_stack((nn, mm)), 4, axis=0)
    sub = np.tile(np.arange(4, dtype=np.int8), ncell)
    uv = cells + BLG_SUB_UV[sub]
    result.update(coords=uv[:, :1]*BLG_A1 + uv[:, 1:]*BLG_A2,
                  cell_indices=cells, sublattice=sub, area_cells=ncell,
                  area=ncell*BLG_CELL_AREA, n_orb=norb, n1=n1, n2=n2,
                  q=q, p=p, boundary=boundary, U=U, gamma0=gamma0,
                  gamma1=gamma1, gamma3=gamma3, phi_I=phi_I,
                  theta1=theta1, theta2=theta2)
    return result


def matching_strip_momenta(model):
    """Yield the exact finite-torus discrete magnetic-Bloch mesh."""
    if model["boundary"] != "torus":
        raise ValueError("A finite-torus mesh requires torus boundary conditions")
    for j in range(model["n1"] // model["q"]):
        for ell in range(model["n2"]):
            yield ((2*np.pi*j + model["theta1"])/model["n1"],
                   (2*np.pi*ell + model["theta2"])/model["n2"])


def bulk_window_indices(model, margin1=0, margin2=None):
    """Select all four orbitals of interior cells; return indices and cell count.

    Normalizing the trace by the returned cell count matches the 1/q strip
    normalization. Normalizing by len(indices) gives per-orbital values, a
    factor of FOUR smaller. Margins are measured in primitive-cell indices.
    """
    margin1 = _blg_integer(margin1, "margin1")
    margin2 = margin1 if margin2 is None else _blg_integer(margin2, "margin2")
    if margin1 < 0 or margin2 < 0:
        raise ValueError("Window margins must be nonnegative")
    if model["boundary"] != "obc" and (margin1 or margin2):
        raise ValueError("Use the full torus trace; the bulk-window option is for OBC")
    n, m = model["cell_indices"].T
    keep = ((n >= margin1) & (n < model["n1"]-margin1)
            & (m >= margin2) & (m < model["n2"]-margin2))
    indices = np.flatnonzero(keep)
    if not len(indices):
        raise ValueError("The requested bulk window is empty")
    return indices, len(indices)//4


def magnetic_bloch_unitary(model):
    """Dense small-system verification tool; never needed in production.

    Columns are ordered by matching_strip_momenta, then 4*n_bar+s. It obeys
    F^dagger O_2D F = direct_sum O_strip(k1,k2) for O=H,v,w, to roundoff.
    """
    if model["boundary"] != "torus":
        raise ValueError("Only defined for a torus")
    q = model["q"]; n1 = model["n1"]; n2 = model["n2"]
    nk = n1//q*n2
    F = np.zeros((model["n_orb"], model["n_orb"]), dtype=np.complex128)
    ns, ms = model["cell_indices"].T
    ss = model["sublattice"]
    rows = np.arange(model["n_orb"])
    for ik, (k1, k2) in enumerate(matching_strip_momenta(model)):
        cols = ik*(4*q) + 4*(ns % q) + ss
        F[rows, cols] = np.exp(-1j*(k1*(ns+BLG_SUB_UV[ss, 0])
                                   +k2*(ms+BLG_SUB_UV[ss, 1])))/np.sqrt(nk)
    return F


"""Streaming resolvent actions for the BLG real-space benchmark.

NumPy/SciPy are required; PyTorch is optional.  Complex128 is the verification
default.  A sparse LU is a CPU/SciPy method.  The exact CUDA method uses dense
LU; the scalable CUDA method uses Chebyshev sparse matrix/block products.

No stochastic trace normalization is performed here.  X is an (N, batch)
block, and every result has the same shape.  One-dimensional X is supported.
"""

import contextlib
import time
import weakref
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class Backend:
    """Minimal NumPy or PyTorch CPU/CUDA algebra without a hard torch import.

    Explicit device='cuda' never silently falls back.  device='auto' chooses
    CUDA when torch is available and CUDA is usable, otherwise CPU.  With
    kind='auto', CPU fallback uses NumPy/SciPy.
    """

    def __init__(self, kind='numpy', device='cpu', dtype='complex128',
                 sparse_layout='csr'):
        if kind not in ('auto', 'numpy', 'torch'):
            raise ValueError("kind must be 'auto', 'numpy', or 'torch'")
        if dtype not in ('complex128', 'complex64'):
            raise ValueError('Only complex128 and complex64 are supported')
        if sparse_layout not in ('csr', 'coo'):
            raise ValueError('sparse_layout must be csr or coo')
        self.requested_kind = kind
        self.requested_device = device
        self.dtype_name = dtype
        self.np_dtype = np.dtype(dtype)
        self.torch = None
        if kind in ('auto', 'torch'):
            try:
                import torch
                self.torch = torch
            except ImportError:
                if kind == 'torch':
                    raise RuntimeError('PyTorch requested but not installed')
        if kind == 'auto':
            if str(device).startswith('cuda'):
                kind = 'torch'
            elif device == 'auto' and self.torch is not None and self.torch.cuda.is_available():
                kind = 'torch'
            else:
                kind = 'numpy'
        if kind == 'numpy':
            if str(device).startswith('cuda'):
                raise RuntimeError('CUDA requires an installed PyTorch backend')
            self.kind = 'numpy'
            self.device = 'cpu'
            self.dtype = self.np_dtype
        else:
            if self.torch is None:
                raise RuntimeError('PyTorch is required for the requested CUDA backend')
            if device == 'auto':
                device = 'cuda' if self.torch.cuda.is_available() else 'cpu'
            if str(device).startswith('cuda') and not self.torch.cuda.is_available():
                raise RuntimeError('CUDA explicitly requested but torch.cuda.is_available() is False')
            self.kind = 'torch'
            self.device = str(self.torch.device(device))
            self.dtype = getattr(self.torch, dtype)
        self.is_torch = self.kind == 'torch'
        self.sparse_layout = sparse_layout
        self._coo_fallback = {}

    def from_numpy(self, x):
        if not self.is_torch:
            return np.asarray(x, dtype=self.np_dtype)
        if isinstance(x, self.torch.Tensor):
            return x.to(device=self.device, dtype=self.dtype)
        return self.torch.as_tensor(np.asarray(x), dtype=self.dtype, device=self.device)

    asarray = from_numpy

    def to_numpy(self, x):
        if self.is_torch and isinstance(x, self.torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def zeros(self, shape):
        if self.is_torch:
            return self.torch.zeros(shape, dtype=self.dtype, device=self.device)
        return np.zeros(shape, dtype=self.np_dtype)

    def zeros_like(self, x):
        if self.is_torch:
            return self.torch.zeros_like(x)
        return np.zeros_like(x)

    def eye(self, n):
        if self.is_torch:
            return self.torch.eye(n, dtype=self.dtype, device=self.device)
        return np.eye(n, dtype=self.np_dtype)

    def dense(self, matrix):
        if sp.issparse(matrix):
            matrix = matrix.toarray()
        elif self.is_torch and isinstance(matrix, self.torch.Tensor) and matrix.layout != self.torch.strided:
            matrix = matrix.to_dense()
        return self.asarray(matrix)

    def sparse(self, matrix):
        """Copy a SciPy sparse matrix to the chosen sparse execution format."""
        h = sp.csr_matrix(matrix, dtype=self.np_dtype)
        h.sum_duplicates()
        h.sort_indices()
        if not self.is_torch:
            return h
        torch = self.torch
        values = torch.as_tensor(h.data, dtype=self.dtype, device=self.device)
        if self.sparse_layout == 'coo':
            coo = h.tocoo()
            indices = torch.as_tensor(np.vstack((coo.row, coo.col)), dtype=torch.int64,
                                      device=self.device)
            return torch.sparse_coo_tensor(indices, values, h.shape,
                                           dtype=self.dtype, device=self.device).coalesce()
        return torch.sparse_csr_tensor(
            torch.as_tensor(h.indptr, dtype=torch.int64, device=self.device),
            torch.as_tensor(h.indices, dtype=torch.int64, device=self.device),
            values, size=h.shape, dtype=self.dtype, device=self.device)

    def matmul(self, matrix, x):
        if not self.is_torch:
            return matrix @ x
        torch = self.torch
        if matrix.layout == torch.strided:
            return matrix @ x
        vector = x.ndim == 1
        xx = x[:, None] if vector else x
        entry = self._coo_fallback.get(id(matrix))
        cached = entry[1] if entry is not None and entry[0]() is matrix else None
        if entry is not None and cached is None:
            self._coo_fallback.pop(id(matrix), None)
        if cached is not None:
            result = torch.sparse.mm(cached, xx)
        else:
            try:
                result = torch.sparse.mm(matrix, xx)
            except (RuntimeError, NotImplementedError) as error:
                message = str(error).lower()
                if matrix.layout != torch.sparse_csr or not any(
                        marker in message for marker in ('not implemented', 'unsupported', 'not supported')):
                    raise
                coo = matrix.to_sparse_coo().coalesce()
                key = id(matrix)
                # A bare id->COO cache is unsafe: Tensor IDs can be reused
                # after a source CSR dies, and dead matrices would leak.
                def drop_cache(source_ref, key=key, cache=self._coo_fallback):
                    old = cache.get(key)
                    if old is not None and old[0] is source_ref:
                        cache.pop(key, None)
                source_ref = weakref.ref(matrix, drop_cache)
                self._coo_fallback[key] = (source_ref, coo)
                result = torch.sparse.mm(coo, xx)
        return result[:, 0] if vector else result

    def sum(self, x, axis=None):
        return x.sum(dim=axis) if self.is_torch else x.sum(axis=axis)

    def conjugate(self, x):
        return x.conj()

    def column_inner(self, x, y):
        return self.sum(x.conj() * y, axis=0)

    def no_grad(self):
        return self.torch.no_grad() if self.is_torch else contextlib.nullcontext()

    def sync(self):
        if self.is_torch and self.device.startswith('cuda'):
            self.torch.cuda.synchronize(self.device)

    def memory_info(self):
        if self.is_torch and self.device.startswith('cuda'):
            return {'allocated_bytes': int(self.torch.cuda.memory_allocated(self.device)),
                    'reserved_bytes': int(self.torch.cuda.memory_reserved(self.device)),
                    'process_cumulative_peak_allocated_bytes': int(self.torch.cuda.max_memory_allocated(self.device))}
        return {'allocated_bytes': None, 'reserved_bytes': None,
                'process_cumulative_peak_allocated_bytes': None}

    def metadata(self):
        return {'backend': self.kind, 'device': self.device, 'dtype': self.dtype_name,
                'torch_version': None if self.torch is None else self.torch.__version__,
                'sparse_layout_requested': self.sparse_layout,
                'sparse_coo_fallback_count': len(self._coo_fallback)}


def spectral_scale(H, bounds=None, margin=0.01):
    """Return (a,b,lo,hi), Htilde=(H-b)/a, using certified Gershgorin bounds.

    Supplied bounds may be tighter, but their certification is the caller's
    responsibility.  The margin multiplies the half-width by (1+margin).
    """
    if margin < 0 or not np.isfinite(margin):
        raise ValueError('margin must be finite and nonnegative')
    if bounds is None:
        h = sp.csr_matrix(H)
        diagonal = h.diagonal()
        radii = np.asarray(abs(h).sum(axis=1)).ravel() - abs(diagonal)
        radii = np.maximum(radii, 0.)
        lo = float(np.min(diagonal.real - radii))
        hi = float(np.max(diagonal.real + radii))
    else:
        lo, hi = map(float, bounds)
    if not (np.isfinite(lo) and np.isfinite(hi) and hi >= lo):
        raise ValueError('Invalid spectral bounds')
    b = (hi + lo) / 2.
    half = (hi - lo) / 2.
    if half == 0.:
        half = max(1., abs(b))
    a = half * (1. + margin)
    return a, b, lo, hi


def resolvent_chebyshev_coefficients(mu, eta, a, b, M, jackson=False):
    """Exact complex-plane coefficients of GR, GR², GR³ and spectral A.

    Infinite series are exact; M truncates them.  The square-root branch is
    analytic off [-1,1], behaves as s(z)~z at infinity, and gives |t|<1 in
    the upper half-plane.  Jackson damping is optional additional smoothing;
    it no longer approximates just the specified Lorentzian broadening at
    finite M and should not be used in an exponential-convergence claim.
    """
    if int(M) != M or M < 1:
        raise ValueError('M must be a positive integer')
    M = int(M)
    if not (eta > 0 and a > 0 and np.isfinite(eta) and np.isfinite(a)
            and np.isfinite(mu) and np.isfinite(b)):
        raise ValueError('mu,b must be finite; eta,a finite and positive')
    z = complex((mu - b) / a, eta / a)
    s = np.sqrt(z - 1.) * np.sqrt(z + 1.)
    t = 1. / (z + s)
    if abs(t) > 1.:
        s = -s
        t = 1. / (z + s)
    if abs(t) >= 1. + 1e-13:
        raise ArithmeticError('Failed to select the decaying resolvent branch')
    m = np.arange(M, dtype=float)
    multiplicity = np.full(M, 2.)
    multiplicity[0] = 1.
    g = multiplicity * np.power(t, m) / (a * s)
    d = g / a * (z / s**2 + m / s)
    e = g / (2. * a*a) * ((m*m - 1.) / s**2
                           + 3.*m*z / s**3 + 3.*z*z / s**4)
    if jackson:
        theta = np.pi / (M + 1.)
        damp = ((M - m + 1.) * np.cos(theta*m)
                + np.sin(theta*m) / np.tan(theta)) / (M + 1.)
        g, d, e = g*damp, d*damp, e*damp
    return {1: g, 2: d, 3: e, 'spectral': -g.imag / np.pi,
            'z': z, 's': s, 't': t, 'decay_ratio': float(abs(t)),
            'jackson': bool(jackson)}


class ExactResolvent:
    """Exact factorization reused for all right-hand sides at one mu/eta.

    method='sparse': SciPy SuperLU on CPU; no dense inverse is formed.
    method='dense': SciPy LU or PyTorch LU on the selected CPU/CUDA device.
    'Exact' refers to direct linear algebra, subject to floating-point error.
    """

    def __init__(self, H, mu, eta, backend=None, method='sparse'):
        if not (eta > 0 and np.isfinite(eta) and np.isfinite(mu)):
            raise ValueError('mu must be finite and eta finite and positive')
        self.backend = Backend() if backend is None else backend
        self.mu, self.eta = float(mu), float(eta)
        self.N = H.shape[0]
        if H.shape != (self.N, self.N):
            raise ValueError('Hamiltonian must be square')
        self.method = method
        self.solve_count = 0
        self.backend.sync()
        start = time.perf_counter()
        if method == 'sparse':
            if self.backend.is_torch:
                raise ValueError('Sparse exact factorization uses SciPy CPU; choose dense for torch')
            hh = sp.csc_matrix(H, dtype=self.backend.np_dtype)
            matrix = (self.mu + 1j*self.eta) * sp.eye(self.N, format='csc',
                                                     dtype=self.backend.np_dtype) - hh
            self.factor = spla.splu(matrix)
            self.factor_nnz = int(self.factor.L.nnz + self.factor.U.nnz)
        elif method == 'dense':
            hh = self.backend.dense(H)
            matrix = (self.mu + 1j*self.eta) * self.backend.eye(self.N) - hh
            with self.backend.no_grad():
                if self.backend.is_torch:
                    self.factor = self.backend.torch.linalg.lu_factor(matrix)
                else:
                    self.factor = sla.lu_factor(matrix, check_finite=False)
            self.factor_nnz = None
        else:
            raise ValueError('Exact method must be sparse or dense')
        self.backend.sync()
        self.setup_seconds = time.perf_counter() - start

    def _solve(self, x, advanced=False):
        self.solve_count += 1
        if self.method == 'sparse':
            return self.factor.solve(x, trans='H' if advanced else 'N')
        if self.backend.is_torch:
            lu, pivots = self.factor
            return self.backend.torch.linalg.lu_solve(lu, pivots, x, adjoint=advanced)
        return sla.lu_solve(self.factor, x, trans=2 if advanced else 0,
                            check_finite=False)

    def apply_multi(self, X, orders=(1, 2, 3), advanced=False):
        if any(int(order) != order for order in orders):
            raise ValueError('orders must be integers')
        orders = tuple(sorted(set(int(x) for x in orders)))
        if not orders or min(orders) < 1:
            raise ValueError('orders must be positive integers')
        x = self.backend.asarray(X)
        vector = x.ndim == 1
        if vector:
            x = x[:, None]
        if x.shape[0] != self.N:
            raise ValueError('Right-hand-side dimension mismatch')
        results = {}
        with self.backend.no_grad():
            for order in range(1, max(orders) + 1):
                x = self._solve(x, advanced=advanced)
                if order in orders:
                    results[order] = x[:, 0] if vector else x
        return results

    def apply(self, X, order=1, advanced=False):
        return self.apply_multi(X, orders=(order,), advanced=advanced)[int(order)]

    def spectral(self, X):
        return (self.apply(X, advanced=True) - self.apply(X)) / (2j*np.pi)

    apply_spectral = spectral

    def metadata(self):
        return {'method': 'exact_' + self.method, 'N': self.N,
                'mu': self.mu, 'eta': self.eta, 'setup_seconds': self.setup_seconds,
                'solve_count_cumulative': self.solve_count, 'factor_nnz': self.factor_nnz,
                **self.backend.metadata()}


class ChebyshevResolvent:
    """O(M*nnz(H)*batch) streaming polynomial actions; no matrix inverse.

    apply_multi shares one recurrence across requested propagator powers.
    Different vertex-separated resolvents are composed as a fixed number of
    such recurrences, not a multi-index moment tensor.  Exact full traces
    still require N basis vectors; stochastic trace cost includes N_rand.
    """

    def __init__(self, H, mu, eta, M, backend=None, bounds=None,
                 margin=0.01, jackson=False):
        self.backend = Backend() if backend is None else backend
        self.mu, self.eta = float(mu), float(eta)
        self.N = H.shape[0]
        self.M = int(M)
        if self.M != M:
            raise ValueError('M must be an integer')
        self.jackson = bool(jackson)
        self.backend.sync()
        start = time.perf_counter()
        self.a, self.b, self.lo, self.hi = spectral_scale(H, bounds, margin)
        self.H = self.backend.sparse(H)
        self.coefficients = resolvent_chebyshev_coefficients(
            mu, eta, self.a, self.b, self.M, jackson=jackson)
        # Transfer whole coefficient arrays once, not one scalar per SpMV.
        self._coeff = {j: self.backend.asarray(self.coefficients[j])
                       for j in (1, 2, 3, 'spectral')}
        self.matvec_count = 0
        self.recurrence_count = 0
        self.backend.sync()
        self.setup_seconds = time.perf_counter() - start

    def _scaled_action(self, x):
        self.matvec_count += 1
        return (self.backend.matmul(self.H, x) - self.b*x) / self.a

    def _evaluate(self, X, keys, advanced=False):
        x = self.backend.asarray(X)
        vector = x.ndim == 1
        if vector:
            x = x[:, None]
        if x.shape[0] != self.N:
            raise ValueError('Right-hand-side dimension mismatch')
        coefficients = {key: (self._coeff[key].conj() if advanced else self._coeff[key])
                        for key in keys}
        self.recurrence_count += 1
        with self.backend.no_grad():
            previous = x
            result = {key: coefficients[key][0]*previous for key in keys}
            if self.M > 1:
                current = self._scaled_action(x)
                for key in keys:
                    result[key] = result[key] + coefficients[key][1]*current
                for m in range(2, self.M):
                    following = 2.*self._scaled_action(current) - previous
                    for key in keys:
                        result[key] = result[key] + coefficients[key][m]*following
                    previous, current = current, following
        if vector:
            result = {key: value[:, 0] for key, value in result.items()}
        return result

    def apply_multi(self, X, orders=(1, 2, 3), advanced=False):
        if any(int(order) != order for order in orders):
            raise ValueError('orders must be integers')
        orders = tuple(dict.fromkeys(int(j) for j in orders))
        if not orders or any(j not in (1, 2, 3) for j in orders):
            raise ValueError('Chebyshev propagator powers are 1, 2, and 3')
        return self._evaluate(X, orders, advanced=advanced)

    def apply(self, X, order=1, advanced=False):
        return self.apply_multi(X, orders=(order,), advanced=advanced)[int(order)]

    def spectral(self, X):
        return self._evaluate(X, ('spectral',))['spectral']

    apply_spectral = spectral

    def tail_bounds(self):
        """Operator norm bounds when the actual scaled spectrum lies in [-1,1]."""
        if self.jackson:
            return {'G': None, 'G2': None, 'reason': 'Jackson adds smoothing error'}
        r = self.coefficients['decay_ratio']
        if r >= 1.:
            return {'G': float('inf'), 'G2': float('inf')}
        z = self.coefficients['z']
        s = self.coefficients['s']
        geom = r**self.M / (1. - r)
        first_moment = r**self.M * (self.M/(1.-r) + r/(1.-r)**2)
        return {'G': float(2.*geom/(self.a*abs(s))),
                'G2': float(2./(self.a**2*abs(s)) *
                            (abs(z)*geom/abs(s)**2 + first_moment/abs(s)))}

    def metadata(self):
        return {'method': 'chebyshev', 'N': self.N, 'M': self.M,
                'mu': self.mu, 'eta': self.eta, 'scale_a': self.a, 'shift_b': self.b,
                'bound_lo': self.lo, 'bound_hi': self.hi,
                'decay_ratio': self.coefficients['decay_ratio'],
                'jackson': self.jackson, 'setup_seconds': self.setup_seconds,
                'recurrence_count_cumulative': self.recurrence_count,
                'polynomial_matvec_count_cumulative': self.matvec_count,
                'tail_bounds': self.tail_bounds(), **self.backend.metadata()}


def resolvent_self_test(backend=None, seed=531):
    """Independent small Hermitian-matrix oracle; no BLG-specific assumptions.

    Returns numerical errors rather than claiming universal machine precision.
    CUDA is tested only if the caller explicitly supplies a CUDA backend.
    """
    backend = Backend() if backend is None else backend
    rng = np.random.default_rng(seed)
    n = 12
    raw = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
    H = (raw + raw.conj().T) / 12.
    rhs = rng.normal(size=(n, 3)) + 1j*rng.normal(size=(n, 3))
    X = backend.asarray(rhs)
    rows = []
    for mu in (-2., 0., 2.):
        eta = .35
        reference = np.linalg.inv((mu + 1j*eta)*np.eye(n) - H)
        methods = [ExactResolvent(H, mu, eta, backend, method='dense'),
                   ChebyshevResolvent(H, mu, eta, 768, backend)]
        if not backend.is_torch:
            methods.append(ExactResolvent(H, mu, eta, backend, method='sparse'))
        for resolvent in methods:
            errors = {}
            for advanced in (False, True):
                base = reference.conj().T if advanced else reference
                got = resolvent.apply_multi(X, advanced=advanced)
                for order in (1, 2, 3):
                    expected = np.linalg.matrix_power(base, order) @ rhs
                    error = np.linalg.norm(backend.to_numpy(got[order])-expected)/np.linalg.norm(expected)
                    errors[('A' if advanced else 'R') + str(order)] = float(error)
            expected = (reference.conj().T-reference) @ rhs / (2j*np.pi)
            error = np.linalg.norm(backend.to_numpy(resolvent.spectral(X))-expected)/np.linalg.norm(expected)
            errors['spectral'] = float(error)
            rows.append({'mu': mu, 'eta': eta, 'method': resolvent.metadata()['method'],
                         'max_relative_error': max(errors.values()), 'errors': errors})
    return {'backend': backend.metadata(),
            'max_relative_error': max(row['max_relative_error'] for row in rows),
            'cases': rows}


"""Independent dense oracle for the longitudinal constant-eta Kubo kernel.

Conventions: electron charge -e, e=hbar=1, one spin, j=sigma1*E+sigma2*E**2.
sigma2 is the STATIC quadratic coefficient. The adiabatic 2omega coefficient
for E(t)=E0*cos(omega*t) is sigma2/2.

Primary source: Du et al., Nature Communications 12, 5038 (2021), Eqs. 2--4,
https://pmc.ncbi.nlm.nih.gov/articles/PMC8377135/

The reduced spectral formula uses a complete bulk trace/MBZ total-derivative
identity. A projected finite-window evaluation fixes an explicit local-marker
ordering; it is a bulk-convergence estimator, not an exact removal of edges.
This file intentionally has no sparse/Chebyshev implementation, so it is an
independent matrix-multiplication and quadrature oracle for that implementation.
"""

import json
import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq


def _trace(a, mask=None):
    d = np.diag(a)
    return np.sum(d if mask is None else d[np.asarray(mask, dtype=bool)])


def dense_reduced(H, v, w, mu, eta, volume=1.0, mask=None):
    """Full-bulk reduced kernel, S on LEFT, including current/contact term."""
    H = np.asarray(H, dtype=np.complex128)
    v = np.asarray(v, dtype=np.complex128)
    w = np.asarray(w, dtype=np.complex128)
    R = np.linalg.inv((mu + 1j * eta) * np.eye(H.shape[0]) - H)
    GA = R.conj().T
    S = -(R - GA) / (2j * np.pi)
    R2 = R @ R
    return {
        'rho': float(_trace(S, mask).real / volume),
        'sigma1': float(np.pi * _trace(v @ S @ v @ S, mask).real / volume),
        'sigma2_triangle': float(-2 * _trace(S @ v @ R2 @ v @ R @ v, mask).real / volume),
        'sigma2_contact': float(-_trace(S @ v @ R2 @ w, mask).real / volume),
        'sigma2': float(-_trace(S @ v @ R2 @ (2 * v @ R @ v + w), mask).real / volume),
    }


def dense_du_parts_at_energy(H, v, w, energy, eta, volume=1.0, mask=None):
    """Static coefficients: original FS and original sea integrand.

Original Du ordering has the final propagator on the RIGHT. For a full trace
this equals the S-left reduced convention. For a projected trace the two
local markers must not be identified using cyclicity.
"""
    R = np.linalg.inv((energy + 1j * eta) * np.eye(H.shape[0]) - H)
    GA = R.conj().T
    R2 = R @ R
    R3 = R2 @ R
    tri = _trace(v @ R2 @ v @ R @ v @ GA, mask)
    con = _trace(v @ R2 @ w @ GA, mask)
    fs = -tri.imag / (np.pi * volume) - con.imag / (2 * np.pi * volume)
    boundary = _trace(v @ R2 @ w @ R + 2 * v @ R2 @ v @ R @ v @ R, mask).imag / (2 * np.pi * volume)
    integrand = -_trace(
        v @ R3 @ w @ R
        + 2 * v @ R3 @ v @ R @ v @ R
        + v @ R2 @ v @ R2 @ v @ R,
        mask,
    ).imag / (np.pi * volume)
    return float(fs), float(boundary), float(integrand)


def check_full_sea_reduction(seed=4, n=7, eta=0.13, mu=0.23):
    """Full OBC trace: quadrature of original sea equals reduced boundary."""
    rng = np.random.default_rng(seed)
    H = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    H = (H + H.conj().T) / 4
    X = np.diag(np.arange(n) / n)
    comm = H @ X - X @ H
    v = 1j * comm
    w = -(comm @ X - X @ comm)
    fs, sea_boundary, _ = dense_du_parts_at_energy(H, v, w, mu, eta)
    sea_integrated, error = quad_vec(
        lambda energy: dense_du_parts_at_energy(H, v, w, energy, eta)[2],
        -np.inf, mu, epsabs=1e-10, epsrel=1e-10,
    )
    spectral = dense_reduced(H, v, w, mu, eta)['sigma2']
    return {
        'n': n, 'eta': eta, 'mu': mu,
        'fs_static': fs, 'sea_boundary_static': sea_boundary,
        'sea_integrated_static': float(sea_integrated),
        'quadrature_error_estimate': float(error),
        'full_unreduced_static': float(fs + sea_integrated),
        'reduced_spectral_static': spectral,
        'absolute_difference': float(abs(fs + sea_integrated - spectral)),
    }


def check_scalar_drude(b=0.2, mu=0.2, npoints=1_000_000):
    """Single-band limit: eta^2*sigma2 -> -1/4 int v*w*delta(mu-epsilon)."""
    k = np.linspace(-np.pi, np.pi, npoints, endpoint=False)
    energy = -np.cos(k) + b * np.sin(2 * k)
    velocity = np.sin(k) + 2 * b * np.cos(2 * k)
    curvature = np.cos(k) - 4 * b * np.sin(2 * k)
    grid = np.linspace(-np.pi, np.pi, 1000)
    equation = lambda x: -np.cos(x) + b * np.sin(2 * x) - mu
    roots = [brentq(equation, left, right)
             for left, right in zip(grid[:-1], grid[1:])
             if equation(left) * equation(right) < 0]
    drude_integral = sum(
        np.sign(np.sin(r) + 2 * b * np.cos(2 * r))
        * (np.cos(r) - 4 * b * np.sin(2 * r))
        for r in roots
    ) / (2 * np.pi)
    rows = []
    for eta in (0.05, 0.02, 0.01):
        R = 1 / (mu - energy + 1j * eta)
        S = -R.imag / np.pi
        sigma2 = -np.mean(S * np.real(
            2 * velocity**3 * R**3 + velocity * curvature * R**2
        ))
        rows.append({'eta': eta, 'sigma2': float(sigma2),
                     'eta_squared_sigma2': float(eta**2 * sigma2)})
    return {'b': b, 'mu': mu, 'npoints': npoints,
            'expected_eta_squared_limit': float(-drude_integral / 4),
            'rows': rows}


def selftest():
    sea = check_full_sea_reduction()
    assert sea['absolute_difference'] < 1e-9, sea
    drude = check_scalar_drude()
    last = drude['rows'][-1]['eta_squared_sigma2']
    target = drude['expected_eta_squared_limit']
    assert abs(last - target) < 1e-4 * abs(target) + 1e-5, drude
    return {'sea_reduction': sea, 'one_band_drude': drude}




"""Benchmark driver and matrix-free trace estimator; merged into one deliverable."""
import argparse
import csv
import itertools
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

OBSERVABLES = ('rho', 'sigma1', 'sigma2_triangle', 'sigma2_contact', 'sigma2')


def kernel_samples(resolvent, v_matrix, w_matrix, probes):
    """Return one real sample per column, in the fixed S-LEFT convention.

    rho = Tr(P S)/V, sigma1 = pi Re Tr(P v S v S)/V,
    sigma2 = -Re Tr[P S v R^2 (2 v R v + w)]/V.
    No cyclic permutation across P, and no projection inside a propagator.
    No trace normalization is done here. Powers of R use differentiated
    Chebyshev coefficients, not a moment tensor or explicit inverse.
    """
    b = resolvent.backend
    x = b.asarray(probes)
    with b.no_grad():
        sx = resolvent.spectral(x)
        vx = b.matmul(v_matrix, x)
        vsx = b.matmul(v_matrix, sx)
        rho = b.column_inner(x, sx).real
        linear = np.pi * b.column_inner(vx, resolvent.spectral(vsx)).real
        rvx = resolvent.apply(vx)
        tx = b.matmul(v_matrix, rvx)
        wx = b.matmul(w_matrix, x)
        joined = b.torch.cat((tx, wx), dim=1) if b.is_torch else np.concatenate((tx, wx), axis=1)
        squared = resolvent.apply(joined, order=2)
        ncol = x.shape[1]
        triangle = -2. * b.column_inner(vsx, squared[:, :ncol]).real
        contact = -b.column_inner(vsx, squared[:, ncol:]).real
        # Keep the covariance between triangle and contact in each sample.
        total = triangle + contact
        arrays = [b.to_numpy(y) for y in (rho, linear, triangle, contact, total)]
    return np.column_stack(arrays).astype(float, copy=False)


def normalization_volume(cell_count, normalization):
    if normalization == 'cell':
        return float(cell_count)
    if normalization == 'area':
        return float(cell_count) * BLG_CELL_AREA
    if normalization == 'orbital':
        return float(4 * cell_count)
    raise ValueError('Unknown normalization')


def estimate_exact_trace(resolvent, v, w, indices, volume, batch=32):
    b = resolvent.backend
    sums = np.zeros(len(OBSERVABLES), dtype=np.longdouble)
    b.sync(); start = time.perf_counter()
    for left in range(0, len(indices), batch):
        selected = indices[left:left+batch]
        probes = np.zeros((resolvent.N, len(selected)), dtype=b.np_dtype)
        probes[selected, np.arange(len(selected))] = 1.
        samples = kernel_samples(resolvent, v, w, probes)
        sums += samples.sum(axis=0, dtype=np.longdouble)
    b.sync(); seconds = time.perf_counter()-start
    row = {name: float(value / volume) for name, value in zip(OBSERVABLES, sums)}
    row.update({name+'_stderr': 0. for name in OBSERVABLES})
    row.update(trace_seconds=seconds, trace_mode='exact', n_probes=len(indices),
               sigma2_shg=row['sigma2']/2.)
    return row


def estimate_stochastic_prefixes(resolvent, v, w, indices, volume,
                                 counts, seed, batch=32):
    """Unit-modulus random phases: E rr^dagger=P, with no extra N factor.

    Vector-major RNG makes each prefix independent of the processing batch.
    All requested R values reuse the same prefix; only Rmax vectors are run.
    The reported standard error uses the combined nonlinear samples and
    therefore includes the covariance of the triangle and contact terms.
    """
    counts = sorted(set(int(x) for x in counts))
    if not counts or counts[0] < 2:
        raise ValueError('At least two random vectors are required for a standard error')
    b = resolvent.backend; rng = np.random.default_rng(seed)
    samples = np.empty((max(counts), len(OBSERVABLES)))
    rows = []; completed = 0
    b.sync(); start = time.perf_counter()
    for count in counts:
        while completed < count:
            nb = min(batch, count-completed)
            phases = np.exp(2j*np.pi*rng.random((nb, len(indices)))).T
            probes = np.zeros((resolvent.N, nb), dtype=b.np_dtype)
            probes[indices] = phases
            samples[completed:completed+nb] = kernel_samples(resolvent, v, w, probes)
            completed += nb
        b.sync()
        prefix = samples[:count]
        mean = prefix.mean(axis=0) / volume
        se = prefix.std(axis=0, ddof=1) / math.sqrt(count) / volume
        row = {name: float(val) for name, val in zip(OBSERVABLES, mean)}
        row.update({name+'_stderr': float(val) for name, val in zip(OBSERVABLES, se)})
        row.update(trace_seconds=time.perf_counter()-start,
                   trace_mode='stochastic', n_probes=count, seed=int(seed),
                   sigma2_shg=row['sigma2']/2.)
        rows.append(row)
    return rows


def _reference_errors(row, reference):
    if reference is None:
        return row
    row['reference_algorithm'] = reference['algorithm']
    for name in OBSERVABLES:
        difference = row[name] - reference[name]
        row['reference_'+name] = reference[name]
        row['abs_error_'+name] = abs(difference)
        row['relative_error_'+name] = (abs(difference)/abs(reference[name])
                                      if abs(reference[name]) > 1e-12 else None)
        se = row.get(name+'_stderr', 0.)
        row['zscore_'+name] = difference/se if se > 0 else None
    scale = max(abs(reference['sigma2_triangle']) + abs(reference['sigma2_contact']), 1e-12)
    row['component_scaled_error_sigma2'] = abs(row['sigma2']-reference['sigma2'])/scale
    return row


def _compact_resolvent_metadata(resolvent):
    meta = resolvent.metadata()
    result = {key: value for key, value in meta.items() if not isinstance(value, dict)}
    if 'tail_bounds' in meta:
        result['G_tail_bound'] = meta['tail_bounds'].get('G')
        result['G2_tail_bound'] = meta['tail_bounds'].get('G2')
    result.update(resolvent.backend.memory_info())
    return result


def _timed_exact(resolvent, v, w, indices, volume, cfg):
    rows = [estimate_exact_trace(resolvent, v, w, indices, volume, cfg['batch'])
            for _ in range(cfg['timing_repeats'])]
    row = rows[0]
    timings = [r['trace_seconds'] for r in rows]
    row['trace_seconds'] = float(np.median(timings))
    row['trace_seconds_min'] = float(min(timings))
    row['timing_repeats'] = cfg['timing_repeats']
    return row


def _make_backend(cfg):
    backend = Backend(cfg['backend'], cfg['device'], cfg['dtype'], cfg['sparse_layout'])
    if backend.is_torch:
        backend.torch.set_num_threads(cfg['threads'])
    return backend


def _thread_context(threads):
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=threads)
    except ImportError:
        return contextlib.nullcontext()


def _model_kwargs(cfg):
    return {key: cfg[key] for key in ('q','p','U','gamma0','gamma1','gamma3','phi_I')}


def algorithm_a(cfg, backend, metadata):
    """Exact finite-torus reference = average of ALL matching magnetic blocks."""
    kwargs = _model_kwargs(cfg)
    nk = cfg['n1']//cfg['q'] * cfg['n2']
    values = np.zeros(len(OBSERVABLES), np.longdouble)
    total_setup = 0.; total_apply = 0.; total_build = 0.; total_transfer = 0.
    method = 'dense'  # Dense 4q LU, factor once and solve batched RHS.
    start = time.perf_counter()
    for j in range(cfg['n1']//cfg['q']):
        for ell in range(cfg['n2']):
            k1 = (2*np.pi*j+cfg['theta1'])/cfg['n1']
            k2 = (2*np.pi*ell+cfg['theta2'])/cfg['n2']
            tb = time.perf_counter()
            model = build_strip(**kwargs, k1=k1, k2=k2)
            total_build += time.perf_counter()-tb
            resolver = ExactResolvent(model['H'], cfg['mu'], cfg['eta'], backend, method)
            backend.sync(); transfer_start = time.perf_counter()
            v = backend.sparse(model['v']); w = backend.sparse(model['w'])
            backend.sync(); total_transfer += time.perf_counter()-transfer_start
            volume = normalization_volume(cfg['q'], cfg['normalization'])
            got = _timed_exact(resolver, v, w, np.arange(4*cfg['q']), volume, cfg)
            values += np.array([got[x] for x in OBSERVABLES], np.longdouble)
            total_setup += resolver.setup_seconds; total_apply += got['trace_seconds']
    row = dict(metadata)
    row.update({name: float(val/nk) for name,val in zip(OBSERVABLES, values)})
    row.update({name+'_stderr': 0. for name in OBSERVABLES})
    row.update(algorithm='A_MBZ', boundary='torus', trace_mode='exact', M=0,
               n_probes=4*cfg['q']*nk, n_magnetic_k=nk, margin=0,
               bulk_cells=cfg['n1']*cfg['n2'], method='exact_dense_blocks',
               backend=backend.kind, device=backend.device,
               setup_seconds=total_setup, trace_seconds=total_apply,
               build_seconds=total_build, vertex_transfer_seconds=total_transfer,
               total_seconds=total_build+total_transfer+total_setup+total_apply,
               wall_seconds=time.perf_counter()-start,
               timing_repeats=cfg['timing_repeats'],
               sigma2_shg=row['sigma2']/2.)
    # Deliberately report the often-incorrect single-k approximation separately.
    single = build_strip(**kwargs)
    resolver = ExactResolvent(single['H'],cfg['mu'],cfg['eta'],backend,'dense')
    one = _timed_exact(resolver,backend.sparse(single['v']),backend.sparse(single['w']),
                       np.arange(4*cfg['q']),normalization_volume(cfg['q'],cfg['normalization']),cfg)
    one.update(metadata);one.update(_compact_resolvent_metadata(resolver))
    one.update(algorithm='A_k0_diagnostic',boundary='torus',margin=0,bulk_cells=cfg['n1']*cfg['n2'],M=0,n_magnetic_k=1)
    _reference_errors(one,row)
    return row,one


def _run_case_inner(cfg):
    wall_start=time.perf_counter()
    backend = _make_backend(cfg)
    md = {key:cfg[key] for key in ('case_id','q','p','n1','n2','U','gamma0','gamma1','gamma3','phi_I','mu','eta','normalization','dtype')}
    md.update(n_orb=4*cfg['n1']*cfg['n2'], flux_per_cell=cfg['p']/cfg['q'],
              B_tesla=4.135667696e-15*cfg['p']/(cfg['q']*BLG_CELL_AREA*(cfg['a_nm']*1e-9)**2),
              static_sigma2_convention='j=sigma1*E+sigma2*E^2; SHG amplitude=sigma2*E0^2/2')
    rows=[]; diagnostics=[]; reference_a=None
    if 'A' in cfg['methods']:
        if cfg['n1']%cfg['q']:
            diagnostics.append('A skipped: q does not divide n1; no matching finite-torus mesh')
        elif 4*cfg['q']>cfg['max_exact_orbitals']:
            diagnostics.append('A skipped: strip dimension exceeds max_exact_orbitals')
        else:
            reference_a,single=algorithm_a(cfg,backend,md)
            rows.extend([reference_a,single])
    if not ({'B','C'} & set(cfg['methods'])):
        return {'case':md,'rows':rows,'diagnostics':diagnostics,'backend':backend.metadata(),
                'wall_seconds':time.perf_counter()-wall_start}
    boundaries=['torus','obc'] if cfg['boundary']=='both' else [cfg['boundary']]
    for boundary in boundaries:
        tb=time.perf_counter()
        model=build_2d(cfg['n1'],cfg['n2'],**_model_kwargs(cfg),boundary=boundary,
                       theta1=cfg['theta1'] if boundary=='torus' else 0.,
                       theta2=cfg['theta2'] if boundary=='torus' else 0.)
        build_seconds=time.perf_counter()-tb
        backend.sync();transfer_start=time.perf_counter()
        v=backend.sparse(model['v']);w=backend.sparse(model['w'])
        backend.sync();transfer_seconds=time.perf_counter()-transfer_start
        windows=[]
        for margin in ([0] if boundary=='torus' else cfg['margins']):
            indices,ncells=bulk_window_indices(model,margin)
            windows.append((margin,indices,ncells,normalization_volume(ncells,cfg['normalization'])))
        base=dict(md,boundary=boundary,build_seconds=build_seconds,
                  vertex_transfer_seconds=transfer_seconds,
                  H_nnz=model['H'].nnz, v_nnz=model['v'].nnz, w_nnz=model['w'].nnz,
                  sparse_input_bytes=sum(m.data.nbytes+m.indices.nbytes+m.indptr.nbytes
                                         for m in (model['H'],model['v'],model['w'])))
        refs={}
        can_exact=model['n_orb']<=cfg['max_exact_orbitals']
        if 'B' in cfg['methods'] and can_exact:
            method=cfg['exact_method']
            if method=='auto':method='dense' if backend.is_torch else 'sparse'
            resolver=ExactResolvent(model['H'],cfg['mu'],cfg['eta'],backend,method)
            for margin,indices,ncells,volume in windows:
                got=_timed_exact(resolver,v,w,indices,volume,cfg)
                row=dict(base);row.update(got);row.update(_compact_resolvent_metadata(resolver))
                row.update(algorithm='B_'+method,M=0,margin=margin,bulk_cells=ncells)
                row['total_seconds']=build_seconds+transfer_seconds+row['setup_seconds']+row['trace_seconds']
                if boundary=='torus':_reference_errors(row,reference_a)
                elif reference_a is not None:
                    for name in OBSERVABLES:row['finite_size_deviation_'+name]=row[name]-reference_a[name]
                rows.append(row);refs[margin]=row
            del resolver
        elif 'B' in cfg['methods']:
            diagnostics.append(f'B {boundary} skipped: N={model["n_orb"]} exceeds max_exact_orbitals')
        if 'C' not in cfg['methods']:
            continue
        for M in cfg['M_list']:
            resolver=ChebyshevResolvent(model['H'],cfg['mu'],cfg['eta'],M,backend,
                                        margin=cfg['spectral_margin'])
            if cfg['trace_mode'] in ('both','exact') and can_exact:
                for margin,indices,ncells,volume in windows:
                    got=_timed_exact(resolver,v,w,indices,volume,cfg)
                    row=dict(base);row.update(got);row.update(_compact_resolvent_metadata(resolver))
                    row.update(algorithm='C_analytic',margin=margin,bulk_cells=ncells)
                    row['total_seconds']=build_seconds+transfer_seconds+row['setup_seconds']+row['trace_seconds']
                    ref=refs.get(margin,reference_a if boundary=='torus' else None)
                    _reference_errors(row,ref);rows.append(row)
            if cfg['trace_mode'] in ('both','stochastic') and (M==max(cfg['M_list']) or cfg['stochastic_all_M']):
                for margin,indices,ncells,volume in windows:
                    for repeat in range(cfg['rand_repeats']):
                        seed=cfg['seed']+1000003*repeat+101*margin
                        gotrows=estimate_stochastic_prefixes(resolver,v,w,indices,volume,
                                                            cfg['rand_list'],seed,cfg['batch'])
                        for got in gotrows:
                            row=dict(base);row.update(got);row.update(_compact_resolvent_metadata(resolver))
                            row.update(algorithm='C_analytic',margin=margin,bulk_cells=ncells,random_repeat=repeat)
                            row['total_seconds']=build_seconds+transfer_seconds+row['setup_seconds']+row['trace_seconds']
                            ref=refs.get(margin,reference_a if boundary=='torus' else None)
                            _reference_errors(row,ref);rows.append(row)
            del resolver
        if cfg['compare_jackson'] and can_exact and cfg['trace_mode'] in ('both','exact'):
            for M in cfg['M_list']:
                resolver=ChebyshevResolvent(model['H'],cfg['mu'],cfg['eta'],M,backend,
                                            margin=cfg['spectral_margin'],jackson=True)
                for margin,indices,ncells,volume in windows:
                    got=_timed_exact(resolver,v,w,indices,volume,cfg)
                    row=dict(base);row.update(got);row.update(_compact_resolvent_metadata(resolver))
                    row.update(algorithm='C_Jackson',margin=margin,bulk_cells=ncells)
                    row['total_seconds']=build_seconds+transfer_seconds+row['setup_seconds']+row['trace_seconds']
                    _reference_errors(row,refs.get(margin,reference_a if boundary=='torus' else None));rows.append(row)
        if not can_exact and cfg['trace_mode']=='exact':
            diagnostics.append(f'C exact trace {boundary} skipped by max_exact_orbitals; choose stochastic')
    return {'case':md,'rows':rows,'diagnostics':diagnostics,'backend':backend.metadata(),
            'wall_seconds':time.perf_counter()-wall_start}


def run_case(cfg):
    with _thread_context(cfg['threads']):
        return _run_case_inner(cfg)


def benchmark_self_test(backend):
    """Nontrivial independent tests; no GPU success is claimed without execution."""
    q=3
    model=build_2d(6,2,q,U=.17,phi_I=.37,theta1=.21,theta2=-.31)
    F=magnetic_bloch_unitary(model)
    blocks={name:[] for name in ('H','v','w')}
    for k1,k2 in matching_strip_momenta(model):
        strip=build_strip(q,U=.17,phi_I=.37,k1=k1,k2=k2)
        for name in blocks:blocks[name].append(strip[name].toarray())
    geometry={'unitarity':float(np.max(abs(F.conj().T@F-np.eye(len(F)))))}
    for name in blocks:
        geometry[name]=float(np.max(abs(F.conj().T@model[name].toarray()@F-sla.block_diag(*blocks[name]))))
    obc=build_2d(5,4,q,boundary='obc',phi_I=.37)
    x=np.diag(obc['coords']@np.array([np.cos(.37),np.sin(.37)]))
    h=obc['H'].toarray();comm=h@x-x@h
    geometry['obc_v_commutator']=float(np.max(abs(obc['v'].toarray()-1j*comm)))
    geometry['obc_w_commutator']=float(np.max(abs(obc['w'].toarray()+comm@x-x@comm)))
    # A wrapped diagonal position on the torus deliberately FAILS this check.
    xt=np.diag(model['coords']@np.array([np.cos(.37),np.sin(.37)]));ht=model['H'].toarray()
    geometry['torus_naive_position_commutator_error']=float(np.max(abs(model['v'].toarray()-1j*(ht@xt-xt@ht))))
    mu=.19;eta=.2;volume=model['area_cells']
    ref=dense_reduced(ht,model['v'].toarray(),model['w'].toarray(),mu,eta,volume)
    vertices=(backend.sparse(model['v']),backend.sparse(model['w']))
    methods=[ExactResolvent(model['H'],mu,eta,backend,'dense'),
             ChebyshevResolvent(model['H'],mu,eta,768,backend)]
    if not backend.is_torch:methods.append(ExactResolvent(model['H'],mu,eta,backend,'sparse'))
    comparisons=[]
    for resolver in methods:
        got=estimate_exact_trace(resolver,*vertices,np.arange(model['n_orb']),volume,16)
        comparisons.append({'method':resolver.metadata()['method'],
                            'max_absolute_error':max(abs(got[name]-ref[name]) for name in OBSERVABLES),
                            'values':{name:got[name] for name in OBSERVABLES}})
    # Projection order: explicit diagonal selection must equal masked basis traces.
    indices,ncell=bulk_window_indices(obc,1);mask=np.zeros(obc['n_orb'],bool);mask[indices]=True
    localref=dense_reduced(h,obc['v'].toarray(),obc['w'].toarray(),mu,eta,ncell,mask)
    localres=ExactResolvent(obc['H'],mu,eta,backend,'dense')
    local=estimate_exact_trace(localres,backend.sparse(obc['v']),backend.sparse(obc['w']),indices,ncell,16)
    local_error=max(abs(local[name]-localref[name]) for name in OBSERVABLES)
    scaled=dense_reduced(7*ht,7*model['v'].toarray(),7*model['w'].toarray(),7*mu,7*eta,volume)
    scaling={'rho':abs(7*scaled['rho']-ref['rho']),
             'sigma1':abs(scaled['sigma1']-ref['sigma1']),
             'sigma2':abs(7*scaled['sigma2']-ref['sigma2'])}
    results={'geometry':geometry,'responses_vs_dense_oracle':comparisons,
             'bulk_projection_order_error':local_error,'energy_scaling_errors':scaling,
             'resolvent_actions':resolvent_self_test(backend),
             'full_sea_reduction':check_full_sea_reduction(),
             'one_band_drude':check_scalar_drude(npoints=200000),
             'backend':backend.metadata()}
    tolerance=3e-4 if backend.dtype_name=='complex64' else 2e-10
    assert max(geometry[k] for k in geometry if k!='torus_naive_position_commutator_error')<2e-12,geometry
    assert max(r['max_absolute_error'] for r in comparisons)<tolerance,comparisons
    assert local_error<tolerance,local_error
    assert max(scaling.values())<2e-10,scaling
    assert results['resolvent_actions']['max_relative_error']<tolerance
    assert results['full_sea_reduction']['absolute_difference']<1e-9
    drude=results['one_band_drude']
    drude_errors=[abs(r['eta_squared_sigma2']-drude['expected_eta_squared_limit'])
                  for r in drude['rows']]
    assert drude_errors[-1]<2e-4*abs(drude['expected_eta_squared_limit']),drude
    assert all(later<earlier for earlier,later in zip(drude_errors,drude_errors[1:])),drude
    return results


def _csv_write(path, rows):
    if not rows:return
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def stochastic_summary(rows):
    grouped={}
    for row in rows:
        if row.get('trace_mode')!='stochastic':continue
        key=(row['case_id'],row['boundary'],row['margin'],row['M'],row['n_probes'])
        grouped.setdefault(key,[]).append(row)
    output=[]
    for key,group in grouped.items():
        out=dict(zip(('case_id','boundary','margin','M','n_probes'),key));out['repeats']=len(group)
        for name in OBSERVABLES:
            values=np.array([row[name] for row in group]);ses=np.array([row[name+'_stderr'] for row in group])
            out[name+'_ensemble_mean']=float(values.mean());out[name+'_mean_reported_se']=float(ses.mean())
            ref=group[0].get('reference_'+name)
            if ref is not None:
                out[name+'_rmse']=float(np.sqrt(np.mean((values-ref)**2)))
                out[name+'_bias_estimate']=float(values.mean()-ref)
        output.append(out)
    return output


def create_plots(rows, summaries, destination):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return ['Matplotlib unavailable; CSV and JSON remain complete.']
    destination=Path(destination);paths=[]
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    # Display the first complete torus case; full datasets remain in CSV.
    eligible=[r for r in rows if r.get('algorithm')=='C_analytic' and r.get('trace_mode')=='exact' and r['boundary']=='torus' and 'abs_error_sigma2' in r]
    if eligible:
        first=eligible[0]['case_id']
        for algorithm,style in [('C_analytic','o-'),('C_Jackson','s--')]:
            data=sorted([r for r in rows if r.get('algorithm')==algorithm and r.get('trace_mode')=='exact' and r['boundary']=='torus' and r['case_id']==first],key=lambda r:r['M'])
            for ax,name in zip(axes,('rho','sigma1','sigma2')):
                if data:ax.semilogy([r['M'] for r in data],[max(r.get('abs_error_'+name,0.),1e-18) for r in data],style,label=algorithm)
                ax.set(xlabel='Chebyshev order M',ylabel='Absolute error',title=name);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('Deterministic polynomial truncation; identical finite torus and broadening')
        fig.tight_layout();p=destination/'chebyshev_convergence.png';fig.savefig(p,dpi=180);paths.append(str(p))
    plt.close(fig)
    relevant=[r for r in summaries if r['boundary']=='torus' and 'sigma2_rmse' in r]
    if relevant:
        first=relevant[0]['case_id'];maxm=max(r['M'] for r in relevant if r['case_id']==first)
        data=sorted([r for r in relevant if r['case_id']==first and r['M']==maxm],key=lambda r:r['n_probes'])
        fig,axes=plt.subplots(1,3,figsize=(12,3.8))
        for ax,name in zip(axes,('rho','sigma1','sigma2')):
            n=np.array([r['n_probes'] for r in data]);err=np.array([r[name+'_rmse'] for r in data]);se=np.array([r[name+'_mean_reported_se'] for r in data])
            ax.loglog(n,np.maximum(err,1e-18),'o-',label='RMSE across seeds')
            ax.loglog(n,np.maximum(se,1e-18),'s--',label='Estimated standard error')
            ax.loglog(n,max(se[0],1e-18)*np.sqrt(n[0]/n),':',label=r'$R^{-1/2}$ guide')
            ax.set(xlabel='Random vectors R',ylabel='Statistical error',title=name);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle(f'Stochastic traces at M={maxm}; individual realizations need not converge monotonically')
        fig.tight_layout();p=destination/'stochastic_convergence.png';fig.savefig(p,dpi=180);paths.append(str(p));plt.close(fig)
    return paths


def _comma_numbers(value, cast):
    return [cast(x.strip()) for x in str(value).split(',') if x.strip()]


def parse_arguments(argv=None):
    parser=argparse.ArgumentParser(description='BLG A/B/C real-space benchmark with exact complex-resolvent Chebyshev coefficients.',formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--out',default='blg_benchmark_results')
    parser.add_argument('--q',type=int,default=6);parser.add_argument('--q-list',default=None)
    parser.add_argument('--p',type=int,default=1)
    parser.add_argument('--n1',type=int,default=None);parser.add_argument('--n2',type=int,default=4)
    parser.add_argument('--cells1',type=int,default=2,help='N1/q if --n1 is omitted')
    parser.add_argument('--sizes',default=None,help='Comma-separated N1xN2 sizes; overrides n1,n2')
    parser.add_argument('--U',type=float,default=.08,help='By default the layer energy difference, onsite +/-U/2')
    parser.add_argument('--bias-convention',choices=['difference','onsite'],default='difference')
    parser.add_argument('--gamma0',type=float,default=.60);parser.add_argument('--gamma1',type=float,default=.38);parser.add_argument('--gamma3',type=float,default=.18,help='Positive magnitude; skew hopping is -gamma3')
    parser.add_argument('--phi-I',type=float,default=float(np.pi/6),help='Physical current angle in radians')
    parser.add_argument('--mu',type=float,default=.12);parser.add_argument('--mu-list',default=None)
    parser.add_argument('--eta',type=float,default=.08);parser.add_argument('--a-nm',type=float,default=.246)
    parser.add_argument('--boundary',choices=['torus','obc','both'],default='both')
    parser.add_argument('--margins',default='0,1',help='OBC window margins in both primitive directions')
    parser.add_argument('--theta1',type=float,default=0.);parser.add_argument('--theta2',type=float,default=0.)
    parser.add_argument('--normalization',choices=['cell','area','orbital'],default='cell')
    parser.add_argument('--methods',default='A,B,C');parser.add_argument('--M-list',default='32,64,128,256,512,1024')
    parser.add_argument('--trace-mode',choices=['exact','stochastic','both'],default='both')
    parser.add_argument('--rand-list',default='8,32,128');parser.add_argument('--rand-repeats',type=int,default=3)
    parser.add_argument('--stochastic-all-M',action='store_true');parser.add_argument('--compare-jackson',action='store_true')
    parser.add_argument('--seed',type=int,default=20261031);parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--backend',choices=['auto','numpy','torch'],default='auto')
    parser.add_argument('--device',default='auto',help='auto, cpu, cuda, cuda:0, etc.')
    parser.add_argument('--dtype',choices=['complex128','complex64'],default='complex128')
    parser.add_argument('--sparse-layout',choices=['csr','coo'],default='csr')
    parser.add_argument('--exact-method',choices=['auto','sparse','dense'],default='auto')
    parser.add_argument('--max-exact-orbitals',type=int,default=2048,help='Skip exact traces and factorization above this explicit memory/cost guard')
    parser.add_argument('--spectral-margin',type=float,default=.01)
    parser.add_argument('--threads',type=int,default=1);parser.add_argument('--workers',type=int,default=1,help='Independent q/size/mu CPU processes; use one per CUDA device')
    parser.add_argument('--timing-repeats',type=int,default=1)
    parser.add_argument('--self-test',action='store_true',help='Run independent self-tests and exit')
    parser.add_argument('--no-self-test',action='store_true');parser.add_argument('--no-plots',action='store_true')
    args=parser.parse_args(argv)
    for name in ('q','n2','cells1','eta','a_nm','batch','rand_repeats','max_exact_orbitals','threads','workers','timing_repeats'):
        if getattr(args,name)<=0:parser.error(f'{name} must be positive')
    if args.n1 is not None and args.n1<=0:parser.error('n1 must be positive')
    if args.seed<0:parser.error('seed must be nonnegative')
    return args


def main(argv=None):
    args=parse_arguments(argv);out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=vars(args).copy();cfg['phi_I']=cfg.pop('phi_I')
    cfg['U_input']=cfg['U'];cfg['U']=cfg['U']*(2 if args.bias_convention=='onsite' else 1)
    cfg['M_list']=sorted(set(_comma_numbers(args.M_list,int)))
    cfg['rand_list']=sorted(set(_comma_numbers(args.rand_list,int)))
    cfg['margins']=sorted(set(_comma_numbers(args.margins,int)))
    cfg['methods']=[s.strip().upper() for s in args.methods.split(',')]
    if not cfg['M_list'] or min(cfg['M_list'])<1:raise ValueError('M must be >=1')
    if not cfg['rand_list'] or min(cfg['rand_list'])<2:raise ValueError('random counts must be >=2')
    if not cfg['margins'] or min(cfg['margins'])<0:raise ValueError('margins must be nonnegative')
    if not set(cfg['methods'])<=set('ABC'):raise ValueError('methods must be a subset of A,B,C')
    backend=_make_backend(cfg)
    if args.workers>1 and backend.device.startswith('cuda'):
        raise ValueError('Use --workers 1 for a CUDA device; launch one process per GPU for multi-GPU runs')
    import scipy
    environment={'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
                 'platform':platform.platform(),'cpu_count':os.cpu_count(),
                 'backend':backend.metadata(),'configuration':cfg,
                 'notes':['Constant eta and bare vertices; no disorder vertex corrections.',
                          'A/B identity uses the full matching discrete magnetic Bloch mesh.',
                          'Reduced longitudinal BULK kernel; finite torus/local window are finite-size approximants.',
                          'OBC bulk marker has fixed S-left ordering; it does not exactly remove all finite-size edge effects.',
                          'Timings are hardware/run dependent; no universal absolute 1e-14 guarantee.',
                          'total_seconds = build + vertex transfer + resolver setup + median trace; shared setup is charged once per standalone row.',
                          'case wall_seconds includes all repeated measurements and reused setup; GPU memory peaks and operator counters are explicitly cumulative.']}
    (out/'metadata.json').write_text(json.dumps(environment,indent=2))
    print('Backend:',backend.metadata(),flush=True)
    if not args.no_self_test or args.self_test:
        with _thread_context(args.threads):checks=benchmark_self_test(backend)
        (out/'self_tests.json').write_text(json.dumps(checks,indent=2))
        print('Independent matrix, geometry, kernel and coefficient tests passed.',flush=True)
    if args.self_test:return 0
    qs=_comma_numbers(args.q_list,int) if args.q_list else [args.q]
    mus=_comma_numbers(args.mu_list,float) if args.mu_list else [args.mu]
    sizes=[tuple(map(int,s.lower().split('x'))) for s in args.sizes.split(',')] if args.sizes else None
    jobs=[]
    for q in qs:
        for n1,n2 in (sizes if sizes else [(args.n1 if args.n1 is not None else args.cells1*q,args.n2)]):
            if min(q,n1,n2)<=0:raise ValueError('All q and dimensions must be positive')
            if args.boundary in ('torus','both') and n1%q:raise ValueError(f'Torus requires q|N1: q={q},N1={n1}')
            if args.boundary in ('obc','both') and 2*max(cfg['margins'])>=min(n1,n2):raise ValueError('An OBC margin creates an empty window')
            for mu in mus:
                job=dict(cfg,q=q,n1=n1,n2=n2,mu=mu,case_id=f'case_{len(jobs):04d}')
                jobs.append(job)
    rows=[];completed=[]
    if args.workers==1:
        iterator=((job,run_case(job)) for job in jobs)
        for job,result in iterator:
            rows.extend(result['rows']);completed.append(result)
            (out/(job['case_id']+'.json')).write_text(json.dumps(result,indent=2))
            print(f"Completed {job['case_id']}: q={job['q']} size={job['n1']}x{job['n2']} mu={job['mu']}, {len(result['rows'])} rows",flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context('spawn')) as executor:
            futures={executor.submit(run_case,job):job for job in jobs}
            for future in as_completed(futures):
                job=futures[future];result=future.result();rows.extend(result['rows']);completed.append(result)
                (out/(job['case_id']+'.json')).write_text(json.dumps(result,indent=2))
                print(f"Completed {job['case_id']}: {len(result['rows'])} rows",flush=True)
    rows.sort(key=lambda r:(r['case_id'],r['boundary'],r['margin'],r['algorithm'],r.get('M',0),r['trace_mode'],r.get('random_repeat',0),r['n_probes']))
    _csv_write(out/'benchmark.csv',rows)
    summaries=stochastic_summary(rows);_csv_write(out/'stochastic_summary.csv',summaries)
    (out/'results.json').write_text(json.dumps({'cases':completed,'stochastic_summary':summaries},indent=2))
    if not args.no_plots:
        print('Plots:',create_plots(rows,summaries,out),flush=True)
    print('\nalgorithm          boundary margin M     probes       rho          sigma1         sigma2       seconds',flush=True)
    for r in rows:
        if r.get('random_repeat',0)>0:continue
        print(f"{r['algorithm']:<18} {r['boundary']:<7} {r['margin']:>4} {r.get('M',0):>5} {r['n_probes']:>7} {r['rho']:>13.6e} {r['sigma1']:>13.6e} {r['sigma2']:>13.6e} {r['trace_seconds']:>10.3f}",flush=True)
    print('Results:',str(out),flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
