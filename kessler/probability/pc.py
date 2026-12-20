"""Collision probability (Pc) for short-duration encounters.

Most conjunctions in LEO last well under a second at 10+ km/s, so the
standard assumptions apply (Foster 1992, Alfano, Chan):
  * both objects move in straight lines during the encounter;
  * their position errors are Gaussian and uncorrelated, so the relative
    position error has covariance C = C1 + C2;
  * a collision happens if the centres pass within HBR = r1 + r2.

Then only the plane perpendicular to the relative velocity matters (the
"encounter plane" or B-plane). The miss vector and C are projected into
it, and Pc is the integral of the 2D Gaussian over a disc of radius HBR.

Methods here:
  pc_foster   - the 2D integral, done as a 1D Gauss-Legendre integral along
                the major axis with the minor axis integrated exactly (erf).
  pc_max      - Alfano's maximum Pc when the covariance size is unknown:
                scale a fixed-shape covariance until Pc peaks. This is what
                CelesTrak SOCRATES reports as MAX_PROB.
  pc_monte_carlo - brute-force check by sampling (used for validation).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def encounter_frame(dr: np.ndarray, dv: np.ndarray) -> np.ndarray:
    """(E,2,3) projection onto the encounter plane.

    y = along relative velocity (dropped); x = in-plane direction of the miss
    vector; z = x cross y (normal to the relative orbit plane).
    """
    dr = np.atleast_2d(dr)
    dv = np.atleast_2d(dv)
    y = dv / np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-12)
    z = np.cross(dr, dv)
    zn = np.linalg.norm(z, axis=1, keepdims=True)
    # Degenerate (miss vector parallel to velocity): pick any normal.
    fallback = np.cross(y, np.where(np.abs(y[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    fb_n = np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-300)
    fallback = np.where(fb_n > 1e-12, fallback / fb_n, [[0.0, 0.0, 1.0]])
    z = np.where(zn > 1e-12, z / np.maximum(zn, 1e-300), fallback)
    x = np.cross(y, z)
    return np.stack([x, z], axis=1)


def project(P: np.ndarray, dr: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Miss vector (E,2) and covariance (E,2,2) in the encounter plane."""
    m = np.einsum("eij,ej->ei", P, np.atleast_2d(dr))
    C2 = np.einsum("eij,ejk,elk->eil", P, C, P)
    return m, C2


def pc_foster(m: np.ndarray, C2: np.ndarray, hbr: np.ndarray) -> np.ndarray:
    """Exact Pc for a disc of radius hbr (km) under N(m, C2)."""
    m = np.atleast_2d(m)
    C2 = np.atleast_3d(C2) if C2.ndim == 2 else C2
    hbr = np.broadcast_to(np.asarray(hbr, dtype=float), (m.shape[0],))
    w, V = np.linalg.eigh(C2)  # ascending eigenvalues: V[:, :, 1] is the major axis
    w = np.maximum(w, 1e-18)
    sig_minor = np.sqrt(w[:, 0])
    sig_major = np.sqrt(w[:, 1])
    mu_minor = np.einsum("ei,ei->e", V[:, :, 0], m)
    mu_major = np.einsum("ei,ei->e", V[:, :, 1], m)
    # Integrate along the major axis z over [a, b] = disc  intersect  mu +/- 8 sigma.
    a = np.maximum(-hbr, mu_major - 8 * sig_major)
    b = np.minimum(hbr, mu_major + 8 * sig_major)
    ok = b > a
    # Substitute z = hbr*sin(phi): removes the sqrt edge of the disc, so the
    # Gauss-Legendre rule converges fast (half-chord s = hbr*cos(phi)).
    pa = np.arcsin(np.clip(a / hbr, -1, 1))
    pb = np.arcsin(np.clip(b / hbr, -1, 1))
    half = 0.5 * (pb - pa)
    mid = 0.5 * (pb + pa)
    phi = mid[:, None] + half[:, None] * _GL_X[None, :]  # (E, 64)
    z = hbr[:, None] * np.sin(phi)
    s = hbr[:, None] * np.cos(phi)
    gz = np.exp(-0.5 * ((z - mu_major[:, None]) / sig_major[:, None]) ** 2) / (np.sqrt(2 * np.pi) * sig_major[:, None])
    fx = ndtr((s - mu_minor[:, None]) / sig_minor[:, None]) - ndtr((-s - mu_minor[:, None]) / sig_minor[:, None])
    pc = half * np.sum(_GL_W[None, :] * gz * fx * s, axis=1)  # dz = hbr cos(phi) dphi = s dphi
    return np.clip(np.where(ok, pc, 0.0), 0.0, 1.0)


def pc_small_hbr(m: np.ndarray, C2: np.ndarray, hbr: np.ndarray) -> np.ndarray:
    """Fast approximation: disc area x Gaussian density at the miss point."""
    det = C2[:, 0, 0] * C2[:, 1, 1] - C2[:, 0, 1] ** 2
    inv00 = C2[:, 1, 1] / det
    inv11 = C2[:, 0, 0] / det
    inv01 = -C2[:, 0, 1] / det
    q = inv00 * m[:, 0] ** 2 + 2 * inv01 * m[:, 0] * m[:, 1] + inv11 * m[:, 1] ** 2
    return np.minimum(hbr**2 / (2 * np.sqrt(det)) * np.exp(-0.5 * q), 1.0)


def pc_auto(m: np.ndarray, C2: np.ndarray, hbr: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """Exact Pc where it can matter, the cheap bound elsewhere (bulk use).

    The small-HBR value is accurate when hbr << sigma; the exact integral is
    run only for events whose approximation exceeds `floor` or where the
    disc is not small compared with the covariance.
    """
    approx = pc_small_hbr(m, C2, hbr)
    sig_min = np.sqrt(np.maximum(np.linalg.eigvalsh(C2)[:, 0], 1e-18))
    need = (approx > floor) | (hbr > 0.2 * sig_min)
    out = approx.copy()
    if need.any():
        idx = np.flatnonzero(need)
        for k in range(0, len(idx), 50_000):
            sl = idx[k : k + 50_000]
            out[sl] = pc_foster(m[sl], C2[sl], hbr[sl])
    out[~need] = np.minimum(approx[~need], floor)
    return out


def pc_max(m: np.ndarray, C0: np.ndarray, hbr: np.ndarray, iters: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Maximum Pc over a scale factor k of a fixed-shape covariance k^2*C0.

    For a small disc the peak is at k^2 = q/2 with q = m' C0^-1 m (the
    "dilution" point: a larger covariance spreads probability thinner, a
    smaller one concentrates it away from the disc). That gives the search
    bracket; a golden-section search on log(k) then finds the exact peak.
    Returns (pc_max, k_at_max).
    """
    det = C0[:, 0, 0] * C0[:, 1, 1] - C0[:, 0, 1] ** 2
    q = (C0[:, 1, 1] * m[:, 0] ** 2 - 2 * C0[:, 0, 1] * m[:, 0] * m[:, 1] + C0[:, 0, 0] * m[:, 1] ** 2) / det
    k0 = np.sqrt(np.maximum(q / 2, 1e-12))
    lo, hi = np.log(k0) - 2.5, np.log(k0) + 2.5
    g = (np.sqrt(5) - 1) / 2

    def f(logk):
        return pc_foster(m, C0 * np.exp(2 * logk)[:, None, None], hbr)

    for _ in range(iters):
        c = hi - g * (hi - lo)
        d = lo + g * (hi - lo)
        left = f(c) > f(d)
        hi = np.where(left, d, hi)
        lo = np.where(left, lo, c)
    best = 0.5 * (lo + hi)
    inside = np.linalg.norm(m, axis=1) <= hbr
    return np.where(inside, 1.0, f(best)), np.exp(best)


def pc_monte_carlo(dr: np.ndarray, dv: np.ndarray, C: np.ndarray, hbr: float, n: int = 200_000, seed: int = 0) -> float:
    """Sample relative-position errors in 3D, fly each sample straight past
    and count how many pass within hbr (no plane projection assumed)."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(C + 1e-15 * np.eye(3))
    samples = dr[None, :] + rng.standard_normal((n, 3)) @ L.T
    u = dv / np.linalg.norm(dv)
    along = samples @ u
    perp = samples - along[:, None] * u[None, :]
    return float(np.mean(np.einsum("ij,ij->i", perp, perp) <= hbr**2))
