"""Smallest collision-avoidance manoeuvre (delta-v) for a risky conjunction.

Idea: a tiny burn some time before TCA shifts where the satellite is at TCA.
The best direction is almost always along-track: speeding up raises the
orbit on the far side and lengthens the period, so the satellite arrives
later; the in-track shift grows by about 3 * dv * (time since burn) per
second of lead time. So 1 cm/s applied one orbit (~95 min) early moves the
satellite ~170 m at TCA.

Method:
 1. Back-propagate the manoeuvring object from its TCA state to the burn
    time with a numerical propagator (two-body + J2, DOP853).
 2. Sensitivity matrix S (3x3): how a small burn along R, T, N moves the
    TCA position, by finite differences (three extra propagations).
    Projected into the encounter plane: M = P S (2x3).
 3. After a burn dv, the miss in the plane is m0 + M dv and Pc follows
    from the same Foster integral. Search directions on a sphere and burn
    magnitudes on a log grid for the smallest |dv| with Pc <= target, then
    polish the best one with bisection.
 4. Repeat for several lead times (0.5 ... 6 orbits) and keep the cheapest.
 5. Verify with a full nonlinear propagation of both objects through the
    encounter window, giving the before/after miss, Pc and distance curve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from ..probability.pc import encounter_frame, pc_foster, project
from ..uncertainty.residuals import rtn_basis

MU = 398600.4418
RE = 6378.137
J2 = 1.08262668e-3


def _rhs(t, y):
    r = y[:3]
    rn2 = r @ r
    rn = np.sqrt(rn2)
    a = -MU * r / (rn2 * rn)
    f = 1.5 * J2 * MU * RE**2 / rn**5
    z2 = r[2] ** 2 / rn2
    a = a + f * np.array([r[0] * (5 * z2 - 1), r[1] * (5 * z2 - 1), r[2] * (5 * z2 - 3)])
    return np.concatenate([y[3:], a])


def propagate(state: np.ndarray, dt_s: float, t_eval=None) -> np.ndarray:
    if dt_s == 0:
        return state.copy() if t_eval is None else np.repeat(state[:, None], len(t_eval), axis=1)
    sol = solve_ivp(_rhs, (0.0, dt_s), state, method="DOP853", rtol=1e-11, atol=1e-9, t_eval=t_eval)
    return sol.y[:, -1] if t_eval is None else sol.y


@dataclass
class Plan:
    feasible: bool
    maneuvering: int  # 1 or 2 (which object burns)
    lead_orbits: float
    burn_unix: float
    dv_rtn_m_s: list[float]
    dv_m_s: float
    pc_before: float
    pc_after: float
    miss_before_km: float
    miss_after_km: float
    tca_shift_s: float
    tradeoff: list[dict]  # dv needed vs lead time
    curve: dict  # before/after distance vs time around TCA
    bplane: dict  # before/after miss points in the encounter plane

    def as_json(self) -> dict:
        return self.__dict__


def _direction_grid(n: int = 160) -> np.ndarray:
    # Fibonacci sphere + the six principal RTN directions.
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5**0.5) * k
    pts = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)
    return np.vstack([np.eye(3), -np.eye(3), pts])


def _min_dv_for_target(m0, M, C2, hbr, target):
    """Smallest |dv| (km/s, as a 3-vector in RTN) with Pc <= target."""
    dirs = _direction_grid()
    mags = np.logspace(-8, -2.5, 56)  # 0.01 mm/s ... 3 m/s
    D = dirs.shape[0]
    shifts = np.einsum("ij,dj->di", M, dirs)  # (D, 2) plane shift per unit dv
    mm = m0[None, None, :] + shifts[:, None, :] * mags[None, :, None]  # (D, K, 2)
    flat = mm.reshape(-1, 2)
    pc = pc_foster(flat, np.repeat(C2[None], len(flat), axis=0), np.full(len(flat), hbr)).reshape(D, -1)
    ok = pc <= target
    first = np.where(ok.any(axis=1), ok.argmax(axis=1), -1)
    best, best_dv = None, np.inf
    cand = np.flatnonzero(first >= 0)
    cand = cand[np.argsort(mags[first[cand]])][:8]  # polish only the most promising directions
    for d in cand:
        k = first[d]
        lo = mags[k - 1] if k > 0 else 0.0
        hi = mags[k]
        for _ in range(30):  # bisection between the last failing and first passing magnitude
            mid = 0.5 * (lo + hi)
            p = pc_foster((m0 + M @ dirs[d] * mid)[None], C2[None], np.array([hbr]))[0]
            if p <= target:
                hi = mid
            else:
                lo = mid
        if hi < best_dv:
            best_dv, best = hi, dirs[d] * hi
    return best


def plan_avoidance(
    r1, v1, r2, v2, C: np.ndarray, hbr_km: float, tca_unix: float, now_unix: float,
    maneuvering: int = 1, target: float = 1e-6, leads=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.5, 5.5, 6.0),
) -> Plan:  # fmt: skip
    r1, v1, r2, v2 = (np.asarray(x, dtype=float) for x in (r1, v1, r2, v2))
    if maneuvering == 2:
        r1, v1, r2, v2 = r2, v2, r1, v1
    dr0 = r2 - r1
    dv_rel = v2 - v1
    P = encounter_frame(dr0[None], dv_rel[None])
    m0, C2 = project(P, dr0[None], C[None])
    m0, C2, P = m0[0], C2[0], P[0]
    pc0 = float(pc_foster(m0[None], C2[None], np.array([hbr_km]))[0])
    a = 1.0 / (2.0 / np.linalg.norm(r1) - (v1 @ v1) / MU)
    period = 2 * np.pi * np.sqrt(a**3 / MU)
    s_tca = np.concatenate([r1, v1])
    tradeoff, best = [], None
    for L in leads:
        lead_s = L * period
        if tca_unix - lead_s < now_unix + 1800:  # need at least 30 min to upload a command
            continue
        s_b = propagate(s_tca, -lead_s)
        nominal = propagate(s_b, lead_s)
        B = rtn_basis(s_b[None, :3], s_b[None, 3:])[0]  # rows R,T,N at burn
        eps = 1e-5  # km/s (1 cm/s): small enough to stay linear
        S = np.empty((3, 3))
        for k in range(3):
            pert = s_b.copy()
            pert[3:] += eps * B[k]
            S[:, k] = (propagate(pert, lead_s)[:3] - nominal[:3]) / eps
        M = P @ S
        if pc0 <= target:
            dv = np.zeros(3)
        else:
            dv = _min_dv_for_target(m0, M, C2, hbr_km, target)
        if dv is None:
            continue
        tradeoff.append({"lead_orbits": L, "dv_mm_s": float(np.linalg.norm(dv) * 1e6)})
        if best is None or np.linalg.norm(dv) < np.linalg.norm(best[1]):
            best = (L, dv, s_b, B, lead_s)
    if best is None:
        return Plan(False, maneuvering, 0, 0, [0, 0, 0], 0, pc0, pc0, float(np.linalg.norm(dr0)),
                    float(np.linalg.norm(dr0)), 0, tradeoff, {}, {})  # fmt: skip
    L, dv, s_b, B, lead_s = best
    win = 600.0
    t_rel = np.linspace(-win, win, 241)
    sec = propagate(propagate(np.concatenate([r2, v2]), -win), 2 * win, t_eval=t_rel + win)
    path_before = propagate(propagate(s_b, lead_s - win), 2 * win, t_eval=t_rel + win)
    d_before = np.linalg.norm(sec[:3] - path_before[:3], axis=0)

    def verify(dv_vec):
        """Nonlinear check: fly the burn, find the new TCA, recompute Pc."""
        start = s_b.copy()
        start[3:] += B.T @ dv_vec
        path = propagate(propagate(start, lead_s - win), 2 * win, t_eval=t_rel + win)
        d_after = np.linalg.norm(sec[:3] - path[:3], axis=0)
        k = int(np.argmin(d_after))
        lo, hi = max(k - 1, 0), min(k + 1, len(t_rel) - 1)
        tt = np.linspace(t_rel[lo], t_rel[hi], 201)
        pa = propagate(propagate(start, lead_s + t_rel[lo]), tt[-1] - tt[0], t_eval=tt - tt[0])
        ps = propagate(propagate(np.concatenate([r2, v2]), t_rel[lo]), tt[-1] - tt[0], t_eval=tt - tt[0])
        dd = np.linalg.norm(ps[:3] - pa[:3], axis=0)
        kk = int(np.argmin(dd))
        dr1, dv1 = ps[:3, kk] - pa[:3, kk], ps[3:, kk] - pa[3:, kk]
        P1 = encounter_frame(dr1[None], dv1[None])
        m1, C21 = project(P1, dr1[None], C[None])
        return float(pc_foster(m1, C21, np.array([hbr_km]))[0]), float(dd[kk]), float(tt[kk]), d_after, m1

    pc1, miss1, tshift, d_after, m1 = verify(dv)
    for _ in range(6):  # the linear sensitivity is approximate: scale up until the real Pc meets the target
        if pc1 <= target * 1.05 or not np.any(dv):
            break
        dv = dv * 1.25
        pc1, miss1, tshift, d_after, m1 = verify(dv)
    step = 4
    return Plan(
        feasible=True, maneuvering=maneuvering, lead_orbits=L, burn_unix=float(tca_unix - lead_s),
        dv_rtn_m_s=[float(x * 1000) for x in dv], dv_m_s=float(np.linalg.norm(dv) * 1000),
        pc_before=pc0, pc_after=pc1, miss_before_km=float(np.linalg.norm(dr0)), miss_after_km=miss1,
        tca_shift_s=tshift, tradeoff=tradeoff,
        curve={"t_s": t_rel[::step].round(1).tolist(), "before_km": d_before[::step].round(4).tolist(),
               "after_km": d_after[::step].round(4).tolist()},
        bplane={"before": [float(m0[0]), float(m0[1])], "after": [float(m1[0, 0]), float(m1[0, 1])],
                "C2": [[float(C2[0, 0]), float(C2[0, 1])], [float(C2[1, 0]), float(C2[1, 1])]]},
    )  # fmt: skip
