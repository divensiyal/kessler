"""The all-vs-all close-approach kernel (compiled with numba).

Problem: 30,000 objects means 450 million pairs. Checking every pair at
every time step for a week is impossible. Instead:

1. Fine time steps. SGP4 is evaluated every 60 s; in between, positions
   come from cubic Hermite interpolation (it uses the position AND velocity
   at both ends, so it is accurate to about a metre in LEO). Screening runs
   every h = 10 s.

2. Spatial hashing ("never check all pairs"). At each fine step every
   object is dropped into a 3D grid cell of size L. Two objects can only be
   close if they sit in the same or neighbouring cells, so each object only
   looks at 14 cells (its own + 13 "forward" neighbours; the other 13 are
   covered when the neighbour looks back). With ~30,000 objects mostly
   alone in their cell, a step costs O(N), not O(N^2).

   How big must L be? We want every approach closer than D during the
   window [t - h/2, t + h/2). In h/2 two objects close in on each other by
   at most v_rel_max * h/2 (about 15.6 km/s * 5 s = 78 km), so at the step
   time they are within R = D + v_rel_max*h/2. Choosing L >= R guarantees
   such a pair is in neighbouring cells.

3. Linear time-of-closest-approach test. For each nearby pair we take the
   relative position dr and velocity dv at the step and solve for the
   minimum of |dr + dv*t|: t* = -(dr.dv)/|dv|^2. The pair is a candidate if
   t* falls in this step's window and the distance there is below D. Each
   encounter therefore belongs to exactly one step (no duplicates).

4. Refinement. Each candidate's exact TCA is found with Newton's method on
   f(t) = dr(t).dv(t) using the Hermite polynomials, so the final miss
   distance has metre-level accuracy relative to SGP4.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# 13 "forward" neighbour offsets: (dx,dy,dz) > (0,0,0) in lexicographic order.
_FWD = np.array(
    [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)],
    dtype=np.int64,
)
_OFF = 1 << 20  # keeps cell indices positive inside the packed key


@njit(cache=True, inline="always")
def _key(cx, cy, cz):
    return ((cx + _OFF) << 42) | ((cy + _OFF) << 21) | (cz + _OFF)


@njit(cache=True, inline="always")
def _slot(cx, cy, cz, mask):
    h = (cx * 73856093) ^ (cy * 19349663) ^ (cz * 83492791)
    return h & mask


@njit(cache=True, inline="always")
def _herm(p0, v0, p1, v1, tau, dt):
    t2 = tau * tau
    t3 = t2 * tau
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + tau
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    d00 = (6 * t2 - 6 * tau) / dt
    d10 = 3 * t2 - 4 * tau + 1
    d01 = (-6 * t2 + 6 * tau) / dt
    d11 = 3 * t2 - 2 * tau
    p = h00 * p0 + h10 * dt * v0 + h01 * p1 + h11 * dt * v1
    v = d00 * p0 + d10 * v0 + d01 * p1 + d11 * v1
    return p, v


@njit(cache=True, inline="always")
def _herm_acc(p0, v0, p1, v1, tau, dt):
    a00 = (12 * tau - 6) / (dt * dt)
    a10 = (6 * tau - 4) / dt
    a01 = (-12 * tau + 6) / (dt * dt)
    a11 = (6 * tau - 2) / dt
    return a00 * p0 + a10 * v0 + a01 * p1 + a11 * v1


@njit(cache=True)
def screen_kernel(R, V, valid, n_intervals, dt, nsub, D, vmax, out_i, out_j, out_k, out_tau):
    """Find candidate encounters. Returns (count, overflow_flag).

    R, V: (T, N, 3) time-major SGP4 samples spaced dt seconds.
    Only intervals [0, n_intervals) are searched.
    """
    T, N, _ = R.shape
    h = dt / nsub
    Rr = D + vmax * h * 0.5 + 0.5  # +0.5 km margin for curvature
    L = Rr
    Rr2 = Rr * Rr
    D2 = D * D
    ts = 1
    while ts < 4 * N:
        ts <<= 1
    mask = ts - 1
    slot_key = np.zeros(ts, dtype=np.int64)
    slot_head = np.full(ts, -1, dtype=np.int64)
    slot_stamp = np.full(ts, -1, dtype=np.int64)
    nxt = np.full(N, -1, dtype=np.int64)
    px = np.empty(N)
    py = np.empty(N)
    pz = np.empty(N)
    vx = np.empty(N)
    vy = np.empty(N)
    vz = np.empty(N)
    cx = np.empty(N, dtype=np.int64)
    cy = np.empty(N, dtype=np.int64)
    cz = np.empty(N, dtype=np.int64)
    idx = np.flatnonzero(valid)
    cap = out_i.shape[0]
    count = 0
    stamp = 0
    for k in range(n_intervals):
        for s in range(nsub):
            tau = s / nsub
            stamp += 1
            # 1) interpolate positions and insert into the hash grid
            for ii in range(idx.shape[0]):
                i = idx[ii]
                for a in range(3):
                    p, vv = _herm(R[k, i, a], V[k, i, a], R[k + 1, i, a], V[k + 1, i, a], tau, dt)
                    if a == 0:
                        px[i] = p
                        vx[i] = vv
                    elif a == 1:
                        py[i] = p
                        vy[i] = vv
                    else:
                        pz[i] = p
                        vz[i] = vv
                gx = np.int64(np.floor(px[i] / L))
                gy = np.int64(np.floor(py[i] / L))
                gz = np.int64(np.floor(pz[i] / L))
                cx[i] = gx
                cy[i] = gy
                cz[i] = gz
                key = _key(gx, gy, gz)
                sl = _slot(gx, gy, gz, mask)
                while True:
                    if slot_stamp[sl] != stamp:
                        slot_stamp[sl] = stamp
                        slot_key[sl] = key
                        slot_head[sl] = -1
                        break
                    if slot_key[sl] == key:
                        break
                    sl = (sl + 1) & mask
                nxt[i] = slot_head[sl]
                slot_head[sl] = i
            # 2) look for close pairs in own + forward-neighbour cells
            for ii in range(idx.shape[0]):
                i = idx[ii]
                for o in range(14):
                    if o == 0:
                        gx, gy, gz = cx[i], cy[i], cz[i]
                    else:
                        gx = cx[i] + _FWD[o - 1, 0]
                        gy = cy[i] + _FWD[o - 1, 1]
                        gz = cz[i] + _FWD[o - 1, 2]
                    key = _key(gx, gy, gz)
                    sl = _slot(gx, gy, gz, mask)
                    head = -1
                    while slot_stamp[sl] == stamp:
                        if slot_key[sl] == key:
                            head = slot_head[sl]
                            break
                        sl = (sl + 1) & mask
                    j = head
                    while j != -1:
                        if o > 0 or j > i:
                            dx = px[j] - px[i]
                            dy = py[j] - py[i]
                            dz = pz[j] - pz[i]
                            d2 = dx * dx + dy * dy + dz * dz
                            if d2 < Rr2:
                                ux = vx[j] - vx[i]
                                uy = vy[j] - vy[i]
                                uz = vz[j] - vz[i]
                                u2 = ux * ux + uy * uy + uz * uz
                                if u2 > 1e-12:
                                    tstar = -(dx * ux + dy * uy + dz * uz) / u2
                                elif k == 0 and s == 0:
                                    tstar = 0.0  # co-moving (docked / identical elements): report once per chunk
                                else:
                                    tstar = 1e30
                                if -0.5 * h <= tstar < 0.5 * h:
                                    mx = dx + ux * tstar
                                    my = dy + uy * tstar
                                    mz = dz + uz * tstar
                                    if mx * mx + my * my + mz * mz < D2:
                                        if count < cap:
                                            if i < j:
                                                out_i[count] = i
                                                out_j[count] = j
                                            else:
                                                out_i[count] = j
                                                out_j[count] = i
                                            out_k[count] = k
                                            out_tau[count] = tau + tstar / dt
                                        count += 1
                        j = nxt[j]
    return count, count > cap


@njit(cache=True)
def refine_kernel(R, V, dt, I, J, K, TAU, out_k, out_tau, out_miss, out_state):
    """Newton refinement of TCA on the Hermite polynomials.

    out_state[c] = r_i(3), v_i(3), r_j(3), v_j(3) at the refined TCA.
    """
    T = R.shape[0]
    kmax = T - 2
    for c in range(I.shape[0]):
        i = I[c]
        j = J[c]
        k = K[c]
        tau = TAU[c]
        if tau < 0.0 and k > 0:
            k -= 1
            tau += 1.0
        elif tau >= 1.0 and k < kmax:
            k += 1
            tau -= 1.0
        for _ in range(12):
            f = 0.0
            fp = 0.0
            for a in range(3):
                pi_, vi_ = _herm(R[k, i, a], V[k, i, a], R[k + 1, i, a], V[k + 1, i, a], tau, dt)
                pj_, vj_ = _herm(R[k, j, a], V[k, j, a], R[k + 1, j, a], V[k + 1, j, a], tau, dt)
                ai_ = _herm_acc(R[k, i, a], V[k, i, a], R[k + 1, i, a], V[k + 1, i, a], tau, dt)
                aj_ = _herm_acc(R[k, j, a], V[k, j, a], R[k + 1, j, a], V[k + 1, j, a], tau, dt)
                dr = pj_ - pi_
                dv = vj_ - vi_
                da = aj_ - ai_
                f += dr * dv
                fp += dv * dv + dr * da
            if fp <= 0.0:
                step = 0.05 if f < 0 else -0.05  # move downhill in distance
            else:
                step = -f / (fp * dt)
            if step > 0.5:
                step = 0.5
            elif step < -0.5:
                step = -0.5
            tau += step
            if tau < 0.0:
                if k > 0:
                    k -= 1
                    tau += 1.0
                else:
                    tau = 0.0
            elif tau >= 1.0:
                if k < kmax:
                    k += 1
                    tau -= 1.0
                else:
                    tau = 1.0
            if abs(step) < 1e-10:
                break
        m2 = 0.0
        for a in range(3):
            pi_, vi_ = _herm(R[k, i, a], V[k, i, a], R[k + 1, i, a], V[k + 1, i, a], tau, dt)
            pj_, vj_ = _herm(R[k, j, a], V[k, j, a], R[k + 1, j, a], V[k + 1, j, a], tau, dt)
            out_state[c, a] = pi_
            out_state[c, 3 + a] = vi_
            out_state[c, 6 + a] = pj_
            out_state[c, 9 + a] = vj_
            m2 += (pj_ - pi_) ** 2
        out_k[c] = k
        out_tau[c] = tau
        out_miss[c] = np.sqrt(m2)


@njit(cache=True)
def brute_force_min(R, V, dt, i, j, nsub_fine):
    """Reference: minimum distance of one pair by dense sampling (tests only)."""
    T = R.shape[0]
    best = 1e30
    best_t = 0.0
    for k in range(T - 1):
        for s in range(nsub_fine):
            tau = s / nsub_fine
            d2 = 0.0
            for a in range(3):
                pi_, _ = _herm(R[k, i, a], V[k, i, a], R[k + 1, i, a], V[k + 1, i, a], tau, dt)
                pj_, _ = _herm(R[k, j, a], V[k, j, a], R[k + 1, j, a], V[k + 1, j, a], tau, dt)
                d2 += (pj_ - pi_) ** 2
            if d2 < best:
                best = d2
                best_t = (k + tau) * dt
    return np.sqrt(best), best_t
