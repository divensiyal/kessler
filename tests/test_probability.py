import numpy as np

from kessler.probability.pc import encounter_frame, pc_auto, pc_foster, pc_max, pc_monte_carlo, project


def test_zero_miss_isotropic_closed_form():
    # Head-on miss of 0 with circular covariance: Pc = 1 - exp(-R^2 / (2 sigma^2))
    for sigma, R in [(0.1, 0.02), (0.05, 0.05), (1.0, 0.01)]:
        pc = pc_foster(np.zeros((1, 2)), np.array([np.eye(2) * sigma**2]), np.array([R]))[0]
        assert abs(pc - (1 - np.exp(-(R**2) / (2 * sigma**2)))) < 1e-9


def test_foster_matches_monte_carlo():
    rng = np.random.default_rng(3)
    for _ in range(6):
        dr = rng.normal(size=3) * 0.15
        dv = rng.normal(size=3) * 7
        A = rng.normal(size=(3, 3)) * 0.1
        C = A @ A.T + np.eye(3) * 0.002
        R = 0.03
        P = encounter_frame(dr[None], dv[None])
        m, C2 = project(P, dr[None], C[None])
        pc = pc_foster(m, C2, np.array([R]))[0]
        mc = pc_monte_carlo(dr, dv, C, R, n=400_000, seed=1)
        assert abs(pc - mc) < 4 * np.sqrt(max(mc, 1e-6) / 400_000) + 2e-5


def test_auto_matches_exact_and_small_hbr():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(500, 2)) * 2
    L = rng.normal(size=(500, 2, 2))
    C2 = np.einsum("eij,ekj->eik", L, L) + np.eye(2) * 0.05
    hbr = np.full(500, 0.02)
    exact = pc_foster(m, C2, hbr)
    auto = pc_auto(m, C2, hbr)
    big = exact > 1e-10
    assert np.allclose(auto[big], exact[big], rtol=1e-6)


def test_max_pc_matches_small_hbr_formula():
    C0 = np.array([[[0.1**2, 0.0], [0.0, 0.3**2]]])
    m = np.array([[1.0, 0.5]])
    R = np.array([0.01])
    pmax, k = pc_max(m, C0, R)
    q = (m[0, 0] / 0.1) ** 2 + (m[0, 1] / 0.3) ** 2
    approx = R[0] ** 2 / (np.e * np.sqrt(np.linalg.det(C0[0])) * q)
    assert abs(pmax[0] / approx - 1) < 0.01
    assert abs(k[0] - np.sqrt(q / 2)) / np.sqrt(q / 2) < 0.01
