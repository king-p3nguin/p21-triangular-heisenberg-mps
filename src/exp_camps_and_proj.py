"""Focused Phase 2B Experiments:
1. Exact SO(2) R_y(phi) symmetry-projection energy gain on bare512
2. Improved 2-diagonal ribbon & log-distance SA orderings at D=128
3. Adaptive Real CAMPS-DMRG (all 18 real 2-qubit Clifford cosets) on diag_xm_pair_snake and diag_xm_snake
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.linalg import eigh

from bench_camps import adaptive_camps_layer_search, run_dmrg_case
from camps_explore import enumerate_real_cl2_cosets
from dmrg_engine import GpuDmrgSolver, load_mps_from_submission
from lattice import NSITE, L, check_budget, coord_site, load_bonds, make_orderings
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64


def eval_cross_mpo_f64(As_bra: list[np.ndarray], As_ket: list[np.ndarray], W: list[np.ndarray]) -> tuple[float, float]:
    """Compute exact (<bra|W|ket>, <bra|ket>) normalized by sqrt(<bra|bra><ket|ket>).
    Assumes As_bra and As_ket are normalized (<bra|bra>=<ket|ket>=1).
    """
    Lenv = np.ones((1, 1, 1), dtype=np.float64)
    Oenv = np.ones((1, 1), dtype=np.float64)
    Nbra = np.ones((1, 1), dtype=np.float64)
    Nket = np.ones((1, 1), dtype=np.float64)
    for Ab, Ak, wk in zip(As_bra, As_ket, W):
        wL, _, _, wR = wk.shape
        _, dl_b, dr_b = Ab.shape
        _, _dl_k, dr_k = Ak.shape
        Nbra_n = Ab[0].T @ (Nbra @ Ab[0]) + Ab[1].T @ (Nbra @ Ab[1])
        Nket_n = Ak[0].T @ (Nket @ Ak[0]) + Ak[1].T @ (Nket @ Ak[1])
        sb = math.sqrt(max(float(np.linalg.norm(Nbra_n)), 1e-300))
        sk = math.sqrt(max(float(np.linalg.norm(Nket_n)), 1e-300))
        sc = sb * sk
        Nbra = Nbra_n / (sb * sb)
        Nket = Nket_n / (sk * sk)

        Oenv = (Ab[0].T @ (Oenv @ Ak[0]) + Ab[1].T @ (Oenv @ Ak[1])) / sc

        T = np.empty((wL, 2, dl_b, dr_k), dtype=np.float64)
        for a in range(wL):
            T[a, 0] = Lenv[a] @ Ak[0]
            T[a, 1] = Lenv[a] @ Ak[1]
        W_L2R = wk.transpose(3, 1, 0, 2).reshape(2 * wR, 2 * wL)
        U = (W_L2R @ T.reshape(2 * wL, dl_b * dr_k)).reshape(wR, 2 * dl_b, dr_k)
        Qb = Ab.reshape(2 * dl_b, dr_b)
        Lnew = np.empty((wR, dr_b, dr_k), dtype=np.float64)
        for b in range(wR):
            Lnew[b] = (Qb.T @ U[b]) / sc
        Lenv = Lnew
    den = math.sqrt(float(Nbra[0, 0] * Nket[0, 0]))
    return float(Lenv[0, 0, 0] / den), float(Oenv[0, 0] / den)


def rotate_mps_y(As: list[np.ndarray], phi: float) -> list[np.ndarray]:
    c, s = math.cos(0.5 * phi), math.sin(0.5 * phi)
    out = []
    for A in As:
        B = np.empty_like(A)
        B[0] = c * A[0] - s * A[1]
        B[1] = s * A[0] + c * A[1]
        out.append(B)
    return out


def exp_ry_projection():
    print("=== EXP 1: EXACT SO(2) R_y(phi) PROJECTION GAIN ON bare512 (D=512 -> truncated D=128 test first) ===", flush=True)
    bonds = load_bonds()
    As512, order = load_mps_from_submission("scratch/bare512_sub/mps.npz")
    W = build_exact_mpo(bonds, order, compress_tol=1e-12)
    # Use K=8 equally spaced angles: by SO(2) invariance of H, H_{ab} and S_{ab} depend ONLY on |a-b|!
    # So we only need 5 contractions: phi = 0, 45, 90, 135, 180 deg!
    # Wait: even 12 angles only needs 7 contractions: 0, 30, 60, 90, 120, 150, 180!
    # Let's test on a D=128 MPS first (takes 2 seconds total!), then check bare512 on 45, 90, 180 deg!
    _e128, As128, _ = run_dmrg_case(bonds, order, [], d_target=128, pin_h=0.2, init_mode="120deg", label="proj_base_D128")
    for label, As_use in [("D128", As128)]:
        H_phi = {}
        S_phi = {}
        for deg in [0, 30, 45, 60, 90, 120, 135, 150, 180]:
            t0 = time.time()
            h_v, s_v = eval_cross_mpo_f64(As_use, rotate_mps_y(As_use, math.radians(deg)), W)
            H_phi[deg] = h_v
            S_phi[deg] = s_v
            e_ratio = h_v / s_v if abs(s_v) > 1e-9 else float("nan")
            print(f"  [{label}] phi={deg:3d} deg: S={s_v:+.6e} H={h_v:+.6e} H/S={e_ratio:.6f} ({time.time()-t0:.1f}s)", flush=True)
        for K in [2, 3, 4, 6, 8, 12]:
            step = 360 // K
            if any(min(d, 360 - d) not in H_phi for d in range(0, 360, step)):
                continue
            Hmat = np.zeros((K, K))
            Smat = np.zeros((K, K))
            for i in range(K):
                for j in range(K):
                    d = abs(i - j) * step
                    d = min(d, 360 - d)
                    Hmat[i, j] = H_phi[d]
                    Smat[i, j] = S_phi[d]
            # Equal-weight projection (m_y = 0) and optimal generalized eigen
            e_eq = float(np.sum(Hmat) / np.sum(Smat))
            # Filter tiny S eigenvalues
            se, sv = eigh(Smat)
            keep = se > 1e-10 * se[-1]
            X = sv[:, keep] / np.sqrt(se[keep])
            Hred = X.T @ Hmat @ X
            e_opt = float(np.min(eigh(Hred, eigvals_only=True)))
            print(f"  [{label}] K={K:2d} R_y projection: E_base={H_phi[0]:.6f} -> E_m0={e_eq:.6f} (dE={e_eq - H_phi[0]:+.6f}) E_opt={e_opt:.6f}", flush=True)

    # Also test D=512 at K=4 (0, 90, 180) and K=6 (0, 60, 120, 180)
    print("  Checking bare512 at phi = 0, 60, 90, 120, 180 deg...", flush=True)
    H5, S5 = {}, {}
    for deg in [0, 60, 90, 120, 180]:
        t0 = time.time()
        hv, sv = eval_cross_mpo_f64(As512, rotate_mps_y(As512, math.radians(deg)), W)
        H5[deg], S5[deg] = hv, sv
        print(f"  [D512] phi={deg:3d} deg: S={sv:+.6e} H={hv:+.6e} H/S={(hv/sv if abs(sv)>1e-9 else float('nan')):.6f} ({time.time()-t0:.1f}s)", flush=True)
    for K, degs in [(2, [0, 180]), (3, [0, 120, 120]), (4, [0, 90, 180, 90]), (6, [0, 60, 120, 180, 120, 60])]:
        e_eq = sum(H5[d] for d in degs) / sum(S5[d] for d in degs)
        print(f"  [D512] K={K:2d} R_y projection: E_base={H5[0]:.6f} -> E_m0={e_eq:.6f} (dE={e_eq - H5[0]:+.6f})", flush=True)


def make_ribbon(width: int, shift: int = 0, ham_fix: bool = False) -> list[int]:
    o: list[int] = []
    d_min = -(L - 1) - shift
    strip_idx = 0
    for start in range(d_min, L, width):
        pts = []
        for d in range(start, start + width):
            if -(L - 1) <= d <= L - 1:
                for x in range(L):
                    y = x - d
                    if 0 <= y < L:
                        tie = d if (not ham_fix or strip_idx % 2 == 0) else -d
                        pts.append((x + y, tie, coord_site(x, y)))
        if not pts:
            continue
        pts.sort()
        if strip_idx % 2 == 1:
            pts.reverse()
        o.extend(p[2] for p in pts)
        strip_idx += 1
    assert sorted(o) == list(range(NSITE))
    return o


def sa_logdist_order(bonds, init_order: list[int], steps: int = 60000, seed: int = 123) -> list[int]:
    """Optimize 1D ordering by simulated annealing on sum log(1 + |pos_i - pos_j|) + mild cut penalty."""
    rng = np.random.default_rng(seed)
    order = list(init_order)
    pos = [0] * NSITE
    for k, s in enumerate(order):
        pos[s] = k
    nbrs: list[list[int]] = [[] for _ in range(NSITE)]
    for i, j in bonds:
        nbrs[i].append(j)
        nbrs[j].append(i)

    def bond_cost(dist: int) -> float:
        return math.log(1.0 + dist) + 0.04 * dist

    cur_cost = sum(bond_cost(abs(pos[i] - pos[j])) for i, j in bonds)
    best_cost = cur_cost
    best_order = list(order)

    for step in range(steps):
        T = 0.5 * (0.002 / 0.5) ** (step / steps)
        # Swap two nearby positions (distance 1..18)
        a = int(rng.integers(0, NSITE))
        span = int(rng.integers(1, 20))
        b = a + span if rng.random() < 0.5 else a - span
        if b < 0 or b >= NSITE or a == b:
            continue
        sa, sb = order[a], order[b]
        # Compute delta cost over incident edges
        delta = 0.0
        for u in nbrs[sa]:
            if u == sb:
                continue
            delta += bond_cost(abs(b - pos[u])) - bond_cost(abs(a - pos[u]))
        for u in nbrs[sb]:
            if u == sa:
                continue
            delta += bond_cost(abs(a - pos[u])) - bond_cost(abs(b - pos[u]))
        if delta <= 0.0 or rng.random() < math.exp(-delta / T):
            order[a], order[b] = sb, sa
            pos[sa], pos[sb] = b, a
            cur_cost += delta
            if cur_cost < best_cost:
                best_cost = cur_cost
                best_order = list(order)
    return best_order


def exp_orderings_and_camps():
    bonds = load_bonds()
    make_orderings(bonds)

    print("\n=== EXP 2: ENHANCED RIBBON & SA LOG-DIST ORDERINGS (D=128) ===", flush=True)
    w2_sh0 = make_ribbon(2, 0, False)
    w2_sh1 = make_ribbon(2, 1, False)
    w2_ham0 = make_ribbon(2, 0, True)
    w2_ham1 = make_ribbon(2, 1, True)
    w3_sh1 = make_ribbon(3, 1, False)
    sa_ord = sa_logdist_order(bonds, w2_sh0, steps=80000, seed=42)
    bud_sa = check_budget(bonds, sa_ord, dmax=1024)
    print(f"SA log-dist order: maxCh={bud_sa['max_channels']}, maxCut={bud_sa['max_bond_cut']}, avgCut={bud_sa['avg_bond_cut']:.2f}, flops1024={bud_sa['flop_frac']*100:.1f}%", flush=True)

    best_ord_name, best_ord, best_e, best_As = "", w2_sh0, 1e9, None
    for name, o in [
        ("ribbon_w2_sh0", w2_sh0),
        ("ribbon_w2_sh1", w2_sh1),
        ("ribbon_w2_ham0", w2_ham0),
        ("ribbon_w2_ham1", w2_ham1),
        ("ribbon_w3_sh1", w3_sh1),
        ("sa_logdist", sa_ord),
    ]:
        e, As, _ = run_dmrg_case(bonds, o, [], d_target=128, pin_h=0.2, init_mode="120deg", label=name)
        if e < best_e:
            best_e, best_ord_name, best_ord, best_As = e, name, o, As

    print(f"\n=== EXP 3: ADAPTIVE REAL CAMPS-DMRG ON {best_ord_name} (E_bare={best_e:.6f}, D=128) ===", flush=True)
    cosets = enumerate_real_cl2_cosets()
    As = best_As
    gates: list[tuple[str, tuple[int, ...]]] = []
    for layer in range(6):
        parity = layer % 2
        As, gates, n_acc, tot_ds = adaptive_camps_layer_search(
            bonds, best_ord, As, gates, cosets, parity=parity, d_bond=128, d_budget_target=1024, min_ds=0.002
        )
        bud = check_budget(bonds, best_ord, gates=gates, dmax=1024, real=True)
        print(
            f"  Layer {layer+1} (par={parity}): accepted {n_acc} gates, tot_dS={tot_ds:.4f}, "
            f"total_gates={len(gates)}, maxCh={bud['max_channels']}/96, flops1024={bud['flop_frac']*100:.1f}%",
            flush=True,
        )
        if n_acc == 0:
            break
        W_cur = build_exact_mpo(bonds, best_ord, gates=gates, compress_tol=1e-12)
        e_pre, _ = eval_mpo_expectation_f64(As, W_cur)
        solver = GpuDmrgSolver(W_cur, max_D=128, allow_twosite=True)
        for sw in range(4):
            solver.sweep_2site(As, d_bond=128, noise=(1e-6 if sw == 0 else 0.0), max_iter=16, init_envs=(sw == 0))
        for _ in range(2):
            solver.sweep_1site(As, d_bond=128, noise=0.0, max_iter=16, init_envs=False)
        e_post, _ = eval_mpo_expectation_f64(As, W_cur)
        maxS, avgS = float(np.max(solver.bond_entropies)), float(np.mean(solver.bond_entropies))
        solver.close()
        print(
            f"  ==> Layer {layer+1}: E_pre={e_pre:.6f} -> E_post={e_post:.6f} "
            f"(dE vs bare = {e_post - best_e:+.6f}) | maxS={maxS:.3f} avgS={avgS:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    exp_ry_projection()
    exp_orderings_and_camps()
