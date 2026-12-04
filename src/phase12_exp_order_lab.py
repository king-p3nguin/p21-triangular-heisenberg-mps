"""Phase 12 Lab: Exact Bond-Correlation Weights + Exponential-Bottleneck Ordering Optimization.

1. Measures exact two-spin correlations C_ij = <X_i X_j + Y_i Y_j + Z_i Z_j> for all 385 bonds
   on the converged D=256 state (`scratch/p10d_super_256`).
2. Tests surgical bottleneck fixes (`fix2_k58_k77`) and exponential-bottleneck simulated annealing
   (`sum_k exp(alpha * wec(k))` +/- weighted log-span locality) using exact measured |C_ij| weights,
   comparing against `p10d_super_256` (-295.761302) at D=256 with identical S^2-annealing.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np

from dmrg_engine import (
    GpuDmrgSolver,
    canonicalize_right,
    load_mps_from_submission,
    make_120_deg_mps,
    save_mps_submission,
)
from exp_phase3b_basins import build_h_plus_lambda_s2_mpo
from lattice import check_budget, load_bonds, site_coords
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64


def measure_exact_bond_correlations(
    As_in: list[np.ndarray], order: list[int], bonds: list[tuple[int, int]]
) -> dict[tuple[int, int], float]:
    """Compute exact <X_i X_j + Y_i Y_j + Z_i Z_j> for every bond <i,j> on a real MPS."""
    n = len(As_in)
    As = [a.astype(np.float64, copy=True) for a in As_in]
    # Canonicalize right so right environments are identity when sweeping left-to-right!
    As = canonicalize_right(As)
    # Normalize site 0 so <psi|psi> = 1
    nrm = float(np.linalg.norm(As[0]))
    As[0] /= nrm

    pos = {s: k for k, s in enumerate(order)}
    # Group bonds by left MPS position p1 < p2
    by_start: dict[int, list[tuple[int, int, int]]] = {}
    for bi, (u, v) in enumerate(bonds):
        p1, p2 = pos[u], pos[v]
        if p1 > p2:
            p1, p2 = p2, p1
        by_start.setdefault(p1, []).append((p2, u, v))

    # Active left-transfer matrices for open operators: key = (end_pos, op_idx, u, v)
    # op_idx: 0 = X (s' = 1-s), 1 = iY (real skew: [[0, 1], [-1, 0]], so <Y_i Y_j> = -<(iY)_i (iY)_j>), 2 = Z (diag(1, -1))
    # Even simpler: maintain one active transfer per (start_pos, op_idx) since all bonds starting at p1 share the same left operator!
    # Wait: even better, maintain active[p1] = [T_X, T_iY, T_Z] while p1 has any bond ending >= k!
    max_end_for_start = {p1: max(e for e, _, _ in lst) for p1, lst in by_start.items()}
    ends_at: dict[int, list[tuple[int, int, int]]] = {}
    for p1, lst in by_start.items():
        for p2, u, v in lst:
            ends_at.setdefault(p2, []).append((p1, u, v))

    active: dict[int, list[np.ndarray]] = {}
    corrs: dict[tuple[int, int], float] = {}

    # Sweep left-to-right maintaining left-canonical gauge at sites < k
    # Actually at step k, As[k] is the orthogonality center (right-canonical for > k, left-canonical for < k)!
    #Wait: when As[k] is orthogonality center, <psi| O_p1 O_p2 |psi> with p1 < p2 <= k requires right env = I at k!
    # If we keep left-canonical on < k, then for any p2 == k, contracting active[p1] with O_k on As[k] and taking trace gives exact <O_p1 O_p2> because As[>k] is right-canonical (R = I)!
    # Let's verify: at k=0, As[0] is center and As[1:] is right-canonical. After step k, we QR As[k] -> Q (left-canonical), R -> As[k+1] (new center)!
    for k in range(n):
        A = As[k]  # shape (2, dl, dr), center of orthogonality!
        A0, A1 = A[0], A[1]  # (dl, dr)

        # 1. Close any bonds ending at k!
        if k in ends_at:
            # For closing at center k, right env is I_dr, so <O_p1 O_k> = sum_{s,s'} O_{s,s'} Tr(T^T A[s] A[s']^T)
            # Wait: T has indices (l_bra, l_ket). Contracting T with A_bra (l_bra, r) and A_ket (l_ket, r) summed over r:
            # M_ss' = sum_{l1, l2, r} T[l1, l2] A[s, l1, r] A[s', l2, r] = sum_{l1, r} (T @ A[s'])[l1, r] * A[s, l1, r]
            # Wait: check sign for Y! Y = [[0, -i], [i, 0]], so Y_i Y_j = -(iY)_i (iY)_j where (iY) = [[0, 1], [-1, 0]].
            # Let op(A_ket) = sum_{s'} Op_{s, s'} A[s']:
            #   X:  op_0 = A1,  op_1 = A0
            #   iY: op_0 = A1,  op_1 = -A0  (since (iY)_{0,1} = +1, (iY)_{1,0} = -1)
            #   Z:  op_0 = A0,  op_1 = -A1
            for p1, u, v in ends_at[k]:
                TX, TiY, TZ = active[p1]
                # X_p1 X_k
                val_x = float(np.sum((TX @ A1) * A0) + np.sum((TX @ A0) * A1))
                # Y_p1 Y_k = -(iY)_p1 (iY)_k
                val_y = -float(np.sum((TiY @ A1) * A0) - np.sum((TiY @ A0) * A1))
                # Z_p1 Z_k
                val_z = float(np.sum((TZ @ A0) * A0) - np.sum((TZ @ A1) * A1))
                corrs[(u, v)] = val_x + val_y + val_z

        if k == n - 1:
            break

        # 2. Left-canonicalize A[k] -> Q[k], absorb R into A[k+1]
        d, dl, dr = A.shape
        M = A.transpose(1, 0, 2).reshape(dl * d, dr)
        Q, R = np.linalg.qr(M, mode="reduced")
        r_dim = Q.shape[1]
        Q_ten = Q.reshape(dl, d, r_dim).transpose(1, 0, 2)
        Q0, Q1 = Q_ten[0], Q_ten[1]
        As[k] = Q_ten
        As[k + 1] = np.einsum("ab,sbc->sac", R, As[k + 1])

        # 3. Propagate still-active transfers through Q_ten (left-canonical!), dropping completed ones
        to_del = [p1 for p1 in active if max_end_for_start[p1] <= k]
        for p1 in to_del:
            del active[p1]
        for p1, Ts in active.items():
            new_Ts = []
            for T in Ts:
                # T_new[r_bra, r_ket] = sum_s Q[s]^T @ T @ Q[s]
                T_new = Q0.T @ (T @ Q0) + Q1.T @ (T @ Q1)
                new_Ts.append(T_new)
            active[p1] = new_Ts

        # 4. Open new transfers starting at k (using left-canonical Q_ten, where left env is I_dl!)
        if k in by_start:
            # T[r_bra, r_ket] = sum_{s, s'} Op_{s, s'} Q[s]^T @ Q[s']
            TX = Q0.T @ Q1 + Q1.T @ Q0
            TiY = Q0.T @ Q1 - Q1.T @ Q0
            TZ = Q0.T @ Q0 - Q1.T @ Q1
            active[k] = [TX, TiY, TZ]

    return corrs


def eval_order_metrics(order: list[int], adj_w: list[list[tuple[int, float]]]):
    in_l = [False] * 144
    ec = 0
    wec = 0.0
    ecs = []
    wecs = []
    l_rdeg = [0] * 144
    r_ldeg = [0] * 144
    vl = 0
    vr = 0
    vcs = []
    pos = [0] * 144
    for k, s in enumerate(order):
        pos[s] = k
    for k in range(143):
        u = order[k]
        if r_ldeg[u] > 0:
            vr -= 1
        in_l[u] = True
        rd = 0
        for nb, w in adj_w[u]:
            if in_l[nb]:
                ec -= 1
                wec -= w
                l_rdeg[nb] -= 1
                if l_rdeg[nb] == 0:
                    vl -= 1
            else:
                ec += 1
                wec += w
                rd += 1
                if r_ldeg[nb] == 0:
                    vr += 1
                r_ldeg[nb] += 1
        l_rdeg[u] = rd
        if rd > 0:
            vl += 1
        ecs.append(ec)
        wecs.append(wec)
        vcs.append(min(vr, vl))
    wlogd = 0.0
    for u in range(144):
        for nb, w in adj_w[u]:
            if u < nb:
                wlogd += w * math.log1p(abs(pos[u] - pos[nb]))
    return ecs, wecs, vcs, wlogd


def sa_exp_order(
    init_o: list[int],
    adj_w: list[list[tuple[int, float]]],
    alpha: float = 0.50,
    w_logd: float = 0.0,
    w_vc: float = 0.002,
    steps: int = 80000,
    seed: int = 0,
):
    rng = random.Random(seed)
    # Shift baseline so exp doesn't overflow
    _, wecs0, _, _ = eval_order_metrics(init_o, adj_w)
    w_ref = float(np.percentile(wecs0, 75))

    def obj(o):
        _, wecs, vcs, wlogd = eval_order_metrics(o, adj_w)
        s = 0.0
        for w, v in zip(wecs, vcs):
            s += math.exp(alpha * (w - w_ref))
            if w_vc > 0:
                s += w_vc * (v * v)
        if w_logd > 0:
            s += w_logd * wlogd
        return s

    cur = list(init_o)
    cs = obj(cur)
    best = list(cur)
    bs = cs
    t0, t1 = max(15.0, cs * 0.06), 0.005
    for step in range(steps):
        T = t0 * ((t1 / t0) ** (step / steps))
        r = rng.random()
        cand = list(cur)
        if r < 0.45:
            i = rng.randrange(144)
            j = max(0, min(143, i + rng.randint(-28, 28))) if rng.random() < 0.72 else rng.randrange(144)
            if i == j:
                continue
            s = cand.pop(i)
            cand.insert(j, s)
        elif r < 0.80:
            i = rng.randrange(144)
            j = max(0, min(143, i + rng.randint(-18, 18))) if rng.random() < 0.72 else rng.randrange(144)
            if i == j:
                continue
            cand[i], cand[j] = cand[j], cand[i]
        else:
            i = rng.randrange(142)
            j = min(144, i + rng.randint(2, 18))
            cand[i:j] = reversed(cand[i:j])
        ns = obj(cand)
        d = ns - cs
        if d <= 0 or rng.random() < math.exp(-d / T):
            cur = cand
            cs = ns
            if ns < bs:
                best = list(cand)
                bs = ns
    return best, bs


def print_grid(name: str, order: list[int]):
    pos = {s: k for k, s in enumerate(order)}
    print(f"\n--- 12x12 Grid: {name} ---")
    for x in range(12):
        print(f"x={x:2d}: " + " ".join(f"{pos[x*12+y]:3d}" for y in range(12)))


def bench_d256_s2(bonds, name: str, order: list[int], seed: int = 19):
    t0 = time.time()
    W = build_exact_mpo(bonds, order, gates=[], compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.15, seed=seed)
    for lam, dbs in [(0.4, [64, 128, 128]), (0.15, [128, 256, 256]), (0.04, [256, 256])]:
        Wl = build_h_plus_lambda_s2_mpo(W, lam)
        s = GpuDmrgSolver(Wl, max_D=256, allow_twosite=True, fp64_gram=False)
        for sw, db in enumerate(dbs):
            s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
        s.close()
    s = GpuDmrgSolver(W, max_D=256, allow_twosite=True, fp64_gram=True)
    for sw in range(6):
        s.sweep_2site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, init_envs=False)
    ef, _ = eval_mpo_expectation_f64(As, W)
    maxS = float(np.max(s.bond_entropies))
    s.close()
    bud = check_budget(bonds, order, gates=[], dmax=1024, real=True)
    max_w = max(w.shape[3] for w in W[:-1])
    print(
        f"  [{name:20s}] ch={bud['max_channels']:2d}/96 W={max_w:2d} fl={bud['flop_frac']*100:4.1f}% "
        f"| E256={ef:.6f} maxS={maxS:.3f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return ef, As, maxS


def main():
    bonds = load_bonds()
    deg = [0] * 144
    for i, j in bonds:
        deg[i] += 1
        deg[j] += 1

    print("=== STEP 1: Measuring Exact <X_i X_j + Y_i Y_j + Z_i Z_j> at D=256 ===", flush=True)
    t0 = time.time()
    init_ckpt = Path("scratch/p10d_super_256/mps.npz")
    has_p10d = init_ckpt.exists()
    if has_p10d:
        As0, ord0 = load_mps_from_submission(init_ckpt)
    else:
        print("  scratch/p10d_super_256/mps.npz not found; bootstrapping fresh D=256 state on clean_rib_w2...", flush=True)
        from exp_camps_and_proj import make_ribbon

        ord0 = make_ribbon(2, 0, False)
        _, As0, _ = bench_d256_s2(bonds, "bootstrap_rib_w2", ord0, seed=19)
    corrs = measure_exact_bond_correlations(As0, ord0, bonds)
    e_sum = sum(corrs.values())
    W0 = build_exact_mpo(bonds, ord0, gates=[], compress_tol=1e-12)
    e_mpo, _ = eval_mpo_expectation_f64(As0, W0)
    print(f"  Sum(corrs) = {e_sum:.10f}, exact MPO E = {e_mpo:.10f}, diff = {abs(e_sum - e_mpo):.2e} ({time.time()-t0:.2f}s)", flush=True)
    assert abs(e_sum - e_mpo) < 1e-8, "Bond correlation sum mismatch!"

    # Summarize bond strengths by coordination class
    by_cls: dict[str, list[float]] = {"corner": [], "edge-edge": [], "edge-bulk": [], "bulk": []}
    for (i, j), val in corrs.items():
        if deg[i] <= 3 or deg[j] <= 3:
            by_cls["corner"].append(val)
        elif deg[i] == 4 and deg[j] == 4:
            by_cls["edge-edge"].append(val)
        elif deg[i] == 4 or deg[j] == 4:
            by_cls["edge-bulk"].append(val)
        else:
            by_cls["bulk"].append(val)
    for k, vs in by_cls.items():
        print(f"  {k:10s}: n={len(vs):3d}, mean={np.mean(vs):+.4f}, min={np.min(vs):+.4f}, max={np.max(vs):+.4f}", flush=True)

    # Exact correlation-weighted adjacency (normalized so mean bulk weight ~ 1.0)
    mean_bulk = float(np.mean([abs(v) for v in by_cls["bulk"]]))
    adj_exact: list[list[tuple[int, float]]] = [[] for _ in range(144)]
    for (i, j), val in corrs.items():
        w = max(0.2, abs(val) / mean_bulk)
        adj_exact[i].append((j, w))
        adj_exact[j].append((i, w))

    # Build candidates
    o_fix2 = list(ord0)
    if has_p10d:
        o_fix2[58], o_fix2[59], o_fix2[60] = 143, 130, 142
        o_fix2[76], o_fix2[77], o_fix2[78], o_fix2[79] = 1, 13, 0, 12

    print("\n=== STEP 2: Generating Exponential-Bottleneck SA Candidates (Exact |C_ij| Weights) ===", flush=True)

    # Pure 1-wide diagonal snake (alternating direction per diagonal x-y)
    by_d: dict[int, list[int]] = {}
    for s in range(144):
        x, y = site_coords(s)
        by_d.setdefault(x - y, []).append(s)
    diag_snake = []
    for idx, d in enumerate(sorted(by_d.keys())):
        pts = sorted(by_d[d], key=lambda s: (1 if idx % 2 == 0 else -1) * (site_coords(s)[0] + site_coords(s)[1]))
        diag_snake.extend(pts)

    cands: dict[str, list[int]] = {"fix2_k58_k77": o_fix2}
    configs = [
        ("sa_exact_pure", o_fix2, 0.55, 0.0, 0.002, 70000, 11),
        ("sa_exact_logd_lo", o_fix2, 0.50, 0.06, 0.002, 70000, 22),
        ("sa_exact_logd_hi", o_fix2, 0.45, 0.25, 0.002, 70000, 33),
        ("sa_exact_from_diag", diag_snake, 0.50, 0.06, 0.002, 90000, 44),
    ]
    for name, init_o, alpha, w_logd, w_vc, steps, seed in configs:
        best_o, _ = sa_exp_order(init_o, adj_exact, alpha=alpha, w_logd=w_logd, w_vc=w_vc, steps=steps, seed=seed)
        cands[name] = best_o

    for name, o in [("p10d_baseline", ord0), ("diag_snake", diag_snake)] + list(cands.items()):
        ecs, wecs, vcs, wlogd = eval_order_metrics(o, adj_exact)
        bud = check_budget(bonds, o, gates=[], dmax=1024, real=True)
        print(
            f"  {name:20s}: max_ec={max(ecs):2d} max_wec={max(wecs):5.2f} max_vc={max(vcs):2d} "
            f"sum_ec2={sum(e*e for e in ecs):5d} wlogd={wlogd:6.1f} ch={bud['max_channels']:2d}/96 fl={bud['flop_frac']*100:4.1f}%",
            flush=True,
        )

    print_grid("sa_exact_pure", cands["sa_exact_pure"])
    print_grid("sa_exact_logd_lo", cands["sa_exact_logd_lo"])

    print(f"\n=== STEP 3: Head-to-Head D=256 S^2-Annealed Showdown (vs p10d = {e_mpo:.6f}) ===", flush=True)
    Path("scratch/p12_orders.json").write_text(json.dumps(cands))
    best_e = e_mpo
    best_name = "p10d_baseline"
    best_As = As0
    best_ord = ord0
    for name, o in cands.items():
        ef, As_c, _ = bench_d256_s2(bonds, name, o, seed=19)
        if ef < best_e:
            best_e = ef
            best_name = name
            best_As = As_c
            best_ord = o

    print(f"\n>>> PHASE 12 WINNER: {best_name} | E256 = {best_e:.6f} (delta vs p10d = {best_e - e_mpo:+.6f})", flush=True)
    if best_name != "p10d_baseline":
        save_mps_submission(best_As, best_ord, "scratch/p12_best_256", gates=[], compressed=False)
        print("  Saved scratch/p12_best_256!", flush=True)


if __name__ == "__main__":
    main()
