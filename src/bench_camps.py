"""Phase 2 Benchmarks:
1. Site ordering comparison with GPU dense real 120-deg DMRG (D=128)
2. Static 2D Clifford circuits (cross-diagonal dimers, CZ, brickwork) at D=64 & D=128
3. Layer-wise Adaptive Real CAMPS-DMRG (all 18 real 2-qubit Clifford cosets) at D=64 & D=128
"""

from __future__ import annotations

import math
import time

import numpy as np

from camps_explore import bell_singlet_gates, enumerate_real_cl2_cosets
from dmrg_engine import (
    GpuDmrgSolver,
    canonicalize_right,
    make_120_deg_mps,
    make_random_mps,
)
from lattice import (
    NSITE,
    L,
    check_budget,
    coord_site,
    load_bonds,
    make_orderings,
)
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64


def run_dmrg_case(
    bonds,
    order,
    gates,
    d_target: int = 128,
    pin_h: float = 0.2,
    init_mode: str = "120deg",
    label: str = "",
) -> tuple[float, list[np.ndarray], np.ndarray]:
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    max_w = max(w.shape[3] for w in W[:-1])
    if init_mode == "120deg" and not gates:
        As = make_120_deg_mps(order, d_init=16, noise_amp=0.1, seed=7)
    elif init_mode == "zero":
        # |00...0> + tiny noise (exact dimer VBS state in Bell-dimer frame!)
        rng = np.random.default_rng(7)
        dims = [1] + [min(16, 2 ** min(k, NSITE - k)) for k in range(1, NSITE)] + [1]
        As = []
        for k in range(NSITE):
            A = rng.standard_normal((2, dims[k], dims[k + 1])) * 0.05 / math.sqrt(max(dims[k], dims[k + 1]))
            A[0, 0, 0] += 1.0
            As.append(A)
        As = canonicalize_right(As)
    else:
        As = make_random_mps(NSITE, d_init=16, seed=7)

    # Optional 120-deg pinning warm-up (conjugated through gates!)
    if pin_h > 0.0:
        W_pin = build_exact_mpo(bonds, order, gates=gates, pinning_h=pin_h, compress_tol=1e-12)
        sp = GpuDmrgSolver(W_pin, max_D=max(32, min(64, d_target)), allow_twosite=True)
        sp.sweep_2site(As, d_bond=min(32, d_target), noise=1e-5, max_iter=14, init_envs=True)
        sp.sweep_2site(As, d_bond=min(64, d_target), noise=0.0, max_iter=14, init_envs=False)
        sp.close()

    solver = GpuDmrgSolver(W, max_D=d_target, allow_twosite=True)
    sched = [(64, 1e-6), (64, 0.0), (64, 0.0)]
    if d_target >= 128:
        sched += [(128, 1e-6), (128, 0.0), (128, 0.0), (128, 0.0)]
    if d_target >= 256:
        sched += [(256, 0.0), (256, 0.0), (256, 0.0)]

    t0 = time.time()
    for sw, (d_b, n_a) in enumerate(sched):
        solver.sweep_2site(As, d_bond=d_b, noise=n_a, max_iter=16, tol=1e-6, init_envs=(sw == 0))
    # 2 quick 1-site polish sweeps
    for _ in range(2):
        solver.sweep_1site(As, d_bond=d_target, noise=0.0, max_iter=16, tol=1e-6, init_envs=False)
    e_f64, _ = eval_mpo_expectation_f64(As, W)
    ents = solver.bond_entropies.copy()
    solver.close()
    dt = time.time() - t0
    print(
        f"{label:<28} maxW={max_w:2d} D={d_target:3d} | E_f64={e_f64:12.6f} | "
        f"maxS={np.max(ents):.3f} avgS={np.mean(ents):.3f} | t={dt:.1f}s",
        flush=True,
    )
    return e_f64, As, ents


def inverse_real_gates(path: list[tuple[str, tuple[int, ...]]], q0: int, q1: int) -> list[tuple[str, tuple[int, ...]]]:
    """Every gate in {H, X, Z, CX, CZ, SWAP} is self-inverse; map local (0,1)->(q0,q1) and reverse."""
    qmap = {0: q0, 1: q1}
    out = []
    for name, qs in reversed(path):
        assert name in ("H", "X", "Z", "CX", "CNOT", "CZ", "SWAP")
        out.append((name, tuple(qmap[q] for q in qs)))
    return out


def adaptive_camps_layer_search(
    bonds,
    order,
    As: list[np.ndarray],
    gates: list[tuple[str, tuple[int, ...]]],
    cosets: list[tuple[np.ndarray, list[tuple[str, tuple[int, ...]]]]],
    parity: int,
    d_bond: int,
    d_budget_target: int = 512,
    min_ds: float = 0.005,
) -> tuple[list[np.ndarray], list[tuple[str, tuple[int, ...]]], int, float]:
    """Scan all non-overlapping MPS bonds k with k % 2 == parity, find optimal real 2-qubit Clifford
    disentanglers, greedily accept within check.py budget, apply exactly to As, and return updated (As, gates)."""
    # Put As in right-canonical form, then sweep left-to-right computing exact 2-site Theta at each bond!
    As = canonicalize_right(As)
    n = len(As)
    candidates = []  # (ds, k, coset_idx, R_mat, path, S_old, S_new)

    for k in range(n - 1):
        _, dl, dm = As[k].shape
        _, _, dr = As[k + 1].shape
        if k % 2 == parity:
            # Form 2-site normalized Theta[s1, s2, l, r]
            th_mat = As[k].reshape(2 * dl, dm) @ As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr)
            Theta4 = th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3).reshape(4, dl * dr)
            nrm = np.linalg.norm(Theta4)
            if nrm > 0:
                Theta4 = Theta4 / nrm

            # Evaluate entanglement entropy for all 18 real Clifford cosets!
            best_s = 1e9
            best_c = 0
            s0 = 0.0
            for ci, (R, _) in enumerate(cosets):
                Tc = (R @ Theta4).reshape(2, 2, dl, dr).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
                # Compute smaller Gram matrix eigenvalues
                if dl <= dr:
                    G = Tc @ Tc.T
                else:
                    G = Tc.T @ Tc
                evals = np.linalg.eigvalsh(G)
                p = evals[evals > 1e-14]
                p = p / np.sum(p)
                svn = float(-np.sum(p * np.log(p)))
                if ci == 0:
                    s0 = svn
                if svn < best_s:
                    best_s = svn
                    best_c = ci
            ds = s0 - best_s
            if best_c != 0 and ds > min_ds:
                candidates.append((ds, k, best_c, cosets[best_c][0], cosets[best_c][1], s0, best_s))

        # Shift canonical center right: QR As[k]
        mat = As[k].reshape(2 * dl, dm)
        q, r = np.linalg.qr(mat, mode="reduced")
        d_new = q.shape[1]
        As[k] = np.ascontiguousarray(q.reshape(2, dl, d_new))
        As[k + 1] = np.einsum("mr,srk->smk", r, As[k + 1], optimize=True)
        nrm = float(np.linalg.norm(As[k + 1]))
        if nrm > 0:
            As[k + 1] /= nrm

    # Sort candidates by largest entropy reduction ds!
    candidates.sort(key=lambda x: -x[0])
    accepted: dict[int, tuple[np.ndarray, list[tuple[str, tuple[int, ...]]], float]] = {}
    cur_gates = list(gates)
    tot_ds = 0.0
    for ds, k, ci, R, path, s0, s_new in candidates:
        inv_g = inverse_real_gates(path, order[k], order[k + 1])
        cand_gates = inv_g + cur_gates
        bud = check_budget(bonds, order, gates=cand_gates, dmax=d_budget_target, real=True)
        if bud["fits"]:
            cur_gates = cand_gates
            accepted[k] = (R, path, ds)
            tot_ds += ds

    if not accepted:
        return canonicalize_right(As), gates, 0, 0.0

    # Now apply all accepted non-overlapping R gates EXACTLY to As (canonicalizing cleanly!)
    As = canonicalize_right(As)
    for k in range(n - 1):
        _, dl, dm = As[k].shape
        _, _, dr = As[k + 1].shape
        if k in accepted:
            R, _, _ = accepted[k]
            th_mat = As[k].reshape(2 * dl, dm) @ As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr)
            Theta4 = th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3).reshape(4, dl * dr)
            Tc = (R @ Theta4).reshape(2, 2, dl, dr).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
            # SVD split back to d_bond
            u, s, vt = np.linalg.svd(Tc, full_matrices=False)
            keep = min(d_bond, len(s))
            As[k] = np.ascontiguousarray(u[:, :keep].reshape(2, dl, keep))
            B = (s[:keep, None] * vt[:keep, :])
            B /= max(float(np.linalg.norm(B)), 1e-30)
            As[k + 1] = np.ascontiguousarray(B.reshape(keep, 2, dr).transpose(1, 0, 2))
        else:
            mat = As[k].reshape(2 * dl, dm)
            q, r = np.linalg.qr(mat, mode="reduced")
            d_new = q.shape[1]
            As[k] = np.ascontiguousarray(q.reshape(2, dl, d_new))
            As[k + 1] = np.einsum("mr,srk->smk", r, As[k + 1], optimize=True)
            nrm = float(np.linalg.norm(As[k + 1]))
            if nrm > 0:
                As[k + 1] /= nrm

    return canonicalize_right(As), cur_gates, len(accepted), tot_ds


def main():
    bonds = load_bonds()
    orders = make_orderings(bonds)
    diag = orders["diag_xm_snake"]

    print("=== PART 1: ORDERING SHOWDOWN (GPU Dense Real 120-deg, D=128) ===", flush=True)
    for name in ["row_snake", "diag_xm_snake", "diag_xm_comb", "diag_xm_snake_odd", "diag_xm_pair_snake", "fiedler", "rcm", "greedy_mincut"]:
        run_dmrg_case(bonds, orders[name], [], d_target=128, pin_h=0.2, init_mode="120deg", label=f"ord:{name}")

    print("\n=== PART 2: STATIC 2D CLIFFORD CIRCUITS ON diag_xm_snake (D=128) ===", flush=True)
    g_h = [g for x in range(0, L, 2) for y in range(L) for g in bell_singlet_gates(coord_site(x, y), coord_site(x + 1, y))]
    g_v = [g for x in range(L) for y in range(0, L, 2) for g in bell_singlet_gates(coord_site(x, y), coord_site(x, y + 1))]
    g_cen = [g for x in range(0, L, 2) for y in range(L) if abs(x - y) <= 3 for g in bell_singlet_gates(coord_site(x, y), coord_site(x + 1, y))]
    g_cz = [("CZ", (coord_site(x, y), coord_site(x + 1, y))) for x in range(0, L, 2) for y in range(L)]
    g_b1 = [g for k in range(0, NSITE - 1, 2) for g in bell_singlet_gates(diag[k], diag[k + 1])]

    for name, gs, imode, ph in [
        ("dimer_horiz_72 (zero)", g_h, "zero", 0.0),
        ("dimer_horiz_72 (pin120)", g_h, "zero", 0.2),
        ("dimer_vert_72 (pin120)", g_v, "zero", 0.2),
        ("dimer_center_36 (pin120)", g_cen, "zero", 0.2),
        ("cz_horiz_72 (pin120)", g_cz, "rand", 0.2),
        ("brick1L_bell (pin120)", g_b1, "zero", 0.2),
    ]:
        run_dmrg_case(bonds, diag, gs, d_target=128, pin_h=ph, init_mode=imode, label=name)

    print("\n=== PART 3: ADAPTIVE LAYER-WISE REAL CAMPS-DMRG (D=128) ===", flush=True)
    cosets = enumerate_real_cl2_cosets()
    e_base, As, _ents = run_dmrg_case(bonds, diag, [], d_target=128, pin_h=0.2, init_mode="120deg", label="camps_L0_bare")
    gates: list[tuple[str, tuple[int, ...]]] = []
    for layer in range(6):
        parity = layer % 2
        As, gates, n_acc, tot_ds = adaptive_camps_layer_search(
            bonds, diag, As, gates, cosets, parity=parity, d_bond=128, d_budget_target=1024, min_ds=0.002
        )
        bud = check_budget(bonds, diag, gates=gates, dmax=1024, real=True)
        print(
            f"  Layer {layer+1} (parity={parity}): accepted {n_acc} gates, tot_dS={tot_ds:.3f}, "
            f"total_gates={len(gates)}, maxCh={bud['max_channels']}/96, flops1024={bud['flop_frac']*100:.1f}%",
            flush=True,
        )
        if n_acc == 0:
            break
        W_cur = build_exact_mpo(bonds, diag, gates=gates, compress_tol=1e-12)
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
            f"  ==> After Layer {layer+1}: E_pre={e_pre:.6f} -> E_post={e_post:.6f} "
            f"(dE vs bare = {e_post - e_base:+.6f}) | maxS={maxS:.3f} avgS={avgS:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
