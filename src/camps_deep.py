"""Deep Adaptive Real CAMPS-DMRG (Qian-Huang-Qin 2024 exact rank-2D selection,
real 2-qubit Clifford group Cl_2(R), up to 16 layers pushing toward maxCh <= 92/96).

Key fixes vs earlier prototype:
  1. Uses exact rank-2D Lanczos Theta_opt (or full SVD spectrum of 2-site DMRG state)
     so we NEVER reject entangling gates due to artificial tr0 == 0!
  2. Minimizes S_vN (and checks Rényi-1/2), prioritizing the highest-entanglement center cuts
     first (sorting by entropy drop weighted by bond entropy S_old!).
  3. Separates SWAP-only moves vs genuine entangling moves (logs exact counts of each!).
  4. Tests scaling the discovered Clifford circuit to D=256 (head-to-head vs bare -295.305!).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from bench_camps import inverse_real_gates
from camps_explore import enumerate_real_cl2_cosets
from dmrg_engine import (
    GpuDmrgSolver,
    canonicalize_right,
    make_120_deg_mps,
)
from exp_phase3b_basins import build_h_plus_lambda_s2_mpo
from lattice import check_budget, load_bonds, make_orderings
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64


def entropy_metrics(evals: np.ndarray, d_cap: int) -> tuple[float, float, float]:
    p = np.sort(np.maximum(evals, 0.0))[::-1]
    tot = float(np.sum(p))
    if tot <= 0.0:
        return 0.0, 0.0, 0.0
    p = p / tot
    p_pos = p[p > 1e-15]
    svn = float(-np.sum(p_pos * np.log(p_pos)))
    s_half = float(2.0 * np.log(np.sum(np.sqrt(p_pos))))
    trunc = float(np.sum(p[d_cap:])) if len(p) > d_cap else 0.0
    return svn, s_half, trunc


def deep_camps_layer_gpu(
    bonds,
    order,
    As: list[np.ndarray],
    W: list[np.ndarray],
    gates: list[tuple[str, tuple[int, ...]]],
    cosets: list[tuple[np.ndarray, list[tuple[str, tuple[int, ...]]]]],
    parity: int,
    d_bond: int,
    d_budget_target: int = 1024,
    max_ch_limit: int = 92,
    allow_swap: bool = True,
    min_ds: float = 0.005,
    max_accept_per_layer: int = 36,
) -> tuple[list[np.ndarray], list[tuple[str, tuple[int, ...]]], dict]:
    """Run one forward 2-site Lanczos scan over bonds k % 2 == parity to collect exact rank-2D
    Theta_opt, evaluate all 18 real Clifford cosets on Theta_opt, greedily accept the top
    entanglement-reducing gates within check.py budget (prioritizing high-S cuts!), and apply them."""
    As[:] = canonicalize_right(As)
    solver = GpuDmrgSolver(W, max_D=d_bond, allow_twosite=True)
    solver._build_right_envs(As)

    # Forward sweep: solve exact rank-2D Theta_opt on bonds k % 2 == parity
    import ctypes

    from dmrg_engine import _ptr_f32

    n = len(As)
    candidates = []  # (priority, ds_vn, ds_half, k, ci, R, path, is_swap, s0)
    theta_cache: dict[int, np.ndarray] = {}

    for k in range(n - 1):
        wL, _, _, wM = W[k].shape
        _, _, _, wR = W[k + 1].shape
        _, dl, dm = As[k].shape
        _, _, dr = As[k + 1].shape

        L_k = solver.envs.get("L", k)
        R_kp2 = solver.envs.get("R", k + 2)
        solver.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(L_k))
        solver.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(R_kp2))
        solver.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(solver.W_L2R[k]), _ptr_f32(solver.W_R2L[k]))
        solver.gpu.lib.dmrg_load_W2(wM, wR, _ptr_f32(solver.W_L2R[k + 1]), _ptr_f32(solver.W_R2L[k + 1]))

        if k % 2 == parity:
            th_mat = solver._matmul(As[k].reshape(2 * dl, dm), As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr))
            Th_f32 = np.ascontiguousarray(th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3), dtype=np.float32)
            e_c, it_c = ctypes.c_double(0.0), ctypes.c_int(0)
            solver.gpu.lib.dmrg_lanczos_2site(
                wL, wM, wR, dl, dr, 12, 1e-5, _ptr_f32(Th_f32), ctypes.byref(e_c), ctypes.byref(it_c)
            )
            Th4 = Th_f32.astype(np.float64).reshape(4, dl * dr)
            Th4 /= max(float(np.linalg.norm(Th4)), 1e-30)

            # Evaluate all real 2-qubit Clifford cosets on EXACT rank-2D Theta_opt!
            svn0, sh0, tr0 = 0.0, 0.0, 0.0
            best_ci = 0
            best_svn = 1e9
            best_sh = 1e9
            best_tr = 1e9
            for ci, (R, path) in enumerate(cosets):
                is_sw = path == [("SWAP", (0, 1))]
                if is_sw and not allow_swap:
                    continue
                Tc = (R @ Th4).reshape(2, 2, dl, dr).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
                G = (Tc @ Tc.T) if dl <= dr else (Tc.T @ Tc)
                ev = np.linalg.eigvalsh(G)
                svn, sh, tr = entropy_metrics(ev, d_bond)
                if ci == 0:
                    svn0, sh0, tr0 = svn, sh, tr
                # Optimize S_vN (or combined S_vN + 0.3 * S_{1/2}) on exact rank-2D state!
                if svn < best_svn:
                    best_svn = svn
                    best_sh = sh
                    best_tr = tr
                    best_ci = ci
            ds_vn = svn0 - best_svn
            ds_half = sh0 - best_sh
            if best_ci != 0 and ds_vn > min_ds:
                R_b, path_b = cosets[best_ci]
                is_sw = path_b == [("SWAP", (0, 1))]
                # Prioritize high-entropy cuts!
                prio = ds_vn * (1.0 + svn0)
                candidates.append((prio, ds_vn, ds_half, k, best_ci, R_b, path_b, is_sw, svn0, tr0, best_tr))
                theta_cache[k] = Th4

        # Advance left environment with current As[k] (unchanged during scan)
        q, r = np.linalg.qr(As[k].reshape(2 * dl, dm), mode="reduced")
        d_new = q.shape[1]
        As[k] = np.ascontiguousarray(q.reshape(2, dl, d_new))
        _, r_old, r_nxt = As[k + 1].shape
        nxt = (r @ As[k + 1].transpose(1, 0, 2).reshape(r_old, 2 * r_nxt)).reshape(d_new, 2, r_nxt).transpose(1, 0, 2)
        nxt /= max(float(np.linalg.norm(nxt)), 1e-30)
        As[k + 1] = np.ascontiguousarray(nxt)

        Q_f32 = np.ascontiguousarray(As[k], dtype=np.float32)
        L_next = np.empty((wM, d_new, d_new), dtype=np.float32)
        solver.gpu.lib.dmrg_update_L(wL, wM, dl, d_new, _ptr_f32(Q_f32), _ptr_f32(L_next))
        if wM > 1:
            L_next[0] = np.eye(d_new, dtype=np.float32)
        solver.envs.put("L", k + 1, L_next, protect_idx=k + 1)
        solver.envs.drop("R", k + 1)

    solver.close()

    # Sort by priority (highest-entropy cuts with largest dS first!)
    candidates.sort(key=lambda x: -x[0])
    accepted: dict[int, tuple[np.ndarray, list, bool, float]] = {}
    cur_gates = list(gates)
    n_swap = 0
    n_ent = 0
    tot_ds = 0.0
    max_ch_cur = check_budget(bonds, order, gates=cur_gates, dmax=d_budget_target, real=True)["max_channels"]

    for prio, ds_vn, ds_half, k, ci, R, path, is_sw, svn0, tr0, tr1 in candidates:
        if len(accepted) >= max_accept_per_layer:
            break
        inv_g = inverse_real_gates(path, order[k], order[k + 1])
        cand_gates = inv_g + cur_gates
        bud = check_budget(bonds, order, gates=cand_gates, dmax=d_budget_target, real=True)
        if bud["fits"] and bud["max_channels"] <= max_ch_limit:
            cur_gates = cand_gates
            accepted[k] = (R, path, is_sw, ds_vn)
            tot_ds += ds_vn
            max_ch_cur = bud["max_channels"]
            if is_sw:
                n_swap += 1
            else:
                n_ent += 1

    if not accepted:
        return canonicalize_right(As), gates, {"n_acc": 0, "n_swap": 0, "n_ent": 0, "tot_ds": 0.0, "max_ch": max_ch_cur}

    # Apply accepted gates EXACTLY to As (in canonical sweep!)
    As = canonicalize_right(As)
    for k in range(n - 1):
        _, dl, dm = As[k].shape
        _, _, dr = As[k + 1].shape
        if k in accepted:
            R, _, _, _ = accepted[k]
            th_mat = As[k].reshape(2 * dl, dm) @ As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr)
            Th4 = th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3).reshape(4, dl * dr)
            Tc = (R @ Th4).reshape(2, 2, dl, dr).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
            u, s, vt = np.linalg.svd(Tc, full_matrices=False)
            keep = min(d_bond, len(s))
            As[k] = np.ascontiguousarray(u[:, :keep].reshape(2, dl, keep))
            B = s[:keep, None] * vt[:keep, :]
            B /= max(float(np.linalg.norm(B)), 1e-30)
            As[k + 1] = np.ascontiguousarray(B.reshape(keep, 2, dr).transpose(1, 0, 2))
        else:
            q, r = np.linalg.qr(As[k].reshape(2 * dl, dm), mode="reduced")
            As[k] = np.ascontiguousarray(q.reshape(2, dl, q.shape[1]))
            As[k + 1] = np.einsum("mr,srk->smk", r, As[k + 1], optimize=True)
            As[k + 1] /= max(float(np.linalg.norm(As[k + 1])), 1e-30)

    return canonicalize_right(As), cur_gates, {
        "n_acc": len(accepted),
        "n_swap": n_swap,
        "n_ent": n_ent,
        "tot_ds": tot_ds,
        "max_ch": max_ch_cur,
    }


def run_deep_camps_experiment(order_name: str, order: list[int], allow_swap: bool, d_search: int = 128, n_layers: int = 12):
    bonds = load_bonds()
    cosets = enumerate_real_cl2_cosets()
    print(f"\n================ DEEP CAMPS: {order_name} (allow_swap={allow_swap}, D={d_search}) ================", flush=True)

    W0 = build_exact_mpo(bonds, order, compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.15, seed=19)
    # S^2-anneal warmup at D=128
    for lam, dbs in [(0.4, [64, 128]), (0.12, [128, 128])]:
        Wl = build_h_plus_lambda_s2_mpo(W0, lam)
        s = GpuDmrgSolver(Wl, max_D=d_search, allow_twosite=True)
        for sw, db in enumerate(dbs):
            s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
        s.close()

    s0 = GpuDmrgSolver(W0, max_D=d_search, allow_twosite=True)
    for sw in range(5):
        s0.sweep_2site(As, d_bond=d_search, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for _ in range(2):
        s0.sweep_1site(As, d_bond=d_search, noise=0.0, max_iter=16, init_envs=False)
    e_base, _ = eval_mpo_expectation_f64(As, W0)
    print(
        f"  [L0 bare] E={e_base:.6f} | maxS={np.max(s0.bond_entropies):.3f} avgS={np.mean(s0.bond_entropies):.3f} | "
        f"maxCh={check_budget(bonds, order, dmax=1024)['max_channels']}/96",
        flush=True,
    )
    s0.close()

    gates: list[tuple[str, tuple[int, ...]]] = []
    W_cur = W0
    best_e = e_base
    best_gates = []
    best_As = [a.copy() for a in As]

    for layer in range(n_layers):
        t0 = time.time()
        As, gates, st_c = deep_camps_layer_gpu(
            bonds, order, As, W_cur, gates, cosets,
            parity=(layer % 2), d_bond=d_search,
            d_budget_target=1024, max_ch_limit=92,
            allow_swap=allow_swap, min_ds=0.005, max_accept_per_layer=36,
        )
        if st_c["n_acc"] == 0:
            print(f"  [L{layer+1:2d}] 0 gates accepted; stopping.", flush=True)
            break
        W_cur = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        max_w = max(w.shape[3] for w in W_cur[:-1])
        s = GpuDmrgSolver(W_cur, max_D=d_search, allow_twosite=True)
        for sw in range(4):
            s.sweep_2site(As, d_bond=d_search, noise=0.0, max_iter=16, init_envs=(sw == 0))
        for _ in range(2):
            s.sweep_1site(As, d_bond=d_search, noise=0.0, max_iter=16, init_envs=False)
        e_post, _ = eval_mpo_expectation_f64(As, W_cur)
        bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
        print(
            f"  [L{layer+1:2d}] acc={st_c['n_acc']:2d} (sw={st_c['n_swap']:2d}, ent={st_c['n_ent']:2d}, tot_g={len(gates):3d}) "
            f"maxCh={bud['max_channels']:2d}/96 maxW={max_w:2d} fl1024={bud['flop_frac']*100:4.1f}% | "
            f"E={e_post:.6f} (dE={e_post-e_base:+.4f}) | maxS={np.max(s.bond_entropies):.3f} avgS={np.mean(s.bond_entropies):.3f} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )
        s.close()
        if e_post < best_e:
            best_e = e_post
            best_gates = list(gates)
            best_As = [a.copy() for a in As]

    # Now test scaling best_gates to D=256 head-to-head against bare -295.305!
    print(f"\n  >>> Scaling best Deep-CAMPS ({len(best_gates)} gates, D128 E={best_e:.6f}) to D=256...", flush=True)
    W_best = build_exact_mpo(bonds, order, gates=best_gates, compress_tol=1e-12)
    As256 = [a.copy() for a in best_As]
    s256 = GpuDmrgSolver(W_best, max_D=256, allow_twosite=True)
    for sw in range(6):
        s256.sweep_2site(As256, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        s256.sweep_1site(As256, d_bond=256, noise=0.0, max_iter=16, init_envs=False)
    e256, _ = eval_mpo_expectation_f64(As256, W_best)
    bud256 = check_budget(bonds, order, gates=best_gates, dmax=1024, real=True)
    print(
        f"  >>> DEEP-CAMPS D=256 RESULT: E_f64={e256:.6f} (vs bare refined D=256 -295.291 / -295.305) | "
        f"maxS={np.max(s256.bond_entropies):.3f} maxCh={bud256['max_channels']}/96 fl1024={bud256['flop_frac']*100:.1f}%",
        flush=True,
    )
    s256.close()

    # Save circuit + order
    Path(f"scratch/deep_camps_{order_name}_sw{int(allow_swap)}.json").write_text(
        json.dumps({"order": order, "gates": [[g, list(qs)] for g, qs in best_gates], "e128": best_e, "e256": e256})
    )
    return e256, best_gates


def main():
    bonds = load_bonds()
    ord_ref = json.loads(Path("scratch/phase3_order_refined.json").read_text())
    diag = make_orderings(bonds)["diag_xm_snake"]

    # 1. Deep CAMPS on refined_order (all 18 real cosets including SWAP + entangling!)
    run_deep_camps_experiment("refined", ord_ref, allow_swap=True, d_search=128, n_layers=12)
    # 2. Deep CAMPS on diag_xm_snake (all 18 real cosets!)
    run_deep_camps_experiment("diag", diag, allow_swap=True, d_search=128, n_layers=12)


if __name__ == "__main__":
    main()
