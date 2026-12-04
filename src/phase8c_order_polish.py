"""Phase 8C: Online Exact Truncation-Error-Minimizing SWAP + Corner-Clifford Polish (~4 min on GPU).

Starting from `p6_ord_clean` (E256=-295.374, already beating bare_neword=-295.347 by -0.027):
  Pass 1: 8 online trunc(256)-minimizing SWAP-only sweeps (exact FP64 Gram + Dsyevd NOVECTOR)
          to find the true global-minimum 12x12 ordering without thickening Schmidt tails!
  Pass 2: 3 online trunc(256)-minimizing full Cl_2(R) sweeps (keeping maxCh <= 60, maxW <= 44)
          to harvest all beneficial boundary/corner/bulk Clifford disentanglers at zero D=1024 overhead!
"""

from __future__ import annotations

import ctypes
import json
import time
from pathlib import Path

import numpy as np

from bench_camps import inverse_real_gates
from dmrg_engine import (
    GpuDmrgSolver,
    _ptr_f32,
    _ptr_f64,
    canonicalize_right,
    make_120_deg_mps,
    save_mps_submission,
)
from exp_phase3b_basins import build_h_plus_lambda_s2_mpo
from lattice import check_budget, load_bonds
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64
from phase7_online_camps import (
    IncrementalBudgetTracker,
    _update_solver_W_site,
    commute_swaps_into_order,
    get_exact_real_cl2_cosets,
    local_update_mpo_2site,
)


def _eval_trunc_gpu(
    solver: GpuDmrgSolver,
    wL: int, wM: int, wR: int, dl: int, dr: int,
    Th_f32: np.ndarray, d_bond: int,
) -> float:
    side_g = 0 if dl <= dr else 1
    dim_g = 2 * dl if side_g == 0 else 2 * dr
    if dim_g <= d_bond:
        return 0.0
    if dim_g >= 96:
        evals = np.empty(dim_g, dtype=np.float64)
        solver.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, side_g, 0.0, _ptr_f32(Th_f32), None)
        info = solver.gpu.lib.dmrg_eigh_device_Gd(dim_g, 0, _ptr_f64(evals), None)
        if info != 0:
            raise RuntimeError(f"Dsyevd info={info}")
    else:
        G = np.empty((dim_g, dim_g), dtype=np.float64)
        solver.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, side_g, 0.0, _ptr_f32(Th_f32), _ptr_f64(G))
        evals = np.linalg.eigvalsh(0.5 * (G + G.T))
    p = np.maximum(evals[::-1], 0.0)
    tot = float(np.sum(p))
    if tot <= 0.0:
        return 0.0
    return float(np.sum(p[d_bond:])) / tot


def online_trunc_sweep(
    solver: GpuDmrgSolver,
    tracker: IncrementalBudgetTracker,
    As: list[np.ndarray],
    cosets: list[tuple[np.ndarray, list[tuple[str, tuple[int, ...]]]]],
    d_bond: int,
    max_ch_limit: int,
    max_w_limit: int,
    min_rel_drop: float = 0.02,
    min_abs_drop: float = 1e-6,
    init_envs: bool = True,
) -> dict:
    t0 = time.time()
    if init_envs:
        As[:] = canonicalize_right(As)
        solver._build_right_envs(As)

    n = solver.n
    order = tracker.order
    n_sw = 0
    n_ent = 0
    max_trunc = 0.0
    e_last = 0.0

    def maybe_apply_gate(k, wL, wM, wR, dl, dr, Theta_f32):
        nonlocal n_sw, n_ent
        if min(2 * dl, 2 * dr) <= d_bond:
            return wM, Theta_f32
        tr0 = _eval_trunc_gpu(solver, wL, wM, wR, dl, dr, Theta_f32, d_bond)
        if tr0 < min_abs_drop:
            return wM, Theta_f32
        Th4 = Theta_f32.astype(np.float64).reshape(4, dl * dr)
        best_ci = 0
        best_tr = tr0
        for ci in range(1, len(cosets)):
            Rm, _ = cosets[ci]
            Th_c = np.ascontiguousarray((Rm @ Th4).reshape(2, 2, dl, dr), dtype=np.float32)
            trc = _eval_trunc_gpu(solver, wL, wM, wR, dl, dr, Th_c, d_bond)
            if trc < best_tr:
                best_tr = trc
                best_ci = ci
        if best_ci != 0 and (tr0 - best_tr) >= min_abs_drop and (tr0 - best_tr) >= min_rel_drop * tr0:
            Rm, path = cosets[best_ci]
            inv_g = inverse_real_gates(path, order[k], order[k + 1])
            ok, mc, fl, nt = tracker.try_prepend(inv_g, max_ch_limit=max_ch_limit)
            if ok:
                W1_n, W2_n = local_update_mpo_2site(solver.W[k], solver.W[k + 1], Rm)
                if W1_n.shape[3] <= max_w_limit and W1_n.shape[3] <= solver.max_W:
                    tracker.commit(inv_g, nt, mc, fl)
                    _update_solver_W_site(solver, k, W1_n)
                    _update_solver_W_site(solver, k + 1, W2_n)
                    wM = W1_n.shape[3]
                    solver.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(solver.W_L2R[k]), _ptr_f32(solver.W_R2L[k]))
                    solver.gpu.lib.dmrg_load_W2(wM, wR, _ptr_f32(solver.W_L2R[k + 1]), _ptr_f32(solver.W_R2L[k + 1]))
                    Theta_f32 = np.ascontiguousarray((Rm @ Th4).reshape(2, 2, dl, dr), dtype=np.float32)
                    if path == [("SWAP", (0, 1))]:
                        n_sw += 1
                    else:
                        n_ent += 1
        return wM, Theta_f32

    # Forward
    for k in range(n - 1):
        wL, _, _, wM = solver.W[k].shape
        _, _, _, wR = solver.W[k + 1].shape
        _, dl, dm = As[k].shape
        _, _, dr = As[k + 1].shape
        solver.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(solver.envs.get("L", k)))
        solver.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(solver.envs.get("R", k + 2)))
        solver.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(solver.W_L2R[k]), _ptr_f32(solver.W_R2L[k]))
        solver.gpu.lib.dmrg_load_W2(wM, wR, _ptr_f32(solver.W_L2R[k + 1]), _ptr_f32(solver.W_R2L[k + 1]))
        th_mat = solver._matmul(As[k].reshape(2 * dl, dm), As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr))
        Theta_f32 = np.ascontiguousarray(th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3), dtype=np.float32)
        e_c, it_c = ctypes.c_double(0.0), ctypes.c_int(0)
        solver.gpu.lib.dmrg_lanczos_2site(wL, wM, wR, dl, dr, 16, 1e-6, _ptr_f32(Theta_f32), ctypes.byref(e_c), ctypes.byref(it_c))
        e_last = e_c.value

        wM, Theta_f32 = maybe_apply_gate(k, wL, wM, wR, dl, dr, Theta_f32)

        dim_g = 2 * dl
        d_cap = min(d_bond, 2 * dl, 2 * dr)
        if dim_g >= 96:
            solver.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, 0, 0.0, _ptr_f32(Theta_f32), None)
            U, trunc, svn = solver._split_device_G(dim_g, d_cap=d_cap, cutoff=1e-12)
        else:
            G_f64 = np.empty((dim_g, dim_g), dtype=np.float64)
            solver.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, 0, 0.0, _ptr_f32(Theta_f32), _ptr_f64(G_f64))
            U, trunc, svn = solver._split_eigh(G_f64, d_cap=d_cap, cutoff=1e-12)
        max_trunc = max(max_trunc, trunc)
        solver.bond_entropies[k] = svn
        d_new = U.shape[1]
        As[k] = np.ascontiguousarray(U.reshape(2, dl, d_new), dtype=np.float64)
        Theta_mat = Theta_f32.astype(np.float64).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
        B_mat = solver._matmul(U, Theta_mat, transA=True)
        B_mat /= max(float(np.linalg.norm(B_mat)), 1e-30)
        As[k + 1] = np.ascontiguousarray(B_mat.reshape(d_new, 2, dr).transpose(1, 0, 2), dtype=np.float64)
        L_next = np.empty((wM, d_new, d_new), dtype=np.float32)
        solver.gpu.lib.dmrg_update_L(wL, wM, dl, d_new, _ptr_f32(np.ascontiguousarray(As[k], dtype=np.float32)), _ptr_f32(L_next))
        if wM > 1:
            L_next[0] = np.eye(d_new, dtype=np.float32)
        solver.envs.put("L", k + 1, L_next, protect_idx=k + 1)
        solver.envs.drop("R", k + 1)

    # Backward
    for k in range(n - 2, -1, -1):
        wL, _, _, wM = solver.W[k].shape
        _, _, _, wR = solver.W[k + 1].shape
        _, dl, dm = As[k].shape
        _, _, dr = As[k + 1].shape
        solver.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(solver.envs.get("L", k)))
        solver.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(solver.envs.get("R", k + 2)))
        solver.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(solver.W_L2R[k]), _ptr_f32(solver.W_R2L[k]))
        solver.gpu.lib.dmrg_load_W2(wM, wR, _ptr_f32(solver.W_L2R[k + 1]), _ptr_f32(solver.W_R2L[k + 1]))
        th_mat = solver._matmul(As[k].reshape(2 * dl, dm), As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr))
        Theta_f32 = np.ascontiguousarray(th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3), dtype=np.float32)
        e_c, it_c = ctypes.c_double(0.0), ctypes.c_int(0)
        solver.gpu.lib.dmrg_lanczos_2site(wL, wM, wR, dl, dr, 16, 1e-6, _ptr_f32(Theta_f32), ctypes.byref(e_c), ctypes.byref(it_c))
        e_last = e_c.value

        wM, Theta_f32 = maybe_apply_gate(k, wL, wM, wR, dl, dr, Theta_f32)

        dim_g = 2 * dr
        d_cap = min(d_bond, 2 * dl, 2 * dr)
        if dim_g >= 96:
            solver.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, 1, 0.0, _ptr_f32(Theta_f32), None)
            V, trunc, svn = solver._split_device_G(dim_g, d_cap=d_cap, cutoff=1e-12)
        else:
            G_f64 = np.empty((dim_g, dim_g), dtype=np.float64)
            solver.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, 1, 0.0, _ptr_f32(Theta_f32), _ptr_f64(G_f64))
            V, trunc, svn = solver._split_eigh(G_f64, d_cap=d_cap, cutoff=1e-12)
        max_trunc = max(max_trunc, trunc)
        solver.bond_entropies[k] = svn
        d_new = V.shape[1]
        As[k + 1] = np.ascontiguousarray(V.T.reshape(d_new, 2, dr).transpose(1, 0, 2), dtype=np.float64)
        Theta_mat = Theta_f32.astype(np.float64).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
        A_mat = solver._matmul(Theta_mat, V)
        A_mat /= max(float(np.linalg.norm(A_mat)), 1e-30)
        As[k] = np.ascontiguousarray(A_mat.reshape(2, dl, d_new), dtype=np.float64)
        solver.gpu.lib.dmrg_load_W1(wM, wR, _ptr_f32(solver.W_L2R[k + 1]), _ptr_f32(solver.W_R2L[k + 1]))
        R_next = np.empty((wM, d_new, d_new), dtype=np.float32)
        solver.gpu.lib.dmrg_update_R(wM, wR, d_new, dr, _ptr_f32(np.ascontiguousarray(As[k + 1], dtype=np.float32)), _ptr_f32(R_next))
        if wM > 1:
            R_next[1] = np.eye(d_new, dtype=np.float32)
        solver.envs.put("R", k + 1, R_next, protect_idx=k + 1)
        solver.envs.drop("L", k + 1)

    return {
        "E_end": e_last, "max_trunc": max_trunc, "max_S": float(np.max(solver.bond_entropies)),
        "n_sw": n_sw, "n_ent": n_ent, "time_s": time.time() - t0,
    }


def main():
    bonds = load_bonds()
    all_cosets = get_exact_real_cl2_cosets()
    swap_cosets = [c for c in all_cosets if c[1] in ([], [("SWAP", (0, 1))])]

    order = json.loads(Path("scratch/phase8b_orders.json").read_text())["p6_ord_clean"]
    W = build_exact_mpo(bonds, order, gates=[], compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.15, seed=19)
    for lam, dbs in [(0.4, [64, 128, 128]), (0.15, [128, 256, 256]), (0.04, [256, 256])]:
        Wl = build_h_plus_lambda_s2_mpo(W, lam)
        s = GpuDmrgSolver(Wl, max_D=256, allow_twosite=True, fp64_gram=False)
        for sw, db in enumerate(dbs):
            s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
        s.close()
    s = GpuDmrgSolver(W, max_D=256, allow_twosite=True, fp64_gram=True)
    for sw in range(4):
        st = s.sweep_2site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    s.close()
    e0, _ = eval_mpo_expectation_f64(As, W)
    print(f"=== PHASE 8C: TRUNC(256) ONLINE SWAP + CORNER-CLIFFORD POLISH (init E256={e0:.6f}) ===", flush=True)

    # Pass 1: 8 SWAP-only trunc(256) sweeps (keep maxCh <= 50, maxW <= 44)
    gates = []
    best_e = e0
    list(order)
    for sw in range(8):
        tracker = IncrementalBudgetTracker(bonds, order, gates, dmax_target=1024)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        s = GpuDmrgSolver(W, max_D=256, max_krylov=16, allow_twosite=True, fp64_gram=True)
        if s.max_W < 64:
            s.gpu.lib.dmrg_init(256, 64, 16, 1, 0); s.max_W = 64
        st = online_trunc_sweep(s, tracker, As, swap_cosets, 256, max_ch_limit=52, max_w_limit=44, min_rel_drop=0.015)
        s.close()
        order, gates = commute_swaps_into_order(order, tracker.gates)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        ef, _ = eval_mpo_expectation_f64(As, W)
        bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
        print(
            f"  [SWAP sw={sw}] sw={st['n_sw']:2d} ch={bud['max_channels']:2d}/96 W={max(w.shape[3] for w in W[:-1]):2d} "
            f"fl1024={bud['flop_frac']*100:4.1f}% | E256={ef:.6f} (dE={ef-e0:+.5f}) trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} ({st['time_s']:.1f}s)",
            flush=True,
        )
        best_e = min(best_e, ef)
        if st["n_sw"] == 0:
            break

    # Pass 2: 4 full Cl_2(R) trunc(256) sweeps (keep maxCh <= 64, maxW <= 44 for fast D=1024!)
    for sw in range(4):
        tracker = IncrementalBudgetTracker(bonds, order, gates, dmax_target=1024)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        s = GpuDmrgSolver(W, max_D=256, max_krylov=16, allow_twosite=True, fp64_gram=True)
        if s.max_W < 64:
            s.gpu.lib.dmrg_init(256, 64, 16, 1, 0); s.max_W = 64
        st = online_trunc_sweep(s, tracker, As, all_cosets, 256, max_ch_limit=64, max_w_limit=44, min_rel_drop=0.02)
        s.close()
        order, gates = commute_swaps_into_order(order, tracker.gates)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        ef, _ = eval_mpo_expectation_f64(As, W)
        bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
        print(
            f"  [CL2  sw={sw}] sw={st['n_sw']:2d} ent={st['n_ent']:2d} g={len(gates):3d} ch={bud['max_channels']:2d}/96 W={max(w.shape[3] for w in W[:-1]):2d} "
            f"fl1024={bud['flop_frac']*100:4.1f}% | E256={ef:.6f} (dE={ef-e0:+.5f}) trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} ({st['time_s']:.1f}s)",
            flush=True,
        )
        best_e = min(best_e, ef)
        if st["n_sw"] + st["n_ent"] == 0:
            break

    # Final 3 polish sweeps at D=256
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    s = GpuDmrgSolver(W, max_D=256, max_krylov=18, allow_twosite=True, fp64_gram=True)
    for sw in range(2):
        s.sweep_2site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for sw in range(3):
        s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, init_envs=False)
    s.close()
    ef, _ = eval_mpo_expectation_f64(As, W)
    bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
    save_mps_submission(As, order, "scratch/p8c_polished_256", gates=gates, compressed=False)
    Path("scratch/p8c_best.json").write_text(json.dumps({"order": order, "gates": gates, "E256": ef}))
    print(f"\n>>> PHASE 8C FINAL D=256: E_f64={ef:.8f} (vs bare_neword -295.3472 -> dE={ef - (-295.3472):+.5f}) | gates={len(gates)} ch={bud['max_channels']}/96 W={max(w.shape[3] for w in W[:-1])} fl1024={bud['flop_frac']*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
