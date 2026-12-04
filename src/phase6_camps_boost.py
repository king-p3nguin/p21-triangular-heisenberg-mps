"""Phase 6: Exact Truncation-Error-Minimizing Adaptive Real CAMPS-DMRG!

Starting directly from a converged, S^2-annealed MPS (champ_512 or champ_1024, or D=256),
runs adaptive brickwork layers of real 2-qubit Cliffords Cl_2(R) selected directly by
minimizing EXACT DISCARDED WEIGHT trunc(D) = sum_{i >= D} p_i on the full rank-2D
Lanczos ground state Theta_opt!

Key improvement over S_vN selection:
  - Never accepts a gate that thickens the Schmidt tail!
  - Preserves the S^2-annealed global basin (zero handicap!).
  - Prioritizes the highest-truncation bonds (where 95% of the energy error lives!).
"""

from __future__ import annotations

import argparse
import ctypes
import shutil
import time
from pathlib import Path

import numpy as np

from bench_camps import inverse_real_gates
from camps_explore import enumerate_real_cl2_cosets
from dmrg_engine import (
    GpuDmrgSolver,
    _ptr_f32,
    _ptr_f64,
    canonicalize_right,
    load_mps_from_submission,
    save_mps_submission,
)
from lattice import check_budget, load_bonds
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64


def trunc_and_ent(evals: np.ndarray, d_cap: int) -> tuple[float, float, float]:
    """Return (trunc_err_at_d_cap, S_vN, S_{1/2}) from Gram matrix eigenvalues."""
    p = np.sort(np.maximum(evals, 0.0))[::-1]
    tot = float(np.sum(p))
    if tot <= 0.0:
        return 0.0, 0.0, 0.0
    p = p / tot
    trunc = float(np.sum(p[d_cap:])) if len(p) > d_cap else 0.0
    p_pos = p[p > 1e-15]
    svn = float(-np.sum(p_pos * np.log(p_pos)))
    s_half = float(2.0 * np.log(np.sum(np.sqrt(p_pos))))
    return trunc, svn, s_half


def trunc_camps_layer(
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
    min_rel_trunc_drop: float = 0.05,
    min_abs_trunc_drop: float = 3e-6,
    max_accept_per_layer: int = 36,
    env_dir: Path | None = None,
) -> tuple[list[np.ndarray], list[tuple[str, tuple[int, ...]]], dict]:
    """Scan bonds k % 2 == parity with exact 2-site Lanczos (rank-2D Theta_opt),
    pick real 2-qubit Clifford R_c minimizing exact discarded weight trunc(d_bond),
    accept within check.py budget, and apply directly to As."""
    As[:] = canonicalize_right(As)
    solver = GpuDmrgSolver(
        W, max_D=d_bond, scratch_dir=env_dir, max_krylov=14, allow_twosite=True,
        use_tf32=False, max_ram_gb=3.2, fp64_gram=True,
    )
    solver._build_right_envs(As)

    n = len(As)
    candidates = []  # (abs_drop, rel_drop, ds_vn, k, ci, R, path, is_sw, tr0, tr1)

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

        if k % 2 == parity and min(2 * dl, 2 * dr) > d_bond // 2:
            th_mat = solver._matmul(As[k].reshape(2 * dl, dm), As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr))
            Th_f32 = np.ascontiguousarray(th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3), dtype=np.float32)
            e_c, it_c = ctypes.c_double(0.0), ctypes.c_int(0)
            solver.gpu.lib.dmrg_lanczos_2site(
                wL, wM, wR, dl, dr, 12, 1e-5, _ptr_f32(Th_f32), ctypes.byref(e_c), ctypes.byref(it_c)
            )
            Th4 = Th_f32.astype(np.float64).reshape(4, dl * dr)
            Th4 /= max(float(np.linalg.norm(Th4)), 1e-30)

            # Exact FP64 GPU Gram + eigvalsh helper (avoids FP32 squaring noise & 10x faster than 1-thread CPU!)
            side_g = 0 if dl <= dr else 1
            dim_g = 2 * dl if side_g == 0 else 2 * dr
            evals_buf = np.empty(dim_g, dtype=np.float64)

            def _eval_theta_f32(
                th_arr_f32: np.ndarray,
                wL=wL, wM=wM, wR=wR, dl=dl, dr=dr, side_g=side_g, dim_g=dim_g, evals_buf=evals_buf,
            ) -> tuple[float, float, float]:
                if dim_g >= 96:
                    solver.gpu.lib.dmrg_gram_2site_f64(
                        wL, wM, wR, dl, dr, side_g, 0.0, _ptr_f32(th_arr_f32), None
                    )
                    info = solver.gpu.lib.dmrg_eigh_device_Gd(dim_g, 0, _ptr_f64(evals_buf), None)
                    if info != 0:
                        raise RuntimeError(f"cusolverDnDsyevd info={info}")
                    return trunc_and_ent(evals_buf, d_bond)
                G_f64 = np.empty((dim_g, dim_g), dtype=np.float64)
                solver.gpu.lib.dmrg_gram_2site_f64(
                    wL, wM, wR, dl, dr, side_g, 0.0, _ptr_f32(th_arr_f32), _ptr_f64(G_f64)
                )
                return trunc_and_ent(np.linalg.eigvalsh(0.5 * (G_f64 + G_f64.T)), d_bond)

            # Evaluate baseline (ci=0) first; skip tiny-truncation edge bonds quickly!
            tr0, svn0, _ = _eval_theta_f32(np.ascontiguousarray(Th4.reshape(2, 2, dl, dr), dtype=np.float32))

            if tr0 >= min_abs_trunc_drop:
                best_ci = 0
                best_tr = tr0
                best_svn = svn0
                for ci in range(1, len(cosets)):
                    R, _ = cosets[ci]
                    Th_c = np.ascontiguousarray((R @ Th4).reshape(2, 2, dl, dr), dtype=np.float32)
                    trc, svnc, _ = _eval_theta_f32(Th_c)
                    if trc < best_tr:
                        best_tr = trc
                        best_svn = svnc
                        best_ci = ci
                abs_drop = tr0 - best_tr
                rel_drop = abs_drop / max(tr0, 1e-30)
                if best_ci != 0 and abs_drop >= min_abs_trunc_drop and rel_drop >= min_rel_trunc_drop:
                    R_b, path_b = cosets[best_ci]
                    is_sw = path_b == [("SWAP", (0, 1))]
                    candidates.append((abs_drop, rel_drop, svn0 - best_svn, k, best_ci, R_b, path_b, is_sw, tr0, best_tr))

        # Advance left env
        q, r = np.linalg.qr(As[k].reshape(2 * dl, dm), mode="reduced")
        d_new = q.shape[1]
        As[k] = np.ascontiguousarray(q.reshape(2, dl, d_new))
        _, r_old, r_nxt = As[k + 1].shape
        nxt = solver._matmul(r, As[k + 1].transpose(1, 0, 2).reshape(r_old, 2 * r_nxt))
        nxt = nxt.reshape(d_new, 2, r_nxt).transpose(1, 0, 2)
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

    # Sort strictly by largest absolute discarded-weight drop!
    candidates.sort(key=lambda x: -x[0])
    accepted: dict[int, tuple[np.ndarray, list, bool, float]] = {}
    cur_gates = list(gates)
    n_swap = 0
    n_ent = 0
    tot_dtr = 0.0
    max_ch_cur = check_budget(bonds, order, gates=cur_gates, dmax=d_budget_target, real=True)["max_channels"]

    for abs_drop, rel_drop, ds_vn, k, ci, R, path, is_sw, tr0, tr1 in candidates:
        if len(accepted) >= max_accept_per_layer:
            break
        inv_g = inverse_real_gates(path, order[k], order[k + 1])
        cand_gates = inv_g + cur_gates
        bud = check_budget(bonds, order, gates=cand_gates, dmax=d_budget_target, real=True)
        if bud["fits"] and bud["max_channels"] <= max_ch_limit:
            cur_gates = cand_gates
            accepted[k] = (R, path, is_sw, abs_drop)
            tot_dtr += abs_drop
            max_ch_cur = bud["max_channels"]
            if is_sw:
                n_swap += 1
            else:
                n_ent += 1

    if not accepted:
        return canonicalize_right(As), gates, {"n_acc": 0, "n_swap": 0, "n_ent": 0, "tot_dtr": 0.0, "max_ch": max_ch_cur}

    # Apply accepted gates cleanly to As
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
        "tot_dtr": tot_dtr,
        "max_ch": max_ch_cur,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-npz", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="scratch/p6_camps_boost")
    ap.add_argument("--d-bond", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--sweeps-per-layer", type=int, default=3)
    ap.add_argument("--max-ch", type=int, default=92)
    ap.add_argument("--min-rel-drop", type=float, default=0.02)
    ap.add_argument("--min-abs-drop", type=float, default=1e-6)
    args = ap.parse_args()

    bonds = load_bonds()
    cosets = enumerate_real_cl2_cosets()
    As, order = load_mps_from_submission(args.init_npz)
    gates: list[tuple[str, tuple[int, ...]]] = []
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)

    print(f"=== PHASE 6 TRUNC-ERROR CAMPS BOOST (init={args.init_npz}, D={args.d_bond}) ===", flush=True)
    e_base, _ = eval_mpo_expectation_f64(As, W) if args.d_bond <= 512 else (0.0, 0.0)
    print(f"  Initial E_f64 = {e_base:.8f}", flush=True)

    env_dir = Path("scratch/env_p6_camps")
    best_e = e_base if e_base != 0.0 else 1e9
    out_dir = Path(args.out_dir)

    for layer in range(args.layers):
        t0 = time.time()
        shutil.rmtree(env_dir, ignore_errors=True)
        As, gates, st_c = trunc_camps_layer(
            bonds, order, As, W, gates, cosets,
            parity=(layer % 2), d_bond=args.d_bond,
            d_budget_target=1024, max_ch_limit=args.max_ch,
            min_rel_trunc_drop=args.min_rel_drop,
            min_abs_trunc_drop=args.min_abs_drop,
            env_dir=env_dir,
        )
        if st_c["n_acc"] == 0:
            print(f"  [L{layer+1:2d}] 0 gates accepted; stopping.", flush=True)
            break
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        max_w = max(w.shape[3] for w in W[:-1])
        shutil.rmtree(env_dir, ignore_errors=True)
        s = GpuDmrgSolver(W, max_D=args.d_bond, scratch_dir=env_dir, max_krylov=16, allow_twosite=True, max_ram_gb=3.2)
        for sw in range(args.sweeps_per_layer):
            st = s.sweep_2site(As, d_bond=args.d_bond, noise=0.0, max_iter=16, tol=1e-6, init_envs=(sw == 0))
        for _ in range(2):
            st = s.sweep_1site(As, d_bond=args.d_bond, noise=0.0, max_iter=16, tol=1e-6, init_envs=False)
        maxS = float(np.max(s.bond_entropies))
        s.close()
        shutil.rmtree(env_dir, ignore_errors=True)
        e_cur = eval_mpo_expectation_f64(As, W)[0] if args.d_bond <= 512 else st["E_end"]
        bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
        print(
            f"  [L{layer+1:2d}] acc={st_c['n_acc']:2d} (sw={st_c['n_swap']:2d}, ent={st_c['n_ent']:2d}, tot_g={len(gates):3d}) "
            f"maxCh={bud['max_channels']:2d}/96 maxW={max_w:2d} fl1024={bud['flop_frac']*100:4.1f}% | "
            f"E={e_cur:.6f} (dE={e_cur-e_base:+.5f}) maxS={maxS:.3f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
        if e_cur < best_e:
            best_e = e_cur
            save_mps_submission(As, order, out_dir, gates=gates, compressed=False)
            print(f"    >>> New best saved to {out_dir} (E={best_e:.6f})", flush=True)


if __name__ == "__main__":
    main()
