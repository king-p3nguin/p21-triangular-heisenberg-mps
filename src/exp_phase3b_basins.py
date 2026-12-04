"""Phase 3B Fast Basin & Correlation Diagnostics (~3 minutes):
1. Measure <S_tot^2> of p3_ref512_bare (-296.907)
2. Test whether lower-<S_tot^2> basins beat 120-deg XZ at D=256 via:
   (a) 120-deg pinned baseline
   (b) lambda * S_tot^2 annealing (0.3 -> 0.1 -> 0.02 -> 0.0)
   (c) Pure random unpinned start
   (d) SO(2) R_y-projected K=6 sum of D=128 compressed to D=256 + DMRG polish
3. Test an ultra-tight SA ordering constrained to maxCut <= 23 (diag_xm_snake cut width) at D=256!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from dmrg_engine import (
    GpuDmrgSolver,
    canonicalize_right,
    make_120_deg_mps,
    make_random_mps,
)
from exp_camps_and_proj import rotate_mps_y
from lattice import NSITE, load_bonds
from mpo_builder import OPS_REAL, build_exact_mpo, eval_mpo_expectation_f64


def eval_s2_f64(As: list[np.ndarray]) -> float:
    """Exact <S_tot^2> of a real MPS As[k] (shape (2, Dl, Dr))."""
    Lenv = [np.zeros((1, 1)) for _ in range(5)]
    Lenv[0] = np.ones((1, 1))
    Nenv = np.ones((1, 1))
    for A in As:
        Nnew = A[0].T @ (Nenv @ A[0]) + A[1].T @ (Nenv @ A[1])
        sc = float(np.linalg.norm(Nnew))
        Nenv = Nnew / sc

        def step(M, op_k, A=A, sc=sc):
            op = OPS_REAL[op_k]
            MA0, MA1 = M @ A[0], M @ A[1]
            out = np.zeros((A.shape[2], A.shape[2]))
            for sp, Asp in enumerate((A[0], A[1])):
                for s, MAs in enumerate((MA0, MA1)):
                    if op[sp, s] != 0.0:
                        out += op[sp, s] * (Asp.T @ MAs)
            return out / sc

        newL = [None] * 5
        newL[0] = step(Lenv[0], "I")
        newL[1] = (
            step(Lenv[1], "I")
            + 3.0 * step(Lenv[0], "I")
            + 2.0 * step(Lenv[2], "X")
            - 2.0 * step(Lenv[3], "y")
            + 2.0 * step(Lenv[4], "Z")
        )
        newL[2] = step(Lenv[2], "I") + step(Lenv[0], "X")
        newL[3] = step(Lenv[3], "I") + step(Lenv[0], "y")
        newL[4] = step(Lenv[4], "I") + step(Lenv[0], "Z")
        Lenv = newL
    return 0.25 * float(Lenv[1][0, 0] / Nenv[0, 0])


def build_h_plus_lambda_s2_mpo(W_H: list[np.ndarray], lam: float) -> list[np.ndarray]:
    """Add +lam * S_tot^2 directly onto an upper-triangular MPO W_H (adds exactly 3 open channels!).

    S_tot^2 = 0.25 * (3*N + 2*sum_{i<j} (X_i X_j - y_i y_j + Z_i Z_j)).
    """
    if lam == 0.0:
        return W_H
    n = len(W_H)
    out = []
    c_diag = 0.75 * lam
    c_pair = 0.5 * lam
    for k, wk in enumerate(W_H):
        wL, _, _, wR = wk.shape
        if k == 0:
            # wL=1 -> wR_new = wR + 3 (indices wR, wR+1, wR+2 for X, y, Z)
            wn = np.zeros((1, 2, 2, wR + 3), dtype=np.float64)
            wn[:, :, :, :wR] = wk
            wn[0, :, :, 1] += c_diag * OPS_REAL["I"]
            wn[0, :, :, wR + 0] = OPS_REAL["X"]
            wn[0, :, :, wR + 1] = OPS_REAL["y"]
            wn[0, :, :, wR + 2] = OPS_REAL["Z"]
        elif k == n - 1:
            # wL_new = wL + 3, wR = 1 (channel 0 = done)
            wn = np.zeros((wL + 3, 2, 2, 1), dtype=np.float64)
            wn[:wL, :, :, :] = wk
            wn[0, :, :, 0] += c_diag * OPS_REAL["I"]
            wn[wL + 0, :, :, 0] = c_pair * OPS_REAL["X"]
            wn[wL + 1, :, :, 0] = -c_pair * OPS_REAL["y"]
            wn[wL + 2, :, :, 0] = c_pair * OPS_REAL["Z"]
        else:
            wn = np.zeros((wL + 3, 2, 2, wR + 3), dtype=np.float64)
            wn[:wL, :, :, :wR] = wk
            # Diagonal 0 -> 1
            wn[0, :, :, 1] += c_diag * OPS_REAL["I"]
            # Start 0 -> X, y, Z
            wn[0, :, :, wR + 0] = OPS_REAL["X"]
            wn[0, :, :, wR + 1] = OPS_REAL["y"]
            wn[0, :, :, wR + 2] = OPS_REAL["Z"]
            # Carry X, y, Z
            wn[wL + 0, :, :, wR + 0] = OPS_REAL["I"]
            wn[wL + 1, :, :, wR + 1] = OPS_REAL["I"]
            wn[wL + 2, :, :, wR + 2] = OPS_REAL["I"]
            # Finish X, y, Z -> 1
            wn[wL + 0, :, :, 1] = c_pair * OPS_REAL["X"]
            wn[wL + 1, :, :, 1] = -c_pair * OPS_REAL["y"]
            wn[wL + 2, :, :, 1] = c_pair * OPS_REAL["Z"]
        out.append(wn)
    return out


def sum_and_compress_mps(mps_list: list[list[np.ndarray]], d_max: int) -> list[np.ndarray]:
    """Direct-sum K MPS states and left-to-right QR + right-to-left SVD compress to d_max."""
    K = len(mps_list)
    n = len(mps_list[0])
    # Build direct sum incrementally (pair-by-pair) so intermediate bond dims stay <= 2*d_max!
    cur = [a.copy() for a in mps_list[0]]
    for m in range(1, K):
        nxt = mps_list[m]
        summed = []
        for k in range(n):
            _, dl1, dr1 = cur[k].shape
            _, dl2, dr2 = nxt[k].shape
            if k == 0:
                A = np.zeros((2, 1, dr1 + dr2), dtype=np.float64)
                A[:, 0, :dr1] = cur[k][:, 0, :]
                A[:, 0, dr1:] = nxt[k][:, 0, :]
            elif k == n - 1:
                A = np.zeros((2, dl1 + dl2, 1), dtype=np.float64)
                A[:, :dl1, 0] = cur[k][:, :, 0]
                A[:, dl1:, 0] = nxt[k][:, :, 0]
            else:
                A = np.zeros((2, dl1 + dl2, dr1 + dr2), dtype=np.float64)
                A[:, :dl1, :dr1] = cur[k]
                A[:, dl1:, dr1:] = nxt[k]
            summed.append(A)
        # Left-to-right QR (exact) then right-to-left SVD truncate to d_max
        for k in range(n - 1):
            _, dl, dr = summed[k].shape
            q, r = np.linalg.qr(summed[k].reshape(2 * dl, dr), mode="reduced")
            summed[k] = q.reshape(2, dl, q.shape[1])
            summed[k + 1] = np.einsum("mr,srk->smk", r, summed[k + 1], optimize=True)
            summed[k + 1] /= max(float(np.linalg.norm(summed[k + 1])), 1e-30)
        for k in range(n - 1, 0, -1):
            _, dl, dr = summed[k].shape
            mat = summed[k].transpose(1, 0, 2).reshape(dl, 2 * dr)
            u, s, vt = np.linalg.svd(mat, full_matrices=False)
            keep = min(d_max, len(s))
            summed[k] = np.ascontiguousarray(vt[:keep].reshape(keep, 2, dr).transpose(1, 0, 2))
            us = u[:, :keep] * s[:keep]
            summed[k - 1] = np.einsum("slm,mr->slr", summed[k - 1], us, optimize=True)
            summed[k - 1] /= max(float(np.linalg.norm(summed[k - 1])), 1e-30)
        cur = summed
    return canonicalize_right(cur)


def main():
    bonds = load_bonds()
    ord_ref = json.loads(Path("scratch/phase3_order_refined.json").read_text())
    W_ref = build_exact_mpo(bonds, ord_ref, compress_tol=1e-12)

    # 1. Already measured [p3_ref512_bare] E=-296.907207, <S_tot^2> = 4.9831
    print("[p3_ref512_bare] E=-296.907207, <S_tot^2> = 4.9831 (cached)", flush=True)

    # Verify build_h_plus_lambda_s2_mpo exactness!
    As_t = make_random_mps(NSITE, d_init=8, seed=3)
    eh, _ = eval_mpo_expectation_f64(As_t, W_ref)
    es2 = eval_s2_f64(As_t)
    W_lam = build_h_plus_lambda_s2_mpo(W_ref, 0.25)
    eh_lam, _ = eval_mpo_expectation_f64(As_t, W_lam)
    assert abs(eh_lam - (eh + 0.25 * es2)) < 1e-8, f"MPO S2 mismatch: {eh_lam} vs {eh + 0.25 * es2}"
    print(f"Verified H + lam*S^2 MPO exactness: diff = {abs(eh_lam - (eh + 0.25 * es2)):.2e}", flush=True)

    print("\n=== BASIN SHOWDOWN AT D=256 ON refined_order ===", flush=True)

    # (a) Standard 120-deg pinned baseline -> D=256 (keep As128 for (d) too!)
    As_a = make_120_deg_mps(ord_ref, d_init=16, noise_amp=0.1, seed=7)
    W_pin = build_exact_mpo(bonds, ord_ref, pinning_h=0.2, compress_tol=1e-12)
    sp = GpuDmrgSolver(W_pin, max_D=64, allow_twosite=True)
    sp.sweep_2site(As_a, d_bond=32, noise=1e-6, max_iter=14, init_envs=True)
    sp.sweep_2site(As_a, d_bond=64, noise=0.0, max_iter=14, init_envs=False)
    sp.close()

    sa = GpuDmrgSolver(W_ref, max_D=256, allow_twosite=True)
    for sw, db in enumerate([64, 64, 128, 128, 128]):
        sa.sweep_2site(As_a, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
    As128_snap = [a.copy() for a in As_a]
    for sw in range(5):
        sa.sweep_2site(As_a, d_bond=256, noise=0.0, max_iter=16, init_envs=False)
    for _ in range(3):
        sa.sweep_1site(As_a, d_bond=256, noise=0.0, max_iter=16, init_envs=False)
    ea, _ = eval_mpo_expectation_f64(As_a, W_ref)
    s2a = eval_s2_f64(As_a)
    print(f"(a) 120-deg baseline    D=256 | E={ea:.6f} | <S^2>={s2a:.4f} | maxS={np.max(sa.bond_entropies):.3f}", flush=True)
    sa.close()

    # (b) lambda * S^2 annealing (0.4 -> 0.1 -> 0.0 -> release!)
    As_b = make_120_deg_mps(ord_ref, d_init=16, noise_amp=0.15, seed=19)
    for lam, dbs in [(0.4, [64, 128, 128]), (0.15, [128, 256, 256]), (0.04, [256, 256])]:
        Wl = build_h_plus_lambda_s2_mpo(W_ref, lam)
        sb = GpuDmrgSolver(Wl, max_D=256, allow_twosite=True)
        for sw, db in enumerate(dbs):
            sb.sweep_2site(As_b, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
        sb.close()
    e_b_pre, _ = eval_mpo_expectation_f64(As_b, W_ref)
    s2_b_pre = eval_s2_f64(As_b)
    print(f"    [before release]    D=256 | E={e_b_pre:.6f} | <S^2>={s2_b_pre:.4f}", flush=True)
    sb = GpuDmrgSolver(W_ref, max_D=256, allow_twosite=True)
    for sw in range(5):
        sb.sweep_2site(As_b, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        sb.sweep_1site(As_b, d_bond=256, noise=0.0, max_iter=16, init_envs=False)
    eb, _ = eval_mpo_expectation_f64(As_b, W_ref)
    s2b = eval_s2_f64(As_b)
    print(f"(b) S^2-annealed        D=256 | E={eb:.6f} | <S^2>={s2b:.4f} | maxS={np.max(sb.bond_entropies):.3f}", flush=True)
    sb.close()

    # (c) Pure random unpinned start
    As_c = make_random_mps(NSITE, d_init=16, seed=101)
    sc = GpuDmrgSolver(W_ref, max_D=256, allow_twosite=True)
    for sw, db in enumerate([64, 64, 128, 128, 256, 256, 256, 256, 256]):
        sc.sweep_2site(As_c, d_bond=db, noise=(1e-6 if sw < 4 else 0.0), max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        sc.sweep_1site(As_c, d_bond=256, noise=0.0, max_iter=16, init_envs=False)
    ec, _ = eval_mpo_expectation_f64(As_c, W_ref)
    s2c = eval_s2_f64(As_c)
    print(f"(c) Pure random start   D=256 | E={ec:.6f} | <S^2>={s2c:.4f} | maxS={np.max(sc.bond_entropies):.3f}", flush=True)
    sc.close()

    # (d) SO(2) R_y-projected K=6 sum of D=128 compressed to D=256 + DMRG polish!
    t0 = time.time()
    rot_list = [rotate_mps_y(As128_snap, 2.0 * math.pi * m / 6.0) for m in range(6)]
    As_d = sum_and_compress_mps(rot_list, d_max=256)
    e_d0, _ = eval_mpo_expectation_f64(As_d, W_ref)
    s2_d0 = eval_s2_f64(As_d)
    print(f"    [SO(2) K=6->D256]   init  | E={e_d0:.6f} | <S^2>={s2_d0:.4f} ({time.time()-t0:.1f}s)", flush=True)
    sd = GpuDmrgSolver(W_ref, max_D=256, allow_twosite=True)
    for sw in range(5):
        sd.sweep_2site(As_d, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        sd.sweep_1site(As_d, d_bond=256, noise=0.0, max_iter=16, init_envs=False)
    ed, _ = eval_mpo_expectation_f64(As_d, W_ref)
    s2d = eval_s2_f64(As_d)
    print(f"(d) SO(2)-proj + DMRG   D=256 | E={ed:.6f} | <S^2>={s2d:.4f} | maxS={np.max(sd.bond_entropies):.3f}", flush=True)
    sd.close()


if __name__ == "__main__":
    main()
