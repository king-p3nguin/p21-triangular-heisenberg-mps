"""Phase 7: Multi-Scale Online Sequential Renyi-2 CAMPS-DMRG on GPU (12x12 Triangular Heisenberg).

Implements Qian-Huang-Qin-style online Clifford-Augmented MPS (CAMPS) directly inside 2-site GPU DMRG:
  - Evaluates all 18 real 2-qubit Clifford cosets Cl_2(R) / (Cl_1(R) x Cl_1(R)) on the exact rank-2D
    Lanczos ground state Theta_opt via exact Renyi-2 purity P_2(R) = Tr((T_R T_R^T)^2) = ||G_R||_F^2
    (zero eigendecompositions needed during screening!).
  - Uses exact incremental Pauli conjugation (~1.5 ms/candidate) to enforce check.py's exact
    MAX_CHANNELS <= 96 and MAX_FLOPS <= 2.0e14 constraints on every single accepted gate.
  - Updates the local 2-site MPO tensors (W[k], W[k+1]) in-place via exact upper-triangular
    block-preserving SVD (~2 ms), preserving L[0..k] and R[k+2..N] with zero env rebuilds.
  - Rebuilds the exact globally compressed MPO from the full gate list after every sweep and
    commutes all SWAPs into `order` at export so clifford.txt stays compact and exact.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import time
from pathlib import Path

import numpy as np

from bench_camps import inverse_real_gates
from camps_explore import enumerate_real_cl2_cosets
from dmrg_engine import (
    GpuDmrgSolver,
    _ptr_f32,
    canonicalize_right,
    make_120_deg_mps,
    save_mps_submission,
)
from exp_phase3b_basins import build_h_plus_lambda_s2_mpo
from lattice import (
    MAX_CHANNELS,
    MAX_FLOPS,
    MAX_GATES,
    build_trie,
    check_budget,
    conjugate_terms,
    load_bonds,
    make_orderings,
    merge_terms,
)
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64


def commute_swaps_into_order(
    order: list[int],
    gates: list[tuple[str, tuple[int, ...]]],
) -> tuple[list[int], list[tuple[str, tuple[int, ...]]]]:
    """Push all SWAP gates to the MPS end (index 0 of gates) and absorb them into `order`.

    check.py applies gates in file order: C = G_{m-1} ... G_1 G_0, psi = C |mps>.
    Wait: pushing SWAP(a, b) to the RIGHT (towards index 0, nearest |mps>):
      SWAP(a,b) * E = E^{a<->b} * SWAP(a,b)
    gives C = C_ent * P_swaps, where P_swaps acts directly on |mps>, i.e. permutes `order`.
    """
    ord_cur = list(order)
    non_sw: list[tuple[str, tuple[int, ...]]] = []
    for g, qs in gates:
        if g == "SWAP":
            a, b = qs
            non_sw = [
                (eg, tuple(b if q == a else (a if q == b else q) for q in eqs))
                for eg, eqs in non_sw
            ]
            ia, ib = ord_cur.index(a), ord_cur.index(b)
            ord_cur[ia], ord_cur[ib] = ord_cur[ib], ord_cur[ia]
        else:
            non_sw.append((g, qs))
    return ord_cur, non_sw


def local_update_mpo_2site(
    W1: np.ndarray,
    W2: np.ndarray,
    R4: np.ndarray,
    tol: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact local conjugation of 2-site MPO (W1, W2) by real 4x4 orthogonal R4:
        W12_new = R4 @ (W1 W2) @ R4^T
    preserving upper-triangular channel 0 (left I) and channel 1 (right I).
    """
    wL = W1.shape[0]
    wR = W2.shape[3]
    # W1[a, p1, q1, m], W2[m, p2, q2, b] -> W12[a, p1, p2, q1, q2, b]
    W12 = np.einsum("apqm,mrnb->aprqnb", W1, W2, optimize=True).reshape(wL, 4, 4, wR)
    # Conjugate physical 4x4 space: R4[u, p] W12[a, p, q, b] R4[v, q]
    W12_c = np.einsum("up,apqb,vq->auvb", R4, W12, R4, optimize=True).reshape(wL, 2, 2, 2, 2, wR)
    # Rearrange to (wL, (s1', s1), (s2', s2), wR)
    M4 = W12_c.transpose(0, 1, 3, 2, 4, 5).reshape(wL, 4, 4, wR)

    I2_vec = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
    L0 = np.zeros((wL, 4), dtype=np.float64)
    R0 = np.zeros((4, wR), dtype=np.float64)
    L1 = np.zeros((wL, 4), dtype=np.float64)
    R1 = np.zeros((4, wR), dtype=np.float64)
    b1_idx = 0 if wR == 1 else 1

    # Channel 0: L0 = e_0 x I_1, R0[q, b] = 0.5 * <I_1, M4[0, :, q, b]>
    L0[0, :] = I2_vec
    R0[:, :] = 0.5 * np.einsum("p,pqb->qb", I2_vec, M4[0])
    Rem = M4.copy()
    Rem[0] -= np.einsum("p,qb->pqb", I2_vec, R0)

    # Channel 1: R1 = I_2 x e_{b1}, L1[a, p] = 0.5 * <I_2, Rem[a, p, :, b1]>
    R1[:, b1_idx] = I2_vec
    L1[:, :] = 0.5 * np.einsum("q,apq->ap", I2_vec, Rem[:, :, :, b1_idx])
    Rem[:, :, :, b1_idx] -= np.einsum("ap,q->apq", L1, I2_vec)

    u, s, vt = np.linalg.svd(Rem.reshape(wL * 4, 4 * wR), full_matrices=False)
    keep = int(np.sum(s > tol))
    wM_new = 2 + keep
    W1_n = np.zeros((wL, 4, wM_new), dtype=np.float64)
    W2_n = np.zeros((wM_new, 4, wR), dtype=np.float64)
    W1_n[:, :, 0] = L0
    W1_n[:, :, 1] = L1
    W2_n[0, :, :] = R0
    W2_n[1, :, :] = R1
    if keep > 0:
        sr = np.sqrt(s[:keep])
        W1_n[:, :, 2:] = (u[:, :keep] * sr).reshape(wL, 4, keep)
        W2_n[2:, :, :] = (sr[:, None] * vt[:keep, :]).reshape(keep, 4, wR)
    return (
        np.ascontiguousarray(W1_n.reshape(wL, 2, 2, wM_new)),
        np.ascontiguousarray(W2_n.reshape(wM_new, 2, 2, wR)),
    )


class IncrementalBudgetTracker:
    """Fast incremental exact check.py budget checker (~1.5 ms per candidate gate)."""

    def __init__(
        self,
        bonds: list[tuple[int, int]],
        order: list[int],
        gates: list[tuple[str, tuple[int, ...]]],
        dmax_target: int = 1024,
    ):
        self.bonds = bonds
        self.order = list(order)
        self.pos = {s: k for k, s in enumerate(order)}
        self.n = len(order)
        self.dmax_target = dmax_target
        dq = [1]
        for k in range(1, self.n):
            dq.append(min(dmax_target, 2 * dq[-1]))
        dr = [1]
        for k in range(1, self.n):
            dr.append(min(dmax_target, 2 * dr[-1]))
        dr.reverse()
        self.D = [min(a, b) for a, b in zip(dq + [1], [1] + dr)]

        base_terms = []
        for i, j in bonds:
            base_terms.append((1.0, {i: "X", j: "X"}))
            base_terms.append((1.0, {i: "Y", j: "Y"}))
            base_terms.append((1.0, {i: "Z", j: "Z"}))
        self.gates = list(gates)
        self.cur_terms = conjugate_terms(base_terms, self.gates) if self.gates else base_terms
        self.max_channels, self.flops = self._eval_terms(self.cur_terms)

    def _eval_terms(self, terms) -> tuple[int, float]:
        merged = merge_terms(terms, self.order, real=True)
        trans, nchan = build_trie(merged, self.n)
        max_ch = max(nchan)
        flops = 0.0
        for k in range(self.n):
            dl, dr = self.D[k], self.D[k + 1]
            nold = len({a for a, _, _, _ in trans[k]})
            nnew = len({b for _, b, _, _ in trans[k]})
            flops += (
                4.0 * dl * dl * dr * nold
                + 8.0 * nold * nnew * dl * dr
                + 4.0 * dl * dr * dr * nnew
                + 8.0 * dl * dr * dr
            )
        return max_ch, flops

    def try_prepend(
        self,
        inv_g: list[tuple[str, tuple[int, ...]]],
        max_ch_limit: int,
        max_flops_limit: float = 0.92 * MAX_FLOPS,
        max_gates_limit: int = MAX_GATES - 100,
    ) -> tuple[bool, int, float, list | None]:
        """Test prepending `inv_g` to `self.gates` (C' = C R^dag).
        Returns (ok, max_ch, flops, new_terms)."""
        if len(self.gates) + len(inv_g) > max_gates_limit:
            return False, self.max_channels, self.flops, None
        new_terms = conjugate_terms(self.cur_terms, inv_g)
        max_ch, flops = self._eval_terms(new_terms)
        if max_ch <= max_ch_limit and max_ch <= MAX_CHANNELS and flops <= max_flops_limit:
            return True, max_ch, flops, new_terms
        return False, max_ch, flops, None

    def commit(self, inv_g, new_terms, max_ch: int, flops: float):
        self.gates = inv_g + self.gates
        self.cur_terms = new_terms
        self.max_channels = max_ch
        self.flops = flops


def _update_solver_W_site(solver: GpuDmrgSolver, k: int, wk: np.ndarray):
    solver.W[k] = wk
    solver.W_L2R[k] = np.ascontiguousarray(
        wk.transpose(3, 1, 0, 2).reshape(2 * wk.shape[3], 2 * wk.shape[0]), dtype=np.float32
    )
    solver.W_R2L[k] = np.ascontiguousarray(
        wk.transpose(0, 1, 3, 2).reshape(2 * wk.shape[0], 2 * wk.shape[3]), dtype=np.float32
    )


def _select_best_renyi2_coset(
    solver: GpuDmrgSolver,
    Th_f32: np.ndarray,
    cosets: list[tuple[np.ndarray, list[tuple[str, tuple[int, ...]]]]],
    dl: int,
    dr: int,
    p2_ratio_thresh: float,
) -> tuple[int, float, float]:
    """Return (best_ci, base_p2, best_p2) maximizing exact Renyi-2 purity P_2 = ||G||_F^2.
    Uses GPU GEMM when large, CPU BLAS when small (zero eigendecompositions!)."""
    Th4 = Th_f32.astype(np.float64).reshape(4, dl * dr)
    nrm = float(np.linalg.norm(Th4))
    if nrm > 0.0:
        Th4 /= nrm
    use_left = dl <= dr
    best_ci = 0
    best_p2 = -1.0
    base_p2 = 0.0
    for ci, (Rm, _) in enumerate(cosets):
        Tc = (Rm @ Th4).reshape(2, 2, dl, dr).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
        if use_left:
            G = solver._matmul(Tc, Tc, transB=True)
        else:
            G = solver._matmul(Tc, Tc, transA=True)
        p2 = float(np.sum(G * G))
        if ci == 0:
            base_p2 = p2
        if p2 > best_p2:
            best_p2 = p2
            best_ci = ci
    if best_ci != 0 and best_p2 >= base_p2 * p2_ratio_thresh:
        return best_ci, base_p2, best_p2
    return 0, base_p2, base_p2


def online_camps_sweep(
    solver: GpuDmrgSolver,
    tracker: IncrementalBudgetTracker,
    As: list[np.ndarray],
    cosets: list[tuple[np.ndarray, list[tuple[str, tuple[int, ...]]]]],
    d_bond: int,
    max_ch_limit: int,
    p2_ratio_thresh: float = 1.015,
    max_iter: int = 16,
    tol: float = 1e-6,
    init_envs: bool = False,
    allow_camps: bool = True,
    max_gates_this_sweep: int = 400,
) -> dict:
    """One full L->R + R->L online sequential Renyi-2 CAMPS 2-site sweep on GPU."""
    t0 = time.time()
    if init_envs:
        As[:] = canonicalize_right(As)
        solver._build_right_envs(As)

    n = solver.n
    order = tracker.order
    max_trunc = 0.0
    e_last = 0.0
    n_sw = 0
    n_ent = 0
    n_rej = 0

    # ---- Forward sweep: k = 0 .. N-2 ----
    for k in range(n - 1):
        wL, _, _, wM = solver.W[k].shape
        _, _, _, wR = solver.W[k + 1].shape
        _, dl, dm = As[k].shape
        _, _, dr = As[k + 1].shape

        L_k = solver.envs.get("L", k)
        R_kp2 = solver.envs.get("R", k + 2)
        solver.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(L_k))
        solver.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(R_kp2))
        solver.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(solver.W_L2R[k]), _ptr_f32(solver.W_R2L[k]))
        solver.gpu.lib.dmrg_load_W2(wM, wR, _ptr_f32(solver.W_L2R[k + 1]), _ptr_f32(solver.W_R2L[k + 1]))

        th_mat = solver._matmul(As[k].reshape(2 * dl, dm), As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr))
        Theta_f32 = np.ascontiguousarray(th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3), dtype=np.float32)

        e_c, it_c = ctypes.c_double(0.0), ctypes.c_int(0)
        solver.gpu.lib.dmrg_lanczos_2site(
            wL, wM, wR, dl, dr, max_iter, tol, _ptr_f32(Theta_f32), ctypes.byref(e_c), ctypes.byref(it_c)
        )
        e_last = e_c.value

        # Online Renyi-2 Clifford selection!
        if allow_camps and (n_sw + n_ent) < max_gates_this_sweep and min(2 * dl, 2 * dr) > 8:
            ci, _, _ = _select_best_renyi2_coset(solver, Theta_f32, cosets, dl, dr, p2_ratio_thresh)
            if ci != 0:
                Rm, path = cosets[ci]
                inv_g = inverse_real_gates(path, order[k], order[k + 1])
                ok, mc, fl, new_terms = tracker.try_prepend(inv_g, max_ch_limit=max_ch_limit)
                if ok:
                    W1_n, W2_n = local_update_mpo_2site(solver.W[k], solver.W[k + 1], Rm)
                    if W1_n.shape[3] <= solver.max_W:
                        tracker.commit(inv_g, new_terms, mc, fl)
                        _update_solver_W_site(solver, k, W1_n)
                        _update_solver_W_site(solver, k + 1, W2_n)
                        wM = W1_n.shape[3]
                        solver.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(solver.W_L2R[k]), _ptr_f32(solver.W_R2L[k]))
                        solver.gpu.lib.dmrg_load_W2(wM, wR, _ptr_f32(solver.W_L2R[k + 1]), _ptr_f32(solver.W_R2L[k + 1]))
                        Th4 = Theta_f32.astype(np.float64).reshape(4, dl * dr)
                        Theta_f32 = np.ascontiguousarray((Rm @ Th4).reshape(2, 2, dl, dr), dtype=np.float32)
                        if path == [("SWAP", (0, 1))]:
                            n_sw += 1
                        else:
                            n_ent += 1
                    else:
                        n_rej += 1
                else:
                    n_rej += 1

        # Split Theta_f32 (left-canonical)
        dim_g = 2 * dl
        d_cap = min(d_bond, 2 * dl, 2 * dr)
        if dim_g >= 96:
            if solver.fp64_gram:
                solver.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, 0, 0.0, _ptr_f32(Theta_f32), None)
            else:
                solver.gpu.lib.dmrg_gram_2site(wL, wM, wR, dl, dr, 0, 0.0, _ptr_f32(Theta_f32), None)
            U, trunc, svn = solver._split_device_G(dim_g, d_cap=d_cap, cutoff=1e-12)
        else:
            G_f64 = np.empty((dim_g, dim_g), dtype=np.float64)
            solver.gpu.lib.dmrg_gram_2site_f64(
                wL, wM, wR, dl, dr, 0, 0.0, _ptr_f32(Theta_f32),
                G_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            U, trunc, svn = solver._split_eigh(G_f64, d_cap=d_cap, cutoff=1e-12)
        max_trunc = max(max_trunc, trunc)
        solver.bond_entropies[k] = svn
        d_new = U.shape[1]

        As[k] = np.ascontiguousarray(U.reshape(2, dl, d_new), dtype=np.float64)
        Theta_mat = Theta_f32.astype(np.float64).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
        B_mat = solver._matmul(U, Theta_mat, transA=True)
        nrm = float(np.linalg.norm(B_mat))
        if nrm > 0:
            B_mat /= nrm
        As[k + 1] = np.ascontiguousarray(B_mat.reshape(d_new, 2, dr).transpose(1, 0, 2), dtype=np.float64)

        Q_f32 = np.ascontiguousarray(As[k], dtype=np.float32)
        L_next = np.empty((wM, d_new, d_new), dtype=np.float32)
        solver.gpu.lib.dmrg_update_L(wL, wM, dl, d_new, _ptr_f32(Q_f32), _ptr_f32(L_next))
        if wM > 1:
            L_next[0] = np.eye(d_new, dtype=np.float32)
        solver.envs.put("L", k + 1, L_next, protect_idx=k + 1)
        solver.envs.drop("R", k + 1)

    # ---- Backward sweep: k = N-2 .. 0 ----
    for k in range(n - 2, -1, -1):
        wL, _, _, wM = solver.W[k].shape
        _, _, _, wR = solver.W[k + 1].shape
        _, dl, dm = As[k].shape
        _, _, dr = As[k + 1].shape

        L_k = solver.envs.get("L", k)
        R_kp2 = solver.envs.get("R", k + 2)
        solver.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(L_k))
        solver.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(R_kp2))
        solver.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(solver.W_L2R[k]), _ptr_f32(solver.W_R2L[k]))
        solver.gpu.lib.dmrg_load_W2(wM, wR, _ptr_f32(solver.W_L2R[k + 1]), _ptr_f32(solver.W_R2L[k + 1]))

        th_mat = solver._matmul(As[k].reshape(2 * dl, dm), As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr))
        Theta_f32 = np.ascontiguousarray(th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3), dtype=np.float32)

        e_c, it_c = ctypes.c_double(0.0), ctypes.c_int(0)
        solver.gpu.lib.dmrg_lanczos_2site(
            wL, wM, wR, dl, dr, max_iter, tol, _ptr_f32(Theta_f32), ctypes.byref(e_c), ctypes.byref(it_c)
        )
        e_last = e_c.value

        if allow_camps and (n_sw + n_ent) < max_gates_this_sweep and min(2 * dl, 2 * dr) > 8:
            ci, _, _ = _select_best_renyi2_coset(solver, Theta_f32, cosets, dl, dr, p2_ratio_thresh)
            if ci != 0:
                Rm, path = cosets[ci]
                inv_g = inverse_real_gates(path, order[k], order[k + 1])
                ok, mc, fl, new_terms = tracker.try_prepend(inv_g, max_ch_limit=max_ch_limit)
                if ok:
                    W1_n, W2_n = local_update_mpo_2site(solver.W[k], solver.W[k + 1], Rm)
                    if W1_n.shape[3] <= solver.max_W:
                        tracker.commit(inv_g, new_terms, mc, fl)
                        _update_solver_W_site(solver, k, W1_n)
                        _update_solver_W_site(solver, k + 1, W2_n)
                        wM = W1_n.shape[3]
                        solver.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(solver.W_L2R[k]), _ptr_f32(solver.W_R2L[k]))
                        solver.gpu.lib.dmrg_load_W2(wM, wR, _ptr_f32(solver.W_L2R[k + 1]), _ptr_f32(solver.W_R2L[k + 1]))
                        Th4 = Theta_f32.astype(np.float64).reshape(4, dl * dr)
                        Theta_f32 = np.ascontiguousarray((Rm @ Th4).reshape(2, 2, dl, dr), dtype=np.float32)
                        if path == [("SWAP", (0, 1))]:
                            n_sw += 1
                        else:
                            n_ent += 1
                    else:
                        n_rej += 1
                else:
                    n_rej += 1

        # Split Theta_f32 (right-canonical)
        dim_g = 2 * dr
        d_cap = min(d_bond, 2 * dl, 2 * dr)
        if dim_g >= 96:
            if solver.fp64_gram:
                solver.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, 1, 0.0, _ptr_f32(Theta_f32), None)
            else:
                solver.gpu.lib.dmrg_gram_2site(wL, wM, wR, dl, dr, 1, 0.0, _ptr_f32(Theta_f32), None)
            V, trunc, svn = solver._split_device_G(dim_g, d_cap=d_cap, cutoff=1e-12)
        else:
            G_f64 = np.empty((dim_g, dim_g), dtype=np.float64)
            solver.gpu.lib.dmrg_gram_2site_f64(
                wL, wM, wR, dl, dr, 1, 0.0, _ptr_f32(Theta_f32),
                G_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            V, trunc, svn = solver._split_eigh(G_f64, d_cap=d_cap, cutoff=1e-12)
        max_trunc = max(max_trunc, trunc)
        solver.bond_entropies[k] = svn
        d_new = V.shape[1]

        As[k + 1] = np.ascontiguousarray(V.T.reshape(d_new, 2, dr).transpose(1, 0, 2), dtype=np.float64)
        Theta_mat = Theta_f32.astype(np.float64).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
        A_mat = solver._matmul(Theta_mat, V)
        nrm = float(np.linalg.norm(A_mat))
        if nrm > 0:
            A_mat /= nrm
        As[k] = np.ascontiguousarray(A_mat.reshape(2, dl, d_new), dtype=np.float64)

        solver.gpu.lib.dmrg_load_W1(wM, wR, _ptr_f32(solver.W_L2R[k + 1]), _ptr_f32(solver.W_R2L[k + 1]))
        Q_f32 = np.ascontiguousarray(As[k + 1], dtype=np.float32)
        R_next = np.empty((wM, d_new, d_new), dtype=np.float32)
        solver.gpu.lib.dmrg_update_R(wM, wR, d_new, dr, _ptr_f32(Q_f32), _ptr_f32(R_next))
        if wM > 1:
            R_next[1] = np.eye(d_new, dtype=np.float32)
        solver.envs.put("R", k + 1, R_next, protect_idx=k + 1)
        solver.envs.drop("L", k + 1)

    return {
        "E_end": e_last,
        "max_trunc": max_trunc,
        "max_S": float(np.max(solver.bond_entropies)),
        "mean_S": float(np.mean(solver.bond_entropies)),
        "n_sw": n_sw,
        "n_ent": n_ent,
        "n_rej": n_rej,
        "max_ch": tracker.max_channels,
        "flops_frac": tracker.flops / MAX_FLOPS,
        "max_W": max(w.shape[3] for w in solver.W[:-1]),
        "time_s": time.time() - t0,
    }


def get_exact_real_cl2_cosets() -> list[tuple[np.ndarray, list[tuple[str, tuple[int, ...]]]]]:
    """Return all 18 real Cl_2(R) cosets with machine-precision (1e-16) orthogonal matrices."""
    raw = enumerate_real_cl2_cosets()
    out = []
    for Rm, path in raw:
        u, _, vt = np.linalg.svd(Rm.astype(np.float64))
        out.append((np.ascontiguousarray(u @ vt, dtype=np.float64), path))
    return out


def self_test():
    """Verify local_update_mpo_2site, IncrementalBudgetTracker, and commute_swaps_into_order to 1e-12 on 12x12."""
    bonds = load_bonds()
    order = make_orderings(bonds)["diag_xm_snake"]
    cosets = get_exact_real_cl2_cosets()
    W = build_exact_mpo(bonds, order, gates=[], compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=8, seed=11)
    tracker = IncrementalBudgetTracker(bonds, order, [], dmax_target=1024)
    gates = []
    W_loc = [w.copy() for w in W]
    for k, ci in [(0, 5), (70, 3), (71, 1), (142, 7)]:
        Rm, path = cosets[ci]
        inv_g = inverse_real_gates(path, order[k], order[k + 1])
        ok, mc, fl, nt = tracker.try_prepend(inv_g, max_ch_limit=96)
        assert ok
        tracker.commit(inv_g, nt, mc, fl)
        gates = inv_g + gates
        W_loc[k], W_loc[k + 1] = local_update_mpo_2site(W_loc[k], W_loc[k + 1], Rm)
    W_ref = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    e_loc, _ = eval_mpo_expectation_f64(As, W_loc)
    e_ref, _ = eval_mpo_expectation_f64(As, W_ref)
    bud_ref = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
    ord_c, ent_c = commute_swaps_into_order(order, gates)
    W_com = build_exact_mpo(bonds, ord_c, gates=ent_c, compress_tol=1e-12)
    e_com, _ = eval_mpo_expectation_f64(As, W_com)
    bud_com = check_budget(bonds, ord_c, gates=ent_c, dmax=1024, real=True)
    print(
        f"[SELF-TEST 12x12] diff(loc-ref)={abs(e_loc-e_ref):.2e}, diff(com-ref)={abs(e_com-e_ref):.2e}, "
        f"ch(inc/ref/com)={tracker.max_channels}/{bud_ref['max_channels']}/{bud_com['max_channels']}, "
        f"flops_diff={abs(tracker.flops - bud_ref['flops'])/bud_ref['flops']:.2e}",
        flush=True,
    )
    assert abs(e_loc - e_ref) < 1e-10
    assert abs(e_com - e_ref) < 1e-10
    assert tracker.max_channels == bud_ref["max_channels"] == bud_com["max_channels"]


def run_multiscale_online_camps(
    init_order_name: str,
    out_dir: Path,
    max_ch_cap: int = 92,
    target_max_d: int = 256,
    seed: int = 19,
):
    bonds = load_bonds()
    cosets = get_exact_real_cl2_cosets()
    if init_order_name == "bare_neword":
        order = json.loads(Path("scratch/camps_clean_43.json").read_text())["order"]
    elif init_order_name == "taper_222_11_22":
        order = json.loads(Path("scratch/phase7_orders.json").read_text())["taper_222_11_22"]
    else:
        order = make_orderings(bonds)[init_order_name]

    print(f"\n================ PHASE 7 ONLINE RENYI-2 CAMPS ({init_order_name}, cap={max_ch_cap}/96) ================", flush=True)
    W = build_exact_mpo(bonds, order, gates=[], compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.15, seed=seed)

    # Warmup: S^2-annealing at D=64 -> D=128 so we start in the clean low-<S^2> global basin!
    for lam, dbs in [(0.4, [64, 64]), (0.15, [128, 128]), (0.04, [128])]:
        Wl = build_h_plus_lambda_s2_mpo(W, lam)
        s = GpuDmrgSolver(Wl, max_D=128, allow_twosite=True, fp64_gram=False)
        for sw, db in enumerate(dbs):
            s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
        s.close()

    # Bare D=128 baseline
    s = GpuDmrgSolver(W, max_D=128, allow_twosite=True, fp64_gram=False)
    for sw in range(3):
        st = s.sweep_2site(As, d_bond=128, noise=0.0, max_iter=16, init_envs=(sw == 0))
    e_base128, _ = eval_mpo_expectation_f64(As, W)
    s.close()
    print(f"  [Baseline D=128 bare] E_f64={e_base128:.6f} maxS={st['max_S']:.3f}", flush=True)

    tracker = IncrementalBudgetTracker(bonds, order, [], dmax_target=1024)
    env_dir = Path(f"scratch/env_p7_{init_order_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: D=128 Online Renyi-2 CAMPS (12 sweeps progressive channel cap!)
    # Use max_W=100 allocation so local_update_mpo_2site never overflows!
    d128_sched = [
        # (allow_camps, ch_cap, p2_thresh)
        (True,  62, 1.030),
        (True,  68, 1.020),
        (True,  74, 1.015),
        (True,  78, 1.012),
        (True,  82, 1.010),
        (True,  84, 1.008),
        (True,  86, 1.006),
        (True,  86, 1.005),
        (False, 86, 1.005),
        (False, 86, 1.005),
    ]
    W = build_exact_mpo(bonds, order, gates=tracker.gates, compress_tol=1e-12)
    best_e128 = e_base128
    for sw, (do_c, ch_c, p2t) in enumerate(d128_sched):
        ch_c = min(ch_c, max_ch_cap)
        # Allocate solver with padded max_W=104 (hack: create W_pad or set max_W via dummy, cleaner: pass max_W_alloc)
        # We rebuild exact globally compressed MPO before every sweep so W stays compact and exact!
        W = build_exact_mpo(bonds, order, gates=tracker.gates, compress_tol=1e-12)
        s = GpuDmrgSolver(W, max_D=128, max_krylov=16, allow_twosite=True, fp64_gram=False)
        # Re-init GPU buffers with max_W=104 if do_c so local updates fit cleanly
        if do_c and s.max_W < 104:
            s.gpu.lib.dmrg_init(128, 104, 16, 1, 0)
            s.max_W = 104
        st = online_camps_sweep(
            s, tracker, As, cosets, d_bond=128, max_ch_limit=ch_c, p2_ratio_thresh=p2t,
            max_iter=16, tol=1e-6, init_envs=True, allow_camps=do_c,
        )
        s.close()
        W = build_exact_mpo(bonds, order, gates=tracker.gates, compress_tol=1e-12)
        e_f64, _ = eval_mpo_expectation_f64(As, W)
        print(
            f"  [D128 sw={sw:2d}] camps={int(do_c)} sw={st['n_sw']:3d} ent={st['n_ent']:3d} tot_g={len(tracker.gates):4d} "
            f"ch={tracker.max_channels:2d}/96 W={max(w.shape[3] for w in W[:-1]):2d} fl1024={tracker.flops/MAX_FLOPS*100:4.1f}% | "
            f"E_f64={e_f64:.6f} (dE={e_f64-e_base128:+.4f}) maxS={st['max_S']:.3f} meanS={st['mean_S']:.3f} ({st['time_s']:.1f}s)",
            flush=True,
        )
        best_e128 = min(best_e128, e_f64)

    # Commute SWAPs into order cleanly before D=256 (slashes gate count and re-bases order!)
    order, ent_gates = commute_swaps_into_order(order, tracker.gates)
    tracker = IncrementalBudgetTracker(bonds, order, ent_gates, dmax_target=1024)
    W = build_exact_mpo(bonds, order, gates=tracker.gates, compress_tol=1e-12)
    e_chk, _ = eval_mpo_expectation_f64(As, W)
    print(
        f"  >>> After SWAP commutation: ent_gates={len(ent_gates)}, ch={tracker.max_channels}/96, "
        f"fl1024={tracker.flops/MAX_FLOPS*100:.1f}%, E_f64={e_chk:.6f}",
        flush=True,
    )

    if target_max_d < 256:
        save_mps_submission(As, order, out_dir, gates=tracker.gates, compressed=False)
        return

    # Stage 2: D=256 Online Renyi-2 CAMPS + Polish!
    d256_sched = [
        (False, max_ch_cap, 1.010),
        (True,  min(90, max_ch_cap), 1.010),
        (True,  min(92, max_ch_cap), 1.007),
        (True,  min(94, max_ch_cap), 1.005),
        (True,  max_ch_cap, 1.004),
        (False, max_ch_cap, 1.004),
        (False, max_ch_cap, 1.004),
        (False, max_ch_cap, 1.004),
    ]
    best_e256 = 1e9
    for sw, (do_c, ch_c, p2t) in enumerate(d256_sched):
        W = build_exact_mpo(bonds, order, gates=tracker.gates, compress_tol=1e-12)
        shutil.rmtree(env_dir, ignore_errors=True)
        s = GpuDmrgSolver(W, max_D=256, scratch_dir=env_dir, max_krylov=16, allow_twosite=True, fp64_gram=True, max_ram_gb=3.2)
        if do_c and s.max_W < 104:
            s.gpu.lib.dmrg_init(256, 104, 16, 1, 0)
            s.max_W = 104
        st = online_camps_sweep(
            s, tracker, As, cosets, d_bond=256, max_ch_limit=ch_c, p2_ratio_thresh=p2t,
            max_iter=16, tol=1e-6, init_envs=True, allow_camps=do_c,
        )
        s.close()
        shutil.rmtree(env_dir, ignore_errors=True)
        W = build_exact_mpo(bonds, order, gates=tracker.gates, compress_tol=1e-12)
        e_f64, _ = eval_mpo_expectation_f64(As, W)
        print(
            f"  [D256 sw={sw:2d}] camps={int(do_c)} sw={st['n_sw']:3d} ent={st['n_ent']:3d} tot_g={len(tracker.gates):4d} "
            f"ch={tracker.max_channels:2d}/96 W={max(w.shape[3] for w in W[:-1]):2d} fl1024={tracker.flops/MAX_FLOPS*100:4.1f}% | "
            f"E_f64={e_f64:.6f} maxS={st['max_S']:.3f} meanS={st['mean_S']:.3f} ({st['time_s']:.1f}s)",
            flush=True,
        )
        if e_f64 < best_e256:
            best_e256 = e_f64
            ord_s, ent_s = commute_swaps_into_order(order, tracker.gates)
            save_mps_submission(As, ord_s, out_dir / "best_256", gates=ent_s, compressed=False)

    # Commute SWAPs cleanly before final D=256 1-site polish (and optional D=512!)
    order, ent_gates = commute_swaps_into_order(order, tracker.gates)
    tracker = IncrementalBudgetTracker(bonds, order, ent_gates, dmax_target=1024)
    W = build_exact_mpo(bonds, order, gates=tracker.gates, compress_tol=1e-12)
    s = GpuDmrgSolver(W, max_D=256, max_krylov=18, allow_twosite=False, fp64_gram=True)
    for sw in range(3):
        st = s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, tol=1e-6, init_envs=(sw == 0))
    s.close()
    e256_fin, _ = eval_mpo_expectation_f64(As, W)
    bud = check_budget(bonds, order, gates=tracker.gates, dmax=1024, real=True)
    save_mps_submission(As, order, out_dir / "final_256", gates=tracker.gates, compressed=False)
    print(
        f"  >>> FINAL D=256 [{init_order_name}]: E_f64={e256_fin:.8f} | ent_gates={len(tracker.gates)} "
        f"maxCh={bud['max_channels']}/96 maxW={max(w.shape[3] for w in W[:-1])} fl1024={bud['flop_frac']*100:.1f}%",
        flush=True,
    )

    if target_max_d >= 512:
        print(f"\n  --- Scaling {init_order_name} Online CAMPS to D=512 ---", flush=True)
        shutil.rmtree(env_dir, ignore_errors=True)
        s5 = GpuDmrgSolver(W, max_D=512, scratch_dir=env_dir, max_krylov=18, allow_twosite=True, fp64_gram=True, max_ram_gb=3.2)
        for sw in range(6):
            st = s5.sweep_2site(As, d_bond=512, noise=0.0, max_iter=16, tol=1e-6, init_envs=(sw == 0))
            print(
                f"  [D512 2s sw={sw}] E_end={st['E_end']:.6f} trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} ({st['time_s']:.1f}s)",
                flush=True,
            )
        for sw in range(4):
            st = s5.sweep_1site(As, d_bond=512, noise=0.0, max_iter=18, tol=1e-6, init_envs=False)
            print(f"  [D512 1s sw={sw}] E_end={st['E_end']:.6f} ({st['time_s']:.1f}s)", flush=True)
        s5.close()
        shutil.rmtree(env_dir, ignore_errors=True)
        e512, _ = eval_mpo_expectation_f64(As, W)
        save_mps_submission(As, order, out_dir / "final_512", gates=tracker.gates, compressed=False)
        print(f"  >>> FINAL D=512 [{init_order_name}]: EXACT FP64 E = {e512:.10f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--init-order", type=str, default="diag_xm_snake")
    ap.add_argument("--out-dir", type=str, default="scratch/p7_online_diag")
    ap.add_argument("--max-ch", type=int, default=92)
    ap.add_argument("--target-d", type=int, default=256)
    ap.add_argument("--seed", type=int, default=19)
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    run_multiscale_online_camps(
        init_order_name=args.init_order,
        out_dir=Path(args.out_dir),
        max_ch_cap=args.max_ch,
        target_max_d=args.target_d,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
