"""Exact upper-triangular (block-preserving) minimized real MPO builder matching check.py."""

from __future__ import annotations

import math

import numpy as np

from lattice import (
    NSITE,
    build_trie,
    conjugate_terms,
    heisenberg_terms,
    merge_terms,
    site_coords,
)

OPS_REAL = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64),
    "y": np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64),  # iY (real, antisymmetric)
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64),
}


def build_exact_mpo(
    bonds: list[tuple[int, int]],
    order: list[int],
    gates: list[tuple[str, tuple[int, ...]]] | None = None,
    pinning_h: float = 0.0,
    pinning_angle_offset: float = 0.0,
    compress_tol: float = 1e-12,
) -> list[np.ndarray]:
    """Build an exact upper-triangular minimized real MPO W[0..N-1] of shape (wL, 2, 2, wR).

    Channel 0 = start (identity left), Channel 1 = finished (identity right) on all internal bonds.
    At k=0: wL=1 (channel 0). At k=N-1: wR=1 (channel 1).
    All intermediate channels stay O(1) norm across all 144 sites (FP32-safe!).
    """
    terms = conjugate_terms(heisenberg_terms(bonds), gates or [])
    if pinning_h != 0.0:
        pin_terms: list[tuple[float, dict[int, str]]] = []
        for s in range(NSITE):
            x, y = site_coords(s)
            th = 2.0 * math.pi * ((x + y) % 3) / 3.0 + pinning_angle_offset
            cz = -pinning_h * math.cos(th)
            cx = -pinning_h * math.sin(th)
            if abs(cz) > 1e-15:
                pin_terms.append((cz, {s: "Z"}))
            if abs(cx) > 1e-15:
                pin_terms.append((cx, {s: "X"}))
        terms = terms + conjugate_terms(pin_terms, gates or [])

    strings = merge_terms(terms, order, real=True)
    trans, nchan = build_trie(strings, NSITE)

    W: list[np.ndarray] = []
    for k in range(NSITE):
        wL = 1 if k == 0 else nchan[k]
        wR = 1 if k == NSITE - 1 else nchan[k + 1]
        wk = np.zeros((wL, 2, 2, wR), dtype=np.float64)
        for a, b, op, c in trans[k]:
            if k == 0 and a != 0:
                continue
            if k == NSITE - 1:
                if b != 1:
                    continue
                b_idx = 0
            else:
                b_idx = b
            wk[a, :, :, b_idx] += c * OPS_REAL[op]
        W.append(wk)

    if compress_tol > 0.0:
        W = compress_mpo_uppertri(W, tol=compress_tol)
    return W


def compress_mpo_uppertri(W: list[np.ndarray], tol: float = 1e-12) -> list[np.ndarray]:
    """Exact upper-triangular right-to-left + left-to-right SVD compression preserving channels 0,1.

    Every bond k in 1..N-1 keeps channel 0 = I_left, channel 1 = H_left (or I_right),
    compressing ONLY open channels 2..w-1. Rescales by sqrt(2) (the Frobenius norm of 2x2 Pauli
    matrices) and applies diagonal channel balancing so all entries stay strictly O(1) without
    the (sqrt(2))^span exponential blowup across long-range bonds.
    """
    n = len(W)
    W = [w.copy() for w in W]
    s2 = math.sqrt(2.0)

    # Pass 1: Right-to-left SVD on open rows (a >= 2), preserving 2x2 Pauli norm sqrt(2)
    for k in range(n - 1, 0, -1):
        wL, d1, d2, wR = W[k].shape
        n_open = wL - 2
        if n_open <= 0:
            continue
        M = W[k][2:, :, :, :].reshape(n_open, d1 * d2 * wR)
        u, s, vt = np.linalg.svd(M, full_matrices=False)
        keep = int(np.sum(s > tol * max(1.0, float(s[0]))))
        if keep == 0:
            W[k] = W[k][:2, :, :, :].copy()
            W[k - 1] = W[k - 1][:, :, :, :2].copy()
            continue
        us = u[:, :keep] * (s[:keep] / s2)
        wk_new = np.zeros((2 + keep, d1, d2, wR), dtype=np.float64)
        wk_new[:2] = W[k][:2]
        wk_new[2:] = (vt[:keep] * s2).reshape(keep, d1, d2, wR)
        W[k] = wk_new

        wL_prev = W[k - 1].shape[0]
        wprev_new = np.zeros((wL_prev, d1, d2, 2 + keep), dtype=np.float64)
        wprev_new[:, :, :, :2] = W[k - 1][:, :, :, :2]
        wprev_new[:, :, :, 2:] = np.tensordot(W[k - 1][:, :, :, 2:], us, axes=([3], [0]))
        W[k - 1] = wprev_new

    # Pass 2: Left-to-right SVD on open cols (b >= 2), preserving 2x2 Pauli norm sqrt(2)
    for k in range(n - 1):
        wL, d1, d2, wR = W[k].shape
        n_open = wR - 2
        if n_open <= 0:
            continue
        M = W[k][:, :, :, 2:].reshape(wL * d1 * d2, n_open)
        u, s, vt = np.linalg.svd(M, full_matrices=False)
        keep = int(np.sum(s > tol * max(1.0, float(s[0]))))
        if keep == 0:
            W[k] = W[k][:, :, :, :2].copy()
            W[k + 1] = W[k + 1][:2, :, :, :].copy()
            continue
        svt = (s[:keep] / s2)[:, None] * vt[:keep, :]
        wk_new = np.zeros((wL, d1, d2, 2 + keep), dtype=np.float64)
        wk_new[:, :, :, :2] = W[k][:, :, :, :2]
        wk_new[:, :, :, 2:] = (u[:, :keep] * s2).reshape(wL, d1, d2, keep)
        W[k] = wk_new

        wR_next = W[k + 1].shape[3]
        wnext_new = np.zeros((2 + keep, d1, d2, wR_next), dtype=np.float64)
        wnext_new[:2] = W[k + 1][:2]
        wnext_new[2:] = np.tensordot(svt, W[k + 1][2:], axes=([1], [0]))
        W[k + 1] = wnext_new

    # Pass 3: Iterative diagonal gauge balancing on open bonds so channel norms stay O(1)
    for _ in range(4):
        for k in range(n - 1):
            wR = W[k].shape[3]
            if wR <= 2:
                continue
            ln = np.sqrt(np.sum(W[k][:, :, :, 2:] ** 2, axis=(0, 1, 2))) / s2
            rn = np.sqrt(np.sum(W[k + 1][2:, :, :, :] ** 2, axis=(1, 2, 3))) / s2
            g = np.sqrt(np.maximum(rn, 1e-12) / np.maximum(ln, 1e-12))
            W[k][:, :, :, 2:] *= g[None, None, None, :]
            W[k + 1][2:, :, :, :] /= g[:, None, None, None]

    return W


def shift_mpo_energy(W: list[np.ndarray], e_shift: float) -> list[np.ndarray]:
    """Return MPO for (H + e_shift * I) by distributing e_shift / N onto each site's 0->1 diagonal.

    Choosing e_shift ~ -E_GS keeps the accumulated Hamiltonian environments L[1] and R[0] at O(1)
    instead of O(300), cutting FP32 environment drift by ~50-100x.
    """
    if e_shift == 0.0:
        return [w.copy() for w in W]
    n = len(W)
    c = float(e_shift) / n
    out = [w.copy() for w in W]
    for k, wk in enumerate(out):
        b1 = 0 if k == n - 1 else 1
        wk[0, :, :, b1] += c * OPS_REAL["I"]
    return out


def eval_mpo_expectation_f64(As: list[np.ndarray], W: list[np.ndarray]) -> tuple[float, float]:
    """Exact float64 <psi|W|psi>/<psi|psi> and max |Lenv| norm."""
    Lenv = np.ones((1, 1, 1), dtype=np.float64)
    Nenv = np.ones((1, 1), dtype=np.float64)
    max_L = 1.0
    for A, wk in zip(As, W):
        wL, _, _, wR = wk.shape
        _, Dl, Dr = A.shape
        Nnew = A[0].T @ (Nenv @ A[0]) + A[1].T @ (Nenv @ A[1])
        scale = 1.0 / max(float(np.linalg.norm(Nnew)), 1e-300)
        Nenv = Nnew * scale

        T = np.empty((wL, 2, Dl, Dr), dtype=np.float64)
        for a in range(wL):
            T[a, 0] = Lenv[a] @ A[0]
            T[a, 1] = Lenv[a] @ A[1]
        W_L2R = wk.transpose(3, 1, 0, 2).reshape(2 * wR, 2 * wL)
        U = (W_L2R @ T.reshape(2 * wL, Dl * Dr)).reshape(wR, 2 * Dl, Dr)
        Qmat = A.reshape(2 * Dl, Dr)
        Lnew = np.empty((wR, Dr, Dr), dtype=np.float64)
        for b in range(wR):
            Lnew[b] = (Qmat.T @ U[b]) * scale
        Lenv = Lnew
        max_L = max(max_L, float(np.max(np.abs(Lenv))))
    return float(Lenv[0, 0, 0] / Nenv[0, 0]), max_L


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, "/tmp/pc-check-p21")
    import check as official_check

    from lattice import load_bonds, make_orderings, write_clifford

    bonds = load_bonds()
    order = make_orderings(bonds)["diag_xm_snake"]
    rng = np.random.default_rng(42)
    As_check, As_ours = [], []
    dims = [1] + [min(8, 2 ** min(k, NSITE - k)) for k in range(1, NSITE)] + [1]
    for k in range(NSITE):
        a = rng.standard_normal((dims[k], 2, dims[k + 1]))
        # Left-orthonormalize so Lenv norms are exact canonical norms
        if k < NSITE - 1:
            q, _ = np.linalg.qr(a.reshape(dims[k] * 2, dims[k + 1]))
            a = q.reshape(dims[k], 2, q.shape[1])
            dims[k + 1] = q.shape[1]
        else:
            a /= np.linalg.norm(a)
        As_check.append(a)
        As_ours.append(np.ascontiguousarray(a.transpose(1, 0, 2)))

    gates = [
        ("H", (order[0],)),
        ("S", (order[1],)),
        ("CX", (order[0], order[1])),
        ("SQRT_X", (order[10],)),
        ("CZ", (order[10], order[11])),
        ("SWAP", (order[20], order[21])),
        ("Y", (order[30],)),
        ("CX", (order[30], order[31])),
        ("H", (order[70],)),
        ("CX", (order[70], order[71])),
    ]
    for label, g in [("bare", []), ("clifford", gates)]:
        W_raw = build_exact_mpo(bonds, order, gates=g, compress_tol=0.0)
        W_ut = build_exact_mpo(bonds, order, gates=g, compress_tol=1e-12)
        ws_raw = [w.shape[3] for w in W_raw[:-1]]
        ws_ut = [w.shape[3] for w in W_ut[:-1]]
        e_raw, ml_raw = eval_mpo_expectation_f64(As_ours, W_raw)
        e_ut, ml_ut = eval_mpo_expectation_f64(As_ours, W_ut)
        # Also test float32 contraction accuracy!
        As_f32 = [a.astype(np.float32).astype(np.float64) for a in As_ours]
        W_f32 = [w.astype(np.float32).astype(np.float64) for w in W_ut]
        e_f32, _ = eval_mpo_expectation_f64(As_f32, W_f32)
        os.makedirs("scratch/mpo_test_sub", exist_ok=True)
        arr = {"order": np.asarray(order, dtype=np.int64)}
        for k, a in enumerate(As_check):
            arr[f"A{k}"] = a
        np.savez("scratch/mpo_test_sub/mps.npz", **arr)
        cpath = "scratch/mpo_test_sub/clifford.txt"
        if g:
            write_clifford(cpath, g)
        elif os.path.exists(cpath):
            os.remove(cpath)
        _, _, _, _, _, e_chk = official_check.evaluate("scratch/mpo_test_sub", bonds)
        W_sh = shift_mpo_energy(W_ut, 298.5)
        e_sh, _ = eval_mpo_expectation_f64(As_ours, W_sh)
        max_w_abs = max(float(np.max(np.abs(w))) for w in W_ut)
        print(
            f"[{label}] raw maxW={max(ws_raw)} avgW={np.mean(ws_raw):.1f} max|L|={ml_raw:.2f} | "
            f"ut maxW={max(ws_ut)} avgW={np.mean(ws_ut):.1f} max|W|={max_w_abs:.2f} max|L|={ml_ut:.2f} | "
            f"diff_f64={abs(e_ut - e_chk):.2e} diff_sh={abs((e_sh - 298.5) - e_chk):.2e} diff_f32={abs(e_f32 - e_chk):.2e}"
        )
    import shutil

    shutil.rmtree("scratch/mpo_test_sub", ignore_errors=True)
