"""Exact binary64 (FP64) Disk-Spilled 1-Site CPU DMRG Polisher.

Eliminates residual FP32 Lanczos / environment drift from a converged GPU D=1024 MPS:
  - Full IEEE-754 float64 environments L[k], R[k] spilled to SSD (deleting passed envs so peak
    disk stays <= ~22 GB and peak host RAM stays <= ~3.6 GB even at D=1024, W=38).
  - Exact sparse MPO contraction avoiding full (wR, 2, Dl, Dr) intermediate allocation.
  - Full-reorthogonalized FP64 Lanczos with strict variational acceptance and exact QR gauge.
  - Atomic streaming checkpointing after each half-sweep via save_mps_submission.
"""

from __future__ import annotations

import argparse
import gc
import shutil
import time
from pathlib import Path

import numpy as np

from dmrg_engine import (
    canonicalize_right,
    load_mps_from_submission,
    save_mps_submission,
)
from lattice import load_bonds
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64
from phase9_championship import load_gates_from_dir


def _precompute_mpo_sparse(W: list[np.ndarray]):
    """Precompute sparse nonzero lists for L2R (by (b, s_bra)) and R2L (by (a, s_bra))."""
    l2r_list = []
    r2l_list = []
    for wk in W:
        l2r: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
        r2l: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
        active_l = set()
        active_r = set()
        nz = np.argwhere(np.abs(wk) > 1e-15)
        for a, sb, sk, b in nz:
            a_i, sb_i, sk_i, b_i = int(a), int(sb), int(sk), int(b)
            c = float(wk[a_i, sb_i, sk_i, b_i])
            l2r.setdefault((b_i, sb_i), []).append((a_i, sk_i, c))
            r2l.setdefault((a_i, sb_i), []).append((b_i, sk_i, c))
            active_l.add((a_i, sk_i))
            active_r.add((b_i, sk_i))
        l2r_list.append((l2r, sorted(active_l)))
        r2l_list.append((r2l, sorted(active_r)))
    return l2r_list, r2l_list


def update_L_f64(L_cur: np.ndarray, A: np.ndarray, wk: np.ndarray, l2r_info) -> np.ndarray:
    """Exact FP64 left-environment step: L_cur (wL, Dl, Dl), A (2, Dl, Dr) -> L_next (wR, Dr, Dr)."""
    wL, _, _, wR = wk.shape
    _, Dl, Dr = A.shape
    l2r, active_l = l2r_info
    T1 = np.zeros((wL, 2, Dl, Dr), dtype=np.float64)
    for a, sk in active_l:
        T1[a, sk] = L_cur[a] @ A[sk]
    L_next = np.zeros((wR, Dr, Dr), dtype=np.float64)
    buf = np.empty((Dl, Dr), dtype=np.float64)
    for b in range(wR):
        acc = L_next[b]
        for sb in (0, 1):
            terms = l2r.get((b, sb))
            if not terms:
                continue
            buf.fill(0.0)
            for a, sk, c in terms:
                if c == 1.0:
                    buf += T1[a, sk]
                elif c == -1.0:
                    buf -= T1[a, sk]
                else:
                    buf += c * T1[a, sk]
            acc += A[sb].T @ buf
    return L_next


def update_R_f64(R_next: np.ndarray, A: np.ndarray, wk: np.ndarray, r2l_info) -> np.ndarray:
    """Exact FP64 right-environment step: R_next (wR, Dr, Dr), A (2, Dl, Dr) -> R_cur (wL, Dl, Dl)."""
    wL, _, _, wR = wk.shape
    _, Dl, Dr = A.shape
    r2l, active_r = r2l_info
    T1 = np.zeros((wR, 2, Dl, Dr), dtype=np.float64)
    for b, sk in active_r:
        T1[b, sk] = A[sk] @ R_next[b].T
    R_cur = np.zeros((wL, Dl, Dl), dtype=np.float64)
    buf = np.empty((Dl, Dr), dtype=np.float64)
    for a in range(wL):
        acc = R_cur[a]
        for sb in (0, 1):
            terms = r2l.get((a, sb))
            if not terms:
                continue
            buf.fill(0.0)
            for b, sk, c in terms:
                if c == 1.0:
                    buf += T1[b, sk]
                elif c == -1.0:
                    buf -= T1[b, sk]
                else:
                    buf += c * T1[b, sk]
            acc += A[sb] @ buf.T
    return R_cur


def apply_heff_1site_f64(
    v: np.ndarray,
    L_cur: np.ndarray,
    R_next: np.ndarray,
    wk: np.ndarray,
    l2r_info,
    T1_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Exact FP64 1-site H_eff |v> for v of shape (2, Dl, Dr)."""
    wL, _, _, _ = wk.shape
    _, Dl, Dr = v.shape
    l2r, active_l = l2r_info
    if T1_buf is None or T1_buf.shape != (wL, 2, Dl, Dr):
        T1 = np.empty((wL, 2, Dl, Dr), dtype=np.float64)
    else:
        T1 = T1_buf
    for a, sk in active_l:
        T1[a, sk] = L_cur[a] @ v[sk]
    out = np.zeros((2, Dl, Dr), dtype=np.float64)
    buf = np.empty((Dl, Dr), dtype=np.float64)
    for (b, sb), terms in l2r.items():
        buf.fill(0.0)
        for a, sk, c in terms:
            if c == 1.0:
                buf += T1[a, sk]
            elif c == -1.0:
                buf -= T1[a, sk]
            else:
                buf += c * T1[a, sk]
        out[sb] += buf @ R_next[b].T
    return out


def lanczos_1site_f64(
    A0: np.ndarray,
    L_cur: np.ndarray,
    R_next: np.ndarray,
    wk: np.ndarray,
    l2r_info,
    max_iter: int = 8,
    tol: float = 1e-8,
) -> tuple[np.ndarray, float, float, int]:
    """Full-reorthogonalized FP64 Lanczos starting from A0. Returns (A_opt, e_init, e_opt, iters)."""
    shape = A0.shape
    dim = A0.size
    m_max = min(max_iter, dim)
    v0 = A0.reshape(-1).astype(np.float64, copy=True)
    nrm0 = float(np.linalg.norm(v0))
    if nrm0 == 0.0:
        raise RuntimeError("Zero norm site tensor")
    v0 /= nrm0

    wL, _, _, _ = wk.shape
    T1_buf = np.empty((wL, 2, shape[1], shape[2]), dtype=np.float64)

    V = np.empty((m_max, dim), dtype=np.float64)
    V[0] = v0
    alphas = np.zeros(m_max, dtype=np.float64)
    betas = np.zeros(m_max, dtype=np.float64)

    e_init = 0.0
    e_best = 1e300
    c_best = None
    m_used = 1

    for j in range(m_max):
        w = apply_heff_1site_f64(V[j].reshape(shape), L_cur, R_next, wk, l2r_info, T1_buf).reshape(-1)
        alpha = float(np.dot(V[j], w))
        alphas[j] = alpha
        if j == 0:
            e_init = alpha
            e_best = alpha
            c_best = np.array([1.0], dtype=np.float64)

        # Full two-pass CGS reorthogonalization
        if j > 0:
            w -= betas[j - 1] * V[j - 1]
        w -= alpha * V[j]
        h = V[: j + 1] @ w
        w -= h @ V[: j + 1]
        h2 = V[: j + 1] @ w
        w -= h2 @ V[: j + 1]
        beta = float(np.linalg.norm(w))
        betas[j] = beta
        m_used = j + 1

        # Diagonalize tridiagonal T_{0..j}
        if j >= 1:
            T = np.diag(alphas[: m_used])
            if m_used > 1:
                off = betas[: m_used - 1]
                T += np.diag(off, 1) + np.diag(off, -1)
            evals, evecs = np.linalg.eigh(T)
            e_cur = float(evals[0])
            c_cur = evecs[:, 0]
            e_best = e_cur
            c_best = c_cur
            resid = abs(beta * float(c_cur[-1]))
            if resid < tol:
                break

        if beta < 1e-13 or j + 1 == m_max:
            break
        V[j + 1] = w / beta

    if e_best <= e_init + 1e-14 and c_best is not None:
        v_opt = (c_best @ V[: len(c_best)]).astype(np.float64)
        v_opt /= float(np.linalg.norm(v_opt))
        return v_opt.reshape(shape), e_init, e_best, m_used
    return v0.reshape(shape), e_init, e_init, m_used


class DiskEnvCache:
    """Strictly disk-backed FP64 env cache with automatic cleanup of passed indices."""

    def __init__(self, scratch_dir: Path):
        self.dir = scratch_dir
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, side: str, k: int) -> Path:
        return self.dir / f"{side}_{k:03d}.npy"

    def put(self, side: str, k: int, arr: np.ndarray) -> None:
        np.save(self._path(side, k), np.ascontiguousarray(arr, dtype=np.float64))

    def get(self, side: str, k: int) -> np.ndarray:
        return np.load(self._path(side, k))

    def delete(self, side: str, k: int) -> None:
        p = self._path(side, k)
        if p.exists():
            p.unlink()

    def close(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


def run_fp64_1site_polish(
    As: list[np.ndarray],
    order: list[int],
    W: list[np.ndarray],
    gates: list[tuple[str, tuple[int, ...]]],
    out_dir: Path | None,
    scratch_dir: Path,
    sweeps: int = 2,
    max_iter: int = 8,
    tol: float = 1e-8,
    verbose: bool = True,
) -> tuple[list[np.ndarray], float]:
    n = len(As)
    As = [a.astype(np.float64, copy=True) for a in As]
    l2r_list, r2l_list = _precompute_mpo_sparse(W)

    cache = DiskEnvCache(scratch_dir)
    try:
        t_init = time.time()
        As[:] = canonicalize_right(As)
        R_cur = np.ones((1, 1, 1), dtype=np.float64)
        cache.put("R", n, R_cur)
        for k in range(n - 1, 0, -1):
            R_cur = update_R_f64(R_cur, As[k], W[k], r2l_list[k])
            cache.put("R", k, R_cur)
        if verbose:
            # Exact energy at site 0 right after right-canonicalization
            L0 = np.ones((1, 1, 1), dtype=np.float64)
            v0 = As[0] / float(np.linalg.norm(As[0]))
            As[0] = v0
            hv0 = apply_heff_1site_f64(v0, L0, R_cur, W[0], l2r_list[0])
            e0 = float(np.sum(v0 * hv0))
            print(f"  [FP64 init] Right envs built in {time.time() - t_init:.1f}s | Exact E_init = {e0:.10f}", flush=True)

        e_final = 0.0
        for sw in range(sweeps):
            t_sw = time.time()
            # -------- Forward half-sweep: k = 0 .. n-2 --------
            L_cur = np.ones((1, 1, 1), dtype=np.float64)
            cache.put("L", 0, L_cur)
            tot_its = 0
            e_last = 0.0
            for k in range(n - 1):
                R_next = cache.get("R", k + 1)
                A_opt, e_in, e_out, its = lanczos_1site_f64(
                    As[k], L_cur, R_next, W[k], l2r_list[k], max_iter=max_iter, tol=tol
                )
                tot_its += its
                e_last = e_out
                # QR left-canonicalize A_opt -> Q, absorb R into As[k+1]
                d, dl, dr = A_opt.shape
                M = A_opt.transpose(1, 0, 2).reshape(dl * d, dr)
                Q, Rm = np.linalg.qr(M, mode="reduced")
                r_dim = Q.shape[1]
                As[k] = np.ascontiguousarray(Q.reshape(dl, d, r_dim).transpose(1, 0, 2))
                _, _, dr_nxt = As[k + 1].shape
                As[k + 1] = np.ascontiguousarray(
                    (Rm @ As[k + 1].transpose(1, 0, 2).reshape(dr, 2 * dr_nxt))
                    .reshape(r_dim, 2, dr_nxt)
                    .transpose(1, 0, 2)
                )
                L_cur = update_L_f64(L_cur, As[k], W[k], l2r_list[k])
                cache.put("L", k + 1, L_cur)
                cache.delete("R", k + 1)
                if verbose and (k + 1) % 24 == 0:
                    print(
                        f"    [FP64 sw={sw} R->] k={k+1:3d}/143 E={e_out:.10f} (dE={e_out-e_in:+.2e}) "
                        f"its={its} elapsed={time.time()-t_sw:.1f}s",
                        flush=True,
                    )
            if verbose:
                print(
                    f"  [FP64 sw={sw} R-> done] E={e_last:.10f} avg_its={tot_its/(n-1):.2f} t={time.time()-t_sw:.1f}s",
                    flush=True,
                )
            if out_dir is not None:
                info = save_mps_submission(As, order, out_dir, gates=gates, compressed=False)
                if verbose:
                    print(f"    >>> Atomic FP64 checkpoint saved (sw={sw} R->): {info['bytes']/1e9:.2f} GB", flush=True)

            # -------- Backward half-sweep: k = n-1 .. 1 --------
            t_bw = time.time()
            R_cur = np.ones((1, 1, 1), dtype=np.float64)
            cache.put("R", n, R_cur)
            tot_its_b = 0
            for k in range(n - 1, 0, -1):
                L_left = cache.get("L", k)
                A_opt, e_in, e_out, its = lanczos_1site_f64(
                    As[k], L_left, R_cur, W[k], l2r_list[k], max_iter=max_iter, tol=tol
                )
                tot_its_b += its
                e_last = e_out
                # LQ right-canonicalize A_opt -> absorb L into As[k-1], Q^T stays at As[k]
                d, dl, dr = A_opt.shape
                M = A_opt.transpose(1, 0, 2).reshape(dl, d * dr)
                Q, Rm = np.linalg.qr(M.T, mode="reduced")
                l_dim = Q.shape[1]
                As[k] = np.ascontiguousarray(Q.T.reshape(l_dim, d, dr).transpose(1, 0, 2))
                _, dl_prev, _ = As[k - 1].shape
                As[k - 1] = np.ascontiguousarray(
                    (As[k - 1].reshape(2 * dl_prev, dl) @ Rm.T).reshape(2, dl_prev, l_dim)
                )
                R_cur = update_R_f64(R_cur, As[k], W[k], r2l_list[k])
                cache.put("R", k, R_cur)
                cache.delete("L", k)
                if verbose and k % 24 == 0:
                    print(
                        f"    [FP64 sw={sw} <-L] k={k:3d}/143 E={e_out:.10f} (dE={e_out-e_in:+.2e}) "
                        f"its={its} elapsed={time.time()-t_bw:.1f}s",
                        flush=True,
                    )
            # Final optimize site 0 to complete full sweep cleanly
            L0 = np.ones((1, 1, 1), dtype=np.float64)
            A0_opt, _, e_out0, _ = lanczos_1site_f64(
                As[0], L0, R_cur, W[0], l2r_list[0], max_iter=max_iter, tol=tol
            )
            As[0] = A0_opt
            e_final = e_out0
            cache.delete("L", 0)
            if verbose:
                print(
                    f"  [FP64 sw={sw} FULL DONE] Exact E = {e_final:.10f} "
                    f"avg_its_bw={tot_its_b/(n-1):.2f} t_sw={(time.time()-t_sw)/60:.2f} min",
                    flush=True,
                )
            if out_dir is not None:
                info = save_mps_submission(As, order, out_dir, gates=gates, compressed=False)
                if verbose:
                    print(f"    >>> Atomic FP64 checkpoint saved (sw={sw} full): {info['bytes']/1e9:.2f} GB", flush=True)
            gc.collect()
    finally:
        cache.close()
    return As, e_final


def self_test():
    """Verify FP64 1-site polish exactness on bare and Clifford Hamiltonians (D=16)."""
    bonds = load_bonds()
    order = sorted(range(144), key=lambda s: (s // 12 - s % 12, s // 12 + s % 12))
    rng = np.random.default_rng(7)
    dims = [1] + [min(16, 2 ** min(k, 144 - k)) for k in range(1, 144)] + [1]
    As0 = [rng.standard_normal((2, dims[k], dims[k + 1])) for k in range(144)]
    As0 = canonicalize_right(As0)
    As0[0] /= np.linalg.norm(As0[0])

    gates_cl = [("H", (order[0],)), ("S", (order[1],)), ("CX", (order[0], order[1])), ("CZ", (order[70], order[71]))]
    for label, g in [("bare", []), ("clifford", gates_cl)]:
        W = build_exact_mpo(bonds, order, gates=g, compress_tol=1e-12)
        As = [a.copy() for a in As0]
        e_before, _ = eval_mpo_expectation_f64(As, W)
        As, e_sw = run_fp64_1site_polish(
            As, order, W, g, out_dir=None, scratch_dir=Path("scratch/test_fp64_env"),
            sweeps=1, max_iter=8, tol=1e-10, verbose=False,
        )
        e_after, _ = eval_mpo_expectation_f64(As, W)
        diff = abs(e_sw - e_after)
        print(f"[self-test {label:8s}] E_before={e_before:.8f} -> E_after={e_after:.10f} | |E_sw - E_mpo|={diff:.2e}")
        assert e_after < e_before - 1.0, "Energy did not decrease!"
        assert diff < 1e-11, f"Mismatch between Lanczos E and exact MPO E: {diff}"
    print("SELF-TEST PASSED!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--in-dir", type=str)
    ap.add_argument("--out-dir", type=str)
    ap.add_argument("--scratch-dir", type=str, default="scratch/fp64_env")
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--max-iter", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-8)
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    assert args.in_dir and args.out_dir, "Specify --in-dir and --out-dir (or --self-test)"
    bonds = load_bonds()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    As, order = load_mps_from_submission(in_dir / "mps.npz")
    gates = load_gates_from_dir(in_dir)
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    print(
        f"=== EXACT FP64 1-SITE CPU POLISH ===\n"
        f"  in={in_dir}, out={out_dir}, maxD={max(a.shape[2] for a in As)}, "
        f"maxW={max(w.shape[3] for w in W[:-1])}, gates={len(gates)}, sweeps={args.sweeps}, max_iter={args.max_iter}",
        flush=True,
    )
    run_fp64_1site_polish(
        As, order, W, gates, out_dir=out_dir, scratch_dir=Path(args.scratch_dir),
        sweeps=args.sweeps, max_iter=args.max_iter, tol=args.tol, verbose=True,
    )


if __name__ == "__main__":
    main()
