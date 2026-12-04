"""Python driver for the CUDA/cuBLAS dense real DMRG engine (libgpu_dmrg.so).

Supports:
  - 2-site DMRG and 1-site DMRG3S (White density-matrix subspace expansion)
  - 120-degree coplanar XZ initialization + optional decaying pinning field
  - Hybrid RAM / disk-backed environment cache (bounded host RAM even at D=1024)
  - Direct export to check.py submission/mps.npz (+ optional clifford.txt)
"""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from lattice import site_coords, write_clifford
from mpo_builder import shift_mpo_energy

LIB_PATH = Path(__file__).resolve().parent / "libgpu_dmrg.so"


class _GpuLib:
    def __init__(self, path: Path = LIB_PATH):
        self.lib = ctypes.CDLL(str(path))
        f32p = ctypes.POINTER(ctypes.c_float)
        f64p = ctypes.POINTER(ctypes.c_double)
        i32p = ctypes.POINTER(ctypes.c_int)

        self.lib.dmrg_init.argtypes = [ctypes.c_int] * 5
        self.lib.dmrg_free.argtypes = []
        self.lib.dmrg_load_L.argtypes = [ctypes.c_int, ctypes.c_int, f32p]
        self.lib.dmrg_load_R.argtypes = [ctypes.c_int, ctypes.c_int, f32p]
        self.lib.dmrg_load_W1.argtypes = [ctypes.c_int, ctypes.c_int, f32p, f32p]
        self.lib.dmrg_load_W2.argtypes = [ctypes.c_int, ctypes.c_int, f32p, f32p]
        self.lib.dmrg_lanczos_1site.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, f32p, f64p, i32p,
        ]
        self.lib.dmrg_lanczos_2site.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, f32p, f64p, i32p,
        ]
        self.lib.dmrg_update_L.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32p, f32p,
        ]
        self.lib.dmrg_update_R.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32p, f32p,
        ]
        self.lib.dmrg_gram_1site.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, f32p, f32p,
        ]
        self.lib.dmrg_gram_2site.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, f32p, f32p,
        ]
        self.lib.dmrg_eigh_device_G.argtypes = [ctypes.c_int, ctypes.c_int, f32p, f32p]
        self.lib.dmrg_eigh_device_G.restype = ctypes.c_int
        self.lib.dmrg_gemm_f32.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            f32p, f32p, f32p,
        ]
        self.lib.dmrg_gemm_f64.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            f64p, f64p, f64p,
        ]
        self.lib.dmrg_gram_1site_f64.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, f32p, f64p,
        ]
        self.lib.dmrg_gram_2site_f64.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, f32p, f64p,
        ]
        self.lib.dmrg_eigh_device_Gd.argtypes = [ctypes.c_int, ctypes.c_int, f64p, f64p]
        self.lib.dmrg_eigh_device_Gd.restype = ctypes.c_int


_GPU_LIB: _GpuLib | None = None


def get_gpu_lib() -> _GpuLib:
    global _GPU_LIB
    if _GPU_LIB is None:
        _GPU_LIB = _GpuLib()
    return _GPU_LIB


def _ptr_f32(arr: np.ndarray):
    assert arr.dtype == np.float32 and arr.flags["C_CONTIGUOUS"]
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _ptr_f64(arr: np.ndarray):
    assert arr.dtype == np.float64 and arr.flags["C_CONTIGUOUS"]
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class EnvStore:
    """Stores L[0..N] or R[0..N] float32 arrays in RAM up to a byte budget, spilling to disk."""

    def __init__(self, n_sites: int, scratch_dir: Path | str | None = None, max_ram_bytes: int = 4_500_000_000):
        self.n = n_sites
        self.max_ram = max_ram_bytes
        self.scratch = Path(scratch_dir) if scratch_dir else None
        if self.scratch:
            self.scratch.mkdir(parents=True, exist_ok=True)
        self._mem: dict[tuple[str, int], np.ndarray] = {}
        self._disk: dict[tuple[str, int], tuple[Path, tuple[int, ...]]] = {}
        self._bytes = 0

    def _evict_if_needed(self, needed: int, protect: set[tuple[str, int]]):
        if self.scratch is None:
            return
        while self._bytes + needed > self.max_ram and self._mem:
            # Evict the entry furthest from protected indices
            cand = None
            for k in list(self._mem.keys()):
                if k not in protect:
                    cand = k
                    break
            if cand is None:
                break
            arr = self._mem.pop(cand)
            self._bytes -= arr.nbytes
            p = self.scratch / f"env_{cand[0]}_{cand[1]}.bin"
            arr.tofile(p)
            self._disk[cand] = (p, arr.shape)

    def put(self, side: str, idx: int, arr: np.ndarray, protect_idx: int | None = None):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        key = (side, idx)
        if key in self._mem:
            self._bytes -= self._mem[key].nbytes
            del self._mem[key]
        if key in self._disk:
            p, _ = self._disk.pop(key)
            if p.exists():
                p.unlink()
        protect = {key}
        if protect_idx is not None:
            protect.add(("L", protect_idx))
            protect.add(("R", protect_idx))
        self._evict_if_needed(arr.nbytes, protect)
        self._mem[key] = arr
        self._bytes += arr.nbytes

    def get(self, side: str, idx: int) -> np.ndarray:
        key = (side, idx)
        if key in self._mem:
            return self._mem[key]
        p, shape = self._disk[key]
        return np.fromfile(p, dtype=np.float32).reshape(shape)

    def drop(self, side: str, idx: int):
        key = (side, idx)
        if key in self._mem:
            self._bytes -= self._mem[key].nbytes
            del self._mem[key]
        if key in self._disk:
            p, _ = self._disk.pop(key)
            if p.exists():
                p.unlink()

    def clear(self):
        self._mem.clear()
        self._bytes = 0
        for p, _ in self._disk.values():
            if p.exists():
                p.unlink()
        self._disk.clear()


def make_120_deg_mps(
    order: list[int],
    d_init: int = 8,
    angle_offset: float = 0.0,
    noise_amp: float = 0.05,
    seed: int = 42,
) -> list[np.ndarray]:
    """Create a real MPS centered on the classical 120-degree coplanar XZ state (+ small noise)."""
    rng = np.random.default_rng(seed)
    n = len(order)
    As: list[np.ndarray] = []
    dims = [1] + [min(d_init, 2 ** min(k, n - k)) for k in range(1, n)] + [1]
    for k, s in enumerate(order):
        x, y = site_coords(s)
        th = 2.0 * math.pi * ((x + y) % 3) / 3.0 + angle_offset
        # Spin eigenstate along (sin(th), 0, cos(th)) in check.py basis (0=up, 1=down):
        # |th> = cos(th/2)|0> + sin(th/2)|1>
        v0, v1 = math.cos(0.5 * th), math.sin(0.5 * th)
        dl, dr = dims[k], dims[k + 1]
        A = rng.standard_normal((2, dl, dr)) * noise_amp / math.sqrt(max(dl, dr))
        A[0, 0, 0] += v0
        A[1, 0, 0] += v1
        As.append(A.astype(np.float64))
    return canonicalize_right(As)


def make_random_mps(n_sites: int, d_init: int = 8, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    dims = [1] + [min(d_init, 2 ** min(k, n_sites - k)) for k in range(1, n_sites)] + [1]
    As = [rng.standard_normal((2, dims[k], dims[k + 1])).astype(np.float64) for k in range(n_sites)]
    return canonicalize_right(As)


def canonicalize_right(As: list[np.ndarray]) -> list[np.ndarray]:
    """Put MPS As[k] (shape (2, Dl, Dr)) into exact right-canonical form (center at site 0)."""
    n = len(As)
    out = [a.astype(np.float64, copy=True) for a in As]
    for k in range(n - 1, 0, -1):
        _, dl, dr = out[k].shape
        # Reshape (2, dl, dr) -> (dl, 2*dr)
        mat = out[k].transpose(1, 0, 2).reshape(dl, 2 * dr)
        # QR of mat^T (2*dr, dl) -> Q (2*dr, r), R (r, dl) => mat = R^T @ Q^T
        q, r = np.linalg.qr(mat.T, mode="reduced")
        new_d = q.shape[1]
        out[k] = np.ascontiguousarray(q.T.reshape(new_d, 2, dr).transpose(1, 0, 2))
        rt = r.T  # (dl, new_d)
        # Absorb rt into out[k-1] of shape (2, dl_prev, dl) via BLAS GEMM
        _, dl_prev, _ = out[k - 1].shape
        out[k - 1] = np.ascontiguousarray(
            (out[k - 1].reshape(2 * dl_prev, dl) @ rt).reshape(2, dl_prev, new_d)
        )
        nrm = float(np.linalg.norm(out[k - 1]))
        if nrm > 0:
            out[k - 1] /= nrm
    nrm0 = float(np.linalg.norm(out[0]))
    if nrm0 > 0:
        out[0] /= nrm0
    return out


def canonicalize_left(As: list[np.ndarray]) -> list[np.ndarray]:
    """Put MPS As[k] (shape (2, Dl, Dr)) into exact left-canonical form (center at site N-1)."""
    n = len(As)
    out = [a.astype(np.float64, copy=True) for a in As]
    for k in range(n - 1):
        _, dl, dr = out[k].shape
        mat = out[k].reshape(2 * dl, dr)
        q, r = np.linalg.qr(mat, mode="reduced")
        new_d = q.shape[1]
        out[k] = np.ascontiguousarray(q.reshape(2, dl, new_d))
        _, _, dr_nxt = out[k + 1].shape
        nxt = (r @ out[k + 1].transpose(1, 0, 2).reshape(dr, 2 * dr_nxt)).reshape(new_d, 2, dr_nxt)
        out[k + 1] = np.ascontiguousarray(nxt.transpose(1, 0, 2))
        nrm = float(np.linalg.norm(out[k + 1]))
        if nrm > 0:
            out[k + 1] /= nrm
    nrm_last = float(np.linalg.norm(out[-1]))
    if nrm_last > 0:
        out[-1] /= nrm_last
    return out


def save_mps_submission(
    As: list[np.ndarray],
    order: list[int],
    out_dir: Path | str,
    gates: list[tuple[str, tuple[int, ...]]] | None = None,
    compressed: bool = True,
) -> dict:
    """Stream dense float64 MPS As[k] (shape (2, Dl, Dr)) atomically to check.py submission/mps.npz.

    Streams one tensor at a time (~16 MB peak extra RAM at D=1024) to a temporary file and atomically
    replaces mps.npz so prior checkpoints can never be corrupted on crash/OOM.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "mps.npz"
    tmp_path = out_dir / "mps.npz.tmp"
    compression = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    dims = [1]
    try:
        with zipfile.ZipFile(tmp_path, mode="w", compression=compression, allowZip64=True) as zf:
            with zf.open("order.npy", mode="w", force_zip64=True) as f:
                np.lib.format.write_array(
                    f, np.asarray(order, dtype=np.int64), version=(1, 0), allow_pickle=False
                )
            for k, a in enumerate(As):
                # check.py expects shape (Dl, 2, Dr) float64
                ak = np.ascontiguousarray(a.transpose(1, 0, 2), dtype=np.float64)
                dims.append(ak.shape[2])
                with zf.open(f"A{k}.npy", mode="w", force_zip64=True) as f:
                    np.lib.format.write_array(f, ak, version=(1, 0), allow_pickle=False)
                del ak
        os.replace(tmp_path, npz_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    cliff_path = out_dir / "clifford.txt"
    if gates:
        write_clifford(cliff_path, gates)
    elif cliff_path.exists():
        cliff_path.unlink()
    return {"format": "dense", "max_bond_dim": max(dims), "dims": dims, "bytes": npz_path.stat().st_size}


def load_mps_from_submission(npz_path: Path | str) -> tuple[list[np.ndarray], list[int]]:
    """Load dense MPS back into As[k] (2, Dl, Dr) and order."""
    with np.load(npz_path) as data:
        order = data["order"].astype(np.int64).tolist()
        n = len(order)
        As = [np.ascontiguousarray(data[f"A{k}"].transpose(1, 0, 2), dtype=np.float64) for k in range(n)]
    return As, order


class GpuDmrgSolver:
    """CUDA-accelerated dense real DMRG solver (2-site and 1-site DMRG3S)."""

    def __init__(
        self,
        W: list[np.ndarray],
        max_D: int,
        scratch_dir: Path | str | None = None,
        max_krylov: int = 24,
        allow_twosite: bool = True,
        use_tf32: bool = False,
        max_ram_gb: float = 4.5,
        fp64_gram: bool = True,
        energy_shift: float = 0.0,
    ):
        self.n = len(W)
        self.energy_shift = float(energy_shift)
        W_eff = shift_mpo_energy(W, self.energy_shift) if self.energy_shift != 0.0 else W
        self.W = W_eff
        self.max_D = max_D
        self.allow_twosite = allow_twosite
        self.fp64_gram = fp64_gram
        self.max_W = max(max(w.shape[0], w.shape[3]) for w in W_eff)
        self.W_L2R = [
            np.ascontiguousarray(w.transpose(3, 1, 0, 2).reshape(2 * w.shape[3], 2 * w.shape[0]), dtype=np.float32)
            for w in W_eff
        ]
        self.W_R2L = [
            np.ascontiguousarray(w.transpose(0, 1, 3, 2).reshape(2 * w.shape[0], 2 * w.shape[3]), dtype=np.float32)
            for w in W_eff
        ]
        self.gpu = get_gpu_lib()
        self.gpu.lib.dmrg_init(max_D, self.max_W, max_krylov, 1 if allow_twosite else 0, 1 if use_tf32 else 0)
        self.envs = EnvStore(self.n, scratch_dir=scratch_dir, max_ram_bytes=int(max_ram_gb * 1e9))
        self.bond_entropies = np.zeros(self.n - 1, dtype=np.float64)

    def close(self):
        self.envs.clear()
        self.gpu.lib.dmrg_free()

    def _build_right_envs(self, As: list[np.ndarray]):
        """Build R[N] down to R[1] assuming As is right-canonical (center at 0)."""
        self.envs.clear()
        L0 = np.ones((1, 1, 1), dtype=np.float32)
        RN = np.ones((1, 1, 1), dtype=np.float32)
        self.envs.put("L", 0, L0)
        self.envs.put("R", self.n, RN)
        for k in range(self.n - 1, 0, -1):
            wL, _, _, wR = self.W[k].shape
            _, dl, dr = As[k].shape
            R_next = self.envs.get("R", k + 1)
            self.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(R_next))
            self.gpu.lib.dmrg_load_W1(wL, wR, _ptr_f32(self.W_L2R[k]), _ptr_f32(self.W_R2L[k]))
            Q = np.ascontiguousarray(As[k], dtype=np.float32)
            R_cur = np.empty((wL, dl, dl), dtype=np.float32)
            self.gpu.lib.dmrg_update_R(wL, wR, dl, dr, _ptr_f32(Q), _ptr_f32(R_cur))
            if wL > 1:
                R_cur[1] = np.eye(dl, dtype=np.float32)
            self.envs.put("R", k, R_cur, protect_idx=k)

    def _matmul(self, A: np.ndarray, B: np.ndarray, transA: bool = False, transB: bool = False) -> np.ndarray:
        """Fast GPU GEMM when large (FP64 via cublasDgemm when fp64_gram=True, FP32 otherwise), CPU FP64 when small."""
        M = A.shape[1] if transA else A.shape[0]
        K = A.shape[0] if transA else A.shape[1]
        N = B.shape[0] if transB else B.shape[1]
        cap = 4 * self.max_D * self.max_D
        if M * N * K >= 4_000_000 and max(M * K, K * N, M * N) <= cap:
            if self.fp64_gram and self.max_W >= 4:
                Ad = np.ascontiguousarray(A, dtype=np.float64)
                Bd = np.ascontiguousarray(B, dtype=np.float64)
                Cd = np.empty((M, N), dtype=np.float64)
                self.gpu.lib.dmrg_gemm_f64(M, N, K, int(transA), int(transB), _ptr_f64(Ad), _ptr_f64(Bd), _ptr_f64(Cd))
                return Cd
            Af = np.ascontiguousarray(A, dtype=np.float32)
            Bf = np.ascontiguousarray(B, dtype=np.float32)
            Cf = np.empty((M, N), dtype=np.float32)
            self.gpu.lib.dmrg_gemm_f32(M, N, K, int(transA), int(transB), _ptr_f32(Af), _ptr_f32(Bf), _ptr_f32(Cf))
            return Cf.astype(np.float64)
        Am = A.T if transA else A
        Bm = B.T if transB else B
        return Am @ Bm

    def _split_device_G(self, dim: int, d_cap: int, cutoff: float = 1e-12) -> tuple[np.ndarray, float, float]:
        """Diagonalize symmetric (dim x dim) Gram matrix on GPU via cusolverDnDsyevd (or Ssyevd)."""
        k_req = min(d_cap, dim)
        if self.fp64_gram:
            evals_asc = np.empty(dim, dtype=np.float64)
            Ut_top = np.empty((k_req, dim), dtype=np.float64)
            info = self.gpu.lib.dmrg_eigh_device_Gd(dim, k_req, _ptr_f64(evals_asc), _ptr_f64(Ut_top))
            if info != 0:
                raise RuntimeError(f"cusolverDnDsyevd failed with devinfo={info} for dim={dim}")
            evals = evals_asc[::-1]
        else:
            evals_asc_f = np.empty(dim, dtype=np.float32)
            Ut_top_f = np.empty((k_req, dim), dtype=np.float32)
            info = self.gpu.lib.dmrg_eigh_device_G(dim, k_req, _ptr_f32(evals_asc_f), _ptr_f32(Ut_top_f))
            if info != 0:
                raise RuntimeError(f"cusolverDnSsyevd failed with devinfo={info} for dim={dim}")
            evals = evals_asc_f[::-1].astype(np.float64)
            Ut_top = Ut_top_f
        pos = np.maximum(evals, 0.0)
        tot = float(np.sum(pos))
        keep = k_req
        if cutoff > 0.0 and tot > 0.0:
            above = int(np.sum(pos > cutoff * tot))
            keep = max(1, min(keep, above))
        trunc = float(np.sum(pos[keep:])) / max(tot, 1e-30)
        p = pos[:keep]
        ps = float(np.sum(p))
        if ps > 0.0:
            p = p / ps
            p = p[p > 1e-15]
            svn = float(-np.sum(p * np.log(p)))
        else:
            svn = 0.0
        # Ut_top rows correspond to evals_asc[dim-k_req .. dim-1]; reverse to descending order
        U = np.ascontiguousarray(Ut_top[::-1][:keep].T, dtype=np.float64)
        return U, trunc, svn

    def _split_eigh(self, G_f32: np.ndarray, d_cap: int, cutoff: float = 1e-12) -> tuple[np.ndarray, float, float]:
        """Exact FP64 symmetric eigendecomposition of Gram matrix G; returns (U_keep, trunc_err, S_vN)."""
        G = G_f32.astype(np.float64)
        G = 0.5 * (G + G.T)
        evals, evecs = eigh(G)
        # Sort descending
        evals = evals[::-1]
        evecs = evecs[:, ::-1]
        pos = np.maximum(evals, 0.0)
        tot = float(np.sum(pos))
        keep = min(d_cap, len(evals))
        if cutoff > 0.0 and tot > 0.0:
            # Never drop below 1 state
            above = int(np.sum(pos > cutoff * tot))
            keep = max(1, min(keep, above))
        trunc = float(np.sum(pos[keep:])) / max(tot, 1e-30)
        p = pos[:keep]
        ps = float(np.sum(p))
        if ps > 0.0:
            p = p / ps
            p = p[p > 1e-15]
            svn = float(-np.sum(p * np.log(p)))
        else:
            svn = 0.0
        return np.ascontiguousarray(evecs[:, :keep], dtype=np.float64), trunc, svn

    def sweep_2site(
        self,
        As: list[np.ndarray],
        d_bond: int,
        noise: float = 0.0,
        max_iter: int = 16,
        tol: float = 1e-6,
        cutoff: float = 1e-12,
        init_envs: bool = False,
        site_hook: Callable | None = None,
    ) -> dict:
        """One full left-to-right + right-to-left 2-site DMRG sweep.

        Assumes As is right-canonical (center at 0) on entry; returns right-canonical (center at 0).
        """
        assert self.allow_twosite, "Solver initialized with allow_twosite=False"
        assert d_bond <= self.max_D
        t0 = time.time()
        if init_envs:
            As[:] = canonicalize_right(As)
            self._build_right_envs(As)

        max_trunc = 0.0
        tot_iters = 0
        e_min = 1e30
        e_last = 0.0

        # Forward sweep: k = 0 .. N-2
        for k in range(self.n - 1):
            wL, _, _, wM = self.W[k].shape
            _, _, _, wR = self.W[k + 1].shape
            _, dl, dm = As[k].shape
            _, _, dr = As[k + 1].shape

            L_k = self.envs.get("L", k)
            R_kp2 = self.envs.get("R", k + 2)
            self.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(L_k))
            self.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(R_kp2))
            self.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(self.W_L2R[k]), _ptr_f32(self.W_R2L[k]))
            self.gpu.lib.dmrg_load_W2(wM, wR, _ptr_f32(self.W_L2R[k + 1]), _ptr_f32(self.W_R2L[k + 1]))

            # Form initial 2-site Theta[s1, s2, l, r] via GPU/BLAS GEMM
            th_mat = self._matmul(As[k].reshape(2 * dl, dm), As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr))
            Theta_f32 = np.ascontiguousarray(th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3), dtype=np.float32)

            e_c = ctypes.c_double(0.0)
            it_c = ctypes.c_int(0)
            self.gpu.lib.dmrg_lanczos_2site(
                wL, wM, wR, dl, dr, max_iter, tol, _ptr_f32(Theta_f32), ctypes.byref(e_c), ctypes.byref(it_c)
            )
            e_last = e_c.value
            e_min = min(e_min, e_last)
            tot_iters += it_c.value

            if site_hook is not None:
                Theta_f32 = site_hook(k, "R", Theta_f32, e_last)

            # Gram matrix G_L (2*dl x 2*dl) + eigendecomposition (exact FP64 GPU syevd when large!)
            dim_g = 2 * dl
            d_cap = min(d_bond, 2 * dl, 2 * dr)
            if dim_g >= 96:
                if self.fp64_gram:
                    self.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, 0, float(noise), _ptr_f32(Theta_f32), None)
                else:
                    self.gpu.lib.dmrg_gram_2site(wL, wM, wR, dl, dr, 0, float(noise), _ptr_f32(Theta_f32), None)
                U, trunc, svn = self._split_device_G(dim_g, d_cap=d_cap, cutoff=cutoff)
            else:
                if self.fp64_gram:
                    G_f64 = np.empty((dim_g, dim_g), dtype=np.float64)
                    self.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, 0, float(noise), _ptr_f32(Theta_f32), _ptr_f64(G_f64))
                    U, trunc, svn = self._split_eigh(G_f64, d_cap=d_cap, cutoff=cutoff)
                else:
                    G_f32 = np.empty((dim_g, dim_g), dtype=np.float32)
                    self.gpu.lib.dmrg_gram_2site(wL, wM, wR, dl, dr, 0, float(noise), _ptr_f32(Theta_f32), _ptr_f32(G_f32))
                    U, trunc, svn = self._split_eigh(G_f32, d_cap=d_cap, cutoff=cutoff)
            max_trunc = max(max_trunc, trunc)
            self.bond_entropies[k] = svn
            d_new = U.shape[1]

            # A_L[s1, l, m] = U.reshape(2, dl, d_new)
            As[k] = np.ascontiguousarray(U.reshape(2, dl, d_new), dtype=np.float64)
            # B_R = U^T @ Theta_mat[(s1, l), (s2, r)] -> (d_new, 2, dr) -> (2, d_new, dr)
            Theta_mat = Theta_f32.astype(np.float64).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
            B_mat = self._matmul(U, Theta_mat, transA=True)
            nrm = float(np.linalg.norm(B_mat))
            if nrm > 0:
                B_mat /= nrm
            As[k + 1] = np.ascontiguousarray(B_mat.reshape(d_new, 2, dr).transpose(1, 0, 2), dtype=np.float64)

            # Update L[k+1]
            Q_f32 = np.ascontiguousarray(As[k], dtype=np.float32)
            L_next = np.empty((wM, d_new, d_new), dtype=np.float32)
            self.gpu.lib.dmrg_update_L(wL, wM, dl, d_new, _ptr_f32(Q_f32), _ptr_f32(L_next))
            if wM > 1:
                L_next[0] = np.eye(d_new, dtype=np.float32)
            self.envs.put("L", k + 1, L_next, protect_idx=k + 1)
            self.envs.drop("R", k + 1)

        # Backward sweep: k = N-2 .. 0
        for k in range(self.n - 2, -1, -1):
            wL, _, _, wM = self.W[k].shape
            _, _, _, wR = self.W[k + 1].shape
            _, dl, dm = As[k].shape
            _, _, dr = As[k + 1].shape

            L_k = self.envs.get("L", k)
            R_kp2 = self.envs.get("R", k + 2)
            self.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(L_k))
            self.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(R_kp2))
            self.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(self.W_L2R[k]), _ptr_f32(self.W_R2L[k]))
            self.gpu.lib.dmrg_load_W2(wM, wR, _ptr_f32(self.W_L2R[k + 1]), _ptr_f32(self.W_R2L[k + 1]))

            th_mat = self._matmul(As[k].reshape(2 * dl, dm), As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr))
            Theta_f32 = np.ascontiguousarray(th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3), dtype=np.float32)

            e_c = ctypes.c_double(0.0)
            it_c = ctypes.c_int(0)
            self.gpu.lib.dmrg_lanczos_2site(
                wL, wM, wR, dl, dr, max_iter, tol, _ptr_f32(Theta_f32), ctypes.byref(e_c), ctypes.byref(it_c)
            )
            e_last = e_c.value
            e_min = min(e_min, e_last)
            tot_iters += it_c.value

            if site_hook is not None:
                Theta_f32 = site_hook(k, "L", Theta_f32, e_last)

            # Gram matrix G_R (2*dr x 2*dr) + eigendecomposition (exact FP64 GPU syevd when large!)
            dim_g = 2 * dr
            d_cap = min(d_bond, 2 * dl, 2 * dr)
            if dim_g >= 96:
                if self.fp64_gram:
                    self.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, 1, float(noise), _ptr_f32(Theta_f32), None)
                else:
                    self.gpu.lib.dmrg_gram_2site(wL, wM, wR, dl, dr, 1, float(noise), _ptr_f32(Theta_f32), None)
                V, trunc, svn = self._split_device_G(dim_g, d_cap=d_cap, cutoff=cutoff)
            else:
                if self.fp64_gram:
                    G_f64 = np.empty((dim_g, dim_g), dtype=np.float64)
                    self.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, 1, float(noise), _ptr_f32(Theta_f32), _ptr_f64(G_f64))
                    V, trunc, svn = self._split_eigh(G_f64, d_cap=d_cap, cutoff=cutoff)
                else:
                    G_f32 = np.empty((dim_g, dim_g), dtype=np.float32)
                    self.gpu.lib.dmrg_gram_2site(wL, wM, wR, dl, dr, 1, float(noise), _ptr_f32(Theta_f32), _ptr_f32(G_f32))
                    V, trunc, svn = self._split_eigh(G_f32, d_cap=d_cap, cutoff=cutoff)
            max_trunc = max(max_trunc, trunc)
            self.bond_entropies[k] = svn
            d_new = V.shape[1]

            # B_R[s2, m, r] = V^T.reshape(d_new, 2, dr).transpose(1, 0, 2)
            As[k + 1] = np.ascontiguousarray(V.T.reshape(d_new, 2, dr).transpose(1, 0, 2), dtype=np.float64)
            # A_L = Theta_mat @ V -> (2*dl, d_new) -> (2, dl, d_new)
            Theta_mat = Theta_f32.astype(np.float64).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
            A_mat = self._matmul(Theta_mat, V)
            nrm = float(np.linalg.norm(A_mat))
            if nrm > 0:
                A_mat /= nrm
            As[k] = np.ascontiguousarray(A_mat.reshape(2, dl, d_new), dtype=np.float64)

            # Update R[k+1] using W[k+1] and As[k+1]
            self.gpu.lib.dmrg_load_W1(wM, wR, _ptr_f32(self.W_L2R[k + 1]), _ptr_f32(self.W_R2L[k + 1]))
            Q_f32 = np.ascontiguousarray(As[k + 1], dtype=np.float32)
            R_next = np.empty((wM, d_new, d_new), dtype=np.float32)
            self.gpu.lib.dmrg_update_R(wM, wR, d_new, dr, _ptr_f32(Q_f32), _ptr_f32(R_next))
            if wM > 1:
                R_next[1] = np.eye(d_new, dtype=np.float32)
            self.envs.put("R", k + 1, R_next, protect_idx=k + 1)
            self.envs.drop("L", k + 1)

        return {
            "E_min": e_min - self.energy_shift,
            "E_end": e_last - self.energy_shift,
            "max_trunc": max_trunc,
            "max_S": float(np.max(self.bond_entropies)),
            "avg_iters": tot_iters / (2 * (self.n - 1)),
            "time_s": time.time() - t0,
            "max_D": max(a.shape[2] for a in As),
        }

    def sweep_1site(
        self,
        As: list[np.ndarray],
        d_bond: int,
        noise: float = 0.0,
        max_iter: int = 16,
        tol: float = 1e-6,
        cutoff: float = 1e-13,
        init_envs: bool = False,
    ) -> dict:
        """One full left-to-right + right-to-left 1-site DMRG3S sweep (with White subspace expansion)."""
        assert d_bond <= self.max_D
        t0 = time.time()
        if init_envs:
            As[:] = canonicalize_right(As)
            self._build_right_envs(As)

        max_trunc = 0.0
        tot_iters = 0
        e_min = 1e30
        e_last = 0.0

        # Forward: k = 0 .. N-2
        for k in range(self.n - 1):
            wL, _, _, wR = self.W[k].shape
            _, dl, dr = As[k].shape
            L_k = self.envs.get("L", k)
            R_kp1 = self.envs.get("R", k + 1)
            self.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(L_k))
            self.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(R_kp1))
            self.gpu.lib.dmrg_load_W1(wL, wR, _ptr_f32(self.W_L2R[k]), _ptr_f32(self.W_R2L[k]))

            A_f32 = np.ascontiguousarray(As[k], dtype=np.float32)
            e_c = ctypes.c_double(0.0)
            it_c = ctypes.c_int(0)
            self.gpu.lib.dmrg_lanczos_1site(
                wL, wR, dl, dr, max_iter, tol, _ptr_f32(A_f32), ctypes.byref(e_c), ctypes.byref(it_c)
            )
            e_last = e_c.value
            e_min = min(e_min, e_last)
            tot_iters += it_c.value

            # Subspace expansion when noise > 0 or growing bond dim; pure QR when noise == 0 and dr <= d_bond
            if noise > 0.0 or dr != min(d_bond, 2 * dl):
                dim_g = 2 * dl
                d_cap = min(d_bond, 2 * dl) if noise > 0.0 else min(d_bond, 2 * dl, dr)
                if dim_g >= 96:
                    if self.fp64_gram:
                        self.gpu.lib.dmrg_gram_1site_f64(wL, wR, dl, dr, 0, float(noise), _ptr_f32(A_f32), None)
                    else:
                        self.gpu.lib.dmrg_gram_1site(wL, wR, dl, dr, 0, float(noise), _ptr_f32(A_f32), None)
                    U, trunc, svn = self._split_device_G(dim_g, d_cap=d_cap, cutoff=cutoff)
                else:
                    if self.fp64_gram:
                        G_f64 = np.empty((dim_g, dim_g), dtype=np.float64)
                        self.gpu.lib.dmrg_gram_1site_f64(wL, wR, dl, dr, 0, float(noise), _ptr_f32(A_f32), _ptr_f64(G_f64))
                        U, trunc, svn = self._split_eigh(G_f64, d_cap=d_cap, cutoff=cutoff)
                    else:
                        G_f32 = np.empty((dim_g, dim_g), dtype=np.float32)
                        self.gpu.lib.dmrg_gram_1site(wL, wR, dl, dr, 0, float(noise), _ptr_f32(A_f32), _ptr_f32(G_f32))
                        U, trunc, svn = self._split_eigh(G_f32, d_cap=d_cap, cutoff=cutoff)
                max_trunc = max(max_trunc, trunc)
                self.bond_entropies[k] = svn
                d_new = U.shape[1]
                As[k] = np.ascontiguousarray(U.reshape(2, dl, d_new), dtype=np.float64)
                C = U.T @ A_f32.astype(np.float64).reshape(2 * dl, dr)  # (d_new, dr)
            else:
                mat = A_f32.astype(np.float64).reshape(2 * dl, dr)
                Q, C = np.linalg.qr(mat, mode="reduced")
                d_new = Q.shape[1]
                As[k] = np.ascontiguousarray(Q.reshape(2, dl, d_new), dtype=np.float64)

            # Absorb C into As[k+1] via GPU/BLAS GEMM
            _, r_old, r_nxt = As[k + 1].shape
            nxt_mat = self._matmul(C, As[k + 1].transpose(1, 0, 2).reshape(r_old, 2 * r_nxt))
            nxt = nxt_mat.reshape(d_new, 2, r_nxt).transpose(1, 0, 2)
            nrm = float(np.linalg.norm(nxt))
            if nrm > 0:
                nxt /= nrm
            As[k + 1] = np.ascontiguousarray(nxt, dtype=np.float64)

            # Update L[k+1]
            Q_f32 = np.ascontiguousarray(As[k], dtype=np.float32)
            L_next = np.empty((wR, d_new, d_new), dtype=np.float32)
            self.gpu.lib.dmrg_update_L(wL, wR, dl, d_new, _ptr_f32(Q_f32), _ptr_f32(L_next))
            if wR > 1:
                L_next[0] = np.eye(d_new, dtype=np.float32)
            self.envs.put("L", k + 1, L_next, protect_idx=k + 1)
            self.envs.drop("R", k + 1)

        # Optimize last site N-1
        k = self.n - 1
        wL, _, _, wR = self.W[k].shape
        _, dl, dr = As[k].shape
        self.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(self.envs.get("L", k)))
        self.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(self.envs.get("R", k + 1)))
        self.gpu.lib.dmrg_load_W1(wL, wR, _ptr_f32(self.W_L2R[k]), _ptr_f32(self.W_R2L[k]))
        A_f32 = np.ascontiguousarray(As[k], dtype=np.float32)
        e_c, it_c = ctypes.c_double(0.0), ctypes.c_int(0)
        self.gpu.lib.dmrg_lanczos_1site(
            wL, wR, dl, dr, max_iter, tol, _ptr_f32(A_f32), ctypes.byref(e_c), ctypes.byref(it_c)
        )
        As[k] = A_f32.astype(np.float64)
        e_last = e_c.value
        e_min = min(e_min, e_last)
        tot_iters += it_c.value

        # Backward: k = N-1 .. 1
        for k in range(self.n - 1, 0, -1):
            wL, _, _, wR = self.W[k].shape
            _, dl, dr = As[k].shape
            L_k = self.envs.get("L", k)
            R_kp1 = self.envs.get("R", k + 1)
            self.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(L_k))
            self.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(R_kp1))
            self.gpu.lib.dmrg_load_W1(wL, wR, _ptr_f32(self.W_L2R[k]), _ptr_f32(self.W_R2L[k]))

            A_f32 = np.ascontiguousarray(As[k], dtype=np.float32)
            if k < self.n - 1:
                e_c, it_c = ctypes.c_double(0.0), ctypes.c_int(0)
                self.gpu.lib.dmrg_lanczos_1site(
                    wL, wR, dl, dr, max_iter, tol, _ptr_f32(A_f32), ctypes.byref(e_c), ctypes.byref(it_c)
                )
                e_last = e_c.value
                e_min = min(e_min, e_last)
                tot_iters += it_c.value

            if noise > 0.0 or dl != min(d_bond, 2 * dr):
                dim_g = 2 * dr
                d_cap = min(d_bond, 2 * dr) if noise > 0.0 else min(d_bond, 2 * dr, dl)
                if dim_g >= 96:
                    if self.fp64_gram:
                        self.gpu.lib.dmrg_gram_1site_f64(wL, wR, dl, dr, 1, float(noise), _ptr_f32(A_f32), None)
                    else:
                        self.gpu.lib.dmrg_gram_1site(wL, wR, dl, dr, 1, float(noise), _ptr_f32(A_f32), None)
                    V, trunc, svn = self._split_device_G(dim_g, d_cap=d_cap, cutoff=cutoff)
                else:
                    if self.fp64_gram:
                        G_f64 = np.empty((dim_g, dim_g), dtype=np.float64)
                        self.gpu.lib.dmrg_gram_1site_f64(wL, wR, dl, dr, 1, float(noise), _ptr_f32(A_f32), _ptr_f64(G_f64))
                        V, trunc, svn = self._split_eigh(G_f64, d_cap=d_cap, cutoff=cutoff)
                    else:
                        G_f32 = np.empty((dim_g, dim_g), dtype=np.float32)
                        self.gpu.lib.dmrg_gram_1site(wL, wR, dl, dr, 1, float(noise), _ptr_f32(A_f32), _ptr_f32(G_f32))
                        V, trunc, svn = self._split_eigh(G_f32, d_cap=d_cap, cutoff=cutoff)
                max_trunc = max(max_trunc, trunc)
                self.bond_entropies[k - 1] = svn
                d_new = V.shape[1]
                As[k] = np.ascontiguousarray(V.T.reshape(d_new, 2, dr).transpose(1, 0, 2), dtype=np.float64)
                A_matR = A_f32.astype(np.float64).transpose(1, 0, 2).reshape(dl, 2 * dr)
                C = A_matR @ V  # (dl, d_new)
            else:
                mat = A_f32.astype(np.float64).transpose(1, 0, 2).reshape(dl, 2 * dr)
                Q, R = np.linalg.qr(mat.T, mode="reduced")
                d_new = Q.shape[1]
                As[k] = np.ascontiguousarray(Q.T.reshape(d_new, 2, dr).transpose(1, 0, 2), dtype=np.float64)
                C = R.T  # (dl, d_new)

            _, dl_prev, dr_prev = As[k - 1].shape
            prev_mat = self._matmul(As[k - 1].reshape(2 * dl_prev, dr_prev), C)
            prev = prev_mat.reshape(2, dl_prev, d_new)
            nrm = float(np.linalg.norm(prev))
            if nrm > 0:
                prev /= nrm
            As[k - 1] = np.ascontiguousarray(prev, dtype=np.float64)

            Q_f32 = np.ascontiguousarray(As[k], dtype=np.float32)
            R_next = np.empty((wL, d_new, d_new), dtype=np.float32)
            self.gpu.lib.dmrg_update_R(wL, wR, d_new, dr, _ptr_f32(Q_f32), _ptr_f32(R_next))
            if wL > 1:
                R_next[1] = np.eye(d_new, dtype=np.float32)
            self.envs.put("R", k, R_next, protect_idx=k)
            self.envs.drop("L", k)

        # Optimize site 0
        wL, _, _, wR = self.W[0].shape
        _, dl, dr = As[0].shape
        self.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(self.envs.get("L", 0)))
        self.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(self.envs.get("R", 1)))
        self.gpu.lib.dmrg_load_W1(wL, wR, _ptr_f32(self.W_L2R[0]), _ptr_f32(self.W_R2L[0]))
        A_f32 = np.ascontiguousarray(As[0], dtype=np.float32)
        e_c, it_c = ctypes.c_double(0.0), ctypes.c_int(0)
        self.gpu.lib.dmrg_lanczos_1site(
            wL, wR, dl, dr, max_iter, tol, _ptr_f32(A_f32), ctypes.byref(e_c), ctypes.byref(it_c)
        )
        As[0] = A_f32.astype(np.float64)
        e_last = e_c.value
        e_min = min(e_min, e_last)
        tot_iters += it_c.value

        return {
            "E_min": e_min - self.energy_shift,
            "E_end": e_last - self.energy_shift,
            "max_trunc": max_trunc,
            "max_S": float(np.max(self.bond_entropies)),
            "avg_iters": tot_iters / (2 * self.n - 2),
            "time_s": time.time() - t0,
            "max_D": max(a.shape[2] for a in As),
        }


if __name__ == "__main__":
    import json
    import subprocess
    import sys

    from lattice import load_bonds, make_orderings
    from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64

    bonds = load_bonds()
    order = make_orderings(bonds)["diag_xm_snake"]

    print("=== GPU DMRG VERIFICATION & SPEED TEST (diag_xm_snake) ===", flush=True)
    W = build_exact_mpo(bonds, order, compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.1, seed=7)

    # Test 2-site DMRG: D=64 -> 128 -> 256!
    solver = GpuDmrgSolver(W, max_D=256, scratch_dir="scratch/gpu_test_env", allow_twosite=True)
    for sw, (d_b, n_a) in enumerate([
        (32, 1e-3), (64, 5e-4), (64, 1e-4), (64, 0.0),
        (128, 1e-4), (128, 1e-5), (128, 0.0),
        (256, 1e-5), (256, 0.0), (256, 0.0),
    ]):
        st = solver.sweep_2site(As, d_bond=d_b, noise=n_a, max_iter=16, tol=1e-6, init_envs=(sw == 0))
        print(
            f"2s sw={sw:2d} D={st['max_D']:3d} noise={n_a:.0e} | "
            f"E_end={st['E_end']:.6f} E_min={st['E_min']:.6f} "
            f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} "
            f"its={st['avg_iters']:.1f} t={st['time_s']:.2f}s",
            flush=True,
        )

    # Also test 1-site DMRG3S polish sweeps!
    for sw in range(2):
        st = solver.sweep_1site(As, d_bond=256, noise=0.0, max_iter=16, tol=1e-6, init_envs=False)
        print(
            f"1s sw={sw:2d} D={st['max_D']:3d} | E_end={st['E_end']:.6f} "
            f"its={st['avg_iters']:.1f} t={st['time_s']:.2f}s",
            flush=True,
        )
    solver.close()

    # Exact FP64 expectation & official isolated check.py verification!
    e_f64, _ = eval_mpo_expectation_f64(As, W)
    save_mps_submission(As, order, "scratch/gpu_test_sub", compressed=False)
    out = subprocess.check_output(
        [sys.executable, "-I", "/tmp/pc-check-p21/check.py",
         os.path.abspath("scratch/gpu_test_sub")],
        cwd="/tmp/pc-check-p21",
        text=True,
    )
    verdict = json.loads([ln for ln in out.splitlines() if ln.strip().startswith("{")][-1])
    print(f"\nEXACT FP64={e_f64:.10f} | CHECK.PY={verdict['energy']:.10f} | diff={abs(e_f64 - verdict['energy']):.2e}")
    print("CHECK.PY VERDICT:", json.dumps(verdict))
    shutil.rmtree("scratch/gpu_test_env", ignore_errors=True)
    shutil.rmtree("scratch/gpu_test_sub", ignore_errors=True)
