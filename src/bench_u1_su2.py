"""CPU benchmark of block2 U(1) and SU(2) DMRG on diag_xm_snake up to D_U1=512 and D_U1=1024,
plus spin-order diagnostics of the GPU bare512 real dense state."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

from block2_io import (
    build_su2_heis_mpo,
    build_u1_heis_mpo,
    get_su2_expanded_max_dim,
)
from dmrg_engine import load_mps_from_submission
from lattice import NSITE, load_bonds, make_orderings


def diagnose_bare512():
    p = Path("scratch/bare512_sub/mps.npz")
    if not p.exists():
        return
    As, _order = load_mps_from_submission(p)
    # Compute local <X_k>, <Z_k> via left-canonical sweep
    # Put in left-canonical form and sweep right-to-left? Or simply track L_id = I (already right-canonical or general)
    # Compute exact left/right norm envs
    n = len(As)
    # Left-canonicalize quickly
    out = [a.copy() for a in As]
    for k in range(n - 1):
        _, dl, dr = out[k].shape
        q, r = np.linalg.qr(out[k].reshape(2 * dl, dr), mode="reduced")
        out[k] = q.reshape(2, dl, q.shape[1])
        out[k + 1] = np.einsum("mr,srk->smk", r, out[k + 1], optimize=True)
        out[k + 1] /= np.linalg.norm(out[k + 1])
    out[-1] /= np.linalg.norm(out[-1])
    # Now sweep right-to-left tracking right reduced density matrix rho_R[r', r]
    rho = np.ones((1, 1), dtype=np.float64)
    xs, zs = [], []
    for k in range(n - 1, -1, -1):
        A = out[k]  # (2, dl, dr)
        # 1-site RDM[s', s] = sum_{l, r', r} A[s', l, r'] rho[r', r] A[s, l, r]
        # = trace( (A[s'] @ rho) @ A[s]^T )
        A0r = A[0] @ rho
        A1r = A[1] @ rho
        r00 = float(np.sum(A0r * A[0]))
        r11 = float(np.sum(A1r * A[1]))
        r01 = float(np.sum(A0r * A[1]))
        zs.append(r00 - r11)
        xs.append(2.0 * r01)
        # Update rho_next[l', l] = A[0] @ rho @ A[0]^T + A[1] @ rho @ A[1]^T
        rho = A0r @ A[0].T + A1r @ A[1].T
    xs = np.array(xs[::-1])
    zs = np.array(zs[::-1])
    mags = np.sqrt(xs**2 + zs**2)
    print(
        f"[bare512 spin diag] avg |<sigma_i>| = {np.mean(mags):.4f}, max = {np.max(mags):.4f}, "
        f"sum<Z>={np.sum(zs):.4f}, sum<X>={np.sum(xs):.4f}, rms(<Z>)={np.sqrt(np.mean(zs**2)):.4f}, "
        f"rms(<X>)={np.sqrt(np.mean(xs**2)):.4f}",
        flush=True,
    )


def run_u1_scaling(bonds, order):
    print("\n=== U(1) (SGB heis_twos=1, Sz=0) on diag_xm_snake ===", flush=True)
    sc = Path("scratch/bench_u1_scale")
    shutil.rmtree(sc, ignore_errors=True)
    sc.mkdir(parents=True, exist_ok=True)
    d = DMRGDriver(scratch=str(sc), symm_type=SymmetryTypes.SGB, n_threads=10, stack_mem=3 << 30)
    d.initialize_system(n_sites=NSITE, heis_twos=1, heis_twosz=0)
    mpo = build_u1_heis_mpo(d, bonds, order)
    ket = d.get_random_mps(tag="KU1", bond_dim=64)

    for d_b, nsw, noises in [
        (128, 6, [1e-4, 1e-5, 0.0]),
        (256, 8, [1e-4, 1e-5, 1e-6, 0.0]),
        (512, 8, [1e-4, 1e-5, 1e-6, 0.0]),
    ]:
        t0 = time.time()
        e2 = d.dmrg(
            mpo, ket, n_sweeps=nsw,
            bond_dims=[d_b] * nsw,
            noises=noises + [0.0] * max(0, nsw - len(noises)),
            thrds=[1e-7] * nsw,
            iprint=0,
        )
        ket1 = d.adjust_mps(ket, dot=1)[0]
        e1 = d.expectation(ket1, mpo, ket1)
        ket = d.adjust_mps(ket1, dot=2)[0]
        print(f"U(1) D={d_b:4d} ({nsw} sw) | E_1dot={e1:12.6f} E_2dot={e2:12.6f} | t={time.time()-t0:.1f}s", flush=True)
    d.finalize()
    shutil.rmtree(sc, ignore_errors=True)


def run_su2_scaling(bonds, order):
    print("\n=== SU(2) (heis_twos=1, S=0) on diag_xm_snake ===", flush=True)
    sc = Path("scratch/bench_su2_scale")
    shutil.rmtree(sc, ignore_errors=True)
    sc.mkdir(parents=True, exist_ok=True)
    d = DMRGDriver(scratch=str(sc), symm_type=SymmetryTypes.SU2, n_threads=10, stack_mem=3 << 30)
    d.initialize_system(n_sites=NSITE, spin=0, heis_twos=1)
    mpo = build_su2_heis_mpo(d, bonds, order)
    ket = d.get_random_mps(tag="KSU2", bond_dim=40)

    for m_b, nsw, noises in [
        (80, 8, [1e-4, 1e-5, 0.0]),
        (140, 8, [1e-4, 1e-5, 0.0]),
        (280, 10, [1e-4, 1e-5, 1e-6, 0.0]),
    ]:
        t0 = time.time()
        e2 = d.dmrg(
            mpo, ket, n_sweeps=nsw,
            bond_dims=[m_b] * nsw,
            noises=noises + [0.0] * max(0, nsw - len(noises)),
            thrds=[1e-7] * nsw,
            iprint=0,
        )
        ket1 = d.adjust_mps(ket, dot=1)[0]
        e1 = d.expectation(ket1, mpo, ket1)
        max_d_u1 = get_su2_expanded_max_dim(d, ket1)
        ket = d.adjust_mps(ket1, dot=2)[0]
        print(
            f"SU(2) M={m_b:3d} (maxD_U1={max_d_u1:4d}, {nsw} sw) | "
            f"E_1dot={e1:12.6f} E_2dot={e2:12.6f} | t={time.time()-t0:.1f}s",
            flush=True,
        )
    d.finalize()
    shutil.rmtree(sc, ignore_errors=True)


if __name__ == "__main__":
    bonds = load_bonds()
    order = make_orderings(bonds)["diag_xm_snake"]
    diagnose_bare512()
    run_su2_scaling(bonds, order)
    run_u1_scaling(bonds, order)
