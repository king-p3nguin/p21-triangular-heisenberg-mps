"""Phase 1 controlled benchmarks: Symmetry (SU(2) vs U(1) vs Real No-U(1)) and Ordering."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from pyblock2.driver.core import DMRGDriver, SymmetryTypes

from block2_io import (
    build_sparse_pauli_mpo,
    build_su2_heis_mpo,
    build_u1_heis_mpo,
    get_su2_expanded_max_dim,
)
from lattice import load_bonds, make_orderings

SCRATCH_ROOT = Path("scratch/bench_p1")


def clean_dir(p: Path) -> None:
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def run_u1(bonds, order, d_schedule, sweeps, tag="u1", n_threads=12):
    sc = SCRATCH_ROOT / tag
    clean_dir(sc)
    t0 = time.time()
    d = DMRGDriver(scratch=str(sc), symm_type=SymmetryTypes.SGB, n_threads=n_threads, stack_mem=2 << 30)
    d.initialize_system(n_sites=144, heis_twos=1, heis_twosz=0)
    mpo = build_u1_heis_mpo(d, bonds, order)
    ket = d.get_random_mps(tag="K", bond_dim=d_schedule[0])
    noises = [1e-4] * (len(d_schedule) - 1) + [1e-5, 0.0]
    thrds = [1e-8] * len(d_schedule)
    e2 = d.dmrg(
        mpo,
        ket,
        n_sweeps=sweeps,
        bond_dims=d_schedule,
        noises=noises[: len(d_schedule)],
        thrds=thrds,
        iprint=0,
    )
    ket1 = d.adjust_mps(ket, dot=1)[0]
    e1 = d.expectation(ket1, mpo, ket1)
    dt = time.time() - t0
    d.finalize()
    shutil.rmtree(sc, ignore_errors=True)
    return e1, e2, d_schedule[-1], dt


def run_su2(bonds, order, m_schedule, sweeps, tag="su2", n_threads=12):
    sc = SCRATCH_ROOT / tag
    clean_dir(sc)
    t0 = time.time()
    d = DMRGDriver(scratch=str(sc), symm_type=SymmetryTypes.SU2, n_threads=n_threads, stack_mem=2 << 30)
    d.initialize_system(n_sites=144, spin=0, heis_twos=1)
    mpo = build_su2_heis_mpo(d, bonds, order)
    ket = d.get_random_mps(tag="K", bond_dim=m_schedule[0])
    noises = [1e-4] * (len(m_schedule) - 1) + [0.0]
    thrds = [1e-8] * len(m_schedule)
    e2 = d.dmrg(
        mpo,
        ket,
        n_sweeps=sweeps,
        bond_dims=m_schedule,
        noises=noises,
        thrds=thrds,
        iprint=0,
    )
    ket1 = d.adjust_mps(ket, dot=1)[0]
    e1 = d.expectation(ket1, mpo, ket1)
    max_d_u1 = get_su2_expanded_max_dim(d, ket1)
    dt = time.time() - t0
    d.finalize()
    shutil.rmtree(sc, ignore_errors=True)
    return e1, e2, max_d_u1, dt


def run_pauli(bonds, order, d_schedule, sweeps, pin_h=0.0, tag="pauli", n_threads=12):
    sc = SCRATCH_ROOT / tag
    clean_dir(sc)
    t0 = time.time()
    d = DMRGDriver(scratch=str(sc), symm_type=SymmetryTypes.SGB, n_threads=n_threads, stack_mem=3 << 30)
    d.initialize_system(n_sites=144, pauli_mode=True)
    mpo = build_sparse_pauli_mpo(d, bonds, order)
    ket = d.get_random_mps(tag="K", bond_dim=d_schedule[0])
    if pin_h > 0.0:
        mpo_pin = build_sparse_pauli_mpo(d, bonds, order, pinning_h=pin_h)
        d.dmrg(
            mpo_pin,
            ket,
            n_sweeps=4,
            bond_dims=[min(32, d_schedule[0]), d_schedule[0]],
            noises=[1e-4, 1e-5],
            thrds=[1e-6, 1e-7],
            iprint=0,
        )
    noises = [1e-4] * max(1, len(d_schedule) - 1) + [0.0]
    thrds = [1e-8] * len(d_schedule)
    e2 = d.dmrg(
        mpo,
        ket,
        n_sweeps=sweeps,
        bond_dims=d_schedule,
        noises=noises[: len(d_schedule)],
        thrds=thrds,
        iprint=0,
    )
    ket1 = d.adjust_mps(ket, dot=1)[0]
    e1 = d.expectation(ket1, mpo, ket1)
    dt = time.time() - t0
    d.finalize()
    shutil.rmtree(sc, ignore_errors=True)
    return e1, e2, d_schedule[-1], dt


def main():
    bonds = load_bonds()
    orders = make_orderings(bonds)
    diag = orders["diag_xm_snake"]

    print("=== EXP 1A: SYMMETRY SHOWDOWN on diag_xm_snake ===", flush=True)
    print(f"{'Method':<28} {'maxD_U1':>8} {'E_1dot':>14} {'E_2dot':>14} {'Time(s)':>8}", flush=True)

    # D = 64
    for name, fn in [
        ("U(1) D=64", lambda: run_u1(bonds, diag, [32, 64, 64], 10, "u1_64")),
        ("SU(2) M=22 (~D64)", lambda: run_su2(bonds, diag, [16, 22, 22], 10, "su2_22")),
        ("No-U(1) Pauli D=64 rand", lambda: run_pauli(bonds, diag, [32, 64, 64], 10, 0.0, "p_64_r")),
        ("No-U(1) Pauli D=64 pin0.2", lambda: run_pauli(bonds, diag, [32, 64, 64], 10, 0.2, "p_64_p")),
    ]:
        e1, e2, md, dt = fn()
        print(f"{name:<28} {md:>8d} {e1:>14.6f} {e2:>14.6f} {dt:>8.1f}", flush=True)

    # D = 128
    for name, fn in [
        ("U(1) D=128", lambda: run_u1(bonds, diag, [32, 64, 128, 128], 12, "u1_128")),
        ("SU(2) M=42 (~D128)", lambda: run_su2(bonds, diag, [16, 32, 42, 42], 12, "su2_42")),
        ("No-U(1) Pauli D=128 rand", lambda: run_pauli(bonds, diag, [32, 64, 128, 128], 12, 0.0, "p_128_r")),
        ("No-U(1) Pauli D=128 pin0.2", lambda: run_pauli(bonds, diag, [32, 64, 128, 128], 12, 0.2, "p_128_p")),
    ]:
        e1, e2, md, dt = fn()
        print(f"{name:<28} {md:>8d} {e1:>14.6f} {e2:>14.6f} {dt:>8.1f}", flush=True)

    # D = 256
    for name, fn in [
        ("U(1) D=256", lambda: run_u1(bonds, diag, [64, 128, 256, 256], 12, "u1_256")),
        ("SU(2) M=80 (~D256)", lambda: run_su2(bonds, diag, [32, 64, 80, 80], 12, "su2_80")),
        ("No-U(1) Pauli D=256 pin0.2", lambda: run_pauli(bonds, diag, [64, 128, 256, 256], 12, 0.2, "p_256_p")),
    ]:
        e1, e2, md, dt = fn()
        print(f"{name:<28} {md:>8d} {e1:>14.6f} {e2:>14.6f} {dt:>8.1f}", flush=True)

    print("\n=== EXP 1B: ORDERING SHOWDOWN (U(1) D=128 and Pauli D=128) ===", flush=True)
    for ord_name in ["row_snake", "diag_xm_snake", "diag_xm_comb", "diag_xm_pair_snake", "fiedler", "rcm", "greedy_mincut"]:
        o = orders[ord_name]
        e1u, _, _, dtu = run_u1(bonds, o, [32, 64, 128, 128], 12, f"ord_u1_{ord_name}")
        e1p, _, _, dtp = run_pauli(bonds, o, [32, 64, 128, 128], 12, 0.2, f"ord_p_{ord_name}")
        print(f"{ord_name:<20} U(1)={e1u:>11.6f} ({dtu:>5.1f}s) | Pauli_pin={e1p:>11.6f} ({dtp:>5.1f}s)", flush=True)


if __name__ == "__main__":
    main()
