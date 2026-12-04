"""Fast GPU dense real DMRG benchmark up to D=512 (bare diag_xm_snake) + ordering comparison at D=128."""

from __future__ import annotations

import shutil

import numpy as np

from dmrg_engine import (
    GpuDmrgSolver,
    make_120_deg_mps,
    save_mps_submission,
)
from lattice import load_bonds, make_orderings
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64


def run_bare_512():
    bonds = load_bonds()
    order = make_orderings(bonds)["diag_xm_snake"]
    W = build_exact_mpo(bonds, order, compress_tol=1e-12)
    print(f"Bare diag_xm_snake MPO: maxW={max(w.shape[3] for w in W[:-1])}", flush=True)

    As = make_120_deg_mps(order, d_init=16, noise_amp=0.1, seed=7)
    solver = GpuDmrgSolver(W, max_D=512, scratch_dir="scratch/bare512_env", allow_twosite=True, use_tf32=False)

    schedule = [
        ("2s", 64, 1e-4, 16),
        ("2s", 64, 1e-5, 16),
        ("2s", 64, 0.0, 16),
        ("2s", 128, 1e-5, 16),
        ("2s", 128, 0.0, 16),
        ("2s", 256, 1e-5, 16),
        ("2s", 256, 0.0, 16),
        ("2s", 256, 0.0, 16),
        ("2s", 512, 1e-5, 16),
        ("2s", 512, 0.0, 16),
        ("2s", 512, 0.0, 16),
        ("1s", 512, 1e-6, 16),
        ("1s", 512, 0.0, 16),
        ("1s", 512, 0.0, 16),
    ]
    for sw, (mode, d_b, n_a, mit) in enumerate(schedule):
        if mode == "2s":
            st = solver.sweep_2site(As, d_bond=d_b, noise=n_a, max_iter=mit, tol=1e-6, init_envs=(sw == 0))
        else:
            st = solver.sweep_1site(As, d_bond=d_b, noise=n_a, max_iter=mit, tol=1e-6, init_envs=False)
        print(
            f"{mode} sw={sw:2d} D={st['max_D']:3d} noise={n_a:.0e} | "
            f"E_end={st['E_end']:.6f} E_min={st['E_min']:.6f} "
            f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} "
            f"its={st['avg_iters']:.1f} t={st['time_s']:.2f}s",
            flush=True,
        )
        if sw in (7, 10, 13):
            e_f64, _ = eval_mpo_expectation_f64(As, W)
            print(f"   >>> Exact FP64 E = {e_f64:.10f} (D={st['max_D']})", flush=True)
            if sw == 13:
                info = save_mps_submission(As, order, "scratch/bare512_sub", compressed=False)
                print(f"   >>> Saved scratch/bare512_sub/mps.npz ({info['bytes']/1e6:.1f} MB)", flush=True)

    # Save bond entropy profile for CAMPS targeting!
    np.save("scratch/bare512_entropies.npy", solver.bond_entropies)
    solver.close()
    shutil.rmtree("scratch/bare512_env", ignore_errors=True)


if __name__ == "__main__":
    run_bare_512()
