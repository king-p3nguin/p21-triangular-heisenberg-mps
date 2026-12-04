"""Phase 4.1: Head-to-head D=512 showdown with S^2-annealing and identity-stabilized GPU DMRG:
  1. diag_xm_snake (min-cut: maxCut=23, avgCut=15.92, maxCh=38/96, flops1024=16.9%)
  2. refined_order (SA+SWAP: maxCut=25, avgCut=16.80, maxCh=41/96, flops1024=17.8%)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from dmrg_engine import (
    GpuDmrgSolver,
    make_120_deg_mps,
    save_mps_submission,
)
from exp_phase3b_basins import build_h_plus_lambda_s2_mpo, eval_s2_f64
from lattice import check_budget, load_bonds, make_orderings
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64


def run_s2_annealed_512(bonds, order, label: str, out_dir: str, seed: int = 19) -> tuple[float, float]:
    print(f"\n==================== {label} (D=512, S^2-annealed) ====================", flush=True)
    bud512 = check_budget(bonds, order, dmax=512, real=True)
    bud1024 = check_budget(bonds, order, dmax=1024, real=True)
    print(
        f"  Order budget: maxCut={bud1024['max_bond_cut']} avgCut={bud1024['avg_bond_cut']:.2f} "
        f"maxCh={bud1024['max_channels']}/96 flops512={bud512['flop_frac']*100:.1f}% flops1024={bud1024['flop_frac']*100:.1f}%",
        flush=True,
    )
    W = build_exact_mpo(bonds, order, compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.15, seed=seed)

    # Stage 1: S^2-annealing warmup up to D=256
    for lam, dbs in [(0.4, [64, 128, 128]), (0.15, [128, 256, 256]), (0.04, [256, 256])]:
        Wl = build_h_plus_lambda_s2_mpo(W, lam)
        s = GpuDmrgSolver(Wl, max_D=256, allow_twosite=True, use_tf32=False)
        for sw, db in enumerate(dbs):
            st = s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, tol=1e-6, init_envs=(sw == 0))
        print(f"  [anneal lam={lam:.2f}] D={st['max_D']:3d} E_eff={st['E_end']:.4f} maxS={st['max_S']:.3f} t={st['time_s']:.1f}s", flush=True)
        s.close()

    # Stage 2: Exact H (lam=0.0) D=256 -> D=512 full convergence
    sc = Path(f"scratch/env_{label}")
    shutil.rmtree(sc, ignore_errors=True)
    solver = GpuDmrgSolver(W, max_D=512, scratch_dir=sc, allow_twosite=True, use_tf32=False)
    sched = [
        ("2s", 256, 16),
        ("2s", 256, 16),
        ("2s", 256, 16),
        ("2s", 512, 16),
        ("2s", 512, 16),
        ("2s", 512, 16),
        ("2s", 512, 16),
        ("2s", 512, 16),
        ("2s", 512, 16),
        ("1s", 512, 18),
        ("1s", 512, 18),
        ("1s", 512, 18),
        ("1s", 512, 18),
        ("1s", 512, 18),
        ("1s", 512, 18),
    ]
    for sw, (mode, db, mit) in enumerate(sched):
        if mode == "2s":
            st = solver.sweep_2site(As, d_bond=db, noise=0.0, max_iter=mit, tol=1e-6, init_envs=(sw == 0))
        else:
            st = solver.sweep_1site(As, d_bond=db, noise=0.0, max_iter=mit, tol=1e-6, init_envs=False)
        print(
            f"  [{label}] {mode} sw={sw:2d} D={st['max_D']:3d} | E_end={st['E_end']:.6f} "
            f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
            flush=True,
        )
        if sw in (2, 8, 14):
            e_f64, _ = eval_mpo_expectation_f64(As, W)
            print(f"    >>> [{label}] EXACT FP64 E = {e_f64:.10f} (D={st['max_D']}, diff_f32={e_f64 - st['E_end']:+.5f})", flush=True)

    s2 = eval_s2_f64(As)
    info = save_mps_submission(As, order, out_dir, compressed=False)
    print(f"  >>> FINAL [{label}] D=512: E_f64={e_f64:.10f}, <S^2>={s2:.4f}, saved {out_dir} ({info['bytes']/1e6:.1f} MB)", flush=True)
    solver.close()
    shutil.rmtree(sc, ignore_errors=True)
    return e_f64, s2


def main():
    bonds = load_bonds()
    diag = make_orderings(bonds)["diag_xm_snake"]
    ord_ref = json.loads(Path("scratch/phase3_order_refined.json").read_text())

    e_diag, s2_diag = run_s2_annealed_512(bonds, diag, "p4_diag512", "scratch/p4_diag512", seed=19)
    e_ref, s2_ref = run_s2_annealed_512(bonds, ord_ref, "p4_ref512", "scratch/p4_ref512", seed=19)

    print("\n================ PHASE 4.1 D=512 SUMMARY ================", flush=True)
    print(f"  diag_xm_snake (maxCut=23, avgCut=15.92): E = {e_diag:.10f}, <S^2> = {s2_diag:.4f}", flush=True)
    print(f"  refined_order (maxCut=25, avgCut=16.80): E = {e_ref:.10f}, <S^2> = {s2_ref:.4f}", flush=True)
    winner = "diag_xm_snake" if e_diag < e_ref else "refined_order"
    print(f"  >>> WINNER AT D=512: {winner} (margin = {abs(e_diag - e_ref):.6f})", flush=True)


if __name__ == "__main__":
    main()
