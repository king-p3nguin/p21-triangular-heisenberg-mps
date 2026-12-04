"""Phase 5 Championship Campaign:
  Step 1 (D=256 ablation): new_order BARE (S^2-annealed, 0 gates) vs new_order + 43 entangling gates
  Step 2 (D=512 convergence): scale winner to D=512 (6x 2s + 4x 1s) -> scratch/champ_512
  Step 3 (D=1024 championship): scale champ_512 -> D=1024 (2x TF32 2s + 6x FP32 2s + 6x FP32 1s)
          -> scratch/champ_1024 -> official isolated /tmp/pc-check-p21/check.py verification!
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from dmrg_engine import (
    GpuDmrgSolver,
    make_120_deg_mps,
    make_random_mps,
    save_mps_submission,
)
from exp_phase3b_basins import build_h_plus_lambda_s2_mpo
from lattice import NSITE, check_budget, load_bonds
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64


def run_official_checker(sub_dir: Path, threads: int = 16) -> dict:
    env = dict(os.environ)
    env["RSI_CHECK_THREADS"] = str(threads)
    cmd = [sys.executable, "-I", "/tmp/pc-check-p21/check.py", str(sub_dir.resolve())]
    out = subprocess.check_output(cmd, cwd="/tmp/pc-check-p21", text=True, env=env)
    for line in reversed(out.splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"No JSON verdict:\n{out}")


def run_d256_bare_s2(bonds, order):
    print("\n--- Step 1A: new_order BARE (0 gates, S^2-annealed) D=256 ---", flush=True)
    W = build_exact_mpo(bonds, order, gates=[], compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.15, seed=19)
    for lam, dbs in [(0.4, [64, 128, 128]), (0.15, [128, 256, 256]), (0.04, [256, 256])]:
        Wl = build_h_plus_lambda_s2_mpo(W, lam)
        s = GpuDmrgSolver(Wl, max_D=256, allow_twosite=True)
        for sw, db in enumerate(dbs):
            s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
        s.close()
    s = GpuDmrgSolver(W, max_D=256, allow_twosite=True)
    for sw in range(5):
        s.sweep_2site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=False)
    e, _ = eval_mpo_expectation_f64(As, W)
    maxS = float(np.max(s.bond_entropies))
    s.close()
    print(f"  [1A bare S^2]   D=256: E_f64={e:.6f} | maxS={maxS:.3f} | maxW={max(w.shape[3] for w in W[:-1])}", flush=True)
    return e, As, W


def run_d256_camps43(bonds, order, gates):
    print("\n--- Step 1B: new_order + 43 entangling Cliffords (pin120) D=256 ---", flush=True)
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    W_pin = build_exact_mpo(bonds, order, gates=gates, pinning_h=0.2, compress_tol=1e-12)
    As = make_random_mps(NSITE, d_init=16, seed=19)
    sp = GpuDmrgSolver(W_pin, max_D=64, allow_twosite=True)
    sp.sweep_2site(As, d_bond=32, noise=1e-6, max_iter=14, init_envs=True)
    sp.sweep_2site(As, d_bond=64, noise=0.0, max_iter=14, init_envs=False)
    sp.close()

    s = GpuDmrgSolver(W, max_D=256, allow_twosite=True)
    for sw, db in enumerate([64, 128, 128, 128, 256, 256, 256, 256, 256]):
        s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=False)
    e, _ = eval_mpo_expectation_f64(As, W)
    maxS = float(np.max(s.bond_entropies))
    s.close()
    print(f"  [1B camps43]    D=256: E_f64={e:.6f} | maxS={maxS:.3f} | maxW={max(w.shape[3] for w in W[:-1])}", flush=True)
    return e, As, W


def main():
    t_all = time.time()
    bonds = load_bonds()
    cfg = json.loads(Path("scratch/camps_clean_43.json").read_text())
    order = cfg["order"]
    gates43 = [(g, tuple(qs)) for g, qs in cfg["gates"]]

    e_bare, As_bare, W_bare = run_d256_bare_s2(bonds, order)
    e_c43, As_c43, W_c43 = run_d256_camps43(bonds, order, gates43)

    if e_c43 < e_bare - 0.015:
        win_label, win_gates, As, W = "camps43", gates43, As_c43, W_c43
        del As_bare
    else:
        win_label, win_gates, As, W = "bare_neword", [], As_bare, W_bare
        del As_c43

    bud1024 = check_budget(bonds, order, gates=win_gates, dmax=1024, real=True)
    print(
        f"\n>>> STEP 1 WINNER: {win_label} (bare={e_bare:.6f} vs camps43={e_c43:.6f}) | "
        f"gates={len(win_gates)} maxCh={bud1024['max_channels']}/96 flops1024={bud1024['flop_frac']*100:.1f}%",
        flush=True,
    )

    # ---------------- STEP 2: D = 512 ----------------
    print(f"\n================ STEP 2: {win_label} -> D=512 ================", flush=True)
    env512 = Path("scratch/env_champ_512")
    shutil.rmtree(env512, ignore_errors=True)
    s5 = GpuDmrgSolver(W, max_D=512, scratch_dir=env512, max_krylov=18, allow_twosite=True, use_tf32=False)
    for sw in range(6):
        st = s5.sweep_2site(As, d_bond=512, noise=0.0, max_iter=16, tol=1e-6, init_envs=(sw == 0))
        print(
            f"  [D512 2s] sw={sw:2d} D={st['max_D']:3d} | E_end={st['E_end']:.6f} "
            f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
            flush=True,
        )
    for sw in range(5):
        st = s5.sweep_1site(As, d_bond=512, noise=0.0, max_iter=18, tol=1e-6, init_envs=False)
        print(
            f"  [D512 1s] sw={sw:2d} D={st['max_D']:3d} | E_end={st['E_end']:.6f} "
            f"its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
            flush=True,
        )
    e512_f64, _ = eval_mpo_expectation_f64(As, W)
    info512 = save_mps_submission(As, order, "scratch/champ_512", gates=win_gates, compressed=False)
    print(
        f"  >>> CHAMP D=512 EXACT FP64 E = {e512_f64:.10f} (diff_f32={e512_f64 - st['E_end']:+.5f}, "
        f"saved scratch/champ_512 {info512['bytes']/1e6:.1f} MB)",
        flush=True,
    )
    s5.close()
    shutil.rmtree(env512, ignore_errors=True)

    # ---------------- STEP 3: D = 1024 ----------------
    print(f"\n================ STEP 3: {win_label} -> D=1024 CHAMPIONSHIP RUN ================", flush=True)
    out1024 = Path("scratch/champ_1024")
    env1024 = Path("scratch/env_champ_1024")
    shutil.rmtree(env1024, ignore_errors=True)

    # Stage 3A: 2 fast TF32 2-site growth sweeps (512 -> 1024)
    print("  --- Stage 3A: 2 sweeps 2-site D=1024 (TF32 fast growth) ---", flush=True)
    s10a = GpuDmrgSolver(
        W, max_D=1024, scratch_dir=env1024, max_krylov=16, allow_twosite=True,
        use_tf32=True, max_ram_gb=3.2,
    )
    for sw in range(2):
        st = s10a.sweep_2site(As, d_bond=1024, noise=0.0, max_iter=14, tol=1e-5, init_envs=(sw == 0))
        print(
            f"  [D1024 TF32 2s] sw={sw:2d} D={st['max_D']:4d} | E_end={st['E_end']:.6f} "
            f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
            flush=True,
        )
    s10a.close()
    shutil.rmtree(env1024, ignore_errors=True)
    info = save_mps_submission(As, order, out1024, gates=win_gates, compressed=False)
    print(f"  >>> Checkpoint saved (after Stage 3A): {info['bytes']/1e9:.2f} GB", flush=True)

    # Stage 3B: 5 exact IEEE-754 FP32 2-site sweeps at D=1024
    print("  --- Stage 3B: 5 sweeps 2-site D=1024 (IEEE-754 FP32) ---", flush=True)
    s10b = GpuDmrgSolver(
        W, max_D=1024, scratch_dir=env1024, max_krylov=16, allow_twosite=True,
        use_tf32=False, max_ram_gb=3.2,
    )
    for sw in range(5):
        st = s10b.sweep_2site(As, d_bond=1024, noise=0.0, max_iter=16, tol=1e-6, init_envs=(sw == 0))
        print(
            f"  [D1024 FP32 2s] sw={sw:2d} D={st['max_D']:4d} | E_end={st['E_end']:.6f} "
            f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
            flush=True,
        )
        if sw in (1, 3, 4):
            info = save_mps_submission(As, order, out1024, gates=win_gates, compressed=False)
            print(f"  >>> Checkpoint saved (Stage 3B sw={sw}): {info['bytes']/1e9:.2f} GB", flush=True)
    s10b.close()
    shutil.rmtree(env1024, ignore_errors=True)

    # Stage 3C: 6 exact IEEE-754 FP32 1-site polish sweeps at D=1024
    print("  --- Stage 3C: 6 sweeps 1-site D=1024 (IEEE-754 FP32 polish) ---", flush=True)
    s10c = GpuDmrgSolver(
        W, max_D=1024, scratch_dir=env1024, max_krylov=18, allow_twosite=False,
        use_tf32=False, max_ram_gb=3.2,
    )
    for sw in range(6):
        st = s10c.sweep_1site(As, d_bond=1024, noise=0.0, max_iter=18, tol=1e-6, init_envs=(sw == 0))
        print(
            f"  [D1024 FP32 1s] sw={sw:2d} D={st['max_D']:4d} | E_end={st['E_end']:.6f} "
            f"its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
            flush=True,
        )
        if sw in (2, 5):
            info = save_mps_submission(As, order, out1024, gates=win_gates, compressed=False)
            print(f"  >>> Checkpoint saved (Stage 3C sw={sw}): {info['bytes']/1e9:.2f} GB", flush=True)
    s10c.close()
    shutil.rmtree(env1024, ignore_errors=True)

    print(f"\nTotal GPU campaign time: {(time.time() - t_all)/60.0:.2f} min", flush=True)
    print("Running official isolated /tmp/pc-check-p21/check.py verification (16 threads)...", flush=True)
    t_chk = time.time()
    verdict = run_official_checker(out1024, threads=16)
    print(f"Official check.py finished in {time.time() - t_chk:.1f}s:", flush=True)
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
