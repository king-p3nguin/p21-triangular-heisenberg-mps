"""Phase 4.2: Production D=1024 GPU Dense Real DMRG Campaign!

Warm-starts from the winning Phase 4.1 D=512 S^2-annealed checkpoint, scales to D=1024:
  Stage 1: 2 sweeps of 2-site D=1024 (use_tf32=True for fast 6.2 TFLOPS subspace growth)
  Stage 2: 5 sweeps of 2-site D=1024 (use_tf32=False exact IEEE-754 FP32)
  Stage 3: 6 sweeps of 1-site D=1024 (use_tf32=False monotonic variational polish)
Checkpoints cleanly after Stage 1, mid-Stage 2, Stage 2, and Stage 3, then runs the
official isolated /tmp/pc-check-p21/check.py verifier!
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from dmrg_engine import (
    GpuDmrgSolver,
    load_mps_from_submission,
    save_mps_submission,
)
from lattice import check_budget, load_bonds
from mpo_builder import build_exact_mpo


def run_official_checker(sub_dir: Path, threads: int = 16) -> dict:
    env = dict(**__import__("os").environ)
    env["RSI_CHECK_THREADS"] = str(threads)
    cmd = [sys.executable, "-I", "/tmp/pc-check-p21/check.py", str(sub_dir.resolve())]
    out = subprocess.check_output(cmd, cwd="/tmp/pc-check-p21", text=True, env=env)
    for line in reversed(out.splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"No JSON verdict from check.py:\n{out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-npz", type=str, required=True, help="Path to D=512 (or D=1024) checkpoint mps.npz")
    ap.add_argument("--out-dir", type=str, default="scratch/p4_1024_best", help="Output directory for D=1024 MPS")
    ap.add_argument("--tf32-sweeps", type=int, default=2)
    ap.add_argument("--fp32-2s-sweeps", type=int, default=5)
    ap.add_argument("--fp32-1s-sweeps", type=int, default=6)
    ap.add_argument("--max-ram-gb", type=float, default=3.2)
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args()

    bonds = load_bonds()
    As, order = load_mps_from_submission(args.init_npz)
    init_d = max(a.shape[2] for a in As)
    bud = check_budget(bonds, order, dmax=1024, real=True)
    print(f"=== PHASE 4.2: D=1024 PRODUCTION CAMPAIGN (init={args.init_npz}, init_D={init_d}) ===", flush=True)
    print(
        f"  Order: maxCut={bud['max_bond_cut']} avgCut={bud['avg_bond_cut']:.2f} "
        f"maxCh={bud['max_channels']}/96 flops1024={bud['flop_frac']*100:.1f}%",
        flush=True,
    )

    W = build_exact_mpo(bonds, order, compress_tol=1e-12)
    max_w = max(w.shape[3] for w in W[:-1])
    print(f"  Exact upper-triangular MPO: maxW={max_w}", flush=True)

    out_dir = Path(args.out_dir)
    env_dir = Path("scratch/env_prod_1024")
    shutil.rmtree(env_dir, ignore_errors=True)

    t_start = time.time()

    # Stage 1: Fast TF32 2-site growth sweeps (if init_d < 1024 and tf32_sweeps > 0)
    if args.tf32_sweeps > 0:
        print(f"\n--- Stage 1: {args.tf32_sweeps} sweeps 2-site D=1024 (TF32 fast growth) ---", flush=True)
        s1 = GpuDmrgSolver(
            W, max_D=1024, scratch_dir=env_dir, max_krylov=16, allow_twosite=True,
            use_tf32=True, max_ram_gb=args.max_ram_gb,
        )
        for sw in range(args.tf32_sweeps):
            st = s1.sweep_2site(As, d_bond=1024, noise=0.0, max_iter=14, tol=1e-5, init_envs=(sw == 0))
            print(
                f"  [S1-TF32 2s] sw={sw:2d} D={st['max_D']:4d} | E_end={st['E_end']:.6f} "
                f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
                flush=True,
            )
        s1.close()
        shutil.rmtree(env_dir, ignore_errors=True)
        info = save_mps_submission(As, order, out_dir, compressed=False)
        print(f"  >>> Checkpoint saved after Stage 1: {out_dir} ({info['bytes']/1e9:.2f} GB)", flush=True)

    # Stage 2: Exact IEEE-754 FP32 2-site sweeps
    if args.fp32_2s_sweeps > 0:
        print(f"\n--- Stage 2: {args.fp32_2s_sweeps} sweeps 2-site D=1024 (IEEE-754 FP32) ---", flush=True)
        s2 = GpuDmrgSolver(
            W, max_D=1024, scratch_dir=env_dir, max_krylov=16, allow_twosite=True,
            use_tf32=False, max_ram_gb=args.max_ram_gb,
        )
        for sw in range(args.fp32_2s_sweeps):
            st = s2.sweep_2site(As, d_bond=1024, noise=0.0, max_iter=16, tol=1e-6, init_envs=(sw == 0))
            print(
                f"  [S2-FP32 2s] sw={sw:2d} D={st['max_D']:4d} | E_end={st['E_end']:.6f} "
                f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
                flush=True,
            )
            if (sw + 1) % 2 == 0 or sw == args.fp32_2s_sweeps - 1:
                info = save_mps_submission(As, order, out_dir, compressed=False)
                print(f"  >>> Checkpoint saved (S2 sw={sw}): {info['bytes']/1e9:.2f} GB", flush=True)
        # Keep environments alive into Stage 3? Better free d_U1 (saves 640 MB VRAM) and rebuild R envs in ~30s!
        s2.close()
        shutil.rmtree(env_dir, ignore_errors=True)

    # Stage 3: Exact IEEE-754 FP32 1-site monotonic polish sweeps
    if args.fp32_1s_sweeps > 0:
        print(f"\n--- Stage 3: {args.fp32_1s_sweeps} sweeps 1-site D=1024 (IEEE-754 FP32 polish) ---", flush=True)
        s3 = GpuDmrgSolver(
            W, max_D=1024, scratch_dir=env_dir, max_krylov=18, allow_twosite=False,
            use_tf32=False, max_ram_gb=args.max_ram_gb,
        )
        for sw in range(args.fp32_1s_sweeps):
            st = s3.sweep_1site(As, d_bond=1024, noise=0.0, max_iter=18, tol=1e-6, init_envs=(sw == 0))
            print(
                f"  [S3-FP32 1s] sw={sw:2d} D={st['max_D']:4d} | E_end={st['E_end']:.6f} "
                f"its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
                flush=True,
            )
            if (sw + 1) % 3 == 0 or sw == args.fp32_1s_sweeps - 1:
                info = save_mps_submission(As, order, out_dir, compressed=False)
                print(f"  >>> Checkpoint saved (S3 sw={sw}): {info['bytes']/1e9:.2f} GB", flush=True)
        s3.close()
        shutil.rmtree(env_dir, ignore_errors=True)

    print(f"\nTotal GPU DMRG time: {(time.time() - t_start)/60.0:.2f} min", flush=True)
    if not args.skip_check:
        print("Running official isolated /tmp/pc-check-p21/check.py verification...", flush=True)
        t_chk = time.time()
        verdict = run_official_checker(out_dir, threads=16)
        print(f"Official check.py finished in {time.time() - t_chk:.1f}s:", flush=True)
        print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
