"""Phase 9 Championship Solver: Exact FP64-Gram GPU DMRG (D=512 -> D=1024) + Streaming Checkpoints.

Eliminates all bottlenecks from earlier D=1024 attempts:
  1. Uses exact FP64 Gram matrix + cusolverDnDsyevd (`fp64_gram=True`) on EVERY sweep (eliminating
     the FP32 squaring floor at p_1024 ~ 2e-8 that previously corrupted states 600..1024).
  2. Never uses TF32 (full IEEE-754 FP32 Lanczos + FP64 Gram).
  3. Streams checkpoints atomically (<32 MB extra RAM) via save_mps_submission and caps EnvStore
     RAM at 2.8 GB with disk spilling so peak host RAM stays safely under 7 GB.
  4. Follows converged 2-site sweeps with 1-site GPU DMRG polish sweeps (zero truncation, pure QR)
     and official isolated /tmp/pc-check-p21/check.py verification.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64


def load_gates_from_dir(sub_dir: Path) -> list[tuple[str, tuple[int, ...]]]:
    cp = sub_dir / "clifford.txt"
    if not cp.exists():
        return []
    gates: list[tuple[str, tuple[int, ...]]] = []
    for ln in cp.read_text().splitlines():
        ln = ln.split("#", 1)[0].strip()
        if not ln or ln.upper() == "TICK":
            continue
        parts = ln.split()
        name = parts[0].upper()
        qs = [int(x) for x in parts[1:]]
        if len(qs) == 1:
            gates.append((name, (qs[0],)))
        else:
            for i in range(0, len(qs), 2):
                gates.append((name, (qs[i], qs[i + 1])))
    return gates


def run_official_checker(sub_dir: Path, threads: int = 16) -> tuple[dict, str]:
    env = dict(os.environ)
    env["RSI_CHECK_THREADS"] = str(threads)
    cmd = [sys.executable, "-I", "/tmp/pc-check-p21/check.py", str(sub_dir.resolve())]
    out = subprocess.check_output(cmd, cwd="/tmp/pc-check-p21", text=True, env=env)
    for line in reversed(out.splitlines()):
        if line.strip().startswith("{"):
            return json.loads(line), out
    raise RuntimeError(f"No JSON verdict in check.py output:\n{out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-dir", type=str, required=True)
    ap.add_argument("--out-512", type=str, default="scratch/p9_champ_512")
    ap.add_argument("--out-1024", type=str, default="scratch/p9_champ_1024")
    ap.add_argument("--skip-512", action="store_true")
    ap.add_argument("--sweeps-512-2s", type=int, default=6)
    ap.add_argument("--sweeps-512-1s", type=int, default=5)
    ap.add_argument("--sweeps-1024-2s", type=int, default=14)
    ap.add_argument("--sweeps-1024-1s", type=int, default=8)
    ap.add_argument("--tol-stop-2s", type=float, default=0.0005)
    ap.add_argument("--energy-shift", type=float, default=298.5)
    ap.add_argument("--noise-1024", type=str, default="3e-6,1e-6")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args()
    noise_list = [float(x) for x in args.noise_1024.split(",") if x.strip()] if args.noise_1024 else []

    t_all = time.time()
    bonds = load_bonds()
    init_dir = Path(args.init_dir)
    As, order = load_mps_from_submission(init_dir / "mps.npz")
    gates = load_gates_from_dir(init_dir)

    bud512 = check_budget(bonds, order, gates=gates, dmax=512, real=True)
    bud1024 = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    max_w = max(w.shape[3] for w in W[:-1])
    init_d = max(a.shape[2] for a in As)
    print(
        f"================ PHASE 9 CHAMPIONSHIP RUN (init={init_dir}, init_D={init_d}) ================\n"
        f"  gates={len(gates)}, maxW={max_w}, maxCh={bud1024['max_channels']}/96, "
        f"fl512={bud512['flop_frac']*100:.2f}%, fl1024={bud1024['flop_frac']*100:.2f}%, fits1024={bud1024['fits']}",
        flush=True,
    )
    assert bud1024["fits"], "Circuit exceeds check.py budget at D=1024!"

    # ---------------- STAGE A: D = 512 ----------------
    out512 = Path(args.out_512)
    if not args.skip_512:
        print(f"\n--- STAGE A: D=512 ({args.sweeps_512_2s}x 2s + {args.sweeps_512_1s}x 1s, fp64_gram=True) ---", flush=True)
        env512 = Path("scratch/env_p9_512")
        shutil.rmtree(env512, ignore_errors=True)
        s5 = GpuDmrgSolver(
            W, max_D=512, scratch_dir=env512, max_krylov=18, allow_twosite=True,
            use_tf32=False, max_ram_gb=2.8, fp64_gram=True, energy_shift=min(args.energy_shift, 297.5),
        )
        for sw in range(args.sweeps_512_2s):
            st = s5.sweep_2site(As, d_bond=512, noise=0.0, max_iter=16, tol=1e-6, init_envs=(sw == 0))
            print(
                f"  [D512 2s] sw={sw:2d} D={st['max_D']:3d} | E_end={st['E_end']:.6f} "
                f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
                flush=True,
            )
        for sw in range(args.sweeps_512_1s):
            st = s5.sweep_1site(As, d_bond=512, noise=0.0, max_iter=18, tol=1e-6, init_envs=False)
            print(
                f"  [D512 1s] sw={sw:2d} D={st['max_D']:3d} | E_end={st['E_end']:.6f} "
                f"its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
                flush=True,
            )
        s5.close()
        shutil.rmtree(env512, ignore_errors=True)
        gc.collect()
        e512_f64, _ = eval_mpo_expectation_f64(As, W)
        info512 = save_mps_submission(As, order, out512, gates=gates, compressed=False)
        print(
            f"  >>> STAGE A D=512 EXACT FP64 E = {e512_f64:.10f} "
            f"(saved {out512} {info512['bytes']/1e6:.1f} MB)",
            flush=True,
        )

    # ---------------- STAGE B: D = 1024 2-SITE (EXACT FP64 GRAM!) ----------------
    out1024 = Path(args.out_1024)
    env1024 = Path("scratch/env_p9_1024")
    shutil.rmtree(env1024, ignore_errors=True)
    print(
        f"\n--- STAGE B: D=1024 2-SITE (up to {args.sweeps_1024_2s} sw, fp64_gram=True, "
        f"energy_shift={args.energy_shift}, noise={noise_list}) ---",
        flush=True,
    )
    s10 = GpuDmrgSolver(
        W, max_D=1024, scratch_dir=env1024, max_krylov=16, allow_twosite=True,
        use_tf32=False, max_ram_gb=2.6, fp64_gram=True, energy_shift=args.energy_shift,
    )
    prev_e = 1e9
    small_drop_streak = 0
    for sw in range(args.sweeps_1024_2s):
        ns = noise_list[sw] if sw < len(noise_list) else 0.0
        st = s10.sweep_2site(As, d_bond=1024, noise=ns, max_iter=16, tol=1e-6, init_envs=(sw == 0))
        dE = st["E_end"] - prev_e if sw > 0 else 0.0
        print(
            f"  [D1024 2s] sw={sw:2d} ns={ns:.0e} D={st['max_D']:4d} | E_end={st['E_end']:.6f} (dE={dE:+.5f}) "
            f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
            flush=True,
        )
        if sw in (1, 3, 5, 7, 9, 11) or sw == args.sweeps_1024_2s - 1:
            info = save_mps_submission(As, order, out1024, gates=gates, compressed=False)
            print(f"    >>> Atomic checkpoint saved (2s sw={sw}): {info['bytes']/1e9:.2f} GB", flush=True)
        if sw >= max(4, len(noise_list) + 2) and abs(dE) < args.tol_stop_2s:
            small_drop_streak += 1
            if small_drop_streak >= 2:
                print(f"    >>> 2-site converged (|dE| < {args.tol_stop_2s} for 2 sweeps); advancing to 1-site polish!", flush=True)
                info = save_mps_submission(As, order, out1024, gates=gates, compressed=False)
                break
        else:
            small_drop_streak = 0
        prev_e = st["E_end"]
    s10.close()
    shutil.rmtree(env1024, ignore_errors=True)
    gc.collect()

    # ---------------- STAGE C: D = 1024 1-SITE POLISH ----------------
    print(f"\n--- STAGE C: D=1024 1-SITE POLISH ({args.sweeps_1024_1s} sw, pure QR, zero truncation) ---", flush=True)
    s10_1 = GpuDmrgSolver(
        W, max_D=1024, scratch_dir=env1024, max_krylov=20, allow_twosite=False,
        use_tf32=False, max_ram_gb=2.6, fp64_gram=True, energy_shift=args.energy_shift,
    )
    prev_e1 = 1e9
    for sw in range(args.sweeps_1024_1s):
        st = s10_1.sweep_1site(As, d_bond=1024, noise=0.0, max_iter=20, tol=1e-6, init_envs=(sw == 0))
        dE = st["E_end"] - prev_e1 if sw > 0 else 0.0
        print(
            f"  [D1024 1s] sw={sw:2d} D={st['max_D']:4d} | E_end={st['E_end']:.6f} (dE={dE:+.5f}) "
            f"its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
            flush=True,
        )
        if sw in (2, 5, args.sweeps_1024_1s - 1):
            info = save_mps_submission(As, order, out1024, gates=gates, compressed=False)
            print(f"    >>> Atomic checkpoint saved (1s sw={sw}): {info['bytes']/1e9:.2f} GB", flush=True)
        if sw >= 3 and abs(dE) < 3e-4:
            print("    >>> 1-site converged!", flush=True)
            info = save_mps_submission(As, order, out1024, gates=gates, compressed=False)
            break
        prev_e1 = st["E_end"]
    s10_1.close()
    shutil.rmtree(env1024, ignore_errors=True)
    del As
    gc.collect()

    print(f"\nTotal GPU campaign time: {(time.time() - t_all)/60.0:.2f} min", flush=True)
    if args.skip_check:
        print("Skipping check.py (--skip-check set).", flush=True)
        return
    print(f"Running official isolated /tmp/pc-check-p21/check.py verification ({args.threads} threads)...", flush=True)
    t_chk = time.time()
    verdict, full_out = run_official_checker(out1024, threads=args.threads)
    print(f"Official check.py finished in {time.time() - t_chk:.1f}s:", flush=True)
    print(json.dumps(verdict, indent=2), flush=True)
    (out1024 / "check_output.txt").write_text(full_out)


if __name__ == "__main__":
    main()
