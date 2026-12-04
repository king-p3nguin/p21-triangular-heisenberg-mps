"""End-to-End Self-Contained From-Scratch Reproduction Pipeline for Problem 21.

Reproduces our winning Hilbert-blob 3-wide micro-zigzag ordering + C_2-symmetric obtuse-corner
Clifford (6 gates: CX/CZ/H on (0,1)-(0,0) and (11,10)-(11,11)) + Fixed-MPO Shifted-H Exact-FP64
DMRG Championship from zero (requires zero pre-existing scratch checkpoints):

  Stage 1: Bootstrap a D=256 state on clean 2-wide diagonal ribbon and measure all 385 exact
           bond correlations C_ij = <X_i X_j + Y_i Y_j + Z_i Z_j> (C_2 + reflection symmetrized).
  Stage 2: Run C++17 Simulated Annealing (`src/sa_order_fast`) optimizing exponential weighted
           edge-cut + vertex-cut + high-locality w_logd (producing a 3-wide micro-zigzag
           Hilbert-blob diagonal ordering with compact 4x4 corner blocks and max_channels <= 41).
  Stage 3: Optimize D=256 with fixed sqrt(2)-normalized MPO (max|W|~1.6) + energy shift + decaying
           White perturbative noise, then run online trunc(256) SWAP + Cl_2(R) polish.
  Stage 4: Scale to D=512 (exact FP64 Gram + cublasDgemm + Shifted-H + White noise) + online
           trunc(512) SWAP + Cl_2(R) polish.
  Stage 5: Scale to D=1024 championship (2-site with exact FP64 Gram/GEMM + Shifted-H + 1-site
           pure-QR polish) and verify via isolated /tmp/pc-check-p21/check.py.
"""

from __future__ import annotations

import argparse
import gc
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from dmrg_engine import (
    GpuDmrgSolver,
    make_120_deg_mps,
    save_mps_submission,
)
from exp_camps_and_proj import make_ribbon
from exp_phase3b_basins import eval_s2_f64
from lattice import check_budget, coord_site, load_bonds, site_coords
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64
from phase7_online_camps import (
    IncrementalBudgetTracker,
    commute_swaps_into_order,
    get_exact_real_cl2_cosets,
)
from phase8c_order_polish import online_trunc_sweep
from phase12_exp_order_lab import measure_exact_bond_correlations


def make_micro_zigzag_ribbon(w: int = 4, shift: int = 0) -> list[int]:
    """Construct a w-wide diagonal ribbon with transverse micro-zigzags along each rung."""
    bands: dict[int, list[int]] = {}
    for x in range(12):
        for y in range(12):
            bi = (x - y + 11 + shift) // w
            bands.setdefault(bi, []).append(coord_site(x, y))
    out: list[int] = []
    for idx, bi in enumerate(sorted(bands.keys())):
        rungs: dict[int, list[int]] = {}
        for s in bands[bi]:
            x, y = site_coords(s)
            rungs.setdefault((x + y) // 2, []).append(s)
        rkeys = sorted(rungs.keys())
        if idx % 2 == 1:
            rkeys.reverse()
        for ridx, rk in enumerate(rkeys):
            rpts = sorted(
                rungs[rk],
                key=lambda s: (site_coords(s)[0] - site_coords(s)[1], site_coords(s)[0] + site_coords(s)[1]),
            )
            if ridx % 2 == 1:
                rpts.reverse()
            out.extend(rpts)
    assert len(out) == 144 and len(set(out)) == 144
    return out


def symmetrize_correlations(
    bonds: list[tuple[int, int]], corrs: dict[tuple[int, int], float]
) -> dict[tuple[int, int], float]:
    """Symmetrize measured bond correlations under the 12x12 rhombus C2 & reflection group."""
    def canon(u: int, v: int) -> tuple[int, int]:
        return (u, v) if u < v else (v, u)

    def maps(s: int) -> list[int]:
        x, y = site_coords(s)
        return [
            coord_site(x, y),
            coord_site(y, x),
            coord_site(11 - x, 11 - y),
            coord_site(11 - y, 11 - x),
        ]

    base = {canon(u, v): abs(val) for (u, v), val in corrs.items()}
    sym: dict[tuple[int, int], float] = {}
    for u, v in bonds:
        mu, mv = maps(u), maps(v)
        vals = [base[canon(a, b)] for a, b in zip(mu, mv) if canon(a, b) in base]
        sym[(u, v)] = float(np.mean(vals))
    return sym


def run_d256_pin_noise(bonds, order: list[int], seed: int = 19) -> tuple[float, list[np.ndarray]]:
    W = build_exact_mpo(bonds, order, gates=[], compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.1, seed=seed)
    W_pin = build_exact_mpo(bonds, order, gates=[], pinning_h=0.25, compress_tol=1e-12)
    sp = GpuDmrgSolver(W_pin, max_D=64, allow_twosite=True, fp64_gram=False, energy_shift=296.0)
    sp.sweep_2site(As, d_bond=32, noise=1e-4, max_iter=16, init_envs=True)
    sp.sweep_2site(As, d_bond=64, noise=1e-5, max_iter=16, init_envs=False)
    sp.close()

    s = GpuDmrgSolver(W, max_D=256, allow_twosite=True, fp64_gram=False, energy_shift=296.0)
    for sw, (db, ns) in enumerate([
        (64, 1e-5), (128, 3e-5), (128, 1e-5), (128, 0.0),
        (256, 1e-5), (256, 3e-6), (256, 0.0), (256, 0.0), (256, 0.0), (256, 0.0),
    ]):
        s.sweep_2site(As, d_bond=db, noise=ns, max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, init_envs=False)
    s.close()
    ef, _ = eval_mpo_expectation_f64(As, W)
    return ef, As


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="submission")
    ap.add_argument("--work-dir", type=str, default="scratch/repro_run")
    ap.add_argument("--sa-steps", type=int, default=3000000)
    ap.add_argument("--sa-seed", type=int, default=3003)
    ap.add_argument("--skip-1024", action="store_true")
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    bonds = load_bonds()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    src_dir = Path(__file__).resolve().parent
    sa_bin = src_dir / "sa_order_fast"
    if not sa_bin.exists():
        subprocess.check_call(
            ["g++", "-O3", "-std=c++17", str(src_dir / "sa_order_fast.cpp"), "-o", str(sa_bin)]
        )

    # ---------------- STAGE 1: Bootstrap exact 385-bond correlations ----------------
    print("=== STAGE 1: Bootstrap D=256 Exact Bond Correlations ===", flush=True)
    ord_boot = make_ribbon(2, 0, False)
    e_boot, As_boot = run_d256_pin_noise(bonds, ord_boot, seed=19)
    corrs = measure_exact_bond_correlations(As_boot, ord_boot, bonds)
    assert abs(sum(corrs.values()) - e_boot) < 1e-8
    sym_w = symmetrize_correlations(bonds, corrs)
    deg = [0] * 144
    for i, j in bonds:
        deg[i] += 1
        deg[j] += 1
    bulk_mean = float(np.mean([sym_w[(i, j)] for i, j in bonds if deg[i] == 6 and deg[j] == 6]))
    edges_path = work / "sa_edges_sym.txt"
    with edges_path.open("w") as f:
        for i, j in bonds:
            f.write(f"{i} {j} {max(0.2, sym_w[(i, j)] / bulk_mean):.6f}\n")
    print(f"  Bootstrap D=256 E={e_boot:.6f}, bulk_mean|C|={bulk_mean:.4f}", flush=True)

    # ---------------- STAGE 2: C++ SA Hilbert-Blob Micro-Zigzag Ordering ----------------
    print("\n=== STAGE 2: C++17 SA High-Locality Micro-Zigzag Ordering ===", flush=True)
    init_mz4 = make_micro_zigzag_ribbon(4, 0)
    init_path = work / "init_mz4.txt"
    out_ord_path = work / "best_sa_order.txt"
    init_path.write_text(" ".join(map(str, init_mz4)) + "\n")
    sa_out = subprocess.check_output(
        [
            str(sa_bin), str(edges_path), str(init_path), str(out_ord_path),
            str(args.sa_steps), str(args.sa_seed), "0.45", "5.00", "0.03", "0.0", "16",
        ],
        text=True,
    )
    print(sa_out.strip(), flush=True)
    order = [int(x) for x in out_ord_path.read_text().split()]

    # ---------------- STAGE 3: D=256 + Online trunc(256) SWAP & Cl_2(R) Polish ----------------
    print("\n=== STAGE 3: D=256 Optimization + Online trunc(256) SWAP & Cl_2(R) Polish ===", flush=True)
    e256, As = run_d256_pin_noise(bonds, order, seed=19)
    print(f"  Initial SA order D=256 E={e256:.6f}, <S^2>={eval_s2_f64(As):.3f}", flush=True)

    # Pre-polish with exact FP64 Gram/GEMM before online SWAP/Cl_2(R) search
    W = build_exact_mpo(bonds, order, gates=[], compress_tol=1e-12)
    s0 = GpuDmrgSolver(W, max_D=256, max_krylov=18, allow_twosite=True, fp64_gram=True, energy_shift=296.0)
    for sw, ns in enumerate([3e-6, 1e-6, 0.0]):
        s0.sweep_2site(As, d_bond=256, noise=ns, max_iter=16, init_envs=(sw == 0))
    for _ in range(2):
        s0.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, init_envs=False)
    s0.close()
    e_pre, _ = eval_mpo_expectation_f64(As, W)
    print(f"  [Pre-polish FP64] E256={e_pre:.8f}, <S^2>={eval_s2_f64(As):.3f}", flush=True)

    all_cosets = get_exact_real_cl2_cosets()
    swap_cosets = [c for c in all_cosets if c[1] in ([], [("SWAP", (0, 1))])]
    gates: list[tuple[str, tuple[int, ...]]] = []
    best_e, best_As, best_ord, best_gates = e_pre, [a.copy() for a in As], list(order), list(gates)

    for label, cosets, n_sw, ch_lim, w_lim, rdrop in [
        ("SWAP256", swap_cosets, 4, 48, 42, 0.015),
        ("CL2_256", all_cosets,  2, 54, 44, 0.025),
    ]:
        for sw in range(n_sw):
            tracker = IncrementalBudgetTracker(bonds, order, gates, dmax_target=1024)
            W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
            s = GpuDmrgSolver(W, max_D=256, max_krylov=16, allow_twosite=True, fp64_gram=True, energy_shift=296.0)
            if s.max_W < 64:
                s.gpu.lib.dmrg_init(256, 64, 16, 1, 0)
                s.max_W = 64
            st = online_trunc_sweep(s, tracker, As, cosets, 256, max_ch_limit=ch_lim, max_w_limit=w_lim, min_rel_drop=rdrop)
            s.close()
            order, gates = commute_swaps_into_order(order, tracker.gates)
            W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
            ef, _ = eval_mpo_expectation_f64(As, W)
            print(f"  [{label} sw={sw}] sw={st['n_sw']} ent={st['n_ent']} g={len(gates)} E256={ef:.6f}", flush=True)
            if st["n_sw"] + st["n_ent"] == 0:
                break
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        s = GpuDmrgSolver(W, max_D=256, max_krylov=18, allow_twosite=True, fp64_gram=True, energy_shift=296.0)
        for sw in range(2):
            s.sweep_2site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
        for _ in range(2):
            s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, init_envs=False)
        s.close()
        ef_pol, _ = eval_mpo_expectation_f64(As, W)
        print(f"  [{label} polished] E256={ef_pol:.8f} (gates={len(gates)})", flush=True)
        if ef_pol < best_e:
            best_e, best_As, best_ord, best_gates = ef_pol, [a.copy() for a in As], list(order), list(gates)

    As, order, gates = best_As, best_ord, best_gates
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    save_mps_submission(As, order, work / "stage3_256", gates=gates, compressed=False)
    print(f"  >>> Stage 3 D=256 E={best_e:.8f} (gates={len(gates)})", flush=True)

    # ---------------- STAGE 4: D=512 + Online trunc(512) Polish ----------------
    print("\n=== STAGE 4: D=512 (Fixed MPO + Shifted-H + White Noise + trunc(512) Polish) ===", flush=True)
    env512 = work / "env512"
    shutil.rmtree(env512, ignore_errors=True)
    s5 = GpuDmrgSolver(
        W, max_D=512, scratch_dir=env512, max_krylov=18, allow_twosite=True,
        max_ram_gb=2.8, fp64_gram=True, energy_shift=297.5,
    )
    for sw, ns in enumerate([1e-5, 3e-6, 1e-6, 0.0, 0.0, 0.0, 0.0, 0.0]):
        st = s5.sweep_2site(As, d_bond=512, noise=ns, max_iter=16, tol=1e-6, init_envs=(sw == 0))
        print(f"  [D512 2s sw={sw}] ns={ns:.0e} E={st['E_end']:.6f} maxS={st['max_S']:.3f} ({st['time_s']:.1f}s)", flush=True)
    for sw in range(4):
        st = s5.sweep_1site(As, d_bond=512, noise=0.0, max_iter=18, tol=1e-6, init_envs=False)
        print(f"  [D512 1s sw={sw}] E={st['E_end']:.6f} ({st['time_s']:.1f}s)", flush=True)
    s5.close()
    shutil.rmtree(env512, ignore_errors=True)

    # 1 online trunc(512) SWAP pass
    tracker = IncrementalBudgetTracker(bonds, order, gates, dmax_target=1024)
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    s5p = GpuDmrgSolver(
        W, max_D=512, scratch_dir=env512, max_krylov=16, allow_twosite=True,
        max_ram_gb=2.8, fp64_gram=True, energy_shift=297.5,
    )
    if s5p.max_W < 56:
        s5p.gpu.lib.dmrg_init(512, 56, 16, 1, 0)
        s5p.max_W = 56
    st = online_trunc_sweep(s5p, tracker, As, swap_cosets, 512, max_ch_limit=50, max_w_limit=41, min_rel_drop=0.02)
    s5p.close()
    shutil.rmtree(env512, ignore_errors=True)
    order, gates = commute_swaps_into_order(order, tracker.gates)
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    if st["n_sw"] > 0:
        s5f = GpuDmrgSolver(
            W, max_D=512, scratch_dir=env512, max_krylov=18, allow_twosite=True,
            max_ram_gb=2.8, fp64_gram=True, energy_shift=297.5,
        )
        for sw in range(3):
            s5f.sweep_2site(As, d_bond=512, noise=0.0, max_iter=16, tol=1e-6, init_envs=(sw == 0))
        for _ in range(2):
            s5f.sweep_1site(As, d_bond=512, noise=0.0, max_iter=18, tol=1e-6, init_envs=False)
        s5f.close()
        shutil.rmtree(env512, ignore_errors=True)
    e512, _ = eval_mpo_expectation_f64(As, W)
    dir512 = work / "stage4_512"
    save_mps_submission(As, order, dir512, gates=gates, compressed=False)
    bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
    print(
        f"  >>> Stage 4 D=512 Exact FP64 E={e512:.10f} | gates={len(gates)} ch={bud['max_channels']}/96 fl1024={bud['flop_frac']*100:.2f}%",
        flush=True,
    )
    del As
    gc.collect()

    if args.skip_1024:
        print(f"Done through Stage 4 in {(time.time() - t_all)/60:.2f} min.", flush=True)
        return

    # ---------------- STAGE 5: D=1024 Championship ----------------
    print("\n=== STAGE 5: Launching D=1024 Championship (phase9_championship.py) ===", flush=True)
    cmd = [
        sys.executable, str(src_dir / "phase9_championship.py"),
        "--init-dir", str(dir512), "--skip-512",
        "--out-1024", args.out_dir,
        "--sweeps-1024-2s", "14", "--sweeps-1024-1s", "8",
        "--tol-stop-2s", "0.0005", "--energy-shift", "298.5", "--noise-1024", "2e-6",
    ]
    if args.skip_check:
        cmd.append("--skip-check")
    subprocess.check_call(cmd)
    print(f"Full pipeline completed in {(time.time() - t_all)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
