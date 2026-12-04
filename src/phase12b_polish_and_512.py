"""Phase 12B: Online trunc(256) SWAP + Cl_2(R) Polish on `sa_exact_logd_lo` -> Stage A D=512 Gate.

1. Starts from `scratch/p12_best_256` (E256 = -295.802938, maxS = 2.932, ch = 41/96, W = 38).
2. Runs exact trunc(256)-minimizing online SWAP sweeps, then full Cl_2(R) sweeps (capped at
   maxCh <= 50, maxW <= 40 for ultra-fast D=1024), keeping the strictly lowest-E256 variant.
3. Advances to D=512 (6x 2-site + 5x 1-site, exact fp64_gram=True) and evaluates exact FP64 energy
   to gate whether to run full D=1024 championship (benchmark: p11_champ_512 = -297.233887).
"""

from __future__ import annotations

import gc
import shutil
import time
from pathlib import Path

from dmrg_engine import (
    GpuDmrgSolver,
    load_mps_from_submission,
    save_mps_submission,
)
from lattice import check_budget, load_bonds
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64
from phase7_online_camps import (
    IncrementalBudgetTracker,
    commute_swaps_into_order,
    get_exact_real_cl2_cosets,
)
from phase8c_order_polish import online_trunc_sweep


def main():
    t0 = time.time()
    bonds = load_bonds()
    As, order = load_mps_from_submission("scratch/p12_best_256/mps.npz")
    gates: list[tuple[str, tuple[int, ...]]] = []
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    e0, _ = eval_mpo_expectation_f64(As, W)
    print(f"=== PHASE 12B: Init scratch/p12_best_256 | E256 = {e0:.8f} ===", flush=True)

    all_cosets = get_exact_real_cl2_cosets()
    swap_cosets = [c for c in all_cosets if c[1] in ([], [("SWAP", (0, 1))])]

    best_e = e0
    best_As = [a.copy() for a in As]
    best_ord = list(order)
    best_gates: list[tuple[str, tuple[int, ...]]] = []

    # Pass 1: Online SWAP polish
    for sw in range(5):
        tracker = IncrementalBudgetTracker(bonds, order, gates, dmax_target=1024)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        s = GpuDmrgSolver(W, max_D=256, max_krylov=16, allow_twosite=True, fp64_gram=True)
        if s.max_W < 64:
            s.gpu.lib.dmrg_init(256, 64, 16, 1, 0)
            s.max_W = 64
        st = online_trunc_sweep(
            s, tracker, As, swap_cosets, 256, max_ch_limit=46, max_w_limit=40, min_rel_drop=0.015
        )
        s.close()
        order, gates = commute_swaps_into_order(order, tracker.gates)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        ef, _ = eval_mpo_expectation_f64(As, W)
        bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
        max_w = max(w.shape[3] for w in W[:-1])
        print(
            f"  [SWAP sw={sw}] sw={st['n_sw']:2d} ch={bud['max_channels']:2d}/96 W={max_w:2d} "
            f"| E256={ef:.6f} trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} ({st['time_s']:.1f}s)",
            flush=True,
        )
        if ef < best_e:
            best_e, best_As, best_ord, best_gates = ef, [a.copy() for a in As], list(order), list(gates)
        if st["n_sw"] == 0:
            break

    # Polish SWAP-only state before trying Cl_2(R)
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    s = GpuDmrgSolver(W, max_D=256, max_krylov=18, allow_twosite=True, fp64_gram=True)
    for sw in range(2):
        s.sweep_2site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, init_envs=False)
    s.close()
    ef_sw, _ = eval_mpo_expectation_f64(As, W)
    print(f"  [SWAP polished] E256={ef_sw:.8f}", flush=True)
    if ef_sw < best_e:
        best_e, best_As, best_ord, best_gates = ef_sw, [a.copy() for a in As], list(order), list(gates)

    # Pass 2: Online Cl_2(R) polish (strictly capped at maxCh <= 50, maxW <= 40)
    for sw in range(3):
        tracker = IncrementalBudgetTracker(bonds, order, gates, dmax_target=1024)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        s = GpuDmrgSolver(W, max_D=256, max_krylov=16, allow_twosite=True, fp64_gram=True)
        if s.max_W < 64:
            s.gpu.lib.dmrg_init(256, 64, 16, 1, 0)
            s.max_W = 64
        st = online_trunc_sweep(
            s, tracker, As, all_cosets, 256, max_ch_limit=50, max_w_limit=40, min_rel_drop=0.025
        )
        s.close()
        order, gates = commute_swaps_into_order(order, tracker.gates)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        ef, _ = eval_mpo_expectation_f64(As, W)
        bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
        max_w = max(w.shape[3] for w in W[:-1])
        print(
            f"  [CL2  sw={sw}] sw={st['n_sw']:2d} ent={st['n_ent']:2d} g={len(gates):2d} ch={bud['max_channels']:2d}/96 W={max_w:2d} "
            f"| E256={ef:.6f} trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} ({st['time_s']:.1f}s)",
            flush=True,
        )
        if st["n_sw"] + st["n_ent"] == 0:
            break

    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    s = GpuDmrgSolver(W, max_D=256, max_krylov=18, allow_twosite=True, fp64_gram=True)
    for sw in range(2):
        s.sweep_2site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, init_envs=False)
    s.close()
    ef_cl, _ = eval_mpo_expectation_f64(As, W)
    print(f"  [CL2  polished] E256={ef_cl:.8f} (gates={len(gates)})", flush=True)
    if ef_cl < best_e:
        best_e, best_As, best_ord, best_gates = ef_cl, [a.copy() for a in As], list(order), list(gates)

    W_best = build_exact_mpo(bonds, best_ord, gates=best_gates, compress_tol=1e-12)
    bud = check_budget(bonds, best_ord, gates=best_gates, dmax=1024, real=True)
    max_w = max(w.shape[3] for w in W_best[:-1])
    save_mps_submission(best_As, best_ord, "scratch/p12b_super_256", gates=best_gates, compressed=False)
    print(
        f"\n>>> BEST D=256 SAVED (scratch/p12b_super_256): E256={best_e:.8f} | gates={len(best_gates)} "
        f"ch={bud['max_channels']}/96 W={max_w} fl1024={bud['flop_frac']*100:.2f}%",
        flush=True,
    )

    # Stage A: D=512 exact FP64-Gram gate against p11_champ_512 (-297.233887)
    print("\n--- STAGE A: D=512 (6x 2s + 5x 1s, fp64_gram=True) ---", flush=True)
    env512 = Path("scratch/env_p12b_512")
    shutil.rmtree(env512, ignore_errors=True)
    As5 = [a.copy() for a in best_As]
    s5 = GpuDmrgSolver(
        W_best, max_D=512, scratch_dir=env512, max_krylov=18, allow_twosite=True,
        use_tf32=False, max_ram_gb=2.8, fp64_gram=True,
    )
    for sw in range(6):
        st = s5.sweep_2site(As5, d_bond=512, noise=0.0, max_iter=16, tol=1e-6, init_envs=(sw == 0))
        print(
            f"  [D512 2s] sw={sw:2d} D={st['max_D']:3d} | E_end={st['E_end']:.6f} "
            f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
            flush=True,
        )
    for sw in range(5):
        st = s5.sweep_1site(As5, d_bond=512, noise=0.0, max_iter=18, tol=1e-6, init_envs=False)
        print(
            f"  [D512 1s] sw={sw:2d} D={st['max_D']:3d} | E_end={st['E_end']:.6f} "
            f"its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
            flush=True,
        )
    s5.close()
    shutil.rmtree(env512, ignore_errors=True)
    gc.collect()
    e512_f64, _ = eval_mpo_expectation_f64(As5, W_best)
    info512 = save_mps_submission(As5, best_ord, "scratch/p12b_champ_512", gates=best_gates, compressed=False)
    print(
        f"\n>>> PHASE 12B D=512 EXACT FP64 E = {e512_f64:.10f} "
        f"(vs p11_champ_512 = -297.2338870000, delta = {e512_f64 - (-297.233887):+.6f}, "
        f"saved {info512['bytes']/1e6:.1f} MB, total {(time.time()-t0)/60:.2f} min)",
        flush=True,
    )


if __name__ == "__main__":
    main()
