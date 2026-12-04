"""Phase 10D: Refine the -295.7362 `fix_142_36` Ordering Breakthrough (~5 min on GPU).

1. Tests two clean-flank variants at D=256 against `fix_142_36` (-295.7362):
   - `fix_clean_top`: replaces k=0..32 spaghetti in `fix_142_36` with clean 2-wide diagonal bands.
   - `rib_w2_fixed_corners`: `clean_rib_w2` with the same corner fixes (11,10) and (3,0).
2. Runs exact trunc(256)-minimizing online SWAP + Cl_2(R) polish directly on the best D=256 state
   (keeping maxW <= 40, maxCh <= 56 for blazing-fast D=512 -> D=1024 convergence!), saving to
   `scratch/p10d_super_256` ready for Phase 11 Championship D=512 -> D=1024!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from dmrg_engine import (
    GpuDmrgSolver,
    load_mps_from_submission,
    make_120_deg_mps,
    save_mps_submission,
)
from exp_phase3b_basins import build_h_plus_lambda_s2_mpo
from lattice import check_budget, load_bonds, site_coords
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64
from phase7_online_camps import (
    IncrementalBudgetTracker,
    commute_swaps_into_order,
    get_exact_real_cl2_cosets,
)
from phase8c_order_polish import online_trunc_sweep


def run_d256_s2(bonds, name, order):
    t0 = time.time()
    W = build_exact_mpo(bonds, order, gates=[], compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.15, seed=19)
    for lam, dbs in [(0.4, [64, 128, 128]), (0.15, [128, 256, 256]), (0.04, [256, 256])]:
        Wl = build_h_plus_lambda_s2_mpo(W, lam)
        s = GpuDmrgSolver(Wl, max_D=256, allow_twosite=True, fp64_gram=False)
        for sw, db in enumerate(dbs):
            s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
        s.close()
    s = GpuDmrgSolver(W, max_D=256, allow_twosite=True, fp64_gram=True)
    for sw in range(5):
        s.sweep_2site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, init_envs=False)
    ef, _ = eval_mpo_expectation_f64(As, W)
    maxS = float(np.max(s.bond_entropies))
    s.close()
    bud = check_budget(bonds, order, gates=[], dmax=1024, real=True)
    print(
        f"  [{name:22s}] ch={bud['max_channels']:2d}/96 W={max(w.shape[3] for w in W[:-1]):2d} "
        f"| E256={ef:.6f} maxS={maxS:.3f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return ef, As


def main():
    bonds = load_bonds()
    As_best, ord_best = load_mps_from_submission("scratch/p10c_best_256/mps.npz")
    W_b = build_exact_mpo(bonds, ord_best, gates=[], compress_tol=1e-12)
    e_best, _ = eval_mpo_expectation_f64(As_best, W_b)
    print(f"=== PHASE 10D: REFINING fix_142_36 (init E256 = {e_best:.6f}) ===", flush=True)

    # Variant 1: clean_rib_w2 with (11,10)=142 -> pos 56 and (3,0)=36 -> pos 81!
    o_rib = list(json.loads(Path("scratch/phase8b_orders.json").read_text())["clean_rib_w2"])
    o_rib.remove(142); o_rib.insert(56, 142)
    o_rib.remove(36); o_rib.insert(81, 36)
    e_rib, As_rib = run_d256_s2(bonds, "rib_w2_fixed_corners", o_rib)
    if e_rib < e_best:
        e_best, As_best, ord_best = e_rib, As_rib, o_rib

    # Variant 2: fix_142_36 with clean top triangle (re-sort sites in ord_best[:33] cleanly by 2-diag ribbon!)
    top33 = list(ord_best[:33])
    # Group top33 by diagonal bands: [-11,-10], [-9,-8], [-7,-6], [-5,-4]
    by_d = {}
    for s in top33:
        x, y = site_coords(s)
        by_d.setdefault(x - y, []).append(s)
    clean_top = []
    ds_sorted = sorted(by_d.keys())
    for bi, start in enumerate(range(0, len(ds_sorted), 2)):
        pts = [s for d in ds_sorted[start : start + 2] for s in by_d[d]]
        sgn = 1 if bi % 2 == 0 else -1
        pts.sort(key=lambda s: (sgn * (site_coords(s)[0] + site_coords(s)[1]), site_coords(s)[0] - site_coords(s)[1]))
        clean_top.extend(pts)
    o_ctop = clean_top + list(ord_best[33:])
    assert len(o_ctop) == 144 and len(set(o_ctop)) == 144
    e_ctop, As_ctop = run_d256_s2(bonds, "fix_142_36_clean_top", o_ctop)
    if e_ctop < e_best:
        e_best, As_best, ord_best = e_ctop, As_ctop, o_ctop

    print(f"\n>>> Starting online trunc(256) SWAP + Cl_2(R) polish from E256 = {e_best:.6f} ...", flush=True)
    all_cosets = get_exact_real_cl2_cosets()
    swap_cosets = [c for c in all_cosets if c[1] in ([], [("SWAP", (0, 1))])]
    order = list(ord_best)
    As = [a.copy() for a in As_best]
    gates: list[tuple[str, tuple[int, ...]]] = []

    # 5 SWAP sweeps
    for sw in range(5):
        tracker = IncrementalBudgetTracker(bonds, order, gates, dmax_target=1024)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        s = GpuDmrgSolver(W, max_D=256, max_krylov=16, allow_twosite=True, fp64_gram=True)
        if s.max_W < 64:
            s.gpu.lib.dmrg_init(256, 64, 16, 1, 0); s.max_W = 64
        st = online_trunc_sweep(s, tracker, As, swap_cosets, 256, max_ch_limit=52, max_w_limit=42, min_rel_drop=0.015)
        s.close()
        order, gates = commute_swaps_into_order(order, tracker.gates)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        ef, _ = eval_mpo_expectation_f64(As, W)
        bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
        print(f"  [SWAP sw={sw}] sw={st['n_sw']:2d} ch={bud['max_channels']:2d}/96 W={max(w.shape[3] for w in W[:-1]):2d} | E256={ef:.6f} trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} ({st['time_s']:.1f}s)", flush=True)
        if st["n_sw"] == 0:
            break

    # 3 full Cl_2(R) sweeps (keep maxW <= 42 for fast D=1024!)
    for sw in range(3):
        tracker = IncrementalBudgetTracker(bonds, order, gates, dmax_target=1024)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        s = GpuDmrgSolver(W, max_D=256, max_krylov=16, allow_twosite=True, fp64_gram=True)
        if s.max_W < 64:
            s.gpu.lib.dmrg_init(256, 64, 16, 1, 0); s.max_W = 64
        st = online_trunc_sweep(s, tracker, As, all_cosets, 256, max_ch_limit=60, max_w_limit=42, min_rel_drop=0.02)
        s.close()
        order, gates = commute_swaps_into_order(order, tracker.gates)
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        ef, _ = eval_mpo_expectation_f64(As, W)
        bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
        print(f"  [CL2  sw={sw}] sw={st['n_sw']:2d} ent={st['n_ent']:2d} g={len(gates):2d} ch={bud['max_channels']:2d}/96 W={max(w.shape[3] for w in W[:-1]):2d} | E256={ef:.6f} trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} ({st['time_s']:.1f}s)", flush=True)
        if st["n_sw"] + st["n_ent"] == 0:
            break

    # Final D=256 polish
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    s = GpuDmrgSolver(W, max_D=256, max_krylov=18, allow_twosite=True, fp64_gram=True)
    for sw in range(2):
        s.sweep_2site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for sw in range(3):
        s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, init_envs=False)
    s.close()
    ef, _ = eval_mpo_expectation_f64(As, W)
    bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
    save_mps_submission(As, order, "scratch/p10d_super_256", gates=gates, compressed=False)
    print(f"\n>>> PHASE 10D SUPER D=256 SAVED: E_f64={ef:.8f} | gates={len(gates)} ch={bud['max_channels']}/96 W={max(w.shape[3] for w in W[:-1])} fl1024={bud['flop_frac']*100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
