"""Phase 7B Head-to-Head Showdown on 12x12 (D=128 -> D=256, ~6 min on GPU):

Compares THREE high-leverage CAMPS strategies starting from our best ordering `bare_neword`:
  Protocol 1: `bare_neword` + S^2-annealed 120-deg basin -> Online Renyi-2 CAMPS (boundary + kink disentangling)
  Protocol 2: `bare_neword` + SINGLET-FIRST (lam=0.8 * S^2 ON during Online Renyi-2 CAMPS to unlock BULK
              Cl_2(R) singlet disentanglers!) -> drop lam=0 -> D=128 -> D=256 polish!
  Protocol 3: `taper_222_11_22` (clean maxV=12, maxE=23, d<=2=237 analytical tapered ribbon, 0 gates)
              bare S^2-annealed D=256 benchmark vs `bare_neword` (-295.347)!
"""

from __future__ import annotations

import json
from pathlib import Path

from dmrg_engine import (
    GpuDmrgSolver,
    make_120_deg_mps,
    make_random_mps,
    save_mps_submission,
)
from exp_phase3b_basins import build_h_plus_lambda_s2_mpo, eval_s2_f64
from lattice import NSITE, check_budget, load_bonds
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64
from phase7_online_camps import (
    IncrementalBudgetTracker,
    commute_swaps_into_order,
    get_exact_real_cl2_cosets,
    online_camps_sweep,
)


def run_protocol_1_bare_neword_camps(bonds, bare_order, cosets):
    print("\n================ PROTOCOL 1: bare_neword (S^2-annealed) + ONLINE RENYI-2 CAMPS ================", flush=True)
    order = list(bare_order)
    W = build_exact_mpo(bonds, order, gates=[], compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.15, seed=19)
    for lam, dbs in [(0.4, [64, 64]), (0.15, [128, 128]), (0.04, [128])]:
        Wl = build_h_plus_lambda_s2_mpo(W, lam)
        s = GpuDmrgSolver(Wl, max_D=128, allow_twosite=True, fp64_gram=False)
        for sw, db in enumerate(dbs):
            s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
        s.close()
    s = GpuDmrgSolver(W, max_D=128, allow_twosite=True, fp64_gram=False)
    for sw in range(3):
        st = s.sweep_2site(As, d_bond=128, noise=0.0, max_iter=16, init_envs=(sw == 0))
    e0, _ = eval_mpo_expectation_f64(As, W)
    s.close()
    print(f"  [P1 Base D=128] E_f64={e0:.6f} maxS={st['max_S']:.3f}", flush=True)

    tracker = IncrementalBudgetTracker(bonds, order, [], dmax_target=1024)
    # 6 online CAMPS sweeps at D=128, then commute SWAPs, then D=256 online CAMPS + polish
    for sw, (do_c, ch_c, p2t) in enumerate([
        (True, 72, 1.020), (True, 80, 1.012), (True, 86, 1.008),
        (True, 88, 1.005), (False, 88, 1.005), (False, 88, 1.005),
    ]):
        W = build_exact_mpo(bonds, order, gates=tracker.gates, compress_tol=1e-12)
        s = GpuDmrgSolver(W, max_D=128, max_krylov=16, allow_twosite=True, fp64_gram=False)
        if do_c and s.max_W < 104:
            s.gpu.lib.dmrg_init(128, 104, 16, 1, 0); s.max_W = 104
        st = online_camps_sweep(s, tracker, As, cosets, 128, ch_c, p2t, init_envs=True, allow_camps=do_c)
        s.close()
        W = build_exact_mpo(bonds, order, gates=tracker.gates, compress_tol=1e-12)
        ef, _ = eval_mpo_expectation_f64(As, W)
        print(f"  [P1 D128 sw={sw}] sw={st['n_sw']:2d} ent={st['n_ent']:2d} ch={tracker.max_channels:2d}/96 E={ef:.6f} maxS={st['max_S']:.3f} ({st['time_s']:.1f}s)", flush=True)

    order, ent_g = commute_swaps_into_order(order, tracker.gates)
    tracker = IncrementalBudgetTracker(bonds, order, ent_g, dmax_target=1024)
    for sw, (do_c, ch_c, p2t) in enumerate([
        (False, 92, 1.005), (True, 92, 1.008), (True, 94, 1.005),
        (False, 94, 1.005), (False, 94, 1.005), (False, 94, 1.005),
    ]):
        W = build_exact_mpo(bonds, order, gates=tracker.gates, compress_tol=1e-12)
        s = GpuDmrgSolver(W, max_D=256, max_krylov=16, allow_twosite=True, fp64_gram=True)
        if do_c and s.max_W < 104:
            s.gpu.lib.dmrg_init(256, 104, 16, 1, 0); s.max_W = 104
        st = online_camps_sweep(s, tracker, As, cosets, 256, ch_c, p2t, init_envs=True, allow_camps=do_c)
        s.close()
        W = build_exact_mpo(bonds, order, gates=tracker.gates, compress_tol=1e-12)
        ef, _ = eval_mpo_expectation_f64(As, W)
        print(f"  [P1 D256 sw={sw}] sw={st['n_sw']:2d} ent={st['n_ent']:2d} ch={tracker.max_channels:2d}/96 E={ef:.6f} maxS={st['max_S']:.3f} ({st['time_s']:.1f}s)", flush=True)

    order, ent_g = commute_swaps_into_order(order, tracker.gates)
    W = build_exact_mpo(bonds, order, gates=ent_g, compress_tol=1e-12)
    s = GpuDmrgSolver(W, max_D=256, max_krylov=18, allow_twosite=False, fp64_gram=True)
    for sw in range(3):
        s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, tol=1e-6, init_envs=(sw == 0))
    s.close()
    ef, _ = eval_mpo_expectation_f64(As, W)
    bud = check_budget(bonds, order, gates=ent_g, dmax=1024, real=True)
    save_mps_submission(As, order, "scratch/p7b_proto1_256", gates=ent_g, compressed=False)
    print(f"  >>> PROTOCOL 1 FINAL D=256: E_f64={ef:.6f} | ent_gates={len(ent_g)} ch={bud['max_channels']}/96 fl1024={bud['flop_frac']*100:.1f}%", flush=True)
    return ef


def run_protocol_2_singlet_first_camps(bonds, bare_order, cosets):
    print("\n================ PROTOCOL 2: SINGLET-FIRST (lam*S^2) BULK ONLINE RENYI-2 CAMPS ================", flush=True)
    order = list(bare_order)
    W0 = build_exact_mpo(bonds, order, gates=[], compress_tol=1e-12)
    W_s2 = build_h_plus_lambda_s2_mpo(W0, lam=0.8)
    As = make_random_mps(NSITE, d_init=16, seed=7)

    # Warmup into singlet state (<S^2> ~ 1.1) on W_s2
    s = GpuDmrgSolver(W_s2, max_D=128, max_krylov=16, allow_twosite=True, fp64_gram=False)
    if s.max_W < 112:
        s.gpu.lib.dmrg_init(128, 112, 16, 1, 0); s.max_W = 112
    for sw, db in enumerate([64, 64, 128, 128]):
        st = s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
    e_init_bare, _ = eval_mpo_expectation_f64(As, W0)
    print(f"  [P2 Singlet Warmup D=128] E_bare={e_init_bare:.4f} <S^2>={eval_s2_f64(As):.3f} maxS={st['max_S']:.3f}", flush=True)

    # Run 6 Online Renyi-2 CAMPS sweeps DIRECTLY on W_s2 (keeping s open so W_s2 stays locally exact across sweeps!)
    tracker = IncrementalBudgetTracker(bonds, order, [], dmax_target=1024)
    for sw, (ch_c, p2t) in enumerate([
        (64, 1.030), (74, 1.020), (82, 1.015), (86, 1.010), (90, 1.008), (92, 1.006),
    ]):
        st = online_camps_sweep(
            s, tracker, As, cosets, d_bond=128, max_ch_limit=ch_c, p2_ratio_thresh=p2t,
            max_iter=16, tol=1e-6, init_envs=(sw == 0), allow_camps=True,
        )
        print(
            f"  [P2 S2-CAMPS sw={sw}] sw={st['n_sw']:3d} ent={st['n_ent']:3d} rej={st['n_rej']:3d} tot_g={len(tracker.gates):4d} "
            f"ch={tracker.max_channels:2d}/96 W_s2={st['max_W']:2d} fl1024={st['flops_frac']*100:4.1f}% | "
            f"E_tot={st['E_end']:.4f} maxS={st['max_S']:.3f} meanS={st['mean_S']:.3f} ({st['time_s']:.1f}s)",
            flush=True,
        )
    s.close()

    # Now DROP lam*S^2 -> pure C^dag H C!! Commute SWAPs into order first!
    order, ent_g = commute_swaps_into_order(order, tracker.gates)
    W_pure = build_exact_mpo(bonds, order, gates=ent_g, compress_tol=1e-12)
    bud = check_budget(bonds, order, gates=ent_g, dmax=1024, real=True)
    e_drop, _ = eval_mpo_expectation_f64(As, W_pure)
    print(
        f"  >>> Dropped lam*S^2 -> pure C^dag H C: ent_gates={len(ent_g)}, ch={bud['max_channels']}/96, "
        f"maxW={max(w.shape[3] for w in W_pure[:-1])}, fl1024={bud['flop_frac']*100:.1f}%, E_init={e_drop:.6f}",
        flush=True,
    )

    # Polish on PURE H at D=128 (4 sw) then D=256 (6 sw 2-site + 3 sw 1-site)!
    s1 = GpuDmrgSolver(W_pure, max_D=128, max_krylov=16, allow_twosite=True, fp64_gram=False)
    for sw in range(4):
        st = s1.sweep_2site(As, d_bond=128, noise=0.0, max_iter=16, init_envs=(sw == 0))
    e128, _ = eval_mpo_expectation_f64(As, W_pure)
    s1.close()
    print(f"  [P2 Pure H D=128] E_f64={e128:.6f} maxS={st['max_S']:.3f}", flush=True)

    s2 = GpuDmrgSolver(W_pure, max_D=256, max_krylov=16, allow_twosite=True, fp64_gram=True)
    for sw in range(6):
        st = s2.sweep_2site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
        print(f"  [P2 Pure H D=256 2s sw={sw}] E_end={st['E_end']:.6f} trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} ({st['time_s']:.1f}s)", flush=True)
    for sw in range(3):
        s2.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, tol=1e-6, init_envs=False)
    s2.close()
    ef, _ = eval_mpo_expectation_f64(As, W_pure)
    save_mps_submission(As, order, "scratch/p7b_proto2_256", gates=ent_g, compressed=False)
    print(f"  >>> PROTOCOL 2 FINAL D=256 (from singlet-CAMPS): E_f64={ef:.6f} | maxS={st['max_S']:.3f} | ent_gates={len(ent_g)}", flush=True)
    return ef


def run_protocol_3_taper_bare(bonds):
    print("\n================ PROTOCOL 3: taper_222_11_22 BARE (S^2-annealed) D=256 ================", flush=True)
    order = json.loads(Path("scratch/phase7_orders.json").read_text())["taper_222_11_22"]
    W = build_exact_mpo(bonds, order, gates=[], compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.15, seed=19)
    for lam, dbs in [(0.4, [64, 128, 128]), (0.15, [128, 256, 256]), (0.04, [256, 256])]:
        Wl = build_h_plus_lambda_s2_mpo(W, lam)
        s = GpuDmrgSolver(Wl, max_D=256, allow_twosite=True, fp64_gram=True)
        for sw, db in enumerate(dbs):
            s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
        s.close()
    s = GpuDmrgSolver(W, max_D=256, allow_twosite=True, fp64_gram=True)
    for sw in range(5):
        st = s.sweep_2site(As, d_bond=256, noise=0.0, max_iter=16, init_envs=(sw == 0))
    for _ in range(3):
        s.sweep_1site(As, d_bond=256, noise=0.0, max_iter=18, init_envs=False)
    ef, _ = eval_mpo_expectation_f64(As, W)
    s.close()
    print(f"  >>> PROTOCOL 3 FINAL D=256 (taper_222_11_22 bare): E_f64={ef:.6f} | maxS={st['max_S']:.3f} (vs bare_neword=-295.347)", flush=True)
    return ef


def main():
    bonds = load_bonds()
    bare_order = json.loads(Path("scratch/camps_clean_43.json").read_text())["order"]
    cosets = get_exact_real_cl2_cosets()

    e2 = run_protocol_2_singlet_first_camps(bonds, bare_order, cosets)
    e1 = run_protocol_1_bare_neword_camps(bonds, bare_order, cosets)
    e3 = run_protocol_3_taper_bare(bonds)
    print("\n================ PHASE 7B D=256 SHOWDOWN SUMMARY ================")
    print("  Reference bare_neword (S^2-annealed, 0 gates):  -295.3472")
    print(f"  Protocol 1 (bare_neword + Online CAMPS):        {e1:.6f}")
    print(f"  Protocol 2 (Singlet-First Bulk Online CAMPS):   {e2:.6f}")
    print(f"  Protocol 3 (taper_222_11_22 bare S^2-annealed): {e3:.6f}")


if __name__ == "__main__":
    main()
