"""Phase 8B: Fast D=256 Ordering & Boundary-Clifford Showdown (~4 min on GPU).

Tests previously untested 2D ordering families + boundary-singlet Clifford augmentation
with IDENTICAL S^2-annealing at D=256 against our benchmark `bare_neword` (-295.3472):
  1. clean_rib_w2  (2-wide diagonal ribbon, d<=2: 264/385!)
  2. clean_rib_w3  (3-wide diagonal ribbon)
  3. clean_rib_w4  (4-wide diagonal ribbon)
  4. quad_rhombus  (recursive bisection along x-y=0, then recursive spatial halves)
  5. row_rib_w2    (2-row zigzag ribbon)
  6. p6_ord_clean + all high-purity boundary-corner Cl_2(R) disentanglers
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from dmrg_engine import (
    GpuDmrgSolver,
    make_120_deg_mps,
)
from exp_phase3b_basins import build_h_plus_lambda_s2_mpo
from lattice import check_budget, load_bonds, site_coords
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64
from phase7_online_camps import commute_swaps_into_order


def make_diag_ribbon(w: int) -> list[int]:
    diags = {d: [] for d in range(-11, 12)}
    for x in range(12):
        for y in range(12):
            diags[x - y].append(x * 12 + y)
    ds = list(range(-11, 12))
    out = []
    for bi, start in enumerate(range(0, len(ds), w)):
        band = ds[start : start + w]
        pts = [s for d in band for s in diags[d]]
        sgn = 1 if bi % 2 == 0 else -1
        pts.sort(key=lambda s: (sgn * (site_coords(s)[0] + site_coords(s)[1]), site_coords(s)[0] - site_coords(s)[1]))
        out.extend(pts)
    assert len(out) == 144 and len(set(out)) == 144
    return out


def make_quad_rhombus() -> list[int]:
    """Recursive spectral/geometric bisection of the 12x12 rhombus along (x-y) and (x+y)."""
    # Coordinates in rhombus frame: u = x - y (long axis, -11..11), v = x + y (short axis, 0..22)
    def rec(sites: list[int], split_u: bool, reverse: bool) -> list[int]:
        if len(sites) <= 2:
            return list(reversed(sites)) if reverse else list(sites)
        if split_u:
            key = lambda s: (site_coords(s)[0] - site_coords(s)[1], site_coords(s)[0] + site_coords(s)[1])
        else:
            key = lambda s: (site_coords(s)[0] + site_coords(s)[1], site_coords(s)[0] - site_coords(s)[1])
        ss = sorted(sites, key=key)
        mid = len(ss) // 2
        left, right = ss[:mid], ss[mid:]
        # Snake sub-blocks so adjacent blocks touch!
        if not reverse:
            return rec(left, not split_u, False) + rec(right, not split_u, True)
        return rec(right, not split_u, True) + rec(left, not split_u, False)

    # First split along u = x - y into 4 stripes of 36 sites, then recursive bisect each stripe!
    all_s = sorted(range(144), key=lambda s: (site_coords(s)[0] - site_coords(s)[1], site_coords(s)[0] + site_coords(s)[1]))
    out = []
    for bi in range(4):
        blk = all_s[bi * 36 : (bi + 1) * 36]
        out.extend(rec(blk, split_u=False, reverse=(bi % 2 == 1)))
    assert len(out) == 144 and len(set(out)) == 144
    return out


def make_stripe_block(n_stripes: int = 6) -> list[int]:
    """Divide into n_stripes diagonal stripes along x-y, and within each stripe do 2x2 diamond clusters."""
    all_s = sorted(range(144), key=lambda s: (site_coords(s)[0] - site_coords(s)[1], site_coords(s)[0] + site_coords(s)[1]))
    sz = 144 // n_stripes
    out = []
    for bi in range(n_stripes):
        blk = all_s[bi * sz : (bi + 1) * sz]
        # Order within stripe by (x+y)//2 then snake
        sgn = 1 if bi % 2 == 0 else -1
        blk.sort(key=lambda s: (sgn * ((site_coords(s)[0] + site_coords(s)[1]) // 2),
                                sgn * (site_coords(s)[0] - site_coords(s)[1]),
                                sgn * (site_coords(s)[0] + site_coords(s)[1])))
        out.extend(blk)
    assert len(out) == 144 and len(set(out)) == 144
    return out


def bench_order_d256(bonds, name: str, order: list[int], gates: list | None = None) -> tuple[float, float, list[np.ndarray]]:
    t0 = time.time()
    gates = gates or []
    bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
    if not bud["fits"]:
        print(f"  [{name:18s}] OVER BUDGET: ch={bud['max_channels']}/96 fl1024={bud['flop_frac']*100:.1f}%", flush=True)
        return 0.0, 0.0, []
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    As = make_120_deg_mps(order, d_init=16, noise_amp=0.15, seed=19)
    if not gates:
        for lam, dbs in [(0.4, [64, 128, 128]), (0.15, [128, 256, 256]), (0.04, [256, 256])]:
            Wl = build_h_plus_lambda_s2_mpo(W, lam)
            s = GpuDmrgSolver(Wl, max_D=256, allow_twosite=True, fp64_gram=False)
            for sw, db in enumerate(dbs):
                s.sweep_2site(As, d_bond=db, noise=0.0, max_iter=16, init_envs=(sw == 0))
            s.close()
    else:
        s = GpuDmrgSolver(W, max_D=256, allow_twosite=True, fp64_gram=False)
        for sw, db in enumerate([64, 128, 128, 256, 256]):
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
    print(
        f"  [{name:18s}] ch={bud['max_channels']:2d}/96 maxW={max(w.shape[3] for w in W[:-1]):2d} "
        f"fl1024={bud['flop_frac']*100:4.1f}% | E256={ef:.6f} maxS={maxS:.3f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return ef, maxS, As


def main():
    bonds = load_bonds()
    p6_ord = np.load("scratch/p6_camps_512/mps.npz")["order"].tolist()
    p6_gates = []
    for ln in Path("scratch/p6_camps_512/clifford.txt").read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        ps = ln.split()
        p6_gates.append((ps[0], tuple(int(x) for x in ps[1:])))
    p6_ord_clean, _ = commute_swaps_into_order(p6_ord, p6_gates)

    cands = [
        ("clean_rib_w2", make_diag_ribbon(2)),
        ("clean_rib_w3", make_diag_ribbon(3)),
        ("clean_rib_w4", make_diag_ribbon(4)),
        ("quad_rhombus", make_quad_rhombus()),
        ("stripe_blk_6", make_stripe_block(6)),
        ("p6_ord_clean", p6_ord_clean),
    ]
    print("=== PHASE 8B: D=256 ORDERING SHOWDOWN (IDENTICAL S^2-ANNEALING) ===", flush=True)
    print("  [ref bare_neword   ] ch=44/96 maxW=39 fl1024=17.5% | E256=-295.347200 maxS=3.048", flush=True)
    saved = {}
    results = []
    for name, ord_ in cands:
        ef, ms, _ = bench_order_d256(bonds, name, ord_)
        saved[name] = ord_
        results.append((ef, name, ms))
    Path("scratch/phase8b_orders.json").write_text(json.dumps(saved))
    results.sort()
    print("\n=== RANKING (D=256) ===")
    for ef, name, ms in results:
        print(f"  {name:18s}: E256={ef:.6f} (vs bare_neword={ef - (-295.3472):+.5f}) maxS={ms:.3f}")


if __name__ == "__main__":
    main()
