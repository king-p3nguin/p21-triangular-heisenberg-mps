"""Phase 3:
1. Multi-objective Simulated Annealing ordering search (6 cost functions, 150k steps each)
2. Entanglement-guided SWAP refinement (directly minimizing quantum S_vN/S_{1/2}, zero Clifford overhead)
3. Non-SWAP Entangling Real CAMPS-DMRG using Renyi-1/2 + tail-truncation criterion (never hurts truncation!)
4. Scale head-to-head winner(s) to D=256 and D=512 (L4 hunt!) with exact FP64 verification.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np

from bench_camps import inverse_real_gates, run_dmrg_case
from camps_explore import enumerate_real_cl2_cosets
from dmrg_engine import (
    GpuDmrgSolver,
    canonicalize_right,
    save_mps_submission,
)
from exp_camps_and_proj import make_ribbon
from lattice import NSITE, check_budget, load_bonds, make_orderings
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64


def sa_optimize_order(
    bonds: list[tuple[int, int]],
    init_order: list[int],
    cost_fn,
    steps: int = 150000,
    seed: int = 42,
    use_cut_sq: float = 0.0,
) -> tuple[list[int], float]:
    """Simulated annealing over site permutations with optional cut^2 penalty."""
    rng = np.random.default_rng(seed)
    order = list(init_order)
    pos = [0] * NSITE
    for k, s in enumerate(order):
        pos[s] = k
    nbrs: list[list[int]] = [[] for _ in range(NSITE)]
    for i, j in bonds:
        nbrs[i].append(j)
        nbrs[j].append(i)

    # Precompute bond cuts if use_cut_sq > 0
    cuts = np.zeros(NSITE - 1, dtype=np.int64)
    for i, j in bonds:
        a, b = (pos[i], pos[j]) if pos[i] < pos[j] else (pos[j], pos[i])
        cuts[a:b] += 1

    edge_cost = sum(cost_fn(abs(pos[i] - pos[j])) for i, j in bonds)
    cut_cost = float(np.sum(cuts * cuts)) * use_cut_sq if use_cut_sq > 0.0 else 0.0
    cur_cost = edge_cost + cut_cost
    best_cost = cur_cost
    best_order = list(order)

    for step in range(steps):
        T = 0.5 * (0.001 / 0.5) ** (step / steps)
        a = int(rng.integers(0, NSITE))
        span = int(rng.integers(1, 22))
        b = a + span if rng.random() < 0.5 else a - span
        if b < 0 or b >= NSITE or a == b:
            continue
        if a > b:
            a, b = b, a
        sa, sb = order[a], order[b]

        delta_e = 0.0
        for u in nbrs[sa]:
            if u == sb:
                continue
            delta_e += cost_fn(abs(b - pos[u])) - cost_fn(abs(a - pos[u]))
        for u in nbrs[sb]:
            if u == sa:
                continue
            delta_e += cost_fn(abs(a - pos[u])) - cost_fn(abs(b - pos[u]))

        delta_c = 0.0
        if use_cut_sq > 0.0:
            # Changing sa from a -> b and sb from b -> a changes cut[c] ONLY for c in [a, b-1]!
            # Specifically, for each neighbor u of sa (u != sb):
            #   if pos[u] <= a: edge (u, sa) gains [a, b-1] (+1)
            #   if pos[u] >= b: edge (u, sa) loses [a, b-1] (-1)
            #   if a < pos[u] < b: edge (u, sa) loses [a, pos[u]-1] (-1) and gains [pos[u], b-1] (+1)
            # Build tiny diff array of length (b - a)
            Lseg = b - a
            diff = np.zeros(Lseg, dtype=np.int64)
            for u in nbrs[sa]:
                if u == sb:
                    continue
                pu = pos[u]
                if pu <= a:
                    diff += 1
                elif pu >= b:
                    diff -= 1
                else:
                    diff[: pu - a] -= 1
                    diff[pu - a :] += 1
            for u in nbrs[sb]:
                if u == sa:
                    continue
                pu = pos[u]
                if pu <= a:
                    diff -= 1
                elif pu >= b:
                    diff += 1
                else:
                    diff[: pu - a] += 1
                    diff[pu - a :] -= 1
            old_seg = cuts[a:b]
            new_seg = old_seg + diff
            delta_c = float(np.sum(new_seg * new_seg - old_seg * old_seg)) * use_cut_sq

        delta = delta_e + delta_c
        if delta <= 0.0 or rng.random() < math.exp(-delta / T):
            order[a], order[b] = sb, sa
            pos[sa], pos[sb] = b, a
            if use_cut_sq > 0.0:
                cuts[a:b] += diff
            cur_cost += delta
            if cur_cost < best_cost:
                best_cost = cur_cost
                best_order = list(order)
    return best_order, best_cost


def renyi_half_and_trunc(evals: np.ndarray, d_cap: int) -> tuple[float, float, float]:
    """Compute (S_vN, S_{1/2}, trunc_err_at_d_cap) from Gram eigenvalues."""
    p = np.sort(np.maximum(evals, 0.0))[::-1]
    tot = float(np.sum(p))
    if tot <= 0.0:
        return 0.0, 0.0, 0.0
    p = p / tot
    p_pos = p[p > 1e-15]
    svn = float(-np.sum(p_pos * np.log(p_pos)))
    s_half = float(2.0 * np.log(np.sum(np.sqrt(p_pos))))
    trunc = float(np.sum(p[d_cap:])) if len(p) > d_cap else 0.0
    return svn, s_half, trunc


def swap_order_refinement(
    bonds: list[tuple[int, int]],
    order: list[int],
    As: list[np.ndarray],
    d_bond: int,
    n_passes: int = 4,
    max_ch_cap: int = 46,
) -> tuple[list[int], list[np.ndarray], float]:
    """Refine site ordering directly using exact quantum entanglement S_{1/2} via adjacent SWAPs!

    Every accepted SWAP is absorbed directly into `order` (ZERO Clifford gates, ZERO MPO bloat!).
    """
    SWAP_MAT = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    order = list(order)
    W = build_exact_mpo(bonds, order, compress_tol=1e-12)
    e_cur, _ = eval_mpo_expectation_f64(As, W)
    print(f"  [SWAP-refine start] E={e_cur:.6f}, maxCh={check_budget(bonds, order, dmax=1024)['max_channels']}", flush=True)

    for p_idx in range(n_passes):
        parity = p_idx % 2
        As = canonicalize_right(As)
        swapped = []
        n = len(As)
        for k in range(n - 1):
            _, dl, dm = As[k].shape
            _, _, dr = As[k + 1].shape
            if k % 2 == parity:
                th_mat = As[k].reshape(2 * dl, dm) @ As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr)
                Th4 = th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3).reshape(4, dl * dr)
                Th4 /= max(float(np.linalg.norm(Th4)), 1e-30)

                def score_mat(T4, dl=dl, dr=dr):
                    Tc = T4.reshape(2, 2, dl, dr).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
                    G = (Tc @ Tc.T) if dl <= dr else (Tc.T @ Tc)
                    ev = np.linalg.eigvalsh(G)
                    return renyi_half_and_trunc(ev, d_bond)

                _, sh0, tr0 = score_mat(Th4)
                Th_sw = SWAP_MAT @ Th4
                _, sh1, tr1 = score_mat(Th_sw)
                # Accept if S_{1/2} drops significantly AND truncation error does not explode
                if sh1 < sh0 - 0.015 and tr1 <= tr0 + 1e-4:
                    cand_ord = list(order)
                    cand_ord[k], cand_ord[k + 1] = cand_ord[k + 1], cand_ord[k]
                    bud = check_budget(bonds, cand_ord, dmax=1024)
                    if bud["max_channels"] <= max_ch_cap:
                        order = cand_ord
                        swapped.append((k, sh0 - sh1))
                        # Apply SWAP directly to As[k], As[k+1]
                        Tc = Th_sw.reshape(2, 2, dl, dr).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
                        u, s, vt = np.linalg.svd(Tc, full_matrices=False)
                        keep = min(d_bond, len(s))
                        As[k] = np.ascontiguousarray(u[:, :keep].reshape(2, dl, keep))
                        B = s[:keep, None] * vt[:keep, :]
                        B /= max(float(np.linalg.norm(B)), 1e-30)
                        As[k + 1] = np.ascontiguousarray(B.reshape(keep, 2, dr).transpose(1, 0, 2))
                        continue
            # Shift center right without swapping
            q, r = np.linalg.qr(As[k].reshape(2 * dl, dm), mode="reduced")
            As[k] = np.ascontiguousarray(q.reshape(2, dl, q.shape[1]))
            As[k + 1] = np.einsum("mr,srk->smk", r, As[k + 1], optimize=True)
            As[k + 1] /= max(float(np.linalg.norm(As[k + 1])), 1e-30)

        if not swapped:
            print(f"  [SWAP pass {p_idx+1}] 0 swaps accepted; stopping.", flush=True)
            break
        W = build_exact_mpo(bonds, order, compress_tol=1e-12)
        solver = GpuDmrgSolver(W, max_D=d_bond, allow_twosite=True)
        for sw in range(3):
            solver.sweep_2site(As, d_bond=d_bond, noise=0.0, max_iter=16, init_envs=(sw == 0))
        solver.sweep_1site(As, d_bond=d_bond, noise=0.0, max_iter=16, init_envs=False)
        e_cur, _ = eval_mpo_expectation_f64(As, W)
        bud = check_budget(bonds, order, dmax=1024)
        print(
            f"  [SWAP pass {p_idx+1}] accepted {len(swapped)} swaps (tot_dS1/2={sum(x[1] for x in swapped):.3f}) | "
            f"E={e_cur:.6f} | maxS={np.max(solver.bond_entropies):.3f} | maxCh={bud['max_channels']} avgCut={bud['avg_bond_cut']:.2f}",
            flush=True,
        )
        solver.close()
    return order, As, e_cur


def adaptive_entangling_camps(
    bonds: list[tuple[int, int]],
    order: list[int],
    As: list[np.ndarray],
    d_bond: int,
    n_layers: int = 6,
    d_budget_target: int = 1024,
    max_ch_limit: int = 88,
) -> tuple[list[tuple[str, tuple[int, ...]]], list[np.ndarray], float]:
    """Adaptive Real CAMPS using ONLY non-trivial entangling cosets (excluding pure SWAP/I),
    selected by strict Rényi-1/2 + tail-truncation improvement."""
    all_cosets = enumerate_real_cl2_cosets()
    # Keep identity (idx 0) and ONLY entangling cosets (exclude pure SWAP, which has path=[('SWAP',(0,1))])
    ent_cosets = [(R, path) for R, path in all_cosets if path != [("SWAP", (0, 1))]]
    gates: list[tuple[str, tuple[int, ...]]] = []
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    e_base, _ = eval_mpo_expectation_f64(As, W)
    best_e = e_base
    best_gates = list(gates)
    best_As = [a.copy() for a in As]

    for layer in range(n_layers):
        parity = layer % 2
        As = canonicalize_right(As)
        n = len(As)
        cands = []
        for k in range(n - 1):
            _, dl, dm = As[k].shape
            _, _, dr = As[k + 1].shape
            if k % 2 == parity:
                th_mat = As[k].reshape(2 * dl, dm) @ As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr)
                Th4 = th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3).reshape(4, dl * dr)
                Th4 /= max(float(np.linalg.norm(Th4)), 1e-30)

                best_score = 1e9
                best_ci = 0
                sh0, tr0 = 0.0, 0.0
                best_tr = 0.0
                for ci, (R, _) in enumerate(ent_cosets):
                    Tc = (R @ Th4).reshape(2, 2, dl, dr).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
                    G = (Tc @ Tc.T) if dl <= dr else (Tc.T @ Tc)
                    ev = np.linalg.eigvalsh(G)
                    _svn, sh, tr = renyi_half_and_trunc(ev, d_bond)
                    if ci == 0:
                        sh0, tr0 = sh, tr
                    # Combined score: strongly penalize any truncation increase while rewarding S_{1/2} drop
                    sc = sh + 50.0 * max(0.0, tr - tr0)
                    if sc < best_score:
                        best_score = sc
                        best_ci = ci
                        best_tr = tr
                if best_ci != 0 and (sh0 - best_score) > 0.015 and best_tr <= tr0 + 2e-4:
                    cands.append((sh0 - best_score, k, ent_cosets[best_ci][0], ent_cosets[best_ci][1]))

            q, r = np.linalg.qr(As[k].reshape(2 * dl, dm), mode="reduced")
            As[k] = np.ascontiguousarray(q.reshape(2, dl, q.shape[1]))
            As[k + 1] = np.einsum("mr,srk->smk", r, As[k + 1], optimize=True)
            As[k + 1] /= max(float(np.linalg.norm(As[k + 1])), 1e-30)

        cands.sort(key=lambda x: -x[0])
        accepted = {}
        cur_gates = list(gates)
        tot_dsh = 0.0
        for dsh, k, R, path in cands:
            inv_g = inverse_real_gates(path, order[k], order[k + 1])
            cand_gates = inv_g + cur_gates
            bud = check_budget(bonds, order, gates=cand_gates, dmax=d_budget_target, real=True)
            if bud["fits"] and bud["max_channels"] <= max_ch_limit:
                cur_gates = cand_gates
                accepted[k] = R
                tot_dsh += dsh

        if not accepted:
            print(f"  [Ent-CAMPS L{layer+1}] 0 entangling gates accepted; stopping.", flush=True)
            break

        # Apply accepted R gates cleanly to As
        As = canonicalize_right(As)
        for k in range(n - 1):
            _, dl, dm = As[k].shape
            _, _, dr = As[k + 1].shape
            if k in accepted:
                R = accepted[k]
                th_mat = As[k].reshape(2 * dl, dm) @ As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr)
                Th4 = th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3).reshape(4, dl * dr)
                Tc = (R @ Th4).reshape(2, 2, dl, dr).transpose(0, 2, 1, 3).reshape(2 * dl, 2 * dr)
                u, s, vt = np.linalg.svd(Tc, full_matrices=False)
                keep = min(d_bond, len(s))
                As[k] = np.ascontiguousarray(u[:, :keep].reshape(2, dl, keep))
                B = s[:keep, None] * vt[:keep, :]
                B /= max(float(np.linalg.norm(B)), 1e-30)
                As[k + 1] = np.ascontiguousarray(B.reshape(keep, 2, dr).transpose(1, 0, 2))
            else:
                q, r = np.linalg.qr(As[k].reshape(2 * dl, dm), mode="reduced")
                As[k] = np.ascontiguousarray(q.reshape(2, dl, q.shape[1]))
                As[k + 1] = np.einsum("mr,srk->smk", r, As[k + 1], optimize=True)
                As[k + 1] /= max(float(np.linalg.norm(As[k + 1])), 1e-30)

        gates = cur_gates
        W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
        e_pre, _ = eval_mpo_expectation_f64(As, W)
        solver = GpuDmrgSolver(W, max_D=d_bond, allow_twosite=True)
        for sw in range(4):
            solver.sweep_2site(As, d_bond=d_bond, noise=0.0, max_iter=16, init_envs=(sw == 0))
        for _ in range(2):
            solver.sweep_1site(As, d_bond=d_bond, noise=0.0, max_iter=16, init_envs=False)
        e_post, _ = eval_mpo_expectation_f64(As, W)
        bud = check_budget(bonds, order, gates=gates, dmax=d_budget_target, real=True)
        print(
            f"  [Ent-CAMPS L{layer+1}] acc={len(accepted)} (tot_g={len(gates)}, maxCh={bud['max_channels']}/96, "
            f"fl1024={bud['flop_frac']*100:.1f}%) | E_pre={e_pre:.6f} -> E_post={e_post:.6f} (dE={e_post-e_base:+.6f}) | "
            f"maxS={np.max(solver.bond_entropies):.3f} avgS={np.mean(solver.bond_entropies):.3f}",
            flush=True,
        )
        solver.close()
        if e_post < best_e:
            best_e = e_post
            best_gates = list(gates)
            best_As = [a.copy() for a in As]

    return best_gates, best_As, best_e


def scale_to_512(bonds, order, gates, init_As, label: str, out_sub: str):
    """Run high-convergence GPU DMRG at D=256 -> D=512 (with 1-site polish)."""
    print(f"\n=== SCALING {label} TO D=512 ===", flush=True)
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    max_w = max(w.shape[3] for w in W[:-1])
    bud512 = check_budget(bonds, order, gates=gates, dmax=512, real=True)
    bud1024 = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
    print(
        f"  MPO maxW={max_w}, check.py maxCh={bud512['max_channels']}/96, "
        f"flops512={bud512['flop_frac']*100:.1f}%, flops1024={bud1024['flop_frac']*100:.1f}%",
        flush=True,
    )
    As = [a.copy() for a in init_As]
    sc = Path(f"scratch/env_{label}_512")
    shutil.rmtree(sc, ignore_errors=True)
    solver = GpuDmrgSolver(W, max_D=512, scratch_dir=sc, allow_twosite=True, use_tf32=False)

    sched = [
        ("2s", 256, 0.0, 16),
        ("2s", 256, 0.0, 16),
        ("2s", 256, 0.0, 16),
        ("2s", 512, 0.0, 16),
        ("2s", 512, 0.0, 16),
        ("2s", 512, 0.0, 16),
        ("2s", 512, 0.0, 16),
        ("2s", 512, 0.0, 16),
        ("1s", 512, 0.0, 18),
        ("1s", 512, 0.0, 18),
        ("1s", 512, 0.0, 18),
        ("1s", 512, 0.0, 18),
    ]
    for sw, (mode, d_b, n_a, mit) in enumerate(sched):
        if mode == "2s":
            st = solver.sweep_2site(As, d_bond=d_b, noise=n_a, max_iter=mit, tol=1e-6, init_envs=(sw == 0))
        else:
            st = solver.sweep_1site(As, d_bond=d_b, noise=n_a, max_iter=mit, tol=1e-6, init_envs=False)
        print(
            f"  [{label}] {mode} sw={sw:2d} D={st['max_D']:3d} | E_end={st['E_end']:.6f} "
            f"trunc={st['max_trunc']:.2e} maxS={st['max_S']:.3f} its={st['avg_iters']:.1f} t={st['time_s']:.1f}s",
            flush=True,
        )
        if sw in (2, 7, 11):
            e_f64, _ = eval_mpo_expectation_f64(As, W)
            print(f"    >>> [{label}] EXACT FP64 E = {e_f64:.10f} (D={st['max_D']})", flush=True)

    info = save_mps_submission(As, order, out_sub, gates=gates, compressed=False)
    print(f"  >>> Saved {out_sub} ({info['bytes']/1e6:.1f} MB)", flush=True)
    solver.close()
    shutil.rmtree(sc, ignore_errors=True)
    return e_f64, As


def main():
    bonds = load_bonds()
    orders_base = make_orderings(bonds)
    w2 = make_ribbon(2, 0, False)

    print("=== PART A: MULTI-OBJECTIVE SA ORDERING SEARCH (D=128) ===", flush=True)
    sa_specs = [
        ("sa_c002", lambda d: math.log(1.0 + d) + 0.02 * d, 0.0),
        ("sa_c004", lambda d: math.log(1.0 + d) + 0.04 * d, 0.0),
        ("sa_c008", lambda d: math.log(1.0 + d) + 0.08 * d, 0.0),
        ("sa_sqrt", lambda d: math.sqrt(d), 0.0),
        ("sa_log_cutsq", lambda d: math.log(1.0 + d), 0.002),
        ("sa_hybrid_cutsq", lambda d: math.log(1.0 + d) + 0.02 * d, 0.004),
    ]
    sa_orders = {}
    for name, cfn, csq in sa_specs:
        best_o, best_c = None, 1e30
        for sd in (11, 42, 77):
            o, c = sa_optimize_order(bonds, w2 if sd != 77 else orders_base["diag_xm_snake"], cfn, steps=100000, seed=sd, use_cut_sq=csq)
            if c < best_c:
                best_o, best_c = o, c
        bud = check_budget(bonds, best_o, dmax=1024)
        print(
            f"  built {name:<18} maxCh={bud['max_channels']:2d} maxCut={bud['max_bond_cut']:2d} "
            f"avgCut={bud['avg_bond_cut']:.2f} rmsCut={bud['rms_bond_cut']:.2f} fl1024={bud['flop_frac']*100:.1f}%",
            flush=True,
        )
        sa_orders[name] = best_o

    # Evaluate all 6 SA orderings at D=128
    results = []
    for name, o in sa_orders.items():
        e, As, _ents = run_dmrg_case(bonds, o, [], d_target=128, pin_h=0.2, init_mode="120deg", label=name)
        results.append((e, name, o, As))
    results.sort(key=lambda x: x[0])
    e_best, name_best, ord_best, As_best = results[0]
    print(f"\n>>> TOP SA ORDERING at D=128: {name_best} (E = {e_best:.6f})", flush=True)

    # Save best orderings for reuse
    Path("scratch/phase3_orders.json").write_text(json.dumps({k: v for k, v in sa_orders.items()}))

    print(f"\n=== PART B1: ENTANGLEMENT-GUIDED SWAP REFINEMENT ON {name_best} (D=128) ===", flush=True)
    ord_ref, As_ref, e_ref = swap_order_refinement(bonds, ord_best, As_best, d_bond=128, n_passes=6, max_ch_cap=46)
    Path("scratch/phase3_order_refined.json").write_text(json.dumps(ord_ref))

    print("\n=== PART B2: NON-SWAP ENTANGLING REAL CAMPS-DMRG ON REFINED ORDER (D=128) ===", flush=True)
    gates_camps, As_camps, e_camps = adaptive_entangling_camps(
        bonds, ord_ref, [a.copy() for a in As_ref], d_bond=128, n_layers=6, d_budget_target=1024, max_ch_limit=84
    )
    Path("scratch/phase3_camps_gates.json").write_text(json.dumps([[g, list(qs)] for g, qs in gates_camps]))

    print("\n=== PART C: SCALE TO D=512 (L4 HUNT!) — BARE REFINED vs CAMPS vs DIAG_XM_SNAKE ===", flush=True)
    # 1. Bare refined ordering to D=512
    _e512_bare, _ = scale_to_512(bonds, ord_ref, [], As_ref, label="refined_bare", out_sub="scratch/p3_ref512_bare")
    # 2. If CAMPS improved D=128, scale CAMPS to D=512 too!
    if gates_camps and e_camps < e_ref - 0.01:
        _e512_camps, _ = scale_to_512(bonds, ord_ref, gates_camps, As_camps, label="refined_camps", out_sub="scratch/p3_ref512_camps")
    else:
        print("  (Skipping CAMPS D=512 because entangling CAMPS did not beat bare refined order at D=128)", flush=True)


if __name__ == "__main__":
    main()
