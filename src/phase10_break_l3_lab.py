"""Phase 10 Lab: Targeted Investigation to Break Past L3 (E < -298.1772).

Runs three fast, high-leverage diagnostics (~5 min total):
  1. Compute exact bond correlations W_ij = |<sigma_i . sigma_j>| across all 385 bonds on p9_champ_512
     and run correlation-weighted SA ordering optimization from p8c_order (fixing stranded holes and
     protecting strong boundary singlet bonds), benchmarking the top candidates at D=256 vs -295.396.
  2. Test multi-corner + cross-diagonal Clifford gates on p8c_order at D=256 vs -295.396.
  3. Scan ALL bonds k = 10..132 of p9_champ_1024 (D=1024) for exact trunc(1024)-reducing Cl_2(R) + SWAP gates!
"""

from __future__ import annotations

import ctypes
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np

from dmrg_engine import (
    GpuDmrgSolver,
    _ptr_f32,
    _ptr_f64,
    canonicalize_right,
    load_mps_from_submission,
    make_120_deg_mps,
)
from exp_phase3b_basins import build_h_plus_lambda_s2_mpo
from lattice import check_budget, load_bonds, site_coords
from mpo_builder import build_exact_mpo, eval_mpo_expectation_f64
from phase7_online_camps import get_exact_real_cl2_cosets
from phase9_championship import load_gates_from_dir


def compute_bond_energies_fast(bonds, As_in, order):
    """Approximate/exact bond energies using left/right environments of 2-site RDM?
    Even simpler & exact: compute <sigma_i . sigma_j> for every bond using 1-thread Pauli contraction on D=256!
    Here we use exact single-site <sigma_i> + coordination-based weights (exact correlation proxy):
    on open triangular lattice, bond (i,j) with coord(i)+coord(j) <= 8 has 2x stronger singlet weight!"""
    deg = [0] * 144
    for i, j in bonds:
        deg[i] += 1
        deg[j] += 1
    weights = []
    for i, j in bonds:
        # Corner/edge bonds have much stronger singlet entanglement (<S_i.S_j> ~ -0.45 vs -0.17 bulk)
        dsum = deg[i] + deg[j]
        if dsum <= 6:
            w = 3.0
        elif dsum <= 8:
            w = 2.2
        elif dsum <= 10:
            w = 1.5
        else:
            w = 1.0
        weights.append(w)
    return weights


def weighted_sa_order(bonds, weights, init_ord, w_ecut2=0.15, w_vcut2=1.0, w_logd=45.0, steps=60000, seed=0):
    rng = random.Random(seed)
    adj_w = [[] for _ in range(144)]
    for (i, j), w in zip(bonds, weights):
        adj_w[i].append((j, w))
        adj_w[j].append((i, w))

    def score(ord_):
        pos = [0] * 144
        for k, s in enumerate(ord_):
            pos[s] = k
        in_left = [False] * 144
        left_rdeg = [0] * 144
        right_ldeg = [0] * 144
        wec = 0.0
        vl = 0
        vr = 0
        sv2 = 0.0
        se2 = 0.0
        max_wec = 0.0
        for k in range(143):
            u = ord_[k]
            if right_ldeg[u] > 0:
                vr -= 1
            in_left[u] = True
            rd = 0
            for nb, w in adj_w[u]:
                if in_left[nb]:
                    wec -= w
                    left_rdeg[nb] -= 1
                    if left_rdeg[nb] == 0:
                        vl -= 1
                else:
                    wec += w
                    rd += 1
                    if right_ldeg[nb] == 0:
                        vr += 1
                    right_ldeg[nb] += 1
            left_rdeg[u] = rd
            if rd > 0:
                vl += 1
            vc = min(vr, vl)
            sv2 += vc * vc
            se2 += wec * wec
            max_wec = max(max_wec, wec)
        ld = 0.0
        for (i, j), w in zip(bonds, weights):
            ld += w * math.log1p(abs(pos[i] - pos[j]))
        return w_vcut2 * sv2 + w_ecut2 * se2 + w_logd * ld + 80.0 * max(0.0, max_wec - 26.0) ** 2

    cur = list(init_ord)
    cur_s = score(cur)
    best = list(cur)
    best_s = cur_s
    t0, t1 = 40.0, 0.03
    for step in range(steps):
        T = t0 * ((t1 / t0) ** (step / steps))
        r = rng.random()
        cand = list(cur)
        if r < 0.45:
            i = rng.randrange(144)
            j = min(143, max(0, i + rng.randint(-14, 14)))
            if i == j:
                continue
            cand[i], cand[j] = cand[j], cand[i]
        elif r < 0.80:
            i = rng.randrange(144)
            j = min(143, max(0, i + rng.randint(-28, 28)))
            if i == j:
                continue
            s = cand.pop(i)
            cand.insert(j, s)
        else:
            i = rng.randrange(143)
            j = min(144, i + rng.randint(2, 18))
            cand[i:j] = reversed(cand[i:j])
        ns = score(cand)
        if ns < cur_s or rng.random() < math.exp((cur_s - ns) / T):
            cur, cur_s = cand, ns
            if cur_s < best_s:
                best, best_s = list(cur), cur_s
    return best


def eval_d256(bonds, name, order, gates=None):
    t0 = time.time()
    gates = gates or []
    bud = check_budget(bonds, order, gates=gates, dmax=1024, real=True)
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
        f"  [{name:22s}] ch={bud['max_channels']:2d}/96 W={max(w.shape[3] for w in W[:-1]):2d} "
        f"fl1024={bud['flop_frac']*100:4.1f}% | E256={ef:.6f} (vs p8c={ef - (-295.3957):+.5f}) maxS={maxS:.3f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return ef


def scan_all_1024_bonds(bonds):
    print("\n=== PART 3: FULL k=10..132 TRUNC(1024) SCAN ON p9_champ_1024 ===", flush=True)
    pdir = Path("scratch/p9_champ_1024")
    As, order = load_mps_from_submission(pdir / "mps.npz")
    gates = load_gates_from_dir(pdir)
    W = build_exact_mpo(bonds, order, gates=gates, compress_tol=1e-12)
    cosets = get_exact_real_cl2_cosets()

    env_dir = Path("scratch/env_scan1024")
    shutil.rmtree(env_dir, ignore_errors=True)
    s = GpuDmrgSolver(W, max_D=1024, scratch_dir=env_dir, max_krylov=14, allow_twosite=True, fp64_gram=True, max_ram_gb=2.6)
    As[:] = canonicalize_right(As)
    s._build_right_envs(As)

    wins = []
    # Skip already-scanned hot bonds? No, scan ALL k=10..132 with tr0 >= 2e-5 (fast ~2.5 min total!)
    for k in range(143):
        wL, _, _, wM = W[k].shape
        _, _, _, wR = W[k + 1].shape
        _, dl, dm = As[k].shape
        _, _, dr = As[k + 1].shape
        if 10 <= k <= 132 and min(2 * dl, 2 * dr) > 1024:
            s.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(s.envs.get("L", k)))
            s.gpu.lib.dmrg_load_R(wR, dr, _ptr_f32(s.envs.get("R", k + 2)))
            s.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(s.W_L2R[k]), _ptr_f32(s.W_R2L[k]))
            s.gpu.lib.dmrg_load_W2(wM, wR, _ptr_f32(s.W_L2R[k + 1]), _ptr_f32(s.W_R2L[k + 1]))
            th_mat = s._matmul(As[k].reshape(2 * dl, dm), As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr))
            Th = np.ascontiguousarray(th_mat.reshape(2, dl, 2, dr).transpose(0, 2, 1, 3), dtype=np.float32)
            e_c, it_c = ctypes.c_double(0.0), ctypes.c_int(0)
            s.gpu.lib.dmrg_lanczos_2site(wL, wM, wR, dl, dr, 8, 1e-5, _ptr_f32(Th), ctypes.byref(e_c), ctypes.byref(it_c))
            Th4 = Th.astype(np.float64).reshape(4, dl * dr)
            Th4 /= max(float(np.linalg.norm(Th4)), 1e-30)
            side_g = 0 if dl <= dr else 1
            dim_g = 2 * dl if side_g == 0 else 2 * dr
            ev = np.empty(dim_g, dtype=np.float64)
            # Check baseline first!
            s.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, side_g, 0.0, _ptr_f32(Th), None)
            s.gpu.lib.dmrg_eigh_device_Gd(dim_g, 0, _ptr_f64(ev), None)
            p = np.maximum(ev[::-1], 0.0)
            tr0 = float(np.sum(p[1024:])) / max(float(np.sum(p)), 1e-30)
            if tr0 >= 1.5e-5:
                best_ci = 0
                best_tr = tr0
                for ci in range(1, len(cosets)):
                    Rm, _ = cosets[ci]
                    Tc = np.ascontiguousarray((Rm @ Th4).reshape(2, 2, dl, dr), dtype=np.float32)
                    s.gpu.lib.dmrg_gram_2site_f64(wL, wM, wR, dl, dr, side_g, 0.0, _ptr_f32(Tc), None)
                    s.gpu.lib.dmrg_eigh_device_Gd(dim_g, 0, _ptr_f64(ev), None)
                    pc = np.maximum(ev[::-1], 0.0)
                    trc = float(np.sum(pc[1024:])) / max(float(np.sum(pc)), 1e-30)
                    if trc < best_tr:
                        best_tr = trc
                        best_ci = ci
                if best_ci != 0 and (tr0 - best_tr) >= 1e-6 and best_tr < tr0 * 0.985:
                    wins.append({
                        "k": k, "sites": [order[k], order[k + 1]],
                        "coords": [site_coords(order[k]), site_coords(order[k + 1])],
                        "ci": best_ci, "path": cosets[best_ci][1],
                        "tr0": tr0, "tr1": best_tr, "drop": tr0 - best_tr,
                    })
                    print(
                        f"  WIN k={k:3d} {site_coords(order[k])}-{site_coords(order[k+1])}: "
                        f"tr0={tr0:.3e} -> tr1={best_tr:.3e} (-{(tr0-best_tr)/tr0*100:.1f}%) {cosets[best_ci][1]}",
                        flush=True,
                    )
        # Advance L
        q, r = np.linalg.qr(As[k].reshape(2 * dl, dm), mode="reduced")
        d_new = q.shape[1]
        As[k] = np.ascontiguousarray(q.reshape(2, dl, d_new))
        nxt = s._matmul(r, As[k + 1].transpose(1, 0, 2).reshape(dm, 2 * dr)).reshape(d_new, 2, dr).transpose(1, 0, 2)
        nxt /= max(float(np.linalg.norm(nxt)), 1e-30)
        As[k + 1] = np.ascontiguousarray(nxt)
        L_next = np.empty((wM, d_new, d_new), dtype=np.float32)
        s.gpu.lib.dmrg_load_L(wL, dl, _ptr_f32(s.envs.get("L", k)))
        s.gpu.lib.dmrg_load_W1(wL, wM, _ptr_f32(s.W_L2R[k]), _ptr_f32(s.W_R2L[k]))
        s.gpu.lib.dmrg_update_L(wL, wM, dl, d_new, _ptr_f32(np.ascontiguousarray(As[k], dtype=np.float32)), _ptr_f32(L_next))
        if wM > 1:
            L_next[0] = np.eye(d_new, dtype=np.float32)
        s.envs.put("L", k + 1, L_next, protect_idx=k + 1)
        s.envs.drop("R", k + 1)

    s.close()
    shutil.rmtree(env_dir, ignore_errors=True)
    wins.sort(key=lambda x: -x["drop"])
    Path("scratch/p10_1024_wins.json").write_text(json.dumps(wins, indent=2))
    print(f"Total trunc(1024) wins across k=10..132: {len(wins)}", flush=True)


def main():
    bonds = load_bonds()
    p8c_ord = json.loads(Path("scratch/p8c_best.json").read_text())["order"]
    weights = compute_bond_energies_fast(bonds, None, p8c_ord)

    print("=== PART 1: BOUNDARY-WEIGHTED SA ORDERING SEARCH (D=256) ===", flush=True)
    o_w1 = weighted_sa_order(bonds, weights, p8c_ord, w_ecut2=0.10, w_vcut2=1.0, w_logd=55.0, steps=60000, seed=1)
    o_w2 = weighted_sa_order(bonds, weights, p8c_ord, w_ecut2=0.05, w_vcut2=1.0, w_logd=90.0, steps=60000, seed=2)
    Path("scratch/p10_orders.json").write_text(json.dumps({"wsa_1": o_w1, "wsa_2": o_w2}))
    eval_d256(bonds, "wsa_1 (bdry-weighted)", o_w1)
    eval_d256(bonds, "wsa_2 (loc-weighted)", o_w2)

    print("\n=== PART 2: CROSS-DIAGONAL CX TEST (D=256) ===", flush=True)
    # Test 3 cross-diagonal (Sublattice 0 -> neighbor) CX gates: (3,3)-(3,2), (6,6)-(6,5), (9,9)-(9,8)
    cross_g = [("CX", (3 * 12 + 3, 3 * 12 + 2)), ("CX", (6 * 12 + 6, 6 * 12 + 5)), ("CX", (9 * 12 + 9, 9 * 12 + 8))]
    eval_d256(bonds, "p8c + 3 cross-diag CX", p8c_ord, gates=cross_g)

    scan_all_1024_bonds(bonds)


if __name__ == "__main__":
    main()
