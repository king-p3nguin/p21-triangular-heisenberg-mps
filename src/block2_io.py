"""Export block2 MPS (SGB Pauli, SGB U(1), SU(2)->SZ) to check.py submission format,
and build fast sparse MPOs and 120-degree XZ initial states."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from pyblock2.algebra.io import MPSTools
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

from lattice import (
    NSITE,
    conjugate_terms,
    heisenberg_terms,
    site_coords,
    write_clifford,
)


def _save_npz(path: Path | str, arrays: dict[str, np.ndarray], compressed: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if compressed:
        np.savez_compressed(path, **arrays)
    else:
        np.savez(path, **arrays)


def build_sparse_pauli_mpo(
    driver: DMRGDriver,
    bonds: list[tuple[int, int]],
    order: list[int],
    gates: list[tuple[str, tuple[int, ...]]] | None = None,
    real: bool = True,
    pinning_h: float = 0.0,
    pinning_angle_offset: float = 0.0,
    iprint: int = 0,
):
    """Build compact block2 SGB Pauli MPO using sparse operator terms (no explicit I's).

    Matches check.py's conjugated Hamiltonian C^dag H C (dropping odd-Y strings when real=True).
    Optional pinning_h adds -pinning_h * sum_i (cos(th_i) Z_check + sin(th_i) X_check)
    in the bare basis (before Clifford conjugation if gates=None) along the 120-deg XZ state.
    """
    terms = conjugate_terms(heisenberg_terms(bonds), gates or [])
    if pinning_h != 0.0:
        pin_terms: list[tuple[float, dict[int, str]]] = []
        for s in range(NSITE):
            x, y = site_coords(s)
            th = 2.0 * math.pi * ((x + y) % 3) / 3.0 + pinning_angle_offset
            cz = -pinning_h * math.cos(th)
            cx = -pinning_h * math.sin(th)
            if abs(cz) > 1e-15:
                pin_terms.append((cz, {s: "Z"}))
            if abs(cx) > 1e-15:
                pin_terms.append((cx, {s: "X"}))
        terms = terms + conjugate_terms(pin_terms, gates or [])

    pos_map = {s: k for k, s in enumerate(order)}
    acc: dict[tuple[tuple[int, str], ...], float] = {}
    for coef, ops in terms:
        key = tuple(sorted((pos_map[s], a) for s, a in ops.items()))
        acc[key] = acc.get(key, 0.0) + coef

    b = driver.expr_builder()
    for key, c in acc.items():
        if abs(c) < 1e-15:
            continue
        if real:
            ny = sum(1 for _, a in key if a == "Y")
            if ny % 2 == 1:
                continue
            # block2 real Pauli mode uses Y_b2 = [[0,-1],[1,0]]; after basis flip s->1-s,
            # Y_b2 -> +i Y_check, so (ny Y's) needs factor (-1)^(ny/2) = (1 - ny%4).
            c_eff = float(c) * (1 - (ny % 4))
        else:
            c_eff = c
        op_str = "".join(a for _, a in key)
        idxs = [k for k, _ in key]
        b.add_term(op_str, idxs, c_eff)
    return driver.get_mpo(b.finalize(adjust_order=False), iprint=iprint)


def build_u1_heis_mpo(
    driver: DMRGDriver,
    bonds: list[tuple[int, int]],
    order: list[int],
    iprint: int = 0,
):
    """Build block2 SGB(heis_twos=1) U(1) MPO for H = sum (4 Sz Sz + 2 S+ S- + 2 S- S+)."""
    pos = {s: k for k, s in enumerate(order)}
    b = driver.expr_builder()
    for i, j in bonds:
        pi, pj = sorted((pos[i], pos[j]))
        b.add_term("ZZ", [pi, pj], 4.0)
        b.add_term("PM", [pi, pj], 2.0)
        b.add_term("MP", [pi, pj], 2.0)
    return driver.get_mpo(b.finalize(), iprint=iprint)


def build_su2_heis_mpo(
    driver: DMRGDriver,
    bonds: list[tuple[int, int]],
    order: list[int],
    iprint: int = 0,
):
    """Build block2 SU2(heis_twos=1) MPO for H = 4 sum S_i . S_j."""
    pos = {s: k for k, s in enumerate(order)}
    b = driver.expr_builder()
    coef = -2.0 * math.sqrt(3.0)
    for i, j in bonds:
        pi, pj = sorted((pos[i], pos[j]))
        b.add_term("(T+T)0", [pi, pj], coef)
    return driver.get_mpo(b.finalize(adjust_order=False), iprint=iprint)


def export_sgb_pauli_mps(
    driver: DMRGDriver,
    ket,
    order: list[int],
    out_dir: Path | str,
    gates: list[tuple[str, tuple[int, ...]]] | None = None,
    compressed: bool = True,
) -> dict:
    """Export a block2 SGB pauli_mode=True real MPS to dense float64 submission/mps.npz."""
    assert SymmetryTypes.SGB in driver.symm_type
    assert SymmetryTypes.CPX not in driver.symm_type
    ket1 = driver.adjust_mps(ket, dot=1)[0]
    pyket = MPSTools.from_block2(ket1)
    assert len(pyket.tensors) == NSITE

    arrays: dict[str, np.ndarray] = {"order": np.asarray(order, dtype=np.int64)}
    dims = [1]
    for k, t in enumerate(pyket.tensors):
        assert len(t.blocks) == 1
        arr = np.asarray(t.blocks[0].reduced, dtype=np.float64)
        if k == 0:
            arr = arr[None, :, :]
        elif k == NSITE - 1:
            arr = arr[:, :, None]
        # Flip physical index 0 <-> 1 to match check.py basis (0=up Z=+1, 1=down Z=-1)
        arr = np.ascontiguousarray(arr[:, ::-1, :])
        arrays[f"A{k}"] = arr
        dims.append(arr.shape[2])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_npz(out_dir / "mps.npz", arrays, compressed=compressed)
    cliff_path = out_dir / "clifford.txt"
    if gates:
        write_clifford(cliff_path, gates)
    elif cliff_path.exists():
        cliff_path.unlink()
    return {"format": "dense", "max_bond_dim": max(dims), "dims": dims}


def export_u1_mps(
    driver: DMRGDriver,
    ket,
    order: list[int],
    out_dir: Path | str,
    mode: str = "sgb_heis",
    compressed: bool = True,
) -> dict:
    """Export a U(1) block2 MPS (SGB heis_twos=1 or SU2->SZ) to check.py U(1) format."""
    ket1 = driver.adjust_mps(ket, dot=1)[0]
    if mode == "su2":
        tag_sz = f"{ket1.info.tag}_SZEXP"
        ket_u1 = driver.mps_change_to_sz(ket1, tag_sz, sz=0)
        pyket = MPSTools.from_block2(ket_u1)
        q_val = lambda q: int(q.twos)
    elif mode == "sgb_heis":
        pyket = MPSTools.from_block2(ket1)
        q_val = lambda q: int(q.n)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    assert len(pyket.tensors) == NSITE
    bond_sectors: list[dict[int, int]] = [{} for _ in range(NSITE + 1)]
    bond_sectors[0][0] = 1
    bond_sectors[NSITE][0] = 1

    parsed_blocks: list[list[tuple[int, int, int, np.ndarray]]] = []
    for k, t in enumerate(pyket.tensors):
        site_blks = []
        for blk in t.blocks:
            arr = np.asarray(blk.reduced, dtype=np.float64)
            qlabs = blk.q_labels
            if k == 0:
                qp, qr, ql = q_val(qlabs[0]), q_val(qlabs[1]), 0
                mat = arr.reshape(1, arr.shape[1])
            elif k == NSITE - 1:
                ql, qp, qr = q_val(qlabs[0]), q_val(qlabs[1]), 0
                mat = arr.reshape(arr.shape[0], 1)
            else:
                ql, qp, qr = q_val(qlabs[0]), q_val(qlabs[1]), q_val(qlabs[2])
                mat = arr.reshape(arr.shape[0], arr.shape[2])
            assert qp in (1, -1) and ql + qp == qr
            s_idx = 0 if qp == 1 else 1
            if ql in bond_sectors[k]:
                assert bond_sectors[k][ql] == mat.shape[0]
            else:
                bond_sectors[k][ql] = mat.shape[0]
            if qr in bond_sectors[k + 1]:
                assert bond_sectors[k + 1][qr] == mat.shape[1]
            else:
                bond_sectors[k + 1][qr] = mat.shape[1]
            site_blks.append((ql, s_idx, qr, mat))
        parsed_blocks.append(site_blks)

    q_arrays: list[np.ndarray] = []
    offsets: list[dict[int, tuple[int, int]]] = []
    dims = []
    for k in range(NSITE + 1):
        sec = bond_sectors[k]
        q_list = []
        off = {}
        cur = 0
        for q in sorted(sec.keys()):
            d = sec[q]
            off[q] = (cur, cur + d)
            q_list.extend([q] * d)
            cur += d
        q_arrays.append(np.asarray(q_list, dtype=np.int64))
        offsets.append(off)
        dims.append(cur)

    arrays: dict[str, np.ndarray] = {"order": np.asarray(order, dtype=np.int64)}
    for k in range(NSITE + 1):
        arrays[f"q{k}"] = q_arrays[k]

    dq = np.array([1, -1], dtype=np.int64)
    for k in range(NSITE):
        ql_arr, qr_arr = q_arrays[k], q_arrays[k + 1]
        dense = np.zeros((len(ql_arr), 2, len(qr_arr)), dtype=np.float64)
        for ql, s_idx, qr, mat in parsed_blocks[k]:
            l0, l1 = offsets[k][ql]
            r0, r1 = offsets[k + 1][qr]
            dense[l0:l1, s_idx, r0:r1] = mat
        mask = (ql_arr[:, None, None] + dq[None, :, None]) == qr_arr[None, None, :]
        arrays[f"V{k}"] = np.ascontiguousarray(dense[mask], dtype=np.float64)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_npz(out_dir / "mps.npz", arrays, compressed=compressed)
    cliff_path = out_dir / "clifford.txt"
    if cliff_path.exists():
        cliff_path.unlink()
    return {"format": "u1", "max_bond_dim": max(dims), "dims": dims}


def get_su2_expanded_max_dim(driver: DMRGDriver, ket) -> int:
    """Compute exact U(1)-expanded max bond dimension of an SU(2) MPS without saving."""
    ket.info.load_mutable()
    max_d = 1
    for k in range(NSITE + 1):
        if k == 0:
            si = ket.info.left_dims[0]
        elif k == NSITE:
            si = ket.info.right_dims[NSITE - 1]
        else:
            si = ket.info.left_dims[k] if k <= ket.center else ket.info.right_dims[k]
        d = sum((int(si.quanta[i].twos) + 1) * int(si.n_states[i]) for i in range(si.n))
        max_d = max(max_d, d)
    return max_d
