"""Lattice geometry, site orderings, and exact check.py budget/Clifford utilities."""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import eigsh

L = 12
NSITE = L * L
BONDS_SHA256 = "609a37f00c06e860f9b928994b3befccd6ce7dd1f1e0c24ddadc8fd1603144ae"
MAX_CHANNELS = 96
MAX_FLOPS = 2.0e14
MAX_GATES = 5000

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BONDS_PATH = PROJECT_ROOT / "package" / "environment" / "task" / "files" / "bonds.txt"


def load_bonds(path: Path | str = BONDS_PATH) -> list[tuple[int, int]]:
    """Load the 385 triangular lattice bonds and verify SHA-256."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != BONDS_SHA256:
        raise ValueError(f"bonds.txt sha256 mismatch: {digest} != {BONDS_SHA256}")
    bonds = [
        tuple(int(v) for v in ln.split())
        for ln in data.decode().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    assert len(bonds) == 385
    return bonds  # type: ignore[return-value]


def site_coords(s: int) -> tuple[int, int]:
    return divmod(s, L)


def coord_site(x: int, y: int) -> int:
    return x * L + y


def adjacency_matrix(bonds: list[tuple[int, int]]) -> np.ndarray:
    adj = np.zeros((NSITE, NSITE), dtype=np.float64)
    for i, j in bonds:
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    return adj


def make_orderings(bonds: list[tuple[int, int]]) -> dict[str, list[int]]:
    """Generate a diverse set of candidate 1D MPS orderings for the 12x12 rhombus."""
    orders: dict[str, list[int]] = {}

    # 1. Standard row-major snake (varbench baseline)
    o = []
    for x in range(L):
        ys = range(L) if x % 2 == 0 else range(L - 1, -1, -1)
        for y in ys:
            o.append(coord_site(x, y))
    orders["row_snake"] = o

    # 2. Standard row-major comb
    orders["row_comb"] = [coord_site(x, y) for x in range(L) for y in range(L)]

    # 3. Diagonal d = x - y (long axis of rhombus) — snake & comb variants
    diags_xm: list[list[int]] = []
    for d in range(-(L - 1), L):
        pts = [(x, x - d) for x in range(L) if 0 <= x - d < L]
        diags_xm.append([coord_site(x, y) for x, y in pts])

    orders["diag_xm_comb"] = [s for grp in diags_xm for s in grp]
    orders["diag_xm_snake"] = [
        s for idx, grp in enumerate(diags_xm) for s in (grp if idx % 2 == 0 else grp[::-1])
    ]
    orders["diag_xm_snake_odd"] = [
        s for idx, grp in enumerate(diags_xm) for s in (grp[::-1] if idx % 2 == 0 else grp)
    ]

    # 4. Diagonal d = x - y with alternating 2-site zipper / micro-snake (pairs across consecutive diags)
    # Pair diagonals (d, d+1) interleaved along x+y
    o_zip = []
    for start in range(-(L - 1), L, 2):
        pts = []
        for d in (start, start + 1):
            if -(L - 1) <= d <= L - 1:
                for x in range(L):
                    y = x - d
                    if 0 <= y < L:
                        pts.append((x + y, d, coord_site(x, y)))
        pts.sort()
        if ((start + L - 1) // 2) % 2 == 1:
            pts.reverse()
        o_zip.extend(p[2] for p in pts)
    orders["diag_xm_pair_snake"] = o_zip

    # 5. Diagonal d = x + y (short axis — for reference comparison)
    diags_xp: list[list[int]] = []
    for ssum in range(2 * L - 1):
        pts = [(x, ssum - x) for x in range(L) if 0 <= ssum - x < L]
        diags_xp.append([coord_site(x, y) for x, y in pts])
    orders["diag_xp_snake"] = [
        s for idx, grp in enumerate(diags_xp) for s in (grp if idx % 2 == 0 else grp[::-1])
    ]

    # 6. Fiedler vector (2nd smallest eigenvector of graph Laplacian)
    adj = adjacency_matrix(bonds)
    lap = np.diag(adj.sum(axis=1)) - adj
    _, vecs = eigsh(lap, k=2, which="SM")
    fiedler = vecs[:, 1]
    orders["fiedler"] = np.argsort(fiedler).tolist()

    # 7. Reverse Cuthill-McKee
    rcm = reverse_cuthill_mckee(csr_matrix(adj))
    orders["rcm"] = rcm.tolist()

    # 8. Tilted geometric projections along angles near the long axis (x - y)
    # Euclidean coords with 120 deg between e1=(1,0) and e2=(-1/2, sqrt(3)/2):
    # r(x,y) = (x - 0.5*y, sqrt(3)/2 * y); long axis is x-y direction ~ (3/2, -sqrt(3)/2)
    coords = np.array([[x - 0.5 * y, 0.5 * math.sqrt(3.0) * y] for x in range(L) for y in range(L)])
    for deg in (0, 10, 20, 30, 45, 60):
        th = math.radians(deg)
        proj = coords[:, 0] * math.cos(th) + coords[:, 1] * math.sin(th)
        perp = -coords[:, 0] * math.sin(th) + coords[:, 1] * math.cos(th)
        # Sort primarily by proj, break ties by perp
        idx = sorted(range(NSITE), key=lambda i: (round(proj[i], 6), round(perp[i], 6)))
        orders[f"euclid_deg{deg}"] = idx

    # 9. Diagonal d = x - y, middle-out-folded? No, try 2-column folded diag_xm (symmetric)
    # Also try greedy minimum-cut ordering starting from acute corner (0, 11)
    nbrs: list[list[int]] = [[] for _ in range(NSITE)]
    for i, j in bonds:
        nbrs[i].append(j)
        nbrs[j].append(i)
    placed = [False] * NSITE
    order_greedy = [coord_site(0, L - 1)]
    placed[order_greedy[0]] = True
    for _ in range(NSITE - 1):
        best_v = -1
        best_score = (10**9, 10**9, 10**9)
        for v in range(NSITE):
            if placed[v]:
                continue
            in_deg = sum(1 for u in nbrs[v] if placed[u])
            if in_deg == 0:
                continue
            out_deg = len(nbrs[v]) - in_deg
            x, y = site_coords(v)
            # Minimize change in cut (out_deg - in_deg), then x-y, then proximity to last
            last_x, last_y = site_coords(order_greedy[-1])
            dist = abs(x - last_x) + abs(y - last_y)
            sc = (out_deg - in_deg, x - y, dist)
            if sc < best_score:
                best_score = sc
                best_v = v
        placed[best_v] = True
        order_greedy.append(best_v)
    orders["greedy_mincut"] = order_greedy

    for name, ord_list in orders.items():
        assert sorted(ord_list) == list(range(NSITE)), f"Bad order {name}"
    return orders


# ---- Exact check.py Pauli/Clifford/trie/flop replica -------------------------

PM = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
LET = "IXYZ"
_S2 = 1.0 / math.sqrt(2.0)
GATES1 = {
    "H": np.array([[1, 1], [1, -1]], dtype=complex) * _S2,
    "S": np.diag([1.0, 1j]),
    "S_DAG": np.diag([1.0, -1j]),
    "X": PM["X"],
    "Y": PM["Y"],
    "Z": PM["Z"],
    "SQRT_X": np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex) / 2.0,
    "SQRT_X_DAG": np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]], dtype=complex) / 2.0,
}
_CX = np.eye(4, dtype=complex)[[0, 1, 3, 2]]
GATES2 = {
    "CX": _CX,
    "CNOT": _CX,
    "CZ": np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex),
    "SWAP": np.eye(4, dtype=complex)[[0, 2, 1, 3]],
}

_TABLES_CACHE: tuple[dict, dict] | None = None


def _match_pauli(mat: np.ndarray, nq: int) -> tuple[int, str]:
    for lets in itertools.product(LET, repeat=nq):
        p = PM[lets[0]] if nq == 1 else np.kron(PM[lets[0]], PM[lets[1]])
        t = np.trace(p.conj().T @ mat) / (2**nq)
        if abs(abs(t) - 1.0) < 1e-9:
            return (1 if t.real > 0 else -1), "".join(lets)
    raise RuntimeError("Not a Clifford")


def clifford_tables() -> tuple[dict, dict]:
    global _TABLES_CACHE
    if _TABLES_CACHE is None:
        t1, t2 = {}, {}
        for g, mat in GATES1.items():
            t1[g] = {a: _match_pauli(mat.conj().T @ PM[a] @ mat, 1) for a in LET}
        for g, mat in GATES2.items():
            t2[g] = {}
            for a in LET:
                for b in LET:
                    t2[g][a + b] = _match_pauli(
                        mat.conj().T @ np.kron(PM[a], PM[b]) @ mat, 2
                    )
        _TABLES_CACHE = (t1, t2)
    return _TABLES_CACHE


def heisenberg_terms(bonds: list[tuple[int, int]]) -> list[tuple[float, dict[int, str]]]:
    return [(1.0, {i: a, j: a}) for i, j in bonds for a in "XYZ"]


def conjugate_terms(
    terms: list[tuple[float, dict[int, str]]],
    gates: list[tuple[str, tuple[int, ...]]],
) -> list[tuple[float, dict[int, str]]]:
    if not gates:
        return terms
    t1, t2 = clifford_tables()
    out = []
    for coef, ops in terms:
        p = dict(ops)
        sgn = 1
        for name, qs in reversed(gates):
            if len(qs) == 1:
                a = p.get(qs[0], "I")
                if a == "I":
                    continue
                s, b = t1[name][a]
                sgn *= s
                p[qs[0]] = b
            else:
                a = p.get(qs[0], "I") + p.get(qs[1], "I")
                if a == "II":
                    continue
                s, b = t2[name][a]
                sgn *= s
                for q, lt in zip(qs, b):
                    if lt == "I":
                        p.pop(q, None)
                    else:
                        p[q] = lt
        p = {q: v for q, v in p.items() if v != "I"}
        out.append((coef * sgn, p))
    return out


def merge_terms(
    terms: list[tuple[float, dict[int, str]]],
    order: list[int],
    real: bool = True,
) -> list[tuple[float, tuple[tuple[int, str], ...]]]:
    pos = {s: k for k, s in enumerate(order)}
    acc: dict[tuple[tuple[int, str], ...], float] = {}
    for coef, ops in terms:
        key = tuple(sorted((pos[s], a) for s, a in ops.items()))
        acc[key] = acc.get(key, 0.0) + coef
    out = []
    for key, c in acc.items():
        if abs(c) < 1e-15:
            continue
        if real:
            ny = sum(1 for _, a in key if a == "Y")
            if ny % 2:
                continue
            c = c * ((-1) ** (ny // 2))
            key = tuple((k, "y" if a == "Y" else a) for k, a in key)
        out.append((float(c), key))
    return out


def build_trie(strings: list[tuple[float, tuple[tuple[int, str], ...]]], n: int = NSITE):
    trans = [{} for _ in range(n)]
    chan = [{} for _ in range(n + 1)]
    nchan = [2] * (n + 1)
    for coef, st in strings:
        first, last = st[0][0], st[-1][0]
        at = dict(st)
        prefix = ()
        cin = 0
        for k in range(first, last + 1):
            op = at.get(k, "I")
            if k == last:
                key = (cin, 1, op)
                trans[k][key] = trans[k].get(key, 0.0) + coef
                break
            prefix = prefix + ((k, op),)
            cout = chan[k + 1].get(prefix)
            if cout is None:
                cout = chan[k + 1][prefix] = nchan[k + 1]
                nchan[k + 1] += 1
            trans[k][(cin, cout, op)] = 1.0
            cin = cout
    out = []
    for k in range(n):
        t = [(0, 0, "I", 1.0), (1, 1, "I", 1.0)] + [
            (a, b, op, c) for (a, b, op), c in trans[k].items()
        ]
        out.append(t)
    return out, nchan


def uniform_qr_dims(dmax: int, n: int = NSITE) -> list[int]:
    dq = [1]
    for k in range(1, n):
        dq.append(min(dmax, 2 * dq[-1]))
    # Also cap from right for realistic MPS
    dr = [1]
    for k in range(1, n):
        dr.append(min(dmax, 2 * dr[-1]))
    dr.reverse()
    return [min(a, b) for a, b in zip(dq + [1], [1] + dr)]


def check_budget(
    bonds: list[tuple[int, int]],
    order: list[int],
    gates: list[tuple[str, tuple[int, ...]]] | None = None,
    dmax: int = 1024,
    real: bool = True,
    dims: list[int] | None = None,
) -> dict:
    """Compute exact check.py channel counts and flop cost."""
    gates = gates or []
    terms = conjugate_terms(heisenberg_terms(bonds), gates)
    strings = merge_terms(terms, order, real=real)
    trans, nchan = build_trie(strings, NSITE)
    if dims is None:
        dq = uniform_qr_dims(dmax, NSITE)
    else:
        dq = [1]
        for k in range(1, NSITE):
            dq.append(min(dims[k], 2 * dq[-1]))
        dq.append(1)
    flops = 0.0
    for k in range(NSITE):
        dl, dr = dq[k], dq[k + 1]
        nold = len({a for a, _, _, _ in trans[k]})
        nnew = len({b for _, b, _, _ in trans[k]})
        flops += (
            4.0 * dl * dl * dr * nold
            + 8.0 * nold * nnew * dl * dr
            + 4.0 * dl * dr * dr * nnew
            + 8.0 * dl * dr * dr
        )
    if not real:
        flops *= 4.0
    pos = {s: k for k, s in enumerate(order)}
    bond_cuts = [0] * (NSITE - 1)
    for i, j in bonds:
        a, b = sorted((pos[i], pos[j]))
        for c in range(a, b):
            bond_cuts[c] += 1
    return {
        "n_gates": len(gates),
        "n_strings": len(strings),
        "max_channels": max(nchan),
        "avg_channels": float(np.mean(nchan)),
        "flops": flops,
        "flop_frac": flops / MAX_FLOPS,
        "max_bond_cut": max(bond_cuts),
        "avg_bond_cut": float(np.mean(bond_cuts)),
        "sum_bond_len": sum(abs(pos[i] - pos[j]) for i, j in bonds),
        "rms_bond_cut": float(np.sqrt(np.mean(np.square(bond_cuts)))),
        "fits": (len(gates) <= MAX_GATES and max(nchan) <= MAX_CHANNELS and flops <= MAX_FLOPS),
    }


def write_clifford(path: Path | str, gates: Iterable[tuple[str, tuple[int, ...]]]) -> None:
    lines = []
    for name, qs in gates:
        lines.append(f"{name} " + " ".join(str(q) for q in qs))
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="ascii")


if __name__ == "__main__":
    bonds = load_bonds()
    orders = make_orderings(bonds)
    print(
        f"{'Order':<20} {'MaxCut':>6} {'AvgCut':>6} {'SumLen':>6} {'MaxCh':>5} "
        f"{'AvgCh':>5} {'Flops1024':>10} {'Flops512':>10}"
    )
    for name, ord_list in orders.items():
        b1024 = check_budget(bonds, ord_list, dmax=1024)
        b512 = check_budget(bonds, ord_list, dmax=512)
        print(
            f"{name:<20} {b1024['max_bond_cut']:>6d} {b1024['avg_bond_cut']:>6.2f} "
            f"{b1024['sum_bond_len']:>6d} {b1024['max_channels']:>5d} {b1024['avg_channels']:>5.1f} "
            f"{b1024['flop_frac']*100:>9.1f}% {b512['flop_frac']*100:>9.1f}%"
        )
