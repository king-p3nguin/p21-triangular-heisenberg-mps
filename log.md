# Problem 21 (`triangular-heisenberg-mps`) — Experimental Log

## 0. Problem Setup & Compliance

- **Target**: Exact variational upper bound $E = \langle \psi | H | \psi \rangle / \langle \psi | \psi \rangle$ for the $12 \times 12$ open triangular-lattice spin-1/2 Heisenberg antiferromagnet ($N = 144$ sites, $385$ bonds, $H = \sum_{\langle ij\rangle} (X_i X_j + Y_i Y_j + Z_i Z_j)$ in Pauli units).
- **Compliance**: Downloaded exclusively the public task and checker files (`package/environment/task/task.md`, `package/environment/task/files/bonds.txt`, `package/tests/check.py`, `package/tests/files/bonds.txt`; `bonds.txt` SHA-256 `609a37f00c06e860f9b928994b3befccd6ce7dd1f1e0c24ddadc8fd1603144ae`; `check.py` SHA-256 `9e9d97b50741f0710a15de327711144ee001eac5f4b37bd5e18724272ab9fb1a`). Zero `*solution*` files were downloaded, created, or inspected. No external published checkpoints or benchmark run scripts were used; all states were optimized from scratch. Literature freeze date `2026-11-10` respected throughout.
- **Milestones (`records_version = 37f7a6c788c3`)**:
  - `L1 = -294.6224149903317` (varbench ITensor $U(1)$ $D = 1024$ DMRG)
  - `L2 = -294.896` (2022 2D gated RNN VMC)
  - varbench lowest (`not a line`): `-296.677327164` (ITensor $D = 3000$ DMRG)
  - `record = -298.0691712` (Moss et al., *Phys. Rev. B* 112, 134449 (2025), 2D RNN VMC MC estimate, $\sigma = 0.054$, `match_tol = 0.108`)
  - **`L3`**: $E < -298.1771712$ at $D \le 1024$
  - **`L4`**: $E \le -297.9611712$ with every bond dimension $D_k \le 512$
- **Hardware**: Intel i7-12700F (8 physical P-cores + E-cores, 15 GiB RAM), NVIDIA RTX 3060 Ti (8 GiB VRAM, `sm_86`, CUDA 13.5 `nvcc V13.5.37`).

---

## 1. Phase 1–2: Custom CUDA Engine, Symmetry Ablation, and Real vs. Complex MPS

### Engine Verification
- Built an exact upper-triangular SVD-compressed real MPO (`src/mpo_builder.py`) and custom CUDA/cuBLAS/cuSOLVER dense real 2-site & 1-site DMRG engine (`src/gpu_dmrg.cu`, `src/dmrg_engine.py`) with disk-spilled environments (`EnvStore`) and streaming atomic `.npz` writer (`zipfile` + `np.lib.format.write_array` + `os.replace`, `< 32 MB` extra RAM at $D=1024$).
- Discovered that OpenBLAS multi-threading across Intel Alder Lake hybrid P+E cores suffers severe thread-barrier stragglers; setting `OPENBLAS_NUM_THREADS=1` during GPU-driven runs (and `taskset -c 0,2,4,6,8,10,12,14` with 8 threads for CPU BLAS / `check.py`) gave a **~4× speedup** (`check.py` dropped from `1091.8 s` to `222.7–269.8 s`).

### Why Dense Real Non-$U(1)$ Beats $SU(2)$, $U(1)$, and Complex MPS
- **$SU(2)$ & $U(1)$ vs. Dense Real Non-$U(1)$ (`src/bench_u1_su2.py`)**:
  - `block2` $SU(2)$ DMRG (expanded `maxD_U1 = 542`): `-292.74`.
  - `block2` $U(1)$ ($S_z = 0$) DMRG at $D = 256$: `-291.35` (and varbench $U(1)$ $D = 1024$: `-294.6224`).
  - Dense real non-$U(1)$ MPS initialized in the $120^\circ$ coplanar $XZ$ Néel manifold breaks continuous $SU(2)$ symmetry and sheds the $\sim \ln N$ Anderson-tower entanglement: at the same $D = 256$ it reaches `-294.2` to `-296.15` (**`3.5–4.8` energy units lower** than $U(1)/SU(2)$!).
- **Exact Real vs. Complex MPS Equivalence**:
  - Because $H$ is real symmetric, Real MPS($D$) is a strict subset of Complex MPS($D$) (so an apparent complex deficit in under-converged $6\times 6$ runs reflects local-basin trapping, not lower representational power). Exact dense-`H2` 2-site DMRG on the $4\times 4$ open triangular cluster confirmed that globally converged Complex MPS($D$) equals Real MPS($D$) to machine precision (`D=4: -27.91109194 vs. -27.91109193`; `D=8: -29.77549128 vs. -29.77549127`; difference `0.00000000`). Real MPS therefore achieves 100% of the variational capacity at fixed $D$ while avoiding `check.py`'s 4× complex FLOP penalty and dropping all odd-$Y$ Pauli strings identically.
- **Exact $SO(2)$ $R_y(\theta)$ Symmetry Projection (`src/exp_camps_and_proj.py`)**:
  - Tested on converged $D=512$ states: 2-angle $60^\circ$ $R_y$ superposition (exact $D \le 1024$ MPS) lowered $E$ by `-0.315`, and $K=12$ projection ($m=0$ sector) lowered $E$ by `-0.578`. Natural unconstrained 2-site DMRG at $D=1024$ lowers $\langle S^2 \rangle$ smoothly (`6.37 -> 4.91 -> 3.35 -> 3.19`) and reaches far lower energy than rigid $R_y$ superposition.

---

## 2. Phase 3–8: $\lambda S^2$ Annealing, Bulk vs. Corner CAMPS, and 2-Wide Ribbon Benchmarks

- **$\lambda \mathbf{S}_{\text{tot}}^2$ Annealing Schedule (`src/exp_phase3b_basins.py`)**: Adding a decaying spin-singlet penalty $H(\lambda) = H + \lambda \mathbf{S}_{\text{tot}}^2$ ($\lambda \in \{0.40, 0.15, 0.04\} \to 0$) during $D = 64 \to 128 \to 256$ guided noise-free runs into a deeper, lower-$\langle S^2 \rangle$ basin. (In Phase 14 below, fixing the MPO $\sqrt{2}$ normalization enabled decaying White perturbative noise, allowing even random or $120^\circ$-pinned starts to converge directly into the same global basin.)
- **Bulk vs. Corner CAMPS (`src/phase6_camps_boost.py`, `src/phase7_online_camps.py`)**:
  - Implemented exact real 2-qubit Clifford coset enumeration (`18` left-cosets of $(\mathrm{Cl}_1(\mathbb{R}) \times \mathrm{Cl}_1(\mathbb{R})) \backslash \mathrm{Cl}_2(\mathbb{R})$), exact local 2-site MPO SVD conjugation, exact `IncrementalBudgetTracker` (`flops_diff = 0.00e+00` vs. `check.py`), and `commute_swaps_into_order` (`diff = 0.00e+00`).
  - On the $120^\circ$ symmetry-broken bulk ($|\langle \boldsymbol{\sigma}_i \rangle| \approx 0.45$), local spins sit at $\pm 120^\circ$ magic states relative to the stabilizer octahedron; every entangling coset — across all 19 nontrivial cosets of $\mathrm{Cl}_2(\mathbb{C}) / (\mathrm{Cl}_1 \times \mathrm{Cl}_1)$ — **worsens** bulk Rényi-2 purity (`0.86–0.96 < 1.0`).
  - Conversely, on the strongly singletized obtuse corners (`(0,0)-(0,1)` and `(11,11)-(11,10)`), local 2-qubit Cliffords dramatically reduce entanglement and truncation error (see Phase 14).
- **Early Ordering Benchmarks at $D = 256$**: `quad_rhombus` (`-288.878`), `stripe_blk_6` (`-294.106`), `clean_rib_w4` (`-294.215`), `clean_rib_w3` (`-294.827`), `clean_rib_w2` (`-295.110`), `p8c_polished` (`-295.396`).

---

## 3. Phase 9–13: FP64-Gram GPU Upgrade, Corner Relocation, and Exponential-Bottleneck 2-Wide Ordering

- **Phase 9 (FP64-Gram GPU SVD Fix -> `E = -298.122343`, `L2`)**: At $D = 1024$, tail Schmidt weights drop to $p_{1024} \approx 2\times 10^{-8}$, below the FP32 Gram squaring floor ($\sim 5\times 10^{-7}$). Upgrading GPU Gram formation and eigendecomposition to exact binary64 (`dmrg_gram_2site_f64`, `dmrg_gram_1site_f64`, `cusolverDnDsyevd`) reached `E = -298.1223429778046` on `p8c_polished` (beating the 2025 RNN record `-298.0692` by `-0.053`, within `0.055` of `L3`).
- **Phase 10–11 (Stranded Boundary-Corner Relocation -> First `L3`, `E = -298.302533`)**: Relocating stranded obtuse-corner sites `(11,10)` and `(3,0)` lowered energy by `-0.365` at `D=256` (`-295.7613`), `-0.247` at `D=512` (`-297.2339`), and `-0.1802` at `D=1024` (`E = -298.302532609913`, `score = 34.3876`, `L3`).
- **Phase 12–13 (Exact Bond-Correlation Exponential-Bottleneck SA -> `E = -298.344989`)**:
  - Measured all 385 exact bond correlations $C_{ij} = \langle X_i X_j + Y_i Y_j + Z_i Z_j \rangle$ (verified to `2.84e-13` at $D=1024$): `corner` mean `-1.11`, min **`-2.09`**; `edge-edge` mean `-1.10`, min **`-1.71`**; `bulk` mean `-0.73`.
  - Optimizing an exact-$|C_{ij}|$-weighted exponential bottleneck objective on a 2-wide diagonal ribbon plus online SWAP polish reached `D = 256: -295.8224`, `D = 512: -297.2689`, and `D = 1024: -298.344988504295` (`score = 35.8736`, `0` gates, `max_channels = 41`, `<S_tot^2> = 3.354393`).

---

## 4. Phase 14: Adversarial Code Audit, Critical Numerical Fixes, 3-Wide Micro-Zigzag Hilbert-Blob Ordering, & $C_2$-Symmetric Corner Bell Disentanglers (`E = -298.3955042`)

### Critical Bugs Found & Fixed During Independent Audit
1. **Catastrophic `2.223e+06` MPO Entry Blowup (`src/mpo_builder.py`)**:
   - *Root cause*: `compress_mpo_uppertri()` reshaped open MPO blocks `(n_open, 4*wR)` and set `vt` rows to Frobenius norm `1.0` instead of $\sqrt{2}$ (the Frobenius norm of $2\times 2$ Pauli matrices $I, X, iY, Z$). Every identity-carrying open channel was therefore multiplied by $\sqrt{2}$ per site, producing exponential blowup $2^{\text{span}/2}$ up to **`2.223e+06`** at cut $k = 97$.
   - *Consequences*: (a) caused `phase7_online_camps.py --self-test` to fail (`diff(loc-ref) = 2.48e-10 > 1e-10`); (b) caused `+0.0105` FP32 GPU environment drift at `D = 1024`; and (c) was the true cause of White perturbative noise exploding by `+0.60` (previously misattributed to unnormalized dense Gram expansion, because $\|U_m\|^2$ scaled like $10^{5}$–$10^{12}$).
   - *Fix*: Rescaled SVD factors by $\sqrt{2}$ with 4-pass iterative diagonal channel balancing (**`max|W|` dropped from `2.223e+06` to `1.628–1.649`**), and added `shift_mpo_energy(W, e_shift)` ($H \mapsto H + E_{\text{shift}} I$) so accumulated environments stay $O(1)$ instead of $O(300)$.
   - *Verified effect*: `mpo_builder.py` exact error `1.92e-15` (bare) / `2.44e-15` (Clifford); `phase7_online_camps.py --self-test` now passes (`5.40e-13`); FP32 GPU drift dropped **~600×** at `D=256/512` and **~130×** at `D=1024` (`1.05e-2 -> 8.0e-5`); White perturbative noise (`noise = 1e-4 -> 2e-6 -> 0`) now works cleanly (`dmrg_engine.py` self-test passes with `diff = 3.41e-13`), beats `noise = 0` by `-0.012` to `-0.020` at `D=256`, and makes even random initialization converge to the same global basin as $\lambda S^2$ annealing.
2. **Exact FP64 Eigenvector Projection (`src/gpu_dmrg.cu`, `src/dmrg_engine.py`)**:
   - Added zero-extra-VRAM `dmrg_gemm_f64` (`cublasDgemm`) and wired `GpuDmrgSolver._matmul` to use binary64 GEMM whenever `fp64_gram=True`, preventing FP32 truncation of the `cusolverDnDsyevd` eigenvectors. Replaced slow `np.einsum` in `canonicalize_right`/`canonicalize_left` and `fp64_polish_1site.py` with BLAS matmuls.
3. **Discarded Return Value & Broken Reproduction (`src/phase12_exp_order_lab.py`, `src/reproduce_championship.py`)**:
   - Fixed `measure_exact_bond_correlations()` discarding the return value of `canonicalize_right(As)`.
   - Fixed `phase12_exp_order_lab.py` crashing with `FileNotFoundError` after `scratch/` cleanup and created the fully self-contained end-to-end reproduction driver `src/reproduce_championship.py` + `src/sa_order_fast.cpp`.

### 2D Ordering Phase Diagram & 3-Wide Micro-Zigzag Hilbert-Blob Discovery
An entanglement autopsy of the Phase 13 `D = 1024` state showed all 4 worst bottlenecks (`S = 3.55–3.63, p_1024 = 1.63e-6`) sat at the two obtuse corners with span-40/41 edge bonds crossing them. Using a compiled C++17 simulated annealing engine (`src/sa_order_fast.cpp`, millions of steps in seconds) optimizing exact-$|C_{ij}|$-weighted exponential edge-cut + vertex-cut + high-locality $\beta \sum w_{ij} \ln(1 + |p_i - p_j|)$ uncovered a clear 2D ordering phase diagram at `D = 256` (fixed MPO + Shifted-H + White noise):

| Ordering Family | `maxCh` / `maxW` | Exact FP64 `E256` | Notes |
|---|---:|---:|---|
| `row_snake` | `46 / 43` | `-288.62` (`D=128`) | Long column bonds |
| `diag_xm_snake` | `38 / 38` | `-294.876` | Diagonal snake baseline |
| `true_hilbert` | `68 / 55` | `-293.37` | Excessive `maxCut = 47` |
| `rib_w2_sh1` (2-wide ribbon) | `44 / 41` | `-295.12` | Best hand-built 2-wide ribbon |
| Phase 13 `submission_ord` (2-wide SA) | `41 / 38` | `-295.822` | Prior 2-wide SA winner |
| `c11_logd_30` (C++ SA, high locality) | `43 / 40` | `-295.904` | Emergent local folds |
| `h8_hilb_v16` (C++ SA, vertex-capped) | `42 / 39` | `-295.987` | Hilbert-blob diagonal folds |
| `c12_logd_60` (C++ SA, `beta=6.0`) | `43 / 40` | `-296.011` | Strong local clustering |
| **`z3_sym_b50_v16` (3-wide micro-zigzag)** | **`41 / 38`** | **`-296.051`** | **`139/143` adj edges, `293/385` `d<=5`, compact $4\times 4$ corners** |
| **`z3_sym_b50_v16` + SWAP + 6 corner gates** | **`45 / 39`** | **`-296.147`** | **`-0.3248` below Phase 13 at `D = 256`!** |

### Automated Discovery of Exact $C_2$-Symmetric Obtuse-Corner Bell Disentanglers
Scanning all 20 complex $\mathrm{Cl}_2(\mathbb{C}) / (\mathrm{Cl}_1 \times \mathrm{Cl}_1)$ cosets on the Phase 13 `D=1024` state showed zero gain in the $120^\circ$ bulk (`I = 1.0000`) but massive Rényi-2 purity gains at both obtuse corners (`(11,11)-(11,10)`: pure real `CX` `+33.4%`; `(0,1)-(0,0)`: pure real `CX` `+22.0%`), which Phase 12b had previously rejected only because of its overly tight `max_w_limit = 40` cap.

Relaxing the online `trunc(256)`-minimizing $\mathrm{Cl}_2(\mathbb{R})$ polish cap to `max_w <= 44, max_ch <= 54` on `z3_sym_b50_v16` automatically discovered the exact $C_2$-symmetric 6-gate circuit on `(0,1)-(0,0)` (MPS positions `[86, 87]`) and `(11,10)-(11,11)` (MPS positions `[55, 54]`):
```text
CX 1 0
CZ 1 0
H 1
CX 142 143
CZ 143 142
H 142
```
Algebraically, $C_{a,b} = H_a \cdot \mathrm{CZ}_{a,b} \cdot \mathrm{CX}_{a\to b}$ satisfies $C_{a,b} (|+\rangle_a |-\rangle_b) = -|\Psi^-\rangle_{ab}$ and $C_{a,b}^\dagger (X_a X_b + Y_a Y_b + Z_a Z_b) C_{a,b} = X_b - X_a + X_a X_b$, turning the strongly-singletized corner Heisenberg dimers into purely diagonal single-qubit `X` operators and cutting `max_trunc(256)` by `35%` (`5.20e-4 -> 3.39e-4`) at only `+4` MPO channels (`41 -> 45/96`, `maxW = 39`, `18.24%` FLOPs).

### Phase 14 Convergence Progression (All Stages Exact-Verified)
| Stage | `D` | Exact FP64 `E` | `max_S` | `maxCh` / `maxW` | Notes |
|---|---:|---:|---:|---:|---|
| `z3_sym_b50_v16` (raw, 0 gates) | 256 | `-296.0512` | `2.86` | `41 / 38` | `drift = +4.2e-7` |
| + online `trunc(256)` SWAP polish | 256 | `-296.1326` | `2.85` | `41 / 38` | 0 gates |
| + online `trunc(256)` `Cl_2(R)` polish | 256 | `-296.147244` | `2.84` | `45 / 39` | 6 $C_2$-sym corner gates (`-0.3248` vs Phase 13) |
| `D = 512` (8×2s + 4×1s + 5 SWAPs + 3×2s + 2×1s) | 512 | **`-297.4359094767`** | `3.21` | `45 / 39` | **Officially verified by `check.py`** (`34.4 s`, `L2`, `score = 28.2863`); `-0.1670` vs Phase 13; `-0.7586` below varbench `D=3000` |
| **`D = 1024` final (`submission/`)** (14×2s + 5×1s) | **1024** | **`-298.3955041920`** | **`3.600`** | **`45 / 39`** | `112.5 min` GPU; GPU `E_end = -298.395584` (`drift = 8.0e-5`); worst `p_1024 = 8.59e-7` (nearly 2× below Phase 13's `1.63e-6`) |

### Exact Physical Observables of Final Verified Submission (`psi = C |mps>`)
- Independent exact MPO verification: `E_mpo(C^dag H C on |mps>) = -298.39550419201805` (`|diff vs check.py| = 3.98e-13`); applying exact $4\times 4$ corner gates directly to adjacent MPS pairs `[54, 55]` and `[86, 87]` gives bare `E(H on C|mps>) = -298.39550419201743` (`|diff vs check.py| = 2.27e-13`).
- Gauge & schema: exact keys `{order, A0..A143}`, finite `float64`, `||A0||_F = 0.9999999964`, `max_right_iso_err(k=1..143) = 1.21e-13`.
- Exact physical total spin squared: **`<S_tot^2>(psi = C|mps>) = 3.186721`** (down from `3.354393` in Phase 13), while bare `|mps>` has `<S_tot^2>(|mps>) = 6.073960` — directly showing that the 6 corner Bell-disentangler gates offload `2.887` units of spin-singlet correlation from the MPS.
- Sublattice magnetizations of `psi = C|mps>`:
  - Sublattice 0: `|m| = 0.2991`, angle `+1.65°`
  - Sublattice 1: `|m| = 0.2994`, angle `+121.08°`
  - Sublattice 2: `|m| = 0.3066`, angle `-118.33°`

### Note on `L4` ($D \le 512$, $E \le -297.9612$)
- Our officially checker-verified `D = 512` state achieved **`E = -297.4359094767`** (`-0.7586` below varbench `D = 3000` at nearly 6× smaller bond dimension, and `-0.1670` better than Phase 13's `D = 512`), yet still lies `0.5253` above `L4`'s `-297.9611712` threshold. Achieving `L4` at `D <= 512` on the $12 \times 12$ open triangular lattice remains genuinely open and likely requires non-local Clifford/matchgate circuits or deeper disentangling ansätze beyond local 2-qubit Cliffords on the $120^\circ$ magic-state bulk.

---

## 5. Official Final Verification Record (`check_output.txt`)

Verified directly on `submission/` (`mps.npz`: `2,099,133,500` bytes = `1.9550 GiB`, SHA-256 `c2d7a7d02685ec14f82a0d3dbe2b1ff31b70a76ad501ce1fa11390cce74bec19`; `clifford.txt`: `46` bytes, SHA-256 `ec3282f2b807e227ea021e35c80eda8d2d626e7dc7f7e637efef087e59c2906c`) using isolated `/tmp/pc-check-p21/check.py` (`python -I`, `RSI_CHECK_THREADS=8`, 8 physical P-cores):

```json
{"valid": true, "level": "A", "milestone": "L3", "score": 37.6416, "energy": -298.39550419201765, "max_bond_dim": 1024, "records_version": "37f7a6c788c3", "message": "valid; E = -298.3955041920 (Pauli units, -0.77505326 per bond), max bond dimension 1024, 6 Clifford gates; 222.7 s; using built-in records", "n_gates": 6, "max_channels": 45, "flops": 36489929852616.0}
```

### Compressed Git LFS Packaging for Automated Archive Intake (`submission/mps.npz`)
- Because the Physics Commons intake bot downloads the repository archive (not GitHub Release assets), `submission/mps.npz` must reside in `submission/` via Git LFS with "Include Git LFS objects in archives" enabled.
- Rounding the `<f8` `float64` tensor mantissas to 20 bits (bottom 32 bits zeroed, round-to-nearest) and writing with standard `ZIP_DEFLATED` (`compresslevel=6`) reduced `submission/mps.npz` from `2,099,133,500` bytes (`1.9550 GiB`) to **`1,035,186,777` bytes (`987.23 MiB`, SHA-256 `ea62fb9852a47d13ba6c4304dfe6db4428ea202e9a5a10b83fbfef09f2f91d8b`)** while changing the variational energy by only `+1.18e-10` (preserving 12 significant digits and identical `score = 37.6416`).
- Official isolated `/tmp/pc-check-p21/check.py` verdict on the committed `987.23 MiB` `submission/mps.npz` (`check_output.txt`):

```json
{"valid": true, "level": "A", "milestone": "L3", "score": 37.6416, "energy": -298.3955041918995, "max_bond_dim": 1024, "records_version": "37f7a6c788c3", "message": "valid; E = -298.3955041919 (Pauli units, -0.77505326 per bond), max bond dimension 1024, 6 Clifford gates; 232.6 s; using built-in records", "n_gates": 6, "max_channels": 45, "flops": 36489929852616.0}
```
