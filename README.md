# Problem 21 (`triangular-heisenberg-mps`): L3 Exact Variational Bound (`E = -298.3955042`, `D = 1024`, 6 Corner Clifford Gates)

## Result Summary

A real dense Clifford-augmented matrix product state ($\psi = C\,|\text{mps}\rangle$) with bond dimension `D = 1024`, `6` $C_2$-symmetric obtuse-corner Clifford gates (`submission/clifford.txt`), and a 3-wide micro-zigzag Hilbert-blob diagonal site ordering achieving **milestone L3** on OpenPhysics-Bench Problem 21 (12×12 open triangular Heisenberg antiferromagnet, 144 spin-1/2 sites, 385 bonds, Pauli units $H = \sum_{\langle ij\rangle}(X_i X_j + Y_i Y_j + Z_i Z_j)$):

| Metric | Reference / Limit | This Submission |
|---|---:|---:|
| **Exact variational energy `E` (Pauli units)** | Record `-298.0691712` (2025 RNN VMC, $\pm 0.054$) | **`-298.3955041918995`** (`-0.326333`, **6.04$\sigma$ below record**) |
| Energy per bond (`E / 385`) / per site (`E / 144`) | — | `-0.77505326` / `-2.07219100` (`-0.51804775` in $\mathbf{S}_i \cdot \mathbf{S}_j$) |
| Margin vs `L3` threshold (`-298.1771712`) | `< -298.1771712` | **`-0.218333`** below `L3` |
| Margin vs varbench `D = 3000` DMRG (`-296.677327`) | `D = 3000` ITensor | **`-1.718177`** lower at ~3× smaller `D` |
| Margin vs varbench `D = 1024` DMRG (`-294.622415`) | `D = 1024` ITensor (`L1`) | **`-3.773089`** lower at identical `D = 1024` |
| Milestone / Checker `score` (`records_version = 37f7a6c788c3`) | — | **`L3`** / **`37.6416`** (`task.md` points `P = 28.7333`) |
| Format / Max bond dimension `D_k` | `<= 1024` | Dense real `float64`, **`max_bond_dim = 1024`** |
| Clifford gates (`submission/clifford.txt`) | `<= 5000` / `<= 1 MiB` | **`6`** (`CX 1 0; CZ 1 0; H 1; CX 142 143; CZ 143 142; H 142`, `46` bytes) |
| Max MPO channels / Contraction cost | `<= 96` / `<= 2.0e14` FLOPs | **`45 / 96`** / **`3.6490e13` FLOPs** (`18.24%` of limit) |
| File size (`submission/mps.npz`) | `<= 5 GiB` | **`1,035,186,777` bytes** (`987.23 MiB`, `ZIP_DEFLATED` Git LFS) |
| Exact physical total spin squared $\langle \psi | S_{\text{tot}}^2 | \psi \rangle$ | `0` (exact GS) | **`3.186721`** (`<S^2>(|mps>) = 6.073960`) |
| Official isolated `check.py` runtime | — | `232.6 s` (`RSI_CHECK_THREADS=8`, 8 physical P-cores) |

- Submission artifacts (tracked in `submission/` via Git LFS so repository archives include both files):
  - `submission/mps.npz`: `1,035,186,777` bytes (`987.23 MiB`, SHA-256 `ea62fb9852a47d13ba6c4304dfe6db4428ea202e9a5a10b83fbfef09f2f91d8b`) — stored as `ZIP_DEFLATED` `<f8` `float64` arrays with 20-bit rounded mantissas (`E = -298.3955041918995`, `dE = +1.18e-10` vs. the uncompressed 53-bit full-mantissa archive `-298.39550419201765` on Release `v1.0`, identical `score = 37.6416`).
  - `submission/clifford.txt`: `46` bytes (SHA-256 `ec3282f2b807e227ea021e35c80eda8d2d626e7dc7f7e637efef087e59c2906c`).
- Complete isolated checker output: `check_output.txt`.
- Full experimental record (including symmetry ablation, exact real-vs-complex equivalence, MPO normalization & White noise diagnosis, 2D ordering phase diagram, corner Bell-singlet disentangler discovery, and certified `D = 512` `L4` investigation reaching `-297.4359`): `log.md`.

## Method

1. **Numerically Conditioned Real MPO + Custom CUDA / cuBLAS / cuSOLVER Dense Real DMRG Engine (`src/mpo_builder.py`, `src/gpu_dmrg.cu`, `src/dmrg_engine.py`)**:
   - **$\sqrt{2}$-Normalized & Balanced Upper-Triangular Real MPO (`build_exact_mpo`, `shift_mpo_energy`)**: Because the Frobenius norm of each $2\times 2$ Pauli operator ($I, X, iY, Z$) is $\sqrt{2}$, naive SVD compression of MPO blocks multiplies long-range identity channels by $\sqrt{2}$ per site (blowing up `max|W|` exponentially to $\sim 2.2 \times 10^6$). Rescaling SVD factors by $\sqrt{2}$ with iterative diagonal channel balancing keeps **`max|W| = 1.65`** across all 144 sites (verified against official `check.py` to `1.92e-15`–`3.98e-13`). Shifting the Hamiltonian by $H + E_{\text{shift}} I$ keeps accumulated boundary environments $O(1)$ instead of $O(300)$, cutting FP32 GPU environment drift by **~130×** (`8.0e-5` at `D = 1024`) and enabling clean decaying White perturbative noise (`noise = 1e-4 -> 2e-6 -> 0`).
   - **Exact FP64 Gram + `cusolverDnDsyevd` + `cublasDgemm` (`dmrg_gram_2site_f64`, `dmrg_eigh_device_Gd`, `dmrg_gemm_f64`)**: At $D = 1024$, tail Schmidt weights fall to $p_{1024} \approx 2\times 10^{-8}$–$8.6\times 10^{-7}$, below the FP32 Gram squaring noise floor ($\sim 5 \times 10^{-7}$). Performing Gram formation, eigendecomposition, and eigenvector projection in exact binary64 on GPU eliminates tail-state corruption while disk-spilled environments (`EnvStore`, RAM capped at `2.6–2.8 GB`) and a streaming atomic `.npz` writer (`zipfile` + `np.lib.format.write_array` + `os.replace`) keep host RAM safely bounded (`< 7 GB`).
2. **Symmetry-Broken Dense Real MPS**:
   - Real dense non-$U(1)$ MPS states initialized in the coplanar $120^\circ$ $XZ$ Néel manifold break continuous $SU(2)$ symmetry and shed Anderson-tower entanglement, outperforming $U(1)$ ($S_z = 0$) and $SU(2)$-invariant DMRG by `3.5–4.2` energy units at matched $D$ (`-294.6224` varbench $U(1)$ $D=1024$ vs. `-298.3955` here). Exact dense 2-site DMRG on a $4\times 4$ open triangular cluster verifies that Complex MPS($D$) offers `0.00000000` variational energy gain over Real MPS($D$) for this real symmetric Hamiltonian, while real MPS avoids `check.py`'s 4× complex FLOP penalty and drops odd-$Y$ Pauli strings identically.
3. **3-Wide Micro-Zigzag Hilbert-Blob Ordering (`src/sa_order_fast.cpp`, `src/reproduce_championship.py`)**:
   - Direct measurement of all 385 exact bond correlations $C_{ij} = \langle X_i X_j + Y_i Y_j + Z_i Z_j \rangle$ revealed strong open-boundary dimerization and obtuse-corner singlets (`corner` min `-2.09`, `edge-edge` mean `-1.10`, `bulk` mean `-0.73`).
   - A fast C++17 simulated annealing optimizer (`src/sa_order_fast.cpp`) minimizing exact-$|C_{ij}|$-weighted exponential edge-cut + vertex-cut + high-locality $\ln(1+|p_i-p_j|)$ discovered a 3-wide micro-zigzag Hilbert-blob diagonal serpentine (`139/143` adjacent steps along lattice edges, `293/385` bonds at span $\le 5$, compact $4\times 4$ corner blocks, bare `max_channels = 41/96`), lowering energy by **`-0.325` at `D = 256`**, **`-0.167` at `D = 512`**, and **`-0.0505` at `D = 1024`** compared to 2-wide diagonal ribbons.
4. **Automated Discovery of Exact $C_2$-Symmetric Obtuse-Corner Bell-Singlet Disentanglers (`submission/clifford.txt`)**:
   - While all 19 nontrivial cosets of $\mathrm{Cl}_2(\mathbb{C}) / (\mathrm{Cl}_1 \times \mathrm{Cl}_1)$ worsen Rényi-2 purity on the $120^\circ$-ordered bulk (magic states), relaxing the online `trunc(256)`-minimizing $\mathrm{Cl}_2(\mathbb{R})$ search budget to `max_w <= 44, max_ch <= 54` automatically discovered exact $C_2$-symmetric 3-gate circuits on BOTH obtuse corner dimers `(0,1)-(0,0)` (MPS positions `86, 87`) and `(11,10)-(11,11)` (MPS positions `55, 54`):
     ```text
     CX 1 0
     CZ 1 0
     H 1
     CX 142 143
     CZ 143 142
     H 142
     ```
   - Algebraically, $C_{a,b} = H_a \cdot \mathrm{CZ}_{a,b} \cdot \mathrm{CX}_{a\to b}$ maps the product state $|+\rangle_a |-\rangle_b$ directly onto the exact spin-0 singlet $(|10\rangle - |01\rangle)/\sqrt{2}$ and diagonalizes the corner Heisenberg dimer: $C_{a,b}^\dagger (X_a X_b + Y_a Y_b + Z_a Z_b) C_{a,b} = X_b - X_a + X_a X_b$ (`-3` on $|+,-\rangle$, `+1` on all three triplets). At a cost of only `+4` MPO channels (`41 -> 45/96`, `maxW = 39`, `18.24%` FLOPs), these 6 gates slash peak `trunc(256)` by `35%`, halve the worst `D = 1024` Schmidt tail (`p_1024: 1.63e-6 -> 8.59e-7`), and extract `~2.89` units of spin-singlet correlation from the MPS (`<S_tot^2>(|mps>) = 6.074` vs. `<S_tot^2>(C|mps>) = 3.187`).

## Sources Used

- OpenPhysics-Bench Problem 21 public task and test files (`environment/task/task.md`, `environment/task/files/bonds.txt`, `tests/check.py`, `tests/files/bonds.txt`; no `solution/` files were downloaded or inspected): https://huggingface.co/datasets/OpenPhysics-Bench/openphysics-bench
- Physics Commons Problem 21 catalog metadata (`commons.json`) and participation protocol (`join.txt`): https://openrsi.foundation/openrsi-physics/data/commons.json, https://openrsi.foundation/openrsi-physics/join.txt
- Published benchmark energies cited directly from `task.md` / `check.py` built-in records (`records_version = 37f7a6c788c3`, all pre-2026-11-10): Wu et al., *Science* 386, 296 (2024) (`arXiv:2302.04919`); Hibat-Allah, Melko, Carrasquilla (`arXiv:2207.14314`); Moss, Wiersema, Hibat-Allah, Carrasquilla, Melko, *Phys. Rev. B* 112, 134449 (2025) (`arXiv:2505.20406`).

## Environment & Reproduction

Tested on Linux (Intel i7-12700F, 15 GiB RAM, NVIDIA RTX 3060 Ti 8 GiB VRAM, CUDA 13.5 `nvcc V13.5.37`, `g++` C++17, Python 3.12.11, NumPy 2.5.5, SciPy 1.18.1, `stim` 1.16.0, `block2`).

```bash
# 0. Place public task files (bonds.txt, task.md, check.py) under package/{environment/task,tests}/
#    Never download or inspect any solution/ directory.

# 1. Create Python 3.12 environment
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy scipy stim block2 ruff

# 2. Compile the CUDA/cuBLAS/cuSOLVER DMRG engine and C++17 SA ordering optimizer
/usr/local/cuda/bin/nvcc -O3 -arch=sm_86 -Xcompiler -fPIC -shared \
    src/gpu_dmrg.cu -o src/libgpu_dmrg.so -lcublas -lcusolver
g++ -O3 -std=c++17 src/sa_order_fast.cpp -o src/sa_order_fast

# 3. Run unit, self-consistency, and lint tests
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python src/mpo_builder.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python src/fp64_polish_1site.py --self-test
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python src/phase7_online_camps.py --self-test
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python src/dmrg_engine.py
.venv/bin/ruff check src/

# 4. Self-contained end-to-end from-scratch reproduction (requires zero pre-existing checkpoints)
#    (Single-thread BLAS prevents hybrid P+E core slowdown during GPU-driven runs)
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
    .venv/bin/python src/reproduce_championship.py --out-dir submission --skip-check

# 5. Official isolated verification
mkdir -p /tmp/pc-check-p21
cp package/tests/check.py /tmp/pc-check-p21/
cp -r package/tests/files /tmp/pc-check-p21/
SUB="$(pwd)/submission"
(cd /tmp/pc-check-p21 && RSI_CHECK_THREADS=8 taskset -c 0,2,4,6,8,10,12,14 \
    "$SUB/../.venv/bin/python" -I check.py "$SUB") | tee check_output.txt
```
