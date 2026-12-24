# Anderson Impurity Model (32 orbitals, 32 electrons): Classical Variational Bounds & Verifier

Open-source dual-path classical variational witness package and standalone pure-NumPy verifier for the
[Quantum Advantage Tracker](https://github.com/quantum-advantage-tracker/quantum-advantage-tracker.github.io)
variational instance `anderson_impurity_model_4i_28b_32e`.

## Headline Results

| Method | Variational Energy (Eh) | Delta vs. Listed SKQD (Eh) | Wall Time |
|---|---|---|---|
| **SU(2) DMRG (M = 4000, natural orbitals)** | **-62.26005389805966** | **-3.372e-03** | 884 s (183 s orbital prep + 701 s ladder, 4.3 core-h ladder) |
| **Explicit 16M-determinant CI witness** | **-62.2600359135** | **-3.354e-03** | Independent Rayleigh-quotient upper bound |
| Listed SKQD entry (Issue #5) | -62.25668182839704 | 0 | 3,600 s quantum + 345,600 s classical |

- Matches the DMRG reference noted in Issue #5 (`-62.2600539135 Eh`, `Delta = +1.54e-08 Eh`).
- First point below the listed SKQD entry is reached at `M = 250` in **21.6 s** (`-62.2599518873 Eh`).

## Bond-Dimension Convergence Ladder (SU(2) DMRG, 22 threads)

| M | Energy (Eh) | Discarded Weight | Wall Time (s) | Peak RSS (GB) |
|---:|---:|---:|---:|---:|
| 250 | -62.2599518873 | 1.15e-05 | 21.6 | 0.75 |
| 500 | -62.2600313899 | 1.70e-06 | 14.1 | 1.71 |
| 1000 | -62.2600511044 | 1.21e-07 | 68.0 | 4.36 |
| 2000 | -62.2600536943 | 1.05e-08 | 176.1 | 14.59 |
| 4000 | -62.2600538981 | 5.17e-10 | 379.7 | 39.59 |

An independent `SZ`-symmetry DMRG run in the same natural-orbital basis gives `-62.26004961 Eh` at `M = 2000`
(`4.3e-06 Eh` difference).

## Independent Verification (Pure NumPy)

Large binary witnesses are hosted as GitHub Release `v1.0.0` assets with SHA-256 checksums locked in `manifest.json`:

| Asset | Size | SHA-256 |
|---|---:|---|
| `final_rdms.npz` | 7.8 MB | `8142b3df7d7a89c2efdc3defe52d4e2f611df2212f97518b48080cbb34c80b7e` |
| `variational_ci_witness.npz` | 123 MB | `6684b5e421f0c13865c19f13f6b3a6e8da6e6f762b955584b8f243be9213306b` |
| `mps_su2_M4000.tar.gz` | 301 MB | `ad461a1b5ba908d234785e28dbef7a91ad702936b53a159e385f0fbd0d1940a7` |

Reproduce every numerical check with NumPy only (no solver package required):

```bash
mkdir -p assets
curl -fsSL -o assets/final_rdms.npz \
  https://github.com/Protocol-zero-0/qat-anderson32-witness/releases/download/v1.0.0/final_rdms.npz
curl -fsSL -o assets/variational_ci_witness.npz \
  https://github.com/Protocol-zero-0/qat-anderson32-witness/releases/download/v1.0.0/variational_ci_witness.npz

python3 verify.py
```

`verify.py` verifies:
1. SHA-256 integrity of the official tracker FCIDUMP (`9c8ceb3f...`), JSON records, and both `.npz` witnesses.
2. **Path A (DMRG 1-/2-RDM):** Recomputes `E = -62.2600538980595 Eh` directly from the FCIDUMP integrals (`< 1e-12 Eh`
   agreement), traces (`32`, `992`), symmetries, partial-trace contraction (`3.7e-12`), eigenvalues in `[0, 2]`,
   positive semidefiniteness of the `P`, `Q`, and `G` matrices, and `<S^2> = 2.3e-13`.
3. **Path B (16,000,000-determinant CI witness):** Recomputes the exact Rayleigh quotient `-62.2600359135 Eh` from
   the raw integrals, orbital-rotation orthogonality (`< 1e-12`), unit norm (`< 1e-12`), and cross-checks matrix
   elements against direct generic Slater-Condon rules (`< 1e-10`).
4. Direct MPS re-contraction results (`results/mps_check.json`): norm `1` to `4e-15`, energy matching RDMs to
   `2e-13 Eh`, 1-RDM elementwise match to `3e-14`, and random two-body projections matching to `4e-10`.

## Licence

Apache-2.0.
