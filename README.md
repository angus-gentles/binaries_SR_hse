# DFT+U Bayesian Optimization for Binary Semiconductors

Automatic optimization of Hubbard U parameters for DFT+U calculations on III-V binary semiconductors (GaAs, InAs, GaSb, InSb), targeting HSE-quality band gaps and band structures.

## Method overview

Standard GGA-PBE underestimates band gaps in semiconductors. This framework optimizes the Hubbard U parameters applied to the p-orbitals of both cation and anion (e.g. Ga-4p and As-4p) so that the resulting PBE+U band gap and band structure match a pre-computed HSE reference. The optimization uses Gaussian-process Bayesian optimization with a UCB acquisition function, minimizing a weighted loss that combines band gap error and band structure RMSD.

## Repository structure

```
.
├── dftu_bayes_vc-relax.py   # Main optimization script (CLI entry point)
├── QE_calculation.py         # Quantum ESPRESSO interface (SCF, NSCF, bands, DFT+U)
├── bayes_new.py              # Bayesian optimizer class and band-structure utilities
├── long_only.py              # Standalone script: plot band structures with optimized U
├── control.json              # QE &CONTROL namelist defaults
├── system.json               # QE &SYSTEM namelist defaults
├── electrons.json            # QE &ELECTRONS namelist defaults
├── pseudos.json              # Pseudopotential filename map (element → file)
├── GaAs.hse.xml              # HSE reference band structure for GaAs
├── InAs.hse.xml              # HSE reference band structure for InAs
├── GaSb.hse.xml              # HSE reference band structure for GaSb
├── InSb.hse.xml              # HSE reference band structure for InSb
├── data_Gap*.csv             # Optimization history – GaAs/GaSb band gaps
├── data_Inp*.csv             # Optimization history – InAs/InSb band gaps
```

## Dependencies

| Package | Purpose |
|---------|---------|
| [Quantum ESPRESSO](https://www.quantum-espresso.org/) ≥ 7.2 | DFT / DFT+U engine (`pw.x`) |
| Python ≥ 3.9 | Runtime |
| `numpy` | Numerical arrays |
| `pymatgen` | QE input-file generation (`PWInput`, `Structure`) |
| `bayes_opt` | Gaussian-process Bayesian optimization |
| `pandas` | CSV logging |
| `matplotlib` | Band structure plots |

Install Python dependencies with:

```bash
pip install numpy pymatgen bayesian-optimization pandas matplotlib
```

Quantum ESPRESSO must be compiled and available on `PATH` so that `mpirun -n N pw.x` works.

## Configuration

Before running, edit the four JSON files to match your system:

**`control.json`** — QE `&CONTROL` namelist:
```json
{
  "pseudo_dir": "/path/to/your/pseudopotentials/",
  "outdir": "./tmp"
}
```

**`system.json`** — QE `&SYSTEM` namelist (e.g. plane-wave cutoff):
```json
{
  "ibrav": 2,
  "ecutwfc": 160
}
```

**`electrons.json`** — QE `&ELECTRONS` namelist (convergence thresholds, mixing).

**`pseudos.json`** — maps element symbols to pseudopotential filenames:
```json
{
  "Ga": "Ga.pbe.NC-SR.standard.v0.5.UPF",
  "As": "As.pbe.NC-SR.standard.v0.5.UPF"
}
```

## Running the optimization

```bash
python dftu_bayes_vc-relax.py \
    --compounds GaAs \
    --elements Ga As \
    --uchosen Ga-4p As-4p \
    --bandgaps 1.32 \
    --iteration 50 \
    --alpha1 0.5 --alpha2 0.5 \
    --kappa 5 \
    --urange -10 10 \
    --projectors ortho-atomic \
    --csvfilehandle results.csv
```

### Key arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--compounds` | `InAs` | Compounds to optimize (space-separated) |
| `--elements` | `In As` | Element symbols present across all compounds |
| `--uchosen` | `In-5p As-4p` | Orbital channels to optimize (element-orbital) |
| `--bandgaps` | `0.3484` | Target HSE band gaps in eV (one per compound, same order) |
| `--iteration` | `50` | Number of Bayesian optimization steps |
| `--alpha1` | `0.5` | Weight for band gap error in the loss function |
| `--alpha2` | `0.5` | Weight for band structure RMSD in the loss function |
| `--kappa` | `5` | UCB exploration–exploitation trade-off (higher = more exploration) |
| `--urange` | `-10 10` | Search bounds for U values (eV) |
| `--br` | `2 2` | Number of valence / conduction bands included in RMSD |
| `--projectors` | `ortho-atomic` | Hubbard projector type passed to QE |
| `--ustart` | `None` | Comma-separated starting U values (optional warm start) |
| `--threshold` | `0.0001` | Loss convergence threshold for early stopping |
| `--csvfilehandle` | `data.csv` | Output CSV filename for the optimization log |

Each iteration performs:
1. VC-relax with the proposed U values to obtain the relaxed lattice constant.
2. SCF + NSCF to extract the band gap.
3. Short band-path calculation to evaluate band structure RMSD against HSE.
4. Every 10 iterations, a full long-path band structure is also computed.

## Generating publication band structure plots

Once optimized U values are known, edit the `U` dictionary in `long_only.py` and run:

```bash
python long_only.py
```

This performs VC-relax followed by a high-resolution band structure calculation along the L–Γ–X–U–K–W path for all four compounds, and produces comparison plots against the HSE reference.

Pre-optimized U values (p-orbital, eV):

| Compound | Cation | Anion |
|----------|--------|-------|
| GaAs | Ga-4p: −1.78 | As-4p: +4.42 |
| InAs | In-5p: −2.28 | As-4p: +3.49 |
| GaSb | Ga-4p: −1.44 | Sb-5p: +4.76 |
| InSb | In-5p: −1.08 | Sb-5p: +3.64 |

## Output files

- **`<csvfilehandle>.csv`** — iteration-by-iteration log of U values, band gaps, RMSD, and loss.
- **`data_Gap*.csv` / `data_Inp*.csv`** — per-compound band gap tracking.
- Band structure figures saved as PNG files in the working directory.
- QE input/output files (`*.in`, `*.out`) and scratch data (`tmp_*/`) in `calcdir`.

## Code structure

- **`QE_calculation.Calculation`** — generates QE input files via pymatgen, runs `pw.x`, and parses XML or stdout output for eigenvalues, occupations, band gap, and lattice constant.
- **`QE_calculation.U_calculation`** — extends `Calculation` with `insert_U()`, which appends the `HUBBARD` card to input files.
- **`bayes_new.Bayesian_3way`** — wraps `BayesianOptimization` with a multi-compound loss function, CSV logging, and GP-UCB suggestions.
- **`bayes_new.delta_bands`** / **`wieghts_band`** — compute weighted RMSD between PBE+U and HSE band structures after alignment.

## Citation

If you use this code, please cite:

> [Manuscript in preparation — citation to be added upon publication]
