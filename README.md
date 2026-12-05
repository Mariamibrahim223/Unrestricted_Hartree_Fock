# Unrestricted Hartree–Fock (UHF) Solver from Scratch

A Python Jupyter notebook implementing an **Unrestricted Hartree–Fock (UHF)** self-consistent field (SCF) calculation from foundational Gaussian integrals to electronic energy evaluation and 3D electron density visualization.

## Overview

This notebook walks through the theoretical setup and numerical implementation of UHF for open-shell / spin-resolved electronic structure calculations:
- **Mean-Field / UHF Formulation:** Separates $\alpha$ and $\beta$ spin density matrices and Fock operators during SCF iterations.
- **Gaussian Integral Evaluation:** Computes overlap, kinetic energy, nuclear attraction, and four-center electron–electron repulsion integrals over Gaussian primitives.
- **SCF Convergence & Energetics:** Iterates spin density matrices until convergence, tracking energy/density changes and total energy (e.g., `E_total = -0.6450767503481968` for the test system).
- **3D Visualization:** Renders interactive 3D electron density plots using **Plotly** around nuclear positions (such as hydrogen nuclei along `z = ±0.74`).

## Dependencies

- `numpy`
- `scipy` (if used for special functions / linear algebra helpers)
- `plotly`
- `jupyter` / IPython

## Usage

1. Open the notebook in Jupyter or VS Code.
2. Run the cells sequentially to build the basis/integral routines, execute the UHF SCF loop, inspect convergence and total energy, and generate the 3D Plotly electron density plot.

## Notes & Future Work

- **Integral & SCF Refinements:** Verify atom-to-coordinate index mapping in nuclear attraction routines, clean up redundant intermediate variables, and return nuclear/total energies alongside converged $\alpha$ and $\beta$ molecular orbital coefficients for property analysis.
- **Extensions:** Add bond-length potential energy curve scans, basis-set comparisons, or DIIS convergence acceleration.
