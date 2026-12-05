# Unrestricted Hartree–Fock (`Unrestricted_Hartree_Fock`)

Numerical implementation of the **Unrestricted Hartree–Fock (UHF)** method for studying spin-polarized and open-shell electronic systems where $\alpha$ and $\beta$ spin orbitals have distinct spatial parts.

## Physical & Mathematical Overview
- Solves the coupled Pople–Nesbet / UHF Roothaan–Hall equations for $\alpha$ and $\beta$ density matrices.
- Tracks total electronic energy, spin contamination $\langle \hat{S}^2 \rangle$, and self-consistent field (SCF) convergence.

## Repository Structure
- `src/` — Core SCF loop, Fock matrix construction, and spin-orbital routines
- `tests/` — Validation cases and convergence checks
- `examples/` — Sample input configurations and output scripts
- `docs/` — Notes on equations, notation, and derivations

## Getting Started
1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<username>/Unrestricted_Hartree_Fock.git
   cd Unrestricted_Hartree_Fock
