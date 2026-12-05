"""Hartree-Fock building blocks (s-type Gaussian basis, closed- and open-shell UHF).

The code is identical to the cells in notebooks 01 and 02; it is collected here so that
notebooks 03-05 can import it with ``from uhf import ...``.
"""
import numpy as np
from math import erf, exp, sqrt, pi
from scipy.linalg import eigh

def primitive_gaussian(alpha, coeff, coordinates):
    """Generate parameters for a primitive Gaussian."""

    return {
        "alpha": alpha,
        "coeff": coeff,
        "coordinates": np.array(coordinates),
        "A": (2 * alpha / np.pi)**(3/4)
    }

def overlap_integral(g1, g2):
    """Compute overlap integral between two primitive Gaussians."""

    N1, N2 = g1["A"], g2["A"]
    alpha, beta = g1["alpha"], g2["alpha"]
    C1, C2 = g1["coeff"], g2["coeff"]
    r_A, r_B = g1["coordinates"], g2["coordinates"]

    # Convert coordinates to NumPy arrays for element-wise subtraction
    r_A = np.array(r_A)
    r_B = np.array(r_B)

    p = alpha + beta
    q = (alpha * beta) / p
    Q = r_A - r_B
    Q_squared = np.dot(Q, Q)

    S = exp(-q * Q_squared) * (pi / p)**(3/2)

    return S

def overlap_matrix(basis):

    """Compute the overlap matrix."""

    N = len(basis)
    S = np.zeros([N, N])

    for i in range(N):
        for j in range(i, N):
            for g1 in basis[i]:
                for g2 in basis[j]:

                  # Access 'A' and 'coeff' directly from the gaussian dictionaries
                  N1 = g1["A"]
                  N2 = g2["A"]
                  C1 = g1["coeff"]
                  C2 = g2["coeff"]
                  N_ij = N1 * N2 # Calculate N_ij
                  C_ij = C1 * C2 # Calculate C_ij

                  S[i, j] += N_ij * C_ij * overlap_integral(g1, g2)

            S[j, i] = S[i, j]

    return S

def kinetic_integral(g1, g2):

    """Compute the kinetic energy between two primitive Gaussians."""

    alpha, beta = g1["alpha"], g2["alpha"]
    A, B = g1["A"], g2["A"]
    C1, C2 = g1["coeff"], g2["coeff"]
    r_A, r_B = np.array(g1["coordinates"]), np.array(g2["coordinates"])

    p = alpha + beta

    # Overlap integral
    S = overlap_integral(g1, g2) * A * B * C1 * C2

    r_P = (alpha * r_A + beta * r_B) / p
    R = r_P - r_B
    Rx_squared = R[0]**2
    Ry_squared = R[1]**2
    Rz_squared = R[2]**2

    # Kinetic energy
    T = (
        3.0 * beta * S
        - 2.0 * beta**2 * S * (Rx_squared + 0.5 / p)
        - 2.0 * beta**2 * S * (Ry_squared + 0.5 / p)
        - 2.0 * beta**2 * S * (Rz_squared + 0.5 / p)
    )
    return T


def kinetic_matrix(basis):
    """Compute the kinetic energy matrix."""
    N = len(basis)
    T = np.zeros((N, N))

    for i in range(N):
        for j in range(i, N):
            for g1 in basis[i]:
                for g2 in basis[j]:

                    A_g1 = g1["A"]
                    B_g2 = g2["A"]
                    coeff = g1["coeff"] * g2["coeff"]

                    T[i, j] += kinetic_integral(g1, g2)

            T[j, i] = T[i, j]

    return T

def nuclear_attraction_integral(g1, g2, Z_atom, atom_coord):
    """Compute electron-nuclear attraction between two primitive Gaussians."""

    alpha, beta = g1["alpha"], g2["alpha"]
    A, B = g1["A"], g2["A"]
    C1, C2 = g1["coeff"], g2["coeff"]
    r_A, r_B = np.array(g1["coordinates"]), np.array(g2["coordinates"]) # Convert r_A and r_B to NumPy arrays

    p = alpha + beta
    r_P = (alpha * r_A + beta * r_B) / p
    r_PN = r_P - atom_coord
    R = np.linalg.norm(r_PN)

    R = max(R, 1e-10)  # Avoid division by zero

    S = overlap_integral(g1, g2) * A * B * C1 * C2

    x = np.sqrt(p) * R
    x = min(x, 1e3)  # Avoid overflow in erf
    A = -Z_atom * S * erf(x) / R

    return A

def nuclear_attraction_matrix(basis, Z):

    """Compute the electron-nuclear attraction matrix."""

    N_atoms = len(Z)
    N = len(basis)

    # Extract unique atomic coordinates
    coordinates = []
    for i in range(N):
        for basis_fun in basis[i]:
            coordinates.append(basis_fun["coordinates"])

    coordinates = np.array(coordinates)
    coordinates = np.unique(coordinates, axis=0)

    A = np.zeros([N, N])

    for atom in range(N_atoms):
        atom_coord = coordinates[atom]
        Z_atom = Z[atom]

        for i in range(N):
            for j in range(N):
                for g1 in basis[i]:
                    for g2 in basis[j]:
                     A_g1 = g1["A"]
                     B_g2 = g2["A"]
                     coeff = g1["coeff"] * g2["coeff"]

                     A[i, j] += nuclear_attraction_integral(g1, g2, Z_atom, atom_coord)

    return A

def electron_electron_repulsion_integral(g1, g2, g3, g4):

    """Compute electron-electron repulsion between four primitive Gaussians."""

    alpha, beta, gamma, delta = g1["alpha"], g2["alpha"], g3["alpha"], g4["alpha"]
    N1, N2, N3, N4 = g1["A"], g2["A"], g3["A"], g4["A"]
    C1, C2, C3, C4 = g1["coeff"], g2["coeff"], g3["coeff"], g4["coeff"]
    r_A, r_B, r_C, r_D = g1["coordinates"], g2["coordinates"], g3["coordinates"], g4["coordinates"]

    # Convert coordinates to NumPy arrays for element-wise multiplication
    r_A = np.array(r_A)
    r_B = np.array(r_B)
    r_C = np.array(r_C)
    r_D = np.array(r_D)

    # Intermediate calculations
    p1 = alpha + beta
    r_AB = (alpha * r_A + beta * r_B) / p1
    S1 = overlap_integral(g1, g2) * N1 * N2 * C1 * C2

    p2 = gamma + delta
    r_CD = (gamma * r_C + delta * r_D) / p2
    S2 = overlap_integral(g3, g4) * N3 * N4 * C3 * C4

    r_P = r_AB - r_CD
    R = np.linalg.norm(r_P)
    R = max(R, 1e-10)  # Avoid division by zero

    a = (p1 * p2) / (p1 + p2)
    x = sqrt(a) * R
    x = min(x, 1e3)  # Avoid overflow in erf

    # Electron repulsion integral
    Q = (S1 * S2 / R) * erf(x)

    return Q

def electron_electron_repulsion_matrix(basis):

    """Compute the electron-electron repulsion tensor."""

    N = len(basis)
    Q = np.zeros((N, N, N, N))

    for i in range(N):
        for j in range(N):
            for k in range(N):
                for l in range(N):
                    for g1 in basis[i]:
                        for g2 in basis[j]:
                            for g3 in basis[k]:
                                for g4 in basis[l]:
                                    Q[i, j, k, l] += electron_electron_repulsion_integral(g1, g2, g3, g4)

    return Q

def normalize(C, S):

    """Normalize eigenvectors C according to S."""

    for i in range(C.shape[1]):
        norm = np.sqrt(np.dot(C[:, i].T, np.dot(S, C[:, i])))
        C[:, i] /= norm

    return C

def calculate_nuclear_energy(Z, R):

    """Calculate nuclear repulsion energy."""

    E_nucl = 0

    for i in range(len(Z)):
        for j in range(i):
            E_nucl += Z[i] * Z[j] / np.linalg.norm(R[i] - R[j])

    return E_nucl

def compute_G(P_alpha, P_beta, Q):
    """Compute the G matrix for UHF."""
    P_total = P_alpha + P_beta  # Total density matrix
    N = P_alpha.shape[0]
    G_alpha = np.zeros((N, N))
    G_beta = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            for k in range(N):
                for l in range(N):
                    # Coulomb term (same for alpha and beta)
                    J = Q[i, j, k, l]
                    # Exchange terms (separate for alpha and beta)
                    K_alpha = Q[i, l, k, j]
                    K_beta = Q[i, l, k, j]
                    # Update G matrices
                    G_alpha[i, j] += P_total[k, l] * J - P_alpha[k, l] * K_alpha
                    G_beta[i, j] += P_total[k, l] * J - P_beta[k, l] * K_beta

    return G_alpha, G_beta

def calculate_density_matrix(C, n_occ_alpha, n_occ_beta):

    """Calculate the density matrices for alpha and beta electrons."""

    N = C.shape[0]
    P_alpha = np.zeros((N, N))
    P_beta = np.zeros((N, N))

    P_alpha = np.einsum('ij,kj->ik',C[:,:n_occ_alpha],C[:,:n_occ_alpha].conj())
    P_beta = np.einsum('ij,kj->ik',C[:,:n_occ_beta],C[:,:n_occ_beta].conj())

    return P_alpha, P_beta

def compute_electronic_energy(P_alpha, P_beta, T, A, G_alpha, G_beta):

    """Compute the electronic energy for HF."""

    H = T + A
    E_alpha = np.sum(P_alpha * (H + 0.5 * G_alpha))
    E_beta = np.sum(P_beta * (H + 0.5 * G_beta))

    E_elec = E_alpha + E_beta

    return E_elec

def hartree_fock(S, T, A, Q, n_alpha, n_beta, basis, max_iter=50, tol=1e-8):

    """Perform Unrestricted Hartree-Fock (UHF) calculation."""

    N = len(basis)
    P_alpha = np.zeros((N, N))  # Alpha density matrix
    P_beta = np.zeros((N, N))   # Beta density matrix
    convergence_data = []

    for iteration in range(max_iter):
        # Compute G matrices
        G_alpha, G_beta = compute_G(P_alpha, P_beta, Q)

        # Build Fock matrices
        F_alpha = T + A + G_alpha
        F_beta = T + A + G_beta

        # Solve eigenvalue problems
        eigenvalues_alpha, C_alpha = eigh(F_alpha, S)
        eigenvalues_beta, C_beta = eigh(F_beta, S)

        # Normalize eigenvectors
        C_alpha = normalize(C_alpha, S)
        C_beta = normalize(C_beta, S)

        # Build new density matrices
        P_alpha_new, P_beta_new = calculate_density_matrix(C_alpha, n_alpha, n_beta)

        # Compute electronic energy
        E_elec = compute_electronic_energy(P_alpha_new, P_beta_new, T, A, G_alpha, G_beta)
        convergence_data.append(E_elec)

        # Check for convergence
        if iteration > 0 and abs(E_elec - convergence_data[-2]) < tol:
            print(f"UHF converged in {iteration + 1} iterations.")
            return E_elec, P_alpha_new, P_beta_new, convergence_data

        # Update density matrices
        P_alpha, P_beta = P_alpha_new, P_beta_new

    print("UHF did not converge!")
    return E_elec, P_alpha, P_beta, convergence_data
