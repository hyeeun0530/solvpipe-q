"""
src/hamiltonian.py
AmorphSkin-Q: 3-qubit Pauli Hamiltonian for pipeline H* Tafel recombination vs.
subsurface vacancy ingress, calibrated to Zeng et al. (ACS Nano 2026),
Zhang et al. (JACS 2025), and continuum dielectric solvation screening.
Qubit layout (Qiskit little-endian 'q2 q1 q0'):
  q0, q1 : adjacent surface M/Se active sites (|1> = H* adsorbed)
  q2     : subsurface steel vacancy trap (|1> = bulk H embrittlement state)
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from qiskit.quantum_info import SparsePauliOp


def solvation_factor(eps_r: float) -> float:
    """Born continuum screening: 0.0 (dry H2, eps_r=1) -> 0.987 (wet film, eps_r=78.4)."""
    return 1.0 - (1.0 / max(eps_r, 1.0))


def se_volcano_factor(x_se: float) -> float:
    """
    Reproduces Zeng et al. (ACS Nano 2026) amorphous shell activity volcano:
    x_se=0 (Bare: 0.0) < x_se=2.0 (Se2: 0.736) < x_se=0.5 (Se0.5: 0.824) < x_se=1.0 (Se1: 1.0).
    """
    if x_se <= 0.0:
        return 0.0
    return float(x_se * np.exp(1.0 - x_se))


def build_amorphskin_hamiltonian(
    x_se: float = 1.0,
    eps_r: float = 78.4,
    p_h2_bar: float = 20.0,
    theta_co: float = 0.15,
    theta_mod: float = 0.0,
) -> SparsePauliOp:
    """Build 3-qubit SparsePauliOp using only Z, X, and Y commuting Pauli groups."""
    f_solv = solvation_factor(eps_r)
    phi = se_volcano_factor(x_se)

    # H2 chemical potential + interfacial K+-H2O Stark-assisted water cleavage (Ea: 0.50 -> 0.26 eV)
    mu_drive = 0.07 * np.log(1.0 + p_h2_bar) + 0.24 * f_solv * (1.0 + 0.30 * phi)

    # Surface H* binding (Zeng et al. Fig. 6h: -0.35 eV bare -> -0.04 eV on 0.7 nm Se1 skin; CO* weakened 75%)
    dg_h_surf = -0.35 + 0.31 * phi + 0.42 * theta_co * (1.0 - 0.75 * phi)
    e0 = dg_h_surf - mu_drive
    e1 = dg_h_surf - mu_drive

    # Subsurface vacancy H-trap (-0.59 eV bare Fe/Ni vacancy, countered by EV_Ni: 0.62 -> 1.50 eV + OCH2 tuning)
    e2 = -0.59 - 0.30 * f_solv - mu_drive + 1.42 * phi + 0.45 * theta_mod

    # Pairwise site-crowding / strain repulsions n_i * n_j with n_i = (I - Z_i)/2
    u01, u02, u12 = 0.20, 0.28, 0.28

    c_iii = 0.5 * (e0 + e1 + e2) + 0.25 * (u01 + u02 + u12)
    c_iiz = -0.5 * e0 - 0.25 * (u01 + u02)
    c_izi = -0.5 * e1 - 0.25 * (u01 + u12)
    c_zii = -0.5 * e2 - 0.25 * (u02 + u12)
    c_izz = 0.25 * u01
    c_ziz = 0.25 * u02
    c_zzi = 0.25 * u12

    # Fast 30 mV/dec Tafel H*+H* recombination pairing on surface dimer (q1, q0)
    j_tafel = (0.08 + 0.48 * phi) * (1.0 - 0.55 * theta_co * (1.0 - 0.80 * phi)) * (1.0 + 0.15 * f_solv)

    # Surface-to-subsurface H* ingress hopping into steel vacancy q2
    t_in = 0.26 * (1.0 + 0.35 * f_solv) * (1.0 - 0.72 * phi) * (1.0 - 0.50 * theta_mod)

    return SparsePauliOp.from_list([
        ("III", float(c_iii)),
        ("IIZ", float(c_iiz)),
        ("IZI", float(c_izi)),
        ("ZII", float(c_zii)),
        ("IZZ", float(c_izz)),
        ("ZIZ", float(c_ziz)),
        ("ZZI", float(c_zzi)),
        ("IXX", float(-j_tafel)),
        ("IYY", float(-j_tafel)),
        ("XIX", float(-t_in)),
        ("XXI", float(-t_in)),
    ])


def exact_observables(op: SparsePauliOp) -> dict[str, float]:
    """Exact 8x8 diagonalization returning E0, subsurface H ingress probability, and Tafel correlator."""
    eigvals, eigvecs = np.linalg.eigh(op.to_matrix())
    psi0 = eigvecs[:, 0]
    probs = np.abs(psi0) ** 2
    # Subsurface qubit q2 = 1 corresponds to basis indices 4, 5, 6, 7 ('100'..'111')
    p_ingress = float(np.sum(probs[4:]))
    tafel_op = SparsePauliOp.from_list([("IXX", 1.0), ("IYY", 1.0)]).to_matrix()
    c_tafel = float(np.real(psi0.conj() @ tafel_op @ psi0))
    return {"E0": float(eigvals[0]), "P_ingress": p_ingress, "C_tafel": c_tafel}


if __name__ == "__main__":
    x_grid = np.linspace(0.0, 2.0, 41)
    fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
    ax2 = ax1.twinx()

    p_wet = [exact_observables(build_amorphskin_hamiltonian(x, eps_r=78.4))["P_ingress"] for x in x_grid]
    p_dry = [exact_observables(build_amorphskin_hamiltonian(x, eps_r=1.0))["P_ingress"] for x in x_grid]
    prf_wet = [p_wet[0] / max(p, 1e-4) for p in p_wet]

    ax1.plot(x_grid, p_wet, color="#d95f02", lw=2.2, label="Subsurface H Ingress (Wet Pipe, eps_r=78.4)")
    ax1.plot(x_grid, p_dry, color="#7570b3", lw=1.8, ls="--", label="Subsurface H Ingress (Dry H2, eps_r=1.0)")
    ax2.plot(x_grid, prf_wet, color="#1b9e77", lw=2.2, label="Wet Permeation Reduction Factor (PRF)")

    for tag, x_pt in [("Bare", 0.0), ("Se0.5", 0.5), ("Se1 (0.7nm opt)", 1.0), ("Se2", 2.0)]:
        obs = exact_observables(build_amorphskin_hamiltonian(x_pt, eps_r=78.4))
        print(f"{tag:16s} | E0={obs['E0']:+.4f} eV | P_ingress={obs['P_ingress']:.4f} | Tafel={obs['C_tafel']:.3f}")
        ax1.scatter([x_pt], [obs["P_ingress"]], color="#d95f02", zorder=5)

    ax1.set_xlabel("Subnano Amorphous Selenization Degree x (PtNi-Se_x Liner)")
    ax1.set_ylabel("Subsurface H Vacancy Occupancy P_ingress", color="#d95f02")
    ax2.set_ylabel("Permeation Reduction Factor (PRF)", color="#1b9e77")
    ax1.set_title("AmorphSkin-Q: p-d Hybridized Tafel Liner Suppresses Wet Pipeline H Ingress")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
    plt.tight_layout()
    plt.savefig("figures/fig1_amorphskin_volcano_prf.png", dpi=200, bbox_inches="tight")
    print("Saved -> figures/fig1_amorphskin_volcano_prf.png")
