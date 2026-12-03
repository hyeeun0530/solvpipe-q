"""
src/hamiltonian.py
AmorphSkin-Q: 3-qubit lattice-gas Hamiltonian for H* on a PtNi-Se_x nanoshell liner over a
steel trap site. Every number comes from src/literature.py (see data/parameter_provenance.csv).

Nanochemistry picture (Zeng et al., ACS Nano 2026, doi:10.1021/acsnano.6c05450)
  * A sub-nm amorphous PtNiSe_x shell (0.4 nm at Se0.5, 0.7 nm at Se1) forms on PtNi nanowires.
  * The shell shifts the d-band centre from -2.412 to -2.534 eV and moves Delta G_H* from
    -0.35 eV (PtNi) to -0.04 eV (PtNi-Se): H* binds almost thermoneutrally.
  * HER at pH 14 is Tafel-step limited (30 mV/dec): H* + H* -> H2 is the fast, decisive step.
  * The shell is proton-permeable, so it is NOT a wall. Our claim is kinetic: fast recombination
    clears H* before it can hop into the steel (recombination-type permeation barrier).

Steel side
  * H2S and other "poisons" retard H2 formation and lengthen H* residence time, accelerating
    embrittlement (Callister, Ch. 17; Findley 2015). The liner is the opposite: an anti-poison.
    theta_h2s therefore reduces the recombination coupling J.
  * Trapped H lowers lattice cohesion (Troiano/Oriani decohesion, Lippold 2015, Sec. 5.2).
    The trap energy is taken from literature binding energies, experimental and ab initio
    (Laureys 2020, Findley 2015);
    default = dislocation core, 58 kJ/mol, since X80 hydrogen damage is attributed to
    dislocation trapping (Liu 2023).
  * H chemical potential from gas: Sieverts' law (C_H ~ p^1/2, Callister Eq. 5.16a) with
    Abel-Noble fugacity f = p exp(bp/RT), b = 15.84 cm^3/mol (San Marchi et al. 2007):
        mu_gas = (1/2) k_B T ln(f / 1 bar)
  * Optional cathodic-protection overpotential: computational hydrogen electrode,
    mu_H shifts by +e*eta (Norskov 2004). CP can initiate hydrogen embrittlement (Callister, Ch. 17).

Qubits (Qiskit little-endian 'q2 q1 q0'):
  q0, q1 : adjacent surface sites on the liner (|1> = H* adsorbed)
  q2     : steel-side trap site (|1> = trapped H; the embrittlement precursor, P_ingress)

Operators (sigma+ = |1><0| adds H):
  Tafel recombination on (q0,q1):  J (s0+ s1+ + s0- s1-) = (J/2)(XX - YY)   couples |00> <-> |11>
  Ingress hopping to q2:           t (s_i+ s2- + h.c.)   = (t/2)(XX + YY)   number conserving
All Pauli strings are real (Y(x)Y is real) -> H is real symmetric -> real RY+CX ansatz suffices.

Parameters marked model_estimate in literature.py are our choices; the sources support only
their sign/trend. They are listed separately in the README.
"""
from __future__ import annotations
import os
import numpy as np
from qiskit.quantum_info import SparsePauliOp
from src.literature import K_B_EV, R_GAS, trap_energy_ev, val
EPS_W = val("EPS_WATER")  # 78.54, Gmehling 2019 Table 7.2


# ------------------------------------------------------------------ environment helpers
def solvation_factor(eps_r: float) -> float:
    """Born-type screening 1 - 1/eps_r: 0 (dry, eps=1) -> 0.987 (water, eps=78.54)."""
    return 1.0 - (1.0 / max(eps_r, 1.0))


def eps_from_dew_margin(dew_margin: float) -> float:
    """Single source of truth: water dew-point margin (0..1) -> effective eps_r of the surface film.
    Endpoints: dry gas eps=1, condensed water film eps=78.54 (Gmehling 2019, Table 7.2, 298.15 K).
    Wet-gas pipelines corrode under condensed water films (Ramlan 2024); the sigmoid is a model choice."""
    eps_w = val("EPS_WATER")
    return float(1.0 + (eps_w - 1.0) / (1.0 + np.exp(-14.0 * (dew_margin - 0.50))))


def h2_fugacity_bar(p_h2_bar: float, temp_k: float | None = None) -> float:
    """Abel-Noble fugacity f = p exp(b p / RT) (San Marchi et al. 2007; b = 15.84 cm^3/mol)."""
    t = temp_k or val("T_SERVICE")
    p_pa = max(p_h2_bar, 1e-9) * 1e5
    return float(p_h2_bar * np.exp(val("ABEL_NOBLE_B") * p_pa / (R_GAS * t)))


def mu_h_gas(p_h2_bar: float, temp_k: float | None = None) -> float:
    """Sieverts: H chemical potential (eV per H) relative to 1 bar H2 = 1/2 k_B T ln(f/1 bar)."""
    t = temp_k or val("T_SERVICE")
    return float(val("SIEVERTS_EXPONENT") * K_B_EV * t * np.log(h2_fugacity_bar(p_h2_bar, t)))


# ------------------------------------------------------------------ nanoshell descriptors
def se_volcano_factor(x_se: float) -> float:
    """Phenomenological volcano x*exp(1-x), max 1.0 at x_Se = 1.
    Ordering matches Zeng 2026 (alkaline HER: Se1 > Se0.5 > Se2 > no Se); exact shape is a model choice.
    phi = 1 corresponds to Zeng's PtNi-Se DFT model (d-band shift -0.122 eV, Delta G_H* = -0.04 eV)."""
    if x_se <= 0.0:
        return 0.0
    return float(x_se * np.exp(1.0 - x_se))


def shell_thickness_nm(x_se: float) -> float:
    """Amorphous shell thickness vs Se dose, interpolated through Zeng 2026 TEM values
    (0 -> 0 nm, Se0.5 -> 0.4 nm, Se1 -> 0.7 nm). x > 1 is a linear EXTRAPOLATION (Zeng report
    a thicker, rougher shell plus internal amorphous regions for Se2, without a single number)."""
    xs = [0.0, 0.5, 1.0]
    ts = [0.0, val("SHELL_NM_SE05"), val("SHELL_NM_SE1")]
    if x_se <= 1.0:
        return float(np.interp(x_se, xs, ts))
    return float(ts[-1] + (x_se - 1.0) * (ts[-1] - ts[-2]) / 0.5)


def surface_dg_h(phi: float, theta_co: float = 0.0) -> float:
    """Delta G_H* interpolated between Zeng's PtNi (-0.35 eV) and PtNi-Se (-0.04 eV) values,
    plus CO-site blocking that the shell relieves (CO* binds 0.72-1.14 eV weaker on PtNi-Se)."""
    base = val("DG_H_PTNI") + (val("DG_H_PTNISE") - val("DG_H_PTNI")) * phi
    return base + val("CO_POISON_DG") * theta_co * (1.0 - val("CO_SHELL_RELIEF") * phi)


# ------------------------------------------------------------------ Hamiltonian
def build_amorphskin_hamiltonian(x_se: float = 1.0, eps_r: float = EPS_W, p_h2_bar: float = 20.0,
                                 theta_co: float = 0.15, theta_mod: float = 0.0, theta_h2s: float = 0.0,
                                 trap_type: str = "dislocation_core", cp_overpotential_v: float = 0.0,
                                 temp_k: float | None = None) -> SparsePauliOp:
    """
    x_se               Se/Pt ratio of the liner (0 = PtNi reference energetics, no amorphous shell)
    eps_r              effective permittivity of the surface film (1 dry ... 78.54 liquid water)
    p_h2_bar           H2 partial pressure (bar) -> Sieverts/Abel-Noble chemical potential
    theta_co           CO coverage on the liner (site blocking)
    theta_mod          inhibitor coverage on steel (Langmuir; max efficiency 0.97, Ma 2024)
    theta_h2s          H2S coverage: recombination poison (Callister Ch. 17; Findley 2015)
    trap_type          key of literature.TRAP_LIBRARY (literature H-trap binding energies)
    cp_overpotential_v cathodic overpotential (V); CHE shift +e*eta of mu_H (Norskov 2004)
    """
    f_solv = solvation_factor(eps_r)
    phi = se_volcano_factor(x_se)

    # H chemical potential: gas (Sieverts) + wet-film water reduction (aided by the shell's lower
    # water-dissociation barrier, 0.50 -> 0.26 eV, Zeng Fig. 6i) + cathodic protection (CHE)
    mu_drive = (mu_h_gas(p_h2_bar, temp_k)
                + val("MU_WET_COEFF") * f_solv * (1.0 + val("H2O_BARRIER_REDUCTION") * phi)
                + cp_overpotential_v)

    e0 = e1 = surface_dg_h(phi, theta_co) - mu_drive
    e2 = (trap_energy_ev(trap_type) - val("TRAP_SOLV_COEFF") * f_solv - mu_drive
          + val("LINER_TRAP_COUPLING") * phi + 0.45 * theta_mod)
    u01, u02, u12 = 0.20, 0.28, 0.28  # nearest-neighbour H-H repulsion (model estimate)

    c_iii = 0.5 * (e0 + e1 + e2) + 0.25 * (u01 + u02 + u12)
    c_iiz = -0.5 * e0 - 0.25 * (u01 + u02)
    c_izi = -0.5 * e1 - 0.25 * (u01 + u12)
    c_zii = -0.5 * e2 - 0.25 * (u02 + u12)

    j_tafel = ((val("J_TAFEL_BASE") + val("J_TAFEL_SE") * phi)
               * (1.0 - 0.55 * theta_co * (1.0 - 0.80 * phi))
               * (1.0 + 0.15 * f_solv)
               * (1.0 - theta_h2s))                           # H2S poisons recombination
    t_in = (val("T_INGRESS") * (1.0 + 0.35 * f_solv)
            * (1.0 - val("T_INGRESS_SHELL_BLOCK") * phi)
            * (1.0 - 0.50 * theta_mod))

    return SparsePauliOp.from_list([
        ("III", float(c_iii)), ("IIZ", float(c_iiz)), ("IZI", float(c_izi)), ("ZII", float(c_zii)),
        ("IZZ", float(0.25 * u01)), ("ZIZ", float(0.25 * u02)), ("ZZI", float(0.25 * u12)),
        ("IXX", float(-0.5 * j_tafel)), ("IYY", float(+0.5 * j_tafel)),
        ("XIX", float(-0.5 * t_in)), ("YIY", float(-0.5 * t_in)),
        ("XXI", float(-0.5 * t_in)), ("YYI", float(-0.5 * t_in)),
    ])


def exact_observables(op: SparsePauliOp) -> dict[str, float]:
    """Classical exact diagonalization (8x8): reference values for VQE validation."""
    mat = np.real(op.to_matrix())
    eigvals, eigvecs = np.linalg.eigh(mat)
    psi0 = eigvecs[:, 0]
    tafel = np.real(SparsePauliOp.from_list([("IXX", 0.5), ("IYY", -0.5)]).to_matrix())
    return {"E0": float(eigvals[0]), "P_ingress": float(np.sum(psi0[4:] ** 2)),
            "C_tafel": float(psi0 @ tafel @ psi0)}


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from src.literature import TRAP_LIBRARY, is_reversible, write_provenance
    os.makedirs("figures", exist_ok=True)
    write_provenance()

    x_grid = np.linspace(0.0, 2.0, 41)
    p_wet = [exact_observables(build_amorphskin_hamiltonian(x, eps_r=EPS_W))["P_ingress"] for x in x_grid]
    p_dry = [exact_observables(build_amorphskin_hamiltonian(x, eps_r=1.0))["P_ingress"] for x in x_grid]
    p_sour = [exact_observables(build_amorphskin_hamiltonian(x, eps_r=EPS_W, theta_h2s=0.5))["P_ingress"] for x in x_grid]
    prf_wet = [p_wet[0] / max(p, 1e-4) for p in p_wet]

    fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ax2 = ax1.twinx()
    ax1.plot(x_grid, p_wet, color="#d95f02", lw=2.2, label="Trap occupancy, wet film (eps=78.54)")
    ax1.plot(x_grid, p_sour, color="#a6761d", lw=1.6, ls="-.", label="Wet + H2S poison (theta=0.5)")
    ax1.plot(x_grid, p_dry, color="#7570b3", lw=1.8, ls="--", label="Dry H2 (Sieverts only)")
    ax2.plot(x_grid, prf_wet, color="#1b9e77", lw=2.2, label="Permeation reduction factor (wet)")
    print("Point  | shell(nm) | E0 (eV)  | P_ingress | C_tafel")
    for tag, x_pt in [("x=0", 0.0), ("Se0.5", 0.5), ("Se1", 1.0), ("Se2", 2.0)]:
        obs = exact_observables(build_amorphskin_hamiltonian(x_pt, eps_r=EPS_W))
        print(f"{tag:6s} | {shell_thickness_nm(x_pt):9.2f} | {obs['E0']:+.4f} | {obs['P_ingress']:.4f}    | {obs['C_tafel']:+.3f}")
        ax1.scatter([x_pt], [obs["P_ingress"]], color="#d95f02", zorder=5)
    ax1.set_xlabel("Se/Pt ratio x of PtNi-Se_x liner")
    ax1.set_ylabel("P_ingress (model)", color="#d95f02")
    ax2.set_ylabel("PRF = P(x=0)/P(x) (model)", color="#1b9e77")
    top = ax1.secondary_xaxis("top", functions=(lambda x: np.interp(x, [0, .5, 1, 2], [0, .4, .7, 1.3]),
                                                lambda t: np.interp(t, [0, .4, .7, 1.3], [0, .5, 1, 2])))
    top.set_xlabel("Amorphous shell thickness (nm; Zeng 2026, x>1 extrapolated)")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")

    names, e_b, p_bare, p_se1 = [], [], [], []
    for name, key in TRAP_LIBRARY.items():
        names.append(name.replace("_", "\n")); e_b.append(val(key) * 96.485)
        p_bare.append(exact_observables(build_amorphskin_hamiltonian(0.0, trap_type=name))["P_ingress"])
        p_se1.append(exact_observables(build_amorphskin_hamiltonian(1.0, trap_type=name))["P_ingress"])
        print(f"trap {name:18s} E_b={e_b[-1]:5.1f} kJ/mol reversible={is_reversible(name)!s:5s} "
              f"P(x=0)={p_bare[-1]:.3f} P(Se1)={p_se1[-1]:.3f}")
    xi = np.arange(len(names))
    ax3.bar(xi - 0.2, p_bare, 0.4, color="#e7298a", label="x = 0 (no Se shell)")
    ax3.bar(xi + 0.2, p_se1, 0.4, color="#1b9e77", label="Se1 liner")
    ax3.set_xticks(xi); ax3.set_xticklabels([f"{n}\n{e:.0f} kJ/mol" for n, e in zip(names, e_b)], fontsize=7)
    ax3.axvline(2.5, color="k", ls=":", lw=1); ax3.text(2.55, 0.98, "irreversible\n(>60 kJ/mol)", fontsize=7, va="top")
    ax3.set_ylim(0, 1); ax3.set_ylabel("P_ingress (wet, model)")
    ax3.set_title("Measured steel trap energies (Laureys 2020; Findley 2015)", fontsize=9)
    ax3.legend(fontsize=8, loc="upper left")
    fig.suptitle("AmorphSkin-Q: PtNi-Se_x recombination liner vs. H ingress into steel traps", fontsize=11, y=1.03)
    fig.tight_layout()
    fig.savefig("figures/fig1_amorphskin_volcano_prf.png", dpi=200, bbox_inches="tight")
