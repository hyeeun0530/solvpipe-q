"""
src/quantum_vqe.py
3-qubit RY+CX VQE with an ILLUSTRATIVE local readout-noise model + NNLS mitigation.

Honesty note: run_offline_mitigation() simulates noise in NumPy; its numbers are NOT IonQ results.
Separately submitted IonQ simulator job IDs are stored under 'separately_submitted_ionq_jobs'
for traceability only. Use evaluate_ionq_counts() on real retrieved counts.

Classical baselines recorded in the manifest:
  * exact diagonalization of the same 8x8 Hamiltonian (always exact at 3 qubits);
  * the method we aim to improve on: PBE+U (U_Ni = 6.4 eV) + DFT-D3 on AIMD-generated amorphous
    PtNiSe models, as used by Zeng et al., ACS Nano 2026 (Methods). A hand-chosen U for a
    correlated p-d (Se p / Pt,Ni d) interface is the approximation a scalable quantum
    eigensolver would replace.
Note: "Bare" point names are kept for job-ID traceability; x_Se = 0 means PtNi reference
energetics (Zeng's PtNi, Delta G_H* = -0.35 eV), not bare Fe.
"""
from __future__ import annotations
import json
import os
import numpy as np
from scipy.optimize import minimize, nnls
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from src.hamiltonian import build_amorphskin_hamiltonian, exact_observables, shell_thickness_nm
from src.literature import P as LIT, REFERENCES, val, write_provenance

REPS = 3

# Submitted with the EARLIER Hamiltonian/ansatz (reps=2). Resubmit or label as v0.
SEPARATELY_SUBMITTED_IONQ_JOBS = {
    "Bare_Wet": {"Z": "ionq:ionq:sim:simulator-7d9a-qjob-6b101491cfa2bca91200d151",
                 "X": "ionq:ionq:sim:simulator-7d9a-qjob-6b101492cfa2bca91200d154",
                 "Y": "ionq:ionq:sim:simulator-7d9a-qjob-6b101493cfa2bca91200d15b"},
    "Se05_Wet": {"Z": "ionq:ionq:sim:simulator-7d9a-qjob-6b101496cfa2bca91200d162",
                 "X": "ionq:ionq:sim:simulator-7d9a-qjob-6b101496cfa2bca91200d166",
                 "Y": "ionq:ionq:sim:simulator-7d9a-qjob-6b101497cfa2bca91200d169"},
    "Se1_Wet": {"Z": "ionq:ionq:sim:simulator-7d9a-qjob-6b10149acfa2bca91200d175",
                "X": "ionq:ionq:sim:simulator-7d9a-qjob-6b10149acfa2bca91200d178",
                "Y": "ionq:ionq:sim:simulator-7d9a-qjob-6b10149bcfa2bca91200d17c"},
    "Se2_Wet": {"Z": "ionq:ionq:sim:simulator-7d9a-qjob-6b10149ecfa2bca91200d184",
                "X": "ionq:ionq:sim:simulator-7d9a-qjob-6b10149ecfa2bca91200d187",
                "Y": "ionq:ionq:sim:simulator-7d9a-qjob-6b10149fcfa2bca91200d18b"},
}


def build_real_ansatz(theta: np.ndarray, n_qubits: int = 3, reps: int = REPS) -> QuantumCircuit:
    qc = QuantumCircuit(n_qubits)
    idx = 0
    for layer in range(reps + 1):
        for q in range(n_qubits):
            qc.ry(float(theta[idx]), q)
            idx += 1
        if layer < reps:
            qc.cx(0, 1)
            qc.cx(1, 2)
    return qc


def _fast_statevector(theta: np.ndarray, reps: int = REPS) -> np.ndarray:
    """NumPy statevector in Qiskit little-endian order (axis0=q2, axis1=q1, axis2=q0)."""
    s = np.zeros((2, 2, 2))
    s[0, 0, 0] = 1.0
    idx = 0
    for layer in range(reps + 1):
        for axis in (2, 1, 0):
            c, sn = np.cos(0.5 * theta[idx]), np.sin(0.5 * theta[idx])
            idx += 1
            a = [slice(None)] * 3; a[axis] = 0
            b = [slice(None)] * 3; b[axis] = 1
            u0, u1 = s[tuple(a)].copy(), s[tuple(b)].copy()
            s[tuple(a)], s[tuple(b)] = c * u0 - sn * u1, sn * u0 + c * u1
        if layer < reps:
            s[:, :, 1] = s[:, ::-1, 1].copy()
            s[:, 1, :] = s[::-1, 1, :].copy()
    return s.reshape(8)


def solve_local_vqe(op: SparsePauliOp, reps: int = REPS, seed: int = 7, restarts: int = 6):
    rng = np.random.default_rng(seed)
    mat = np.real(op.to_matrix())

    def energy(th):
        v = _fast_statevector(th, reps)
        return float(v @ mat @ v)

    best_e, best_theta = np.inf, None
    for _ in range(restarts):
        res = minimize(energy, rng.uniform(-np.pi, np.pi, size=3 * (reps + 1)), method="BFGS")
        if res.fun < best_e:
            best_e, best_theta = float(res.fun), res.x
    return best_e, best_theta


def basis_circuit(ansatz: QuantumCircuit, basis: str) -> QuantumCircuit:
    qc = ansatz.copy()
    if basis == "X":
        qc.h([0, 1, 2])
    elif basis == "Y":
        qc.sdg([0, 1, 2])
        qc.h([0, 1, 2])
    return qc


def evaluate_from_probs(op: SparsePauliOp, pz, px, py) -> dict[str, float]:
    """Energy from Z/X/Y-basis probabilities; each Pauli term must use a single non-I letter."""
    energy = 0.0
    for label, coeff in zip(op.paulis.to_labels(), op.coeffs):
        c = float(np.real(coeff))
        kinds = set(label) - {"I"}
        if not kinds:
            energy += c
            continue
        assert len(kinds) == 1, f"Mixed-basis term {label} needs its own measurement setting"
        probs = {"X": px, "Y": py, "Z": pz}[kinds.pop()]
        exp_val = 0.0
        for idx in range(8):
            parity = sum(((idx >> q) & 1) for q in range(3) if label[2 - q] != "I") % 2
            exp_val += (1.0 - 2.0 * parity) * probs[idx]
        energy += c * exp_val
    return {"E0": energy, "P_ingress": float(np.sum(pz[4:]))}


def counts_to_probs(counts: dict[str, int]) -> np.ndarray:
    """Assumes Qiskit-style 'q2q1q0' bitstrings. VERIFY your backend's bit order first."""
    p = np.zeros(8)
    for bits, n in counts.items():
        p[int(bits.replace(" ", ""), 2)] += n
    return p / max(p.sum(), 1)


def evaluate_ionq_counts(op: SparsePauliOp, counts_by_basis: dict) -> dict[str, float]:
    return evaluate_from_probs(op, *(counts_to_probs(counts_by_basis[b]) for b in ("Z", "X", "Y")))


def run_offline_mitigation(shots: int = 200) -> dict:
    import matplotlib.pyplot as plt
    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    points = [("Bare_Wet", 0.0), ("Se05_Wet", 0.5), ("Se1_Wet", 1.0), ("Se2_Wet", 2.0)]
    rng = np.random.default_rng(42)
    a1 = np.array([[0.980, 0.045], [0.020, 0.955]])  # illustrative, NOT a measured calibration
    a_mat = np.kron(a1, np.kron(a1, a1))
    cal_mat = np.column_stack([rng.multinomial(500, a_mat[:, k]) / 500.0 for k in range(8)])

    manifest = {
        "source": "local_numpy_simulation_with_illustrative_readout_model",
        "noise_model": {"readout_single_qubit": a1.tolist(), "depolarizing_fraction": 0.04,
                        "note": "NNLS corrects readout only; residual depolarizing bias expected"},
        "shots": shots, "ansatz": f"RY+CX linear, reps={REPS}", "points": {},
        "separately_submitted_ionq_jobs": SEPARATELY_SUBMITTED_IONQ_JOBS,
        "classical_baselines": {
            "reference_solver": "exact_diagonalization_8x8 (numpy.linalg.eigh)",
            "method_to_improve_on": f"PBE+U (U_Ni = {val('U_NI_DFT')} eV) + DFT-D3, AIMD amorphous models",
            "source": REFERENCES["zeng2026"]["url"],
        },
        "hamiltonian_inputs": {k: LIT[k].value for k in ("DG_H_PTNI", "DG_H_PTNISE", "EA_H2O_PTNI", "EA_H2O_PTNISE",
                                                          "EB_DISLOC_CORE", "ABEL_NOBLE_B", "EPS_WATER")},
        "parameter_provenance_csv": write_provenance(),
    }
    xs, e_ex, e_raw, e_mit = [], [], [], []
    for name, x_se in points:
        op = build_amorphskin_hamiltonian(x_se=x_se, eps_r=val("EPS_WATER"))
        e_vqe, theta = solve_local_vqe(op)
        exact = exact_observables(op)
        ansatz = build_real_ansatz(theta)
        assert np.allclose(np.real(Statevector.from_instruction(ansatz).data), _fast_statevector(theta), atol=1e-8)
        raw_p, mit_p = {}, {}
        for basis in ("Z", "X", "Y"):
            ideal_p = np.abs(Statevector.from_instruction(basis_circuit(ansatz, basis)).data) ** 2
            noisy_p = 0.96 * (a_mat @ ideal_p) + 0.04 / 8.0
            p_vec = rng.multinomial(shots, noisy_p / noisy_p.sum()) / float(shots)
            raw_p[basis] = p_vec
            sol, _ = nnls(cal_mat, p_vec)
            mit_p[basis] = sol / max(sol.sum(), 1e-12)
        obs_raw = evaluate_from_probs(op, raw_p["Z"], raw_p["X"], raw_p["Y"])
        obs_mit = evaluate_from_probs(op, mit_p["Z"], mit_p["X"], mit_p["Y"])
        xs.append(x_se); e_ex.append(exact["E0"]); e_raw.append(obs_raw["E0"]); e_mit.append(obs_mit["E0"])
        manifest["points"][name] = {
            "x_se": x_se, "shell_nm": round(shell_thickness_nm(x_se), 2), "exact_E0": round(exact["E0"], 5), "vqe_E0": round(e_vqe, 5),
            "vqe_abs_err": float(abs(e_vqe - exact["E0"])),
            "sim_raw_noisy_E0": round(obs_raw["E0"], 5), "sim_mitigated_E0": round(obs_mit["E0"], 5)}
        print(f"  {name:9s} | Exact={exact['E0']:+.4f} | VQE={e_vqe:+.4f} | Raw={obs_raw['E0']:+.4f} | Mit={obs_mit['E0']:+.4f} eV", flush=True)

    with open("data/vqe_validation_offline.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(xs, e_ex, "k-", lw=2.0, label="Exact diagonalization")
    ax.scatter(xs, e_raw, color="#e7298a", s=70, marker="x", lw=2, label=f"Simulated noisy readout ({shots} shots)")
    ax.scatter(xs, e_mit, color="#1b9e77", s=60, marker="o", label="NNLS readout-mitigated (simulated)")
    ax.set_xlabel("Se/Pt ratio x of PtNi-Se_x liner (shell 0 / 0.4 / 0.7 nm at x = 0 / 0.5 / 1)")
    ax.set_ylabel("Ground-state energy E0 (eV, model)")
    ax.set_title("AmorphSkin-Q: 3-qubit VQE + readout mitigation (local simulation)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig("figures/fig2_vqe_readout_mitigation.png", dpi=200)
    plt.close(fig)
    return manifest


if __name__ == "__main__":
    run_offline_mitigation()
