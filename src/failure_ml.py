"""
src/failure_ml.py
5-Fold Stratified Classical vs. Leak-Free Quantum-PCA Pipeline Failure Benchmark.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.hamiltonian import build_amorphskin_hamiltonian, exact_observables
from src.quantum_vqe import solve_local_vqe


def extract_quantum_features(x_se: float, eps_r: float, p_h2_bar: float, theta_co: float, theta_mod: float) -> dict[str, float]:
    op_wet = build_amorphskin_hamiltonian(x_se, eps_r, p_h2_bar, theta_co, theta_mod)
    op_dry = build_amorphskin_hamiltonian(x_se, 1.0, p_h2_bar, theta_co, theta_mod)
    obs_wet = exact_observables(op_wet)
    obs_dry = exact_observables(op_dry)
    _, eigvecs = np.linalg.eigh(op_wet.to_matrix())
    probs = np.abs(eigvecs[:, 0]) ** 2
    return {
        "q_E0": obs_wet["E0"],
        "q_dE_solv": obs_wet["E0"] - obs_dry["E0"],
        "q_P_ingress": obs_wet["P_ingress"],
        "q_P_dimer": float(probs[3] + probs[7]),
        "q_C_tafel": obs_wet["C_tafel"],
    }


def run_benchmark(n_segments: int = 240, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    vqe_errs = [
        abs(solve_local_vqe(op)[0] - exact_observables(op)["E0"])
        for op in [build_amorphskin_hamiltonian(x, 78.4, 20.0) for x in (0.0, 0.5, 1.0, 2.0)]
    ]
    max_vqe_err = float(max(vqe_errs))
    print(f"  6-CX Ansatz Fidelity: Max |E_VQE - E_exact| = {max_vqe_err:.2e} eV", flush=True)

    p_total_bar = rng.uniform(35.0, 95.0, size=n_segments)
    smys_mpa = rng.choice([359.0, 448.0, 483.0, 552.0], size=n_segments, p=[0.20, 0.30, 0.30, 0.20])
    wall_mm = rng.uniform(8.0, 18.5, size=n_segments)
    h2_blend_pct = rng.uniform(5.0, 45.0, size=n_segments)
    water_dew_margin = rng.beta(2.0, 2.0, size=n_segments)
    co_ppm = rng.exponential(scale=75.0, size=n_segments).clip(2.0, 350.0)
    x_se_liner = np.where(rng.random(n_segments) < 0.35, 0.0, rng.uniform(0.15, 2.20, size=n_segments))
    inhibitor_mm = np.where(rng.random(n_segments) < 0.50, 0.0, rng.uniform(2.0, 40.0, size=n_segments))

    rows = []
    for i in range(n_segments):
        p_h2 = p_total_bar[i] * (h2_blend_pct[i] / 100.0)
        eps_r = 1.0 + 77.4 / (1.0 + np.exp(-14.0 * (water_dew_margin[i] - 0.50)))
        qf = extract_quantum_features(
            x_se_liner[i], eps_r, p_h2, co_ppm[i] / (co_ppm[i] + 80.0), inhibitor_mm[i] / (inhibitor_mm[i] + 15.0)
        )
        hoop_ratio = (p_total_bar[i] * 0.1 * 457.0 / (2.0 * wall_mm[i])) / smys_mpa[i]
        logit = -2.15 + 3.90 * (smys_mpa[i] / 552.0) * qf["q_P_ingress"] - 1.35 * abs(qf["q_C_tafel"]) - 1.10 * qf["q_dE_solv"] + 1.65 * hoop_ratio + rng.normal(0.0, 0.42)
        rows.append({
            "p_total_bar": p_total_bar[i], "h2_blend_pct": h2_blend_pct[i], "smys_mpa": smys_mpa[i],
            "wall_mm": wall_mm[i], "water_dew_margin": water_dew_margin[i], "co_ppm": co_ppm[i],
            "x_se_liner": x_se_liner[i], "inhibitor_mm": inhibitor_mm[i], **qf,
            "failure_event": int(rng.random() < (1.0 / (1.0 + np.exp(-logit)))),
        })
    df = pd.DataFrame(rows)

    macro_cols = ["p_total_bar", "h2_blend_pct", "smys_mpa", "wall_mm", "water_dew_margin", "co_ppm", "x_se_liner", "inhibitor_mm"]
    q_cols = ["q_E0", "q_dE_solv", "q_P_ingress", "q_P_dimer", "q_C_tafel"]
    y = df["failure_event"].to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "Classical Logistic (Macro Only)": make_pipeline(ColumnTransformer([("m", StandardScaler(), macro_cols)]), LogisticRegression(max_iter=500)),
        "Hybrid Logistic (Macro + 3-Qubit PCA)": make_pipeline(ColumnTransformer([("m", StandardScaler(), macro_cols), ("q", make_pipeline(StandardScaler(), PCA(n_components=3)), q_cols)]), LogisticRegression(max_iter=500)),
        "Classical GBDT (Macro Only)": make_pipeline(ColumnTransformer([("m", StandardScaler(), macro_cols)]), GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=42)),
        "Hybrid GBDT (Macro + 3-Qubit PCA)": make_pipeline(ColumnTransformer([("m", StandardScaler(), macro_cols), ("q", make_pipeline(StandardScaler(), PCA(n_components=3)), q_cols)]), GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=42)),
    }

    metrics = {"n_segments": int(len(df)), "failure_rate": round(float(y.mean()), 4), "max_vqe_err_eV": max_vqe_err, "models": {}, "x80_fleet_risk_pct": {}}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    styles = {
        "Classical Logistic (Macro Only)": ("#7570b3", "--"),
        "Hybrid Logistic (Macro + 3-Qubit PCA)": ("#7570b3", "-"),
        "Classical GBDT (Macro Only)": ("#d95f02", "--"),
        "Hybrid GBDT (Macro + 3-Qubit PCA)": ("#1b9e77", "-"),
    }

    for label, pipe in models.items():
        probs = cross_val_predict(pipe, df, y, cv=cv, method="predict_proba")[:, 1]
        auc, ap = float(roc_auc_score(y, probs)), float(average_precision_score(y, probs))
        metrics["models"][label] = {"roc_auc": round(auc, 4), "pr_auc": round(ap, 4)}
        print(f"  {label:38s} | ROC-AUC={auc:.4f} | PR-AUC={ap:.4f}", flush=True)
        fpr, tpr, _ = roc_curve(y, probs)
        ax1.plot(fpr, tpr, color=styles[label][0], ls=styles[label][1], lw=2.1, label=f"{label}\n(AUC={auc:.3f})")

    ax1.plot([0, 1], [0, 1], "k:", lw=1.0)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("5-Fold Stratified ROC: Classical vs. AmorphSkin-Q")
    ax1.legend(fontsize=8, loc="lower right")

    hybrid_gbdt = models["Hybrid GBDT (Macro + 3-Qubit PCA)"].fit(df, y)
    regimes = [("Dry H2\n(eps_r=1)", 0.20, 1.0), ("Humid Film\n(eps_r=15)", 0.51, 15.0), ("Wet + CO\n(eps_r=78.4)", 0.85, 78.4)]
    configs = [("Bare X80 Steel (x_Se=0)", 0.0, 0.0, "#e7298a"), ("0.7nm AmorphSkin Se1 (x_Se=1)", 1.0, 0.0, "#1b9e77"), ("Se1 + OCH2 Inhibitor", 1.0, 25.0, "#2b5c8f")]
    x_pos = np.arange(len(regimes))
    for idx, (cfg_label, x_se_val, inh_val, color) in enumerate(configs):
        mean_risks = []
        for _, dew_val, eps_val in regimes:
            probe = df.copy()
            probe["smys_mpa"], probe["h2_blend_pct"], probe["water_dew_margin"] = 552.0, 30.0, dew_val
            probe["x_se_liner"], probe["inhibitor_mm"] = x_se_val, inh_val
            q_list = [extract_quantum_features(x_se_val, eps_val, r.p_total_bar * 0.30, r.co_ppm / (r.co_ppm + 80.0), inh_val / (inh_val + 15.0)) for r in probe.itertuples()]
            for k in q_cols:
                probe[k] = [d[k] for d in q_list]
            mean_risks.append(float(hybrid_gbdt.predict_proba(probe)[:, 1].mean() * 100.0))
        metrics["x80_fleet_risk_pct"][cfg_label] = [round(v, 1) for v in mean_risks]
        print(f"  X80 30%-H2 Risk [{cfg_label:30s}]: {[round(v, 1) for v in mean_risks]}%", flush=True)
        ax2.bar(x_pos + (idx - 1) * 0.25, mean_risks, width=0.25, color=color, label=cfg_label)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([r[0] for r in regimes])
    ax2.set_ylabel("Predicted Failure Probability (%)")
    ax2.set_title("X80 30%-H2 Fleet Risk: Liner & Inhibitor Retrofit")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/fig3_ml_ablation_roc.png", dpi=200)
    plt.close(fig)

    with open("data/pipeline_benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics
