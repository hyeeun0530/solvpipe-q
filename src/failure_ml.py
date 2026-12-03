"""
src/failure_ml.py
5-fold stratified benchmark on a SYNTHETIC, PHYSICS-INFORMED pipeline-segment dataset.

What this shows / does not show:
  * Labels come from a ground-truth model that INCLUDES the AmorphSkin-Q descriptors, so this
    is a workflow sanity check, not evidence of quantum advantage.
  * NULL test: labels regenerated from macro variables only; descriptors should add nothing.
  * At 3 qubits the descriptors come from exact classical diagonalization. The quantum case rests
    on scaling the same descriptor pipeline to Fe-H active-site models beyond exact methods.
  * No PHMSA / field data is used here.

Literature built into the synthetic generator (keys refer to src/literature.py):
  * Grades/SMYS: API 5L X52/X65/X70/X80 = 359/448/483/552 MPa (api5l).
  * Hoop stress: Barlow, sigma = P D / (2 t), the basis of 49 CFR 192.105 (cfr192_105).
  * Gas-phase H: Abel-Noble fugacity of the H2 partial pressure; fatigue crack growth scales with
    (f/f_ref)^1/2, f_ref at 106 MPa (harris2025; sanmarchi_fugacity).
  * Strength: H-assisted cracking thresholds fall with yield strength (harris2025; callister_mse10).
  * H2S: recombination poison that raises permeation in X80 (callister_mse10; findley2015; zhou2020_x80).
  * Inhibitor: Langmuir coverage capped at 97% efficiency (ma2024_inhib).
  * Wet gas: condensed water film -> eps_r via eps_from_dew_margin (ramlan2024_tlc).
"""
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.hamiltonian import build_amorphskin_hamiltonian, eps_from_dew_margin, exact_observables, h2_fugacity_bar
from src.literature import val

MACRO_COLS = ["p_total_bar", "h2_blend_pct", "smys_mpa", "wall_mm", "water_dew_margin", "co_ppm", "h2s_ppm",
              "x_se_liner", "inhibitor_mgL"]
SMYS_GRADES = [val("SMYS_X52"), val("SMYS_X65"), val("SMYS_X70"), val("SMYS_X80")]
Q_COLS = ["q_E0", "q_dE_solv", "q_P_ingress", "q_C_tafel"]


def extract_physics_descriptors(x_se, eps_r, p_h2_bar, theta_co, theta_mod, theta_h2s=0.0) -> dict[str, float]:
    wet = exact_observables(build_amorphskin_hamiltonian(x_se, eps_r, p_h2_bar, theta_co, theta_mod, theta_h2s))
    dry = exact_observables(build_amorphskin_hamiltonian(x_se, 1.0, p_h2_bar, theta_co, theta_mod, theta_h2s))
    return {"q_E0": wet["E0"], "q_dE_solv": wet["E0"] - dry["E0"],
            "q_P_ingress": wet["P_ingress"], "q_C_tafel": wet["C_tafel"]}


def inhibitor_coverage(dose_mgL: float) -> float:
    """Langmuir coverage capped at the 97% max inhibition efficiency of Ma et al. 2024."""
    return val("INHIB_MAX_EFF") * dose_mgL / (dose_mgL + val("INHIB_K_MGL"))


def h2s_coverage(ppm: float) -> float:
    return ppm / (ppm + val("H2S_K_PPM"))


def hoop_over_smys(p_total_bar, wall_mm, smys_mpa):
    """Barlow hoop stress sigma = P D / (2 t) (basis of 49 CFR 192.105), as a fraction of SMYS."""
    return (p_total_bar * 0.1 * val("PIPE_OD_MM") / (2.0 * wall_mm)) / smys_mpa


def fugacity_ratio_sqrt(p_total_bar, h2_pct):
    """(f_H2 / f_ref)^1/2 with Abel-Noble fugacity, f_ref at 106 MPa (Harris & Somerday 2025)."""
    f = np.vectorize(h2_fugacity_bar)(np.asarray(p_total_bar * h2_pct / 100.0, dtype=float))
    f_ref = h2_fugacity_bar(val("F_REF_MPA") * 10.0)
    return np.sqrt(f / f_ref)


def segment_descriptors(p_total, h2_pct, dew, co, x_se, inh, h2s=0.0) -> dict[str, float]:
    return extract_physics_descriptors(x_se, eps_from_dew_margin(dew), p_total * h2_pct / 100.0,
                                       co / (co + 80.0), inhibitor_coverage(inh), h2s_coverage(h2s))


def physics_logit(d: pd.DataFrame) -> np.ndarray:
    """Noise-free generator logit: trapped H x strength (decohesion precursor), recombination,
    solvation, Barlow loading and the Harris & Somerday (f/f_ref)^1/2 term. Coefficients: model estimates."""
    hoop = hoop_over_smys(d.p_total_bar, d.wall_mm, d.smys_mpa)
    fug = fugacity_ratio_sqrt(d.p_total_bar, d.h2_blend_pct)
    ys = d.smys_mpa / val("YS_SUBCRIT_ONSET")
    return np.asarray(-2.6 + 4.2 * ys * d.q_P_ingress - 1.35 * d.q_C_tafel.abs()
                      - 1.10 * d.q_dE_solv + 1.65 * hoop + 2.0 * fug, dtype=float)


def make_dataset(n_segments: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "p_total_bar": rng.uniform(35.0, 95.0, n_segments),
        "h2_blend_pct": rng.uniform(5.0, 45.0, n_segments),
        "smys_mpa": rng.choice(SMYS_GRADES, n_segments, p=[0.2, 0.3, 0.3, 0.2]),
        "wall_mm": rng.uniform(8.0, 18.5, n_segments),
        "water_dew_margin": rng.beta(2.0, 2.0, n_segments),
        "co_ppm": rng.exponential(75.0, n_segments).clip(2.0, 350.0),
        "h2s_ppm": np.where(rng.random(n_segments) < 0.7, 0.0, rng.exponential(4.0, n_segments).clip(0.0, 30.0)),
        "x_se_liner": np.where(rng.random(n_segments) < 0.35, 0.0, rng.uniform(0.15, 2.20, n_segments)),
        "inhibitor_mgL": np.where(rng.random(n_segments) < 0.50, 0.0, rng.uniform(50.0, 800.0, n_segments)),
    })
    q = pd.DataFrame([segment_descriptors(r.p_total_bar, r.h2_blend_pct, r.water_dew_margin, r.co_ppm,
                                          r.x_se_liner, r.inhibitor_mgL, r.h2s_ppm) for r in d.itertuples()])
    d = pd.concat([d, q], axis=1)
    hoop = hoop_over_smys(d.p_total_bar, d.wall_mm, d.smys_mpa)
    fug = fugacity_ratio_sqrt(d.p_total_bar, d.h2_blend_pct)
    ys = d.smys_mpa / val("YS_SUBCRIT_ONSET")      # strength relative to 586 MPa subcritical-cracking onset
    noise = rng.normal(0.0, 0.42, n_segments)
    logit_phys0 = physics_logit(d)
    # physics-driven label: trapped H (decohesion precursor) x strength, plus Barlow loading and the
    # Harris & Somerday (f/f_ref)^1/2 fatigue acceleration. Coefficients are model estimates.
    logit_phys = logit_phys0 + noise
    # null label: same literature-shaped macro physics, no liner chemistry. At pipeline pressures
    # (f/f_ref)^1/2 only spans ~0.03-0.14, so its coefficient is scaled up to keep a learnable signal.
    logit_null = (-5.3 + 2.5 * ys + 12.0 * fug + 2.0 * d.water_dew_margin + 0.08 * d.h2s_ppm
                  + 3.0 * hoop + noise)
    u = rng.random(n_segments)
    d["y_physics"] = (u < 1 / (1 + np.exp(-logit_phys))).astype(int)
    d["y_null"] = (u < 1 / (1 + np.exp(-logit_null))).astype(int)
    return d


def build_models() -> dict:
    macro = ("m", StandardScaler(), MACRO_COLS)
    phys = ("q", make_pipeline(StandardScaler(), PCA(n_components=3)), Q_COLS)
    lr = lambda: LogisticRegression(max_iter=1000)
    gb = lambda: GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=42)
    return {
        "Logistic | macro only": make_pipeline(ColumnTransformer([macro]), lr()),
        "Logistic | macro + physics": make_pipeline(ColumnTransformer([macro, phys]), lr()),
        "GBDT | macro only": make_pipeline(ColumnTransformer([macro]), gb()),
        "GBDT | macro + physics": make_pipeline(ColumnTransformer([macro, phys]), gb()),
    }


def run_benchmark(n_segments: int = 600, seed: int = 42) -> dict:
    import matplotlib.pyplot as plt
    os.makedirs("data", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    df = make_dataset(n_segments, seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    metrics = {"dataset": "synthetic_physics_informed", "n_segments": n_segments,
               "descriptor_method": "exact_diagonalization_3q", "results": {}, "fleet_risk_pct": {}}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, target in zip(axes[:2], ["y_physics", "y_null"]):
        y = df[target].to_numpy()
        metrics["results"][target] = {"failure_rate": round(float(y.mean()), 4)}
        for label, pipe in build_models().items():
            p = cross_val_predict(pipe, df, y, cv=cv, method="predict_proba")[:, 1]
            auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
            metrics["results"][target][label] = {"roc_auc": round(float(auc), 4), "pr_auc": round(float(ap), 4)}
            print(f"  [{target:9s}] {label:28s} ROC-AUC={auc:.3f} PR-AUC={ap:.3f}", flush=True)
            fpr, tpr, _ = roc_curve(y, p)
            ax.plot(fpr, tpr, ls="-" if "physics" in label else "--", lw=2, label=f"{label} ({auc:.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title("Physics-driven labels" if target == "y_physics" else "Null test: macro-only labels")
        ax.legend(fontsize=7.5, loc="lower right")

    model = build_models()["GBDT | macro + physics"].fit(df, df["y_physics"])
    regimes = [("Dry H2", 0.20), ("Humid film", 0.50), ("Wet", 0.85)]
    configs = [("X80, no Se shell (x=0)", 0.0, 0.0, "#e7298a"), ("X80 + Se1 liner", 1.0, 0.0, "#1b9e77"),
               ("Se1 + inhibitor 500 mg/L", 1.0, 500.0, "#2b5c8f")]
    xpos = np.arange(len(regimes))
    for i, (name, x_se, inh, color) in enumerate(configs):
        risks, truth = [], []
        for _, dew in regimes:
            probe = df.copy()
            probe["smys_mpa"], probe["h2_blend_pct"], probe["water_dew_margin"] = val("SMYS_X80"), 30.0, dew
            probe["x_se_liner"], probe["inhibitor_mgL"] = x_se, inh
            q = pd.DataFrame([segment_descriptors(r.p_total_bar, 30.0, dew, r.co_ppm, x_se, inh, r.h2s_ppm)
                              for r in probe.itertuples()])
            probe[Q_COLS] = q[Q_COLS].to_numpy()
            risks.append(float(model.predict_proba(probe)[:, 1].mean() * 100))
            truth.append(float((1 / (1 + np.exp(-physics_logit(probe)))).mean() * 100))
        metrics["fleet_risk_pct"][name] = {r[0]: {"generator": round(t, 1), "gbdt": round(v, 1)}
                                          for r, v, t in zip(regimes, risks, truth)}
        print(f"  Fleet risk {name:24s}: generator {[round(t, 1) for t in truth]} | GBDT {[round(v, 1) for v in risks]} %", flush=True)
        axes[2].bar(xpos + (i - 1) * 0.25, truth, width=0.25, color=color, label=name)
        axes[2].scatter(xpos + (i - 1) * 0.25, risks, color="k", marker="D", s=18, zorder=3,
                        label="GBDT prediction" if i == 0 else None)
    axes[2].set_xticks(xpos)
    axes[2].set_xticklabels([f"{r[0]}\n(eps={eps_from_dew_margin(r[1]):.0f})" for r in regimes])
    axes[2].set_ylabel("Mean failure probability (%)\nbars: generator truth, diamonds: GBDT")
    axes[2].set_title("X80, 30% H2 what-if (synthetic)")
    axes[2].set_ylim(0, 115)
    axes[2].legend(fontsize=7.5, loc="upper left", ncol=1, framealpha=0.95)
    fig.tight_layout()
    fig.savefig("figures/fig3_ml_benchmark.png", dpi=200)
    plt.close(fig)
    with open("data/pipeline_benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    run_benchmark()
