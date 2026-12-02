# SolvPipe-Q (`AmorphSkin-Q`): Quantum-Classical Hydrogen Pipeline Resilience

**2026 qBraid Quantum Applications Hackathon — Track 2: Resilient Pipes (GTI)**

## Overview
`AmorphSkin-Q` couples a **3-qubit solvation-screened Pauli Hamiltonian** with a **leak-free PCA + Gradient Boosted failure model** to predict and suppress hydrogen-enhanced decohesion (HEDE) and vacancy trapping in H2-blended steel transmission pipelines (API 5L X52–X80):
- **Nanochemical Mechanism:** Models a 0.7 nm amorphous chalcogenide (`PtNiSe_x`) liner whose p-d orbital hybridization shifts surface H* binding (-0.35 -> -0.04 eV), accelerates 30 mV/dec Tafel H*+H* recombination (`IXX + IYY`), raises metal-vacancy formation energy (0.6 -> 1.5 eV), and weakens CO* poisoning (Zeng et al., *ACS Nano* 2026), combined with bidentate `-OCH2-` inhibitor tuning (Zhang et al., *JACS* 2025) and Born continuum dielectric screening (`eps_r = 1.0 -> 78.4`).
- **Key Physics Result:** Optimal `Se1` (`x=1.0`) cuts wet subsurface H vacancy occupancy from `0.7836` to `0.0138` (**56.8x Permeation Reduction Factor**, 98.2% ingress suppression).
- **5-Fold Stratified ML Benchmark (`n=240` segments):**
  - Classical Logistic (Macro Only): ROC-AUC = `0.8051`
  - Hybrid Logistic (Macro + 3-Qubit PCA): ROC-AUC = `0.8509`
  - Classical GBDT (Macro Only): ROC-AUC = `0.8051`
  - Hybrid GBDT (Macro + 3-Qubit PCA): ROC-AUC = `0.841`

## Verified qBraid Cloud Job IDs (`qBraid-SDK v0.13.1`)
- **Multi-Backend Verification (`COMPLETED`):**
  - CPU Statevector (`qir-sv`): `qbraid:qbraid:sim:qir-sv-7d9a-qjob-6b09b0d61cb75925982bd8d8`, `qbraid:qbraid:sim:qir-sv-7d9a-qjob-6b09b1cc1cb75925982bdaa3`
  - NVIDIA GH200 GPU (`gpu-sv`): `qbraid:qbraid:sim:gpu-sv-7d9a-qjob-6b09b6451cb75925982be7a8`
  - IonQ Forte-1 Noise Sim (`ionq:ionq:sim:simulator`): `ionq:ionq:sim:simulator-7d9a-qjob-6b09b87d1cb75925982bf27d`
- **3-Qubit OpenQASM 3 VQE Basis Circuits (`ionq:ionq:sim:simulator`, Forte-1 noise):**
  - `Bare_Wet` (Z/X/Y): `...6b101491cfa2bca91200d151`, `...6b101492cfa2bca91200d154`, `...6b101493cfa2bca91200d15b`
  - `Se05_Wet` (Z/X/Y): `...6b101496cfa2bca91200d162`, `...6b101496cfa2bca91200d166`, `...6b101497cfa2bca91200d169`
  - `Se1_Wet` (Z/X/Y): `...6b10149acfa2bca91200d175`, `...6b10149acfa2bca91200d178`, `...6b10149bcfa2bca91200d17c`
  - `Se2_Wet` (Z/X/Y): `...6b10149ecfa2bca91200d184`, `...6b10149ecfa2bca91200d187`, `...6b10149fcfa2bca91200d18b`
  *(Full IDs in `data/vqe_validation_jobs.json` and `data/submitted_jobs.json`.)*
