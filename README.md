![Hypersonic Aerodynamic Surrogate Research](HGV_Banner.png)

# Physics-Constrained Aerodynamic Surrogate Modeling for HGVs (CAV-L and CAV-H)
**MATLAB Research Project | Hypersonic Aerodynamics | Gaussian Process Regression**

## Overview

This repository contains MATLAB implementations for developing and evaluating Gaussian Process Regression (GPR) surrogate models for hypersonic glide vehicle aerodynamic coefficients.

The research investigates physics-constrained surrogate modeling of aerodynamic lift and drag, combining analytical aerodynamic relationships with data-driven residual corrections.

The project considers CAV-L and CAV-H aerodynamic configurations and examines surrogate accuracy, physical consistency, and predictive uncertainty.

## Repository Contents
- `Data/` — Published CAV-L (18 points) and CAV-H (21 points) aerodynamic observations (Duan et al., 2010).
- `Models/` — MATLAB classes for the proposed `FlexiblePhysicsConstrainedGPR` (additive lift, log-space positive drag, gridwise monotonicity safeguard) and baselines.
- `Experiments/` — Scripts to reproduce the 7-model benchmark (Table I), runtime benchmark (Table III), conformal calibration (Table IV), grid sensitivity study, and Figures 1–4.
- `Results/AerodynamicDatasets/` — **Public Synthetic Datasets (10,000 points per vehicle)**:
  - `CAVL_GPR_100x100.csv` / `.mat` and `CAVH_GPR_100x100.csv` / `.mat`
  - `CAVL_GPR_FullDataModel.mat` and `CAVH_GPR_FullDataModel.mat`
  - `ModelHyperparameters_Metadata.json` (hyperparameters, random seeds, domain bounds)

## Requirements
- MATLAB (tested on R2026b) with the Statistics and Machine Learning Toolbox (`fitrgp`, `fitrsvm`, `signrank`).

## Quick Reproduction
1. Open MATLAB in the repository root.
2. Run `Experiments/CompareAllAerodynamicModels.m` (Table I) and `Experiments/GenerateStatisticalFigure.m` (Fig. 4).
3. Run `Experiments/CalibrateAerodynamicUncertainty.m` (Table IV) and `Experiments/BenchmarkComputationalComplexity.m` (Table III).
4. Run `Experiments/GenerateAerodynamicDataset.m` and `Experiments/GenerateCAVHAerodynamicDataset.m` to regenerate the 100×100 datasets.

## Key References 

- Y. Cheng, S. Tang, S. Lyu, M. Wu, and H. Qiao, “Aerodynamic statistics based trajectory estimation of hypersonic maneuvering target,” IEEE Access, vol. 8, pp. 227 642–227 656, 2020
- J. Ren, X. Wu, Y. Liu, F. Ni, Y. Bo, and C. Jiang, “Long-term trajectory prediction of hypersonic glide vehicle based on physics-
informed transformer,” IEEE Transactions on Aerospace and Electronic Systems, vol. 59, no. 6, pp. 9551–9561, 2023
- G. Duan, Y. Sun, M. Zhang, Z. Zhang, and X. Gao, “Aerodynamic coefficients models of hypersonic vehicle based on aero database,” in 2010 First International Conference on Pervasive Computing, Signal Processing and Applications. IEEE, 2010, pp. 1001–1004

## Research Status
 ongoing

## License
- Code: MIT License (`LICENSE`)
- Synthetic datasets (`Results/AerodynamicDatasets/`): CC-BY 4.0
