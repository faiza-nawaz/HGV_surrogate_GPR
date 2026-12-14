# Physics-Constrained Aerodynamic Surrogate Modeling for HGVs (CAV-L and CAV-H)

Code, trained models, and synthetic aerodynamic datasets accompanying:
> Faiza Nawaz, 
"Aerodynamic Surrogate Modeling with Gaussian Process Regression and Uncertainty Quantification for Hypersonic Glide Vehicles," 2026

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

## License
- Code: MIT License (`LICENSE`)
- Synthetic datasets (`Results/AerodynamicDatasets/`): CC-BY 4.0