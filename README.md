# Case-Mix–Dependent Incremental Value of Multiphasic MRI Deep Learning for HCC Classification: External Validation

Reproducible post-lock supplemental experiment and core analysis scripts accompanying the manuscript:

> **Case-Mix–Dependent Incremental Value of Multiphasic MRI Deep Learning for HCC Classification: External Validation**
> Pre-specified external evaluation protocol archived on OSF: https://osf.io/79gqm

## Repository Structure

```text
.
└── postlock_supplement_scripts/                 # Core post-lock supplemental analysis & ablation scripts
    ├── run_phase1_3_crossfit.py                 # Nested cross-fitted operating-point analysis
    ├── run_phase2_swiss_reg_and_qc.py           # Official Elastix inter-phase registration & spatial QC
    ├── run_phase2_swiss_colab_parallel.py       # Parallel registration runner (Colab)
    ├── run_phase2_swiss_modelscope_parallel.py  # Parallel registration runner (ModelScope)
    ├── run_phase2_2_gpu_inference.py            # Frozen-model inference under baseline (P0) & registered/unified (P1)
    ├── run_phase2_3_gpu_l2_match.py             # 3D equal-L2 energy-matched portal venous counterfactual analysis
    └── run_phase3_1_gpu_retrain_T0_T3.py        # Controlled training case-mix & binary-task ablation (T0–T3)
```

## Public Datasets Used
- **LLD-MMRI** (Internal development, n = 498 patients / 498 lesions)
- **OpenSwissHCC v2** (Primary external validation, n = 63 patients / 140 lesions)
- **WAW-TACE-2** (Supportive external cohort, n = 195 patients / 307 lesions)
- **LiverHccSeg** (Supportive external cohort, n = 14 patients / 16 lesions)

No patient imaging data, manuscript formatting scripts, or private credentials are stored in this repository.
