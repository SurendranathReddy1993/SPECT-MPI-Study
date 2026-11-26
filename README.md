# MY-FUSION Statistical Analysis

Reproducible statistical analysis for the MY-FUSION study.

The primary BMI-attenuation-correction (AC) analysis uses **absolute AC-minus-NAC differences in native physical units**. Absolute percentage differences are retained as a sensitivity analysis.

Anatomical corroboration with CT-BCIS-JS uses the **broader cohort with any available positive resting RPP measurement** as the primary population. The correctly timed immediate pre-rest RPP subgroup is retained for physiological RPP analyses and as an anatomical sensitivity analysis.

This repository contains executed research outputs. It is not independent statistical or clinical sign-off.

## Run the analysis

1. Install Python 3.11 or later.
2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Place the source workbook, `initial-Xis.xlsx`, beside `run_analysis.py`.
4. Run:

```bash
python run_analysis.py
```

On Windows, `RUN_WINDOWS.bat` can also be used. It installs dependencies and runs the analysis.

## Outputs

The analysis writes:

```text
results/
├── REPORT.md
├── all_tables.xlsx
├── analysis_dataset.csv
├── tables/
├── figures/
└── logs/
```

## Primary analyses

- BMI versus AC-induced change: absolute AC-minus-NAC difference in native units.
- Territory-specific BMI analyses: absolute AC-minus-NAC differences for LAD, LCX, and RCA.
- Anatomical corroboration: Spearman correlations and age-/sex-adjusted HC3 regressions using the broad RPP-available cohort.
- Physiological RPP analyses: correctly timed immediate pre-rest RPP cohort.
- RPP-rMBF regression: HC3 robust standard errors as conservative primary; conventional OLS as complementary. Spearman correlation remains primary.

## Sensitivity analyses

- BMI versus AC-induced change: absolute percentage difference.
- Anatomical corroboration: correctly timed RPP subgroup.
- RPP-rMBF regression: conventional OLS standard errors.

## Important caveats

- The BMI absolute-unit and percentage analyses use separate Holm correction families.
- The broad RPP-available cohort includes non-contemporaneous RPP measurements; this introduces normalization uncertainty and should be acknowledged.
- Territory omnibus tests are exploratory nominal screens with gated within-screen Holm post hoc tests.
- Delta-rho inference uses an approximate centered bootstrap and does not assume within-patient label exchangeability.
- Results require independent statistical and clinical review before publication.

## Data availability

The source workbook is not included in this repository. Place `initial-Xis.xlsx` beside `run_analysis.py` before execution. Ensure that the workbook has been approved for sharing under the applicable data-sharing, ethics, and institutional policies.
