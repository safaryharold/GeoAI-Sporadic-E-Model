# Nowcasting Sporadic-E over South America

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24834886.svg)](https://doi.org/10.5281/zenodo.24834886)

**Can we tell, an hour from now, whether a thin sheet of metal ions 100 km above South America will be disrupting radio signals?**

This repository holds the analysis code for a study that turns millions of GNSS radio-occultation soundings into calibrated, real-time probabilities of sporadic-E (Es) over South America, and checks them against ground ionosondes.

> **Status:** manuscript in preparation (co-author review). This repository holds the processed dataset, all analysis code, the key evaluation outputs and the trained persistence nowcast used in the paper. It is archived on Zenodo: [doi:10.5281/zenodo.24834886](https://doi.org/10.5281/zenodo.24834886) (all versions; v1.1.0 is [10.5281/zenodo.24834887](https://doi.org/10.5281/zenodo.24834887)).

---

## 1 · What is sporadic E?

Sporadic E is a thin, dense, patchy layer of metallic ions (Fe⁺, Mg⁺, Na⁺ ablated from meteors) that forms in the E region of the ionosphere at roughly **90–130 km**. Vertical shears in the neutral wind push the long-lived ions together into sheets only a few kilometres thick, and those sheets can carry more electrons than the normal E layer.

Why it matters:

| Effect | Who notices |
|---|---|
| Reflects VHF signals far beyond the horizon | FM/TV broadcast, aviation VHF radio |
| Opens and closes unexpected HF paths | HF communication, over-the-horizon radar |
| Scintillates GNSS signals that pass through it | GNSS positioning, radio occultation |

It is called *sporadic* for good reason. It appears and disappears within hours and is notoriously hard to predict.

## 2 · Seeing it from orbit

<p align="center"><img src="docs/img/ro_geometry.svg" alt="Radio occultation geometry: a GNSS signal grazes the atmosphere on its way to a low-Earth-orbit receiver, and an Es layer at the tangent point produces sharp amplitude scintillation" width="100%"></p>

In **radio occultation (RO)**, a receiver on a low-Earth-orbit satellite (COSMIC, COSMIC-2, Spire, …) tracks a GNSS satellite as it sets behind the Earth's limb. The signal slices through the atmosphere layer by layer. When it grazes an Es layer, the signal amplitude flickers sharply at that altitude. A profile is flagged as Es when the **S4 scintillation index exceeds 0.2** at E-region heights.

Each profile is a pin-point observation at one place and one moment. Over South America that adds up to roughly a million soundings, scattered irregularly in space and time.

## 3 · The question

Most Es prediction work leans on **external drivers**: solar wind, geomagnetic activity, season, local time. This project asks a sharper question.

> *Which carries more predictive information, the space-weather drivers, or simply what the ionosphere was doing a few hours ago, nearby?*

To answer that fairly, we also test drivers that the physics says *should* matter:

- 🌙 **Lunar tide**: lunar local time, since the semidiurnal lunar tide modulates E-region wind shear
- 🌀 **Quasi-biennial oscillation (QBO)**: stratospheric winds that filter upward-propagating waves
- 💨 **Neutral winds from HWM14**: the Horizontal Wind Model, compiled from the Fortran source in [`hwm14/`](hwm14/), evaluated at every RO tangent point

## 4 · The persistence nowcast

<p align="center"><img src="docs/img/nowcast_idea.svg" alt="Nowcast concept: recent RO profiles inside several radii and time windows around a target are summarised into features, with a one-hour data latency, and passed to a calibrated gradient-boosted model" width="100%"></p>

For every target location and time, the model looks back at the **RO profiles already available**, under a realistic **1-hour data latency**. It summarises them as the fraction showing Es inside several radii and time windows. It adds location, local time, season and space-weather indices, and outputs a **calibrated probability** of Es.

From the same data we also measure how long Es patches last and how far they extend. We correlate climatology-removed labels between pairs of RO profiles as a function of their separation in time and in distance. That gives an e-folding **lifetime** and **length scale**, which together set the physical limit on how far persistence can reach.

## 5 · Testing it honestly

<p align="center"><img src="docs/img/evaluation.svg" alt="Two evaluation designs: spatial block cross-validation with 10 degree tiles and a 300 km buffer, and a forward-in-time split with a development year and test years opened only once" width="100%"></p>

RO data are dense and autocorrelated, so a random train/test split would leak information and flatter the model. We use two stricter designs.

- **A · Spatial block CV**: 10° tiles, with a 300 km buffer between training and test profiles. This answers whether the model can map Es where it has no data.
- **B · Forward in time**: all design choices are tuned on 2022 against a pre-declared threshold. The 2023–2024 test years are opened **once**, after the model is frozen. This is the operational setting.

We also turn skill into **decision value** with the cost-loss framework (Richardson, 2000). For a user who pays *C* to protect against an Es event that would otherwise cost *L*, the question is how much the forecast is worth at each ratio *α = C/L*.

## 6 · Checking against the ground

<p align="center"><img src="docs/img/stations.png" alt="Map of South America showing the study domain and eight ionosonde stations: six EMBRACE digisondes in Brazil and two GIRO stations at Jicamarca and Santa Maria" width="72%"></p>

Satellite labels are not ground truth, so every model is also scored against **eight independent ionosondes**:
- **six EMBRACE/INPE digisondes**, with Es scaled from raw SAO files (`foEs`, `fbEs`, Es type)
- **two GIRO DIDBase stations**, Santa Maria and Jicamarca

Where EMBRACE and GIRO overlap, their Es flags are cross-checked against each other.

## 7 · Pipeline

```mermaid
flowchart LR
    subgraph Inputs
        RO[(GNSS-RO<br/>Es flags · S4)]
        OMNI[(OMNI<br/>solar wind · SYM-H · F10.7)]
        PHY[(Lunar phase · QBO<br/>HWM14 winds)]
        ION[(Ionosondes<br/>EMBRACE · GIRO)]
    end
    RO --> B[build_dataset.py]
    OMNI --> B
    B --> M[Models<br/>spatial-CV benchmark · persistence nowcast<br/>physics drivers · Es scales · decision value]
    PHY --> M
    ION --> VAL[validate_ionosonde.py<br/>validate_giro.py]
    M --> VAL
```

## 8 · Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The processed dataset ships as `combined_data.csv.gz` (1,274,243 RO profiles matched to OMNI drivers). The scripts read the uncompressed file, so unpack it first:

```bash
gunzip -k combined_data.csv.gz
```

The TCN baseline needs a separate PyTorch environment (`requirements-torch.txt`). The ionosonde downloaders (`download_ionosonde.py`, `download_giro.py`) fetch public data directly; ionosonde files are not redistributed here.

<details>
<summary>Script guide</summary>

| Stage | Scripts |
|---|---|
| Data | `build_dataset.py`, `download_ionosonde.py`, `download_giro.py`, `parse_sao.py`, `hwm_features.py` |
| Spatial cross-validation | `cv_common.py`, `sporE_gbm_paper.py`, `collect_oof.py`, `sporE_ablation.py`, `deep_baseline.py`, `tcn_baseline.py`, `baselines.py`, `robustness_cv.py`, `loyo_cv.py`, `paired_bootstrap.py` |
| Persistence nowcast | `persistence_experiment.py`, `refine_persistence.py`, `robustness_persistence.py`, `final_nowcast_eval.py`, `export_nowcast_model.py` |
| Physics drivers, scales, decision value | `hwm_features.py`, `physics_drivers_experiment.py`, `es_scales.py`, `decision_value.py` |
| Ground validation | `validate_ionosonde.py`, `iono_robustness.py`, `iono_persistence_check.py`, `validate_giro.py` |
| Figures | `paper_style.py`, `make_*.py` |

HWM14 is built from Fortran (`gfortran -c hwm14/hwm14.f90 hwm14/driver.f90`, then link). See `hwm_features.py` for details.
</details>

### Released outputs

- `paper_outputs/release/`: the trained persistence nowcast (five XGBoost boosters as JSON, isotonic calibration knots, feature list) and `benchmark_2023_2024.parquet`, the 2023–2024 test inputs, targets and predictions.
- `paper_outputs/*/results.json`, `*.csv`, `*.log`: the metrics behind every table and figure in the paper. Large intermediate files (feature tables, out-of-fold predictions, figures) are regenerated by the scripts.

## Data and acknowledgements

- **Radio occultation:** UCAR COSMIC Data Analysis and Archive Center, <https://data.cosmic.ucar.edu/gnss-ro/>
- **Solar wind and indices:** NASA OMNIWeb
- **Ionosondes:** EMBRACE/INPE, and GIRO DIDBase via the Lowell GIRO Data Center (data providers credited per station)
- **QBO:** NOAA PSL
- **HWM14:** Drob et al. (2015), Earth and Space Science

## Citing this code

Use the **"Cite this repository"** button in the GitHub sidebar (generated from [`CITATION.cff`](CITATION.cff)) for APA and BibTeX. A citation for the paper will be added when it is published.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Safary Harold.
