# Can a free, open-source chest X-ray model triage travel X-rays for tuberculosis?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25062767.svg)](https://doi.org/10.5281/zenodo.25062767)

Code, analysis records and results for the study *External validation of TorchXRayVision on 6,467 radiographs from three datasets, including one from Uganda* (Candia GI, manuscript in preparation).

TorchXRayVision (`densenet121-res224-all`) has no tuberculosis (TB) output. We built TB scores from its 18 outputs, set rule-out thresholds on a Pakistani hospital dataset, and tested them without change on a second public database (US National Library of Medicine and Belarus) and on a Ugandan dataset.

**No chest X-ray images are included in this repository.** Download each dataset from its source (below).

## What is here

| Folder | Contents |
|---|---|
| `src/npxrv.py` | NumPy implementation of TorchXRayVision `densenet121-res224-all` and its preprocessing. It matches the PyTorch model to three decimal places and runs without PyTorch. |
| `scripts/` | The analysis pipeline, run in order (see below). |
| `notebooks/analysis_log.ipynb` | Every analysis cell as it was run, with its printed output. It holds the analyses not yet in scripts: the 500 calibration/evaluation splits and propensity matching for the Pakistani data, and the manuscript figures. Paths in it refer to the original analysis machine. |
| `results/tables/` | Supplementary tables S1, S2a, S2b, S4–S6, S8 and S9 (S3 and S7 are held back; see *Data sharing*). |
| `results/figures/` | Figures 1–8 as in the manuscript. |
| `results/records/` | Analysis records, including the thresholds locked on the Pakistani data before the external datasets were scored (`locked_thresholds_before_external_validation.json`) and the Ugandan analysis plan written before any Ugandan score was inspected (`uganda_validation_plan_locked.json`). |

The time stamps inside the two locked files record when they were written. They are analysis records, not a registered protocol: no protocol was registered in advance.

## Reproducing the results

1. **Install** Python 3.10 or later, then `pip install -r requirements.txt`.
2. **Get the data** and put each dataset in `data/` (or point `config.json` at it):
   - Pakistan: Kiran S, Jabeen I. *Dataset of Tuberculosis Chest X-rays Images*, Mendeley Data, V2, doi:10.17632/8j2g3csprk.2 (CC BY 4.0). Folders `TB Chest X-rays/` and `Normal Chest X-rays/`.
   - Second database: Rahman T et al. *Tuberculosis (TB) Chest X-ray Database*, Kaggle (tawsifurrahman/tuberculosis-tb-chest-xray-dataset). Folders `Tuberculosis/` and `Normal/` with their `.metadata.xlsx` files.
   - Uganda: Musinguzi D et al. *TB chest X-ray dataset*, Hugging Face (dmusingu/tb-chest-x-ray-dataset), CC BY-NC 4.0, access on request to its authors. Folder `images/` with `metadata.csv`.
3. **Configure:** copy `config.example.json` to `config.json` and edit the folder names if yours differ.
4. **Export the model weights** (needs `torch` and `torchxrayvision`; about 28 MB):
   `python scripts/00_export_weights.py` then move `densenet121-res224-all.safetensors` into `work/`.
5. **Score each dataset:** `python scripts/01_score_dataset.py pakistan`, then `kaggle`, then `uganda`.
   On a laptop CPU this takes roughly 0.4–1 s per image. For the second database, add `--keys <S3 file>` to score exactly the images used in the study; otherwise the 600 RSNA normal images are re-sampled with the same seed.
6. **Analyse:**
   - `python scripts/02_analyse_pakistan.py`: discrimination, per-output AUCs, shortcut checks.
   - `python scripts/03_validate_kaggle.py --lock`, then `python scripts/03_validate_kaggle.py`: lock thresholds, then validate on the second database.
   - `python scripts/04_validate_uganda.py`: Ugandan validation, the final analyses and Table 5.

   Re-runs write new files (`*_rerun.json`, `*_rerun.csv`) next to the original records, so the originals are never overwritten. Bootstrap confidence intervals use fixed seeds but may differ in the third decimal from the manuscript.

## Score definitions

- `max18`: the highest of the 18 calibrated outputs (any abnormality).
- `max9`: the highest of nine TB-related outputs (Consolidation, Infiltration, Fibrosis, Pleural_Thickening, Effusion, Nodule, Mass, Lung Lesion, Lung Opacity).
- `mean9`: the mean of those nine outputs. This score was chosen after inspecting the Pakistani data, so it is exploratory there and was then tested in the two external datasets.

Thresholds were set for 99%, 95% and 90% sensitivity.

## Data sharing

Per-image scores for the second database (S3) and the Ugandan dataset (S7) are not in this public repository. S7 repeats the labels of a dataset released under a non-commercial licence with access on request, so it is shared only with the dataset authors' agreement. S3 is withheld until its licence terms are confirmed. Both are available to reviewers and co-authors on request.

## Use of AI tools

Analysis code was written with the assistance of Claude (Anthropic). All code, outputs and analysis records are provided so that the results can be checked.

## Licence and citation

Code: MIT licence (see `LICENSE`). Tables, figures and records: CC BY 4.0. Please cite this repository as doi:10.5281/zenodo.25062767 and the paper when published (see `CITATION.cff`), together with the three datasets and TorchXRayVision (Cohen JP et al., MIDL 2022).
