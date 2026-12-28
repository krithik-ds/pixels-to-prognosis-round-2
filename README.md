# Pixels to Prognosis · Round 2

**Sprite gng** · 3D brain tumor segmentation from four MRI sequences

Our model combines four MRI scans of each patient to map the whole tumor, tumor core and enhancing tumor. We trained a 3D residual U-Net from scratch and averaged predictions from the final and smoothed model weights across several views.

| Final rank | Private score | Public score | Kaggle submission |
| --- | --- | --- | --- |
| 13 | 76.08608 / 85 | 78.07225 / 85 | 60078017 |

[Competition leaderboard](https://www.kaggle.com/competitions/pixels-to-prognosis-round-2/leaderboard) · [Model architecture](src/pxp/model.py) · [Prediction settings](src/refine.py)

## Run on Kaggle

Import each notebook into a private Kaggle session. Each includes the Python code it needs. If you already have the prepared data and completed training outputs, start at step 3.

| Step | Notebook | Inputs and purpose |
| --- | --- | --- |
| 1 | [Prepare](notebooks/01_prepare.ipynb) | Attach the original Round 2 competition. Align and normalize scans on CPU, then save the prepared data. |
| 2 | [Train](notebooks/02_train.ipynb) | Attach the prepared data. Train on two T4 GPUs and save the model weights. |
| 2b · Optional | [Resume](notebooks/02b_resume.ipynb) | For the original interrupted run only. Requires the prepared data and the specific recovery checkpoint verified in this notebook. Skip after successful training. |
| 3 | [Validate and predict](notebooks/03_predict.ipynb) | Attach the competition, prepared data and one completed training output. Compare prediction settings on validation patients and export `submission.csv`. |

The original run used 411 training patients, 46 validation patients and 115 test patients. The selected settings used thresholds of 0.60 for whole tumor, 0.50 for tumor core and 0.60 for enhancing tumor.

## Reproducibility

The repository contains the code for the selected submission. Scans, trained weights, patient records and submission files stay outside Git. Reproducing the original predictions requires access to the original private Kaggle outputs. Training time affects the update count, so a fresh run can produce different predictions.

Keep competition materials within the registered team. Round 2 specified a nine T4 GPU-hour training budget. Confirm chargeable prior use before training or resuming. Prediction defaults to CPU.

## Development

The [Python package](src/pxp) implements preparation, training and inference. [Prediction refinement](src/refine.py) defines the additional validation choices used for the selected submission.

Install PyTorch 2.4 or later for your hardware, then run these commands from the repository root.

```bash
python3 -m pip install -r src/pxp/requirements.txt
python3 scripts/sync_notebooks.py --check
PYTHONPATH=src python3 tests/check_training.py
```

After editing Python sources, run `python3 scripts/sync_notebooks.py` to refresh the embedded code. Source changes can invalidate existing checkpoint checks.

The [prediction regression test](tests/check_prediction.py) also requires the original local validation report and training receipt under `Output/`. With those available, run `PYTHONPATH=src python3 tests/check_prediction.py`.
