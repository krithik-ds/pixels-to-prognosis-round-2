# Pixels to Prognosis · Round 2

**Team Sprite gng**

For each patient, we had four MRI scans of the same brain. Our task was to draw a 3D map of the tumor, including its core and the part that lights up after contrast.

One of the hardest parts was finding several separate tumors in the same scan. A model can outline the largest one quite well and still miss a smaller one nearby. That problem shaped how we trained and evaluated our model.

| Team | Final rank | Private score | Public score |
| --- | ---: | ---: | ---: |
| Sprite gng | 13 | 76.08608 / 85 | 78.07225 / 85 |

[Round 2 leaderboard](https://www.kaggle.com/competitions/pixels-to-prognosis-round-2/leaderboard) · Kaggle submission `60078017`

## Where to start

**Already have the prepared scans and trained weights?** Go straight to [Predict](notebooks/03_predict.ipynb). To train from scratch, run steps 1, 2 and 3 in order. Each notebook includes the code it needs.

| Step | Attach in a private Kaggle notebook | What you get |
| --- | --- | --- |
| [1 · Prepare](notebooks/01_prepare.ipynb) | Original Round 2 competition | Aligned scans and a fixed list of training and validation patients |
| [2 · Train](notebooks/02_train.ipynb) | Output from step 1 | Learned model parameters, called weights, in `final.pt` and `ema.pt` |
| [3 · Predict](notebooks/03_predict.ipynb) | Competition data, step 1 output and one completed training output | Validation results and, when export is enabled, `submission.csv` |

**Why is there a step 2b?** Our training session stopped partway through. We saved the model’s progress in a file called a checkpoint. [Resume](notebooks/02b_resume.ipynb) checks for that exact checkpoint and continues from it. Skip this step if training finished normally.

## How the model learns

We split the labeled scans by patient. The model learned from **411 patients**. We held back **46** to compare predictions against the provided outlines. Kaggle scored predictions for another **115** patients whose outlines were hidden.

### Giving smaller tumors a chance

We trained on small 3D blocks of each scan, called patches. If we picked a random point inside a tumor, a large tumor would be much more likely to supply that point. For some patches, we instead picked a separate tumor region first and placed the patch near it. You can see that choice in [sampling.py](src/pxp/sampling.py).

### Drawing the outline

The [3D U-Net](src/pxp/model.py) first looks at increasingly broad areas of the scan. As it builds the detailed outline, it brings back information from earlier layers to help locate edges. During training, the [scoring rules for errors](src/pxp/loss.py) give the model feedback on overlap, boundaries and missed regions.

### Turning predictions into a submission

We looked at overlapping blocks of each scan, including flipped views. We combined predictions from the final weights and a second set that changed more gradually during training. Both came from the same training run.

For each tiny volume in the scan, called a voxel, the model gives three scores. The [prediction code](src/refine.py) compares each score with a cutoff. Our selected submission used **0.60 for the whole tumor**, **0.50 for the core** and **0.60 for the enhancing region**. The code keeps the enhancing region inside the core and the core inside the whole tumor.

## Reproducing the run

Keep scans, weights and predictions private to the registered team. They are excluded from Git. Recreating the submitted predictions requires the original prepared data and trained weights. A fresh training run can give different results because the number of updates depends on the available time.

Round 2 allowed nine T4 GPU-hours for final-model training. An hour on two T4s uses two GPU-hours. Check prior usage before training or resuming. Prediction defaults to CPU.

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
