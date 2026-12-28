# Round 2 · Sprite gng

The leaderboard score of 76.08608 matches V6 Plus, submission 60078017, public score 78.07225. Output/V6_Plus_selected/submission.csv was recovered from the pasted CSV. Its 115 rows match the recorded Plus fingerprint and its file size matches Kaggle. The original Kaggle bytes were unavailable for independent comparison.

## Reproduction

1. V6_adaptive contains the preparation, training and resume notebooks. Output/V6_version2 holds the recovery checkpoint. Output/V6_completed contains the final and EMA weights with their training receipts.
2. Use V6_plus/03_predict_plus.ipynb for prediction with the Round 2 data, preparation output and successful resume output. Full MRI inputs remain on Kaggle.
3. Output/V6_prediction/scratch_eval/validation.json is earlier validation evidence required by V6_plus/test_plus.py. It is not the selected submission.

Keep this directory private. Run the regression tests from this directory with the command below.

```
PYTHONPATH=V6_adaptive:V6_adaptive/.testdeps python3 -B V6_plus/test_plus.py
```

## Private Git snapshot

This repository contains the Round 2 source code. Start with V6_adaptive/01_prepare.ipynb and V6_adaptive/02_train.ipynb. The historical recovery notebook requires the matching interrupted run. For the selected workflow use V6_plus/03_predict_plus.ipynb. The earlier adaptive prediction notebook is a build dependency.

The Output directory, raw competition data, saved weights, local dependencies, and V7 experiments stay outside Git. A fresh clone needs authorized access to the original artifacts to reproduce predictions. Install the dependencies in V6_adaptive/pxp/requirements.txt and run the following synthetic checks from the repository root.

```
python3 -B V6_adaptive/test_v6.py
```

The Plus regression test above additionally requires the local validation and training receipts. Keep access limited to the registered team.
