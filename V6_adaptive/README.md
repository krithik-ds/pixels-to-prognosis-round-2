# Pixels to Prognosis • V6 adaptive

V6 is an experimental model that outlines brain tumours in 3D MRI scans. It uses a single 3D U-Net with residual connections, adapted from the team's V5 code.

The main research question is whether giving each separate tumour region more attention helps the model detect regions it previously missed. The tests described here do not establish an accuracy improvement.

**What the package contains**
The package includes code and notebooks. It contains no trained weights, patient scans or submissions.

**Privacy and attribution**
Keep the Kaggle notebooks and their outputs private. Preserve the dataset credits in `pxp/attribution.txt`. That file describes an older mask delivery format. The Round 2 evaluation page specifies CSV.

## Before using GPU time

Check the full Rules tab for the treatment of prior experiments, failed runs, two GPUs, inference, and any additional restrictions. The overview alone does not resolve these. Do not assume V6 has a new allocation. Under cumulative accounting, approximately 8.8 previous hours already exceed this project's conservative 8-hour cap. Do not start training in that case. Confirm the provenance of all inputs and use a clean session with internet off. The code cannot independently audit Kaggle account history.

## Kaggle sequence

Upload the three notebooks individually. They embed identical source and need no separate code dataset. Run each from the beginning in a fresh session.

1. **01_prepare** uses CPU. Attach only the provided competition. It checks geometry and labels, caches training scans and records a seeded, disjoint patient split. Keep scratch_data. Check output size against your available Kaggle storage.
2. **02_train** uses T4 x2. Attach only the V6 preparation output. After confirming eligibility, set RULES_CONFIRMED to True and USED_T4_HOURS to the actual previously chargeable GPU-hours, including overhead before the timer. Use zero only if confirmed. Keep RESUME_DIR as None for scratch. Run once as a saved version. Preserve the notebook logs and complete scratch_model directory, including hashes, plan, updates, usage, final and EMA weights.
3. **03_predict** needs the competition, V6 preparation and completed V6 training outputs. CPU default may be slow. Only enable separate GPU inference if the rules explicitly permit it. EXPORT_TEST=False runs validation only. Otherwise it checks all 115 masks and their C-order encoding and writes /kaggle/working/submission.csv. Retain scratch_eval and inference logs. Inspect the validation report and compare with V5 on matching patient IDs before submitting. Respect five submissions per day and select one final entry.

## Timing and recovery

The internal training cap is 8 T4 GPU-hours including entered prior use. Two GPUs allow at most 4 hours with zero prior use. The timer reserves five minutes and the loop stops updates another 75 seconds early. Python alarms cannot force immediate termination of blocked hardware calls or end a Kaggle session. Monitor actual allocation and stop the session promptly. For recovery use only your own interrupted V6 scratch_model output, set RESUME_DIR to that directory and update prior hours from actual usage, including failed time after the checkpoint. Never restart the counter. An intact saved checkpoint is required. A completed run is rejected as a resume source.

## What changed from V5?

A scan can contain several separate areas of tumour tissue. We call each connected area in the whole tumour (WT) mask a *component*. A *patch* is a small 3D section of a scan. A *voxel* is one point in that 3D grid.

V6 changes how the model learns from these areas in two ways.

- **Where it looks.** V6 adaptive starts at 35% and shifts up to 10 percentage points from whole-tumour voxel draws to component draws when lesion volumes are uneven.
- **How it counts mistakes.** For each component whose designated centre falls inside a patch, V6 checks the model's prediction at that voxel. Confident misses carry a larger penalty. V6 averages these penalties within the patch and gives the result an experimental weight of 0.08.

V6 still measures how well the predicted regions overlap the labels, how closely their boundaries match, whether the regions fit inside one another, and whether enhancing tumour (ET) is present.

## How to read the validation results

V6 compares 30 prediction settings. They vary the viewing direction, the thresholds used to assign labels and the model weights. Both sets of weights come from one training run. One is the final snapshot. The other is an exponential moving average (EMA), which smooths changes in the weights over time.

V6 checks whether the results hold up across five groups of patients. It can keep the original settings if the improvement is inconsistent.

**Why the score may be optimistic.** V6 uses the same validation patients to choose settings and report performance. The public and private leaderboards also use different patients, so the public score cannot tell us the private score.

## What the tests cover

Run python3 test_v6.py in an environment with the dependencies in pxp/requirements.txt. Run python3 build.py after edits and regenerate all artifacts together. Synthetic tests cannot establish GPU speed, peak memory, competition compliance or accuracy.

## Dataset review before training

Run the updated 01_prepare first. Inspect scratch_data/dataset_audit.json privately. Review training component size bins, labels outside scan support, crop boundaries, normalized intensities and warnings before fixing hyperparameters. Coordinates are voxel indices in the canonical cropped array. Keep validation for evaluation. After prediction, scratch_eval/lesion_audit.json identifies V6 baseline and selected hits for each validation component. These are V6 results only. Do not mix notebook revisions because the cache signature changes.

## Where V6 saves time

**Finding a voxel.** Earlier versions searched the entire mask each time they needed a tumour voxel. V6 records the locations once during preparation. Each location takes four extra bytes in uncompressed storage.

The list starts with label 3, followed by label 1 and then label 2. The first group covers enhancing tumour. The first two groups together cover the tumour core. The full list covers the whole tumour. This order lets V6 sample uniformly within each region using either compressed or memory-mapped data.

**Avoiding repeated work.** During validation, V6 identifies the connected areas in each patient's reference mask once and reuses them. During training, it calculates the main prediction probabilities once and transfers several log values together.

**What the benchmark measures.** `python3 benchmark.py` times two operations on synthetic data using the CPU. Those timings cannot predict overall training speed on a T4. The actual training plan records throughput and peak memory in `plan.json`.

This revision accepts the original indexed V6 CPU cache or its own cache. The four-hour training limit includes hardware checks and any prior usage entered. It does not automatically cover GPU inference.

## Adaptive experiment

If the original indexed V6 preparation already finished, keep its output. Use the adaptive training and prediction notebooks together. Do not resume a baseline checkpoint in the adaptive version. The cache check accepts the exact previous V6 source signature. Training and recovery still require the current source signature.

The gain and offset ranges are estimated separately per modality from the training patients' normalized intensity percentiles. Gain varies by 5–15% and offset by 0.02–0.07 normalized units. The ranges are experimental. The plan records these values and the mean probability of a component draw. The network and loss are unchanged. No accuracy gain has been established.
