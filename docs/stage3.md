# Stage 3: Model training and evaluation

Sri Lankan Food Recognition and Information System, Deep Learning mini project (CCS 3572 / CSE 3582, Faculty of Computing, USJ).
Last updated: 2026-12-10. Previous stage: `docs/stage2.md` (data preprocessing). Next stage: section 17 (frontend app).

## 1. Summary

Stage 2 ended with a prepared dataset (1,357 images, 9 classes, 5 grouped folds) and a frozen ResNet-50 baseline. Stage 3 turned it into a trained, evaluated and deployable model:

- set up the GPU environment and made the project reproducible for teammates (`environment.yml`, `requirements.txt`, smoke test),
- re-checked the near-duplicate threshold, found residual leakage at 0.86, and rebuilt the splits at 0.80 (same-class links only),
- wrote a training harness (`src/train.py`) that trains any model, regime and fold and saves results in one fixed format,
- tuned learning rates on fold 0, then ran 5-fold cross-validation for six pretrained configurations and a from-scratch CNN (two designs),
- analysed the results (comparison table with confidence intervals, per-class recall, confusion matrices, learning curves, hard images, size and speed, Grad-CAM),
- trained the final model on all 1,357 images and wrote a predictor (`src/predict.py`),
- tested the final model on independent web photos it had never seen.

**Final model: MobileNetV3-Large, partial fine-tuning, trained on all 1,357 images (about 17 MB).**

| Evidence | Result |
|---|---|
| 5-fold cross-validation (1,357 images) | macro-F1 **0.985**, 20 errors |
| Independent web photos (158 images) | accuracy **0.943** (0.978 for the 8 classes other than pittu) |
| Frozen ResNet-50 baseline (stage 2) | macro-F1 0.943 |
| From-scratch CNN (best design) | macro-F1 0.769 |
| Speed | 22 ms per image on the laptop CPU |

The one systematic weakness is **pittu** in styles that are rare in the training data. Tuning cannot fix a data gap, so the model was not retrained after the independent test (section 12).

## 2. Environment and setup

- Conda environment **`food-cnn`**, Python 3.11.18, kernel `food-cnn` in VS Code. GPU: **NVIDIA RTX 2050, 4 GB**.
- PyTorch was first installed as the CPU build. It was replaced with the CUDA build: `pip uninstall -y torch torchvision torchaudio`, then `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`. Verified versions: **torch 2.14.1+cu126, torchvision 0.29.1+cu126**; `torch.cuda.is_available()` is True and bf16 is supported.
- No separate CUDA toolkit is needed (the pip wheel bundles the runtime); only the NVIDIA driver.
- `environment.yml` (Python 3.11 and pip) and `requirements.txt` (numpy, pandas, pillow, tqdm, matplotlib, scikit-learn, scipy, opencv-python-headless, ipykernel; torch is installed separately because it depends on the hardware) are in the repo root. The README Setup section lists the steps, the Drive link for `imgs_prepared`, and the smoke test.
- `notebooks/smokeTest.ipynb` checks that the data and the loader work on a new machine. Expected output: `1357 9` and a batch of shape `(32, 3, 224, 224)`.
- `conda env export --from-history` is not used: the packages were installed with pip, so it would miss almost all of them.
- The model weights download once from `download.pytorch.org` into `~/.cache/torch`.

## 3. Plan and decisions

| Decision | Choice | Reason |
|---|---|---|
| Framework for the backbones | **torchvision** | The pipeline already used it; no extra dependency |
| Backbones | EfficientNet-B0, ResNet-50, MobileNetV3-Large | The three suggested in the experiment plan (the initial worry that ResNet-50 is "too big" and MobileNet "too simple" was tested, see section 8) |
| Evaluation protocol | 5-fold grouped cross-validation (the shared folds), plus a small independent photo test | No locked test set was possible: kottu has only 66 images |
| Regimes | frozen, partial (last stage plus head), full | The "experiment ladder" of the plan |
| Model selection metric | macro-F1 over the out-of-fold predictions | Treats the small classes fairly |
| Imbalance | the weighted sampler only (no class-weighted loss) | One mechanism, as decided in stage 2 |
| Reported epoch | always the final one, with a fixed epoch count | Picking the best epoch on the held-out fold would leak it |
| Hyperparameter tuning | fold 0 only, two learning rates per setting | Keeps tuning light on shared folds |
| Paratha scope | still open | The class mixes layered parotta and stuffed paratha, the lookup describes layered parotta |

Order of work: regroup the splits, write the harness, pilot on fold 0, run the 5 folds for EfficientNet-B0 and ResNet-50, add MobileNetV3-Large, add the from-scratch CNN, analyse, train the final model, test on independent photos.

## 4. Re-checking the near-duplicate threshold (0.86 to 0.80)

Stage 2 listed "the CV may be optimistic because look-alike photos with similarity below 0.86 can sit in different folds" as a limitation. Because every later experiment shares `splits.csv`, the folds had to be settled before any training.

**Test of the leakage (using the out-of-fold predictions of the frozen baseline).** For each image, the best same-class look-alike in another fold was found (ResNet-50 embeddings, flipped view included):

| Look-alike in another fold at | Images | Predicted correctly | Rest of the images |
|---|---|---|---|
| similarity >= 0.83 | 92 (6.8%) | 97.8% | 92.7% |
| similarity >= 0.80 | 213 (15.7%) | 99.1% | 92.0% |

The 121 images in the 0.80 to 0.83 band had almost no errors (about 9 would be expected by chance, about 1 in 10,000 to have none), so those images are effectively copies of training photos.

**Options tried (each run was backed up before the next):**

| Option | Groups | Images in a group of 2+ | Result |
|---|---|---|---|
| 0.86 (old) | 1,082 | 412 | leaves 6.8% (>= 0.83) and 15.7% (>= 0.80) of images with a look-alike in another fold |
| 0.83, any class | 1,028 | 489 (36%) | clean: 0 mixed-class groups, rice sessions only, imbalance 0.025 |
| 0.80, any class | 938 | 572 (42%) | **rejected**: 3 groups mixed classes, one 51-image group joined kottu with rice, imbalance 0.035 |
| **0.80, same-class links only** | **941** | **572 (42%)** | **chosen**: 0 mixed-class groups, largest non-rice groups kottu 14 and hoppers 12, imbalance 0.035 |

Why same-class: a look-alike from a different dish cannot leak a label, so chaining dishes together only distorts the folds. A recomputation on the new folds found **0.0%** of images with a same-class look-alike at >= 0.80 in another fold (0.6% have a cross-class one, which is harmless).

**What was rerun, in order:** A3-4 (groups), B-1 (master table), **B-2 (always right after B-1: B-1 rewrites `master.csv` without `path`, `pw`, `ph`, `inpainted`)**, C-1 (splits), D-2 (normalisation statistics), the frozen baseline. The embeddings and the `review.csv` decisions were not recomputed.

**Final folds:** 275 / 271 / 271 / 270 / 270 images, 4 rice groups (65, 49, 37, 16 images) treated as sessions, kottu 13-14 per fold, imbalance score 0.035, no group or identical file straddling two folds.

**Effect on the baseline (important for reading the numbers):**

| | Shipped folds | 8 random grouped splits |
|---|---|---|
| Old groups (0.86) | 0.928 | 0.940 +/- 0.003 |
| New groups (0.80 same-class) | 0.943 | 0.936 +/- 0.003 |

Stricter grouping costs about 0.4 points on average. The rise from 0.928 to 0.943 is a fold-assignment effect (the shipped folds were picked for balance, not for score), not a leakage effect. Compare models only on the same folds.

## 5. The training harness (`src/train.py`)

One function trains any model, regime and fold, so every experiment is produced the same way.

| Piece | What it does |
|---|---|
| `build_model(name, regime)` | torchvision backbone with a new 9-way head; `frozen` trains only the head, `partial` the head plus the last stage(s), `full` everything |
| `enter_train_mode` | only the trainable parts run in train mode, so frozen layers keep their BatchNorm statistics (called at the start of every epoch) |
| `param_groups` | two learning rates: head, and the unfrozen pretrained layers |
| `make_loaders` | same sampler and transforms as `food_data`, plus persistent workers; per-fold mean/std for the scratch CNN |
| `evaluate` | loss, accuracy, macro-F1 and class probabilities for a loader |
| `train_one(model, regime, fold, ...)` | trains on 4 folds, tests on the held-out fold, saves the results |
| `ScratchCNN`, `scratch_cnn`, `scratch_cnn_v2` | the from-scratch designs (section 8) |
| `train_final(model, regime, ...)` | trains on all images and saves the weights for the app |

**Training settings (all runs):** AdamW (weight decay 1e-4), 2 warm-up epochs then cosine decay to 0, label smoothing 0.1, bf16 mixed precision, batch 32 (the sampler draws as many images as the training set holds, `drop_last`), seed 0, 4 loader workers, a fixed number of epochs and the final epoch reported.

**Which layers each regime trains:**

| Model | Total params | `partial` unfreezes | Trainable in `frozen` / `partial` |
|---|---|---|---|
| EfficientNet-B0 | 4.02M | `features[6:]` | 0.012M / 3.17M |
| ResNet-50 | 23.53M | `layer4` | 0.018M / 14.98M |
| MobileNetV3-Large | 4.21M | `features[13:]` and `classifier[:3]` | 0.012M / 3.42M |

"Partial" means "the last stage" for each model, so it is not equally small: ResNet-50's last stage is 64% of the network.

**Output format (committed, small):**

```
results/<model>_<regime>/
  fold0/ ... fold4/
    oof.csv        file, label, pred, p_<class> x 9, fold  (held-out predictions)
    history.json   train/validation loss, accuracy, macro-F1 and learning rate per epoch
    config.json    all settings, parameter counts, final metrics, timings, torch version, GPU
```

**Speed and memory (RTX 2050, batch 32, full fine-tuning):** peak GPU memory 0.9 to 1.8 GB, so batch 32 fits easily. Data loading was the bottleneck: ResNet-50 full took about 40 s per epoch with 0 workers and about 14 s with 4 workers (plus about 2 minutes of worker start-up per run on Windows). **All experiments use 4 workers**, because the worker count changes the augmentation random streams slightly.

**Reproducibility:** reruns of the same fold with the same seed reproduce the scores to within 1 to 2 images (the scratch pilot matched to three decimals; the MobileNetV3 fold-0 rerun matched 273 of 275 predictions). GPU non-determinism makes bit-exact reproduction impossible.

## 6. Learning-rate pilot (fold 0 only)

Two backbone learning rates per setting (the head always 1e-3), 25 epochs, judged by the **final-epoch** macro-F1. Rule fixed in advance: if two are within 0.005, take the lower, more stable one.

| Model and regime | Backbone LR tried | Final macro-F1 | Chosen |
|---|---|---|---|
| EfficientNet-B0 full | 1e-4 / 3e-4 | 0.981 / 0.986 | **3e-4** (see note) |
| EfficientNet-B0 partial | 3e-4 / 1e-3 | 0.976 / 0.988 | **1e-3** |
| ResNet-50 full | 1e-4 / 3e-4 | 0.976 / 0.986 | **3e-4** |
| ResNet-50 partial | 3e-4 / 1e-3 | 0.970 / 0.980 | **1e-3** |

- Note: the EfficientNet full pair is a technical tie (0.0048 apart). 3e-4 was chosen because it is the more stable by two measures (validation loss 0.150 vs 0.216, and a narrower F1 range over the last 5 epochs); this departs from the letter of the tie rule.
- The higher learning rate won in every pair, so the optimum may be higher; the gaps (1 to 3 images on one fold) are too small to chase on this setup. Stated as "two values tried per setting".
- MobileNetV3-Large reused the EfficientNet learning rates (full 3e-4, partial 1e-3) without its own pilot.
- Fold 0 is an easy fold (all 65 of its rice images are one group, only 6 natural-looking pittu), and the frozen baseline scored 0.913 on it, the lowest of the five folds. The pilot scores (0.97 to 0.99) are therefore **not results**; they are a tuning record, kept in `results/pilot/`.

## 7. Cross-validation results (5 folds, out-of-fold)

Settings: 25 epochs (60 for the scratch CNN), batch 32, head LR 1e-3, backbone LR 3e-4 for full and 1e-3 for partial (3e-3 for the scratch CNN), all other settings as in section 5. Every image is predicted once by a model that never trained on it. Confidence intervals: 95%, bootstrap over the photo groups (500 resamples, the same resamples for all models).

| Config | Macro-F1 | 95% interval | Fold std | Accuracy | Errors / 1357 | Params | Min per run |
|---|---|---|---|---|---|---|---|
| **MobileNetV3-L partial** | **0.9853** | 0.977-0.991 | 0.010 | 0.9853 | 20 | 4.21M | 2.7 |
| ResNet-50 partial | 0.9815 | 0.973-0.989 | 0.006 | 0.9831 | 23 | 23.53M | 2.9 |
| EfficientNet-B0 full | 0.9809 | 0.973-0.989 | 0.010 | 0.9808 | 26 | 4.02M | 4.3 |
| EfficientNet-B0 partial | 0.9808 | 0.971-0.988 | 0.006 | 0.9831 | 23 | 4.02M | 5.0 |
| MobileNetV3-L full | 0.9799 | 0.971-0.987 | 0.003 | 0.9801 | 27 | 4.21M | 3.2 |
| ResNet-50 full | 0.9768 | 0.967-0.985 | 0.009 | 0.9779 | 30 | 23.53M | 5.0 |
| Scratch CNN v2 | 0.7687 | 0.730-0.805 | 0.052 | 0.7797 | 299 | 2.35M | 8.7 |
| *Frozen ResNet-50 baseline (stage 2)* | *0.943* | | | *0.944* | *about 76* | | |

Findings:

- **The six pretrained configurations are statistically tied.** Every pairwise 95% interval of the macro-F1 difference includes zero (for example EfficientNet full minus ResNet full: +0.004, interval -0.005 to +0.012). No accuracy winner can be claimed.
- **Fine-tuning cuts the baseline's errors by about two thirds** (about 76 to 20-30).
- **Partial fine-tuning is as good as full.** With about 1,100 training photos, training only the last stage and the head is enough.
- **The scratch CNN is far below the pretrained models**: the difference to the best pretrained model is 0.218 (interval 0.179 to 0.257).
- **Overfitting is mild** for the pretrained models: final training accuracy 0.998 against validation 0.98, validation loss about 0.15 and stable. Training loss sits above validation loss because training uses label smoothing and augmentation.
- A soft-vote ensemble of four configurations reached 0.9856, about 0.4 points better than the best single model, which is not worth the complexity.
- Picking the best of seven on the same folds flatters it slightly (winner's curse), so all rows are reported.

**Recall per class (out-of-fold):**

| Class | MNv3 partial | R50 partial | EffB0 full | EffB0 partial | MNv3 full | R50 full | Scratch v2 |
|---|---|---|---|---|---|---|---|
| dosa | 0.99 | 0.99 | 0.99 | 0.98 | 0.98 | 0.98 | 0.82 |
| hoppers | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 0.99 | 0.77 |
| idli | 0.99 | 0.93 | 0.98 | 0.98 | 0.98 | 0.96 | 0.69 |
| kottu | 1.00 | 1.00 | 0.98 | 0.98 | 1.00 | 0.98 | 0.94 |
| milk_rice | 0.98 | 0.97 | 0.93 | 0.96 | 0.97 | 0.95 | 0.65 |
| paratha | 1.00 | 0.98 | 1.00 | 1.00 | 0.99 | 1.00 | 0.87 |
| pittu | 0.97 | 0.98 | 0.97 | 0.98 | 0.96 | 0.98 | 0.89 |
| rice | 0.98 | 1.00 | 0.99 | 0.98 | 0.98 | 0.98 | 0.69 |
| string_hoppers | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 | 0.98 | 0.73 |
| pittu, natural-looking (32) | 0.78 | 0.84 | 0.78 | 0.84 | 0.69 | 0.81 | 0.28 |
| rice outside the large groups (121) | 0.94 | 0.99 | 0.98 | 0.96 | 0.96 | 0.96 | 0.72 |

The remaining pretrained errors are scattered over single cells (the best model's largest confusion is pittu to milk_rice, 4 images); the weak slices are natural-looking pittu and, for MobileNetV3 partial, rice outside the large groups.

## 8. The model question: ResNet-50, EfficientNet-B0 or MobileNetV3?

The initial worry was that ResNet-50 is "too big and professional" and MobileNet "not complex enough". Result:

| Model | Params | File | GMACs | CPU ms (median, one image) | Best CV macro-F1 |
|---|---|---|---|---|---|
| MobileNetV3-Large | 4.21M | 16.3 MB | 0.22 | **22** | 0.985 (partial) |
| EfficientNet-B0 | 4.02M | 15.6 MB | 0.38 | 35 | 0.981 (full) |
| ResNet-50 | 23.5M | 90 MB | 4.09 | 89 | 0.982 (partial) |
| Scratch CNN v2 | 2.35M | 9 MB | 2.36 | 31 | 0.769 |

- Capacity was never the limit: the lightest model scored at least as well as the others, even with untuned learning rates. The GMACs match the published torchvision figures.
- **Selection rule, fixed before measuring:** among the models whose F1 is within noise of the best, take the smallest and fastest on CPU. That is **MobileNetV3-Large with partial fine-tuning** (4x faster than ResNet-50, 1.6x faster than EfficientNet-B0, 16 MB).
- The scratch CNN has the fewest parameters but costs 2.36 GMACs, more than EfficientNet-B0: parameter count and compute are not the same thing.
- CPU speed was measured on the laptop CPU (8 threads, one image at a time) and depends on the machine.

## 9. The from-scratch CNN

The comparison baseline and the architecture work for the marking scheme. Both designs use per-fold normalisation statistics from `norm_stats.json` (training folds only), random initial weights (Kaiming for the convolutions), 60 epochs, and the same augmentation and sampler.

| | v1 | v2 (used) |
|---|---|---|
| Blocks | 4 x (conv 3x3, BatchNorm, ReLU, max-pool), widths 32, 64, 128, 256 | 5 blocks, widths 32, 64, 128, 256, 256, with two convolutions in blocks 2 to 5 |
| Head | global average pooling, dropout 0.3, 9-way linear | same |
| Parameters | 0.39M | 2.35M |
| Pilot (fold 0, LR 1e-3 / 3e-3) | macro-F1 0.581 / 0.618 | **0.772** (LR 3e-3) |

- **v1 underfitted**: training accuracy only 0.71 to 0.73 after 60 epochs and still improving, with a receptive field of only about 46 of the 224 pixels (it sees textures, not whole dishes).
- v2 beat v1 by 0.154, far above the threshold fixed in advance (0.05), so v2 was used for the 5 folds. Iteration stopped there to avoid more tuning on fold 0.
- **5-fold result: macro-F1 0.769 (interval 0.730 to 0.805)**, fold scores 0.676 to 0.834. Weakest recall: milk_rice 0.65, rice 0.69, idli 0.69, string_hoppers 0.73, hoppers 0.77, natural pittu 0.28. Largest confusions: rice to hoppers (31), rice to milk_rice (17), hoppers to dosa (17), milk_rice to string_hoppers (16).
- It still underfits (final training accuracy 0.83 vs validation 0.78) and is clearly below every pretrained model. With about 1,100 training photos, pretrained ImageNet features are what make the task work.

## 10. Analysis (`notebooks/exp4_analysis.ipynb`)

| Output | Content |
|---|---|
| `results/summary_models.csv` | the comparison table of section 7 |
| `results/summary_efficiency.csv` | the size and speed table of section 8 |
| `results/hard_images.csv` | images wrong in at least 4 of the 6 pretrained configurations |
| `reports/figures/per_class_recall.png` | recall heatmap with the two hard slices |
| `reports/figures/confusion_best_vs_scratch.png` | confusion matrices of MobileNetV3 partial and the scratch CNN |
| `reports/figures/learning_curves.png` | mean over the folds, band = min to max across folds |
| `reports/figures/hard_images.png` | contact sheet of the 13 hard images |
| `reports/figures/gradcam_fold0.png` | Grad-CAM of a fold-0 model on images it never saw |

**The 13 hard images** (wrong in at least 4 of 6; 4 are wrong in all 6). A visual reading, to be confirmed by eye:

| Reading | Images |
|---|---|
| Possible label or scope problem | `pittu_0020` (looks like string hoppers or vermicelli), `rice_0250` (a mixed platter that the cleaning rule should have dropped) |
| Genuinely ambiguous | `dosa_0034` (a thick brown spiral, looks like uttapam), `rice_0263` and `milk_rice_0077` (a plain white mound) |
| Atypical but correctly labelled (real misses) | `pittu_0016`, `0017`, `0009`, `0025` (a stock image with "Pittu" text); `milk_rice_0099`, `0003`, `0061` (kiribath with chili sambol; 0003 and 0061 are the same photo in two crops); `idli_0047` (vegetable idli) |

At most about 5 of 1,357 images (0.4%) are label problems, which cannot explain the 20 errors of the best model. Nothing was relabelled, because that would invalidate every result.

**Grad-CAM (fold-0 MobileNetV3 partial, 9 held-out images):** for kottu, idli and the pittu rolls the heat sits on the food (the blurred crowd behind the kottu is ignored). The dosa image spreads attention over the plate rim and corners, and the hoppers image over the whole texture; nine images cannot prove a shortcut, but it is noted. The two misclassified images had confidences 0.41 and 0.66.

## 11. The final model and the predictor

**Final model (`train_final`):** MobileNetV3-Large, partial fine-tuning, trained on **all 1,357 images** with the settings frozen by the cross-validation (25 epochs, head and backbone LR 1e-3, label smoothing 0.1, bf16). It trains for about 4 minutes and writes `models/mobilenet_v3_large_partial/model.pt` (about 17 MB) and `config.json` (settings, the 9 class names in order, final training loss and accuracy). The `.gitignore` has `*.pt`, so an exception `!models/**/model.pt` was added and the model is committed (the app needs it).

**How each image was used:**

| Stage | Trained on | Evaluated on |
|---|---|---|
| Cross-validation (every model) | the other 4 folds (about 1,085 images) | the held-out fold (about 272 images) |
| Final model | all 1,357 images | nothing (its accuracy on dataset photos is meaningless) |

The cross-validation score is slightly optimistic: the learning rates, the best configuration and the app model were chosen on the same folds.

**Predictor (`src/predict.py`, class `FoodPredictor`):**

```
photo (path or PIL image)
  -> EXIF rotation applied, converted to RGB
  -> food_data.eval_tf() (squash to 256, centre crop 224, ImageNet normalisation)
  -> MobileNetV3-L -> softmax
  -> top 3: index, name, lookup_name, display_name, probability
  -> sure = top-1 probability >= threshold (default 0.6); answer = top-1 or None
```

`lookup_name` and `display_name` come from `data/meta/class_map.csv` (folder label to lookup name, for example `paratha` to `Parata`). A sanity check on 24 dataset images gave 24 of 24 correct (expected: the model trained on them), which proves the class order and the preprocessing are wired correctly.

**The "not sure" threshold** was derived from the out-of-fold predictions of the cross-validation models (MobileNetV3 partial):

| Threshold | Answered | Accuracy on answered | Errors left (of 20) | Correct answers withheld | Natural pittu withheld |
|---|---|---|---|---|---|
| 0.5 | 98.4% | 99.3% | 10 | 12 | 19% |
| **0.6** | 96.8% | 99.5% | 6 | 30 | 25% |
| 0.7 | 94.5% | 99.8% | 3 | 57 | 31% |
| 0.8 | 89.6% | 99.8% | 3 | 124 | not computed |

0.6 was fixed as the default (a balance between flagging errors and withholding correct answers). The final model is calibrated slightly differently, so this is an estimate.

## 12. Independent photo test

The cross-validation cannot show how the model behaves on photos from elsewhere, so a small set of new photos was collected (by a teammate) from Google Images searches. The images are copyrighted, the licence was not verified, and they are used only for internal evaluation, kept out of git (`data/photo_test/`).

**Cleaning of the test set** (`notebooks/try_model.ipynb`, cells 3 and 4):

- 250 files in 10 folders (9 classes and `other`). The folder `parata` was renamed `paratha` (a mismatch would have dropped 25 photos silently); 2 `.avif` files needed explicit handling.
- 6 byte-identical duplicates moved out; then a duplicate check with the same ResNet-50 embeddings as stage 2 flagged every photo with similarity >= 0.80 to a dataset image. **64 of 222 in-scope photos (29%) were near-copies of dataset images** (hoppers 14 of 26 and kottu 15 of 25 were the worst), which shows how much the Google searches overlapped with the dataset sources. They were moved out, not deleted.
- One test-vs-test pair (two pittu photos from one stock series, similarity 0.923) stayed in the set.
- Final: **158 in-scope photos** (dosa 22, hoppers 12, idli 23, kottu 10, milk_rice 19, paratha 18, pittu 21, rice 17, string_hoppers 16) and **22 out-of-scope photos** (`other`: other foods, plates, animals, scenery).
- The evaluation ran **once**, with the threshold fixed at 0.6; nothing was retuned afterwards.

**Results:**

| Measure | Result |
|---|---|
| Accuracy over all in-scope photos | **149 / 158 = 0.943** (95% Wilson interval 0.895 to 0.970) |
| Accuracy on the 8 classes other than pittu | 134 / 137 = 0.978 (interval 0.938 to 0.993) |
| Accuracy on pittu | 15 / 21 = 0.714 (interval 0.50 to 0.86) |
| Answered at 0.6 | 148 photos, 0.966 correct (143 of 148) |
| Withheld as "not sure" | 10 (4 were wrong, 6 would have been right; 7 of them pittu) |
| Out-of-scope photos correctly withheld | **14 of 22** |

Correct per class: dosa 22/22, hoppers 12/12, idli 23/23, kottu 9/10, milk_rice 18/19, paratha 18/18, **pittu 15/21**, rice 16/17, string_hoppers 16/16.

**The 9 mistakes:** 6 pittu (predicted idli, milk_rice or hoppers; three come from one stock series of the same puttu setup, so they are correlated), 1 milk_rice (predicted hoppers, 0.71), 1 rice (predicted string_hoppers, 0.81, a fluffy plain rice that looks stringy), 1 kottu (predicted paratha, 0.43). The "kottu" photo looks like a salad-like dome and is probably a wrongly labelled test photo. Dropping one of the twin pittu photos would give 0.949.

**Out-of-scope photos:** the model has no "none of these" class, so it always picks one of the nine. It answered 8 of 22 `other` photos with confidence 0.64 to 0.91: a toast sandwich as dosa (0.91), an empty wooden plate as dosa (0.90), a plate of flowers as rice (0.89), a cat on a dinner table as dosa (0.85), an ornamental plate as rice (0.84), a biryani-like dish as kottu (0.79), mangoes as idli (0.65), a small animal on a wall as dosa (0.64). These confidences are as high as many correct pittu answers, so no threshold separates them.

**Threshold sensitivity (reporting only, not used for tuning):**

| Threshold | Answered | Accuracy on answered | Wrong answers | Correct answers withheld | `other` wrongly accepted |
|---|---|---|---|---|---|
| 0.5 | 150 | 0.960 | 6 | 5 | 9 |
| **0.6** | 148 | 0.966 | 5 | 6 | 8 |
| 0.7 | 142 | 0.972 | 4 | 11 | 6 |
| 0.8 | 128 | 0.992 | 1 | 22 | 5 |
| 0.9 | 85 | 1.000 | 0 | 64 | 2 |

**Reading:** the result matches the cross-validation for eight of the nine classes; the shortfall is pittu in the recipe-style presentations (curry, egg roast, banana) that are rare in the training data, which was already the known weak class. The model was **not retrained**: the weakness is a data gap rather than a tuning problem, the test photos are now spent, and a retrain would change every number in the report.

## 13. Known limitations

1. **Pittu in unfamiliar presentations** is the main error source (recall 0.71 on the independent photos, 0.78 for natural-looking pittu in the cross-validation). More natural pittu photos would help most.
2. **No locked test set.** Hyperparameters, the best configuration and the app model were chosen on the shared folds, so the cross-validation scores are slightly optimistic. The independent photo test is small and its per-class numbers are only indicative.
3. **The photo test set** comes from Google Images (licence not verified), is mostly clean stock or recipe-blog style (friendlier than phone photos), lost 64 photos to dataset overlap, kept one correlated twin pair and contains at least one probable label error.
4. **No "none of these" class.** Out-of-scope images (plates, other foods, scenery) are answered confidently as one of the nine; the 0.6 threshold caught 14 of 22. A non-food or "other" class would be the real fix (future work).
5. **Partial vs full** and MobileNetV3's learning rates were not tuned separately; only two learning rates per setting were tried on fold 0, and the higher one won every time.
6. **The scratch CNN** was iterated once (v1 to v2) on fold 0 and still underfits; it is a comparison baseline, not an optimised model.
7. **Paratha scope**: the class mixes layered parotta and stuffed paratha, while the nutrition lookup describes layered parotta.
8. Speed numbers depend on the laptop CPU, and run-to-run results differ by 1 to 2 images (GPU non-determinism).
9. The stage-2 limitations still apply (kottu burst, large rice groups, watermarks, near-duplicate pairs below 0.80).

## 14. Issues met and fixed

- First PyTorch install was the CPU build; replaced by the CUDA 12.6 build.
- Stage-2 `master.csv` rebuilt by B-1 lacked the `path` column until B-2 was rerun (the loader needs it); now documented as "B-1 and B-2 always together".
- The scratch CNN v2 branch was first inserted into the regime chain of `build_model` instead of the model chain, giving "unknown model scratch_cnn_v2"; moved to the correct place.
- Workers on Windows: 4 workers cut the epoch time from about 40 s to about 14 s but add about 2 minutes of start-up per run.
- The test folder was named `parata`, and 2 files were `.avif`; both would have silently changed the evaluation, so the preparation cell now validates folder names and handles unreadable files.
- `.gitignore` ignored `*.pt`; an exception for the final model was added.

## 15. What was created

```
src/
  food_data.py                      loader, transforms, sampler (stage 2)
  train.py                          model builder, ScratchCNN, train_one, train_final
  predict.py                        FoodPredictor (top 3, confidence, not-sure)
models/mobilenet_v3_large_partial/
  model.pt, config.json             the final model (about 17 MB) and how it was made
results/
  <model>_<regime>/fold0..4/        oof.csv, history.json, config.json (7 configurations)
  pilot/                            fold-0 learning-rate pilots (pretrained and scratch)
  summary_models.csv, summary_efficiency.csv, hard_images.csv, photo_test_results.csv
reports/figures/
  per_class_recall.png, confusion_best_vs_scratch.png, learning_curves.png,
  hard_images.png, gradcam_fold0.png
notebooks/
  exp2_pilot.ipynb                  harness tests and the fold-0 pilots
  exp3_5fold.ipynb                  the 5-fold runs and the summary table
  exp4_analysis.ipynb               tables, figures, hard images, speed, Grad-CAM, final model
  try_model.ipynb                   predictor test and the independent photo evaluation
environment.yml, requirements.txt   environment (torch installed separately)
data/photo_test/, data/photo_test_removed/   independent photos (not in git)
```

## 16. Reproducing

Kernel `food-cnn`, GPU environment as in section 2. The stage-2 data and `splits.csv` must be in place (the folds are frozen; the tag `splits-v2` marks them).

1. `exp2_pilot.ipynb`: plumbing checks and the fold-0 pilots (results go to `results/pilot/`).
2. `exp3_5fold.ipynb`: the 5-fold loops (each loop skips finished runs, so it resumes after a crash), then the summary cell.
3. `exp4_analysis.ipynb`: tables and figures, then the fold-0 model with saved weights for Grad-CAM, then `train_final` for the app model.
4. `try_model.ipynb`: predictor test and the independent photo evaluation (needs `data/photo_test/` from Drive).

Total GPU time on the RTX 2050: about 3 hours for all 5-fold runs, about 4 minutes for the final model. After any edit to `src/train.py`, reload it with `importlib.reload(tr)` or restart the kernel.

## 17. Next stage: Stage 4, frontend app

**Goal:** a working system for the demonstration. A user uploads or takes a photo, the model names the dish (one of the 9 classes, or "not sure"), and the app shows the ingredients, the recipe and approximate nutrition. The demonstration must show 10 prepared images (one per class plus one out-of-scope image) classified correctly, and the app must keep working on arbitrary images. The report compares models; the app only has to work reliably.

**Data flow:**

```
photo (upload or camera)
  -> FoodPredictor (src/predict.py)               top 3 + confidence
  -> confidence band                              sure / probably / not sure
  -> class_map.csv: lookup_name
  -> data/food_info/data/food_lookup.csv          ingredients, steps, serving, nutrition
  -> result card
```

**Inputs already available:**

| Item | Where | Notes |
|---|---|---|
| Model | `models/mobilenet_v3_large_partial/model.pt` | about 17 MB, CPU inference about 22 ms |
| Predictor | `src/predict.py` | returns top 3 with `name`, `lookup_name`, `display_name`, `prob`, plus `sure` and `answer` |
| Lookup table | `data/food_info/data/food_lookup.csv` | 9 rows; columns class_name, display_name, ingredients, steps, serving_description, serving_g, kcal, protein_g, carbs_g, fat_g, fiber_g, source, status; nutrition is per 100 g of the cooked reference dish |
| Name mapping | `data/meta/class_map.csv` | folder label to lookup name (`paratha` to `Parata`) and `status` (reported or estimated) |
| Credits | `data/food_info/explanations/` | nutrition methodology, recipe notes, source credits |

**Planned design:**

- **Technology:** one Streamlit file, `app/app.py`, run with `streamlit run app/app.py`. It works offline. The model is loaded once (cached). Extra dependency: `streamlit` (an `requirements-app.txt` or one line in `requirements.txt`).
- **Input:** file upload and camera input; non-image files and unreadable images give a friendly message instead of an error.
- **Prediction view:** the photo, the top 3 as bars with probabilities, and a confidence band: **sure** at 0.8 or more, **probably** from 0.6 to 0.8, **not sure** below 0.6 ("this may not be one of the nine dishes, try another photo"). The band is a presentation of the same 0.6 threshold; it does not retune the model.
- **Result card:** display name, a serving description, calories, protein, carbs, fat and fibre per 100 g (and per serving where `serving_g` is given), the ingredients and the steps. Nutrition is always labelled **approximate**; dishes whose status is "estimated" (dosa, idli, kottu, paratha in `class_map.csv`) are flagged as such.
- **Demo helper:** a gallery of example images that loads them with one click.
- **Folder layout:** `app/app.py`, `app/examples/` (the demo images), `requirements-app.txt` or `requirements.txt`.

**Acceptance criteria:**

1. Starts with one command on a machine that has the repository, the environment and `model.pt`; no internet needed.
2. A prediction appears in under 1 second on the laptop CPU; the first load takes a few seconds.
3. All 10 demo images (9 classes and 1 out-of-scope) give the intended result, checked a few days before and again on the presentation machine.
4. Phone photos with an EXIF rotation display and predict correctly.
5. "Not sure" appears for low-confidence images and the top 3 are always shown.
6. The nutrition card shows the right dish for every class (the lookup name join, including `paratha` to `Parata`).

**Demo plan:**

- Keep a `demo/` set of 10 clear, typical images, one per class (named by class) plus one out-of-scope image that the model withholds (for example scenery, not an empty plate or a sandwich, which the model answers as dosa).
- For pittu use a classic photo (white cylinders, banana leaf). Several such photos were classified correctly in the independent test.
- Run the whole set through the predictor in advance and keep a backup copy of the exact files. Choosing images that are known to work is fine, as long as the report does not present demo results as accuracy.

**Risks and open points:**

- Pittu is the weakest class, and out-of-scope images can be answered confidently as dosa or rice (section 12). The demo set and the "not sure" band are the mitigation; a non-food class is future work.
- Paratha scope (layered parotta vs stuffed paratha) must be decided or stated in the app text.
- Nutrition values are approximate and partly estimated; the text must say so.
- Streamlit and the model must be tested on the presentation laptop (Python environment, weights file, no internet).

**Work split:** the teammate builds the interface against the predictor, and the project lead integrates the model, the lookup table and the demo set. Target: a working app by about Dec 20, then slides, demo rehearsal and the clean submission notebook, with the submission on Jan 5.