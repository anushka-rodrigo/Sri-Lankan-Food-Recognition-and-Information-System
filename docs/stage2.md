# Stage 2: Data preprocessing

Sri Lankan Food Recognition and Information System, Deep Learning mini project (CCS 3572 / CSE 3582, Faculty of Computing, USJ).
Last updated: 2026-11-29. Previous stage: `docs/stage1.md` (data collection and duplicate removal).

## 1. Summary

Stage 1 ended with 1,371 cleaned images (from 2,665 raw, per `stage1.md`). Stage 2 turned them into a model-ready dataset:

- audited image quality and checked whether the class could be guessed from file size or style alone,
- reviewed every image by eye and removed only 14 unusable ones (1 relabelled),
- repaired two data artefacts (letterbox bars, black cutout boxes) without touching the cleaned originals,
- grouped near-duplicate photos so they can never sit on both sides of a split,
- built a grouped, stratified 5-fold split,
- built the input pipeline (resize, normalisation, training-only augmentation, imbalance handling),
- validated the result with a frozen ResNet-50 baseline.

**Final dataset: 1,357 images, 9 classes, 1,082 independent photo groups.**

| Class | Images | Independent groups | Note |
|---|---|---|---|
| dosa | 176 | 164 | 1 image relabelled in (`dosa_0105` is idli) |
| hoppers | 156 | 118 | many square/letterbox twins of the same photo |
| idli | 85 | 84 | |
| kottu | 66 | 59 | smallest class |
| milk_rice | 143 | 108 | many twins, as hoppers |
| paratha | 114 | 101 | mixes layered parotta and stuffed Indian paratha |
| pittu | 246 | 209 | 214 images have an HDR / over-sharpened look |
| rice | 288 | 161 | 114 images come from 3 home photo sessions |
| string_hoppers | 83 | 78 | |

## 2. Environment

- Conda environment **`food-cnn`**, Python **3.11.18**. All notebooks run in the VS Code Jupyter extension with the kernel named `food-cnn`.
- Other environments on the machine: `base`, `datasci` (not used for this project).
- Activate: `conda activate food-cnn`.

Libraries used in the stage-2 notebooks (all installed into `food-cnn`):

| Library | Used for | Install |
|---|---|---|
| numpy, pandas | tables, arrays | already present |
| Pillow (PIL) | reading, cropping, resizing, saving images | already present |
| tqdm | progress bars | already present |
| matplotlib | confusion matrix and plots | `pip install matplotlib` |
| scikit-learn | metadata leak test, `StratifiedGroupKFold`, logistic regression | `pip install scikit-learn` |
| scipy | connected-component labelling for black-box detection (comes with scikit-learn) | automatic |
| opencv-python-headless | `cv2.inpaint` to remove black cutout boxes | `pip install opencv-python-headless` |
| torch, torchvision | ResNet-50 embeddings, loader, transforms (CPU build so far) | `pip install torch torchvision` |

Notes:

- **GPU:** the installed PyTorch is the CPU build (`device: cpu`). For the RTX 2050, reinstall a CUDA build from the selector at pytorch.org (`pip uninstall -y torch torchvision`, then the `--index-url https://download.pytorch.org/whl/cuXXX` command), restart kernels, and check `torch.cuda.is_available()`.
- **Windows OpenMP clash:** the first cell of the torch notebooks sets `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"`. The A3 similarity step crashed the kernel when torch and a large numpy matrix product shared a session, so A3 saves the embeddings and reloads them without importing torch.
- The earlier cleaning notebooks (`cleaning_duplicates_v1/v2`, `audit_duplicates`) have their own imports in their first cells.
- To record exact versions for the report: `pip list --format=freeze > requirements.txt` and `conda env export --from-history > environment.yml`.

## 3. What was created

```
data/
  imgs_cleaned/            frozen input, 1,371 images (never rerun the cleaning notebooks: they renumber files)
  imgs_prepared/<class>/   final 1,357 images, rebuilt by the B-2 cell (derived, git-ignored)
  meta/
    class_map.csv, classes.json     class index <-> folder <-> food_lookup name
    review.csv                      visual-review decisions (14 drop, 1 relabel, 6 notes)
    near_dup_groups.csv             duplicate-family group per image
    letterbox.csv, black_boxes.csv  crop boxes and black-box locations
    master.csv                      one row per image (class, group, session, flags, sizes, paths)
    splits.csv                      fold 0-4 per image
    norm_stats.json                 per-fold mean/std for the from-scratch CNN
    oof_frozen_resnet50.csv         out-of-fold predictions of the baseline
    emb_*.npy, emb_*_files.json     ResNet-50 embeddings (large, git-ignored)
logs/preprocess_a1 ... preprocess_d, exp1/   sheets, plots and tables (git-ignored)
notebooks/
  preprocess_a1_technical_audit.ipynb
  preprocess_a2_visual_review.ipynb
  preprocess_a3_near_duplicates.ipynb
  preprocess_b_master_table.ipynb          B-1 master table, B-2 build imgs_prepared
  preprocess_c_split.ipynb
  preprocess_d_pipeline.ipynb              D-1 policy preview + weights, D-2 sanity checks
  exp1_embeddings.ipynb, exp1_frozen_baseline.ipynb
src/food_data.py           loader, transforms, sampler, normalisation stats
```

## 4. Pipeline, step by step

| Step | What was done | Key result |
|---|---|---|
| **A1 technical audit** | Measured size, aspect, brightness, contrast, blur, borders, chroma for every image; contact sheets of flagged ones; tested whether metadata alone predicts the class | 0 unreadable, 0 exact duplicates, smallest side 240 px; 102 flagged, almost all harmless |
| **A1b artefacts** | Detected black cutout boxes and letterbox bars | 31 images with black boxes (26 in `rice_0252`-`0288`); 75 images with bars (hoppers 32, milk_rice 31) |
| **A2 visual review** | Looked at all 33 contact sheets (48 images each) | 14 drops (4 dosa, 2 idli, 3 pittu, 5 rice), 1 relabel, 6 notes; dropping kept to the minimum |
| **A3 near-duplicates** | ResNet-50 (ImageNet) embeddings, cosine similarity with a flipped view, connected components at 0.86 | 412 images sit in a group of 2+; largest groups 49 (rice sessions) |
| **B-1 master table** | Merged all tables; merged the red tray and red bowl groups into one session | 3 rice sessions (16, 49, 49 images); `style = processed` for `pittu_0033` onward (214 of 246) |
| **B-2 build** | Applied drops/relabel, inpainted black boxes (plus one manual mask for `rice_0280`), cropped letterbox bars, capped the long side at 1,024 px | `imgs_prepared`: 1,357 images, 75 cropped, 31 inpainted, 7 downscaled |
| **C split** | `StratifiedGroupKFold`, 5 folds, grouped by `group_id`, best of 300 shuffles (seed 0) | folds of 272/272/271/271/271; no group or identical file straddles folds; no locked test set |
| **D input pipeline** | Resize policy, normalisation, augmentation, sampler | see section 4.1 |
| **E-1 baseline** | Frozen ResNet-50 + logistic regression on the 5 folds | macro-F1 0.928 (section 5) |

### Main findings along the way

- **Shortcut risk in the metadata.** File size, aspect and sharpness alone predicted the class at 0.579 balanced accuracy (chance 0.111); size and shape alone gave 0.407. Paratha images are almost all 432x432, pittu all 704 or 640. The fixed resize removes the size part; augmentation and grouped splits handle the rest.
- **Pittu style.** From `pittu_0033` on, images are HDR-looking and over-sharpened (blur score about 2,000 vs about 800 for natural ones and 664 for other classes). Natural pittu is only 32 images.
- **Duplicate families.** The old hoppers and milk_rice sets contain most photos twice (a stretched square copy and a letterboxed copy); the NEW sets contain zoomed or rotated copies. Rice is dominated by three home sessions (floral plate, SANYO plate, red tray/bowl).
- **Artefacts.** Black cutout boxes (rice block), letterbox bars (old hoppers and milk_rice), black rotation corners (NEW sets), checkerboard "transparent" backgrounds (a few images), stock-site watermarks (many kottu, paratha, pittu images).

### 4.1 Input pipeline (`src/food_data.py`)

- **Resize policy:** squash the whole image to 256x256, then centre crop 224 (evaluation) or random crop (training). Rejected: centre crop alone (cuts the hopper rim and the plate on wide images) and padding (grey bars would give away hoppers, milk_rice and kottu, 117 of the 128 wide images).
- **Training augmentation (training images only):** random resized crop (scale 0.5-1.0, ratio 0.8-1.25), horizontal flip, rotation up to 15 degrees with black fill, colour jitter (0.25 brightness/contrast/saturation, hue 0.02), Gaussian blur on half the images (softens the pittu look), 5% grayscale, small random black boxes (`RandomErasing`, scale 0.005-0.03). Black corners and boxes are applied to every class so they carry no class signal.
- **Normalisation:** ImageNet mean/std (0.485, 0.456, 0.406 / 0.229, 0.224, 0.225) for the pretrained backbones. For the from-scratch CNN, per-fold statistics from training images only (fold 0: mean 0.587, 0.526, 0.431; std 0.272, 0.267, 0.290), saved in `norm_stats.json`.
- **Imbalance:** one mechanism, a weighted sampler with plain cross-entropy. Class share proportional to sqrt(class size); within a class, weight proportional to 1/sqrt(group size). Kottu is drawn about 1.6 times per image per epoch, rice about 0.75; the rice sessions are 28% of rice images but about 7% of rice draws.
- **Loader checks:** batches of shape (32, 3, 224, 224); validation batches have standard deviation about 1; about 0.33 s per batch of 32 on CPU with `workers=0`.

## 5. Baseline results (validation of the prepared data)

Frozen ResNet-50 embeddings + logistic regression (C=0.01), 5 grouped folds, out-of-fold predictions for all 1,357 images:

| Metric | Value |
|---|---|
| Accuracy | 0.931 |
| Macro-F1 | 0.928 |
| Weakest classes (F1) | milk_rice 0.878, idli 0.897, dosa 0.908 |
| Largest confusions | rice and milk_rice (9 + 5), idli to dosa (7), milk_rice to pittu (7) |

Slices:

| Slice | Recall |
|---|---|
| Natural pittu (32 images) | **0.72** |
| HDR-style pittu (214) | 0.99 |
| Rice photo sessions (114) | 1.00 |
| Other rice (174) | 0.89 |
| Wide images (128) | 0.945 (rest 0.929) |
| By source | 0.91-0.94 for every source |

Learning curve (macro-F1 at 25% / 50% / 75% / 100% of the training data): 0.853 / 0.894 / 0.909 / 0.928, still rising; milk_rice, hoppers and idli gain the most. The 12 most confident errors were all visually ambiguous images (white rice vs milk rice, natural pittu), not label errors.

## 6. Known limitations

1. **Pittu shortcut:** the model can use the HDR look. Report natural pittu separately; more natural photos would help most, then milk_rice and idli.
2. **CV may be optimistic:** zoomed or rotated variants with similarity below 0.86 can still sit in different folds. Planned check: regroup at 0.80, rebuild the splits and rerun the baseline.
3. **Home sessions:** rice looks easy partly because of three sessions; judge rice on the non-session images.
4. **Paratha scope:** the class mixes layered parotta and stuffed Indian paratha, while the nutrition lookup describes layered parotta.
5. **Watermarks:** shutterstock/alamy footers are handled only by random crop, not removed.
6. **No locked test set:** reported scores are cross-validation scores on shared folds, so keep hyperparameter tuning small.

## 7. Issues met and fixed

- A flag named `bright` overwrote the brightness column in the A1 notebook; renamed to `too_bright`, results re-checked.
- An automatic black-box scan inpainted 718 images (it matched ordinary dark areas); reverted, only the 31 detected images plus `rice_0280` are inpainted.
- Some boxes touching the image border or each other were missed by the first detector; fixed with a pixel-level mask.
- The A3 kernel crash (torch and numpy OpenMP clash on Windows); fixed by reloading saved embeddings in a session without torch.

## 8. Reproducing

Run in this order, kernel `food-cnn`: A1 (cells 1-8), A2, A3 (cells 1, 2b, 3, 4; cell 2 only once), B-1, B-2, C, D-1, D-2, then the E-1 and E-2 notebooks. Do not rerun the cleaning notebooks. Edit the decisions only in `review.csv` (A2) and rerun from B-1 onward. After any edit to `src/food_data.py`, reload it with `importlib.reload(fd)` or restart the kernel.

## 9. Next stage

Experiment 2: fine-tune MobileNetV3, EfficientNet-B0 and ResNet-50 (partial and full fine-tuning) plus a from-scratch CNN baseline, using the same 5 folds, with Macro-F1, per-class recall, confusion matrix, misclassified examples and Grad-CAM; then link predictions to `food_lookup.csv` for the app.