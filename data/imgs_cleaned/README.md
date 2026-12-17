# Cleaned Image Data

This folder holds the **cleaned** food images used to train and evaluate the classifier (1,371 images, 9 classes). It is produced from `data/imgs_raw/` and the phase 2 additions by `notebooks/cleaning_duplicates.ipynb` (Cells 1-5). The images are **not committed to GitHub** because of their size (see `.gitignore`). Download them as described in the root README (Setup, step 6), or regenerate them from the raw data (see `data/imgs_raw/README.md`).

> Do not edit or add images here by hand. Cell 5 rebuilds the class folders from scratch on every run, so manual changes will be lost. To add or remove images, change `imgs_raw/` and rerun the notebook.

## Structure

```
data/imgs_cleaned/
├─ dosa/
├─ hoppers/
├─ idli/
├─ kottu/
├─ milk_rice/
├─ paratha/
├─ pittu/
├─ rice/
├─ string_hoppers/
└─ README.md
```

One folder = one class label, using lowercase names (the food info table calls `paratha` "Parata"; see `data/food_info/README.md`). Files are renamed `<class>_<number>.jpg` (e.g. `dosa_0001.jpg`). **The numbering changes whenever the notebook is rerun**, so never hard-code filenames. Use `logs/dedup/manifest.csv` to trace any file back to its original.

## Contents (after phase 2)

| Class | Phase 1 | Phase 2 | Total | Dataset No. |
|---|---|---|---|---|
| dosa | 49 | +132 | 181 | 2, 4, 10 |
| hoppers | 156 | - | 156 | 1, 3, 9 |
| idli | 50 | +36 | 86 | 4, 10 |
| kottu | 31 | +35 | 66 | 1, Google Images |
| milk_rice | 143 | - | 143 | 1, 3, 9 |
| paratha | 114 | - | 114 | 6 |
| pittu | 249 | - | 249 | 1, 7 |
| rice | 293 | - | 293 | 5, 8 |
| string_hoppers | 83 | - | 83 | 1, 9 |
| **Total** | **1,168** | **+203** | **1,371** | |

Dataset numbers refer to the root README (Credits, Table 1). Vada was removed from the project, so there are 9 classes. Preprocessing later removes 14 more unusable images and repairs the rest, which gives the 1,357 images in `data/imgs_prepared/`.

## What was done

1. Every image was scanned for corruption and tiny size (under 100 px): none were found.
2. In phase 1, exact and near-duplicates (copies that differ in resize, crop, rotation, flip or brightness, including Roboflow-augmented versions) were grouped across all sources. One image was kept per group, and **1,497 duplicates were removed** (`logs/dedup/removed_log.csv`). The phase 2 images went through the same script.
3. Images were converted to RGB JPEG (quality 95), with phone rotation tags applied so orientation is upright.
4. A looser audit pass over this folder found 36 groups (78 images) of possible leftover copies, mostly pairs. They are kept and share a group ID, so the cross-validation folds keep them together.

## Related files

| File | Purpose |
|---|---|
| `logs/dedup/manifest.csv` | each cleaned file with its class, source, group ID and original path |
| `logs/dedup/removed_log.csv` | every removed image and the reason |
| `logs/dedup/dup_groups.csv` | duplicate groups and the keep/drop decisions |

## Known limitations

- **The counts are unique photos, but diversity is uneven.** Roughly 40% of `rice` comes from three phone-photo sessions of the same bowl and plate setup. These photos are kept together in one fold, not capped.
- **Small classes:** kottu (66), string_hoppers (83) and idli (86) have the fewest unique photos.
- Near-duplicate photos of the same dish (burst shots, different crops) can remain. Group IDs keep them on the same side of every train/test split.
- Some classes use a specific variant (for example, `pittu` includes Kerala-style puttu, and `paratha` includes layered and stuffed types that may differ from Sri Lankan parotta).
- Images come from public datasets and web sources used for educational purposes only. Attribution is in the root README (Credits).