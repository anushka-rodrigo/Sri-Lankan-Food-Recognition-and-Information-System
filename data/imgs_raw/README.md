# Raw Image Data

This folder holds the collected food images before cleaning. The images are **not committed to GitHub** because of their size (see `.gitignore`). Download them as described in the root README (Setup, step 6) and extract so the layout matches below.

> Rule: scripts never edit, rename or delete anything here. Cleaning writes copies to `data/imgs_cleaned/`. Obviously wrong images (for example naan in the Parata set) were removed by hand during collection.

## Structure

```
data/imgs_raw/
├─ Dosa/
├─ Hoppers/
├─ Idli/
├─ Kottu/
├─ Milk Rice/
├─ Parata/
├─ Pittu/
├─ Rice/
└─ String Hoppers/
```

One folder = one class. Folder names map to the lowercase labels used in the cleaned images and the code:

| Folder | Class label | Notes |
|---|---|---|
| Dosa | dosa | Thosai |
| Hoppers | hoppers | Appa |
| Idli | idli | |
| Kottu | kottu | Some images downloaded manually from web search |
| Milk Rice | milk_rice | Kiribath |
| Parata | paratha | The food info table calls it `Parata` |
| Pittu | pittu | |
| Rice | rice | Plain rice and rice-and-curry images in one class |
| String Hoppers | string_hoppers | Indiappa |

## Contents (phase 1 collection)

| Class | Initial collection | Before duplicate removal | Dataset No. |
|---|---|---|---|
| Dosa | 347 | 337 | 2, 4 |
| Hoppers | 163 | 281 | 1, 3, 9 |
| Idli | 347 | 347 | 4 |
| Kottu | 83 | 169 | 1 |
| Milk rice | 136 | 258 | 1, 3, 9 |
| Parata | 246 | 123 | 6 |
| Pittu | 364 | 359 | 1, 7 |
| Rice | 724 | 633 | 5, 8 |
| String hoppers | 59 | 158 | 1, 9 |
| **Total** | **2,469** | **2,665** | |

The dataset numbers refer to Table 1 (Image sources) in the root README. Phase 2 added Idli and Dosa images from dataset 10 and 41 manually downloaded Kottu images. The counts drop after cleaning (see `data/imgs_cleaned/README.md`).

## Known issues (handled later in preprocessing)

- Class imbalance (some classes far larger than others).
- Near-duplicate images (rotations, angles, lighting variants of the same photo) in some classes. They must stay together in one cross-validation fold.
- Some images contain several dishes, watermarks or low quality.
- Mixed sources, so image style and resolution vary.

## Licence and attribution

Images come from public datasets and web sources (credited in the root README, Credits section) and are used for **educational purposes only** (University of Sri Jayewardenepura, Faculty of Computing, Deep Learning mini project). Credit the original dataset authors. Do not redistribute outside the project group.