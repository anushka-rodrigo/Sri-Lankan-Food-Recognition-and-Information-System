# Sri Lankan Food Recognition and Information System

A deep learning mini project (CCS 3572 | CSE 3582 – Deep Learning, Faculty of Computing, USJ). A user uploads or takes a photo of a Sri Lankan food, a CNN identifies it, and the system shows the food's **ingredients, a recipe and approximate nutrition information**.

## Classes (9)

Dosa · Hoppers · Idli · Kottu · Milk Rice · Parata · Pittu · Rice · String Hoppers

## How it works

```
photo → resize/normalize → CNN → class probabilities → top prediction → look up food info → show result
```

- **Model:** PyTorch / torchvision. Pretrained EfficientNet-B0 and ResNet-50 (MobileNetV3 as the lightweight option) are compared as frozen feature extractors and with partial and full fine-tuning, against a CNN trained from scratch.
- **Food info:** ingredients, recipe and nutrition come from a curated metadata table (`data/food_info/data/food_lookup.csv`). The CNN only predicts the class. The information is looked up by the exact class name. See the [label mapping](data/food_info/README.md) if the model uses the cleaned notebook folder names.

## Project structure

```
Sri-Lankan-Food-Recognition-and-Information-System/
├─ data/
│  ├─ imgs_raw/        original images (not in GitHub, see data/imgs_raw/README.md)
│  ├─ imgs_cleaned/    cleaned images (not in GitHub, see data/imgs_cleaned/README.md)
│  ├─ imgs_prepared/   images after preprocessing (not in GitHub, shared via Drive)
│  ├─ meta/            tables: master, folds (splits), near-duplicate groups, class map, normalisation stats
│  └─ food_info/       food metadata: ingredients, recipes, nutrition (in GitHub)
├─ docs/           stage notes (data preparation, training)
├─ notebooks/      cleaning, preprocessing, experiments, smoke test
├─ src/            food_data.py (input pipeline), train.py (training)
├─ results/        experiment outputs (predictions, training curves)
├─ models/         saved model weights (if small)
├─ reports/        report, figures, slides
├─ environment.yml, requirements.txt
└─ README.md
```

## Setup

1. `git clone <repo-url>` and `cd Sri-Lankan-Food-Recognition-and-Information-System`
2. `conda env create -f environment.yml` then `conda activate food-cnn`
3. Install PyTorch for your hardware (see pytorch.org). NVIDIA GPU example:
   `python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`
   No GPU: `python -m pip install torch torchvision`
4. `python -m pip install -r requirements.txt`
5. `python -m ipykernel install --user --name food-cnn --display-name "Python (food-cnn)"`
6. Download the image data from [Google Drive](https://drive.google.com/drive/folders/18xDMgk56pX5oobheveSBUhFrN6Io2MMO?usp=sharing) and extract the contents into the `data/` directory.
7. Run `notebooks/smokeTest.ipynb` (the same code is below) to check that the data and the environment work.

```python
import sys
from pathlib import Path
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "food_data.py").exists())
sys.path.insert(0, str(root / "src"))

import food_data as fd
t = fd.load_table()
print(len(t), t["label"].nunique())            # expect 1357 9
tr, va = fd.fold_split(t, 0)
x, y = next(iter(fd.train_loader(tr, fd.train_tf(), batch_size=32)))
print(x.shape)                                 # expect torch.Size([32, 3, 224, 224])
```

## Pipeline

1. Collect and clean images (duplicates, wrong labels, low quality)
2. Group near-duplicate photos (same class, similarity >= 0.80) and build a grouped, stratified 5-fold split (no leakage)
3. Preprocess: resize, normalize, augment (training only)
4. Fine-tune pretrained models (frozen, partial, full) and compare them with a CNN trained from scratch
5. Evaluate with 5-fold cross-validation: macro-F1, per-class metrics, confusion matrix
6. Connect predictions to food information

## Limitations

- One dominant dish per photo is assumed.
- Nutrition values are approximate: they come from published reference profiles and recipe estimates. The Rice lookup shows plain cooked rice nutrition.
- Metadata describes one reference variant per food, not every regional variation.
- There is no locked test set: scores are 5-fold cross-validation scores on shared folds.
- Natural-looking pittu is only 32 images; most pittu photos have an over-sharpened look.

## Team

| Name | Index No. | Reg. No. | Department |
|---|---|---| --- |
| M.A.O. Rodrigo | FC221019 | FC115278 | CS |
| M.M.F. Ramla | FC221030 | FC115304 | CS |
| Y.R.N. Sanjaya | FC221050 | FC116340 | CS |
| M.D.S.H. Edirisinghe | FC221012 | FC115262 | CS |

## Credits

Image datasets are listed below. Recipe and nutrition metadata sources are listed in `data/food_info/README.md`.

**Table 1: Image sources**

| Dataset No. | Food | Source |
|---|---|---|
| 1 | Hoppers, Milk rice, String hoppers, Pittu, Kottu | [universe.roboflow.com/sri-lankan-dishes-q6msg/food-detect-ulvtq](https://universe.roboflow.com/sri-lankan-dishes-q6msg/food-detect-ulvtq) |
| 2 | Dosa | [universe.roboflow.com/food-15dxz/breakfast-bw9zz](https://universe.roboflow.com/food-15dxz/breakfast-bw9zz) |
| 3 | Hoppers, Milk rice | [universe.roboflow.com/sri-lankan-dishes/food_detetct2](https://universe.roboflow.com/sri-lankan-dishes/food_detetct2) |
| 4 | Idli, Dosa | [universe.roboflow.com/arca-ai/foodlens_v2_dataset_detection](https://universe.roboflow.com/arca-ai/foodlens_v2_dataset_detection) |
| 5 | Rice (plain) | [universe.roboflow.com/lanz-linag/rice-detection-xgv0k/dataset/7](https://universe.roboflow.com/lanz-linag/rice-detection-xgv0k/dataset/7) |
| 6 | Parata | [universe.roboflow.com/rafiathescorpian-gmail-com/paratha-vpun9/dataset/1](https://universe.roboflow.com/rafiathescorpian-gmail-com/paratha-vpun9/dataset/1) |
| 7 | Pittu | [universe.roboflow.com/foodmodel/breakfast_kerala/dataset/3](https://universe.roboflow.com/foodmodel/breakfast_kerala/dataset/3) |
| 8 | Rice and curry | [universe.roboflow.com/s-ayesha-dissanayaka/meal-recog-segment2/dataset/2](https://universe.roboflow.com/s-ayesha-dissanayaka/meal-recog-segment2/dataset/2) |
| 9 | Hoppers, String hoppers, Milk rice | [universe.roboflow.com/calorieesimate/srilankanfoods/dataset/1](https://universe.roboflow.com/calorieesimate/srilankanfoods/dataset/1) |
| 10 | Idli, Dosa (phase 2) | [universe.roboflow.com/college-fdisg/food-image-assessment-mini](https://universe.roboflow.com/college-fdisg/food-image-assessment-mini) |
| - | Kottu (phase 2) | Google Images (downloaded manually) |