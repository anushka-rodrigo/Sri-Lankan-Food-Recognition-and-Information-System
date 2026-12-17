# Sri Lankan Food Recognition and Information System

A deep learning mini project (Group 02) for CCS 3572 / CSE 3582 – Deep Learning at the Faculty of Computing, University of Sri Jayewardenepura. Upload, paste, or take a photo of a Sri Lankan dish to see the model's ranked predictions, ingredients, a recipe, and estimated nutrition for a reference serving.

Built by M.A.O. Rodrigo, M.M.F. Ramla, Y.R.N. Sanjaya, and M.D.S.H. Edirisinghe. See the [team roster](#team-member-details) and [roles and contributions](#roles-and-contributions).

## Classes (9) and dataset

Dosa · Hoppers · Idli · Kottu · Milk Rice · Parata · Pittu · Rice · String Hoppers

The image dataset was built from ten Roboflow Universe datasets plus Google Images: 2,469 images collected, 1,371 after cleaning and removing duplicates, and **1,357 final images** after preprocessing. Vada was planned as a tenth class but dropped (no usable images and many varieties). Image counts at each stage are in `data/imgs_raw/README.md` (2,665 before duplicate removal) and `data/imgs_cleaned/README.md` (1,371 cleaned).

| Class | Images | Class | Images |
|---|---|---|---|
| Dosa | 176 | Parata | 114 |
| Hoppers | 156 | Pittu | 246 |
| Idli | 85 | Rice | 288 |
| Kottu | 66 | String hoppers | 83 |
| Milk rice | 143 | **Total** | **1,357** |

The classes are imbalanced (Rice 288, Kottu 66), so training uses a weighted sampler.

## How it works

```
photo → resize/normalize → CNN → class probabilities → top prediction → look up food info → show result
```

- **Model:** PyTorch / torchvision. Pretrained ResNet-50, EfficientNet-B0 and MobileNetV3-Large were each trained with partial and full fine-tuning (six setups) and compared with a frozen ResNet-50 baseline and a CNN trained from scratch. The final model is **MobileNetV3-Large with partial fine-tuning** (`models/mobilenet_v3_large_partial/model.pt`), retrained on all 1,357 images (25 epochs, learning rate 0.001). It is 16.3 MB and takes about 22 ms per image on a CPU.
- **Predictor:** `src/predict.py` (`FoodPredictor`) takes a photo and returns the top 3 classes with confidences and display names. If the top confidence is below **0.6**, the answer is "not sure". The threshold was chosen from the cross-validation (out-of-fold) predictions: at 0.6 the model answers 96.8% of photos with 99.5% accuracy.
- **Food info:** ingredients, recipe and nutrition come from a curated metadata table (`data/food_info/data/food_lookup.csv`), with nutrition values per 100 g of cooked food. The CNN only predicts the class, and the information is looked up by the exact class name. See the [label mapping](data/food_info/README.md) if the model uses the cleaned notebook folder names.
- **App:** `app/app.py` is a Streamlit app. It takes one or more photos (upload or phone camera), shows the predicted dish and its confidence, and shows the nutrition, ingredients and method. Below 0.6 it says "Not sure". See [app/README.md](app/README.md).

## Project structure

```
Sri-Lankan-Food-Recognition-and-Information-System/
├─ app/                Streamlit demo app (app.py, studio/ UI files and sample photos, README)
├─ data/
│  ├─ imgs_raw/        original images (not in GitHub, see data/imgs_raw/README.md)
│  ├─ imgs_cleaned/    cleaned images (not in GitHub, see data/imgs_cleaned/README.md)
│  ├─ imgs_prepared/   images after preprocessing (not in GitHub, shared via Drive)
│  ├─ meta/            tables: master, folds (splits), near-duplicate groups, class map, normalisation stats
│  ├─ photo_test/      independent test photos (not in GitHub, shared via Drive; only sources.csv is in GitHub)
│  └─ food_info/       food metadata: ingredients, recipes, nutrition (in GitHub)
├─ docs/               stage notes (data preparation, training, app UI)
├─ notebooks/          cleaning, preprocessing, experiments, smoke test
├─ src/                food_data.py (input pipeline), train.py (training), predict.py (inference)
├─ results/            experiment outputs (predictions, training curves, independent test results)
├─ models/             final MobileNetV3-Large weights (model.pt, in GitHub)
├─ reports/            report, figures, slides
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

### Run the app

Install and start the app as described in [app/README.md](app/README.md). It needs the model, `data/meta` and `data/food_info`; the training images are optional.

## Pipeline

1. Collect and clean images (duplicates, wrong labels, unusable images)
2. Group near-duplicate photos (same class, similarity >= 0.80) and build a grouped, stratified 5-fold split (no leakage)
3. Repair and preprocess: fill black squares, crop plain bars, resize, normalize, augment (training only)
4. Fine-tune pretrained models (partial and full) and compare them with a frozen ResNet-50 baseline and a CNN trained from scratch
5. Evaluate with 5-fold cross-validation: macro-F1, per-class metrics, confusion matrix
6. Choose the final model and the 0.6 "not sure" threshold from the cross-validation results, then retrain the final model on all 1,357 images
7. Connect predictions to food information
8. Check the final model once on an independent set of web photos (`data/photo_test`) that was not used for training or for choosing the threshold
9. Serve predictions and food information in the Streamlit app

## Results

**Cross-validation** (5 folds, out-of-fold predictions on all 1,357 images):

| Model and training type | Macro-F1 | Accuracy | File size | CPU time per image |
|---|---|---|---|---|
| **MobileNetV3-L, partial (final)** | **0.985** | **0.985** | 16.3 MB | 22 ms |
| ResNet-50, partial | 0.982 | 0.983 | 90.0 MB | 89 ms |
| EfficientNet-B0, full | 0.981 | 0.981 | 15.6 MB | 35 ms |
| EfficientNet-B0, partial | 0.981 | 0.983 | 15.6 MB | 35 ms |
| MobileNetV3-L, full | 0.980 | 0.980 | 16.3 MB | 22 ms |
| ResNet-50, full | 0.977 | 0.978 | 90.0 MB | 89 ms |
| Our CNN (from scratch) | 0.769 | 0.780 | 9.0 MB | 31 ms |
| Frozen ResNet-50 baseline | 0.943 | 0.944 | - | - |

The 95% intervals of the six pretrained setups overlap, so none can be called more accurate. MobileNetV3-Large was chosen because it is the smallest and fastest.

**Independent photo test.** 250 web photos were collected. After removing 6 duplicates and 64 near-copies of the training images, 180 remained: 158 of the nine dishes and 22 "other" (not one of the nine). The test was run once, without retraining. Per-photo results are in `results/photo_test_results.csv`.

| Check | Result |
|---|---|
| Top-1 accuracy on the nine dishes | 94.3% (149 / 158), 95% interval 89.5% to 97.0%, macro-F1 0.942 |
| Answered at the 0.6 threshold | 148 of 158 photos, 143 of them correct |
| Weakest class | Pittu, 71% (15 / 21); without Pittu, 97.8% (134 / 137) |
| "Other" photos withheld as "not sure" | 14 of 22 |
| "Other" photos given a food name | 8 of 22 (for example an empty wooden plate predicted as Dosa at 0.90) |

## Limitations

- One dominant dish per photo is assumed.
- The model knows only nine dishes and has no "not food" class, so it always ranks one of them first. The 0.6 threshold withholds most unrelated photos, but not all (see the independent photo test).
- There was no separate test set during cross-validation, and the learning rates and final model were chosen on the same folds. The 98.5% cross-validation score may therefore be slightly high. The 94.3% on new photos is probably closer to real use, but it rests on only 158 web photos, so performance on phone camera photos is less measured.
- Natural-looking Pittu is only 32 images (214 of the 246 Pittu photos look heavily edited). It is the weakest class, and more varied Pittu photos are needed.
- Some similar photos may still be spread across different folds, and many Rice images come from a few similar sets, which can make scores look better than they are. Some images still contain watermarks.
- Nutrition values are approximate: per 100 g of the cooked reference dish, with five foods from a published study and four estimated from recipes (details in `data/food_info/README.md`). Where a value is unavailable the app shows "Not available" (this does not mean zero). The Rice lookup shows plain cooked rice.
- The metadata describes one reference variant per food. The Parata images include layered and stuffed types, and the Parata and chicken Kottu versions have not yet been matched to the nutrition data.
- The reuse conditions of some image and nutrition sources, and the usage rights of the Google Images photos, have not been clarified. The data is used for coursework only.

## Team member details

| Name with initials | Name | Index No. | Reg. No. | Department |
|---|---|---|---|---|
| M.A.O. Rodrigo | Anushka Rodrigo | FC221019 | FC115278 | CS |
| M.M.F. Ramla | Ramla Muhajireen | FC221030 | FC115304 | CS |
| Y.R.N. Sanjaya | Nisal Sanjaya | FC221050 | FC116340 | CS |
| M.D.S.H. Edirisinghe | Savina Edirisinghe | FC221012 | FC115262 | CS |

## Roles and contributions

| Member | Main role | Secondary roles | Responsibilities |
|---|---|---|---|
| M.A.O. Rodrigo | Project Lead & ML Engineer | Model Evaluation Analyst, Repository Maintainer | Preprocessing pipeline, duplicate removal and image grouping, training and comparison of the models, threshold choice, independent photo test, building the final model, maintaining the repo structure and README |
| M.M.F. Ramla | Dataset Curator & Technical Writer | Documentation Lead (report), Source & Licence Tracker | Initial image collection and cleaning, source credits, the report, and the limitations and ethics sections |
| Y.R.N. Sanjaya | Application Developer | Food Information Data Compiler, UI/UX Designer, Integration Engineer | Streamlit app, model and lookup integration, "not sure" and "Not available" handling, phone camera support, `app/README.md`. Also built the first food information database with Edirisinghe and created the final `food_lookup.csv` |
| M.D.S.H. Edirisinghe | QA & Testing Engineer | - | Testing and evaluating the final model and application. Supported data collection (41 Kottu images) and the first food information database |

## Credits

Image datasets are listed below. Recipe and nutrition metadata sources are listed in `data/food_info/README.md`. The independent test photos are not redistributed; their sources are listed in `data/photo_test/sources.csv`. The sample photos in `app/studio/` are separate from the test photos and are credited in `app/README.md`.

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