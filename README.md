# Sri Lankan Food Recognition and Information System

A deep learning mini project for CCS 3572 / CSE 3582 at the Faculty of Computing, University of Sri Jayewardenepura. Upload, paste, or take a photo of a Sri Lankan dish to see the model’s ranked predictions, ingredients, a recipe, and estimated nutrition for a reference serving.

Built by M.A.O. Rodrigo, M.M.F. Ramla, Y.R.N. Sanjaya, and M.D.S.H. Edirisinghe. See the [team roster](#team-member-details) and [roles and contributions](#roles-and-contributions).

## Classes (9)

Dosa · Hoppers · Idli · Kottu · Milk Rice · Parata · Pittu · Rice · String Hoppers

## How it works

```
photo → resize/normalize → CNN → class probabilities → top prediction → look up food info → show result
```

- **Model:** PyTorch / torchvision. Pretrained EfficientNet-B0, ResNet-50 and MobileNetV3-Large are compared as frozen feature extractors and with partial and full fine-tuning, against a CNN trained from scratch. The final model is **MobileNetV3-Large with partial fine-tuning** (`models/mobilenet_v3_large_partial/model.pt`), about 22 ms per image on a CPU.
- **Predictor:** `src/predict.py` (`FoodPredictor`) takes a photo and returns the top 3 classes with confidences and display names. If the top confidence is below **0.6**, the answer is "not sure".
- **Food info:** ingredients, recipe and nutrition come from a curated metadata table (`data/food_info/data/food_lookup.csv`). The CNN only predicts the class. The information is looked up by the exact class name. See the [label mapping](data/food_info/README.md) if the model uses the cleaned notebook folder names.
- **App:** `app/app.py` is a Streamlit app. It takes one or more photos (upload or phone camera), shows the predicted dish and its confidence, and shows the nutrition, ingredients and method. Below 0.6 it says "Not sure". See [app/README.md](app/README.md).

## Project structure

```
Sri-Lankan-Food-Recognition-and-Information-System/
├─ app/                Streamlit demo app (app.py, studio/ UI files, README)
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

The Streamlit app uses the model, `data/meta`, `data/food_info` and a CPU build of PyTorch. The training images are optional. Streamlit loads the HTML, CSS, JavaScript and sample photos from `app/studio/`.

Follow the [app setup guide](app/README.md) to install the dependencies, then run `python -m streamlit run app/app.py` from the repository root. To try the app without uploading a photo, open **About the project** and select a sample dish.

## Pipeline

1. Collect and clean images (duplicates, wrong labels, low quality)
2. Group near-duplicate photos (same class, similarity >= 0.80) and build a grouped, stratified 5-fold split (no leakage)
3. Preprocess: resize, normalize, augment (training only)
4. Fine-tune pretrained models (frozen, partial, full) and compare them with a CNN trained from scratch
5. Evaluate with 5-fold cross-validation: macro-F1, per-class metrics, confusion matrix
6. Connect predictions to food information
7. Check the final model on an independent set of web photos (`data/photo_test`) that was not used for training or for choosing the 0.6 "not sure" threshold
8. Serve predictions and food information in the Streamlit app

## Independent photo test

180 web photos that were not used for training: 158 of the nine dishes and 22 "other" (not one of the nine). Per-photo results are in `results/photo_test_results.csv`.

| Check | Result |
|---|---|
| Top-1 accuracy on the nine dishes | 94.3% (149 / 158) |
| Weakest class | Pittu, 71% |
| "Other" photos withheld as "not sure" | 14 of 22 |
| "Other" photos accepted as one of the nine dishes | 8 of 22 (confidence up to 0.91) |

## Limitations

- One dominant dish per photo is assumed.
- The model knows only nine dishes and always ranks one of them first. The 0.6 threshold withholds most unrelated photos, but not all (see the independent photo test).
- Models were compared with 5-fold cross-validation on shared folds. The final model was then checked on the independent photo test above. Those photos come from the web, so performance on phone camera photos is less measured.
- Nutrition values are approximate: they come from published reference profiles and recipe estimates, for a reference serving rather than your portion. The Rice lookup shows plain cooked rice nutrition. Some values are missing in the source and the app shows "Not available" (this does not mean zero).
- Metadata describes one reference variant per food, not every regional variation.
- Natural-looking pittu is only 32 images; most pittu photos have an over-sharpened look.
- The app accepts JPEG, PNG and WebP (up to 20 MB per photo). HEIC photos are not supported.

## Team member details

| Name | Index No. | Reg. No. | Department |
|---|---|---| --- |
| M.A.O. Rodrigo | FC221019 | FC115278 | CS |
| M.M.F. Ramla | FC221030 | FC115304 | CS |
| Y.R.N. Sanjaya | FC221050 | FC116340 | CS |
| M.D.S.H. Edirisinghe | FC221012 | FC115262 | CS |

## Roles and contributions

| Member | Main role | Secondary roles | Responsibilities |
|---|---|---|---|
| M.A.O. Rodrigo | Project Lead & ML Engineer | Model Evaluation Analyst, Repository Maintainer | Preprocessing pipeline, training and comparison of the models, threshold choice, independent photo test, final model, repo structure and README |
| M.M.F. Ramla | Dataset Curator & Technical Writer | Documentation Lead (report), Source & Licence Tracker | Image collection, source credits, the report, and the limitations and ethics sections |
| Y.R.N. Sanjaya | Application Developer  | Food Information Data Compiler, UI/UX Designer, Integration Engineer | Streamlit app, model and lookup integration, "not sure" and "Not available" handling, phone camera support, `app/README.md`. Additionally, prepared the food_info dataset. |
| M.D.S.H. Edirisinghe | QA & Testing Engineer | - | Test the final model and application and evaluate it. Support data collection. |

## Credits

Image datasets are listed below. Recipe and nutrition metadata sources are listed in `data/food_info/README.md`. The independent test photos are not redistributed; their sources are listed in `data/photo_test/sources.csv`.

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
