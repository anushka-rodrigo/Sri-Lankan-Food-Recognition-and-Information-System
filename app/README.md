# Run the Streamlit app

From the repository root, use a Python 3.11 virtual environment. With that environment active, install the CPU model dependencies and start the app.

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

The app needs these repository files: `models/mobilenet_v3_large_partial/model.pt`, `data/meta/classes.json`, `data/meta/class_map.csv` and `data/food_info/data/food_lookup.csv`. The training images are not needed. The first photo is slower because the model loads once.

To open it from a phone, put the phone and the computer on the same network (use a hotspot if the Wi-Fi isolates devices) and start the app with `--server.address 0.0.0.0`. Then open `http://<computer-ip>:8501` on the phone and allow the Windows firewall prompt.

## Using the interface

1. Choose or drop JPEG, PNG, or WebP images up to 20 MB each. You can also paste a copied image with **Ctrl+V** or **Cmd+V**. Copy the image itself, since a web address alone won't add a photo.
2. Select a thumbnail to preview it. Use the **×** on a queued photo to remove it, then choose **Analyze dish** or **Analyze photos**. Streamlit runs inference on the server CPU.
3. Open **Dish predictions** to compare the three highest scoring matches. For a batch, expand **Batch photos** below the results to switch dishes.
4. Explore **Nutrition**, **Ingredients**, **Method** and **Sources**. Select **Scan another dish** to start over.
5. A prediction below 0.6 confidence shows **Not sure** and no nutrition card, because the photo may not be one of the nine dishes. HEIC photos are not supported.

**Take a photo** requests native capture on supported phones. Desktop camera access requires localhost or HTTPS and camera permission. Use **Choose photos** if capture is unavailable.

### Reading the chart

Nutrition values describe a reference serving. The photo cannot determine portion weight. Hover over a segment or focus it with the keyboard to see grams, kcal and the nutrient's share of macro energy. The chart uses 4 kcal/g for protein and carbohydrates and 9 kcal/g for fat. The percentages use the sum of those three energy values as the denominator. Fibre appears separately.

## Maintaining the UI

Streamlit loads the files in [studio](studio/) directly through [app.py](app.py). No frontend build step is required.

| File | Responsibility |
| --- | --- |
| [index.html](studio/index.html) | Landing page, upload controls, project information and dialogs |
| [studio.css](studio/studio.css) | Shared sizing, responsive layout, transitions and reduced motion |
| [studio.js](studio/studio.js) | Photo queue, camera and clipboard input, analysis requests, result tabs and chart interactions |

Keep the desktop photo card aligned across `upload`, `preview`, `scanning` and `results`. The shared sizing rules reserve space for predictions and batch controls. The About section remains accessible by scrolling on the landing page.

### Quick UI check

Try a sample under **About the project**, then add a second photo. Check that the selected thumbnail outline and remove controls are fully visible. Analyze both photos, expand predictions, switch between results and check all four tabs. At desktop widths, the preview should stay in place and the batch control should remain visible. Check the stacked layout on a narrow screen too.

### Sample photos

[Kiribath by AntanO](https://commons.wikimedia.org/wiki/File:Kiribath_(milk_rice).jpg) and [Chicken Kottu by Dan arndt](https://commons.wikimedia.org/wiki/File:Chicken_Kottu.jpg) are cropped for display and credited under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep both JPEG files in `studio/` because the app embeds them at startup.
