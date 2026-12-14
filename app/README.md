# Run the Streamlit app

From the repository root, use a Python 3.11 virtual environment. With that environment active, install the CPU model dependencies and start the app.

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

Add JPEG, PNG, or WebP photos, select a thumbnail to preview it, and select **Analyze dish** or **Analyze photos**. On supported phones, **Take a photo** opens the native camera. Streamlit serves the interface and runs local CPU inference.

Nutrition values describe reference servings, not measured portions. Desktop live capture requires localhost or HTTPS and camera permission. If unavailable, use **Choose photos**. On touch devices the app requests native camera capture.

Test asset only: [Hopper photo by SijiR](https://commons.wikimedia.org/wiki/File:Sri_Lankan_Appam_IMG20261115213905.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
