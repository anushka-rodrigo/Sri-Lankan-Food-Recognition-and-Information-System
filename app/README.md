# Run the Streamlit app

From the repository root, use a Python 3.11 virtual environment. With that environment active, install the CPU model dependencies and start the app.

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

Upload one or more JPEG, PNG, or WebP photos, or choose Camera. Select a photo to preview it, then click **Analyze photos**. Use the photo selector to explore results and **Clear photos** to start again. For phone camera testing, open the app over HTTPS.
