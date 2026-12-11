# Run the Streamlit app

From the repository root, use a Python 3.11 virtual environment. With that environment active, install the CPU model dependencies and start the app.

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

Upload a JPEG, PNG, or WebP photo. The app previews the image and shows the model's top three matches. The model weights and class metadata are loaded from the repository.
