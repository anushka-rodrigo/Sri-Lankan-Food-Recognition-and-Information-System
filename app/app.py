"""Streamlit entry point for the food recognition workspace."""
import base64
import binascii
import csv
import logging
from io import BytesIO
from pathlib import Path
import sys
from threading import Lock

from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).with_name("studio")
TITLE = "Sri Lankan Food Recognition and Information System"
MAX_PHOTO_BYTES = 20 * 1024 * 1024
sys.path.insert(0, str(ROOT / "src"))


@st.cache_resource(show_spinner=False)
def load_predictor():
    from predict import FoodPredictor

    return FoodPredictor(device="cpu"), Lock()


def load_food_lookup():
    path = ROOT / "data/food_info/data/food_lookup.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {row["class_name"]: row for row in csv.DictReader(file)}


def analyze_photo(encoded):
    if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_PHOTO_BYTES + 2) // 3):
        return {"error": "Choose a photo smaller than 20 MB."}
    try:
        data = base64.b64decode(encoded, validate=True)
        if len(data) > MAX_PHOTO_BYTES:
            return {"error": "Choose a photo smaller than 20 MB."}
        with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as photo:
            if photo.width * photo.height > 40_000_000:
                return {"error": "Choose a photo under 40 megapixels."}
            photo.load()
            image = photo.copy()
    except (binascii.Error, OSError, SyntaxError, Image.DecompressionBombError):
        return {"error": "This photo could not be read. Try JPEG, PNG, or WebP."}

    predictor, lock = load_predictor()
    with lock:
        result = predictor.predict(image)
    answer = result["answer"]
    result["food"] = load_food_lookup().get(answer["lookup_name"]) if answer else None
    return result


def reply_to_request():
    request = st.session_state.food_workspace.get("analysis_request")
    if not isinstance(request, dict) or not isinstance(request.get("id"), str):
        return
    previous = st.session_state.get("photo_reply")
    if previous and previous["id"] == request["id"]:
        return
    try:
        result = analyze_photo(request.get("image"))
    except Exception:
        logging.getLogger(__name__).exception("Photo analysis failed")
        result = {"error": "The classifier could not analyze this photo. Try again.", "retryable": True}
    st.session_state.photo_reply = {"id": request["id"], "result": result}


def main():
    st.set_page_config(page_title=TITLE, layout="wide")
    st.html("""
        <style>
        [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background: #faf7f0;
            color: #382636;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: none;
            padding: 0;
        }
        /* The workspace provides its own progress and busy controls. */
        [data-testid="stHeader"],
        [data-testid="stSkillsNudgeAnchor"],
        [data-testid="stStatusWidget"]:has([data-testid="stStatusWidgetRunningIcon"]) {
            display: none;
        }
        [data-testid="stElementContainer"][data-stale="true"]:has([data-testid="stBidiComponentIsolated"]) {
            opacity: 1;
            transition: none;
        }
        </style>
    """)
    markup = (ASSETS / "index.html").read_text(encoding="utf-8")
    demo_photo = base64.b64encode((ASSETS / "chicken-kottu.jpg").read_bytes()).decode("ascii")
    kiribath_photo = base64.b64encode((ASSETS / "kiribath.jpg").read_bytes()).decode("ascii")
    workspace = st.components.v2.component(
        "food_workspace",
        html=markup.replace("__TITLE__", TITLE).replace("__DEMO_PHOTO__", demo_photo).replace("__KIRIBATH_PHOTO__", kiribath_photo),
        css=(ASSETS / "studio.css").read_text(encoding="utf-8"),
        js=(ASSETS / "studio.js").read_text(encoding="utf-8"),
    )
    workspace(
        key="food_workspace",
        data={"reply": st.session_state.get("photo_reply")},
        on_analysis_request_change=reply_to_request,
    )


if __name__ == "__main__":
    main()
