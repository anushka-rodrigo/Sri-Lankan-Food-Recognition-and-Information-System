"""Streamlit entry point for food recognition."""
import csv
from hashlib import sha256
from pathlib import Path
import re
import sys

from PIL import Image, ImageOps
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
FOOD_LOOKUP = ROOT / "data" / "food_info" / "data" / "food_lookup.csv"
sys.path.insert(0, str(ROOT / "src"))


@st.cache_resource
def load_predictor():
    from predict import FoodPredictor

    return FoodPredictor(device="cpu")


@st.cache_data
def load_food_lookup():
    with FOOD_LOOKUP.open(encoding="utf-8-sig", newline="") as file:
        return {row["class_name"]: row for row in csv.DictReader(file)}


def show_food_details(lookup_name):
    food = load_food_lookup().get(lookup_name)
    if food is None:
        st.info("Nutrition and recipe details are unavailable for this dish.")
        return

    st.subheader("Nutrition and recipe")
    nutrition, ingredients, instructions = st.tabs(["Nutrition", "Ingredients", "Cooking steps"])
    with nutrition:
        st.caption(
            f'Approximate nutrition for the reference dish: {food["serving_description"]} '
            f'({food["status"]}).'
        )
        nutrients = (
            ("Energy", "kcal", "kcal"),
            ("Protein", "protein_g", "g"),
            ("Carbohydrates", "carbs_g", "g"),
            ("Fat", "fat_g", "g"),
            ("Fibre", "fiber_g", "g"),
        )
        for label, field, unit in nutrients:
            raw_value = food[field].strip()
            value = f"{raw_value} {unit}" if raw_value and raw_value != "N/A" else "Not available"
            st.markdown(f"**{label}** · {value}")

    with ingredients:
        st.markdown("\n".join(f"- {item.strip()}" for item in food["ingredients"].split(";")))
    with instructions:
        steps = re.split(r"\s+(?=\d+\.\s)", food["steps"].strip())
        st.markdown("\n".join(steps))

    with st.expander("Sources and notes"):
        for source in food["source"].split("|"):
            st.write(source.strip())


def read_photo(photo):
    try:
        photo.seek(0)
        with Image.open(photo, formats=["JPEG", "PNG", "WEBP"]) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError):
        return None


def clear_photos():
    st.session_state.photo_input_version += 1
    st.session_state.pop("photo_analysis", None)


def main():
    st.set_page_config(page_title="Sri Lankan Food Recognition")
    st.title("Sri Lankan Food Recognition")
    st.caption("The model supports nine dishes. Other images can still receive high scores.")

    version = st.session_state.setdefault("photo_input_version", 0)
    source = st.radio("Photo source", ["Upload files", "Camera"], horizontal=True)
    if source == "Camera":
        capture = st.camera_input("Take a food photo", key=f"camera_{version}")
        photos = [capture] if capture is not None else []
    else:
        photos = st.file_uploader(
            "Food photos",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key=f"upload_{version}",
        )

    if not photos:
        st.session_state.pop("photo_analysis", None)
        return

    selection = tuple((photo.name, sha256(photo.getvalue()).digest()) for photo in photos)
    saved_selection, results = st.session_state.get("photo_analysis", (None, None))
    if selection != saved_selection:
        st.session_state.pop("photo_analysis", None)
        results = None

    selected = st.selectbox(
        "Photo to view",
        range(len(photos)),
        format_func=lambda index: f"{index + 1}. {photos[index].name}",
    )
    preview = read_photo(photos[selected])
    if preview is None:
        st.error("Could not read this photo. Try another JPEG, PNG, or WebP image.")
    else:
        st.image(preview, width=360)

    analyze, clear = st.columns(2)
    clear.button("Clear photos", on_click=clear_photos)
    if analyze.button("Analyze photos", type="primary"):
        results = []
        with st.spinner("Classifying your photos…"):
            for index, photo in enumerate(photos):
                image = preview if index == selected else read_photo(photo)
                results.append(load_predictor().predict(image) if image is not None else None)
        st.session_state.photo_analysis = (selection, results)

    if results is None:
        return
    failed = [f"{index + 1}. {photo.name}" for index, photo in enumerate(photos) if results[index] is None]
    if failed:
        st.warning("Unreadable photos skipped: " + ", ".join(failed))
    result = results[selected]
    if result is None:
        return

    answer = result["answer"]
    if answer is None:
        st.warning("Not sure. Try another photo. This image may fall outside the nine supported dishes.")
    else:
        st.subheader(f'Predicted dish: {answer["display_name"]}')
        if result["confidence"] >= 0.80:
            st.success("High model confidence")
        else:
            st.info("Moderate model confidence")

    with st.expander("Top three matches", expanded=answer is None):
        for match in result["top3"]:
            st.progress(
                match["prob"],
                text=f'{match["display_name"]} · {match["prob"]:.1%}',
            )
    if answer is not None:
        show_food_details(answer["lookup_name"])


if __name__ == "__main__":
    main()
