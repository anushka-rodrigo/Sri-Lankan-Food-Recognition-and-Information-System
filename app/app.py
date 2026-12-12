"""Streamlit entry point for single-photo food recognition."""
import csv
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

    with st.expander("Ingredients and cooking steps"):
        st.markdown("**Ingredients**")
        st.markdown("\n".join(f"- {item.strip()}" for item in food["ingredients"].split(";")))
        st.markdown("**Cooking steps**")
        steps = re.split(r"\s+(?=\d+\.\s)", food["steps"].strip())
        st.markdown("\n".join(steps))

    with st.expander("Sources and notes"):
        for source in food["source"].split("|"):
            st.write(source.strip())


def main():
    st.set_page_config(page_title="Sri Lankan Food Recognition")
    st.title("Sri Lankan Food Recognition")
    st.write("Upload a photo to see the model’s top three matches across nine dishes.")
    st.caption("The model supports nine dishes. Other images can still receive high scores.")
    photo = st.file_uploader("Food photo", type=["jpg", "jpeg", "png", "webp"])
    if photo is None:
        return

    try:
        with Image.open(photo, formats=["JPEG", "PNG", "WEBP"]) as image:
            image.load()
            photo_image = image.copy()
    except (OSError, SyntaxError, Image.DecompressionBombError):
        st.error("Could not read this photo. Try another JPEG, PNG, or WebP image.")
        return

    preview = ImageOps.exif_transpose(photo_image).convert("RGB")
    st.image(preview, caption=photo.name, width=360)
    with st.spinner("Classifying your photo…"):
        result = load_predictor().predict(photo_image)

    answer = result["answer"]
    if answer is None:
        st.warning("Not sure. Try another photo. This image may fall outside the nine supported dishes.")
    else:
        st.subheader(f'Predicted dish: {answer["display_name"]}')
        if result["confidence"] >= 0.80:
            st.success("High model confidence")
        else:
            st.info("Moderate model confidence")

    st.subheader("Top three matches")
    for match in result["top3"]:
        st.progress(
            match["prob"],
            text=f'{match["display_name"]} · {match["prob"]:.1%}',
        )
    if answer is not None:
        show_food_details(answer["lookup_name"])


if __name__ == "__main__":
    main()
