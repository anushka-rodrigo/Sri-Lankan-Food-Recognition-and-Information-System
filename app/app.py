"""Streamlit entry point for single-photo food recognition."""
from pathlib import Path
import sys

from PIL import Image, ImageOps
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@st.cache_resource
def load_predictor():
    from predict import FoodPredictor

    return FoodPredictor(device="cpu")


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


if __name__ == "__main__":
    main()
