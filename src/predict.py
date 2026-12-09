"""Load the trained model and classify a food photo: top-3 classes, confidence, and a 'not sure' answer."""
from pathlib import Path
import pandas as pd
import torch
from PIL import Image, ImageOps

import food_data as fd
from train import build_model

DEFAULT_WEIGHTS = fd.ROOT / "models" / "mobilenet_v3_large_partial" / "model.pt"


class FoodPredictor:
    def __init__(self, weights=DEFAULT_WEIGHTS, model_name="mobilenet_v3_large", threshold=0.6, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = threshold                        # below this confidence the answer is "not sure"
        cm = pd.read_csv(fd.META / "class_map.csv").set_index("class_idx")   # names used by the app and nutrition lookup
        self.names = fd.class_names()                     # class order from classes.json
        self.lookup, self.display = cm["lookup_name"].to_dict(), cm["display_name"].to_dict()
        self.net, _ = build_model(model_name, "full", pretrained=False)      # same architecture, no weight download
        self.net.load_state_dict(torch.load(weights, map_location="cpu"))
        self.net.to(self.dev).eval()
        self.tf = fd.eval_tf()                            # exactly the preprocessing used in training and evaluation

    @torch.no_grad()
    def predict(self, image):
        """image: a file path or a PIL image.
        Returns top3 (list of dicts), confidence, sure (bool) and answer (the top entry, or None when not sure)."""
        im = Image.open(image) if isinstance(image, (str, Path)) else image
        im = ImageOps.exif_transpose(im).convert("RGB")                      # phone photos: honour the rotation flag
        probs = self.net(self.tf(im).unsqueeze(0).to(self.dev)).float().softmax(1)[0].cpu()
        p, idx = probs.topk(3)
        top3 = [dict(index=int(i), name=self.names[int(i)], lookup_name=self.lookup[int(i)],
                     display_name=self.display[int(i)], prob=float(v)) for v, i in zip(p, idx)]
        sure = top3[0]["prob"] >= self.threshold
        return dict(top3=top3, confidence=top3[0]["prob"], sure=sure, answer=top3[0] if sure else None)