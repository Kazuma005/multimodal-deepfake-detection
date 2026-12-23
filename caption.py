"""Fill empty captions with BLIP, identically for real and fake images."""
import argparse
import csv
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="manifest_captioned.csv")
    args = ap.parse_args()
    from transformers import BlipForConditionalGeneration, BlipProcessor
    name = "Salesforce/blip-image-captioning-base"
    processor = BlipProcessor.from_pretrained(name)
    model = BlipForConditionalGeneration.from_pretrained(name).eval()
    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if not row["caption"]:
            with Image.open(Path(args.root) / row["image"]) as im:
                inputs = processor(images=im.convert("RGB"), return_tensors="pt")
            output = model.generate(**inputs, max_new_tokens=40)
            row["caption"] = processor.decode(output[0], skip_special_tokens=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
