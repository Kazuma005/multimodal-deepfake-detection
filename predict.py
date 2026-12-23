import argparse

import torch

from deepfake.data import ManifestDataset
from deepfake.model import load_checkpoint


def main(argv=None):
    ap = argparse.ArgumentParser(description="Classify one image.")
    ap.add_argument("image")
    ap.add_argument("--caption", required=True, help="made the same way as training captions")
    ap.add_argument("--checkpoint", default="detector.pt")
    args = ap.parse_args(argv)
    model, tokenizer, threshold = load_checkpoint(args.checkpoint)
    item = ManifestDataset([{"image": args.image, "caption": args.caption, "label": "0"}],
                           ".", tokenizer)[0]
    with torch.no_grad():
        p = model(**{k: v[None] for k, v in item.items()}).sigmoid().item()
    print(f"{'FAKE' if p >= threshold else 'REAL'}  P(fake)={p:.3f}")


if __name__ == "__main__":
    main()
