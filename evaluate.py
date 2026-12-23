import argparse

import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from deepfake.data import ManifestDataset, read_manifest
from deepfake.model import load_checkpoint
from train import run


def report(name, labels, probabilities, threshold):
    predicted = [p >= threshold for p in probabilities]
    auroc = roc_auc_score(labels, probabilities) if len(set(labels)) == 2 else float("nan")
    print(f"{name:10s} n={len(labels):6d} acc={accuracy_score(labels, predicted):.3f} "
          f"f1={f1_score(labels, predicted, zero_division=0):.3f} auroc={auroc:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Metrics overall and per manipulation type.")
    ap.add_argument("manifest")
    ap.add_argument("--root", default=".")
    ap.add_argument("--checkpoint", default="detector.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [r for r in read_manifest(args.manifest) if r["split"] == args.split]
    if not rows:
        raise SystemExit(f"No rows in split {args.split}")
    model, tokenizer, threshold = load_checkpoint(args.checkpoint, device)
    loader = DataLoader(ManifestDataset(rows, args.root, tokenizer), args.batch_size)
    _, labels, probabilities = run(model, loader, torch.nn.BCEWithLogitsLoss(), device)
    report("overall", labels, probabilities, threshold)
    for kind in sorted({r["type"] for r in rows if r["label"] == "1"} - {"none"}):
        keep = [i for i, r in enumerate(rows) if r["label"] == "0" or r["type"] == kind]
        report(kind, [labels[i] for i in keep], [probabilities[i] for i in keep], threshold)


if __name__ == "__main__":
    main()
