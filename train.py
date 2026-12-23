import argparse

import torch
from torch.utils.data import DataLoader

from deepfake.data import ManifestDataset, read_manifest
from deepfake.model import DEFAULT_CLIP, Detector, load_clip


def run(model, loader, loss_fn, device, optimiser=None):
    """One pass. Returns (mean loss, labels, probabilities)."""
    model.train(optimiser is not None)
    total, labels, probabilities = 0.0, [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.set_grad_enabled(optimiser is not None):
            logits = model(**batch)
            loss = loss_fn(logits, batch["label"])
        if optimiser:
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        total += loss.item() * len(logits)
        labels += batch["label"].tolist()
        probabilities += logits.detach().sigmoid().tolist()
    return total / len(labels), labels, probabilities


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the detector.")
    ap.add_argument("manifest")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="detector.pt")
    ap.add_argument("--clip", default=DEFAULT_CLIP)
    ap.add_argument("--modalities", default="vtf", help="ablation: vt, vf, tf or vtf")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = read_manifest(args.manifest)
    clip, tokenizer = load_clip(args.clip)
    model = Detector(clip, args.modalities).to(device)
    loaders = {}
    for split in ("train", "val"):
        part = [r for r in rows if r["split"] == split]
        if len({r["label"] for r in part}) < 2:
            raise SystemExit(f"The {split} split needs both real and fake images")
        loaders[split] = DataLoader(ManifestDataset(part, args.root, tokenizer),
                                    args.batch_size, shuffle=split == "train",
                                    num_workers=args.workers)
    fakes = sum(r["label"] == "1" for r in loaders["train"].dataset.rows)
    reals = len(loaders["train"].dataset) - fakes
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(reals / fakes, device=device))
    optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs)
    best, stale = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        train_loss = run(model, loaders["train"], loss_fn, device, optimiser)[0]
        val_loss = run(model, loaders["val"], loss_fn, device)[0]
        schedule.step()
        print(f"epoch {epoch}: train {train_loss:.4f}  val {val_loss:.4f}")
        if val_loss < best:
            best, stale = val_loss, 0
            # pos_weight balances the classes, so 0.5 is the natural threshold
            torch.save({"clip": args.clip, "modalities": args.modalities, "dim": model.dim,
                        "threshold": 0.5, "weights": model.trainable_state()}, args.out)
        else:
            stale += 1
            if stale == 5:
                break
    print(f"Best model saved to {args.out}")


if __name__ == "__main__":
    main()
