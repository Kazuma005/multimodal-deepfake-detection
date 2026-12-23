"""Offline end-to-end tests with a tiny random CLIP and toy tokenizer."""
import numpy as np
import pytest
import torch
from PIL import Image
from transformers import CLIPConfig, CLIPModel

import evaluate
import predict
import train
import transformers
from deepfake.data import assign_split, dct_features, read_manifest


def tiny_clip(*args, **kwargs):
    small = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                 num_attention_heads=4)
    torch.manual_seed(1)
    return CLIPModel(CLIPConfig(
        text_config=dict(small, vocab_size=100, eos_token_id=2, bos_token_id=1),
        vision_config=dict(small, image_size=224, patch_size=32), projection_dim=16))


def toy_tokenizer(text, max_length, **kwargs):
    ids = [1] + [3 + ord(c) % 90 for c in text][:max_length - 2] + [2]
    pad = max_length - len(ids)
    return {"input_ids": torch.tensor([ids + [0] * pad]),
            "attention_mask": torch.tensor([[1] * len(ids) + [0] * pad])}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(transformers.CLIPModel, "from_pretrained", tiny_clip)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda *a, **k: toy_tokenizer)


def test_dct_of_flat_image_is_dc_only():
    features = dct_features(np.ones((224, 224), np.float32))
    assert features.shape == (16, 28, 28)
    assert np.allclose(features[0], np.log1p(8), atol=1e-5)
    assert np.allclose(features[1:], 0, atol=1e-5)


def test_split_leakage_is_rejected(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("image,label,caption,parent_id,split\na,0,x,p,train\nb,1,y,p,test\n")
    with pytest.raises(SystemExit, match="Leakage"):
        read_manifest(path)
    assert assign_split("abc") == assign_split("abc")


@pytest.mark.parametrize("modalities", ["vtf", "vt", "vf", "tf"])
def test_end_to_end(tmp_path, capsys, modalities):
    rng = np.random.default_rng(0)
    lines = ["image,label,caption,parent_id,type,split"]
    for split in ("train", "val", "test"):
        for label in (0, 1):
            name = f"{split}{label}.png"
            Image.fromarray(rng.integers(0, 255, (240, 300, 3), np.uint8)).save(tmp_path / name)
            kind = "person" if label else "none"
            lines.append(f"{name},{label},a person,{split},{kind},{split}")
    manifest, checkpoint = tmp_path / "m.csv", str(tmp_path / "d.pt")
    manifest.write_text("\n".join(lines))
    train.main([str(manifest), "--root", str(tmp_path), "--out", checkpoint, "--epochs", "2",
                "--workers", "0", "--modalities", modalities])
    evaluate.main([str(manifest), "--root", str(tmp_path), "--checkpoint", checkpoint])
    predict.main([str(tmp_path / "test1.png"), "--caption", "a person",
                  "--checkpoint", checkpoint])
    output = capsys.readouterr().out
    assert "overall" in output and "person" in output and "P(fake)=" in output
