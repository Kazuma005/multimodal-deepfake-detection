"""Frozen CLIP + DCT CNN, fused with cross-attention over token sequences."""
import torch
from torch import nn

DEFAULT_CLIP = "openai/clip-vit-base-patch32"
PAIRS = ("vt", "tv", "vf", "tf")  # query, context


class Detector(nn.Module):
    def __init__(self, clip, modalities="vtf", dim=256, heads=4, dropout=0.2):
        super().__init__()
        if len(set(modalities)) < 2 or not set(modalities) <= set("vtf"):
            raise ValueError("modalities: at least two of v, t, f")
        self.clip = clip.eval().requires_grad_(False)
        self.modalities, self.dim = modalities, dim
        self.project = nn.ModuleDict({
            "v": nn.Linear(clip.config.vision_config.hidden_size, dim),
            "t": nn.Linear(clip.config.text_config.hidden_size, dim)})
        self.frequency = nn.Sequential(
            nn.Conv2d(16, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, dim, 3, stride=2, padding=1), nn.ReLU())
        self.type_embedding = nn.ParameterDict(
            {m: nn.Parameter(torch.zeros(dim)) for m in "vtf"})
        self.pairs = [p for p in PAIRS if set(p) <= set(modalities)]
        self.attention = nn.ModuleDict(
            {p: nn.MultiheadAttention(dim, heads, dropout, batch_first=True) for p in self.pairs})
        self.norm = nn.ModuleDict({p: nn.LayerNorm(dim) for p in self.pairs})
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(dim * len(self.pairs), dim),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, 1))

    def train(self, mode=True):
        super().train(mode)
        self.clip.eval()
        return self

    def forward(self, pixel_values, input_ids, attention_mask, dct, **_):
        """Returns one logit per image; sigmoid(logit) = P(fake)."""
        with torch.no_grad():
            vision = self.clip.vision_model(pixel_values=pixel_values).last_hidden_state
            text = self.clip.text_model(
                input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        tokens = {"v": self.project["v"](vision), "t": self.project["t"](text),
                  "f": self.frequency(dct).flatten(2).transpose(1, 2)}
        tokens = {m: x + self.type_embedding[m] for m, x in tokens.items()}
        padding = {"t": attention_mask == 0}
        fused = []
        for pair in self.pairs:
            query, context = tokens[pair[0]], tokens[pair[1]]
            attended, _ = self.attention[pair](
                query, context, context,
                key_padding_mask=padding.get(pair[1]), need_weights=False)
            out = self.norm[pair](query + attended)
            if pair[0] == "t":  # average real words only
                mask = attention_mask.unsqueeze(-1)
                fused.append((out * mask).sum(1) / mask.sum(1))
            else:
                fused.append(out.mean(1))
        return self.classifier(torch.cat(fused, dim=1)).squeeze(1)

    def trainable_state(self):
        return {k: v.cpu() for k, v in self.state_dict().items() if not k.startswith("clip.")}


def load_clip(name=DEFAULT_CLIP):
    from transformers import AutoTokenizer, CLIPModel
    return CLIPModel.from_pretrained(name), AutoTokenizer.from_pretrained(name)


def load_checkpoint(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    clip, tokenizer = load_clip(state["clip"])
    model = Detector(clip, state["modalities"], state["dim"])
    missing, unexpected = model.load_state_dict(state["weights"], strict=False)
    if unexpected or any(not k.startswith("clip.") for k in missing):
        raise SystemExit("Checkpoint does not match the model")
    return model.to(device).eval(), tokenizer, state["threshold"]
