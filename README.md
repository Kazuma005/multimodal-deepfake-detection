# Multimodal Detection of Semantically Manipulated Deepfakes

Detects edits that change what a photo means, using cross-attention over three token streams:
CLIP image patches, CLIP caption tokens and block-DCT frequency features.

Based on my B.Tech thesis (IIIT Naya Raipur, 2025), supervised by Dr. Mallikharjuna Rao K.
This is a **rebuild of the detector**, not the original code, and no results are claimed for it.

## Setup
```bash
pip install -r requirements.txt
pytest          # offline tests
```

## Data
A CSV with `image,label,caption,parent_id,type,split`:

| column | meaning |
|---|---|
| label | 0 real, 1 fake |
| parent_id | same for a real image and all its edits |
| type | person, object, scene (or empty for real) |
| split | train, val, test, or empty for an automatic 80/10/10 by parent_id |

```bash
python caption.py manifest.csv --root data       # fills empty captions
python train.py manifest_captioned.csv --root data
python evaluate.py manifest_captioned.csv --root data
python predict.py photo.jpg --caption "a man in a park"
python train.py manifest_captioned.csv --root data --modalities vt --out vt.pt   # ablation
```
`predict.py` needs a caption produced the same way as the training captions.

## Changes from the thesis design
- CLIP replaces the GPT-4o/Gemini encoders, whose internal features the hosted APIs do not expose.
- Attention runs over token sequences; over a single vector per modality it has nothing to weigh.
- Captions come from BLIP, the loss is class-weighted, and the default batch size is 16.
- Dataset generation, baseline models and heatmaps are not included.
