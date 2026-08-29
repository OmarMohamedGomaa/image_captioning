# Image Captioning

A ResNet-50 + LSTM image captioning model trained on Flickr8k, with a
reusable Python package, a Gradio UI, a FastAPI service, Docker packaging,
and a shareable trained checkpoint on the Hugging Face Hub.

## Table of contents

- [Project overview](#project-overview)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Preprocessing](#preprocessing)
- [Training process](#training-process)
- [Evaluation metrics and results](#evaluation-metrics-and-results)
- [Project structure](#project-structure)
- [Install and run](#install-and-run)
- [Using the application / API](#using-the-application--api)
- [Docker](#docker)
- [Model storage and sharing](#model-storage-and-sharing)
- [Example inputs and outputs](#example-inputs-and-outputs)

## Project overview

Given a photo, the model generates a natural-language caption describing it
(e.g. "a dog running through a field"). A frozen, pretrained ResNet-50 turns
each image into a 2048-number feature vector; an LSTM decoder, seeded with
that vector, generates the caption one word at a time. This differs from
end-to-end vision-language models in that the vision backbone is not
fine-tuned — only the embedding, LSTM, and output layers are trained, which
keeps the model small and fast to train on a single dataset.

## Dataset

[Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k): 8,091
photographs, each paired with 5 independently written human captions
(~40,000 image-caption pairs total). Captions are stored in a single
`captions.txt` CSV with `image` and `caption` columns; images live in an
`Images/` folder. The dataset is downloaded from Kaggle (see
[Install and run](#install-and-run)).


- **Feature extractor**: ResNet-50 pretrained on ImageNet, classification
  head replaced with `nn.Identity()`, all weights frozen (not fine-tuned).
- **CaptionModel**: an embedding layer, a linear projection from image
  features to the LSTM's initial hidden state, a single-layer LSTM decoder,
  and a linear output layer producing a score over the vocabulary at each
  step.
- **Vocabulary**: word-level, built from the training captions, capped at
  10,000 tokens plus 4 reserved special tokens (`<pad>`, `<unk>`, `<start>`,
  `<end>`).
- **Decoding**: greedy (always pick the highest-scoring next word) — see
  `image_captioning/engine/inference.py`. This is simpler than beam search
  and sufficient for a first-pass model; swapping in beam search would be a
  natural next improvement.

## Preprocessing

- **Images**: resized to 224x224, converted to a tensor, normalized with
  ImageNet mean/std (required for the pretrained ResNet-50 to behave as
  expected).
- **Captions**: whitespace-tokenized, wrapped with `<start>`/`<end>`,
  mapped to integer IDs via the vocabulary (unseen/rare words map to
  `<unk>`), then padded or truncated to a fixed length (`MAX_LEN = 30`).
- **Data structure**: since Flickr8k has 5 captions per image, the dataset
  treats each `(image, caption)` pair as its own training sample rather than
  grouping by image — so the dataset is ~5x the number of unique photos.
- **Split**: 80% train / 10% validation / 10% test, via `torch.utils.data.random_split`
  with a fixed seed for reproducibility.

## Training process

- **Loss**: cross-entropy over next-word predictions, ignoring `<pad>`
  positions.
- **Teacher forcing**: at each step during training, the model is given the
  correct previous word (not its own prediction) as input — this lets the
  whole sequence train in one parallel pass rather than looping word by
  word.
- **Optimizer**: Adam, default learning rate `1e-3`.
- **Default schedule**: 5 epochs, batch size 32 (configurable — see
  `image_captioning/config.py` or CLI flags on `scripts/train.py`).
- Image features are recomputed from the frozen ResNet every batch; for
  larger-scale training, precomputing and caching features once would speed
  this up substantially.

## Evaluation metrics and results

Two complementary evaluations are run after training (`scripts/evaluate.py`):

- **Test loss**: cross-entropy on the held-out test split — a direct measure
  of how well the model predicts real captions it never trained on.
- **BLEU-1 through BLEU-4**: n-gram overlap between a generated caption and
  all 5 human reference captions for that image, computed via
  `nltk.translate.bleu_score.corpus_bleu` with smoothing. BLEU-1 measures
  loose word-level overlap; BLEU-4 requires matching 4-word phrases and is
  much stricter.


With only 5 epochs and a single-layer LSTM, don't be surprised if BLEU-4
lands well under 0.10 even when captions look reasonable qualitatively —
more epochs, a larger hidden size, or beam search decoding are the usual
next steps to improve it.


## Install and run

```bash
git clone <this-repo-url>
cd image_captioning
pip install -r requirements.txt
```

Get a Kaggle API token from kaggle.com -> Settings -> API -> Create New Token,
place it at `~/.kaggle/kaggle.json` (`chmod 600`), then:

```bash
python scripts/download_data.py
```

Train:

```bash
python scripts/train.py --epochs 5 --batch-size 32 --lr 1e-3
```

This saves a checkpoint to `caption_model.pth`.

Evaluate:

```bash
python scripts/evaluate.py --checkpoint caption_model.pth --max-images 200
```

Prints test loss and BLEU-1..4, and saves a grid of sample predictions to
`sample_predictions.png`.

## Using the application / API

### Gradio UI

```bash
python app.py --checkpoint caption_model.pth
```

Opens a local web page (default `http://localhost:7860`) with an image
upload box and a text output showing the generated caption. Add `--share`
for a temporary public link.

### FastAPI service

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

- `GET /health` -> `{"status": "ok"}`
- `POST /caption` (multipart form, field name `file`) -> `{"caption": "..."}`

Example:

```bash
curl -F "file=@photo.jpg" http://localhost:8000/caption
```

By default it loads `caption_model.pth` from the project root; override with
the `CAPTION_MODEL_CHECKPOINT` environment variable to point elsewhere.

## Docker

Build the image (does not require the checkpoint to exist yet):

```bash
docker build -t image-captioning .
```

Run the Gradio UI, mounting a trained checkpoint from the host:

```bash
docker run -p 7860:7860 -v $(pwd)/caption_model.pth:/app/caption_model.pth image-captioning
```

Run the FastAPI service instead, by overriding the container's command:

```bash
docker run -p 8000:8000 -v $(pwd)/caption_model.pth:/app/caption_model.pth \
  image-captioning uvicorn api:app --host 0.0.0.0 --port 8000
```

## Model storage and sharing

The trained checkpoint (model weights + vocabulary + hyperparameters) is
published on the Hugging Face Hub:

**Model link:** `https://huggingface.co/<your-username>/<your-repo-name>` — _replace with your actual link after uploading_

To publish your own trained checkpoint there:

```bash
pip install huggingface_hub
huggingface-cli login    # paste a token from huggingface.co/settings/tokens
python scripts/upload_to_hub.py --repo-id <your-username>/<your-repo-name>
```

To pull a published checkpoint back down for inference or serving:

```bash
python scripts/download_from_hub.py --repo-id <your-username>/<your-repo-name>
```

## Example inputs and outputs

_Add a short screen recording here of uploading an image to the Gradio UI (or
calling the FastAPI endpoint with `curl`) and receiving a caption back, e.g.:_

```markdown
![demo](docs/demo.gif)
```

or embed a video link:

```markdown
[Watch the demo](https://your-video-link-here)
```

Example (fill in with a real run):

| Input image | Generated caption |
|---|---|
| `examples/dog.jpg` | "a dog running through a field" |
| `examples/beach.jpg` | "a group of people standing on a beach" |

## Notes on reproducibility

`scripts/evaluate.py` rebuilds the dataset and re-runs the same
train/val/test split as `scripts/train.py` (same seed, same call order) so it
can locate held-out test images. If you change the data pipeline in
`data/dataset.py`, keep the call order in both scripts in sync, or persist
the actual test split's image list to disk for exact reproducibility.
