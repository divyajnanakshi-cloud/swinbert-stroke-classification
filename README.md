# Badminton Stroke Technique Classification from Video

A video-transformer pipeline that watches a short clip of a badminton **lift** stroke and grades the player's technique on ten separate attributes (squat position, racquet carriage, leg stance, lunge length, knee alignment, timing and more). It follows a SwinBERT-style video-to-text design. A **TimeSformer** video encoder feeds a **GPT-2** decoder that learns to write a text description of the stroke. One linear **classification head per attribute** sits on the pooled video features and gives the final per-attribute labels. The repository covers the whole workflow: cutting stroke clips out of annotated match videos, resizing, building splits, fine-tuning, batch inference and evaluation.

## Features

- **Clip extraction from annotations.** One clip is cut per annotated stroke (`video source`, `time start`, `time end`, `stroke number`), with a configurable pre-roll for context.
- **Short-edge resizing and reproducible splits.** Clips are rescaled to a 256 px short edge, then shuffled with a seed into 80/10/10 train/val/test splits.
- **Multi-attribute prediction.** Every technique attribute is its own categorical target with its own head. The attribute list is set in YAML, so new attributes need no code changes.
- **Joint objective.** Training combines the GPT-2 description loss with a cross-entropy loss for each attribute, and both weights are configurable.
- **Hugging Face Trainer.** Training uses early stopping, keeps the best checkpoint by validation loss, and reports per-attribute accuracy and macro-F1 at every epoch.
- **Batch inference and evaluation.** Inference writes `pred_<attr>` and `ground_truth_<attr>` columns to a CSV, and evaluation turns that CSV into a metrics JSON.
- **Fast tests.** The unit tests and a tiny-model smoke test run on CPU with no dataset or downloads.

## Pipeline

```mermaid
flowchart LR
    A[Raw match videos] --> B[cut_clips<br/>one clip per annotated stroke]
    S[attributes.csv<br/>times + technique labels] --> B
    B --> C[resize_clips<br/>short edge 256 px]
    C --> D[build_splits<br/>train / val / test CSV]
    D --> E[Uniform sampling<br/>16 frames, 224x224, normalised]
    E --> F[TimeSformer encoder<br/>K600 pretrained]
    F --> G[GPT-2 decoder<br/>cross-attention, text description]
    F --> H[Pooled tokens]
    H --> I[Linear head per attribute<br/>squat_position ... overall lift]
    G --> L[(LM loss)]
    I --> M[(Sum of CE losses)]
    I --> P[Per-attribute predictions]
```

## Tech stack

PyTorch, Hugging Face Transformers (`VisionEncoderDecoderModel`, `Trainer`), TimeSformer, GPT-2, OpenCV, MoviePy, pandas, scikit-learn, PyYAML, pytest.

## Project structure

```
.
├── configs/
│   └── default.yaml            # paths, attribute list, model and training settings
├── src/stroke_classifier/
│   ├── config.py               # YAML loading + key=value overrides
│   ├── data/prepare.py         # clip cutting, resizing, split building (CLI)
│   ├── video.py                # frame sampling, decoding, normalisation
│   ├── labels.py               # per-attribute label vocabularies
│   ├── dataset.py              # PyTorch Dataset + collator
│   ├── model.py                # encoder-decoder + attribute heads, save/load
│   ├── metrics.py              # per-attribute accuracy / macro-F1
│   ├── train.py                # fine-tuning (CLI)
│   ├── infer.py                # single-clip and batch prediction (CLI)
│   └── evaluate.py             # score a predictions CSV (CLI)
├── tests/                      # pytest suite (CPU, no data needed)
├── requirements.txt
├── pyproject.toml
├── .env.example
└── LICENSE
```

## Setup

```bash
git clone https://github.com/divyajnanakshi-cloud/swinbert_strokeclassification.git
cd swinbert_strokeclassification
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

A CUDA GPU is strongly recommended for training. Inference and the tests run on CPU.
If TensorFlow is also installed in the environment, set `USE_TF=0` so that `transformers` only loads PyTorch (see `.env.example`).

## Data format

The dataset is not included. Put your files under `data/` (it is git-ignored):

```
data/
├── attributes.csv      # one row per stroke
└── raw_videos/         # source videos referenced by attributes.csv
```

`attributes.csv` needs these location columns plus one column per attribute listed in `configs/default.yaml`:

| video source | time start | time end | stroke number | squat_position | racquet_carriage | ... | overall lift |
|---|---|---|---|---|---|---|---|
| match01.mp4 | 12:40 | 14:10 | 1 | *label* | *label* | ... | *label* |

Times can be written as `seconds`, `seconds:hundredths` or `minutes:seconds:hundredths`.

## Usage

```bash
# 1. Cut clips, resize them and write data/splits/{train,val,test}.csv
python -m stroke_classifier.data.prepare --config configs/default.yaml

# 2. Fine-tune (best model goes to outputs/run/best)
python -m stroke_classifier.train --config configs/default.yaml
#    any setting can be overridden from the CLI:
python -m stroke_classifier.train --set train.epochs=10 train.batch_size=2 train.report_to=wandb

# 3. Predict one clip
python -m stroke_classifier.infer --model-dir outputs/run/best --video data/clips_resized/match01_lift_1.mp4

# 4. Predict a split and score it
python -m stroke_classifier.infer --model-dir outputs/run/best --csv data/splits/test.csv --out outputs/test_pred.csv
python -m stroke_classifier.evaluate --pred outputs/test_pred.csv --out outputs/test_metrics.json
```

Example single-clip output (the keys are the configured attributes and the values are classes from your annotation sheet):

```json
{
  "squat_position": "...",
  "racquet_carriage": "...",
  "overall lift": "..."
}
```

## Results

No trained weights or benchmark numbers are published with this repository, because the annotated dataset is private. To reproduce results on your own data, run steps 1 to 4 above. `outputs/test_metrics.json` will then hold, for each attribute, accuracy and macro-F1, plus `mean_accuracy`, `mean_macro_f1` and `exact_match` (the share of clips where every attribute is correct). The same metrics are logged on the validation split after every epoch.

## Tests

```bash
pytest -q
```

The suite covers timestamp parsing, clip naming, short-edge resizing, deterministic splits, clip-to-annotation matching, label encoding, frame sampling and normalisation, the dataset and collator, metrics and config overrides. It also includes a forward, backward, save and load smoke test of the full model, built from tiny randomly initialised TimeSformer and GPT-2 configs.

## Implementation notes

- **Frame sampling.** Training and inference use the same preprocessing: 16 frames sampled uniformly across the clip, with short clips padded by repeating the last frame, then normalised with the encoder's image-processor statistics.
- **Pooling.** Encoder tokens are mean-pooled before the heads by default. `model.pooling` can be set to `cls` or `last` instead.
- **Stable label order.** Each attribute's classes are sorted and saved to `label_space.json` next to the model, so class indices mean the same thing in training and inference.
- **Model files.** The encoder-decoder is saved in standard Hugging Face format. The attribute heads go in `classifier_heads.pt` and the settings in `stroke_model.json`.

## Limitations and future work

- The design assumes a single stroke type (the lift) and one clip per stroke. Detecting strokes in a full rally automatically is not part of this repository.
- The GPT-2 description is an auxiliary training signal. The per-attribute heads give the predictions, and free-text feedback generation has not been evaluated.
- Labels come from expert annotation and are often imbalanced. Class weighting or focal loss would help rare classes.
- Possible extensions: pose-keypoint features, larger video backbones (Video Swin, VideoMAE v2), and per-attribute confusion-matrix reports.

## References and acknowledgements

- G. Bertasius, H. Wang, L. Torresani. *Is Space-Time Attention All You Need for Video Understanding?* (TimeSformer), ICML 2021. Checkpoint: [`facebook/timesformer-base-finetuned-k600`](https://huggingface.co/facebook/timesformer-base-finetuned-k600).
- A. Radford et al. *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019. Checkpoint: [`gpt2`](https://huggingface.co/gpt2).
- K. Lin et al. *SwinBERT: End-to-End Transformers with Sparse Attention for Video Captioning*, CVPR 2022. This paper inspired the video-encoder plus text-decoder design.
- [Hugging Face Transformers](https://github.com/huggingface/transformers) `VisionEncoderDecoderModel` and `Trainer`.

## License

[MIT](LICENSE) © 2026 Divya J
