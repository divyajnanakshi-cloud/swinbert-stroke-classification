"""Fine-tune the TimeSformer -> GPT-2 model with attribute heads.

Usage::

    python -m stroke_classifier.train --config configs/default.yaml
    python -m stroke_classifier.train --set train.epochs=5 train.output_dir=outputs/quick
"""

from __future__ import annotations

import argparse
import inspect
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stroke_classifier.config import load_config
from stroke_classifier.labels import LABELS_FILE, LabelSpace
from stroke_classifier.metrics import attribute_metrics

log = logging.getLogger(__name__)


def make_compute_metrics(attributes: list[str]):
    """``compute_metrics`` for the HF Trainer (predictions are class indices)."""

    def compute(eval_pred: Any) -> dict[str, float]:
        preds = eval_pred.predictions
        preds = preds[0] if isinstance(preds, tuple) else preds
        class_labels = eval_pred.label_ids[1]
        return attribute_metrics(np.asarray(class_labels), np.asarray(preds), attributes)

    return compute


def _training_arguments(t: dict[str, Any]):
    from transformers import TrainingArguments

    kwargs = dict(
        output_dir=t["output_dir"],
        num_train_epochs=t["epochs"],
        learning_rate=float(t["learning_rate"]),
        weight_decay=t["weight_decay"],
        per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["batch_size"],
        dataloader_num_workers=t["num_workers"],
        logging_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        label_names=["labels", "class_labels"],
        report_to=t.get("report_to", "none"),
        save_safetensors=False,  # the encoder-decoder shares tied GPT-2 weights
    )
    # transformers renamed evaluation_strategy -> eval_strategy in v4.41
    key = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments).parameters else "evaluation_strategy"
    kwargs[key] = "epoch"
    return TrainingArguments(**kwargs)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from transformers import AutoImageProcessor, AutoTokenizer, EarlyStoppingCallback, Trainer

    from stroke_classifier.dataset import StrokeClipDataset, StrokeCollator
    from stroke_classifier.model import StrokeClassifier, build_base_model
    from stroke_classifier.video import processor_input_size

    cfg = load_config(args.config, args.set)
    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    split_dir = Path(d["split_dir"])
    train_df = pd.read_csv(split_dir / "train.csv")
    val_df = pd.read_csv(split_dir / "val.csv")

    # Label vocab from train + val so validation never meets an unseen class.
    labels = LabelSpace.from_records(pd.concat([train_df, val_df]).to_dict("records"), cfg["attributes"])
    log.info("Classes per attribute: %s", labels.num_classes())

    processor = AutoImageProcessor.from_pretrained(m["encoder"])
    size = processor_input_size(processor)
    tokenizer = AutoTokenizer.from_pretrained(m["decoder"])
    tokenizer.pad_token = tokenizer.eos_token

    ds_kwargs = dict(label_space=labels, num_frames=m["num_frames"], size=size,
                     mean=processor.image_mean, std=processor.image_std)
    train_ds = StrokeClipDataset(train_df, **ds_kwargs)
    val_ds = StrokeClipDataset(val_df, **ds_kwargs)

    model = StrokeClassifier(
        build_base_model(m["encoder"], m["decoder"], tokenizer),
        labels.num_classes(),
        pooling=m["pooling"],
        lm_loss_weight=m["lm_loss_weight"],
        cls_loss_weight=m["cls_loss_weight"],
    )

    trainer = Trainer(
        model=model,
        args=_training_arguments(t),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=StrokeCollator(tokenizer, m["max_text_length"]),
        compute_metrics=make_compute_metrics(labels.attributes),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=t["early_stopping_patience"])],
    )
    trainer.train()

    best_dir = Path(t["output_dir"]) / "best"
    model.save(best_dir)
    tokenizer.save_pretrained(best_dir)
    processor.save_pretrained(best_dir)
    labels.save(best_dir / LABELS_FILE)
    log.info("Validation metrics: %s", trainer.evaluate())
    log.info("Best model saved to %s", best_dir)


if __name__ == "__main__":
    main()
