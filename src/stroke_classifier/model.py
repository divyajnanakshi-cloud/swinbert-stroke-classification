"""Video encoder-decoder with per-attribute classification heads.

Architecture (SwinBERT-style video-to-text model, with a TimeSformer encoder):

* **Encoder** - TimeSformer (``facebook/timesformer-base-finetuned-k600``) turns 16
  frames into spatio-temporal tokens.
* **Decoder** - GPT-2 with cross-attention generates a text description of the
  stroke (``"squat_position: ..., leg_stance: ..."``).
* **Heads** - one linear classifier per technique attribute on the pooled encoder
  tokens; these give the final per-attribute predictions.

Training minimises ``lm_loss_weight * LM loss + cls_loss_weight * sum(CE per attribute)``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

HEADS_FILE = "classifier_heads.pt"
META_FILE = "stroke_model.json"


def pool_tokens(hidden: torch.Tensor, mode: str = "mean") -> torch.Tensor:
    """Reduce encoder tokens ``[B, N, D]`` to one vector per clip ``[B, D]``."""
    if mode == "mean":
        return hidden.mean(dim=1)
    if mode == "cls":
        return hidden[:, 0]
    if mode == "last":
        return hidden[:, -1]
    raise ValueError(f"Unknown pooling mode {mode!r}")


def multi_head_loss(logits: dict[str, torch.Tensor], class_labels: torch.Tensor) -> torch.Tensor:
    """Sum of cross-entropy losses, one per attribute (column ``i`` of ``class_labels``)."""
    return sum(F.cross_entropy(lg, class_labels[:, i]) for i, lg in enumerate(logits.values()))


class StrokeClassifier(nn.Module):
    """Wraps a ``VisionEncoderDecoderModel`` and adds attribute heads."""

    def __init__(
        self,
        base_model: nn.Module,
        num_classes: dict[str, int],
        pooling: str = "mean",
        lm_loss_weight: float = 1.0,
        cls_loss_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.base = base_model
        self.pooling = pooling
        self.lm_loss_weight = lm_loss_weight
        self.cls_loss_weight = cls_loss_weight
        hidden = base_model.config.encoder.hidden_size
        # nn.ModuleDict keys cannot contain "." - attribute names are sanitised.
        self.attributes = list(num_classes)
        self.heads = nn.ModuleDict({self._key(a): nn.Linear(hidden, n) for a, n in num_classes.items()})

    @staticmethod
    def _key(attr: str) -> str:
        return attr.replace(".", "_").replace(" ", "_")

    def classify(self, encoder_hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        pooled = pool_tokens(encoder_hidden, self.pooling)
        return {a: self.heads[self._key(a)](pooled) for a in self.attributes}

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor | None = None,
        class_labels: torch.Tensor | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        if labels is not None:
            out = self.base(pixel_values=pixel_values, labels=labels)
            encoder_hidden, lm_loss = out.encoder_last_hidden_state, out.loss
        else:
            encoder_hidden, lm_loss = self.base.encoder(pixel_values=pixel_values).last_hidden_state, None
        logits = self.classify(encoder_hidden)

        loss = None
        if lm_loss is not None:
            loss = self.lm_loss_weight * lm_loss
        if class_labels is not None:
            cls_loss = self.cls_loss_weight * multi_head_loss(logits, class_labels)
            loss = cls_loss if loss is None else loss + cls_loss
        # "logits" holds the predicted class index per attribute ([B, num_attributes]) so the
        # HF Trainer can gather it for compute_metrics.
        return {"loss": loss, "logits": torch.stack([lg.argmax(-1) for lg in logits.values()], dim=-1)}

    @torch.no_grad()
    def predict(self, pixel_values: torch.Tensor) -> list[list[int]]:
        """Predicted class index per attribute for every clip in the batch."""
        self.eval()
        hidden = self.base.encoder(pixel_values=pixel_values).last_hidden_state
        logits = self.classify(hidden)
        return torch.stack([lg.argmax(-1) for lg in logits.values()], dim=-1).tolist()

    # ------------------------------------------------------------------ persistence
    def save(self, out_dir: str | Path) -> None:
        """Save the encoder-decoder (HF format), the heads and the model settings."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.base.save_pretrained(out_dir)
        torch.save(self.heads.state_dict(), out_dir / HEADS_FILE)
        meta = {
            "attributes": self.attributes,
            "num_classes": {a: self.heads[self._key(a)].out_features for a in self.attributes},
            "pooling": self.pooling,
            "lm_loss_weight": self.lm_loss_weight,
            "cls_loss_weight": self.cls_loss_weight,
        }
        (out_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_dir: str | Path, map_location: str | torch.device = "cpu") -> "StrokeClassifier":
        from transformers import VisionEncoderDecoderModel

        model_dir = Path(model_dir)
        meta = json.loads((model_dir / META_FILE).read_text(encoding="utf-8"))
        base = VisionEncoderDecoderModel.from_pretrained(model_dir)
        model = cls(base, meta["num_classes"], meta["pooling"], meta["lm_loss_weight"], meta["cls_loss_weight"])
        model.heads.load_state_dict(torch.load(model_dir / HEADS_FILE, map_location=map_location))
        return model


def build_base_model(encoder: str, decoder: str, tokenizer: Any) -> nn.Module:
    """Create a TimeSformer -> GPT-2 ``VisionEncoderDecoderModel`` from pretrained weights."""
    from transformers import VisionEncoderDecoderModel

    model = VisionEncoderDecoderModel.from_encoder_decoder_pretrained(encoder, decoder)
    configure_special_tokens(model, tokenizer)
    return model


def configure_special_tokens(model: nn.Module, tokenizer: Any) -> None:
    """Set the token ids the encoder-decoder needs to shift labels and generate."""
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
