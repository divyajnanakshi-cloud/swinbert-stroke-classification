"""Smoke test of the full model with tiny random configs (no downloads, CPU, seconds)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from stroke_classifier.model import StrokeClassifier, multi_head_loss, pool_tokens  # noqa: E402


def tiny_base():
    from transformers import (
        GPT2Config,
        GPT2LMHeadModel,
        TimesformerConfig,
        TimesformerModel,
        VisionEncoderDecoderModel,
    )

    enc = TimesformerModel(TimesformerConfig(image_size=32, patch_size=16, num_frames=4, hidden_size=32,
                                             num_hidden_layers=1, num_attention_heads=2, intermediate_size=64))
    dec = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_positions=16, n_embd=32, n_layer=1, n_head=2,
                                     add_cross_attention=True, is_decoder=True))
    model = VisionEncoderDecoderModel(encoder=enc, decoder=dec)
    model.config.decoder_start_token_id = 0
    model.config.pad_token_id = 0
    return model


def test_pool_tokens():
    h = torch.arange(24, dtype=torch.float).view(2, 3, 4)
    assert torch.equal(pool_tokens(h, "cls"), h[:, 0])
    assert torch.equal(pool_tokens(h, "last"), h[:, -1])
    assert torch.allclose(pool_tokens(h, "mean"), h.mean(1))
    with pytest.raises(ValueError):
        pool_tokens(h, "max")


def test_multi_head_loss_is_sum_of_ce():
    logits = {"a": torch.zeros(2, 3), "b": torch.zeros(2, 2)}
    loss = multi_head_loss(logits, torch.tensor([[0, 1], [2, 0]]))
    expected = torch.log(torch.tensor(3.0)) + torch.log(torch.tensor(2.0))
    assert loss.item() == pytest.approx(expected.item())


def test_forward_backward_save_load(tmp_path):
    torch.manual_seed(0)
    model = StrokeClassifier(tiny_base(), {"leg_stance": 2, "overall lift": 3})
    pixels = torch.randn(2, 4, 3, 32, 32)
    labels = torch.tensor([[5, 6, 7, -100], [8, 9, -100, -100]])
    class_labels = torch.tensor([[0, 2], [1, 0]])

    out = model(pixel_values=pixels, labels=labels, class_labels=class_labels)
    assert out["logits"].shape == (2, 2)
    out["loss"].backward()
    # The classification heads must receive gradient.
    assert model.heads["leg_stance"].weight.grad.abs().sum() > 0
    assert model.heads["overall_lift"].weight.grad.abs().sum() > 0

    model.save(tmp_path)
    restored = StrokeClassifier.load(tmp_path)
    assert restored.predict(pixels) == model.predict(pixels)
