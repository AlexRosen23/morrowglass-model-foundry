"""The half-precision export behind the public web page (``web/site``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from morrowglass.browser_export import answers, pack, unpack
from morrowglass.model.transformer import ModelConfig, MorrowglassLM

FIXTURE = Path(__file__).parents[1] / "web" / "site" / "tests"
TINY = ModelConfig(vocab_size=256, block_size=32, n_layer=2, n_head=2, d_model=16)


def test_round_trip_keeps_every_weight_to_half_precision() -> None:
    torch.manual_seed(3)
    model = MorrowglassLM(TINY).eval()
    data, index = pack(model)
    assert len(data) == 2 * sum(p.numel() for p in model.parameters())
    back = dict(unpack(data, index, TINY).named_parameters())
    for name, p in model.named_parameters():
        assert torch.equal(back[name], p.half().float()), name


def test_models_the_browser_cannot_run_are_refused() -> None:
    with pytest.raises(ValueError, match="browser engine needs"):
        pack(MorrowglassLM(ModelConfig(vocab_size=8, block_size=8, n_layer=1, n_head=1, d_model=8, pos_encoding="none")))


def test_committed_small_model_still_gives_the_committed_answers() -> None:
    """The browser tests compare against these answers, so they must stay PyTorch's own."""
    f = json.loads((FIXTURE / "tiny.json").read_text())
    model = unpack((FIXTURE / "tiny.bin").read_bytes(), f["tensors"], ModelConfig.from_dict(f["config"]))
    for want in f["answers"]:
        got = answers(model, (want["prompt"],), len(want["picked"]))[0]
        assert got["picked"] == want["picked"]
        assert got["bits"] == pytest.approx(want["bits"], abs=1e-3)
