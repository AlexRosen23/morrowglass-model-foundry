"""Half-precision copy of a trained model for the public web page (``web/site``), which runs it in the visitor's browser.

``make site-model`` writes two files:

- ``web/site/static/model/weights.bin``: every weight as little-endian float16, one tensor after another. It is not
  committed, like every other weight file in this project; its sha256 is.
- ``web/site/model.json``: the model's shape, where each tensor starts, hashes, the half-precision copy's score on the
  validation plays, and what PyTorch answers for a few prompts. ``web/site/tests`` holds the browser code to those answers.

Only the validation split is read. The test split stays locked.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from morrowglass.data.loader import TokenSplit, token_byte_lengths
from morrowglass.eval.metrics import evaluate_lm
from morrowglass.inference.generate import CachedDecoder
from morrowglass.model.transformer import ModelConfig, MorrowglassLM
from morrowglass.repro import REPO_ROOT, read_json, sha256_bytes, write_json
from morrowglass.tokenizer.tokenizers import ByteTokenizer
from morrowglass.train.trainer import load_model_from_checkpoint

SITE_RUN = "lm-byte-small-240f8c28-s0"  # the flagship recipe trained for 10,000 steps (the scratch-extended run)
SITE = REPO_ROOT / "web" / "site"
PROMPTS = ("HAMLET.\nTo be, or not to be", "O Romeo, ", "Enter the KING and his ")


def pack(model: MorrowglassLM) -> tuple[bytes, dict[str, dict[str, Any]]]:
    """All weights as float16, and each tensor's shape and start (counted in numbers, not bytes)."""
    cfg = model.cfg
    if cfg.bias or not cfg.tie_weights or cfg.pos_encoding != "learned" or not cfg.causal:
        raise ValueError("the browser engine only knows causal models with tied weights, learned positions and no biases")
    parts, index, start = [], {}, 0
    for name, p in model.named_parameters():  # tied weights appear once, as tok_emb.weight
        a = p.detach().cpu().numpy().astype("<f2")
        if not np.isfinite(a).all():
            raise ValueError(f"{name} does not fit in float16")
        index[name] = {"shape": list(a.shape), "start": start}
        parts.append(a.tobytes())
        start += a.size
    return b"".join(parts), index


def unpack(data: bytes, index: dict[str, dict[str, Any]], cfg: ModelConfig) -> MorrowglassLM:
    """The model a browser ends up with: the float16 numbers widened back to float32."""
    flat = np.frombuffer(data, dtype="<f2").astype(np.float32)
    model = MorrowglassLM(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            s = index[name]["start"]
            p.copy_(torch.from_numpy(flat[s : s + p.numel()].reshape(index[name]["shape"])))
    return model.eval()


@torch.no_grad()
def answers(model: MorrowglassLM, prompts: tuple[str, ...], new_bytes: int) -> list[dict[str, Any]]:
    """For each prompt: the bytes PyTorch picks when it always takes the likeliest one, and how likely each was."""
    out = []
    for prompt in prompts:
        ids = list(prompt.encode())
        dec = CachedDecoder(model)
        picked, bits = [], []
        for _ in range(min(new_bytes, model.cfg.block_size - len(ids))):
            logp = torch.log_softmax(dec.next_logits(ids).double(), -1)
            nxt = int(logp.argmax())
            picked.append(nxt)
            bits.append(round(float(-logp[nxt]) / math.log(2), 5))
            ids.append(nxt)
        out.append({"prompt": prompt, "picked": picked, "bits": bits})
    return out


def export(run_id: str, source: Path, out: Path = SITE) -> dict[str, Any]:
    """``source`` is the checkout that holds ``artifacts/`` and ``data/processed/`` (neither is in git)."""
    torch.set_num_threads(2)
    checkpoint = source / "artifacts" / "checkpoints" / run_id / "best.pt"
    model, state = load_model_from_checkpoint(checkpoint)
    summary = read_json(REPO_ROOT / "reports" / "runs" / run_id / "summary.json")
    data, index = pack(model)
    half = unpack(data, index, model.cfg)

    text = (source / "data" / "processed" / "shakespeare" / "val.txt").read_bytes()
    tok = ByteTokenizer()
    ids = np.asarray(tok.encode(text.decode()), dtype=np.int64)
    val = TokenSplit(ids=ids, byte_len=token_byte_lengths(tok), n_bytes=len(text), sha256=sha256_bytes(ids.tobytes()))
    recorded_split = read_json(REPO_ROOT / "reports" / "runs" / run_id / "metadata.json")["data"]["token_ids_sha256"]["val"]
    if val.sha256 != recorded_split:
        raise ValueError("this validation text is not the one the run was scored on")
    score = evaluate_lm(half, val, "cpu", ci=False)["bits_per_byte"]

    record = {
        "run_id": run_id,
        "step": state["step"],
        "checkpoint_sha256": summary["checkpoints"]["best"]["sha256"],
        "weights_sha256": sha256_bytes(data),
        "weights_bytes": len(data),
        "config": {k: getattr(model.cfg, k) for k in ("vocab_size", "block_size", "n_layer", "n_head", "d_model")}
        | {"d_ff": model.cfg.ff},
        "params": sum(p.numel() for p in model.parameters()),
        "val_bits_per_byte": {"recorded": summary["final"]["val"]["bits_per_byte"], "half_precision": score},
        "tensors": index,
        "answers": answers(half, PROMPTS, 200),
    }
    (out / "static" / "model").mkdir(parents=True, exist_ok=True)
    (out / "static" / "model" / "weights.bin").write_bytes(data)
    write_json(out / "model.json", record)
    return record


def main() -> None:
    p = argparse.ArgumentParser(description="Write the half-precision model for the public web page")
    p.add_argument("--run", default=SITE_RUN)
    p.add_argument("--source", type=Path, default=REPO_ROOT, help="checkout with artifacts/ and data/processed/")
    a = p.parse_args()
    r = export(a.run, a.source)
    print(f"{r['weights_bytes']:,} bytes, sha256 {r['weights_sha256'][:12]}…, validation bits per byte: "
          f"{r['val_bits_per_byte']['recorded']:.4f} recorded, {r['val_bits_per_byte']['half_precision']:.4f} in half precision")


if __name__ == "__main__":
    main()
