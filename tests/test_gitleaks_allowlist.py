"""The .gitleaks.toml allowlist must hide only whole sha256-digest lines, never a key that shares a line with one.

Until 2026-12-25 the digest regex was unanchored, so any key on the same line as a "*_sha256" digest was hidden
(in a minified JSON file, that is the whole file). Each case copies a real file holding digest lines into a temp
dir, plants fake keys (built at run time, so this file holds no key-shaped literal) on a fresh line and on a digest
line, and checks that gitleaks reports every plant while the untouched copy stays clean.
Skipped when gitleaks is not installed.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import string
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".gitleaks.toml"
GITLEAKS = shutil.which("gitleaks") or str(Path.home() / ".local" / "bin" / "gitleaks")
DIGEST = re.compile(r'"[a-z_]*sha256"\s*:\s*"[0-9a-f]{64}"')

COVERED = [
    "data/manifests/shakespeare.json",
    "data/sample/shakespeare/manifest.json",
    "contracts/examples/model_artifact.lm-byte-small-2822813d-s0.json",
]

pytestmark = pytest.mark.skipif(not os.access(GITLEAKS, os.X_OK), reason="gitleaks not installed")


def scan(root: Path, tmp: Path) -> list[int]:
    report = tmp / f"{root.name}.json"
    subprocess.run([GITLEAKS, "dir", ".", "--config", str(CONFIG), "--redact", "--no-banner", "--log-level", "error",
                    "--exit-code", "0", "--report-format", "json", "--report-path", str(report)],
                   cwd=root, check=True, capture_output=True)
    return sorted({f["StartLine"] for f in json.loads(report.read_text())})


def fake_key(seed: str) -> str:
    """A fake value from a fixed seed, not a random draw: about 1 random value in 60 contains one of the generic
    rule's stopwords and is never reported, which made a random plant flaky. Seeded values are the same every run."""
    rng = random.Random(seed)
    alnum = string.ascii_letters + string.digits
    return "".join(rng.choice(alnum) for _ in range(32))


@pytest.mark.parametrize("rel", COVERED)
def test_keys_next_to_a_digest_are_still_caught(rel: str, tmp_path: Path) -> None:
    original = (ROOT / rel).read_text()
    lines = original.rstrip("\n").split("\n")
    digest_line = next(i for i, ln in enumerate(lines) if DIGEST.search(ln))

    clean = tmp_path / "clean"
    (clean / rel).parent.mkdir(parents=True)
    (clean / rel).write_text(original)
    assert scan(clean, tmp_path) == [], "the digest lines stay allowlisted"

    same_line = list(lines)
    same_line[digest_line] += f' "api_key": "{fake_key("plant-key")}",'
    fresh = same_line + [f'"gh_token": "ghp_{fake_key("plant-gh")}{fake_key("plant-gh-tail")[:4]}",']
    planted = tmp_path / "planted"
    (planted / rel).parent.mkdir(parents=True)
    (planted / rel).write_text("\n".join(fresh) + "\n")
    assert scan(planted, tmp_path) == [digest_line + 1, len(fresh)], "both plants are reported"
