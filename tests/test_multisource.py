"""Self-check on synthetic data with a known answer: python tests/test_multisource.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from multisource import compare, sample

rng = np.random.default_rng(0)


def dataset(lies, truths, shared, own=0.0, own_value=0, offset=0.0):
    """Value 7 carries the lie signal every dataset shares; own_value carries one that exists only here."""
    y = np.r_[np.ones(lies, int), np.zeros(truths, int)]
    clips = []
    for label in y:
        x = rng.normal(size=(12, 8)) + offset
        x[:, 7] += shared * label
        x[:, own_value] += own * label
        clips.append({"speech": x.astype(np.float32)})
    return pd.DataFrame({"label": y, "group": np.arange(len(y)) % 20}), clips


# Draws are balanced and never repeat a clip, even from a lopsided dataset.
df, _ = dataset(90, 30, 1)
rows = sample(df, 40, rng)
assert df.label.to_numpy()[rows].sum() == 20 and len(set(rows)) == 40

# Each source has a strong private cue and a weak shared one: mixing sources must help.
target = dataset(100, 100, 1, offset=20)
several = compare(target, {n: dataset(80, 40 + 20 * i, 1, own=3, own_value=i, offset=5 * i) for i, n in enumerate("ABC")},
                  ["audio"], 5)
assert several["audio", "gain"] > 0.05

# No shared signal: mixing must not invent one.
nothing = compare(dataset(100, 100, 0), {n: dataset(60, 60, 0, own=3, own_value=i) for i, n in enumerate("ABC")}, ["audio"], 5)
assert 0.4 < nothing["audio", "ALL"] < 0.6 and abs(nothing["audio", "gain"]) < 0.07
print("ok")
