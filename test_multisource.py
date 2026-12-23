"""Self-check on synthetic data with a known answer: python test_multisource.py"""
import numpy as np
import pandas as pd

from multisource import compare, sample

rng = np.random.default_rng(0)


def dataset(lies, truths, shared, own=0.0, own_column=0, offset=0.0):
    """Column 7 carries the lie signal every dataset shares; own_column carries one that exists only here."""
    y = np.r_[np.ones(lies, int), np.zeros(truths, int)]
    X = rng.normal(size=(len(y), 8)) + offset
    X[:, 7] += shared * y
    X[:, own_column] += own * y
    return pd.concat([pd.DataFrame({"label": y, "group": np.arange(len(y)) % 20}),
                      pd.DataFrame(X, columns=[f"a_{i}" for i in range(8)])], axis=1)


# Draws are balanced and never repeat a clip, even from a lopsided dataset.
df = dataset(90, 30, 1)
rows = sample(df, 40, rng)
assert df.label.to_numpy()[rows].sum() == 20 and len(set(rows)) == 40

# Each source has a strong private cue and a weak shared one: mixing sources must help.
target = dataset(100, 100, 1.5, offset=20)
several = compare(target, {n: dataset(80, 40 + 20 * i, 1.5, own=4, own_column=i, offset=5 * i) for i, n in enumerate("ABC")})
assert several["audio", "gain"] > 0.05

# No shared signal: mixing must not invent one.
nothing = compare(dataset(100, 100, 0), {n: dataset(60, 60, 0, own=4, own_column=i) for i, n in enumerate("ABC")})
assert 0.4 < nothing["audio", "ALL"] < 0.6 and abs(nothing["audio", "gain"]) < 0.07
print("ok")
