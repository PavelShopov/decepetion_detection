"""Self-check on synthetic data with a known answer: python tests/test_evaluate.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from evaluate import cross_validate, speaker_normalised, transfer
from features import runs

rng = np.random.default_rng(0)


def clips(speakers, per, signal, offset=0.0):
    g = np.repeat([f"P{i:02d}" for i in range(speakers)], per)
    y = np.tile([0, 1], speakers * per // 2)
    X = rng.normal(size=(len(g), 8)) + np.repeat(rng.normal(size=(speakers, 8)) * 3, per, axis=0) + offset
    X[:, 0] += signal * y
    X[:, 3] += signal * y
    X[:, 6] += signal * y
    names = ["a_1", "a_2", "a_3", "v_1", "v_2", "v_3", "x_1", "x_2"]
    return pd.concat([pd.DataFrame({"path": range(len(g)), "label": y, "group": g}), pd.DataFrame(X, columns=names)], axis=1)


assert list(runs([0, 1, 1, 0, 1])) == [2, 1] and len(runs([0, 0])) == 0

# Every group stays on one side of each split.
df = clips(12, 10, 3)
for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(df, df.label, df.group):
    assert not set(df.group[train]) & set(df.group[test])

X = speaker_normalised(df.filter(regex="^[av]_"), df.group)
assert np.allclose(X.groupby(df.group.to_numpy()).mean(), 0)

y, g = df.label.to_numpy(), df.group.to_numpy()
assert (cross_validate(X, y, g, "logistic", LeaveOneGroupOut()) == y).mean() > 0.9  # finds a real signal
noise = clips(12, 10, 0)
Xn = speaker_normalised(noise.filter(regex="^[av]_"), noise.group)
assert 0.3 < (cross_validate(Xn, y, g, "logistic", LeaveOneGroupOut()) == y).mean() < 0.7  # invents none

mk = clips(6, 10, 3, offset=20)
mk.loc[0, ["v_1", "v_2", "v_3"]] = np.nan  # a clip with no face must not break anything
transfer(df, mk)
print("ok")
