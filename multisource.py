"""Does training on several datasets transfer better than training on one, with the same number of clips?

python multisource.py TARGET_features.csv SOURCE1_features.csv SOURCE2_features.csv ...

The target is only ever tested on. Rotate it to leave each dataset out in turn; Macedonian must only be a target.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from evaluate import MODALITIES, pipeline, report, standardised

REPEATS = 50


def sample(df, n, rng):
    """Row positions of n clips, half lies and half truths, so the label ratio cannot reveal the dataset."""
    y = df.label.to_numpy()
    return np.concatenate([rng.choice(np.flatnonzero(y == label), n // 2, replace=False) for label in (0, 1)])


def predict(sources, Xs, X_target, n, seed):
    """Train on n clips split equally over the sources."""
    rng = np.random.default_rng(seed)
    rows = [sample(df, n // len(sources), rng) for df in sources]
    X = pd.concat([X.iloc[r] for X, r in zip(Xs, rows)])
    y = np.concatenate([df.label.to_numpy()[r] for df, r in zip(sources, rows)])
    return pipeline("logistic").fit(X, y).predict(X_target)


def compare(target, sources, repeats=REPEATS):
    """Accuracy per modality of each single source and of all sources together, at equal training size."""
    assert len(sources) > 1, "need at least two sources"
    names = list(sources)
    k = len(names)
    # Largest size every single source can supply, divisible into balanced equal shares.
    n = min(2 * df.label.value_counts().reindex([0, 1], fill_value=0).min() for df in sources.values()) // (2 * k) * 2 * k
    assert n, "every source needs lies and truths"
    y, g = target.label.to_numpy(), target.group.to_numpy()
    print(f"{n} training clips each time, {repeats} random draws, tested on {len(y)} clips from {len(set(g))} groups")
    out = {}
    for modality, columns in MODALITIES.items():
        tables = [target, *sources.values()]
        if any(df.filter(regex=columns).empty for df in tables):
            print(f"{modality}: skipped, not extracted for every dataset")
            continue
        # Each dataset is scaled by itself, without labels, to remove differences in microphone and camera.
        X_target, *Xs = [standardised(df.filter(regex=columns)) for df in tables]
        runs = {name: ([sources[name]], [X]) for name, X in zip(names, Xs)} | {"ALL": (list(sources.values()), Xs)}
        correct = {}
        for name, (dfs, X) in runs.items():
            preds = np.array(Parallel(n_jobs=4)(delayed(predict)(dfs, X, X_target, n, s) for s in range(repeats)))
            out[modality, name] = report(f"{modality} / {name}", y, preds, g)
            correct[name] = (preds == y).mean(axis=0)
        # Paired on the same test clips, which is much more precise than comparing the two intervals.
        diff = correct["ALL"] - np.mean([correct[name] for name in names], axis=0)
        per_group = pd.DataFrame({"d": diff, "g": g}).groupby("g").d.agg(["sum", "size"]).to_numpy()
        boot = per_group[np.random.default_rng(0).integers(len(per_group), size=(5000, len(per_group)))].sum(axis=1)
        lo, hi = np.percentile(boot[:, 0] / boot[:, 1], [2.5, 97.5])
        out[modality, "gain"] = diff.mean()
        print(f"{modality} / ALL minus average single: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    if any(Path(p).name.startswith("mk") for p in sys.argv[2:]):
        raise SystemExit("Macedonian clips are the final test: use them only as the target")
    compare(pd.read_csv(sys.argv[1]), {Path(p).stem.removesuffix("_features"): pd.read_csv(p) for p in sys.argv[2:]})
