"""Does training on several datasets transfer better than training on one, with the same number of clips?

python src/multisource.py TARGET_features.csv SOURCE1_features.csv SOURCE2_features.csv ...

The target is only ever tested on. Rotate it to leave each dataset out in turn; Macedonian must only be a target.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from deep import JOBS, VARIANTS, load, scaled, take, train_and_predict
from evaluate import report

REPEATS = 10


def sample(df, n, rng):
    """Row positions of n clips, half lies and half truths, so the label ratio cannot reveal the dataset."""
    y = df.label.to_numpy()
    return np.concatenate([rng.choice(np.flatnonzero(y == label), n // 2, replace=False) for label in (0, 1)])


def draw(sources, n, seed):
    """n training clips split equally over the sources."""
    rng = np.random.default_rng(seed)
    clips, y = [], []
    for df, c in sources:
        rows = sample(df, n // len(sources), rng)
        clips += take(c, rows)
        y.append(df.label.to_numpy()[rows])
    return clips, np.concatenate(y)


def compare(target, sources, variants=VARIANTS, repeats=REPEATS):
    """Accuracy per variant of each single source and of all sources together, at equal training size."""
    assert len(sources) > 1, "need at least two sources"
    names = list(sources)
    k = len(names)
    # Largest size every single source can supply, divisible into balanced equal shares.
    n = min(2 * df.label.value_counts().reindex([0, 1], fill_value=0).min() for df, _ in sources.values()) // (2 * k) * 2 * k
    assert n, "every source needs lies and truths"
    df, clips = target
    y, g = df.label.to_numpy(), df.group.to_numpy()
    print(f"{n} training clips each time, {repeats} random draws, tested on {len(y)} clips from {len(set(g))} groups")
    # Each dataset is scaled by itself, without labels, to remove differences in microphone and camera.
    clips = scaled(clips)
    sources = {name: (d, scaled(c)) for name, (d, c) in sources.items()}
    runs = {name: [s] for name, s in sources.items()} | {"ALL": list(sources.values())}
    out = {}
    for variant in variants:
        done = Parallel(n_jobs=JOBS)(delayed(train_and_predict)(*draw(s, n, seed), clips, variant, seed)
                                     for s in runs.values() for seed in range(repeats))
        correct = {}
        for i, name in enumerate(runs):
            preds = np.array([p for p, _ in done[i * repeats : (i + 1) * repeats]])
            out[variant, name] = report(f"{variant} / {name}", y, preds, g)
            correct[name] = (preds == y).mean(axis=0)
        # Paired on the same test clips, which is much more precise than comparing the two intervals.
        diff = correct["ALL"] - np.mean([correct[name] for name in names], axis=0)
        per_group = pd.DataFrame({"d": diff, "g": g}).groupby("g").d.agg(["sum", "size"]).to_numpy()
        boot = per_group[np.random.default_rng(0).integers(len(per_group), size=(5000, len(per_group)))].sum(axis=1)
        lo, hi = np.percentile(boot[:, 0] / boot[:, 1], [2.5, 97.5])
        out[variant, "gain"] = diff.mean()
        print(f"{variant} / ALL minus average single: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    if any(Path(p).name.startswith("mk") for p in sys.argv[2:]):
        raise SystemExit("Macedonian clips are the final test: use them only as the target")
    compare(load(sys.argv[1]), {Path(p).stem.removesuffix("_features"): load(p) for p in sys.argv[2:]})
