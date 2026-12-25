"""Neural network for lie detection from speech (XLS-R) and face tracks over time.

python src/deep.py data/trial_features.csv                         English, no case in both train and test
python src/deep.py data/trial_features.csv data/mk_features.csv    transfer to Macedonian
"""
import sys

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from torch import nn

from evaluate import report
from features import track_file

VARIANTS = {"audio": ["speech"], "video": ["face"], "both": ["speech", "face"]}
# Fixed in advance, like the settings in evaluate.py. No early stopping, so nothing is ever chosen by looking at test clips.
HIDDEN, DROPOUT, EPOCHS, BATCH, RATE, DECAY = 32, 0.5, 30, 16, 1e-3, 1e-2
REPEATS = 5
JOBS = 8


class Branch(nn.Module):
    """One track -> one vector: project each step, look at its neighbours, average the steps by learned attention."""

    def __init__(self, size):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(size, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT))
        self.neighbours = nn.Sequential(nn.Conv1d(HIDDEN, HIDDEN, 5, padding=2), nn.GELU())
        self.attention = nn.Linear(HIDDEN, 1)

    def forward(self, x, mask):
        h = self.project(x) * mask
        h = self.neighbours(h.mT).mT
        weight = self.attention(h).masked_fill(mask == 0, -1e9).softmax(1) * mask  # all zero if there is no face
        return (weight * h).sum(1)


class Network(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.branches = nn.ModuleList(Branch(s) for s in sizes)
        self.decide = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(HIDDEN * len(sizes), 1))

    def forward(self, tracks):
        return self.decide(torch.cat([b(*t) for b, t in zip(self.branches, tracks)], 1))[:, 0]


def load(table):
    """The table and its clips; a clip is {"speech": (time, values), "face": (time, values)}."""
    df = pd.read_csv(table)
    speech, face = (np.load(track_file(table, kind)) for kind in ("speech", "face"))
    clips = [{"speech": speech[p], "face": face[p]} for p in df.path]
    width = max(c["face"].shape[1] for c in clips)
    for c in clips:
        if not len(c["face"]):
            c["face"] = np.zeros((0, width), np.float32)
    return df, clips


def scale_stats(clips):
    """Mean and deviation of every value over all steps. Never uses labels."""
    stats = {}
    for kind in clips[0]:
        x = np.concatenate([c[kind] for c in clips])
        stats[kind] = (x.mean(0), x.std(0) + 1e-6) if len(x) else (0, 1)
    return stats


def scaled(clips, by=None, stats=None):
    """Z-score every value with `stats`, or those of `by` (default: the clips themselves)."""
    stats = stats or scale_stats(by or clips)
    return [{k: ((c[k] - m) / s).astype(np.float32) for k, (m, s) in stats.items()} for c in clips]


def speaker_scaled(clips, groups):
    """Z-score per speaker. Uses that speaker's other clips but never their labels."""
    out = [None] * len(clips)
    for rows in pd.Series(range(len(clips))).groupby(np.asarray(groups)).groups.values():
        for i, c in zip(rows, scaled([clips[i] for i in rows])):
            out[i] = c
    return out


def batch(clips, kinds):
    """Pad to the longest clip; the mask is 1 on real steps."""
    out = []
    for k in kinds:
        x = torch.zeros(len(clips), max(1, *(len(c[k]) for c in clips)), clips[0][k].shape[1])
        mask = torch.zeros(*x.shape[:2], 1)
        for i, c in enumerate(clips):
            x[i, : len(c[k])], mask[i, : len(c[k])] = torch.from_numpy(c[k]), 1
        out.append((x, mask))
    return out


def fit(clips, y, variant, seed, weight=None):
    torch.set_num_threads(1)  # joblib already runs one process per core
    torch.manual_seed(seed)
    kinds = VARIANTS[variant]
    y = torch.tensor(np.asarray(y), dtype=torch.float32)
    weight = torch.ones(len(y)) if weight is None else torch.as_tensor(weight, dtype=torch.float32)
    net = Network([clips[0][k].shape[1] for k in kinds])
    optimiser = torch.optim.AdamW(net.parameters(), RATE, weight_decay=DECAY)
    tracks = batch(clips, kinds)
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(y)).split(BATCH):
            steps = [max(1, int(mask[rows].sum(1).max())) for _, mask in tracks]  # no padding beyond this batch
            part = [(x[rows, :n], mask[rows, :n]) for (x, mask), n in zip(tracks, steps)]
            loss = nn.functional.binary_cross_entropy_with_logits(net(part), y[rows], weight[rows])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    return net.eval()


@torch.inference_mode()
def predict(net, clips, variant):
    return np.concatenate([(net(batch(clips[i : i + BATCH], VARIANTS[variant])) > 0).int().numpy()
                           for i in range(0, len(clips), BATCH)])


def train_and_predict(train, y, test, variant, seed, weight=None):
    known = scaled(train)
    net = fit(known, y, variant, seed, weight)
    return predict(net, scaled(test, by=train), variant), (predict(net, known, variant) == y).mean()


def save(path, nets, stats):
    """Weights of every network and the scaling they were trained with."""
    torch.save({"stats": {k: [torch.from_numpy(x) for x in s] for k, s in stats.items()},
                "nets": {v: net.state_dict() for v, net in nets.items()}}, path)


def restore(path):
    saved = torch.load(path, weights_only=True)
    stats = {k: [x.numpy() for x in s] for k, s in saved["stats"].items()}
    nets = {}
    for v, weights in saved["nets"].items():
        nets[v] = Network([len(stats[k][0]) for k in VARIANTS[v]])
        nets[v].load_state_dict(weights)
        nets[v].eval()
    return nets, stats


def take(clips, rows):
    return [clips[i] for i in rows]


def cross_validate(clips, y, groups, variant, Splitter, repeats):
    """Predictions of every repeat, and the mean accuracy on the training clips."""
    folds = [(r, train, test) for r in range(repeats) for train, test in
             Splitter(5, shuffle=True, random_state=r).split(np.zeros(len(y)), y, None if Splitter is StratifiedKFold else groups)]
    done = Parallel(n_jobs=JOBS)(
        delayed(train_and_predict)(take(clips, train), y[train], take(clips, test), variant, r) for r, train, test in folds)
    preds = np.empty((repeats, len(y)), int)
    for (r, _, test), (pred, _) in zip(folds, done):
        preds[r, test] = pred
    return preds, np.mean([fitted for _, fitted in done])


def english(df, clips, repeats=REPEATS):
    """Same splits as evaluate.py, so the two are directly comparable."""
    y, g = df.label.to_numpy(), df.group.to_numpy()
    for title, Splitter in (("Grouped by case", StratifiedGroupKFold), ("Random split (LEAKY, for comparison only)", StratifiedKFold)):
        print(f"\n{title}")
        for variant in VARIANTS:
            preds, fitted = cross_validate(clips, y, g, variant, Splitter, repeats)
            report(f"{variant} / network", y, preds, g)
            print(f"{'':<34} accuracy on its own training clips {fitted:.3f}")


def adapt(source, y_source, target, y_target, groups, variant, repeats):
    """Train on the source plus all target speakers but one, each side with equal total weight; test on that one."""
    folds = [(r, *fold) for r in range(repeats) for fold in LeaveOneGroupOut().split(np.zeros(len(y_target)), y_target, groups)]
    n = len(source)
    done = Parallel(n_jobs=JOBS)(delayed(train_and_predict)(
        source + take(target, train), np.r_[y_source, y_target[train]], take(target, test), variant, r,
        np.r_[np.full(n, 1 / n), np.full(len(train), 1 / len(train))] * (n + len(train)) / 2) for r, train, test in folds)
    preds = np.empty((repeats, len(y_target)), int)
    for (r, _, test), (pred, _) in zip(folds, done):
        preds[r, test] = pred
    return preds


def transfer(source, target, repeats=REPEATS):
    (en, E), (mk, M) = source, target
    y_en, y_mk, g = en.label.to_numpy(), mk.label.to_numpy(), mk.group.to_numpy()
    En, Mn = scaled(E), speaker_scaled(M, g)
    print(f"\nTransfer to {len(mk)} clips, {mk.group.nunique()} speakers")
    out = {}
    for variant in VARIANTS:
        plain = {"unchanged": (E, M), "normalised": (En, Mn)}
        done = Parallel(n_jobs=JOBS)(delayed(train_and_predict)(train, y_en, test, variant, r)
                                     for train, test in plain.values() for r in range(repeats))
        preds = {name: [p for p, _ in done[i * repeats : (i + 1) * repeats]] for i, name in enumerate(plain)}
        preds["adapted"] = adapt(En, y_en, Mn, y_mk, g, variant, repeats)
        for name, p in preds.items():
            out[variant, name] = report(f"{variant} / network / {name}", y_mk, p, g)
    return out


if __name__ == "__main__":
    data = [load(p) for p in sys.argv[1:]]
    english(*data[0])
    if len(data) > 1:
        transfer(*data)
