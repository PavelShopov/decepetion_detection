"""Self-check on synthetic data with a known answer: python tests/test_deep.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from deep import VARIANTS, cross_validate, fit, predict, restore, save, scale_stats, speaker_scaled, transfer

rng = np.random.default_rng(0)


def dataset(speakers, per, signal, offset=0.0):
    """Lies carry a short burst at a random moment of both tracks, so the network has to find it in time."""
    df = pd.DataFrame({"group": np.repeat([f"P{i:02d}" for i in range(speakers)], per), "label": np.tile([0, 1], speakers * per // 2)})
    clips = []
    for y in df.label:
        clip = {"speech": rng.normal(size=(rng.integers(20, 40), 6)), "face": rng.normal(size=(rng.integers(30, 60), 4))}
        for x in clip.values():
            at = rng.integers(len(x) - 8)
            x[at : at + 8, 0] += signal * y
        clips.append({k: (x + offset).astype(np.float32) for k, x in clip.items()})
    return df, clips


def accuracy(data, variant):
    df, clips = data
    y = df.label.to_numpy()
    preds, _ = cross_validate(clips, y, df.group.to_numpy(), variant, StratifiedGroupKFold, 1)
    return (preds == y).mean()


signal, noise = dataset(20, 10, 4), dataset(20, 10, 0)
found = [accuracy(data, v) for data in (signal, noise) for v in VARIANTS]
assert min(found[:3]) > 0.85, found  # finds a real signal
assert all(0.35 < a < 0.65 for a in found[3:]), found  # invents none

# Padding must not change a prediction, and a clip without a face must still get one.
df, clips = signal
clips[0]["face"] = clips[0]["face"][:0]
net = fit(clips, df.label, "both", 0)
assert (predict(net, clips, "both") == np.concatenate([predict(net, [c], "both") for c in clips])).all()

# Saved networks and scaling come back unchanged.
stats = scale_stats(clips)
with tempfile.NamedTemporaryFile(suffix=".pt") as f:
    save(f.name, {"both": net}, stats)
    nets, again = restore(f.name)
assert all(np.array_equal(a, b) for k in stats for a, b in zip(stats[k], again[k]))
assert (predict(nets["both"], clips, "both") == predict(net, clips, "both")).all()

# Each speaker is centred on their own clips.
parts = speaker_scaled(clips, df.group)
assert np.allclose(np.concatenate([c["speech"] for c in parts[:10]]).mean(0), 0, atol=1e-4)

# A different microphone (offset) breaks nothing once speakers are normalised.
result = transfer(signal, dataset(6, 10, 4, offset=20), repeats=1)
assert result["both", "normalised"] > 0.85 and result["both", "adapted"] > 0.85
print("ok")
