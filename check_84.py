"""Can a random split alone explain the 84% claimed by huggingface.co/sato2ru/lie-to-me-detector on the trial clips?

python check_84.py

Partial rebuild: 17 of its 27 features (12 voice, 5 language), following its app.py. The emotion, gaze and posture ones
are left out because they need DeepFace and a pose model. Its classifier and split are not published, so both are guesses.
"""
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from evaluate import pipeline
from features import load_audio

WORDS = {
    "first_person": {"i", "me", "my", "myself"},
    "hedging": {"maybe", "perhaps", "possibly", "might", "could"},
    "neg_emo_words": {"hate", "fear", "awful", "terrible", "horrible"},
    "certainty": {"absolutely", "definitely", "certainly", "always"},
}


def features(path):
    sr = 16000
    y = load_audio(path)[: 60 * sr]
    f0, voiced, _ = librosa.pyin(y, fmin=50, fmax=500, sr=sr)
    f0 = f0[voiced] if voiced.any() else np.array([150.0])
    speech = sum(e - s for s, e in librosa.effects.split(y, top_db=30))
    clip = Path(path)
    tokens = (clip.parents[2] / "Transcription" / clip.parent.name / f"{clip.stem}.txt").read_text(errors="replace").lower().split()
    return {
        "pitch_mean": np.nanmean(f0), "pitch_var": np.nanstd(f0),
        "pause_ratio": 1 - speech / len(y), "rms_var": librosa.feature.rms(y=y)[0].var(),
        **{f"mfcc_{i}": m.mean() for i, m in enumerate(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=8))},
        **{name: 100 * sum(t in words for t in tokens) / max(len(tokens), 1) for name, words in WORDS.items()},
        "word_count": len(tokens),
    }


def score(X, y, model, train, test):
    return accuracy_score(y[test], pipeline(model).fit(X.iloc[train], y[train]).predict(X.iloc[test]))


if __name__ == "__main__":
    from features import SR
    assert SR == 16000
    clips = pd.read_csv("data/trial.csv")
    y = clips.label.to_numpy()
    X = pd.DataFrame(Parallel(n_jobs=6)(delayed(features)(p) for p in clips.path))
    print(f"{X.shape[1]} features, {len(X)} clips, 200 splits with about 20% held out")
    for title, Splitter in (("random", StratifiedShuffleSplit), ("no shared case", GroupShuffleSplit)):
        splits = list(Splitter(200, test_size=0.2, random_state=0).split(X, y, clips.group))
        for model in ("logistic", "forest"):
            s = np.array(Parallel(n_jobs=6)(delayed(score)(X, y, model, *split) for split in splits))
            lo, hi = np.percentile(s, [2.5, 97.5])
            print(f"{title:<15} {model:<9} mean {s.mean():.3f}, 95% of splits {lo:.3f}-{hi:.3f}, reach 84%: {(s >= 0.84).mean():.1%}")
