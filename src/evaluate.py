"""Evaluate lie detection from extracted features.

python src/evaluate.py data/trial_features.csv                         English, no case in both train and test
python src/evaluate.py data/trial_features.csv data/mk_features.csv    transfer to Macedonian
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODALITIES = {"audio": "^a_", "video": "^v_", "both": "^[av]_", "speech": "^x_"}
# Settings are fixed in advance: tuning on 121 clips would mostly fit noise.
MODELS = {
    "majority": lambda: DummyClassifier(),
    "logistic": lambda: LogisticRegression(alpha=100, max_iter=5000),
    "forest": lambda: RandomForestClassifier(300, min_samples_leaf=3, random_state=0),
}


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), MODELS[model]())


def cross_validate(X, y, groups, model, splitter):
    pred = np.empty(len(y), int)
    for train, test in splitter.split(X, y, None if isinstance(splitter, StratifiedKFold) else groups):
        pred[test] = pipeline(model).fit(X.iloc[train], y[train]).predict(X.iloc[test])
    return pred


def report(name, y, preds, groups):
    """Mean over repeats, with a 95% interval from resampling whole groups (clips of one group are not independent)."""
    preds = np.atleast_2d(preds)
    correct = (preds == y).mean(axis=0)
    f1 = np.mean([f1_score(y, p, average="macro") for p in preds])
    per_group = pd.DataFrame({"c": correct, "g": groups}).groupby("g").c.agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(0).integers(len(per_group), size=(5000, len(per_group)))
    boot = per_group[pick].sum(axis=1)
    lo, hi = np.percentile(boot[:, 0] / boot[:, 1], [2.5, 97.5])
    print(f"{name:<34} accuracy {correct.mean():.3f} [{lo:.3f}, {hi:.3f}]  macro-F1 {f1:.3f}")
    return correct.mean()


def english(df, repeats=5):
    y, g = df.label.to_numpy(), df.group.to_numpy()
    for title, Splitter in (("Grouped by case", StratifiedGroupKFold), ("Random split (LEAKY, for comparison only)", StratifiedKFold)):
        print(f"\n{title}")
        for modality, columns in MODALITIES.items():
            for model in MODELS:
                if model == "majority" and modality != "both":
                    continue
                preds = Parallel(n_jobs=repeats)(
                    delayed(cross_validate)(df.filter(regex=columns), y, g, model, Splitter(5, shuffle=True, random_state=r))
                    for r in range(repeats))
                report(f"{modality} / {model}", y, preds, g)


def speaker_normalised(X, groups):
    """Z-score per speaker. Uses that speaker's other clips but never their labels."""
    by = X.groupby(np.asarray(groups))
    return ((X - by.transform("mean")) / by.transform("std").replace(0, np.nan)).fillna(0)


def standardised(X):
    return ((X - X.mean()) / X.std().replace(0, np.nan)).fillna(0)


def transfer(en, mk):
    y_en, y_mk, g = en.label.to_numpy(), mk.label.to_numpy(), mk.group.to_numpy()
    print(f"\nEnglish -> Macedonian ({len(mk)} clips, {mk.group.nunique()} speakers)")
    for modality, columns in MODALITIES.items():
        E, M = en.filter(regex=columns), mk.filter(regex=columns)
        En, Mn = standardised(E), speaker_normalised(M, g)
        for model in ("logistic", "forest"):
            name = f"{modality} / {model} / "
            report(name + "unchanged", y_mk, pipeline(model).fit(E, y_en).predict(M), g)
            report(name + "normalised", y_mk, pipeline(model).fit(En, y_en).predict(Mn), g)
            adapted = np.empty(len(mk), int)
            for train, test in LeaveOneGroupOut().split(Mn, y_mk, g):
                X = pd.concat([En, Mn.iloc[train]])
                weight = np.r_[np.full(len(En), 1 / len(En)), np.full(len(train), 1 / len(train))] * len(X) / 2
                clf = pipeline(model)
                clf.fit(X, np.r_[y_en, y_mk[train]], **{f"{clf.steps[-1][0]}__sample_weight": weight})
                adapted[test] = clf.predict(Mn.iloc[test])
            report(name + "adapted", y_mk, adapted, g)
            report(name + "mk only", y_mk, cross_validate(Mn, y_mk, g, model, LeaveOneGroupOut()), g)


if __name__ == "__main__":
    tables = [pd.read_csv(p) for p in sys.argv[1:]]
    english(tables[0])
    if len(tables) > 1:
        transfer(*tables)
