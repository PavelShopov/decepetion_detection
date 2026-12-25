"""Write data/trial.csv and data/mk.csv: one row per clip with path, label (1 = lie) and group."""
import re
from pathlib import Path

import pandas as pd

TRIAL = Path("data/real_life_trial/Real-life_Deception_Detection_2016")
MK = Path("data/mk")
MK_NAME = re.compile(r"(P\d+)_([TL])_\d+\.\w+")


def trial():
    readme = (TRIAL / "README.txt").read_text(errors="replace")
    rows = re.findall(r"^\|\s*(trial_\w+?_\d+)\.mp4\s*\|([^|]*)\|", readme, re.M)
    out, seen = [], set()
    for clip, who in rows:
        if clip in seen:  # the README lists truth_008 twice and never truth_009
            assert clip == "trial_truth_008"
            clip = "trial_truth_009"
        seen.add(clip)
        lie = "_lie_" in clip
        path = TRIAL / "Clips" / ("Deceptive" if lie else "Truthful") / f"{clip}.mp4"
        # Group by court case, not person: it also keeps one courtroom's footage on one side of a split.
        out.append((str(path), int(lie), who.split("/")[-1].strip()))
    df = pd.DataFrame(out, columns=["path", "label", "group"])
    assert set(df.path) == {str(p) for p in TRIAL.glob("Clips/*/*.mp4")}
    return df


def macedonian():
    out = []
    for p in sorted(MK.glob("*")):
        m = MK_NAME.fullmatch(p.name)
        if not m:
            raise SystemExit(f"{p}: expected a name like P01_T_01.mp4 (T = truth, L = lie)")
        out.append((str(p), int(m[2] == "L"), m[1]))
    return pd.DataFrame(out, columns=["path", "label", "group"])


if __name__ == "__main__":
    for name, df in (("trial", trial()), ("mk", macedonian())):
        if len(df):
            df.to_csv(f"data/{name}.csv", index=False)
        print(f"{name}: {len(df)} clips, {df.label.sum()} lies, {df.group.nunique()} groups")
