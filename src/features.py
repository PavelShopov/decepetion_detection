"""Extract one row of audio (a_*) and video (v_*) features per clip, and the face track over time for deep.py.

Usage: python src/features.py data/trial.csv data/trial_features.csv    (also writes data/trial_face.npz)
"""
import subprocess
import sys
from multiprocessing import Pool

import cv2
import librosa
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import BaseOptions, vision

SR = 16000
FPS = 10  # enough to catch most blinks (100-400 ms)
MODEL = "models/face_landmarker.task"
HEAD = ["pitch", "yaw", "roll"]


def track_file(table, kind):
    """data/trial_features.csv, "face" -> data/trial_face.npz: one array (time, values) per clip path."""
    assert table.endswith("_features.csv"), f"{table}: the name must end in _features.csv"
    return table.removesuffix("features.csv") + f"{kind}.npz"


def runs(mask):
    """Lengths of consecutive True runs."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, int), 0]))
    return edges[1::2] - edges[::2]


def load_audio(path):
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True).stdout
    y = np.frombuffer(pcm, np.float32)
    if len(y) < SR:
        raise ValueError(f"{path}: less than one second of audio")
    return y


def audio_features(path):
    y = load_audio(path)
    hop = 512
    db = librosa.amplitude_to_db(librosa.feature.rms(y=y, hop_length=hop)[0], ref=np.max)
    speech = db > np.percentile(db, 95) - 25
    pauses = runs(~speech) * hop / SR
    pauses = pauses[pauses >= 0.25]
    seconds = len(y) / SR
    f0 = librosa.yin(y, fmin=65, fmax=400, sr=SR, hop_length=hop)[: len(speech)]
    semitones = 12 * np.log2(f0[speech[: len(f0)]] / 100)
    f = {
        "a_pause_ratio": pauses.sum() / seconds,
        "a_pauses_per_s": len(pauses) / seconds,
        "a_pause_mean": pauses.mean() if len(pauses) else 0.0,
        "a_energy_std": db[speech].std(),
        "a_pitch_mean": semitones.mean(),
        "a_pitch_std": semitones.std(),
    }
    frames = {
        "zcr": librosa.feature.zero_crossing_rate(y, hop_length=hop),
        "centroid": librosa.feature.spectral_centroid(y=y, sr=SR, hop_length=hop),
        "mfcc": librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, hop_length=hop)[1:],  # 0 is loudness
    }
    for name, m in frames.items():
        for i, row in enumerate(m[:, : len(speech)], 1):
            f[f"a_{name}{i}_mean"], f[f"a_{name}{i}_std"] = row[speech].mean(), row[speech].std()
    return f


def face_track(path):
    """Face expression, gaze and head angles at FPS, only for frames with a face; no rows if there is no usable face."""
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.VIDEO,
        num_faces=4, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    shapes, angles = [], []
    cap = cv2.VideoCapture(path)
    # Browser recordings can report an absurd frame rate, so sample by timestamp instead.
    next_ms, last_ms = 0.0, -1
    with vision.FaceLandmarker.create_from_options(options) as detector:
        while cap.grab():
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if ms < next_ms or int(ms) <= last_ms:
                continue
            next_ms, last_ms = ms + 1000 / FPS - 1, int(ms)
            ok, frame = cap.retrieve()
            if not ok:
                continue
            scale = 640 / max(frame.shape[:2])
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            r = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)
            if not r.face_landmarks:
                continue
            # shortcut: the largest face is taken as the speaker, use active-speaker detection if clips are crowded
            size = [np.ptp([p.x for p in f]) * np.ptp([p.y for p in f]) for f in r.face_landmarks]
            k = int(np.argmax(size))
            shapes.append({c.category_name: c.score for c in r.face_blendshapes[k]})
            angles.append(cv2.RQDecomp3x3(np.asarray(r.facial_transformation_matrixes[k])[:3, :3])[0])
    cap.release()
    if len(shapes) < 2 * FPS:
        return pd.DataFrame()
    s = pd.DataFrame(shapes).drop(columns="_neutral", errors="ignore")
    return s.join(pd.DataFrame(angles, columns=HEAD))


def video_features(track):
    """Statistics of a face track; {} if it is empty."""
    if track.empty:
        return {}
    s, a = track.drop(columns=HEAD), track[HEAD]
    f = {f"v_{c}_{stat}": v for stat in ("mean", "std") for c, v in getattr(s, stat)().items()}
    f |= {f"v_head_{c}_std": v for c, v in a.std().items()}
    f |= {f"v_head_{c}_speed": v for c, v in a.diff().abs().median().items()}
    blinks = runs((s.eyeBlinkLeft + s.eyeBlinkRight) / 2 > 0.5)
    f["v_blinks_per_s"] = len(blinks) / (len(s) / FPS)
    return f


def extract(path):
    track = face_track(path)
    return {"path": path} | audio_features(path) | video_features(track), track.to_numpy(np.float32)


if __name__ == "__main__":
    src, dst = sys.argv[1:]
    clips = pd.read_csv(src)
    with Pool(6) as pool:
        rows, tracks = zip(*pool.imap(extract, clips.path))
    np.savez_compressed(track_file(dst, "face"), **dict(zip(clips.path, tracks)))
    df = clips.merge(pd.DataFrame(rows), on="path", validate="1:1")
    df.to_csv(dst, index=False)
    print(f"{dst}: {df.shape[0]} clips, {df.filter(regex='^[av]_').shape[1]} features, "
          f"{df.filter(like='v_').isna().all(axis=1).sum()} without a usable face")
