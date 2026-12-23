"""Add pretrained multilingual speech features (x_*, XLS-R) to a table made by features.py.

Usage: python embed.py data/trial_features.csv
"""
import sys
from multiprocessing import get_context

import pandas as pd
import torch
from transformers import AutoModel

from features import SR, load_audio

MODEL, REVISION = "facebook/wav2vec2-xls-r-300m", "1a640f32ac3e39899438a2931f9924c02f080a54"
LAYER = 12  # middle of 24, fixed in advance: choosing the best layer on 121 clips would fit noise
CHUNK = 20 * SR  # keeps memory use bounded on long clips


def load():
    global model
    torch.set_num_threads(4)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, num_hidden_layers=LAYER).eval()
    model.encoder.layer_norm = torch.nn.Identity()  # trained for the output of layer 24, not 12


@torch.inference_mode()
def embed(path):
    y = torch.from_numpy(load_audio(path).copy())
    y = (y - y.mean()) / (y.std() + 1e-7)
    parts = [p for p in y.split(CHUNK) if len(p) >= SR // 10]
    frames = torch.cat([model(p[None]).last_hidden_state[0] for p in parts])
    return frames.mean(0).numpy()


if __name__ == "__main__":
    table = sys.argv[1]
    df = pd.read_csv(table)
    with get_context("spawn").Pool(2, load) as pool:
        X = pd.DataFrame(pool.map(embed, df.path, chunksize=1)).add_prefix("x_")
    pd.concat([df.filter(regex="^(?!x_)"), X], axis=1).to_csv(table, index=False)
    print(f"{table}: {X.shape[1]} speech features for {len(X)} clips")
