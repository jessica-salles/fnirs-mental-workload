"""
Turn the continuous fNIRS recordings into a simple table of features.

Data
----
Tufts fNIRS to Mental Workload dataset (fNIRS2MW), CC-BY-4.0:
https://tufts-hci-lab.github.io/code_and_datasets/fNIRS2MW.html
Folder used: fNIRS_data/band_pass_filtered/whole_data (one CSV per participant, 68 participants).

Each file has 8 signal columns sampled at 5.2 Hz and a `label` column (0 = 0-back ... 3 = 3-back).
Each participant did 16 task blocks of 426 samples (about 82 seconds) in a fixed order.

What this script does
---------------------
For every block it skips the first 50 samples (about 10 s, because the blood-flow response takes a few
seconds to appear), then cuts two non-overlapping 30-second windows (150 samples each).
For every window and signal column it computes two numbers:
- the mean (is oxygenation higher or lower during the window?)
- the slope (is it going up or down?)

Outputs
-------
- data/processed/features.csv       one row per window: participant, block, window, label, 16 features
- data/processed/features_overlapping.csv  same features from overlapping windows (a new window every ~3 s);
                                    used only to show how a random split can leak information
- data/processed/block_average.csv  average signal over each block, by workload level (for plots)

Usage
-----
    python src/prepare_features.py <path_to_whole_data_folder>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SIGNALS = ["AB_I_O", "AB_PHI_O", "AB_I_DO", "AB_PHI_DO", "CD_I_O", "CD_PHI_O", "CD_I_DO", "CD_PHI_DO"]
SAMPLING_RATE = 5.2      # samples per second
BLOCK_LENGTH = 426       # samples per task block
N_BLOCKS = 16
SKIP = 50                # about 10 seconds
WINDOW = 150             # about 30 seconds
OUT = Path(__file__).resolve().parents[1] / "data" / "processed"


def slope(values: np.ndarray) -> float:
    """Slope of a straight line fitted to the signal, in units per second."""
    time = np.arange(len(values)) / SAMPLING_RATE
    return np.polyfit(time, values, 1)[0]


def features_for_participant(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    assert len(data) == BLOCK_LENGTH * N_BLOCKS, f"unexpected length in {path.name}"
    participant = int(path.stem.split("_")[1])
    rows = []
    for block in range(N_BLOCKS):
        block_data = data.iloc[block * BLOCK_LENGTH:(block + 1) * BLOCK_LENGTH]
        assert block_data["label"].nunique() == 1
        for window in range(2):
            start = SKIP + window * WINDOW
            segment = block_data.iloc[start:start + WINDOW]
            row = {"participant": participant, "block": block, "window": window,
                   "label": int(block_data["label"].iloc[0])}
            for signal in SIGNALS:
                row[f"{signal}_mean"] = segment[signal].mean()
                row[f"{signal}_slope"] = slope(segment[signal].to_numpy())
            rows.append(row)
    return pd.DataFrame(rows)


def overlapping_features_for_participant(path: Path, step: int = 15) -> pd.DataFrame:
    """Windows of 30 s that start every `step` samples (~3 s), so neighbouring windows share most of their data."""
    data = pd.read_csv(path)
    participant = int(path.stem.split("_")[1])
    rows = []
    for block in range(N_BLOCKS):
        block_data = data.iloc[block * BLOCK_LENGTH:(block + 1) * BLOCK_LENGTH]
        for start in range(SKIP, BLOCK_LENGTH - WINDOW + 1, step):
            segment = block_data.iloc[start:start + WINDOW]
            row = {"participant": participant, "block": block, "start": start,
                   "label": int(block_data["label"].iloc[0])}
            for signal in SIGNALS:
                row[f"{signal}_mean"] = segment[signal].mean()
                row[f"{signal}_slope"] = slope(segment[signal].to_numpy())
            rows.append(row)
    return pd.DataFrame(rows)


def block_average(paths: list[Path]) -> pd.DataFrame:
    """Average signal at each second of a block, by workload level, across participants and blocks."""
    parts = []
    for path in paths:
        data = pd.read_csv(path)
        data["sample"] = np.tile(np.arange(BLOCK_LENGTH), N_BLOCKS)
        parts.append(data)
    allp = pd.concat(parts)
    avg = allp.groupby(["label", "sample"])[SIGNALS].mean().reset_index()
    avg["seconds"] = avg["sample"] / SAMPLING_RATE
    return avg


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    paths = sorted(Path(sys.argv[1]).glob("sub_*.csv"))
    assert len(paths) == 68, f"expected 68 participants, found {len(paths)}"
    OUT.mkdir(parents=True, exist_ok=True)
    features = pd.concat([features_for_participant(p) for p in paths], ignore_index=True)
    features.to_csv(OUT / "features.csv", index=False)
    overlapping = pd.concat([overlapping_features_for_participant(p) for p in paths], ignore_index=True)
    overlapping.round(6).to_csv(OUT / "features_overlapping.csv", index=False)
    block_average(paths).to_csv(OUT / "block_average.csv", index=False)
    print(f"{len(paths)} participants -> {len(features)} windows, {features.shape[1] - 4} features each")
