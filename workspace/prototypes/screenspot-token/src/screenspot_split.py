"""
Stratified k-fold split of ScreenSpot, by *screenshot* (file_name).

Why split by file_name and not by sample:
  Multiple instructions can target the same screenshot.  If the same screenshot
  appears in both train and test, the model can memorise element positions
  from training and the test score is inflated.

Stratification:
  Within each (data_source × data_type) subset, split screenshots into K folds.
  This keeps the per-subset class balance consistent across all folds and
  matches the original test distribution.

Output per fold:
  (train_samples, test_samples) — each a list of screenspot sample dicts (the
  same dicts produced by load_screenspot()), with extra fields `mem_token`
  added so they can flow directly into NativeGroundingDataset.

Train/test scope:
  Only `web_*` and `mobile_*` subsets participate in train/test for LoRA and
  TokMem (4-token TokMem has no desktop tokens).  Desktop samples are kept
  separately and only used by Base evaluation as a reference.
"""

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import KFold


TRAINED_SUBSETS = ("web_text", "web_icon", "mobile_text", "mobile_icon")
DESKTOP_SUBSETS = ("desktop_text", "desktop_icon")


def _file_name_of(sample: Dict) -> str:
    """Best-effort screenshot identifier."""
    img = sample.get("image")
    if isinstance(img, dict):
        path = img.get("path")
        if path:
            return path
    # Fall back to data_source + bbox-free hash of the bytes? Use instruction-free key:
    # Group by (data_source, image_bytes_id) — for parquet, dict["path"] is normally set.
    return f"{sample.get('data_source','?')}::unknown"


def _attach_mem_tokens(samples: List[Dict]) -> List[Dict]:
    """Add `mem_token` field used by NativeGroundingDataset(use_mem_token=True)."""
    for s in samples:
        s["mem_token"] = f"<MEM_{s['platform']}_{s['element_type']}>"
    return samples


def make_kfold_splits(
    samples: List[Dict],
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[List[Tuple[List[Dict], List[Dict]]], List[Dict]]:
    """Build K stratified folds of ScreenSpot, split by screenshot.

    Returns:
        folds: list of length n_splits, each (train_samples, test_samples) for
               the trained subsets (web/mobile only).
        desktop_samples: all desktop samples (kept aside for Base reference).
    """
    _attach_mem_tokens(samples)

    # Bucket samples per subset, keyed by screenshot file_name
    by_subset_screenshot: Dict[str, Dict[str, List[Dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    desktop_samples: List[Dict] = []
    for s in samples:
        sk = s["subset_key"]
        if sk in DESKTOP_SUBSETS:
            desktop_samples.append(s)
            continue
        if sk in TRAINED_SUBSETS:
            by_subset_screenshot[sk][_file_name_of(s)].append(s)

    # For each subset, build a sorted list of unique screenshots and KFold them.
    # Then map fold→(train_screenshots, test_screenshots) per subset.
    per_subset_folds: Dict[str, List[Tuple[List[str], List[str]]]] = {}
    for sk, scr_to_samples in by_subset_screenshot.items():
        screenshots = sorted(scr_to_samples.keys())
        rng = np.random.RandomState(seed)
        rng.shuffle(screenshots)
        kf = KFold(n_splits=n_splits, shuffle=False)  # already shuffled
        per_subset_folds[sk] = [
            ([screenshots[i] for i in tr], [screenshots[i] for i in te])
            for tr, te in kf.split(screenshots)
        ]

    # Compose folds across subsets
    folds: List[Tuple[List[Dict], List[Dict]]] = []
    for fold_idx in range(n_splits):
        train, test = [], []
        for sk in TRAINED_SUBSETS:
            scr_to_samples = by_subset_screenshot[sk]
            tr_scr, te_scr = per_subset_folds[sk][fold_idx]
            for scr in tr_scr:
                train.extend(scr_to_samples[scr])
            for scr in te_scr:
                test.extend(scr_to_samples[scr])
        # Shuffle within fold for training-loop randomness
        rng = np.random.RandomState(seed + fold_idx)
        rng.shuffle(train)
        folds.append((train, test))

    return folds, desktop_samples


def summarize_split(folds, desktop_samples):
    """Print per-fold and per-subset sample counts for sanity checking."""
    print(f"Desktop samples (Base reference only): {len(desktop_samples)}")
    for i, (tr, te) in enumerate(folds):
        per_tr = defaultdict(int)
        per_te = defaultdict(int)
        for s in tr:
            per_tr[s["subset_key"]] += 1
        for s in te:
            per_te[s["subset_key"]] += 1
        print(f"\nFold {i+1}:  train={len(tr)}  test={len(te)}")
        for sk in TRAINED_SUBSETS:
            print(f"    {sk:<14} train={per_tr[sk]:<5} test={per_te[sk]}")
