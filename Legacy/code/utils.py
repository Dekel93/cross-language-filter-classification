import os
import json
import math
from typing import Dict, List, Optional, Tuple, Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def load_label_list(
    filter_inventory_csv: str,
    drop_categories: Optional[List[str]] = None,
) -> List[str]:
    """Load label space from filter inventory.

    - Uses `value_en` as label string
    - Drops rows with empty values and any categories in `drop_categories`
    - Preserves CSV order for determinism
    """
    if drop_categories is None:
        drop_categories = ["Hotel Name"]

    df = pd.read_csv(filter_inventory_csv)
    if "value_en" not in df.columns or "category" not in df.columns:
        raise ValueError("filter_inventory.csv must contain 'category' and 'value_en' columns")

    df = df[~df["value_en"].isna()]
    if drop_categories:
        df = df[~df["category"].isin(drop_categories)]

    labels: List[str] = []
    seen = set()
    for value in df["value_en"].astype(str).tolist():
        val = value.strip()
        if not val:
            continue
        if val not in seen:
            labels.append(val)
            seen.add(val)
    if not labels:
        raise ValueError("No labels found after processing filter_inventory.csv")
    return labels


def flatten_label_values(label_dict: Dict[str, List[str]]) -> List[str]:
    """Flatten the per-category labels into a simple list of label strings."""
    flat: List[str] = []
    for values in label_dict.values():
        if not isinstance(values, list):
            continue
        for v in values:
            if isinstance(v, str) and v.strip():
                flat.append(v.strip())
    return flat


def encode_labels_multi_hot(label_values: List[str], label_list: List[str]) -> np.ndarray:
    """Encode list of label strings into a multi-hot vector aligned to `label_list`."""
    vec = np.zeros(len(label_list), dtype=np.int64)
    index_of = {lab: i for i, lab in enumerate(label_list)}
    for v in label_values:
        idx = index_of.get(v)
        if idx is not None:
            vec[idx] = 1
    return vec


def load_synthetic_json(
    json_path: str,
    label_list: List[str],
    text_key: str = "query",
    labels_key: str = "labels",
) -> pd.DataFrame:
    """Load synthetic JSON dataset and return a DataFrame with columns: text, labels_vec.

    Expects items like: {"query": str, "labels": {category: [values...]}}.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for item in data:
        text = item.get(text_key, "")
        labels_dict = item.get(labels_key, {}) or {}
        flat_values = flatten_label_values(labels_dict)
        vec = encode_labels_multi_hot(flat_values, label_list)
        rows.append({"text": text, "labels_vec": vec})

    df = pd.DataFrame(rows)
    return df


def train_val_test_split(
    df: pd.DataFrame,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be in (0,1)")
    if not 0 <= val_frac < 1:
        raise ValueError("val_frac must be in [0,1)")
    if train_frac + val_frac >= 1:
        raise ValueError("train_frac + val_frac must be < 1")

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df = df.iloc[n_train:n_train + n_val].reset_index(drop=True)
    test_df = df.iloc[n_train + n_val:].reset_index(drop=True)
    return train_df, val_df, test_df


def compute_pos_weight(y: np.ndarray) -> torch.Tensor:
    """Compute per-class pos_weight for BCEWithLogitsLoss: neg/pos.

    If a class has zero positives, set weight to 1.0 (no reweighting) to avoid inf.
    """
    if not isinstance(y, np.ndarray):
        y = np.asarray(y)
    positives = y.sum(axis=0).astype(np.float64)
    total = y.shape[0]
    negatives = total - positives
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(positives > 0, negatives / np.maximum(positives, 1.0), 1.0)
    w = np.nan_to_num(w, nan=1.0, posinf=1.0, neginf=1.0)
    return torch.tensor(w, dtype=torch.float32)


def f1_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, average: str = "macro") -> float:
    y_pred = (y_prob >= threshold).astype(int)
    return float(f1_score(y_true, y_pred, average=average, zero_division=0))


def threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[Iterable[float]] = None,
    average: str = "macro",
) -> Tuple[float, float]:
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.linspace(0.1, 0.9, 17)]
    best_t, best_score = 0.5, -math.inf
    for t in thresholds:
        score = f1_at_threshold(y_true, y_prob, t, average=average)
        if score > best_score:
            best_t, best_score = t, score
    return best_t, best_score


def batched(items: List, batch_size: int) -> Iterable[List]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def compute_metrics_from_logits(logits: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= threshold).astype(int)
    macro = f1_score(labels, preds, average="macro", zero_division=0)
    micro = f1_score(labels, preds, average="micro", zero_division=0)
    exact = (preds == labels).all(axis=1).mean()
    return {"macro_f1": float(macro), "micro_f1": float(micro), "exact_match": float(exact)}


