"""Shared helpers for the training / evaluation scripts."""
from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
SEED = 42
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def env_info() -> dict:
    import os

    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "device": "CPU only"}


def save_results(name: str, payload: dict) -> Path:
    payload = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "environment": env_info(), **payload}
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float),
                    encoding="utf-8")
    print(f"saved {path}")
    return path


def classification_report_dict(y_true, y_pred, labels) -> dict:
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support)

    acc = accuracy_score(y_true, y_pred)
    out = {"n": len(y_true), "accuracy": round(acc, 4), "labels": list(labels)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                     average=avg, zero_division=0)
        out[f"precision_{avg}"] = round(p, 4)
        out[f"recall_{avg}"] = round(r, 4)
        out[f"f1_{avg}"] = round(f, 4)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 zero_division=0)
    out["per_class"] = {lab: {"precision": round(pp, 4), "recall": round(rr, 4),
                              "f1": round(ff, 4), "support": int(ss)}
                        for lab, pp, rr, ff, ss in zip(labels, p, r, f, s)}
    out["confusion_matrix"] = {"rows_true_cols_pred": list(labels),
                               "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}
    return out


def latency_stats(ms: list[float]) -> dict:
    import numpy as np

    a = np.asarray(ms)
    return {"n": len(a), "mean_ms": round(float(a.mean()), 3),
            "median_ms": round(float(np.median(a)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "max_ms": round(float(a.max()), 3)}


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t
