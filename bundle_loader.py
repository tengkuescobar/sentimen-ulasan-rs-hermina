# -*- coding: utf-8 -*-
"""Helper untuk memuat handover bundle (ZIP/folder), modul inference.py, dan artefak penelitian."""

from __future__ import annotations

import importlib
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_DIR_NAME = "hermina_handover_bundle"
BUNDLE_ZIP_NAME = "hermina_handover_bundle.zip"
RAW_DATASET_NAME = "Review_Hermina.csv"

LABEL_ORDER = ["Negative", "Neutral", "Positive"]
LABEL_ID_TO_NAME = {0: "Negative", 1: "Neutral", 2: "Positive"}


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Ekstrak archive ZIP secara aman tanpa path traversal."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_root = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (target_dir / member.filename).resolve()
            if not member_path.is_relative_to(target_root):
                raise ValueError(f"Path ZIP tidak valid: {member.filename}")
            zf.extract(member, target_dir)


def ensure_bundle_ready(base_dir: Path = BASE_DIR) -> tuple[Path, str]:
    """Pastikan artefak model IndoBERT dan inference.py siap digunakan.

    Jika folder `hermina_handover_bundle/` belum ada atau tidak lengkap, fungsi ini
    otomatis mengekstrak `hermina_handover_bundle.zip`.
    """
    bundle_dir = base_dir / BUNDLE_DIR_NAME
    zip_path = base_dir / BUNDLE_ZIP_NAME

    model_file = bundle_dir / "saved_model" / "selected_model" / "model.safetensors"
    inference_file = bundle_dir / "src" / "inference.py"

    if model_file.exists() and inference_file.exists():
        source_note = (
            f"{BUNDLE_DIR_NAME}/ (sesuai {BUNDLE_ZIP_NAME})"
            if zip_path.exists()
            else f"{BUNDLE_DIR_NAME}/"
        )
        return bundle_dir, source_note

    if zip_path.exists():
        _safe_extract_zip(zip_path, bundle_dir)
        if model_file.exists() and inference_file.exists():
            return bundle_dir, f"Diekstrak otomatis dari {BUNDLE_ZIP_NAME}"

    raise FileNotFoundError(
        "Artefak model IndoBERT tidak ditemukan. Pastikan folder "
        f"'{BUNDLE_DIR_NAME}/' atau file '{BUNDLE_ZIP_NAME}' tersedia di {base_dir}."
    )


def get_inference_module(bundle_dir: Path):
    """Impor modul `src/inference.py` langsung dari handover bundle."""
    src_dir = str((bundle_dir / "src").resolve())
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return importlib.import_module("inference")


def load_hermina_predictor(bundle_dir: Path, device: str | None = None):
    """Muat predictor IndoBERT terpilih menggunakan `load_predictor` dari `inference.py`."""
    inference_mod = get_inference_module(bundle_dir)
    model_dir = bundle_dir / "saved_model" / "selected_model"
    return inference_mod.load_predictor(model_dir, device=device)


def predict_review(text: str, predictor: Any, bundle_dir: Path) -> dict[str, Any]:
    """Jalankan inferensi satu ulasan menggunakan `predict_sentiment` dan `normalize_text`."""
    inference_mod = get_inference_module(bundle_dir)
    normalized = inference_mod.normalize_text(text, predictor.lexicon)
    if not normalized:
        raise ValueError("Teks ulasan kosong setelah pra-pemrosesan. Masukkan kalimat yang bermakna.")

    t0 = time.perf_counter()
    raw_result = inference_mod.predict_sentiment(text, predictor)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    probs = {label: float(raw_result["probabilities"][label]) for label in LABEL_ORDER}
    return {
        "text_raw": text.strip(),
        "text_normalized": normalized,
        "label": raw_result["label"],
        "label_id": int(raw_result["label_id"]),
        "confidence": float(raw_result["confidence"]),
        "probabilities": probs,
        "model_version": raw_result.get("model_version", "indobert-hermina-v1"),
        "latency_ms": float(latency_ms),
    }


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_bundle_metadata(bundle_dir: Path) -> dict[str, Any]:
    """Muat file JSON konfigurasi dan metadata model terpilih."""
    selected_dir = bundle_dir / "saved_model" / "selected_model"
    results_dir = bundle_dir / "results"
    configs_dir = bundle_dir / "configs"

    return {
        "selection": _read_json(selected_dir / "selection_metadata.json"),
        "inference_config": _read_json(selected_dir / "inference_config.json"),
        "classification_report": _read_json(selected_dir / "classification_report.json"),
        "label_mapping": _read_json(selected_dir / "label_mapping.json"),
        "normalization_lexicon": _read_json(selected_dir / "normalization_lexicon.json"),
        "experiment_config": _read_json(configs_dir / "experiment_config.json"),
        "run_manifest": _read_json(results_dir / "final_run_manifest.json"),
    }


def load_research_tables(bundle_dir: Path) -> dict[str, pd.DataFrame]:
    """Muat tabel hasil eksperimen dari folder `results/` dan `saved_model/`."""
    selected_dir = bundle_dir / "saved_model" / "selected_model"
    results_dir = bundle_dir / "results"

    split_df = _read_csv(results_dir / "split_manifest.csv")
    if not split_df.empty and "label" in split_df.columns:
        split_df["sentiment"] = split_df["label"].map(LABEL_ID_TO_NAME)

    return {
        "split_manifest": split_df,
        "test_predictions": _read_csv(selected_dir / "predictions_test.csv"),
        "metrics_summary": _read_csv(results_dir / "metrics_summary_mean_sd.csv"),
        "metrics_per_seed": _read_csv(results_dir / "metrics_per_seed.csv"),
        "data_audit": _read_csv(results_dir / "data_audit.csv"),
        "training_history": _read_csv(selected_dir / "training_history.csv"),
        "token_importance": _read_csv(results_dir / "token_occlusion_importance.csv"),
    }


def load_dataset_sample(
    base_dir: Path = BASE_DIR,
    n: int = 25,
    random_state: int = 42,
) -> pd.DataFrame:
    """Ambil sampel ulasan tidak kosong dari `Review_Hermina.csv` untuk demo batch."""
    csv_path = base_dir / RAW_DATASET_NAME
    if not csv_path.exists():
        return pd.DataFrame(columns=["text", "stars"])
    df = pd.read_csv(csv_path)
    if "text" not in df.columns:
        return pd.DataFrame(columns=["text", "stars"])
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 3]
    sample_n = min(int(n), len(df))
    return df.sample(n=sample_n, random_state=random_state).reset_index(drop=True)
