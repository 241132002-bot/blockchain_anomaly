import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader import load_all
from features import extract_features
from anomaly_detector import AnomalyDetector
from visualize import (plot_roc, plot_confusion_matrix,
                       plot_score_distribution, plot_precision_recall,
                       plot_feature_importance)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Blockchain Anomaly Detection Pipeline"
    )
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Праг за класификация (default: 0.5)")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Епохи за GraphSAGE (default: 30)")
    parser.add_argument("--no-plots", action="store_true",
                        help="Пропусни генерирането на графики")
    return parser.parse_args()


def save_metrics(metrics: dict,
                 path: str = "results/metrics/metrics.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame([metrics]).to_csv(path, index=False)
    print(f"Метриките записани в: {path}")


def save_predictions(df: pd.DataFrame, scores: np.ndarray,
                     threshold: float,
                     path: str = "results/metrics/predictions.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = [c for c in ["txId", "label", "source"] if c in df.columns]
    out  = df[cols].copy()
    out["anomaly_score"] = scores
    out["is_anomaly"]    = (scores >= threshold).astype(int)
    out = out.sort_values("anomaly_score", ascending=False)
    out.to_csv(path, index=False)
    print(f"Предсказанията записани в: {path}")
    return out


def _norm(arr: np.ndarray) -> np.ndarray:
    mn, mx = arr.min(), arr.max()
    return (arr - mn) / (mx - mn + 1e-8)


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("  BLOCKCHAIN ANOMALY DETECTION")
    print("=" * 60)

    # ── 1. Зареждане на данни ─────────────────────────────────────
    print("\n[1/4] Зареждане на данни...")
    df, glassnode = load_all()
    if df.empty:
        print("Грешка: няма заредени данни.")
        sys.exit(1)

    # ── 2. Извличане на признаци ──────────────────────────────────
    print("\n[2/4] Извличане на признаци...")
    result = extract_features(df)
    X, y   = result["X"], result["y"]
    names  = result["feature_names"]

    # ── 3. Обучение и оценка ──────────────────────────────────────
    print("\n[3/4] Обучение на модели...")
    detector = AnomalyDetector(threshold=args.threshold)
    detector.fit(X, y)
    metrics = detector.evaluate(X, y)

    save_metrics(metrics)
    scores = detector.predict_scores(X)
    save_predictions(df, scores, args.threshold)

    # ── 4. Визуализация ───────────────────────────────────────────
    if not args.no_plots:
        print("\n[4/4] Генериране на графики...")

        import torch
        from models import build_graph, train_isolation_forest

        # Isolation Forest
        if_model, _, if_scores, _ = train_isolation_forest(X)
        if_norm                   = _norm(if_scores)

        # GraphSAGE от детектора
        data = build_graph(X, np.zeros(len(X)))
        detector.gs_model.eval()
        with torch.no_grad():
            out      = detector.gs_model(data.x, data.edge_index)
            gs_probs = torch.softmax(out, dim=1)[:, 1].numpy()

        # Autoencoder от детектора
        X_tensor = torch.tensor(X, dtype=torch.float32)
        detector.ae_model.eval()
        ae_scores = detector.ae_model.reconstruction_error(X_tensor).numpy()
        ae_norm   = _norm(ae_scores)

        # SVM scores
        svm_norm = _norm(-detector.svm_model.score_samples(X))

        # LOF scores
        lof_norm = _norm(detector.lof_scores)

        # Ансамбъл
        ensemble = (0.25 * if_norm  +
                    0.10 * svm_norm +
                    0.10 * lof_norm +
                    0.25 * ae_norm  +
                    0.30 * gs_probs)

        plot_roc(y, {
            "Isolation Forest": if_norm,
            "Autoencoder":      ae_norm,
            "GraphSAGE":        gs_probs,
            "Ансамбъл":         ensemble,
        })
        plot_confusion_matrix(
            y, (ensemble >= args.threshold).astype(int),
            title="Confusion Matrix — Ансамбъл"
        )
        plot_score_distribution(ensemble, y, threshold=args.threshold)
        plot_precision_recall(y, {
            "Isolation Forest": if_norm,
            "Autoencoder":      ae_norm,
            "GraphSAGE":        gs_probs,
            "Ансамбъл":         ensemble,
        })

        print("\nВсички графики записани в results/figures/")

    # ── Финален отчет ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ФИНАЛЕН ОТЧЕТ")
    print("=" * 60)
    print(f"  Транзакции анализирани : {len(df):,}")
    print(f"  Открити аномалии       : "
          f"{(scores >= args.threshold).sum():,}")
    print(f"  Precision              : {metrics['precision']:.3f}")
    print(f"  Recall                 : {metrics['recall']:.3f}")
    print(f"  F1                     : {metrics['f1']:.3f}")
    print(f"  AUC-ROC                : {metrics['auc']:.3f}")
    print("=" * 60)
    print("\nГотово! Резултатите са в папка results/")


if __name__ == "__main__":
    main()
