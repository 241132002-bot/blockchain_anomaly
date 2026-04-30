import numpy as np
import pandas as pd
from sklearn.metrics import (precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix)
import warnings
warnings.filterwarnings("ignore")


def _norm(scores: np.ndarray) -> np.ndarray:
    mn, mx = scores.min(), scores.max()
    return (scores - mn) / (mx - mn + 1e-8)


class AnomalyDetector:
    """
    Ансамблов детектор на аномалии:
    Isolation Forest + One-Class SVM + LOF + Autoencoder + GraphSAGE
    """

    def __init__(self, threshold: float = 0.5,
                 w_if:  float = 0.25,
                 w_svm: float = 0.10,
                 w_lof: float = 0.10,
                 w_ae:  float = 0.25,
                 w_gs:  float = 0.30):
        self.threshold = threshold
        self.w_if  = w_if
        self.w_svm = w_svm
        self.w_lof = w_lof
        self.w_ae  = w_ae
        self.w_gs  = w_gs

        self.if_model  = None
        self.svm_model = None
        self.lof_model = None
        self.ae_model  = None
        self.gs_model  = None
        self.is_fitted = False

    # ── Обучение ──────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray,
            edge_index: np.ndarray = None):
        from models import (train_isolation_forest, train_one_class_svm,
                            train_lof, train_autoencoder, train_graphsage)

        print("=" * 50)
        print("ОБУЧЕНИЕ НА АНСАМБЛОВ ДЕТЕКТОР")
        print("=" * 50)

        self.if_model,  _, self.if_scores,  _ = train_isolation_forest(X)
        self.svm_model, _, self.svm_scores, _ = train_one_class_svm(X)
        self.lof_model, _, self.lof_scores, _ = train_lof(X)
        self.ae_model,  _, self.ae_scores,  _ = train_autoencoder(X, y)
        self.gs_model,     self.gs_probs, self.gs_metrics = train_graphsage(
            X, y, edge_index=edge_index, epochs=30
        )

        self.X_train   = X
        self.is_fitted = True
        print("\nОбучението завърши успешно.")
        return self

    # ── Предсказване ──────────────────────────────────────────────────────────

    def predict_scores(self, X: np.ndarray,
                       edge_index: np.ndarray = None) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Моделът не е обучен. Извикай .fit() първо.")

        import torch
        from models import build_graph

        # Isolation Forest
        if_scores = -self.if_model.score_samples(X)
        if_norm   = _norm(if_scores)

        # One-Class SVM
        svm_scores = -self.svm_model.score_samples(X)
        svm_norm   = _norm(svm_scores)

        # LOF — използваме запазените scores от обучение
        # (LOF novelty=False не поддържа predict на нови данни)
        if len(X) == len(self.lof_scores):
            lof_norm = _norm(self.lof_scores)
        else:
            lof_norm = np.zeros(len(X))

        # Autoencoder
        X_tensor  = __import__("torch").tensor(X, dtype=__import__("torch").float32)
        self.ae_model.eval()
        ae_scores = self.ae_model.reconstruction_error(X_tensor).numpy()
        ae_norm   = _norm(ae_scores)

        # GraphSAGE
        data = build_graph(X, np.zeros(len(X)), edge_index)
        self.gs_model.eval()
        with __import__("torch").no_grad():
            out      = self.gs_model(data.x, data.edge_index)
            gs_probs = __import__("torch").softmax(out, dim=1)[:, 1].numpy()

        # Претеглен ансамбъл
        scores = (self.w_if  * if_norm  +
                  self.w_svm * svm_norm +
                  self.w_lof * lof_norm +
                  self.w_ae  * ae_norm  +
                  self.w_gs  * gs_probs)
        return scores

    def predict(self, X: np.ndarray,
                edge_index: np.ndarray = None) -> np.ndarray:
        scores = self.predict_scores(X, edge_index)
        return (scores >= self.threshold).astype(int)

    # ── Оценка ────────────────────────────────────────────────────────────────

    def evaluate(self, X: np.ndarray, y: np.ndarray,
                 edge_index: np.ndarray = None) -> dict:
        scores = self.predict_scores(X, edge_index)
        preds  = (scores >= self.threshold).astype(int)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y, preds, average="binary", zero_division=0
        )
        auc = roc_auc_score(y, scores) if y.sum() > 0 else 0.0
        cm  = confusion_matrix(y, preds)

        metrics = {
            "precision": precision,
            "recall":    recall,
            "f1":        f1,
            "auc":       auc,
            "tp": int(cm[1, 1]),
            "fp": int(cm[0, 1]),
            "tn": int(cm[0, 0]),
            "fn": int(cm[1, 0]),
        }

        self._print_metrics(metrics)
        return metrics

    def _print_metrics(self, m: dict):
        print("\n" + "=" * 50)
        print("РЕЗУЛТАТИ НА АНСАМБЛОВИЯ ДЕТЕКТОР")
        print("=" * 50)
        print(f"  Precision : {m['precision']:.3f}")
        print(f"  Recall    : {m['recall']:.3f}")
        print(f"  F1        : {m['f1']:.3f}")
        print(f"  AUC-ROC   : {m['auc']:.3f}")
        print(f"  TP={m['tp']}  FP={m['fp']}  "
              f"TN={m['tn']}  FN={m['fn']}")
        print("=" * 50)

    # ── Топ аномалии ──────────────────────────────────────────────────────────

    def top_anomalies(self, X: np.ndarray, df: pd.DataFrame,
                      n: int = 20) -> pd.DataFrame:
        scores = self.predict_scores(X)
        result = df.copy()
        result["anomaly_score"] = scores
        result["is_anomaly"]    = (scores >= self.threshold).astype(int)

        cols = [c for c in ["txId", "anomaly_score", "is_anomaly",
                             "label", "source"] if c in result.columns]
        return (result.sort_values("anomaly_score", ascending=False)
                      .head(n)[cols])


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_all
    from features import extract_features

    df, gl = load_all()
    result = extract_features(df)
    X, y   = result["X"], result["y"]

    # Само Elliptic за тест
    mask  = df["source"].values == "elliptic"
    X_ell = X[mask]
    y_ell = y[mask]

    detector = AnomalyDetector(threshold=0.5)
    detector.fit(X_ell, y_ell)
    metrics = detector.evaluate(X_ell, y_ell)

    print("\nТОП 10 АНОМАЛИИ:")
    top = detector.top_anomalies(X_ell, df[mask].reset_index(drop=True))
    print(top.to_string(index=False))