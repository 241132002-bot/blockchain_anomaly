import numpy as np
import pandas as pd
from sklearn.metrics import (precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix)
import warnings
warnings.filterwarnings("ignore")


class AnomalyDetector:
    """
    Главен клас за откриване на аномалии.
    Обединява Isolation Forest, Random Forest и GraphSAGE
    в един ансамблов pipeline.
    """

    def __init__(self, threshold: float = 0.5,
                 w_if: float = 0.2, w_rf: float = 0.5, w_gs: float = 0.3):
        self.threshold = threshold
        self.w_if = w_if
        self.w_rf = w_rf
        self.w_gs = w_gs

        self.if_model = None
        self.rf_model = None
        self.gs_model = None
        self.is_fitted = False

    # ── Обучение ──────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray,
            edge_index: np.ndarray = None):
        from models import (train_isolation_forest, train_random_forest,
                            train_graphsage)

        print("=" * 50)
        print("ОБУЧЕНИЕ НА АНСАМБЛОВ ДЕТЕКТОР")
        print("=" * 50)

        self.if_model, _, _        = train_isolation_forest(X)
        self.rf_model, self.rf_metrics = train_random_forest(X, y)
        self.gs_model, _, self.gs_metrics = train_graphsage(
            X, y, edge_index=edge_index, epochs=30
        )
        self.X_train = X
        self.is_fitted = True
        print("\nОбучението завърши успешно.")
        return self

    # ── Предсказване ──────────────────────────────────────────────────────────

    def predict_scores(self, X: np.ndarray,
                       edge_index: np.ndarray = None) -> np.ndarray:
        """Връща непрекъсната оценка за всяка транзакция [0, 1]."""
        if not self.is_fitted:
            raise RuntimeError("Моделът не е обучен. Извикай .fit() първо.")

        import torch
        from models import build_graph

        # Isolation Forest
        if_scores = -self.if_model.score_samples(X)
        if_norm   = ((if_scores - if_scores.min()) /
                     (if_scores.max() - if_scores.min() + 1e-8))

        # Random Forest
        rf_probs = self.rf_model.predict_proba(X)[:, 1]

        # GraphSAGE
        data = build_graph(X, np.zeros(len(X)), edge_index)
        self.gs_model.eval()
        with torch.no_grad():
            out = self.gs_model(data.x, data.edge_index)
            gs_probs = torch.softmax(out, dim=1)[:, 1].numpy()

        # Ансамбъл
        scores = (self.w_if * if_norm +
                  self.w_rf * rf_probs +
                  self.w_gs * gs_probs)
        return scores

    def predict(self, X: np.ndarray,
                edge_index: np.ndarray = None) -> np.ndarray:
        """Връща бинарна класификация: 1 = аномалия, 0 = нормална."""
        scores = self.predict_scores(X, edge_index)
        return (scores >= self.threshold).astype(int)

    # ── Оценка ────────────────────────────────────────────────────────────────

    def evaluate(self, X: np.ndarray, y: np.ndarray,
                 edge_index: np.ndarray = None) -> dict:
        """Изчислява метриките върху тестови данни."""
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
        print(f"  TP={m['tp']}  FP={m['fp']}  TN={m['tn']}  FN={m['fn']}")
        print("=" * 50)

    # ── Топ аномалии ──────────────────────────────────────────────────────────

    def top_anomalies(self, X: np.ndarray, df: pd.DataFrame,
                      n: int = 20) -> pd.DataFrame:
        """Връща топ N транзакции с най-висока аномалийна оценка."""
        scores = self.predict_scores(X)
        result = df.copy()
        result["anomaly_score"] = scores
        result["is_anomaly"]    = (scores >= self.threshold).astype(int)
        return (result.sort_values("anomaly_score", ascending=False)
                      .head(n)[["txId", "anomaly_score", "is_anomaly",
                                 "label", "source"]])


if __name__ == "__main__":
    from data_loader import load_all
    from features import extract_features

    df     = load_all()
    result = extract_features(df)
    X, y   = result["X"], result["y"]

    detector = AnomalyDetector(threshold=0.5)
    detector.fit(X, y)

    metrics = detector.evaluate(X, y)

    print("\nТОП 10 АНОМАЛИИ:")
    print(detector.top_anomalies(X, df, n=10).to_string(index=False))