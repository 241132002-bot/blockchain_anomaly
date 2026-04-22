import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (roc_curve, auc, confusion_matrix,
                              precision_recall_curve)
import os

os.makedirs("results/figures", exist_ok=True)

plt.rcParams.update({
    "figure.dpi":      150,
    "font.family":     "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ── 1. ROC крива ─────────────────────────────────────────────────────────────

def plot_roc(y_true: np.ndarray, y_scores: dict, save: bool = True):
    """
    y_scores = {"Random Forest": probs_rf, "GraphSAGE": probs_gs, ...}
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    colors = ["#534AB7", "#1D9E75", "#D85A30"]
    for (name, scores), color in zip(y_scores.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name}  (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC криви — сравнение на моделите")
    ax.legend(loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    if save:
        path = "results/figures/roc_curve.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.show()
    return fig


# ── 2. Confusion Matrix ───────────────────────────────────────────────────────

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          title: str = "Confusion Matrix",
                          save: bool = True):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=["Нормална", "Аномалия"],
                yticklabels=["Нормална", "Аномалия"],
                ax=ax, cbar=False)

    ax.set_xlabel("Предсказан клас")
    ax.set_ylabel("Реален клас")
    ax.set_title(title)

    if save:
        path = "results/figures/confusion_matrix.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.show()
    return fig


# ── 3. Разпределение на аномалийните оценки ──────────────────────────────────

def plot_score_distribution(scores: np.ndarray, y_true: np.ndarray,
                             threshold: float = 0.5,
                             save: bool = True):
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(scores[y_true == 0], bins=80, alpha=0.6,
            color="#378ADD", label="Нормални")
    ax.hist(scores[y_true == 1], bins=80, alpha=0.6,
            color="#D85A30", label="Аномалии")
    ax.axvline(threshold, color="black", linestyle="--",
               lw=1.5, label=f"Праг = {threshold}")

    ax.set_xlabel("Аномалийна оценка")
    ax.set_ylabel("Брой транзакции")
    ax.set_title("Разпределение на аномалийните оценки")
    ax.legend()

    if save:
        path = "results/figures/score_distribution.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.show()
    return fig


# ── 4. Precision-Recall крива ─────────────────────────────────────────────────

def plot_precision_recall(y_true: np.ndarray, y_scores: dict,
                          save: bool = True):
    fig, ax = plt.subplots(figsize=(7, 6))

    colors = ["#534AB7", "#1D9E75", "#D85A30"]
    for (name, scores), color in zip(y_scores.items(), colors):
        prec, rec, _ = precision_recall_curve(y_true, scores)
        pr_auc       = auc(rec, prec)
        ax.plot(rec, prec, color=color, lw=2,
                label=f"{name}  (AUC = {pr_auc:.3f})")

    baseline = y_true.mean()
    ax.axhline(baseline, color="gray", linestyle="--",
               lw=1, label=f"Baseline = {baseline:.3f}")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall криви")
    ax.legend(loc="upper right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    if save:
        path = "results/figures/precision_recall.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.show()
    return fig


# ── 5. Feature importance ─────────────────────────────────────────────────────

def plot_feature_importance(rf_model, feature_names: list,
                             top_n: int = 20, save: bool = True):
    importances = rf_model.feature_importances_
    indices     = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(top_n),
            importances[indices][::-1],
            color="#534AB7", alpha=0.8)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices][::-1],
                       fontsize=9)
    ax.set_xlabel("Важност")
    ax.set_title(f"Топ {top_n} най-важни признака (Random Forest)")

    if save:
        path = "results/figures/feature_importance.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.show()
    return fig


# ── Главна функция ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from data_loader import load_all
    from features import extract_features
    from models import (train_isolation_forest, train_random_forest,
                        train_graphsage)

    df     = load_all()
    result = extract_features(df)
    X, y   = result["X"], result["y"]
    names  = result["feature_names"]

    # Обучаване
    if_model, _, if_scores = train_isolation_forest(X)
    rf_model, rf_metrics   = train_random_forest(X, y)
    gs_model, gs_probs, _  = train_graphsage(X, y, epochs=30)

    rf_probs = rf_model.predict_proba(X)[:, 1]

    # Нормализираме IF scores
    if_norm = ((if_scores - if_scores.min()) /
               (if_scores.max() - if_scores.min() + 1e-8))

    ensemble = 0.2 * if_norm + 0.5 * rf_probs + 0.3 * gs_probs

    # Графики
    plot_roc(y, {
        "Random Forest":    rf_probs,
        "GraphSAGE":        gs_probs,
        "Ансамбъл":         ensemble
    })

    plot_confusion_matrix(y, (ensemble >= 0.5).astype(int))
    plot_score_distribution(ensemble, y, threshold=0.5)
    plot_precision_recall(y, {
        "Random Forest": rf_probs,
        "GraphSAGE":     gs_probs,
        "Ансамбъл":      ensemble
    })
    plot_feature_importance(rf_model, names, top_n=20)

    print("\nВсички графики записани в results/figures/")