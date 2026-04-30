import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import (roc_curve, auc, confusion_matrix,
                              precision_recall_curve)
import warnings
warnings.filterwarnings("ignore")

os.makedirs("results/figures", exist_ok=True)

plt.rcParams.update({
    "figure.dpi":        150,
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

COLORS = {
    "normal":   "#378ADD",
    "anomaly":  "#D85A30",
    "ensemble": "#534AB7",
    "graphsage":"#1D9E75",
    "autoenc":  "#E8A838",
    "gray":     "#888888",
}


# ── 3.4.1. ROC криви ──────────────────────────────────────────────────────────

def plot_roc(y_true: np.ndarray, y_scores: dict, save: bool = True):
    fig, ax = plt.subplots(figsize=(7, 6))
    palette = list(COLORS.values())

    for i, (name, scores) in enumerate(y_scores.items()):
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=palette[i], lw=2,
                label=f"{name}  (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Фигура 3.1 — ROC криви на моделите")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

    if save:
        path = "results/figures/fig3_1_roc_curves.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.close()
    return fig


# ── 3.4.1. Аномалии върху ценови график ──────────────────────────────────────

def plot_price_anomalies(glassnode_df: pd.DataFrame,
                          anomaly_dates: list = None,
                          save: bool = True):
    """Фигура 3.2 — аномалии върху BTC цена."""
    fig, ax = plt.subplots(figsize=(12, 5))

    if "date" in glassnode_df.columns and "nvt_ratio" in glassnode_df.columns:
        dates = pd.to_datetime(glassnode_df["date"])
        vals  = glassnode_df["nvt_ratio"].values

        ax.plot(dates, vals, color=COLORS["normal"], lw=1.5,
                label="NVT Ratio (прокси за цена)")
        ax.fill_between(dates, vals, alpha=0.15, color=COLORS["normal"])

        # Маркираме дните с висок NVT като аномалии
        high_nvt = glassnode_df["nvt_ratio"] > 100
        ax.scatter(dates[high_nvt], vals[high_nvt],
                   color=COLORS["anomaly"], s=30, zorder=5,
                   label=f"Аномалии (NVT>100): {high_nvt.sum()}")

        # Реални хакове
        hacks = {
            "Poly Network\n(08.2021)": "2021-08-10",
            "Ronin\n(03.2022)":        "2022-03-23",
            "Euler\n(03.2023)":        "2023-03-13",
        }
        for label, date_str in hacks.items():
            try:
                d = pd.Timestamp(date_str)
                if d >= dates.min() and d <= dates.max():
                    ax.axvline(d, color="red", linestyle="--",
                               alpha=0.6, lw=1)
                    ax.text(d, vals.max() * 0.9, label,
                            fontsize=7, rotation=45, color="red")
            except Exception:
                pass

    ax.set_xlabel("Дата")
    ax.set_ylabel("NVT Ratio")
    ax.set_title("Фигура 3.2 — Аномалии върху времевия ред (BTC)")
    ax.legend(fontsize=9)

    if save:
        path = "results/figures/fig3_2_price_anomalies.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.close()
    return fig


# ── 3.4.2. Heatmap на рискови адреси ─────────────────────────────────────────

def plot_risk_heatmap(scores: np.ndarray, labels: np.ndarray,
                      sources: np.ndarray = None, save: bool = True):
    """Фигура 3.4 — топлинна карта на рисковите оценки."""
    n    = min(5000, len(scores))
    idx  = np.random.choice(len(scores), n, replace=False)
    s    = scores[idx]
    l    = labels[idx]

    order = np.argsort(s)
    s_sorted = s[order]
    l_sorted = l[order]

    grid = s_sorted.reshape(50, -1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Heatmap
    im = axes[0].imshow(grid, aspect="auto", cmap="RdYlGn_r",
                         vmin=0, vmax=1)
    axes[0].set_title("Фигура 3.4а — Топлинна карта на риска")
    axes[0].set_xlabel("Адреси (подредени по риск)")
    axes[0].set_ylabel("Групи")
    plt.colorbar(im, ax=axes[0], label="Риск оценка")

    # Разпределение по зони
    low    = (s < 0.3).sum()
    medium = ((s >= 0.3) & (s < 0.7)).sum()
    high   = (s >= 0.7).sum()

    axes[1].bar(["Нисък\n(<0.3)", "Среден\n(0.3–0.7)", "Висок\n(>0.7)"],
                [low, medium, high],
                color=[COLORS["normal"], COLORS["gray"], COLORS["anomaly"]])
    axes[1].set_title("Фигура 3.4б — Разпределение по рискови зони")
    axes[1].set_ylabel("Брой адреси")

    for i, v in enumerate([low, medium, high]):
        axes[1].text(i, v + 5, str(v), ha="center", fontsize=10)

    plt.tight_layout()
    if save:
        path = "results/figures/fig3_4_risk_heatmap.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.close()
    return fig


# ── 3.4.3. t-SNE визуализация ─────────────────────────────────────────────────

def plot_tsne(X: np.ndarray, y: np.ndarray,
              title: str = "Фигура 3.5 — t-SNE на embeddings",
              save_name: str = "fig3_5_tsne.png",
              save: bool = True):
    print("Изчисляване на t-SNE (може да отнеме 1-2 мин)...")
    n = min(5000, len(X))
    idx = np.random.choice(len(X), n, replace=False)
    X_s = X[idx]; y_s = y[idx]

    tsne   = TSNE(n_components=2, random_state=42, perplexity=30,
                  n_iter=1000)
    coords = tsne.fit_transform(X_s)

    fig, ax = plt.subplots(figsize=(9, 7))
    for label, color, name in [(0, COLORS["normal"], "Нормални"),
                                 (1, COLORS["anomaly"], "Аномалии")]:
        mask = y_s == label
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=color, s=8, alpha=0.5, label=f"{name} ({mask.sum()})")

    ax.set_title(title)
    ax.legend(markerscale=3)
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")

    if save:
        path = f"results/figures/{save_name}"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.close()
    return fig


# ── 3.4.3. UMAP визуализация ──────────────────────────────────────────────────

def plot_umap(X: np.ndarray, y: np.ndarray,
              title: str = "Фигура 3.6 — UMAP на GraphSAGE embeddings",
              save_name: str = "fig3_6_umap.png",
              save: bool = True):
    try:
        import umap
    except ImportError:
        print("umap-learn не е инсталиран. Пропускаме.")
        return None

    print("Изчисляване на UMAP...")
    n   = min(5000, len(X))
    idx = np.random.choice(len(X), n, replace=False)
    X_s = X[idx]; y_s = y[idx]

    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15)
    coords  = reducer.fit_transform(X_s)

    fig, ax = plt.subplots(figsize=(9, 7))
    for label, color, name in [(0, COLORS["normal"], "Нормални"),
                                 (1, COLORS["anomaly"], "Аномалии")]:
        mask = y_s == label
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=color, s=8, alpha=0.5, label=f"{name} ({mask.sum()})")

    ax.set_title(title)
    ax.legend(markerscale=3)
    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")

    if save:
        path = f"results/figures/{save_name}"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.close()
    return fig


# ── 3.4.4. Времеви ред на аномалиите ─────────────────────────────────────────

def plot_anomaly_timeseries(df: pd.DataFrame, scores: np.ndarray,
                             threshold: float = 0.5, save: bool = True):
    """Фигура 3.7 — брой аномалии на ден."""
    ts_col = next((c for c in ["timestamp", "timeStamp"]
                   if c in df.columns), None)

    if ts_col is None:
        print("Няма timestamp колона — генерираме симулирани данни.")
        dates  = pd.date_range("2024-01-01", periods=len(scores), freq="h")
        ts_ser = pd.Series(dates)
    else:
        ts_ser = pd.to_datetime(df[ts_col], unit="s", errors="coerce")
        ts_ser = ts_ser.fillna(
            pd.to_datetime(df[ts_col], errors="coerce")
        )

    tmp = pd.DataFrame({
        "date":      ts_ser.dt.date,
        "is_anomaly": (scores >= threshold).astype(int)
    })
    daily = tmp.groupby("date")["is_anomaly"].sum().reset_index()
    daily["date"] = pd.to_datetime(daily["date"])

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(daily["date"], daily["is_anomaly"],
                    alpha=0.4, color=COLORS["anomaly"])
    ax.plot(daily["date"], daily["is_anomaly"],
            color=COLORS["anomaly"], lw=1.5)

    # Маркираме известни хакове
    hacks = {
        "Poly Network": "2021-08-10",
        "Ronin":        "2022-03-23",
        "Euler":        "2023-03-13",
    }
    for name, date_str in hacks.items():
        try:
            d = pd.Timestamp(date_str)
            if d >= daily["date"].min() and d <= daily["date"].max():
                ax.axvline(d, color="black", linestyle="--",
                           alpha=0.5, lw=1)
                ax.text(d, daily["is_anomaly"].max() * 0.85,
                        name, fontsize=7, rotation=45)
        except Exception:
            pass

    ax.set_xlabel("Дата")
    ax.set_ylabel("Брой аномалии на ден")
    ax.set_title("Фигура 3.7 — Времеви ред на откритите аномалии")

    if save:
        path = "results/figures/fig3_7_anomaly_timeseries.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.close()
    return fig


# ── 3.4.5. Confidence score хистограма ───────────────────────────────────────

def plot_score_distribution(scores: np.ndarray, y_true: np.ndarray,
                             threshold: float = 0.5, save: bool = True):
    """Фигура 3.8 — хистограма на confidence scores."""
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(scores[y_true == 0], bins=80, alpha=0.6,
            color=COLORS["normal"],  label="Нормални")
    ax.hist(scores[y_true == 1], bins=80, alpha=0.6,
            color=COLORS["anomaly"], label="Аномалии")
    ax.axvline(threshold, color="black", linestyle="--",
               lw=1.5, label=f"Праг = {threshold}")
    ax.axvline(0.3, color="gray", linestyle=":", lw=1,
               label="Нисък праг (0.3)")
    ax.axvline(0.8, color="darkred", linestyle=":", lw=1,
               label="Висок праг (0.8)")

    ax.set_xlabel("Аномалийна оценка")
    ax.set_ylabel("Брой транзакции")
    ax.set_title("Фигура 3.8 — Разпределение на confidence scores")
    ax.legend(fontsize=9)

    if save:
        path = "results/figures/fig3_8_score_distribution.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.close()
    return fig


# ── 3.4.2. Confusion Matrix ───────────────────────────────────────────────────

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                           title: str = "Confusion Matrix",
                           save_name: str = "confusion_matrix.png",
                           save: bool = True):
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=["Нормална", "Аномалия"],
                yticklabels=["Нормална", "Аномалия"],
                ax=ax, cbar=False)
    ax.set_xlabel("Предсказан клас")
    ax.set_ylabel("Реален клас")
    ax.set_title(title)

    if save:
        path = f"results/figures/{save_name}"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.close()
    return fig


# ── 3.5.1. SHAP анализ ───────────────────────────────────────────────────────

def plot_shap(rf_model, X: np.ndarray, feature_names: list,
              save: bool = True):
    """Фигура 3.9 — SHAP важност на признаците."""
    try:
        import shap
    except ImportError:
        print("shap не е инсталиран. Пропускаме.")
        return None

    print("Изчисляване на SHAP стойности...")
    n   = min(1000, len(X))
    idx = np.random.choice(len(X), n, replace=False)
    X_s = X[idx]

    explainer = shap.TreeExplainer(rf_model)
    shap_vals = explainer.shap_values(X_s)

    # Поддържа различни формати на shap_values
    if isinstance(shap_vals, list):
        sv = shap_vals[1]
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        sv = shap_vals[:, :, 1]
    else:
        sv = shap_vals

    mean_abs = np.abs(sv).mean(axis=0)
    
    # Уверяваме се че е 1D
    mean_abs = np.array(mean_abs).flatten()
    
    top_idx  = np.argsort(mean_abs)[::-1][:20]

    fig, ax = plt.subplots(figsize=(8, 7))
    vals    = mean_abs[top_idx][::-1]
    lbls    = [feature_names[i] for i in top_idx][::-1]

    ax.barh(range(len(vals)), vals, color=COLORS["ensemble"], alpha=0.85)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(lbls, fontsize=9)
    ax.set_xlabel("Средна абсолютна SHAP стойност")
    ax.set_title("Фигура 3.9 — SHAP важност на признаците (ансамбъл)")

    if save:
        path = "results/figures/fig3_9_shap_importance.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.close()
    return fig


# ── 3.3.4. Feature importance (RF) ───────────────────────────────────────────

def plot_feature_importance(rf_model, feature_names: list,
                             top_n: int = 20, save: bool = True):
    importances = rf_model.feature_importances_
    indices     = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(top_n),
            importances[indices][::-1],
            color=COLORS["ensemble"], alpha=0.8)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(
        [feature_names[i] for i in indices][::-1], fontsize=9
    )
    ax.set_xlabel("Важност")
    ax.set_title(f"Топ {top_n} признака (Random Forest)")

    if save:
        path = "results/figures/feature_importance.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.close()
    return fig


# ── Precision-Recall криви ────────────────────────────────────────────────────

def plot_precision_recall(y_true: np.ndarray, y_scores: dict,
                           save: bool = True):
    fig, ax = plt.subplots(figsize=(7, 6))
    palette = list(COLORS.values())

    for i, (name, scores) in enumerate(y_scores.items()):
        prec, rec, _ = precision_recall_curve(y_true, scores)
        pr_auc       = auc(rec, prec)
        ax.plot(rec, prec, color=palette[i], lw=2,
                label=f"{name}  (AUC = {pr_auc:.3f})")

    baseline = y_true.mean()
    ax.axhline(baseline, color="gray", linestyle="--",
               lw=1, label=f"Baseline = {baseline:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall криви")
    ax.legend(loc="upper right", fontsize=9)

    if save:
        path = "results/figures/precision_recall.png"
        fig.savefig(path, bbox_inches="tight")
        print(f"Записано: {path}")
    plt.close()
    return fig


# ── Главна функция ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_all
    from features import extract_features
    from models import (train_isolation_forest, train_one_class_svm,
                        train_lof, train_autoencoder, train_graphsage,
                        ensemble_predict, _norm, _eval)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    df, gl = load_all()
    result = extract_features(df)
    X, y   = result["X"], result["y"]
    names  = result["feature_names"]

    # Само Elliptic
    mask  = df["source"].values == "elliptic"
    X_ell = X[mask]; y_ell = y[mask]

    print("\nОбучение на моделите...")
    if_model,  if_preds,  if_scores,  _ = train_isolation_forest(X_ell)
    svm_model, svm_preds, svm_scores, _ = train_one_class_svm(X_ell)
    lof_model, lof_preds, lof_scores, _ = train_lof(X_ell)
    ae_model,  ae_preds,  ae_scores,  _ = train_autoencoder(X_ell, y_ell)
    gs_model,  gs_probs,  gs_metrics    = train_graphsage(X_ell, y_ell,
                                                           epochs=30)

    # Random Forest за SHAP и feature importance
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_ell, y_ell, test_size=0.2, random_state=42, stratify=y_ell
    )
    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                 random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    rf_probs = rf.predict_proba(X_ell)[:, 1]

    # Ансамбъл
    ensemble = ensemble_predict({
        "isolation_forest": if_scores,
        "one_class_svm":    svm_scores,
        "lof":              lof_scores,
        "autoencoder":      ae_scores,
        "graphsage":        gs_probs,
    })
    thresh    = np.percentile(ensemble, 100 - 9.8)
    ens_preds = (ensemble >= thresh).astype(int)

    print("\nГенериране на всички графики от глава 3...")

    plot_roc(y_ell, {
        "Isolation Forest": _norm(if_scores),
        "One-Class SVM":    _norm(svm_scores),
        "LOF":              _norm(lof_scores),
        "Autoencoder":      _norm(ae_scores),
        "GraphSAGE":        gs_probs,
        "Ансамбъл":         ensemble,
    })

    plot_price_anomalies(gl)
    plot_risk_heatmap(ensemble, ens_preds)
    plot_tsne(X_ell, y_ell)
    plot_umap(X_ell, y_ell)
    plot_anomaly_timeseries(df[mask].reset_index(), ensemble, thresh)
    plot_score_distribution(ensemble, y_ell, threshold=thresh)
    plot_confusion_matrix(y_ell, ens_preds,
                           title="Confusion Matrix — Ансамбъл")
    plot_shap(rf, X_ell, names)
    plot_feature_importance(rf, names, top_n=20)
    plot_precision_recall(y_ell, {
        "GraphSAGE":  gs_probs,
        "Autoencoder": _norm(ae_scores),
        "Ансамбъл":   ensemble,
    })

    print("\nВсички графики записани в results/figures/")