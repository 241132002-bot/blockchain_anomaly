import os
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (roc_auc_score, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
import yaml
import time
import warnings
warnings.filterwarnings("ignore")


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def _norm(scores: np.ndarray) -> np.ndarray:
    mn, mx = scores.min(), scores.max()
    return (scores - mn) / (mx - mn + 1e-8)

def _eval(y_true, y_pred, y_score, name: str) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    auc = roc_auc_score(y_true, y_score) if y_true.sum() > 0 else 0.0
    print(f"{name:<22} P:{p:.3f}  R:{r:.3f}  F1:{f1:.3f}  AUC:{auc:.3f}")
    return {"precision": p, "recall": r, "f1": f1, "auc": auc}


# ── 1. Isolation Forest ───────────────────────────────────────────────────────

def train_isolation_forest(X: np.ndarray, contamination: float = None):
    cfg = load_config()
    if contamination is None:
        contamination = cfg["model"]["isolation_forest"]["contamination"]

    t0 = time.time()
    print("Обучаване на Isolation Forest...")
    model = IsolationForest(
        contamination=contamination,
        n_estimators=cfg["model"]["isolation_forest"]["n_estimators"],
        random_state=42,
        n_jobs=-1
    )
    model.fit(X)
    train_time = (time.time() - t0) / 60

    scores = -model.score_samples(X)
    preds  = (model.predict(X) == -1).astype(int)
    print(f"  Открити аномалии: {preds.sum()} ({preds.mean()*100:.1f}%)"
          f"  Време: {train_time:.1f} мин")
    return model, preds, scores, train_time


# ── 2. One-Class SVM ──────────────────────────────────────────────────────────

def train_one_class_svm(X: np.ndarray, contamination: float = None):
    cfg = load_config()
    nu  = cfg["model"]["one_class_svm"].get("nu", 0.05)

    n_train = min(10000, len(X))
    idx     = np.random.choice(len(X), n_train, replace=False)
    X_train = X[idx]

    t0 = time.time()
    print("Обучаване на One-Class SVM...")
    model = OneClassSVM(
        nu=nu,
        kernel=cfg["model"]["one_class_svm"].get("kernel", "rbf"),
        gamma=cfg["model"]["one_class_svm"].get("gamma", "scale")
    )
    model.fit(X_train)
    train_time = (time.time() - t0) / 60

    t1       = time.time()
    scores   = -model.score_samples(X)
    preds    = (model.predict(X) == -1).astype(int)
    inf_time = time.time() - t1

    print(f"  Открити аномалии: {preds.sum()} ({preds.mean()*100:.1f}%)"
          f"  Време: {train_time:.1f} мин"
          f"  Inference: {inf_time:.2f} сек")
    return model, preds, scores, train_time


# ── 3. LOF ────────────────────────────────────────────────────────────────────

def train_lof(X: np.ndarray, contamination: float = None):
    cfg = load_config()
    if contamination is None:
        contamination = cfg["model"]["lof"].get("contamination", 0.026)

    t0 = time.time()
    print("Обучаване на LOF...")
    model = LocalOutlierFactor(
        n_neighbors=cfg["model"]["lof"].get("n_neighbors", 20),
        contamination=contamination,
        novelty=False,
        n_jobs=-1
    )
    preds      = (model.fit_predict(X) == -1).astype(int)
    scores     = -model.negative_outlier_factor_
    train_time = (time.time() - t0) / 60

    print(f"  Открити аномалии: {preds.sum()} ({preds.mean()*100:.1f}%)"
          f"  Време: {train_time:.1f} мин")
    return model, preds, scores, train_time


# ── 4. Autoencoder ────────────────────────────────────────────────────────────

class DenseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, layers: list = None):
        super().__init__()
        if layers is None:
            layers = [50, 32, 16, 8, 16, 32, 50]

        enc  = []
        prev = input_dim
        mid  = len(layers) // 2
        for size in layers[:mid]:
            enc += [nn.Linear(prev, size), nn.ReLU(), nn.BatchNorm1d(size)]
            prev = size
        enc += [nn.Linear(prev, layers[mid])]
        self.encoder = nn.Sequential(*enc)

        dec  = []
        prev = layers[mid]
        for size in layers[mid+1:]:
            dec += [nn.Linear(prev, size), nn.ReLU(), nn.BatchNorm1d(size)]
            prev = size
        dec += [nn.Linear(prev, input_dim)]
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            recon = self.forward(x)
            return ((recon - x) ** 2).mean(dim=1)


def train_autoencoder(X: np.ndarray, y: np.ndarray = None):
    cfg      = load_config()
    ae_cfg   = cfg["model"]["autoencoder"]
    epochs   = ae_cfg.get("epochs", 100)
    batch_sz = ae_cfg.get("batch_size", 256)
    lr       = ae_cfg.get("learning_rate", 0.001)
    patience = ae_cfg.get("early_stopping_patience", 10)

    X_train  = X[y == 0] if (y is not None and y.sum() > 0) else X
    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    dataset  = torch.utils.data.TensorDataset(X_tensor)
    loader   = torch.utils.data.DataLoader(dataset, batch_size=batch_sz,
                                            shuffle=True)

    model     = DenseAutoencoder(input_dim=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    t0          = time.time()
    best_loss   = float("inf")
    patience_ct = 0

    print(f"Обучаване на Autoencoder ({epochs} епохи)...")
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(loader)

        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}/{epochs}  loss={epoch_loss:.6f}")

        if epoch_loss < best_loss:
            best_loss   = epoch_loss
            patience_ct = 0
        else:
            patience_ct += 1
            if patience_ct >= patience:
                print(f"  Early stopping при epoch {epoch+1}")
                break

    train_time = (time.time() - t0) / 60
    print(f"  Autoencoder обучен за {train_time:.1f} мин")

    model.eval()
    X_all     = torch.tensor(X, dtype=torch.float32)
    re_scores = model.reconstruction_error(X_all).numpy()

    normal_errors = re_scores[y == 0] if (y is not None and y.sum() > 0) \
                    else re_scores
    threshold = np.percentile(normal_errors, 95)
    preds     = (re_scores > threshold).astype(int)

    print(f"  Reconstruction error праг: {threshold:.6f}")
    print(f"  Открити аномалии: {preds.sum()} ({preds.mean()*100:.1f}%)")
    return model, preds, re_scores, train_time


# ── 5. GraphSAGE ──────────────────────────────────────────────────────────────

class GraphSAGE(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 256,
                 out_channels: int = 2, num_layers: int = 3,
                 dropout: float = 0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden, hidden))
        self.convs.append(SAGEConv(hidden, out_channels))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index).relu()
            x = self.dropout(x)
        return self.convs[-1](x, edge_index)

    def get_embeddings(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index).relu()
        return x


def build_graph(X: np.ndarray, y: np.ndarray,
                edge_index: np.ndarray = None):
    x      = torch.tensor(X, dtype=torch.float)
    labels = torch.tensor(y, dtype=torch.long)

    if edge_index is None:
        n          = X.shape[0]
        src        = torch.arange(n - 1)
        dst        = torch.arange(1, n)
        edge_index = torch.stack([src, dst], dim=0)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long)

    return Data(x=x, edge_index=edge_index, y=labels)


def train_graphsage(X: np.ndarray, y: np.ndarray,
                    edge_index: np.ndarray = None,
                    epochs: int = 50, lr: float = 0.01):
    cfg    = load_config()
    epochs = cfg["model"]["graphsage"].get("epochs", epochs)
    lr     = cfg["model"]["graphsage"].get("lr", lr)

    print("Обучаване на GraphSAGE...")
    t0   = time.time()
    data = build_graph(X, y, edge_index)

    n          = X.shape[0]
    idx        = torch.randperm(n)
    train_mask = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)
    train_mask[idx[:int(n * 0.8)]] = True
    test_mask[idx[int(n * 0.8):]]  = True

    model     = GraphSAGE(in_channels=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 10.0]))

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out  = model(data.x, data.edge_index)
        loss = criterion(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs}  loss={loss.item():.4f}")

    train_time = (time.time() - t0) / 60

    model.eval()
    with torch.no_grad():
        out   = model(data.x, data.edge_index)
        probs = torch.softmax(out, dim=1)[:, 1].numpy()
        preds = (probs > 0.5).astype(int)

    y_test  = y[test_mask.numpy()]
    p_test  = preds[test_mask.numpy()]
    pr_test = probs[test_mask.numpy()]

    metrics               = _eval(y_test, p_test, pr_test, "GraphSAGE")
    metrics["train_time"] = train_time
    print(f"  Обучение: {train_time:.1f} мин")
    return model, probs, metrics


# ── 6. Сравнителна таблица ────────────────────────────────────────────────────

def compare_models(results: dict) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        rows.append({
            "Модел":         name,
            "Precision":     round(r.get("precision", 0), 3),
            "Recall":        round(r.get("recall", 0), 3),
            "F1":            round(r.get("f1", 0), 3),
            "AUC-ROC":       round(r.get("auc", 0), 3),
            "Обучение(мин)": round(r.get("train_time", 0), 1),
        })
    df = pd.DataFrame(rows)
    print("\n" + "="*70)
    print("ТАБЛИЦА 3.1 — Сравнение на моделите")
    print("="*70)
    print(df.to_string(index=False))
    print("="*70)
    os.makedirs("results/metrics", exist_ok=True)
    df.to_csv("results/metrics/table_3_1.csv", index=False)
    return df


# ── 7. Ансамбъл ───────────────────────────────────────────────────────────────

def ensemble_predict(scores: dict, cfg=None) -> np.ndarray:
    if cfg is None:
        cfg = load_config()
    weights = cfg["model"]["ensemble"]["weights"]
    total   = np.zeros(len(list(scores.values())[0]))
    w_sum   = 0.0
    for name, arr in scores.items():
        w      = weights.get(name, 0.1)
        total += w * _norm(arr)
        w_sum += w
    return total / w_sum


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_all
    from features import extract_features

    df, gl = load_all()
    result = extract_features(df)
    X, y   = result["X"], result["y"]

    elliptic_mask = df["source"].values == "elliptic"
    X_ell         = X[elliptic_mask]
    y_ell         = y[elliptic_mask]

    print(f"\nElliptic subset: {len(X_ell)} транзакции, "
          f"{int(y_ell.sum())} аномални ({y_ell.mean()*100:.1f}%)")

    print("\n" + "="*50)
    print("ОБУЧЕНИЕ НА ВСИЧКИ МОДЕЛИ (Elliptic)")
    print("="*50)

    if_model,  if_preds,  if_scores,  if_time  = train_isolation_forest(X_ell)
    svm_model, svm_preds, svm_scores, svm_time = train_one_class_svm(X_ell)
    lof_model, lof_preds, lof_scores, lof_time = train_lof(X_ell)
    ae_model,  ae_preds,  ae_scores,  ae_time  = train_autoencoder(X_ell, y_ell)
    gs_model,  gs_probs,  gs_metrics           = train_graphsage(
        X_ell, y_ell, epochs=30
    )

    if_metrics  = _eval(y_ell, if_preds,  _norm(if_scores),  "Isolation Forest")
    svm_metrics = _eval(y_ell, svm_preds, _norm(svm_scores), "One-Class SVM")
    lof_metrics = _eval(y_ell, lof_preds, _norm(lof_scores), "LOF")
    ae_metrics  = _eval(y_ell, ae_preds,  _norm(ae_scores),  "Autoencoder")

    if_metrics["train_time"]  = if_time
    svm_metrics["train_time"] = svm_time
    lof_metrics["train_time"] = lof_time
    ae_metrics["train_time"]  = ae_time

    all_results = {
        "Isolation Forest": if_metrics,
        "One-Class SVM":    svm_metrics,
        "LOF":              lof_metrics,
        "Autoencoder":      ae_metrics,
        "GraphSAGE":        gs_metrics,
    }

    compare_models(all_results)

    ensemble = ensemble_predict({
        "isolation_forest": if_scores,
        "one_class_svm":    svm_scores,
        "lof":              lof_scores,
        "autoencoder":      ae_scores,
        "graphsage":        gs_probs,
    })

    thresh    = np.percentile(ensemble, 100 - 9.8)
    ens_preds = (ensemble >= thresh).astype(int)
    print(f"Ансамбъл праг: {thresh:.4f}")

    ens_metrics               = _eval(y_ell, ens_preds, ensemble, "Ансамбъл")
    ens_metrics["train_time"] = 0
    all_results["Ансамбъл"]   = ens_metrics
    compare_models(all_results)

    print(f"\nАнсамбъл открити аномалии: {ens_preds.sum():,}")