import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (classification_report, roc_auc_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
import warnings
warnings.filterwarnings("ignore")


# ── 1. Isolation Forest (unsupervised) ──────────────────────────────────────

def train_isolation_forest(X: np.ndarray, contamination: float = 0.026):
    """Обучава Isolation Forest за unsupervised откриване на аномалии."""
    print("Обучаване на Isolation Forest...")
    model = IsolationForest(
        contamination=contamination,
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X)
    
    # -1 = аномалия, 1 = нормална → конвертираме в 0/1
    preds = (model.predict(X) == -1).astype(int)
    scores = -model.score_samples(X)  # по-висок = по-подозрителен
    
    print(f"Открити аномалии: {preds.sum()} ({preds.mean()*100:.1f}%)")
    return model, preds, scores


# ── 2. Random Forest (supervised) ───────────────────────────────────────────

def train_random_forest(X: np.ndarray, y: np.ndarray):
    """Обучава Random Forest върху етикетираните данни."""
    print("Обучаване на Random Forest...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary"
    )
    auc = roc_auc_score(y_test, y_proba)
    
    print(f"Random Forest  →  P: {precision:.3f}  R: {recall:.3f}  "
          f"F1: {f1:.3f}  AUC: {auc:.3f}")
    
    return model, {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_proba": y_proba
    }


# ── 3. GraphSAGE ─────────────────────────────────────────────────────────────

class GraphSAGE(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 256, out_channels: int = 2,
                 num_layers: int = 3, dropout: float = 0.3):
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


def build_graph(X: np.ndarray, y: np.ndarray, edge_index: np.ndarray = None):
    """Изгражда PyG граф от признаците."""
    x = torch.tensor(X, dtype=torch.float)
    labels = torch.tensor(y, dtype=torch.long)
    
    if edge_index is None:
        # Прост fallback: свързваме всеки възел с следващия
        n = X.shape[0]
        src = torch.arange(n - 1)
        dst = torch.arange(1, n)
        edge_index = torch.stack([src, dst], dim=0)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long)
    
    return Data(x=x, edge_index=edge_index, y=labels)


def train_graphsage(X: np.ndarray, y: np.ndarray,
                    edge_index: np.ndarray = None,
                    epochs: int = 50, lr: float = 0.01):
    """Обучава GraphSAGE модел."""
    print("Обучаване на GraphSAGE...")
    
    data = build_graph(X, y, edge_index)
    
    n = X.shape[0]
    idx = torch.randperm(n)
    train_mask = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)
    train_mask[idx[:int(n * 0.8)]] = True
    test_mask[idx[int(n * 0.8):]]  = True
    
    model    = GraphSAGE(in_channels=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 10.0])  # претегляме аномалиите
    )
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out  = model(data.x, data.edge_index)
        loss = criterion(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs}  loss={loss.item():.4f}")
    
    model.eval()
    with torch.no_grad():
        out    = model(data.x, data.edge_index)
        probs  = torch.softmax(out, dim=1)[:, 1].numpy()
        preds  = (probs > 0.5).astype(int)
    
    y_test  = y[test_mask.numpy()]
    p_test  = preds[test_mask.numpy()]
    pr_test = probs[test_mask.numpy()]
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, p_test, average="binary", zero_division=0
    )
    auc = roc_auc_score(y_test, pr_test) if y_test.sum() > 0 else 0.0
    
    print(f"GraphSAGE     →  P: {precision:.3f}  R: {recall:.3f}  "
          f"F1: {f1:.3f}  AUC: {auc:.3f}")
    
    return model, probs, {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc
    }


# ── 4. Ансамблов модел ───────────────────────────────────────────────────────

def ensemble_predict(scores_if: np.ndarray, probs_rf: np.ndarray,
                     probs_gs: np.ndarray,
                     w_if: float = 0.2, w_rf: float = 0.5,
                     w_gs: float = 0.3) -> np.ndarray:
    """Комбинира трите модела с тегла."""
    # Нормализираме IF scores към [0,1]
    if_norm = (scores_if - scores_if.min()) / (scores_if.max() - scores_if.min() + 1e-8)
    return w_if * if_norm + w_rf * probs_rf + w_gs * probs_gs


if __name__ == "__main__":
    from data_loader import load_all
    from features import extract_features

    df     = load_all()
    result = extract_features(df)
    X, y   = result["X"], result["y"]

    # Isolation Forest
    if_model, if_preds, if_scores = train_isolation_forest(X)

    # Random Forest
    rf_model, rf_metrics = train_random_forest(X, y)

    # GraphSAGE
    gs_model, gs_probs, gs_metrics = train_graphsage(X, y, epochs=30)

    # Ансамбъл
    rf_probs = rf_model.predict_proba(X)[:, 1]
    ensemble = ensemble_predict(if_scores, rf_probs, gs_probs)
    print(f"\nАнсамбъл — средна оценка: {ensemble.mean():.4f}")
    print(f"Открити аномалии (>0.5): {(ensemble > 0.5).sum()}")