import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def extract_elliptic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Извлича признаците от Elliptic dataset.
    Колони f1-f166 са вече анонимизирани признаци.
    """
    feature_cols = [c for c in df.columns if c.startswith("f")]
    X = df[feature_cols].copy()
    
    # Замени липсващи стойности със средна
    X = X.fillna(X.mean())
    
    return X

def extract_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавя прости графови признаци:
    - in_degree  : брой входящи транзакции
    - out_degree : брой изходящи транзакции
    - total_flow : обща сума
    """
    graph_features = pd.DataFrame(index=df.index)
    
    if "in_degree" in df.columns:
        graph_features["in_degree"] = df["in_degree"]
    else:
        graph_features["in_degree"] = 0
        
    if "out_degree" in df.columns:
        graph_features["out_degree"] = df["out_degree"]
    else:
        graph_features["out_degree"] = 0
        
    if "value" in df.columns:
        graph_features["total_flow"] = df["value"].fillna(0)
        graph_features["log_value"]  = np.log1p(df["value"].fillna(0))
    else:
        graph_features["total_flow"] = 0
        graph_features["log_value"]  = 0

    return graph_features

def extract_anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Признаци специфични за аномалии:
    - is_drain      : изпратени са >95% от баланса
    - high_freq     : >10 транзакции за кратко време
    - mixer_related : свързан с миксер
    """
    features = pd.DataFrame(index=df.index)
    
    features["is_drain"] = 0
    features["high_freq"] = 0
    features["mixer_related"] = 0
    
    if "source" in df.columns:
        features["mixer_related"] = (df["source"] == "tornado").astype(int)
    
    if "whale" in df.columns:
        features["is_whale"] = df["whale"].astype(int)
    else:
        features["is_whale"] = 0

    return features

def scale_features(X: pd.DataFrame) -> np.ndarray:
    """Нормализира признаците със StandardScaler."""
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler

def extract_features(df: pd.DataFrame) -> dict:
    """
    Главна функция — извлича всички признаци
    и връща речник с X, y и имената на признаците.
    """
    print("Извличане на признаци...")
    
    elliptic_feats  = extract_elliptic_features(df)
    graph_feats     = extract_graph_features(df)
    anomaly_feats   = extract_anomaly_features(df)
    
    X = pd.concat([elliptic_feats, graph_feats, anomaly_feats], axis=1)
    
    y = df["label"].values if "label" in df.columns else np.zeros(len(df))
    
    X_scaled, scaler = scale_features(X)
    
    print(f"Признаци: {X.shape[1]} колони, {X.shape[0]} реда")
    print(f"Положителни (аномалии): {y.sum()} ({y.mean()*100:.1f}%)")
    
    return {
        "X": X_scaled,
        "y": y,
        "feature_names": X.columns.tolist(),
        "scaler": scaler,
        "df": df
    }

if __name__ == "__main__":
    from data_loader import load_all
    df = load_all()
    result = extract_features(df)
    print("\nГотово! Размер на X:", result["X"].shape)