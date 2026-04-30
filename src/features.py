import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import yaml
import os


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


# ── 1. Elliptic признаци ──────────────────────────────────────────────────────

def extract_elliptic_features(df: pd.DataFrame) -> pd.DataFrame:
    """166 анонимизирани признака от Elliptic dataset."""
    feature_cols = [c for c in df.columns if c.startswith("f")]
    X = df[feature_cols].copy()
    X = X.select_dtypes(include=[np.number])
    X = X.fillna(X.mean())
    return X


# ── 2. Графови признаци ───────────────────────────────────────────────────────

def extract_graph_features(
        df: pd.DataFrame,
        edges_path: str = "data/processed/elliptic_edges.csv"
) -> pd.DataFrame:
    g = pd.DataFrame(index=df.index)

    if os.path.exists(edges_path):
        edges = pd.read_csv(edges_path)
        edges.columns = ["src", "dst"]

        in_deg  = edges.groupby("dst")["src"].count().rename("in_degree")
        out_deg = edges.groupby("src")["dst"].count().rename("out_degree")

        tmp = df[["txId"]].copy() if "txId" in df.columns else df.copy()
        tmp = tmp.join(in_deg,  on="txId", how="left")
        tmp = tmp.join(out_deg, on="txId", how="left")

        g["in_degree"]       = tmp["in_degree"].fillna(0).values
        g["out_degree"]      = tmp["out_degree"].fillna(0).values
        g["degree_ratio"]    = (g["in_degree"] + 1) / (g["out_degree"] + 1)
        max_in               = g["in_degree"].max() + 1
        g["pagerank_approx"] = g["in_degree"] / max_in
    else:
        g["in_degree"]       = 0
        g["out_degree"]      = 0
        g["degree_ratio"]    = 1.0
        g["pagerank_approx"] = 0.0

    # Стойност на транзакцията — конвертираме към float
    val_col = next((c for c in ["value", "value_eth", "value_btc"]
                    if c in df.columns), None)
    if val_col:
        vals            = pd.to_numeric(df[val_col], errors="coerce").fillna(0)
        g["total_flow"] = vals.values
        g["log_value"]  = np.log1p(vals.values.astype(float))
    else:
        g["total_flow"] = 0.0
        g["log_value"]  = 0.0

    # Стъпки до миксер
    if "source" in df.columns:
        g["steps_to_mixer"] = np.where(
            df["source"].values == "tornado", 0,
            np.where(df["source"].values == "ethereum_fraud", 1, -1)
        )
    else:
        g["steps_to_mixer"] = -1

    return g


# ── 3. Времеви признаци ───────────────────────────────────────────────────────

def extract_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    t      = pd.DataFrame(index=df.index)
    ts_col = next((c for c in ["timestamp", "timeStamp", "blockTimestamp"]
                   if c in df.columns), None)

    if ts_col:
        ts = pd.to_datetime(df[ts_col], unit="s", errors="coerce")
        ts = ts.fillna(pd.to_datetime(df[ts_col], errors="coerce"))

        t["hour_of_day"]      = ts.dt.hour.fillna(12).astype(int)
        t["day_of_week"]      = ts.dt.dayofweek.fillna(2).astype(int)
        t["is_weekend"]       = (t["day_of_week"] >= 5).astype(int)
        t["is_night"]         = ((t["hour_of_day"] >= 0) &
                                  (t["hour_of_day"] <= 6)).astype(int)
        t["is_weekend_night"] = (t["is_weekend"] & t["is_night"]).astype(int)
    else:
        t["hour_of_day"]      = 12
        t["day_of_week"]      = 2
        t["is_weekend"]       = 0
        t["is_night"]         = 0
        t["is_weekend_night"] = 0

    if "f1" in df.columns:
        t["tx_count_last_hour"] = pd.to_numeric(
            df["f1"], errors="coerce").fillna(0).values
    else:
        t["tx_count_last_hour"] = 0

    return t


# ── 4. AML признаци ───────────────────────────────────────────────────────────

def extract_aml_features(df: pd.DataFrame) -> pd.DataFrame:
    cfg = load_config()
    a   = pd.DataFrame(index=df.index)

    # Миксер
    if "source" in df.columns:
        a["mixer_related"] = (df["source"] == "tornado").astype(int)
    else:
        a["mixer_related"] = 0

    # Wallet drain
    if "pct_of_balance" in df.columns:
        drain_pct    = cfg["anomaly"]["wallet_drain_pct"]
        pct_vals     = pd.to_numeric(df["pct_of_balance"],
                                     errors="coerce").fillna(0)
        a["is_drain"] = (pct_vals > drain_pct).astype(int)
    else:
        a["is_drain"] = 0

    # Висока честота
    if "anomaly_type" in df.columns:
        a["high_frequency"] = (
            df["anomaly_type"] == "high_frequency"
        ).astype(int)
    else:
        a["high_frequency"] = 0

    # Smurfing
    val_col = next((c for c in ["value_eth", "value", "value_btc"]
                    if c in df.columns), None)
    if val_col:
        smurf_thresh        = cfg["anomaly"]["smurfing_max_eth"]
        vals_num            = pd.to_numeric(df[val_col],
                                            errors="coerce").fillna(0)
        a["smurfing_pattern"] = (vals_num < smurf_thresh).astype(int)
    else:
        a["smurfing_pattern"] = 0

    # Whale
    if "source" in df.columns:
        a["is_whale"] = (df["source"] == "whale").astype(int)
    else:
        a["is_whale"] = 0

    # Процент от баланса
    if "pct_of_balance" in df.columns:
        a["pct_of_balance"] = pd.to_numeric(
            df["pct_of_balance"], errors="coerce").fillna(0).values
    else:
        a["pct_of_balance"] = 0.0

    # Inflow spike
    if "value_btc" in df.columns:
        spike_thresh   = cfg["anomaly"]["inflow_spike_btc"]
        vals_btc       = pd.to_numeric(df["value_btc"],
                                       errors="coerce").fillna(0)
        a["inflow_spike"] = (vals_btc > spike_thresh).astype(int)
    else:
        a["inflow_spike"] = 0

    return a


# ── 5. Source encoding ────────────────────────────────────────────────────────

def extract_source_features(df: pd.DataFrame) -> pd.DataFrame:
    s       = pd.DataFrame(index=df.index)
    sources = ["elliptic", "tornado", "whale",
               "ethereum_normal", "ethereum_fraud"]

    if "source" in df.columns:
        for src in sources:
            s[f"src_{src}"] = (df["source"] == src).astype(int)
    else:
        for src in sources:
            s[f"src_{src}"] = 0

    return s


# ── 6. Мащабиране ─────────────────────────────────────────────────────────────

def scale_features(X: pd.DataFrame):
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


# ── Главна функция ────────────────────────────────────────────────────────────

def extract_features(df: pd.DataFrame) -> dict:
    print("Извличане на признаци...")

    elliptic_f = extract_elliptic_features(df)
    graph_f    = extract_graph_features(df)
    temporal_f = extract_temporal_features(df)
    aml_f      = extract_aml_features(df)
    source_f   = extract_source_features(df)

    X = pd.concat([elliptic_f, graph_f, temporal_f, aml_f, source_f], axis=1)
    X = X.loc[:, ~X.columns.duplicated()]
    X = X.replace([np.inf, -np.inf], 0).fillna(0)

    # Уверяваме се че всичко е числово
    X = X.select_dtypes(include=[np.number])

    y = (df["label"].values if "label" in df.columns
         else np.zeros(len(df)))

    X_scaled, scaler = scale_features(X)

    print(f"Признаци: {X.shape[1]} колони, {X.shape[0]} реда")
    print(f"Аномалии: {int(y.sum())} ({y.mean()*100:.1f}%)")
    print(f"Групи признаци:")
    print(f"  Elliptic:  {elliptic_f.shape[1]}")
    print(f"  Графови:   {graph_f.shape[1]}")
    print(f"  Времеви:   {temporal_f.shape[1]}")
    print(f"  AML:       {aml_f.shape[1]}")
    print(f"  Source:    {source_f.shape[1]}")

    return {
        "X":             X_scaled,
        "y":             y,
        "X_df":          X,
        "feature_names": X.columns.tolist(),
        "scaler":        scaler,
        "df":            df,
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_all

    df, gl = load_all()
    result = extract_features(df)
    print(f"\nРазмер на X: {result['X'].shape}")
    print(f"Признаци: {result['feature_names'][:10]} ...")