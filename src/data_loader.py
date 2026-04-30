import pandas as pd
import numpy as np
import requests
import os
import time
from dotenv import load_dotenv
import yaml

load_dotenv()


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


# ── 1. Elliptic ───────────────────────────────────────────────────────────────

def load_elliptic():
    cfg  = load_config()
    path = cfg["data"]["elliptic_path"]

    features = pd.read_csv(f"{path}elliptic_txs_features.csv", header=None)
    classes  = pd.read_csv(f"{path}elliptic_txs_classes.csv")
    edges    = pd.read_csv(f"{path}elliptic_txs_edgelist.csv")

    features.columns = ["txId"] + [f"f{i}" for i in range(1, len(features.columns))]
    df = features.merge(classes, on="txId")
    df = df[df["class"] != "unknown"].copy()
    df["label"]  = (df["class"] == "1").astype(int)
    df["source"] = "elliptic"

    os.makedirs("data/processed", exist_ok=True)
    edges.to_csv("data/processed/elliptic_edges.csv", index=False)

    print(f"Elliptic: {len(df)} транзакции, {df['label'].sum()} незаконни")
    print(f"Elliptic edges: {len(edges)} ребра")
    return df


# ── 2. Ethereum ───────────────────────────────────────────────────────────────

def fetch_address_txs(address: str, api_key: str,
                       max_txs: int = 10000) -> list:
    url = "https://api.etherscan.io/v2/api"
    params = {
        "chainid":    1,
        "module":     "account",
        "action":     "txlist",
        "address":    address,
        "startblock": 0,
        "endblock":   99999999,
        "page":       1,
        "offset":     min(max_txs, 10000),
        "sort":       "desc",
        "apikey":     api_key,
    }
    try:
        r    = requests.get(url, params=params, timeout=10)
        data = r.json()
        if data["status"] == "1":
            return data["result"]
    except Exception as e:
        print(f"Грешка при {address}: {e}")
    return []


def load_ethereum(fetch_live: bool = False):
    cfg   = load_config()
    path  = cfg["data"]["ethereum_path"]
    os.makedirs(path, exist_ok=True)
    local = f"{path}ethereum_txs.csv"

    if os.path.exists(local):
        df = pd.read_csv(local)
        print(f"Ethereum (локално): {len(df)} транзакции")
        return df

    if not fetch_live:
        print("Ethereum файлът не е намерен. "
              "Стартирай с fetch_live=True или свали ръчно.")
        return pd.DataFrame()

    api_key = os.getenv("ETHERSCAN_API_KEY", "")
    if not api_key:
        print("ETHERSCAN_API_KEY не е зададен в .env")
        return pd.DataFrame()

    normal_addrs = [
        "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045",
        "0xBE0eB53F46cd790Cd13851d5EFf43D12404d33E8",
    ]
    fraud_addrs = [
        "0x7F367cC41522cE07553e823bf3be79A889DEBE1B",
        "0x098B716B8Aaf21512996dC57EB0615e2383E2f96",
    ]

    rows = []
    for addr in normal_addrs:
        txs = fetch_address_txs(addr, api_key)
        for tx in txs:
            tx["address"] = addr
            tx["label"]   = 0
            tx["source"]  = "ethereum_normal"
            rows.append(tx)
        time.sleep(0.25)

    for addr in fraud_addrs:
        txs = fetch_address_txs(addr, api_key)
        for tx in txs:
            tx["address"] = addr
            tx["label"]   = 1
            tx["source"]  = "ethereum_fraud"
            rows.append(tx)
        time.sleep(0.25)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df.to_csv(local, index=False)
    print(f"Ethereum: {len(df)} транзакции свалени и записани")
    return df


# ── 3. Tornado Cash ───────────────────────────────────────────────────────────

def load_tornado_cash():
    cfg   = load_config()
    path  = cfg["data"]["tornado_path"]
    os.makedirs(path, exist_ok=True)
    local = f"{path}tornado_cash_txs.csv"

    if os.path.exists(local):
        df = pd.read_csv(local)
        df["label"]  = 1
        df["source"] = "tornado"

        if "type" in df.columns:
            deps = (df["type"] == "deposit").sum()
            wits = (df["type"] == "withdrawal").sum()
            print(f"Tornado Cash: {len(df)} транзакции "
                  f"(депозити: {deps}, тегления: {wits})")
        else:
            print(f"Tornado Cash: {len(df)} транзакции (реални данни)")
        return df

    print("Tornado Cash файлът не е намерен. "
          "Генерираме симулирани данни...")
    return _generate_tornado_sample()


def _generate_tornado_sample(n: int = 1000) -> pd.DataFrame:
    cfg   = load_config()
    rng   = np.random.default_rng(42)
    n_dep = int(n * 0.68)
    n_wit = n - n_dep

    deposits = pd.DataFrame({
        "txId":      [f"0x_dep_{i:06d}" for i in range(n_dep)],
        "value_eth": rng.normal(12.5, 5.0, n_dep).clip(0.1),
        "type":      "deposit",
        "timestamp": pd.date_range("2024-01-01", periods=n_dep, freq="2h"),
        "label":     1,
        "source":    "tornado",
    })
    withdrawals = pd.DataFrame({
        "txId":      [f"0x_wit_{i:06d}" for i in range(n_wit)],
        "value_eth": rng.normal(12.5, 5.0, n_wit).clip(0.1),
        "type":      "withdrawal",
        "timestamp": pd.date_range("2024-01-02", periods=n_wit, freq="3h"),
        "label":     1,
        "source":    "tornado",
    })

    df   = pd.concat([deposits, withdrawals], ignore_index=True)
    path = cfg["data"]["tornado_path"]
    df.to_csv(f"{path}tornado_cash_txs.csv", index=False)
    print(f"Tornado Cash (симулирани): {len(df)} транзакции")
    return df


# ── 4. Whales ─────────────────────────────────────────────────────────────────

def load_whales():
    cfg   = load_config()
    path  = cfg["data"]["whale_path"]
    os.makedirs(path, exist_ok=True)
    local = f"{path}whale_txs.csv"

    if os.path.exists(local):
        df = pd.read_csv(local)
        df["source"] = "whale"
        print(f"Whales: {len(df)} транзакции")
        return df

    print("Whale файлът не е намерен. Генерираме симулирани данни...")
    return _generate_whale_sample()


def _generate_whale_sample(n: int = 1200) -> pd.DataFrame:
    cfg  = load_config()
    rng  = np.random.default_rng(42)

    anomaly_types = rng.choice(
        ["exchange_transfer", "mixer_transfer", "high_frequency"],
        size=n, p=[0.5, 0.25, 0.25]
    )

    df = pd.DataFrame({
        "txId":           [f"0x_whale_{i:06d}" for i in range(n)],
        "value_btc":      rng.exponential(500, n),
        "value_eth":      rng.exponential(5000, n),
        "anomaly_type":   anomaly_types,
        "pct_of_balance": rng.uniform(0.05, 0.50, n),
        "timestamp":      pd.date_range("2024-01-01", periods=n, freq="6h"),
        "price_moved":    rng.choice([0, 1], size=n, p=[0.33, 0.67]),
        "source":         "whale",
    })

    df["label"] = (
        (df["anomaly_type"] == "mixer_transfer") |
        (df["pct_of_balance"] > cfg["anomaly"]["whale_transfer_pct"])
    ).astype(int)

    path = cfg["data"]["whale_path"]
    df.to_csv(f"{path}whale_txs.csv", index=False)
    print(f"Whales (симулирани): {len(df)} транзакции, "
          f"{df['label'].sum()} аномални")
    return df


# ── 5. Glassnode ──────────────────────────────────────────────────────────────

def load_glassnode():
    cfg   = load_config()
    path  = cfg["data"]["glassnode_path"]
    os.makedirs(path, exist_ok=True)
    local = f"{path}glassnode_metrics.csv"

    if os.path.exists(local):
        df = pd.read_csv(local, parse_dates=["date"])
        print(f"Glassnode: {len(df)} дни")
        return df

    print("Glassnode файлът не е намерен. Генерираме симулирани данни...")
    return _generate_glassnode_sample()


def _generate_glassnode_sample() -> pd.DataFrame:
    cfg   = load_config()
    rng   = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    n     = len(dates)

    df = pd.DataFrame({
        "date":             dates,
        "active_addresses": rng.integers(500_000, 1_200_000, n),
        "tx_count":         rng.integers(250_000, 400_000, n),
        "nvt_ratio":        rng.uniform(10, 150, n),
        "miner_reserves":   (np.linspace(1_900_000, 1_800_000, n)
                             + rng.normal(0, 5000, n)),
    })

    path = cfg["data"]["glassnode_path"]
    df.to_csv(f"{path}glassnode_metrics.csv", index=False)
    print(f"Glassnode (симулирани): {len(df)} дни")
    return df


# ── Главна функция ────────────────────────────────────────────────────────────

def load_all(fetch_ethereum_live: bool = False):
    print("=" * 50)
    print("ЗАРЕЖДАНЕ НА ВСИЧКИ ИЗТОЧНИЦИ")
    print("=" * 50)

    elliptic  = load_elliptic()
    ethereum  = load_ethereum(fetch_live=fetch_ethereum_live)
    tornado   = load_tornado_cash()
    whales    = load_whales()
    glassnode = load_glassnode()

    os.makedirs("data/processed", exist_ok=True)
    glassnode.to_csv("data/processed/glassnode.csv", index=False)

    frames = [df for df in [elliptic, ethereum, tornado, whales]
              if not df.empty]

    combined = pd.concat(frames, ignore_index=True)

    print(f"\n{'='*50}")
    print(f"ОБЩО: {len(combined):,} транзакции от {len(frames)} източника")
    print(f"Аномалии: {combined['label'].sum():,} "
          f"({combined['label'].mean()*100:.1f}%)")
    print(f"{'='*50}")

    return combined, glassnode


if __name__ == "__main__":
    df, gl = load_all()
    print("\nТранзакции по източници:")
    print(df.groupby("source")["label"].agg(["count", "sum"]))
    print("\nGlassnode примерни данни:")
    print(gl.head())