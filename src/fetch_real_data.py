import os
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

ETHERSCAN_KEY   = os.getenv("ETHERSCAN_API_KEY", "")
GLASSNODE_KEY   = os.getenv("GLASSNODE_API_KEY", "")
CRYPTOQUANT_KEY = os.getenv("CRYPTOQUANT_API_KEY", "")
ALCHEMY_KEY     = os.getenv("ALCHEMY_API_KEY", "")
COINGECKO_KEY   = os.getenv("COINGECKO_API_KEY", "")
NANSEN_KEY      = os.getenv("NANSEN_API_KEY", "")
CMC_KEY         = os.getenv("COINMARKETCAP_API_KEY", "")

ALCHEMY_URL = f"https://eth-mainnet.g.alchemy.com/v2/{ALCHEMY_KEY}"

os.makedirs("data/raw/ethereum",  exist_ok=True)
os.makedirs("data/raw/glassnode", exist_ok=True)
os.makedirs("data/raw/whales",    exist_ok=True)
os.makedirs("data/raw/prices",    exist_ok=True)
os.makedirs("data/raw/tornado",   exist_ok=True)


# ── 1. Etherscan V2 — транзакции по адрес ────────────────────────────────────

NORMAL_ADDRESSES = [
    "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045",
    "0xBE0eB53F46cd790Cd13851d5EFf43D12404d33E8",
    "0x47ac0Fb4F2D84898e4D9E7b4DaB3C24507a6D503",
    "0x8894E0a0c962CB723c1976a4421c95949bE2D4E3",
    "0x28C6c06298d514Db089934071355E5743bf21d60",
]

FRAUD_ADDRESSES = [
    "0x7F367cC41522cE07553e823bf3be79A889DEBE1B",
    "0x098B716B8Aaf21512996dC57EB0615e2383E2f96",
    "0x3cffd56b47278a68b6f3845fc7db58e9a0445175",
    "0xA7e5d5A720f06526557c513402f2e6B5fA20b008",
    "0x1da5821544e25c636c1417ba96ade4cf6d2f9b5a",
]

TORNADO_ADDRESSES = [
    "0x12D66f87A04A9E220C9D05E036571B72a14Dd5c7",
    "0x47CE0C6eD5B0Ce3d3A51fdb1C52DC66a7c3c2936",
    "0x910Cbd523D972eb0a6f4cAe4618aD62622b39DbF",
    "0xA160cdAB225685dA1d56aa342Ad8841c3b53f291",
]


def fetch_etherscan_txs(address: str, label: int,
                         max_txs: int = 5000) -> pd.DataFrame:
    url    = "https://api.etherscan.io/v2/api"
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
        "apikey":     ETHERSCAN_KEY,
    }
    try:
        r    = requests.get(url, params=params, timeout=15)
        data = r.json()
        if data["status"] == "1" and data["result"]:
            df = pd.DataFrame(data["result"])
            df["address"] = address
            df["label"]   = label
            df["source"]  = ("ethereum_normal" if label == 0
                             else "ethereum_fraud")
            print(f"  {address[:10]}... -> {len(df)} транзакции")
            return df
        else:
            print(f"  {address[:10]}... -> "
                  f"{data.get('message', 'няма данни')}")
    except Exception as e:
        print(f"  Грешка при {address[:10]}: {e}")
    return pd.DataFrame()


def fetch_all_ethereum() -> pd.DataFrame:
    print("\n[1/7] Etherscan — Ethereum транзакции...")
    frames = []

    for address in NORMAL_ADDRESSES:
        df = fetch_etherscan_txs(address, label=0)
        if not df.empty:
            frames.append(df)
        time.sleep(0.3)

    for address in FRAUD_ADDRESSES:
        df = fetch_etherscan_txs(address, label=1)
        if not df.empty:
            frames.append(df)
        time.sleep(0.3)

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined.to_csv("data/raw/ethereum/ethereum_txs.csv", index=False)
        print(f"  Записано: {len(combined)} транзакции")
        return combined

    print("  Etherscan: няма данни")
    return pd.DataFrame()


# ── 2. CoinMarketCap — исторически цени BTC/ETH ───────────────────────────────

def fetch_cmc_prices() -> pd.DataFrame:
    print("\n[2/7] CoinMarketCap — исторически цени BTC/ETH...")
    headers = {
        "X-CMC_PRO_API_KEY": CMC_KEY,
        "Accept":            "application/json",
    }

    coins  = {"1": "btc", "1027": "eth"}
    frames = []

    for coin_id, symbol in coins.items():
        url    = ("https://pro-api.coinmarketcap.com/v2/cryptocurrency"
                  "/quotes/historical")
        params = {
            "id":         coin_id,
            "time_start": "2024-01-01",
            "time_end":   "2025-12-31",
            "interval":   "daily",
            "convert":    "USD",
            "count":      730,
        }
        try:
            r    = requests.get(url, params=params,
                                headers=headers, timeout=15)
            data = r.json()

            if "data" in data and str(coin_id) in data["data"]:
                quotes = data["data"][str(coin_id)]["quotes"]
                rows   = []
                for q in quotes:
                    rows.append({
                        "date":             q["timestamp"][:10],
                        f"{symbol}_price":  q["quote"]["USD"]["price"],
                        f"{symbol}_volume": q["quote"]["USD"]["volume_24h"],
                        f"{symbol}_mcap":   q["quote"]["USD"]["market_cap"],
                    })
                df = pd.DataFrame(rows)
                frames.append(df)
                print(f"  {symbol.upper()}: {len(df)} дни")
            else:
                err = (data.get("status", {})
                           .get("error_message", "няма данни"))
                print(f"  {symbol.upper()}: {err}")
        except Exception as e:
            print(f"  Грешка при {symbol}: {e}")
        time.sleep(1)

    if frames:
        result = frames[0]
        for f in frames[1:]:
            result = result.merge(f, on="date", how="outer")
        result.to_csv("data/raw/prices/btc_eth_prices.csv", index=False)
        print(f"  Записано: {len(result)} дни")
        return result

    print("  CMC неуспешен, опитваме CoinGecko...")
    return _fetch_coingecko_prices()


def _fetch_coingecko_prices() -> pd.DataFrame:
    headers = {"x-cg-api-key": COINGECKO_KEY}
    coins   = {"bitcoin": "btc", "ethereum": "eth"}
    frames  = []

    for coin_id, symbol in coins.items():
        url    = (f"https://api.coingecko.com/api/v3/coins/"
                  f"{coin_id}/market_chart")
        params = {"vs_currency": "usd", "days": "730", "interval": "daily"}
        try:
            r    = requests.get(url, params=params,
                                headers=headers, timeout=15)
            data = r.json()
            if "prices" in data:
                df = pd.DataFrame(data["prices"],
                                  columns=["timestamp", f"{symbol}_price"])
                df["date"] = pd.to_datetime(
                    df["timestamp"], unit="ms").dt.date
                if "total_volumes" in data:
                    vols = pd.DataFrame(
                        data["total_volumes"],
                        columns=["timestamp", f"{symbol}_volume"])
                    df[f"{symbol}_volume"] = vols[f"{symbol}_volume"].values
                frames.append(
                    df[["date", f"{symbol}_price", f"{symbol}_volume"]])
                print(f"  CoinGecko {symbol.upper()}: {len(df)} дни")
        except Exception as e:
            print(f"  CoinGecko грешка {symbol}: {e}")
        time.sleep(1)

    if frames:
        result = frames[0]
        for f in frames[1:]:
            result = result.merge(f, on="date", how="outer")
        result.to_csv("data/raw/prices/btc_eth_prices.csv", index=False)
        print(f"  Записано: {len(result)} дни")
        return result

    print("  Цени: генерираме симулирани данни...")
    return _generate_price_fallback()


def _generate_price_fallback() -> pd.DataFrame:
    rng   = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    n     = len(dates)
    df    = pd.DataFrame({
        "date":       dates.astype(str),
        "btc_price":  np.cumsum(rng.normal(0, 500, n)) + 42000,
        "eth_price":  np.cumsum(rng.normal(0, 50,  n)) + 2200,
        "btc_volume": rng.uniform(20e9, 50e9, n),
        "eth_volume": rng.uniform(10e9, 30e9, n),
    })
    df.to_csv("data/raw/prices/btc_eth_prices.csv", index=False)
    print(f"  Симулирани: {len(df)} дни")
    return df


# ── 3. Glassnode — BTC метрики ────────────────────────────────────────────────

def fetch_glassnode() -> pd.DataFrame:
    print("\n[3/7] Glassnode — BTC метрики...")
    base = "https://api.glassnode.com/v1/metrics"

    endpoints = {
        "active_addresses": f"{base}/addresses/active_count",
        "tx_count":         f"{base}/transactions/count",
        "nvt_ratio":        f"{base}/indicators/nvt",
        "miner_reserves":   f"{base}/mining/miners_unspent_supply",
    }

    params = {
        "a":                "BTC",
        "i":                "24h",
        "s":                int((datetime.now()
                                 - timedelta(days=730)).timestamp()),
        "u":                int(datetime.now().timestamp()),
        "timestamp_format": "humanized",
        "api_key":          GLASSNODE_KEY,
    }

    frames = {}
    for name, url in endpoints.items():
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code != 200:
                print(f"  {name}: HTTP {r.status_code}")
                continue
            data = r.json()
            if isinstance(data, list) and data:
                df = pd.DataFrame(data)
                df.columns = ["date", name]
                frames[name] = df
                print(f"  {name}: {len(df)} записа")
            else:
                print(f"  {name}: няма данни (безплатен план)")
        except Exception as e:
            print(f"  Грешка при {name}: {e}")
        time.sleep(0.5)

    if frames:
        result = list(frames.values())[0]
        for df in list(frames.values())[1:]:
            result = result.merge(df, on="date", how="outer")
        result.to_csv("data/raw/glassnode/glassnode_metrics.csv",
                      index=False)
        print(f"  Записано: {len(result)} дни")
        return result

    print("  Glassnode: генерираме симулирани данни...")
    return _generate_glassnode_fallback()


def _generate_glassnode_fallback() -> pd.DataFrame:
    rng   = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    n     = len(dates)
    df    = pd.DataFrame({
        "date":             dates.astype(str),
        "active_addresses": rng.integers(500_000, 1_200_000, n),
        "tx_count":         rng.integers(250_000, 400_000, n),
        "nvt_ratio":        rng.uniform(10, 150, n),
        "miner_reserves":   (np.linspace(1_900_000, 1_800_000, n)
                             + rng.normal(0, 5000, n)),
    })
    df.to_csv("data/raw/glassnode/glassnode_metrics.csv", index=False)
    print(f"  Симулирани: {len(df)} дни")
    return df


# ── 4. CryptoQuant — exchange flows ──────────────────────────────────────────

def fetch_cryptoquant() -> pd.DataFrame:
    print("\n[4/7] CryptoQuant — exchange flows...")
    headers = {
        "Authorization": f"Bearer {CRYPTOQUANT_KEY}",
        "Content-Type":  "application/json",
    }

    endpoints = {
        "exchange_inflow":  ("https://api.cryptoquant.com/v1/btc/"
                             "exchange-flows/inflow"),
        "exchange_outflow": ("https://api.cryptoquant.com/v1/btc/"
                             "exchange-flows/outflow"),
        "miner_outflow":    ("https://api.cryptoquant.com/v1/btc/"
                             "miner-flows/outflow"),
    }

    params = {
        "window":   "day",
        "from":     "20240101",
        "to":       "20251231",
        "limit":    730,
        "exchange": "binance",
    }

    frames = {}
    for name, url in endpoints.items():
        try:
            r    = requests.get(url, params=params,
                                headers=headers, timeout=15)
            data = r.json()
            if ("result" in data
                    and "data" in data["result"]
                    and data["result"]["data"]):
                df = pd.DataFrame(data["result"]["data"])
                frames[name] = df
                print(f"  {name}: {len(df)} записа")
            else:
                print(f"  {name}: {data.get('message', 'няма данни')}")
        except Exception as e:
            print(f"  Грешка при {name}: {e}")
        time.sleep(0.5)

    if frames:
        result = list(frames.values())[0]
        for df in list(frames.values())[1:]:
            if "date" in df.columns:
                result = result.merge(df, on="date", how="outer")
        result.to_csv("data/raw/whales/cryptoquant_flows.csv", index=False)
        print(f"  Записано: {len(result)} записа")
        return result

    print("  CryptoQuant: генерираме симулирани данни...")
    return _generate_whale_fallback()


def _generate_whale_fallback() -> pd.DataFrame:
    rng           = np.random.default_rng(42)
    n             = 1200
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
        (df["pct_of_balance"] > 0.10)
    ).astype(int)
    df.to_csv("data/raw/whales/whale_txs.csv", index=False)
    print(f"  Симулирани: {len(df)} транзакции")
    return df


# ── 5. Alchemy — последни Ethereum блокове ────────────────────────────────────

def fetch_alchemy_blocks(n_blocks: int = 20) -> pd.DataFrame:
    print("\n[5/7] Alchemy — последни Ethereum блокове...")
    try:
        r      = requests.post(ALCHEMY_URL, timeout=15, json={
            "jsonrpc": "2.0", "id": 1,
            "method":  "eth_blockNumber", "params": []
        })
        latest = int(r.json()["result"], 16)
        print(f"  Последен блок: {latest:,}")

        rows = []
        for i in range(n_blocks):
            block_num = hex(latest - i)
            r2        = requests.post(ALCHEMY_URL, timeout=15, json={
                "jsonrpc": "2.0", "id": 1,
                "method":  "eth_getBlockByNumber",
                "params":  [block_num, True]
            })
            data = r2.json().get("result", {})
            if data and "transactions" in data:
                for tx in data["transactions"][:20]:
                    rows.append({
                        "hash":        tx.get("hash"),
                        "from":        tx.get("from"),
                        "to":          tx.get("to"),
                        "value_wei":   int(tx.get("value",    "0x0"), 16),
                        "gas":         int(tx.get("gas",      "0x0"), 16),
                        "gasPrice":    int(tx.get("gasPrice", "0x0"), 16),
                        "blockNumber": latest - i,
                        "label":       0,
                        "source":      "alchemy_live",
                    })
            time.sleep(0.1)

        if rows:
            df = pd.DataFrame(rows)
            df["value_eth"] = df["value_wei"] / 1e18
            df.to_csv("data/raw/ethereum/alchemy_blocks.csv", index=False)
            print(f"  Записано: {len(df)} транзакции от {n_blocks} блока")
            return df

    except Exception as e:
        print(f"  Грешка при Alchemy: {e}")
    return pd.DataFrame()


# ── 6. Tornado Cash адреси (Etherscan V2) ─────────────────────────────────────

def fetch_tornado_addresses() -> pd.DataFrame:
    print("\n[6/7] Tornado Cash — транзакции...")
    frames = []

    for address in TORNADO_ADDRESSES:
        url    = "https://api.etherscan.io/v2/api"
        params = {
            "chainid":    1,
            "module":     "account",
            "action":     "txlist",
            "address":    address,
            "startblock": 0,
            "endblock":   99999999,
            "page":       1,
            "offset":     500,
            "sort":       "desc",
            "apikey":     ETHERSCAN_KEY,
        }
        try:
            r    = requests.get(url, params=params, timeout=15)
            data = r.json()
            if data["status"] == "1" and data["result"]:
                df = pd.DataFrame(data["result"])
                df["tornado_address"] = address
                df["label"]           = 1
                df["source"]          = "tornado"
                frames.append(df)
                print(f"  {address[:10]}... -> {len(df)} транзакции")
            else:
                print(f"  {address[:10]}... -> "
                      f"{data.get('message', 'няма данни')}")
        except Exception as e:
            print(f"  Грешка: {e}")
        time.sleep(0.3)

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined.to_csv("data/raw/tornado/tornado_cash_txs.csv",
                        index=False)
        print(f"  Записано: {len(combined)} Tornado Cash транзакции")
        return combined

    print("  Tornado Cash: няма данни")
    return pd.DataFrame()


# ── 7. Проверка на файловете ──────────────────────────────────────────────────

def check_data_status():
    print("\n[7/7] Проверка на файловете...")
    files = {
        "Ethereum транзакции": "data/raw/ethereum/ethereum_txs.csv",
        "Alchemy блокове":     "data/raw/ethereum/alchemy_blocks.csv",
        "Tornado Cash":        "data/raw/tornado/tornado_cash_txs.csv",
        "Цени BTC/ETH":        "data/raw/prices/btc_eth_prices.csv",
        "Glassnode":           "data/raw/glassnode/glassnode_metrics.csv",
        "Whale данни":         "data/raw/whales/whale_txs.csv",
    }
    for name, path in files.items():
        if os.path.exists(path):
            df = pd.read_csv(path)
            print(f"  {name}: {len(df):,} реда")
        else:
            print(f"  {name}: ЛИПСВА")


# ── Главна функция ────────────────────────────────────────────────────────────

def fetch_all():
    print("=" * 55)
    print("СВАЛЯНЕ НА РЕАЛНИ ДАННИ ОТ ВСИЧКИ APIs")
    print("=" * 55)

    eth_df    = fetch_all_ethereum()
    prices_df = fetch_cmc_prices()
    glass_df  = fetch_glassnode()
    cq_df     = fetch_cryptoquant()
    alch_df   = fetch_alchemy_blocks(n_blocks=20)
    torn_df   = fetch_tornado_addresses()

    check_data_status()

    print("\n" + "=" * 55)
    print("РЕЗЮМЕ:")
    print(f"  Ethereum транзакции : {len(eth_df):,}")
    print(f"  Ценови данни        : {len(prices_df):,} дни")
    print(f"  Glassnode метрики   : {len(glass_df):,} дни")
    print(f"  Alchemy блокове     : {len(alch_df):,} транзакции")
    print(f"  Tornado Cash        : {len(torn_df):,} транзакции")
    print("=" * 55)
    print("\nДанните са записани в data/raw/")


if __name__ == "__main__":
    fetch_all()