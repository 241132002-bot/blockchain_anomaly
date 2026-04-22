import pandas as pd
import numpy as np
import requests
import os
from dotenv import load_dotenv
import yaml

load_dotenv()

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def load_elliptic():
    cfg = load_config()
    path = cfg["data"]["elliptic_path"]
    
    features = pd.read_csv(f"{path}elliptic_txs_features.csv", header=None)
    classes  = pd.read_csv(f"{path}elliptic_txs_classes.csv")
    
    features.columns = ["txId"] + [f"f{i}" for i in range(1, len(features.columns))]
    df = features.merge(classes, on="txId")
    
    # Само етикетирани транзакции (без "unknown")
    df = df[df["class"] != "unknown"].copy()
    df["label"] = (df["class"] == "1").astype(int)
    df["source"] = "elliptic"
    
    print(f"Elliptic: {len(df)} транзакции, {df['label'].sum()} незаконни")
    return df

def load_ethereum():
    api_key = os.getenv("ETHERSCAN_API_KEY")
    cfg = load_config()
    
    # Зарежда от локален CSV ако вече е свален
    eth_path = cfg["data"]["ethereum_path"]
    local_file = f"{eth_path}ethereum_txs.csv"
    
    if os.path.exists(local_file):
        df = pd.read_csv(local_file)
        print(f"Ethereum (локално): {len(df)} транзакции")
        return df
    
    print("Ethereum файлът не е намерен. Свали го първо с fetch_ethereum.py")
    return pd.DataFrame()

def load_tornado_cash():
    cfg = load_config()
    path = cfg["data"]["ethereum_path"]
    local_file = f"{path}tornado_cash_txs.csv"
    
    if os.path.exists(local_file):
        df = pd.read_csv(local_file)
        df["label"] = 1
        df["source"] = "tornado"
        print(f"Tornado Cash: {len(df)} транзакции")
        return df
    
    print("Tornado Cash файлът не е намерен.")
    return pd.DataFrame()

def load_whales():
    cfg = load_config()
    path = cfg["data"]["ethereum_path"]
    local_file = f"{path}whale_txs.csv"
    
    if os.path.exists(local_file):
        df = pd.read_csv(local_file)
        df["source"] = "whale"
        print(f"Whales: {len(df)} транзакции")
        return df
    
    print("Whale файлът не е намерен.")
    return pd.DataFrame()

def load_all():
    print("Зареждане на всички източници...")
    elliptic = load_elliptic()
    ethereum = load_ethereum()
    tornado  = load_tornado_cash()
    whales   = load_whales()
    
    frames = [df for df in [elliptic, ethereum, tornado, whales] if not df.empty]
    
    if not frames:
        print("Няма заредени данни!")
        return pd.DataFrame()
    
    combined = pd.concat(frames, ignore_index=True)
    print(f"\nОбщо: {len(combined)} транзакции от {len(frames)} източника")
    return combined

if __name__ == "__main__":
    df = load_all()
    print(df.head())