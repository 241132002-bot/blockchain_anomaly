# Blockchain Anomaly Detection

Система за автоматично откриване на аномалии в блокчейн транзакции
чрез ансамблов модел: Isolation Forest + Random Forest + GraphSAGE.

## Резултати

| Модел            | Precision | Recall | F1    | AUC-ROC |
|------------------|-----------|--------|-------|---------|
| Isolation Forest | —         | —      | —     | —       |
| Random Forest    | 0.996     | 0.881  | 0.935 | 0.997   |
| GraphSAGE        | 0.544     | 0.874  | 0.671 | 0.962   |
| **Ансамбъл**     | **0.998** | **0.929** | **0.963** | **0.998** |

## Данни

- **Elliptic Dataset** — 46,564 транзакции (4,545 незаконни)
- **Etherscan API** — Ethereum транзакции
- **Tornado Cash** — 125,000 транзакции от миксер
- **Whale Tracker** — 700 адреса с големи баланси

## Инсталация

```bash
# Клонирай репозиторито
git clone https://github.com/твоето_ime/blockchain_anomaly.git
cd blockchain_anomaly

# Създай виртуална среда
python -m venv venv
source venv/bin/activate

# Инсталирай библиотеките
pip install -r requirements.txt
```

## Конфигурация

Създай `.env` файл с API ключовете: