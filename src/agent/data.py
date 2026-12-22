"""
UCI "Default of Credit Card Clients" loader.

Source: Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine
Learning Repository. https://doi.org/10.24432/C55S3H. Licensed CC BY 4.0.

Changes made here: columns renamed, integer codes mapped to labels, only the
three most recent months kept, a derived `utilisation` ratio added. SEX and
MARRIAGE are dropped, and AGE is used only to slice monitoring reports, never as
a model input.
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
XLS_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
CACHE = Path("data/uci/clients.csv.gz")

EDUCATION = {1: "graduate_school", 2: "university", 3: "high_school"}  # everything else: other
REPAY = {-2: "no_use", -1: "paid_in_full", 0: "revolving", 1: "late_1", 2: "late_2"}  # 3+: late_3plus
REPAY_ORDER = ["no_use", "paid_in_full", "revolving", "late_1", "late_2", "late_3plus"]
EDU_ORDER = ["graduate_school", "university", "high_school", "other"]

AMOUNTS = ["credit_limit", "bill_amt_m1", "bill_amt_m2", "bill_amt_m3",
           "pay_amt_m1", "pay_amt_m2", "pay_amt_m3"]
REPAYS = ["repay_status_m1", "repay_status_m2", "repay_status_m3"]
CATEGORICAL = ["education", *REPAYS]
RAW_FEATURES = [*AMOUNTS, *CATEGORICAL]
FEATURES = [*AMOUNTS, "utilisation", *CATEGORICAL]


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """Map the raw UCI columns to the names used by the monitored card model."""
    out = pd.DataFrame({"client_id": raw["ID"].astype(int)})
    out["credit_limit"] = raw["LIMIT_BAL"].astype(float)
    for month, col in enumerate(["PAY_0", "PAY_2", "PAY_3"], start=1):
        out[f"repay_status_m{month}"] = raw[col].map(REPAY).fillna("late_3plus")
    for month in (1, 2, 3):
        out[f"bill_amt_m{month}"] = raw[f"BILL_AMT{month}"].astype(float)
        out[f"pay_amt_m{month}"] = raw[f"PAY_AMT{month}"].astype(float)
    out["education"] = raw["EDUCATION"].map(EDUCATION).fillna("other")
    out["age"] = raw["AGE"].astype(int)
    out["defaulted"] = raw["default payment next month"].astype(int)
    return out


def load_clients(cache: Path = CACHE) -> pd.DataFrame:
    """Return the tidy dataset, downloading and checksumming it on first use."""
    if cache.exists():
        return pd.read_csv(cache)
    with urllib.request.urlopen(URL, timeout=90) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    xls = archive.read(archive.namelist()[0])
    if hashlib.sha256(xls).hexdigest() != XLS_SHA256:
        raise RuntimeError("UCI file does not match the pinned checksum")
    df = tidy(pd.read_excel(io.BytesIO(xls), header=1, engine="calamine"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def add_utilisation(df: pd.DataFrame) -> pd.DataFrame:
    """Derived upstream of the model, so a corrupted input corrupts it too."""
    limit = df["credit_limit"].where(df["credit_limit"] != 0)
    df["utilisation"] = (df["bill_amt_m1"] / limit).astype(float).round(4)
    return df


def encode(df: pd.DataFrame) -> np.ndarray:
    """Model matrix. Labels the encoder has never seen become missing."""
    cols = [df[c].astype(float) for c in [*AMOUNTS, "utilisation"]]
    cols.append(df["education"].map({v: i for i, v in enumerate(EDU_ORDER)}).astype(float))
    order = {v: i for i, v in enumerate(REPAY_ORDER)}
    cols.extend(df[c].map(order).astype(float) for c in REPAYS)
    return np.column_stack(cols)
