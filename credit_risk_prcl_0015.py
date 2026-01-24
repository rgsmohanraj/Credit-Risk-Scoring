"""
Credit Risk Scoring for PRCL-0015 (Bank GoodCredit)

This script:
1) Loads Customer Account, Enquiry, and Demographics tables from MySQL.
2) Builds a feature matrix with customer-level aggregates.
3) Trains and evaluates a baseline model with Gini and rank ordering (deciles).

Default DB credentials are sourced from the business case document but can be
overridden via environment variables for safety.
"""

from __future__ import annotations

import argparse
import os
import warnings
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier


@dataclass
class DbConfig:
    host: str
    port: int
    user: str
    password: str
    database: str


def get_db_config() -> DbConfig:
    return DbConfig(
        host=os.getenv("PRCL_DB_HOST", "18.136.157.135"),
        port=int(os.getenv("PRCL_DB_PORT", "3306")),
        user=os.getenv("PRCL_DB_USER", "dm_team1"),
        password=os.getenv("PRCL_DB_PASSWORD", "DM!$Team&279@20!"),
        database=os.getenv("PRCL_DB_NAME", "project_banking"),
    )


def _load_sql_table(
    table_name: str,
    db: DbConfig,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    try:
        from sqlalchemy import create_engine
    except ImportError as exc:
        raise ImportError(
            "sqlalchemy is required to connect to MySQL. "
            "Install with: pip install sqlalchemy pymysql"
        ) from exc

    limit_clause = f" LIMIT {int(limit)}" if limit else ""
    query = f"SELECT * FROM {table_name}{limit_clause}"
    try:
        from sqlalchemy.engine import URL
        engine = create_engine(
            URL.create(
                "mysql+pymysql",
                username=db.user,
                password=db.password,
                host=db.host,
                port=db.port,
                database=db.database,
            )
        )
    except Exception:
        # Fallback for older SQLAlchemy versions
        from urllib.parse import quote_plus

        password = quote_plus(db.password)
        engine = create_engine(
            f"mysql+pymysql://{db.user}:{password}@{db.host}:{db.port}/{db.database}"
        )
    return pd.read_sql(query, engine)


def load_tables(limit: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    db = get_db_config()
    cust_account = _load_sql_table("Cust_Account", db, limit=limit)
    cust_enquiry = _load_sql_table("Cust_Enquiry", db, limit=limit)
    cust_demo = _load_sql_table("Cust_Demographics", db, limit=limit)
    return (
        _normalize_columns(cust_account),
        _normalize_columns(cust_enquiry),
        _normalize_columns(cust_demo),
    )


def _to_datetime(df: pd.DataFrame, columns: Iterable[str]) -> None:
    for col in columns:
        if col in df.columns:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Could not infer format",
                    category=UserWarning,
                )
                df[col] = pd.to_datetime(df[col], errors="coerce")


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.replace({0: np.nan})


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    return df


def _parse_payment_history(text: str) -> list:
    """
    Parses payment history strings into numeric DPD values.
    Expected input is a string of tokens (e.g., '000,030,060').
    Non-numeric tokens are ignored.
    """
    if not isinstance(text, str):
        return []
    tokens = [t.strip() for t in text.replace("|", ",").split(",")]
    values = []
    for t in tokens:
        try:
            values.append(int(t))
        except ValueError:
            continue
    return values


def _count_dpd_bucket(values: list, low: int, high: int) -> int:
    return sum(1 for v in values if low <= v <= high)


def _months_to_first_30_plus(values: list) -> float:
    """
    Returns the number of months until the first 30+ DPD appears.
    Uses a 1-based index to represent month count; NaN if none found.
    """
    for idx, v in enumerate(values):
        if v >= 30:
            return float(idx + 1)
    return float("nan")


def _is_secured_purpose(purpose: object) -> bool:
    if purpose is None or (isinstance(purpose, float) and np.isnan(purpose)):
        return False
    text = str(purpose).strip().lower()
    if not text:
        return False
    secured_keywords = [
        "secured",
        "mortgage",
        "home",
        "housing",
        "auto",
        "vehicle",
        "car",
        "gold",
        "property",
    ]
    return any(k in text for k in secured_keywords)


def build_account_features(cust_account: pd.DataFrame) -> pd.DataFrame:
    _to_datetime(
        cust_account,
        [
            "dt_opened",
            "upload_dt",
            "opened_dt",
            "last_paymt_dt",
            "closed_dt",
            "reporting_dt",
            "paymt_str_dt",
            "paymt_end_dt",
        ],
    )

    account = cust_account.copy()
    account["creditlimit"] = pd.to_numeric(account.get("creditlimit"), errors="coerce")
    account["cashlimit"] = pd.to_numeric(account.get("cashlimit"), errors="coerce")
    account["cur_balance_amt"] = pd.to_numeric(account.get("cur_balance_amt"), errors="coerce")

    account["diff_lastpaymt_opened_dt"] = (
        account["last_paymt_dt"] - account["opened_dt"]
    ).dt.days

    payment_histories = (
        account[["paymenthistory1", "paymenthistory2"]]
        .fillna("")
        .agg(lambda x: ",".join(map(str, x)), axis=1)
    )
    account["payment_history_values"] = payment_histories.apply(_parse_payment_history)
    account["payment_history_mean_length"] = account["payment_history_values"].apply(len)
    account["payment_history_avg_dpd_0_29_bucket"] = account["payment_history_values"].apply(
        lambda v: _count_dpd_bucket(v, 0, 29)
    )
    account["months_to_first_30_plus"] = account["payment_history_values"].apply(
        _months_to_first_30_plus
    )

    account["total_credit_limit"] = account["creditlimit"].fillna(0) + account["cashlimit"].fillna(0)

    grouped = account.groupby("customer_no", dropna=False)
    features = pd.DataFrame(
        {
            "customer_no": grouped.size().index,
            "acct_count": grouped.size().values,
            "total_diff_lastpaymt_opened_dt": grouped["diff_lastpaymt_opened_dt"].sum(min_count=1),
            "mean_diff_lastpaymt_opened_dt": grouped["diff_lastpaymt_opened_dt"].mean(),
            "payment_history_mean_length": grouped["payment_history_mean_length"].mean(),
            "payment_history_avg_dpd_0_29_bucket": grouped["payment_history_avg_dpd_0_29_bucket"].mean(),
            "min_months_last_30_plus": grouped["months_to_first_30_plus"].min(),
            "total_cur_balance_amt": grouped["cur_balance_amt"].sum(min_count=1),
            "total_credit_limit": grouped["total_credit_limit"].sum(min_count=1),
            "mean_cur_balance_amt": grouped["cur_balance_amt"].mean(),
            "mean_credit_limit": grouped["total_credit_limit"].mean(),
        }
    )
    features = features.reset_index(drop=True)

    features["ratio_currbalance_creditlimit"] = _safe_divide(
        features["total_cur_balance_amt"],
        features["total_credit_limit"],
    )
    features["utilisation_trend"] = _safe_divide(
        features["total_cur_balance_amt"],
        features["total_credit_limit"],
    ) / _safe_divide(
        features["mean_cur_balance_amt"],
        features["mean_credit_limit"],
    )
    return features


def build_enquiry_features(cust_enquiry: pd.DataFrame) -> pd.DataFrame:
    _to_datetime(cust_enquiry, ["dt_opened", "upload_dt", "enquiry_dt"])

    enquiry = cust_enquiry.copy()
    enquiry["days_since_enquiry"] = (enquiry["dt_opened"] - enquiry["enquiry_dt"]).dt.days
    enquiry["is_secured_enquiry"] = enquiry["enq_purpose"].apply(_is_secured_purpose)

    grouped = enquiry.groupby("customer_no", dropna=False)
    features = pd.DataFrame(
        {
            "customer_no": grouped.size().index,
            "enquiry_count": grouped.size().values,
            "mean_diff_open_enquiry_dt": grouped["days_since_enquiry"].mean(),
            "max_freq_enquiry": grouped["enq_purpose"].agg(
                lambda s: s.value_counts().idxmax() if s.notna().any() else np.nan
            ),
            "count_enquiry_recency_90": grouped["days_since_enquiry"].agg(
                lambda s: (s <= 90).sum()
            ),
            "count_enquiry_recency_365": grouped["days_since_enquiry"].agg(
                lambda s: (s <= 365).sum()
            ),
            "secured_enquiry_ratio": grouped["is_secured_enquiry"].mean(),
        }
    )
    features = features.reset_index(drop=True)

    features["max_freq_enquiry"] = features["max_freq_enquiry"].astype("category").cat.codes
    features["perc_unsecured_others"] = 1 - features["secured_enquiry_ratio"]
    return features


def build_feature_matrix(
    cust_account: pd.DataFrame, cust_enquiry: pd.DataFrame, cust_demo: pd.DataFrame
) -> pd.DataFrame:
    account_features = build_account_features(cust_account)
    enquiry_features = build_enquiry_features(cust_enquiry)

    base = cust_demo.copy()
    base.columns = [c.strip() for c in base.columns]

    merged = base.merge(account_features, on="customer_no", how="left")
    merged = merged.merge(enquiry_features, on="customer_no", how="left")
    return merged


def compute_gini(y_true: pd.Series, y_score: pd.Series) -> float:
    auc = roc_auc_score(y_true, y_score)
    return 2 * auc - 1


def rank_ordering_by_decile(
    y_true: pd.Series, y_score: pd.Series
) -> pd.DataFrame:
    df = pd.DataFrame({"y_true": y_true, "y_score": y_score})
    df["decile"] = pd.qcut(df["y_score"], 10, labels=False, duplicates="drop") + 1
    grouped = df.groupby("decile", as_index=False)
    return grouped.agg(
        bad_rate=("y_true", "mean"),
        count=("y_true", "size"),
    ).sort_values("decile", ascending=False)


def train_and_evaluate(df: pd.DataFrame, target_col: str = "Bad_label") -> None:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in feature matrix.")

    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])

    X = X.apply(pd.to_numeric, errors="ignore")
    X = pd.get_dummies(X, dummy_na=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = GradientBoostingClassifier(random_state=42, learning_rate=0.1)
    model.fit(X_train, y_train)

    y_pred = model.predict_proba(X_test)[:, 1]
    gini = compute_gini(y_test, y_pred)
    deciles = rank_ordering_by_decile(y_test, y_pred)

    print(f"Gini: {gini:.4f}")
    print("\nRank Ordering (Deciles):")
    print(deciles.to_string(index=False))


def analyze_business_case(df: pd.DataFrame, target_col: str = "Bad_label") -> None:
    """
    Deeper analysis aligned to the business case goals:
    - Target balance
    - Missingness summary
    - Feature gains via baseline model importance
    - Rank ordering (deciles)
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in feature matrix.")

    print("Target balance:")
    print(df[target_col].value_counts(dropna=False))

    missing = df.isna().mean().sort_values(ascending=False).head(15)
    print("\nTop missingness rates:")
    print(missing.to_string())

    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])
    X = X.apply(pd.to_numeric, errors="ignore")
    X = pd.get_dummies(X, dummy_na=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = GradientBoostingClassifier(random_state=42, learning_rate=0.1)
    model.fit(X_train, y_train)
    y_pred = model.predict_proba(X_test)[:, 1]

    gini = compute_gini(y_test, y_pred)
    print(f"\nGini: {gini:.4f}")

    deciles = rank_ordering_by_decile(y_test, y_pred)
    print("\nRank Ordering (Deciles):")
    print(deciles.to_string(index=False))

    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=False).head(20)
    print("\nTop 20 features by gain (importance):")
    print(importances.to_string())


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="PRCL-0015 Credit Risk Scoring pipeline."
    )
    parser.add_argument("--limit", type=int, default=None, help="Row limit for each table.")
    parser.add_argument(
        "--export-features",
        type=str,
        default=None,
        help="Path to save the feature matrix as CSV.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train and evaluate a baseline model.",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run deeper business-case analysis and feature gains.",
    )
    args, _ = parser.parse_known_args(argv)

    cust_account, cust_enquiry, cust_demo = load_tables(limit=args.limit)
    features = build_feature_matrix(cust_account, cust_enquiry, cust_demo)

    if args.export_features:
        features.to_csv(args.export_features, index=False)
        print(f"Saved feature matrix to {args.export_features}")

    if args.train:
        train_and_evaluate(features)

    if args.analyze:
        analyze_business_case(features)

    return 0


if __name__ == "__main__":
    def _running_in_ipython() -> bool:
        try:
            from IPython import get_ipython
        except Exception:
            return False
        shell = get_ipython()
        if shell is None:
            return False
        return "IPKernelApp" in shell.config

    exit_code = main()
    if not _running_in_ipython():
        raise SystemExit(exit_code)
