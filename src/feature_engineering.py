
import numpy as np
import pandas as pd


# ==========================================
# 1. Original feature definitions
# ==========================================

REPAYMENT_COLS = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

BILL_COLS = [
    f"BILL_AMT{i}" for i in range(1, 7)
]

PAYMENT_COLS = [
    f"PAY_AMT{i}" for i in range(1, 7)
]

ORIGINAL_FEATURES = (
    ["LIMIT_BAL"]
    + REPAYMENT_COLS
    + BILL_COLS
    + PAYMENT_COLS
)


# ==========================================
# 2. Helper functions
# ==========================================

def longest_streak(values):

    longest = 0
    current = 0

    for value in values:

        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    return longest


def current_streak(values):

    count = 0

    for value in values[::-1]:

        if value:
            count += 1
        else:
            break

    return count


def calculate_recency(flags):

    reversed_flags = flags[:, ::-1]

    return np.where(
        reversed_flags.any(axis=1),
        reversed_flags.argmax(axis=1),
        6
    )


def calculate_trend(values):

    centered_months = (
        np.arange(6, dtype=float) - 2.5
    )

    return (
        values @ centered_months
        / np.sum(centered_months ** 2)
    )


# ==========================================
# 3. Main feature engineering function
# ==========================================

def generate_features(raw_data, model_features=None):

    missing_columns = [
        col for col in ORIGINAL_FEATURES
        if col not in raw_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing input features: {missing_columns}"
        )

    df = raw_data[ORIGINAL_FEATURES].copy()

    df = df.apply(pd.to_numeric, errors="raise")

    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(
            "Original inputs must contain finite values."
        )

    if (df["LIMIT_BAL"] <= 0).any():
        raise ValueError(
            "Credit limit must be greater than zero."
        )

    if (df[PAYMENT_COLS] < 0).any().any():
        raise ValueError(
            "Payment amounts cannot be negative."
        )

    # Chronological order: April to September

    repayment = df[
        REPAYMENT_COLS[::-1]
    ].to_numpy(dtype=float)

    bills = df[
        BILL_COLS[::-1]
    ].to_numpy(dtype=float)

    payments = df[
        PAYMENT_COLS[::-1]
    ].to_numpy(dtype=float)

    # ======================================
    # 4. Repayment behaviour: 7 features
    # ======================================

    delay_flags = repayment > 0

    positive_delays = np.clip(
        repayment, 0, None
    )

    df["DELAY_FREQUENCY"] = (
        delay_flags.sum(axis=1)
    )

    df["MAX_DELAY"] = (
        positive_delays.max(axis=1)
    )

    df["AVG_DELAY"] = (
        positive_delays.mean(axis=1)
    )

    df["SEVERE_DELAY_FREQUENCY"] = (
        (repayment >= 2).sum(axis=1)
    )

    df["DELAY_RECENCY"] = (
        calculate_recency(delay_flags)
    )

    df["MAX_CONSECUTIVE_DELAY"] = [
        longest_streak(row)
        for row in delay_flags
    ]

    df["CURRENT_DELAY_STREAK"] = [
        current_streak(row)
        for row in delay_flags
    ]

    # ======================================
    # 5. Bill behaviour: 8 features
    # ======================================

    df["AVG_BILL_AMT"] = bills.mean(axis=1)

    df["MAX_BILL_AMT"] = bills.max(axis=1)

    df["MIN_BILL_AMT"] = bills.min(axis=1)

    df["STD_BILL_AMT"] = bills.std(
        axis=1, ddof=0
    )

    df["BILL_AMT_CHANGE"] = (
        bills[:, -1] - bills[:, 0]
    )

    df["NEGATIVE_BILL_MONTHS"] = (
        (bills < 0).sum(axis=1)
    )

    df["ZERO_BILL_MONTHS"] = (
        (bills == 0).sum(axis=1)
    )

    df["BILL_TREND_SLOPE"] = (
        calculate_trend(bills)
    )

    # ======================================
    # 6. Payment behaviour: 9 features
    # ======================================

    df["AVG_PAYMENT_AMT"] = (
        payments.mean(axis=1)
    )

    df["MAX_PAYMENT_AMT"] = (
        payments.max(axis=1)
    )

    df["MIN_PAYMENT_AMT"] = (
        payments.min(axis=1)
    )

    df["STD_PAYMENT_AMT"] = (
        payments.std(axis=1, ddof=0)
    )

    df["PAYMENT_AMT_CHANGE"] = (
        payments[:, -1] - payments[:, 0]
    )

    df["ZERO_PAYMENT_MONTHS"] = (
        (payments == 0).sum(axis=1)
    )

    df["PAYMENT_TREND_SLOPE"] = (
        calculate_trend(payments)
    )

    df["PAYMENT_RECENCY"] = (
        calculate_recency(payments > 0)
    )

    df["MAX_ZERO_PAYMENT_STREAK"] = [
        longest_streak(row)
        for row in payments == 0
    ]

    # ======================================
    # 7. Credit utilization: 14 features
    # ======================================

    for i in range(1, 7):

        df[f"UTILIZATION_{i}"] = (
            df[f"BILL_AMT{i}"]
            / df["LIMIT_BAL"]
        )

    utilization_cols = [
        f"UTILIZATION{i}"
        for i in range(1, 7)
    ]

    utilization_cols = [
        f"UTILIZATION_{i}"
        for i in range(1, 7)
    ]

    utilization = df[
        utilization_cols[::-1]
    ].to_numpy(dtype=float)

    df["AVG_UTILIZATION"] = (
        utilization.mean(axis=1)
    )

    df["MAX_UTILIZATION"] = (
        utilization.max(axis=1)
    )

    df["MIN_UTILIZATION"] = (
        utilization.min(axis=1)
    )

    df["STD_UTILIZATION"] = (
        utilization.std(axis=1, ddof=0)
    )

    df["UTILIZATION_CHANGE"] = (
        utilization[:, -1]
        - utilization[:, 0]
    )

    df["ABOVE_LIMIT_MONTHS"] = (
        (utilization > 1).sum(axis=1)
    )

    df["ABOVE_200_MONTHS"] = (
        (utilization > 2).sum(axis=1)
    )

    df["UTILIZATION_TREND_SLOPE"] = (
        calculate_trend(utilization)
    )

    # ======================================
    # 8. Payment-to-bill ratios: 10 features
    # ======================================

    ratio_cols = []

    valid_payment_total = np.zeros(len(df))

    valid_bill_total = np.zeros(len(df))

    valid_month_count = np.zeros(
        len(df), dtype=int
    )

    zero_payment_count = np.zeros(
        len(df), dtype=int
    )

    for i in range(1, 6):

        payment = df[
            f"PAY_AMT{i}"
        ].to_numpy(dtype=float)

        previous_bill = df[
            f"BILL_AMT{i + 1}"
        ].to_numpy(dtype=float)

        valid = previous_bill > 0

        ratio = np.divide(
            payment,
            previous_bill,
            out=np.full(len(df), np.nan),
            where=valid
        )

        ratio_name = f"PAYMENT_BILL_RATIO_{i}"

        df[ratio_name] = ratio

        ratio_cols.append(ratio_name)

        valid_payment_total += np.where(
            valid, payment, 0
        )

        valid_bill_total += np.where(
            valid, previous_bill, 0
        )

        valid_month_count += valid.astype(int)

        zero_payment_count += (
            valid & (payment == 0)
        ).astype(int)

    df["VALID_PAYMENT_BILL_MONTHS"] = (
        valid_month_count
    )

    df["AGG_PAYMENT_BILL_RATIO"] = np.divide(
        valid_payment_total,
        valid_bill_total,
        out=np.full(len(df), np.nan),
        where=valid_bill_total > 0
    )

    df["AVG_PAYMENT_BILL_RATIO"] = (
        df[ratio_cols].mean(axis=1)
    )

    df["MAX_PAYMENT_BILL_RATIO"] = (
        df[ratio_cols].max(axis=1)
    )

    df["ZERO_PAYMENT_POSITIVE_BILL_MONTHS"] = (
        zero_payment_count
    )

    # ======================================
    # 9. Final feature validation
    # ======================================

    if df.shape[1] != 67:
        raise ValueError(
            f"Expected 67 features, got {df.shape[1]}"
        )

    if model_features is not None:

        missing = set(model_features) - set(df.columns)

        unexpected = set(df.columns) - set(model_features)

        if missing or unexpected:
            raise ValueError(
                f"Missing: {missing}; "
                f"Unexpected: {unexpected}"
            )

        df = df[list(model_features)]

    if np.isinf(df.to_numpy(dtype=float)).any():
        raise ValueError(
            "Infinite values detected in model features."
        )

    return df
