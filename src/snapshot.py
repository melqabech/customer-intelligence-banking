"""Phase 2 — table CUSTOMER_MONTH_SNAPSHOT : une ligne = un client à une fin de mois t.

Toutes les variables sont calculées avec les seules informations disponibles à t
(fenêtres glissantes sur les mois <= t). Les cibles regardent les mois > t.

Usage : python -m src.snapshot
"""
import numpy as np
import pandas as pd
from . import config as C
from .data import connect
from .changepoint import add_changepoint_features


def load_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    con = connect()
    cust = con.execute("SELECT * FROM customer").fetchdf()
    am = con.execute("SELECT * FROM account_month").fetchdf()
    con.close()
    for c in ["create_date", "birth_date", "first_card_date", "loan_date"]:
        cust[c] = pd.to_datetime(cust[c])
    am["month"] = pd.to_datetime(am["month"]).dt.to_period("M")
    am["last_tx_date"] = pd.to_datetime(am["last_tx_date"])

    # Grille complète compte x mois, de l'ouverture à décembre 2018 (mois sans transaction = 0)
    end = pd.Period(C.DATA_END[:7], "M")
    grid = [(a, m) for a, d in zip(cust.account_id, cust.create_date)
            for m in pd.period_range(pd.Period(d, "M"), end, freq="M")]
    grid = pd.DataFrame(grid, columns=["account_id", "month"])
    p = grid.merge(am, on=["account_id", "month"], how="left").sort_values(["account_id", "month"])
    count_cols = [c for c in am.columns if c.startswith("n_") or c.startswith("amount") or c == "active_days"]
    p[count_cols] = p[count_cols].fillna(0)
    g = p.groupby("account_id")
    p["balance_end"] = g["balance_end"].ffill()
    for c in ["balance_mean", "balance_min", "balance_max"]:
        p[c] = p[c].fillna(p["balance_end"])
    p["last_tx_date"] = g["last_tx_date"].ffill()
    return cust, p.reset_index(drop=True)


def _roll(g, col, w, fn="sum"):
    return g[col].transform(lambda s: getattr(s.rolling(w, min_periods=1), fn)())


def _slope(arr):
    x = np.arange(len(arr)) - (len(arr) - 1) / 2
    return float((x * (arr - arr.mean())).sum() / (x ** 2).sum()) if len(arr) > 1 else 0.0


def build_features(cust: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    g = p.groupby("account_id", sort=False)
    eps = 1e-6
    # A. Variables transactionnelles sur 1, 3, 6, 12 mois
    for w in (1, 3, 6, 12):
        p[f"frequency_{w}m"] = _roll(g, "n_tx", w)
        p[f"total_amount_{w}m"] = _roll(g, "amount_tx", w)
    for w in (3, 6, 12):
        p[f"avg_amount_{w}m"] = p[f"total_amount_{w}m"] / p[f"frequency_{w}m"].clip(lower=1)
        p[f"balance_mean_{w}m"] = _roll(g, "balance_mean", w, "mean")
        p[f"balance_std_{w}m"] = _roll(g, "balance_end", w, "std").fillna(0)
        p[f"active_days_{w}m"] = _roll(g, "active_days", w)
    deb3, cred3 = _roll(g, "amount_debit", 3), _roll(g, "amount_credit", 3)
    p["debit_credit_ratio_3m"] = deb3 / (cred3 + 1.0)
    p["balance_min_3m"] = _roll(g, "balance_min", 3, "min")
    p["negative_balance_12m"] = _roll(g, "n_overdraft_interest", 12)
    month_end = p["month"].dt.to_timestamp(how="end").dt.normalize()
    p["transaction_recency"] = (month_end - p["last_tx_date"]).dt.days.fillna(999)
    for c in ["n_card_withdrawal", "n_cash_withdrawal", "n_cash_credit", "n_remittance",
              "n_collection", "n_household", "n_pension", "n_insurance", "n_loan_payment"]:
        p[f"{c}_3m"] = _roll(g, c, 3)
    p["cash_share_3m"] = (p["n_cash_withdrawal_3m"] + p["n_cash_credit_3m"]) / p["frequency_3m"].clip(lower=1)
    p["receives_pension"] = (_roll(g, "n_pension", 12) > 0).astype(int)

    # B. Variables d'évolution
    prev3 = g["frequency_3m"].shift(3)
    p["transaction_growth_3m"] = (p["frequency_3m"] - prev3) / (prev3 + 1)
    bprev = g["balance_mean_3m"].shift(3)
    p["balance_growth_3m"] = (p["balance_mean_3m"] - bprev) / (bprev.abs() + 100)
    m12, s12 = _roll(g, "n_tx", 12, "mean"), _roll(g, "n_tx", 12, "std").fillna(0)
    p["activity_volatility"] = s12 / (m12 + eps)
    p["amount_trend_6m"] = g["amount_tx"].transform(
        lambda s: s.rolling(6, min_periods=3).apply(_slope, raw=True)) / (_roll(g, "amount_tx", 6, "mean") + 1)
    p["operation_diversity_3m"] = _roll(g, "n_op_types", 3, "mean")
    p["diversity_change_3m"] = p["operation_diversity_3m"] - g["operation_diversity_3m"].shift(3)
    inactive = (p["n_tx"] == 0).astype(int)
    p["consecutive_inactive_months"] = inactive.groupby((inactive == 0).cumsum()).cumsum()

    # D. Variables comportementales avancées (écart au comportement habituel)
    m12_prev = g["n_tx_sa"].transform(lambda s: s.shift(1).rolling(12, min_periods=3).mean())
    s12_prev = g["n_tx_sa"].transform(lambda s: s.shift(1).rolling(12, min_periods=3).std())
    p["frequency_sa_3m"] = _roll(g, "n_tx_sa", 3)
    p["activity_zscore"] = ((p["n_tx_sa"] - m12_prev) / (s12_prev + 1)).fillna(0)
    p["activity_gap_vs_habit"] = (p["frequency_sa_3m"] / 3 - m12_prev) / (m12_prev + 1)
    p["activity_gap_vs_habit"] = p["activity_gap_vs_habit"].fillna(0)
    p["behaviour_changes_12m"] = (p["activity_zscore"].abs() > 2).astype(int).groupby(p["account_id"]).transform(
        lambda s: s.rolling(12, min_periods=1).sum())
    p["regularity_12m"] = 1 / (1 + p["activity_volatility"])
    p["amount_gap_vs_habit"] = (p["total_amount_3m"] / 3 - _roll(g, "amount_tx", 12, "mean")) / (_roll(g, "amount_tx", 12, "mean") + 1)

    # C. Produits (connus à t)
    p = p.merge(cust, on="account_id", how="left")
    p["tenure_months"] = (p["month"] - p["create_date"].dt.to_period("M")).apply(lambda x: x.n)
    p["age"] = (month_end - p["birth_date"]).dt.days / 365.25
    p["has_card"] = (p["first_card_date"].notna() & (p["first_card_date"] <= month_end)).astype(int)
    p["card_tenure"] = np.where(p["has_card"] == 1, (month_end - p["first_card_date"]).dt.days / 30.4, 0)
    p["has_loan"] = (p["loan_date"].notna() & (p["loan_date"] <= month_end)).astype(int)
    p["loan_amount_cur"] = np.where(p["has_loan"] == 1, p["loan_amount"], 0)
    p["loan_payment_cur"] = np.where(p["has_loan"] == 1, p["loan_payment"], 0)
    p["has_disponent"] = (p["n_disponents"] > 0).astype(int)
    p["num_accounts"] = 1   # 1 compte par client dans PKDD'99 (vérifié à l'audit)
    p["product_diversity"] = 1 + p["has_card"] + p["has_loan"] + p["has_disponent"] + (p["n_insurance_3m"] > 0)
    p["statement_monthly"] = (p["statement_freq"] == "M").astype(int)
    p["statement_weekly"] = (p["statement_freq"] == "W").astype(int)
    p["is_female"] = (p["gender"] == "F").astype(int)
    p["month_end"] = month_end
    return p


def add_targets(p: pd.DataFrame) -> pd.DataFrame:
    p = p.sort_values(["account_id", "month"]).copy()
    g = p.groupby("account_id", sort=False)
    end = pd.Period(C.DATA_END[:7], "M")
    months_left = (end - p["month"]).apply(lambda x: x.n)

    # ---- Churn proxy : désengagement transactionnel
    base6 = g["n_tx_sa"].transform(lambda s: s.rolling(6, min_periods=6).mean())
    p["churn_base_6m"] = base6
    for h in (3, 6):
        fut = g["n_tx_sa"].transform(lambda s: s[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1))
        p[f"future_tx_{h}m"] = fut
        ok = (months_left >= h) & (base6 >= C.CHURN_MIN_BASE) & (p["tenure_months"] >= C.MIN_TENURE)
        for drop in (0.3, 0.5, 0.7):
            tag = f"churn_{h}m_d{int(drop * 100)}"
            p[tag] = np.where(ok, (fut < (1 - drop) * h * base6).astype(float), np.nan)
        futraw = g["n_tx"].transform(lambda s: s[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-1))
        p[f"inactive_{h}m"] = np.where(months_left >= h, (futraw == 0).astype(float), np.nan)
    p["churn"] = p["churn_3m_d50"]

    # ---- Propensity : adoption d'une carte / d'un prêt dans les 6 mois
    h = C.PROP_H
    horizon_end = (p["month"] + h).dt.to_timestamp(how="end").dt.normalize()
    elig = (months_left >= h) & (p["tenure_months"] >= C.MIN_TENURE)
    p["target_card"] = np.where(elig & (p["has_card"] == 0),
                                (p["first_card_date"].notna() & (p["first_card_date"] > p["month_end"])
                                 & (p["first_card_date"] <= horizon_end)).astype(float), np.nan)
    p["target_loan"] = np.where(elig & (p["has_loan"] == 0),
                                (p["loan_date"].notna() & (p["loan_date"] > p["month_end"])
                                 & (p["loan_date"] <= horizon_end)).astype(float), np.nan)
    return p


def split_label(month: pd.Series) -> pd.Series:
    m = month.astype(str)
    out = pd.Series("excluded", index=month.index)
    out[m <= C.TRAIN_END] = "train"
    out[(m >= C.VALID_START) & (m <= C.VALID_END)] = "valid"
    out[m >= C.TEST_START] = "test"
    return out


FEATURES = [
    # transactionnelles
    "frequency_1m", "frequency_3m", "frequency_6m", "frequency_12m", "total_amount_1m", "total_amount_3m",
    "total_amount_6m", "total_amount_12m", "avg_amount_3m", "avg_amount_12m", "balance_mean_3m",
    "balance_mean_12m", "balance_std_3m", "balance_std_12m", "balance_min_3m", "active_days_3m",
    "debit_credit_ratio_3m", "transaction_recency", "negative_balance_12m", "cash_share_3m",
    "n_card_withdrawal_3m", "n_cash_withdrawal_3m", "n_cash_credit_3m", "n_remittance_3m",
    "n_collection_3m", "n_household_3m", "n_insurance_3m", "n_loan_payment_3m", "receives_pension",
    # évolution
    "transaction_growth_3m", "balance_growth_3m", "activity_volatility", "amount_trend_6m",
    "operation_diversity_3m", "diversity_change_3m", "consecutive_inactive_months",
    # avancées
    "frequency_sa_3m", "activity_zscore", "activity_gap_vs_habit", "behaviour_changes_12m", "regularity_12m", "amount_gap_vs_habit",
    # produits / profil
    "tenure_months", "age", "has_card", "card_tenure", "has_loan", "loan_amount_cur", "loan_payment_cur",
    "has_disponent", "product_diversity", "statement_monthly", "statement_weekly",
    "ratio_urban", "average_salary", "unemployment_96", "entrep_per1000",
]
CHANGEPOINT_FEATURES = ["cusum_down", "cusum_alarm", "bocpd_cp_prob", "bocpd_short_run", "months_since_change"]
# Exclus des modèles : gender (audit d'équité uniquement), ordres permanents et statut du prêt
# (observés à la fin de l'historique => fuite d'information).


def seasonal_factors(p: pd.DataFrame) -> pd.Series:
    """Facteurs saisonniers par mois calendaire, estimés sur la période d'entraînement uniquement.

    L'audit montre un pic artificiel de retraits espèces le 31 décembre (x2 l'activité du mois) :
    sans correction, chaque mois de janvier ressemblerait à une « baisse d'activité »."""
    tr = p[(p["month"].astype(str) <= C.TRAIN_END) & (p["month"].astype(str) >= "2014-01")]
    f = tr.groupby(tr["month"].dt.month)["n_tx"].mean()
    return f / f.mean()


def build() -> pd.DataFrame:
    cust, panel = load_panel()
    sf = seasonal_factors(panel)
    sf.rename("seasonal_factor").to_csv(C.TAB / "seasonal_factors.csv")
    panel["n_tx_sa"] = panel["n_tx"] / panel["month"].dt.month.map(sf).to_numpy()
    snap = build_features(cust, panel)
    snap = add_changepoint_features(snap)
    snap = add_targets(snap)
    snap["split"] = split_label(snap["month"])
    snap["month"] = snap["month"].astype(str)
    snap.to_parquet(C.PROCESSED / "customer_month_snapshot.parquet", index=False)
    return snap


if __name__ == "__main__":
    s = build()
    print(s.shape)
    for t in ["churn", "churn_3m_d30", "churn_3m_d70", "churn_6m_d50", "inactive_3m", "inactive_6m", "target_card", "target_loan"]:
        print(t, s.groupby("split")[t].agg(["count", "sum", "mean"]).round(4).to_dict("index"))
