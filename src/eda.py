"""Phase 3 — EDA et analyse temporelle de la table client-mois.

Usage : python -m src.eda
"""
import numpy as np
import pandas as pd
from . import config as C
from .data import connect
from .plots import plt, save, PALETTE, GREY


def run(snap: pd.DataFrame | None = None) -> dict:
    if snap is None:
        snap = pd.read_parquet(C.PROCESSED / "customer_month_snapshot.parquet")
    snap["m"] = pd.PeriodIndex(snap["month"], freq="M").to_timestamp()
    out = {}

    # 1. Portefeuille dans le temps : comptes ouverts, transactions pertinentes / client
    port = snap.groupby("m").agg(comptes=("account_id", "nunique"), tx_moy=("n_tx", "mean"),
                                 montant_moy=("amount_tx", "mean"), solde_moy=("balance_end", "mean"),
                                 part_carte=("has_card", "mean"), part_pret=("has_loan", "mean"))
    port.to_csv(C.TAB / "eda_portfolio_monthly.csv")
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    ax[0, 0].plot(port.index, port.comptes, color=PALETTE[0]); ax[0, 0].set_title("Comptes ouverts (portefeuille)")
    ax[0, 1].plot(port.index, port.tx_moy, color=PALETTE[0]); ax[0, 1].set_title("Transactions pertinentes / client / mois")
    ax[1, 0].plot(port.index, port.solde_moy, color=PALETTE[0]); ax[1, 0].set_title("Solde de fin de mois moyen")
    ax[1, 1].plot(port.index, port.part_carte * 100, label="Carte", color=PALETTE[0])
    ax[1, 1].plot(port.index, port.part_pret * 100, label="Prêt", color=PALETTE[1])
    ax[1, 1].set_title("Taux de détention (%)"); ax[1, 1].legend()
    fig.suptitle("Évolution du portefeuille PKDD'99 (dates décalées de +20 ans)", fontweight="bold")
    fig.tight_layout(); save(fig, "eda_01_portfolio.png")

    # 2. Saisonnalité de l'activité
    season = snap.groupby(snap.m.dt.month)["n_tx"].mean()
    season.rename("tx_moy").to_csv(C.TAB / "eda_seasonality.csv")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(season.index, season.values, color=PALETTE[0], width=0.7)
    ax.set_xticks(range(1, 13)); ax.set_title("Transactions pertinentes moyennes par mois calendaire")
    save(fig, "eda_02_seasonality.png")

    # 3. Mix des opérations
    con = connect()
    mix = con.execute("""SELECT CASE WHEN COALESCE(category,'') IN ('IC','ST','IO') THEN 'Automatique (IC/ST/IO)'
               WHEN operation='WIC' THEN 'Retrait espèces' WHEN operation='ROB' THEN 'Virement émis'
               WHEN operation='CIC' THEN 'Dépôt espèces' WHEN operation='COB' THEN 'Encaissement autre banque'
               WHEN operation='CCW' THEN 'Retrait carte' ELSE 'Autre' END lib, COUNT(*) n
               FROM trans GROUP BY 1 ORDER BY n""").fetchdf()
    con.close()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(mix.lib, mix.n / 1e3, color=PALETTE[0], height=0.6)
    for y, v in enumerate(mix.n / 1e3):
        ax.text(v, y, f" {v:,.0f}k", va="center", fontsize=9)
    ax.set_title("Transactions par type (milliers)"); save(fig, "eda_03_operation_mix.png")

    # 4. Prévalence des cibles dans le temps
    tg = snap.groupby("m")[["churn", "churn_3m_d30", "inactive_3m", "target_card", "target_loan"]].mean() * 100
    tg.to_csv(C.TAB / "eda_target_prevalence_monthly.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].plot(tg.index, tg.churn, label="Baisse > 50 % (cible principale)", color=PALETTE[0])
    ax[0].plot(tg.index, tg.churn_3m_d30, label="Baisse > 30 % (sensibilité)", color=PALETTE[1])
    ax[0].plot(tg.index, tg.inactive_3m, label="Inactivité totale 90 j", color=PALETTE[2])
    ax[0].set_title("Churn proxy à 3 mois (%)"); ax[0].legend(fontsize=8)
    ax[1].plot(tg.index, tg.target_card, label="Carte à 6 mois", color=PALETTE[0])
    ax[1].plot(tg.index, tg.target_loan, label="Prêt à 6 mois", color=PALETTE[1])
    ax[1].set_title("Adoption de produit (% des éligibles)"); ax[1].legend(fontsize=8)
    for a in ax:
        for d, lab in [(C.VALID_START, "valid"), (C.TEST_START, "test")]:
            a.axvline(pd.Timestamp(d + "-01"), color=GREY, ls="--", lw=1)
    save(fig, "eda_04_target_prevalence.png")

    # 5. Churn vs non-churn : variables d'évolution
    d = snap[snap.churn.notna()]
    cols = ["frequency_3m", "transaction_growth_3m", "activity_gap_vs_habit", "balance_mean_3m",
            "operation_diversity_3m", "cusum_down", "bocpd_short_run", "activity_volatility"]
    comp = d.groupby("churn")[cols].median().T
    comp.columns = ["non_churn_median", "churn_median"]
    comp.to_csv(C.TAB / "eda_churn_vs_non.csv")
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for a, c in zip(axes.ravel(), cols):
        lo, hi = d[c].quantile([0.01, 0.99])
        for k, col, lab in [(0, PALETTE[0], "Non-churn"), (1, PALETTE[1], "Churn")]:
            a.hist(d.loc[d.churn == k, c].clip(lo, hi), bins=40, density=True, alpha=0.55, color=col, label=lab)
        a.set_title(c, fontsize=9)
    axes[0, 0].legend(fontsize=8); fig.suptitle("Distributions churn vs non-churn", fontweight="bold")
    fig.tight_layout(); save(fig, "eda_05_churn_distributions.png")

    # 6. Corrélations (Spearman) entre variables principales
    corr_cols = ["frequency_3m", "total_amount_3m", "balance_mean_3m", "balance_std_3m", "active_days_3m",
                 "debit_credit_ratio_3m", "transaction_recency", "transaction_growth_3m", "activity_volatility",
                 "operation_diversity_3m", "tenure_months", "age", "has_card", "has_loan"]
    corr = snap[corr_cols].sample(30000, random_state=C.SEED).corr("spearman")
    corr.round(3).to_csv(C.TAB / "eda_spearman_corr.csv")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr_cols)), corr_cols, fontsize=8); ax.grid(False)
    fig.colorbar(im, shrink=0.7); ax.set_title("Corrélations de Spearman")
    save(fig, "eda_06_correlations.png")

    out["n_snapshots"] = int(len(snap))
    out["n_accounts"] = int(snap.account_id.nunique())
    out["months"] = [snap.month.min(), snap.month.max()]
    out["target_counts"] = {t: {s: {"n": int(v["count"]), "events": int(v["sum"]), "rate": round(float(v["mean"]), 4)}
                                for s, v in snap.groupby("split")[t].agg(["count", "sum", "mean"]).to_dict("index").items()}
                            for t in ["churn", "churn_3m_d30", "churn_6m_d50", "inactive_3m", "inactive_6m", "target_card", "target_loan"]}
    out["distinct_event_accounts"] = {t: int(snap.loc[snap[t] == 1, "account_id"].nunique())
                                      for t in ["churn", "inactive_3m", "target_card", "target_loan"]}
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
