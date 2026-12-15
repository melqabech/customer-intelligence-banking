"""Module complémentaire (notes « other notes ») — Customer Lifetime Value probabiliste.

BG/NBD (fréquence des occasions d'activité + probabilité d'être encore actif) et Gamma-Gamma
(valeur monétaire moyenne par occasion), ajustés par maximum de vraisemblance (lifetimes).

Adaptation bancaire assumée : PKDD'99 ne contient ni marges ni revenus de la banque. Une
« occasion » = un jour avec au moins une transaction initiée par le client ; la valeur = volume
débité ce jour-là. On estime donc une **valeur d'activité future** (flux transactionnels actualisés),
pas une rentabilité. Découpage : calibration 2013-01 -> 2017-06, holdout 2017-07 -> 2018-06 (12 mois).

Usage : python -m src.clv
"""
import json
import numpy as np
import pandas as pd
import joblib
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data, calibration_and_holdout_data
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr
from . import config as C
from .data import connect
from .plots import plt, save, PALETTE, GREY

CAL_END, HOLD_END = "2017-06-30", "2018-06-30"


def _cv(v):
    v = pd.Series(v); return v[np.isfinite(v)]


def occasions():
    con = connect()
    d = con.execute("""SELECT account_id, trans_date AS date, SUM(ABS(amount)) FILTER (WHERE trans_type IN ('D','P')) AS debit,
                              COUNT(*) n FROM trans WHERE COALESCE(category,'') NOT IN ('IC','ST','IO')
                       GROUP BY 1, 2""").fetchdf()
    con.close()
    d["date"] = pd.to_datetime(d["date"]); d["debit"] = d["debit"].fillna(0)
    return d


def _finite(pred, cal):
    """Instabilité numérique rare de la fonction hypergéométrique : repli sur le taux historique."""
    naive = (cal.frequency_cal + 1) / (cal.T_cal + 1) * cal.duration_holdout
    pred = pd.Series(np.asarray(pred, float), index=cal.index)
    bad = ~np.isfinite(pred)
    pred[bad] = naive[bad]
    return pred


def run():
    res = {}
    occ = occasions()
    occ = occ[occ.date <= HOLD_END]
    # Valeur : on ne garde que les jours avec débit pour la partie monétaire (lifetimes utilise la moyenne des occasions répétées)
    cal = calibration_and_holdout_data(occ, "account_id", "date", calibration_period_end=CAL_END,
                                       observation_period_end=HOLD_END, freq="W", monetary_value_col="debit")
    cal = cal[cal.T_cal > 4]  # au moins un mois d'historique
    rows = []
    for pen in (0.0, 0.001, 0.01, 0.1):
        b = BetaGeoFitter(penalizer_coef=pen)
        try:
            b.fit(cal.frequency_cal, cal.recency_cal, cal.T_cal)
        except Exception:   # non-convergence : quasiment aucun client ne « meurt » dans PKDD'99
            rows.append(dict(penalizer=pen, converged=False)); continue
        pred = b.conditional_expected_number_of_purchases_up_to_time(cal.duration_holdout, cal.frequency_cal, cal.recency_cal, cal.T_cal)
        pred = _finite(pred, cal)
        rows.append(dict(penalizer=pen, converged=True, log_lik=-b._negative_log_likelihood_ if hasattr(b, "_negative_log_likelihood_") else np.nan,
                         mae_holdout=mean_absolute_error(cal.frequency_holdout, pred),
                         **{k: float(v) for k, v in b.params_.items()}))
    grid = pd.DataFrame(rows); grid.round(5).to_csv(C.TAB / "clv_bgnbd_penalizer.csv", index=False)
    pen = float(grid[grid.mae_holdout.notna()].sort_values("mae_holdout").penalizer.iloc[0])
    bgf = BetaGeoFitter(penalizer_coef=pen).fit(cal.frequency_cal, cal.recency_cal, cal.T_cal)
    cal["pred_occ_holdout"] = _finite(bgf.conditional_expected_number_of_purchases_up_to_time(cal.duration_holdout, cal.frequency_cal, cal.recency_cal, cal.T_cal), cal)
    cal["p_alive"] = bgf.conditional_probability_alive(cal.frequency_cal, cal.recency_cal, cal.T_cal)
    res["bgnbd"] = dict(penalizer=pen, unpenalized_converged=bool(grid.loc[grid.penalizer == 0, "converged"].iloc[0]), params={k: float(v) for k, v in bgf.params_.items()}, n_customers=int(len(cal)),
                        weeks_holdout=float(cal.duration_holdout.iloc[0]),
                        mae=float(mean_absolute_error(cal.frequency_holdout, cal.pred_occ_holdout)),
                        rmse=float(np.sqrt(mean_squared_error(cal.frequency_holdout, cal.pred_occ_holdout))),
                        total_pred=float(cal.pred_occ_holdout.sum()), total_obs=float(cal.frequency_holdout.sum()),
                        spearman=float(spearmanr(cal.frequency_holdout, cal.pred_occ_holdout)[0]),
                        p_alive_quantiles=cal.p_alive.quantile([0.01, 0.05, 0.5]).round(4).tolist())
    # Benchmark naïf : taux historique d'occasions x durée du holdout
    naive = (cal.frequency_cal + 1) / (cal.T_cal + 1) * cal.duration_holdout
    res["bgnbd"]["mae_naive"] = float(mean_absolute_error(cal.frequency_holdout, naive))

    # Gamma-Gamma : clients avec fréquence > 0 et valeur > 0 ; vérification de l'indépendance F / M
    gg_d = cal[(cal.frequency_cal > 0) & (cal.monetary_value_cal > 0)]
    corr = float(np.corrcoef(gg_d.frequency_cal, gg_d.monetary_value_cal)[0, 1])
    ggf = GammaGammaFitter(penalizer_coef=0.001).fit(gg_d.frequency_cal, gg_d.monetary_value_cal)
    cal["exp_value"] = np.nan
    cal.loc[gg_d.index, "exp_value"] = ggf.conditional_expected_average_profit(gg_d.frequency_cal, gg_d.monetary_value_cal)
    cal["exp_value"] = cal["exp_value"].fillna(gg_d.monetary_value_cal.mean())
    res["gamma_gamma"] = dict(n=int(len(gg_d)), corr_frequency_monetary=corr, params={k: float(v) for k, v in ggf.params_.items()})

    # Valeur prédite sur le holdout vs observée
    hold_val = occ[(occ.date > CAL_END) & (occ.date <= HOLD_END)].groupby("account_id").debit.sum()
    cal["value_holdout_obs"] = hold_val.reindex(cal.index).fillna(0)
    cal["value_holdout_pred"] = cal.pred_occ_holdout * cal.exp_value
    hist_val = occ[occ.date <= CAL_END].groupby("account_id").debit.sum()
    cal["value_naive"] = hist_val.reindex(cal.index).fillna(0) / (cal.T_cal + 1) * cal.duration_holdout
    cal["decile"] = pd.qcut(cal.value_holdout_pred.rank(method="first"), 10, labels=range(1, 11))
    dec = cal.groupby("decile", observed=True).agg(pred=("value_holdout_pred", "mean"), obs=("value_holdout_obs", "mean"),
                                                   naive=("value_naive", "mean"), n=("p_alive", "size")).round(1)
    dec.to_csv(C.TAB / "clv_decile_validation.csv")
    top = cal.value_holdout_pred >= cal.value_holdout_pred.quantile(0.9)
    res["value_validation"] = dict(
        mae_model=float(mean_absolute_error(cal.value_holdout_obs, cal.value_holdout_pred)),
        mae_naive=float(mean_absolute_error(cal.value_holdout_obs, cal.value_naive)),
        spearman_model=float(spearmanr(cal.value_holdout_obs, cal.value_holdout_pred)[0]),
        spearman_naive=float(spearmanr(cal.value_holdout_obs, cal.value_naive)[0]),
        top_decile_share_of_obs_value=float(cal.loc[top, "value_holdout_obs"].sum() / cal.value_holdout_obs.sum()),
        total_pred=float(cal.value_holdout_pred.sum()), total_obs=float(cal.value_holdout_obs.sum()))

    # CLV final : ré-estimation sur tout l'historique jusqu'à 2018-12, horizons 3/6/12 mois, actualisation
    full = summary_data_from_transaction_data(occasions(), "account_id", "date", observation_period_end=C.DATA_END,
                                              freq="W", monetary_value_col="debit")
    full["recency"] = np.minimum(full["recency"], full["T"])   # arrondis hebdomadaires
    full = full[full["T"] > 0]
    for pen_f in (pen, 0.01, 0.1, 0.5):
        try:
            bgf_f = BetaGeoFitter(penalizer_coef=pen_f).fit(full.frequency, full.recency, full["T"]); break
        except Exception:
            continue
    res["bgnbd"]["penalizer_full_history"] = pen_f
    gg_full = full[(full.frequency > 0) & (full.monetary_value > 0)]
    ggf_f = GammaGammaFitter(penalizer_coef=0.001).fit(gg_full.frequency, gg_full.monetary_value)
    out = pd.DataFrame(index=full.index)
    for h in C.CLV_HORIZONS:
        out[f"clv_{h}m"] = _cv(ggf_f.customer_lifetime_value(bgf_f, gg_full.frequency, gg_full.recency, gg_full["T"],
                                                         gg_full.monetary_value, time=h, freq="W",
                                                         discount_rate=C.CLV_DISCOUNT_MONTHLY)).reindex(full.index).fillna(0)
    out["p_alive"] = bgf_f.conditional_probability_alive(full.frequency, full.recency, full["T"])
    sens = []
    for r in (0.0, 0.005, 0.01, 0.02):
        v = _cv(ggf_f.customer_lifetime_value(bgf_f, gg_full.frequency, gg_full.recency, gg_full["T"], gg_full.monetary_value,
                                              time=12, freq="W", discount_rate=r))
        sens.append(dict(discount_monthly=r, clv12_mean=float(v.mean()), clv12_median=float(v.median())))
    pd.DataFrame(sens).round({"clv12_mean": 2, "clv12_median": 2}).to_csv(C.TAB / "clv_discount_sensitivity.csv", index=False)
    out.reset_index().round(3).to_parquet(C.PROCESSED / "clv_2018_12.parquet", index=False)
    res["clv_2018_12"] = {c: dict(mean=float(out[c].mean()), median=float(out[c].median())) for c in out.columns}
    joblib.dump(dict(bgnbd_params=bgf_f.params_.to_dict(), gamma_gamma_params=ggf_f.params_.to_dict()), C.MODELS / "clv_params.joblib")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].scatter(cal.pred_occ_holdout, cal.frequency_holdout, s=4, alpha=0.3, color=PALETTE[0])
    mx = cal.frequency_holdout.quantile(0.995); ax[0].plot([0, mx], [0, mx], color=GREY, ls="--")
    ax[0].set_xlabel("Occasions prédites (BG/NBD)"); ax[0].set_ylabel("Occasions observées"); ax[0].set_title("BG/NBD — holdout 12 mois")
    x = np.arange(1, 11)
    ax[1].bar(x - 0.2, dec.obs, 0.4, color=PALETTE[0], label="Observé"); ax[1].bar(x + 0.2, dec.pred, 0.4, color=PALETTE[1], label="Prédit")
    ax[1].plot(x, dec.naive, color="#191919", marker="o", lw=1.2, label="Naïf (moyenne historique)")
    ax[1].set_xticks(x); ax[1].set_xlabel("Décile de valeur prédite"); ax[1].set_title("Valeur d'activité holdout par décile"); ax[1].legend(fontsize=8)
    ax[2].hist(out.clv_12m.clip(upper=out.clv_12m.quantile(0.99)), bins=50, color=PALETTE[0])
    ax[2].set_title("CLV d'activité à 12 mois (2018-12)")
    save(fig, "clv_01_validation.png")
    (C.REPORTS / "clv_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, ensure_ascii=False, default=float))
