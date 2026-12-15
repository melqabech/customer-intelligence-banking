"""Module 2 — Churn Prediction (proxy de désengagement transactionnel).

Cible : Y_{i,t} = 1 si l'activité pertinente désaisonnalisée des 3 mois suivants est inférieure
à 50 % de la moyenne des 6 mois précédents (client actif : >= 2 transactions / mois).
Ce n'est PAS une résiliation : l'audit montre que l'inactivité totale à 90 jours est trop rare
(78 snapshots en train) pour être modélisée.

Étapes : modèles (LR L1/L2/EN, RF, XGBoost, LightGBM, CatBoost) -> apport des ruptures (CUSUM,
BOCPD) et des états HMM -> calibration -> survie (KM, Cox, RSF) -> système d'alerte.

Usage : python -m src.churn
"""
import json
import numpy as np
import pandas as pd
import joblib
import shap
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.utils import concordance_index
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from . import config as C
from . import models as M
from .snapshot import FEATURES, CHANGEPOINT_FEATURES
from .plots import plt, save, PALETTE, GREY

HMM_FEATURES = [f"hmm_p{k}" for k in range(5)] + ["hmm_p_low_next", "hmm_entropy"]
# Variables « classiques » (niveaux) : sans évolution, écarts au comportement habituel, ruptures ni HMM
EVOL = ["transaction_growth_3m", "balance_growth_3m", "activity_volatility", "amount_trend_6m", "diversity_change_3m",
        "consecutive_inactive_months", "frequency_sa_3m", "activity_zscore", "activity_gap_vs_habit",
        "behaviour_changes_12m", "regularity_12m", "amount_gap_vs_habit"]
CLASSIC = [f for f in FEATURES if f not in EVOL]
ENRICHED = FEATURES
FULL = FEATURES + CHANGEPOINT_FEATURES + HMM_FEATURES
TARGET = "churn"


def load():
    s = pd.read_parquet(C.PROCESSED / "customer_month_snapshot.parquet")
    h = pd.read_parquet(C.PROCESSED / "hmm_states.parquet")
    return s.merge(h, on=["account_id", "month"], how="left")


def feature_set_comparison(df, res):
    """Modèle classique vs enrichi (évolution) vs enrichi + signaux de rupture + HMM."""
    rows = []
    sets = {"1_classique": CLASSIC, "2_+evolution": ENRICHED, "3_+ruptures": ENRICHED + CHANGEPOINT_FEATURES, "4_+ruptures+HMM": FULL}
    for name, feats in sets.items():
        S = M.split_xy(df, TARGET, feats, C.CHURN_H)
        lr, _, _ = M.logistic_grid(S)
        xg, _ = M.tune_xgb(S, n_trials=12)
        for mname, m in [("logistic", lr), ("xgboost", xg)]:
            te = S["test"].assign(p=M.predict(m, S["test"][feats]))
            lo, hi = M.bootstrap_ci(te, "p", TARGET, n=100)
            ev = M.evaluate(te, "p", TARGET)
            rows.append(dict(feature_set=name, n_features=len(feats), model=mname, pr_auc=ev["pr_auc"], pr_auc_ci_low=lo,
                             pr_auc_ci_high=hi, roc_auc=ev["roc_auc"], **{k: ev[k] for k in ("recall@10%", "lift@10%")}))
    out = pd.DataFrame(rows); out.round(4).to_csv(C.TAB / "churn_feature_set_comparison.csv", index=False)
    res["feature_sets"] = out.round(4).to_dict("records")
    return out


def main_models(df, res):
    S = M.split_xy(df, TARGET, FULL, C.CHURN_H)
    res["split_sizes"] = {k: dict(n=int(len(S[k])), events=int(S[k][TARGET].sum())) for k in ("train", "valid", "test")}
    lr, grid, best = M.logistic_grid(S)
    grid.round(4).to_csv(C.TAB / "churn_logistic_regularization.csv", index=False)
    res["logistic_best"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) and v is not None else v) for k, v in best.items()}
    xg, st_x = M.tune_xgb(S, 30)
    lg, st_l = M.tune_lgb(S, 30)
    pd.DataFrame([t.params | {"value": t.value} for t in st_x.trials]).to_csv(C.TAB / "churn_optuna_xgb.csv", index=False)
    models = {"Logistique (régularisée)": lr, "Random Forest": M.fit_rf(S), "XGBoost (Optuna)": xg,
              "LightGBM (Optuna)": lg, "CatBoost": M.fit_catboost(S)}
    rows, cal = [], {}
    va, te = S["valid"].copy(), S["test"].copy()
    for n, m in models.items():
        pv, pt = M.predict(m, va[FULL]), M.predict(m, te[FULL])
        calib, sc = M.choose_calibrator(pv, va[TARGET].to_numpy())
        cal[n] = calib
        va[n], te[n] = calib.predict(pv), calib.predict(pt)
        te[n + "_raw"] = pt
        ev = M.evaluate(te, n, TARGET)
        evv = M.evaluate(va, n, TARGET)
        rows.append(dict(model=n, valid_pr_auc=evv["pr_auc"], calibration=calib.method, **ev))
    comp = pd.DataFrame(rows); comp.round(4).to_csv(C.TAB / "churn_model_comparison.csv", index=False)
    # Choix du modèle final sur la VALIDATION (pas sur le test)
    final = comp.sort_values("valid_pr_auc", ascending=False).model.iloc[0]
    res["model_comparison"] = comp.round(4).to_dict("records"); res["final_model"] = final
    lo, hi = M.bootstrap_ci(te, final, TARGET); res["final_pr_auc_ci"] = [lo, hi]
    lo, hi = M.bootstrap_ci(te, final, TARGET, "roc_auc"); res["final_roc_auc_ci"] = [lo, hi]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, n in enumerate(models):
        fpr, tpr, _ = roc_curve(te[TARGET], te[n]); ax[0].plot(fpr, tpr, color=PALETTE[i], lw=1.6, label=n)
        pr, rc, _ = precision_recall_curve(te[TARGET], te[n]); ax[1].plot(rc, pr, color=PALETTE[i], lw=1.6, label=n)
    ax[0].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1); ax[0].set_title("ROC (test)"); ax[0].legend(fontsize=7)
    ax[1].axhline(te[TARGET].mean(), color=GREY, ls="--", lw=1); ax[1].set_title("Précision-rappel (test)")
    ax[1].set_xlabel("Rappel"); ax[1].set_ylabel("Précision")
    q = pd.qcut(te[final].rank(method="first"), 10, labels=False)
    cb = te.groupby(q).agg(pred=(final, "mean"), obs=(TARGET, "mean"))
    ax[2].plot(cb.pred, cb.obs, marker="o", color=PALETTE[0], label=f"{final} calibré")
    qr = pd.qcut(te[final + "_raw"].rank(method="first"), 10, labels=False)
    cr = te.groupby(qr).agg(pred=(final + "_raw", "mean"), obs=(TARGET, "mean"))
    ax[2].plot(cr.pred, cr.obs, marker="s", color=PALETTE[1], label="brut (pondéré)")
    mx = max(cb.pred.max(), cb.obs.max()) * 1.1
    ax[2].plot([0, mx], [0, mx], color=GREY, ls="--", lw=1); ax[2].set_xlim(0, mx); ax[2].set_ylim(0, mx)
    ax[2].set_title("Calibration par décile (test)"); ax[2].legend(fontsize=8)
    save(fig, "churn_01_roc_pr_calibration.png")

    # SHAP sur le modèle final si arbre, sinon XGBoost
    tree_name = final if final in ("XGBoost (Optuna)", "LightGBM (Optuna)", "CatBoost", "Random Forest") else "XGBoost (Optuna)"
    expl = shap.TreeExplainer(models[tree_name])
    sample = te.sample(min(3000, len(te)), random_state=C.SEED)
    sv = expl.shap_values(sample[FULL])
    sv = sv[1] if isinstance(sv, list) else sv
    if sv.ndim == 3:
        sv = sv[..., 1]
    imp = pd.Series(np.abs(sv).mean(0), index=FULL).sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(C.TAB / "churn_shap_importance.csv")
    res["shap_top10"] = imp.head(10).round(4).to_dict(); res["shap_model"] = tree_name
    shap.summary_plot(sv, sample[FULL], max_display=15, show=False)
    plt.title(f"SHAP — churn ({tree_name})"); save(plt.gcf(), "churn_02_shap_summary.png")

    joblib.dump(dict(model=models[final], calibrator=cal[final], features=FULL, name=final,
                     all_models=models, calibrators=cal), C.MODELS / "churn_model.joblib")
    return S, models, cal, final, te, va


def target_sensitivity(df, res):
    """Sensibilité à la définition du churn (seuil de baisse, horizon 3 / 6 mois)."""
    rows = []
    for tgt, h, lab in [("churn_3m_d30", 3, "baisse >30 %, 3 mois"), ("churn_3m_d50", 3, "baisse >50 %, 3 mois (principale)"),
                        ("churn_3m_d70", 3, "baisse >70 %, 3 mois"), ("churn_6m_d50", 6, "baisse >50 %, 6 mois"),
                        ("inactive_3m", 3, "inactivité totale 90 j"), ("inactive_6m", 6, "inactivité totale 180 j")]:
        S = M.split_xy(df, tgt, FULL, h)
        if S["train"][tgt].sum() < 30:
            rows.append(dict(definition=lab, target=tgt, train_events=int(S["train"][tgt].sum()), note="trop peu d'événements"))
            continue
        xg, _ = M.tune_xgb(S, n_trials=8)
        te = S["test"].assign(p=M.predict(xg, S["test"][FULL]))
        ev = M.evaluate(te, "p", tgt)
        rows.append(dict(definition=lab, target=tgt, train_events=int(S["train"][tgt].sum()), test_events=int(te[tgt].sum()),
                         test_rate=ev["base_rate"], pr_auc=ev["pr_auc"], roc_auc=ev["roc_auc"], lift_10=ev["lift@10%"]))
    out = pd.DataFrame(rows); out.round(4).to_csv(C.TAB / "churn_target_sensitivity.csv", index=False)
    res["target_sensitivity"] = out.round(4).to_dict("records")


# ------------------------------------------------------------------ survie
def survival_data(df, landmark, follow_end):
    """Pour chaque client éligible au landmark : délai (mois) avant le premier épisode de désengagement."""
    base = df[(df.month == landmark) & df[TARGET].notna()].set_index("account_id")
    fut = df[(df.month > landmark) & (df.month <= follow_end) & df[TARGET].notna()].sort_values("month")
    first = fut[fut[TARGET] == 1].groupby("account_id").month.first()
    last = fut.groupby("account_id").month.last()
    L = pd.Period(landmark, "M")
    ev = base.index.isin(first.index)
    t_end = np.where(ev, base.index.map(first), base.index.map(last))
    dur = np.array([(pd.Period(x, "M") - L).n if isinstance(x, str) else 0 for x in t_end])
    base = base.assign(event=ev.astype(int), duration=dur, landmark=landmark)
    return base[base.duration > 0].reset_index()


def survival(df, res):
    SURV_F = ["frequency_sa_3m", "activity_gap_vs_habit", "transaction_growth_3m", "activity_volatility", "balance_mean_3m",
              "operation_diversity_3m", "tenure_months", "age", "has_card", "has_loan", "cusum_down", "bocpd_short_run",
              "hmm_p_low_next", "transaction_recency"]
    tr = pd.concat([survival_data(df, L, "2016-09") for L in ("2015-06", "2015-09", "2015-12", "2016-03")])
    te = survival_data(df, "2017-10", "2018-09")
    res["survival"] = dict(train_n=int(len(tr)), train_events=int(tr.event.sum()), test_n=int(len(te)), test_events=int(te.event.sum()))
    # Kaplan-Meier par état HMM au landmark de test
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    kmf = KaplanMeierFitter()
    names = joblib.load(C.MODELS / "hmm.joblib")["names"]
    km_rows = []
    for s in sorted(te.hmm_state.dropna().unique()):
        d = te[te.hmm_state == s]
        if len(d) < 30:
            continue
        kmf.fit(d.duration, d.event, label=f"{int(s)} {names[int(s)]}")
        kmf.plot_survival_function(ax=ax[0], ci_show=False, color=PALETTE[int(s)])
        km_rows.append(dict(group=f"hmm_{int(s)}", n=len(d), surv_3m=float(kmf.predict(3)), surv_6m=float(kmf.predict(6)), surv_11m=float(kmf.predict(11))))
    ax[0].set_title("Kaplan-Meier : survie sans désengagement, par état HMM"); ax[0].set_xlabel("Mois depuis 2017-10")
    for flag, lab, col in [(0, "Pas d'alarme CUSUM", PALETTE[0]), (1, "Alarme CUSUM (3 derniers mois)", PALETTE[1])]:
        d = te[te.cusum_alarm == flag]
        if len(d) >= 20:
            kmf.fit(d.duration, d.event, label=lab); kmf.plot_survival_function(ax=ax[1], color=col)
            km_rows.append(dict(group=f"cusum_{flag}", n=len(d), surv_3m=float(kmf.predict(3)), surv_6m=float(kmf.predict(6)), surv_11m=float(kmf.predict(11))))
    ax[1].set_title("Kaplan-Meier selon l'alarme CUSUM"); ax[1].set_xlabel("Mois depuis 2017-10")
    save(fig, "churn_03_kaplan_meier.png")
    pd.DataFrame(km_rows).round(4).to_csv(C.TAB / "churn_km_survival.csv", index=False)

    # Cox PH (pénalisé L2) et Random Survival Forest
    Xtr = tr[SURV_F].copy(); Xte = te[SURV_F].copy()
    for c in ["balance_mean_3m", "transaction_recency"]:
        Xtr[c] = np.log1p(Xtr[c].clip(lower=0)); Xte[c] = np.log1p(Xte[c].clip(lower=0))
    mu, sd = Xtr.mean(), Xtr.std() + 1e-9
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    cph = CoxPHFitter(penalizer=0.05)
    cph.fit(Ztr.assign(duration=tr.duration.values, event=tr.event.values), "duration", "event")
    cph.summary[["coef", "exp(coef)", "p"]].round(4).to_csv(C.TAB / "churn_cox_coefficients.csv")
    risk_cox = cph.predict_partial_hazard(Zte).to_numpy()
    c_cox = concordance_index(te.duration, -risk_cox, te.event)
    try:
        ph = cph.check_assumptions(Ztr.assign(duration=tr.duration.values, event=tr.event.values), show_plots=False, p_value_threshold=0.01)
    except Exception:
        ph = None
    rsf = RandomSurvivalForest(n_estimators=200, min_samples_leaf=30, max_features="sqrt", n_jobs=4, random_state=C.SEED)
    ytr = Surv.from_arrays(tr.event.astype(bool), tr.duration)
    rsf.fit(Ztr, ytr)
    risk_rsf = rsf.predict(Zte)
    c_rsf = concordance_index(te.duration, -risk_rsf, te.event)
    # P(désengagement dans 3 mois) dérivée des modèles de survie, comparée à l'observé
    surv3_cox = cph.predict_survival_function(Zte, times=[3]).T.iloc[:, 0].to_numpy()
    obs3 = ((te.duration <= 3) & (te.event == 1)).astype(int)
    sf_rsf = rsf.predict_survival_function(Zte)
    surv3_rsf = np.array([f(min(3, f.x[-1])) for f in sf_rsf])
    res["survival"].update(c_index_cox=c_cox, c_index_rsf=c_rsf,
                           auc_3m_cox=roc_auc_score(obs3, 1 - surv3_cox), auc_3m_rsf=roc_auc_score(obs3, 1 - surv3_rsf),
                           cox_top_hazard_ratios=cph.summary["exp(coef)"].sort_values(ascending=False).head(5).round(3).to_dict())
    joblib.dump(dict(cox=cph, rsf=rsf, mu=mu, sd=sd, features=SURV_F), C.MODELS / "churn_survival.joblib")
    return te.assign(risk_cox=risk_cox, surv3_cox=surv3_cox)


def alert_system(df, models, cal, final, res):
    """Tableau d'alertes au dernier mois scorable (2018-09) — seuils fixés sur la validation."""
    S = M.split_xy(df, TARGET, FULL, C.CHURN_H)
    va = S["valid"].assign(p=cal[final].predict(M.predict(models[final], S["valid"][FULL])))
    t_prio = float(va.p.quantile(0.95)); t_watch = float(va.p.quantile(0.80))
    last = df[(df.month == "2018-09") & (df.churn_base_6m >= C.CHURN_MIN_BASE) & (df.tenure_months >= C.MIN_TENURE)].copy()
    last["risk_90d"] = cal[final].predict(M.predict(models[final], last[FULL]))

    def trend(r):
        if r.cusum_alarm == 1 or r.activity_gap_vs_habit < -0.4:
            return "Forte baisse"
        if r.activity_gap_vs_habit < -0.15 or r.bocpd_short_run > 0.5:
            return "Baisse / rupture récente"
        if r.activity_volatility > 0.8:
            return "Activité irrégulière"
        return "Stable"
    last["evolution_recente"] = last.apply(trend, axis=1)
    last["alerte"] = np.select([last.risk_90d >= t_prio, last.risk_90d >= t_watch], ["Prioritaire", "À surveiller"], "Faible")
    cols = ["account_id", "risk_90d", "evolution_recente", "alerte", "hmm_state", "frequency_3m", "activity_gap_vs_habit", "cusum_down"]
    last.sort_values("risk_90d", ascending=False)[cols].round(4).to_csv(C.TAB / "churn_alerts_2018_09.csv", index=False)
    # Validation des seuils sur le test : taux de churn observé par niveau d'alerte
    te = S["test"].assign(p=cal[final].predict(M.predict(models[final], S["test"][FULL])))
    te["alerte"] = np.select([te.p >= t_prio, te.p >= t_watch], ["Prioritaire", "À surveiller"], "Faible")
    tab = te.groupby("alerte").agg(n=("p", "size"), risque_moyen=("p", "mean"), churn_observe=(TARGET, "mean"),
                                   part_des_churners=(TARGET, "sum"))
    tab["part_des_churners"] /= te[TARGET].sum()
    tab.round(4).to_csv(C.TAB / "churn_alert_levels_test.csv")
    res["alerts"] = dict(threshold_prioritaire=t_prio, threshold_surveiller=t_watch,
                         test_levels=tab.round(4).reset_index().to_dict("records"),
                         last_month_counts=last.alerte.value_counts().to_dict())


def run():
    df = load()
    res = {}
    S, models, cal, final, te, va = main_models(df, res)
    feature_set_comparison(df, res)
    target_sensitivity(df, res)
    survival(df, res)
    alert_system(df, models, cal, final, res)
    (C.REPORTS / "churn_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, ensure_ascii=False, default=float)[:5000])
