"""Module 3 — Product Propensity Prediction (carte bancaire et prêt à 6 mois).

Population éligible : clients ne détenant pas encore le produit à t (ancienneté >= 6 mois).
Protocole temporel identique au churn ; calibration Platt / isotonique sur la validation.
Les probabilités estimées sont des PROPENSIONS : elles ne mesurent pas l'effet d'une offre.

Usage : python -m src.propensity
"""
import json
import numpy as np
import pandas as pd
import joblib
import shap
from . import config as C
from . import models as M
from .snapshot import FEATURES, CHANGEPOINT_FEATURES
from .churn import HMM_FEATURES, load
from .plots import plt, save, PALETTE, GREY

EXCL = {"target_card": ["has_card", "card_tenure", "n_card_withdrawal_3m"],
        "target_loan": ["has_loan", "loan_amount_cur", "loan_payment_cur", "n_loan_payment_3m"]}
LABEL = {"target_card": "Carte", "target_loan": "Prêt"}


def feats(target):
    return [f for f in FEATURES + CHANGEPOINT_FEATURES + HMM_FEATURES if f not in EXCL[target]]


def run_target(df, target, res):
    F = feats(target)
    S = M.split_xy(df, target, F, C.PROP_H)
    r = {"split_sizes": {k: dict(n=int(len(S[k])), events=int(S[k][target].sum()),
                                 distinct_adopters=int(S[k].loc[S[k][target] == 1, "account_id"].nunique()))
                         for k in ("train", "valid", "test")}}
    lr, grid, best = M.logistic_grid(S)
    grid.round(4).to_csv(C.TAB / f"prop_{target}_logistic_regularization.csv", index=False)
    r["logistic_best"] = {k: v for k, v in best.items()}
    xg, _ = M.tune_xgb(S, 25)
    lg, _ = M.tune_lgb(S, 25)
    models = {"Logistique (régularisée)": lr, "Random Forest": M.fit_rf(S), "XGBoost (Optuna)": xg,
              "LightGBM (Optuna)": lg, "CatBoost": M.fit_catboost(S)}
    va, te = S["valid"].copy(), S["test"].copy()
    rows, cal = [], {}
    for n, m in models.items():
        pv, pt = M.predict(m, va[F]), M.predict(m, te[F])
        cal[n], sc = M.choose_calibrator(pv, va[target].to_numpy())
        va[n], te[n] = cal[n].predict(pv), cal[n].predict(pt)
        rows.append(dict(model=n, valid_pr_auc=M.evaluate(va, n, target)["pr_auc"], calibration=cal[n].method, **M.evaluate(te, n, target)))
    comp = pd.DataFrame(rows); comp.round(4).to_csv(C.TAB / f"prop_{target}_model_comparison.csv", index=False)
    final = comp.sort_values("valid_pr_auc", ascending=False).model.iloc[0]
    r["model_comparison"] = comp.round(4).to_dict("records"); r["final_model"] = final
    r["final_pr_auc_ci"] = M.bootstrap_ci(te, final, target)
    # Calibration dans le temps : taux observé vs prédit par mois de test (dérive du taux de base)
    bym = te.groupby("month").agg(pred=(final, "mean"), obs=(target, "mean")).round(4)
    bym.to_csv(C.TAB / f"prop_{target}_calibration_by_month.csv")
    r["calibration_in_the_large_test"] = dict(pred=float(te[final].mean()), obs=float(te[target].mean()))
    # Gain cumulé
    t = te.sort_values(final, ascending=False)
    gain = t[target].cumsum() / t[target].sum(); share = np.arange(1, len(t) + 1) / len(t)
    tree = final if final != "Logistique (régularisée)" else "XGBoost (Optuna)"
    expl = shap.TreeExplainer(models[tree])
    smp = te.sample(min(3000, len(te)), random_state=C.SEED)
    sv = expl.shap_values(smp[F]); sv = sv[1] if isinstance(sv, list) else sv
    if sv.ndim == 3:
        sv = sv[..., 1]
    imp = pd.Series(np.abs(sv).mean(0), index=F).sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(C.TAB / f"prop_{target}_shap_importance.csv")
    r["shap_top10"] = imp.head(10).round(4).to_dict(); r["shap_model"] = tree
    shap.summary_plot(sv, smp[F], max_display=12, show=False)
    plt.title(f"SHAP — propension {LABEL[target].lower()} ({tree})"); save(plt.gcf(), f"prop_{target}_shap.png")
    joblib.dump(dict(model=models[final], calibrator=cal[final], features=F, name=final), C.MODELS / f"propensity_{target}.joblib")
    return r, te, final, (share, gain), comp


def run():
    df = load()
    res = {}
    curves = {}
    for tgt in ("target_card", "target_loan"):
        r, te, final, curve, comp = run_target(df, tgt, res)
        res[tgt] = r; curves[tgt] = (te, final, curve)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, tgt in enumerate(curves):
        te, final, (share, gain) = curves[tgt]
        ax[0].plot(share * 100, gain * 100, color=PALETTE[i], label=f"{LABEL[tgt]} — {final}")
        q = pd.qcut(te[final].rank(method="first"), 10, labels=False)
        cb = te.groupby(q).agg(pred=(final, "mean"), obs=(tgt, "mean"))
        ax[1].plot(cb.pred * 100, cb.obs * 100, marker="o", color=PALETTE[i], label=LABEL[tgt])
        bym = pd.read_csv(C.TAB / f"prop_{tgt}_calibration_by_month.csv")
        ax[2].plot(bym.month, bym.obs * 100, color=PALETTE[i], label=f"{LABEL[tgt]} observé")
        ax[2].plot(bym.month, bym.pred * 100, color=PALETTE[i], ls="--", label=f"{LABEL[tgt]} prédit")
    ax[0].plot([0, 100], [0, 100], color=GREY, ls="--", lw=1); ax[0].set_title("Gain cumulé (test)")
    ax[0].set_xlabel("% clients ciblés"); ax[0].set_ylabel("% adoptants captés"); ax[0].legend(fontsize=8)
    mx = ax[1].get_xlim()[1]; ax[1].plot([0, mx], [0, mx], color=GREY, ls="--", lw=1)
    ax[1].set_title("Calibration par décile (test, %)"); ax[1].legend(fontsize=8)
    ax[2].set_title("Taux mensuel prédit vs observé (test, %)"); ax[2].tick_params(axis="x", rotation=60, labelsize=7)
    ax[2].legend(fontsize=7)
    save(fig, "prop_01_gain_calibration.png")
    (C.REPORTS / "propensity_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, ensure_ascii=False, default=float)[:5000])
