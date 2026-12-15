"""Explicabilité, monitoring, stabilité et équité.

- PSI des variables (CSI) et des scores : train -> test, et mois par mois sur le test ;
- performance mensuelle des modèles sur le test ;
- stabilité des segments HMM (composition, persistance) ;
- équité : calibration et taux de sélection par sexe et par tranche d'âge (variables EXCLUES des
  modèles, utilisées uniquement pour l'audit) ;
- pression commerciale : nombre de sollicitations par client dans le backtest du moteur.

Usage : python -m src.monitoring
"""
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, average_precision_score
from . import config as C
from . import models as M
from .churn import load
from .plots import plt, save, PALETTE, GREY


def psi(expected, actual, bins=10):
    q = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return 0.0
    q[0], q[-1] = -np.inf, np.inf
    e = np.histogram(expected, q)[0] / len(expected) + 1e-4
    a = np.histogram(actual, q)[0] / len(actual) + 1e-4
    return float(((a - e) * np.log(a / e)).sum())


def score_all(df):
    out = {}
    ch = joblib.load(C.MODELS / "churn_model.joblib")
    d = df[df.churn.notna()].copy()
    d["score"] = ch["calibrator"].predict(M.predict(ch["model"], d[ch["features"]]))
    out["churn"] = (d, "churn", ch["features"])
    for t in ("target_card", "target_loan"):
        m = joblib.load(C.MODELS / f"propensity_{t}.joblib")
        d = df[df[t].notna()].copy()
        d["score"] = m["calibrator"].predict(M.predict(m["model"], d[m["features"]]))
        out[t] = (d, t, m["features"])
    return out


def run():
    df = load()
    res = {}
    scored = score_all(df)
    csi_rows, perf_rows, psi_rows, fair_rows = [], [], [], []
    for name, (d, tgt, feats) in scored.items():
        tr, te = d[d.split == "train"], d[d.split == "test"]
        for f in feats:
            csi_rows.append(dict(model=name, feature=f, csi=psi(tr[f].to_numpy(), te[f].to_numpy())))
        for m, g in te.groupby("month"):
            perf_rows.append(dict(model=name, month=m, n=len(g), events=int(g[tgt].sum()), base_rate=g[tgt].mean(),
                                  mean_score=g.score.mean(),
                                  roc_auc=roc_auc_score(g[tgt], g.score) if 0 < g[tgt].sum() < len(g) else np.nan,
                                  pr_auc=average_precision_score(g[tgt], g.score) if g[tgt].sum() > 0 else np.nan,
                                  score_psi=psi(tr.score.to_numpy(), g.score.to_numpy())))
        psi_rows.append(dict(model=name, score_psi_train_vs_valid=psi(tr.score, d[d.split == "valid"].score),
                             score_psi_train_vs_test=psi(tr.score, te.score)))
        # Équité (audit) : par sexe et tranche d'âge, sur le test
        te = te.assign(age_band=pd.cut(te.age, [0, 30, 45, 60, 120], labels=["<30", "30-44", "45-59", "60+"]),
                       sexe=np.where(te.is_female == 1, "F", "M"))
        thr = te.groupby("month").score.transform(lambda s: s.quantile(0.9))
        te["selected_top10"] = te.score >= thr
        for grp in ("sexe", "age_band"):
            for k, g in te.groupby(grp, observed=True):
                fair_rows.append(dict(model=name, attribute=grp, group=str(k), n=len(g), observed_rate=g[tgt].mean(),
                                      mean_score=g.score.mean(), calibration_gap=g.score.mean() - g[tgt].mean(),
                                      selection_rate_top10=g.selected_top10.mean(),
                                      recall_top10=(g.selected_top10 & (g[tgt] == 1)).sum() / max(g[tgt].sum(), 1),
                                      roc_auc=roc_auc_score(g[tgt], g.score) if 0 < g[tgt].sum() < len(g) else np.nan))
    csi = pd.DataFrame(csi_rows).sort_values("csi", ascending=False); csi.round(4).to_csv(C.TAB / "mon_feature_csi.csv", index=False)
    perf = pd.DataFrame(perf_rows); perf.round(4).to_csv(C.TAB / "mon_monthly_performance_test.csv", index=False)
    psis = pd.DataFrame(psi_rows); psis.round(4).to_csv(C.TAB / "mon_score_psi.csv", index=False)
    fair = pd.DataFrame(fair_rows); fair.round(4).to_csv(C.TAB / "fairness_audit.csv", index=False)
    res["score_psi"] = psis.round(4).to_dict("records")
    res["top_csi"] = csi.head(10).round(4).to_dict("records")
    res["csi_alerts_gt_0.25"] = int((csi.csi > 0.25).sum())
    res["fairness"] = fair.round(4).to_dict("records")

    # Contrôle d'artefact (prêt) : dans PKDD'99 tous les prêts sont accordés dans les ~24 premiers mois
    # du compte. On mesure ce que l'ancienneté seule explique et la performance hors de cet effet.
    d, tgt, feats = scored["target_loan"]
    te = d[d.split == "test"]; tr = d[d.split == "train"]
    from sklearn.linear_model import LogisticRegression
    ten = LogisticRegression().fit(np.c_[tr.tenure_months, tr.tenure_months ** 2], tr[tgt])
    p_ten = ten.predict_proba(np.c_[te.tenure_months, te.tenure_months ** 2])[:, 1]
    young = te[te.tenure_months <= 24]
    res["loan_tenure_check"] = dict(
        share_loans_within_24m=float((d.loc[d[tgt] == 1, "tenure_months"] <= 24).mean()),
        pr_auc_tenure_only=average_precision_score(te[tgt], p_ten), roc_auc_tenure_only=roc_auc_score(te[tgt], p_ten),
        pr_auc_full_model=average_precision_score(te[tgt], te.score),
        pr_auc_full_model_tenure_le_24=average_precision_score(young[tgt], young.score),
        roc_auc_full_model_tenure_le_24=roc_auc_score(young[tgt], young.score), base_rate_tenure_le_24=float(young[tgt].mean()))
    pd.DataFrame([res["loan_tenure_check"]]).round(4).to_csv(C.TAB / "prop_loan_tenure_check.csv", index=False)

    # Stabilité des segments HMM : persistance mois -> mois et composition
    h = pd.read_parquet(C.PROCESSED / "hmm_states.parquet").sort_values(["account_id", "month"])
    h["prev"] = h.groupby("account_id").hmm_state.shift(1)
    stab = h.dropna(subset=["prev"]).assign(same=lambda x: x.prev == x.hmm_state).groupby("month").same.mean()
    stab.rename("share_same_state_as_previous_month").to_csv(C.TAB / "mon_hmm_stability.csv")
    res["hmm_month_to_month_persistence"] = dict(train=float(stab[stab.index <= C.TRAIN_END].mean()),
                                                 test=float(stab[stab.index >= C.TEST_START].mean()))
    # Pression commerciale (backtest du moteur)
    try:
        eng = json.loads((C.REPORTS / "engine_results.json").read_text())
        res["solicitation"] = dict(max_contacts_per_client_6m=eng["backtest"]["max_contacts_per_client"],
                                   cap=C.MAX_CONTACTS_6M)
    except FileNotFoundError:
        pass

    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))
    for i, name in enumerate(scored):
        p = perf[perf.model == name]
        ax[0, 0].plot(p.month, p.pr_auc / p.base_rate, marker="o", ms=3, color=PALETTE[i], label=name)
        ax[0, 1].plot(p.month, p.score_psi, marker="o", ms=3, color=PALETTE[i], label=name)
    ax[0, 0].set_title("PR-AUC / taux de base, par mois de test"); ax[0, 0].legend(fontsize=8)
    ax[0, 1].axhline(0.1, color=GREY, ls="--", lw=1); ax[0, 1].axhline(0.25, color=PALETTE[7], ls="--", lw=1)
    ax[0, 1].set_title("PSI du score vs train (0,10 surveiller · 0,25 alerte)"); ax[0, 1].legend(fontsize=8)
    for a in ax[0]: a.tick_params(axis="x", rotation=60, labelsize=7)
    top = csi.groupby("feature").csi.max().sort_values(ascending=False).head(12)
    ax[1, 0].barh(top.index[::-1], top.values[::-1], color=PALETTE[0], height=0.6)
    ax[1, 0].axvline(0.25, color=PALETTE[7], ls="--", lw=1); ax[1, 0].set_title("CSI des variables (train → test), top 12")
    ax[1, 1].plot(pd.PeriodIndex(stab.index, freq="M").to_timestamp(), stab.values, color=PALETTE[0])
    ax[1, 1].set_title("Part des clients restant dans le même état HMM (mois à mois)")
    fig.tight_layout(); save(fig, "mon_01_monitoring.png")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for i, name in enumerate(scored):
        f = fair[(fair.model == name)]
        x = np.arange(len(f)) + i * 0.27
        ax[i].bar(np.arange(len(f)) - 0.2, f.observed_rate * 100, 0.4, color=PALETTE[0], label="Taux observé")
        ax[i].bar(np.arange(len(f)) + 0.2, f.mean_score * 100, 0.4, color=PALETTE[1], label="Score moyen")
        ax[i].set_xticks(range(len(f)), f.group, fontsize=8); ax[i].set_title(f"Équité — {name} (%)"); ax[i].legend(fontsize=7)
    save(fig, "mon_02_fairness.png")
    (C.REPORTS / "monitoring_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, ensure_ascii=False, default=float)[:3000])
