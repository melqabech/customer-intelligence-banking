"""Customer Intelligence Engine — réunit segment (HMM), risque de désengagement, propensions et valeur.

Decision Engine :
1. scores : P(désengagement 3 mois), P(carte 6 mois), P(prêt 6 mois), état HMM filtré, valeur ;
2. règles d'éligibilité et contraintes métier (produit déjà détenu, incidents de solde, âge,
   capacité de contact mensuelle, plafond de sollicitations par client) ;
3. valeur attendue de chaque action = probabilité x valeur hypothétique - coût ; action = argmax.

Les poids économiques sont des HYPOTHÈSES explicites (config.py) et non des estimations : sans
historique de campagnes, la valeur de la rétention ne peut pas être mesurée causalement (Uplift
Modeling = extension future). Le backtest mesure la concentration des événements dans les
clients ciblés, pas l'effet d'une action.

Usage : python -m src.engine
"""
import json
import numpy as np
import pandas as pd
import joblib
from . import config as C
from . import models as M
from .churn import load
from .plots import plt, save, PALETTE, GREY

ACTIONS = ["Rétention", "Proposer carte", "Proposer prêt", "Surveiller", "Aucune action"]


def score(df):
    d = df.copy()
    ch = joblib.load(C.MODELS / "churn_model.joblib")
    elig_churn = (d.churn_base_6m >= C.CHURN_MIN_BASE) & (d.tenure_months >= C.MIN_TENURE)
    d["p_churn"] = np.nan
    d.loc[elig_churn, "p_churn"] = ch["calibrator"].predict(M.predict(ch["model"], d.loc[elig_churn, ch["features"]]))
    for t, col, hold in [("target_card", "p_card", "has_card"), ("target_loan", "p_loan", "has_loan")]:
        m = joblib.load(C.MODELS / f"propensity_{t}.joblib")
        e = (d[hold] == 0) & (d.tenure_months >= C.MIN_TENURE)
        d[col] = np.nan
        d.loc[e, col] = m["calibrator"].predict(M.predict(m["model"], d.loc[e, m["features"]]))
    return d


def decide(d, avg_loan):
    d = d.copy()
    value = d.total_amount_12m * C.ACTIVITY_MARGIN                     # revenu annuel hypothétique du client
    # Éligibilité (règles métier illustratives)
    ok_card = d.p_card.notna() & (d.age >= 18)
    ok_loan = d.p_loan.notna() & (d.age.between(21, 65)) & (d.negative_balance_12m == 0) & (d.balance_mean_3m > 1000)
    ok_ret = d.p_churn.notna()
    ev = pd.DataFrame(index=d.index)
    ev["Rétention"] = np.where(ok_ret, d.p_churn.fillna(0) * C.RETENTION_SAVE_RATE * value * 3 - C.COST_CONTACT, -np.inf)
    ev["Proposer carte"] = np.where(ok_card, d.p_card.fillna(0) * C.VALUE_CARD - C.COST_CONTACT, -np.inf)
    ev["Proposer prêt"] = np.where(ok_loan, d.p_loan.fillna(0) * C.VALUE_LOAN_RATE * avg_loan - C.COST_CONTACT, -np.inf)
    d["best_action"] = ev.idxmax(axis=1)
    d["expected_value"] = ev.max(axis=1)
    d.loc[d.expected_value <= 0, "best_action"] = "Aucune action"
    # Signal de surveillance : HMM prévoit un passage vers un état faible ou alarme de rupture
    watch = (d.hmm_p_low_next > 0.3) | (d.cusum_alarm == 1)
    d.loc[(d.best_action == "Aucune action") & watch, "best_action"] = "Surveiller"
    for a in ev.columns:
        d[f"ev_{a}"] = ev[a].replace(-np.inf, np.nan)
    return d


def apply_capacity(d, contacted_history):
    """Capacité : CAPACITY_SHARE du portefeuille contacté par mois ; plafond MAX_CONTACTS_6M par client."""
    d = d.copy()
    cap = int(C.CAPACITY_SHARE * len(d))
    hist = d.account_id.map(contacted_history).fillna(0)
    cand = d[d.best_action.isin(["Rétention", "Proposer carte", "Proposer prêt"]) & (hist < C.MAX_CONTACTS_6M)]
    chosen = cand.nlargest(cap, "expected_value").index
    d["contacted"] = d.index.isin(chosen)
    d["priority_rank"] = d.expected_value.rank(ascending=False, method="first").astype(int)
    return d


def backtest(df, res):
    months = [str(pd.Period("2018-01", "M") + i) for i in range(6)]
    avg_loan = float(df[(df.split == "train") & (df.has_loan == 1)].loan_amount_cur.mean())
    hist, rows, sel_all = {}, [], []
    for m in months:
        d = score(df[(df.month == m) & (df.tenure_months >= C.MIN_TENURE)])
        d = decide(d, avg_loan)
        d = apply_capacity(d, hist)
        for a in d.loc[d.contacted, "account_id"]:
            hist[a] = hist.get(a, 0) + 1
        sel_all.append(d.assign(decision_month=m))
    b = pd.concat(sel_all)
    # Événements observés dans les clients ciblés vs population éligible
    for act, tgt in [("Rétention", "churn"), ("Proposer carte", "target_card"), ("Proposer prêt", "target_loan")]:
        tg = b[(b.best_action == act) & b.contacted & b[tgt].notna()]
        el = b[b[tgt].notna()]
        rnd = el.sample(len(tg), random_state=C.SEED) if len(tg) else el.head(0)
        rows.append(dict(action=act, n_contacts=int(len(tg)), event_rate_targeted=float(tg[tgt].mean()) if len(tg) else np.nan,
                         event_rate_eligible=float(el[tgt].mean()), event_rate_random_same_size=float(rnd[tgt].mean()) if len(rnd) else np.nan,
                         lift=float(tg[tgt].mean() / el[tgt].mean()) if len(tg) else np.nan))
    bt = pd.DataFrame(rows); bt.round(4).to_csv(C.TAB / "engine_backtest_2018H1.csv", index=False)
    mix = b[b.contacted].groupby(["decision_month", "best_action"]).size().unstack(fill_value=0)
    mix.to_csv(C.TAB / "engine_action_mix_2018H1.csv")
    contacts = b[b.contacted].groupby("account_id").size()
    res["backtest"] = dict(table=bt.round(4).to_dict("records"), max_contacts_per_client=int(contacts.max()),
                           clients_contacted=int(len(contacts)), avg_loan_amount=avg_loan)
    # Politique « un seul modèle » vs moteur : part des adoptions de carte et des désengagements captés
    # avec la même capacité de contact
    cap_rows = []
    for m in months:
        d = b[b.decision_month == m]
        cap = int(C.CAPACITY_SHARE * len(d))
        top_card = d.nlargest(cap, "p_card"); top_churn = d.nlargest(cap, "p_churn")
        eng = d[d.contacted]
        cap_rows.append(dict(month=m,
                             card_adopters_engine=int(eng.target_card.fillna(0).sum()), churners_engine=int(eng.churn.fillna(0).sum()),
                             card_adopters_card_only=int(top_card.target_card.fillna(0).sum()), churners_card_only=int(top_card.churn.fillna(0).sum()),
                             card_adopters_churn_only=int(top_churn.target_card.fillna(0).sum()), churners_churn_only=int(top_churn.churn.fillna(0).sum())))
    cp = pd.DataFrame(cap_rows); cp.to_csv(C.TAB / "engine_policy_comparison.csv", index=False)
    res["policy_comparison_totals"] = cp.drop(columns="month").sum().to_dict()
    return b, avg_loan


def current(df, avg_loan, res):
    """Scoring au dernier mois disponible (2018-12) : tableau de pilotage par client."""
    d = score(df[(df.month == "2018-12") & (df.tenure_months >= C.MIN_TENURE)])
    d = decide(d, avg_loan)
    d = apply_capacity(d, {})
    clv = pd.read_parquet(C.PROCESSED / "clv_2018_12.parquet")
    d = d.merge(clv[["account_id", "clv_12m", "p_alive"]], on="account_id", how="left")
    names = joblib.load(C.MODELS / "hmm.joblib")["names"]
    d["segment_hmm"] = d.hmm_state.map(lambda s: f"{int(s)} — {names[int(s)]}" if pd.notna(s) else "n/d")

    def reason(r):
        parts = []
        if pd.notna(r.p_churn) and r.p_churn > 0.03: parts.append(f"risque de désengagement {r.p_churn:.0%}")
        if r.cusum_alarm == 1: parts.append("rupture d'activité détectée (CUSUM)")
        if r.hmm_p_low_next > 0.3: parts.append(f"P(état faible le mois prochain) {r.hmm_p_low_next:.0%}")
        if pd.notna(r.p_card) and r.p_card > 0.05: parts.append(f"propension carte {r.p_card:.0%}")
        if pd.notna(r.p_loan) and r.p_loan > 0.03: parts.append(f"propension prêt {r.p_loan:.0%}")
        return "; ".join(parts) or "profil stable"
    d["motif"] = d.apply(reason, axis=1)
    cols = ["account_id", "segment_hmm", "p_churn", "p_card", "p_loan", "clv_12m", "best_action", "expected_value",
            "contacted", "priority_rank", "motif", "frequency_3m", "activity_gap_vs_habit", "has_card", "has_loan", "age", "is_female"]
    out = d[cols].sort_values("priority_rank")
    out.to_parquet(C.PROCESSED / "engine_2018_12.parquet", index=False)
    out.head(200).round(4).to_csv(C.TAB / "engine_top200_2018_12.csv", index=False)
    res["current"] = dict(n_clients=int(len(out)), action_counts=out.best_action.value_counts().to_dict(),
                          contacted=int(out.contacted.sum()),
                          contacted_mix=out[out.contacted].best_action.value_counts().to_dict())
    # Matrice segment x action
    sa = pd.crosstab(out.segment_hmm, out.best_action)
    sa.to_csv(C.TAB / "engine_segment_action_2018_12.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    sa_n = sa.div(sa.sum(1), axis=0)
    left = np.zeros(len(sa_n))
    for i, a in enumerate([a for a in ACTIONS if a in sa_n.columns]):
        ax[0].barh(sa_n.index, sa_n[a], left=left, color=PALETTE[i], label=a, height=0.6, edgecolor="white")
        left += sa_n[a].to_numpy()
    ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=5); ax[0].set_title("Action recommandée par état HMM (2018-12)")
    sc = out[out.p_churn.notna() & out.p_card.notna()]
    for i, a in enumerate(["Rétention", "Proposer carte", "Proposer prêt", "Surveiller", "Aucune action"]):
        s = sc[sc.best_action == a]
        ax[1].scatter(s.p_card * 100, s.p_churn * 100, s=6, alpha=0.5, color=PALETTE[i], label=a)
    ax[1].set_xlabel("Propension carte (%)"); ax[1].set_ylabel("Risque de désengagement (%)"); ax[1].set_yscale("symlog")
    ax[1].legend(fontsize=7, markerscale=2); ax[1].set_title("Carte des opportunités et des risques")
    save(fig, "engine_01_actions.png")
    return out


def sensitivity(df, avg_loan, res):
    """Le mix d'actions dépend des hypothèses économiques : on le montre explicitement."""
    base = score(df[(df.month == "2018-12") & (df.tenure_months >= C.MIN_TENURE)])
    rows = []
    old = (C.RETENTION_SAVE_RATE, C.VALUE_CARD)
    for save_rate in (0.05, 0.10, 0.30, 0.50):
        for vcard in (60.0, 120.0, 240.0):
            C.RETENTION_SAVE_RATE, C.VALUE_CARD = save_rate, vcard
            d = apply_capacity(decide(base, avg_loan), {})
            mix = d[d.contacted].best_action.value_counts()
            rows.append(dict(retention_save_rate=save_rate, value_card=vcard, **{a: int(mix.get(a, 0)) for a in ACTIONS[:3]}))
    C.RETENTION_SAVE_RATE, C.VALUE_CARD = old
    out = pd.DataFrame(rows); out.to_csv(C.TAB / "engine_assumption_sensitivity.csv", index=False)
    res["assumption_sensitivity"] = out.to_dict("records")


def run():
    df = load()
    res = {}
    b, avg_loan = backtest(df, res)
    current(df, avg_loan, res)
    sensitivity(df, avg_loan, res)
    # Extrait léger pour le dashboard (évite de livrer la table complète)
    cols = ["account_id", "month", "n_tx", "amount_tx", "balance_end", "has_card", "has_loan"] + \
        [c for c in df.columns if c.startswith("hmm_p") and c[5:].isdigit()] + ["hmm_state"]
    df[cols].to_parquet(C.PROCESSED / "dashboard_panel.parquet", index=False)
    (C.REPORTS / "engine_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, ensure_ascii=False, default=float))
