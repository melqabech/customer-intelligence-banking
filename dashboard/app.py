"""Dashboard de pilotage — Dynamic Customer Intelligence (Streamlit).

Lancer : streamlit run dashboard/app.py   (après python run_pipeline.py)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
P, T, R = ROOT / "data" / "processed", ROOT / "reports" / "tables", ROOT / "reports"
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

st.set_page_config(page_title="Customer Intelligence — PKDD'99", layout="wide")


@st.cache_data
def load():
    eng = pd.read_parquet(P / "engine_2018_12.parquet")
    comp = pd.read_csv(T / "seg_hmm_composition_monthly.csv", index_col=0)
    trans = pd.read_csv(T / "seg_hmm_transition_matrix.csv", index_col=0)
    alerts = pd.read_csv(T / "churn_alerts_2018_09.csv")
    perf = pd.read_csv(T / "mon_monthly_performance_test.csv")
    panel = pd.read_parquet(P / "dashboard_panel.parquet")
    hcols = ["account_id", "month"] + [c for c in panel.columns if c.startswith("hmm_")]
    snap, hmm = panel.drop(columns=hcols[2:]), panel[hcols]
    res = {k: json.loads((R / f"{k}_results.json").read_text()) for k in ("churn", "propensity", "engine", "segmentation", "clv")}
    return eng, comp, trans, alerts, perf, snap, hmm, res


eng, comp, trans, alerts, perf, snap, hmm, res = load()
names = list(trans.index)

st.title("Dynamic Customer Intelligence for Banking")
st.caption("Données PKDD'99 (banque tchèque, 1993-1998, dates décalées de +20 ans, montants / 10). "
           "Prototype méthodologique : les résultats ne représentent pas un portefeuille bancaire actuel.")

tabs = st.tabs(["Portefeuille", "Segments dynamiques", "Alertes de désengagement", "Opportunités produits", "Fiche client", "Monitoring"])

with tabs[0]:
    c = st.columns(5)
    c[0].metric("Clients scorés (2018-12)", f"{len(eng):,}".replace(",", " "))
    c[1].metric("Contacts recommandés", int(eng.contacted.sum()))
    c[2].metric("Risque moyen de désengagement", f"{eng.p_churn.mean():.1%}")
    c[3].metric("Propension carte moyenne", f"{eng.p_card.mean():.1%}")
    c[4].metric("CLV d'activité 12 mois (médiane)", f"{eng.clv_12m.median():,.0f}".replace(",", " "))
    port = snap.groupby("month").agg(clients=("account_id", "nunique"), tx=("n_tx", "mean"), carte=("has_card", "mean"), pret=("has_loan", "mean")).reset_index()
    a, b = st.columns(2)
    a.plotly_chart(px.line(port, x="month", y="clients", title="Clients en portefeuille", color_discrete_sequence=PAL), width="stretch")
    b.plotly_chart(px.line(port, x="month", y=["carte", "pret"], title="Taux de détention", color_discrete_sequence=PAL), width="stretch")
    st.plotly_chart(px.histogram(eng, x="best_action", color="best_action", title="Actions recommandées (2018-12)",
                                 color_discrete_sequence=PAL), width="stretch")

with tabs[1]:
    cc = comp.reset_index().melt(id_vars="month", var_name="state", value_name="share")
    cc["state"] = cc.state.astype(int).map(lambda s: f"{s} {names[s]}")
    st.plotly_chart(px.area(cc, x="month", y="share", color="state", title="Composition du portefeuille par état HMM",
                            color_discrete_sequence=PAL), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.imshow(trans.round(3), text_auto=True, color_continuous_scale="Blues", title="Matrice de transition (mois → mois)"),
                   width="stretch")
    b.dataframe(pd.read_csv(T / "seg_hmm_state_profiles.csv", index_col=0), width="stretch")
    st.subheader("Comparaison des méthodes de segmentation")
    st.dataframe(pd.read_csv(T / "seg_method_comparison.csv"), width="stretch")

with tabs[2]:
    lvl = st.multiselect("Niveau d'alerte", ["Prioritaire", "À surveiller", "Faible"], default=["Prioritaire", "À surveiller"])
    st.dataframe(alerts[alerts.alerte.isin(lvl)], width="stretch", height=420)
    st.caption("Cible : baisse > 50 % de l'activité désaisonnalisée sur 3 mois vs les 6 mois précédents. "
               "Seuils : 95e et 80e centiles du risque sur la validation.")
    st.dataframe(pd.read_csv(T / "churn_alert_levels_test.csv"), width="stretch")

with tabs[3]:
    prod = st.radio("Produit", ["Carte", "Prêt"], horizontal=True)
    col = "p_card" if prod == "Carte" else "p_loan"
    top = eng[eng[col].notna()].nlargest(200, col)[["account_id", "segment_hmm", col, "p_churn", "clv_12m", "best_action", "motif"]]
    st.dataframe(top, width="stretch", height=420)
    st.caption("Propension estimée d'adoption à 6 mois : ce n'est pas l'effet causal d'une offre.")

with tabs[4]:
    acc = st.selectbox("Client (account_id)", eng.account_id.sort_values().tolist())
    r = eng[eng.account_id == acc].iloc[0]
    c = st.columns(5)
    c[0].metric("État HMM", r.segment_hmm)
    c[1].metric("Risque désengagement 3 m", "n/a" if pd.isna(r.p_churn) else f"{r.p_churn:.1%}")
    c[2].metric("Propension carte 6 m", "détient" if pd.isna(r.p_card) else f"{r.p_card:.1%}")
    c[3].metric("Propension prêt 6 m", "détient" if pd.isna(r.p_loan) else f"{r.p_loan:.1%}")
    c[4].metric("Action", r.best_action)
    st.write("**Motif :**", r.motif)
    h = snap[snap.account_id == acc].merge(hmm[hmm.account_id == acc], on=["account_id", "month"])
    fig = go.Figure()
    for k in range(len(names)):
        fig.add_trace(go.Scatter(x=h.month, y=h[f"hmm_p{k}"], stackgroup="one", name=f"{k} {names[k]}", line=dict(width=0.5, color=PAL[k])))
    fig.update_layout(title="Probabilités d'état filtrées", yaxis_range=[0, 1])
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(px.bar(h, x="month", y="n_tx", title="Transactions pertinentes par mois", color_discrete_sequence=PAL), width="stretch")

with tabs[5]:
    st.plotly_chart(px.line(perf, x="month", y="pr_auc", color="model", title="PR-AUC mensuelle (test)", color_discrete_sequence=PAL), width="stretch")
    st.plotly_chart(px.line(perf, x="month", y="score_psi", color="model", title="PSI du score vs train", color_discrete_sequence=PAL), width="stretch")
    st.dataframe(pd.read_csv(T / "fairness_audit.csv"), width="stretch")
