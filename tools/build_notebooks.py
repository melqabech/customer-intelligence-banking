"""Génère et exécute les notebooks de restitution (lecture des résultats du pipeline)."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
SETUP = """import json, pandas as pd
from pathlib import Path
from IPython.display import Image, display, Markdown
ROOT = Path.cwd().parent
T, F, R = ROOT/'reports/tables', ROOT/'reports/figures', ROOT/'reports'
pd.set_option('display.max_columns', 40); pd.set_option('display.width', 200)
def fig(n): display(Image(filename=str(F/n)))
def tab(n, **k): return pd.read_csv(T/n, **k)
def js(n): return json.loads((R/n).read_text())"""

BOOKS = {
 "01_audit_eda.ipynb": [
  ("md", "# 01 — Audit des données PKDD'99 et EDA\nVérification des 8 tables, des clés, de la période couverte et de la faisabilité des cibles (checklist de démarrage du plan)."),
  ("code", SETUP),
  ("code", "a = json.loads((T/'audit_summary.json').read_text()); a['rows'], a['period']"),
  ("code", "tab('audit_integrity.csv')"),
  ("md", "## Événements exploitables\nCartes et prêts par année, et inactivité stricte (écarts > 90 / 180 jours entre transactions pertinentes)."),
  ("code", "display(tab('audit_events_by_year.csv')); a['inactivity_gaps']"),
  ("md", "**Conclusion d'audit** : l'inactivité totale à 90 jours ne concerne que ~50 comptes : elle est trop rare pour une cible. Le churn est donc défini comme un *désengagement* (baisse > 50 % de l'activité désaisonnalisée)."),
  ("code", "fig('eda_01_portfolio.png'); fig('eda_02_seasonality.png'); display(tab('seasonal_factors.csv'))"),
  ("md", "Le pic de janvier/décembre provient de retraits espèces massifs datés du 31 : les facteurs saisonniers (estimés sur le train) neutralisent cet artefact dans la cible et les signaux de rupture."),
  ("code", "fig('eda_03_operation_mix.png'); fig('eda_04_target_prevalence.png'); fig('eda_05_churn_distributions.png'); fig('eda_06_correlations.png')"),
 ],
 "02_segmentation.ipynb": [
  ("md", "# 02 — Dynamic Customer Segmentation\nRéférences (RFM, K-Means, GMM, DBSCAN, embeddings de graphe), HMM et clustering DTW."),
  ("code", SETUP),
  ("code", "display(tab('seg_rfm_segments.csv')); display(tab('seg_kmeans_grid.csv')); fig('seg_01_kmeans_selection.png')"),
  ("code", "display(tab('seg_kmeans_profiles.csv')); fig('seg_02_kmeans_profiles.png')"),
  ("code", "display(tab('seg_gmm_bic.csv').pivot(index='k', columns='covariance', values='bic')); display(tab('seg_dbscan_grid.csv'))"),
  ("code", "js('segmentation_results.json')['graph']"),
  ("md", "## HMM : états latents, transitions, trajectoires"),
  ("code", "display(tab('seg_hmm_selection.csv')); display(tab('seg_hmm_state_profiles.csv', index_col=0)); display(tab('seg_hmm_transition_matrix.csv', index_col=0))"),
  ("code", "fig('seg_03_hmm_transitions_composition.png'); fig('seg_04_hmm_trajectories.png')"),
  ("code", "tab('seg_hmm_portfolio_forecast.csv')[['month','h','tv_distance']]"),
  ("md", "## Clustering de séries temporelles (DTW) et comparaison"),
  ("code", "display(tab('seg_dtw_profiles.csv')); fig('seg_05_dtw_clusters.png'); tab('seg_method_comparison.csv')"),
 ],
 "03_churn.ipynb": [
  ("md", "# 03 — Churn Prediction (désengagement transactionnel)"),
  ("code", SETUP + "\nr = js('churn_results.json'); r['split_sizes']"),
  ("code", "display(tab('churn_logistic_regularization.csv').sort_values('valid_pr_auc', ascending=False).head(8)); tab('churn_model_comparison.csv')"),
  ("code", "fig('churn_01_roc_pr_calibration.png'); fig('churn_02_shap_summary.png')"),
  ("md", "## Apport des variables d'évolution, des ruptures (CUSUM / BOCPD) et du HMM"),
  ("code", "tab('churn_feature_set_comparison.csv')"),
  ("md", "## Sensibilité à la définition du churn"),
  ("code", "tab('churn_target_sensitivity.csv')"),
  ("md", "## Analyse de survie"),
  ("code", "display(r['survival']); display(tab('churn_km_survival.csv')); fig('churn_03_kaplan_meier.png'); tab('churn_cox_coefficients.csv', index_col=0)"),
  ("md", "## Système d'alerte"),
  ("code", "display(tab('churn_alert_levels_test.csv')); tab('churn_alerts_2018_09.csv').head(15)"),
 ],
 "04_propensity_clv.ipynb": [
  ("md", "# 04 — Product Propensity (carte, prêt) et CLV"),
  ("code", SETUP + "\np = js('propensity_results.json')\n{k: v['split_sizes'] for k, v in p.items()}"),
  ("code", "display(tab('prop_target_card_model_comparison.csv')); tab('prop_target_loan_model_comparison.csv')"),
  ("code", "fig('prop_01_gain_calibration.png'); fig('prop_target_card_shap.png'); fig('prop_target_loan_shap.png')"),
  ("md", "## CLV d'activité : BG/NBD + Gamma-Gamma"),
  ("code", "c = js('clv_results.json'); display(c['bgnbd']); display(c['gamma_gamma']); display(c['value_validation'])"),
  ("code", "display(tab('clv_bgnbd_penalizer.csv')); display(tab('clv_decile_validation.csv')); display(tab('clv_discount_sensitivity.csv')); fig('clv_01_validation.png')"),
 ],
 "05_engine_monitoring.ipynb": [
  ("md", "# 05 — Customer Intelligence Engine, monitoring et équité"),
  ("code", SETUP + "\ne = js('engine_results.json'); e['current']"),
  ("code", "display(tab('engine_backtest_2018H1.csv')); display(tab('engine_policy_comparison.csv')); fig('engine_01_actions.png')"),
  ("code", "tab('engine_top200_2018_12.csv').head(15)"),
  ("code", "m = js('monitoring_results.json'); display(m['score_psi']); display(m['hmm_month_to_month_persistence']); fig('mon_01_monitoring.png')"),
  ("code", "display(tab('fairness_audit.csv')); fig('mon_02_fairness.png')"),
 ],
}

if __name__ == "__main__":
    NB.mkdir(exist_ok=True)
    for name, cells in BOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(c) if t == "md" else nbf.v4.new_code_cell(c) for t, c in cells]
        ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB)}})
        nbf.write(nb, NB / name)
        print("ok", name)
