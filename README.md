# Dynamic Customer Intelligence for Banking — segmentation dynamique, désengagement et propension

Projet de portfolio Data Science (spécialisation banque de détail). Une **seule base relationnelle** (PKDD'99), une **table analytique commune client × mois** et **trois modèles spécialisés** réunis dans un *Customer Intelligence Engine* :

1. **Segmentation dynamique** : quel est l'état comportemental du client, et vers quel état évolue-t-il ? (RFM, K-Means, GMM, DBSCAN, embeddings de graphe, **HMM**, clustering **DTW**)
2. **Churn (désengagement)** : quel client risque une forte baisse d'activité dans 3 mois, et quand ? (LR L1/L2/EN, RF, XGBoost, LightGBM, CatBoost, **CUSUM / BOCPD**, **Kaplan-Meier, Cox, Random Survival Forest**)
3. **Propensity** : qui adoptera une carte ou un prêt dans 6 mois ? (mêmes modèles + calibration Platt / isotonique)
4. **Complément** : **CLV** probabiliste (BG/NBD + Gamma-Gamma), monitoring (PSI / CSI), audit d'équité, dashboard **Streamlit**.

L'**Uplift Modeling** est volontairement exclu de cette version : PKDD'99 ne contient aucune campagne ni groupe témoin (extension prévue sur Criteo Uplift).

## Données et limites
[PKDD'99 Financial Dataset (Berka)](https://sorry.vse.cz/~berka/challenge/pkdd1999/berka.htm), version [Teradata](https://github.com/dnoeth/1999_Czech_financial_dataset_Teradata) : 8 tables d'une banque tchèque — 4 500 comptes, 5 369 clients, 1 056 320 transactions, 892 cartes, 682 prêts. Cette version **décale les dates de +20 ans** (1993-1998 → 2013-2018) et **divise les montants par 10**.

Limites assumées :
- données anciennes, anonymisées, d'une seule banque d'Europe centrale : **aucune conclusion ne vaut pour un portefeuille marocain** ;
- pas de départ de client observé : l'inactivité totale à 90 jours ne touche que **50 comptes** (audit). La cible churn est donc un **proxy de désengagement**, pas une résiliation ;
- pas de campagnes : les propensions **ne mesurent pas l'effet d'une offre** ;
- artefacts identifiés et traités : pic de retraits espèces les 31 décembre et 31 janvier (désaisonnalisation), prêts tous accordés dans les 24 premiers mois du compte (contrôle dédié), ordres permanents et statut du prêt observés en fin d'historique (exclus : fuite).

## Protocole anti-fuite
- **Validation temporelle** : train ≤ 2016-12, validation 2017-01 → 2017-09, test ≥ 2017-10, avec un **embargo** égal à l'horizon de la cible entre les blocs.
- Toutes les variables à la date *t* n'utilisent que les mois ≤ *t*. Les états HMM sont **filtrés** (algorithme *forward*, P(S_t | x_1..x_t)), jamais lissés. CUSUM et BOCPD sont **en ligne**. Les facteurs saisonniers sont estimés sur le train.
- Optuna sur un holdout interne au train ; régularisation, calibration, choix du modèle et seuils d'alerte sur la validation ; **le test ne sert qu'à l'évaluation finale**.
- `gender` est exclu des modèles et sert uniquement à l'audit d'équité.

## Résultats principaux (test, oct. 2017 → 2018)

**Segmentation** — 5 états HMM ordonnés par activité (creux transitoire → très actif et diversifié), durées moyennes de 1 à 8,8 mois. Le HMM est la méthode qui **sépare le mieux le désengagement futur** (écart de taux de churn entre segments : 7,1 points contre 1,6 pour K-Means). La matrice de transition prévoit la composition du portefeuille à 6 mois avec une distance de variation totale de 0,06. Le clustering DTW isole 102 clients en trajectoire décroissante (churn 3,7 % vs 0,3 % pour les profils stables).

**Churn (baisse > 50 % de l'activité désaisonnalisée à 3 mois, 1,06 % des snapshots)**

| Modèle (calibré sur la validation) | ROC-AUC | PR-AUC | Recall@10 % | Lift@10 % | Brier |
|---|---|---|---|---|---|
| Logistique L1 (48 variables non nulles) | 0,942 | 0,155 | 82,3 % | 8,2 | 0,0096 |
| Random Forest | 0,952 | 0,171 | 83,9 % | 8,4 | 0,0094 |
| XGBoost (Optuna) | 0,953 | 0,179 | 83,2 % | 8,3 | 0,0095 |
| LightGBM (Optuna) | 0,948 | 0,156 | 85,8 % | 8,6 | 0,0096 |
| **CatBoost (retenu sur la validation)** | 0,944 | 0,170 [0,14 ; 0,21] | 80,7 % | 8,1 | 0,0095 |

- Système d'alerte : le niveau **Prioritaire** (6 % des clients-mois) concentre **70 % des désengagements** du test (taux observé 12 % contre 1,1 % en moyenne).
- Survie : C-index **0,90** (Random Survival Forest) et 0,84 (Cox pénalisé). Les signaux de rupture (BOCPD, CUSUM) et la probabilité HMM de passer à un état faible sont significatifs dans le modèle de Cox.
- **Résultat honnête** : les variables de rupture et HMM n'améliorent **pas significativement** la discrimination par rapport aux variables classiques (PR-AUC XGBoost 0,19 avec les seules variables classiques contre 0,18 en ajoutant ruptures et HMM, IC bootstrap qui se recouvrent). Leur apport est l'explication et l'alerte, pas l'AUC.

**Propensity (6 mois)**

| Cible | Événements test | Modèle retenu | ROC-AUC | PR-AUC | Lift@10 % |
|---|---|---|---|---|---|
| Carte | 1 767 (5,3 %) | Random Forest | 0,821 | 0,146 | 3,1 |
| Prêt | 650 (2,0 %) | CatBoost | 0,967 | 0,471 | 9,0 |

Le score prêt n'est pas un simple effet d'ancienneté : l'ancienneté seule donne une PR-AUC de 0,06, et le modèle garde une PR-AUC de 0,47 (taux de base 4,4 %) chez les clients de moins de 24 mois. La carte est **sous-calibrée sur le test** (3,8 % prédit vs 5,3 % observé) car l'adoption accélère en 2018 : c'est détecté par le monitoring.

**CLV d'activité (BG/NBD + Gamma-Gamma)** — sur un holdout de 12 mois, Spearman 0,90 entre valeur prédite et observée (0,88 pour le benchmark naïf), MAE −6 %. Le BG/NBD non pénalisé ne converge pas : quasiment aucun client ne « meurt » dans PKDD'99 (P(actif) médiane ≈ 1), ce qui confirme l'audit sur le churn.

**Decision Engine** — backtest janvier → juin 2018, capacité 10 % du portefeuille par mois, au plus 2 sollicitations par client sur 6 mois : les clients ciblés en rétention ont un taux de désengagement 26 fois supérieur à la moyenne des éligibles, les cibles carte 2,4 fois et les cibles prêt 7 fois. Le mix d'actions dépend fortement des hypothèses économiques (table de sensibilité), ce qui justifie l'uplift comme étape suivante.

**Monitoring et équité** — PSI des scores train → test : 0,001 (churn), 0,03 (carte), 0,08 (prêt). Aucun écart de calibration marqué entre femmes et hommes. Les plus de 60 ans sont très peu sélectionnés, ce qui reflète un taux d'événements bien plus faible (0,3 % de churn, 1,4 % d'adoption de carte).

Rapport complet : [`reports/rapport_customer_intelligence.md`](reports/rapport_customer_intelligence.md) · Cahier des charges : [`reports/cahier_des_charges.md`](reports/cahier_des_charges.md)

## Structure
```
customer_intelligence/
├── data/raw/                 # 8 fichiers .tsv PKDD'99 (non versionnés, voir « Reproduire »)
├── data/processed/           # base DuckDB, table client-mois, états HMM, sorties du moteur (générés)
├── sql/                      # schéma relationnel, dimension client, agrégats mensuels (SQL standard)
├── src/
│   ├── config.py             # dates de découpage, horizons, hypothèses métier
│   ├── data.py               # chargement SQL (DuckDB) + audit de qualité et de faisabilité
│   ├── snapshot.py           # CUSTOMER_MONTH_SNAPSHOT : 57 variables + cibles, désaisonnalisation
│   ├── changepoint.py        # CUSUM et BOCPD en ligne
│   ├── eda.py                # analyse exploratoire et temporelle
│   ├── segmentation.py       # RFM, K-Means, GMM, DBSCAN, graphe, HMM (filtré), DTW
│   ├── models.py             # LR L1/L2/EN, RF, XGBoost/LightGBM (Optuna), CatBoost, calibration, métriques @K
│   ├── churn.py              # churn, apport des ruptures, sensibilité, survie, alertes
│   ├── propensity.py         # propension carte / prêt
│   ├── clv.py                # BG/NBD + Gamma-Gamma
│   ├── engine.py             # Customer Intelligence Engine + backtest
│   └── monitoring.py         # PSI / CSI, stabilité, équité
├── notebooks/                # 01_audit_eda → 05_engine_monitoring (exécutés)
├── dashboard/app.py          # dashboard Streamlit (6 onglets)
├── models/                   # modèles entraînés
├── reports/                  # rapport, cahier des charges, figures/, tables/, *_results.json
├── tests/                    # pytest (causalité des ruptures, fuite, calibration, métriques)
└── run_pipeline.py
```

## Reproduire
```bash
pip install -r requirements.txt
# copier les 8 fichiers fin_*.tsv du dépôt Teradata dans data/raw/
python run_pipeline.py          # ≈ 50 min sur 4 cœurs (dont ≈ 15 min pour le HMM)
python run_pipeline.py --reuse-hmm   # réutilise le HMM déjà estimé
pytest -q
streamlit run dashboard/app.py
python tools/build_notebooks.py # régénère les notebooks
```
