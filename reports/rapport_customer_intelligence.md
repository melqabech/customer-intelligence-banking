# Rapport — Dynamic Customer Intelligence for Banking (PKDD'99)

## 1. Objectif et périmètre
Construire, à partir d'une seule base bancaire relationnelle, un système qui réunit trois modèles spécialisés — **segmentation dynamique**, **désengagement (churn proxy)** et **propension produit** — dans un **Customer Intelligence Engine**, complété par une **CLV probabiliste**, du **monitoring** et un **audit d'équité**. L'Uplift Modeling est exclu de cette version faute de données de campagnes.

## 2. Données et audit (phase 1)
Version Teradata du PKDD'99 : dates décalées de +20 ans (2013-2018), montants divisés par 10, libellés tchèques traduits en codes.

| Table | Lignes | Rôle |
|---|---|---|
| account | 4 500 | compte, agence, date d'ouverture, fréquence des relevés |
| client | 5 369 | date de naissance, sexe, district |
| disp | 5 369 | relation client ↔ compte (titulaire / mandataire) |
| trans | 1 056 320 | date, montant, solde, type, opération, catégorie |
| card | 892 | carte (junior / classic / gold) et date d'émission |
| loan | 682 | prêt, montant, durée, mensualité, statut |
| order | 6 471 | ordres permanents (sans date) |
| district | 77 | données socio-économiques |

**Intégrité** : aucune clé orpheline, aucun compte sans titulaire ni avec plusieurs titulaires, aucun client multi-comptes, aucune carte sur un mandataire, aucune transaction avant l'ouverture du compte (`tables/audit_integrity.csv`). Seules anomalies : 14 transactions à montant nul et un district sans chômage / criminalité 1995. Les débits sont stockés en **négatif** : les volumes sont calculés en valeur absolue.

**Faisabilité des cibles** (checklist du plan) :
- Inactivité stricte : seulement 67 écarts > 90 jours entre transactions pertinentes (50 comptes), 27 écarts > 180 jours. Une cible « aucune transaction pendant 90 jours » donne **78 événements** sur le train : **inexploitable**. D'où le choix d'un proxy de désengagement.
- Cartes : 892 émissions, dont 807 entre 2016 et 2018 ; 890 comptes adoptants ont au moins un snapshot éligible (5,3 % d'événements sur le test).
- Prêts : 682, un seul par compte, **tous accordés dans les 24 premiers mois du compte** (artefact d'échantillonnage du dataset).
- Activité : un **pic artificiel de retraits espèces les 31 décembre et 31 janvier** (≈ 11 500 retraits ce jour-là contre ≈ 1 100 les autres jours) double l'activité de janvier. Sans correction, chaque début d'année ressemblerait à une chute d'activité. Les facteurs saisonniers par mois calendaire (estimés sur le train : 1,86 en janvier, 0,84 en février) servent à désaisonnaliser la cible et les signaux de rupture.

## 3. Architecture des données (phase 2)
Les 8 tables sont chargées dans **DuckDB** avec un schéma SQL standard compatible PostgreSQL (`sql/01_schema.sql`). La dimension client (`sql/02_customer_dim.sql`) et les agrégats mensuels par compte (`sql/03_account_month.sql`) sont construits en SQL. La table **CUSTOMER_MONTH_SNAPSHOT** (Python) contient **185 615 lignes client × mois** et 57 variables, toutes calculées avec les mois ≤ *t* :

| Famille | Exemples |
|---|---|
| A. Transactionnelles (1, 3, 6, 12 mois) | fréquence, montant total / moyen, solde moyen / écart-type / minimum, jours actifs, ratio débit/crédit, récence, part d'espèces, retraits carte, virements, pensions |
| B. Évolution | croissance de la fréquence et du solde sur 3 mois, volatilité, tendance des montants (pente 6 mois), diversité des opérations et sa variation, mois inactifs consécutifs |
| C. Produits | carte, ancienneté carte, prêt, montant et mensualité du prêt, mandataire, diversité des produits |
| D. Comportement avancé | z-score de l'activité vs les 12 mois précédents, écart à l'habitude (activité et montants), nombre de changements de comportement, régularité |
| Ruptures (en ligne) | statistique CUSUM de baisse, alarme CUSUM sur 3 mois, probabilité de rupture BOCPD, masse des runs courts, mois depuis la dernière rupture |
| HMM (filtré) | probabilités des 5 états, P(état faible le mois suivant), entropie |

## 4. Module 1 — Segmentation dynamique

### 4.1 Références statiques (au 2016-12, 2 878 clients)
- **RFM** en quintiles → 6 segments métier (Champions, Fidèles, Récents peu actifs, À risque, Dormants, Intermédiaires).
- **K-Means** sur 12 variables transformées par quantiles (une première version centrée-réduite donnait des clusters dégénérés de 4 à 16 clients isolés, d'où ce choix). K choisi entre 4 et 7 sous contrainte de taille minimale (3 %) en combinant silhouette et stabilité bootstrap : **K = 5** (silhouette 0,16, ARI bootstrap 0,91). Les segments opposent surtout les détenteurs de carte ou de prêt (très actifs, diversifiés) aux non-détenteurs, et les comptes récents.
- **GMM** : covariance complète retenue au BIC pour K = 5. **DBSCAN** (eps et min_samples sur l'ACP) : 3 clusters et 10 % de bruit, une structure de densité peu exploitable. **Embeddings de graphe** : graphe biparti client → {opérations, catégories, banques partenaires, produits} (17 884 arêtes), embedding spectral (SVD de l'adjacence normalisée) puis K-Means, et détection de communautés Louvain (10 communautés, modularité 0,18). Les communautés relient par exemple carte, prêt et retraits espèces, ou virements et certaines banques partenaires.

### 4.2 Hidden Markov Model
GaussianHMM (covariances diagonales) sur 5 observations mensuelles : log des transactions désaisonnalisées, log des montants, log du solde, diversité des opérations et part d'espèces. Estimé **uniquement sur le train** (≤ 2016-12). Le BIC décroît fortement jusqu'à K = 5 puis remonte à K = 6 : **K = 5** est retenu. Les probabilités d'état sont **filtrées** (forward), donc utilisables comme variables sans fuite.

| État | Transactions / mois | Montant | Solde | Churn 3 m | Durée moyenne |
|---|---|---|---|---|---|
| 0 Creux transitoire / quasi inactif | 1,0 | 220 | 237 | 14,5 % | 1,0 mois |
| 1 Faible activité | 1,4 | 968 | 2 460 | 6,0 % | 2,4 mois |
| 2 Activité régulière | 2,8 | 3 084 | 3 768 | 1,3 % | 2,8 mois |
| 3 Activité soutenue | 4,0 | 3 417 | 3 612 | 0,5 % | 3,7 mois |
| 4 Très actif et diversifié | 5,7 | 4 579 | 4 056 | 0,3 % | 8,8 mois |

- **Transitions** : l'état 0 est un creux transitoire (73 % passent en « faible activité » le mois suivant) ; l'état 4 est le plus persistant (89 %). La propagation de la distribution filtrée de 2017-12 par la matrice de transition prévoit la composition du portefeuille avec une distance de variation totale de **0,06 à 3 et 6 mois et 0,08 à 12 mois**.
- Une spécification alternative avec diversité lissée sur 2 mois a été testée : elle produit des états quasi figés (persistance > 0,98), donc une segmentation statique déguisée, et sépare moins bien le churn (écart de 2,7 points contre 7,1). Elle a été écartée.
- Limite : la diversité étant entière, les probabilités filtrées sont souvent proches de 0 ou 1.

### 4.3 Clustering de séries temporelles (DTW)
TimeSeriesKMeans (DTW, bande de Sakoe-Chiba de 2) sur 18 mois d'activité centrée par client et lissée. K = 4 retenu pour l'interprétabilité (la silhouette favorise K = 3) : **croissance** (233 clients), deux profils **stables** (751 et 855) et **déclin** (102 clients, churn 3,7 % contre 0,3 %).

### 4.4 Comparaison
| Méthode | Segments | Silhouette | Davies-Bouldin | Écart de churn | Écart d'adoption carte | Même segment 12 mois après |
|---|---|---|---|---|---|---|
| RFM | 6 | −0,02 | 6,35 | 2,1 pts | 2,3 pts | — |
| K-Means | 5 | 0,16 | 1,92 | 1,6 pts | 5,4 pts | 77 % |
| GMM | 5 | 0,12 | 2,57 | 1,0 pt | 4,3 pts | 73 % |
| DBSCAN | 3 | 0,40 | 0,98 | 1,4 pt | 1,7 pt | — |
| Graphe | 5 | −0,05 (0,23 dans son espace) | 4,50 | 1,8 pt | 3,8 pts | — |
| **HMM** | 5 | 0,03 | 3,34 | **7,1 pts** | 4,6 pts | 81 % |
| DTW | 4 | −0,01 | 6,85 | 3,5 pts | 0,8 pt | — |

Les métriques géométriques favorisent K-Means et DBSCAN, mais le HMM est de loin le plus **utile pour anticiper le désengagement**, ce qui est son objectif. On ne choisit donc pas la segmentation au seul score de silhouette.

## 5. Module 2 — Churn (désengagement)

### 5.1 Cible
Pour un client actif (≥ 2 transactions pertinentes par mois en moyenne sur 6 mois, ancienneté ≥ 6 mois) :
Y = 1 si l'activité désaisonnalisée des 3 mois suivants est **inférieure à 50 %** de 3 × la moyenne des 6 mois précédents.
Taux : 0,65 % (train), 0,67 % (validation), 1,06 % (test). Après embargo : 354 / 150 / 520 événements. **Ce n'est pas une résiliation** mais un passage à une activité nettement réduite.

### 5.2 Modèles (69 variables)
| Modèle | Calibration | ROC-AUC | PR-AUC | Brier | Precision@5 % | Recall@10 % | Lift@10 % |
|---|---|---|---|---|---|---|---|
| Logistique L1 (C = 0,01, 48 variables non nulles) | isotonique | 0,942 | 0,155 | 0,0096 | 13,8 % | 82,3 % | 8,2 |
| Random Forest | isotonique | 0,952 | 0,171 | 0,0094 | 14,2 % | 83,9 % | 8,4 |
| XGBoost (Optuna, 30 essais) | Platt | 0,953 | 0,179 | 0,0095 | 13,9 % | 83,2 % | 8,3 |
| LightGBM (Optuna, 30 essais) | isotonique | 0,948 | 0,156 | 0,0096 | 14,0 % | 85,8 % | 8,6 |
| **CatBoost** | isotonique | 0,944 | 0,170 | 0,0095 | 13,5 % | 80,7 % | 8,1 |

- La régularisation L1, L2 et Elastic Net est comparée sur la validation ; L1 fort gagne et élimine 21 variables.
- Le modèle final (**CatBoost**) est choisi sur la PR-AUC de **validation**. Sur le test, IC bootstrap par client : PR-AUC [0,14 ; 0,21], ROC-AUC [0,93 ; 0,95]. Les cinq modèles sont statistiquement proches.
- La méthode de calibration est choisie par validation croisée **à l'intérieur** de la validation. Le taux de base monte sur le test (1,06 % contre 0,67 %), d'où une légère sous-estimation dans le décile supérieur (6,2 % prédit contre 8,8 % observé). La calibration isotonique produit des scores en paliers (plafond 25 %).
- **SHAP** : écart-type et minimum du solde, montant moyen, part d'espèces, encaissements d'autres banques, âge, probabilité de l'état HMM 0 et ratio débit/crédit.

### 5.3 Apport des variables d'évolution, des ruptures et du HMM (test)
| Jeu de variables | Logistique PR-AUC | XGBoost PR-AUC [IC 95 %] |
|---|---|---|
| Classique (45 variables de niveau) | 0,161 | 0,190 [0,17 ; 0,22] |
| + évolution | 0,167 | 0,167 [0,14 ; 0,21] |
| + ruptures CUSUM / BOCPD | 0,165 | 0,186 [0,16 ; 0,23] |
| + ruptures + HMM | 0,166 | 0,181 [0,15 ; 0,22] |

**Pas de gain significatif** : les fenêtres de 1 à 12 mois des variables classiques encodent déjà la baisse. Les signaux de rupture restent utiles pour **expliquer** et **déclencher** une alerte (« rupture détectée »), et ils sont significatifs dans le modèle de survie.

### 5.4 Sensibilité à la définition
| Définition | Événements train | Taux test | PR-AUC | ROC-AUC | Lift@10 % |
|---|---|---|---|---|---|
| Baisse > 30 %, 3 mois | 2 210 | 5,0 % | 0,318 | 0,890 | 5,6 |
| **Baisse > 50 %, 3 mois** | 354 | 1,1 % | 0,181 | 0,954 | 8,2 |
| Baisse > 70 %, 3 mois | 61 | 0,2 % | 0,126 | 0,962 | 8,4 |
| Baisse > 50 %, 6 mois | 254 | 1,0 % | 0,148 | 0,950 | 8,0 |
| Inactivité totale 90 j | 65 | 0,5 % | 0,441 | 0,992 | 9,8 |
| Inactivité totale 180 j | 21 | — | — | — | trop peu d'événements |

Plus la définition est stricte, plus le classement est facile mais plus l'événement est rare. L'inactivité totale est très bien prédite mais repose sur 65 événements d'entraînement : peu robuste.

### 5.5 Analyse de survie
Landmarks d'entraînement 2015-06 → 2016-03 (suivi jusqu'à 2016-09) et landmark de test 2017-10 (suivi 12 mois) ; 6 987 et 3 712 clients, 247 et 203 événements.
- **Kaplan-Meier** : survie sans désengagement à 11 mois de 83 % en « faible activité » contre 96 % en « très actif ».
- **Cox pénalisé (L2)** : C-index **0,84**, AUC à 3 mois 0,86. Risque accru avec l'activité récente élevée, la volatilité, le solde, P(état faible le mois suivant) (HR 1,18), la masse BOCPD de runs courts (HR 1,11) et la statistique CUSUM (HR 1,10). Risque réduit avec la diversité des opérations (HR 0,83) et l'âge.
- **Random Survival Forest** : C-index **0,90**, AUC à 3 mois 0,91.

### 5.6 Système d'alerte
Seuils fixés sur la validation (95e et 80e centiles du risque), vérifiés sur le test :

| Alerte | Clients-mois | Risque moyen | Désengagement observé | Part des désengagements |
|---|---|---|---|---|
| Prioritaire | 3 011 (6 %) | 8,6 % | 12,0 % | **69,6 %** |
| À surveiller | 7 619 (16 %) | 1,1 % | 1,9 % | 27,9 % |
| Faible | 38 449 (78 %) | 0,01 % | 0,03 % | 2,5 % |

Au 2018-09 : 260 clients prioritaires et 619 à surveiller, chacun avec une évolution récente qualifiée (forte baisse, rupture récente, activité irrégulière, stable) — `tables/churn_alerts_2018_09.csv`.

## 6. Module 3 — Propensity (6 mois)
Population : clients sans le produit à *t*, ancienneté ≥ 6 mois. Variables : les 69 du churn sans les variables directement liées au produit cible.

| Cible | Train / valid / test (événements) | Adoptants distincts (test) | Modèle retenu | ROC-AUC | PR-AUC [IC] | Precision@10 % | Lift@10 % |
|---|---|---|---|---|---|---|---|
| Carte | 943 / 418 / 1 767 | 500 | Random Forest | 0,821 | 0,146 [0,13 ; 0,16] | 16,3 % | 3,1 |
| Prêt | 1 257 / 274 / 650 | 182 | CatBoost | 0,967 | 0,471 [0,41 ; 0,53] | 17,8 % | 9,0 |

- **Carte** : facteurs principaux le solde moyen et minimum, l'âge (les moins de 30 ans adoptent davantage) et les montants. Le taux d'adoption fait plus que doubler entre le train (2,2 %) et le test (5,3 %) : le modèle classe bien mais **sous-estime le niveau** (3,8 % prédit). En production, il faudrait recalibrer régulièrement sur les mois récents.
- **Prêt** : tous les prêts du dataset sont accordés dans les 24 premiers mois du compte. Contrôle : l'ancienneté seule donne PR-AUC 0,06 ; parmi les clients de moins de 24 mois, le modèle complet obtient PR-AUC 0,47 pour un taux de base de 4,4 % (ROC-AUC 0,93). Le signal ne se résume donc pas à l'ancienneté, mais la performance reste liée à une structure propre à ce dataset.
- Ces scores sont des **propensions**, pas l'effet causal d'une offre.

## 7. Complément — CLV probabiliste (BG/NBD + Gamma-Gamma)
PKDD'99 ne contient ni marge ni revenu bancaire : la CLV est une **valeur d'activité** (flux débités futurs actualisés). Une occasion est un jour avec au moins une transaction initiée par le client, et la valeur correspond au volume débité ce jour-là. Calibration 2013-01 → 2017-06, holdout de 12 mois.
- **BG/NBD** : sans pénalisation, l'estimation **ne converge pas** (paramètres a, b → 0) car presque aucun client ne cesse d'être actif ; P(actif) médiane ≈ 1. La pénalisation L2 (0,001) stabilise l'estimation. Les occasions sont prédites avec une MAE de 4,7 (naïf 5,0) et un Spearman de 0,51. Le total prédit est inférieur de 8 % au total observé.
- **Gamma-Gamma** : corrélation fréquence–valeur 0,10, l'hypothèse d'indépendance est acceptable.
- **Valeur du holdout** : Spearman **0,90** (naïf 0,88), MAE −6 % par rapport au naïf. Le décile supérieur de CLV prédit génère 24 % de la valeur observée.
- Sensibilité au taux d'actualisation mensuel de 0 à 2 % : CLV moyenne à 12 mois de 19 447 à 17 138.

## 8. Customer Intelligence Engine
Pour chaque client et chaque mois : état HMM, P(désengagement), P(carte), P(prêt), valeur. Puis :
1. **Éligibilité** : produit non détenu, âge, absence d'incident de solde et solde minimum pour le prêt.
2. **Valeur attendue** de chaque action = probabilité × valeur hypothétique − coût de contact. Rétention : P(churn) × part évitable × revenu d'activité. Action = argmax, ou « Surveiller » si P(état faible le mois prochain) > 30 % ou alarme CUSUM, sinon « Aucune action ».
3. **Contraintes** : 10 % du portefeuille contacté par mois, au plus 2 sollicitations par client sur 6 mois (respecté : maximum observé 2).

**Backtest janvier → juin 2018** (concentration des événements, pas effet causal) :

| Action | Contacts | Taux d'événements ciblés | Éligibles | Tirage aléatoire de même taille | Lift |
|---|---|---|---|---|---|
| Rétention | 44 | 29,5 % | 1,1 % | 4,5 % | 25,9 |
| Proposer carte | 1 458 | 14,2 % | 5,8 % | 5,8 % | 2,4 |
| Proposer prêt | 1 091 | 12,9 % | 1,9 % | 2,4 % | 7,0 |

À capacité égale, une politique « carte seule » capte 464 adoptions de carte mais seulement 9 désengagements. Une politique « churn seul » capte 247 désengagements et 147 adoptions. Le moteur arbitre entre les deux (320 adoptions et 44 désengagements, en plus des prêts). **Le mix dépend entièrement des hypothèses économiques** : avec une part évitable de 50 % et une carte valant 60, la rétention passe de 2 à 239 contacts sur 450 (`tables/engine_assumption_sensitivity.csv`). C'est précisément ce que l'uplift devra estimer.

Au 2018-12 : 450 contacts recommandés (388 cartes, 60 prêts, 2 rétentions), 172 clients à surveiller. Chaque client a un **motif** lisible, par exemple « risque de désengagement 6 % ; propension carte 11 % ; propension prêt 39 % ».

## 9. Monitoring, stabilité et équité
- **PSI des scores** train → test : churn 0,001, carte 0,03, prêt 0,08 (< 0,10, stable). Le CSI élevé de l'ancienneté (0,62) et des mois depuis la dernière rupture reflète le **vieillissement du portefeuille** (plus aucune ouverture de compte en 2018), pas une anomalie.
- **Performance mensuelle** sur le test et persistance des états HMM d'un mois à l'autre (67 % sur le train, 70 % sur le test) : `figures/mon_01_monitoring.png`.
- **Équité** (sexe et âge exclus des variables du modèle, mais l'âge reste une variable) : pas d'écart de calibration marqué entre femmes et hommes (churn −0,33 vs −0,38 point ; carte −1,4 vs −1,6 point), ni de taux de sélection (10,5 % vs 11,1 % pour le churn). Les plus de 60 ans sont rarement sélectionnés (1 % pour le churn), ce qui est cohérent avec leurs taux d'événements bien plus faibles (0,3 % de churn, 1,4 % d'adoption de carte). À surveiller si la politique visait l'inclusion de ces clients.

## 10. Limites et suites
- Données de 1993-1998, une seule banque tchèque, montants transformés : **méthodologie démontrée, pas des performances transposables** à un portefeuille marocain.
- Le churn est un proxy de désengagement. Les propensions ne mesurent pas l'effet d'une offre, et les valeurs économiques du moteur sont des hypothèses.
- Suites prévues : **Uplift Modeling** (T/S/X-Learner, Causal Forest, Qini / AUUC) sur Criteo Uplift comme banc d'essai méthodologique, Next Best Action causal, recalibration glissante de la propension carte, base PostgreSQL de production (le SQL est déjà standard).

## Annexes
Toutes les tables chiffrées sont dans `reports/tables/`, les figures dans `reports/figures/`, et les résultats bruts dans `reports/*_results.json`.
