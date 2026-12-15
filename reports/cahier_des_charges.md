# Cahier des charges — Dynamic Customer Intelligence for Banking

## Contexte
Une banque de détail veut passer d'une vision statique de ses clients (un segment figé, un score isolé) à une vision **dynamique et opérationnelle** : savoir dans quel état comportemental se trouve chaque client, s'il est en train de se désengager, quels produits il est susceptible d'adopter, et quelle action prioriser sous contraintes de capacité et de sollicitation.

## Questions métier
| Module | Question | Cible / sortie | Horizon |
|---|---|---|---|
| Segmentation dynamique | Quel est l'état comportemental du client et vers quoi évolue-t-il ? | états HMM filtrés, matrice de transition, trajectoires | mensuel |
| Churn (désengagement) | Quels clients actifs vont fortement réduire leur activité ? | baisse > 50 % de l'activité désaisonnalisée vs les 6 mois précédents | 3 mois |
| Survie | Dans combien de temps ? | délai avant le premier épisode de désengagement | 12 mois |
| Propensity | Qui adoptera une carte / un prêt ? | 1re carte, 1er prêt (population sans le produit) | 6 mois |
| CLV (complément) | Quelle valeur d'activité future ? | flux transactionnels actualisés (BG/NBD + Gamma-Gamma) | 3 / 6 / 12 mois |
| Decision Engine | Quelle action pour quel client ? | rétention / carte / prêt / surveiller / rien | mensuel |

## Unité d'analyse
Le compte, rattaché à son **titulaire** : dans PKDD'99 chaque compte a un seul titulaire et chaque client une seule relation (audit). Les mandataires sont un attribut du compte.

## Information disponible à la date de décision
Uniquement les transactions, produits et profils observés jusqu'à la fin du mois *t*. Sont exclus des modèles : les ordres permanents et le statut des prêts (observés en fin d'historique) ainsi que le sexe (audit d'équité seulement).

## Contraintes et hypothèses métier (illustratives, dans `src/config.py`)
- Capacité de contact : 10 % du portefeuille par mois ; au plus 2 sollicitations par client sur 6 mois.
- Éligibilité : carte si ≥ 18 ans et sans carte ; prêt si 21-65 ans, sans prêt, sans incident de solde sur 12 mois et solde moyen > 1 000.
- Valeurs économiques : carte 120, marge prêt 3 % du montant moyen, revenu d'activité 0,2 % des flux, coût de contact 5, part de désengagement évitable 10 %. Ce sont des **hypothèses** : sans historique de campagnes, elles ne peuvent pas être estimées.

## Critères de succès
- Churn / propensity : PR-AUC, ROC-AUC, Precision / Recall / Lift@K (K par mois), Brier, ECE, calibration ; C-index pour la survie.
- Segmentation : silhouette, Davies-Bouldin, Calinski-Harabasz, stabilité (bootstrap, temporelle), interprétabilité et utilité métier (séparation des événements futurs).
- CLV : MAE, Spearman, validation par décile contre un benchmark naïf.
- Moteur : concentration des événements chez les clients ciblés, respect des contraintes.

## Hors périmètre de cette version
Uplift Modeling et Next Best Action causal (pas de données de campagne), Contextual Bandits, GNN.
