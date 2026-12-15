"""Chemins, dates clés, graines et hypothèses métier du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DB_PATH = PROCESSED / "pkdd99.duckdb"
SQL_DIR = ROOT / "sql"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
TAB = REPORTS / "tables"
for p in (PROCESSED, MODELS, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42

# Version Teradata du PKDD'99 : +20 ans sur les dates, montants / 10.
DATA_START = "2013-01-01"
DATA_END = "2018-12-31"

# Transactions automatiques (intérêts crédités, frais de relevé, intérêts débiteurs) :
# elles ne traduisent pas une action du client et sont exclues de l'activité « pertinente ».
AUTO_CATEGORIES = ("IC", "ST", "IO")

# Snapshot éligible : compte ouvert depuis au moins MIN_TENURE mois.
MIN_TENURE = 6

# Découpage temporel des snapshots (date de prédiction = fin de mois t).
# Les cibles regardent jusqu'à H mois dans le futur : on retire H mois entre
# chaque bloc (embargo) pour que les fenêtres de cible ne se chevauchent pas.
TRAIN_END = "2016-12"
VALID_START, VALID_END = "2017-01", "2017-09"
TEST_START = "2017-10"

# Churn proxy
CHURN_H = 3                 # horizon (mois)
CHURN_DROP = 0.5            # baisse d'activité > 50 % vs la moyenne des 6 mois précédents
CHURN_MIN_BASE = 2.0        # client « actif » : >= 2 transactions pertinentes / mois en moyenne

# Propensity
PROP_H = 6                  # horizon d'adoption (mois)

# Décision : hypothèses de capacité et de sollicitation (illustratives)
CAPACITY_SHARE = 0.10       # la banque contacte 10 % du portefeuille par mois
MAX_CONTACTS_6M = 2         # pas plus de 2 sollicitations par client sur 6 mois

# CLV
CLV_DISCOUNT_MONTHLY = 0.01
CLV_HORIZONS = (3, 6, 12)

# Decision Engine : hypothèses économiques ILLUSTRATIVES (à remplacer par des données de la banque)
VALUE_CARD = 120.0          # valeur annuelle attendue d'une carte souscrite (unités monétaires du dataset)
VALUE_LOAN_RATE = 0.03      # marge annuelle d'un prêt, en % du montant moyen des prêts
RETENTION_SAVE_RATE = 0.10  # part des désengagements évitables par un contact (HYPOTHÈSE non causale)
ACTIVITY_MARGIN = 0.002     # revenu bancaire hypothétique par unité de flux transactionnel
COST_CONTACT = 5.0          # coût d'un contact commercial
