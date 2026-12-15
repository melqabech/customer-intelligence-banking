"""Exécute tout le projet dans l'ordre des phases du plan.

python run_pipeline.py [--reuse-hmm]
"""
import sys
import time
from src import data, snapshot, eda, segmentation, clv, churn, propensity, engine, monitoring

STEPS = [
    ("1. Chargement SQL + audit", lambda: data.audit(data.build_database())),
    ("2. Table CUSTOMER_MONTH_SNAPSHOT", snapshot.build),
    ("3. EDA", eda.run),
    ("4. Segmentation (RFM, K-Means, GMM, DBSCAN, graphe, HMM, DTW)", lambda: segmentation.run(reuse_hmm="--reuse-hmm" in sys.argv)),
    ("5. CLV (BG/NBD + Gamma-Gamma)", clv.run),
    ("6. Churn (modèles, ruptures, survie, alertes)", churn.run),
    ("7. Propensity (carte, prêt)", propensity.run),
    ("8. Customer Intelligence Engine", engine.run),
    ("9. Monitoring, stabilité, équité", monitoring.run),
]

if __name__ == "__main__":
    t0 = time.time()
    for name, fn in STEPS:
        t = time.time(); print(f"==> {name}", flush=True); fn()
        print(f"    {time.time() - t:.0f} s", flush=True)
    print(f"Terminé en {(time.time() - t0) / 60:.1f} min")
