"""Boîte à outils supervisée commune au churn et à la propensity.

Protocole temporel (jamais de mélange aléatoire des mois) :
- train  (<= 2016-12) : apprentissage ; Optuna sur un holdout interne = 6 derniers mois du train,
  avec un embargo de H mois pour que les cibles ne chevauchent pas ;
- valid  (2017-01 -> 2017-09) : choix de la régularisation, calibration (Platt / isotonique),
  sélection du modèle, seuils d'alerte ;
- test   (>= 2017-10) : évaluation finale uniquement.
"""
import warnings
import numpy as np
import pandas as pd
import optuna
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from . import config as C

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ------------------------------------------------------------------ métriques
def ece(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[-1] += 1e-9
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def at_k(df, score, target, k=0.10, by="month"):
    """Precision@K, Recall@K, Lift@K calculés chaque mois (campagne mensuelle), puis moyennés."""
    rows = []
    for _, g in df.groupby(by):
        if g[target].sum() == 0:
            continue
        n = max(1, int(round(k * len(g))))
        top = g.nlargest(n, score)
        prec = top[target].mean(); rec = top[target].sum() / g[target].sum()
        rows.append((prec, rec, prec / g[target].mean()))
    a = np.array(rows)
    return dict(precision=a[:, 0].mean(), recall=a[:, 1].mean(), lift=a[:, 2].mean())


def evaluate(df, score, target):
    y, p = df[target].to_numpy(), df[score].to_numpy()
    out = dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), brier=brier_score_loss(y, p),
               ece=ece(y, p), base_rate=y.mean(), mean_pred=p.mean())
    for k in (0.05, 0.10, 0.20):
        for m, v in at_k(df, score, target, k).items():
            out[f"{m}@{int(k * 100)}%"] = v
    return out


def bootstrap_ci(df, score, target, metric="pr_auc", n=200):
    """IC 95 % par bootstrap *par client* (les snapshots d'un même client sont corrélés)."""
    rng = np.random.default_rng(C.SEED)
    accs = df.account_id.unique()
    grp = {a: i for a, i in df.groupby("account_id").indices.items()}
    vals = []
    f = average_precision_score if metric == "pr_auc" else roc_auc_score
    for _ in range(n):
        s = rng.choice(accs, len(accs), replace=True)
        idx = np.concatenate([grp[a] for a in s])
        y = df[target].to_numpy()[idx]
        if y.sum() == 0:
            continue
        vals.append(f(y, df[score].to_numpy()[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ------------------------------------------------------------------ données
def split_xy(df, target, features, horizon):
    d = df[df[target].notna()].copy()
    tr, va, te = d[d.split == "train"], d[d.split == "valid"], d[d.split == "test"]
    # embargo : on retire du train les mois dont la cible déborde sur la validation
    last_ok = str(pd.Period(C.VALID_START, "M") - horizon)
    tr = tr[tr.month <= last_ok]
    va = va[va.month <= str(pd.Period(C.TEST_START, "M") - horizon)]
    inner_cut = str(pd.Period(last_ok, "M") - 6)
    inner_tr = tr[tr.month <= str(pd.Period(inner_cut, "M") - horizon)]
    inner_va = tr[tr.month > inner_cut]
    return dict(train=tr, valid=va, test=te, inner_train=inner_tr, inner_valid=inner_va, features=features, target=target)


# ------------------------------------------------------------------ modèles
def logistic_grid(S):
    """Régression logistique L1 / L2 / Elastic Net : C et l1_ratio choisis sur la validation (PR-AUC)."""
    f, t = S["features"], S["target"]
    rows, best = [], None
    for pen, ratios in [("l1", [None]), ("l2", [None]), ("elasticnet", [0.5])]:
        for r in ratios:
            for Cc in [0.01, 0.1, 1.0]:
                solver = {"l1": "liblinear", "l2": "lbfgs", "elasticnet": "saga"}[pen]
                kw = dict(penalty=pen, C=Cc, solver=solver, max_iter=1000, tol=1e-3, class_weight="balanced")
                if r is not None:
                    kw["l1_ratio"] = r
                m = make_pipeline(StandardScaler(), LogisticRegression(**kw))
                m.fit(S["train"][f], S["train"][t])
                p = m.predict_proba(S["valid"][f])[:, 1]
                pr = average_precision_score(S["valid"][t], p)
                nz = int((np.abs(m[-1].coef_) > 1e-6).sum())
                rows.append(dict(penalty=pen, l1_ratio=r, C=Cc, valid_pr_auc=pr, valid_roc_auc=roc_auc_score(S["valid"][t], p), n_nonzero=nz))
                if best is None or pr > best[0]:
                    best = (pr, m, rows[-1])
    return best[1], pd.DataFrame(rows), best[2]


def _spw(y):
    return float((1 - y.mean()) / max(y.mean(), 1e-6))


def tune_xgb(S, n_trials=25):
    f, t = S["features"], S["target"]
    Xtr, ytr, Xva, yva = S["inner_train"][f], S["inner_train"][t], S["inner_valid"][f], S["inner_valid"][t]

    def obj(trial):
        p = dict(n_estimators=trial.suggest_int("n_estimators", 150, 600, step=50),
                 max_depth=trial.suggest_int("max_depth", 2, 6),
                 learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                 subsample=trial.suggest_float("subsample", 0.6, 1.0),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                 min_child_weight=trial.suggest_float("min_child_weight", 1, 50, log=True),
                 reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),   # L1
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 50, log=True))  # L2
        m = xgb.XGBClassifier(**p, tree_method="hist", n_jobs=4, random_state=C.SEED, eval_metric="aucpr",
                              scale_pos_weight=min(_spw(ytr), 50))
        m.fit(Xtr, ytr)
        return average_precision_score(yva, m.predict_proba(Xva)[:, 1])
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    st.optimize(obj, n_trials=n_trials)
    m = xgb.XGBClassifier(**st.best_params, tree_method="hist", n_jobs=4, random_state=C.SEED,
                          scale_pos_weight=min(_spw(S["train"][t]), 50))
    m.fit(S["train"][f], S["train"][t])
    return m, st


def tune_lgb(S, n_trials=25):
    f, t = S["features"], S["target"]
    Xtr, ytr, Xva, yva = S["inner_train"][f], S["inner_train"][t], S["inner_valid"][f], S["inner_valid"][t]

    def obj(trial):
        p = dict(n_estimators=trial.suggest_int("n_estimators", 150, 600, step=50),
                 num_leaves=trial.suggest_int("num_leaves", 7, 63),
                 learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                 subsample=trial.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                 min_child_samples=trial.suggest_int("min_child_samples", 20, 300, log=True),
                 reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 50, log=True))
        m = lgb.LGBMClassifier(**p, n_jobs=4, random_state=C.SEED, verbose=-1, scale_pos_weight=min(_spw(ytr), 50))
        m.fit(Xtr, ytr)
        return average_precision_score(yva, m.predict_proba(Xva)[:, 1])
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    st.optimize(obj, n_trials=n_trials)
    m = lgb.LGBMClassifier(**st.best_params, subsample_freq=1, n_jobs=4, random_state=C.SEED, verbose=-1,
                           scale_pos_weight=min(_spw(S["train"][t]), 50))
    m.fit(S["train"][f], S["train"][t])
    return m, st


def fit_rf(S):
    f, t = S["features"], S["target"]
    m = RandomForestClassifier(400, min_samples_leaf=20, max_features="sqrt", class_weight="balanced_subsample",
                               n_jobs=4, random_state=C.SEED)
    return m.fit(S["train"][f], S["train"][t])


def fit_catboost(S):
    f, t = S["features"], S["target"]
    m = CatBoostClassifier(iterations=500, depth=5, learning_rate=0.05, l2_leaf_reg=5, verbose=0, random_seed=C.SEED,
                           auto_class_weights="SqrtBalanced", thread_count=4)
    return m.fit(S["train"][f], S["train"][t])


# ------------------------------------------------------------------ calibration
class Calibrator:
    """Platt ou isotonique, ajusté sur la validation. Le choix de la méthode se fait par
    validation croisée 5 plis *à l'intérieur* de la validation (Brier hors-pli)."""

    def __init__(self, method):
        self.method = method

    def fit(self, p, y):
        if self.method == "platt":
            self.m = LogisticRegression(C=1e6).fit(np.log(p / (1 - p + 1e-12) + 1e-12).reshape(-1, 1), y)
        else:
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, y)
        return self

    def predict(self, p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        if self.method == "platt":
            return self.m.predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]
        return self.m.predict(p)


def choose_calibrator(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    scores = {}
    for meth in ("platt", "isotonic"):
        oof = np.zeros(len(p))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(p.reshape(-1, 1), y):
            oof[b] = Calibrator(meth).fit(p[a], y[a]).predict(p[b])
        scores[meth] = brier_score_loss(y, oof)
    best = min(scores, key=scores.get)
    return Calibrator(best).fit(p, y), scores


def predict(model, X):
    return model.predict_proba(X)[:, 1]
