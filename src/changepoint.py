"""Détection de ruptures en ligne (causale) sur l'activité mensuelle de chaque client.

- CUSUM unilatéral (baisse) : écart standardisé au comportement habituel du client
  (moyenne et écart-type des 12 mois précédents), accumulé dans le temps.
- BOCPD (Bayesian Online Change Point Detection, Adams & MacKay 2007) avec un modèle
  normal-gamma sur log(1 + transactions). La probabilité de rupture à t n'utilise
  que les observations <= t : aucune fuite vers le futur.
"""
import numpy as np
import pandas as pd
from scipy.special import gammaln

CUSUM_K, CUSUM_H = 0.5, 4.0
HAZARD = 1 / 24          # a priori : une rupture tous les 24 mois en moyenne
MU0, KAPPA0, ALPHA0, BETA0 = 2.0, 0.1, 1.0, 0.5


def cusum_down(x: np.ndarray, min_hist: int = 6):
    """Retourne la statistique CUSUM (baisse) et l'indicateur d'alarme, en ligne."""
    s, stat, alarm = 0.0, np.zeros(len(x)), np.zeros(len(x), dtype=int)
    for t in range(len(x)):
        hist = x[max(0, t - 12):t]
        if len(hist) >= min_hist:
            mu, sd = hist.mean(), max(hist.std(ddof=1), 1.0)
            s = max(0.0, s + (mu - x[t]) / sd - CUSUM_K)
            if s > CUSUM_H:
                alarm[t] = 1
                stat[t] = s
                s = 0.0          # réinitialisation après alarme
                continue
        stat[t] = s
    return stat, alarm


def bocpd(x: np.ndarray, hazard: float = HAZARD):
    """BOCPD normal-gamma. Retourne P(r_t = 0 | x_1:t), P(r_t <= 2 | x_1:t) et le run length MAP."""
    T = len(x)
    log_R = np.array([0.0])
    mu, kappa, alpha, beta = np.array([MU0]), np.array([KAPPA0]), np.array([ALPHA0]), np.array([BETA0])
    cp, short, rl = np.zeros(T), np.zeros(T), np.zeros(T, dtype=int)
    lh, l1h = np.log(hazard), np.log(1 - hazard)
    for t in range(T):
        # prédictive Student-t
        df = 2 * alpha
        scale2 = beta * (kappa + 1) / (alpha * kappa)
        z = (x[t] - mu) ** 2 / (df * scale2)
        logp = gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(np.pi * df * scale2) - (df + 1) / 2 * np.log1p(z)
        growth = log_R + logp + l1h
        change = np.logaddexp.reduce(log_R + logp + lh)
        log_R = np.append(change, growth)
        log_R -= np.logaddexp.reduce(log_R)
        R = np.exp(log_R)
        # la masse en r=0 vaut toujours H : on mesure plutôt la masse des runs courts
        cp[t] = R[:2].sum() if t > 0 else 0.0
        short[t] = R[:3].sum() if t > 0 else 0.0
        rl[t] = int(np.argmax(R))
        # mise à jour des statistiques suffisantes
        mu_n = (kappa * mu + x[t]) / (kappa + 1)
        beta_n = beta + kappa * (x[t] - mu) ** 2 / (2 * (kappa + 1))
        mu = np.append(MU0, mu_n)
        kappa = np.append(KAPPA0, kappa + 1)
        alpha = np.append(ALPHA0, alpha + 0.5)
        beta = np.append(BETA0, beta_n)
        if len(log_R) > 60:  # troncature pour la vitesse (masse négligeable)
            log_R, mu, kappa, alpha, beta = log_R[:60], mu[:60], kappa[:60], alpha[:60], beta[:60]
    return cp, short, rl


def add_changepoint_features(p: pd.DataFrame) -> pd.DataFrame:
    p = p.sort_values(["account_id", "month"]).copy()
    out = {k: np.zeros(len(p)) for k in ["cusum_down", "cusum_alarm", "bocpd_cp_prob", "bocpd_short_run", "bocpd_run_length"]}
    idx = 0
    for _, grp in p.groupby("account_id", sort=False):
        x = grp["n_tx_sa"].to_numpy(float)   # activité désaisonnalisée
        n = len(x)
        st, al = cusum_down(x)
        cp, short, rl = bocpd(np.log1p(x))
        sl = slice(idx, idx + n)
        out["cusum_down"][sl], out["cusum_alarm"][sl] = st, al
        out["bocpd_cp_prob"][sl], out["bocpd_short_run"][sl], out["bocpd_run_length"][sl] = cp, short, rl
        idx += n
    for k, v in out.items():
        p[k] = v
    g = p.groupby("account_id", sort=False)
    # alarme CUSUM dans les 3 derniers mois et mois depuis la dernière rupture BOCPD
    p["cusum_alarm"] = g["cusum_alarm"].transform(lambda s: s.rolling(3, min_periods=1).max())
    p["months_since_change"] = p["bocpd_run_length"]
    return p
