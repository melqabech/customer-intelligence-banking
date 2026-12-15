"""Tests unitaires : absence de fuite temporelle, cibles, ruptures, HMM filtré, calibration."""
import numpy as np
import pandas as pd
import pytest
from src import config as C
from src.changepoint import cusum_down, bocpd
from src.models import ece, Calibrator, at_k
from src.snapshot import split_label

SNAP = C.PROCESSED / "customer_month_snapshot.parquet"


def test_cusum_detects_drop_and_is_causal():
    x = np.r_[np.full(12, 10.0), np.full(6, 2.0)]
    stat, alarm = cusum_down(x)
    assert alarm[:12].sum() == 0 and alarm[12:].sum() >= 1
    # causalité : modifier le futur ne change pas le passé
    x2 = x.copy(); x2[15:] = 50
    assert np.allclose(cusum_down(x2)[0][:15], stat[:15])


def test_bocpd_is_online():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(2, 0.1, 20), rng.normal(0.5, 0.1, 10)]
    cp, short, rl = bocpd(x)
    assert short[20:23].max() > short[5:18].max()
    cp2, _, _ = bocpd(np.r_[x[:25], np.full(5, 9.0)])
    assert np.allclose(cp[:25], cp2[:25])


def test_split_labels_are_ordered():
    m = pd.Series(pd.period_range("2016-10", "2018-03", freq="M"))
    lab = split_label(m)
    order = {"train": 0, "excluded": 1, "valid": 1, "test": 2}
    assert (lab.map(order).diff().fillna(0) >= 0).all()


def test_ece_and_calibrator():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.5, 5000); y = rng.binomial(1, p)
    assert ece(y, p) < 0.03
    biased = np.clip(p * 2, 0, 0.99)
    for m in ("platt", "isotonic"):
        cal = Calibrator(m).fit(biased, y)
        assert ece(y, cal.predict(biased)) < ece(y, biased)


def test_at_k():
    df = pd.DataFrame({"month": ["a"] * 10, "s": np.arange(10), "y": [0] * 8 + [1, 1]})
    r = at_k(df, "s", "y", 0.2)
    assert r["precision"] == 1 and r["recall"] == 1 and r["lift"] == 5


@pytest.mark.skipif(not SNAP.exists(), reason="pipeline non exécuté")
def test_snapshot_no_future_leakage_and_targets():
    s = pd.read_parquet(SNAP)
    # features d'une fin de mois t identiques si l'on tronque l'historique après t
    acc = s.account_id.iloc[0]
    a = s[s.account_id == acc].sort_values("month")
    assert (a.frequency_3m.to_numpy()[2:] == a.n_tx.rolling(3).sum().to_numpy()[2:]).all()
    # population éligible des propensions : jamais de produit déjà détenu
    assert (s.loc[s.target_card.notna(), "has_card"] == 0).all()
    assert (s.loc[s.target_loan.notna(), "has_loan"] == 0).all()
    # cibles non définies quand l'horizon futur manque
    assert s.loc[s.month > "2018-09", "churn"].isna().all()
    assert s.loc[s.month > "2018-06", "target_card"].isna().all()


@pytest.mark.skipif(not (C.PROCESSED / "hmm_states.parquet").exists(), reason="pipeline non exécuté")
def test_hmm_probabilities_are_filtered_distributions():
    h = pd.read_parquet(C.PROCESSED / "hmm_states.parquet")
    p = h[[c for c in h.columns if c.startswith("hmm_p") and c[5:].isdigit()]]
    assert np.allclose(p.sum(1), 1, atol=1e-6)
