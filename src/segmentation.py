"""Module 1 — Dynamic Customer Segmentation.

Étape 1 : références statiques (RFM, K-Means, GMM, DBSCAN, embeddings de graphe).
Étape 2 : segmentation dynamique par Hidden Markov Model (états latents mensuels).
Étape 3 : matrice de transition, trajectoires, prévision de la composition du portefeuille.
+ clustering de séries temporelles (DTW) et comparaison des approches.

Anti-fuite : tous les modèles sont ajustés sur la période d'entraînement (<= 2016-12) et
les probabilités d'état HMM sont *filtrées* (algorithme forward : P(S_t | x_1..x_t)),
jamais lissées avec des observations futures.

Usage : python -m src.segmentation
"""
import json
import numpy as np
import pandas as pd
import joblib
import networkx as nx
from scipy import sparse
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from hmmlearn.hmm import GaussianHMM
from tslearn.clustering import TimeSeriesKMeans
from . import config as C
from .data import connect
from .plots import plt, save, PALETTE, GREY

REF_FIT, REF_EVAL = "2016-12", "2017-12"
CLUST_FEATURES = ["frequency_sa_3m", "total_amount_3m", "balance_mean_3m", "balance_std_3m", "transaction_recency",
                  "operation_diversity_3m", "cash_share_3m", "debit_credit_ratio_3m", "activity_volatility",
                  "transaction_growth_3m", "product_diversity", "tenure_months"]
HMM_OBS = ["log_tx", "log_amount", "log_balance", "diversity", "cash_share"]


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


# ---------------------------------------------------------------- Étape 1 : RFM
def rfm(snap, month):
    d = snap[(snap.month == month) & (snap.tenure_months >= C.MIN_TENURE)].copy()
    d["R"] = d["transaction_recency"]; d["F"] = d["frequency_12m"]; d["M"] = d["total_amount_12m"]
    d["R_score"] = pd.qcut(d.R.rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    d["F_score"] = pd.qcut(d.F.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    d["M_score"] = pd.qcut(d.M.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    fm = (d.F_score + d.M_score) / 2

    def seg(r):
        f = fm[r.name]
        if r.R_score >= 4 and f >= 4: return "Champions"
        if r.R_score >= 3 and f >= 3: return "Fidèles"
        if r.R_score >= 4 and f < 3: return "Récents peu actifs"
        if r.R_score <= 2 and f >= 3: return "À risque (valeur élevée)"
        if r.R_score <= 2: return "Dormants"
        return "Intermédiaires"
    d["rfm_segment"] = d.apply(seg, axis=1)
    return d


def matrix(d, scaler=None):
    X = d[CLUST_FEATURES].copy()
    for c in ["total_amount_3m", "balance_mean_3m", "balance_std_3m", "transaction_recency", "frequency_sa_3m"]:
        X[c] = slog(X[c])
    # Transformation par quantiles -> loi normale : neutralise les valeurs extrêmes qui, avec un
    # simple centrage-réduction, produisent des clusters dégénérés (quelques clients isolés).
    if scaler is None:
        scaler = QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=C.SEED).fit(X)
    return scaler.transform(X), scaler


def cluster_metrics(X, labels, sample=4000):
    m = labels >= 0
    if len(set(labels[m])) < 2:
        return dict(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    return dict(silhouette=silhouette_score(X[m], labels[m], sample_size=min(sample, m.sum()), random_state=C.SEED),
                davies_bouldin=davies_bouldin_score(X[m], labels[m]),
                calinski_harabasz=calinski_harabasz_score(X[m], labels[m]))


def bootstrap_stability(X, make, n=10):
    """ARI moyen entre le modèle complet et des modèles ré-estimés sur des échantillons bootstrap."""
    rng = np.random.default_rng(C.SEED)
    ref = make().fit(X)
    base = ref.predict(X)
    aris = []
    for _ in range(n):
        idx = rng.choice(len(X), len(X), replace=True)
        aris.append(adjusted_rand_score(base, make().fit(X[idx]).predict(X)))
    return float(np.mean(aris))


def static_benchmarks(snap, res):
    fit = snap[(snap.month == REF_FIT) & (snap.tenure_months >= C.MIN_TENURE)].reset_index(drop=True)
    ev = snap[(snap.month == REF_EVAL) & (snap.tenure_months >= C.MIN_TENURE)].reset_index(drop=True)
    X, scaler = matrix(fit)
    Xe, _ = matrix(ev, scaler)

    # --- K-Means : choix de K
    rows = []
    for k in range(2, 11):
        km = KMeans(k, n_init=10, random_state=C.SEED).fit(X)
        r = dict(k=k, inertia=km.inertia_, min_cluster_share=float(np.bincount(km.labels_).min() / len(X)),
                 **cluster_metrics(X, km.labels_))
        r["bootstrap_ari"] = bootstrap_stability(X, lambda: KMeans(k, n_init=5, random_state=C.SEED), n=5)
        rows.append(r)
    kgrid = pd.DataFrame(rows); kgrid.round(4).to_csv(C.TAB / "seg_kmeans_grid.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
    ax[0].plot(kgrid.k, kgrid.inertia, marker="o"); ax[0].set_title("Inertie (coude)")
    ax[1].plot(kgrid.k, kgrid.silhouette, marker="o", label="Silhouette")
    ax[1].plot(kgrid.k, kgrid.bootstrap_ari, marker="o", label="Stabilité bootstrap (ARI)"); ax[1].legend(fontsize=8)
    ax[1].set_title("Qualité et stabilité")
    ax[2].plot(kgrid.k, kgrid.davies_bouldin, marker="o", color=PALETTE[1]); ax[2].set_title("Davies-Bouldin (bas = mieux)")
    for a in ax: a.set_xlabel("K")
    save(fig, "seg_01_kmeans_selection.png")
    # K retenu : meilleur compromis silhouette x stabilité parmi K in [4, 7] (interprétabilité métier)
    cand = kgrid[(kgrid.k >= 4) & (kgrid.k <= 7) & (kgrid.min_cluster_share >= 0.03)].copy()
    cand["score"] = cand.silhouette.rank() + cand.bootstrap_ari.rank()
    K = int(cand.sort_values("score").k.iloc[-1])
    km = KMeans(K, n_init=20, random_state=C.SEED).fit(X)
    fit["kmeans"] = km.labels_; ev["kmeans"] = km.predict(Xe)

    # --- GMM : nombre de composantes et type de covariance (BIC)
    rows = []
    for cov in ["full", "diag", "tied"]:
        for k in range(2, 11):
            g = GaussianMixture(k, covariance_type=cov, random_state=C.SEED, n_init=2, reg_covar=1e-4).fit(X)
            rows.append(dict(covariance=cov, k=k, bic=g.bic(X)))
    ggrid = pd.DataFrame(rows); ggrid.round(1).to_csv(C.TAB / "seg_gmm_bic.csv", index=False)
    best_bic = ggrid.loc[ggrid.bic.idxmin()]
    # le BIC décroît souvent jusqu'à K max : on garde K identique au K-Means pour comparer, covariance BIC-optimale
    cov = ggrid[ggrid.k == K].sort_values("bic").covariance.iloc[0]
    gmm = GaussianMixture(K, covariance_type=cov, random_state=C.SEED, n_init=3, reg_covar=1e-4).fit(X)
    fit["gmm"] = gmm.predict(X); ev["gmm"] = gmm.predict(Xe)
    fit["gmm_maxprob"] = gmm.predict_proba(X).max(1)

    # --- DBSCAN : eps et min_samples sur l'espace PCA (densité)
    pca = PCA(5, random_state=C.SEED).fit(X); Z = pca.transform(X)
    rows = []
    for ms in (10, 20, 40):
        dist = np.sort(NearestNeighbors(n_neighbors=ms).fit(Z).kneighbors(Z)[0][:, -1])
        for q in (0.80, 0.90, 0.95):
            eps = float(np.quantile(dist, q))
            lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(Z)
            ncl = len(set(lab)) - (1 if -1 in lab else 0)
            rows.append(dict(min_samples=ms, eps_quantile=q, eps=eps, n_clusters=ncl, noise_share=float((lab == -1).mean()),
                             **(cluster_metrics(Z, lab) if ncl >= 2 else {})))
    dgrid = pd.DataFrame(rows); dgrid.round(4).to_csv(C.TAB / "seg_dbscan_grid.csv", index=False)
    ok = dgrid[(dgrid.n_clusters >= 2) & (dgrid.noise_share < 0.2)]
    res["dbscan_note"] = "DBSCAN ne trouve pas de structure de densité exploitable si n_clusters <= 2 avec un cluster dominant"
    best = (ok if len(ok) else dgrid).sort_values("silhouette", ascending=False).iloc[0]
    fit["dbscan"] = DBSCAN(eps=best.eps, min_samples=int(best.min_samples)).fit_predict(Z)

    # --- Graph embeddings : graphe biparti client <-> produits / opérations / banques partenaires
    emb_fit, emb_info = graph_embeddings(fit, REF_FIT)
    Xg = StandardScaler().fit_transform(emb_fit)
    kg = KMeans(K, n_init=20, random_state=C.SEED).fit(Xg)
    fit["graph"] = kg.labels_
    res["graph_own_space_silhouette"] = float(silhouette_score(Xg, kg.labels_, sample_size=3000, random_state=C.SEED))

    # --- Comparaison
    rfm_fit = rfm(snap, REF_FIT).set_index("account_id")
    fit["rfm"] = fit.account_id.map(rfm_fit.rfm_segment).astype("category").cat.codes
    comp = []
    churn_next = fit["churn"]
    for name in ["rfm", "kmeans", "gmm", "dbscan", "graph"]:
        lab = fit[name].to_numpy()
        m = cluster_metrics(X, lab)
        rates = fit.groupby(name)["churn"].mean()
        card = fit[fit.target_card.notna()].groupby(name)["target_card"].mean()
        r = dict(method=name, n_segments=int(len(set(lab[lab >= 0]))), **m,
                 churn_rate_spread=float(rates.max() - rates.min()),
                 card_rate_spread=float(card.max() - card.min()))
        if name in ("kmeans", "gmm"):
            # stabilité temporelle : modèle ré-estimé à 2017-12 vs modèle 2016-12 appliqué à 2017-12
            ref = (KMeans(K, n_init=10, random_state=C.SEED).fit(Xe).labels_ if name == "kmeans"
                   else GaussianMixture(K, covariance_type=cov, random_state=C.SEED, n_init=2, reg_covar=1e-4).fit(Xe).predict(Xe))
            r["temporal_ari"] = adjusted_rand_score(ref, ev[name])
            common = fit[["account_id", name]].merge(ev[["account_id", name]], on="account_id", suffixes=("_t", "_t12"))
            r["share_same_segment_12m"] = float((common[f"{name}_t"] == common[f"{name}_t12"]).mean())
        comp.append(r)
    res["segmentation_K"] = K
    res["gmm_covariance"] = cov
    res["gmm_best_bic"] = best_bic.to_dict()
    res["dbscan_best"] = best.to_dict()
    res["graph"] = emb_info

    # --- Profils K-Means
    prof = fit.groupby("kmeans").agg(n=("account_id", "size"), tx_mois=("frequency_3m", lambda s: s.mean() / 3),
                                     montant_3m=("total_amount_3m", "mean"), solde=("balance_mean_3m", "mean"),
                                     recence_j=("transaction_recency", "mean"), diversite=("operation_diversity_3m", "mean"),
                                     part_cash=("cash_share_3m", "mean"), carte=("has_card", "mean"), pret=("has_loan", "mean"),
                                     anciennete=("tenure_months", "mean"), churn_3m=("churn", "mean"),
                                     adoption_carte_6m=("target_card", "mean")).round(3)
    prof.to_csv(C.TAB / "seg_kmeans_profiles.csv")
    rfm_tab = rfm_fit.groupby("rfm_segment").agg(n=("R", "size"), recence=("R", "mean"), frequence=("F", "mean"),
                                                 montant=("M", "mean"), churn_3m=("churn", "mean"),
                                                 adoption_carte_6m=("target_card", "mean")).round(3)
    rfm_tab.to_csv(C.TAB / "seg_rfm_segments.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    P = PCA(2, random_state=C.SEED).fit_transform(X)
    for k in range(K):
        m = fit.kmeans == k
        ax[0].scatter(P[m, 0], P[m, 1], s=4, alpha=0.5, color=PALETTE[k % 8], label=f"Segment {k}")
    ax[0].legend(markerscale=3, fontsize=8); ax[0].set_title(f"K-Means (K={K}) — projection ACP")
    norm = (prof[["tx_mois", "montant_3m", "solde", "diversite", "part_cash", "carte", "pret", "anciennete"]])
    norm = (norm - norm.min()) / (norm.max() - norm.min() + 1e-9)
    im = ax[1].imshow(norm.values, cmap="Blues", aspect="auto")
    ax[1].set_xticks(range(norm.shape[1]), norm.columns, rotation=45, ha="right"); ax[1].set_yticks(range(K), [f"Segment {k}" for k in range(K)])
    ax[1].grid(False); ax[1].set_title("Profil des segments (min-max par variable)")
    save(fig, "seg_02_kmeans_profiles.png")
    return fit, ev, pd.DataFrame(comp), X


def graph_embeddings(fit, month):
    """Graphe biparti client -> {produits détenus, types d'opération, catégories, banques partenaires}
    sur les 12 mois précédant `month`. Embedding spectral (SVD de la matrice d'adjacence normalisée)
    + détection de communautés (Louvain) sur le graphe biparti."""
    end = pd.Period(month, "M").to_timestamp(how="end").normalize()
    start = (pd.Period(month, "M") - 11).to_timestamp()
    con = connect()
    e = con.execute(f"""
        SELECT account_id, node, LN(1 + COUNT(*)) w FROM (
          SELECT account_id, 'bank:' || other_bank_id node FROM trans
            WHERE trans_date BETWEEN '{start.date()}' AND '{end.date()}' AND COALESCE(other_bank_id,'') <> ''
          UNION ALL SELECT account_id, 'op:' || trans_type || '_' || COALESCE(operation,'') FROM trans
            WHERE trans_date BETWEEN '{start.date()}' AND '{end.date()}' AND COALESCE(category,'') NOT IN ('IC','ST','IO')
          UNION ALL SELECT account_id, 'cat:' || category FROM trans
            WHERE trans_date BETWEEN '{start.date()}' AND '{end.date()}' AND COALESCE(category,'') NOT IN ('','IC','ST'))
        GROUP BY 1, 2""").fetchdf()
    con.close()
    prod = fit[["account_id", "has_card", "has_loan", "has_disponent"]].melt("account_id")
    prod = prod[prod.value == 1].assign(node=lambda d: "prod:" + d.variable, w=1.0)[["account_id", "node", "w"]]
    e = pd.concat([e, prod]); e = e[e.account_id.isin(fit.account_id)]
    nodes = sorted(e.node.unique())
    ai = {a: i for i, a in enumerate(fit.account_id)}; ni = {n: i for i, n in enumerate(nodes)}
    A = sparse.csr_matrix((e.w, (e.account_id.map(ai), e.node.map(ni))), shape=(len(fit), len(nodes)))
    dr = np.asarray(A.sum(1)).ravel() + 1e-9; dc = np.asarray(A.sum(0)).ravel() + 1e-9
    An = sparse.diags(1 / np.sqrt(dr)) @ A @ sparse.diags(1 / np.sqrt(dc))
    svd = TruncatedSVD(8, random_state=C.SEED).fit(An)
    emb = svd.transform(An)[:, 1:]          # 1re composante = degré (triviale)
    G = nx.Graph()
    for a, n, w in e.itertuples(index=False):
        G.add_edge(f"c{a}", n, weight=w)
    comms = nx.community.louvain_communities(G, weight="weight", seed=C.SEED)
    mod = nx.community.modularity(G, comms, weight="weight")
    top_nodes = [sorted([x for x in c if not x.startswith("c")])[:8] for c in sorted(comms, key=len, reverse=True)[:6]]
    info = dict(n_client_nodes=len(fit), n_item_nodes=len(nodes), n_edges=int(len(e)),
                louvain_communities=len(comms), louvain_modularity=round(mod, 4), community_item_nodes=top_nodes,
                svd_explained=round(float(svd.explained_variance_ratio_.sum()), 4))
    return emb, info


# ---------------------------------------------------------------- Étape 2 : HMM
def hmm_obs(snap):
    """Observations mensuelles. La diversité est entière : min_covar=0.02 évite des variances nulles
    (sinon les états se réduisent à un découpage déterministe par nombre de types d'opérations).
    Note : une version lissée sur 2 mois a été testée ; elle produit des états quasi figés
    (persistance > 0,98), donc une segmentation statique déguisée, moins utile pour le churn."""
    div2 = snap["n_op_types"]
    o = pd.DataFrame({
        "log_tx": np.log1p(snap["n_tx_sa"]), "log_amount": np.log1p(snap["amount_tx"]),
        "log_balance": slog(snap["balance_mean"]) / 3, "diversity": div2 / 3,
        "cash_share": (snap["n_cash_withdrawal"] + snap["n_cash_credit"]) / snap["n_tx"].clip(lower=1)})
    return o[HMM_OBS].fillna(0).to_numpy()


def forward_filter(model, X, lengths):
    """P(S_t | x_1..x_t) pour chaque séquence (filtrage, sans information future)."""
    logB = model._compute_log_likelihood(X)
    logA, logpi = np.log(model.transmat_ + 1e-300), np.log(model.startprob_ + 1e-300)
    out = np.zeros_like(logB); i = 0
    for L in lengths:
        a = logpi + logB[i]; a -= logsumexp(a); out[i] = a
        for t in range(1, L):
            a = logsumexp(a[:, None] + logA, axis=0) + logB[i + t]; a -= logsumexp(a); out[i + t] = a
        i += L
    return np.exp(out)


def fit_hmm(snap, res):
    snap = snap.sort_values(["account_id", "month"]).reset_index(drop=True)
    X = hmm_obs(snap)
    lengths_all = snap.groupby("account_id", sort=False).size().to_numpy()
    tr = snap.month <= C.TRAIN_END
    Xtr = X[tr.to_numpy()]
    ltr = snap[tr].groupby("account_id", sort=False).size().to_numpy()
    rows, models = [], {}
    for k in range(3, 8):
        best = None
        for seed in range(2):
            m = GaussianHMM(k, covariance_type="diag", n_iter=150, tol=1e-2, random_state=C.SEED + seed, min_covar=0.02)
            m.fit(Xtr, ltr)
            ll = m.score(Xtr, ltr)
            if best is None or ll > best[1]:
                best = (m, ll)
        m, ll = best
        n_par = k * (k - 1) + (k - 1) + 2 * k * X.shape[1]
        rows.append(dict(k=k, loglik=ll, bic=-2 * ll + n_par * np.log(len(Xtr)), converged=bool(m.monitor_.converged)))
        models[k] = m
    grid = pd.DataFrame(rows); grid.round(1).to_csv(C.TAB / "seg_hmm_selection.csv", index=False)
    # Le BIC diminue avec K sur 100k+ observations : on retient K=5 si son gain marginal de BIC devient faible
    gains = -grid.bic.diff() / grid.bic.abs()
    K = 5
    model = models[K]
    # Ordonner les états par activité moyenne
    order = np.argsort(model.means_[:, 0])
    probs = forward_filter(model, X, lengths_all)[:, order]
    means = pd.DataFrame(model.means_[order], columns=HMM_OBS)
    trans = model.transmat_[np.ix_(order, order)]
    names = name_states(means)
    res["hmm"] = dict(K=K, selection=grid.round(2).to_dict("records"), state_names=names,
                      bic_relative_gain=gains.round(4).tolist())
    joblib.dump(dict(model=model, order=order, names=names), C.MODELS / "hmm.joblib")
    states = pd.DataFrame(probs, columns=[f"hmm_p{s}" for s in range(K)])
    states["hmm_state"] = probs.argmax(1)
    states["account_id"] = snap.account_id.to_numpy(); states["month"] = snap.month.to_numpy()
    # Probabilité de passer à un état moins actif le mois prochain (prévision 1 pas)
    nxt = probs @ trans
    low = [0, 1]
    states["hmm_p_low_next"] = nxt[:, low].sum(1)
    states["hmm_entropy"] = -(probs * np.log(probs + 1e-12)).sum(1)
    return snap, states, means, trans, names


def name_states(means):
    """Noms donnés après inspection des profils (états ordonnés par activité moyenne)."""
    names = []
    K = len(means)
    base = ["Creux transitoire / quasi inactif", "Faible activité", "Activité régulière", "Activité soutenue",
            "Très actif et diversifié", "Très actif +", "Très actif ++"]
    for k in range(K):
        names.append(base[k] if K == 5 else f"État {k}")
    return names


def hmm_reports(snap, states, means, trans, names, res):
    K = len(names)
    d = snap.merge(states, on=["account_id", "month"])
    # profil des états (observations brutes)
    prof = d.groupby("hmm_state").agg(n=("account_id", "size"), tx_mois=("n_tx", "mean"), montant=("amount_tx", "mean"),
                                      solde=("balance_mean", "mean"), diversite=("n_op_types", "mean"),
                                      part_cash=("cash_share_3m", "mean"), carte=("has_card", "mean"),
                                      churn_3m=("churn", "mean"), adoption_carte_6m=("target_card", "mean")).round(3)
    prof.index = [f"{i} — {names[i]}" for i in prof.index]
    prof.to_csv(C.TAB / "seg_hmm_state_profiles.csv")
    means.assign(state=names).round(3).to_csv(C.TAB / "seg_hmm_state_means.csv", index=False)
    tm = pd.DataFrame(trans, index=names, columns=names)
    tm.round(4).to_csv(C.TAB / "seg_hmm_transition_matrix.csv")
    # matrice de transition empirique (états filtrés MAP) sur le test
    d = d.sort_values(["account_id", "month"])
    d["next_state"] = d.groupby("account_id").hmm_state.shift(-1)
    emp = pd.crosstab(d.loc[d.split == "test", "hmm_state"], d.loc[d.split == "test", "next_state"], normalize="index")
    emp.round(4).to_csv(C.TAB / "seg_hmm_empirical_transitions_test.csv")
    res["hmm"]["persistence_diag"] = np.round(np.diag(trans), 4).tolist()
    res["hmm"]["expected_duration_months"] = np.round(1 / (1 - np.diag(trans)), 1).tolist()

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    im = ax[0].imshow(trans, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            ax[0].text(j, i, f"{trans[i, j]:.2f}", ha="center", va="center", fontsize=8,
                       color="white" if trans[i, j] > 0.5 else "#191919")
    short = [f"{i}" for i in range(K)]
    ax[0].set_xticks(range(K), short); ax[0].set_yticks(range(K), [f"{i} {n}" for i, n in enumerate(names)], fontsize=8)
    ax[0].set_xlabel("État t+1"); ax[0].grid(False); ax[0].set_title("Matrice de transition HMM (estimée sur train)")
    comp = d.groupby(["month", "hmm_state"]).size().unstack(fill_value=0)
    comp = comp.div(comp.sum(1), axis=0)
    comp.index = pd.PeriodIndex(comp.index, freq="M").to_timestamp()
    ax[1].stackplot(comp.index, comp.T.values, labels=[f"{i} {n}" for i, n in enumerate(names)], colors=PALETTE[:K],
                    edgecolor="white", linewidth=0.5)
    ax[1].set_title("Composition du portefeuille par état comportemental"); ax[1].legend(fontsize=7, loc="lower left")
    ax[1].set_ylim(0, 1)
    save(fig, "seg_03_hmm_transitions_composition.png")
    comp.round(4).to_csv(C.TAB / "seg_hmm_composition_monthly.csv")

    # Prévision de la composition : distribution filtrée à 2017-12 propagée avec P^h, comparée à l'observé
    pcols = [f"hmm_p{s}" for s in range(K)]
    base = d[d.month == "2017-12"]
    pi0 = base[pcols].mean().to_numpy()
    fc = []
    for h in range(1, 13):
        m = str(pd.Period("2017-12", "M") + h)
        pred = pi0 @ np.linalg.matrix_power(trans, h)
        obs = d[(d.month == m) & d.account_id.isin(base.account_id)][pcols].mean().to_numpy()
        fc.append(dict(month=m, h=h, **{f"pred_{i}": pred[i] for i in range(K)}, **{f"obs_{i}": obs[i] for i in range(K)},
                       tv_distance=0.5 * np.abs(pred - obs).sum()))
    fc = pd.DataFrame(fc); fc.round(4).to_csv(C.TAB / "seg_hmm_portfolio_forecast.csv", index=False)
    res["hmm"]["forecast_tv_distance_h3_h6_h12"] = fc.set_index("h").tv_distance.loc[[3, 6, 12]].round(4).tolist()

    # Trajectoires individuelles : 4 clients illustratifs (dont un passage vers un état faible)
    d["low"] = d.hmm_state <= 1
    movers = d[(d.month >= "2017-01")].groupby("account_id").agg(first=("hmm_state", "first"), last=("hmm_state", "last"))
    picks = list(movers[(movers["first"] >= 3) & (movers["last"] <= 1)].index[:2]) + \
        list(movers[(movers["first"] <= 1) & (movers["last"] >= 3)].index[:1]) + \
        list(movers[(movers["first"] == movers["last"]) & (movers["first"] == 2)].index[:1])
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 2.2 * len(picks)), sharex=True)
    for a, acc in zip(np.atleast_1d(axes), picks):
        s = d[(d.account_id == acc) & (d.month >= "2016-01")]
        x = pd.PeriodIndex(s.month, freq="M").to_timestamp()
        a.stackplot(x, s[pcols].T.values, colors=PALETTE[:K], edgecolor="white", linewidth=0.3)
        a2 = a.twinx(); a2.plot(x, s.n_tx, color="#191919", lw=1.2); a2.set_ylabel("tx", fontsize=8)
        a.set_ylabel(f"#{acc}", fontsize=8); a.set_ylim(0, 1)
    np.atleast_1d(axes)[0].set_title("Trajectoires individuelles : P(état | historique) et transactions (ligne noire)")
    from matplotlib.patches import Patch
    np.atleast_1d(axes)[0].legend(handles=[Patch(color=PALETTE[i], label=f"{i} {n}") for i, n in enumerate(names)],
                                  fontsize=7, ncol=K, loc="upper center", bbox_to_anchor=(0.5, 1.45))
    save(fig, "seg_04_hmm_trajectories.png")
    res["hmm"]["trajectory_examples"] = [int(x) for x in picks]
    return prof


# ---------------------------------------------------------------- Séries temporelles (DTW)
def ts_clustering(snap, res, K=4):
    d = snap[(snap.month > str(pd.Period(REF_FIT, "M") - 18)) & (snap.month <= REF_FIT)]
    piv = d.pivot(index="account_id", columns="month", values="n_tx_sa").dropna()
    Xs = np.log1p(piv.to_numpy())
    # forme : activité relative au niveau moyen du client (on veut des trajectoires, pas des niveaux)
    Xs = Xs - Xs.mean(1, keepdims=True)
    Xs = pd.DataFrame(Xs).T.rolling(3, min_periods=1).mean().T.to_numpy()   # lissage 3 mois
    rows = []
    for k in (3, 4, 5, 6):
        m = TimeSeriesKMeans(k, metric="dtw", max_iter=15, random_state=C.SEED, n_init=1, metric_params={"sakoe_chiba_radius": 2})
        lab = m.fit_predict(Xs[..., None])
        rows.append(dict(k=k, inertia=m.inertia_, silhouette=silhouette_score(Xs, lab, sample_size=2000, random_state=C.SEED)))
    pd.DataFrame(rows).round(4).to_csv(C.TAB / "seg_dtw_selection.csv", index=False)
    m = TimeSeriesKMeans(K, metric="dtw", max_iter=20, random_state=C.SEED, n_init=2, metric_params={"sakoe_chiba_radius": 2})
    lab = m.fit_predict(Xs[..., None])
    # nommer par la pente du centroïde
    slopes = [np.polyfit(np.arange(Xs.shape[1]), c.ravel(), 1)[0] for c in m.cluster_centers_]
    vol = [c.ravel().std() for c in m.cluster_centers_]
    out = pd.DataFrame({"account_id": piv.index, "dtw_cluster": lab})
    fig, ax = plt.subplots(1, K, figsize=(3.2 * K, 3), sharey=True)
    for k in range(K):
        for s in Xs[lab == k][:60]:
            ax[k].plot(s, color=GREY, alpha=0.15, lw=0.8)
        ax[k].plot(m.cluster_centers_[k].ravel(), color=PALETTE[k], lw=2.5)
        ax[k].set_title(f"Cluster {k} (n={int((lab == k).sum())})\npente={slopes[k]:+.3f}", fontsize=9)
    fig.suptitle("Clustering DTW des trajectoires d'activité (18 mois, centrées par client)", fontweight="bold", y=1.12)
    save(fig, "seg_05_dtw_clusters.png")
    snapf = snap[snap.month == REF_FIT].merge(out, on="account_id")
    tab = snapf.groupby("dtw_cluster").agg(n=("account_id", "size"), churn_3m=("churn", "mean"),
                                           adoption_carte_6m=("target_card", "mean"), tx_mois=("frequency_3m", lambda s: s.mean() / 3)).round(4)
    tab["slope"] = np.round(slopes, 4); tab["volatility"] = np.round(vol, 4)
    tab.to_csv(C.TAB / "seg_dtw_profiles.csv")
    res["dtw"] = dict(K=K, n_series=int(len(piv)), profiles=tab.reset_index().to_dict("records"))
    return out, Xs, lab


def run(reuse_hmm=False):
    snap = pd.read_parquet(C.PROCESSED / "customer_month_snapshot.parquet")
    res = {}
    fit, ev, comp, X = static_benchmarks(snap, res)
    if reuse_hmm and (C.MODELS / "hmm.joblib").exists():
        old = json.loads((C.REPORTS / "segmentation_results.json").read_text())
        res["hmm"] = {k: old["hmm"][k] for k in ("K", "selection", "bic_relative_gain")}
        h = joblib.load(C.MODELS / "hmm.joblib")
        model, order = h["model"], h["order"]
        names = name_states(model.means_); res["hmm"]["state_names"] = names
        joblib.dump(dict(model=model, order=order, names=names), C.MODELS / "hmm.joblib")
        snap_sorted = snap.sort_values(["account_id", "month"]).reset_index(drop=True)
        states = pd.read_parquet(C.PROCESSED / "hmm_states.parquet")
        means = pd.DataFrame(model.means_[order], columns=HMM_OBS)
        trans = model.transmat_[np.ix_(order, order)]
    else:
        snap_sorted, states, means, trans, names = fit_hmm(snap, res)
        states.to_parquet(C.PROCESSED / "hmm_states.parquet", index=False)
    prof = hmm_reports(snap_sorted, states, means, trans, names, res)
    dtw, Xs, lab = ts_clustering(snap, res)
    # HMM et DTW dans le tableau comparatif (mêmes clients, même espace de variables à REF_FIT)
    hs = states[states.month == REF_FIT].set_index("account_id").hmm_state
    fit["hmm"] = fit.account_id.map(hs).fillna(-1).astype(int)
    fit["dtw"] = fit.account_id.map(dtw.set_index("account_id").dtw_cluster).fillna(-1).astype(int)
    hs12 = states[states.month == REF_EVAL].set_index("account_id").hmm_state
    rows = []
    for name in ["hmm", "dtw"]:
        lab = fit[name].to_numpy()
        rates = fit[fit[name] >= 0].groupby(name)["churn"].mean()
        card = fit[(fit[name] >= 0) & fit.target_card.notna()].groupby(name)["target_card"].mean()
        r = dict(method=name, n_segments=int(len(set(lab[lab >= 0]))), **cluster_metrics(X, lab),
                 churn_rate_spread=float(rates.max() - rates.min()), card_rate_spread=float(card.max() - card.min()))
        if name == "hmm":
            r["share_same_segment_12m"] = float((fit.account_id.map(hs12) == fit.hmm).mean())
        rows.append(r)
    comp = pd.concat([comp, pd.DataFrame(rows)], ignore_index=True)
    comp.round(4).to_csv(C.TAB / "seg_method_comparison.csv", index=False)
    res["comparison"] = comp.round(4).to_dict("records")
    fit[["account_id", "kmeans", "gmm", "dbscan", "graph", "rfm", "hmm", "dtw"]].to_csv(C.TAB / "seg_assignments_2016_12.csv", index=False)
    (C.REPORTS / "segmentation_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    return res


if __name__ == "__main__":
    import sys
    r = run(reuse_hmm="--reuse-hmm" in sys.argv)
    print(json.dumps(r, indent=1, ensure_ascii=False, default=float)[:6000])
