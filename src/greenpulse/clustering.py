"""Stage 1: pollution-regime clustering helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = ["log_PM2.5", "log_PM10", "log_SO2", "log_NO2", "log_CO", "log_O3",
                    "pm_ratio", "log_night_noon", "TEMP", "PRES", "DEWP", "log_RAIN", "WSPM"]


def regime_features(city: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=city.index)
    for c in ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]:
        f[f"log_{c}"] = np.log1p(city[c])
    f["pm_ratio"] = city["PM2.5"] / city["PM10"].clip(lower=1)  # low ratio => coarse dust
    f["log_night_noon"] = np.log(city["night_noon_ratio"].clip(lower=0.05))
    for c in ["TEMP", "PRES", "DEWP", "WSPM"]:
        f[c] = city[c]
    f["log_RAIN"] = np.log1p(city["RAIN"])
    return f[CLUSTER_FEATURES]


def scale(f: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    s = StandardScaler().fit(f.values)
    return s.transform(f.values), s


def fit_labels(method: str, X: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    if method == "kmeans":
        return KMeans(k, n_init=10, random_state=seed).fit_predict(X)
    if method == "gmm":
        return GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(X).predict(X)
    if method == "ward":
        return AgglomerativeClustering(k, linkage="ward").fit_predict(X)
    raise ValueError(method)


def k_selection(X: np.ndarray, ks=range(2, 11), seeds=range(5)) -> pd.DataFrame:
    """Silhouette, Davies-Bouldin, Calinski-Harabasz (KMeans) and BIC (GMM), mean+sd over seeds."""
    rows = []
    for k in ks:
        for s in seeds:
            km = KMeans(k, n_init=10, random_state=s).fit(X)
            gm = GaussianMixture(k, covariance_type="full", n_init=2, random_state=s).fit(X)
            rows.append({"k": k, "seed": s,
                         "silhouette": silhouette_score(X, km.labels_),
                         "davies_bouldin": davies_bouldin_score(X, km.labels_),
                         "calinski_harabasz": calinski_harabasz_score(X, km.labels_),
                         "inertia": km.inertia_,
                         "gmm_bic": gm.bic(X)})
    return pd.DataFrame(rows)


def bootstrap_stability(X: np.ndarray, k: int, method: str = "kmeans", n_boot: int = 20,
                        seed: int = 0) -> np.ndarray:
    """ARI between the reference clustering and clusterings fit on bootstrap resamples.

    Each bootstrap model is fit on a resample and then used to label *all* points, so the
    two labelings are comparable on the same objects.
    """
    rng = np.random.default_rng(seed)
    if method == "kmeans":
        ref = KMeans(k, n_init=10, random_state=seed).fit(X).predict(X)
    else:
        ref = GaussianMixture(k, n_init=3, random_state=seed).fit(X).predict(X)
    aris = []
    for b in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        if method == "kmeans":
            m = KMeans(k, n_init=10, random_state=seed + b + 1).fit(X[idx])
        else:
            m = GaussianMixture(k, n_init=3, random_state=seed + b + 1).fit(X[idx])
        aris.append(adjusted_rand_score(ref, m.predict(X)))
    return np.array(aris)


def null_datasets(X: np.ndarray, seed: int = 0) -> dict[str, np.ndarray]:
    """Two null models with *no* cluster structure but realistic marginals/covariance.

    - permuted: each column shuffled independently (keeps marginals, kills dependence)
    - gaussian: one multivariate normal with the real mean and covariance
    """
    rng = np.random.default_rng(seed)
    perm = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
    gauss = rng.multivariate_normal(X.mean(0), np.cov(X, rowvar=False), size=len(X))
    return {"permuted": perm, "gaussian": gauss}
