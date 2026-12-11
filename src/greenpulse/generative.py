"""Stage 2: tabular VAE and WGAN-GP for station-day records + evaluation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch import nn

from .data import ALERT_THRESHOLD

torch.set_num_threads(2)

GEN_COLS = ["log_PM2.5", "log_PM10", "log_SO2", "log_NO2", "log_CO", "log_O3", "TEMP", "PRES",
            "DEWP", "log_RAIN", "WSPM", "log_night_noon", "log_pm25_next"]
X_COLS = GEN_COLS[:-1]  # inputs of the alert classifier


def to_gen_space(d: pd.DataFrame) -> pd.DataFrame:
    g = pd.DataFrame(index=d.index)
    for c in ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]:
        g[f"log_{c}"] = np.log1p(d[c])
    for c in ["TEMP", "PRES", "DEWP", "WSPM"]:
        g[c] = d[c]
    g["log_RAIN"] = np.log1p(d["RAIN"])
    g["log_night_noon"] = np.log(d["night_noon_ratio"].clip(lower=0.05))
    g["log_pm25_next"] = np.log1p(d["pm25_next"])
    return g[GEN_COLS]


def postprocess(S: np.ndarray, scaler) -> np.ndarray:
    """Map generated samples back to valid physical ranges (in standardised space).
    Rain has a point mass at 0 and wind speed cannot be negative."""
    raw = scaler.inverse_transform(S)
    j_rain, j_ws = GEN_COLS.index("log_RAIN"), GEN_COLS.index("WSPM")
    raw[:, j_rain] = np.where(raw[:, j_rain] < 0.05, 0.0, raw[:, j_rain])
    raw[:, j_ws] = np.clip(raw[:, j_ws], 0, None)
    return scaler.transform(raw)


def label_from_gen(g: pd.DataFrame | np.ndarray) -> np.ndarray:
    v = g["log_pm25_next"].values if isinstance(g, pd.DataFrame) else g[:, -1]
    return (np.expm1(v) > ALERT_THRESHOLD).astype(int)


# ----------------------------------------------------------------------------- VAE
class VAE(nn.Module):
    def __init__(self, d: int, latent: int = 8, hidden: int = 64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, d))
        self.latent = latent

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def forward(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.dec(z), mu, lv


def train_vae(X: np.ndarray, beta: float = 1.0, latent: int = 8, epochs: int = 60, seed: int = 0,
              lr: float = 1e-3, batch: int = 256):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = VAE(X.shape[1], latent)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    Xt = torch.tensor(X, dtype=torch.float32)
    hist = []
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        rec_sum = kl_sum = 0.0
        for i in range(0, len(X), batch):
            xb = Xt[perm[i:i + batch]]
            xr, mu, lv = m(xb)
            rec = ((xr - xb) ** 2).sum(1).mean()
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp())).sum(1).mean()
            loss = rec + beta * kl
            opt.zero_grad(); loss.backward(); opt.step()
            rec_sum += rec.item() * len(xb); kl_sum += kl.item() * len(xb)
        hist.append({"epoch": ep, "rec": rec_sum / len(X), "kl": kl_sum / len(X)})
    m.eval()
    return m, pd.DataFrame(hist)


@torch.no_grad()
def vae_sample(m: VAE, n: int, seed: int = 0) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, m.latent, generator=g)
    return m.dec(z).numpy().astype(np.float64)


@torch.no_grad()
def vae_stats(m: VAE, X: np.ndarray) -> dict:
    Xt = torch.tensor(X, dtype=torch.float32)
    mu, lv = m.encode(Xt)
    rec = ((m.dec(mu) - Xt) ** 2).sum(1).mean().item()
    kl_dim = (-0.5 * (1 + lv - mu ** 2 - lv.exp())).mean(0).numpy()
    active = int((mu.var(0).numpy() > 0.01).sum())  # "active units" (Burda et al.)
    return {"recon_mse": rec, "kl": float(kl_dim.sum()), "active_units": active}


# ----------------------------------------------------------------------------- WGAN-GP
class Gen(nn.Module):
    def __init__(self, d, z=16, h=128):
        super().__init__()
        self.z = z
        self.net = nn.Sequential(nn.Linear(z, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2),
                                 nn.Linear(h, d))

    def forward(self, z):
        return self.net(z)


class Critic(nn.Module):
    def __init__(self, d, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2),
                                 nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x)


def train_wgan_gp(X: np.ndarray, steps: int = 2000, n_critic: int = 5, gp_lambda: float = 10.0,
                  seed: int = 0, batch: int = 256, lr: float = 2e-4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    G, D = Gen(d), Critic(d)
    oG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    oD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.9))
    Xt = torch.tensor(X, dtype=torch.float32)
    hist = []
    for step in range(steps):
        for _ in range(n_critic):
            real = Xt[rng.integers(0, len(X), batch)]
            fake = G(torch.randn(batch, G.z)).detach()
            eps = torch.rand(batch, 1)
            inter = (eps * real + (1 - eps) * fake).requires_grad_(True)
            grad = torch.autograd.grad(D(inter).sum(), inter, create_graph=True)[0]
            gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()
            w = D(real).mean() - D(fake).mean()
            lossD = -w + gp_lambda * gp
            oD.zero_grad(); lossD.backward(); oD.step()
        lossG = -D(G(torch.randn(batch, G.z))).mean()
        oG.zero_grad(); lossG.backward(); oG.step()
        if step % 50 == 0:
            hist.append({"step": step, "wasserstein_est": w.item(), "gp": gp.item()})
    G.eval()
    return G, pd.DataFrame(hist)


@torch.no_grad()
def gan_sample(G: Gen, n: int, seed: int = 0) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    return G(torch.randn(n, G.z, generator=g)).numpy().astype(np.float64)


# ----------------------------------------------------------------------------- evaluation
def c2st_auc(real: np.ndarray, synth: np.ndarray, seed: int = 0) -> float:
    """Classifier two-sample test: AUC of a classifier separating real from synthetic.
    0.5 = indistinguishable, 1.0 = trivially separable."""
    n = min(len(real), len(synth))
    rng = np.random.default_rng(seed)
    Xc = np.vstack([real[rng.choice(len(real), n, replace=False)], synth[rng.choice(len(synth), n, replace=False)]])
    yc = np.r_[np.zeros(n), np.ones(n)]
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xc, yc):
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(Xc[tr], yc[tr])
        aucs.append(roc_auc_score(yc[te], clf.predict_proba(Xc[te])[:, 1]))
    return float(np.mean(aucs))


def marginal_wasserstein(real: np.ndarray, synth: np.ndarray) -> float:
    return float(np.mean([wasserstein_distance(real[:, j], synth[:, j]) for j in range(real.shape[1])]))


def corr_gap(real: np.ndarray, synth: np.ndarray) -> float:
    return float(np.abs(np.corrcoef(real, rowvar=False) - np.corrcoef(synth, rowvar=False)).mean())


def knn_precision_recall(real: np.ndarray, synth: np.ndarray, k: int = 5, n: int = 3000, seed: int = 0):
    """Improved precision/recall (Kynkäänniemi et al. 2019).
    precision = share of synthetic points inside the real manifold (realism);
    recall    = share of real points inside the synthetic manifold (coverage; low => mode collapse)."""
    rng = np.random.default_rng(seed)
    r = real[rng.choice(len(real), min(n, len(real)), replace=False)]
    s = synth[rng.choice(len(synth), min(n, len(synth)), replace=False)]

    def radii(A):
        return NearestNeighbors(n_neighbors=k + 1).fit(A).kneighbors(A)[0][:, -1]

    rr, rs = radii(r), radii(s)
    d_sr, i_sr = NearestNeighbors(n_neighbors=1).fit(r).kneighbors(s)
    d_rs, i_rs = NearestNeighbors(n_neighbors=1).fit(s).kneighbors(r)
    # a point is inside the other manifold if it falls in the k-NN ball of any of its points;
    # approximated with the nearest neighbour's ball (standard practical shortcut)
    precision = float((d_sr[:, 0] <= rr[i_sr[:, 0]]).mean())
    recall = float((d_rs[:, 0] <= rs[i_rs[:, 0]]).mean())
    return precision, recall


def regime_coverage(real: np.ndarray, synth: np.ndarray, k: int = 3, seed: int = 0):
    """Mode-collapse test: fit K-Means regimes on real data, compare regime shares of synthetic data."""
    km = KMeans(k, n_init=10, random_state=seed).fit(real)
    pr = np.bincount(km.labels_, minlength=k) / len(real)
    ps = np.bincount(km.predict(synth), minlength=k) / len(synth)
    m = (pr + ps) / 2
    js = 0.5 * np.sum(pr * np.log(pr / m)) + 0.5 * np.sum(np.where(ps > 0, ps * np.log(np.where(ps > 0, ps, 1) / m), 0))
    return pr, ps, float(js)


def dcr(train: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Distance to closest record in the training set."""
    return NearestNeighbors(n_neighbors=1).fit(train).kneighbors(query)[0][:, 0]


def alert_clf(seed: int = 0):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=seed)


def eval_alert(clf, X_test: np.ndarray, y_test: np.ndarray, thr: float = 0.5) -> dict:
    p = clf.predict_proba(X_test)[:, 1]
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y_test == 1)).sum()); fn = int(((pred == 0) & (y_test == 1)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    rec = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
    return {"roc_auc": float(roc_auc_score(y_test, p)), "pr_auc": float(average_precision_score(y_test, p)),
            "recall": rec, "precision": prec, "f1": 2 * prec * rec / max(prec + rec, 1e-9)}


def fit_scaler(G: pd.DataFrame) -> StandardScaler:
    return StandardScaler().fit(G.values)
