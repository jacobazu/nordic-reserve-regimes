"""Forecasts of day D's 24 hourly capacity prices, made at 07:15 on D-1 (D-1's prices are known: auctioned on D-2).
Each model takes the history up to D-1 (days x 24 arrays) and returns 24 expected prices.
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoLarsIC, LogisticRegression

warnings.filterwarnings("ignore")


def series(panel, product, area):
    """days x 24 price and demand, Danish dates. hours where nothing was bought are left out (nan)."""
    x = panel[(panel["product"] == product) & (panel.area == area)]
    x = x.groupby(["date", "hour"])[["price", "demand"]].mean().reset_index()   # dst: mean of the double hour
    P = x.pivot(index="date", columns="hour", values="price").reindex(columns=range(24))
    Dm = x.pivot(index="date", columns="hour", values="demand").reindex(columns=range(24))
    idx = pd.date_range(P.index.min(), P.index.max())
    P, Dm = P.reindex(idx), Dm.reindex(idx)
    P = P.mask(Dm <= 0)
    if os.environ.get("NO_LOOKAHEAD"):   # only what is known at 07:15 on D-1: the day before's demand
        Dm = Dm.shift(1)
    return P, Dm


# naive

def n1(P, Dm, d):
    return P.loc[d - pd.Timedelta(days=1)].to_numpy()


def n2(P, Dm, d):
    return P.loc[d - pd.Timedelta(days=7)].to_numpy()


def n3(P, Dm, d):
    return np.nanmean(P.loc[d - pd.Timedelta(days=7):d - pd.Timedelta(days=1)].to_numpy(), axis=0)


# lear: lasso on asinh prices, one model per hour, refit when asked

class Lear:
    def __init__(self, window=365):
        self.window, self.fits = window, None

    def features(self, A, Dm, days):
        rows = []
        for d in days:
            f = [A.loc[d - pd.Timedelta(days=k)].to_numpy() for k in (1, 2, 7)]
            wd = np.eye(7)[d.dayofweek]
            dm = np.nan_to_num(Dm.loc[d].to_numpy() / 100)
            rows.append(np.concatenate(f + [wd, dm]))
        return np.array(rows)

    def fit(self, P, Dm, d):
        A = np.arcsinh(P.ffill())
        days = [t for t in pd.date_range(d - pd.Timedelta(days=self.window), d - pd.Timedelta(days=1))
                if t - pd.Timedelta(days=7) >= A.index[0]]
        X = self.features(A, Dm, days)
        Y = A.loc[days].to_numpy()
        self.mu = np.nan_to_num(np.nanmean(X, 0))
        X = np.where(np.isnan(X), self.mu, X)                 # gaps in the inputs: the window's mean
        self.keep = np.sort(np.unique(X.round(9), axis=1, return_index=True)[1])   # copies of a column break lars
        self.mu, X = self.mu[self.keep], X[:, self.keep]
        self.sd = X.std(0) + 1e-9
        Xs = (X - self.mu) / self.sd
        self.fits, self.resid_var = [], np.zeros(24)
        self.lo, self.hi = np.full(24, -np.inf), np.full(24, np.inf)
        for h in range(24):
            m = ~np.isnan(Y[:, h])
            if m.sum() < Xs.shape[1] + 20:                      # too few days with a price in this hour
                self.fits.append(None)
                continue
            f = LassoLarsIC(criterion="aic").fit(Xs[m], Y[m, h])
            self.fits.append(f)
            self.resid_var[h] = min(np.var(Y[m, h] - f.predict(Xs[m])), 2.0)
            self.lo[h], self.hi[h] = np.nanmin(Y[m, h]), np.nanmax(Y[m, h])

    def z(self, P, Dm, days):
        """asinh forecast for each day, days x 24"""
        A = np.arcsinh(P.ffill())
        x = self.features(A, Dm, days)[:, self.keep]
        x = (np.where(np.isnan(x), self.mu, x) - self.mu) / self.sd
        z = np.column_stack([f.predict(x) if f is not None else np.full(len(days), np.nan) for f in self.fits])
        return np.clip(z, self.lo, self.hi)   # never outside what the window saw

    def predict(self, P, Dm, d):
        z = self.z(P, Dm, [d])[0]
        self.dist = (np.ones((24, 1)), z[:, None], np.sqrt(self.resid_var)[:, None])
        return np.sinh(z) * np.exp(self.resid_var / 2)   # mean, not median, of the back-transform


class LearX(Lear):
    """lear plus the day before's day-ahead prices and spread, and the other areas' prices for the same product"""

    def __init__(self, extra, window=365):
        super().__init__(window)
        self.E = extra

    def features(self, A, Dm, days):
        base = super().features(A, Dm, days)
        e = self.E.reindex([d - pd.Timedelta(days=1) for d in days]).to_numpy()
        return np.column_stack([base, e])


# two-part: chance of a spike x price if spike / if not

class TwoPart:
    def __init__(self, window=365, k=3.0):
        self.window, self.k = window, k

    def spikes(self, P):
        med = P.stack().groupby(level=0).median().rolling(28, min_periods=14).median().shift(1)
        return P.gt(self.k * med, axis=0) & P.notna(), med

    def features(self, S, P, days):
        rows = []
        for d in days:
            y1, y7 = d - pd.Timedelta(days=1), d - pd.Timedelta(days=7)
            s1, s7 = S.loc[y1].to_numpy(float), S.loc[y7].to_numpy(float)
            near = np.convolve(s1, np.ones(3), "same") > 0
            any1 = np.full(24, S.loc[y1].mean())
            rows.append(np.column_stack([s1, s7, near, any1, np.eye(24)]))
        return np.vstack(rows)

    def fit(self, P, Dm, d):
        S, self.med = self.spikes(P)
        days = [t for t in pd.date_range(d - pd.Timedelta(days=self.window), d - pd.Timedelta(days=1))
                if t - pd.Timedelta(days=7) >= P.index[0] + pd.Timedelta(days=28)]
        X, y = self.features(S, P, days), S.loc[days].to_numpy().ravel()
        ok = P.loc[days].notna().to_numpy().ravel()
        self.rate = float(y[ok].mean())
        self.clf = LogisticRegression(max_iter=500).fit(X[ok], y[ok]) if 0 < self.rate < 1 else None
        last = P.loc[d - pd.Timedelta(days=28):d - pd.Timedelta(days=1)]
        s = S.loc[last.index]
        self.m_spike = np.nanmean(np.where(s, last, np.nan))
        self.m_norm = np.nanmean(np.where(~s & last.notna(), last, np.nan), axis=0)

    def predict(self, P, Dm, d):
        S, _ = self.spikes(P.loc[:d - pd.Timedelta(days=1)])
        S = S.reindex(P.index, fill_value=False)
        p = self.clf.predict_proba(self.features(S, P, [d]))[:, 1] if self.clf else np.full(24, self.rate)
        ms = self.m_spike if np.isfinite(self.m_spike) else np.nanmax(self.m_norm) * self.k
        return p * ms + (1 - p) * self.m_norm


# regime switching on asinh hourly prices: 2 states (normal, spike), each with its own level and variance, one
# hour-of-day shape. switching chances fixed (r1) or moved by inputs known at 07:15 (r2, as Diebold, Lee and
# Weinbach 1994). fitted by em.

def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class Regime:
    FLOOR = 0.02   # smallest variance, keeps a state from collapsing onto repeated prices

    def __init__(self, window=365, tvtp=False, iters=60):
        self.window, self.tvtp, self.iters = window, tvtp, iters

    def base(self, P, end):
        """each hour's median over the 28 days up to `end`, asinh"""
        A = np.arcsinh(P.loc[end - pd.Timedelta(days=27):end].clip(lower=0))
        return np.nan_to_num(np.nanmedian(A.to_numpy(), axis=0))

    def data(self, P, Dm, start, end):
        A = np.arcsinh(P.loc[start - pd.Timedelta(days=28):end].clip(lower=0).ffill().bfill())
        A = A.T.fillna(A.mean(1)).T.fillna(0)   # an hour with no price at all in the window: the day's mean
        M = A.rolling(28, min_periods=7).median().shift(1)               # known the day before
        A, M = A.loc[start:end], M.loc[start:end].fillna(A.loc[start:end].median())
        y = (A - M).to_numpy().ravel()                                    # distance from the usual level
        h = np.tile(np.arange(24), len(A))
        lvl = A.mean(1).shift(1).bfill().to_numpy().repeat(24)          # day before's mean level
        dem = pd.Series(Dm.loc[start:end].to_numpy().ravel()).ffill().bfill().fillna(0).to_numpy()   # known ahead
        return y, h, np.column_stack([dem, lvl])

    def z(self, X):
        return np.column_stack([np.ones(len(X)), (X - self.xmu) / self.xsd])

    def trans(self, Z):
        """t x 2 x 2, T[t, i, j] = P(s_t = i | s_t-1 = j)"""
        if not self.tvtp:
            return np.broadcast_to(self.P, (len(Z), 2, 2))
        p0 = np.column_stack([_sig(Z @ self.g[j]) for j in range(2)])    # P(s_t = 0 | s_t-1 = j)
        return np.stack([np.stack([p0[:, 0], p0[:, 1]], 1), np.stack([1 - p0[:, 0], 1 - p0[:, 1]], 1)], 1)

    def dens(self, y, h):
        m = self.a[None, :] + self.b[h][:, None]
        return np.exp(-(y[:, None] - m) ** 2 / (2 * self.s2)) / np.sqrt(2 * np.pi * self.s2) + 1e-300

    def filt(self, y, h, Z):
        T, f = self.trans(Z), self.dens(y, h)
        pi, out, pred = np.array([.5, .5]), np.zeros((len(y), 2)), np.zeros((len(y), 2))
        for t in range(len(y)):
            pr = T[t] @ pi if t else pi
            pred[t] = pr
            q = pr * f[t]
            pi = q / q.sum()
            out[t] = pi
        return out, pred, T

    def fit(self, P, Dm, d):
        start = max(P.index[0] + pd.Timedelta(days=1), d - pd.Timedelta(days=self.window))
        y, h, X = self.data(P, Dm, start, d - pd.Timedelta(days=1))
        self.xmu, self.xsd = X.mean(0), X.std(0) + 1e-9
        Z = self.z(X)
        hi = y > np.quantile(y, .8)
        g = np.column_stack([~hi, hi]).astype(float)
        self.b = np.array([y[h == k].mean() for k in range(24)]) - y.mean()
        self.P = np.array([[.95, .2], [.05, .8]])
        self.g = np.array([[3.0, 0, 0], [-1.4, 0, 0]])
        for it in range(self.iters):
            # m-step for levels, shape, variances
            r = y - self.b[h]
            self.a = (g * r[:, None]).sum(0) / g.sum(0)
            res = y[:, None] - self.a[None, :]
            self.b = np.array([(g[h == k] * res[h == k]).sum() / g[h == k].sum() for k in range(24)])
            self.b -= self.b.mean()
            e = (y[:, None] - self.a[None, :] - self.b[h][:, None]) ** 2
            self.s2 = np.maximum((g * e).sum(0) / g.sum(0), self.FLOOR)
            # m-step for the switching chances (from the second round, once there is an e-step)
            if it == 0:
                pass
            elif self.tvtp:
                for j in range(2):
                    w0, w1 = xi[:, 0, j], xi[:, 1, j]
                    Zt = Z[1:]
                    lr = LogisticRegression(C=10, max_iter=300).fit(
                        np.vstack([Zt, Zt])[:, 1:], np.r_[np.ones(len(Zt)), np.zeros(len(Zt))],
                        sample_weight=np.r_[w0, w1] + 1e-12)
                    self.g[j] = np.r_[lr.intercept_, lr.coef_[0]]
            else:
                self.P = xi.sum(0) / xi.sum(0).sum(0, keepdims=True)
            # e-step
            filt, pred, T = self.filt(y, h, Z)
            sm = np.zeros_like(filt); sm[-1] = filt[-1]
            xi = np.zeros((len(y) - 1, 2, 2))
            for t in range(len(y) - 2, -1, -1):
                ratio = sm[t + 1] / np.maximum(pred[t + 1], 1e-300)
                joint = T[t + 1] * filt[t][None, :] * ratio[:, None]   # [i, j] = P(s_t+1 = i, s_t = j)
                xi[t] = joint
                sm[t] = joint.sum(0)
            g = sm
        # state 1 is the spike state
        if self.a[0] > self.a[1]:
            self.a, self.s2 = self.a[::-1], self.s2[::-1]
            if self.tvtp:
                self.g = -self.g[::-1]
            else:
                self.P = self.P[::-1, ::-1]
        self.fit_day = d

    def predict(self, P, Dm, d):
        start = max(P.index[0] + pd.Timedelta(days=1), d - pd.Timedelta(days=60))
        y, h, X = self.data(P, Dm, start, d - pd.Timedelta(days=1))
        filt, _, _ = self.filt(y, h, self.z(X))
        pi = filt[-1]
        base = self.base(P, d - pd.Timedelta(days=1))
        A1 = np.nan_to_num(np.arcsinh(P.loc[d - pd.Timedelta(days=1)].clip(lower=0)).mean())
        dem = Dm.loc[d].to_numpy() if d in Dm.index else np.full(24, np.nan)
        dem = np.where(np.isnan(dem), np.nan_to_num(np.nanmean(Dm.loc[d - pd.Timedelta(days=1)])), dem)
        T = self.trans(self.z(np.column_stack([dem, np.full(24, A1)])))
        out, self.spike_chance = np.zeros(24), np.zeros(24)
        W, M = np.zeros((24, 2)), np.zeros((24, 2))
        for k in range(24):
            pi = T[k] @ pi
            mu = base[k] + self.a + self.b[k]
            out[k] = float(pi @ (np.sinh(mu) * np.exp(self.s2 / 2)))
            self.spike_chance[k] = pi[1]
            W[k], M[k] = pi, mu
        self.dist = (W, M, np.tile(np.sqrt(self.s2), (24, 1)))
        return out


# markov switching with k states and fixed switching chances on one hourly series. a missing hour tells nothing.

class MS:
    FLOOR = 0.02

    def __init__(self, k=2, shape=False, iters=60):
        self.k, self.shape, self.iters = k, shape, iters

    def dens(self, y, h):
        m = self.a[None, :] + self.b[h][:, None]
        f = np.exp(-(y[:, None] - m) ** 2 / (2 * self.s2)) / np.sqrt(2 * np.pi * self.s2) + 1e-300
        return np.where(np.isnan(y)[:, None], 1.0, f)

    def filt(self, y, h):
        f, K = self.dens(y, h), self.k
        pi, out, pred = np.full(K, 1 / K), np.zeros((len(y), K)), np.zeros((len(y), K))
        for t in range(len(y)):
            pr = self.P @ pi if t else pi
            pred[t] = pr
            q = pr * f[t]
            pi = q / q.sum()
            out[t] = pi
        return out, pred

    def fit(self, y, h):
        ok = ~np.isnan(y)
        yz = np.where(ok, y, 0.0)
        cuts = np.quantile(y[ok], [.8] if self.k == 2 else [.6, .9])
        g = np.eye(self.k)[np.searchsorted(cuts, yz)] * ok[:, None]
        self.b = np.zeros(24)
        self.P = np.full((self.k, self.k), .1 / (self.k - 1)) + np.eye(self.k) * (.9 - .1 / (self.k - 1))
        for it in range(self.iters):
            w = g * ok[:, None]
            self.a = (w * (yz - self.b[h])[:, None]).sum(0) / np.maximum(w.sum(0), 1e-9)
            if self.shape:
                res = yz[:, None] - self.a[None, :]
                self.b = np.array([(w[h == j] * res[h == j]).sum() / max(w[h == j].sum(), 1e-9) for j in range(24)])
                self.b -= self.b.mean()
            e = (yz[:, None] - self.a[None, :] - self.b[h][:, None]) ** 2
            self.s2 = np.maximum((w * e).sum(0) / np.maximum(w.sum(0), 1e-9), self.FLOOR)
            if it:
                self.P = xi.sum(0) / xi.sum(0).sum(0, keepdims=True)
            filt, pred = self.filt(y, h)
            sm = np.zeros_like(filt); sm[-1] = filt[-1]
            xi = np.zeros((len(y) - 1, self.k, self.k))
            for t in range(len(y) - 2, -1, -1):
                ratio = sm[t + 1] / np.maximum(pred[t + 1], 1e-300)
                xi[t] = self.P * filt[t][None, :] * ratio[:, None]
                sm[t] = xi[t].sum(0)
            g = sm
        o = np.argsort(self.a)   # lowest level first, last state is the spike state
        self.a, self.s2, self.P = self.a[o], self.s2[o], self.P[np.ix_(o, o)]

    def ahead(self, y, h, n=24):
        """state chances for the next n hours after the series ends"""
        pi, W = self.filt(y, h)[0][-1], np.zeros((n, self.k))
        for t in range(n):
            pi = self.P @ pi
            W[t] = pi
        return W


class Regime3(Regime):
    """three states (calm, elevated, spike) on the distance from each hour's 28-day median"""

    def fit(self, P, Dm, d):
        start = max(P.index[0] + pd.Timedelta(days=1), d - pd.Timedelta(days=self.window))
        y, h, _ = self.data(P, Dm, start, d - pd.Timedelta(days=1))
        self.ms = MS(3, shape=True, iters=self.iters)
        self.ms.fit(y, h)

    def predict(self, P, Dm, d):
        start = max(P.index[0] + pd.Timedelta(days=1), d - pd.Timedelta(days=60))
        y, h, _ = self.data(P, Dm, start, d - pd.Timedelta(days=1))
        W = self.ms.ahead(y, h)
        M = self.base(P, d - pd.Timedelta(days=1))[:, None] + self.ms.a[None, :] + self.ms.b[:, None]
        S = np.tile(np.sqrt(self.ms.s2), (24, 1))
        self.dist, self.spike_chance = (W, M, S), W[:, -1]
        return (W * np.sinh(M) * np.exp(S ** 2 / 2)).sum(1)


class LearRegime:
    """lear for the level, two states (calm, stressed) on lear's errors for the offset and the spread"""

    def __init__(self, window=365, iters=60):
        self.lear, self.window, self.iters = Lear(window), window, iters

    def errors(self, P, Dm, days):
        e = np.arcsinh(P.loc[days].clip(lower=0).to_numpy()) - self.lear.z(P, Dm, days)
        return e.ravel(), np.tile(np.arange(24), len(days))

    def fit(self, P, Dm, d):
        self.lear.fit(P, Dm, d)
        days = [t for t in pd.date_range(d - pd.Timedelta(days=self.window), d - pd.Timedelta(days=1))
                if t - pd.Timedelta(days=7) >= P.index[0]]
        self.ms = MS(2, shape=False, iters=self.iters)
        self.ms.fit(*self.errors(P, Dm, days))

    def predict(self, P, Dm, d):
        days = [t for t in pd.date_range(d - pd.Timedelta(days=60), d - pd.Timedelta(days=1))
                if t - pd.Timedelta(days=7) >= P.index[0]]
        W = self.ms.ahead(*self.errors(P, Dm, days))
        z = self.lear.z(P, Dm, [d])[0]
        M = z[:, None] + self.ms.a[None, :]
        S = np.tile(np.sqrt(np.minimum(self.ms.s2, 2.0)), (24, 1))
        self.dist, self.spike_chance = (W, M, S), W[:, -1]
        return (W * np.sinh(M) * np.exp(S ** 2 / 2)).sum(1)


QS = np.round(np.arange(.05, .96, .05), 2)


def mix_q(dist, qs=QS):
    """quantiles in price units of a normal mixture in asinh units: 24 x len(qs)"""
    from scipy.stats import norm
    W, M, S = dist
    lo = np.nanmin(M - 8 * S, 1)[:, None] * np.ones((1, len(qs)))
    hi = np.nanmax(M + 8 * S, 1)[:, None] * np.ones((1, len(qs)))
    for _ in range(50):
        x = (lo + hi) / 2
        c = (W[:, None, :] * norm.cdf((x[:, :, None] - M[:, None, :]) / S[:, None, :])).sum(2)
        lo, hi = np.where(c < qs, x, lo), np.where(c < qs, hi, x)
    return np.sinh((lo + hi) / 2)
