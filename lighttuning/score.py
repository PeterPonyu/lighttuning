"""Errors by site, bootstrap intervals over scans and seeds, the offset from ten scans, and t intervals over sites.

`errors` holds one row per trained model of a way (its seeds) and one column per scan; `sites` names the site of each scan.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def by_site(errors: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Mean error of every model at every site (sites in alphabetical order)."""
    return np.stack([np.atleast_2d(errors)[:, sites == s].mean(axis=1) for s in sorted(set(sites))], axis=1)


@dataclass
class Estimate:
    """A value with the values that it takes when scans and seeds are drawn again."""

    value: float
    draws: np.ndarray

    def __sub__(self, other: Estimate) -> Estimate:
        return Estimate(self.value - other.value, self.draws - other.draws)

    def __truediv__(self, other: Estimate) -> Estimate:
        return Estimate(self.value / other.value, self.draws / other.draws)

    @property
    def interval(self) -> tuple[float, float]:
        low, high = np.percentile(self.draws, [2.5, 97.5])
        return float(low), float(high)

    @property
    def clear(self) -> bool:
        """The 95% interval excludes zero."""
        return self.interval[0] > 0 or self.interval[1] < 0


def estimates(errors: dict[str, np.ndarray], sites: np.ndarray, draws: int = 10000, seed: int = 0) -> dict[str, Estimate]:
    """The error of every way, averaged within sites, then over sites and seeds.

    Scans are drawn within sites, the same ones for all ways, so that their estimates can be subtracted. The seeds of each way are drawn as well.
    """
    rng, means = np.random.default_rng(seed), {way: 0.0 for way in errors}
    names = sorted(set(sites))
    for s in names:
        at = np.flatnonzero(sites == s)
        times = rng.multinomial(len(at), np.full(len(at), 1 / len(at)), size=draws).T.astype(np.float32)  # how often each scan is drawn
        for way, e in errors.items():
            means[way] = means[way] + e[:, at].astype(np.float32) @ times / len(at) / len(names)
    out = {}
    for way, e in errors.items():
        pick = rng.integers(0, len(e), size=(len(e), draws))
        out[way] = Estimate(float(by_site(e, sites).mean()), np.take_along_axis(means[way], pick, axis=0).mean(axis=0))
    return out


def recovered(light: Estimate, full: Estimate, frozen: Estimate) -> Estimate:
    """The gain of light tuning over frozen features as a share of the gain of full tuning."""
    return (frozen - light) / (frozen - full)


def t_interval(values: np.ndarray) -> tuple[float, float, float]:
    """Mean over sites with its 95% t interval."""
    v = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(v.mean() - half), float(v.mean() + half)


def after_ten_scans(y: np.ndarray, prediction: np.ndarray, sites: np.ndarray, labelled: int = 10, fewest: int = 20, draws: int = 20, seed: int = 42) -> dict[str, tuple[float, float]]:
    """For each site with at least `fewest` scans, the error as trained and after one offset, both on the scans outside the labelled ones.

    The offset is the mean residual on `labelled` random scans. The same scans are drawn for every way. With a prediction of zero, the second
    error is that of the mean age of the labelled scans.
    """
    rng, out = np.random.default_rng(seed), {}
    for s in sorted(set(sites)):
        at, pairs = np.flatnonzero(sites == s), []
        if len(at) < fewest:
            continue
        for _ in range(draws):
            order = rng.permutation(at)
            known, rest = order[:labelled], order[labelled:]
            residual = prediction[rest] - y[rest]
            pairs.append((np.abs(residual).mean(), np.abs(residual + (y[known] - prediction[known]).mean()).mean()))
        out[s] = tuple(float(v) for v in np.mean(pairs, axis=0))
    return out


def rank_agreement(first, second) -> float:
    """Spearman's correlation between the errors of the ways in two places."""
    return float(stats.spearmanr(first, second)[0])


def auc_by_site(girl: np.ndarray, prediction: np.ndarray, sites: np.ndarray, fewest: int = 5) -> dict[str, float]:
    """Area under the ROC curve at every site with at least `fewest` girls and boys."""
    out = {}
    for s in sorted(set(sites)):
        at = sites == s
        if min(girl[at].sum(), (1 - girl[at]).sum()) >= fewest:
            out[s] = float(roc_auc_score(girl[at], prediction[at]))
    return out
