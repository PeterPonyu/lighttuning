import numpy as np
import pytest
from lighttuning import score

SITES = np.repeat(["A", "B", "C"], [40, 80, 200])


def test_sites_count_alike():
    errors = np.concatenate([np.full(40, 1.0), np.full(80, 2.0), np.full(200, 6.0)])[None]
    assert score.by_site(errors, SITES).tolist() == [[1.0, 2.0, 6.0]]
    assert score.estimates({"a": errors}, SITES, draws=50)["a"].value == 3.0


def test_differences_use_the_same_scans():
    rng = np.random.default_rng(0)
    shared = rng.gamma(2, size=(1, 320))
    errors = dict(frozen=shared.repeat(3, 0) + 0.4, light=shared.repeat(3, 0) + 0.1, full=shared.repeat(5, 0))
    e = score.estimates(errors, SITES, draws=2000)
    gap = e["light"] - e["full"]
    assert gap.value == pytest.approx(0.1) and gap.interval == pytest.approx((0.1, 0.1), abs=1e-4)  # each error is uncertain, their difference is not
    assert e["light"].interval[1] - e["light"].interval[0] > 0.2
    share = score.recovered(e["light"], e["full"], e["frozen"])
    assert share.value == pytest.approx(0.75) and gap.clear


def test_seeds_widen_the_interval():
    rng = np.random.default_rng(0)
    scans = rng.gamma(2, size=(1, 320))
    same, spread = scans.repeat(3, 0), scans + np.array([[-0.3], [0.0], [0.3]])
    e = score.estimates(dict(same=same, spread=spread), SITES, draws=4000)
    assert np.ptp(e["spread"].interval) > 1.1 * np.ptp(e["same"].interval)


def test_interval_covers():
    """About 95% of the intervals over sites hold the truth."""
    rng = np.random.default_rng(3)
    held = [low < 0 < high for _, low, high in (score.t_interval(rng.normal(size=23)) for _ in range(2000))]
    assert 0.935 < np.mean(held) < 0.965


def test_offset():
    rng = np.random.default_rng(4)
    y, sites = rng.uniform(6, 18, 300), np.repeat(["A", "B", "C"], [15, 85, 200])
    shift = {"A": 0.0, "B": -2.0, "C": 1.0}
    prediction = y + np.array([shift[s] for s in sites]) + rng.normal(0, 0.5, 300)
    out = score.after_ten_scans(y, prediction, sites)
    assert sorted(out) == ["B", "C"]  # A has fewer than 20 scans
    assert out["B"][0] == pytest.approx(2.0, abs=0.15) and out["B"][1] < 0.55
    nothing = score.after_ten_scans(y, np.zeros(300), sites)
    assert nothing["B"][1] == pytest.approx(3.0, abs=0.6)  # the mean age of the ten scans


def test_sex_by_site():
    girl, sites = np.r_[np.tile([0, 1], 10), [1] * 3 + [0] * 20], np.repeat(["A", "B"], [20, 23])
    assert score.auc_by_site(girl, girl.astype(float), sites) == {"A": 1.0}  # B has three girls
