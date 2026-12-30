import numpy as np
import pytest
import torch
from lighttuning import correct, train
from lighttuning.networks import ResEncL
from lighttuning.ways import Tuned

torch.set_num_threads(min(8, torch.get_num_threads()))


def test_tuning_on_starts_from_the_offset():
    x = np.random.default_rng(0).normal(size=(4, 64, 64, 64)).astype(np.float16)
    model = Tuned("cnn_norm_and_bias")
    before = train.predict(model, x)
    correct.tune_on(model, x, np.full(4, 12.0), years=3.0, rate=0.0, head_rate=0.0, passes=1)
    assert np.allclose(train.predict(model, x), before + 3, atol=1e-3)


def test_the_expected_error_is_that_of_a_normal_shift():
    rng = np.random.default_rng(5)
    for shift, spread in ((0.0, 1.2), (0.3, 1.2), (2.0, 1.2)):
        d = rng.normal(shift, spread, size=(20000, 40))
        assert correct.expected_error(shift, spread) == pytest.approx(np.abs(d).mean(), abs=0.01)
        assert correct.expected_error(shift, spread, 10) == pytest.approx(np.abs(d[:, 10:] - d[:, :10].mean(1, keepdims=True)).mean(), abs=0.01)
    for labelled in (3, 5, 10, 20):                                                             # to first order it pays beyond spread / sqrt(k)
        gain = [correct.expected_error(z, 1.0) - correct.expected_error(z, 1.0, labelled) for z in (0.8 / labelled**0.5, 1.2 / labelled**0.5)]
        assert gain[0] < 0 < gain[1]


def test_the_offset_is_used_only_where_it_is_clear():
    rng = np.random.default_rng(6)
    truth = np.full(10, 9.0)
    used = [np.mean([correct.pays(truth, truth - shift + rng.normal(0, 1.2, 10)) for _ in range(2000)]) for shift in (0.0, 2.0)]
    assert used[0] < 0.1 and used[1] > 0.98


def test_rate_from_other_sites():
    errors = np.array([[1.0, 9.0], [1.0, 5.0], [8.0, 2.0]])
    assert correct.rate_from_other_sites(errors).tolist() == [9.0, 1.0, 8.0]  # the best rate of a site itself never decides


def test_matching_undoes_a_change_of_contrast():
    rng = np.random.default_rng(1)
    first = rng.gamma(2.0, size=(24, 24, 24))
    other = np.where(first > 2, 2 + 0.4 * (first - 2), first)
    a, b = ((v - v.mean()) / v.std() for v in (first, other))
    marks = correct.landmarks(a)
    matched = correct.match(b, correct.landmarks(b), marks).astype(float)
    assert np.abs(matched - a).mean() < 0.3 * np.abs(b - a).mean()
    assert np.allclose(correct.match(a, marks, marks).astype(float), a, atol=5e-3)


def test_every_site_counts_alike_in_the_standard():
    marks = np.concatenate([np.zeros((9, 11)), np.ones((1, 11))])
    assert np.allclose(correct.standard(marks, np.array(["A"] * 9 + ["B"])), 0.5)


def test_without_labels():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(8, 64, 64, 64)).astype(np.float16), rng.uniform(6, 18, 8)
    encoder, sites = ResEncL(), np.repeat(["A", "B"], 4)
    start = {k: v.clone() for k, v in encoder.state_dict().items()}
    course = correct.without_labels(encoder, x, sites, y, "B", passes=1)
    moved = {k for k, v in encoder.state_dict().items() if not torch.equal(v, start[k])}
    assert [c["passes"] for c in course] == [0, 1]
    assert moved and all(k.endswith((".bias", "norm.weight")) for k in moved)
