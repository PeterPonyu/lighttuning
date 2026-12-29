"""Short runs on small made-up cubes, on the processor."""
import numpy as np
import pytest
import torch
from lighttuning import train
from lighttuning.__main__ import main
from lighttuning.networks import SFCN
from lighttuning.search import COUNT, PAIRS, choose
from lighttuning.ways import Head, Tuned

torch.set_num_threads(min(8, torch.get_num_threads()))


def cubes(n=12, size=32, seed=0):
    """Cubes whose mean brightness follows the age."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(6, 18, n).astype(np.float32)
    return (rng.normal(size=(n, size, size, size)) + (y[:, None, None, None] - 12) / 4).astype(np.float16), y


def test_split():
    sites = np.repeat(["A", "B", "C", "D"], 100)
    fit_on, stop, test = train.split(sites, "B")
    assert len(stop) == 45 and len(fit_on) == 255 and set(sites[test]) == {"B"}
    assert not set(fit_on) & set(stop) and "B" not in set(sites[np.r_[fit_on, stop]])
    small, large = set(train.fewer(sites, "B", 50, draw=1)), set(train.fewer(sites, "B", 150, draw=1))
    assert small < large and "B" not in set(sites[list(large)])


def test_equal_steps():
    assert [train.epochs_for(12000, n, 4) for n in (100, 300, 1000)] == [706, 191, 57]


def test_too_few_scans():
    x, y = cubes(6)
    with pytest.raises(ValueError, match="do not fill a batch"):
        train.fit(SFCN(), x, y, np.arange(4), np.arange(4, 6), train.scratch())


def test_only_the_chosen_values_move():
    x, y = cubes(8, size=64)
    model = Tuned("cnn_late_scales")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    train.fit(model, x, y, np.arange(4), np.arange(4, 8), train.Recipe(1e-2, epochs=1))
    moved = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert moved and all(k.startswith("head.") or (k.startswith("encoder.stages.") and int(k.split(".")[2]) >= 3 and k.endswith("norm.weight")) for k in moved)


@pytest.mark.parametrize("target", ["age", "sex"])
def test_transformer(target):
    x, y = cubes(8)
    y = y if target == "age" else (np.arange(8) % 2).astype(np.float32)
    model = Tuned("transformer_lora_rank8", size=32)
    course = train.fit(model, x, y, np.arange(4), np.arange(4, 8), train.Recipe(3e-4, epochs=2), target=target)
    assert len(course.epochs) == 2 and np.isfinite(train.predict(model, x)).all()


def test_the_small_cnn_learns():
    x, y = cubes(48)
    torch.manual_seed(0)
    model = SFCN()
    start = train.error(y[:32], train.predict(model, x, np.arange(32)))
    course = train.fit(model, x, y, np.arange(32), np.arange(32, 48), train.Recipe(5e-3, epochs=15, batch=8, patience=None))
    assert course.best_error < 0.8 * start
    assert [e["epoch"] for e in course.epochs] == [1, 3, 6, 9, 12, 15]


def test_a_head_starts_from_the_ridge_fit():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(80, 20)).astype(np.float32), rng.uniform(6, 18, 80).astype(np.float32)
    head = Head(20)
    train.ridge_start(head, x, y)
    normal = head[0](torch.from_numpy(x)).detach().numpy()
    with torch.no_grad():
        assert np.allclose(head(torch.from_numpy(x)).squeeze(-1).numpy(), train.ridge().fit(normal, y).predict(normal), atol=1e-3)
    _, course = train.fit_head(x, y, np.arange(60), np.arange(60, 80), epochs=3)
    assert course.epochs[0]["epoch"] == 0 and course.best_error <= course.epochs[0]["error"]


def test_the_search_never_uses_the_held_out_site():
    for held_out, pairs in COUNT.items():
        for model, site in pairs:
            assert held_out not in PAIRS[model] and site != held_out and site not in PAIRS[model]
    errors = {rate: {(m, s): 1.0 + abs(rate - best) for pairs in COUNT.values() for m, s in pairs} for rate, best in ((1.0, 2.0), (2.0, 2.0), (3.0, 2.0))}
    assert set(choose(errors).values()) == {2.0}


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    folder = tmp_path_factory.mktemp("made_up")
    main(["example", str(folder / "scans"), "--people", "8"])
    main(["prepare", str(folder / "scans/scans.csv"), str(folder / "study"), "--size", "64"])
    return folder / "study"


SHORT = ["--epochs", "1", "--fewest", "2", "--size", "64", "--device", "cpu"]


def test_from_scans_to_errors(study, capsys):
    main(["train", str(study), "cnn_frozen", *SHORT])
    capsys.readouterr()
    main(["score", str(study)])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and "CUNY" in lines[0] and "[" in lines[1]


def test_train_command_for_one_site(study, capsys):
    main(["train", str(study), "cnn_late_biases", "--rate", "3e-4", "--held-out", "SI", "--seed", "3", *SHORT])
    assert "cnn_late_biases, seed 3, SI held out" in capsys.readouterr().out
    assert [p.name for p in sorted((study / "models/cnn_late_biases").iterdir())] == ["seed3_SI.npz", "seed3_SI.pt"]
