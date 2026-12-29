"""python -m lighttuning COMMAND ...; every command explains itself with --help."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import made_up, score, search, train
from .inputs import CUBE, SMALL_CNN_BOX, UnusableScan, crop, head_centre, head_mask, load_scan
from .networks import SFCN
from .ways import WAYS, Tuned

SMALL = "sfcn"


class Study:
    """A folder made by `prepare`: scans.csv, sorted by name, and the crops."""

    def __init__(self, folder, way: str) -> None:
        self.folder = Path(folder)
        self.table = pd.read_csv(self.folder / "scans.csv", dtype={"scan": str, "site": str}).sort_values("scan", ignore_index=True)
        self.sites = self.table["site"].to_numpy(dtype=str)
        self.crops = np.stack([np.load(self.folder / ("boxes" if way == SMALL else "crops") / f"{name}.npy") for name in self.table["scan"]])

    def labels(self, target: str) -> np.ndarray:
        return self.table["age" if target == "age" else "girl"].to_numpy(dtype=np.float32)


def build(way: str, weights, seed: int, size: int, device: str) -> torch.nn.Module:
    torch.manual_seed(seed)
    if way == SMALL:
        return SFCN().to(device)
    return Tuned(way, weights, **(dict(size=size) if way.startswith("transformer") else {})).to(device)


def kept(model: torch.nn.Module) -> dict:
    """What has to be saved of a tuned model: its trained values and its head."""
    trained = {k for k, p in model.named_parameters() if p.requires_grad} | {k for k, _ in model.named_buffers()}
    return {k: v.cpu() for k, v in model.state_dict().items() if k in trained or k.startswith("head.")}


def rates_of(way: str):
    rates = WAYS[way][1]
    return (rates, way) if not isinstance(rates, str) else (WAYS[rates][1], rates)


def cmd_example(a) -> None:
    print("wrote", made_up.study(Path(a.folder), people=a.people, seed=a.seed))


def cmd_prepare(a) -> None:
    table, out, good = pd.read_csv(a.table, dtype={"scan": str, "site": str}), Path(a.study), []
    folders = {"crops": tuple(a.size or n for n in CUBE), "boxes": SMALL_CNN_BOX}
    for name in folders:
        (out / name).mkdir(parents=True, exist_ok=True)
    for row in table.itertuples():
        try:
            volume = load_scan(row.path)
            centre = head_centre(head_mask(volume))
            for name, shape in folders.items():
                np.save(out / name / f"{row.scan}.npy", crop(volume, centre, shape))
            good.append(row.Index)
        except UnusableScan as problem:
            print(f"left out {row.scan}: {problem}")
    table.loc[good].drop(columns="path").to_csv(out / "scans.csv", index=False)
    print(f"{len(good)} of {len(table)} scans in {out}")


def cmd_search(a) -> None:
    rates, owner = rates_of(a.way)
    if rates is None:
        raise SystemExit("frozen networks need no search")
    if owner != a.way:
        raise SystemExit(f"{a.way} takes the rates of {owner}; search those")
    study = Study(a.study, a.way)
    y, record, errors = study.labels(a.target), study.folder / f"search_{a.way}.json", {}
    done = json.loads(record.read_text()) if record.exists() else {}  # a stopped search goes on with the next model
    for rate in rates:
        errors[rate] = {}
        for name, pair in search.PAIRS.items():
            if f"{rate:g} {name}" in done:
                errors[rate] |= {(name, site): e for site, e in done[f"{rate:g} {name}"].items()}
                continue
            fit_on, stop, _ = train.split(study.sites, "", pair, a.fewest)
            model = build(a.way, a.weights, 0, a.size, a.device)
            train.fit(model, study.crops, y, fit_on, stop, train.Recipe(rate, epochs=a.epochs), target=a.target)
            for site in search.SCORED[name]:
                there = np.flatnonzero(study.sites == site)
                errors[rate][name, site] = train.error(y[there], train.predict(model, study.crops, there), a.target)
            done[f"{rate:g} {name}"] = {s: errors[rate][name, s] for s in search.SCORED[name]}
            record.write_text(json.dumps(done, indent=1) + "\n")
            print(f"rate {rate:g}, {name}:", {s: round(e, 3) for s, e in done[f"{rate:g} {name}"].items()}, flush=True)
    chosen = search.choose(errors)
    (study.folder / f"rates_{a.way}.json").write_text(json.dumps(chosen, indent=1) + "\n")
    print("chosen:", chosen)


def cmd_train(a) -> None:
    study, out = Study(a.study, a.way), Path(a.study) / "models" / a.way
    out.mkdir(parents=True, exist_ok=True)
    y, frozen, scan_features = study.labels(a.target), a.way.endswith("frozen"), None
    if frozen:
        scan_features = train.features(build(a.way, a.weights, a.seed, a.size, a.device).encoder, study.crops)
    for site in [a.held_out] if a.held_out else sorted(set(study.sites)):
        fit_on, stop, test = train.split(study.sites, site, fewest=a.fewest)
        if frozen and a.target == "sex":
            prediction = train.sex_from_features(scan_features, y, np.flatnonzero(study.sites != site)).decision_function(scan_features[test])
        elif frozen:
            head, _ = train.fit_head(scan_features, y, fit_on, stop, a.seed, a.epochs)
            with torch.no_grad():
                prediction = head(torch.from_numpy(scan_features[test])).squeeze(-1).numpy()
        else:
            model = build(a.way, a.weights, a.seed, a.size, a.device)
            if a.way == SMALL:
                recipe = train.scratch(a.rate or 1.4e-3, a.epochs)
            else:
                rate = a.rate or json.loads((study.folder / f"rates_{rates_of(a.way)[1]}.json").read_text())[site]
                recipe = train.Recipe(rate, epochs=a.epochs)
            train.fit(model, study.crops, y, fit_on, stop, recipe, a.seed, a.target)
            prediction = train.predict(model, study.crops, test)
            torch.save(kept(model), out / f"seed{a.seed}_{site}.pt")
        np.savez(out / f"seed{a.seed}_{site}.npz", scan=study.table["scan"].to_numpy(dtype=str)[test], prediction=prediction)
        print(f"{a.way}, seed {a.seed}, {site} held out: {train.error(y[test], prediction, a.target):.3f}", flush=True)


def cmd_score(a) -> None:
    table = pd.read_csv(Path(a.study) / "scans.csv", dtype={"scan": str, "site": str}).sort_values("scan", ignore_index=True)
    sites, y, errors = table["site"].to_numpy(dtype=str), table["age"].to_numpy(float), {}
    for way in sorted(p.name for p in (Path(a.study) / "models").iterdir()):
        rows = []
        for seed in sorted({p.stem.split("_")[0] for p in (Path(a.study) / "models" / way).glob("*.npz")}):
            files = [np.load(p) for p in sorted((Path(a.study) / "models" / way).glob(seed + "_*.npz"))]
            found = pd.concat([pd.Series(f["prediction"], index=f["scan"]) for f in files])
            rows.append(np.abs(found.reindex(table["scan"]).to_numpy(float) - y))
        errors[way] = np.stack(rows)
        if np.isnan(errors[way]).any():
            raise SystemExit(f"{way}: some scans have no prediction; train every held-out site first")
    print("way".ljust(28), *(s.rjust(7) for s in sorted(set(sites))), "   mean [95% interval], years")
    for way, e in score.estimates(errors, sites).items():
        print(way.ljust(28), *(f"{v:7.3f}" for v in score.by_site(errors[way], sites).mean(axis=0)), "   {:.3f} [{:.3f}, {:.3f}]".format(e.value, *e.interval))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="lighttuning", description="Tune pretrained 3D brain-MRI networks and score them at held-out sites.")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    def command(name, run, words):
        c = commands.add_parser(name, help=words, description=words)
        c.set_defaults(run=run)
        return c

    c = command("example", cmd_example, "Write made-up scans and their table.")
    c.add_argument("folder")
    c.add_argument("--people", type=int, default=48)
    c.add_argument("--seed", type=int, default=0)
    c = command("prepare", cmd_prepare, "Turn the scans of a table (columns scan, site, age, path; for sex also girl, 0 or 1) into crops.")
    c.add_argument("table")
    c.add_argument("study", help="new folder for the crops and the results")
    c.add_argument("--size", type=int, help="edge of the cube in voxels, a multiple of 32, at least 64 (160 for the released weights)")
    for name, run, words in (("search", cmd_search, "Choose the learning rate of a way for each held-out site."), ("train", cmd_train, "Train a way with each site held out in turn.")):
        c = command(name, run, words)
        c.add_argument("study")
        c.add_argument("way", choices=[*WAYS, SMALL] if name == "train" else list(WAYS))
        c.add_argument("--weights", help="released file of the network; without it, the network starts at random")
        c.add_argument("--target", choices=("age", "sex"), default="age")
        c.add_argument("--epochs", type=int, default=30, help="30 for tuning, 320 for the SFCN")
        c.add_argument("--fewest", type=int, default=30, help="smallest number of scans that choose the epoch")
        c.add_argument("--size", type=int, default=160)
        c.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name == "train":
            c.add_argument("--seed", type=int, default=0)
            c.add_argument("--held-out", help="one site; all in turn if left out")
            c.add_argument("--rate", type=float, help="learning rate; if left out, the one found by `search` (SFCN: 0.0014)")
    c = command("score", cmd_score, "Errors of all trained ways at every held-out site, with 95% intervals (age).")
    c.add_argument("study")
    a = parser.parse_args(argv)
    torch.set_float32_matmul_precision("high")
    a.run(a)


if __name__ == "__main__":
    main()
