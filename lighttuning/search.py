"""The learning rate of the pretrained part, chosen for each held-out site without a scan of that site.

At each rate, four models are trained on two of the four sites each. A model that never saw the held-out site is scored at a site that
was left out of its training as well and is not the held-out one. The rate with the lowest mean error is taken.
"""
from __future__ import annotations

import numpy as np

SITES = ("CBIC", "CUNY", "RU", "SI")
PAIRS = {"M1": ("RU", "CUNY"), "M2": ("CBIC", "CUNY"), "M3": ("SI", "CUNY"), "M4": ("CBIC", "RU")}
SCORED = {"M1": ("SI", "CBIC"), "M2": ("SI", "RU"), "M3": ("RU", "CBIC"), "M4": ("SI",)}  # sites at which each model is scored
COUNT = {"CBIC": (("M1", "SI"), ("M3", "RU")), "RU": (("M2", "SI"), ("M3", "CBIC")), "SI": (("M1", "CBIC"), ("M2", "RU")), "CUNY": (("M4", "SI"),)}


def score(errors: dict[tuple[str, str], float]) -> dict[str, float]:
    """`errors[model, site]` of one rate, turned into one number per held-out site."""
    return {held_out: float(np.mean([errors[pair] for pair in pairs])) for held_out, pairs in COUNT.items()}


def choose(errors: dict[float, dict[tuple[str, str], float]]) -> dict[str, float]:
    """The best of the rates for each held-out site; the lower one if two are equal."""
    scores = {rate: score(e) for rate, e in sorted(errors.items())}
    return {site: min(scores, key=lambda rate: scores[rate][site]) for site in COUNT}
