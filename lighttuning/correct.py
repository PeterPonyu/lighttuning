"""What can be done at a site of another study: an offset or further tuning with a few labelled scans, and two ways without labels."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .inputs import vary
from .train import DECAY, features, load, precision, ridge
from .ways import Tuned, scales_and_biases

# rates of the pretrained part tried in tuning on ten scans, and the rate of the head, chosen at the sites of the training study
TEN_SCANS = {
    "cnn_norm_and_bias": ((1e-5, 3e-5, 1e-4), 3e-4),
    "cnn_full": ((3e-7, 1e-6, 3e-6), 3e-6),
    "transformer_lora_rank8": ((1e-5, 3e-5, 1e-4), 3e-5),
    "transformer_full": ((3e-7, 1e-6, 3e-6), 3e-6),
}
PERCENTILES = (1, *range(10, 100, 10), 99)


def offset(y: np.ndarray, prediction: np.ndarray) -> float:
    """Years to add to the predictions of a site: the mean residual on its labelled scans."""
    return float(np.mean(y - prediction))


def expected_error(shift: float, spread: float, labelled: int = 0) -> float:
    """Mean absolute error at a site whose errors are normal with mean `shift` and standard deviation `spread`: as trained, or with an offset from `labelled` scans."""
    if labelled:
        return spread * math.sqrt(2 / math.pi * (1 + 1 / labelled))
    return spread * math.sqrt(2 / math.pi) * math.exp(-0.5 * (shift / spread) ** 2) + abs(shift) * math.erf(abs(shift) / (spread * math.sqrt(2)))


def pays(y: np.ndarray, prediction: np.ndarray) -> bool:
    """Whether to use the offset, decided from the labelled scans alone: it has to exceed twice its standard error."""
    d = np.asarray(y, dtype=float) - prediction
    return bool(abs(d.mean()) > 2 * d.std(ddof=1) / math.sqrt(len(d)))


# ---- tuning on with the labelled scans
def tune_on(model: Tuned, crops: np.ndarray, y: np.ndarray, years: float, rate: float, head_rate: float, passes: int = 20, batch: int = 2, seed: int = 0) -> Tuned:
    """Train the model further on the labelled scans of a site. It starts from its predictions plus the offset `years`."""
    device = next(model.parameters()).device
    with torch.no_grad():
        model.head[-1].bias.add_(years)
    torch.manual_seed(seed)
    head, inner = list(model.head.parameters()), [p for p in model.encoder.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW([dict(params=head, lr=head_rate), dict(params=inner, lr=rate)], weight_decay=DECAY)
    steps = passes * (len(y) // batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: 0.5 * (1 + math.cos(math.pi * step / steps)))
    model.train()
    for _ in range(passes):
        order = torch.randperm(len(y)).numpy()
        for start in range(0, len(y) - batch + 1, batch):
            index = order[start:start + batch]
            with precision(device):
                loss = F.smooth_l1_loss(model(vary(load(crops, index, device))), torch.as_tensor(y[index], dtype=torch.float32, device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head + inner, 1.0)
            optimiser.step()
            optimiser.zero_grad(set_to_none=True)
            schedule.step()
    return model


def rate_from_other_sites(errors: np.ndarray) -> np.ndarray:
    """`errors[site, rate]`: for each site, the error at the rate that is best on average at all other sites."""
    best = [int(np.delete(errors, site, axis=0).mean(axis=0).argmin()) for site in range(len(errors))]
    return errors[np.arange(len(errors)), best]


# ---- matching histograms
def landmarks(crop: np.ndarray) -> np.ndarray:
    """Percentiles of the voxels brighter than the mean of the crop."""
    v = np.asarray(crop, dtype=np.float32).ravel()
    return np.percentile(v[v > v.mean()], PERCENTILES).astype(np.float64)


def standard(marks: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """The histogram to match: the mean landmarks of the training study, each site with the same weight."""
    return np.mean([marks[sites == s].mean(axis=0) for s in sorted(set(sites))], axis=0)


def match(crop: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Move the landmarks `source` of a crop (its own, or the mean of its site) to `target`, linearly in between and beyond the ends."""
    v = np.asarray(crop, dtype=np.float64)
    out, below, above = np.interp(v, source, target), v < source[0], v > source[-1]
    out[below] = target[0] + (v[below] - source[0]) * (target[1] - target[0]) / (source[1] - source[0])
    out[above] = target[-1] + (v[above] - source[-1]) * (target[-1] - target[-2]) / (source[-1] - source[-2])
    return ((out - out.mean()) / out.std()).astype(np.float16)


# ---- adapting the frozen network without labels
def without_labels(encoder: torch.nn.Module, crops: np.ndarray, sites: np.ndarray, y: np.ndarray, site: str, passes: int = 8, batch: int = 4, rate: float = 1e-4, seed: int = 0) -> list[dict]:
    """Move the features of a held-out site to the mean and SD of the training sites by its scales and biases; two varied copies of a scan should also give similar features.

    The ridge head is fitted on the training sites and stays as it is. The ages of `site` serve only to measure the error, which is returned before the first pass and after each one.
    """
    device, here = next(encoder.parameters()).device, np.flatnonzero(sites == site)
    encoder.requires_grad_(False)
    x = features(encoder, crops)
    head, away = ridge().fit(x[sites != site], y[sites != site]), x[sites != site]
    mean, sd = (torch.as_tensor(v, dtype=torch.float32, device=device) for v in (away.mean(axis=0), away.std(axis=0) + 1e-6))
    chosen = [p.requires_grad_(True) for p in scales_and_biases(encoder).values()]
    optimiser = torch.optim.AdamW(chosen, lr=rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=passes)
    course = [dict(passes=0, loss=None, error=float(np.abs(head.predict(x[here]) - y[here]).mean()))]
    torch.manual_seed(seed)
    for done in range(1, passes + 1):
        encoder.train()
        order, total, steps = torch.randperm(len(here)).numpy(), 0.0, len(here) // batch
        for step in range(steps):
            scans = load(crops, here[order[step * batch:(step + 1) * batch]], device)
            with precision(device):
                one, two = (encoder(vary(scans, shift=3, jitter=0.05)) for _ in range(2))
                both = torch.cat([one, two])
                shift = (((both.mean(dim=0) - mean) / sd) ** 2).mean()
                spread = (((both.std(dim=0, unbiased=False) + 1e-6 - sd) / sd) ** 2).mean()
                loss = shift + 0.5 * spread + 0.25 * (1 - F.cosine_similarity(one, two, dim=-1)).mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(chosen, 1.0)
            optimiser.step()
            total += float(loss.item())
        schedule.step()
        now = head.predict(features(encoder, crops[here]))
        course.append(dict(passes=done, loss=total / max(steps, 1), error=float(np.abs(now - y[here]).mean())))
    return course
