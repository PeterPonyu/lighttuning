"""Training one model for one held-out site, and applying it to other scans."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from torch import nn

from .inputs import vary
from .networks import SFCN
from .ways import Head

HEAD_RATE = 3e-4
DECAY = 1e-2


@dataclass
class Recipe:
    """How long and with which rates a model is trained."""

    rate: float  # of the pretrained part; for a network from scratch, of everything
    epochs: int = 30
    batch: int = 4
    patience: int | None = 5  # epochs without a better score before training stops, from the sixth epoch on; None: train to the end
    head_rate: float = HEAD_RATE


def scratch(rate: float = 1.4e-3, epochs: int = 320) -> Recipe:
    """The recipe of the SFCN."""
    return Recipe(rate, epochs, batch=16, patience=None, head_rate=rate)


def split(sites: np.ndarray, held_out: str, train_on: tuple[str, ...] | None = None, fewest: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scans to train on, scans of the same sites that choose the epoch (15%, at least `fewest`), and the scans of the held-out site.

    The order of the scans matters, so sort them by name first. Every way and every seed then gets the same split.
    """
    use = sites != held_out if train_on is None else np.isin(sites, [s for s in train_on if s != held_out])
    order = np.random.default_rng(42).permutation(np.flatnonzero(use))
    n = max(fewest, int(0.15 * len(order)))
    return order[n:], order[:n], np.flatnonzero(sites == held_out)


def fewer(sites: np.ndarray, held_out: str, n: int, draw: int = 0) -> np.ndarray:
    """`n` random scans of the other sites. For one draw, the smaller sets lie inside the larger ones."""
    others = np.flatnonzero(sites != held_out)
    return np.sort(np.random.default_rng([draw, sorted(set(sites)).index(held_out)]).permutation(others)[:n])


def epochs_for(steps: int, n: int, batch: int) -> int:
    """Passes over `n` labelled scans that give about `steps` updates (12,000 for tuning in batches of 4, 24,000 for the CNN from random weights, 10,000 for the SFCN in batches of 16)."""
    return int(np.ceil(steps / ((n - max(30, int(0.15 * n))) // batch)))


def precision(device: torch.device) -> torch.autocast:
    """bfloat16 on a GPU, single precision on a CPU."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def load(crops: np.ndarray, index, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.stack([crops[int(i)] for i in index])).to(device).float()[:, None]


@torch.inference_mode()
def predict(model: nn.Module, crops: np.ndarray, index=None, batch: int = 16) -> np.ndarray:
    """One number per scan: an age in years, or the log odds of a girl."""
    model.eval()
    device, index, out = next(model.parameters()).device, np.arange(len(crops)) if index is None else np.asarray(index), []
    for start in range(0, len(index), batch):
        with precision(device):
            out.append(model(load(crops, index[start:start + batch], device)).float().cpu().numpy())
    return np.concatenate(out)


def error(y: np.ndarray, prediction: np.ndarray, target: str = "age") -> float:
    """Lower is better: the mean absolute error for age, one minus the area under the ROC curve for sex."""
    return float(np.abs(prediction - y).mean()) if target == "age" else 1 - float(roc_auc_score(y, prediction))


@dataclass
class Course:
    """What happened in training."""

    best_epoch: int = -1
    best_error: float = float("inf")
    epochs: list[dict] = field(default_factory=list)


def fit(model: nn.Module, crops: np.ndarray, y: np.ndarray, train: np.ndarray, stop: np.ndarray, recipe: Recipe, seed: int = 0, target: str = "age") -> Course:
    """AdamW with a cosine schedule, smooth L1 loss (sex: cross-entropy), gradients clipped at 1. The model ends with the weights of its best epoch."""
    if len(train) < recipe.batch:
        raise ValueError(f"{len(train)} training scans do not fill a batch of {recipe.batch}")
    device, order = next(model.parameters()).device, torch.Generator().manual_seed(seed)
    parts = [p for p in model.parameters() if p.requires_grad]
    if isinstance(model, SFCN):
        groups = [dict(params=parts, lr=recipe.rate)]
    else:
        inner = [p for p in model.encoder.parameters() if p.requires_grad]
        groups = [dict(params=list(model.head.parameters()), lr=recipe.head_rate)] + ([dict(params=inner, lr=recipe.rate)] if inner else [])
    optimiser = torch.optim.AdamW(groups, weight_decay=DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=recipe.epochs)
    course, best, waited = Course(), None, 0
    for epoch in range(1, recipe.epochs + 1):
        model.train()
        shuffled, total = torch.randperm(len(train), generator=order).numpy(), 0.0
        starts = range(0, len(train) - recipe.batch + 1, recipe.batch)
        for start in starts:
            index = train[shuffled[start:start + recipe.batch]]
            x, wanted = vary(load(crops, index, device)), torch.as_tensor(y[index], dtype=torch.float32, device=device)
            optimiser.zero_grad(set_to_none=True)
            with precision(device):
                if isinstance(model, SFCN):
                    loss = model.loss(x, wanted)
                elif target == "age":
                    loss = F.smooth_l1_loss(model(x), wanted)
                else:
                    loss = F.binary_cross_entropy_with_logits(model(x).float(), wanted)
            loss.backward()
            nn.utils.clip_grad_norm_(parts, 1.0)
            optimiser.step()
            total += float(loss.item())
        schedule.step()
        if recipe.patience is None and epoch not in (1, recipe.epochs) and epoch % 3:
            continue
        now = error(y[stop], predict(model, crops, stop), target)
        course.epochs.append(dict(epoch=epoch, loss=total / max(len(starts), 1), error=now))
        if now < course.best_error - 1e-4:
            course.best_error, course.best_epoch, waited = now, epoch, 0
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        if recipe.patience and epoch >= 6 and waited >= recipe.patience:
            break
    model.load_state_dict(best)
    return course


# ---- frozen features: the head alone
def features(encoder: nn.Module, crops: np.ndarray, batch: int = 16) -> np.ndarray:
    return predict(encoder, crops, batch=batch)


def ridge():
    """Standardised features and ridge regression; leaving out one training scan at a time chooses the penalty."""
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 18)))


def ridge_start(head: Head, x: np.ndarray, y: np.ndarray) -> None:
    """Set a head to the ridge fit of the training scans."""
    norm, linear = head
    with torch.no_grad():
        fitted = ridge().fit(norm(torch.from_numpy(x).float()).numpy(), y)
        scaler, readout = fitted[0], fitted[-1]
        weight = readout.coef_ / scaler.scale_
        linear.weight.copy_(torch.as_tensor(weight, dtype=torch.float32)[None])
        linear.bias.fill_(float(readout.intercept_ - weight @ scaler.mean_))


def fit_head(x: np.ndarray, y: np.ndarray, train: np.ndarray, stop: np.ndarray, seed: int = 0, epochs: int = 30, batch: int = 4) -> tuple[Head, Course]:
    """The frozen way for age: a head that starts from the ridge fit and is trained on stored features, without changes to the scans."""
    torch.manual_seed(seed)
    head, x, wanted = Head(x.shape[1]), torch.from_numpy(x).float(), torch.as_tensor(y, dtype=torch.float32)
    ridge_start(head, x[train].numpy(), y[train])
    optimiser = torch.optim.AdamW(head.parameters(), lr=HEAD_RATE, weight_decay=DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    order, course, best = torch.Generator().manual_seed(seed), Course(), None
    for epoch in range(epochs + 1):
        if epoch:
            shuffled = torch.as_tensor(train)[torch.randperm(len(train), generator=order)]
            for start in range(0, len(train) - batch + 1, batch):
                index = shuffled[start:start + batch]
                optimiser.zero_grad(set_to_none=True)
                F.smooth_l1_loss(head(x[index]).squeeze(-1), wanted[index]).backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimiser.step()
            schedule.step()
        if epoch in (0, 1, epochs) or epoch % 3 == 0:
            with torch.no_grad():
                now = error(y[stop], head(x[torch.as_tensor(stop)]).squeeze(-1).numpy())
            course.epochs.append(dict(epoch=epoch, error=now))
            if now < course.best_error:
                course.best_error, course.best_epoch, best = now, epoch, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best)
    return head, course


def sex_from_features(x: np.ndarray, girl: np.ndarray, train: np.ndarray):
    """The frozen way for sex: logistic regression on layer-normalised, standardised features, its penalty chosen by five-fold cross-validation."""
    normal = FunctionTransformer(lambda v: (v - v.mean(axis=1, keepdims=True)) / np.sqrt(v.var(axis=1, keepdims=True) + 1e-5))
    readout = LogisticRegressionCV(Cs=np.logspace(-3, 2, 11), cv=5, scoring="roc_auc", max_iter=1000)
    return make_pipeline(normal, StandardScaler(), readout).fit(x[train], girl[train])
