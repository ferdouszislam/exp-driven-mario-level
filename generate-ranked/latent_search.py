"""Screen standard-normal latent draws and optimize one preferred candidate."""

from __future__ import annotations

from collections.abc import Callable
import math

import torch
from torch.nn import functional as F


class PriorSearchLimitError(RuntimeError):
    """The prior search exhausted its batches before a candidate qualified."""

    def __init__(self, threshold: float, batches: int, n_latent: int, best_score: float):
        super().__init__(
            f"No ranking score exceeded {threshold} after {batches} batches "
            f"of {n_latent} prior draws (best score {best_score:.16g})"
        )
        self.threshold = threshold
        self.prior_batches = batches
        self.prior_draws = batches * n_latent
        self.best_score = best_score


@torch.no_grad()
def select_prior_latent(
    model, anchor: torch.Tensor, *, generator: torch.Generator, latent_dim: int,
    n_latent: int, threshold: float, max_batches: int | None = None,
    on_retry: Callable[[int], None] | None = None,
) -> tuple[torch.Tensor, float, int]:
    """Return the strongest draw from the first batch with a score above threshold."""
    if not 0 <= threshold < 1:
        raise ValueError("Ranking score threshold must be in [0, 1)")
    # Comparing logits avoids sigmoid saturation near a threshold of 1.
    threshold_logit = math.log(threshold / (1 - threshold)) if threshold else -math.inf
    batches = 0
    best_logit = -math.inf
    anchors = anchor.expand(n_latent, -1)
    while True:
        batches += 1
        candidates = torch.randn(n_latent, latent_dim, generator=generator, dtype=torch.float32)
        candidates = candidates.to(anchor)
        logits = model.preference_logits(candidates, anchors)
        if not logits.isfinite().all().item():
            raise ValueError("Non-finite ranking logit while screening prior draws")
        highest, index = logits.max(dim=0)
        logit = highest.item()
        if logit > threshold_logit:
            index = index.item()
            return candidates[index:index + 1].clone(), logit, batches

        best_logit = max(best_logit, logit)
        if max_batches is not None and batches >= max_batches:
            best_score = torch.tensor(best_logit, dtype=torch.float64).sigmoid().item()
            raise PriorSearchLimitError(threshold, batches, n_latent, best_score)
        if on_retry is not None:
            on_retry(batches)


def optimize_latent(
    model, anchor: torch.Tensor, initial: torch.Tensor, initial_logit: float, *,
    steps: int, learning_rate: float, radius: float,
) -> tuple[torch.Tensor, float, int]:
    """Return the best projected Adam iterate, counting the initial draw as step zero."""
    if not math.isfinite(initial_logit):
        raise ValueError("Non-finite ranking logit on the initial latent")

    origin = initial.detach()
    anchor = anchor.detach()
    candidate = origin.clone().requires_grad_()
    optimizer = torch.optim.Adam([candidate], lr=learning_rate)
    best, best_logit, best_step = origin.clone(), initial_logit, 0
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        logits = model.preference_logits(candidate, anchor)
        loss = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
        loss.backward(inputs=(candidate,))
        optimizer.step()

        with torch.no_grad():
            displacement = candidate - origin
            distance = displacement.norm().item()
            if not math.isfinite(distance):
                raise ValueError(f"Non-finite latent displacement at Adam step {step}")
            if distance > radius:
                candidate.copy_(origin + displacement * (radius / distance))

            logit = model.preference_logits(candidate, anchor).item()
            if not math.isfinite(logit):
                raise ValueError(f"Non-finite ranking logit at Adam step {step}")
            if logit > best_logit:
                best, best_logit, best_step = candidate.clone(), logit, step
    return best, best_logit, best_step
