"""Epoch schedule for staged VAE and ranking training."""

JOINT = "joint"
STAGED_LINEAR_KL = "staged-linear-kl"
STAGED_FIXED_KL = "staged-fixed-kl"
STAGED_MODES = (STAGED_LINEAR_KL, STAGED_FIXED_KL)
STAGED_EPOCHS = 150


def phase_lengths(training_mode: str, total_epochs: int) -> tuple[int, int]:
    """Return the VAE-only and KL warm-up lengths, in that order."""
    vae_only_epochs = total_epochs // 2
    warmup_epochs = (vae_only_epochs + 2) // 3 if training_mode == STAGED_LINEAR_KL else 0
    return vae_only_epochs, warmup_epochs


def epoch_settings(training_mode: str, epoch: int, target_kl: float,
                   vae_only_epochs: int, warmup_epochs: int) -> tuple[bool, float]:
    """Return whether to train ranking and the KL weight for a one-based epoch."""
    train_ranking = epoch > vae_only_epochs
    if training_mode == STAGED_LINEAR_KL:
        if epoch == 1:
            return train_ranking, 0.0
        if epoch < warmup_epochs:
            return train_ranking, target_kl * ((epoch - 1) / (warmup_epochs - 1))
    return train_ranking, target_kl
