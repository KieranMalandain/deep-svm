"""Adam learning-rate schedule (plan A6)."""

from __future__ import annotations

from deep_svm.config import AdamSettings


def adam_lr(settings: AdamSettings, update: int) -> float:
    """Learning rate used by update number ``update`` (0 is the first update).

    Primary schedule is the continuous ``lr0 * 2^(-update / halving_steps)``, so the rate is
    halved every ``halving_steps`` updates but already decays smoothly from update 0. The
    report says "half every 2,000"; the plan's first reading is the continuous one and keeps
    the staircase as a sensitivity comparison. The rate is a pure function of the update
    counter, so a restored checkpoint needs only the counter, never a scheduler object.
    """
    if update < 0:
        raise ValueError("update index cannot be negative")
    if settings.schedule == "continuous":
        return settings.lr0 * 2.0 ** (-update / settings.halving_steps)
    return settings.lr0 * 0.5 ** (update // settings.halving_steps)
