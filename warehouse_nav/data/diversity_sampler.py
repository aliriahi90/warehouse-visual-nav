
import numpy as np


def robust_normalize(values):
    values = np.asarray(
        values, dtype=np.float64
    )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite sampling scores")

    low, high = np.percentile(values, [5, 95])

    if high - low < 1e-8:
        return np.zeros_like(values)

    return np.clip(
        (values - low) / (high - low),
        0.0, 1.0
    )


def compute_frame_scores(
    actions,
    poses,
    lidar=None,
    novelty=None,
    recovery=None,
    disagreement=None,
):
    actions = np.asarray(actions)
    poses = np.asarray(poses)

    if len(actions) != len(poses):
        raise ValueError("Inconsistent sequence lengths")

    delta = np.diff(
        actions,
        axis=0,
        prepend=actions[:1]
    )

    action_change = np.linalg.norm(delta, axis=1)

    turning = np.abs(actions[:, 1])

    yaw = np.unwrap(poses[:, 2])

    heading_change = np.abs(
        np.diff(yaw, prepend=yaw[:1])
    )

    scores = (
        0.25 * robust_normalize(action_change)
        + 0.20 * robust_normalize(turning)
        + 0.15 * robust_normalize(heading_change)
    )

    if lidar is not None:
        clearance = np.min(
            np.asarray(lidar), axis=1
        )

        risk = 1.0 / np.maximum(clearance, 0.1)

        scores += 0.20 * robust_normalize(risk)

    if novelty is not None:
        scores += 0.20 * robust_normalize(novelty)

    if recovery is not None:
        scores += 0.30 * np.asarray(
            recovery, dtype=np.float64
        )

    if disagreement is not None:
        scores += 0.30 * robust_normalize(
            disagreement
        )

    return scores


def compute_window_scores(
    frame_scores,
    horizon=10,
    valid_mask=None,
):
    scores = np.asarray(frame_scores)

    if horizon < 1:
        raise ValueError("Horizon must be positive")

    if len(scores) < horizon:
        return np.array([]), np.array([], dtype=int)

    windows = np.lib.stride_tricks.sliding_window_view(
        scores, horizon
    )

    priority = (
        0.5 * windows.mean(axis=1)
        + 0.5 * windows.max(axis=1)
    )

    indices = np.arange(len(priority))

    if valid_mask is not None:
        valid_windows = (
            np.lib.stride_tricks.sliding_window_view(
                np.asarray(valid_mask, dtype=bool),
                horizon
            ).all(axis=1)
        )

        priority = priority[valid_windows]
        indices = indices[valid_windows]

    return priority, indices


def sampling_probabilities(
    scores,
    rho=0.7,
    exponent=1.0,
    epsilon=0.01,
):
    scores = np.asarray(
        scores, dtype=np.float64
    )

    if len(scores) == 0:
        raise ValueError("Empty sampling pool")

    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid sampling scores")

    priority = (
        np.maximum(scores, 0) + epsilon
    ) ** exponent

    priority /= priority.sum()

    uniform = np.full(
        len(scores), 1.0 / len(scores)
    )

    return (1 - rho) * uniform + rho * priority


def build_sampler(
    scores,
    rho=0.7,
    num_samples=None,
    seed=42,
    exponent=1.0,
):
    import torch
    from torch.utils.data import WeightedRandomSampler
    probabilities = sampling_probabilities(
        scores, rho=rho, exponent=exponent
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return WeightedRandomSampler(
        weights=torch.as_tensor(
            probabilities, dtype=torch.double
        ),
        num_samples=(
            len(scores)
            if num_samples is None
            else num_samples
        ),
        replacement=True,
        generator=generator,
    )
