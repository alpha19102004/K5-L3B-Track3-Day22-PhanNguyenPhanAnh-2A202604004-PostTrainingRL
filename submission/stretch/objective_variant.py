"""S4: Dr. GRPO uses a fixed completion-length denominator."""

from rlvr.objectives import aggregate_loss


def dr_grpo_loss(per_token, mask, max_completion_length):
    """Divide the kept surrogate sum by batch_size * max_completion_length.

    Unlike token normalization, this denominator stays fixed when sampled
    completion lengths change. Empty batches return zero; a row longer than
    the configured maximum is rejected.
    """
    if type(max_completion_length) is not int or max_completion_length < 1:
        raise ValueError("max_completion_length must be a positive integer")
    # Reuse the core contract for finite losses, binary masks and row shapes.
    aggregate_loss(per_token, mask, "dapo")
    if any(len(row) > max_completion_length for row in per_token):
        raise ValueError("completion exceeds configured maximum")
    if not per_token:
        return 0.0
    total = sum(value for row, flags in zip(per_token, mask) for value, flag in zip(row, flags) if flag)
    return float(total / (len(per_token) * max_completion_length))
