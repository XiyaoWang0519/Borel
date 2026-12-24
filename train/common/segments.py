"""Reductions over the ragged candidate lists of independent decisions."""
import torch
from torch import Tensor


def segment_log_softmax(scores: Tensor, rows: Tensor, count: int) -> Tensor:
    """Log-softmax of ``scores`` within the segments named by ``rows``."""
    top = torch.full((count,), float("-inf"), device=scores.device, dtype=scores.dtype)
    # Keep the shift in autograd. Its derivative cancels the residual from
    # FP32 segment sums when several hundred legal plays share a row.
    top = top.scatter_reduce(0, rows, scores, reduce="amax")
    centered = scores - top.index_select(0, rows)
    shifted = centered.exp()
    total = torch.zeros(count, device=scores.device, dtype=scores.dtype).index_add_(0, rows, shifted)
    # Take one log per decision. Its backward sums upstream weights before
    # dividing, avoiding many atomic adds of the same small reciprocal.
    # Nonempty segments include exp(0). Clamp only for unused row IDs.
    return centered - total.clamp_min(0.5).log().index_select(0, rows)


def segment_entropy(log_probs: torch.Tensor, rows: torch.Tensor, count: int) -> torch.Tensor:
    """Entropy of each decision's full candidate distribution, ``[count]``."""
    terms = -(log_probs.exp() * log_probs)
    return torch.zeros(count, device=log_probs.device, dtype=log_probs.dtype).index_add_(
        0, rows, terms)
