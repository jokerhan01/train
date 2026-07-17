def align_token_weights_to_shift_labels(token_weights):
    """Align token weights with labels[..., 1:] used by causal LM loss."""
    if hasattr(token_weights, "contiguous"):
        return token_weights[..., 1:].contiguous()
    return [row[1:] for row in token_weights]
