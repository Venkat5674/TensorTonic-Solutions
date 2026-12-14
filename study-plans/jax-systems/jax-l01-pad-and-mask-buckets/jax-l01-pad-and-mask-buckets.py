from functools import partial
import jax
import jax.numpy as jnp

@partial(jax.jit, static_argnames="length")
def _pad_and_mask(
    tokens: jax.Array,
    lengths: jax.Array,
    pad_id: int,
    length: int,) -> dict:
    # Start offset s_b for each sequence b: [0, l_0, l_0 + l_1, ...]
    starts = jnp.concatenate([
        jnp.zeros((1,), dtype=lengths.dtype),
        jnp.cumsum(lengths)[:-1],
    ])
    
    # Column indices [0, 1, ..., L - 1]
    positions = jnp.arange(length, dtype=lengths.dtype)
    
    # Mask is True where j < l_b, shape (B, L)
    mask = positions[None, :] < lengths[:, None]
    
    # Flat indices s_b + j, clipped to valid range for safe gathering
    indices = starts[:, None] + positions[None, :]
    safe_indices = jnp.clip(indices, 0, tokens.shape[0] - 1)
    
    # Single vectorized gather followed by masking out padded positions
    gathered = tokens[safe_indices]
    pad_val = jnp.asarray(pad_id, dtype=tokens.dtype)
    padded_tokens = jnp.where(mask, gathered, pad_val)
    
    return {
        "tokens": padded_tokens,
        "mask": mask,
    }

def pad_to_bucket(
    tokens: jax.Array,
    lengths: jax.Array,
    buckets: list[int],
    pad_id: int,) -> dict:
    """
    Returns a dict with tokens, an int32 JAX array of shape (B, L),
    and mask, a bool JAX array of shape (B, L).
    """
    max_len = int(jnp.max(lengths))
    bucket_len = min(b for b in buckets if b >= max_len)
    return _pad_and_mask(tokens, lengths, pad_id, bucket_len)