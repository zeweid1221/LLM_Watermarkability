"""Known-message XMark target requests; no adapter or message search.

Matches the encoder in JiiahaoXU/XMark, commit
1097d20c961142b1c4176c94d0266cddfb59a9be (watermark_methods/xmark.py).
The final shard receives the remainder, exactly as in the upstream encoder.
"""
import hashlib
import math

import torch

KEYS = (900000, 12345)
MESSAGE_SEED = 20261202
BITS = 32


def message_for(source_id, seed=MESSAGE_SEED):
    data = f"xmark-message:{seed}:{source_id}".encode("utf-8")
    return format(int.from_bytes(hashlib.sha256(data).digest()[:4], "big"), "032b")


def validate_message(message):
    if len(message) != BITS or set(message) - {"0", "1"}:
        raise ValueError("Expected a 32-bit binary message.")


def target_mask(vocab_size, previous, message, keys=KEYS):
    validate_message(message)
    if vocab_size < 4 or len(previous) != 2 or len(keys) != 2 or keys[0] == keys[1]:
        raise ValueError("Need a vocabulary >=4, two history tokens and two distinct keys.")
    a, b = map(int, previous)
    if not 0 <= a < vocab_size or not 0 <= b < vocab_size:
        raise ValueError("History token outside tokenizer vocabulary.")
    block = (a + b) % (BITS // 2)
    symbol = int(message[2 * block:2 * block + 2], 2)
    mask = torch.ones(vocab_size, dtype=torch.bool)
    width = vocab_size // 4
    for key in keys:
        generator = torch.Generator(device="cpu").manual_seed((int(key) * a * b) % (2**64))
        permutation = torch.randperm(vocab_size, generator=generator, device="cpu")
        start = symbol * width
        end = vocab_size if symbol == 3 else (symbol + 1) * width
        mask[permutation[start:end]] = False
    if not mask.any() or mask.all():
        raise ValueError("Empty or full target set; cannot silently replace XMark requests.")
    return mask, block, symbol


def reference_mask(vocab_size, previous, message, keys=KEYS):
    """Independent set-intersection reference following the upstream encoder."""
    validate_message(message)
    block = sum(map(int, previous)) % 16
    symbol = int(message[2 * block:2 * block + 2], 2)
    lists = []
    for key in keys:
        rng = torch.Generator().manual_seed((key * int(previous[0]) * int(previous[1])) % (2**64))
        permutation = torch.randperm(vocab_size, generator=rng).tolist()
        width = vocab_size // 4
        start, end = symbol * width, (symbol + 1) * width
        if symbol == 3:
            end = vocab_size
        lists.append(set(permutation[:start] + permutation[end:]))
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    mask[list(lists[0].intersection(lists[1]))] = True
    return mask


def distribution(logits, mask, tau=None, temperature=.75):
    """Temperature first, then minimum-KL uniform logit bias (float64)."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid temperature.")
    if tau is not None and not 0 < tau < 1:
        raise ValueError("Invalid target mass.")
    if mask.shape != logits.shape or mask.dtype != torch.bool:
        raise ValueError("Mask/logit shape mismatch.")
    if not torch.isfinite(logits).all() or not (mask.any(-1) & (~mask).any(-1)).all():
        raise ValueError("Nonfinite logits or invalid target set.")
    logp = torch.log_softmax(logits.double() / temperature, -1)
    lm = torch.logsumexp(logp.masked_fill(~mask, -torch.inf), -1)
    lo = torch.logsumexp(logp.masked_fill(mask, -torch.inf), -1)
    hit, miss = torch.zeros_like(lm), torch.zeros_like(lo)
    if tau is not None:
        active = lm < math.log(tau)
        hit = torch.where(active, math.log(tau) - lm, 0.)
        miss = torch.where(active, math.log1p(-tau) - lo, 0.)
    loge = torch.where(mask, hit[:, None], miss[:, None])
    q = torch.exp(logp + loge)
    cost = torch.zeros_like(lm) if tau is None else tau * hit + (1 - tau) * miss
    errors = torch.stack(((q.sum(-1) - 1).abs().max(),
        ((logp.exp() * loge.exp()).sum(-1) - 1).abs().max()))
    if tau is not None:
        target = torch.maximum(lm.exp(), torch.full_like(lm, tau))
        errors = torch.cat((errors, torch.stack((
            ((q * mask).sum(-1) - target).abs().max(),
            ((q * loge).sum(-1) - cost).abs().max(),
            ((q * (-loge).exp()).sum(-1) - 1).abs().max()))))
    if not torch.isfinite(q).all() or float(errors.max()) > 1e-9:
        raise RuntimeError("Conditional controller/evidence identity failed.")
    return q, lm, lo, cost, hit - miss, errors.max()
