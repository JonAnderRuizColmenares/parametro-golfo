"""Recurrencia DeltaNet con productos y estado FP16 para GPU Turing."""
import torch
from torch import Tensor
from torch.nn import functional as F


def delta_rule_fp16_solve_s16(
    query: Tensor, key: Tensor, value: Tensor, log_decay: Tensor, beta: Tensor,
    chunk: int, causal_mask: Tensor,
) -> Tensor:
    length, key_size, value_size = query.shape[-2], key.shape[-1], value.shape[-1]
    chunk = min(chunk, length)
    padding = (-length) % chunk
    out_dtype = query.dtype
    with torch.autocast(device_type=query.device.type, enabled=False):
        q, k, v = (
            F.pad(x.float(), (0, 0, 0, padding)).unflatten(-2, (-1, chunk))
            for x in (query, key, value)
        )
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / key_size**0.5
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        b = F.pad(beta.float(), (0, padding)).unflatten(-1, (-1, chunk)).unsqueeze(-1)
        prefix = F.pad(log_decay.float(), (0, padding)).unflatten(-1, (-1, chunk)).cumsum(-1)
        pair = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).masked_fill(
            ~causal_mask[:chunk, :chunk], -torch.inf
        ).exp()
        start_decay = prefix.exp().unsqueeze(-1)
        writes = k * (prefix[..., -1:] - prefix).exp().unsqueeze(-1)
        k_h, q_h = k.to(torch.float16), q.to(torch.float16)
        gram = (k_h @ k_h.transpose(-2, -1)).float() * (pair * b)
        rhs = torch.cat((b * v, b * k * start_decay), dim=-1)
        corrections, reads = torch.linalg.solve_triangular(
            gram, rhs, upper=False, unitriangular=True,
        ).split((value_size, key_size), dim=-1)
        scores = (q_h @ k_h.transpose(-2, -1)).float() * pair
        incoming = q * start_decay
        corrections, reads, scores, incoming, writes = (
            x.to(torch.float16) for x in (corrections, reads, scores, incoming, writes)
        )
        decay_end = start_decay[:, :, :, -1:].to(torch.float16)
        state = q_h.new_zeros((*q.shape[:2], key_size, value_size))
        outputs = []
        for index in range(prefix.shape[-2]):
            update = corrections[:, :, index] - reads[:, :, index] @ state
            outputs.append(incoming[:, :, index] @ state + scores[:, :, index] @ update)
            if index + 1 < prefix.shape[-2]:
                state = state * decay_end[:, :, index] + writes[:, :, index].transpose(-2, -1) @ update
        return torch.cat(outputs, dim=-2)[..., :length, :].to(out_dtype)
