"""The per-step decode derivations in 32-bit integer arithmetic, on the device.

For an accelerator whose integers are 32-bit and signed and whose add
saturates (Intel Gaudi): ``decode_random`` there returns other hashes. These
functions return what ``decode_random`` returns on CUDA, from the operations
such a device does exactly: wrapping multiply, shifts and bitwise logic. A
uint32 is carried as its bit pattern in a signed lane.

``host_random`` installs them; it runs the remaining derivations on the host.
"""
import math

import torch

from gonka_poc.poc import decode_random as reference


def _signed(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - (1 << 32) if value >= (1 << 31) else value


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.int32)


def _shr(x: torch.Tensor, n: int) -> torch.Tensor:
    return (x >> n) & ((1 << (32 - n)) - 1)


def _rotl(x: torch.Tensor, n: int) -> torch.Tensor:
    return (x << n) | _shr(x, 32 - n)


def _add(a: torch.Tensor, b) -> torch.Tensor:
    """a + b mod 2^32, in 16-bit halves: the device's own add saturates."""
    if not torch.is_tensor(b):
        b = torch.full_like(a, _signed(b))
    low = (a & 0xFFFF) + (b & 0xFFFF)
    high = _shr(a, 16) + _shr(b, 16) + _shr(low, 16)
    return (high << 16) | (low & 0xFFFF)


def _murmur(keys: torch.Tensor, seeds: torch.Tensor) -> torch.Tensor:
    """gpu_random._batched_murmur3_32 on bit patterns."""
    k = keys * _signed(0xCC9E2D51)
    k = _rotl(k, 15)
    k = k * _signed(0x1B873593)
    h = seeds ^ k
    h = _rotl(h, 13)
    h = _add(h * 5, 0xE6546B64)
    h = h ^ _shr(h, 16)
    h = h * _signed(0x85EBCA6B)
    h = h ^ _shr(h, 13)
    h = h * _signed(0xC2B2AE35)
    return h ^ _shr(h, 16)


def _mod(h: torch.Tensor, n: int) -> torch.Tensor:
    """The uint32 h modulo n, n < 2^23, a byte at a time."""
    r = _shr(h, 16) % n
    r = (r * 256 + (_shr(h, 8) & 0xFF)) % n
    return (r * 256 + (h & 0xFF)) % n


def _uniform(h: torch.Tensor) -> torch.Tensor:
    """h.to(float32) / 2^32 for the uint32 h."""
    high = _shr(h, 16).to(torch.float32)
    low = (h & 0xFFFF).to(torch.float32)
    return (high * 65536.0 + low) / 4294967296.0


def _step_seeds(base_seeds, step, prev_k, salt: int) -> torch.Tensor:
    prev_k = _bits(prev_k).view(-1)
    if torch.is_tensor(step):
        step_term = _add(_bits(step).view(-1) * _signed(reference._MIX_B), salt)
    else:
        step_term = torch.full_like(
            prev_k, _signed(int(step) * reference._MIX_B + salt))
    key = _add(prev_k * _signed(reference._MIX_A), step_term)
    return _murmur(key.view(-1, 1), _bits(base_seeds).view(-1, 1)).view(-1)


def _batched_normal_t(seeds, n: int, device) -> torch.Tensor:
    n_pairs = (n + 1) // 2
    indices = torch.arange(n_pairs * 2, device=device, dtype=torch.int32)
    u = _uniform(_murmur(indices.unsqueeze(0), _bits(seeds).view(-1, 1)))
    u1 = torch.clamp(u[:, :n_pairs], min=1e-10)
    u2 = u[:, n_pairs:]
    radius = torch.sqrt(-2.0 * torch.log(u1))
    z0 = radius * torch.cos(2.0 * math.pi * u2)
    z1 = radius * torch.sin(2.0 * math.pi * u2)
    return torch.cat([z0, z1], dim=1)[:, :n]


def normal(seed: int, n: int, device) -> torch.Tensor:
    """gpu_random._normal: the n normals of one seed, the prefill inputs."""
    n_pairs = (n + 1) // 2
    indices = torch.arange(n_pairs * 2, device=device, dtype=torch.int32)
    u = _uniform(_murmur(indices, torch.full_like(indices, _signed(seed))))
    u1 = torch.clamp(u[:n_pairs], min=1e-10)
    u2 = u[n_pairs:]
    radius = torch.sqrt(-2.0 * torch.log(u1))
    z0 = radius * torch.cos(2.0 * math.pi * u2)
    z1 = radius * torch.sin(2.0 * math.pi * u2)
    return torch.cat([z0, z1])[:n]


def generate_decode_inputs_gpu(base_seeds, prev_k, step, dim: int, device,
                               dtype=torch.float16) -> torch.Tensor:
    seeds = _step_seeds(base_seeds, step, prev_k, reference._SALT_DECODE_EMBED)
    return _batched_normal_t(seeds, dim, device).to(dtype).unsqueeze(1)


def random_pick_indices_gpu(base_seeds, prev_k, step, dim: int, k: int,
                            device) -> torch.Tensor:
    """The k coordinates with the smallest hash, in the order CUDA's
    torch.topk(sorted=False) returns them: the k - 1 smallest by ascending
    index, then the k-th smallest."""
    if k <= 0 or k > dim:
        raise ValueError(f"k must be in [1, dim], got k={k}, dim={dim}")
    seeds = _step_seeds(base_seeds, step, prev_k, reference._SALT_DECODE_PICK)
    indices = torch.arange(dim, device=device, dtype=torch.int32)
    scores = _murmur(indices.unsqueeze(0), seeds.view(-1, 1))
    # Flipping the sign bit turns unsigned order into signed order.
    order = torch.sort(scores ^ _signed(0x80000000), dim=1, stable=True).indices
    best = order[:, :k]
    head = torch.sort(best[:, :k - 1], dim=1).values
    return torch.cat([head, best[:, k - 1:k]], dim=1).to(torch.int64)


def decode_pseudo_token_ids(base_seeds, step, prev_k, vocab: int) -> torch.Tensor:
    seeds = _step_seeds(base_seeds, step, prev_k, reference._SALT_DECODE_TOKEN_ID)
    return _mod(_murmur(torch.zeros_like(seeds), seeds), vocab).to(torch.int32)


def expert_logits_from_base(base_ints, steps, n_experts: int, top_k: int,
                            device) -> torch.Tensor:
    seed = _murmur(_bits(steps).view(-1, 1), _bits(base_ints).view(-1, 1))
    start = _mod(seed, n_experts).to(torch.int64)
    offsets = torch.arange(top_k, device=device, dtype=torch.int64)
    chosen = (start + offsets.unsqueeze(0)) % n_experts
    rows = seed.shape[0]
    logits = torch.full((rows, n_experts), -1.0e4, device=device,
                        dtype=torch.float32)
    ladder = (torch.arange(top_k, 0, -1, device=device, dtype=torch.float32)
              + reference._ladder_base)
    logits.scatter_(1, chosen, ladder.unsqueeze(0).expand(rows, -1))
    return logits


ON_DEVICE = (
    _step_seeds,
    _batched_normal_t,
    generate_decode_inputs_gpu,
    random_pick_indices_gpu,
    decode_pseudo_token_ids,
    expert_logits_from_base,
)
