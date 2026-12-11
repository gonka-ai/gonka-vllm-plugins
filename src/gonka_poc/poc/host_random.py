"""Seeded derivations on the host, for devices without exact integer arithmetic.

The derivations in ``gpu_random`` and ``decode_random`` hash in int64 lanes that
hold uint32 values. An accelerator that computes int64 in 32 bits (Intel Gaudi:
signed, and its add saturates) returns other hashes, so every seeded input,
reflection, coordinate pick and route differs from the fleet's. On such a
device the same functions run on the CPU and only their result moves to the
device. The reference code is not touched.

The derivations of a decode step are the hot path, and a round trip to the
host stalls the forward, so those run on the device in ``int32_random`` once
it has reproduced the reference there. So do the prefill inputs, a normal per
value of every token: on the host they take a tenth of a prefill batch.

The coordinate picks read ``torch.topk(sorted=False)``, whose order is the
device's own. The fleet's order is CUDA's: the k - 1 best by ascending index,
then the k-th best. On the host the picks are put in that order.
"""
import contextlib
import functools
import logging
import sys

import torch

from gonka_poc.poc import decode_random, gpu_random, int32_random

logger = logging.getLogger(__name__)

_DERIVATIONS = {
    gpu_random: (
        "generate_inputs",
        "generate_inputs_concat_murmur",
        "derive_pseudo_input_ids",
        "generate_householder_vector",
        "random_pick_indices",
        "apply_haar_rotation",
    ),
    decode_random: (
        "_step_seeds",
        "_batched_normal_t",
        "generate_decode_inputs_gpu",
        "random_pick_indices_gpu",
        "decode_pseudo_token_ids",
        "expert_logits_from_base",
        "random_pick_indices_decode",
        "random_pick_indices_decode_steps",
    ),
}


def exact_integers(device: torch.device) -> bool:
    """Whether the device hashes like the CPU does."""
    keys = torch.arange(64, dtype=torch.int32).unsqueeze(0)
    seeds = torch.tensor([[0x9E3779B1]], dtype=torch.int64)
    expected = gpu_random._batched_murmur3_32(keys, seeds)
    got = gpu_random._batched_murmur3_32(keys.to(device), seeds.to(device))
    return torch.equal(expected, got.cpu())


# Run as they are, on the device, once gpu_random._normal agrees there.
_INPUTS = ("generate_inputs", "generate_inputs_concat_murmur")

_PICKS = frozenset({
    "random_pick_indices",
    "random_pick_indices_gpu",
    "random_pick_indices_decode",
    "random_pick_indices_decode_steps",
})


def _topk_in_cuda_order(scores, k, largest=True, sorted=False, dim=1):
    order = torch.sort(scores, dim=dim, descending=largest, stable=True).indices
    best = order.narrow(dim, 0, k)
    head = torch.sort(best.narrow(dim, 0, k - 1), dim=dim).values
    indices = torch.cat([head, best.narrow(dim, k - 1, 1)], dim=dim)
    return torch.gather(scores, dim, indices), indices


@contextlib.contextmanager
def _cuda_topk_order():
    # torch.topk is swapped for the length of one pick, on the thread that
    # runs the forward; nothing else in the worker calls it meanwhile.
    stock = torch.topk
    torch.topk = _topk_in_cuda_order
    try:
        yield
    finally:
        torch.topk = stock


def _on_host(fn):
    order = _cuda_topk_order if fn.__name__ in _PICKS else contextlib.nullcontext

    @functools.wraps(fn)
    def derive(*args, **kwargs):
        device = None

        def host(arg):
            nonlocal device
            if torch.is_tensor(arg):
                if arg.device.type != "cpu":
                    device = arg.device
                return arg.cpu()
            if isinstance(arg, torch.device) and arg.type != "cpu":
                device = arg
                return torch.device("cpu")
            return arg

        args = [host(arg) for arg in args]
        kwargs = {name: host(arg) for name, arg in kwargs.items()}
        with order():
            out = fn(*args, **kwargs)
        return out if device is None else out.to(device)

    return derive


def int32_agrees(device: torch.device) -> bool:
    """Whether int32_random on the device returns what decode_random returns
    on the CPU, picks in CUDA order: integers exactly, inputs to 1e-5."""
    rows, hidden, k = 16, 1024, 256
    generator = torch.Generator().manual_seed(0)
    base = torch.randint(0, 2**32, (rows,), generator=generator, dtype=torch.int64)
    prev_k = torch.randint(-1, 16, (rows,), generator=generator, dtype=torch.int64)
    step = torch.randint(1, 257, (rows,), generator=generator, dtype=torch.int64)
    cpu = torch.device("cpu")
    on = [t.to(device) for t in (base, prev_k, step)]
    try:
        seeds = int32_random._step_seeds(
            on[0], on[2], on[1], decode_random._SALT_DECODE_EMBED)
        exact = torch.equal(
            decode_random._step_seeds(base, step, prev_k,
                                      decode_random._SALT_DECODE_EMBED),
            seeds.cpu().to(torch.int64) & 0xFFFFFFFF)
        with _cuda_topk_order():
            picks = decode_random.random_pick_indices_gpu(
                base, prev_k, step, hidden, k, cpu)
        exact &= torch.equal(picks, int32_random.random_pick_indices_gpu(
            on[0], on[1], on[2], hidden, k, device).cpu())
        for vocab in (129280, 200064):
            exact &= torch.equal(
                decode_random.decode_pseudo_token_ids(base, step, prev_k, vocab),
                int32_random.decode_pseudo_token_ids(on[0], on[2], on[1],
                                                     vocab).cpu())
        exact &= torch.equal(
            decode_random.expert_logits_from_base(base, step, 256, 6, cpu),
            int32_random.expert_logits_from_base(on[0], on[2], 256, 6,
                                                 device).cpu())
        inputs = decode_random.generate_decode_inputs_gpu(
            base, prev_k, step, hidden, cpu, torch.float32)
        close = (inputs - int32_random.generate_decode_inputs_gpu(
            on[0], on[1], on[2], hidden, device, torch.float32).cpu()
        ).abs().max().item() < 1e-5
    except RuntimeError:
        return False
    return bool(exact and close)


def normal_agrees(device: torch.device) -> bool:
    """Whether int32_random.normal on the device returns gpu_random._normal
    of the CPU to 1e-5."""
    seed, n = 0x9E3779B1, 8191
    try:
        got = int32_random.normal(seed, n, device).cpu()
    except RuntimeError:
        return False
    want = gpu_random._normal(seed, n, torch.device("cpu"))
    return bool((want - got).abs().max().item() < 1e-5)


def _normal_by_device(reference):
    @functools.wraps(reference)
    def normal(seed, n, device):
        if torch.device(device).type == "cpu":
            return reference(seed, n, device)
        return int32_random.normal(seed, n, device)

    return normal


_installed = False


def install_if_needed(device: torch.device) -> bool:
    """Move the derivations off the device's own integers when they are not exact."""
    global _installed
    device = torch.device(device)
    if _installed or device.type == "cpu" or exact_integers(device):
        return False
    on_device = {}
    if int32_agrees(device):
        on_device = {fn.__name__: fn for fn in int32_random.ON_DEVICE}
    inputs_on_device = normal_agrees(device)
    replaced = {}
    for module, names in _DERIVATIONS.items():
        for name in names:
            fn = getattr(module, name)
            if module is decode_random and name in on_device:
                replaced[fn] = on_device[name]
            elif module is gpu_random and name in _INPUTS and inputs_on_device:
                continue
            else:
                replaced[fn] = _on_host(fn)
    if inputs_on_device:
        replaced[gpu_random._normal] = _normal_by_device(gpu_random._normal)
    for module in list(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith("gonka_poc"):
            continue
        if module is int32_random:
            continue
        for name, value in list(vars(module).items()):
            if callable(value) and value in replaced:
                setattr(module, name, replaced[value])
    _installed = True
    on_card = len(on_device) + (len(_INPUTS) if inputs_on_device else 0)
    logger.warning(
        "PoC: %s integer arithmetic is not exact: %d seeded derivations run in "
        "int32 on the device, %d on the host", device.type, on_card,
        len(replaced) - len(on_device) - inputs_on_device)
    return True
