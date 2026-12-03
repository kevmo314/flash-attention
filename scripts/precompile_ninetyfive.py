#!/usr/bin/env python3
"""Compile the FA4 kernels ninetyfive's server launches ahead of time, without a GPU.

    python scripts/precompile_ninetyfive.py [--archs sm_90a ...] [--list | --check]

writes them as object files under flash_attn/cute/precompiled/<arch>/ (cache_utils.py's
PRECOMPILED_DIR) of the installed flash_attn.cute, which the wheel then ships: a server loads
them instead of compiling on a request, and with FLASH_ATTENTION_PRECOMPILED_ONLY=1 raises for
one that is missing. --list prints the kernels (cache name and key hash) and compiles nothing.
--check loads every one of them from the installed flash_attn.cute, and fails if it would
have to compile one.

The kernels are the ones calls() reaches: every way ninetyfive/kernels/flash_attention.py calls
FA4 on an architecture, for each model's attention heads (CONFIGS). FA4 picks a call's kernels on
the host from more than the model: whether sequences are packed, whether a sequence fits one
tile, how many sequences there are. So the calls run here on fake tensors (FakeTensorMode),
which compiles what a real call would without launching it.

Run it with the Python, nvidia-cutlass-dsl, apache-tvm-ffi and quack-kernels the server runs:
the first three are part of the directory the kernels are stored under (cache_utils.py's source
fingerprint), so kernels compiled with others are never loaded.
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# (query heads, key/value heads, head dim) of the models' attention. A kernel depends on the
# head dim and on the query heads per key/value head, not on how many heads there are.
CONFIGS = {
    "Qwen2.5 0.5B": (14, 2, 64),
    "Qwen2.5 1.5B": (12, 2, 128),
    "Qwen2.5 3B": (16, 2, 128),
    "Qwen2.5 7B": (28, 4, 128),
    "Qwen2.5 14B and 32B, Qwen3 14B": (40, 8, 128),
    "Qwen3 0.6B and 1.7B": (16, 8, 128),
    "Qwen3 4B and 8B": (32, 8, 128),
    "Qwen3 32B": (64, 8, 128),
    "Qwen3.5 0.8B, 2B, 4B and 9B": (8, 2, 256),
    "Qwen3.5 27B, Qwen3.8 27B": (24, 4, 256),
    "Qwen3.5 35B-A3B": (16, 2, 256),
    "Qwen3.8 Flash-Next": (24, 2, 256),
    "Qwen3.5 122B-A10B and 397B-A17B": (32, 2, 256),
    # ninetyfive's tests, which load these with FLASH_ATTENTION_PRECOMPILED_ONLY=1: their small
    # models, and attention with a key/value head per query head at each head dim.
    "Test models, head dim 32": (2, 1, 32),
    "Test models, head dim 256": (14, 2, 256),
    "No GQA, head dim 32": (4, 4, 32),
    "No GQA, head dim 64": (4, 4, 64),
    "No GQA, head dim 128": (4, 4, 128),
    "No GQA, head dim 256": (4, 4, 256),
}

# The architectures ninetyfive runs FA4 on whose kernels are precompiled, each with the SM
# count of one of its GPUs (FLASH_ATTENTION_NUM_SMS; none of these kernels depends on it).
# Hopper: everything that needs gradients, and attention without a KV cache; the rest of its
# inference is FA3, unless FA4 is forced (FLASH_ATTENTION=4, or a test's backend), which is
# here too. Blackwell (sm_100a and later), where every attention call is FA4, is not here yet:
# its forward kernels are also picked by the GPU's SM count and the request's sizes.
ARCHS = {"sm_90a": 132}

# Tokens in a call, around the backward's tiles (64 or 128 rows of queries, 48 or 128 of keys,
# by head dim): it has a kernel for sequences that fit one tile of queries, one of keys, both,
# and neither.
LENGTHS = (40, 60, 100, 300)
# Sequences in a call: few, and more than interface.py's BIN_BATCH_SEARCH_THRESH, from where
# the schedulers look a tile's sequence up in a table that kernels of its own build.
SEQUENCES = (3, 300)
# Positions in a page of keys (ninetyfive's BEAM_PAGE).
PAGE = 64


def calls(config):
    """Every way ninetyfive calls FA4 on Hopper for a head config, on fake tensors."""
    import torch
    from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

    heads, kv_heads, dim = config

    def qkv(*shape, grad):
        return (
            torch.empty(*shape, n, dim, dtype=torch.bfloat16, device="cuda", requires_grad=grad)
            for n in (heads, kv_heads, kv_heads)
        )

    def backward(out):
        # The autograd engine needs a GPU to run a CUDA node; the node itself does not.
        out.grad_fn.apply(torch.empty_like(out), None)

    for length in LENGTHS:
        # Packed sequences: flash_attn_varlen_func's cu_seqlens branch, training batches and,
        # with FA4 forced, inference.
        for sequences in SEQUENCES:
            if sequences > length:
                continue
            for grad in (False, True):
                q, k, v = qkv(length, grad=grad)
                cu_seqlens = torch.empty(sequences + 1, dtype=torch.int32, device="cuda")
                out, _ = flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu_seqlens,
                    cu_seqlens_k=cu_seqlens,
                    max_seqlen_q=length,
                    max_seqlen_k=length,
                    causal=True,
                    deterministic=True,
                )
                if grad:
                    backward(out)
        # Batched sequences with no KV cache: scoring without one, and training.
        for keys in {length, LENGTHS[-1]}:
            for causal in (True, False):
                for grad in (False, True):
                    q, _, _ = qkv(1, length, grad=grad)
                    _, k, v = qkv(1, keys, grad=grad)
                    out, _ = flash_attn_func(
                        q,
                        k,
                        v,
                        softmax_scale=None,
                        causal=causal,
                        window_size=(None, None),
                        softcap=0.0,
                        deterministic=True,
                        return_lse=False,
                    )
                    if grad:
                        backward(out)
        # Keys of which each sequence uses its first seqused_k: training and, with FA4 forced,
        # attention over a KV cache.
        for sequences in SEQUENCES:
            for keys in {length, LENGTHS[-1]}:
                for grad in (False, True):
                    q, _, _ = qkv(sequences, length, grad=grad)
                    _, k, v = qkv(sequences, keys, grad=grad)
                    out, _ = flash_attn_varlen_func(
                        q,
                        k,
                        v,
                        max_seqlen_q=length,
                        max_seqlen_k=keys,
                        seqused_k=torch.empty(sequences, dtype=torch.int32, device="cuda"),
                        softmax_scale=None,
                        causal=True,
                        window_size=(None, None),
                        softcap=0.0,
                        deterministic=True,
                    )
                    if grad:
                        backward(out)
        # With FA4 forced, flash_attn_after_prefix: packed sequences attend to the first
        # seqused_k keys of one cached prefix, in one split, and within themselves.
        q, _, _ = qkv(1, length, grad=False)
        _, k, v = qkv(1, LENGTHS[-1], grad=False)
        flash_attn_varlen_func(
            q,
            k,
            v,
            max_seqlen_q=length,
            max_seqlen_k=LENGTHS[-1],
            seqused_k=torch.empty(1, dtype=torch.int32, device="cuda"),
            causal=False,
            num_splits=1,
            return_lse=True,
        )
        for sequences in SEQUENCES:
            if sequences > length:
                continue
            q, k, v = qkv(length, grad=False)
            cu_seqlens = torch.empty(sequences + 1, dtype=torch.int32, device="cuda")
            flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=length,
                max_seqlen_k=length,
                causal=True,
                return_lse=True,
            )
    # With FA4 forced, flash_attn_paged: a decode step over pages of keys (BEAM_PAGE positions
    # each), which beams share.
    for sequences in SEQUENCES:
        q, _, _ = qkv(sequences, 1, grad=False)
        _, k, v = qkv(LENGTHS[-1], PAGE, grad=False)
        flash_attn_varlen_func(
            q,
            k,
            v,
            max_seqlen_q=1,
            seqused_k=torch.empty(sequences, dtype=torch.int32, device="cuda"),
            page_table=torch.empty(sequences, 8, dtype=torch.int32, device="cuda"),
            causal=True,
        )


def kernels():
    """(cache name, key hash) of every kernel the caches of interface.py hold."""
    from flash_attn.cute import cache_utils, interface

    caches = (getattr(interface, name) for name in dir(interface))
    return sorted(
        (cache.name, cache_utils._key_to_hash(key))
        for cache in (getattr(fn, "compile_cache", None) for fn in caches)
        if cache is not None
        for key in cache.cache
    )


def worker(config, mode):
    """Run a head config's calls() in this process, for the architecture in its environment,
    and print its kernels."""
    import cutlass.cute as cute
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    def no_compile(kernel, *args, **kwargs):
        raise AssertionError(f"compiled {type(kernel).__name__} instead of loading it")

    # Exporting a fake tensor's layout asks which device is current; there may be none.
    torch.cuda.current_device = lambda: 0
    if mode == "list":
        cute.compile = lambda *args, **kwargs: None
    elif mode == "check":
        cute.compile = no_compile
    with FakeTensorMode():
        calls(config)
    for name, key_hash in kernels():
        print(name, key_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--archs", nargs="+", default=list(ARCHS), choices=list(ARCHS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--list",
        dest="mode",
        action="store_const",
        const="list",
        help="print the kernels, compile none",
    )
    mode.add_argument(
        "--check",
        dest="mode",
        action="store_const",
        const="check",
        help="load the kernels from the installed flash_attn.cute, compile none",
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="compiles at a time")
    parser.add_argument("--worker", type=int, nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(tuple(args.worker), args.mode)
        return
    import flash_attn.cute

    root = Path(flash_attn.cute.__file__).resolve().parent / "precompiled"

    def run(arch, config):
        # A process each: the architecture is fixed when flash_attn.cute is imported, and
        # the head configs compile side by side (the cache's locks keep a kernel two of
        # them share from being written twice).
        env = os.environ | {
            "CUTE_DSL_ARCH": arch,
            "FLASH_ATTENTION_ARCH": arch,
            "FLASH_ATTENTION_NUM_SMS": str(ARCHS[arch]),
            # The log level is part of a forward kernel's key.
            "FA_LOG_LEVEL": "0",
        }
        if args.mode is None:
            env |= {
                "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "1",
                "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": str(root / arch),
            }
        elif args.mode == "check":
            env |= {
                "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "0",
                "FLASH_ATTENTION_PRECOMPILED_ONLY": "1",
            }
        command = [sys.executable, __file__, "--worker", *map(str, config)]
        if args.mode:
            command.append(f"--{args.mode}")
        done = subprocess.run(command, env=env, stdout=subprocess.PIPE, text=True)
        return done.returncode, set(done.stdout.splitlines())

    failed = False
    with ThreadPoolExecutor(args.jobs) as pool:
        for arch in args.archs:
            results = list(pool.map(lambda config: run(arch, config), CONFIGS.values()))
            failed |= any(code for code, _ in results)
            listed = sorted(set().union(*(kernels for _, kernels in results)))
            print(f"{arch}: {len(listed)} kernels")
            if args.mode == "list":
                print("\n".join(listed))
    if args.mode is None:
        # The persistent cache's lock files are not part of what is shipped.
        for lock in root.rglob("*.lock"):
            lock.unlink()
    sys.exit(failed)


if __name__ == "__main__":
    main()
