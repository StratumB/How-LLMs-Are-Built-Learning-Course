"""The compute heuristic worth memorising (Module 4).

Training FLOPs ~= 6 * N * D  (N = params, D = training tokens). The 6 ~= 2
(forward) + 4 (backward) per parameter per token. Chinchilla's compute-optimal
point implies ~20 training tokens per parameter.
"""
from __future__ import annotations


def training_flops(n_params: int, n_tokens: int) -> float:
    return 6.0 * n_params * n_tokens


def chinchilla_optimal_tokens(n_params: int, tokens_per_param: int = 20) -> int:
    return tokens_per_param * n_params


def wall_clock_hours(flops: float, gpu_flops_per_s: float, n_gpus: int,
                     utilization: float = 0.4) -> float:
    effective = gpu_flops_per_s * n_gpus * utilization
    return flops / effective / 3600.0
