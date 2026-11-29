"""Regression tests for the GA "stuck optimization" fixes.

These tests need no GPU: they exercise the pure-NumPy helper that gives each
Warp world its own fold targets, the JAX step-function cache, and the
validity filter that prevents invalid genomes from wasting simulations.
"""

from __future__ import annotations

import numpy as np
import pytest

from origami_engine_mjx import Crease
from origami_engine_mjx.backends import get_backend
from origami_engine_mjx.backends.warp_backend import per_world_targets
from origami_engine_mjx.integrations import DesignSpace, filter_valid

PATTERN = [
    Crease((0.1, 0.1), (0.1, 0.5), 0.8),
    Crease((0.1, 0.5), (0.5, 0.5), -0.8),
    Crease((0.5, 0.5), (0.5, 0.1), 0.8),
    Crease((0.5, 0.1), (0.1, 0.1), -0.8),
    Crease((0.1, 0.1), (0.5, 0.5), -0.8),
    Crease((0.1, 0.5), (0.5, 0.1), 0.8),
]


def _info(targets, actuated=None, actuator_hinges=None):
    targets = np.asarray(targets, dtype=float)
    if actuator_hinges is None:
        actuator_hinges = np.arange(targets.size, dtype=int)
    if actuated is None:
        actuated = np.ones(targets.size, dtype=bool)
    return {
        "targets": targets,
        "actuated": np.asarray(actuated, dtype=bool),
        "actuator_hinges": np.asarray(actuator_hinges, dtype=int),
    }


def test_per_world_targets_are_distinct():
    """Each world must carry its own fold angles (the GA's only signal)."""
    infos = [
        _info([0.1, -0.2, 0.3]),
        _info([-0.9, 0.8, 0.0]),
        _info([1.1, 1.2, -1.3]),
    ]
    targets, mask = per_world_targets(infos, infos[0], nworld=3)
    assert targets.shape == (3, 3)
    assert np.allclose(targets[0], [0.1, -0.2, 0.3])
    assert np.allclose(targets[1], [-0.9, 0.8, 0.0])
    assert np.allclose(targets[2], [1.1, 1.2, -1.3])
    assert mask.all()
    # The old bug broadcast infos[0]'s targets to every row.
    assert not np.allclose(targets[0], targets[1])


def test_per_world_targets_respects_actuator_subset():
    infos = [_info([0.5, 0.7, 0.9], actuator_hinges=[0, 2])]
    targets, mask = per_world_targets(infos, infos[0], nworld=1)
    assert np.allclose(targets[0], [0.5, 0.9])
    assert mask.tolist() == [True, True]


def test_filter_valid_repairs_invalid_genomes():
    space = DesignSpace.everything(PATTERN, coord_limits=(0.0, 1.0), name="geom")
    rng = np.random.default_rng(0)
    X = space.sample(rng, size=12)
    X[:, 0] = np.nan  # force every genome to be invalid
    fixed, rejected, reasons = filter_valid(X, space, rng=1, return_reasons=True)
    assert rejected == list(range(12))
    assert all(reasons[i] for i in rejected)
    assert all(space.is_valid(row) for row in fixed)


def test_filter_valid_keeps_valid_genomes_untouched():
    space = DesignSpace.angles_only(PATTERN, name="angles")
    rng = np.random.default_rng(3)
    X = space.rejection_sample(rng, size=6)
    fixed, rejected, reasons = filter_valid(X, space, rng=4, return_reasons=True)
    assert rejected == []
    assert reasons == {}
    assert np.allclose(fixed, X)


@pytest.mark.slow
def test_jax_step_cache_reuses_compiled_function():
    """The JIT cache must avoid recompiling on every genome (CPU speedup)."""
    import time

    backend = get_backend("jax")
    t0 = time.perf_counter()
    backend.run(PATTERN, duration=0.01, fold_duration=0.005, vibrate=False, jit=True)
    compile_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    backend.run(PATTERN, duration=0.01, fold_duration=0.005, vibrate=False, jit=True)
    cached_time = time.perf_counter() - t0
    assert cached_time < compile_time * 0.5
