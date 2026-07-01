from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np


def save_vars_for_debug(temp_dir_path, **kwargs):
    try:
        os.makedirs(temp_dir_path, exist_ok=True)
        print(f"Directory '{temp_dir_path}' created successfully or already exists.")
    except OSError as e:
        print(f"Error creating directory '{temp_dir_path}': {e}")

    for name, variable in kwargs.items():
        filename = name + ".npy"
        with open(temp_dir_path / filename, "wb") as f:
            np.save(f, variable)


def as_cleaned_up_config(config):
    accepted_types = (int, float, str, bool, list, set, tuple)
    return {
        k: v for k, v in config.items()
        if isinstance(v, accepted_types)
    }


def get_seed(rng=None):
    if rng is None:
        return get_seed(np.random.default_rng())
    return int(rng.integers(1_000_000))


def ns_to_dict(ns, high_level=True):
    if high_level and ns is None:
        return {}
    if not isinstance(ns, SimpleNamespace):
        return ns

    return {
        k: ns_to_dict(v, high_level=False)
        for k, v in ns.__dict__.items()
    }
