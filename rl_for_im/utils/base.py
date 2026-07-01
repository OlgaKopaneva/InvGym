from timeit import default_timer

import gymnasium as gym
import numpy as np
import torch


timer = default_timer


def pprint_shape(*xs, key='', depth=0, indent='  ', **named_xs):
    # noinspection SpellCheckingInspection
    """
        Pretty print structure of value[-s] or gymnasium space[-s].
        Usage:
            pprint_shape(x)
            pprint_shape(x, key='the name')
            pprint_shape(x, y, z, key='will be [{index}]{key} for all')
            pprint_shape(i, j, k, a=x, b=y, c=z, key='only for positional args')

        Useful to print multi-component observations/actions, which
        may have dict-based hierarchical structure — it will
        print shapes/lengths of all components with indentations,
        e.g. `pprint(x, key="the name")`:

            the name:
              <subkey1>: <shape>
              <dict subkey2>:
                <subsubkey1>: <shape>
                <subsubkey2>: <shape>
              <subkey3>: <shape>

        It is also useful as a general-purpose smart shape/len printer since it
        gracefully accepts arbitrary number of numpy ndarrays, torch tensors,
        python lists/tuples/sets and dicts.
    """
    is_single_val = len(xs) == 1 and len(named_xs) == 0
    if is_single_val:
        _pprint_shape(xs[0], key=key, depth=depth, indent=indent)
        return

    # unpack and call pprint for each one
    _key = f' {key}' if key else ''
    kv_pairs = [
        (f'[{i}]{_key}', _x)
        for i, _x in enumerate(xs)
    ]
    kv_pairs.extend(named_xs.items())
    for k, v in kv_pairs:
        _pprint_shape(v, key=k, depth=depth, indent=indent)
        print()


def _pprint_shape(x, key, depth, indent):
    """Pretty print structure of a single value."""
    prefix = indent * depth
    if not key:
        key = '<>'
    prefix = f'{prefix}{key}: '

    if isinstance(x, (dict, gym.spaces.Dict)):
        print(f'{prefix}')
        for subkey in x:
            _pprint_shape(x[subkey], key=subkey, depth=depth + 1, indent=indent)
    elif isinstance(x, (np.ndarray, torch.Tensor, gym.spaces.Box)):
        is_torch = isinstance(x, torch.Tensor)
        tp = 'torch' if is_torch else 'np'
        print(f'{prefix}{x.shape}        | {tp}.{x.dtype}')
    elif isinstance(x, (list, tuple, set)):
        print(f'{prefix}{len(x)}        | {type(x)}')
    else:
        print(f'{prefix}{type(x)}')


def print_with_timestamp(start_time: float, *args):
    """Extend regular print with the '[<elapsed seconds>]' prefix. """
    elapsed_sec = timer() - start_time
    if elapsed_sec < 1:
        time_format = '5.3f'
    elif elapsed_sec < 10:
        time_format = '5.2f'
    elif elapsed_sec < 1000:
        time_format = '5.1f'
    else:
        time_format = '5.0f'
    print(f'[{elapsed_sec:{time_format}}]', *args)


def to_readable_num(x):
    """
    For a number `x`, return a tuple (x_, suffix) represeting
    a shortened human-readable form suitable for printing, e.g.:

    >>>x_, suffix = to_readable_num(10_000)
    (10, "k")
    >>>print(f'{x_:.0f}{suffix}')
    "10k"
    >>>to_readable_num(23_987_555)
    (23.987555, "M")
    >>>print(f'{x_:.2f}{suffix}')
    "23.99M"
    """
    suffixes = ['', 'k', 'M', 'B']
    i = 0
    while abs(x) > 1000.0 or i >= len(suffixes):
        x = x / 1000.0
        i += 1

    return x, suffixes[i]

def to_readable_size(bytes):
    i = 0
    while bytes >= 1024:
        bytes /= 1024
        i += 1

    size_units = ['B', 'KB', 'MB', 'GB', 'TB']
    sfx = size_units[i]
    return bytes, sfx

class Timer:
    def __init__(self):
        self.t_start = timer()
        self.last_elapsed = 0.0
        self.n_last_iters = 0
        self.total_elapsed = 0.0
        self.n_iters = 0

    def new(self):
        self.t_start = timer()

    @property
    def elapsed(self):
        return timer() - self.t_start

    def commit(self, n_iters=1, new_after=False):
        dt = self.elapsed
        self.last_elapsed = dt
        self.total_elapsed += dt
        self.n_last_iters = n_iters
        self.n_iters += n_iters

        if new_after:
            self.new()
        return dt

    def avg(self, n_iters=None, last=False):
        if n_iters is None:
            n_iters = self.n_iters if not last else self.n_last_iters
        n_iters = max(1, n_iters)

        elapsed = self.total_elapsed if not last else self.last_elapsed
        return elapsed / n_iters

    def fps(self, n_iters=None, last=False):
        avg = self.avg(n_iters, last)
        avg = max(1e-10, avg)
        return 1.0 / avg

    def print(self, tag='', last=False):
        t = self.total_elapsed if not last else self.last_elapsed

        t, dt_sx = to_readable_num(t)
        typ = "dT" if last else "TT"
        print(f'"{tag}" {typ}: {t:.2f}{dt_sx}')

    def print_avg(self, tag='', n_iters=None, last=False):
        avg = self.avg(n_iters, last)
        avg, avg_sx = to_readable_num(avg)
        lst = "last" if last else ""
        print(f'"{tag}" iT ({lst}): {avg:.2f}{avg_sx}')
    
    def print_fps(self, tag='', n_iters=None, last=False):
        fps = self.fps(n_iters, last)
        fps, fps_sx = to_readable_num(fps)
        lst = "last" if last else ""
        print(f'"{tag}" FPS ({lst}): {fps:.2f}{fps_sx}')


def isnone(x, default):
    """Return x if it's not None, or default value instead."""
    return x if x is not None else default
