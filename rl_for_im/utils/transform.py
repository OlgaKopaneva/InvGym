from collections import OrderedDict

import numpy as np
from gymnasium import spaces


def concat(x, dim):
    """
    Concatenate dict-like data into a single datum over the `dim` axis.
    a) For ndarray leaf elements, output concatenated ndarray.
    b) For gym Box elements, output a single Box with the concatenated bounds/shape.
    """
    if isinstance(x, (np.ndarray, spaces.Box)):
        return x

    elif isinstance(x, (dict, OrderedDict)):
        # a sequence of np.ndarray is expected
        seq = list(iterate(x))
        return np.concatenate(seq, axis=dim)

    elif isinstance(x, spaces.Dict):
        # a sequence of Box specs is expected
        box_specs = iterate(x)
        # iter of tuples -> tuple of iters -> unpack tuple
        low, high, dtype = zip(*box_specs)

        low = np.concatenate(low, axis=dim)
        high = np.concatenate(high, axis=dim)
        return spaces.Box(low=low, high=high, dtype=low.dtype)


def iterate(x):
    """
    Return flattened iterable over the dict-like structure:
    a) For dict of np.ndarray, output iterable of arrays
    b) For dict of box spaces, output iterable of box specs (low, high, dtype)

    The order of iteration is according to DFS (depth first).
    """
    if isinstance(x, np.ndarray):
        yield x
    elif isinstance(x, spaces.Box):
        yield x.low, x.high, x.dtype
    elif isinstance(x, (dict, OrderedDict, spaces.Dict)):
        for k in x:
            yield from iterate(x[k])


def flatten_dict(d, keep_prefix=True):
    """
    Return flattened dict. The order of iteration is according to DFS (depth first).
    """
    # '' -> keep prefix | None -> do not keep it
    init_prefix = '' if keep_prefix else None
    flattened_pairs = iterate_dict(d, prefix=init_prefix)
    return dict(flattened_pairs)


def iterate_dict(x, prefix=None):
    """Return an iterator of pairs (key, value) over the dict `x` in a DFS order."""
    for k, v in x.items():
        if prefix is not None:
            delimiter = '/' if prefix else ''
            k = f'{prefix}{delimiter}{k}'
        if isinstance(v, dict):
            yield from iterate_dict(v, prefix=k)
        else:
            yield k, v


def apply(f, x):
    """
    Apply ndarray transformation `f` to `x`.
    For dict-like types, apply to all its elements recursively.
    For gym Box, transform its bounds.
    """
    if isinstance(x, np.ndarray):
        return f(x)
    elif isinstance(x, OrderedDict):
        return OrderedDict({k: apply(f, x[k]) for k in x})
    elif isinstance(x, dict):
        return {k: apply(f, x[k]) for k in x}
    elif isinstance(x, spaces.Dict):
        return spaces.Dict(OrderedDict(
        (k, apply(f, x.spaces[k])) for k in x.spaces
    ))
    elif isinstance(x, spaces.Box):
        low = apply(f, x.low)
        high = apply(f, x.high)
        return spaces.Box(low=low, high=high, dtype=x.dtype)


def transform_shape(
        x, template_shape, dim: int,
        flatten_left: bool = False, flatten_right: bool = False,
        keep_left=False,
):
    """
    Apply the following shape transformation:
    0) Let's call shape[:dim] "left" and shape[dim:] "right" parts of a shape
    1) Broadcast the left part of `x` to the left part of `template_shape`
    2) If `flatten_left` or `flatten_right` flags are set, flatten corresponding parts

    Argument `template_shape` is named template exactly because, we only
    care about its left part.

    An argument `keep_left` prevents fully eliminating the left part when its total size is 1.

    Examples:
        >>> transform_shape(np.zeros((1, 1, 1)), (2, 3, 7), 0, False, False).shape
        (1, 1, 1)
        >>> transform_shape(np.zeros((1, 1, 1)), (2, 3, 7), 0, False, True).shape
        (1, )
        >>> transform_shape(np.zeros((1, 1, 1)), (2, 3, 7), 0, False, True, True).shape
        (1, 1)
        >>> transform_shape(np.zeros((1, 1, 1)), (2, 3, 7), 1, True, False).shape
        (2, 1, 1)
        >>> transform_shape(np.zeros((1, 1, 1)), (2, 3, 7), 1, True, True).shape
        (2, 1)
        >>> transform_shape(np.zeros((1, 1, 1)), (2, 3, 7), 2, False, False).shape
        (2, 3, 1)
        >>> transform_shape(np.zeros((1, 1, 1)), (2, 3, 7), 2, True, False).shape
        (6, 1)
    """
    left = template_shape[:dim]
    right = x.shape[dim:]
    shape = left + right
    x = np.broadcast_to(x, shape)

    if flatten_right and len(right) > 0:
        x = x.reshape(*left, -1)
        right = (x.shape[-1], )

    # combines two cases:
    #   a) flatten_left and len(left) > 0: flatten if anything on the left
    #   b) len(left) == 0 and keep_left: reshape op will add left part = (1, ) to the current shape
    should_reshape_left = flatten_left if len(left) > 0 else keep_left
    if should_reshape_left:
        x = x.reshape(-1, *right)
        # NB: left should be changed if you plan to use it

    return x
