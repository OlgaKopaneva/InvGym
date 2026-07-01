from __future__ import annotations

from functools import partial
from collections import OrderedDict

import torch
import gymnasium.spaces
import numpy as np
from gymnasium import ObservationWrapper, Wrapper
from gymnasium.wrappers.utils import RunningMeanStd

from rl_for_im.utils.base import pprint_shape
from rl_for_im.utils.torch import get_device, to_torch, to_numpy
from rl_for_im.utils.transform import apply, concat, transform_shape


class TransformShapeWrapper(Wrapper):
    """
    Wrapper that applies `transform_shape` function to obs/actions and
    their spaces. It is also applied to r, term and trunc, all of which
    are vectorised before the transformation in case they are scalars.
    """

    def __init__(self, env, name="Transform Wrapper", f_transform=None, **f_transform_kwargs):
        super().__init__(env)

        if f_transform is None:
            default_kwargs = dict(template_shape=env.action_space.shape)
            kwargs = default_kwargs | f_transform_kwargs
            f_transform = partial(transform_shape, **kwargs)

        self.f_transform = f_transform
        self.observation_space = apply(self.f_transform, env.observation_space)
        self.action_space = apply(self.f_transform, env.action_space)

        self.should_vectorise = None

        pprint_shape(self.observation_space, key=f"[{name}] OBS space")
        pprint_shape(self.action_space, key=f"[{name}] ACT space")

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self.transform(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(self.action(action))
        r, term, trunc = self._maybe_vectorise_scalars(r, term, trunc)
        obs, r, term, trunc = map(self.transform, (obs, r, term, trunc))
        return obs, r, term, trunc, info

    def action(self, action):
        return action.reshape(self.env.action_space.shape)

    def transform(self, x):
        return apply(self.f_transform, x)

    def _maybe_vectorise_scalars(self, r, term, trunc):
        if self.should_vectorise is None:
            is_r_v = isinstance(r, np.ndarray)
            is_term_v = isinstance(term, np.ndarray)
            is_trunc_v = isinstance(trunc, np.ndarray)
            self.should_vectorise = not (is_r_v and is_term_v and is_trunc_v)

        if self.should_vectorise:
            # could be set explicitly, but it seems using base_env action space
            # may be a bit more generally applicable
            shape = (1,) * len(self.env.action_space.shape)

            r = np.array(r).reshape(shape)
            term = np.array(term).reshape(shape)
            trunc = np.array(trunc).reshape(shape)

        return r, term, trunc


class GlobalOptReshapeWrapper(TransformShapeWrapper):
    """
    Wrapper that reshapes env for the global optimisation task:
    when an agent is the entire company (=all store-item pairs).

    For observations, each dict element is flattened:
    (n_stores, n_items, n_features) --> (n_stores * n_items * n_features)

    For actions, it's reverse — action vector is un-flattened:
    (n_stores * n_items) --> (n_stores, n_items)
    """

    def __init__(self, env, keep_batch_dim=False):
        transform_shape_kwargs = dict(dim=0, flatten_right=True, keep_left=keep_batch_dim)
        super().__init__(env, name="GOpt Wrapper", **transform_shape_kwargs)


class LocalOptReshapeWrapper(TransformShapeWrapper):
    """
    Wrapper that reshapes env for the local optimisation task:
    when an agent is a single store-item pair.
    """

    def __init__(self, env, dim=2, flatten_features=True, flatten_batch=True):
        transform_shape_kwargs = dict(
            dim=dim, flatten_right=flatten_features, flatten_left=flatten_batch
        )
        super().__init__(env, name="LOpt Wrapper", **transform_shape_kwargs)


class ConcatDictSpaceWrapper(ObservationWrapper):
    """
    Wrapper that concatenates all features over the dict space and returns
    a single ndarray.
    """

    def __init__(self, env):
        super().__init__(env)

        # it is assumed that features are already flattened
        self.feature_dim = -1
        self.observation_space = concat(env.observation_space, self.feature_dim)

        pprint_shape(self.observation_space, key=f"[Cnct Wrapper] OBS space")

    def observation(self, observation):
        return concat(observation, self.feature_dim)


class IndividualRewardsWrapper(Wrapper):
    """
    Replaces global single [broadcasted] reward for the whole set of agents with
    a vector of separate individual rewards for each agent.
    Also, optionally applies reward [const] rescaling.
    """   
    def __init__(self, env, transform_factor=None):
        super().__init__(env)
        self.transform_factor = transform_factor

        uenv = env.unwrapped
        self.n_stores = uenv.ds.n_stores
        self.n_items = uenv.ds.n_items
        self.n_pairs = self.n_stores * self.n_items

    def step(self, action):
        obs, global_reward, term, trunc, info = self.env.step(action)

        # raw rewards for each store-item pair
        ind_reward = info["ind_reward"].reshape(global_reward.shape)
        if self.transform_factor is not None:
            ind_reward = ind_reward / self.transform_factor
            if "stock_penalty" in info:
                info = {**info, "stock_penalty": info["stock_penalty"] / self.transform_factor}

        return obs, ind_reward, term, trunc, info


class AutoResetWrapper(Wrapper):
    def __init__(
            self, env, reset_policy="extra-step", include_reset_mask=True
    ):
        super().__init__(env)
        self.last_done = False

        self.reset_policy = reset_policy
        if self.reset_policy == "extra-step":
            self._reset_reward = None
            self._reset_term = None
            self._reset_trunc = None
            self.include_reset_mask = include_reset_mask
            if self.include_reset_mask:
                self._reset_mask_true = None
                self._reset_mask_false = None

    def step(self, action):
        if self.reset_policy == "extra-step":
            return self._step_with_extra_step_on_reset(action)
        else:
            return self._step_with_immediate_reset(action)

    def _step_with_immediate_reset(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        if np.all(term) or np.all(trunc):
            obs, _ = self.env.reset()

        return obs, reward, term, trunc, info

    def _step_with_extra_step_on_reset(self, action):
        if self.last_done:
            self.last_done = False
            obs, info = self.env.reset()
            reward = self._reset_reward
            term = self._reset_term
            trunc = self._reset_trunc
            if self.include_reset_mask:
                info['reset_mask'] = self._reset_mask_true
            return obs, reward, term, trunc, info

        obs, reward, term, trunc, info = self.env.step(action)
        if self._reset_reward is None:
            self._make_cache(reward.shape)

        if np.all(term) or np.all(trunc):
            self.last_done = True

        if self.include_reset_mask:
            info['reset_mask'] = self._reset_mask_false
        return obs, reward, term, trunc, info

    def _make_cache(self, shape):
        self._reset_reward = np.zeros(shape)
        self._reset_term = np.zeros(shape, dtype=np.bool_)
        self._reset_trunc = np.zeros_like(self._reset_term)
        self._reset_mask_true = np.ones_like(self._reset_term)
        self._reset_mask_false = np.zeros_like(self._reset_term)


class OneHotWrapper(ObservationWrapper):
    """
    Wrapper that adds a one-hot encoding for store_id and item_id
    to the observation dictionary.
    """

    def __init__(self, env, use_item_only=False):
        super().__init__(env)
        self.n_stores = self.unwrapped.ds.n_stores
        self.n_items = self.unwrapped.ds.n_items

        new_obs_space_dict = OrderedDict(env.observation_space.spaces)
        dtype = self.unwrapped.float_dtype
        
        if use_item_only:
            id_dim = self.n_items  
        else:
            id_dim = self.n_stores + self.n_items

        id_feature_shape = (self.n_stores, self.n_items, id_dim)        

        new_obs_space_dict["store_item_id"] = gymnasium.spaces.Box(
            low=0, high=1, shape=id_feature_shape, dtype=dtype
        )
        self.observation_space = gymnasium.spaces.Dict(OrderedDict(new_obs_space_dict))

        pprint_shape(self.observation_space, key="[OneHot Wrapper] OBS space")

        self.one_hot_ids = np.zeros(id_feature_shape, dtype=np.float32)
        item_identity = np.eye(self.n_items, dtype=dtype)
        
        if use_item_only:
            for s in range(self.n_stores):
                for i in range(self.n_items):
                    self.one_hot_ids[s, i] = item_identity[i]
        else:
            store_identity = np.eye(self.n_stores, dtype=dtype)
            for s in range(self.n_stores):
                for i in range(self.n_items):
                    self.one_hot_ids[s, i] = np.concatenate(
                        [store_identity[s], item_identity[i]]
                    )

    def observation(self, observation):
        observation["store_item_id"] = self.one_hot_ids
        return observation

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info


class IdsWrapper(ObservationWrapper):
    """
    Wrapper that adds a one-hot encoding for store_id and item_id
    to the observation dictionary.
    """

    def __init__(self, env, single_store=False, single_item=False):
        super().__init__(env)
        self.n_stores = self.unwrapped.ds.n_stores
        self.n_items = self.unwrapped.ds.n_items

        new_obs_space_dict = OrderedDict(env.observation_space.spaces)
        self.dtype = self.unwrapped.float_dtype

        id_feature_shape = (self.n_stores, self.n_items, 1)
        new_obs_space_dict["store_id"] = gymnasium.spaces.Box(
            low=0, high=self.n_stores, shape=id_feature_shape, dtype=self.dtype
        )
        new_obs_space_dict["item_id"] = gymnasium.spaces.Box(
            low=0, high=self.n_items, shape=id_feature_shape, dtype=self.dtype
        )
        self.observation_space = gymnasium.spaces.Dict(OrderedDict(new_obs_space_dict))

        self.single_store = single_store
        self.single_item = single_item

        pprint_shape(self.observation_space, key="[Ids Wrapper] OBS space")

    def observation(self, observation):
        store_ids = np.arange(self.n_stores, dtype=self.dtype) if not self.single_store else np.ones(1, dtype=self.dtype)
        item_ids = np.arange(self.n_items, dtype=self.dtype) if not self.single_item else np.ones(1, dtype=self.dtype)

        observation["store_id"] = store_ids[:, None, None]
        observation["item_id"] = item_ids[None, :, None]
        return observation

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info


class NormalizeObservation(Wrapper):
    """This wrapper will normalize observations s.t. each coordinate is centered with unit variance.

    Note:
        The normalization depends on past trajectories and observations will not be normalized
        correctly if the wrapper was newly instantiated or the policy was changed recently.
    """

    def __init__(self, env, epsilon: float = 1e-8):
        """
        This wrapper will normalize observations s.t. each coordinate is centered
        with unit variance.

        Args:
            env (Env): The environment to apply the wrapper
            epsilon: A stability parameter that is used when scaling the observations.
        """
        super().__init__(env)
        self.epsilon = epsilon

        osp = self.observation_space.shape
        self.n_features = osp[-1]
        shape = (self.n_features,)
        self.obs_rms = RunningMeanStd(shape=shape)

    def step(self, action):
        """Steps through the environment and normalizes the observation."""
        obs, reward, term, trunc, info = self.env.step(action)
        obs = self.normalize(obs)
        return obs, reward, term, trunc, info

    def reset(self, **kwargs):
        """Resets the environment and normalizes the observation."""
        obs, info = self.env.reset(**kwargs)
        return self.normalize(obs), info

    def normalize(self, obs):
        """Normalises the observation using the running mean and variance of the observations."""
        # Gymnasium normalizer doesn't work well with multidim batches
        #   => flatten batch before normalizing then unflatten it back
        shape = obs.shape
        obs = obs.reshape(-1, self.n_features)
        dtype = obs.dtype

        self.obs_rms.update(obs)
        obs = (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.epsilon)
        obs = obs.reshape(shape).astype(dtype)
        return obs


class NumpyToTorch(Wrapper):
    """
    Converter between a numpy env and a torch agent:
        a) env obs, r, term, trunc: np -> torch
        b) agent action: torch -> np

    Params copy_to_torch and copy_to_numpy define whether
    it should apply clone/copy during conversion.
    """
    def __init__(self, env, device=None, copy_to_torch=False, copy_to_numpy=False):
        super().__init__(env)

        device = get_device(device)
        self.dtype = env.unwrapped.float_dtype
        self.to_torch = partial(to_torch, device=device, copy=copy_to_torch)
        self.to_numpy = partial(to_numpy, copy=copy_to_numpy)

    def step(self, action):
        action = self.to_numpy(action)

        obs, reward, term, trunc, info = self.env.step(action)

        obs = self.to_torch(obs)
        reward = self.to_torch(reward.astype(self.dtype))
        term = self.to_torch(term)
        trunc = self.to_torch(trunc)

        return obs, reward, term, trunc, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs = self.to_torch(obs)
        return obs, info


class NormalizeRewards(Wrapper):
    def __init__(self, env, epsilon: float = 1e-8, center: bool = True):
        super().__init__(env)
        self.epsilon = epsilon

        obs_shape = self.observation_space.shape
        self.n_pairs = np.prod(obs_shape[:-1])
        self.r_rms = RunningMeanStd(shape=(self.n_pairs, ))
        self.center = center

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        reward = self.normalize(reward)
        return obs, reward, term, trunc, info

    def normalize(self, reward):
        # Gymnasium normalizer doesn't work well with multidim batches
        #   => flatten batch before normalizing then unflatten it back
        shape = reward.shape
        # flatten batch, but also make fictional "batch" dim, since RMS agregates over dim=0,
        # while we want to keep different RMS for each pair
        reward = reward.reshape(1, self.n_pairs)
        dtype = reward.dtype

        self.r_rms.update(reward)
        if self.center:
            reward = reward - self.r_rms.mean
        reward = reward / np.sqrt(self.r_rms.var + self.epsilon)
        reward = reward.reshape(shape).astype(dtype)
        return reward
