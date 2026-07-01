from dataclasses import dataclass
import math

import torch

from rl_for_im.utils.base import isnone, to_readable_size
from rl_for_im.utils.torch import maybe_with_generator, to_torch


@dataclass
class TrainBatch:
    # (B, obs_size)
    o_t: torch.Tensor
    # (B, 1)
    a_t: torch.Tensor
    # (B, 1)
    r_t: torch.Tensor
    # (B, obs_size)
    o_tn: torch.Tensor


class EpisodeExperienceBatch:
    """
    Batch of data collected over a single episode in a vectorized environment,
    i.e. contains n_envs parallel sequences of T steps (=episode length) each.
    """
    def __init__(self):
        self.obs = []
        self.act = []
        self.rew = []

    def put(self, obs, act=None, rew=None):
        self.obs.append(obs)
        if act is not None:
            self.act.append(act)
        if rew is not None:
            self.rew.append(rew)


class EpisodicReplayBuffer:
    def __init__(self, max_size: int, enough_size: int = None, rng: torch.Generator = None):
        self.max_size = max_size
        self.enough_size = isnone(enough_size, max_size)
        self.ptr = 0
        self.size = 0
        self.n_total_added = 0
        self.n_sampled = 0
        self.rng = rng

        self.current_batch = EpisodeExperienceBatch()

        # ==> will be initialized after the first episode is finished
        # (E, T) == (N episodes, ep length)
        self.shape = None

        # (E, T + 1, obs_size)
        self.obs = None
        # (E, T, 1)
        self.act = None
        # (E, T, 1)
        self.rew = None

    @property
    def is_initialized(self):
        return self.shape is not None
    @property
    def fill_rate(self):
        return self.size / self.max_size

    def put(self, **kwargs):
        self.current_batch.put(**kwargs)

    def sample(self, batch_size: int):
        assert self.is_initialized

        ixs = maybe_with_generator(torch.randint, self.rng)(0, self.size, (batch_size,))
        ix_ep, ix_t = torch.unravel_index(ixs, self.shape)

        o_t = self.obs[ix_ep, ix_t]
        a_t = self.act[ix_ep, ix_t]
        r_t = self.rew[ix_ep, ix_t]
        o_tn = self.obs[ix_ep, ix_t + 1]
        self.n_sampled += 1
        return TrainBatch(o_t=o_t, a_t=a_t, r_t=r_t, o_tn=o_tn)

    def commit_episode(self):
        obs, act, rew = self.prepare_new_data(self.current_batch)
        self.current_batch = EpisodeExperienceBatch()
        if not self.is_initialized:
            self.init_buffer(obs, act, rew)

        n_new_steps = act.numel()

        n_eps, n_added_steps = self.commit(obs=obs, act=act, rew=rew)
        max_n_eps = self.shape[0]

        self.ptr = (self.ptr + n_eps) % max_n_eps
        self.size = min(self.size + n_added_steps, self.max_size)
        self.n_total_added += n_added_steps

        return n_new_steps, n_added_steps

    def prepare_new_data(self, ep_batch):
        obs, act, rew = ep_batch.obs, ep_batch.act, ep_batch.rew

        # T of (n_eps, ...) to (n_eps, T, ...)
        obs = torch.stack(obs, dim=1)
        act = torch.stack(act, dim=1)
        rew = torch.stack(rew, dim=1)

        n_eps, ep_len_plus_1, obs_size = obs.shape
        ep_len = ep_len_plus_1 - 1

        obs = obs.reshape(n_eps, ep_len_plus_1, obs_size)
        act = act.reshape(n_eps, ep_len, 1)
        rew = rew.reshape(n_eps, ep_len, 1)
        return obs, act, rew
    
    def commit(self, obs, act, rew):
        n_eps, ep_len, _ = act.shape
        i = self.ptr
        self.obs[i:i+n_eps] = obs
        self.act[i:i+n_eps] = act
        self.rew[i:i+n_eps] = rew

        n_steps = n_eps * ep_len
        return n_eps, n_steps

    def init_buffer(self, obs, act, rew):
        n_eps, ep_len_plus_1, obs_size = obs.shape
        ep_len = ep_len_plus_1 - 1

        # make math easier: round max_size to the nearest multiple of n_eps * ep_len,
        # such that we can store by experience batches w/o thinking of leftovers.
        # Always keep at least 1 batch so the buffer is never empty when n_eps * ep_len > max_size.
        max_exp_batches = max(1, round(self.max_size / ep_len / n_eps))
        max_n_episodes = max_exp_batches * n_eps
        self.max_size = max_n_episodes * ep_len

        self.shape = (max_n_episodes, ep_len)

        self.obs = obs.new_empty((max_n_episodes, ep_len_plus_1, obs_size))
        self.act = act.new_empty((max_n_episodes, ep_len, 1))
        self.rew = rew.new_empty((max_n_episodes, ep_len, 1))

        self.print_stats(n_eps=n_eps)
    
    def get_total_size(self):
        assert self.is_initialized
        total_bytes = 0
        for t in [self.obs, self.act, self.rew]:
            total_bytes += t.numel() * t.element_size()
        return total_bytes

    def print_stats(self, n_eps=None):
        max_n_episodes = self.shape[0]
        max_exp_batches = max_n_episodes // n_eps if n_eps is not None else None
        sz, sfx = to_readable_size(self.get_total_size())

        max_exp_batches_msg = ''
        if max_exp_batches is not None: 
            max_exp_batches_msg = f' ({max_exp_batches})'
        print(
            f'Replay buffer: Size = {sz:.2f}{sfx}'
            f' |  Max episodes = {max_n_episodes}{max_exp_batches_msg}'
        )


class FilteredEpisodicReplayBuffer(EpisodicReplayBuffer):
    def __init__(self, *args, nz_mask, **kwargs):
        super().__init__(*args, **kwargs)
        assert False, "This class wasn't tested. Remove the assert and check carefully."

        assert nz_mask is not None
        self.nz_mask = nz_mask
        self.n_nz_eps = None
        self.n_z_eps = None
    
    def commit(self, obs, act, rew):
        obs, act, rew = self._filter(obs, act, rew)
        return super().commit(obs, act, rew)

    def _filter(self, obs, act, rew):
        # subsample according to nz/z counts
        n_nz_eps, n_z_eps, nz_mask = self.n_nz_eps, self.n_z_eps, self.nz_mask

        nz_obs, nz_act, nz_rew = obs[nz_mask], act[nz_mask], rew[nz_mask]
        if n_z_eps > 0:
            z_mask = ~nz_mask
            n_eps = obs.shape[0]
            z_indices = maybe_with_generator(torch.randperm, self.rng)(n_eps - n_nz_eps)[:n_z_eps]

            z_obs = obs[z_mask][z_indices]
            z_act = act[z_mask][z_indices]
            z_rew = rew[z_mask][z_indices]

            obs = torch.cat([nz_obs, z_obs], dim=0)
            act = torch.cat([nz_act, z_act], dim=0)
            rew = torch.cat([nz_rew, z_rew], dim=0)
        else:
            obs = nz_obs
            act = nz_act
            rew = nz_rew

        return obs, act, rew


    def init_buffer(self, obs, act, rew):
        assert n_eps == self.nz_mask.numel()
        n_nz_eps = torch.count_nonzero(self.nz_mask).item()
        nz_ratio = n_nz_eps / n_eps
        n_z_eps = min(n_eps - n_nz_eps, math.ceil(n_nz_eps / 4.0))
        print(
            f'Non-zero demand ratio: {nz_ratio:.3f} of {n_eps} '
            f'==> nz: {n_nz_eps} z: {n_z_eps} tot: {n_nz_eps + n_z_eps}'
        )
        n_eps = n_nz_eps + n_z_eps

        self.n_nz_eps = n_nz_eps
        self.n_z_eps = n_z_eps

        obs, act, rew = self._filter(obs, act, rew)
        super().init_buffer(obs, act, rew)


def get_episodic_replay_buffer(*args, nz_mask, device, **kwargs):
    if nz_mask is None:
        return EpisodicReplayBuffer(*args, **kwargs)
    else:
        nz_mask = to_torch(nz_mask.flatten(), device=device).bool()
        return FilteredEpisodicReplayBuffer(*args, nz_mask=nz_mask, **kwargs)
