from __future__ import annotations

import copy
from collections import defaultdict
from types import SimpleNamespace
from typing import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from rl_for_im.utils.logging import start_logger
from rl_for_im.utils.nn_modules import AdaptiveTemperature, Encoder
from rl_for_im.utils.replay_buffer import EpisodicReplayBuffer, get_episodic_replay_buffer
from rl_for_im.utils.torch import (
    fw, make_layers, maybe_with_generator, to_torch,
    to_numpy, DynamicLearningRate,
    DynamicParameter
)


class Actor(nn.Module):
    def __init__(
            self, *,
            obs_size: int, encoder: dict,

            body: Sequence[int] = (),
            action_size: int,

            mu_shift: float = 0.0,
            action_scale: float = 1.0,

            rng: torch.Generator = None,
    ):
        super().__init__()

        self.encoder = Encoder(**encoder, rng=rng)

        # body input is the input state for RL part,
        #   it aggregates observation + rnn state
        enc_size = self.encoder.enc_size

        pi_enc_size, self.body = make_layers(
            name='Policy body', input_size=enc_size, layers=body, rng=rng
        )

        _, self.mu = make_layers(
            name='Policy head magnitude mu (mean)', input_size=pi_enc_size, layers=[action_size],
            out_logits=True, std=0.01, rng=rng
        )
        self.mu_shift = mu_shift
        self.action_scale = action_scale

        # fully state-conditioned std (=a separate policy head)
        _, self.std = make_layers(
            name='Policy head std', input_size=pi_enc_size, layers=[action_size],
            out_logits=True, std=0.01, rng=rng
        )

    def forward(self, x):
        e = self.encoder(x)
        z = fw(self.body, e)

        mu = self.mu(z)
        std = self.std(z)

        if self.action_scale is not None:
            mu = nn.functional.softplus(mu)
        else:
            # log-space
            mu = torch.clamp(mu, -12.0, 12.0)

        # std = std.exp()
        std = nn.functional.softplus(std)
        std = torch.clamp(std, 1e-6, 6.0)
        pi = Normal(mu, std)
        return pi, e

    @torch.no_grad()
    def to_env_action(self, a):
        if self.action_scale is None:
            return a.exp()

        return a * self.action_scale + self.mu_shift


class Critic(nn.Module):
    def __init__(
            self, *,
            obs_size: int,
            action_size: int,
            encoder: dict,

            body: Sequence[int] = (),

            rng: torch.Generator = None,
    ):
        super().__init__()

        self.encoder = Encoder(**encoder, rng=rng)

        # body input is the input state for RL part,
        #   it aggregates observation + rnn state
        enc_size = self.encoder.enc_size

        # There we [optionally] split the shared body into 2+ separate
        # bodies (value and policy), but each body may have multiple heads
        val_enc_size, self.body = make_layers(
            name='Q-value body', input_size=enc_size, layers=body, rng=rng
        )

        _, self.val = make_layers(
            name='Q-value head', input_size=val_enc_size, layers=[action_size],
            out_logits=True, std=1.0, rng=rng
        )

    def forward(self, obs, act):
        x = torch.cat([act, obs], dim=-1)
        e = self.encoder(x)

        z = fw(self.body, e)
        v = fw(self.val, z)
        return v


class Model(nn.Module):
    def __init__(
            self, *,
            obs_size: int,
            obs_encoder: Sequence[int] = (),
            embedder: Sequence[int] = (),

            body_actor: Sequence[int] = (),
            body_critic: Sequence[int] = (),
            body_temperature: Sequence[int] = (),
            action_size: int,

            encoder: dict = None,
            temperature: dict = None,
            actor: dict = None,

            rng: torch.Generator = None,
    ):
        super().__init__()

        self.obs_size = obs_size
        self.action_size = action_size

        encoder = encoder or {}
        actor = actor or {}

        # FIXME: try moving encoder outside from some parts
        pi_encoder_config = dict(
            obs_size=obs_size,
            obs_encoder=obs_encoder,
            embedder=embedder,
            **encoder
        )
        self.pi = Actor(
            obs_size=obs_size,
            encoder=pi_encoder_config,
            body=body_actor,
            action_size=action_size,
            rng=rng,
            **actor
        )

        q_encoder_config = dict(
            obs_size=obs_size+1,
            obs_encoder=obs_encoder,
            embedder=embedder,
            **encoder
        )
        self.Q1 = Critic(
            obs_size=obs_size,
            encoder=q_encoder_config,
            body=body_critic,
            action_size=action_size,
            rng=rng,
        )
        self.Q2 = Critic(
            obs_size=obs_size,
            encoder=q_encoder_config,
            body=body_critic,
            action_size=action_size,
            rng=rng,
        )
        self.Q1_target = copy.deepcopy(self.Q1)
        self.Q2_target = copy.deepcopy(self.Q2)

        self.log_temp = AdaptiveTemperature(
            input_size=self.pi.encoder.enc_size,
            body=body_temperature, rng=rng,
            **temperature
        )
        # self.log_temp_target = copy.deepcopy(self.log_temp)

    def trainable_parameters(self, key):
        if key == 'pi':
            return self.actor_parameters()
        elif key == 'q':
            return self.critic_parameters()
        elif key == 'temp':
            return self.temperature_parameters()
        else:
            raise ValueError(f'Unknown active_parameters key: {key}')

    def actor_parameters(self):
        return self.pi.parameters()

    def critic_parameters(self):
        yield from self.Q1.parameters()
        yield from self.Q2.parameters()

    def temperature_parameters(self):
        return self.log_temp.parameters()

    def forward(self, x, state=None):
        ...


class Agent:
    def __init__(
            self, *,
            model: dict,

            # learning
            batch_size: int,
            lr_pi: dict, lr_q: dict, lr_temp: dict, lr_target: float = 0.005,
            utd: float = 1.0,
            adamw_betas: tuple[float, float] = (0.9, 0.999),
            max_grad_norm: float = None,

            # RL/Losses
            discount_gamma: float = 0.99,
            target_entropy: dict,
            reg_loss_scale: float = 1.0,

            # general
            device=None,
            seed: int = None,
            dtype=torch.float32,
    ):
        self.device = device
        self.dtype = dtype
        self.seed = seed
        self.rng = torch.Generator()
        if seed is not None:
            self.rng.manual_seed(seed)

        self.model = Model(**model, rng=self.rng).to(device, dtype=dtype)
        self.obs_size = self.model.obs_size
        self.action_size = self.model.action_size
        assert self.action_size == 1, "FIX logprob calculation in update() if action_size > 1"

        self.lr, self.optimizer = {}, {}
        lr_optimizer_list = [('pi', lr_pi), ('q', lr_q), ('temp', lr_temp)]
        for key, lr in lr_optimizer_list:
            self.lr[key] = DynamicLearningRate(name=f'LR_{key}', **lr)
            self.optimizer[key] = torch.optim.AdamW(
                self.model.trainable_parameters(key), lr=self.lr[key].val, betas=adamw_betas
            )
            self.lr[key].connect_to_optimiser(self.optimizer[key])

        self.utd = utd
        self.max_grad_norm = max_grad_norm
        self.batch_size = batch_size

        self.discount_gamma = discount_gamma
        self.lr_target = lr_target
        self.reg_loss_scale = reg_loss_scale

        self.target_entropy = DynamicParameter(name="H_t scale", **target_entropy)

    @torch.no_grad()
    def act(self, obs, greedy=False, soft_greedy=False, with_info=False):
        pi, _ = self.model.pi(obs)
        if not greedy:
            a = pi.sample()
        elif soft_greedy:
            pi_ = Normal(pi.mean, pi.scale/4)
            a = pi_.sample()
        else:
            a = pi.mean
        a_env = self.model.pi.to_env_action(a)

        if not with_info:
            return a, a_env

        info = {
            'a': a,
            'a_env': a_env,
            'pi_std': pi.scale,
            'H': pi.entropy(),
        }
        return a, a_env, info

    def _to_env_action(self, a):
        return a.exp() if self.model.pi.action_scale is None else a * self.model.pi.action_scale

    @torch.no_grad()
    def evaluate(self, obs, a):
        q1 = self.model.Q1(obs, a)
        q2 = self.model.Q2(obs, a)
        q = torch.minimum(q1, q2)

        info = {
            'Q': q,
        }
        return q, info

    def update_pi_temp(self, batch):
        o_t = batch.o_t
        # ==> actor loss
        pi_t, e_t = self.model.pi(o_t)
        a_pi_t = pi_t.rsample()
        logp_pi_t = pi_t.log_prob(a_pi_t)

        log_temp_t = self.model.log_temp(e_t.detach())
        with torch.no_grad():
            temp_t = log_temp_t.exp()

        q_pi_t = torch.minimum(
            self.model.Q1(o_t, a_pi_t),
            self.model.Q2(o_t, a_pi_t)
        )
        loss_pi = temp_t * logp_pi_t - q_pi_t
        loss_pi = loss_pi.mean()

        # ==> regularization loss
        reg_scale = self.reg_loss_scale
        # These losses are non-zero only when over the boundaries
        env_action_scale = self.model.pi.action_scale
        if env_action_scale is None:
            # log-space actions
            mu_over_bound = torch.clamp_min(torch.abs(pi_t.loc) - 6.2, 0.0)
            std_over_bound = torch.clamp_min(torch.abs(pi_t.scale) - 2.5, 0.0)
            a_over_bound = 3.0 * torch.clamp_min(a_pi_t - 7.0, 0.0)
            loss_reg = mu_over_bound.exp() + std_over_bound.exp() + 0.1 * a_over_bound.exp()
        else:
            # linear scaled actions
            mu_over_bound = torch.clamp_min(pi_t.loc - 1500.0 / env_action_scale, 0.0)
            std_over_bound = (
                torch.clamp_min(pi_t.scale - 5.5, 0.0)
                + torch.clamp_min(-pi_t.scale - 5.5, 0.0)
            )
            a_over_bound = torch.clamp_min(a_pi_t - 1500.0 / env_action_scale, 0.0)
            loss_reg = mu_over_bound**2 + std_over_bound**2 + a_over_bound**2
        loss_reg = reg_scale * loss_reg.mean()

        loss = loss_pi + loss_reg

        self.optimizer['pi'].zero_grad()
        loss.backward()
        grad_norm = self.maybe_clip_grad_norm(self.model.trainable_parameters('pi'))
        self.optimizer['pi'].step()
        self.lr['pi'].step()

        # ==> temperature loss
        ent_tar = self.target_entropy.val
        loss_temp = -log_temp_t.exp() * (logp_pi_t.detach() + ent_tar)
        loss_temp = loss_temp.mean()

        self.optimizer['temp'].zero_grad()
        loss_temp.backward()
        self.maybe_clip_grad_norm(self.model.trainable_parameters('temp'))
        self.optimizer['temp'].step()
        self.lr['temp'].step()
        self.target_entropy.step()

        # save stats for logging
        with torch.no_grad():
            act = self.model.pi.to_env_action(a_pi_t)
            std = pi_t.scale
            ent = pi_t.entropy()
            nz_mask = act >= 0.5
            nz_act_ratio = torch.count_nonzero(nz_mask).item() / a_pi_t.numel()
            nz_act = act[nz_mask] if nz_act_ratio > 0 else 0.0
            nz_std = std[nz_mask] if nz_act_ratio > 0 else 0.0
            nz_entropy = ent[nz_mask] if nz_act_ratio else 0.0

        stats_keys = [
            'L_pi', 'Q', 'act', 'std', 'H',
            'act+%', 'act+', 'std+', 'H+',
            'grad_norm_pi', 'lr_pi', 'L_reg_pi',

            'L_t', 'lr_t', 'temp', 'H_t'
        ]
        stats_vals = [
            loss_pi, q_pi_t, act, std, ent,
            nz_act_ratio, nz_act, nz_std, nz_entropy,
            grad_norm, self.lr['pi'].val, loss_reg,

            loss_temp, self.lr['temp'].val, temp_t, self.target_entropy.val
        ]
        stats = dict(zip(stats_keys, stats_vals))
        return {k: np.mean(to_numpy(x)) for k, x in stats.items()}

    def update_q(self, batch):
        o_t, a_t, r_t, o_tn = batch.o_t, batch.a_t, batch.r_t, batch.o_tn
        # critic loss
        with torch.no_grad():
            pi_tn, e_tn = self.model.pi(o_tn)
            temp_tn = self.model.log_temp(e_tn).exp()

            a_tn = pi_tn.rsample()
            logp_tn = pi_tn.log_prob(a_tn)
            v_tn = torch.minimum(
                self.model.Q1_target(o_tn, a_tn),
                self.model.Q2_target(o_tn, a_tn)
            ) - temp_tn * logp_tn

            target_q_t = r_t + self.discount_gamma * v_tn

        q1_t = self.model.Q1(o_t, a_t)
        q2_t = self.model.Q2(o_t, a_t)
        loss_q1 = nn.functional.huber_loss(q1_t, target_q_t)
        loss_q2 = nn.functional.huber_loss(q2_t, target_q_t)
        loss_q = loss_q1 + loss_q2

        self.optimizer['q'].zero_grad()
        loss_q.backward()
        grad_norm = self.maybe_clip_grad_norm(self.model.trainable_parameters('q'))
        self.optimizer['q'].step()
        self.lr['q'].step()

        self.update_target(base=self.model.Q1, target=self.model.Q1_target)
        self.update_target(base=self.model.Q2, target=self.model.Q2_target)

        # save stats for logging
        stats_keys = [
            'L_q', 'grad_norm_q', 'lr_q', 'Q_tar'
        ]
        stats_vals = [
            loss_q, grad_norm, self.lr['q'].val, target_q_t
        ]
        stats = dict(zip(stats_keys, stats_vals))
        return {k: np.mean(to_numpy(x)) for k, x in stats.items()}

    def update(self, bsz: int, rb: EpisodicReplayBuffer):
        batch = rb.sample(bsz)

        stats = {}
        stats |= self.update_q(batch)
        stats |= self.update_pi_temp(batch)

        return stats

    def update_many(self, rb: EpisodicReplayBuffer, n_new_data: int):
        fr = rb.fill_rate ** 1.5
        bsz = self.batch_size
        utd = self.utd

        raw_updates = utd * n_new_data * fr / bsz
        n_updates = int(raw_updates)

        frac_prob = raw_updates - n_updates
        p_extra = maybe_with_generator(torch.rand, self.rng)(1).item()
        is_extra_update = p_extra < frac_prob
        n_updates += is_extra_update

        stats_hist = []
        for _ in range(n_updates):
            stats = self.update(bsz, rb)
            stats_hist.append(stats)
        
        return stats_hist


    @torch.no_grad()
    def update_target(self, base, target):
        lr = self.lr_target
        with torch.no_grad():
            for p, p_targ in zip(base.parameters(), target.parameters()):
                p_targ.data.lerp_(p.data, lr)

    def maybe_clip_grad_norm(self, parameters):
        max_norm = self.max_grad_norm if self.max_grad_norm is not None else 1e+6
        return nn.utils.clip_grad_norm_(parameters, max_norm=max_norm)


def sample_episode(env, agent, run_data):
    rb = run_data.replay_buffer
    logger = run_data.logger

    obs, _ = env.reset()
    rb.put(obs=obs)
    done = False

    while not done:
        a, a_env = agent.act(obs)
        obs_tn, reward, term_tn, trunc_tn, info = env.step(a_env)
        rb.put(obs=obs_tn, act=a, rew=reward)

        done = trunc_tn.flatten()[0] or term_tn.flatten()[0]
        obs = obs_tn

    n_exp_steps, n_rb_steps = rb.commit_episode()
    logger.accumulate(info['episode_extra_stats'], prefix='train')

    run_data.ep += 1
    run_data.step += n_exp_steps
    run_data.n_last_collected_steps = n_rb_steps


def train_iter(agent, run_data):
    stats_hist = agent.update_many(
        rb=run_data.replay_buffer,
        n_new_data=run_data.n_last_collected_steps,
    )
    if len(stats_hist) > 0:
        run_data.n_last_collected_steps = 0

    for stats in stats_hist:
        run_data.logger.accumulate(stats, prefix="agent")

    n_total_updates = run_data.replay_buffer.n_sampled
    run_data.logger.set_summary({'update': n_total_updates}, prefix="agent")


def train_epoch(env, agent, run_data, config):
    logger = run_data.logger
    n_episodes = config.run.n_episodes
    emb_schedule = config.embedding.schedule

    for i in range(n_episodes):
        sample_episode(env, agent, run_data)
        train_iter(agent, run_data)
        if emb_schedule is not None:
            if run_data.step // emb_schedule > run_data.last_emb_save_step // emb_schedule:
                _maybe_save_embedder(agent, run_data.step, config.log.name)
                run_data.last_emb_save_step = run_data.step
        
        logger.log(run_data.step, flush=True)

    logger.log(run_data.step, flush=True, force=True, prefix='train')
    
    
def _maybe_save_embedder(agent, step, run_name):
    out_dir = Path("runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for name, module in [
        ('pi',  agent.model.pi.encoder),
        ('q1',  agent.model.Q1.encoder),
        ('q2',  agent.model.Q2.encoder),
    ]:
        embedder = module.embedder
        if embedder is None:
            return
        path = out_dir / f"embedder_{name}_step_{step}.pt"
        torch.save({'embedder': embedder.state_dict(), 'step': step}, path)
        print(f"[ITEM_EMB] Saved embedder_{name} -> {path}")


def eval_epoch(env, agent, run_data, config, prefix='eval'):
    logger = run_data.logger
    eval_config = config.eval
    uenv = env.unwrapped

    stats = defaultdict(list)
    
    ids_np = np.array(eval_config.pairs)
    ids = to_torch(ids_np, device=agent.device, copy=True)

    # reset state and set eval time limits
    train_time_limits = uenv.set_time_limits(save_state=True, full_history=True)
    obs, _ = env.reset()
    done = False

    while not done:
        a, a_env, pi_info = agent.act(obs, greedy=True, soft_greedy=True, with_info=True)
        _, q_info = agent.evaluate(obs, a)

        obs_tn, reward, term_tn, trunc_tn, info = env.step(a_env)

        torch_stats = pi_info | q_info
        np_stats = {
            'demand': uenv.ep_state.last_demand,
            'inv': uenv.ep_state.inventory,
            'inv_tr': uenv.ep_state.inventory_in_transit_sum,
        }
        step_stats = {k: v.flatten()[ids].numpy(force=True) for k, v in torch_stats.items()}
        step_stats |= {k: v.flatten()[ids_np] for k, v in np_stats.items()}
        
        for k, v in step_stats.items():
            stats[k].append(v)

        done = trunc_tn.flatten()[0] or term_tn.flatten()[0]
        obs = obs_tn

    logger.accumulate(info['episode_extra_stats'], prefix=prefix)

    # 2d arrays (T, ids) -> (ids, T) -> split dicts by id {id: {...}}
    stats = {k: np.array(v).T for k, v in stats.items()}
    stats = {
        str(id): {k: v[i] for k, v in stats.items()}
        for i, id in enumerate(ids_np)
    }

    import matplotlib.pyplot as plt

    def _plt(ys, fig_num, is_bar_plot):
        assert ys.ndim == 1
        fig = plt.figure(num=fig_num+1, clear=True)
        ax = fig.subplots()
        if is_bar_plot:
            ax.bar(np.arange(ys.size), ys)
        else:
            ax.plot(ys)
        return fig

    bar_plot = {'a', 'a_env', 'demand'}
    stats = {
        id: {
            k: _plt(v, fig_num=j*len(id_stats) + i, is_bar_plot=k in bar_plot)
            for i, (k, v) in enumerate(id_stats.items())
        }
        for j, (id, id_stats) in enumerate(stats.items())
    }
    logger.log(run_data.step, metrics=stats, prefix=prefix, flush=True, force=True)

    # reset state again
    obs, _ = env.reset()
    env.unwrapped.set_time_limits(save_state=False, **train_time_limits)

def run_experiment(config, env, env_test, agent, nz_mask):
    n_epochs = config.run.n_epochs
    rb_rng = torch.Generator().manual_seed(config.seed)

    run_data = SimpleNamespace(
        step=0, ep=0,
        replay_buffer=None,
        logger=start_logger(config),
        last_emb_save_step=0,   # item_emb
    )
    run_data.replay_buffer = get_episodic_replay_buffer(
        max_size=config.run.rb_size, rng=rb_rng, nz_mask=nz_mask, device=agent.device
    )

    obs_t, _, = env.reset(seed=config.seed)

    eval_epoch(env=env, agent=agent, run_data=run_data, config=config, prefix='eval/train')
    eval_epoch(env=env_test, agent=agent, run_data=run_data, config=config, prefix='eval/test')
    
    for epoch in range(1, n_epochs + 1):
        train_epoch(env=env, agent=agent, run_data=run_data, config=config)
        eval_epoch(env=env, agent=agent, run_data=run_data, config=config, prefix='eval/train')
        eval_epoch(env=env_test, agent=agent, run_data=run_data, config=config, prefix='eval/test')
