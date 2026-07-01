from __future__ import annotations

import os
from collections import defaultdict
from functools import partial
from types import SimpleNamespace
from typing import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, LogNormal, RelaxedBernoulli

from rl_for_im.utils.lambda_return import LambdaReturn, RlFlags, to_flags
from rl_for_im.utils.logging import start_logger
from rl_for_im.utils.nn_modules import FiLM
from rl_for_im.utils.torch import (
    make_layers, DynamicLearningRateScaler, init_layer, to_torch,
    ValueDependentDecay, symlog, huber_from_diff, to_numpy
)


class Model(nn.Module):
    def __init__(
            self, *,
            obs_size: int,
            obs_encoder: Sequence[int] = (),
            ix_two_hot_id: int = None,
            embedder: Sequence[int] = (),

            mem_hidden_size: int,
            mem_skip_connection: bool = False,
            is_lstm: bool = False,

            body_shared: Sequence[int] = (),
            body_separate: Sequence[int] = (),
            body_skip_connection: bool = False,

            action_size: int,

            use_occ_head: bool = False, occ_init_bias=None, mu_init_bias=None,
            pi_occ_soft: bool = False, pi_occ_temp: float = None, pi_occ_temp_decay: dict = None,
            pi_log_std_type: str = 'shared',
            pi_log_std_detach_emb: bool = False,
            pi_magn_exp_base: float = None,

            pi_magn_shift: float = 0.0,

            value_counterfactual: bool = False,

            dtype=torch.float32,
    ):
        super().__init__()
        # TODO: support seeded initialisation

        self.obs_size = obs_size
        self.action_size = action_size

        make_layers_ = partial(make_layers)

        if occ_init_bias is not None:
            occ_init_bias = to_torch(occ_init_bias)
        if mu_init_bias is not None:
            mu_init_bias = to_torch(mu_init_bias)

        self.use_separate_embeddings = ix_two_hot_id is not None
        # [optional] obs_size -> enc_size
        if not self.use_separate_embeddings:
            # single optional encoder
            enc_size, self.encoder = make_layers_(
                name='Encoder', input_size=obs_size, layers=obs_encoder
            )
        else:
            # split obs into two parts. The second part (two-hot ids) is
            # embedded via separate encoder and then modulates 1st part via FiLM layer.
            # The output of the whole encoding part is still enc_size

            # ix splits obs into p1 (before ids) and p2 (ids),
            # NB: requires ids two-hot to be the last part of the obs
            self.ix_two_hot_id = ix_two_hot_id
            obs_size_p1 = ix_two_hot_id
            obs_size_p2_two_hot = obs_size - ix_two_hot_id

            # [optional] input_size -> enc_size
            enc_size, self.encoder = make_layers_(
                name='Encoder', input_size=obs_size_p1, layers=obs_encoder
            )

            embeddings_size, self.embedder = make_layers_(
                name='Embedder', input_size=obs_size_p2_two_hot,
                layers=embedder
            )
            self.film_modulator = FiLM(modulator_dim=embeddings_size, base_dim=enc_size).to(dtype)
            print('FiLM: ', self.film_modulator)

        # enc_size -> hid_size
        self.is_lstm = is_lstm
        f_rnn = nn.LSTMCell if self.is_lstm else nn.GRUCell
        self.rnn = init_layer(
            f_rnn(enc_size, mem_hidden_size, dtype=dtype),
            std=1.0, bias=0.0
        )
        print('Memory: ', self.rnn)

        # body input is the input state for RL part,
        #   it aggregates observation + rnn state
        body_input_size = mem_hidden_size

        # [optional] skip connection from input to body bypassing rnn,
        #   and is added to rnn output
        self.skip_conn = None
        self.skip_conn_option = None
        if mem_skip_connection:
            if self.encoder is None:
                # no encoder: input_size -> hid_size (+ rnn output)
                self.skip_conn_option = 0
                _, self.skip_conn = make_layers_(
                    name='Mem skip connection', input_size=obs_size, layers=[mem_hidden_size],
                )

            elif enc_size != mem_hidden_size:
                # has encoder, rnn input and hidden has diff size.
                #   I expect hidden > input ==> add projection layer to rnn and skip conn
                #   from enc to the output of the projection layer
                self.skip_conn_option = 1
                body_input_size, self.skip_conn = make_layers_(
                    name='Mem output projection', input_size=mem_hidden_size, layers=[enc_size],
                )
            else:
                # has encoder, enc_size == hid_size ==> can pass enc via skip connection
                #   w/o any additional layers
                self.skip_conn_option = 2
                print(f"Mem skip connection: direct from enc to body due to same size {enc_size}")

        body_output_size, self.shared_body = make_layers_(
            name="Shared body", input_size=body_input_size, layers=body_shared
        )

        # There we [optionally] split the shared body into 2+ separate
        # bodies (value and policy), but each body may have multiple heads
        val_enc_size, self.val_body = make_layers_(
            name='Value body', input_size=body_output_size, layers=body_separate
        )

        assert not (value_counterfactual and not use_occ_head), f'Counterfactual requires occ head'
        self.value_counterfactual = value_counterfactual
        val_size = 2 if self.value_counterfactual else 1
        _, self.val_head = make_layers_(
            name='Value head', input_size=val_enc_size, layers=[val_size], out_logits=True, std=1.0
        )

        pi_enc_size, self.pi_body = make_layers_(
            name='Policy body', input_size=body_output_size, layers=body_separate
        )

        self.use_occ_head = use_occ_head
        if self.use_occ_head:
            # NB: not tested if it is a good idea to have separate body for occ head,
            # could reuse policy body
            pi_occ_enc_size, self.pi_occ_body = make_layers_(
                name='Policy Non-Zero Occurence body', input_size=body_output_size,
                layers=body_separate
            )
            _, self.pi_occ_head = make_layers_(
                name='Policy Non-Zero Occurrence Bernoulli head', input_size=pi_occ_enc_size,
                layers=[action_size], out_logits=True, std=0.01, bias=occ_init_bias,
            )

            self.pi_occ_soft = pi_occ_soft
            if self.pi_occ_soft:
                self.pi_occ_temp_scale = ValueDependentDecay(
                    pi_occ_temp, name="pi_occ temp", **pi_occ_temp_decay
                )

        _, self.pi_head_mu = make_layers_(
            name='Policy head magnitude mu (mean)', input_size=pi_enc_size, layers=[action_size],
            out_logits=True, std=0.1, bias=mu_init_bias
        )
        assert pi_magn_exp_base is None, "It's subtly broken rn!"
        self.pi_magn_exp_base = 1.0 if pi_magn_exp_base is None else float(np.log(pi_magn_exp_base))
        self.pi_magn_shift = pi_magn_shift
        if not self.use_occ_head:
            assert self.pi_magn_shift < 0.5, 'Allow non-ZI policy to order round(x) = 0, i.e. <0.5'

        self.pi_log_std_type = pi_log_std_type
        if self.pi_log_std_type == 'shared':
            # learnable shared single param (=no conditioning on pairs or anything)
            self.pi_head_log_std = nn.Parameter(torch.full((1, action_size), 0.01, dtype=dtype))
            print('Policy head log std: shared single param')
        elif self.pi_log_std_type == 'embeddings':
            # single param for each pair (=conditioned directly on embeddings)
            # ==> embedder should be presented
            assert self.use_separate_embeddings
            _, self.pi_head_log_std = make_layers_(
                name='Policy head log std', input_size=embeddings_size, layers=[action_size],
                out_logits=True, std=0.01
            )
            self.pi_log_std_detach_emb = pi_log_std_detach_emb
        elif self.pi_log_std_type == 'head':
            # fully state-conditioned std (=a separate policy head)
            _, self.pi_head_log_std = make_layers_(
                name='Policy head log std', input_size=pi_enc_size, layers=[action_size],
                out_logits=True, std=0.01
            )
        else:
            raise ValueError(self.pi_log_std_type)

        self.body_skip = False
        if body_skip_connection:
            body_skip_compatible = pi_enc_size == val_enc_size == body_input_size
            body_non_empty = len(body_shared) + len(body_separate) > 0
            self.body_skip = body_skip_compatible and body_non_empty

    @torch.no_grad()
    def evaluate(self, x, state=None):
        if self.value_counterfactual:
            _, _, info = self(x, state)
            return {'v': info['v']}

        h, state, id_emb = self._encode(x, state)
        z = _fw(self.shared_body, h)
        return self._get_val(z, h)

    def forward(self, x, state=None):
        h, state, id_emb = self._encode(x, state)
        z = _fw(self.shared_body, h)

        val = self._get_val(z, h)
        if self.use_occ_head:
            pi = self._get_policy_zi(z, h, id_emb)
        else:
            pi = self._get_policy(z, h, id_emb)

        info = pi | val
        if self.value_counterfactual:
            v = info.pop('v')
            nz_mask = pi['nz_hard'].bool()
            v_z, v_nz = v[..., 0].unsqueeze(-1), v[..., 1].unsqueeze(-1)
            p_nz = pi['p_nz']
            v_mix = (1 - p_nz) * v_z + p_nz * v_nz
            info['v'] = v_mix
            info['v_counter'] = v
            info['v_z'] = v_z
            info['v_nz'] = v_nz
            info['v_act'] = torch.where(nz_mask, v_nz, v_z)

        act = info['act']
        return act, state, info

    def _get_policy(self, z, h, id_emb):
        # z — body state, h — mem output, id_emb — pairs' embeddings
        pi_magn_data = self._get_magn_policy(z, h, id_emb)
        pi = pi_magn_data

        pi_magn = pi.pop('pi_magn')
        magn = pi_magn.sample()
        pi_magn_logprob = pi_magn.log_prob(magn)
        pi_magn_entropy = pi_magn.entropy()
        magn_shifted = self.pi_magn_shift + magn

        # NB: .sample() methods do not have grads enabled => nz, magn are detached
        action = magn_shifted

        pi |= {
            'magn': magn,
            'magn_shifted': magn_shifted,
            'pi_magn_logprob': pi_magn_logprob,
            'pi_magn_entropy': pi_magn_entropy,
            'act': action,
        }
        return pi

    def _get_policy_zi(self, z, h, id_emb):
        # z — body state, h — mem output, id_emb — pairs' embeddings
        pi_occ_data = self._get_occ_policy(z, h)
        pi_magn_data = self._get_magn_policy(z, h, id_emb)
        pi = pi_occ_data | pi_magn_data

        pi_occ = pi.pop('pi_occ')
        if self.pi_occ_soft:
            pi_occ_soft = pi.pop('pi_occ_soft')
            nz = pi_occ_soft.sample()
            nz_hard = (nz > 0.5).float()
            p_nz = pi_occ_soft.probs
            pi_occ_logprob = pi_occ_soft.log_prob(nz)
            pi_occ_entropy = pi_occ.entropy()
        else:
            nz = pi_occ.sample()
            nz_hard = nz
            p_nz = pi_occ.probs
            pi_occ_logprob = pi_occ.log_prob(nz)
            pi_occ_entropy = pi_occ.entropy()

        pi_magn = pi.pop('pi_magn')
        magn = pi_magn.sample()
        pi_magn_logprob = pi_magn.log_prob(magn)
        pi_magn_entropy = pi_magn.entropy()
        magn_shifted = self.pi_magn_shift + magn

        # NB: .sample() methods do not have grads enabled => nz, magn are detached
        action = nz * magn_shifted

        pi |= {
            'nz': nz,
            'nz_hard': nz_hard,
            'p_nz': p_nz.detach(),
            'pi_occ_logprob': pi_occ_logprob,
            'pi_occ_entropy': pi_occ_entropy,
            'magn': magn,
            'magn_shifted': magn_shifted,
            'pi_magn_logprob': pi_magn_logprob,
            'pi_magn_entropy': pi_magn_entropy,
            'act': action,
        }
        return pi

    def _get_magn_policy(self, z, h, id_emb):
        # z — body state, h — mem output, id_emb — pairs' embeddings
        u = _fw(self.pi_body, z)
        if self.body_skip:
            u = u + h
        pi_mu = self.pi_head_mu(u)
        pi_mu = torch.clamp(pi_mu, -12.0, 12.0)

        if self.pi_log_std_type == 'shared':
            pi_log_std = self.pi_head_log_std
        elif self.pi_log_std_type == 'embeddings':
            # NB: not tested, but I'm almost sure we do not want affect
            # embeddings by the grads from std
            id_emb_ = id_emb.detach() if self.pi_log_std_detach_emb else id_emb
            pi_log_std = self.pi_head_log_std(id_emb_)
        else:
            pi_log_std = self.pi_head_log_std(u)

        # works similar to ReLU ==> (0, +inf)
        pi_std = nn.functional.softplus(pi_log_std)
        pi_std = torch.clamp(pi_std, 1e-6, 3.0)

        # temperature/“base” shrink: transform from exp base to another base
        # (e.g. log(1.25) ~= 0.22). Probably doesn't affect much, just rescales
        # the space w/ const making it grow slower
        tau = self.pi_magn_exp_base
        if tau != 1.0:
            pi_mu = pi_mu * tau
            pi_std = pi_std * tau

        # expand in case it's a shared param (distr init will do it too, but I do it explicitly)
        pi_std = pi_std.expand_as(pi_mu)

        pi_magn = {
            'pi_magn_mu': pi_mu,
            'pi_magn_std': pi_std,
            'pi_magn': LogNormal(pi_mu, pi_std),
        }
        return pi_magn

    def _get_occ_policy(self, z, h):
        # z — body state, h — mem output
        assert self.use_occ_head
        u = _fw(self.pi_occ_body, z)
        if self.body_skip:
            u = u + h
        pi_occ_logits = self.pi_occ_head(u)
        pi_occ_logits = torch.clamp(pi_occ_logits, -13.0, 13.0)

        pi_occ = {
            'pi_occ_logits': pi_occ_logits,
            'pi_occ': Bernoulli(logits=pi_occ_logits)
        }
        if self.pi_occ_soft:
            temp_scale = self.pi_occ_temp_scale.val
            temp_scale = to_torch(temp_scale, device=pi_occ_logits.device)
            pi_occ_soft = RelaxedBernoulli(temperature=temp_scale, logits=pi_occ_logits)
            pi_occ['pi_occ_soft'] = pi_occ_soft
        return pi_occ

    def _get_val(self, z, h):
        # z — body state, h — mem output
        u = _fw(self.val_body, z)
        if self.body_skip:
            u = u + h
        return {
            'v': self.val_head(u)
        }

    def sample_actions(self, x, state=None, num_samples=1):
        h, state, id_emb = self._encode(x, state)
        z = _fw(self.shared_body, h)
        pi_occ = self._get_occ_policy(z, h)
        pi_magn = self._get_magn_policy(z, h, id_emb)

        nz = pi_occ.sample((num_samples,))
        magn = pi_magn.sample((num_samples,))
        actions = nz * magn
        return actions

    def _encode(self, obs, state):
        if not self.use_separate_embeddings:
            x = symlog(obs)
            e = _fw(self.encoder, x)

            id_emb = None
        else:
            x = symlog(obs[:, :self.ix_two_hot_id])
            two_hot_id = obs[:, self.ix_two_hot_id:]

            pre_e = _fw(self.encoder, x)
            id_emb = _fw(self.embedder, two_hot_id)

            e = self.film_modulator(pre_e, id_emb)

        state = self.rnn(e, state)
        h = state[0] if self.is_lstm else state

        if self.skip_conn_option is None:
            # no skip connection
            u = h

        elif self.skip_conn_option == 0:
            # add mlp(input) to rnn hidden
            u = h + self.skip_conn(x)

        elif self.skip_conn_option == 1:
            # add enc to proj(rnn hidden)
            rnn_proj = self.skip_conn
            u = rnn_proj(h) + e

        elif self.skip_conn_option == 2:
            # enc_size == hid_size ==> simple skip conn from enc to rnn hidden
            u = h + e

        # noinspection PyUnboundLocalVariable
        return u, state, id_emb

    def reset_state(self, state, reset_mask):
        if not torch.any(reset_mask) or state is None:
            return state

        keep_mask = torch.logical_not(reset_mask).float().view(-1, 1)

        def _reset(h):
            # return torch.where(reset_mask, 0.0, h)
            return h * keep_mask

        return (_reset(state[0]), _reset(state[1])) if self.is_lstm else _reset(state)

    def detach_state(self, state):
        if state is None:
            return state
        return (state[0].detach(), state[1].detach()) if self.is_lstm else state.detach()


def _fw(module, x):
    """Call module if it's not None or return input untouched."""
    return module(x) if module is not None else x


class Agent(nn.Module):
    def __init__(
            self, *,
            model: Model,

            # learning
            learning_rate: float, lr_decay: dict,
            adamw_betas: tuple[float, float] = (0.9, 0.999),
            max_grad_norm: float = None,

            # RL/Losses
            discount_gamma: float = 0.99,
            gae_lambda: float = None,
            td_err_clip_value: float = None,
            normalize_advantage: bool = False,

            val_loss_scale: float = 0.25,
            ent_loss_scale: float = 0.1, ent_occ_scale: float = 1.0, ent_loss_scale_decay: dict,
            adv_occ_unbiased: bool = False,
            reg_loss_scale: float = 1e-2,

            # general
            device=None,
            seed: int = None,
            dtype=torch.float32,
    ):
        super().__init__()
        # TODO: support random seeding

        self.device = device
        self.obs_size = model.obs_size
        self.action_size = model.action_size

        self.model = model.to(device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, betas=adamw_betas
        )
        self.lr_scheduler = DynamicLearningRateScaler(
            self.optimizer, learning_rate, lr_decay=lr_decay
        )
        self.max_grad_norm = max_grad_norm

        self.discount_gamma = discount_gamma
        self.lambda_return = LambdaReturn(discount_gamma, gae_lambda)

        self.td_err_clip_value = td_err_clip_value
        self.normalize_advantage = normalize_advantage
        self.val_loss_scale = val_loss_scale

        self.ent_occ_scale = ent_occ_scale
        self.ent_loss_scale = ValueDependentDecay(
            ent_loss_scale, name="L_h scale", **ent_loss_scale_decay
        )
        self.adv_occ_unbiased = adv_occ_unbiased
        self.reg_loss_scale = reg_loss_scale

    def forward(self, x, state=None):
        # outer no_grads have higher priority: to have an ability to
        # calc in no_grad mode something during training
        enable_grads = torch.is_grad_enabled() and self.training
        with torch.set_grad_enabled(enable_grads):
            return self.model(x, state)

    @torch.no_grad()
    def evaluate(self, x, state=None):
        return self.model.evaluate(x, state)

    @torch.no_grad()
    def sample_actions(self, x, state=None, num_samples=1):
        return self.model.sample_actions(x, state, num_samples)

    # noinspection PyPep8Naming
    def update(self, batch):
        return self._update_zi(batch) if self.model.use_occ_head else self._update(batch)

    # noinspection PyPep8Naming
    def _update_zi(self, batch):
        def _concat(x):
            return torch.concat(x, 0)

        flags = _concat(batch.flags)
        # we exclude T -> 0 between-two-episodes transitions
        enabled = torch.logical_not(flags & RlFlags.RESET)

        def _prepare(*keys):
            """Get values from the batch by the keys -> concat each to tensor -> filter."""
            return (_concat(x)[enabled] for x in batch.get(*keys))

        V, G = _prepare('v', 'lambda_ret')
        nz, p_nz, magn = _prepare('nz', 'p_nz', 'magn')
        pi_occ_logprob, pi_magn_logprob = _prepare('pi_occ_logprob', 'pi_magn_logprob')
        pi_occ_entropy, pi_magn_entropy = _prepare('pi_occ_entropy', 'pi_magn_entropy')
        pi_occ_logits, pi_magn_mu = _prepare('pi_occ_logits', 'pi_magn_mu')

        assert V.requires_grad and not G.requires_grad
        assert pi_occ_logprob.requires_grad and pi_magn_logprob.requires_grad
        assert pi_occ_entropy.requires_grad and pi_magn_entropy.requires_grad
        assert not nz.requires_grad and not p_nz.requires_grad
        assert pi_occ_logits.requires_grad and pi_magn_mu.requires_grad

        td_err = self.get_maybe_clipped_td_err(G, V)
        log_pi = pi_occ_logprob + nz * pi_magn_logprob

        A = td_err.detach()
        A_ = self.maybe_normalize_advantage(A)
        pi_loss = -torch.mean(log_pi * A_)

        if self.model.value_counterfactual:
            # V in this mode is a V_mix(s) = E[Q_occ(s, occ state)], i.e. expected value
            # V_act is values corresponding to the hard gate states selected for the rollout
            V_act, V_nz, V_z = _prepare('v_act', 'v_nz', 'v_z')
            td_err_counter = self.get_maybe_clipped_td_err(G, V_act)
            td_err = td_err + 0.1 * td_err_counter

            # => increases p_nz if A_gate > 0
            A_gate = (V_nz - V_z).detach()
            A_gate_ = self.maybe_normalize_advantage(A_gate)
            pi_occ_loss = -torch.mean(pi_occ_logprob * A_gate_)

            if self.adv_occ_unbiased:
                nz_hard, = _prepare('nz_hard')
                A_magn = (G - V_nz).detach()
                nz_mask = nz_hard.bool()
                A_magn_ = self.maybe_normalize_advantage(A_magn[nz_mask])
                pi_magn_logprob_ = pi_magn_logprob[nz_mask]
                pi_magn_loss = -torch.mean(pi_magn_logprob_ * A_magn_)
            else:
                A_magn = td_err.detach()
                nz_mask = (nz > 1e-2)
                A_magn_ = self.maybe_normalize_advantage(A_magn[nz_mask])
                nz_, pi_magn_logprob_ = nz[nz_mask], pi_magn_logprob[nz_mask]
                pi_magn_loss = -torch.mean(nz_ * pi_magn_logprob_ * A_magn_)

            pi_loss = pi_loss + 0.1 * pi_occ_loss + 0.01 * pi_magn_loss

        v_scale = self.val_loss_scale
        v_loss = v_scale * huber_from_diff(td_err)

        # entropy loss
        h_occ_scale = self.ent_occ_scale
        # correct eq: H = H_occ + p_nz * H_magn, but relative rescaling also added
        entropy = h_occ_scale * pi_occ_entropy + p_nz * pi_magn_entropy
        h_scale = self.ent_loss_scale.val
        h_loss = -h_scale * entropy.mean()

        # regularization loss
        reg_scale = self.reg_loss_scale
        # These losses are non-zero only when over the boundaries
        occ_over_bound = torch.clamp_min(torch.abs(pi_occ_logits) - 6.0, 0.0)
        mu_over_bound = torch.clamp_min(torch.abs(pi_magn_mu) - 6.2, 0.0)
        reg_loss = occ_over_bound ** 2 + mu_over_bound ** 2
        reg_loss = reg_scale * reg_loss.mean()

        loss = pi_loss + v_loss + h_loss + reg_loss

        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = self.maybe_clip_grad_norm()
        self.optimizer.step()

        self.lr_scheduler.step()
        self.ent_loss_scale.step()
        if self.model.pi_occ_soft:
            self.model.pi_occ_temp_scale.step()

        # save stats for logging
        stats_hist = {}
        with torch.no_grad():
            act, std = _prepare('act', 'pi_magn_std')
            nz_mask = act >= 0.5
            nz_act_ratio = torch.count_nonzero(nz_mask) / act.numel()
            nz_act_mean = act[nz_mask] if nz_act_ratio > 0 else 0.0
            nz_std_mean = std[nz_mask] if nz_act_ratio > 0 else 0.0
            nz_pi_magn_entropy = pi_magn_entropy[nz_mask] if nz_act_ratio else 0.0

        stats_keys = [
            'L', 'L_pi', 'L_v', 'L_h', 'A', 'V', 'act', 'H', 'L_reg', 'act+%',
            'std', 'occ', 'act+', 'std+',
            'H_occ', 'H_magn', 'H_magn+',
            'grad_norm', 'lr', 'L_h scale',
        ]
        stats_vals = [
            loss, pi_loss, v_loss, h_loss, A, V, act, entropy, reg_loss, nz_act_ratio,
            std, pi_occ_logits, nz_act_mean, nz_std_mean,
            pi_occ_entropy, pi_magn_entropy, nz_pi_magn_entropy,
            grad_norm, self.lr_scheduler.lr, self.ent_loss_scale.val
        ]
        stats_hist |= dict(zip(stats_keys, stats_vals))
        if self.model.pi_occ_soft:
            stats_hist['pi_occ temp'] = self.model.pi_occ_temp_scale.val
        if self.model.value_counterfactual:
            stats_hist['td_err_counter'] = td_err_counter
            stats_hist['A_gate'] = A_gate
            stats_hist['A_magn'] = A_magn_
            stats_hist['L_pi_occ'] = pi_occ_loss
            stats_hist['L_pi_magn'] = pi_magn_loss
            mae_z = (G - V_z).abs().mean()
            mae_nz = (G - V_nz).abs().mean()
            stats_hist['|G-V_z|'] = mae_z
            stats_hist['|G-V_nz|'] = mae_nz

        return {k: np.mean(to_numpy(x)) for k, x in stats_hist.items()}

    # noinspection PyPep8Naming
    def _update(self, batch):
        def _concat(x):
            return torch.concat(x, 0)

        flags = _concat(batch.flags)
        # we exclude T -> 0 between-two-episodes transitions
        enabled = torch.logical_not(flags & RlFlags.RESET)

        def _prepare(*keys):
            """Get values from the batch by the keys -> concat each to tensor -> filter."""
            return (_concat(x)[enabled] for x in batch.get(*keys))

        V, G = _prepare('v', 'lambda_ret')
        magn, pi_magn_mu  = _prepare('magn', 'pi_magn_mu')
        pi_magn_logprob, pi_magn_entropy = _prepare('pi_magn_logprob', 'pi_magn_entropy')

        assert V.requires_grad and not G.requires_grad
        assert pi_magn_logprob.requires_grad and pi_magn_entropy.requires_grad
        assert not magn.requires_grad and pi_magn_mu.requires_grad

        td_err = self.get_maybe_clipped_td_err(G, V)
        log_pi = pi_magn_logprob

        A = td_err.detach()
        A_ = self.maybe_normalize_advantage(A)
        pi_loss = -torch.mean(log_pi * A_)

        v_scale = self.val_loss_scale
        # v_loss = v_scale * torch.square(td_err).mean()
        v_loss = v_scale * huber_from_diff(td_err)

        # entropy loss
        entropy = pi_magn_entropy
        h_scale = self.ent_loss_scale.val
        h_loss = -h_scale * entropy.mean()

        # regularization loss
        reg_scale = self.reg_loss_scale
        # These losses are non-zero only when over the boundaries
        mu_over_bound = torch.clamp_min(torch.abs(pi_magn_mu) - 8.0, 0.0)
        reg_loss = mu_over_bound ** 2
        reg_loss = reg_scale * reg_loss.mean()

        loss = pi_loss + v_loss + h_loss + reg_loss

        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = self.maybe_clip_grad_norm()
        self.optimizer.step()

        self.lr_scheduler.step()
        self.ent_loss_scale.step()

        # save stats for logging
        stats_hist = {}
        with torch.no_grad():
            act, std = _prepare('act', 'pi_magn_std')
            nz_mask = act >= 0.5
            nz_act_ratio = torch.count_nonzero(nz_mask) / act.numel()
            nz_act_mean = act[nz_mask] if nz_act_ratio > 0 else 0.0
            nz_std_mean = std[nz_mask] if nz_act_ratio > 0 else 0.0
            nz_pi_magn_entropy = pi_magn_entropy[nz_mask] if nz_act_ratio else 0.0

        stats_keys = [
            'L', 'L_pi', 'L_v', 'L_h', 'A', 'V', 'act', 'H', 'L_reg', 'act+%',
            'std', 'act+', 'std+',
            'H_magn', 'H_magn+',
            'grad_norm', 'lr', 'L_h scale',
        ]
        stats_vals = [
            loss, pi_loss, v_loss, h_loss, A, V, act, entropy, reg_loss, nz_act_ratio,
            std, nz_act_mean, nz_std_mean,
            pi_magn_entropy, nz_pi_magn_entropy,
            grad_norm, self.lr_scheduler.lr, self.ent_loss_scale.val
        ]
        stats_hist |= dict(zip(stats_keys, stats_vals))
        return {k: np.mean(to_numpy(x)) for k, x in stats_hist.items()}

    # noinspection PyPep8Naming
    def maybe_normalize_advantage(self, A):
        if self.normalize_advantage and A.numel() > 0:
            return (A - A.mean()) / (A.std() + 1e-8)
        return A

    def maybe_clip_grad_norm(self):
        max_norm = self.max_grad_norm if self.max_grad_norm is not None else 1e+6
        return nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_norm)

    # noinspection PyPep8Naming
    def get_maybe_clipped_td_err(self, G, V):
        eps = self.td_err_clip_value
        if eps is not None:
            with torch.no_grad():
                G = torch.clamp(G, V - eps, V + eps)
        return G - V

    def reset_state(self, state, reset_mask):
        reset_mask = to_torch(reset_mask, device=self.device, copy=False)
        return self.model.reset_state(state, reset_mask)

    def detach_state(self, state):
        return self.model.detach_state(state)


class Batch(SimpleNamespace):
    def __init__(self, n_envs, n_steps):
        super().__init__()
        self.shape = (n_steps, n_envs)
        self.n_steps, self.n_envs = n_steps, n_envs
        self.size = n_steps * n_envs

        # pre-init these since they will be accessed before/outside
        # the initialization via `put` method
        self.v = []
        self.lambda_ret = []
        # self.a = []
        # self.logprob = []
        # self.entropy = []
        # self.r = []
        # self.flags = []
        # self.std = []
        # self.occ = []
        #
        # self.reg_loss = []

    @property
    def is_empty(self):
        return len(self.v) == 0

    def put(self, **kwargs):
        for k, v in kwargs.items():
            self.__dict__.setdefault(k, []).append(v)

    def get(self, *keys):
        return (self.__dict__[k] for k in keys)

    def clear(self):
        for _, v in self.__dict__.items():
            if isinstance(v, list):
                v.clear()


class State:
    def __init__(self):
        self.obs = None
        self.mem_state = None


def sample_batch(env, agent, run_data):
    batch = run_data.batch
    state = run_data.state
    logger = run_data.logger

    n_steps, n_envs = batch.shape
    obs, mem_state = state.obs, state.mem_state
    assert batch.is_empty

    for i in range(n_steps):
        a, state, agent_info = agent(obs, mem_state)
        obs_tn, reward, term_tn, trunc_tn, info = env.step(a)

        reset_tn = to_torch(info['reset_mask'], device=agent.device)
        flags = to_flags(term=term_tn, trunc=trunc_tn, reset=reset_tn)

        batch.put(r=reward, flags=flags, **agent_info)
        # log env stats
        maybe_episode_stats = info.get("episode_extra_stats", None)
        logger.accumulate(maybe_episode_stats, prefix='train')

        obs = obs_tn
        mem_state = agent.reset_state(mem_state, reset_tn)

    # save state, note memory state detach
    state.obs, state.mem_state = obs, agent.detach_state(mem_state)

    # get value-based backups for lambda returns for the last step computation
    # NB: notice no-grad and no mem state mutation! Next batch, we will call
    #   an agent with the same input, but w/ updated model and grads enabled
    agent_info = agent.evaluate(obs, mem_state)
    batch.put(**agent_info)

    agent.lambda_return(
        V=batch.v, r=batch.r, flags=batch.flags, G=batch.lambda_ret, t=batch.n_steps
    )
    batch.r.clear()
    # pop the T+1'th value, used for lambda-return calc, to unify the stored shape (NSteps, NEnvs)
    batch.v.pop()


def train_batch(agent, batch, run_data):
    loss_stats = agent.update(batch)
    run_data.logger.accumulate(loss_stats, prefix="train")


def train_epoch(env, agent, run_data, config):
    logger = run_data.logger
    batch = run_data.batch
    n_batches = config.run.n_batches

    for i in range(n_batches):
        sample_batch(env, agent, run_data)
        train_batch(agent, batch, run_data)

        batch.clear()
        run_data.step += batch.size
        logger.log(run_data.step, flush=True)

    logger.log(run_data.step, flush=True, force=True, prefix='train')


def eval_epoch(env, agent, run_data, config, prefix='eval'):
    logger = run_data.logger
    eval_config = config.eval
    uenv = env.unwrapped
    agent.eval()

    stats = defaultdict(list)
    ids_np = np.array(eval_config.pairs)
    ids = to_torch(ids_np, device=agent.device, copy=True)

    # reset state and set eval time limits
    train_time_limits = uenv.set_time_limits(save_state=True, full_history=True)
    obs, _ = env.reset()
    mem_state = None
    while True:
        a, state, agent_info = agent(obs, mem_state)
        obs_tn, reward, term_tn, trunc_tn, info = env.step(a)

        torch_stats = {
            'a': a, 'v': agent_info['v'], 'std': agent_info['pi_magn_std'], 'r': reward
        }
        if agent.model.use_occ_head:
            torch_stats['occ log(p)'] = agent_info['pi_occ_logprob']
            torch_stats['h_occ'] = agent_info['pi_occ_entropy']
        np_stats = {
            'demand': uenv.ep_state.last_demand,
            'inv': uenv.ep_state.inventory,
            'inv_tr': uenv.ep_state.inventory_in_transit_sum,
        }
        step_stats = {k: v.flatten()[ids].numpy(force=True) for k, v in torch_stats.items()}
        step_stats |= {k: v.flatten()[ids_np] for k, v in np_stats.items()}
        for k, v in step_stats.items():
            stats[k].append(v)

        done = torch.logical_or(term_tn, trunc_tn)
        if torch.all(done):
            break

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

    bar_plot = {'a', 'demand'}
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
    run_data.state.obs, run_data.state.mem_state = obs, None
    env.unwrapped.set_time_limits(save_state=False, **train_time_limits)
    agent.train()


def run_experiment(config, env, env_test, agent):
    n_epochs = config.run.n_epochs

    run_data = SimpleNamespace(
        step=0, ep=0,
        batch=Batch(
            n_envs=config.env.num_envs, n_steps=config.run.n_batch_steps,
        ),
        state=State(),
        logger=start_logger(config)
    )

    obs_t, _, = env.reset(seed=config.seed)
    run_data.state.obs = obs_t

    eval_epoch(env=env, agent=agent, run_data=run_data, config=config, prefix='eval/train')
    eval_epoch(env=env_test, agent=agent, run_data=run_data, config=config, prefix='eval/test')
    
    for epoch in range(1, n_epochs + 1):
        train_epoch(env=env, agent=agent, run_data=run_data, config=config)
        eval_epoch(env=env, agent=agent, run_data=run_data, config=config, prefix='eval/train')
        eval_epoch(env=env_test, agent=agent, run_data=run_data, config=config, prefix='eval/test')
    
    # save_ac_checkpoint(agent, config)

def save_ac_checkpoint(agent, config):
    if config.log.checkpoint_dir:
        checkpoint_dir = config.log.checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, f"ac.pt")

        def get_layer_sizes(module):
            sizes = []
            if module is not None:
                for layer in module:
                    if isinstance(layer, nn.Linear):
                        sizes.append(layer.out_features)
            return sizes

        model_hparams = {
            'obs_size': agent.model.obs_size,
            'obs_encoder': get_layer_sizes(agent.model.encoder),
            'ix_two_hot_id': agent.model.ix_two_hot_id,
            'embedder': get_layer_sizes(agent.model.embedder),
            'mem_hidden_size': agent.model.rnn.hidden_size,
            'mem_skip_connection': agent.model.skip_conn is not None,
            'is_lstm': agent.model.is_lstm,
            'body_shared': get_layer_sizes(agent.model.shared_body),
            'body_separate': get_layer_sizes(agent.model.val_body),
            'body_skip_connection': agent.model.body_skip,
            'action_size': agent.model.action_size,
            'use_occ_head': agent.model.use_occ_head,
            'occ_init_bias': agent.model.pi_occ_head[0].bias[0] if agent.model.use_occ_head and agent.model.pi_occ_head and len(agent.model.pi_occ_head) > 0 else None,
            'mu_init_bias': agent.model.pi_head_mu[0].bias[0] if agent.model.pi_head_mu and len(agent.model.pi_head_mu) > 0 else None,
            'pi_log_std_type': agent.model.pi_log_std_type,
            # 'pi_log_std_detach_emb': agent.model.pi_log_std_detach_emb,
            'pi_magn_exp_base': np.exp(agent.model.pi_magn_exp_base) if agent.model.pi_magn_exp_base != 1.0 else None,
            'pi_magn_shift': agent.model.pi_magn_shift,
            'ent_occ_scale': agent.model.ent_occ_scale,
        }

        torch.save({
            'model_hparams': model_hparams,
            'model_state_dict': agent.model.state_dict(),
        }, checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}")


def load_ac_checkpoint(env, args):

    checkpoint_path = Path(args.experiment) / "ac.pt"
    print(f"Loading checkpoint from {checkpoint_path}")
    if not checkpoint_path.exists():
        print(f"Checkpoint not found")
        return 1
    
    checkpoint = torch.load(checkpoint_path, map_location=args.device)

    model_hparams = checkpoint['model_hparams']
    model = Model(**model_hparams)

    agent = Agent(
        model=model,
        device=args.device,
        learning_rate=1e-9,
        lr_decay={"min_val": 0.0},
        ent_loss_scale_decay={"min_val": 0.0},
    )

    agent.model.load_state_dict(checkpoint['model_state_dict'])
    agent.model.eval()

    return agent
