from typing import Sequence

from torch import nn
import torch

from rl_for_im.utils.torch import chain, fw, init_layer, make_layers, maybe_print_module, symlog


class FiLM(nn.Module):
    """
    FiLM modulator, which scales and shifts input
    based on the modulating conditioner.
    """
    def __init__(self, modulator_dim: int, base_dim: int, rng: torch.Generator = None):
        super().__init__()
        _, self.layer = make_layers(
            name='FiLM', input_size=modulator_dim, layers=[2*base_dim],
            out_logits=True, is_output=True, rng=rng, print_module=False
        )
        torch.nn.init.ones_(self.layer.bias[base_dim:])

    def forward(self, x, modulator):
        m = self.layer(modulator)
        scale, shift = torch.chunk(m, 2, dim=-1)
        return x * scale + shift

    def __repr__(self):
        return f'FiLM({self.layer})'


class Encoder(nn.Module):
    def __init__(
            self, *,
            obs_size: int, n_stores: int, n_items: int,
            obs_encoder: Sequence[int] = (),
            embedder: Sequence[int] = (),

            use_symlog=False,
            ln_enc=False, ln_modulator=False, ln_film=True,

            fn_act=nn.SiLU,
            rng: torch.Generator = None,
    ):
        super().__init__()
        self.use_symlog = use_symlog

        # obs processing is split into two paths: data and ids. The first path encodes data.
        # The second path (two ids) embeds ids and then modulates the encoded data via FiLM layer.

        # ==> p1 encoding
        obs_size_p1_data = obs_size - 2
        enc_size, self.encoder = make_layers(
            name='Encoder', input_size=obs_size_p1_data, layers=obs_encoder,
            out_logits=True, activation=fn_act, rng=rng,
        )
        self.ln_enc = nn.LayerNorm(enc_size) if ln_enc else None
        maybe_print_module('LN enc', self.ln_enc)

        self.use_film = embedder is not None and len(embedder) > 0
        if not self.use_film:
            # ignore ids, encode data only
            self.enc_size = enc_size
            return

        # ==> p2: embed each id -> fuse them
        id_emb_size, *embedder = embedder

        self.store_emb = init_layer(nn.Embedding(n_stores, id_emb_size), activation='silu', rng=rng)
        self.item_emb = init_layer(nn.Embedding(n_items, id_emb_size), activation='silu', rng=rng)
        maybe_print_module('Store Id embedder', self.store_emb)
        maybe_print_module('Item Id embedder', self.item_emb)

        emb_size = id_emb_size
        self.emb_activation = nn.SiLU()
        emb_size, self.emb_mixer = make_layers(
            name='Embeddings Mixer', input_size=emb_size, layers=embedder,
            out_logits=True, activation=fn_act, rng=rng
        )
        self.ln_modulator = nn.LayerNorm(emb_size) if ln_modulator else None
        maybe_print_module('LN modulator', self.ln_modulator)

        # ==> finale: encoded data is FiLMed by the encoded ids embeddings
        self.film_modulator = FiLM(modulator_dim=emb_size, base_dim=enc_size)
        maybe_print_module('FiLM', self.film_modulator)
        self.ln_film = nn.LayerNorm(enc_size) if ln_film else None
        maybe_print_module('LN film', self.ln_film)

        self.enc_size = enc_size

    def forward(self, obs):
        x = obs[:, :-2]
        x = symlog(x) if self.use_symlog else x
        e = fw(self.encoder, x)
        e = fw(self.ln_enc, e)
        if not self.use_film:
            return e

        id_store = obs[:, -2].long()
        id_item = obs[:, -1].long()

        emb_store = self.store_emb(id_store)
        emb_item = self.item_emb(id_item)

        emb_pair = emb_store + emb_item
        if self.emb_mixer:
            emb_pair = self.emb_activation(emb_pair)
            emb_pair = fw(self.emb_mixer, emb_pair)

        emb_pair = fw(self.ln_modulator, emb_pair)
        emb = self.film_modulator(e, emb_pair)
        emb = fw(self.ln_film, emb)

        return emb


class AdaptiveTemperature(nn.Module):
    def __init__(
            self, *,
            stateless: bool = True,
            input_size: int = None,
            body: Sequence[int] = (),
            init_value: float = None,

            fn_act=nn.SiLU,
            rng: torch.Generator = None,
    ):
        super().__init__()
        self.stateless = stateless
        if self.stateless:
            assert init_value is not None
            self.log_temp = nn.Parameter(torch.tensor([init_value]).log())
            print(f'AdaTemp: stateless, single parameter')
            return

        _, self.log_temp = make_layers(
            name='AdaTemp', input_size=input_size, layers=chain(body, 1),
            out_logits=True, is_output=True, activation=fn_act, rng=rng
        )

    def forward(self, x=None):
        t = fw(self.log_temp, x) if not self.stateless else self.log_temp
        return torch.clamp(t, -30.0, 3.0)
