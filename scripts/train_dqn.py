import os
import sys
from pathlib import Path
from types import SimpleNamespace
import comet_ml

import gymnasium as gym
import numpy as np

from rl_for_im.envs.im import DemandType
from rl_for_im.envs.wrappers import (
    IdsWrapper, LocalOptReshapeWrapper,
    ConcatDictSpaceWrapper, IndividualRewardsWrapper, NumpyToTorch,
    NormalizeRewards
)
from rl_for_im.models.dqn import Agent, run_experiment
from rl_for_im.utils.dataset import (
    to_3d, validate_data_alignment, maybe_filter_dataset,
    load_dataset, aggregate_to_weekly_df
)
from rl_for_im.utils.running import as_cleaned_up_config, get_seed, ns_to_dict
from rl_for_im.utils.torch import get_device

ENV_NAME = "rl_for_im/InventoryManagement"

def run(env_config, env_config_test):
    user_demand = env_config.get("user_demand")
    is_synthetic = user_demand is None
    nz_mask = None
    
    if is_synthetic:
        S = env_config["n_stores"]
        I = env_config["n_items"]
        obs_keys = [
            'inventory', 'in transit', 
            # 'purchase', 'demand',
            # 'balance'
        ]
    else:
        T, S, I = user_demand.shape
        obs_keys = [
            'inventory', 'in transit', 'date',
            # 'purchase', 'demand',
            # 'balance'
        ]

    common_updates = dict(
        transform_factor=20, normalize_reward=False, center_reward=False,
        weight_ind_reward=1.0,
        show_ids=True,

        capacity=1000,
        full_history=True,
        # full_history=False,
        max_episode_steps_=64,
        # min_max_episode_steps=32, p_any_len_episodes=0.2,
        lead_time=7,

        lost_demand_inertia=0.5,
        overhead_costs=0.0,
        lost_demand_cost=0.25,
        amortization_type='none', amortization_gamma=0.95,
        # p_rand_init_inv=0.2,
        # p_rand_in_transit=0.2,
        # p_rand_balance=0.1,
        raw_date_features=False,
        use_date_abs_axis=True,
        use_final_term=False,

        has_virtual_store=False,
        virtual_margin_ratio=0.5,
        zero_vs_init_inv=False,

        # None or (start, step_size, steps_interval)
        # float_actions=(0.01, 0.01, 20_000),
        float_actions = None,
        
        # for embedder
        use_item_only = False,

        obs_keys=obs_keys,
        
        stock_coeff=0.0,
    )
    if is_synthetic:
        common_updates['full_history'] = False
        
    env_config = env_config | common_updates
    env_config_test = env_config_test | common_updates

    ds_name = env_config.pop('ds')
    split_name = env_config.pop('split')
    env_config_test.pop('ds')
    env_config_test.pop('split')

    if ds_name == 'wm' and split_name == 'wm10x150':
        eval_log_pairs = [0, 1, 85, 87]
    else:
        eval_log_pairs = [0]

    
    rng = np.random.default_rng(None)
    sz = 128
    config = SimpleNamespace(
        device=None,
        seed=get_seed(rng),
        env=SimpleNamespace(
            num_envs=S * I, ds=ds_name, split=split_name, **as_cleaned_up_config(env_config)
        ),

        model=SimpleNamespace(
            # several params here and there may be set to None to make it explicit that
            # they are presented, but they are set a bit later (see the code below definition)
            # obs_size=None, obs_encoder=[sz, sz],
            # embedder=[sz, sz],
            obs_size=None, act_size=11,
            encoder=SimpleNamespace(
                n_stores=None, n_items=None,
                obs_encoder=[sz],
                embedder=[sz],
                use_symlog=True,
                ln_enc=False,
                ln_modulator=False,
                ln_film=True,
            ),
            critic=SimpleNamespace(
                body=[sz],
            ),
            temperature=SimpleNamespace(
                stateless=False,
                body=[],
            ),
        ),

        agent=SimpleNamespace(
            # batch_size=2048,
            batch_size=256,
            # batch_size=512,
            lr_q=SimpleNamespace(
                val=6.0e-4, rel=1/40.0, schedule=dict(schedule=8_000, slowdown=0.2), factor=0.9,
            ),
            lr_temp=SimpleNamespace(
                val=1.0e-4, rel=1/20.0, schedule=dict(schedule=8_000, slowdown=0.2), factor=0.9,
            ),
            utd=2.0,
            # utd=1.0,
            max_grad_norm=1.0,

            discount_gamma=0.99, lr_target=0.004,
            target_entropy = SimpleNamespace(
                # val is relative to max entropy (it's multiplied a bit lower)
                val=0.9, rel=1/100.0, schedule=dict(schedule=500, slowdown=0.025), factor=0.98
            ),
            soft_q=0,
        ),

        run=SimpleNamespace(
            rb_size=10_000_000,
            n_epochs=300, n_episodes=55,

            # n_epochs=300, n_episodes=110,
            # n_epochs=300, n_episodes=1000,
            # rb_size=4_000_000,
            # n_epochs=300, n_episodes=2_000,
        ),
        eval=SimpleNamespace(
            pairs=eval_log_pairs, soft_greedy=True,
        ),

        log=SimpleNamespace(
            # log every X total steps
            schedule=2_000_000,
            # logger_type='wandb',
            logger_type='comet',
            # logger_type=None,
            project='rl4im',
            name='dqn',
            tags=[],
        ),
        
        embedding=SimpleNamespace(
            # schedule=500_000_000,
            schedule=None
        ),
    )
    device = get_device(config.device)
    print(f'Using device: {device}')

    env = make_env(ENV_NAME, env_config, device=device)
    env_test = make_env(ENV_NAME, env_config_test, device=device, kind='TEST')

    obs_size = env.observation_space.shape[-1]
    config.model.obs_size = obs_size
    config.model.encoder.n_stores = S
    config.model.encoder.n_items = I

    # NB: in the config it's relative to the max entropy, so multiply by max entropy
    config.agent.target_entropy.val *= np.log(config.model.act_size)

    agent = Agent(
        model=ns_to_dict(config.model), seed=config.seed, device=device,
        **ns_to_dict(config.agent)
    )
    run_experiment(config, env, env_test, agent, nz_mask)


def make_env(full_name, env_config, device, kind='TRAIN'):
    print(f"Creating {kind} environment {full_name} with {len(env_config)} params")

    # copy config to prevent mutating the config that will be saved to wandb
    env_config = env_config.copy()
    weight_ind_reward = env_config.pop("weight_ind_reward", 1.0)
    assert weight_ind_reward == 1.0, 'Support cooperative exlicitly'
    use_item_only = env_config.pop("use_item_only", False)
    show_ids = env_config.pop("show_ids", False)
    transform_factor = env_config.pop("transform_factor")
    assert "max_episode_steps" not in env_config

    normalize_reward = env_config.pop('normalize_reward', False)
    center_reward = env_config.pop('center_reward', False)

    env = gym.make(full_name, **env_config)
    if show_ids:
        env = IdsWrapper(env, single_item=use_item_only)
    
    env = LocalOptReshapeWrapper(env)
    env = ConcatDictSpaceWrapper(env)
    
    env = IndividualRewardsWrapper(env, transform_factor=transform_factor)
    if normalize_reward:
        env = NormalizeRewards(env, center=center_reward)
    env = NumpyToTorch(env, device=device, copy_to_torch=True)

    return env


def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    
    # demand_mode: 'dataset' — historical demand from files
    #              'synthetic' — demand sampled from a distribution each step
    demand_mode = 'dataset'
    #demand_mode = 'synthetic'
    
    lead_time = 7
    seed_env = 42

    if demand_mode == 'synthetic':
        env_config, env_config_test = _make_synthetic_configs(lead_time, seed_env)
    else:
        env_config, env_config_test = _make_dataset_configs(lead_time, seed_env)

    run(env_config, env_config_test)
    
def _make_dataset_configs(lead_time, seed_env):
    """Build train/test env configs from historical dataset files."""
    project_root = Path(__file__).resolve().parent.parent
    data_root = project_root / "data_public"

    #ds_name = "wm"
    ds_name = "synthetic"

    #split_name = "wm10x150"
    split_name = ""
    
    train_test_split = 0.85
    
    #use_filtering = True
    use_filtering = False
    
    use_weekly_period = False
    # use_weekly_period = True

    delim = "_" if len(split_name) > 0 else ""
    data_path = data_root / ds_name
    filter_path = data_path / f"filter{delim}{split_name}.json"

    init_inv, prices, replenishment_prices, sales = load_dataset(data_path)
    init_inv, prices, replenishment_prices, sales = maybe_filter_dataset(
        use_filtering, filter_path, init_inv, prices, replenishment_prices, sales
    )

    # === optional: collapse all stores into one
    collapse_stores = False
    if collapse_stores:
        from rl_for_im.utils.dataset import aggregate_stores_to_single
        init_inv, prices, replenishment_prices, sales = aggregate_stores_to_single(
            init_inv, prices, replenishment_prices, sales
        )
    # ===

    validate_data_alignment(prices, replenishment_prices, sales, "store_id")
    validate_data_alignment(prices, replenishment_prices, sales, "item_id")

    if use_weekly_period:
        init_inv, prices, replenishment_prices, sales = aggregate_to_weekly_df(
            init_inv, prices, replenishment_prices, sales
        )

    date_cols, init_inv_3d, prices_3d, replenishment_prices_3d, sales_3d = to_3d(
        init_inv, prices, replenishment_prices, sales
    )

    # train / test temporal split with warm-up overlap
    split_t = int(round(len(date_cols) * train_test_split))
    overlap = lead_time * 2
    
    n_stores, n_items = sales_3d.shape[1:]

    env_config = {
        "n_stores": n_stores,
        "n_items": n_items,
        "init_inv": init_inv_3d[:split_t],
        "sale_prices": prices_3d[:split_t],
        "replenishment_prices": replenishment_prices_3d[:split_t],
        "lead_time": lead_time,
        "demand_dist": DemandType.HISTORY,
        "user_demand": sales_3d[:split_t],
        "dist_param": None,
        "dates": date_cols[:split_t],
        "seed_env": seed_env,
        "ds": ds_name,
        "split": split_name,
        "use_weekly_period": use_weekly_period,
    }
    env_config_test = env_config | dict(
        sale_prices=prices_3d[split_t - overlap:],
        replenishment_prices=replenishment_prices_3d[split_t - overlap:],
        user_demand=sales_3d[split_t - overlap:],
        dates=date_cols[split_t - overlap:],
    )
    return env_config, env_config_test


def _make_synthetic_configs(lead_time, seed_env):
    """Build train/test env configs for synthetic (distribution-based) demand.

    Prices and initial inventories can be:
      - scalars -> broadcast uniformly across all (store, item) pairs
      - (n_stores, n_items) arrays -> per-pair values
      
    Train and test share the same distribution.
    """
    # --- problem dimensions ---
    n_stores = 10
    n_items = 40

    # --- demand distribution (dist 1-4) ---
    demand_dist = DemandType.POISSON
    # demand_dist = DemandType.BINOMIAL
    # demand_dist = DemandType.UNIFORM
    # demand_dist = DemandType.GEOMETRIC

    # Parameters must match the chosen distribution:
    #   POISSON:   {'lam': mean}
    #   BINOMIAL:  {'n': trials, 'p': prob}
    #   UNIFORM:   {'low': min, 'high': max}   (integers in [low, high))
    #   GEOMETRIC: {'p': prob}  (mean = 1/p)
    dist_param = {'lam': 10.0}

    # --- economics (scalar or (n_stores, n_items) array) ---
    sale_price = 10.0          # sell price per unit
    replenishment_price = 6.0  # purchase cost per unit
    init_inv_value = 50        # starting on-hand inventory
    #----

    # --- broadcast scalar -> (S, I) array if needed ---
    def _to_si(val, dtype=np.float32):
        return np.broadcast_to(
            np.asarray(val, dtype=dtype), (n_stores, n_items)
        ).copy()
    
    base_config = {
        "n_stores": n_stores,
        "n_items": n_items,
        "init_inv": _to_si(init_inv_value, dtype=np.int32),
        "sale_prices": _to_si(sale_price),
        "replenishment_prices": _to_si(replenishment_price),
        "lead_time": lead_time,
        "demand_dist": demand_dist,
        "dist_param": dist_param,
        "user_demand": None,   # not used for synthetic
        "dates": None,         # no calendar for synthetic demand
        "seed_env": seed_env,
        "ds": "synthetic",
        "split": "",
    }
    # Test env uses a different seed so RNG trajectories are independent.
    env_config_test = base_config | {"seed_env": seed_env + 1}
    return base_config, env_config_test 


if __name__ == "__main__":
    sys.exit(main())
