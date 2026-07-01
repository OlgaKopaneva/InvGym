import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import comet_ml

import gymnasium as gym
import numpy as np

from rl_for_im.envs.im import DemandType
from rl_for_im.envs.wrappers import (
    LocalOptReshapeWrapper, ConcatDictSpaceWrapper, IndividualRewardsWrapper,
    NumpyToTorch
)
from rl_for_im.utils.base import print_with_timestamp
from rl_for_im.utils.dataset import (
    to_3d, validate_data_alignment, maybe_filter_dataset,
    load_dataset, aggregate_to_weekly_df
)
from rl_for_im.utils.logging import start_logger
from rl_for_im.utils.running import as_cleaned_up_config
from rl_for_im.utils.torch import get_device

from rl_for_im.envs.baselines import BaseStockPolicy, sSPolicy, OraclePolicy

ENV_NAME = "rl_for_im/InventoryManagement"

def _forecast_label(baseline_type, forecast_mode, calc_mode, 
                    distribution):
    if baseline_type == "oracle":
        return "oracle"
    label = f"{forecast_mode}_{calc_mode}"
    if calc_mode == 'parametric':
        label += f"_{distribution}"
    return label
    

def _make_policy(baseline_type, env, forecast_mode, calc_mode,
                 distribution, seed=None):
    common = dict(
        forecast_mode=forecast_mode, calc_mode=calc_mode,
        distribution=distribution, seed=seed,
    )
    if baseline_type == "oracle":
        return OraclePolicy(env.unwrapped)
    elif baseline_type == "base_stock":
        return BaseStockPolicy(env.unwrapped, **common)
    elif baseline_type == "s_S":
        return sSPolicy(env.unwrapped, **common)
    raise ValueError(f"Unknown baseline_type: {baseline_type}")


def run_baseline(env_config, env_config_test, device):
    # baseline_type = "oracle"
    # baseline_type = "base_stock"
    baseline_type = "s_S"

    #forecast_mode = 'full_history'
    forecast_mode = 'rolling_history'

    calc_mode = 'empirical'
    #calc_mode = 'parametric'

    # distribution = 'poisson'
    distribution = 'normal'

    # seed for _stochastic_round
    seed = 0

    user_demand = env_config.get("user_demand")
    is_synthetic = user_demand is None

    common_updates = dict(
        full_history=True,
        transform_factor=None,

        obs_keys=['inventory'],

        # == affects baseline order decisions
        lead_time=7,
        capacity=1000,

        # == affects reward / logged metrics
        lost_demand_inertia=0.5,
        overhead_costs=0.10,
        lost_demand_cost=0.25,
        amortization_type='none',
        stock_coeff=0.02,

        weight_ind_reward=1.0,
    )
    if is_synthetic:
        common_updates['full_history'] = False

    env_config = env_config | common_updates
    env_config_test = env_config_test | common_updates

    ds_name = env_config.pop('ds')
    split_name = env_config.pop('split')
    env_config_test.pop('ds')
    env_config_test.pop('split')

    env = _make_env(env_config, device)
    env_test = _make_env(env_config_test, device)

    forecast_label = _forecast_label(
        baseline_type, forecast_mode, calc_mode, distribution
    )

    if is_synthetic:
        S = env_config["n_stores"]
        I = env_config["n_items"]
    else:
        T, S, I = user_demand.shape
        
    config = SimpleNamespace(
        env=SimpleNamespace(
            num_envs=S * I,
            ds=ds_name, 
            split=split_name, 
            **as_cleaned_up_config(env_config)
        ),
        run=SimpleNamespace(
            baseline_type=baseline_type,
            forecast_mode=forecast_mode,
            calc_mode=calc_mode,
            distribution=distribution,
            seed=seed
        ),
        log=SimpleNamespace(
            n_steps=2_000_000_000,
            schedule=2_000_000,
            # logger_type='wandb',
            logger_type='comet',
            project='rl4im',
            name=f'{baseline_type}_{forecast_label}',
            tags=[],
        ),
    )

    logger = start_logger(config)
    n_steps = config.log.n_steps
    
    start_time = time.time()
            
    for split_prefix, split_env in [('eval/train', env), ('eval/test', env_test)]:        
        policy = _make_policy(
            baseline_type, split_env, forecast_mode, 
            calc_mode, distribution, seed=seed
        )

        obs, info = split_env.reset()
            
        step = 0
        while True:
            a = policy.act(obs)
            obs, _, term, trunc, info = split_env.step(a)
            step += 1
            if term.flatten()[0] or trunc.flatten()[0]:
                break

        print_with_timestamp(start_time, f'{split_prefix}: {step} steps')
        metrics = info["episode_extra_stats"]
        
        if split_prefix == 'eval/train':
            logger.accumulate(metrics, prefix='train')
            logger.accumulate(metrics, prefix=split_prefix)
        else:
            logger.accumulate(metrics, prefix=split_prefix)
        
        metrics = {
            k: np.mean(v) for k, v in logger.tracker.stats.items()
        }
        if logger.logger:
            n_points = 50
            for i in range(0, n_steps+1, n_steps // n_points):
                logger.accumulate(metrics)
                logger.flush(i, suppress_printing=i>0)


def _make_env(env_config, device):
    env_config = env_config.copy()
    weight_ind_reward = env_config.pop("weight_ind_reward", 1.0)
    transform_factor = env_config.pop("transform_factor")

    env = gym.make(ENV_NAME, **env_config)
    env = LocalOptReshapeWrapper(env)    
    env = ConcatDictSpaceWrapper(env)
    env = IndividualRewardsWrapper(env, transform_factor=transform_factor)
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

    device = get_device('cpu')
    lead_time = 7
    seed_env = 42
    max_episode_steps = 64

    if demand_mode == 'synthetic':
        env_config, env_config_test = _make_synthetic_configs(
            lead_time, seed_env, max_episode_steps
        )
    else:
        env_config, env_config_test = _make_dataset_configs(
            lead_time, seed_env, max_episode_steps
        )

    run_baseline(env_config, env_config_test, device)


def _make_dataset_configs(lead_time, seed_env, max_episode_steps):
    """Build train/test env configs from historical dataset files."""
    project_root = Path(__file__).resolve().parent.parent
    data_root = project_root / "data_public"

    #ds_name = "wm"
    ds_name = "synthetic"

    #split_name = "wm10x150"
    split_name = ""
    
    train_test_split = 0.85
    
    # use_filtering = True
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

    validate_data_alignment(prices, replenishment_prices, sales, "store_id")
    validate_data_alignment(prices, replenishment_prices, sales, "item_id")

    if use_weekly_period:
        init_inv, prices, replenishment_prices, sales = aggregate_to_weekly_df(
            init_inv, prices, replenishment_prices, sales
        )

    date_cols, init_inv_3d, prices_3d, replenishment_prices_3d, sales_3d = to_3d(
        init_inv, prices, replenishment_prices, sales
    )
    
    split_t = int(round(len(date_cols) * train_test_split))
    overlap = lead_time * 2
    
    n_stores, n_items = sales_3d.shape[1:]

    env_config = {
        "max_episode_steps_": max_episode_steps,
        "n_stores": n_stores,
        "n_items": n_items,
        "init_inv": init_inv_3d[:split_t],
        "sale_prices": prices_3d[:split_t],
        "replenishment_prices": replenishment_prices_3d[:split_t],
        "lead_time": lead_time,
        "demand_dist": DemandType.HISTORY,
        "user_demand": sales_3d[:split_t],
        "dist_param": None,
        "use_date_abs_axis": False,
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


def _make_synthetic_configs(lead_time, seed_env, max_episode_steps):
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
    init_inv_value = 0        # starting on-hand inventory
    #----

    def _to_si(val, dtype=np.float32):
        return np.broadcast_to(
            np.asarray(val, dtype=dtype), (n_stores, n_items)
        ).copy()

    base_config = {
        "max_episode_steps_": max_episode_steps,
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
