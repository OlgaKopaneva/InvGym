# InvGym — RL for Inventory Management

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](pyproject.toml)
[![Gymnasium](https://img.shields.io/badge/API-Gymnasium-green.svg)](https://gymnasium.farama.org/)

A modernized, [Gymnasium](https://gymnasium.farama.org/)-compatible inventory management environment for reinforcement learning research, inspired by [OR-Gym](https://github.com/hubbs5/or-gym). It simulates multiple stores selling multiple products in a single echelon, supports both synthetic and historical demand. InvGym designed for large-scale inventory management problem, specifically adapted for training with real-world data. It provides a transformable observation space that can incorporate various feature combinations depending on the problem formulation, and is fully vectorized to enable efficient decentralized training. Alongside the environment, we are implementing RL-based solutions for scalable multi-warehouse decision-making (Hurdle A2C, SAC, DQN). 

## Table of contents

- [InvGym — RL for Inventory Management](#invgym--rl-for-inventory-management)
  - [Table of contents](#table-of-contents)
  - [Features](#features)
  - [Installation](#installation)
    - [As a library](#as-a-library)
    - [All repository](#all-repository)
  - [Quickstart](#quickstart)
  - [Data](#data)
    - [Dataset file format](#dataset-file-format)
    - [Using the Walmart (M5) dataset](#using-the-walmart-m5-dataset)
  - [Environment configuration](#environment-configuration)
  - [Training \& evaluation](#training--evaluation)
    - [Extra script-level parameters](#extra-script-level-parameters)
  - [Repository layout](#repository-layout)
  - [Limitations](#limitations)
  - [License](#license)

## Features

- **Standard Gymnasium `Env` API** — `reset()` / `step()` / `Dict` observation and `Box`  action spaces, works with any Gymnasium-compatible RL library.
- **Two demand modes** — draw demand from a parametric distribution (Poisson, Binomial,  Uniform, Geometric) or **replay real/historical demand series loaded from CSV**.
- **Flexible observation space** — include in agent's observation space  information relevant to the task ("obs_keys").
- **Vectorized implementation** — fast large-scale training.
- **Multi-store, multi-item** — arbitrary number of stores and products, independent or shared dynamics, with per-pair capacities, prices and lead times.
- **Configurable economics** — lead times, storage capacity, overhead costs, backlog penalties/decay ("lost demand inertia"), holding (stock) costs.
- **Advanced options** — amortization, augmentation, virtual
store for specific tasks.
- **Classical baselines** — (s, S), base-stock, and a look-ahead oracle policy (`rl_for_im/envs/baselines.py`) to benchmark RL agents against.
- **RL baselines included** — Hurdle A2C, SAC, and DQN implementations (`rl_for_im/models/`) with ready-to-run training scripts.
- **Composable wrappers** — reshaping, reward shaping, normalization (`rl_for_im/envs/wrappers.py`).
- **Experiment tracking** — integrates with Weights & Biases and Comet ML.

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for dependency management, but any standard Python (>= 3.13) workflow works too.

### As a library 

Install directly from GitHub with `pip` or `uv`:

```bash
uv add "rl-for-im @ git+https://github.com/OlgaKopaneva/InvGym.git"
# or
pip install "rl-for-im @ git+https://github.com/OlgaKopaneva/InvGym.git"
```

This installs the `rl_for_im` package (environment, wrappers, models, utils) and lets you
`import rl_for_im` from any project. Training scripts, data-conversion scripts, and the
public datasets under `data_public/` are only available if you also clone the repository
(see below).

### All repository

```bash
git clone https://github.com/OlgaKopaneva/InvGym.git
cd Inventory_management_ext
uv sync
```

`uv sync` creates a `.venv/`, installs all dependencies from `pyproject.toml`, and writes
`uv.lock` for reproducible builds. Run any command through `uv run ...` without activating
the environment, e.g. `uv run python -m scripts.eval_baselines`. Activating the venv
(`source .venv/bin/activate`) works too, if you prefer it.

Useful `uv` commands: `uv add <package>`, `uv add --dev <package>`, `uv remove <package>`.

## Quickstart

The snippet below builds a tiny synthetic environment (3 stores, 2 items, Poisson demand) and runs one random episode. It only needs the `rl_for_im` package — no external dataset required.

```python
import gymnasium as gym
import numpy as np
import rl_for_im  # registers "rl_for_im/InventoryManagement" with Gymnasium
from rl_for_im.envs.im import DemandType

n_stores, n_items = 3, 2

env = gym.make(
    "rl_for_im/InventoryManagement",
    n_stores=n_stores, n_items=n_items,
    init_inv=np.full((n_stores, n_items), 2, dtype=np.int32),
    sale_prices=np.full((n_stores, n_items), 10.0, dtype=np.float32),
    replenishment_prices=np.full((n_stores, n_items), 6.0, dtype=np.float32),
    lead_time=7,
    demand_dist=DemandType.POISSON,
    dist_param={"lam": 10.0},
    user_demand=None,   # only used for demand_dist=DemandType.HISTORY
    dates=None,         # only used with historical/dated data
    lost_demand_cost=0.25,
    overhead_costs=0.1,
    capacity=100,
    obs_keys=['inventory', 'in transit', 'demand'],
    max_episode_steps_=64,
    seed_env=42,
)

obs, info = env.reset()
for _ in range(64):
    action = env.action_space.sample()  # replenishment order per (store, item)
    print(f'action {action}')
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
```

For a full training loop see [Training & evaluation](#training--evaluation) — the scripts under `scripts/` wire the environment up with wrappers, an RL algorithm, and logging.

## Data

The environment needs **four aligned inputs**: demand (sales), sale prices, replenishment (purchase) prices, and daily on-hand inventory. You have three main options:

1. **Synthetic generation** — let the environment sample demand from a distribution
   (`demand_dist=1..4`, see [Environment configuration](#environment-configuration)). No files needed, as shown in the [Quickstart](#quickstart).
2. **Bundled synthetic dataset** — `data_public/synthetic/`: pre-generated data for 4
   stores, 10 items, 6 years, already in the format InvGym expects.
3. **Real-world dataset (Walmart or any other)** — convert the
   [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
   Kaggle dataset with the bundled parser.

### Dataset file format

Each of the four inputs is a CSV (or Parquet, see below) with columns `store_id, item_id` followed by one column per date, formatted `dd.mm.yyyy`. Rows correspond to
`(store, item)` pairs. `rl_for_im/utils/dataset.py` loads these into `(T, S, I)` arrays.

### Using the Walmart (M5) dataset

Download `sales_train_evaluation.csv`, `sell_prices.csv`, and `calendar.csv` from the
Kaggle competition above into a single folder, then run:

```bash
uv run python -m data_scripts.parser_walmart <path_to_folder_with_m5_csvs> [output_dir]
```

`output_dir` defaults to `data_public/wm`. The script produces the four files InvGym expects (`sales.csv`, `prices.csv`, `replenishment_prices.csv`, `available.csv`). The M5 dataset doesn't include purchase costs or on-hand inventory, so they're derived:

- `replenishment_prices` = 0.6 × sale price 
- `available` (initial inventory) = mean daily demand of the store/item pair ÷ 3
- `sell_prices.csv` only has one price per store/item/week, so it's broadcast to every day of that week; 

`data_public/wm/filter_wm10x150.json` is a ready-made filter (10 stores × 150 items) you can pass to `maybe_filter_dataset()` to shrink a converted dataset for faster iteration.

## Environment configuration

`InventoryManagement` (`rl_for_im/envs/im.py`) takes all configuration as keyword
arguments, either directly or via `gym.make("rl_for_im/InventoryManagement", **kwargs)`.
The most commonly used ones:

| Parameter | Type / range | Meaning |
|---|---|---|
| `n_stores`, `n_items` | positive int | Problem size |
| `max_episode_steps_` | positive int | Max steps per episode |
| `min_max_episode_steps`, `p_any_len_episodes` | int, [0, 1] | Optional randomized episode length |
| `full_history` | bool | If `True`, episode length = full length of the dataset |
| `dates` | array of dates, shape `(T,)` | Calendar for historical demand (`None` for synthetic) |
| `init_inv` | int array, shape `(S, I)` or `(T, S, I)` | Initial on-hand inventory |
| `replenishment_prices` | float array, shape `(S, I)` or `(T, S, I)` | Unit purchase cost |
| `sale_prices` | float array, shape `(S, I)` or `(T, S, I)` | Unit sale price |
| `lead_time` | non-negative int | Delivery lead time between order and arrival |
| `demand_dist` | int 1–5 or `DemandType` | `1` Poisson, `2` Binomial, `3` Uniform, `4` Geometric, `5`/`HISTORY` = `user_demand` |
| `user_demand` | float array, shape `(T, S, I)` | Required when `demand_dist=HISTORY` |
| `dist_param` | dict | Distribution params: Poisson `{'lam': ...}`, Binomial `{'n':..., 'p':...}`, Uniform `{'low':..., 'high':...}`, Geometric `{'p':...}` |
| `lost_demand_inertia` | float [0, 1] | Fraction of unmet demand carried over as backlog (rest is lost) |
| `lost_demand_cost` | float [0, 1] | Penalty coefficient on unmet demand |
| `stock_coeff` | float [0, 1] | Holding-cost coefficient on on-hand inventory |
| `overhead_costs` | float [0, 1] | Per-unit overhead cost |
| `capacity` | positive int | Max inventory capacity per (store, item) |
| `seed_env` | int | RNG seed |
| `obs_keys` | subset of `{'inventory', 'in transit', 'date', 'purchase', 'demand', 'balance'}` | Which observation components to expose |
| `raw_date_features` | bool | Use raw (unnormalized) date features |
| `use_final_term` | bool | Treat the end of the dataset as a terminal state |

There are additional, more experimental options (virtual store pooling, action
discretization, amortization, weekly-period date features, augmentation) — see the full docstring in [`rl_for_im/envs/im.py`](rl_for_im/envs/im.py) for the complete list and semantics.

**Episode mechanics** (per step): agents place replenishment orders → previously ordered shipments whose lead time has elapsed arrive → customer demand is realized and served from on-hand inventory → unmet demand is penalized and partially carried over as backlog (rest lost) → holding costs are charged → reward for the step.

## Training & evaluation

```bash
uv run python -m scripts.train_ac         # Hurdle A2C
uv run python -m scripts.train_sac        # SAC
uv run python -m scripts.train_dqn        # DQN
uv run python -m scripts.eval_baselines   # (s, S), base-stock, oracle
```

Each script is self-contained: `main()` builds a train/test environment configuration
(either `_make_synthetic_configs` or `_make_dataset_configs`) and calls `run(...)`.
**There is no CLI yet** — to change the setup (dataset, algorithm hyperparameters,
economics, wrappers), edit the `demand_mode`, `_make_synthetic_configs`, or
`_make_dataset_configs` section directly at the script you're running.

### Extra script-level parameters

Besides the environment kwargs (see [Environment configuration](#environment-configuration))
and the RL algorithm's own hyperparameters (`config.model` / `config.agent` in each
`train_*.py`), the scripts define a few extra params:

**Dataset selection, in `_make_dataset_configs`** (`train_ac.py`, `train_sac.py`,
`train_dqn.py`, `eval_baselines.py`):

| Parameter | Meaning |
|---|---|
| `ds_name` (config key `"ds"`) | Sub-folder of `data_root` to load, e.g. `"synthetic"`, `"wm"` |
| `split_name` (config key `"split"`) | Optional filter-file suffix, e.g. `"wm10x150"` → loads `filter_wm10x150.json` next to the dataset |
| `train_test_split` | Fraction of the timeline used for training; the rest (plus a `2 * lead_time` warm-up overlap) becomes the test env |
| `use_filtering` | Whether to apply the `filter_*.json` file (drop store/item pairs not listed in it) via `maybe_filter_dataset` |

**Wrapper params, in `run()`/`make_env()`** (all `train_*.py`):

| Parameter | Meaning |
|---|---|
| `transform_factor` | Divisor applied to the raw environment reward by `IndividualRewardsWrapper`, to bring returns into a friendlier range for the optimizer |
| `weight_ind_reward` | Weight of each store/item's individual reward vs. a shared/global one; currently must be `1.0` (cooperative weighting isn't wired up yet) |
| `show_ids` | Adds a pair id to the observation, so a single shared policy can distinguish which pair it's acting for |

## Repository layout

```
rl_for_im/                 # the installable library
├── envs/
│   ├── im.py               # InventoryManagement Gymnasium environment
│   ├── baselines.py         # (s, S), base-stock, oracle policies
│   └── wrappers.py          # reshaping / reward shaping / obs / auto-reset wrappers
├── models/                  # RL algorithms: ac.py (Hurdle A2C), sac.py, dqn.py
└── utils/                   # dataset loading, replay buffer, logging, torch/numpy helpers

scripts/                   # entry points, run with `uv run python -m scripts.<name>`
├── train_ac.py / train_sac.py / train_dqn.py
└── eval_baselines.py

data_scripts/
└── parser_walmart.py       # converts the Kaggle M5 dataset into InvGym's CSV format

data_public/                # small datasets safe to publish
├── synthetic/               # 4 stores × 10 items × 6 years, ready to use
└── wm/                      # filter_wm10x150.json — a filter for a converted M5 dataset

```

## Limitations

- No CLI/config files for the training scripts yet — experiment setup is done by editing each `scripts/*.py` file.
- Single-echelon only: stores are modeled independently with a shared upstream supplier; there's no warehouse-to-store network.

## License

Released under the [MIT License](LICENSE).
