from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import IntEnum, auto
from functools import partial
from typing import Callable

import gymnasium as gym
import gymnasium.spaces as spaces
import numpy as np
import numpy.typing as npt
import pandas as pd

from rl_for_im.utils.base import pprint_shape
from rl_for_im.utils.numpy import get_non_zero_stats

# noinspection PyCompatibility
TIndex = slice | int | None


@dataclass
class Dataset:
    n_stores: int
    n_items: int
    # (T,)
    dates: DateTimeSeries | None

    capacity: int
    # (T, S, I) >=0
    initial_inventory: npt.NDArray[np.int32]
    # (T, S, I) >=0
    replenishment_prices: npt.NDArray[np.float32]
    lead_time: int

    # (T, S, I) >=0
    sale_prices: npt.NDArray[np.float32]
    # (T, S, I)
    demand: Demand
    # as sell price ratio
    lost_demand_cost: float
    overhead_costs: float

    # cached
    max_initial_inventory: npt.NDArray[np.int32]
    mean_initial_inventory: npt.NDArray[np.int32]

    # used when dates is None (synthetic demand, dist 1-4)
    n_steps: int = None

    # noinspection PyPep8Naming
    @property
    def T(self):
        return self.dates.n_active_days if self.dates is not None else self.n_steps


@dataclass
class EpisodeDataset:
    """Read-only slice over the dataset required for an episode of len epT."""
    start_ix_t: int
    # (epT+1, )
    dates: DateTimeSeries | None

    # (S, I)
    initial_inventory: npt.NDArray[np.int32]
    # (epT, S, I)
    replenishment_prices: npt.NDArray[np.float32]

    # (epT, S, I)
    sale_prices: npt.NDArray[np.float32]
    # (epT, S, I)
    demand: Demand

    # used when dates is None (synthetic demand, dist 1-4)
    n_steps: int = None

    # noinspection PyPep8Naming
    @property
    def T(self):
        return (self.dates.n_active_days - 1) if self.dates is not None else self.n_steps


@dataclass
class EpisodeState:
    """An evolving episode state."""
    # (S, I): current inventory at hand
    inventory: npt.NDArray[np.float32]
    # (leadT, S, I): transit items stored in a deque manner
    inventory_in_transit: npt.NDArray[np.float32]
    # (S,I): sum of inventory_in_transit
    inventory_in_transit_sum: npt.NDArray[np.float32]
    # (S, I): currently accumulated unmet demand, which can still be met
    demand_backlog: npt.NDArray[np.int32]

    # (S, I): last purchase order action
    last_purchase: npt.NDArray[np.float32]
    # (S, I): last demand amount
    last_demand: npt.NDArray[np.int32]

    # (S, I): avg cost price of the inventory at-hand & in-transit
    cost_price: npt.NDArray[np.float32]

    step: int = 0


@dataclass
class EpisodeStats:
    """Statistics accumulated over the course of an episode."""
    # (S, I): sum over epT of inventory at hand
    inventory_sum: npt.NDArray[np.float32]
    # (S, I): sum over epT of sold units
    sold_units_sum: npt.NDArray[np.int32]
    # (S, I): current duration of "empty stocks" (=out-of-stock)
    out_of_stock_duration: npt.NDArray[np.int32]
    
    inventory_sum_virtual: npt.NDArray[np.float32] = None
    sold_units_sum_virtual: npt.NDArray[np.int32] = None
    # max OoS duration over epT
    max_out_of_stock_duration: int = 0

    # total number of unmet demand events (i.e. demand > inventory)
    unmet_demand_events_sum: int = 0
    unmet_demand_units_sum_virtual: int = 0
    # total amount of unmet demand (backlog demand is not added, but is subtracted when it's met)
    lost_sales_units_sum: int = 0
    # total amount of revenue lost due to OoS
    lost_revenue_sum: float = 0.0
    lost_revenue_sum_virtual: float = 0.0
    # total number of goods purchased for replenishment
    purchased_units_sum: float = 0
    purchased_units_sum_virtual: float = 0
    # total demand in units
    demand_sum: float = 0.0

    reward_sum: float = 0.0
    reward_sum_virtual: float = 0.0
    profit_sum: float = 0.0
    profit_sum_virtual: float = 0.0
    revenue_sum: float = 0.0
    revenue_sum_virtual: float = 0.0
    costs_sum: float = 0.0
    costs_sum_virtual: float = 0.0

SupportedObsKeys = {
    'inventory', 'in transit', 'date', 'purchase', 'demand', 'balance'
}
AmortizationTypes = {'none', 'costs', 'non-profit', 'all'}
ExpActionTypes = {'none', 'exp', 'expm1'}


class InventoryManagement(gym.Env):
    """
    The supply chain environment is structured as follows:

    It is a multi-period multi-store inventory system for a customizable range of non-perishable products
    that are sold only in discrete quantities. There is lead time for transfer of products to stores.
    Storage at each stage is bounded by the stage's capacity and the available inventory.

    At the beginning of each time period, the following sequence of events occurs:
    
    1) Agents place replenishment orders with suppliers. Orders are fulfilled according to capacity constraint.
    2) Agents receive previously ordered shipments whose lead time has elapsed.
    3) Customer demand is realized and met from available inventory at each agent.
    4) Unsatisfied demand is penalized, and a configurable proportion of it is carried over to the next step. The remainder is lost.
    5) Holding costs are charged on on-hand inventory. The reward (expressed through a profit function) is computed at the end of the step.
    """

    ds: Dataset
    ep_data: EpisodeDataset
    ep_state: EpisodeState
    ep_stats: EpisodeStats

    def __init__(
            self, *,
            max_episode_steps_: int, min_max_episode_steps: int = None,
            p_any_len_episodes: float = 0.0, full_history=False,
            seed_env=None,

            n_stores, n_items, dates=None,
            init_inv, replenishment_prices, lead_time, sale_prices,
            demand_dist, user_demand, dist_param=None,

            lost_demand_inertia=0.0,
            lost_demand_cost, overhead_costs, capacity=None,

            amortization_type='none',
            amortization_gamma=0.95,
            p_rand_init_inv=None,
            p_rand_in_transit=None,
            p_rand_balance=None,
            exp_action_type='none',
            action_scales=None,

            obs_keys=("inventory", "date"),
            raw_date_features: bool = False,
            payout_on_term: bool = False,
            
            has_virtual_store: bool = False,
            virtual_margin_ratio=0.5,
            zero_vs_init_inv: bool = False,

            float_actions: tuple[float, float, int] | None = None,
            use_weekly_period: bool = False,
            use_date_abs_axis: bool = True,
            use_final_term: bool = False,
            
            stock_coeff = 0.0,
    ):
        """
        n_stores = [positive integer] number of stores
        n_items = [positive integer] number of products
        max_episode_steps_ = [positive integer] max number of steps in simulation
        min_max_episode_steps = [positive integer] min number of steps in simulation (if None = max_episode_steps_)
        p_any_len_episodes = probability between 0 and 1 of change in episode length (if min_max_episode_steps not None)
        full_history = if True max_episode_steps_ = len of ds
        dates = [date; shape (full period length)] dates of user demand
        init_inv = [non-negative integer; shape (n_dates, n_stores, n_items) initial inventories for each stage
        replenishment_prices = [non-negative float; shape (n_dates, n_stores, n_items)] unit cost for replenishment orders at each stage
        lead_time = [non-negative integer] lead times in between stages
        sale_prices = [positive float; shape (n_dates, n_stores, n_items)] unit price for final product
        demand_dist = [integer] value between 1 and 5. Specifies distribution for customer demand.
            1: poisson distribution
            2: binomial distribution
            3: uniform random integer
            4: geometric distribution
            5: user supplied demand values
        user_demand = [non-negative float; shape (n_dates, n_stores, n_items)] user specified demand for each time period in simulation 
        dist_param = [dictionary] named values for parameters fed to statistical distribution.
            poisson: {'lam': <mean value>}
            binomial: {'n': <mean value>, 'p': <probability between 0 and 1 of getting the mean value>}
            integers: {'low' = <lower bound>, 'high': <upper bound>}
            geometric: {'p': <probability. Outcome is the number of trials to success>}   
        lost_demand_inertia = in [0, 1], sets the backlog decay rate 
        lost_demand_cost = in [0, 1], backlog penalty coefficient for unfulfilled demand
        stock_coeff = in [0, 1], holding penalty coefficient for on-hand inventory at each stage
        overhead_costs = in [0, 1], unit overhead cost 
        capacity = [positive integer] capacities for each pair
        seed_env = [integer] seed for random state
        obs_keys = [list] included subspaces of observation space
        raw_date_features = flag for normalization of date features (if False)
        use_final_term = flag for treating end of the input dataset as a terminal condition
        
        Other settings are not mandatory to install 
        """
        self._rng = np.random.default_rng(seed_env)

        self.pairs_shape = (n_stores, n_items)
        self.n_pairs = n_stores * n_items
        self.float_dtype = np.float32

        self.lost_demand_inertia = lost_demand_inertia
        self.obs_keys = set(obs_keys)
        assert len(self.obs_keys) > 0

        self.amortization_type = amortization_type
        self.amortization_gamma = amortization_gamma
        self.p_rand_init_inv = p_rand_init_inv
        self.p_rand_in_transit = p_rand_in_transit
        self.p_rand_balance = p_rand_balance
        self.exp_action_type = exp_action_type
        self.action_scales = action_scales
        self.use_final_term = use_final_term
        self.payout_on_term = payout_on_term
        self.use_weekly_period = use_weekly_period       
        
        # float_action
        self.use_float_actions = float_actions is not None
        if self.use_float_actions:
            self.action_dtype = self.float_dtype
            init_discr, discr_step, discr_schedule_step = float_actions
            self.discretization = init_discr
            self.discretization_step = discr_step
            self.discretization_schedule_steps = discr_schedule_step
            self.total_env_steps = 0
        else:
            self.action_dtype = np.int32
        
        # virtual store
        self.has_virtual_store = has_virtual_store
        self.virtual_margin_ratio = virtual_margin_ratio
        self.zero_vs_init_inv = zero_vs_init_inv
        
        if self.has_virtual_store:
            self.n_real_stores = n_stores
            n_stores = n_stores + 1
            
            self.virtual_store_idx = n_stores - 1
            self.real_stores_idx = slice(0, n_stores - 1)
            
            self.pairs_shape = (n_stores, n_items)
            self.n_pairs = n_stores * n_items
            
            self.virtual_max_initial_inventory = init_inv.max(axis=0).max(axis=0) # (T, S, I) -> (I,)
                    
            init_inv = self.extend_with_virtual_store(
                init_inv, virtual_value=0
            ) 
            
            avg_replenishment_prices = replenishment_prices.mean(axis=1)  # (T, I)
            virtual_replenishment = avg_replenishment_prices[:, None, :]  # (T, 1, I)
            replenishment_prices = np.concatenate([
                replenishment_prices, 
                virtual_replenishment
            ], axis=1)
            
            sale_prices = self.extend_with_virtual_store(
                sale_prices, virtual_value=1.0
            )
        # ===

        is_synthetic = DemandType.parse(demand_dist) != DemandType.HISTORY
        if is_synthetic:
            # For synthetic demand (dist 1-4), prices may be passed as (S, I);
            # tile them to (max_episode_steps_, S, I) so slice_time_range works.
            if replenishment_prices.ndim == 2:
                replenishment_prices = np.broadcast_to(
                    replenishment_prices[None], (max_episode_steps_, n_stores, n_items)
                ).copy()
            if sale_prices.ndim == 2:
                sale_prices = np.broadcast_to(
                    sale_prices[None], (max_episode_steps_, n_stores, n_items)
                ).copy()

        self.ds = Dataset(
            n_stores=n_stores, n_items=n_items,
            dates=DateTimeSeries.make(
                dates=pd.to_datetime(list(dates), format="%d.%m.%Y").tolist() if dates is not None else None,
                raw_date_features=raw_date_features,
                use_abs_axis=use_date_abs_axis,
                use_weekly_period=use_weekly_period
            ),
            initial_inventory=init_inv,
            replenishment_prices=replenishment_prices,
            lead_time=lead_time,
            sale_prices=sale_prices,
            demand=Demand.make(
                demand_type=DemandType.parse(demand_dist), rng=self._rng,
                history=user_demand, distribution_params=dist_param
            ),
            lost_demand_cost=lost_demand_cost,
            overhead_costs=overhead_costs,
            capacity=capacity,

            max_initial_inventory=init_inv.max(0),
            mean_initial_inventory=init_inv.mean(0),
            n_steps=max_episode_steps_ if is_synthetic else None,
        )
        
        if self.has_virtual_store:
            if hasattr(self.ds.demand, 'history'):
                self.ds.demand.history = self.extend_with_virtual_store(
                self.ds.demand.history, virtual_value=0
            )
        
        self.stock_coeff = stock_coeff
                        
        validate_dataset(self.ds)
                
        # augmentation
        self._precompute_augmentation_stats()

        self.set_time_limits(
            max_episode_steps=max_episode_steps_, min_max_episode_steps=min_max_episode_steps,
            p_any_len_episodes=p_any_len_episodes, full_history=full_history
        )

        assert is_historic_prices(self.ds), "Prices must be 3D (T, S, I)."
        if self.ds.dates is not None:
            assert self.ds.T == self.ds.demand.n_active_days == self.ds.sale_prices.shape[0]
        assert 0.0 <= self.lost_demand_inertia <= 1.0
        assert all(key in SupportedObsKeys for key in self.obs_keys)

        # ==> action and observation spaces
        # NB: action space is required to be the first
        self.action_space = gym.spaces.Box(
            low=0, high=self.ds.capacity, shape=self.pairs_shape, dtype=self.float_dtype,
        )
        self.observation_space = spaces.Dict(self._get_obs_space_dict())
        pprint_shape(self.observation_space, key="[Env] OBS space")
        pprint_shape(self.action_space, key="[Env] ACT space")

    
    # virtual store
    def extend_with_virtual_store(self, arr, virtual_value=0.0):
        if arr.ndim == 3:  # (T, S, I)
            virtual_slice = np.full((arr.shape[0], 1, arr.shape[2]), virtual_value, dtype=arr.dtype)
            return np.concatenate([arr, virtual_slice], axis=1)
        return arr
    
    
    # noinspection PyUnresolvedReferences
    # noinspection PyAttributeOutsideInit
    def set_time_limits(
            self, save_state: bool = False,
            max_episode_steps: int = None, min_max_episode_steps: int = None,
            p_any_len_episodes: float = 0.0, full_history=False,
    ):
        old_config = None
        if save_state:
            old_config = dict(
                max_episode_steps=self.max_episode_steps,
                min_max_episode_steps=self.min_max_episode_steps,
                p_any_len_episodes=self.p_any_len_episodes,
                full_history=self.full_history,
            )

        if full_history:
            if self.ds.dates is not None:
                max_episode_steps = self.ds.T - 1
            elif max_episode_steps is None:
                # Synthetic demand has no dataset length; keep the existing limit.
                max_episode_steps = self.max_episode_steps
        if min_max_episode_steps is None:
            min_max_episode_steps = max_episode_steps

        self.full_history = full_history
        self.max_episode_steps = max_episode_steps
        self.min_max_episode_steps = min_max_episode_steps
        self.p_any_len_episodes = p_any_len_episodes
        assert self.max_episode_steps > 0
        assert self.min_max_episode_steps > 0

        return old_config

    def _get_obs_space_dict(self):
        # Unlike `OrderedDict`, Gymnasium does not treat `dict` as
        # preserving order collection (although it became such since py 3.7) and sort it
        #   => using `OrderedDict` here we define the order by insertion
        obs_dict = OrderedDict()
        # single-feature shape
        sf_shape = (*self.pairs_shape, 1)
        if "inventory" in self.obs_keys:
            obs_dict["inventory"] = gym.spaces.Box(
                low=0, high=self.ds.capacity, shape=sf_shape, dtype=self.float_dtype
            )
        if "in transit" in self.obs_keys:
            obs_dict["in transit"] = spaces.Box(
                low=0, high=self.ds.capacity * self.ds.lead_time, shape=sf_shape, dtype=self.float_dtype
            )
        if "date" in self.obs_keys and self.ds.dates is not None:
            self.date_dtype = self.float_dtype
            self.ds.dates.set_feature_output_format(shape=(1, 1, 1), dtype=self.float_dtype)
            obs_dict["date"] = self.ds.dates.space()
        if "purchase" in self.obs_keys:
            asp = self.action_space
            # noinspection PyUnresolvedReferences
            obs_dict["purchase"] = spaces.Box(
                low=asp.low.reshape(sf_shape),
                high=asp.high.reshape(sf_shape),
                shape=sf_shape,
                dtype=asp.dtype,
            )
        if "demand" in self.obs_keys:
            obs_dict["demand"] = spaces.Box(
                low=0, high=self.ds.capacity, shape=sf_shape, dtype=self.float_dtype
            )
        if "balance" in self.obs_keys:
            obs_dict["balance"] = spaces.Box(
                low=-np.inf, high=np.inf, shape=sf_shape, dtype=self.float_dtype
            )
        return obs_dict

    def _get_observation(self):
        t = self.ep_state.step
        # single-feature shape
        sf_shape = (*self.pairs_shape, 1)
        dtype = self.float_dtype

        obs = {}
        if "inventory" in self.obs_keys:
            obs["inventory"] = self.ep_state.inventory.copy().astype(dtype).reshape(sf_shape)
        if "in transit" in self.obs_keys:
            total_in_transit = self.ep_state.inventory_in_transit.sum(0)
            obs["in transit"] = total_in_transit.astype(dtype).reshape(sf_shape)
        if "date" in self.obs_keys and self.ds.dates is not None:
            obs["date"] = self.ep_data.dates.at(t)
        if "purchase" in self.obs_keys:
            obs["purchase"] = self.ep_state.last_purchase.astype(dtype).reshape(sf_shape)
        if "demand" in self.obs_keys:
            obs["demand"] = self.ep_state.last_demand.astype(dtype).reshape(sf_shape)
        if "balance" in self.obs_keys:
            obs["balance"] = self.balance.astype(dtype).reshape(sf_shape)
        return obs


    # noinspection PyPep8Naming
    def reset(self, seed=None, options=None):
        """
        Create and initialize all variables and containers:
            demand [shape (max_episode_steps, n_stores, n_items)] = customer demand at each period during episode
            sale_prices [shape (max_episode_steps, n_stores, n_items)] = episode sale prices
            replenishment_prices [shape (max_episode_steps, n_stores, n_items)] = episode replenishment_prices
            initial_inventory [shape (n_stores, n_items)] = initial inventory at the start of episode
            inventory [shape (n_stores, n_items)] = on hand inventory at the start of each period
            inventory_in_transit [shape (lead_time, n_stores, n_items)] = pipeline inventory at the start of each period
            demand_backlog [shape (n_stores, n_items)] = backlog at the start of each period    
            last_purchase [shape (n_stores, n_items)] = replenishment order placed at last period
            last_demand [shape (n_stores, n_items)] = real demand at last period
        """
        ix_t, epT = self._sample_time_ix()

        episode_demand = self.ds.demand.slice_time_range(ix_t, epT)
        sale_prices = slice_time_range(self.ds.sale_prices, ix_t, epT)
        cost_prices = slice_time_range(self.ds.replenishment_prices, ix_t, epT)

        episode_dates = None
        if self.ds.dates is not None:
            # Truncated step requires us showing the <epT+1>'s date => we slice with one more date
            episode_dates = self.ds.dates.slice_range(ix_t, epT + 1)

        initial_inventory = self._sample_initial_inventory(ix_t)

        self.ep_data = EpisodeDataset(
            start_ix_t=ix_t,
            dates=episode_dates,
            initial_inventory=initial_inventory,
            replenishment_prices=cost_prices,
            sale_prices=sale_prices,
            demand=episode_demand,
            n_steps=epT if episode_dates is None else None,
        )
        self.ep_state = EpisodeState(
            inventory=self.ep_data.initial_inventory.astype(self.action_dtype),
            inventory_in_transit=np.zeros((self.ds.lead_time, *self.pairs_shape), dtype=self.action_dtype),
            inventory_in_transit_sum=np.zeros(self.pairs_shape, dtype=self.action_dtype),
            demand_backlog=np.zeros(self.pairs_shape, dtype=np.int32),
            last_purchase=np.zeros(self.pairs_shape, dtype=self.action_dtype),
            last_demand=np.zeros(self.pairs_shape, dtype=np.int32),
            # NB: it's an approximation
            cost_price=at(self.ep_data.replenishment_prices, ix_t=0),
        )
        
        # experimental: move to the state
        self.balance = np.zeros(self.pairs_shape)
        
        # augmentation 
        self._sample_in_transit_augmentation()
        self._sample_balance_augmentation()

        self.ep_stats = EpisodeStats(
            inventory_sum=self.ep_state.inventory.copy(),
            sold_units_sum=np.zeros(self.pairs_shape, dtype=np.int32),
            out_of_stock_duration=np.zeros(self.pairs_shape, dtype=np.int32),
            max_out_of_stock_duration=0,
        )
        if self.has_virtual_store:
            self.ep_stats.inventory_sum_virtual = self.ep_state.inventory[self.virtual_store_idx].copy()
            self.ep_stats.sold_units_sum_virtual = np.zeros(self.ds.n_items, dtype=np.int32)
                    
        obs = self._get_observation()
        return obs, {}

    def step(self, action):
        """
        Take a step in time in the multi-period inventory management problem.
        action = [positive float; shape (n_stores, n_items)] number of units to request from suppliers
        """
        # experimental: action exponentiation
        if self.action_scales is not None:
            action = action * self.action_scales

        if self.exp_action_type == 'none':
            pass
        elif self.exp_action_type == 'exp':
            action = np.exp(action)
        elif self.exp_action_type == 'expm1':
            action = np.exp(action) - 1.0            

        if action.shape != self.pairs_shape:
            raise ValueError(
                f"Action shape {action.shape} doesn't match expected {self.pairs_shape}"
            )

        purchase_order = np.clip(action, 0.0, self.ds.capacity)

        t = self.ep_state.step
        
        purchase_price = at(self.ep_data.replenishment_prices, ix_t=t)
        
        purchase_order = self.apply_action_discretization(purchase_order)

        # ==> Process delivery and place purchase order
        ix_transit_deque = t % self.ds.lead_time
        arrived_purchases = self.ep_state.inventory_in_transit[ix_transit_deque]
        self.ep_state.inventory_in_transit_sum = (
            self.ep_state.inventory_in_transit_sum - arrived_purchases + purchase_order
        )

        inventory = self.ep_state.inventory + arrived_purchases
        # reuse the slot with the purchase order, as in deque, to be delivered at <t + leadT>
        self.ep_state.inventory_in_transit[ix_transit_deque] = purchase_order
                
        self.ep_state.last_purchase = purchase_order
        self.ep_stats.purchased_units_sum += purchase_order.sum()

        # ==> Process demand units: real and accumulated in the backlog
        demand = self.ep_data.demand.at(ix_t=t, size=self.pairs_shape)
        
        if self.has_virtual_store:
            # virtual store
            virtual_inventory = inventory[self.virtual_store_idx]
            real_stores_demand = demand[self.real_stores_idx]
            real_stores_inventory = inventory[self.real_stores_idx]
            real_stores_backlog = self.ep_state.demand_backlog[self.real_stores_idx]
            
            total_shortage = np.maximum(0, (real_stores_demand + real_stores_backlog) - real_stores_inventory)
            total_shortage_per_item = total_shortage.sum(axis=0)
            
            available_from_virtual = np.minimum(virtual_inventory, total_shortage_per_item)
            
            # allocation of virtual store inventory
            if available_from_virtual.sum() > 0:
                allocation_ratio = np.divide(
                    total_shortage, 
                    total_shortage_per_item[None, :],
                    where=total_shortage_per_item[None, :] > 0,
                    out=np.zeros_like(total_shortage, dtype=np.float32)
                )
                allocated = np.floor(allocation_ratio * available_from_virtual[None, :]).astype(np.int32)
                
                remainder = available_from_virtual - allocated.sum(axis=0)
                for item_idx in np.where(remainder > 0)[0]:
                    store_idx = self._rng.choice(self.n_real_stores)
                    allocated[store_idx, item_idx] += remainder[item_idx]
                
                inventory[self.real_stores_idx] += allocated
                inventory[self.virtual_store_idx] -= allocated.sum(axis=0)
                
                virtual_units_sold = allocated.sum(axis=0)
                
                # logging of virtual transfers
                self.virtual_transfers = allocated
            else:
                self.virtual_transfers = np.zeros_like(real_stores_demand)
                virtual_units_sold = np.zeros(self.ds.n_items, dtype=np.int32)
                
            # lost demand of virtual store
            virtual_unmet_demand = total_shortage_per_item - virtual_units_sold
            
        # experimental: float_action
        units_sold = np.minimum(np.floor(inventory).astype(np.int32), demand)
        #=== 
        unmet_demand = demand - units_sold
        self.ep_state.last_demand = demand
        self.ep_stats.demand_sum += demand.sum()
        
        inventory -= units_sold
        # experimental: float_action
        units_sold_from_backlog = np.minimum(np.floor(inventory).astype(np.int32), self.ep_state.demand_backlog)
        #=== 
        inventory -= units_sold_from_backlog
                
        self.ep_state.inventory = inventory
        self.ep_stats.inventory_sum += inventory

        # + <unmet current real demand> - <met previously unmet demand>
        delta_total_unmet_demand = unmet_demand - units_sold_from_backlog
        # prev backlog + new real demand - eliminated backlog demand, then apply inertia (=decay)
        new_demand_backlog = self.lost_demand_inertia * (
            self.ep_state.demand_backlog + delta_total_unmet_demand
        )
        self.ep_state.demand_backlog = np.round(new_demand_backlog).astype(np.int32)
        self.ep_stats.lost_sales_units_sum += delta_total_unmet_demand.sum()
        self.ep_stats.unmet_demand_events_sum += np.count_nonzero(unmet_demand)
        self.ep_stats.out_of_stock_duration = np.where(
            self.ep_state.inventory == 0, self.ep_stats.out_of_stock_duration + 1, 0
        )
        self.ep_stats.max_out_of_stock_duration = max(
            self.ep_stats.max_out_of_stock_duration, self.ep_stats.out_of_stock_duration.max()
        )

        # ==> Calculate main target metrics
        sale_prices = at(self.ep_data.sale_prices, ix_t=t)
        
        units_sold_total = units_sold + units_sold_from_backlog
        revenue = sale_prices * units_sold_total
        revenue_for_reward = revenue.copy()
        
        lost_revenue = sale_prices * unmet_demand
        
        if self.has_virtual_store:
            # virtual store
            virtual_cost_prices = purchase_price[self.virtual_store_idx]
            margin_per_unit = sale_prices[self.real_stores_idx] - virtual_cost_prices[None, :]
            margin_per_unit = np.maximum(margin_per_unit, 0.0)
            
            # cover of costs of virtual store
            cost_coverage = virtual_cost_prices[None, :] * self.virtual_transfers 
            
            # virtual store part of margin 
            virtual_profit_part = margin_per_unit * self.virtual_transfers * self.virtual_margin_ratio
            virtual_store_revenue = (cost_coverage + virtual_profit_part).sum(axis=0)
            
            real_stores_revenue = revenue[self.real_stores_idx] - (cost_coverage + virtual_profit_part)
            
            revenue[self.real_stores_idx] = real_stores_revenue
            revenue[self.virtual_store_idx] = virtual_store_revenue
            
            # virtual store unmet demand penalty
            lost_revenue[self.virtual_store_idx] = virtual_cost_prices * virtual_unmet_demand            
      
        replenishment_cost = purchase_price * purchase_order
        unmet_demand_penalty = self.ds.lost_demand_cost * lost_revenue

        # overheads per pair = coeff * replenishment_cost
        overhead_costs = self.ds.overhead_costs * replenishment_cost  # (S, I)

        # stock penalty
        stock_penalty = self.stock_coeff * inventory * purchase_price

        costs = replenishment_cost + overhead_costs     
        profit = revenue - costs
        profit_for_reward = revenue_for_reward - costs 
        # == 

        total_revenue = np.sum(revenue)
        total_replenishment_cost = np.sum(replenishment_cost)
        total_unmet_demand_penalty = np.sum(unmet_demand_penalty)
        total_overhead_costs = np.sum(overhead_costs)
        total_costs = total_replenishment_cost + total_overhead_costs
        total_profit = total_revenue - total_costs

        self.ep_stats.profit_sum += total_profit
        self.ep_stats.revenue_sum += total_revenue
        self.ep_stats.costs_sum += total_costs
        self.ep_stats.lost_revenue_sum += lost_revenue.sum()
        self.ep_stats.sold_units_sum += units_sold_total

        # ==> Recalc avg cost of goods
        cost_prices = self.ep_state.cost_price
        tot_inv = self.ep_state.inventory + self.ep_state.inventory_in_transit_sum
        tot_cost = tot_inv * cost_prices + purchase_order * (purchase_price - cost_prices)
        self.ep_state.cost_price = tot_cost / (tot_inv + 1e-8)

        # amortization
        am = self.amortization_gamma
        if self.amortization_type == 'none':
            ind_reward = profit_for_reward - unmet_demand_penalty - stock_penalty

        elif self.amortization_type == 'costs':
            # costs are amortized, revenue is paid immediately
            immediate_costs = stock_penalty + unmet_demand_penalty
            balance = self.balance + costs
            amort_costs = (1.0 - am) * balance
            self.balance = balance - amort_costs
            ind_reward = revenue_for_reward - (amort_costs + immediate_costs)

        elif self.amortization_type == 'non-profit':
            # costs are amortized, any returned costs from sales affect balance,
            # but margin (=sale_price - cost_price) is paid out immediately
            immediate_costs = stock_penalty + unmet_demand_penalty
            returned_costs = np.minimum(cost_prices * units_sold_total, -self.balance)
            clean_profit = revenue_for_reward - returned_costs

            balance = self.balance + returned_costs - costs
            balance_payout = (1.0 - am) * balance
            self.balance = balance - balance_payout
            ind_reward = clean_profit + balance_payout - immediate_costs

        elif self.amortization_type == 'all':
            # all balance is amortized
            immediate_costs = stock_penalty + unmet_demand_penalty
            clean_profit = revenue_for_reward - costs
            balance = self.balance + clean_profit
            balance_payout = (1.0 - am) * balance
            self.balance = balance - balance_payout
            ind_reward = balance_payout - immediate_costs

        if self.has_virtual_store:
            # for metrics
            self.ep_stats.inventory_sum_virtual += inventory[self.virtual_store_idx]
            self.ep_stats.sold_units_sum_virtual += virtual_units_sold
            self.ep_stats.unmet_demand_units_sum_virtual += virtual_unmet_demand.sum()
            self.ep_stats.purchased_units_sum_virtual += purchase_order[self.virtual_store_idx].sum()
            
            self.ep_stats.reward_sum_virtual += np.sum(ind_reward[self.virtual_store_idx])
            self.ep_stats.profit_sum_virtual += np.sum(profit[self.virtual_store_idx])
            self.ep_stats.revenue_sum_virtual += np.sum(revenue[self.virtual_store_idx])
            self.ep_stats.costs_sum_virtual += np.sum(costs[self.virtual_store_idx])
            self.ep_stats.lost_revenue_sum_virtual += np.sum(lost_revenue[self.virtual_store_idx])
        
        self.ep_state.step += 1
        truncated = self.ep_state.step >= self.ep_data.T
        # use_final_term flag: if an episode ends with the last date in the entire dataset,
        # we set it as terminal and also unset truncated
        terminated = (
            self.use_final_term
            and truncated
            and self.ds.dates is not None
            and self.ep_data.dates.end_date == self.ds.dates.end_date
        )
        truncated = truncated and not terminated

        if terminated and self.payout_on_term:
            if self.amortization_type in ['costs', 'non-profit', 'all']:
                self.balance = self.balance * 0.0
            tot_inv = self.ep_state.inventory + self.ep_state.inventory_in_transit_sum
            ind_reward = ind_reward + tot_inv * self.ep_state.cost_price * 0.5

            self.ep_state.inventory = self.ep_state.inventory * 0.0
            self.ep_state.inventory_in_transit = self.ep_state.inventory_in_transit * 0.0
            self.ep_state.inventory_in_transit_sum = self.ep_state.inventory_in_transit_sum * 0.0

        total_reward = ind_reward.sum()
        self.ep_stats.reward_sum += total_reward

        obs = self._get_observation()
        reward = total_reward

        # logging
        info = {
            "total_reward": total_reward,
            "ind_reward": ind_reward,

            "ind_reward_revenue": revenue,
            "ind_reward_costs": costs,
            
            "stock_penalty": stock_penalty,      
            "unmet_demand_penalty": unmet_demand_penalty,
        }
        if terminated or truncated:
            info["episode_extra_stats"] = self._get_episode_stats()

        return obs, reward, terminated, truncated, info

    def apply_action_discretization(self, purchase_order):
        if not self.use_float_actions:
            return np.round(purchase_order).astype(np.int32)

        self.total_env_steps += 1
        if self.total_env_steps % self.discretization_schedule_steps == 0:
            new_discretization = self.discretization + self.discretization_step
            self.discretization = min(1, new_discretization)

        purchase_order = purchase_order.astype(self.action_dtype)
        return self.discretization * np.round(purchase_order / self.discretization)

    def _sample_time_ix(self):
        """Uniformly sample an episode start time, such that entire episode is within `max_t`."""
        if self.ds.dates is None:
            # Synthetic demand: no temporal dataset; always start at index 0.
            return 0, self.max_episode_steps

        min_t = self.min_max_episode_steps
        max_t = self.max_episode_steps
        tot_t = self.ds.T
        p_any_t = self.p_any_len_episodes

        # For an episode, we require epT + 1 dates, where +1 date is for the truncated step
        max_t_0 = tot_t - (min_t + 1)
        # Since `high` is not included add +1
        t_0 = self._rng.integers(0, max_t_0 + 1)

        max_ep_t = tot_t - (t_0 + 1)
        ep_t = min(max_t, max_ep_t)
        if p_any_t > 0.0 and self._rng.random() < p_any_t:
            ep_t = self._rng.integers(min_t, max_ep_t + 1)
        return t_0, ep_t

    def _get_episode_stats(self):
        stats = self.ep_stats
        n_steps = self.ep_state.step
        n_pairs = self.n_pairs

        # NB: most metrics are averaged over period, i.e. avg daily value
        # => these are the only total metrics
        total_reward = stats.reward_sum / n_steps
        total_profit = stats.profit_sum / n_steps
        total_revenue = stats.revenue_sum / n_steps
        total_costs = stats.costs_sum / n_steps

        # => others are averaged over pairs
        reward = total_reward / n_pairs
        profit = total_profit / n_pairs
        revenue = total_revenue / n_pairs
        costs = total_costs / n_pairs

        # inventory is measured +1 time (init inv in the beginning)
        inventory = stats.inventory_sum.mean() / (n_steps + 1)
        sold_units = stats.sold_units_sum.mean() / n_steps

        inventory_turnover = self._calculate_inventory_turnover()
        max_out_of_stock_duration = stats.max_out_of_stock_duration
        unmet_demand_events = stats.unmet_demand_events_sum / n_steps / n_pairs
        unmet_demand_units = stats.lost_sales_units_sum / n_steps / n_pairs
        lost_revenue = stats.lost_revenue_sum / n_steps / n_pairs

        purchased_units = stats.purchased_units_sum / n_steps / n_pairs
        demand = stats.demand_sum / n_steps / n_pairs

        sold_units_ratio = sold_units / (demand + 1e-6)
        profit_margin = 100 * profit / revenue if revenue != 0 else 0.0

        metrics = {
            "total_reward": total_reward,  
            "total_profit": total_profit,
            "total_revenue": total_revenue,
            "total_costs": total_costs,

            "reward": reward,
            "profit": profit,
            "revenue": revenue,
            "costs": costs,
            
            "inventory": inventory,
            "purchased_units": purchased_units,
            "sold_units": sold_units,  #only real
            "sold_units_ratio": sold_units_ratio,  #only real

            "unmet_demand_events": unmet_demand_events, #only real
            "unmet_demand_units": unmet_demand_units, #only real
            "lost_revenue": lost_revenue,

            "inventory_turnover_days": inventory_turnover, #only real
            "max_OoS_duration": max_out_of_stock_duration,
            
            "profit_margin": profit_margin,
        }
        
        if self.has_virtual_store:
            n_real_pairs = self.n_real_stores * self.ds.n_items
            
            virtual_reward = stats.reward_sum_virtual / n_steps
            virtual_profit = stats.profit_sum_virtual / n_steps
            virtual_revenue = stats.revenue_sum_virtual / n_steps
            virtual_costs = stats.costs_sum_virtual / n_steps
            
            real_inventory_sum = stats.inventory_sum[self.real_stores_idx]
            real_inventory = real_inventory_sum.mean() / (n_steps + 1)
            virtual_inventory = stats.inventory_sum_virtual.mean() / (n_steps + 1)
            
            real_purchased_units_sum = stats.purchased_units_sum - stats.purchased_units_sum_virtual
            real_purchased_units = real_purchased_units_sum / n_steps / n_real_pairs
            virtual_purchased_units = stats.purchased_units_sum_virtual / n_steps
            
            virtual_sold_units = stats.sold_units_sum_virtual.mean() / n_steps
            virtual_unmet_demand_units = stats.unmet_demand_units_sum_virtual / n_steps
            
            real_lost_revenue_sum = (stats.lost_revenue_sum - stats.lost_revenue_sum_virtual) / n_steps / n_real_pairs

            metrics.update({
                "reward_virtual": virtual_reward,
                "profit_virtual": virtual_profit,
                "revenue_virtual": virtual_revenue,
                "costs_virtual": virtual_costs,
                
                "inventory": real_inventory,  #only real
                "inventory_virtual": virtual_inventory,
                "purchased_units": real_purchased_units,  #only real
                "purchased_units_virtual": virtual_purchased_units,
                "sold_units_virtual": virtual_sold_units,
                
                "unmet_demand_units_virtual": virtual_unmet_demand_units,
                "lost_revenue": real_lost_revenue_sum, #only real
            })

        if self.use_float_actions:
            metrics |= {'float_discr': self.discretization}
        
        return metrics

    def _calculate_inventory_turnover(self):
        """
        Return inventory turnover days.

        Inventory turnover days (ITD) is an avg # of days required to sell the avg inventory:
            ITD = period / turnover-ratio (over period)
                or
                = 1 / (turnover-ratio (over period) / period)
                = 1 / turnover-ratio (avg)

        Inventory turnover ratio (ITR) is:
            ITR (period) = # of units sold (over period) / avg # of units (for period)
            or
            ITR (avg) = avg # of units sold / avg # of units (for period)

        NB: in actual financial equations they use COGS and cost of inventory or net sales
            and avg inventory at selling price, i.e. operate money.
            We use units there for simplicity.
        """
        n_steps = self.ep_state.step
        # due to including an initial inventory, +1 in the reminder
        avg_inventory = self.ep_stats.inventory_sum / (n_steps + 1)
        avg_sold_items = self.ep_stats.sold_units_sum / n_steps

        mask = np.logical_and(avg_sold_items > 1e-6, avg_inventory > 1e-6)
        if not np.any(mask):
            return 0.0

        turnover_ratio = avg_inventory[mask] / avg_sold_items[mask]
        return np.mean(turnover_ratio)

    # ============================== AUGMENTATIONS: ==============================

    # augmentation
    def _precompute_augmentation_stats(self):
        if self.ds.demand.is_historical:
            nz_means, nz_counts = get_non_zero_stats(self.ds.demand.history)
            days = self.ds.demand.history.shape[0]
            self.demand_nz_prob = nz_counts / days
            self.demand_nz_mean = nz_means

        self.avg_sale_prices = self.ds.sale_prices.mean(axis=0)
        self.avg_replenishment_prices = self.ds.replenishment_prices.mean(axis=0)
        if self.ds.demand.is_historical:
            self.avg_demand = self.ds.demand.history.mean(axis=0)
        else:
            self.avg_demand = np.ones(self.pairs_shape, dtype=self.float_dtype)
        self.avg_daily_revenue = self.avg_sale_prices * self.avg_demand
        self.avg_rep_costs = self.avg_replenishment_prices * self.avg_demand
        self.avg_daily_clean_profit = self.avg_daily_revenue - self.avg_rep_costs

    def _sample_initial_inventory(self, ix_t):
        # experimental: random initial inventory
        if self.has_virtual_store and not self.zero_vs_init_inv:
            self.ds.initial_inventory[self.virtual_store_idx] = self.virtual_max_initial_inventory.copy()
        
        if is_time_dependent_initial_inventory(self.ds):
            real_initial_inventory = at(self.ds.initial_inventory, ix_t=ix_t)
        else:
            real_initial_inventory = self.ds.initial_inventory
            
        if self.p_rand_init_inv is None or self.p_rand_init_inv < 1e-5:
            return real_initial_inventory

        # sample how we choose the high for synthetic initial inv
        if self._rng.random() < 0.2:
            max_init_inv = self.ds.max_initial_inventory
        else:
            max_init_inv = self.ds.mean_initial_inventory
        
        # virtual store
        if self.has_virtual_store:
            synth_real_stores = self._rng.integers(0, max_init_inv[self.real_stores_idx] * 2 + 1, size=(self.n_real_stores, self.ds.n_items))
            synth_virtual = self._rng.integers(
                0, self.virtual_max_initial_inventory + 1, size=(1, self.ds.n_items)
            )
            synth_initial_inventory = np.vstack([synth_real_stores, synth_virtual])
            
        else:
            synth_real_stores = self._rng.integers(0, max_init_inv * 2 + 1, size=(self.ds.n_stores, self.ds.n_items))
            synth_initial_inventory = synth_real_stores

        initial_inventory = np.where(
            self._rng.random(self.pairs_shape) < self.p_rand_init_inv,
            synth_initial_inventory, real_initial_inventory
        )
        return initial_inventory

    def _sample_in_transit_augmentation(self):
        # experimental: random initial transit
        if (self.p_rand_in_transit is None or
            self._rng.random() >= self.p_rand_in_transit or
            not self.ds.demand.is_historical):
            return

        in_transit_shape = (self.ds.lead_time, *self.pairs_shape)

        nz_flag = self._rng.random(in_transit_shape) < self.demand_nz_prob
        order_size_multiplier = self._rng.uniform(0.05, 1.0, size=in_transit_shape)
        transit_order = self.demand_nz_mean * order_size_multiplier
        transit_order = np.where(nz_flag, transit_order, 0)
        transit_order = np.round(transit_order).astype(np.int32)
        transit_order = np.clip(transit_order, 0, self.ds.capacity)

        self.ep_state.inventory_in_transit[:] = transit_order
        self.ep_state.inventory_in_transit_sum = self.ep_state.inventory_in_transit.sum(0)

    def _sample_balance_augmentation(self):
        # experimental: random initial balance
        days_before = 5

        if (self.amortization_type == 'none' or
            self.p_rand_balance is None or
            self._rng.random() >= self.p_rand_balance or
            not self.ds.demand.is_historical):
            return

        if self.amortization_type in ('non-profit', 'all'):
            balance = self.avg_daily_clean_profit * days_before
        else:
            balance = self.avg_rep_costs * days_before

        # add random
        balance_multiplier = self._rng.uniform(0.05, 1.05, size=self.pairs_shape)
        balance = balance * balance_multiplier
        balance = np.maximum(0, balance).astype(self.float_dtype)
        self.balance = balance

# ============================== Dataset structures ==============================

class DemandType(IntEnum):
    POISSON = 1
    BINOMIAL = auto()
    UNIFORM = auto()
    GEOMETRIC = auto()
    HISTORY = auto()

    @staticmethod
    def parse(x):
        if isinstance(x, str):
            return DemandType[x.upper()]
        return DemandType(x)


class Demand:
    """Represent demand, either historical or dynamically sampled."""
    type: DemandType

    # historical demand: (S, I, T) >=0
    history: npt.NDArray[int] | None

    # dynamically generated demand
    generator: Callable | None
    distribution_params: dict | None

    def __init__(self, demand_type):
        self.type = demand_type

    @property
    def is_historical(self):
        return self.type == DemandType.HISTORY

    @property
    def n_active_days(self):
        if not self.is_historical:
            return 1
        return self.history.shape[0]

    def slice_time_range(self, ix_t=None, n=None):
        demand = Demand(self.type)
        if self.is_historical:
            demand.history = slice_time_range(self.history, ix_t, n)
        else:
            demand.generator = self.generator
        return demand

    def at(
            self, *,
            ix_s: TIndex = slice(None), ix_i: TIndex = slice(None), ix_t: TIndex = slice(None),
            size=None
    ):
        if self.is_historical:
            return at(self.history, ix_s=ix_s, ix_i=ix_i, ix_t=ix_t)
        else:
            return self.generator(size=size)

    @staticmethod
    def make(demand_type, rng, history=None, distribution_params=None):
        demand = Demand(demand_type)
        if demand.is_historical:
            demand.history = history
        else:
            demand.generator = get_demand_generator(rng, demand.type, **distribution_params)
            demand.distribution_params = distribution_params
        return demand


@dataclass
class DateTimeSeries:
    """Contains a range of dates."""
    dates: list[pd.Timestamp]
    start_date: pd.Timestamp
    end_date: pd.Timestamp

    n_total_days_in_whole_history: int
    n_total_days: int
    n_active_days: int

    days_since_start: npt.NDArray[int]
    month: npt.NDArray[int]
    # in weekly format = week_of_year!
    day_of_year: npt.NDArray[int]
    day_of_week: npt.NDArray[int]

    feature_shape: tuple[int, ...] = None
    feature_dtype: np.dtype = None

    raw_date_features: bool = True
    use_abs_axis: bool = True
    
    # experimental: week period 
    use_weekly_period: bool = False
    # ===

    def set_feature_output_format(self, shape, dtype):
        self.feature_shape = shape
        self.feature_dtype = dtype

    def slice_range(self, ix, n):
        ixs = get_slice_from_cnt(ix, n)

        dates = self.dates[ixs]
        start_date = dates[0]
        end_date = dates[-1]
        n_total_days = (end_date - start_date).days + 1
        return DateTimeSeries(
            dates=dates, start_date=start_date, end_date=end_date,
            n_total_days=n_total_days, n_active_days=n,
            days_since_start=self.days_since_start[ixs], month=self.month[ixs],
            day_of_year=self.day_of_year[ixs], day_of_week=self.day_of_week[ixs],
            feature_shape=self.feature_shape, feature_dtype=self.feature_dtype,
            raw_date_features=self.raw_date_features,
            use_abs_axis=self.use_abs_axis,
            use_weekly_period=self.use_weekly_period,
            n_total_days_in_whole_history=self.n_total_days_in_whole_history
        )

    def space(self):
        shape, dtype = self.feature_shape, self.feature_dtype
        ord_features = OrderedDict()

        if self.raw_date_features:
            if self.use_abs_axis:
                ord_features['days_since_start'] = spaces.Box(
                    low=0, high=self.n_total_days, shape=shape, dtype=dtype
                )
            ord_features |= OrderedDict(
                month=spaces.Box(low=1, high=12+1, shape=shape, dtype=dtype),
                # experimental: week period
                day_of_year=spaces.Box(
                    low=1,
                    high=(53+1 if self.use_weekly_period else 366+1),
                    shape=shape,
                    dtype=dtype
                ),
            )
            # experimental: week period
            if not self.use_weekly_period:
                ord_features['day_of_week'] = spaces.Box(low=0, high=7, shape=shape, dtype=dtype)
            # ===
        else:
            if self.use_abs_axis:
                ord_features['days_since_start'] = spaces.Box(
                    low=-1.0, high=1.0, shape=shape, dtype=dtype
                )

            # month features are excluded since they are just more discrete DoY features
            ord_features |= OrderedDict(
                day_of_year_sin=spaces.Box(low=-1.0, high=1.0, shape=shape, dtype=dtype),
                day_of_year_cos=spaces.Box(low=-1.0, high=1.0, shape=shape, dtype=dtype),
            )
            # experimental: week period
            if not self.use_weekly_period:
                ord_features['day_of_week_sin'] = spaces.Box(
                    low=-1.0, high=1.0, shape=shape, dtype=dtype
                )
                ord_features['day_of_week_cos'] = spaces.Box(
                    low=-1.0, high=1.0, shape=shape, dtype=dtype
                )
            # ===
        return spaces.Dict(ord_features)

    def at(self, ix):
        features = {}
        if self.raw_date_features:
            if self.use_abs_axis:
                features['days_since_start'] = self.days_since_start[ix]

            features |= dict(
                month=self.month[ix],
                day_of_year=self.day_of_year[ix], # in weekly format it's week_of_year
            )
            # experimental: week period
            if not self.use_weekly_period:
                features['day_of_week'] = self.day_of_week[ix]
            # ===
        else:
            half_T = self.n_total_days_in_whole_history / 2
            # experimental: week period
            max_period = 53 if self.use_weekly_period else 366
            day_of_year_rad = self._to_radians(self.day_of_year[ix], 1, max_period+1)
            # ===

            if self.use_abs_axis:
                # print(self.days_since_start[ix])
                # print(half_T)
                features['days_since_start'] = (self.days_since_start[ix] - half_T) / half_T
                # print(features['days_since_start'])

            features |= dict(
                day_of_year_sin=np.sin(day_of_year_rad),
                day_of_year_cos=np.cos(day_of_year_rad),
            )
            # experimental: week period
            if not self.use_weekly_period:
                day_of_week_rad = self._to_radians(self.day_of_week[ix], 0, 7)
                features['day_of_week_sin'] = np.sin(day_of_week_rad)
                features['day_of_week_cos'] = np.cos(day_of_week_rad)
            # ===

        features = {
            k: np.array([v], dtype=self.feature_dtype).reshape(self.feature_shape)
            for k, v in features.items()
        }
        return features

    @staticmethod
    def _to_radians(x, min_x, max_x):
        return 2.0 * np.pi * (x - min_x) / (max_x - min_x)

    @staticmethod
    def make(dates, raw_date_features, use_weekly_period=False, use_abs_axis=True):
        if dates is None:
            return None
        start_date = dates[0]
        end_date = dates[-1]
        n_total_days = (end_date - start_date).days
        n_active_days = len(dates)

        days_since_start = np.array([(date - start_date).days for date in dates])
        month = np.array([date.month for date in dates])
        
        # experimental: week period 
        # in weekly format day_of_year = week_of_year
        if use_weekly_period:
            day_of_year = np.array([date.isocalendar()[1] for date in dates])
        else:
            day_of_year = np.array([date.day_of_year for date in dates])
        # ===
        
        day_of_week = np.array([date.day_of_week for date in dates])
        return DateTimeSeries(
            dates=dates, start_date=start_date, end_date=end_date,
            n_total_days=n_total_days, n_active_days=n_active_days,
            days_since_start=days_since_start, month=month,
            day_of_year=day_of_year, day_of_week=day_of_week,
            raw_date_features=raw_date_features,
            use_abs_axis=use_abs_axis,
            use_weekly_period=use_weekly_period,
            n_total_days_in_whole_history=n_total_days+1,
        )


# ============================== Dataset helpers ==============================
def validate_dataset(ds):
    assert np.all(ds.initial_inventory >= 0)
    assert np.all(ds.replenishment_prices >= 0)
    assert 0 <= ds.lost_demand_cost <= 1
    assert np.all(ds.overhead_costs >= 0)
    assert np.all(ds.capacity >= 0)
    assert np.all(ds.lead_time >= 0)


def get_demand_generator(rng, demand_type, **distr_kwargs):
    synth_rng = {
        DemandType.POISSON: rng.poisson,
        DemandType.BINOMIAL: rng.binomial,
        DemandType.UNIFORM: rng.integers,
        DemandType.GEOMETRIC: rng.geometric,
    }
    return partial(synth_rng[demand_type], **distr_kwargs)


def is_time_dependent_initial_inventory(ds):
    return ds.initial_inventory.shape != (ds.n_stores, ds.n_items) 


def is_historic_prices(ds):
    return ds.sale_prices.ndim == 3


def slice_time_range(x, ix_t: TIndex = None, n=None):
    """Return a slice over time axis. Main purpose: encapsulates axes order."""
    ix_t_slice = get_slice_from_cnt(ix_t, n)
    return x[ix_t_slice, :, :]


def get_slice_from_cnt(start, n):
    any_none = start is None or n is None
    return slice(None) if any_none else slice(start, start + n)


def at(
        x, *,
        ix_s: TIndex = slice(None), ix_i: TIndex = slice(None), ix_t: TIndex = slice(None)
):
    """Return a slice over any axes. Main purpose: encapsulates axes order."""
    return x[ix_t, ix_s, ix_i]

