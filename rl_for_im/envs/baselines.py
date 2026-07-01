import numpy as np
import scipy.stats

def _rolling_sum(arr, window):
    """
    Moving sum on time-axis (instead of np.convolve)
 
    arr: (T, S, I)
    window: int
    Return (T - window + 1, S, I).
    """
    T = arr.shape[0]
    if T < window:
        return arr[:0]
    cs = np.cumsum(arr, axis=0)  # (T, S, I)
    pad = np.zeros_like(cs[:1])  # (1, S, I)
    return cs[window - 1:] - np.concatenate([pad, cs], axis=0)[: T - window + 1]

def _stochastic_round(x, rng: np.random.Generator = None):
    """
    Stochastic round: floor(x) + Bernoulli(fractional part).
    """
    floored = np.floor(x)
    frac = x - floored
    noise = rng.random(x.shape) if rng is not None else np.random.random(x.shape)
    return (floored + (noise < frac)).astype(np.int32)


class BaselinePolicy:
    """
    Basic class for baselines
 
    forecast_mode: source of the demand estimation ("full_history", "rolling_history")
    calc_mode: method of calculating stock levels ("empirical", "parametric")
    distribution: 'normal' | 'poisson' — distribution for "parametric" mode
    """   
    def __init__(
        self,
        env, 
        forecast_mode = "full_history",
        calc_mode = "empirical",
        distribution = 'poisson',
        seed = None,
    ):
        self.env = env
        self.forecast_mode = forecast_mode
        self.calc_mode = calc_mode
        self.distribution = distribution
        self.rng = np.random.default_rng(seed)
        
        assert forecast_mode in ('full_history', 'rolling_history'), \
            f"Unknown forecast_mode: {forecast_mode}"
        assert calc_mode in ('empirical', 'parametric'), \
            f"Unknown calc_mode: {calc_mode}"
        
    def _current_global_t(self):
        start_ix_t = self.env.ep_data.start_ix_t # should be day since 0 
        t = self.env.ep_state.step
        return start_ix_t + t
    
    def _past_window(self):
        """
        Real demand history
        'full_history' = all history (T_total, S, I)
        else = window [0 : t] shape (W, S, I)
        """
        if not self.env.ds.demand.is_historical:
            # Synthetic demand: no static history available.
            return np.empty((0, *self.env.pairs_shape), dtype=np.float32)
        history = self.env.ds.demand.history   # (T_total, S, I)
        if self.forecast_mode == 'full_history':
            return history
        t_global = self._current_global_t()
        w_start = 0
        return history[w_start:t_global]

    def _get_demand_stats(self):
        """
        Returns (mean_demand, std_demand) shape (S, I).
        - full_history: statistics for the whole history
        - rolling_history: statistics for history before current step t
        For synthetic demand falls back to distribution parameters when available.
        """
        if not self.env.ds.demand.is_historical:
            return self._stats_from_dist_params()

        history = self._past_window()

        if history.shape[0] == 0:
            shape = self.env.pairs_shape
            return np.zeros(shape, np.float32), np.ones(shape, np.float32)

        return history.mean(axis=0), history.std(axis=0)

    def _stats_from_dist_params(self):
        """Derive (mean, std) from distribution params for synthetic demand."""
        from rl_for_im.envs.im import DemandType
        shape = self.env.pairs_shape
        dp = self.env.ds.demand.distribution_params or {}
        dt = self.env.ds.demand.type

        if dt == DemandType.POISSON:
            lam = dp.get('lam', 1.0)
            mean = np.full(shape, lam, dtype=np.float32)
            std = np.full(shape, np.sqrt(lam), dtype=np.float32)
        elif dt == DemandType.BINOMIAL:
            n, p = dp.get('n', 1), dp.get('p', 0.5)
            mean = np.full(shape, n * p, dtype=np.float32)
            std = np.full(shape, np.sqrt(n * p * (1 - p)), dtype=np.float32)
        elif dt == DemandType.UNIFORM:
            lo, hi = dp.get('low', 0), dp.get('high', 1)
            mean = np.full(shape, (lo + hi) / 2, dtype=np.float32)
            std = np.full(shape, (hi - lo) / np.sqrt(12), dtype=np.float32)
        elif dt == DemandType.GEOMETRIC:
            p = dp.get('p', 0.5)
            mean = np.full(shape, 1 / p, dtype=np.float32)
            std = np.full(shape, np.sqrt(1 - p) / p, dtype=np.float32)
        else:
            mean = np.ones(shape, dtype=np.float32)
            std = np.ones(shape, dtype=np.float32)
        return mean, std

    def _empirical_target(self, h, service_level):
        """
        Percentile of total demand
        h = horizon
        service_level = expected probability of meeting demand without stockouts
        """
        if not self.env.ds.demand.is_historical:
            # Fall back to parametric estimate using distribution params.
            mean_d, std_d = self._stats_from_dist_params()
            return self._parametric_quantile(mean_d, std_d, h, service_level)

        history = self._past_window()   # (W, S, I)

        if history.shape[0] == 0:
            # No history yet — use mean * h as rough estimate.
            shape = self.env.pairs_shape
            return np.ones(shape, np.float32)

        sums = _rolling_sum(history, h)   # (W-h+1, S, I) or (0, S, I)

        if sums.shape[0] == 0:
            return history.mean(axis=0) * h

        return np.percentile(sums, service_level * 100, axis=0)
    
    def _parametric_quantile(
        self,
        mean_d,
        std_d,
        horizon,
        service_level,
    ):
        """
        normal: μ·h + z·σ·√h
        poisson: poisson.ppf(sl, μ·h)
        """
        mu_h = mean_d * horizon
 
        if self.distribution == 'normal':
            z = scipy.stats.norm.ppf(service_level)
            return mu_h + z * std_d * np.sqrt(horizon)
 
        if self.distribution == 'poisson':
            return scipy.stats.poisson.ppf(service_level, np.maximum(mu_h, 1e-6))
 
    def act(self, obs):
        raise NotImplementedError


class BaseStockPolicy(BaselinePolicy):
    """
    Baseline: deterministic variant based on base-stock policy
    Select action (number of units to request) based on a base-stock policy:
    request items up to target_stock_level

    target_stock_level = [integer; [shape (n_stores, n_items)]]
    review_period = integer
    """
    def __init__(
        self,
        env,
        forecast_mode = "full_history",
        calc_mode = "empirical",
        distribution = 'poisson',
        review_period = 1,
        cycle_service_level = 0.95,
        seed=None
    ):
        super().__init__(env, forecast_mode, calc_mode, 
                         distribution, seed)
        self.review_period = review_period
        self.cycle_service_level = cycle_service_level
    
    def act(self, obs):
        lead_time = self.env.ds.lead_time
        planning_horizon = (
            int(np.max(lead_time)) if not np.isscalar(lead_time) else int(lead_time)
        ) + self.review_period
 
        if self.calc_mode == 'empirical':
            target_level = self._empirical_target(planning_horizon, self.cycle_service_level)
        else:
            mean_d, std_d = self._get_demand_stats()
            target_level = self._parametric_quantile(
                mean_d, std_d, horizon=planning_horizon, service_level=self.cycle_service_level
            )
 
        target_level = np.maximum(1.0, target_level) # type: ignore
        total_inventory = (
            self.env.ep_state.inventory
            + self.env.ep_state.inventory_in_transit.sum(0)
        )
        order = np.maximum(0.0, target_level - total_inventory)
        return _stochastic_round(order, self.rng)
                              

class sSPolicy(BaselinePolicy):
    """
    Baseline: deterministic variant based on (s, S) policy
    Select action (number of units to request) based on (s, S) policy:
    if inventory position is less then reorder_point request items up to reorder_up_to

    reorder_point = [integer; [shape (n_stores, n_items)]]
    reorder_up_to = [integer; [shape (n_stores, n_items)]]
    review_period = integer
    """
    def __init__(
        self,
        env,
        forecast_mode = 'full_history',
        calc_mode = 'empirical',
        distribution = 'poisson',
        review_period = 1,
        cycle_service_level = 0.95,
        reorder_service_level = 0.90,
        seed=None
    ):
        super().__init__(env, forecast_mode, calc_mode, 
                         distribution, seed)
        self.review_period = review_period
        self.cycle_service_level = cycle_service_level
        self.reorder_service_level = reorder_service_level
 
    def act(self, obs):
        lead_time = self.env.ds.lead_time
        h_lt = max(int(np.max(lead_time)) if not np.isscalar(lead_time) else int(lead_time), 1)
        planning_horizon = h_lt + self.review_period
 
        if self.calc_mode == 'empirical':
            order_up_to_S = self._empirical_target(planning_horizon, self.cycle_service_level)
            reorder_point_s = self._empirical_target(h_lt, self.reorder_service_level)
        else:
            mean_d, std_d = self._get_demand_stats()
            order_up_to_S = self._parametric_quantile(
                mean_d, std_d, horizon=planning_horizon, service_level=self.cycle_service_level
            )
            reorder_point_s = self._parametric_quantile(
                mean_d, std_d, horizon=h_lt, service_level=self.reorder_service_level
            )
 
        order_up_to_S = np.maximum(1.0, order_up_to_S) # type: ignore
        reorder_point_s = np.maximum(0.0, reorder_point_s) # type: ignore
 
        # If s >= S, set s to be 80% of S (a common heuristic)
        need_adjustment = reorder_point_s >= order_up_to_S
        reorder_point_s[need_adjustment] = np.floor(0.8 * order_up_to_S[need_adjustment])
 
        total_inventory = (
            self.env.ep_state.inventory
            + self.env.ep_state.inventory_in_transit.sum(0)
        )
        replenishment_order = np.maximum(0.0, order_up_to_S - total_inventory)
        order = np.where(total_inventory <= reorder_point_s, replenishment_order, 0.0)
        return _stochastic_round(order, self.rng)


class OraclePolicy:
    """
    Baseline: oracle
    Select action (number of units to request) based on known demand
    """
    def __init__(self, env):
        self.env = env
        self.extra_initial_inv = None
    
    def act(self, obs):
        t = self.env.ep_state.step
        ep = self.env.ep_data
        lead_time = self.env.ds.lead_time
        pairs_shape = self.env.pairs_shape
        
        lt = (np.full(pairs_shape, lead_time, dtype=np.int32)
              if np.isscalar(lead_time) else lead_time.astype(np.int32))
        
        if t == 0:
            self.extra_initial_inv = np.zeros(pairs_shape, dtype=np.int32)
        
        corr_t = t + lt 
        valid = corr_t < ep.T
        
        d_corr = np.zeros(pairs_shape, dtype=np.int32)
        for ct in np.unique(corr_t[valid]):
            mask = (corr_t == ct) & valid
            d_corr[mask] = ep.demand.at(ix_t=int(ct))[mask]
 
        order = d_corr.copy()
        
        if t == 0:
            total_demand_until_first_delivery = np.zeros(pairs_shape, dtype=np.int32)
            for lv in np.unique(lt):
                mask = lt == lv
                for day in range(int(lv)):
                    total_demand_until_first_delivery[mask] += ep.demand.at(ix_t=day)[mask]
                    
            inv = self.env.ep_state.inventory
            inv_shortage = total_demand_until_first_delivery - inv
            
            # shortage = add to order
            order = np.where(inv_shortage > 0, order + inv_shortage, order)
            
            # surpluss
            inv_extra = np.maximum(0, -inv_shortage)
                         
            order = np.where(inv_shortage <= 0, np.maximum(0, order - inv_extra), order)

            self._extra_inv = np.where(
                (inv_shortage <= 0) & (inv_extra >= d_corr),
                inv_extra - d_corr,
                0,
            ).astype(np.int32)
            
        else:
            extra_initial_inv = self._extra_inv
            fully_covered = extra_initial_inv >= d_corr
            partly_covered = (extra_initial_inv > 0) & ~fully_covered
            
            order = np.where(fully_covered, 0, 
                             np.where(partly_covered, d_corr - extra_initial_inv, order))
            self._extra_inv = np.where(fully_covered,  extra_initial_inv - d_corr,
                              np.where(partly_covered, 0, extra_initial_inv)).astype(np.int32)
        
        order = np.where(valid, order, 0)
        
        return order.astype(np.int32)
    