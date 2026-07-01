from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

import wandb
import comet_ml

from rl_for_im.utils.base import Timer, to_readable_num
from rl_for_im.utils.running import ns_to_dict
from rl_for_im.utils.tracking import Tracker


numbers = (float, int, np.number)


class Logger:
    """Base logger that tracks metrics and prints them according to schedule."""

    def __init__(self, *, logger, log_schedule, log_perf=True, suppress_printing=False):
        if isinstance(logger, (dict, SimpleNamespace)):
            logger = self._start_run(config=logger)

        self.logger = logger
        self.log_schedule = log_schedule
        self.suppress_printing = suppress_printing

        self.tracker = Tracker()

        self.timer = Timer() if log_perf else None
        self.last_flush_step = 0
        self.next_flush = log_schedule

    def log(self, step, metrics=None, flush=False, prefix=None, force=False):
        """Log == accumulate + [optional] flush."""
        self.accumulate(metrics, prefix=prefix)
        if flush and (step >= self.next_flush or force):
            self.flush(step)

    def accumulate(self, metrics, prefix=None):
        self.tracker.put(metrics, prefix=prefix)

    def set_summary(self, metrics, prefix=None):
        self.tracker.set(metrics, prefix=prefix)

    def flush(self, step, suppress_printing=None):
        """Flush metrics to logger."""
        if self.tracker.is_empty:
            return

        scalar_metrics, figure_metrics = {}, {}
        for k, v in self.tracker.stats.items():
            if isinstance(v[0], numbers):
                scalar_metrics[k] = float(np.mean(v))
            else:
                figure_metrics[k] = v[0]
        
        scalar_metrics['global_step'] = step
        if self.timer is not None and step > self.last_flush_step:
            self.timer.commit(step - self.last_flush_step, new_after=True)
            scalar_metrics['perf/fps'] = self.timer.fps(last=True)

        if self.logger is not None:
            self._log(step, scalars=scalar_metrics, figures=figure_metrics)

        if suppress_printing is None:
            suppress_printing = self.suppress_printing
        if not suppress_printing:
            print_metrics(step, scalar_metrics)

        self.tracker.clear()
        self.last_flush_step = step
        self.next_flush = step + self.log_schedule

    def finish(self):
        if self.logger is None:
            return
        self._finish_run()

    @classmethod
    def _start_run(cls, config):
        assert config.log.logger_type is None
        return None

    def _log(self, step, scalars, figures):
        ...

    def _finish_run(self):
        ...


class CustomWandBLogger(Logger):
    """Wandb logger with configurable logging frequency."""

    def __init__(self, *, logger, log_schedule, log_perf=True, suppress_printing=False):
        super().__init__(
            logger=logger, log_schedule=log_schedule,
            log_perf=log_perf, suppress_printing=suppress_printing
        )

    def _log(self, step, scalars, figures):
        self.logger.log(scalars | figures)

    def _finish_run(self):
        self.logger.finish()

    @classmethod
    def _start_run(cls, config):
        assert config.log.logger_type == 'wandb'
        assert "WANDB_API_KEY" in os.environ

        return wandb.init(
            project=config.log.project,
            tags=config.log.tags,
            name=config.log.name,
            config=_make_serializable(ns_to_dict(config)),
            save_code=False,
        )


class CustomCometLogger(Logger):
    """Comet ML logger with configurable logging frequency."""

    def __init__(self, *, logger, log_schedule, log_perf=True, suppress_printing=False):
        super().__init__(
            logger=logger, log_schedule=log_schedule,
            log_perf=log_perf, suppress_printing=suppress_printing
        )

    def _log(self, step, scalars, figures):
        self.logger.log_metrics(scalars, step=step)

        for fig_name, fig in figures.items():
            self.logger.log_figure(figure_name=fig_name, figure=fig, step=step)

    def _finish_run(self):
        self.logger.end()

    @classmethod
    def _start_run(cls, config):
        log_cfg = ns_to_dict(config.log)
        assert log_cfg['logger_type'] == 'comet'
        assert "COMET_API_KEY" in os.environ

        run = comet_ml.start(
            project_name=log_cfg['project'],
            experiment_config=comet_ml.ExperimentConfig(
                log_code=False, log_graph=False,
                display_summary_level=0,
                log_git_metadata=False, log_git_patch=False,

                auto_metric_logging=False,
                name=log_cfg.get('name', None),
                tags=log_cfg.get('tags', []),
            )
        )
        run.log_parameters(_make_serializable(ns_to_dict(config)))
        return run


def start_logger(config, log_perf=True, suppress_printing=False) -> Logger:
    logger_type = config.log.logger_type
 
    match logger_type:
        case 'wandb':
            logger_factory = CustomWandBLogger
        case 'comet':
            logger_factory = CustomCometLogger
        case _:
            logger_factory = Logger

    log_perf = getattr(config.log, 'log_perf', log_perf)
    suppress_printing = getattr(config.log, 'suppress_printing', suppress_printing)

    return logger_factory(
        logger=config,
        log_schedule=config.log.schedule,
        log_perf=log_perf,
        suppress_printing=suppress_printing,
    )


def _make_serializable(obj):
    if isinstance(obj, set):
        return sorted(list(obj))
    if isinstance(obj, dict):
        return {
            k: _make_serializable(v) 
            for k, v in obj.items()
            if not isinstance(v, np.ndarray)
        }
    return obj


def print_metrics(step, metrics):
    _step, _sfx = to_readable_num(step)
    msgs = [f'[{_step:.0f}{_sfx}]: ']
    msgs.extend(
        f'  {k}: {v:.5f}' if isinstance(v, numbers) else f'  {k}: {type(v)}'
        for k, v in metrics.items()
    )
    print(''.join(msgs))
