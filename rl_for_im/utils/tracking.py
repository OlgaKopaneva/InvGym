from collections import defaultdict

from rl_for_im.utils.transform import iterate_dict


class Tracker:
    stats: dict

    def __init__(self):
        self.stats = defaultdict(list)

    def put(self, metrics, prefix=None):
        if metrics is None or len(metrics) == 0:
            return

        for k, v in iterate_dict(metrics, prefix=prefix):
            self.stats[k].append(v)

    def set(self, metrics, prefix=None):
        # To track only the last value
        if metrics is None or len(metrics) == 0:
            return

        for k, v in iterate_dict(metrics, prefix=prefix):
            self.stats[k].clear()
            self.stats[k].append(v)

    def __getitem__(self, key):
        return self.stats[key]

    @property
    def is_empty(self):
        return len(self.stats) == 0

    def clear(self):
        self.stats.clear()

    def flush(self):
        stats = self.stats.copy()
        self.stats.clear()
        return stats
