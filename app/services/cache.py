from __future__ import annotations
import threading
from collections import OrderedDict
from typing import Any, Hashable, Optional


class LRUCache:
    def __init__(self, size: int):
        self.size, self._d, self._lock = size, OrderedDict(), threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: Hashable) -> Optional[Any]:
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key); self.hits += 1
                return self._d[key]
            self.misses += 1
            return None

    def put(self, key: Hashable, value: Any) -> None:
        if self.size <= 0:
            return
        with self._lock:
            self._d[key] = value; self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)
