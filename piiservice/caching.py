"""
In-process caching layer.

Caching here is deliberately independent of the storage backend: it
only avoids repeated *detection* work for text seen before, and
repeated *token lookups* against storage, within a single process's
lifetime. It is not a source of truth and holds nothing that isn't
also recoverable from storage or by re-running detection.

A single `LRUCache` class backs both the detection cache and the
token cache; `CacheManager` just wires them up per `CacheConfig`.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Generic, Optional, TypeVar

from piiservice.config import CacheConfig

K = TypeVar("K")
V = TypeVar("V")


class LRUCache(Generic[K, V]):
	"""
	Minimal thread-safe LRU cache.

	Deliberately dependency-free (no `functools.lru_cache`, since we
	need bounded-size *instances* keyed by arbitrary tuples, not a
	decorator around a single function) and OrderedDict-based, which
	keeps this both simple and fast for the sizes this package expects
	(thousands, not millions, of entries).
	"""

	def __init__(self, max_size: int) -> None:
		self._max_size = max_size
		self._data: "OrderedDict[K, V]" = OrderedDict()
		self._lock = threading.Lock()
		self.hits = 0
		self.misses = 0

	def get(self, key: K) -> Optional[V]:
		if self._max_size == 0:
			return None
		with self._lock:
			if key not in self._data:
				self.misses += 1
				return None
			self._data.move_to_end(key)
			self.hits += 1
			return self._data[key]

	def set(self, key: K, value: V) -> None:
		if self._max_size == 0:
			return
		with self._lock:
			if key in self._data:
				self._data.move_to_end(key)
			self._data[key] = value
			while len(self._data) > self._max_size:
				self._data.popitem(last=False)

	def invalidate(self, key: K) -> None:
		with self._lock:
			self._data.pop(key, None)

	def clear(self) -> None:
		with self._lock:
			self._data.clear()
			self.hits = 0
			self.misses = 0

	def __len__(self) -> int:
		with self._lock:
			return len(self._data)

	def stats(self) -> dict:
		with self._lock:
			total = self.hits + self.misses
			hit_rate = (self.hits / total) if total else 0.0
			return {
				"size": len(self._data),
				"max_size": self._max_size,
				"hits": self.hits,
				"misses": self.misses,
				"hit_rate": round(hit_rate, 4),
			}


class CacheManager:
	"""
	Owns the two caches `PIIService` needs:

	- detection_cache: (tenant_id, text) -> DetectionResult-like payload
	- token_cache: (tenant_id, token) -> original value lookups

	When `CacheConfig.enabled` is False, both caches are created with
	max_size=0, which makes every get() a guaranteed miss without any
	branching in calling code.
	"""

	def __init__(self, config: CacheConfig) -> None:
		self._config = config
		detection_size = config.detection_cache_size if config.enabled else 0
		token_size = config.token_cache_size if config.enabled else 0
		self.detection_cache: LRUCache[Any, Any] = LRUCache(detection_size)
		self.token_cache: LRUCache[Any, Any] = LRUCache(token_size)

	def clear_all(self) -> None:
		self.detection_cache.clear()
		self.token_cache.clear()

	def stats(self) -> dict:
		return {
			"detection_cache": self.detection_cache.stats(),
			"token_cache": self.token_cache.stats(),
		}
