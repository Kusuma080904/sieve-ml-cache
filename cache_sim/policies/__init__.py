"""Cache replacement policies (baselines, Belady OPT oracle, and ML-guided policy)."""

from .base import CachePolicy
from .lru import LRUCache
from .lfu import LFUCache
from .arc import ARCCache
from .sieve import SIEVECache
from .sieve_ml import SIEVEMLCache
from .sieve_ml_v2 import SIEVEMLv2Cache
from .tinylfu import WTinyLFUCache
from .lecar import LeCaRCache
from .opt import BeladyOPTCache
from .ml_cache import MLGuidedCache, ReuseDistanceModel

__all__ = [
    "ARCCache",
    "BeladyOPTCache",
    "CachePolicy",
    "LeCaRCache",
    "LFUCache",
    "LRUCache",
    "MLGuidedCache",
    "ReuseDistanceModel",
    "SIEVECache",
    "SIEVEMLCache",
    "SIEVEMLv2Cache",
    "WTinyLFUCache",
]
