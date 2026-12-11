"""Dask scheduling and cache utilities for layer slicing."""

import atexit
import collections.abc
import contextlib
import sys
from bisect import bisect_right
from collections.abc import Callable, Generator, Hashable
from concurrent.futures import ThreadPoolExecutor
from functools import cache, lru_cache, partial
from itertools import accumulate
from numbers import Integral
from threading import Lock, current_thread, get_ident, local, main_thread
from time import perf_counter
from typing import Any

import cachey
import dask
import dask.threaded
import numpy as np
from dask.base import get_scheduler, named_schedulers, tokenize
from dask.cache import Cache
from dask.callbacks import Callback, local_callbacks
from dask.local import get_async

from napari.utils.misc import _usable_logical_cpus

try:
    from dask.threaded import ContextAwareThreadPoolExecutor as _PoolExecutor
except ImportError:  # older dask
    _PoolExecutor = ThreadPoolExecutor

_CACHE_LOCK = Lock()


class _DaskCacheStorage(cachey.Cache):
    def put(
        self,
        key: Hashable,
        value: Any,
        cost: float,
        nbytes: int | None = None,
    ) -> None:
        with _CACHE_LOCK:
            # Concurrent graphs may finish the same task before either can
            # reuse it. cachey counts a replacement as another allocation.
            if key not in self.data:
                super().put(key, value, cost, nbytes)


class _DaskSliceCache(Cache):
    """Keep task timings per computation while sharing cached results."""

    def _start(self, dsk: dict[Hashable, Any]) -> None:
        self.durations = {}
        with _CACHE_LOCK:
            # Intersect dictionary views so a small graph does not copy an
            # entire session's cache keys while other slicers wait for the lock.
            data = self.cache.data
            for key in dsk.keys() & data.keys():
                dsk[key] = data[key]


#: Shared results for opportunistic caching, sized by resize_dask_cache.
#: Individual layers can opt out using Layer(..., cache=False).
_DASK_CACHE = _DaskSliceCache(_DaskCacheStorage(1))
_DEFAULT_MEM_FRACTION = 0.25

_FUSION_LOCK = Lock()
_FUSION_CONTEXT = contextlib.ExitStack()
_FUSION_USERS = 0
# Caches napari registered globally for code that computes inside a layer's
# dask_optimized_slicing context.
_REGISTERED_CACHES: set[tuple] = set()
_SLICE_POOL: ThreadPoolExecutor | None = None
_SLICE_POOL_LOCK = Lock()
_CONFIGURED_POOL = local()

DaskIndexer = Callable[
    [], contextlib.AbstractContextManager[tuple[dict, Cache | None] | None]
]


@contextlib.contextmanager
def _disable_task_fusion() -> Generator[dict, None, None]:
    global _FUSION_USERS
    # Dask's config dictionary is global. The first slice sets the option,
    # and the last slice restores it, regardless of the order they finish.
    with _FUSION_LOCK:
        if _FUSION_USERS == 0:
            _FUSION_CONTEXT.enter_context(
                dask.config.set({'optimization.fuse.active': False})
            )
        _FUSION_USERS += 1
    try:
        yield dask.config.config
    finally:
        with _FUSION_LOCK:
            _FUSION_USERS -= 1
            if _FUSION_USERS == 0:
                _FUSION_CONTEXT.close()


@cache
def _threads_per_slice() -> int:
    """Affinity-aware task limit per slice, based on the CPython pool heuristic."""
    return min(32, _usable_logical_cpus() + 4)


def _slice_pool_size() -> int:
    """Threads of the pool shared by all slices on Dask's threaded scheduler."""
    return 2 * _threads_per_slice()


def _get_with_slice_pool(graph: Any, keys: Any, **kwargs: Any) -> Any:
    """Run default threaded Dask slice computations on napari's shared pool.

    Each computation uses its own task queue and limits its in-flight tasks
    with ``_threads_per_slice()``. The executor caps total concurrency.
    """
    global _SLICE_POOL
    with _SLICE_POOL_LOCK:
        if _SLICE_POOL is None:
            _SLICE_POOL = _PoolExecutor(_slice_pool_size())
            atexit.register(_SLICE_POOL.shutdown)
    return get_async(
        _SLICE_POOL.submit,
        _threads_per_slice(),
        graph,
        keys,
        get_id=get_ident,
        pack_exception=dask.threaded.pack_exception,
        **kwargs,
    )


def _get_with_num_workers(
    graph: Any, keys: Any, *, num_workers: int, **kwargs: Any
) -> Any:
    """Reuse the last explicitly sized pool on the calling scheduler thread.

    Each controller keeps its own concurrency limit. Changing its configured
    size drops the old executor when its outstanding computation finishes.
    """
    # Dask falls back to the current global pool if its pool argument is None.
    # An explicit executor keeps a later config change out of this request.
    if getattr(_CONFIGURED_POOL, 'size', None) != num_workers:
        _CONFIGURED_POOL.executor = _PoolExecutor(num_workers)
        _CONFIGURED_POOL.size = num_workers
    return dask.threaded.get(
        graph, keys, pool=_CONFIGURED_POOL.executor, **kwargs
    )


class _DaskAdmission:
    """Share estimated Dask thread reservations between slicers."""

    def __init__(self, limit: Callable[[], int]) -> None:
        self._limit = limit
        self._lock = Lock()
        self._reserved = 0
        self._waiters: dict[Callable[[], None], None] = {}

    def try_acquire(self, threads: int, wake: Callable[[], None]) -> bool:
        """Reserve estimated threads for a read or register it for a wakeup.

        Below the soft limit, admit the read even if its reservation exceeds
        the remaining budget. At the limit, admit only a one-thread
        reservation. When a reservation is denied, save ``wake`` for a later
        release.
        """
        with self._lock:
            limit = self._limit()
            if self._reserved > limit or (
                self._reserved == limit and threads != 1
            ):
                self._waiters[wake] = None
                return False
            self._reserved += threads
            self._waiters.pop(wake, None)
            return True

    def release(self, threads: int) -> tuple[Callable[[], None], ...]:
        """Return dispatchers to wake after the caller unlocks its slicer."""
        with self._lock:
            self._reserved -= threads
            # At the limit a one-chunk waiter can use the extra slot. Each
            # dispatcher rechecks demand before it starts a read.
            if not self._waiters or self._reserved > self._limit():
                return ()
            waiters = tuple(self._waiters)
            self._waiters.clear()
            return waiters

    def discard(self, wake: Callable[[], None]) -> None:
        """Unsubscribe a dispatcher whose pending work can no longer run."""
        with self._lock:
            self._waiters.pop(wake, None)


DASK_ADMISSION = _DaskAdmission(_slice_pool_size)


@lru_cache(maxsize=256)
def _chunk_edges(sizes: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(accumulate(sizes))


def _dask_chunk_count(data: Any, index: tuple[slice | int, ...]) -> int:
    """Count array chunks touched by a slice with contiguous axis ranges."""
    chunks = getattr(data, 'chunks', None)
    if not chunks or not isinstance(chunks[0], tuple):
        return 0
    count = 1
    for dim, sizes in enumerate(chunks):
        key = index[dim] if dim < len(index) else slice(None)
        if not isinstance(key, slice):
            continue  # an integer reads one chunk along this axis
        edges = _chunk_edges(sizes)
        if not edges or not isinstance(edges[-1], Integral):
            return 0  # unknown chunk sizes
        start, stop, _ = key.indices(edges[-1])
        if stop <= start:
            return 0
        count *= bisect_right(edges, stop - 1) - bisect_right(edges, start) + 1
    return count


def _dask_collection(data: Any) -> Any | None:
    if not dask.is_dask_collection(data):
        return None
    # np.asarray on a Dask-backed xarray computes its data array without
    # computing coordinates. Do the same.
    collection = getattr(data, 'data', None)
    return collection if dask.is_dask_collection(collection) else data


def _resolve_slice_scheduler(collection: Any) -> Callable:
    """Resolve which scheduler to use without starting the shared pool."""
    # Dask looks up distributed on every call to get_scheduler. Skip the
    # import lookup for the default case. An active distributed Client has
    # already imported distributed into this process.
    if (
        'distributed' in sys.modules
        or dask.config.get('scheduler', None)
        or dask.config.get('get', None)
    ):
        scheduler = get_scheduler(collections=[collection])
    else:
        scheduler = collection.__dask_scheduler__
    if scheduler is dask.threaded.get:
        pool = dask.config.get('pool', None)
        workers = dask.config.get('num_workers', None)
        if pool is not None:
            return partial(scheduler, pool=pool)
        if workers is not None:
            return partial(_get_with_num_workers, num_workers=workers)
        return _get_with_slice_pool
    return scheduler


def _get_slice_scheduler(data: Any) -> Callable | None:
    """Capture the scheduler choice for data in an asynchronous request."""
    collection = _dask_collection(data)
    if collection is None:
        return None
    # Let the normal read report invalid scheduler configuration.
    with contextlib.suppress(TypeError, ValueError, RuntimeError):
        return _resolve_slice_scheduler(collection)
    return None


def _is_local_scheduler(scheduler: Callable) -> bool:
    """Whether ``scheduler`` is Dask's local scheduler, which takes callbacks.

    An Executor configured as Dask's scheduler becomes a partial of it.
    """
    get = scheduler.func if isinstance(scheduler, partial) else scheduler
    return (
        get is get_async
        or get is _get_with_slice_pool
        or get is _get_with_num_workers
        or any(
            get is local_scheduler
            for local_scheduler in named_schedulers.values()
        )
    )


def _has_only_user_callbacks() -> bool:
    """Check whether Dask's native callback context contains only user callbacks."""
    with _CACHE_LOCK:
        active = Callback.active
        return (
            bool(active)
            and _DASK_CACHE._callback not in active
            and active.isdisjoint(_REGISTERED_CACHES)
        )


def _is_distributed_scheduler(scheduler: Callable) -> bool:
    """Whether the scheduler is a distributed Client's get method."""
    get = scheduler.func if isinstance(scheduler, partial) else scheduler
    client = getattr(sys.modules.get('distributed'), 'Client', None)
    return client is not None and isinstance(
        getattr(get, '__self__', None), client
    )


def _compute_with_cached_result(
    collection: Any, scheduler: Callable
) -> np.ndarray:
    """Cache completed arrays from schedulers with an opaque callback API."""
    storage = _DASK_CACHE.cache
    key = ('napari-slice-result', tokenize(collection))
    with _CACHE_LOCK:
        if (cached := storage.data.get(key)) is not None:
            return cached
    start = perf_counter()
    (result,) = dask.compute(collection, scheduler=scheduler)
    array = np.asarray(result)
    if array.nbytes:
        # Use the same time-per-byte cost scale as Dask's Cache.
        storage.put(key, array, (perf_counter() - start) / array.nbytes / 1e9)
    return array


def _asarray_for_slicing(
    data: Any, cache: bool | None, scheduler: Callable | None = None
) -> np.ndarray:
    """Compute ``data`` for a slice.

    When ``cache`` is None or the data is not a Dask collection, convert
    directly with ``np.asarray``. False skips napari's cache. True enables
    caching of chunks with a local scheduler or completed arrays with a
    custom scheduler. Distributed reads always bypass napari's cache.

    A caller may capture its scheduler before submitting a request. Direct
    calls resolve it from Dask's configuration.

    Background reads with a known local scheduler pass computation-local
    callbacks explicitly. A direct main-thread read with only user callbacks
    registered lets Dask run those callbacks, including any user cache.
    Custom schedulers handle callbacks and receive the collection through
    Dask's normal compute path.
    """
    if cache is None or (collection := _dask_collection(data)) is None:
        return np.asarray(data)

    use_dask_callbacks = (
        scheduler is None
        and current_thread() is main_thread()
        and _has_only_user_callbacks()
    )
    if scheduler is None:
        scheduler = _resolve_slice_scheduler(collection)

    if _is_local_scheduler(scheduler):
        # Keep whole chunks available for repeated plane reads, and restore
        # Dask's configuration before running any tasks.
        with _disable_task_fusion():
            (collection,) = dask.optimize(collection)
        # Native callback scoping prevents nested computes from re-entering
        # a user's cache. A background slice has an explicit, private list.
        with local_callbacks(None if use_dask_callbacks else []) as active:
            callbacks = list(active)
            if cache:
                callbacks.append(_DaskSliceCache(_DASK_CACHE.cache)._callback)
            (result,) = dask.compute(
                collection,
                scheduler=scheduler,
                optimize_graph=False,
                callbacks=callbacks,
            )
    elif cache and not _is_distributed_scheduler(scheduler):
        return _compute_with_cached_result(collection, scheduler)
    else:
        # Let distributed optimize its graph so it can retain task annotations.
        (result,) = dask.compute(collection, scheduler=scheduler)
    return np.asarray(result)


def _dask_slice_cache(data: Any, cache: bool) -> bool | None:
    """How slices of ``data`` compute, as ``_asarray_for_slicing`` takes it.

    None if ``data`` isn't Dask data, otherwise ``cache``. Creates napari's
    cache on first use, as ``configure_dask`` does.
    """
    if not _is_dask_data(data):
        return None
    if cache:
        resize_dask_cache()
    return cache


def resize_dask_cache(
    nbytes: int | None = None, mem_fraction: float | None = None
) -> Cache:
    """Create or resize the dask cache used for opportunistic caching.

    The cache object is an instance of a :class:`Cache`, (which
    wraps a :class:`cachey.Cache`).

    See `Dask opportunistic caching
    <https://docs.dask.org/en/latest/caching.html>`_

    Parameters
    ----------
    nbytes : int, optional
        The desired size of the cache, in bytes.  If ``None``, the cache size
        will autodetermined as fraction of the total memory in the system,
        using ``mem_fraction``.  If ``nbytes`` is 0. The cache is turned off.
        by default, cache size is autodetermined using ``mem_fraction``.
    mem_fraction : float, optional
        The fraction (from 0 to 1) of total memory to use for the dask cache.

    Returns
    -------
    dask_cache : dask.cache.Cache
        An instance of a Dask Cache

    Examples
    --------
    >>> from napari.utils import resize_dask_cache
    >>> cache = resize_dask_cache()  # use 25% of total memory by default

    >>> # dask.Cache wraps cachey.Cache
    >>> assert isinstance(cache.cache, cachey.Cache)

    >>> # useful attributes
    >>> cache.cache.available_bytes  # full size of cache
    >>> cache.cache.total_bytes   # currently used bytes
    """
    from psutil import virtual_memory

    if nbytes is None and mem_fraction is not None:
        nbytes = int(virtual_memory().total * mem_fraction)

    with _CACHE_LOCK:
        avail = _DASK_CACHE.cache.available_bytes
        if avail == 1 and nbytes is None:
            nbytes = int(virtual_memory().total * _DEFAULT_MEM_FRACTION)
        if nbytes is not None and nbytes != avail:
            _DASK_CACHE.cache.resize(nbytes)
    return _DASK_CACHE


def _is_dask_data(data: Any) -> bool:
    """Return True if data has a dask computation graph.

    Uses dask's Protocol through `dask.is_dask_collection`, which
    checks for the ``__dask_graph__`` attribute.  This covers things like

    - `dask.array.Array` directly
    - `xarray.DataArray` backed by a dask array (but *not* numpy-backed)
    - Any other dask-collection type
    """
    if dask.is_dask_collection(data):
        return True
    return isinstance(data, collections.abc.Sequence) and any(
        dask.is_dask_collection(i) for i in data
    )


@contextlib.contextmanager
def _registered_cache(dask_cache: Cache) -> Generator[None, None, None]:
    """Register a cache for computations inside ``dask_optimized_slicing``.

    It goes into Dask's global registry, because callers compute with Dask's
    defaults. Managed local slices pass their own callbacks to the scheduler.
    """
    callback = _DaskSliceCache(dask_cache.cache)
    with _CACHE_LOCK:
        _REGISTERED_CACHES.add(callback._callback)
    try:
        with callback:
            yield
    finally:
        with _CACHE_LOCK:
            _REGISTERED_CACHES.discard(callback._callback)


def configure_dask(data: Any, cache: bool = True) -> DaskIndexer:
    """Spin up cache and return context manager that optimizes Dask indexing.

    This function determines whether data is a dask array or list of dask
    arrays and prepares some optimizations if so.

    When a delayed dask array is given to napari, there are couple things that
    need to be done to optimize performance.

    1. Opportunistic caching needs to be enabled, such that we don't recompute
       (or "re-read") data that has already been computed or read.

    2. Dask task fusion must be turned off to prevent napari from triggering
       new io on data that has already been read from disk. For example, with a
       4D timelapse of 3D stacks, napari may actually *re-read* the entire 3D
       tiff file every time the Z plane index is changed. Turning of Dask task
       fusion with ``optimization.fuse.active == False`` prevents this.

       .. note::

          Turning off task fusion requires Dask version 2.15.0 or later.

    For background and context, see `napari/napari#718
    <https://github.com/napari/napari/issues/718>`_, `napari/napari#1124
    <https://github.com/napari/napari/pull/1124>`_, and `dask/dask#6084
    <https://github.com/dask/dask/pull/6084>`_.

    For details on Dask task fusion, see the documentation on `Dask
    Optimization <https://docs.dask.org/en/latest/optimize.html>`_.

    Parameters
    ----------
    data : Any
        data, as passed to a ``Layer.__init__`` method.
    cache: bool
        Whether to use the global dask cache.  If False, no cache will be used

    Returns
    -------
    ContextManager
        A context manager that can be used to optimize dask indexing

    Examples
    --------
    >>> data = dask.array.ones((10,10,10))
    >>> optimized_slicing = configure_dask(data)
    >>> with optimized_slicing():
    ...    data[0, 2].compute()
    """
    if not _is_dask_data(data):
        return contextlib.nullcontext

    dask_cache = resize_dask_cache() if cache else None

    @contextlib.contextmanager
    def dask_optimized_slicing(
        memfrac: float = 0.5,
    ) -> Generator[tuple[dict, Cache | None], None, None]:
        with _disable_task_fusion() as cfg:
            if dask_cache is None:
                yield cfg, None
            else:
                with _registered_cache(dask_cache):
                    yield cfg, dask_cache

    return dask_optimized_slicing
