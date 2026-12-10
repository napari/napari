import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock, current_thread

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.cache import Cache
from dask.callbacks import Callback

from napari import layers
from napari.components import Dims, ViewerModel
from napari.utils import _dask_utils, resize_dask_cache


@pytest.mark.parametrize('dtype', ['float64', 'uint8'])
def test_dask_not_greedy(dtype):
    """Make sure that we don't immediately calculate dask arrays."""

    FETCH_COUNT = 0

    def get_plane(block_id):
        if isinstance(block_id, tuple):
            nonlocal FETCH_COUNT
            FETCH_COUNT += 1
        return np.random.rand(1, 1, 1, 10, 10)

    arr = da.map_blocks(
        get_plane,
        chunks=((1,) * 4, (1,) * 2, (1,) * 8, (10,), (10,)),
        dtype=dtype,
    )
    layer = layers.Image(arr)

    # the <= is because before dask-2021.12.0, the above code resulted in NO
    # fetches for uint8 data, and afterwards, results in a single fetch.
    # the single fetch is actually the more "expected" behavior.  And all we
    # are really trying to assert here is that we didn't fetch all the planes
    # in the first index... so we allow 0-1 fetches.
    assert FETCH_COUNT <= 1
    if dtype == 'uint8':
        assert tuple(layer.contrast_limits) == (0, 255)


def _check_fusion_config(original):
    """A block function asserting Dask's fusion setting while computing."""

    def check(block):
        assert dask.config.get('optimization.fuse.active', None) == original
        return block

    return check


def test_dask_array_creates_cache():
    """Test that dask arrays create cache, and slicing them leaves Dask's
    global fusion setting alone."""
    resize_dask_cache(1)
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 1
    # by default we have no dask_cache and task fusion is active
    original = dask.config.get('optimization.fuse.active', None)

    data = da.ones((100, 100)).map_blocks(_check_fusion_config(original))
    layer = layers.Image(data)
    layer.set_view_slice()

    # adding a dask array creates the cache. Slices are optimized without
    # task fusion, but other computations meanwhile keep the user's setting.
    assert _dask_utils._DASK_CACHE.cache.available_bytes > 100
    assert not _dask_utils._DASK_CACHE.active
    assert dask.config.get('optimization.fuse.active', None) == original

    # make sure we can resize the cache
    resize_dask_cache(10000)
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 10000

    # This should only affect dask arrays, and not numpy data
    layer2 = layers.Image(np.ones((100, 100)))
    assert layer2._slicing_state._dask_cache is None
    assert layer._slicing_state._dask_cache is True


def test_list_of_dask_arrays_creates_cache():
    """Test that adding a list of dask array also creates a dask cache."""
    resize_dask_cache(1)  # in case other tests created it
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 1
    original = dask.config.get('optimization.fuse.active', None)
    _ = layers.Image([da.ones((100, 100)), da.ones((20, 20))])
    assert _dask_utils._DASK_CACHE.cache.available_bytes > 100
    assert not _dask_utils._DASK_CACHE.active
    assert dask.config.get('optimization.fuse.active', None) == original


def test_xarray_dataarray_backed_by_dask_creates_cache():
    """xarray DataArrays wrapping dask should get the same cache/fusion opts.

    Regression test for https://github.com/napari/napari/issues/8878 where passing
    an xarray.DataArray backed by a dask array was not triggering dask
    optimizations.
    """
    resize_dask_cache(1)
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 1
    original = dask.config.get('optimization.fuse.active', None)

    da_arr = da.ones((100, 100)).map_blocks(_check_fusion_config(original))
    xr_arr = xr.DataArray(da_arr)

    layer = layers.Image(xr_arr)
    layer.set_view_slice()

    # the cache must have been allocated, and the global config left alone
    assert layer._slicing_state._dask_cache is True
    assert _dask_utils._DASK_CACHE.cache.available_bytes > 100
    assert not _dask_utils._DASK_CACHE.active
    assert dask.config.get('optimization.fuse.active', None) == original


def test_xarray_dataarray_backed_by_numpy_no_cache():
    """xarray DataArrays wrapping numpy should NOT trigger dask cache setup."""
    xr = pytest.importorskip('xarray')
    resize_dask_cache(1)
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 1

    np_arr = np.ones((100, 100))
    xr_arr = xr.DataArray(np_arr)

    assert not _dask_utils._is_dask_data(xr_arr)
    _ = layers.Image(xr_arr)
    # numpy-backed xarray should not trigger cache resize
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 1
    assert not _dask_utils._DASK_CACHE.active


@pytest.fixture
def delayed_dask_stack():
    """A 4D (20, 10, 10, 10) delayed dask array, simulates disk io."""
    # we will return a dict with a 'calls' variable that tracks call count
    output = {'calls': 0}

    # create a delayed version of function that simply generates np.arrays
    # but also counts when it has been called
    @dask.delayed
    def get_array():
        nonlocal output
        output['calls'] += 1
        return np.random.rand(10, 10, 10)

    # then make a mock "timelapse" of 3D stacks
    # see https://napari.org/tutorials/applications/dask.html for details
    _list = [get_array() for fn in range(20)]
    output['stack'] = da.stack(
        [da.from_delayed(i, shape=(10, 10, 10), dtype=float) for i in _list]
    )
    assert output['stack'].shape == (20, 10, 10, 10)
    return output


def test_dask_global_optimized_slicing(delayed_dask_stack, monkeypatch):
    """Test that dask_configure reduces compute with dask stacks."""

    # add dask stack to the viewer, making sure to pass multiscale and clims
    v = ViewerModel()
    dask_stack = delayed_dask_stack['stack']
    layer = v.add_image(dask_stack)
    # the first and the middle stack will be loaded
    assert delayed_dask_stack['calls'] == 2

    with layer.dask_optimized_slicing() as (_, cache):
        assert cache.cache.available_bytes > 0
        assert cache.active
        # make sure the cache actually has been populated
        assert len(cache.cache.heap.heap) > 0
        dask_stack[0, 0].compute()
        assert delayed_dask_stack['calls'] == 2

    assert not cache.active  # only active inside of the context

    # changing the Z plane should never incur calls
    # since the stack has already been loaded (& it is chunked as a 3D array)
    current_z = v.dims.point[1]
    for i in range(3):
        v.dims.set_point(1, current_z + i)
        assert delayed_dask_stack['calls'] == 2  # still just the first call

    # changing the timepoint will, of course, incur some compute calls
    initial_t = v.dims.point[0]
    v.dims.set_point(0, initial_t + 1)
    assert delayed_dask_stack['calls'] == 3
    v.dims.set_point(0, initial_t + 2)
    assert delayed_dask_stack['calls'] == 4

    # but going back to previous timepoints should not, since they are cached
    v.dims.set_point(0, initial_t + 1)
    v.dims.set_point(0, initial_t + 0)
    assert delayed_dask_stack['calls'] == 4
    # again, visiting a new point will increment the counter
    v.dims.set_point(0, initial_t + 3)
    assert delayed_dask_stack['calls'] == 5


@pytest.mark.parametrize(
    ('second_cached', 'first_fails'),
    [(True, False), (False, False), (True, True)],
)
@pytest.mark.parametrize('scheduler', ['threads', 'synchronous'])
def test_dask_overlapping_slices(second_cached, first_fails, scheduler):
    resize_dask_cache(100_000)
    calls = [0, 0, 0]
    started = [Event() for _ in calls]
    release = [Event() for _ in calls]
    release[0].set()

    @dask.delayed
    def read_plane(z):
        calls[z] += 1
        # napari never turns fusion off globally while slices compute.
        assert dask.config.get('optimization.fuse.active') is not False
        started[z].set()
        assert release[z].wait(5)
        assert dask.config.get('optimization.fuse.active') is not False
        if z == 1 and first_fails:
            raise ValueError('Dask read failed')
        return np.full((4, 4), z, dtype=np.uint8)

    reads = [read_plane(z) for z in range(3)]
    data = da.stack(
        [da.from_delayed(read, shape=(4, 4), dtype=np.uint8) for read in reads]
    )
    first_layer = layers.Image(data)
    second_layer = layers.Image(data, cache=second_cached)
    first = first_layer._slicing_state._make_slice_request(
        Dims(ndim=3, point=(1, 0, 0))
    )
    second = second_layer._slicing_state._make_slice_request(
        Dims(ndim=3, point=(2, 0, 0))
    )
    reported_tasks = []

    def record_task(key, graph, state):
        reported_tasks.append(key)

    with (
        dask.config.set(
            {'optimization.fuse.active': True, 'scheduler': scheduler}
        ),
        Cache(100_000),
        Callback(pretask=record_task) as callback,
        ThreadPoolExecutor(max_workers=2) as workers,
    ):
        try:
            first_read = workers.submit(first)
            assert started[1].wait(5)
            second_read = workers.submit(second)
            assert started[2].wait(5)
            release[1].set()
            if first_fails:
                with pytest.raises(ValueError, match='Dask read failed'):
                    first_read.result(timeout=5)
            else:
                assert np.all(first_read.result(timeout=5).image.raw == 1)
            assert dask.config.get('optimization.fuse.active') is True
            assert callback._callback in Callback.active
            release[2].set()
            assert np.all(second_read.result(timeout=5).image.raw == 2)
            assert dask.config.get('optimization.fuse.active') is True
            # Background slices use their own callbacks. Ordinary Dask
            # computes still see the user's registered callback.
            assert not reported_tasks
            assert int(dask.delayed(int)(3).compute()) == 3
            assert reported_tasks
        finally:
            for event in release:
                event.set()

        assert np.all(workers.submit(second).result(timeout=5).image.raw == 2)
        assert calls[2] == (1 if second_cached else 2)
        if not first_fails:
            assert np.all(
                workers.submit(first).result(timeout=5).image.raw == 1
            )
            assert calls[1] == 1


def test_dask_concurrent_reads_of_same_cache_key():
    storage = resize_dask_cache(0).cache
    resize_dask_cache(100_000)
    same_read = Barrier(2, timeout=5)

    @dask.delayed
    def read():
        same_read.wait()
        return np.ones((1, 4, 4), dtype=np.uint8)

    data = da.concatenate(
        [
            da.zeros((1, 4, 4), dtype=np.uint8),
            da.from_delayed(read(), shape=(1, 4, 4), dtype=np.uint8),
        ]
    )
    dims = Dims(ndim=3, point=(1, 0, 0))
    first = layers.Image(data)._slicing_state._make_slice_request(dims)
    second = layers.Image(
        xr.DataArray(data)
    )._slicing_state._make_slice_request(dims)

    with ThreadPoolExecutor(max_workers=2) as workers:
        reads = [workers.submit(request) for request in (first, second)]
        for result in reads:
            assert np.all(result.result(timeout=5).image.raw == 1)

    assert storage.total_bytes == sum(storage.nbytes.values())
    assert np.all(first().image.raw == 1)
    assert np.all(second().image.raw == 1)


def test_dask_slice_leaves_out_globally_registered_caches():
    """napari's cache registered globally, by a layer's optimized slicing
    context or by the user, doesn't cache a layer that opts out."""
    resize_dask_cache(100_000)
    storage = _dask_utils._DASK_CACHE.cache
    cached_layer = layers.Image(da.zeros((4, 4), dtype=np.uint8))
    request = layers.Image(
        da.ones((4, 4), dtype=np.uint8), cache=False
    )._slicing_state._make_slice_request(Dims(ndim=2))

    with cached_layer.dask_optimized_slicing(), _dask_utils._DASK_CACHE:
        assert len(Callback.active) == 2
        before = set(storage.data)
        assert np.all(request().image.raw == 1)
        assert set(storage.data) == before


@pytest.mark.parametrize('cache', [True, False])
def test_dask_slicing_preserves_custom_scheduler(cache):
    scheduler_calls = []
    reads = []
    resize_dask_cache(100_000)

    def scheduler(graph, keys):
        scheduler_calls.append(keys)
        return dask.get(graph, keys)

    @dask.delayed
    def read():
        reads.append(None)
        return np.ones((4, 4), dtype=np.uint8)

    data = da.from_delayed(read(), shape=(4, 4), dtype=np.uint8)
    layer = layers.Image(data, cache=cache)
    request = layer._slicing_state._make_slice_request(Dims(ndim=2))
    # Keep the graph key but empty the cache populated during construction.
    resize_dask_cache(0)
    resize_dask_cache(100_000)
    reads.clear()

    with dask.config.set(scheduler=scheduler):
        for _ in range(2):
            assert np.all(request().image.raw == 1)

    assert len(scheduler_calls) == (1 if cache else 2)
    assert len(reads) == (1 if cache else 2)


def test_custom_scheduler_cache_does_not_capture_uncached_slice():
    storage = resize_dask_cache(100_000).cache
    started = Event()
    release = Event()
    cached = da.ones((4, 4), dtype=np.uint8)
    uncached = da.zeros((4, 4), dtype=np.uint8)

    def gated_scheduler(graph, keys):
        started.set()
        assert release.wait(5)
        return dask.get(graph, keys)

    def scheduler(graph, keys):
        return dask.get(graph, keys)

    with ThreadPoolExecutor(max_workers=1) as workers:
        future = workers.submit(
            _dask_utils._asarray_for_slicing, cached, True, gated_scheduler
        )
        try:
            assert started.wait(5)
            before = set(storage.data)
            np.testing.assert_array_equal(
                _dask_utils._asarray_for_slicing(uncached, False, scheduler), 0
            )
            assert set(storage.data) == before
        finally:
            release.set()
        np.testing.assert_array_equal(future.result(timeout=5), 1)


@pytest.mark.parametrize('first_fails', [False, True])
def test_background_slice_preserves_overlapping_dask_callback(first_fails):
    started = [Event(), Event()]
    release = [Event(), Event()]
    callback = Callback(pretask=lambda *_: None)

    @dask.delayed
    def read(index):
        started[index].set()
        assert release[index].wait(5)
        if index == 0 and first_fails:
            raise ValueError('read failed')
        return np.ones((4, 4), dtype=np.uint8)

    first, second = [
        da.from_delayed(read(index), shape=(4, 4), dtype=np.uint8)
        for index in range(2)
    ]

    with callback, ThreadPoolExecutor(max_workers=2) as workers:
        try:
            slice_read = workers.submit(
                _dask_utils._asarray_for_slicing, first, False, dask.get
            )
            assert started[0].wait(5)
            ordinary_read = workers.submit(
                second.compute, scheduler='synchronous'
            )
            assert started[1].wait(5)
            release[0].set()
            if first_fails:
                with pytest.raises(ValueError, match='read failed'):
                    slice_read.result(timeout=5)
            else:
                np.testing.assert_array_equal(slice_read.result(timeout=5), 1)
            release[1].set()
            np.testing.assert_array_equal(ordinary_read.result(timeout=5), 1)
            assert callback._callback in Callback.active
        finally:
            for event in release:
                event.set()


def test_background_slice_does_not_restore_expired_callback():
    started = Event()
    release = Event()
    reported_tasks = []
    callback = Callback(pretask=lambda key, *_: reported_tasks.append(key))

    @dask.delayed
    def read():
        started.set()
        assert release.wait(5)
        return np.ones((4, 4), dtype=np.uint8)

    data = da.from_delayed(read(), shape=(4, 4), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=1) as workers:
        try:
            with callback:
                future = workers.submit(
                    _dask_utils._asarray_for_slicing, data, False, dask.get
                )
                assert started.wait(5)
        finally:
            release.set()
        np.testing.assert_array_equal(future.result(timeout=5), 1)

    assert callback._callback not in Callback.active
    dask.delayed(int)(3).compute(scheduler='synchronous')
    assert not reported_tasks


@pytest.mark.parametrize('cache', [False, True])
def test_distributed_slice_preserves_worker_resources(cache):
    distributed = pytest.importorskip('distributed')

    @dask.delayed
    def read():
        worker = distributed.get_worker()
        task = worker.state.tasks[worker.get_current_task()]
        return np.array([task.resource_restrictions['GPU']], dtype=np.uint8)

    with (
        distributed.LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            processes=False,
            dashboard_address=None,
            resources={'GPU': 1},
        ) as cluster,
        distributed.Client(cluster),
        dask.config.set({'optimization.fuse.active': False}),
        dask.annotate(resources={'GPU': 1}),
    ):
        data = da.from_delayed(read(), shape=(1,), dtype=np.uint8)
        np.testing.assert_array_equal(
            _dask_utils._asarray_for_slicing(data, cache), [1]
        )


@pytest.mark.parametrize('scheduler', ['threads', 'synchronous'])
def test_user_callback_preserves_napari_slice_cache(scheduler):
    reads = []
    observed = []

    @dask.delayed
    def read():
        reads.append(None)
        return np.ones((3, 4, 4), dtype=np.uint8)

    data = da.from_delayed(read(), shape=(3, 4, 4), dtype=np.uint8)
    layer = layers.Image(data, cache=True, rgb=False, contrast_limits=(0, 1))
    resize_dask_cache(0)
    resize_dask_cache(100_000)
    reads.clear()
    with (
        dask.config.set(scheduler=scheduler),
        Callback(pretask=lambda key, *_: observed.append(key)),
    ):
        for z in (1, 2):
            layer._slice_dims(Dims(ndim=3, point=(z, 0, 0)))
            np.testing.assert_array_equal(layer._slice.image.raw, 1)

    assert len(reads) == 1
    assert observed


@pytest.mark.parametrize('scheduler', ['threads', 'synchronous'])
def test_dask_nested_compute_does_not_reenter_user_cache(scheduler):
    inner = da.ones((4, 4), chunks=(2, 2))

    @dask.delayed
    def read():
        assert inner.sum().compute(scheduler='synchronous') == 16
        return np.ones((4, 4), dtype=np.uint8)

    data = da.stack(
        [
            da.zeros((4, 4), dtype=np.uint8),
            da.from_delayed(read(), shape=(4, 4), dtype=np.uint8),
        ]
    )
    layer = layers.Image(data, contrast_limits=(0, 1), cache=False)
    dims = Dims(ndim=3, point=(1, 0, 0))

    reported_tasks = []
    with (
        dask.config.set(scheduler=scheduler),
        Cache(100_000) as cache,
        Callback(pretask=lambda key, *_: reported_tasks.append(key)),
    ):
        layer._slice_dims(dims)
        assert cache._callback in Callback.active

    assert reported_tasks
    np.testing.assert_array_equal(layer._slice.image.raw, 1)


def _recording_blocks(shape, chunk):
    """A Dask array whose chunk tasks record their threads and overlap."""
    record = {'threads': set(), 'running': 0, 'peak': 0}
    lock = Lock()

    def block(x):
        with lock:
            record['threads'].add(current_thread())
            record['running'] += 1
            record['peak'] = max(record['peak'], record['running'])
        time.sleep(0.002)
        with lock:
            record['running'] -= 1
        return x

    data = da.zeros(shape, chunks=chunk, dtype=np.uint8).map_blocks(
        block, dtype=np.uint8
    )
    return data, record


def _slice_requests(data, record, count):
    requests = [
        layers.Image(data, cache=False)._slicing_state._make_slice_request(
            Dims(ndim=2)
        )
        for _ in range(count)
    ]
    # Creating a layer reads the data once; record only the requests.
    record['threads'].clear()
    record['peak'] = 0
    return requests


def test_dask_slices_share_one_pool():
    """Slices read by several workers run their chunk tasks in one pool, each
    with as many tasks in flight as Dask would give it alone."""
    data, record = _recording_blocks((128, 128), (4, 4))
    requests = _slice_requests(data, record, 3)

    with ThreadPoolExecutor(max_workers=3) as workers:
        for future in [workers.submit(request) for request in requests]:
            assert np.all(future.result(timeout=30).image.raw == 0)

    shared_threads = set(_dask_utils._SLICE_POOL._threads)
    assert record['threads'] <= shared_threads
    assert len(shared_threads) <= _dask_utils._slice_pool_size()

    [request] = _slice_requests(data, record, 1)
    with ThreadPoolExecutor(max_workers=1) as workers:
        workers.submit(request).result(timeout=30)
    assert record['peak'] <= _dask_utils._threads_per_slice()


@pytest.mark.parametrize('option', ['pool', 'num_workers'])
def test_dask_slicing_keeps_configured_threads(option):
    data, record = _recording_blocks((64, 64), (4, 4))
    [request] = _slice_requests(data, record, 1)
    with (
        ThreadPoolExecutor(2) as selected,
        ThreadPoolExecutor(8) as later,
        ThreadPoolExecutor(1) as controller,
    ):
        # Dask gives an explicit pool precedence over a worker count.
        config = (
            {'pool': selected, 'num_workers': 5}
            if option == 'pool'
            else {'num_workers': 2}
        )
        with dask.config.set(config):
            prepared, threads = request.prepare_dask()
        assert threads == 0

        seen = set()
        with dask.config.set(pool=later):
            for _ in range(2):
                record['threads'].clear()
                record['peak'] = 0
                response = controller.submit(prepared).result(timeout=10)
                np.testing.assert_array_equal(response.image.raw, 0)
                assert record['peak'] == 2
                seen.update(record['threads'])

        assert len(seen) == 2  # both reads reused their workers
        assert seen.isdisjoint(later._threads)
        if option == 'pool':
            assert seen == selected._threads
        if shared := _dask_utils._SLICE_POOL:
            assert seen.isdisjoint(shared._threads)


def test_dask_prepared_slice_keeps_shared_pool():
    data, record = _recording_blocks((16, 16), (4, 4))
    [request] = _slice_requests(data, record, 1)

    prepared, threads = request.prepare_dask()
    assert threads == min(16, _dask_utils._threads_per_slice())
    with dask.config.set(scheduler='synchronous'):
        assert request.prepare_dask()[1] == 0
        prepared()

    assert record['threads']
    assert record['threads'] <= set(_dask_utils._SLICE_POOL._threads)


@pytest.mark.parametrize(
    ('cpus', 'cap'), [(1, 5), (2, 6), (4, 8), (8, 12), (96, 32)]
)
def test_dask_slice_pool_size(cpus, cap, monkeypatch):
    monkeypatch.setattr(_dask_utils, '_usable_logical_cpus', lambda: cpus)
    _dask_utils._threads_per_slice.cache_clear()
    try:
        assert _dask_utils._threads_per_slice() == cap
        assert _dask_utils._slice_pool_size() == 2 * cap
    finally:
        _dask_utils._threads_per_slice.cache_clear()


def test_shared_pool_reruns_failing_tasks_on_scheduler_thread():
    threads = []

    @dask.delayed
    def read():
        threads.append(current_thread())
        raise OSError('failed chunk')

    data = da.from_delayed(read(), shape=(4, 4), dtype=np.uint8)
    with (
        dask.config.set(rerun_exceptions_locally=True),
        pytest.raises(OSError, match='failed chunk'),
    ):
        _dask_utils._asarray_for_slicing(data, False)

    worker, retry = threads
    assert worker is not current_thread()
    assert retry is current_thread()


@pytest.mark.parametrize('workers', [None, 1], ids=['shared', 'configured'])
def test_dask_slice_task_can_compute_dask(workers, monkeypatch):
    inner = da.ones((4, 4), chunks=(2, 2))

    @dask.delayed
    def read():
        assert current_thread().name.startswith('outer-chunk')
        return np.full((4, 4), inner.sum().compute(), dtype=np.uint8)

    data = da.from_delayed(read(), shape=(4, 4), dtype=np.uint8)
    with (
        ThreadPoolExecutor(1, thread_name_prefix='outer-chunk') as pool,
        ThreadPoolExecutor(1) as controller,
        dask.config.set(num_workers=workers),
    ):
        submit = pool.submit

        def submit_to_outer(*args, **kwargs):
            # Fail immediately if a nested compute queues work behind itself.
            assert not current_thread().name.startswith('outer-chunk')
            return submit(*args, **kwargs)

        monkeypatch.setattr(pool, 'submit', submit_to_outer)
        monkeypatch.setattr(_dask_utils, '_SLICE_POOL', pool)
        monkeypatch.setattr(_dask_utils, '_PoolExecutor', lambda n: pool)
        future = controller.submit(
            _dask_utils._asarray_for_slicing, data, False
        )
        np.testing.assert_array_equal(future.result(timeout=5), 16)


def test_dask_admission_wakes_waiters_below_limit():
    admission = _dask_utils._DaskAdmission(lambda: 5)
    acquired = []

    def wake():
        acquired.append(admission.try_acquire(2, wake))

    discarded = Event()
    assert admission.try_acquire(4, wake)
    assert admission.try_acquire(
        4, wake
    )  # the soft limit permits one overshoot
    assert not admission.try_acquire(2, wake)
    assert not admission.try_acquire(2, wake)  # only one wakeup per dispatcher
    assert not admission.try_acquire(2, discarded.set)
    admission.discard(discarded.set)

    for callback in admission.release(3):  # exactly at the limit
        callback()
    assert acquired == [False]  # a two-thread request still waits
    for callback in admission.release(1):
        callback()
    assert acquired == [False, True]
    assert not discarded.is_set()
    assert admission.release(6) == ()


def test_dask_chunk_count_handles_chunk_boundaries_and_rgb():
    data = da.zeros((5, 6, 8, 3), chunks=((3, 2), 3, 4, 3))
    count = _dask_utils._dask_chunk_count
    assert count(data, (3, slice(1, 3), slice(4, 8))) == 1
    assert count(data, (slice(2, 4), slice(2, 4), slice(3, 5))) == 8
    assert count(data, (3, slice(1, 1), slice(None))) == 0


def test_dask_slice_reservation_uses_replacement_data():
    layer = layers.Image(np.zeros((8, 8), dtype=np.uint8), cache=False)
    dims = Dims(ndim=2)
    numpy_request = layer._slicing_state._make_slice_request(dims)
    assert numpy_request.prepare_dask()[1] == 0

    layer.data = da.zeros((8, 8), chunks=(4, 4), dtype=np.uint8)
    dask_request = layer._slicing_state._make_slice_request(dims)
    assert dask_request.prepare_dask()[1] == 4
    assert dask_request.dask_cache is False
    assert numpy_request.prepare_dask()[1] == 0


def test_dask_unoptimized_slicing(delayed_dask_stack, monkeypatch):
    """Prove that the dask_configure function works with a counterexample."""
    # we start with a cache...but then intentionally turn it off per-layer.
    resize_dask_cache(10000)
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 10000

    # add dask stack to viewer.
    v = ViewerModel()
    dask_stack = delayed_dask_stack['stack']
    layer = v.add_image(dask_stack, cache=False)
    # the first and the middle stack will be loaded
    assert delayed_dask_stack['calls'] == 2

    with layer.dask_optimized_slicing() as (_, cache_):
        assert cache_ is None

    # without optimized dask slicing, we get a new call to the get_array func
    # (which "re-reads" the full z stack) EVERY time we change the Z plane
    # even though we've already read this full timepoint.
    current_z = v.dims.point[1]
    for i in range(3):
        v.dims.set_point(1, current_z + i)
        assert delayed_dask_stack['calls'] == 2 + i  # 😞

    # of course we still incur calls when moving to a new timepoint...
    initial_t = v.dims.point[0]
    v.dims.set_point(0, initial_t + 1)
    v.dims.set_point(0, initial_t + 2)
    assert delayed_dask_stack['calls'] == 6

    # without the cache we ALSO incur calls when returning to previously loaded
    # timepoints 😭
    v.dims.set_point(0, initial_t + 1)
    v.dims.set_point(0, initial_t + 0)
    v.dims.set_point(0, initial_t + 3)
    # all told, we have ~2x as many calls as the optimized version above.
    # (should be exactly 9 calls, but for some reason, sometimes more on CI)
    assert delayed_dask_stack['calls'] >= 9


def test_dask_local_unoptimized_slicing(delayed_dask_stack, monkeypatch):
    """Prove that the dask_configure function works with a counterexample."""
    # make sure we are not caching for this test, which also tests that we
    # can turn off caching
    resize_dask_cache(0)
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 0

    monkeypatch.setattr(layers.base.base, '_dask_slice_cache', lambda *_: None)

    # add dask stack to viewer.
    v = ViewerModel()
    dask_stack = delayed_dask_stack['stack']
    v.add_image(dask_stack, cache=False)
    # the first and the middle stack will be loaded
    assert delayed_dask_stack['calls'] == 2

    # without optimized dask slicing, we get a new call to the get_array func
    # (which "re-reads" the full z stack) EVERY time we change the Z plane
    # even though we've already read this full timepoint.
    for i in range(3):
        v.dims.set_point(1, i)
        assert delayed_dask_stack['calls'] == 2 + 1 + i  # 😞

    # of course we still incur calls when moving to a new timepoint...
    v.dims.set_point(0, 1)
    v.dims.set_point(0, 2)
    assert delayed_dask_stack['calls'] == 7

    # without the cache we ALSO incur calls when returning to previously loaded
    # timepoints 😭
    v.dims.set_point(0, 1)
    v.dims.set_point(0, 0)
    v.dims.set_point(0, 3)
    # all told, we have ~2x as many calls as the optimized version above.
    # (should be exactly 8 calls, but for some reason, sometimes less on CI)
    assert delayed_dask_stack['calls'] >= 10


def test_dask_cache_resizing(delayed_dask_stack):
    """Test that we can spin up, resize, and spin down the cache."""

    # make sure we have a cache
    # big enough for 10+ (10, 10, 10) "timepoints"
    resize_dask_cache(100000)

    # add dask stack to the viewer, making sure to pass multiscale and clims

    v = ViewerModel()
    dask_stack = delayed_dask_stack['stack']

    v.add_image(dask_stack)
    assert _dask_utils._DASK_CACHE.cache.available_bytes > 0
    # make sure the cache actually has been populated
    assert len(_dask_utils._DASK_CACHE.cache.heap.heap) > 0

    # we can resize that cache back to 0 bytes
    resize_dask_cache(0)
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 0

    # adding a 2nd stack should not adjust the cache size once created
    v.add_image(dask_stack)
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 0
    # and the cache will remain empty regardless of what we do
    for i in range(3):
        v.dims.set_point(1, i)
    assert len(_dask_utils._DASK_CACHE.cache.heap.heap) == 0

    # but we can always spin it up again
    resize_dask_cache(1e4)
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 1e4
    # and adding a new image doesn't change the size
    v.add_image(dask_stack)
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 1e4
    # but the cache heap is getting populated again
    for i in range(3):
        v.dims.set_point(0, i)
    assert len(_dask_utils._DASK_CACHE.cache.heap.heap) > 0


def test_prevent_dask_cache(delayed_dask_stack):
    """Test that pre-emptively setting cache to zero keeps it off"""
    resize_dask_cache(0)

    v = ViewerModel()
    dask_stack = delayed_dask_stack['stack']
    # adding a new stack will not increase the cache size
    v.add_image(dask_stack)
    assert _dask_utils._DASK_CACHE.cache.available_bytes == 0
    # and the cache will not be populated
    for i in range(3):
        v.dims.set_point(0, i)
    assert len(_dask_utils._DASK_CACHE.cache.heap.heap) == 0


def test_dask_contrast_limits_range_init():
    np_arr = np.array([[0.000001, -0.0002], [0, 0.0000004]])
    da_arr = da.array(np_arr)
    i1 = layers.Image(np_arr)
    i2 = layers.Image(da_arr)
    assert i1.contrast_limits_range == i2.contrast_limits_range
