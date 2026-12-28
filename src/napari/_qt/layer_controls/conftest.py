import pytest


@pytest.fixture(autouse=True)
def _wait_for_histogram_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wait for busy histogram threads instead of detaching them.

    The short timeout used in the application keeps the GUI responsive, but on
    slow CI it would let threads outlive the test that started them.
    """
    from napari._qt.layer_controls._histogram_computer import _HistogramWorker

    monkeypatch.setattr(_HistogramWorker, 'STOP_TIMEOUT_MS', 10_000)
