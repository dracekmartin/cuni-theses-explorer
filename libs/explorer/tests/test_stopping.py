import signal
import time

import pytest

from explorer.stopping import StopFlag, stop_on_signals


def test_wait_ends_at_once_when_the_flag_is_set() -> None:
    stop = StopFlag()
    stop.set()
    started = time.monotonic()
    assert stop.wait(30)
    assert time.monotonic() - started < 1


def test_wait_returns_false_when_the_time_runs_out() -> None:
    assert not StopFlag().wait(0.01)


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_signal_sets_the_flag_and_the_earlier_handler_holds_after_the_block(
    number: signal.Signals,
) -> None:
    earlier = signal.getsignal(number)
    stop = StopFlag()
    with stop_on_signals(stop):
        signal.raise_signal(number)
        assert stop.is_set()
    assert signal.getsignal(number) is earlier


def test_second_signal_logs_no_second_warning(caplog: pytest.LogCaptureFixture) -> None:
    stop = StopFlag()
    with stop_on_signals(stop):
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGTERM)
    assert stop.is_set()
    assert len(caplog.records) == 1
