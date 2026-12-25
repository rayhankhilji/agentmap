import math
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from agentmap.core import TimeUp, time_left
from agentmap.core.deadline import check_time, within


def test_no_limit_outside_a_call():
    assert time_left() == check_time() == math.inf


def test_the_limit_holds_in_threads_and_ends_with_the_call():
    with within(50) as call, ThreadPoolExecutor(1) as pool:
        assert 49 < time_left() <= 50 and 49 < pool.submit(time_left).result() <= 50
        assert not call.ran_out
    assert time_left() == math.inf


def test_an_inner_limit_never_outlasts_the_outer_one():
    with within(1), within(100):
        assert time_left() <= 1


def test_running_out_is_noted_from_any_thread():
    with within(0) as call, ThreadPoolExecutor(1) as pool:
        with pytest.raises(TimeUp):
            pool.submit(check_time).result()
        assert call.ran_out


def test_of_two_calls_a_pool_thread_gets_the_longer_time():
    def short(_):
        with within(0.2):
            time.sleep(0.1)
            return time_left()

    with ThreadPoolExecutor(2) as calls:
        first = calls.submit(short, 0)
        with within(50), ThreadPoolExecutor(1) as pool:
            assert pool.submit(time_left).result() > 40
        assert first.result() < 0.2
