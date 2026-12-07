"""
This module tests the parallelization ecosystem.
"""

import multiprocessing
import threading
import time
from queue import Empty

import pytest

from smote_variants.evaluation import (
    FunctionWrapperJob,
    ThreadTimeoutProcessPool,
    TimeoutJobBase,
    execute_job_object,
    get_multiprocessing_context,
    queue_get_default,
    wait_for_lock,
)

# the timeout includes the start-up of the worker process, which can take
# several seconds with the spawn start method on a loaded CI runner, hence the
# wide margins between the short jobs, the timeout and the long jobs
sleeps = [0.1, 0.2, 60, 61]
TIMEOUT = 15

sleeps_no_timeout = [1, 2]


class SleepJob(TimeoutJobBase):
    """
    Sleep job for testing
    """

    def __init__(self, sleep):
        """
        The constructor of the sleep job
        """
        self.sleep = sleep

    def execute(self):
        """
        Execute the sleep job

        Returns:
            dict: the result of the sleep job
        """
        time.sleep(self.sleep)
        return {"slept": self.sleep}

    def timeout(self):
        """
        Carry out the timeout process for the sleep job

        Returns:
            dict: the return of the timeout post-processing
        """
        return {"slept": None}


def sleep_job(sleep):
    """
    Sleep job function

    Args:
        sleep (float): the time to sleep

    Returns:
        dict: the result of the sleeping
    """
    time.sleep(sleep)
    return {"slept": sleep}


def test_sleeping():
    """
    Testing the sleeping
    """
    result = SleepJob(1).execute()
    assert result["slept"] == 1

    result = sleep_job(1)
    assert result["slept"] == 1


def test_function_wrapper_job():
    """
    Testing the function wrapper job
    """
    fwj = FunctionWrapperJob(sleep_job, 1)
    assert fwj.execute()["slept"] == 1


def test_execute_job_object():
    """
    Testing the job object execution
    """
    fwj = FunctionWrapperJob(sleep_job, 1)

    queue = multiprocessing.Queue()
    queue_lock = multiprocessing.Lock()

    execute_job_object(fwj, queue, queue_lock)

    assert True


def test_jobs_objects_timeout():
    """
    Testing the job objects with timeout.
    """

    ttpp = ThreadTimeoutProcessPool(n_jobs=2, timeout=TIMEOUT)

    results = ttpp.execute([SleepJob(sleep) for sleep in sleeps])

    assert len(results) == len(sleeps)

    assert all(isinstance(result, dict) for result in results)


def test_jobs_functions_timeout():
    """
    Testing the functions with timeout.
    """

    ttpp = ThreadTimeoutProcessPool(n_jobs=2, timeout=TIMEOUT)

    results = ttpp.apply(sleep_job, sleeps)

    assert len(results) == len(sleeps)

    dict_count = sum(isinstance(result, dict) for result in results)

    assert 0 < dict_count < len(sleeps)


def test_jobs_objects_no_timeout():
    """
    Testing the job objects without timeout.
    """

    ttpp = ThreadTimeoutProcessPool(n_jobs=2, timeout=-1)

    results = ttpp.execute([SleepJob(sleep) for sleep in sleeps_no_timeout])

    assert len(results) == len(sleeps_no_timeout)

    assert all(isinstance(result, dict) for result in results)


def test_jobs_functions_no_timeout():
    """
    Testing the job functions without timeout.
    """

    ttpp = ThreadTimeoutProcessPool(n_jobs=2, timeout=-1)

    results = ttpp.apply(sleep_job, sleeps_no_timeout)

    assert len(results) == len(sleeps_no_timeout)

    dict_count = sum(isinstance(result, dict) for result in results)

    assert dict_count == len(sleeps_no_timeout)


def test_exceptions():
    """
    Testing the exception in the base class
    """

    toj = TimeoutJobBase()

    with pytest.raises(RuntimeError) as _:
        toj.execute()

    with pytest.raises(RuntimeError) as _:
        toj.timeout()


def test_lock():
    """
    Testing the wait for lock functionality.
    """
    lock = multiprocessing.Lock()
    lock.acquire()

    thread = threading.Thread(target=wait_for_lock, args=(lock,))
    thread.start()

    time.sleep(3)

    lock.release()

    thread.join(1)

    time.sleep(1)

    assert not thread.is_alive()


class MockQueue:  # pylint: disable=too-few-public-methods
    """
    Class mocking the Queue object
    """

    def get(self, block):
        """
        Mocking the get function of the Queue

        Args:
            block (bool): whether to block

        Returns:
            obj: the content of the queue
        """
        _ = block
        raise Empty


class MockJob:  # pylint: disable=too-few-public-methods
    """
    Class mocking a TimeoutJob object
    """

    def timeout(self):
        """
        The timeout function

        Returns:
            int: 1
        """
        return 1


def test_queue_get_default():
    """
    Testing the queue_get_default functionality.
    """
    assert queue_get_default(MockQueue(), MockJob()) == 1


def large_result_job(size):
    """
    A job returning a result larger than the buffer of a pipe

    Args:
        size (int): the size of the result in bytes

    Returns:
        bytes: the result
    """
    return b"x" * size


def failing_job(_):
    """
    A job raising an exception

    Raises:
        ValueError: always
    """
    raise ValueError("failing job")


def test_large_results():
    """
    Testing that large results are not mistaken for timeouts (the worker
    cannot terminate until the queue is consumed).
    """
    ttpp = ThreadTimeoutProcessPool(n_jobs=2, timeout=30)

    results = ttpp.apply(large_result_job, [10_000_000, 10])

    assert [len(result) for result in results] == [10_000_000, 10]


def test_failing_job():
    """
    Testing that a failing job yields the timeout result without timeout.
    """
    ttpp = ThreadTimeoutProcessPool(n_jobs=1, timeout=-1)

    assert ttpp.apply(failing_job, [None]) == [None]


def test_multiprocessing_context():
    """
    Testing that the workers are never forked from the multi-threaded pool.
    """
    assert get_multiprocessing_context().get_start_method() != "fork"
