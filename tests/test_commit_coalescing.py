"""Deterministic group-commit barriers without a network or GPU."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from runtime.serving.preview_batch import SerializedCommitVolume

TIMEOUT = 5


def wait_pending(volume, count):
    with volume.cv:
        assert volume.cv.wait_for(lambda: len(volume.pending) == count, timeout=TIMEOUT)


def test_concurrent_ready_requests_share_one_commit():
    backend = Mock()
    entered, release = Event(), Event()

    def commit():
        entered.set()
        assert release.wait(TIMEOUT)
        return "receipt"

    backend.commit.side_effect = commit
    volume = SerializedCommitVolume(backend, coalesce_seconds=1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(volume.commit)
            wait_pending(volume, 1)
            second = pool.submit(volume.commit)
            assert entered.wait(TIMEOUT)
            assert not first.done() and not second.done()
            assert backend.commit.call_count == 1
        finally:
            release.set()
        assert first.result(TIMEOUT) == second.result(TIMEOUT) == "receipt"
    assert not volume.active and not volume.pending


def test_arrivals_during_commit_require_next_receipt():
    backend = Mock()
    entered, release, second_entered, second_release = (Event() for _ in range(4))

    def commit():
        if backend.commit.call_count == 1:
            entered.set()
            assert release.wait(TIMEOUT)
            return "first"
        second_entered.set()
        assert second_release.wait(TIMEOUT)
        return "second"

    backend.commit.side_effect = commit
    volume = SerializedCommitVolume(backend, coalesce_seconds=.01)
    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            first = pool.submit(volume.commit)
            assert entered.wait(TIMEOUT)
            second = pool.submit(volume.commit)
            third = pool.submit(volume.commit)
            wait_pending(volume, 2)
            assert not second.done() and not third.done()
            release.set()
            assert first.result(TIMEOUT) == "first"
            assert second_entered.wait(TIMEOUT)
            assert not second.done() and not third.done()
        finally:
            release.set()
            second_release.set()
        assert second.result(TIMEOUT) == third.result(TIMEOUT) == "second"
    assert backend.commit.call_count == 2


def test_group_failure_fails_all_members_and_not_late_request():
    backend = Mock()
    entered, release = Event(), Event()

    def commit():
        if backend.commit.call_count == 1:
            entered.set()
            assert release.wait(TIMEOUT)
            raise OSError("ambiguous commit")
        return "later receipt"

    backend.commit.side_effect = commit
    volume = SerializedCommitVolume(backend, coalesce_seconds=1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            first = pool.submit(volume.commit)
            wait_pending(volume, 1)
            second = pool.submit(volume.commit)
            assert entered.wait(TIMEOUT)
            late = pool.submit(volume.commit)
            wait_pending(volume, 1)
            assert not late.done()
        finally:
            release.set()
        for member in (first, second):
            with pytest.raises(OSError, match="ambiguous commit"):
                member.result(TIMEOUT)
        assert late.result(TIMEOUT) == "later receipt"
    assert backend.commit.call_count == 2
    assert not volume.active and not volume.pending


def test_sequential_barriers_are_never_collapsed():
    backend = Mock()
    volume = SerializedCommitVolume(backend, coalesce_seconds=0)
    volume.commit()
    volume.commit()
    assert backend.commit.call_count == 2


def test_adaptive_window_tracks_successful_physical_latency():
    backend = Mock()
    volume = SerializedCommitVolume(backend)
    assert volume._coalesce_window() == .025
    volume.last_commit_seconds = 4.0
    assert volume._coalesce_window() == .100
    volume.last_commit_seconds = .2
    assert volume._coalesce_window() == .025
    assert SerializedCommitVolume(backend, coalesce_seconds=0)._coalesce_window() == 0


def test_slow_volume_groups_writer_arriving_after_original_window():
    from time import sleep
    backend = Mock()
    volume = SerializedCommitVolume(backend)
    volume.last_commit_seconds = 4
    entered, release = Event(), Event()

    def commit():
        entered.set()
        assert release.wait(TIMEOUT)
        return "shared"

    backend.commit.side_effect = commit
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(volume.commit)
            wait_pending(volume, 1)
            sleep(.045)
            second = pool.submit(volume.commit)
            assert entered.wait(TIMEOUT)
            assert not first.done() and not second.done()
            assert backend.commit.call_count == 1
        finally:
            release.set()
        assert first.result(TIMEOUT) == second.result(TIMEOUT) == "shared"
    assert backend.commit.call_count == 1
