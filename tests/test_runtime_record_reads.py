"""Fail-closed Volume receipt reads and bounded retry."""
import json
from unittest.mock import Mock, patch

import pytest

from runtime.tasks.job_client import remote_record
from runtime.utils.volume_records import read_record, RemoteRecordUnreadable


def test_malformed_volume_record_can_recover_on_read_only_retry():
    volume = Mock()
    volume.read_file.side_effect = [
        [b"\x00\x00\x00{\x00"], [b'{"status":'], [b'{"status":"running"}'],
    ]
    with patch("runtime.utils.volume_records.time.sleep"):
        assert read_record(volume, "/record.json") == {"status": "running"}
    assert volume.read_file.call_count == 3


def test_unreadable_existing_record_never_becomes_missing():
    volume = Mock()
    volume.read_file.side_effect = [[b"\x00\x00\x00{\x00"], FileNotFoundError(), FileNotFoundError()]
    with patch("runtime.utils.volume_records.time.sleep"):
        with pytest.raises(RemoteRecordUnreadable, match="do not resubmit"):
            remote_record(volume, "prefix", "shot")


def test_initial_missing_record_still_returns_none():
    volume = Mock()
    volume.read_file.side_effect = FileNotFoundError()
    assert remote_record(volume, "prefix", "shot") is None
    volume.read_file.assert_called_once()


def test_missing_after_partial_read_is_not_a_missing_record():
    def interrupted():
        yield b'{"status":'
        raise FileNotFoundError()

    volume = Mock()
    volume.read_file.side_effect = [interrupted(), FileNotFoundError(), FileNotFoundError()]
    with patch("runtime.utils.volume_records.time.sleep"):
        with pytest.raises(RemoteRecordUnreadable):
            remote_record(volume, "prefix", "shot")


@pytest.mark.parametrize("data", [b"null", b"[]", b"\x00\x00\x00{\x00", b'{"status":'])
def test_persistent_malformed_record_fails_closed(data):
    volume = Mock()
    volume.read_file.return_value = [data]
    with patch("runtime.utils.volume_records.time.sleep"):
        with pytest.raises(RemoteRecordUnreadable):
            remote_record(volume, "prefix", "shot")
    assert volume.read_file.call_count == 3


def test_utf8_bom_and_size_bound():
    volume = Mock()
    volume.read_file.return_value = [b"\xef\xbb\xbf" + json.dumps({"status": "running"}).encode()]
    assert read_record(volume, "/record.json") == {"status": "running"}
    with pytest.raises(RemoteRecordUnreadable, match="size limit"):
        read_record(volume, "/record.json", max_bytes=4)

