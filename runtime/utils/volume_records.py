"""Bounded JSON reads and immutable publication on Volume V2."""
import io
import json
import time

from runtime.config.storage import volume_key


class RemoteRecordUnreadable(RuntimeError):
    """Existing durable evidence could not be read; never infer absence."""


def read_record(volume, key, *, max_bytes=16 * 1024 * 1024):
    """Read a bounded UTF-8 JSON object; retry transient malformed snapshots."""
    last = None
    for delay in (0.05, 0.15, None):
        data = bytearray()
        try:
            for chunk in volume.read_file(key):
                if len(data) + len(chunk) > max_bytes:
                    raise RemoteRecordUnreadable(f"Volume JSON exceeds size limit: {key}")
                data.extend(chunk)
            value = json.loads(data.decode("utf-8-sig"))
            if not isinstance(value, dict):
                raise ValueError("Expected JSON object")
            return value
        except FileNotFoundError as exc:
            if last is None and not data:
                raise
            last = exc
        except (UnicodeError, ValueError) as exc:
            last = exc
        if delay is not None:
            time.sleep(delay)
    raise RemoteRecordUnreadable(
        f"Cannot read existing UTF-8 Volume JSON: {key}; retry observation, do not resubmit"
    ) from last


def put_once(volume, path, value, *, max_bytes=16 * 1024 * 1024):
    key = volume_key("/" + path)
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(data) > max_bytes:
        raise ValueError("Volume record too large")
    try:
        with volume.batch_upload(force=False) as batch:
            batch.put_file(io.BytesIO(data), key)
        return True
    except Exception as exc:
        from modal.exception import InvalidError
        if not (isinstance(exc, FileExistsError) or
                isinstance(exc, InvalidError) and str(exc) == f'path "{key}" already exists'):
            raise
        return False
