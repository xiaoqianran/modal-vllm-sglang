"""Resumable, ordered-hash Modal Volume V2 downloads.

Only the transport adapter uses SDK internals (VolumeGetFile2 and block digest
verification). A verified artifact is published atomically; a failed transfer
keeps verified blocks and never changes the existing output.
"""
import asyncio
import hashlib
import os
import re
import time
import threading
from pathlib import Path

from runtime.utils.files import atomic_json, read_json, file_lock

BLOCK_CONCURRENCY = 3
BLOCK_ATTEMPTS = 3
BLOCK_TIMEOUT = 60
RPC_TIMEOUT = 20
RELAY = "https://modal-media.202820.xyz/block"


PROFILE = Path.home() / ".config/modal-vllm-sglang"


_native_pools = {}
_preferred = False
_probed_at = 0.0


def _relay_session(sdk, ipv6=False):
    """Explicit local opt-in for the fixed Cloudflare hostname only."""
    pool = _native_pools.get(ipv6)
    if not (PROFILE / "native-r2").is_file():
        return sdk
    if pool is None or pool.closed:
        import socket
        from aiohttp import ClientSession, TCPConnector
        from modal._utils.async_utils import on_shutdown
        from modal._utils.ssl_utils import create_client_ssl_context
        connector = TCPConnector(family=socket.AF_INET6 if ipv6 else socket.AF_INET, limit=24, keepalive_timeout=60,
                                 ssl=create_client_ssl_context())
        pool = ClientSession(connector=connector)
        on_shutdown(pool.close)
        _native_pools[ipv6] = pool
    return pool


async def _prime(sdk):
    """Warm relay connections during Volume setup. No token or media sent."""
    global _preferred, _probed_at
    _probed_at = time.monotonic()

    async def probe(v6):
        start = time.monotonic()
        try:
            pool = _relay_session(sdk, v6)
            async with pool.get(RELAY.rsplit("/", 1)[0] + "/cdn-cgi/trace",
                                 allow_redirects=False, timeout=2) as response:
                if response.status == 200:
                    await response.read()
                    return time.monotonic() - start
        except Exception:
            pass
        return float("inf")

    tasks = [asyncio.create_task(probe(bool(i % 2))) for i in range(4)]
    try:
        await asyncio.wait(tasks, timeout=1.8)
    finally:
        times = [t.result() if t.done() and not t.cancelled() else float("inf") for t in tasks]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        v4 = min(times[::2])
        v6 = min(times[1::2])
        if min(v4, v6) < float("inf"):
            _preferred = v6 * 1.15 < v4


def _policy(kind):
    try:
        record = read_json(PROFILE / f"routes-{kind}.json")
        if 0 <= time.time() - record["time"] < 1800 and type(record["width"]) is int and record["width"] in (1, 2, 4, 8, 16):
            return record["width"], record["route"] == "direct"
    except (OSError, TypeError, KeyError, ValueError):
        pass
    return 8, False


def _width(width, speed, failed):
    if failed or speed < 1:
        return max(1, width // 2)
    return min(16, width * 2) if speed > 3 else width


def _cache_headers(sha, index):
    try:
        key = (PROFILE / "relay-cache.key").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return {}
    if not re.fullmatch("[0-9A-Fa-f]{64}", key):
        return {}
    return {"Authorization": "Bearer " + key, "X-Media-Block": f"{sha}-{index}"}


def _transport():
    mode = os.getenv("MODAL_MEDIA_TRANSPORT")
    if mode is not None:
        return mode
    return "auto" if (Path.home() / ".config/modal-vllm-sglang/enable-media-relay").is_file() else "direct"


def _relay_token(url, path, kind):
    if (kind not in {"image", "video", "audio"}
            or not path.startswith("/inference/model-results/")
            or _transport() not in ("auto", "cloudflare")):
        return None
    match = re.fullmatch(r"https://clobber[.]modal-storage[.]com/2/block/([A-Za-z0-9_-]{100,2048})", url)
    return match[1].encode("ascii") if match else None


_closing = set()


def _drained(task):
    _closing.discard(task)
    if not task.cancelled():
        task.exception()


async def _race(relay, direct, delay=0.75, receiving=None, progress=None):
    """Give the relay a head start and cancel the slower verified transfer."""
    first = asyncio.create_task(relay())
    tasks = [first]
    try:
        done, _ = await asyncio.wait(tasks, timeout=delay)
        if not done and receiving is not None and receiving.is_set():
            # A healthy response is already streaming. Hedge only a straggler.
            done, _ = await asyncio.wait(tasks, timeout=0.5 if progress else 5)
            if not done and progress and progress() >= 0.65:
                done, _ = await asyncio.wait(tasks, timeout=1.0)
        if done and not first.exception():
            return first.result()
        tasks.append(asyncio.create_task(direct()))
        for result in asyncio.as_completed(tasks):
            try:
                return await result
            except Exception:
                continue
        raise OSError("Both media transports failed")
    finally:
        for task in tasks:
            task.cancel()
        # A cancelled connect can still be draining its proxy/TLS transport.
        # Keep ownership without blocking verified data on the losing socket.
        _, pending = await asyncio.wait(tasks, timeout=0.05)
        for task in tasks:
            if task in pending:
                _closing.add(task)
                task.add_done_callback(_drained)
            else:
                _drained(task)


async def _recover_blocks(destination, identity, size, lengths, fetch, *,
                          kind=None, refuse_existing=False, concurrency=BLOCK_CONCURRENCY):
    """Write independently verified blocks; hash ordered bytes once.

    Fresh blocks are hashed from memory, not re-read from disk. On resume only
    retained blocks are read to validate their local checkpoint and rebuild
    the whole-file digest. SHA-256 state is never trusted from a sidecar.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".volume-part")
    checkpoint = destination.with_name(destination.name + ".volume-part.json")
    started = time.perf_counter()
    first_chunk = None
    downloaded = reused = 0
    if refuse_existing and destination.exists():
        raise FileExistsError(destination)
    if not lengths or any(n <= 0 for n in lengths) or sum(lengths) != size:
        raise ValueError("Invalid Volume block layout")
    manifest = {"version": 1, "identity": identity, "size": size, "lengths": lengths}
    try:
        saved = read_json(checkpoint)
    except (OSError, ValueError):
        saved = {}
    if (not isinstance(saved, dict)
            or any(saved.get(k) != v for k, v in manifest.items())
            or not isinstance(saved.get("blocks"), dict) or not partial.is_file()):
        checkpoint.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
        saved = {**manifest, "blocks": {}}
    blocks = saved["blocks"]
    offsets = []
    offset = 0
    for length in lengths:
        offsets.append(offset)
        offset += length
    digest = hashlib.sha256()
    with partial.open("r+b" if partial.exists() else "w+b") as stream:
        stream.truncate(size)

        async def one(index):
            nonlocal downloaded, reused, first_chunk
            key = str(index)
            length, pos = lengths[index], offsets[index]
            previous = blocks.get(key)
            if isinstance(previous, str):
                stream.seek(pos)
                data = stream.read(length)
                if len(data) == length and hashlib.sha256(data).hexdigest() == previous:
                    reused += length
                    return data
                blocks.pop(key, None)
            data = await fetch(index, pos, length)
            if len(data) != length:
                raise ValueError("Invalid Volume block length")
            if first_chunk is None:
                first_chunk = time.perf_counter() - started
            stream.seek(pos)
            stream.write(data)
            stream.flush()
            blocks[key] = hashlib.sha256(data).hexdigest()
            # If the process crashes before bytes reach disk, re-validation
            # rejects that block; no checksum state is assumed durable.
            atomic_json(checkpoint, saved)
            downloaded += length
            return data

        # Refill a slot as soon as it finishes, but bound the reorder buffer.
        pending, ready = {}, {}
        head = cursor = 0
        try:
            while head < len(lengths):
                while len(pending) < concurrency and cursor < min(len(lengths), head + 2 * concurrency):
                    pending[asyncio.create_task(one(cursor))] = cursor
                    cursor += 1
                done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    ready[pending.pop(task)] = task.result()
                while head in ready:
                    digest.update(ready.pop(head))
                    head += 1
        finally:
            # Keep already-started siblings' valid checkpoints on failure.
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        stream.flush()
        os.fsync(stream.fileno())
        if digest.hexdigest() == identity["sha256"] and kind is not None:
            from runtime.utils.media import media_suffix
            stream.seek(0)
            media_suffix(stream.read(32), kind)

    if digest.hexdigest() != identity["sha256"]:
        # A full mismatch invalidates the checkpoint; do not loop on bad data.
        partial.unlink(missing_ok=True)
        checkpoint.unlink(missing_ok=True)
        raise ValueError("Downloaded content checksum mismatch")
    if refuse_existing and destination.exists():
        raise FileExistsError(destination)
    os.replace(partial, destination)
    checkpoint.unlink(missing_ok=True)
    seconds = time.perf_counter() - started
    return {"downloaded_bytes": downloaded, "reused_bytes": reused,
            "artifact_bytes": size, "seconds": seconds,
            "first_chunk_seconds": first_chunk,
            "mib_per_second": downloaded / (1024 * 1024 * seconds) if seconds else 0,
            "verification": "volume_v2_blocks_streaming_sha256"}


async def _range_tail(prefix, length, digest, get_slice, step=2 << 20):
    """Fetch only missing bytes. Never publish unverified partial responses."""
    if not digest or len(prefix) >= length:
        raise ValueError("Invalid block metadata")

    async def part(start):
        end = min(start + step, length) - 1
        status, span, body = await get_slice(start, end)
        if status != 206 or span != f"bytes {start}-{end}/{length}" or len(body) != end - start + 1:
            raise ValueError("Invalid R2 range")
        return body

    pieces = await asyncio.gather(*(part(i) for i in range(len(prefix), length, step)),
                                  return_exceptions=True)
    for piece in pieces:
        if isinstance(piece, BaseException):
            raise piece
    body = b"".join([prefix, *pieces])
    if hashlib.sha256(body).digest() != digest:
        raise ValueError("R2 block checksum mismatch")
    return body


async def _download_modal(volume, remote_path, destination, expected_sha256,
                          max_bytes, kind, refuse_existing):
    """Use the SDK event loop/client, including its configured proxy and TLS."""
    from aiohttp import ClientTimeout
    from modal.exception import NotFoundError
    from modal.volume import (BLOCK_SIZE, _expected_block_lengths, _read_block_body,
                              _raise_on_block_response_error)
    from modal._utils.http_utils import ClientSessionRegistry
    from modal_proto import api_pb2

    started = time.perf_counter()
    async def manifest(start=0, length=0):
        request = api_pb2.VolumeGetFile2Request(
            volume_id=volume.object_id, path=remote_path, start=start, len=length,
            client_pads_blocks=True)
        try:
            async with asyncio.timeout(RPC_TIMEOUT):
                return await volume.client._stub.VolumeGetFile2(request)
        except NotFoundError as exc:
            raise FileNotFoundError(remote_path) from exc

    session = ClientSessionRegistry.get_session()
    warm = None
    if (max_bytes > 8 * BLOCK_SIZE and kind in ("image", "video", "audio")
            and remote_path.startswith("/inference/model-results/") and _transport() in ("auto", "cloudflare")
            and (PROFILE / "native-r2").is_file() and time.monotonic() - _probed_at > 60):
        warm = asyncio.create_task(_prime(session))
    try:
        async with asyncio.timeout(RPC_TIMEOUT):
            await volume.hydrate()
        if volume._is_v1:
            return None
        response = await manifest()
    finally:
        if warm is not None:
            if not warm.done():
                warm.cancel()
            await asyncio.gather(warm, return_exceptions=True)
    size = response.len
    if response.start != 0 or not 0 < size <= max_bytes:
        raise ValueError("Volume file exceeds declared size or has invalid range")
    urls = list(response.get_urls)
    lengths = _expected_block_lengths(response.start, size, len(urls))
    if len(urls) != (size + BLOCK_SIZE - 1) // BLOCK_SIZE or sum(lengths) != size:
        raise ValueError("Invalid Volume block layout")

    manifest_ms = round((time.perf_counter() - started) * 1000)
    eligible = bool(_relay_token(urls[0], remote_path, kind))
    width, prefer_direct = _policy(kind) if eligible else (BLOCK_CONCURRENCY, False)
    samples = []
    retries = 0
    transports = set()
    range_slots = asyncio.Semaphore(6)
    hedge_slots = asyncio.Semaphore(2)
    large = eligible and len(lengths) > 8
    use_ipv6 = _preferred
    pool = _relay_session(session, use_ipv6) if large else session
    if pool is not session:
        prefer_direct = False
    range_stats = {"requests": 0, "wins": 0, "fallbacks": 0, "prefix_bytes": 0}

    async def fetch(index, pos, length):
        nonlocal retries
        url = urls[index]
        for attempt in range(BLOCK_ATTEMPTS):
            try:
                if attempt:
                    # Renew only the failed block URL; successful blocks stay.
                    retry = await manifest(pos, length)
                    if retry.start != pos or retry.len != length or len(retry.get_urls) != 1:
                        raise ValueError("Invalid Volume retry range")
                    url = retry.get_urls[0]
                async with asyncio.timeout(BLOCK_TIMEOUT):
                    receiving = asyncio.Event()
                    token = _relay_token(url, remote_path, kind)

                    stream = None
                    prefix = bytearray()
                    block_digest = None
                    relay_meta = None

                    def progress():
                        return stream.total_bytes / length if stream is not None else 0

                    async def read(resp, route):
                        nonlocal stream, block_digest, relay_meta
                        await _raise_on_block_response_error(resp)
                        stream = resp.content
                        receiving.set()
                        headers_ms = round((time.perf_counter() - started) * 1000)
                        if (route == "cloudflare" and resp.headers.get("X-Media-Cache") == "hit"
                                and length >= 4 << 20 and len(lengths) > 1):
                            from modal.volume import _parse_repr_digest
                            relay_meta = (headers_ms, "hit", resp.headers.get("Server-Timing"),
                                          resp.headers.get("X-Media-Colo"), index)
                            block_digest = _parse_repr_digest(resp.headers["Repr-Digest"])
                        if route == "cloudflare" and block_digest:
                            async for chunk in resp.content.iter_any():
                                if len(prefix) + len(chunk) > length:
                                    raise ValueError("Oversize block")
                                prefix.extend(chunk)
                            body = bytes(prefix)
                            if hashlib.sha256(body).digest() != block_digest:
                                raise ValueError("Block checksum mismatch")
                        else:
                            body = await _read_block_body(resp, length)
                        samples.append((route, headers_ms, resp.headers.get("X-Media-Cache"),
                                        resp.headers.get("Server-Timing"), resp.headers.get("X-Media-Colo"),
                                        index, round((time.perf_counter() - started) * 1000)))
                        return route, body

                    async def relay():
                        headers = {} if attempt else _cache_headers(expected_sha256, index)
                        async with pool.post(RELAY, data=token, headers=headers, allow_redirects=False,
                                                timeout=ClientTimeout(total=35, sock_connect=5, sock_read=10)) as resp:
                            if resp.status != 200 or not resp.headers.get("Repr-Digest"):
                                raise OSError("Relay response invalid")
                            return await read(resp, "cloudflare")

                    async def direct():
                        async with session.get(url, timeout=ClientTimeout(
                                total=BLOCK_TIMEOUT, sock_connect=15, sock_read=20)) as resp:
                            return await read(resp, "direct")

                    async def get_slice(start, end):
                        headers = _cache_headers(expected_sha256, index)
                        headers["Range"] = f"bytes={start}-{end}"
                        async with range_slots:
                            range_stats["requests"] += 1
                            async with pool.post(RELAY, data=token, headers=headers, allow_redirects=False,
                                                    timeout=ClientTimeout(total=5)) as resp:
                                if resp.status != 206 or resp.headers.get("Content-Length") != str(end - start + 1):
                                    raise ValueError("Range unavailable")
                                return resp.status, resp.headers.get("Content-Range"), await resp.read()

                    async def rescue():
                        if block_digest and len(prefix) < length:
                            # Active streams get a short grace period. Avoid competing
                            # with queued slices for the same downlink.
                            if len(prefix) > length // 5 or range_slots.locked():
                                await asyncio.sleep(1)
                            saved = bytes(prefix)
                            try:
                                async with asyncio.timeout(5):
                                    data = await _range_tail(saved, length, block_digest, get_slice)
                                samples.append(("r2-range", *relay_meta, round((time.perf_counter() - started) * 1000)))
                                range_stats["prefix_bytes"] += len(saved)
                                range_stats["wins"] += 1
                                return "r2-range", data
                            except Exception:
                                range_stats["fallbacks"] += 1
                        return await direct()

                    async def limited_backup():
                        async with hedge_slots:
                            return await (relay() if prefer_direct else rescue())

                    measure = progress if len(lengths) > 1 else None
                    if not token:
                        route, body = await direct()
                    elif _transport() == "cloudflare":
                        route, body = await _race(relay, direct, 35)
                    elif large:
                        primary = direct if prefer_direct else relay
                        route, body = await _race(primary, limited_backup, 1.25, receiving, measure)
                    elif prefer_direct:
                        route, body = await _race(direct, relay, 1.25, receiving, measure)
                    else:
                        route, body = await _race(relay, rescue, 1.25, receiving, measure)
                    transports.add(route)
                    return body.ljust(length, b"\0")
            except Exception as exc:
                retries += 1
                # Never include signed URLs or response bodies in durable logs.
                if attempt + 1 == BLOCK_ATTEMPTS:
                    raise OSError(f"Volume block {index} failed: {type(exc).__name__}") from None
                await asyncio.sleep(0.5 * (2 ** attempt))

    identity = {"volume": volume.object_id, "path": remote_path, "sha256": expected_sha256}
    result = await _recover_blocks(destination, identity, size, lengths, fetch,
                                   kind=kind, refuse_existing=refuse_existing, concurrency=width)
    result["transport"] = "+".join(sorted(transports)) or "checkpoint"
    result.update(ip_family=("sdk" if pool is session else "v6" if use_ipv6 else "v4"), native_relay=pool is not session, range_stats=range_stats, last_verified_ms=max((x[6] for x in samples), default=None),
                  total_ms=round((time.perf_counter() - started) * 1000),
                  manifest_ms=manifest_ms, concurrency=min(width, len(lengths)), retries=retries,
                  headers_ms=min((x[1] for x in samples), default=None),
                  cache_hits=sum(x[2] == "hit" for x in samples),
                  cache_misses=sum(x[2] == "miss" for x in samples),
                  slowest_blocks=sorted(
                      ({"block": x[5], "route": x[0], "headers_ms": x[1], "done_ms": x[6],
                        "body_ms": x[6] - x[1]} for x in samples),
                      key=lambda x: x["body_ms"], reverse=True)[:3],
                  edge=sorted({x[4] for x in samples if x[4]}),
                  server_timing=[x[3] for x in samples if x[3]][:16])
    if eligible and samples and _transport() == "auto":
        wins = sum(x[0] == "direct" for x in samples)
        next_width = _width(width, result["mib_per_second"], retries) if len(lengths) > 1 else width
        try:
            atomic_json(PROFILE / f"routes-{kind}.json",
                        {"time": time.time(), "width": next_width,
                         "route": "direct" if wins * 2 > len(samples) else "cloudflare",
                         "mib_s": result["mib_per_second"]})
        except OSError:
            pass
    return result


def resumable_download(volume, remote_path, destination, *, expected_sha256,
                       max_bytes, kind=None, refuse_existing=False):
    """Return None only when the resumable transport is unavailable pre-flight."""
    try:
        import modal
        from modal.volume import _expected_block_lengths, _read_block_body, _raise_on_block_response_error
        from modal._utils.async_utils import synchronize_api
        from modal_proto import api_pb2
    except ImportError:
        return None
    if not isinstance(volume, modal.Volume):
        return None
    if not {"start", "len", "client_pads_blocks"} <= set(
            api_pb2.VolumeGetFile2Request.DESCRIPTOR.fields_by_name):
        return None
    # Use Modal's synchronizer (not asyncio.run with a foreign gRPC loop).
    # It translates the public Volume handle to its async counterpart.
    global _sync_download
    with _sync_lock:
        if _sync_download is None:
            _sync_download = synchronize_api(_download_modal, target_module=__name__)
    destination = Path(destination)
    with file_lock(destination.parent, filename="." + destination.name + ".volume-download.lock"):
        return _sync_download(volume, remote_path, destination, expected_sha256,
                              max_bytes, kind, refuse_existing)


_sync_download = None
_sync_lock = threading.Lock()
