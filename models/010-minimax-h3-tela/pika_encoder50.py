"""Read-only source reuse: exact MiniMax-H3 50-layer conditioner from the official 64-layer HF shards."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import os
import re
import struct
import time

SOURCE = Path("/volume/inference/models/002-pika-h3-flex/sglang/materialized_models/Pika-Labs__Pika-H3-Flex-f4ad197ea25b1ad1/FL2VA/text_encoder")
DEST = Path("/volume/inference/shared-hf/derived/pika-qwen3vl50-600d567f6a9629c8")
VIEW = Path("/tmp/pika-qwen3vl50-600d567f6a9629c8")
REF_HEADER_SHA = "2edb07c43300fa26c24260af487f959b20c77aa86120750ede1c844320c129e0"
REF_FILE_SHA = "600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d"
REF_FILE_BYTES = 51506295256
INDEX_SHA = "06c952c569285870b811989b794b9766493e280fb77fbcb957fc4e5fcf25403a"
BASE_REV = "42ed227ee7df40d41602854ae760620d6eb651fe"
COMFY_REV = "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e"
CHUNK = 8 * 1024 * 1024


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reference(raw):
    if len(raw) != 103408 or hashlib.sha256(raw).hexdigest() != REF_HEADER_SHA:
        raise ValueError("Incorrect official 50-layer header")
    header = json.loads(raw)
    meta = json.loads(header.pop("__metadata__")["minimax_h3_te"])
    if meta != {"num_hidden_layers": 50, "output": "unnormalized_hidden_after_layer_50"} or len(header) != 902:
        raise ValueError("Wrong MiniMax-H3 conditioner contract")
    return header


def read_header(path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 2 <= n <= 16 * 1024 * 1024:
            raise ValueError("Unexpected safetensors metadata size")
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, n + 8


def source_key(key):
    return key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else "model." + key


def source_inventory(root, ref):
    if sha(root / "model.safetensors.index.json") != INDEX_SHA:
        raise ValueError("The cached source index differs from the exact upstream revision")
    cfg = json.loads((root / "config.json").read_text())
    if cfg["text_config"]["num_hidden_layers"] != 64 or cfg["text_config"]["dtype"] != "bfloat16":
        raise ValueError("Expected original 64-layer BF16 Qwen3VL")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    keep = {source_key(k): k for k in ref}
    files = {index[k] for k in keep}
    if len(files) != 12 or any(not re.fullmatch(r"model-\d{5}-of-00014\.safetensors", name) for name in files):
        raise ValueError("Invalid expected source shard set")
    headers = {name: read_header(root / name) for name in files}
    mixed = []
    for name, (header, _) in sorted(headers.items()):
        if any(index[k] != name for k in header):
            raise ValueError("Source index/header mismatch")
        if set(header) - set(keep):
            mixed.append(name)
    if mixed != ["model-00011-of-00014.safetensors", "model-00014-of-00014.safetensors"]:
        raise ValueError("Unexpected mixed-source shard set")
    for k, canonical in keep.items():
        src = headers[index[k]][0][k]
        expected = ref[canonical]
        if src["shape"] != expected["shape"] or src["dtype"] != expected["dtype"]:
            raise ValueError("Official encoder tensor shape/dtype mismatch: " + k)
        if src["data_offsets"][1] - src["data_offsets"][0] != expected["data_offsets"][1] - expected["data_offsets"][0]:
            raise ValueError("Official tensor byte-size mismatch")
    return cfg, index, keep, headers, mixed


def take_slice(file, start, size, *writers):
    file.seek(start)
    digest = hashlib.sha256()
    while size:
        data = file.read(min(CHUNK, size))
        if not data:
            raise IOError("Unexpected source EOF")
        digest.update(data)
        for write in writers:
            write(data)
        size -= len(data)
    return digest.hexdigest()


def file_identity(path):
    st = path.stat()
    return {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())


def prepare(root, dest, raw):
    start = time.perf_counter()
    ref = reference(raw)
    cfg, index, keep, headers, mixed = source_inventory(root, ref)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Derived encoder namespace is not empty; refusing overwrite")
    dest.mkdir(parents=True, exist_ok=True)
    # Verify the complete official file SHA using exact header + ordered source slices,
    # without downloading or writing a 51.5GB duplicate.
    canonical_sha = hashlib.sha256(struct.pack("<Q", len(raw)) + raw)
    slices = {}
    sources = {name: file_identity(root / name) for name in headers}
    handles = {name: (root / name).open("rb") for name in headers}
    try:
        total = len(raw) + 8
        for i, (canonical, v) in enumerate(sorted(ref.items(), key=lambda x:x[1]["data_offsets"][0])):
            name = source_key(canonical)
            shard = index[name]
            header, offset = headers[shard]
            a,b = header[name]["data_offsets"]
            if v["data_offsets"][0] != total - len(raw) - 8:
                raise ValueError("Canonical data offsets are not contiguous")
            slices[name] = take_slice(handles[shard], offset+a, b-a, canonical_sha.update)
            total += b-a
            if (i+1) % 100 == 0 or i+1 == len(ref):
                print("ENCODER50_HASH_PROGRESS", i+1, len(ref), total, flush=True)
        if total != REF_FILE_BYTES or canonical_sha.hexdigest() != REF_FILE_SHA:
            raise ValueError("Existing source tensor bytes do not reproduce the exact official 50-layer checkpoint SHA")
        print("ENCODER50_CANONICAL_VERIFIED", canonical_sha.hexdigest(), total, flush=True)
        copied = 0
        derived = {}
        names = {}
        for shard in mixed:
            header, offset = headers[shard]
            filtered = {}
            cursor = 0
            for k, v in sorted(header.items(), key=lambda x:x[1]["data_offsets"][0]):
                if k not in keep:
                    continue
                a,b = v["data_offsets"]
                filtered[k] = dict(v, data_offsets=[cursor, cursor+b-a])
                cursor += b-a
            name = shard.replace(".safetensors", ".encoder50.safetensors")
            part = dest / (name + ".part")
            payload = json.dumps({"__metadata__":{"format":"pt"}, **filtered}, separators=(",", ":")).encode()
            payload += b" " * ((-len(payload)) % 8)
            with part.open("xb") as out:
                out.write(struct.pack("<Q", len(payload))); out.write(payload)
                for k in filtered:
                    a,b=header[k]["data_offsets"]
                    if take_slice(handles[shard], offset+a, b-a, out.write) != slices[k]:
                        raise ValueError("Source tensor changed during repack")
                out.flush(); os.fsync(out.fileno())
            target = dest / name
            part.replace(target)
            copied += cursor
            # Independently reopen and verify every copied tensor against source slice SHA.
            packed, po = read_header(target)
            if packed != filtered:
                raise ValueError("Derived shard header mismatch")
            with target.open("rb") as f:
                for k,v in packed.items():
                    a,b=v["data_offsets"]
                    if take_slice(f, po+a, b-a) != slices[k]:
                        raise ValueError("Derived slice mismatch")
            derived[name] = {**file_identity(target), "sha256": sha(target)}
            names[shard] = name
    finally:
        for f in handles.values():
            f.close()
    if copied != 2690018272 or any(file_identity(root/name) != identity for name,identity in sources.items()):
        raise ValueError("Source bytes changed or unexpected copy size")
    cfg["text_config"]["num_hidden_layers"] = 50
    write_json(dest/"config.json",cfg)
    new_index = {k:names.get(index[k],index[k]) for k in keep}
    write_json(dest/"model.safetensors.index.json",{"metadata":{"total_size":REF_FILE_BYTES - len(raw)-8},"weight_map":new_index})
    manifest = {"status":"verified","schema_version":1,"base_revision":BASE_REV,"comfy_revision":COMFY_REV,
                "canonical_file_sha256":REF_FILE_SHA,"canonical_file_bytes":REF_FILE_BYTES,
                "layer_count":50,"tensor_count":902,"source_index_sha256":INDEX_SHA,
                "source_files":sources,"derived_files":derived,"copied_tensor_bytes":copied,
                "config_sha256":sha(dest/"config.json"),"index_sha256":sha(dest/"model.safetensors.index.json"),
                "slice_sha256":slices,"seconds":time.perf_counter()-start}
    write_json(dest/"manifest.json.part",manifest)
    (dest/"manifest.json.part").replace(dest/"manifest.json")
    return manifest


def open_view(root, dest, view):
    receipt = json.loads((dest/"manifest.json").read_text())
    if (receipt["status"],receipt["canonical_file_sha256"],receipt["canonical_file_bytes"],
        receipt["layer_count"],receipt["tensor_count"]) != ("verified",REF_FILE_SHA,REF_FILE_BYTES,50,902):
        raise ValueError("Invalid or missing verified 50-layer encoder")
    if sha(root/"model.safetensors.index.json") != INDEX_SHA:
        raise ValueError("Source index changed")
    for name, ident in receipt["source_files"].items():
        if file_identity(root/name) != ident:
            raise ValueError("Source shard changed")
    for name, ident in receipt["derived_files"].items():
        if file_identity(dest/name) != {k:ident[k] for k in ("bytes","mtime_ns")}:
            raise ValueError("Derived shard changed")
    for name, key in [("config.json","config_sha256"),("model.safetensors.index.json","index_sha256")]:
        if sha(dest/name) != receipt[key]:
            raise ValueError("Derived metadata changed")
    if view.exists() and any(view.iterdir()):
        raise FileExistsError("Local encoder view already populated")
    view.mkdir(parents=True,exist_ok=True)
    for f in ("config.json","model.safetensors.index.json"):
        (view/f).symlink_to(dest/f)
    index = json.loads((dest/"model.safetensors.index.json").read_text())["weight_map"]
    for name in set(index.values()):
        if not re.fullmatch(r"model-\d{5}-of-00014(?:\.encoder50)?\.safetensors",name):
            raise ValueError("Unsafe shard basename")
        target = (dest if name in receipt["derived_files"] else root)/name
        (view/name).symlink_to(target)
    # Match Tela Safetensors::load_index: scan all tensor entries in all selected physical shards.
    seen={}
    for name in sorted(set(index.values())):
        header,_=read_header(view/name)
        for k in header:
            if k in seen:
                raise ValueError("Duplicate physical tensor")
            seen[k]=name
    layers=sorted(int(k.split(".")[3]) for k in seen if re.fullmatch(r"model.language_model.layers.\d+.input_layernorm.weight",k))
    if seen!=index or len(seen)!=902 or layers!=list(range(50)) or any(k in seen for k in ("lm_head.weight","model.language_model.norm.weight")):
        raise ValueError("Physical shards do not match official 50-layer contract")
    if json.loads((view/"config.json").read_text())["text_config"]["num_hidden_layers"]!=50:
        raise ValueError("Wrong derived encoder config")
    return view
