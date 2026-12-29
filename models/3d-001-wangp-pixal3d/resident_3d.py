"""Strict dedicated single-card path. Do not change the library's shared/global defaults."""
from contextlib import contextmanager
from pathlib import Path
import json
import struct
import subprocess
import time

GIB = 1 << 30
# This is an admission margin, not proof that every possible sparse mesh fits.
HEADROOM = 16 * GIB
EXPECTED = {
    "direct3d_v3": {"transformer", "transformer2", "transformer3", "image_encoder"},
    "supratex_texture": {"transformer", "shape_encoder", "texture_encoder", "texture_decoder",
                          "material_transformer", "text_encoder", "vision_encoder", "vae"},
}
# List only actual selected checkpoints, not everything in the shared Pixal cache.
FILES = {
    "vecshape": ("dit/model.safetensors", "vae_decoder/model.safetensors"),
    "dinov2": ("model.safetensors",),
    "model": ("direct3d_v3_bf16.safetensors", "dinov3_vith16plus/dinov3_vith16plus_lvd1689m_bf16.safetensors",
              "supratex_completion_bf16.safetensors", "trellis2/trellis2_shape_encoder_fp16.safetensors",
              "trellis2/trellis2_texture_encoder_fp16.safetensors", "trellis2/trellis2_texture_decoder_fp16.safetensors",
              "supratex/supratex_material_lora_bf16.safetensors", "supratex/supratex_material_embeddings_bf16.safetensors"),
    "qwen": ("qwen_image_21_7B_bf16.safetensors", "qwen_image_21/qwen_image_21_vae.safetensors"),
    "encoder": ("Qwen3-VL-8B-Instruct/Qwen3-VL-8B-Instruct_bf16.safetensors",),
}
def resolve_policy(shape, policy):
    if policy is None:
        return "resident" if shape == "vecshape" else "staged"
    if policy not in ("resident", "staged") or (policy == "resident" and shape != "vecshape"):
        raise ValueError("resident requires the VecShape + Direct3D + SUPRA route")
    return policy

def checkpoint_plan(roots):
    """CPU read of headers only. File payloads, not a prediction of live VRAM."""
    files = {}
    total = used = 0
    for group, names in FILES.items():
        for name in names:
            path = Path(roots[group]) / name
            size = path.stat().st_size
            with path.open("rb") as reader:
                n, = struct.unpack("<Q", reader.read(8))
                if not 1 < n <= min(size - 8, 64 << 20):
                    raise ValueError(f"bad safetensors header: {name}")
                header = json.loads(reader.read(n))
            dtypes = {}; active = 0; intervals = []
            for key, desc in header.items():
                if key == "__metadata__": continue
                a, b = desc["data_offsets"]
                if not 0 <= a <= b <= size - n - 8: raise ValueError(f"bad tensor offsets: {name}")
                intervals.append((a,b))
                d = desc["dtype"]; dtypes[d] = dtypes.get(d,0) + b-a
                if name != "direct3d_v3_bf16.safetensors" or not key.startswith("stage1536."):
                    active += b-a
            pos=0
            for a,b in sorted(intervals):
                if a != pos: raise ValueError(f"unexpected tensor layout: {name}")
                pos=b
            if not intervals or pos != size-8-n: raise ValueError(f"bad safetensors payload: {name}")
            files[group+"/"+name] = {"dtype_bytes":dtypes, "payload_bytes":pos, "selected_payload_bytes":active}
            total += pos; used += active
    return {"files":files, "selected_payload_bytes":used, "all_payload_bytes":total, "headroom_bytes":HEADROOM}

def driver_memory():
    """Device-level free/used counters, unaffected by MMGP's torch memory-info hooks."""
    raw = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.total,memory.free,memory.used",
         "--format=csv,noheader,nounits"], text=True).strip()
    total, free, used = (int(x.strip()) << 20 for x in raw.split(","))
    if total <= 0 or not (0 <= free <= total and 0 <= used <= total):
        raise RuntimeError("Invalid physical device memory counters")
    return {"total_bytes":total, "free_bytes":free, "used_bytes":used}

def admit(free_bytes, weight_bytes=0):
    if free_bytes < weight_bytes + HEADROOM:
        raise RuntimeError(f"Strict GPU residency: free {free_bytes/GIB:.2f} GiB, "
                           f"weights estimate {weight_bytes/GIB:.2f} GiB + activation reserve {HEADROOM/GIB:g} GiB. "
                           "Not falling back; explicitly select --residency staged if needed.")

@contextmanager
def _whole_profile(wgp, model_type):
    """Only intercept initialization in this dedicated process; retain all native model/LoRA hooks."""
    old = wgp.offload.profile
    calls = []
    def profile(pipe, *args, **kw):
        if set(pipe) != EXPECTED[model_type] or calls:
            raise RuntimeError("WanGP component contract changed: " + model_type)
        calls.append(True)
        # The pinned Qwen handler requests host gathers even on a 96-GiB card.
        # Undo *only* that opt-in on this instance before MMGP installs hooks.
        if model_type == "supratex_texture":
            emb = pipe["text_encoder"].embed_tokens
            if getattr(emb, "_mm_on_cpu", None) is not True:
                raise RuntimeError("Unexpected Qwen token table policy")
            emb._mm_on_cpu = False
        kw.update(budgets=0, minimumBudget=0, workingVRAM=None, autoPreload=False,
                  coTenantsMap={name:"*" for name in pipe}, pinPool=False, pinnedMemory=False,
                  cpuCompute=False, cpuComputeForce=False, inPlaceWeights=False,
                  extraModelsToQuantize=[], quantizeTransformer=False)
        if any(getattr(mod,"_budget",0) for mod in pipe.values()):
            raise RuntimeError("Component forces block streaming")
        return old(pipe, *args, **kw)
    wgp.offload.profile = profile
    try:
        yield
        if not calls: raise RuntimeError("Native MMGP profile was not constructed")
    finally:
        wgp.offload.profile = old

def _cuda_tensor(t, name):
    if (t.device.type != "cuda" or t.device.index != 0 or getattr(t,"_mm_mapped",False)
            or getattr(t,"is_quantized",False) or hasattr(t,"get_quantized_subtensors")):
        raise RuntimeError("Non-resident weight or buffer: "+name)

def inventory(modules):
    """Measure actual tensors once per storage; require every selected param/buffer on CUDA:0."""
    seen=set(); by_component={}
    for name, mod in modules.items():
        dtypes={}
        for kind, items in (("p",mod.named_parameters()),("b",mod.named_buffers())):
            for key, t in items:
                if not t.numel(): continue
                _cuda_tensor(t, name+"."+kind+"."+key)
                st=t.untyped_storage(); addr=st.data_ptr()
                if addr not in seen:
                    seen.add(addr); d=str(t.dtype); dtypes[d]=dtypes.get(d,0)+st.nbytes()
        if not dtypes: raise RuntimeError("No independent CUDA weights for "+name)
        by_component[name]=dtypes
    return by_component

def _lora_report(transformer):
    # MMGP retains CPU source factors; actual execution uses the *_GPU copies.
    from torch import is_tensor
    def tensors(v):
        if is_tensor(v): yield v
        elif isinstance(v,(list,tuple,dict)):
            for x in (v.values() if isinstance(v,dict) else v): yield from tensors(x)
    tables=getattr(transformer,"_loras_model_data",{})
    active=getattr(transformer,"_loras_active_adapters",())
    if not tables or not active: raise RuntimeError("SUPRA material LoRA not active")
    groups=0; storages={}
    for name,table in tables.items():
        if not any(a in table for a in active): continue
        copies=[t for key,value in table.items() if isinstance(key,str) and key.endswith("_GPU") for t in tensors(value)]
        if not copies: raise RuntimeError("Missing GPU LoRA factors: "+str(name))
        for t in copies:
            _cuda_tensor(t,str(name)); st=t.untyped_storage(); storages[st.data_ptr()]=st.nbytes()
        groups+=1
    if not groups: raise RuntimeError("No active GPU LoRA factor groups")
    return {"groups":groups,"storage_bytes":sum(storages.values())}

class NativeStages:
    """Use the same upstream postprocessor handlers; omit only the UI's between-stage unload policy."""
    def __init__(self, wgp):
        import torch
        from mmgp import allocator
        from shared.cuda_memory import VRAM_ALLOCATOR
        from postprocessing.direct3d_refiner.wgp_bridge import Direct3DRefinerBridge
        from postprocessing.supratex.texturer import SupraTexTexturer
        if VRAM_ALLOCATOR!="vmm" or allocator.active!="vmm":
            raise RuntimeError("Requires physical VMM allocation with spill disabled")
        self.direct=Direct3DRefinerBridge(); self.supra=SupraTexTexturer()
        self.managers={}; self.modules={}; self.loads={}
        for stage,handler in (("direct3d_v3",self.direct), ("supratex_texture",self.supra)):
            t=time.monotonic()
            with _whole_profile(wgp,stage):
                pipe=handler.runtime.model()
            manager=handler.runtime.offloadobj
            if stage=="supratex_texture":
                pipe.material._load_adapter()
                pipe.material.embeddings=pipe.material.embeddings.to("cuda:0")
            # No unused 1536 pass. Its CPU source stays untouched.
            include = EXPECTED[stage] - ({"transformer3"} if stage=="direct3d_v3" else set())
            for name in sorted(include): manager.ensure_model_loaded(name)
            torch.cuda.synchronize()
            if not include.issubset(manager.active_models_ids) or manager.in_place or manager.auto_preload is not None:
                raise RuntimeError("Native MMGP did not fully activate requested components")
            self.managers[stage]=(manager,include)
            self.modules.update({stage+"/"+n:manager.models[n] for n in sorted(include)})
            self.loads[stage]=time.monotonic()-t
    def verify(self):
        from mmgp import allocator
        import torch
        torch.cuda.synchronize()
        stat=allocator.stats()
        if stat["spilled"] or stat["driver_spilled"]: raise RuntimeError("GPU allocator spilled to system RAM")
        if any((not include.issubset(m.active_models_ids) or m.parked or m.in_place
                or m.auto_preload is not None or any(m.cotenants_map.get(k)!="*" for k in include)
                or any(m.cpu_blocks.get(k) for k in include)
                or any(m.blocks_of_modules.get(key) for key in m.blocks_of_modules
                       if "/" in key and key.split("/",1)[0] in include))
               for m,include in self.managers.values()):
            raise RuntimeError("Selected model was evicted")
        sizes=inventory(self.modules)
        pipe=self.supra.runtime.pipe
        _cuda_tensor(pipe.material.embeddings,"SUPRA material embeddings")
        lora=_lora_report(pipe.qwen.transformer)
        return {"dtype_bytes":sizes,"lora":lora,"registered_storage_bytes":sum(sum(s.values()) for s in sizes.values()),
                **driver_memory(),"spilled_bytes":stat["spilled"],"driver_spilled_bytes":stat["driver_spilled"]}

def wait_shape(proc, path, timeout=700):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if proc.poll() is not None: raise RuntimeError(f"Resident VecShape worker exited: {proc.returncode}")
        if path.is_file():
            rec=json.loads(path.read_text())
            if rec.get("status")!="passed" or (rec.get("resident") or {}).get("total_bytes",0)<=0:
                raise RuntimeError("Missing VecShape CUDA residency evidence")
            if (rec.get("process_gpu_memory",{}).get("status")!="measured" or
                    rec.get("process_gpu_memory",{}).get("used_gpu_bytes",0)<=0):
                raise RuntimeError("Per-PID NVML memory not available for VecShape: residency not accepted")
            return rec
        time.sleep(.1)
    raise TimeoutError("Resident VecShape worker did not produce the mesh")

def close_shape(proc):
    if proc is None:return
    if proc.stdin and not proc.stdin.closed: proc.stdin.close()
    try: proc.wait(timeout=10)
    except subprocess.TimeoutExpired: proc.kill();proc.wait()
