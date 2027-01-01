"""Resource identity and fail-closed binary audit for opt-in 3D GPU candidates.

Weights/cache specs describe models, not hardware. Never put the chosen GPU into the
model spec just to select a device; bind it to the CPU receipt and image instead.
"""
import hashlib
from functools import lru_cache
from importlib.metadata import distribution
from pathlib import Path
import re
import shlex
import subprocess

PRO = "RTX-PRO-6000"
ADA = "L40S"
GPUS = (PRO, ADA)
CUOBJDUMP = "/opt/cuda-inspect/cuobjdump"
# NVIDIA official redistrib_13.0.2.json, linux-x86_64 cuda_cuobjdump.
CUOBJDUMP_URL = ("https://developer.download.nvidia.com/compute/cuda/redist/"
                  "cuda_cuobjdump/linux-x86_64/cuda_cuobjdump-linux-x86_64-13.0.85-archive.tar.xz")
CUOBJDUMP_SHA = "bd624dcb2089842add8f293efab1d21aa076c98b36d8dcb64347fe08fb03315d"
WAN_WHEELS = ("flash-attn", "wgpkernels", "sagegp")
TRELLIS_WHEELS = ("flash-attn", "cumesh", "o-voxel", "flex-gemm", "nvdiffrast")
GPU_TIMEOUT, STARTUP_TIMEOUT = 900, 240
# Names confirmed by SHA-pinned wheel fatbin inspection on PC2. Do not
# count an unrelated architecture-specific helper as proof of the needed op.
REQUIRED_OBJECTS = {
    "flash-attn": ("flash_attn_2_cuda.",),
    "cumesh": ("cumesh/_C.", "cumesh/_cubvh."),
    "flex-gemm": ("flex_gemm/kernels/cuda.",),
    "o-voxel": ("o_voxel/_C.",),
    "nvdiffrast": ("_nvdiffrast_c.",),
    "sageattention": ("sageattention/_fused.", "sageattention/_qattn_sm89."),
    "sagegp": ("sageattention/_fused.", "sageattention/_qattn_sm89.", "sagegp/sm89/cubins/split_sm89.fatbin"),
    "wgpkernels": ("wgpkernels/attn/libwgp_attn.so","wgpkernels/ops/libwgp_ops_v2.so",
                   "wgpkernels/fp8/libwgp_fp8.so","wgpkernels/int8/libwgp_int8.so"),
}


@lru_cache(maxsize=1)
def resource_contract_sha():
    return hashlib.sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest()


def gpu_profile(gpu=PRO):
    if gpu not in GPUS:
        raise ValueError("Only explicit single-card RTX-PRO-6000 or L40S")
    ada = gpu == ADA
    return {"gpu":gpu, "architecture":"8.9" if ada else "12.0",
            "sm":"sm89" if ada else "sm120", "capability":[8,9] if ada else [12,0],
            "nominal_vram_gib":48 if ada else 96,"resource_contract_sha256":resource_contract_sha(),
            "qualification":"unverified-sm89-candidate" if ada else "existing-sm120-profile"}


def assert_target(gpu, name, capability):
    p = gpu_profile(gpu)
    expected = "L40S" if gpu == ADA else "RTX PRO 6000"
    if expected not in name.upper() or list(capability) != p["capability"]:
        raise RuntimeError(f"Requested {gpu}/{p['sm']}, got {name}/{tuple(capability)}")
    return p


def assert_torch_device(torch, gpu, *, check_free=True):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one CUDA device")
    assert_target(gpu, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    if gpu == ADA and check_free:
        # Fresh 48 GiB card only; no fallback/offload on low free memory.
        free, total = torch.cuda.mem_get_info(0)
        if total < 40*(1<<30) or free < 39*(1<<30):
            raise RuntimeError("L40S admission: less than 39 GiB free on the fresh device")


def compatible_sass(arches, profile):
    """CUDA binary compatibility within a major CC, lower/equal minor only.

    An sm_80/86 cubin may execute on Ada; sm_90/120 or PTX alone is not our
    precompiled Ada acceptance. Architecture-specific dispatch is tested on GPU.
    """
    major, minor = profile["capability"]
    return sorted({arch for arch in arches if arch // 10 == major and arch % 10 <= minor})


def sass_arches(output):
    return sorted({int(x) for x in re.findall(r"\bsm_(\d{2,3})(?![0-9a-z])", output)})


def tool_install_commands(gpu):
    if gpu == PRO:
        return []
    gpu_profile(gpu)
    code = (
        "import hashlib,io,tarfile,urllib.request,pathlib;"
        f"raw=urllib.request.urlopen({CUOBJDUMP_URL!r},timeout=60).read();"
        f"assert hashlib.sha256(raw).hexdigest()=={CUOBJDUMP_SHA!r};"
        "t=tarfile.open(fileobj=io.BytesIO(raw),mode='r:xz');"
        "b=next(m for m in t.getmembers() if m.isfile() and m.name.endswith('/bin/cuobjdump'));"
        f"p=pathlib.Path({CUOBJDUMP!r});p.parent.mkdir(parents=True,exist_ok=True);"
        "p.write_bytes(t.extractfile(b).read());p.chmod(0o755)"
    )
    return ["python -c " + shlex.quote(code), CUOBJDUMP+" --version"]


def cache_env(gpu, namespace, *, root="/data/compile-cache"):
    """Additional image env only for Ada, retaining existing PRO image layers."""
    if gpu == PRO:
        return {}
    p = gpu_profile(gpu)
    if not re.fullmatch(r"[a-z0-9-]+", namespace):
        raise ValueError("Unsafe compile namespace")
    root=f"{root}/3d/{namespace}-torch210-cu130-{p['sm']}"
    return {"TORCH_CUDA_ARCH_LIST":p["architecture"],"TRITON_CACHE_DIR":root+"/triton",
            "CUDA_CACHE_PATH":root+"/cuda"}


def audit_native_wheels(gpu, packages, *, require_exact=()):
    """Actual installed .so/cubin fatbin evidence. No CUDA device or source rebuild.

    Each required distribution must contain compatible native SASS. Some packages
    contain separate per-architecture libraries and CPU-only helpers: inspect all,
    retain individual filenames, and do not infer that every model op works yet.
    """
    p = gpu_profile(gpu)
    if gpu == PRO:
        return {"profile":p,"status":"prior-sm120-route"}
    import torch
    flags = getattr(torch._C, "_cuda_getArchFlags", lambda: "")() or ""
    archs=sass_arches(flags)
    if not compatible_sass(archs,p):
        raise RuntimeError("Installed Torch has no compatible Ada SASS: "+str(flags))
    evidence={}
    for package in packages:
        dist=distribution(package)
        bins={}
        for member in dist.files or ():
            file=Path(dist.locate_file(member))
            if not (".so" in file.name or file.suffix in (".cubin",".fatbin")) or not file.is_file():
                continue
            proc=subprocess.run([CUOBJDUMP,"--list-elf",str(file)],capture_output=True,text=True,
                                errors="replace",timeout=90,check=False)
            found=sass_arches(proc.stdout)
            if found:
                bins[str(member)]=found
        for required in REQUIRED_OBJECTS.get(package,()):
            matches={a for filename,arches in bins.items() if required in filename.replace("\\","/") for a in arches}
            good=compatible_sass(matches,p)
            if not good or (package in ("sageattention","sagegp") and 89 not in good):
                raise RuntimeError(f"{package} missing compatible native object {required}: {matches}")
        flat={a for values in bins.values() for a in values}
        compatible=compatible_sass(flat,p)
        if not compatible or (package in require_exact and 89 not in compatible):
            raise RuntimeError(f"{package} {dist.version} lacks verifiable Ada SASS: {bins}")
        evidence[package]={"version":dist.version,"binaries":bins,"compatible":compatible}
    return {"profile":p,"status":"binary-compatible-candidate","torch_arch_flags":flags,"packages":evidence}


def require_profile(gate, gpu, required_packages=()):
    """Old receipts are usable only on the unchanged PRO path."""
    p=gpu_profile(gpu)
    if gate.get("gpu_profile",gpu_profile(PRO))!=p:
        raise RuntimeError("CPU gate chose a different GPU profile")
    if gpu == ADA:
        audit=gate.get("native_architecture_gate",{})
        if audit.get("profile")!=p or audit.get("status")!="binary-compatible-candidate" or not audit.get("packages"):
            raise RuntimeError("L40S requires an actual CPU fatbin audit, not an SM label")
        for package in required_packages:
            entry=audit["packages"].get(package,{})
            if not entry.get("binaries") or not compatible_sass(entry.get("compatible",[]),p):
                raise RuntimeError("CPU gate missing verified Ada binary evidence for "+package)


def no_parameter_offload(modules):
    for mod in modules:
        if any(t.device.type!="cuda" for t in mod.parameters()):
            raise RuntimeError("Unexpected nonresident model parameter; no fallback/offload allowed")



def forbid_runtime_extensions():
    from torch.utils import cpp_extension
    def refuse(*args, **kwargs):
        raise RuntimeError("Runtime C++/CUDA extension build forbidden on the Ada candidate; prepare matching wheel on CPU")
    cpp_extension.load = cpp_extension.load_inline = refuse


def attention_smoke(torch, gpu, *, flash=False, sage=False):
    if gpu == PRO:
        return None
    # A small real kernel gate before loading expensive model weights. Native
    # sparse/mesh operators are additionally exercised by the actual pipeline.
    q=torch.linspace(-1,1,1*128*2*64,device="cuda",dtype=torch.float32).reshape(1,128,2,64).bfloat16()
    v=(q.float().sin()+.2).bfloat16()
    a=torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2),q.transpose(1,2),v.transpose(1,2)).transpose(1,2)
    values={"bf16_sdpa":a}
    if flash:
        from flash_attn import flash_attn_func
        values["flash_attn"]=flash_attn_func(q,q,v,dropout_p=0.0,causal=False)
    if sage:
        from sageattention import sageattn
        values["sageattention"]=sageattn(q,q,v,tensor_layout="NHD",is_causal=False)
    torch.cuda.synchronize()
    errors={}
    for name,value in values.items():
        error=float((value.float()-a.float()).abs().max().item())
        if not torch.isfinite(value).all().item() or error > (.12 if name=="sageattention" else .05):
            raise RuntimeError("Native attention smoke failed: "+name)
        errors[name]=error
    return {"passed":True,"kernels":list(values),"max_abs_error":errors}


def host_memory(gpu, requested=None, *, default=32,cap=64):
    """Reservation and hard maximum are distinct; Modal bills max(request,actual)."""
    gpu_profile(gpu)
    request=(16 if gpu==ADA else default) if requested is None else requested
    if type(request) is not int or request not in (16,32) or not request<=cap:
        raise ValueError("Choose an explicit 16 or 32 GiB soft host RAM request")
    return request*1024, cap*1024


def host_memory_record(gpu,requested=None,*,default=32,cap=64):
    a,b=host_memory(gpu,requested,default=default,cap=cap)
    return {"request_mib":a,"hard_cap_mib":b,"proven_to_fit":False}


# Keep monitoring independent of torch/CUDA initialization and GPU allocators.
from contextvars import ContextVar
from functools import wraps
import json
import threading
import ctypes
_HOST = ContextVar("mesh_host_memory_sampler",default=None)


def _number(path):
    try:
        value=Path(path).read_text(encoding="ascii").strip()
        return int(value) if value.isdecimal() else None
    except OSError:
        return None


def _host_snapshot():
    base=Path("/sys/fs/cgroup")
    current=_number(base/"memory.current")
    kernel_peak=_number(base/"memory.peak")
    limit=_number(base/"memory.max")
    if current is None:
        current=_number(base/"memory/memory.usage_in_bytes")
        kernel_peak=_number(base/"memory/memory.max_usage_in_bytes")
        limit=_number(base/"memory/memory.limit_in_bytes")
    rss=hwm=None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):rss=int(line.split()[1])*1024
            elif line.startswith("VmHWM:"):hwm=int(line.split()[1])*1024
    except OSError:
        try:
            import psutil
            rss=psutil.Process().memory_info().rss
        except ImportError:
            pass
    return {"cgroup_current_bytes":current,"cgroup_kernel_peak_bytes":kernel_peak,
            "cgroup_limit_bytes":limit,"process_rss_bytes":rss,"process_kernel_hwm_bytes":hwm}


class DeviceMemorySampler:
    """NVML total used VRAM (including non-Torch native kernels).

    A single visible NVML device is required for unambiguous attribution.
    CPU-only containers and unavailable drivers are reported, not guessed.
    """
    class _Memory(ctypes.Structure):
        _fields_=[("total",ctypes.c_ulonglong),("free",ctypes.c_ulonglong),("used",ctypes.c_ulonglong)]

    def __init__(self):
        self.lib=None
        self.handle=ctypes.c_void_p()
        self.status="unavailable"
        self.initialized=False
        try:
            self.lib=ctypes.CDLL("libnvidia-ml.so.1")
            def check(code):
                if code:raise RuntimeError(f"NVML status {code}")
            check(self.lib.nvmlInit_v2())
            self.initialized=True
            n=ctypes.c_uint()
            check(self.lib.nvmlDeviceGetCount_v2(ctypes.byref(n)))
            if n.value!=1:
                raise RuntimeError(f"NVML visible device count={n.value}; cannot attribute to single worker GPU")
            check(self.lib.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(self.handle)))
            self.status="active"
        except (OSError,AttributeError,RuntimeError) as exc:
            self.status=f"unavailable: {exc}"
            self.close()

    def snapshot(self):
        if self.status!="active":return {}
        m=self._Memory()
        code=self.lib.nvmlDeviceGetMemoryInfo(self.handle,ctypes.byref(m))
        if code:
            self.status=f"sample_failed: NVML status {code}"
            return {}
        return {"nvml_device_used_bytes":int(m.used),"nvml_device_total_bytes":int(m.total)}

    def close(self):
        if self.initialized:
            self.lib.nvmlShutdown()
            self.initialized=False


class HostMemorySampler:
    def __init__(self):
        self.active="startup"
        self.peaks={}
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.thread=None
        self.device=DeviceMemorySampler()
    def sample(self):
        with self.lock:
            values={**_host_snapshot(),**self.device.snapshot()}
            row=self.peaks.setdefault(self.active,{})
            for key,value in values.items():
                if value is not None:
                    row[key]=max(row.get(key,0),value)
    def stage(self,name):
        self.sample()
        with self.lock:self.active=name
        self.sample()
    def __enter__(self):
        self.sample()
        def run():
            while not self.stop.wait(.2): self.sample()
        self.thread=threading.Thread(target=run,daemon=True)
        self.thread.start()
        self.token=_HOST.set(self)
        return self
    def __exit__(self,*args):
        self.stop.set()
        self.thread.join(timeout=2)
        self.sample()
        with self.lock:self.device.close()
        _HOST.reset(self.token)
    def report(self):
        # Kernel peaks are container-lifetime maxima; per-stage sampled current
        # and RSS are the appropriate measured stage-local metrics.
        with self.lock:
            overall={}
            for row in self.peaks.values():
                for k,v in row.items():overall[k]=max(overall.get(k,0),v)
            return {"interval_ms":200,"overall":overall,"sampled_stages":self.peaks,
                    "nvml_status":self.device.status,
                    "scope":"cgroup covers container; RSS only this process; kernel HWM lifetime, not stage-local; NVML device total used VRAM sampled separately from Torch allocator"}


def host_stage(name):
    monitor=_HOST.get()
    if monitor is not None:monitor.stage(name)


def measure_host_memory(fn):
    @wraps(fn)
    def measured(*args,**kwargs):
        mem=HostMemorySampler()
        try:
            with mem:
                result=fn(*args,**kwargs)
        finally:
            print("HOST_MEMORY",json.dumps(mem.report()),flush=True)
        result["host_memory"]=mem.report()
        return result
    return measured
