"""CPU-only cache contract tests; no Modal or CUDA allocation."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import sys
import pytest

HERE = Path(__file__).resolve().parents[1] / "models" / "3d-001-wangp-pixal3d"
sys.path.insert(0, str(HERE))
import supra_speedups as optim


class Tensor:
    """Small exact integer numerical tensor fixture for the adapter contract."""
    def __init__(self, values, shape, *, device_type="cpu", version=0):
        self.values = tuple(values)
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = "bf16"
        self.device = SimpleNamespace(type=device_type)
        self.version = version

    @property
    def _version(self):
        if self.version is None:
            raise RuntimeError("Inference tensor has no version")
        return self.version

    def data_ptr(self): return id(self.values)
    def stride(self): return (1,) * self.ndim
    def storage_offset(self): return 0
    def untyped_storage(self):
        return SimpleNamespace(data_ptr=self.data_ptr, nbytes=lambda: 2 * len(self.values))
    def __len__(self): return self.shape[0]


class FakeTorch:
    bfloat16 = "bf16"
    grad = False
    autocast = False
    def is_grad_enabled(self): return self.grad
    def is_inference_mode_enabled(self): return True
    def is_autocast_enabled(self, device): return self.autocast
    def get_autocast_dtype(self, device): return self.bfloat16


def fixture(device="cpu"):
    class Block:
        training = False
        def __init__(self, weight):
            self.weight = Tensor([weight], (1,), device_type=device)
            self.calls = 0
        def parameters(self): return iter([self.weight])
        def buffers(self): return iter(())
        def observation_kv(self, o, mod_o, rope_o):
            self.calls += 1
            w = self.weight.values[0]
            k = [v*w + mod_o.values[0] + r for v,r in zip(o.values,rope_o.values)]
            v = [x*w - mod_o.values[0] for x in o.values]
            # All tensors in a sample must compare equal devices.
            a = Tensor(k,(1,2,1,2),device_type=device)
            b = Tensor(v,(1,2,1,2),device_type=device)
            a.device = b.device = o.device
            return a,b

    class Model:
        training = False
        def __init__(self): self.blocks = [Block(2),Block(3),Block(4)]

    def sample(model, noise, shape, prepared, steps=5, callback=None):
        x = noise
        args = tuple(prepared[k] for k in ("o","mod_o","rope_o"))
        for step in range(steps):
            for block in model.blocks:
                k,v = block.observation_kv(*args)
                x = 2*x + sum(k.values) - sum(v.values)
            if callback: callback(step, model, prepared)
        return x

    prepared = dict(
        o=Tensor([1,2,3,4],(2,2),device_type=device),
        mod_o=Tensor([5],(1,1),device_type=device),
        rope_o=Tensor([0,-1,0,1],(2,2),device_type=device),
    )
    return SimpleNamespace(Block=Block,sample=sample), Model(), prepared, FakeTorch()


def adapter(module, receipt, torch, *, max_bytes=4096, memory_info=lambda _: (128*optim.GIB,128*optim.GIB)):
    return optim._install(module,receipt,torch,memory_info,max_bytes=max_bytes,
                          reserve=optim.RESERVE_BYTES,fraction=0.25,cpu_test=True)


def test_numerical_equivalence_lifecycle_and_counts():
    module, model, condition, torch = fixture()
    expected=module.sample(model,7,None,condition,steps=25)
    assert sum(b.calls for b in model.blocks)==75
    for b in model.blocks: b.calls=0
    ref=module.sample, module.Block.observation_kv
    receipt={}
    with adapter(module,receipt,torch):
        assert module.sample(model,7,None,condition,steps=25)==expected
        assert module.sample(model,7,None,condition,steps=25)==expected
    assert (module.sample,module.Block.observation_kv)==ref
    assert sum(b.calls for b in model.blocks)==6
    for stats in receipt["supra_static_kv"]:
        assert stats["hits"]==72 and stats["misses"]==3
        assert stats["peak_bytes"]==48 and stats["bytes"]==0


def test_budget_bounded_and_no_quality_change():
    m, model, p, t=fixture()
    expected=m.sample(model,1,None,p,steps=4)
    receipt={}
    with adapter(m,receipt,t,max_bytes=16):
        assert m.sample(model,1,None,p,steps=4)==expected
    stats=receipt["supra_static_kv"][0]
    assert stats["peak_bytes"]==16 and stats["hits"]==3
    assert stats["budget_skips"]==8 and stats["bytes"]==0


def test_condition_version_mutation_invalidates_whole_scope():
    def change(step,model,p):
        if step==0:
            o=p["o"]; o.values=tuple(v+1 for v in o.values); o.version+=1
    m, model, p, t=fixture()
    expected=m.sample(model,1,None,p,steps=4,callback=change)
    m, model, p, t=fixture()
    receipt={}
    with adapter(m,receipt,t):
        assert m.sample(model,1,None,p,steps=4,callback=change)==expected
    stats=receipt["supra_static_kv"][0]
    assert stats["invalidations"]>0 and stats["hits"]==0
    assert stats["bytes"]==0


@pytest.mark.parametrize("kind",["version","storage","identity","dtype","device","autocast"])
def test_weights_or_execution_change_invalidates_block(kind):
    def change(step,model,p):
        if step!=0: return
        w=model.blocks[0].weight
        if kind=="version": w.version+=1
        elif kind=="storage": w.values=(w.values[0]+1,)
        elif kind=="identity": model.blocks[0].weight=Tensor([9],(1,))
        elif kind=="dtype": w.dtype="fp32"
        elif kind=="device": w.device=SimpleNamespace(type="other")
        else: t.autocast=True
    m,model,p,t=fixture()
    expected=m.sample(model,1,None,p,steps=4,callback=change)
    m,model,p,t=fixture()
    receipt={}
    with adapter(m,receipt,t):
        assert m.sample(model,1,None,p,steps=4,callback=change)==expected
    stats=receipt["supra_static_kv"][0]
    assert stats["invalidations"]>=1
    assert stats["bypasses"]>=2
    assert stats["bytes"]==0


def test_versionless_weight_fails_closed_but_pinned_inference_inputs_work():
    m,model,p,t=fixture()
    model.blocks[0].weight.version=None
    for tensor in p.values(): tensor.version=None
    expected=m.sample(model,1,None,p,steps=4)
    r={}
    with adapter(m,r,t):
        assert m.sample(model,1,None,p,steps=4)==expected
    s=r["supra_static_kv"][0]
    assert s["hits"]==6 and s["bypasses"]==3
    assert s["inference_input_versions_unavailable"]==3
    assert s["weight_version_unavailable"]==1
    assert s["result_guard_failed"]==0


def test_gpu_budget_math_no_cuda_fixture():
    m,model,p,t=fixture("cuda")
    r={}
    # Only 20 GiB free: leave 16 GiB, budget min(8,5,4)=4 GiB.
    with adapter(m,r,t,max_bytes=optim.MAX_CACHE_BYTES,memory_info=lambda _:(20*optim.GIB,96*optim.GIB)):
        m.sample(model,1,None,p,steps=5)
    assert r["supra_static_kv"][0]["budget_bytes"]==4*optim.GIB
    assert r["supra_static_kv"][0]["hits"]==12



def test_memory_pressure_clears_scope_and_preserves_numbers():
    m,model,p,t=fixture("cuda")
    expected=m.sample(model,1,None,p,steps=20)
    r={}; checks=[]
    def free(_):
        checks.append(1)
        # Start budget, first periodic check, three admissions, then
        # a lower free-memory observation evicts cached tensors.
        return ((64 if len(checks)<=5 else 8)*optim.GIB,96*optim.GIB)
    with adapter(m,r,t,max_bytes=optim.MAX_CACHE_BYTES,memory_info=free):
        assert m.sample(model,1,None,p,steps=20)==expected
    stats=r["supra_static_kv"][0]
    assert stats["headroom_evictions"]==1
    assert stats["bypasses"]>0 and stats["bytes"]==0

def test_training_or_grad_enabled_remains_native():
    m,model,p,t=fixture(); r={}; t.grad=True
    with adapter(m,r,t):
        m.sample(model,1,None,p)
    assert sum(b.calls for b in model.blocks)==15
    assert r["supra_static_kv"][0]["reason"]=="training-or-grad-enabled"

def test_exception_restores_and_frees():
    m,model,p,t=fixture(); r={}
    original=m.sample,m.Block.observation_kv
    def abort(*_): raise RuntimeError("abort")
    with pytest.raises(RuntimeError,match="abort"):
        with adapter(m,r,t):
            m.sample(model,1,None,p,callback=abort)
    assert (m.sample,m.Block.observation_kv)==original
    assert r["supra_static_kv"][0]["bytes"]==0


def test_pinned_source_guard(tmp_path,monkeypatch):
    root=tmp_path; expected={}
    for name in optim.SOURCE_HASHES:
        file=root/name; file.parent.mkdir(parents=True,exist_ok=True)
        file.write_bytes(b"# reviewed\n")
        expected[name]=hashlib.sha256(file.read_bytes()).hexdigest()
    monkeypatch.setattr(optim,"SOURCE_HASHES",expected)
    m=SimpleNamespace(__file__=root/"models/supratex/completion.py")
    optim._verify_source(m)
    (root/"shared/attention_kit.py").write_text("different")
    with pytest.raises(RuntimeError,match="Unreviewed"):
        optim._verify_source(m)


def test_real_torch_cpu_bfloat16_numerical_if_installed():
    torch=pytest.importorskip("torch")
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=torch.nn.Parameter(torch.tensor([[1,2],[3,4]],dtype=torch.bfloat16))
            self.calls=0
        def observation_kv(self,o,mod_o,rope_o):
            self.calls+=1
            k=((o @ self.weight)+mod_o+rope_o).reshape(1,o.shape[0],1,-1)
            v=((o @ self.weight)-mod_o).reshape_as(k)
            return k,v
    def sample(model,noise,shape,prepared,steps=25):
        x=noise
        for _ in range(steps):
            k,v=model.observation_kv(prepared["o"],prepared["mod_o"],prepared["rope_o"])
            x=x+(k.float()-v.float()).sum()/100
        return x
    m=SimpleNamespace(Block=Block,sample=sample)
    b=Block().eval(); r={}
    with torch.inference_mode():
        p=dict(o=torch.tensor([[1,2],[3,4]],dtype=torch.bfloat16),
               mod_o=torch.tensor([[2,3]],dtype=torch.bfloat16),
               rope_o=torch.tensor([[0,1],[1,0]],dtype=torch.bfloat16))
        noise=torch.tensor(2.0)
        expected=m.sample(b,noise,None,p)
        b.calls=0
        with adapter(m,r,torch):
            actual=m.sample(b,noise,None,p)
        assert torch.equal(expected,actual)
        assert b.calls==1
    assert r["supra_static_kv"][0]["hits"]==24
    assert str(b.weight.device)=="cpu"

def test_worker_thread_gets_independent_native_sample_scope():
    from concurrent.futures import ThreadPoolExecutor
    m,model,p,t=fixture(); r={}
    with adapter(m,r,t):
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(m.sample,model,1,None,p).result()
            worker.submit(m.sample,model,1,None,p).result()
    assert len(r["supra_static_kv"])==2
    assert all(x["hits"]==12 and x["misses"]==3 and x["bytes"]==0
               for x in r["supra_static_kv"])


def test_preflight_flag_and_source_match():
    optim.validate_preflight({},False)
    with pytest.raises(RuntimeError,match="flag mismatch"):
        optim.validate_preflight({},True)
    enabled={"supra_static_kv_enabled":True}
    with pytest.raises(RuntimeError,match="source mismatch"):
        optim.validate_preflight(enabled,True)
    enabled["supra_static_kv_source"]=dict(optim.SOURCE_HASHES)
    optim.validate_preflight(enabled,True)
    with pytest.raises(RuntimeError,match="flag mismatch"):
        optim.validate_preflight(enabled,False)

@pytest.mark.parametrize("reason", ["weight_signature_unavailable", "result_guard_failed", "weights_changed_during_projection"])
def test_disabled_block_receipt_explains_first_rejection(reason):
    m, model, p, t = fixture()
    block = model.blocks[0]
    if reason == "weight_signature_unavailable":
        def unavailable():
            raise RuntimeError("signature unavailable")
        block.weight.data_ptr = unavailable
    else:
        original = m.Block.observation_kv
        def changed(self, *args):
            result = original(self, *args)
            if self is block:
                if reason == "result_guard_failed":
                    result[0].dtype = "fp16"
                else:
                    self.weight.version += 1
            return result
        m.Block.observation_kv = changed
    expected = m.sample(model, 1, None, p, steps=4)
    receipt = {}
    with adapter(m, receipt, t):
        assert m.sample(model, 1, None, p, steps=4) == expected
    stats = receipt["supra_static_kv"][0]
    assert stats[reason] == 1
    assert stats["bypasses"] == 3 and stats["hits"] == 6
    assert stats["bytes"] == 0
