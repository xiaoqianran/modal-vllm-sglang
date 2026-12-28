"""Offline ordinary-subprocess phase probe contract; no GPU or network."""
import importlib
import subprocess
import sys

import pytest

mod=importlib.import_module("models.language-004-hy41-flash-basalt.source_phase_probe")

def test_native_phase_fixture_preserves_failure_and_stage():
    r=mod.run_native([sys.executable,"-c","print('[hy41-phase] fixture',flush=True);raise SystemExit(42)"],5)
    assert r["returncode"]==42 and not r["ready"] and not r["timeout"]
    assert r["tail"]==["[hy41-phase] fixture"]

def test_native_phase_ready_graceful_quit():
    r=mod.run_native([sys.executable,"-c","import sys;print('READY 8192 stop',flush=True);assert sys.stdin.readline().strip()=='QUIT'"],5)
    assert r["returncode"]==0 and r["ready"] and not r["timeout"]

def test_native_phase_timeout_reaps():
    r=mod.run_native([sys.executable,"-c","import time;print('[hy41-phase] stuck',flush=True);time.sleep(30)"],0.15)
    assert r["returncode"]!=0 and r["timeout"] and not r["ready"]
    assert '[hy41-phase] stuck' in r["tail"]

def test_gpu_requires_explicit_authorization(monkeypatch):
    monkeypatch.setattr(mod,"APPROVED",False)
    with pytest.raises(RuntimeError,match="not authorized"):
        mod.gpu_trace.local({})

def test_native_phase_args_match_existing_acceptance():
    p="/owned/Hy4.1-flash-NVFP4.basalt"
    args=mod.native_argv(p)
    assert args[1:4]==["--serve","--model",p]
    for key,val in {"--gpu":"0","--max-context":"8192","--kv":"fp16","--max-running":"1","--spec":"8","--suffix-draft":"0","--ple-io":"ram","--grammar":"on"}.items():
        assert args[args.index(key)+1]==val

@pytest.mark.parametrize("detail,serial",[(False,False),(True,False),(True,True)])
@pytest.mark.parametrize("returncode,ready",[(-11,False),(0,True)])
def test_gpu_trace_entrypoint_bounded_cpu_fixture(monkeypatch,tmp_path,returncode,ready,detail,serial):
    from unittest.mock import Mock
    (tmp_path/mod.PACK).write_bytes(b"x")
    monkeypatch.setattr(mod,"APPROVED",True)
    monkeypatch.setattr(mod,"DETAIL",detail)
    monkeypatch.setattr(mod,"SERIAL",serial)
    monkeypatch.setattr(mod,"PACK_SIZE",1)
    monkeypatch.setattr(mod,"verify_cache",lambda *a,**kw:({"model":tmp_path},mod.FINGERPRINT))
    def fake_shell(*a,**kw):
        if a[0]=="sha256sum":return "fixture-sha basalt"
        assert a[0]=="nvidia-smi"
        return "PRO 6000, 97887 MiB, 620.70.10, 12.0"
    monkeypatch.setattr(mod,"shell",fake_shell)
    run=Mock(return_value={"returncode":returncode,"ready":ready,"timeout":False,"tail":["[hy41-phase] fixture"]})
    monkeypatch.setattr(mod,"run_native",run)
    prior={"source_commit":mod.PIN,"sha256":mod.PACK_SHA,"fingerprint":mod.FINGERPRINT,"fixture_passed":True,"binary_sha":"fixture-sha","detail":detail,"serial":serial,"serial_fixture":{"returncode":0,"timeout":False}}
    result=mod.gpu_trace.local(prior)
    assert result["returncode"]==returncode and result["ready"] is ready
    run.assert_called_once()
    args,kwargs=run.call_args
    assert args[1]==70 and args[0]==mod.native_argv(tmp_path/mod.PACK)
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"]=="0"
