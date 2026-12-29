"""Remote CPU-only, real Linux pipe handshake and wheel/cache preflight."""
import json
import sys
import time


def prep_snapshot():
    from runtime.serving.lumine_snapshot_gate import StartupGate
    from runtime.serving.lumine_stage5_cpu import prep
    import inspect
    from runtime.serving.lumine_snapshot_candidate import SnapshotSash
    result=json.loads(prep())
    assert inspect.isclass(SnapshotSash)
    script="from runtime.serving.lumine_snapshot_gate import child_wait; child_wait({'pristine': True, 'fixture': True})"
    gate=StartupGate([sys.executable,"-c",script],timeout=5)
    try:
        assert gate.receipt=={"pristine":True,"fixture":True}
        assert gate.process.poll() is None
        gate.release()
        assert gate.process.wait(timeout=5)==0
    finally:
        gate.close()
    negative=False
    try:
        StartupGate([sys.executable,"-c","from runtime.serving.lumine_snapshot_gate import child_wait; child_wait({'pristine': False})"],timeout=5)
    except RuntimeError:
        negative=True
    assert negative
    timed=False
    started=time.monotonic()
    try:
        StartupGate([sys.executable,"-c","import time; time.sleep(10)"],timeout=0.5)
    except TimeoutError:
        timed=True
    assert timed and time.monotonic()-started<5
    result.update(pipe_gate_valid=True,pipe_gate_negative=True,pipe_gate_timeout=True,
                  snapshot_raw_class=True,gpu_snapshot_registration="local verified separately")
    return json.dumps(result)
