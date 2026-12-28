"""One-shot Hy4.1 startup trace. CPU by default; never starts HTTP or runs inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile

ENGINE = "/opt/basalt/bin/basalt"
BINARY_SHA = "9f9684be887c93c20216d123ba69517a69df90022d5011f90362ba350ec30cf4"
PACK = "Hy4.1-flash-NVFP4.basalt"
CACHE = "/inference/models/030-hy41-flash-basalt/downloads/jesdga/Hy4.1-flash-Basalt/1386b3f246767544392aa8f3c6ee0312dfd8689a/model"
STAGES = ("basalt::kernels::wait_abort_try_init", "basalt::program::cli::prepare_model_process",
          "run_session_model", "basalt::model::ModelAdapter::start", "basalt::core::Loader::prepare")
GUARD = "basalt::models::hy4flash::Hy4Model::plan"
DEBUGGER = "/usr/local/cuda/bin/cuda-gdb"

def debug(binary, args, stages=STAGES, guard=GUARD):
    # A missing guard or symbol is an error before 'run', never permission to load weights.
    cmds = ["set pagination off", "set confirm off", "set breakpoint pending off",
            "set auto-load off", "set debuginfod enabled off", "set disable-randomization off",
            "set print frame-arguments none", "set $faults = 0"]
    for symbol in stages:
        cmds += [f"tbreak {symbol}", "commands", "silent", f'echo HY41_STAGE {symbol}\\n', "continue", "end"]
    cmds += [f"tbreak {guard}", "commands", "silent", "echo HY41_GUARD_BEFORE_PLAN\\n", "quit 0", "end",
             "handle SIGSEGV SIGBUS SIGILL SIGABRT stop print pass",
             "catch signal SIGSEGV SIGBUS SIGILL SIGABRT", "commands", "silent", "set $faults = $faults + 1",
             'printf "HY41_SIGNAL pc=%p hit=%d\\n", $pc, $faults', "info symbol $pc", "x/i $pc", "bt 10",
             "if $faults >= 4", "echo HY41_TRACE_BOUND\\n", "quit 74", "end", "continue", "end", "run",
             "if !$_isvoid($_exitsignal)", 'printf "HY41_TERMINAL_SIGNAL %d\\n", $_exitsignal', "quit 73", "end",
             "if !$_isvoid($_exitcode)", 'printf "HY41_EXIT %d\\n", $_exitcode', "quit 72", "end", "quit 71"]
    with tempfile.TemporaryDirectory() as td:
        script = Path(td, "startup.gdb")
        script.write_text("\n".join(cmds) + "\n")
        p = subprocess.Popen([DEBUGGER, "-nx", "-q", "-batch", "-x", str(script), "--args", binary, *args],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors="replace", start_new_session=True, cwd="/opt/basalt")
        try:
            out, _ = p.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, _ = p.communicate()
            return {"result": "timeout", "log": out[-12000:]}
    code = p.returncode
    result = ("guard" if code == 0 and "HY41_GUARD_BEFORE_PLAN\n" in out else
              "signal" if code == 73 and "HY41_SIGNAL pc=" in out and "HY41_TERMINAL_SIGNAL " in out else
              "exit" if code == 72 and "HY41_EXIT " in out else
              "signal_limit" if code == 74 and "HY41_TRACE_BOUND" in out else "debugger_error")
    return {"result": result, "debugger_status": code, "log": out[-12000:]}

def run_probe(gpu):
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with open(ENGINE, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != BINARY_SHA:
            raise RuntimeError("Trace requires the CPU-verified CUDA 13.0.2 Basalt binary")
    if gpu:
        p = Path("/checked", PACK).resolve(strict=True)
        if p.stat().st_size != 158758767345:
            raise RuntimeError("Wrong pack in the verified read-only cache")
        return debug(ENGINE, ["--serve", "--model", str(p), "--kv", "fp16", "--max-context", "8192", "--spec", "8",
                              "--suffix-draft", "0", "--ple-io", "ram", "--max-running", "1", "--gpu", "0", "--grammar", "on"])
    if list(Path("/dev").glob("nvidia[0-9]*")):
        raise RuntimeError("The fixture must run without a GPU")
    native = debug(ENGINE, ["--version"])
    if native["result"] != "exit" or "HY41_EXIT 0" not in native["log"] or "45e8a619fe" not in native["log"]:
        raise RuntimeError(native)
    with tempfile.TemporaryDirectory() as td:
        src, exe = Path(td, "fixture.cpp"), Path(td, "fixture")
        src.write_text('#include <csignal>\n#include <cstdio>\n'
                       'void setup(){}\nvoid guard(){puts("PAST_GUARD");}\n'
                       'int main(int n,char**v){setup(); if(n==3) std::signal(SIGABRT, +[](int){});'
                       'if(n>=2) std::raise(SIGABRT); guard(); return 0;}\n')
        subprocess.run(["g++", "-O0", "-o", str(exe), str(src)], check=True, timeout=12)
        ok, fail, handled = [debug(str(exe), args, ("setup",), "guard")
                             for args in ([], ["signal"], ["handled", "signal"])]
        missing = debug(str(exe), [], ("setup",), "missing_required_guard")
        if (ok["result"] != "guard" or fail["result"] != "signal" or "HY41_STAGE setup" not in fail["log"]
                or "HY41_TERMINAL_SIGNAL 6" not in fail["log"] or handled["result"] != "guard"
                or "HY41_SIGNAL pc=" not in handled["log"] or missing["result"] != "debugger_error"
                or any("PAST_GUARD" in x["log"] for x in (ok, fail, handled, missing))):
            raise RuntimeError((ok, fail, handled, missing))
        return {"native": native, "guard_fixture": ok, "signal_fixture": fail, "handled_fixture": handled,
                "missing_guard_fixture": missing}

def main():
    import modal
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-id", required=True, help="Retained image that contains the verified binary")
    parser.add_argument("--approved-gpu-trace", action="store_true", help="Requires separate one-run approval")
    args = parser.parse_args()
    gpu = args.approved_gpu_trace
    mounts = {"/checked": modal.Volume.from_name("model-store", create_if_missing=False, version=2)
              .with_mount_options(read_only=True, sub_path=CACHE)} if gpu else {}
    app = modal.App("hy41-native-trace-" + ("gpu" if gpu else "cpu"))
    probe = app.function(image=modal.Image.from_id(args.image_id), serialized=True, volumes=mounts,
                         gpu="RTX-PRO-6000" if gpu else None, cpu=8 if gpu else 2,
                         memory=131072 if gpu else 2048, timeout=90, startup_timeout=60,
                         min_containers=0, max_containers=1, retries=0, single_use_containers=True,
                         scaledown_window=2)(run_probe)
    with app.run():
        print(json.dumps(probe.remote(gpu), ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
