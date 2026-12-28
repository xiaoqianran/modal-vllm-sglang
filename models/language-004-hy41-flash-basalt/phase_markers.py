"""Add deterministic ordinary stderr phase markers to pinned Basalt, no external debugger."""
from pathlib import Path
import sys

ROOT=Path(sys.argv[1])
def edit(rel, changes):
    p=ROOT/rel
    text=p.read_text(encoding="utf8")
    if "#include <cstdio>" not in text:
        text="#include <cstdio>\n"+text
    for old,new in changes:
        if text.count(old)!=1:
            raise RuntimeError(f"{rel}: expected one exact source anchor {old[:100]!r}, got {text.count(old)}")
        text=text.replace(old,new,1)
    p.write_text(text,encoding="utf8")

def m(phase,indent="    "):
    return f'{indent}std::fprintf(stderr, "[hy41-phase] {phase}\\n"); std::fflush(stderr);\n'
def before(code,phase,indent="    "): return (code,m(phase,indent)+code)
def after(code,phase,indent="    "): return (code,code+"\n"+m(phase,indent).rstrip())
edit("src/program/cli/gpu.cpp",[
    ('        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, (int) d) != cudaSuccess || integrated == 0) {',
     m("gpu.attr.begin","        ")+'        const cudaError_t attr_rc = cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, (int) d);\n        std::fprintf(stderr, "[hy41-phase] gpu.attr.end rc=%d integrated=%d\\n", (int) attr_rc, integrated); std::fflush(stderr);\n        if (attr_rc != cudaSuccess || integrated == 0) {'),
    before("    const size_t stack_bytes = adapter != nullptr ? adapter->kernel_stack_limit_bytes() : 0;","gpu.stack_limit.begin"),
    before("    const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;","gpu.get_device.begin"),
    after("    const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;","gpu.get_device.end"),
    ('        if (cudaSetDevice(c.device) != cudaSuccess) {',
     m("gpu.set_device.begin","        ")+'        const cudaError_t set_rc = cudaSetDevice(c.device);\n        std::fprintf(stderr, "[hy41-phase] gpu.set_device.end rc=%d\\n", (int) set_rc); std::fflush(stderr);\n        if (set_rc != cudaSuccess) {'),
    ('        (void) basalt::kernels::wait_abort_try_init();',
     m("gpu.wait_abort.begin","        ")+'        const bool abort_ready = basalt::kernels::wait_abort_try_init();\n        std::fprintf(stderr, "[hy41-phase] gpu.wait_abort.end ok=%d\\n", (int) abort_ready); std::fflush(stderr);'),
    before("    if (have_prev) (void) cudaSetDevice(prev);","gpu.restore.begin"),
    after("    if (have_prev) (void) cudaSetDevice(prev);","gpu.restore.end"),
])
edit("src/kernels/cuda/wait_abort.cu",[
    before("    if (const cudaError_t e = cudaGetDevice(&dev); e != cudaSuccess) {","abort.get_device.begin"),
    before("    if (dev < 0 || dev >= kAbortDevs) {","abort.get_device.end"),
    before("    std::lock_guard<std::mutex> lock(g_abort_mu);","abort.mutex.begin"),
    after("    std::lock_guard<std::mutex> lock(g_abort_mu);","abort.mutex.end"),
    before("    if (cudaGetDeviceCount(&count) != cudaSuccess) {","abort.count.begin"),
    before("    if (g_abort_shared == nullptr && count > 1) {","abort.count.end"),
    ('    if (const cudaError_t e = cudaHostAlloc(&p, 64, cudaHostAllocMapped); e != cudaSuccess) {',
     m("abort.host_alloc.begin")+'    const cudaError_t host_rc = cudaHostAlloc(&p, 64, cudaHostAllocMapped);\n    std::fprintf(stderr, "[hy41-phase] abort.host_alloc.end rc=%d\\n", (int) host_rc); std::fflush(stderr);\n    if (const cudaError_t e = host_rc; e != cudaSuccess) {'),
    before("    *(volatile unsigned long long*) p = 0;\n    void* d = nullptr;","abort.host_write.begin"),
    after("    *(volatile unsigned long long*) p = 0;\n    void* d = nullptr;","abort.host_write.end"),
    ('    if (const cudaError_t e = cudaHostGetDevicePointer(&d, p, 0); e != cudaSuccess) {',
     m("abort.device_alias.begin")+'    const cudaError_t alias_rc = cudaHostGetDevicePointer(&d, p, 0);\n    std::fprintf(stderr, "[hy41-phase] abort.device_alias.end rc=%d\\n", (int) alias_rc); std::fflush(stderr);\n    if (const cudaError_t e = alias_rc; e != cudaSuccess) {'),
])
edit("src/program/cli/startup.cpp",[
    before("    if (o.serve) basalt::platform::start_memory_watchdog(basalt::platform::load_ram_floor(basalt::platform::ram_reserve()));","watchdog.start.begin"),
    after("    if (o.serve) basalt::platform::start_memory_watchdog(basalt::platform::load_ram_floor(basalt::platform::ram_reserve()));","watchdog.start.end"),
    after("    if (o.serve) basalt::platform::set_stdio_binary();","watchdog.stdio.end"),
])
edit("src/program/generate/configure.cpp",[
    after("    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;","driver.select.end"),
    after("    if (const auto code = cli::prepare_model_process(common)) return *code;","driver.prepare.end"),
    before("    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;","driver.adapter.begin"),
    before("    return run_session_model(common, *adapter);","driver.session.begin"),
])
edit("src/program/generate/adapter.cpp",[
    before("    const basalt::model::ModelAdapter* adapter = &model_adapter;","session.begin"),
    before("        const basalt::GgufFile model_gguf(o.native_shards.front());","session.gguf.begin","        "),
    after("        const basalt::GgufFile model_gguf(o.native_shards.front());","session.gguf.end","        "),
    after("        std::string err = adapter->validate(model_gguf);","session.validate.end","        "),
    after("        const basalt::model::ModelDesc desc = adapter->describe(model_gguf);","session.describe.end","        "),
    before("        const basalt::model::Result r = adapter->start(lreq, started);","session.start.begin","        "),
])
edit("src/model/start.cpp",[
    before("    std::unique_ptr<LoadedModel> m = make_model();","model.make.begin"),
    after("    std::unique_ptr<LoadedModel> m = make_model();","model.make.end"),
    before("    core::Loader loader;","model.loader.construct.begin"),
    after("    core::Loader loader;","model.loader.construct.end"),
    before("    if (!loader.prepare({-1}, err)) return {Status::Error, std::string(arch()) + \": \" + err};","model.loader.prepare.begin"),
    after("    if (!loader.prepare({-1}, err)) return {Status::Error, std::string(arch()) + \": \" + err};","model.loader.prepare.end"),
    before("    if (Result r = m->plan(req, reads, sessions); !r.ok()) return r;","model.plan.begin"),
    after("    if (Result r = m->plan(req, reads, sessions); !r.ok()) return r;","model.plan.end"),
    before("    if (!core::place_start(loader, reads, err)) return {Status::Error, std::string(arch()) + \": reading the model failed: \" + err};","model.place.begin"),
    after("    if (!core::place_start(loader, reads, err)) return {Status::Error, std::string(arch()) + \": reading the model failed: \" + err};","model.place.end"),
])
edit("src/core/loader.cpp",[
    ('        if (cudaSetDevice(d) != cudaSuccess || cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess ||\n            cudaEventCreateWithFlags(&s.ev[0], cudaEventDisableTiming) != cudaSuccess ||\n            cudaEventCreateWithFlags(&s.ev[1], cudaEventDisableTiming) != cudaSuccess) {',
     m("loader.stream.device.begin","        ")+'        cudaError_t trace_rc = cudaSetDevice(d);\n        std::fprintf(stderr, "[hy41-phase] loader.stream.device.end worker=%d rc=%d\\n", wi, (int) trace_rc); std::fflush(stderr);\n        if (trace_rc == cudaSuccess) {\n'+m("loader.stream.create.begin","            ")+'            trace_rc = cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking);\n            std::fprintf(stderr, "[hy41-phase] loader.stream.create.end rc=%d\\n", (int) trace_rc); std::fflush(stderr);\n        }\n        if (trace_rc == cudaSuccess) {\n'+m("loader.event0.begin","            ")+'            trace_rc = cudaEventCreateWithFlags(&s.ev[0], cudaEventDisableTiming);\n            std::fprintf(stderr, "[hy41-phase] loader.event0.end rc=%d\\n", (int) trace_rc); std::fflush(stderr);\n        }\n        if (trace_rc == cudaSuccess) {\n'+m("loader.event1.begin","            ")+'            trace_rc = cudaEventCreateWithFlags(&s.ev[1], cudaEventDisableTiming);\n            std::fprintf(stderr, "[hy41-phase] loader.event1.end rc=%d\\n", (int) trace_rc); std::fflush(stderr);\n        }\n        if (trace_rc != cudaSuccess) {'),
])
edit("src/models/hy4flash/model.cpp",[
    before("    if (!open_pack(path, pack_, err)) return {model::Status::Error, \"hy4flash: \" + err};","hy4.pack.begin"),
    after("    if (!open_pack(path, pack_, err)) return {model::Status::Error, \"hy4flash: \" + err};","hy4.pack.end"),
    before("    fd_ = platform::open_fd_utf8(path);","hy4.experts_validated"),
    before("    const bool split_ok = split_open(req.gpus, err);","hy4.split.begin"),
    after("    const bool split_ok = split_open(req.gpus, err);","hy4.split.end"),
    before("    uint64_t dense = 0;\n    for (const auto& [name, t] : pack_.tensors) {","hy4.dense.begin"),
    before("    spec_ = req.spec;\n    if (req.draft)","hy4.dense.end"),
    before("    // [vision] the image encoder staged before the context and the tier are sized: it holds no VRAM afterwards","hy4.dfly.end"),
    before("    if (pack_.engram.present) {\n        engram_ = std::make_unique<ngram::PleReader>();","hy4.engram.begin"),
    before("    // the context: refused when its caches would take more than half of what the weights leave; with a split, per card, and","hy4.engram.end"),
])
