"""Second ordinary-stderr phase refinement on the first instrumented source."""
from pathlib import Path
import sys
ROOT=Path(sys.argv[1])
def edit(rel, changes):
    p=ROOT/rel
    text=p.read_text(encoding="utf8")
    if "#include <cstdio>" not in text:text="#include <cstdio>\n"+text
    for old,new in changes:
        if text.count(old)!=1:raise RuntimeError(f"{rel}: {text.count(old)} matches for {old[:100]!r}")
        text=text.replace(old,new,1)
    p.write_text(text,encoding="utf8")
def m(phase,indent="    "):
    return f'{indent}std::fprintf(stderr, "[hy41-detail] {phase}\\n"); std::fflush(stderr);\n'
old='''    const basalt::model::ModelAdapter* adapter = &model_adapter;
    basalt::core::ModelFile model_file;
    {
        std::string merr;
        if (!model_file.open(o.model, merr, true) || !model_file.load_meta(merr) || !model_file.register_gguf_view(merr))
            return fatal_start_error("--model: " + merr);
    }'''
new='''    const basalt::model::ModelAdapter* adapter = &model_adapter;
'''+m("session.construct.begin")+'''    basalt::core::ModelFile model_file;
'''+m("session.construct.end")+'''    {
        std::string merr;
'''+m("session.open.begin","        ")+'''        const bool opened = model_file.open(o.model, merr, true);
        std::fprintf(stderr, "[hy41-detail] session.open.end ok=%d\\n", (int)opened); std::fflush(stderr);
        if (!opened) return fatal_start_error("--model: " + merr);
'''+m("session.meta.begin","        ")+'''        const bool meta = model_file.load_meta(merr);
        std::fprintf(stderr, "[hy41-detail] session.meta.end ok=%d\\n", (int)meta); std::fflush(stderr);
        if (!meta) return fatal_start_error("--model: " + merr);
'''+m("session.gguf_view.begin","        ")+'''        const bool view = model_file.register_gguf_view(merr);
        std::fprintf(stderr, "[hy41-detail] session.gguf_view.end ok=%d\\n", (int)view); std::fflush(stderr);
        if (!view) return fatal_start_error("--model: " + merr);
    }'''
edit("src/program/generate/adapter.cpp",[(old,new)])
edit("src/platform/memory_available.cpp",[
    ("    bool leaf = false;\n\n    void limited_by","    bool leaf = false;\n    bool trace_first = false;\n\n    void limited_by"),
    ("    std::ifstream info(meminfo);\n    std::string line;","    if (sample && sample->trace_first) { "+m("watchdog.meminfo.begin","").strip()+" }\n    std::ifstream info(meminfo);\n    std::string line;"),
    ("    if (bytes == 0) return false;\n    const uint64_t arc =","    if (sample && sample->trace_first) { "+m("watchdog.meminfo.end","").strip()+" }\n    if (bytes == 0) return false;\n    const uint64_t arc ="),
    ("    const std::filesystem::path root(cgroup_root);","    if (sample && sample->trace_first) { "+m("watchdog.cgroup.begin","").strip()+" }\n    const std::filesystem::path root(cgroup_root);"),
    ("    m.available = bytes;\n    m.pinnable =","    if (sample && sample->trace_first) { "+m("watchdog.cgroup.end","").strip()+" }\n    m.available = bytes;\n    m.pinnable ="),
    ("        thread = std::thread([this, floor_bytes] {\n            for (;;) {",
     "        thread = std::thread([this, floor_bytes] {\n"+m("watchdog.thread.enter","            ")+"            bool trace_first = true;\n            for (;;) {"),
    ("                LoadMemorySample sample{floor_bytes};\n                const HostMemory now = sample_memory(&sample);\n                const LoadStop why = load_stop(now, floor_bytes);",
     "                LoadMemorySample sample{floor_bytes};\n                sample.trace_first = trace_first;\n                if (trace_first) { "+m("watchdog.sample.begin","").strip()+" }\n                const HostMemory now = sample_memory(&sample);\n                if (trace_first) { "+m("watchdog.sample.end","").strip()+" }\n                if (trace_first) { "+m("watchdog.load_stop.begin","").strip()+" }\n                const LoadStop why = load_stop(now, floor_bytes);\n                if (trace_first) { std::fprintf(stderr, \"[hy41-detail] watchdog.load_stop.end status=%d\\n\", (int)why); std::fflush(stderr); }\n                trace_first = false;")
])
