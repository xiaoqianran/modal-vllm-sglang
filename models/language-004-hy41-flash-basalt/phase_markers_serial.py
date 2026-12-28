"""Diagnostic-only first-sample handshake. Preserve every original RAM guard."""
from pathlib import Path
import sys
root=Path(sys.argv[1])
def edit(rel, pairs):
    p=root/rel
    s=p.read_text(encoding="utf8")
    for a,b in pairs:
        if s.count(a)!=1:
            raise RuntimeError(f"{rel}: anchor count {s.count(a)}: {a[:80]}")
        s=s.replace(a,b,1)
    p.write_text(s,encoding="utf8")
def marker(name):
    return f'std::fprintf(stderr, "[hy41-serial] {name}\\n"); std::fflush(stderr);'
edit("src/platform/memory_available.cpp",[
    ("    bool stop = false;\n    std::thread thread;","    bool stop = false;\n    bool first_sample_complete = false;\n    std::thread thread;"),
    ("            stop = false;\n        }\n        thread = std::thread", "            stop = false;\n            first_sample_complete = false;\n        }\n        thread = std::thread"),
    ("            bool trace_first = true;\n            for (;;) {", "            unsigned sample_count = 0;\n            for (;;) {\n                const bool trace_first = sample_count++ < 3;"),
    ("                trace_first = false;\n                if (why == LoadStop::Commit)", "                if (why == LoadStop::Commit)"),
    ("                std::unique_lock<std::mutex> lk(wait_mu);\n                if (cv.wait_for", "                std::unique_lock<std::mutex> lk(wait_mu);\n                if (!first_sample_complete) { first_sample_complete = true; cv.notify_all(); "+marker("watchdog.first.complete")+" }\n                if (cv.wait_for"),
    ("        });\n    }\n\n    void shutdown()", "        });\n        "+marker("watchdog.wait.begin")+"\n        std::unique_lock<std::mutex> first_lock(wait_mu);\n        cv.wait(first_lock, [this] { return first_sample_complete; });\n        "+marker("watchdog.wait.end")+"\n    }\n\n    void shutdown()"),
    ("    std::ifstream info(meminfo);\n    std::string line;", "    std::ifstream info(meminfo);\n    if (sample && sample->trace_first) { "+marker("watchdog.meminfo.open.end")+" }\n    std::string line;"),
])
edit("src/core/model_file.cpp",[
    ('    if (!read("meta", raw, err)) return false;\n    if (!parse_json((const char*) raw.data(), raw.size(), meta_, err))', '    '+marker("meta.read.begin")+'\n    if (!read("meta", raw, err)) return false;\n    std::fprintf(stderr, "[hy41-serial] meta.read.end bytes=%zu\\n", raw.size()); std::fflush(stderr);\n    '+marker("meta.parse.begin")+'\n    if (!parse_json((const char*) raw.data(), raw.size(), meta_, err))'),
    ('    if (!meta_.is_object()) { err = path_ + ": meta is not a JSON object"; return false; }', '    '+marker("meta.parse.end")+'\n    if (!meta_.is_object()) { err = path_ + ": meta is not a JSON object"; return false; }'),
])
