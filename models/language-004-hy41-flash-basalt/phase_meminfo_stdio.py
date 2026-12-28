"""Narrow Linux /proc/meminfo file-reader candidate. Same token parser and guard."""
from pathlib import Path
import sys

p=Path(sys.argv[1])/"src/platform/memory_available.cpp"
s=p.read_text(encoding="utf8")
old='''    std::ifstream info(meminfo);
    if (sample && sample->trace_first) { std::fprintf(stderr, "[hy41-serial] watchdog.meminfo.open.end\\n"); std::fflush(stderr); }
    std::string line;
    uint64_t bytes = 0, cma_free = 0, cma_total = 0, mem_free = 0;
    while (std::getline(info, line)) {'''
new='''    std::unique_ptr<std::FILE, decltype(&std::fclose)> info(
        basalt::platform::open_file_utf8(meminfo, "r"), &std::fclose);
    if (sample && sample->trace_first) { std::fprintf(stderr, "[hy41-stdio] watchdog.meminfo.open.end ok=%d\\n", (int)bool(info)); std::fflush(stderr); }
    std::string line;
    uint64_t bytes = 0, cma_free = 0, cma_total = 0, mem_free = 0;
    auto read_line = [&] {
        line.clear();
        if (!info) return false;
        for (int ch; (ch = std::fgetc(info.get())) != EOF;) {
            if (ch == '\\n') return true;
            line.push_back(static_cast<char>(ch));
        }
        return !line.empty();
    };
    while (read_line()) {'''
assert s.count(old)==1
s=s.replace(old,new,1)
s=s.replace('#include <fstream>','#include <fstream>\n#include <memory>\n#include "basalt/platform/file.hpp"',1)
p.write_text(s,encoding="utf8")
