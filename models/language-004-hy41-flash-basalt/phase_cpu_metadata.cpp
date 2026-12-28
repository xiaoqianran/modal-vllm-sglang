#include "basalt/core/model_file.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/platform/memory.hpp"
#include <cstdio>
#include <cstring>
#include <chrono>
#include <thread>
#include <sys/resource.h>

static void say(const char* msg) { std::fprintf(stderr,"%s\n",msg); std::fflush(stderr); }

int main(int argc,char** argv) {
    if(argc!=3)return 2;
    struct rlimit lim{};
    getrlimit(RLIMIT_STACK,&lim);
    std::fprintf(stderr,"sizeof(ModelFile)=%zu sizeof(Json)=%zu rlimit_stack=%llu available_ram=%llu\n",
        sizeof(basalt::core::ModelFile),sizeof(basalt::core::Json),
        (unsigned long long)lim.rlim_cur,(unsigned long long)basalt::platform::available_memory());
    std::fflush(stderr);
    const bool watchdog=std::strcmp(argv[2],"watchdog")==0;
    if(watchdog) {
        say("watchdog.begin");
        basalt::platform::start_memory_watchdog(basalt::platform::load_ram_floor(basalt::platform::ram_reserve()));
        say("watchdog.end");
    }
    for(int i=0;i<3;++i) {
        say("file.construct.begin");
        basalt::core::ModelFile file;
        say("file.construct.end");
        std::string err;
        say("file.open.begin");
        if(!file.open(argv[1],err,true)){std::fprintf(stderr,"%s\n",err.c_str());return 3;}
        say("file.open.end");
        say("file.meta.begin");
        if(!file.load_meta(err)){std::fprintf(stderr,"%s\n",err.c_str());return 4;}
        say("file.meta.end");
        say("file.gguf_view.begin");
        if(!file.register_gguf_view(err)){std::fprintf(stderr,"%s\n",err.c_str());return 5;}
        say("file.gguf_view.end");
        basalt::GgufFile gguf(argv[1]);
        say("file.gguf_construct.end");
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
    if(watchdog) basalt::platform::stop_memory_watchdog();
    say("CPU_METADATA_PASS");
    return 0;
}
