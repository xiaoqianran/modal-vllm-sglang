#include "basalt/platform/memory.hpp"
#include <cstdio>
#include <thread>
int main(int argc,char** argv) {
    if(argc!=4)return 2;
    auto test=[&] {
        using namespace basalt::platform;
        HostMemory m{};
        const bool ok=host_available_memory(m,argv[1],argv[2],argv[3]);
        std::printf("%d",ok);
        const unsigned long long fields[] = {
            m.available,m.cgroup_limit,m.pinnable,m.free,m.cma_free,m.cma_total,
            m.cgroup_free,m.host_available,m.host_pinnable,m.cgroup_available,
            m.ancestor_available,m.ancestor_limit,m.physical_available,m.commit_available,
            ram_usable(m, 2ull<<30),ram_usable(m, 2ull<<30,false)
        };
        for(auto v:fields) std::printf(" %llu",v);
        std::puts("");
    };
    std::thread t(test);
    t.join();
    return 0;
}
