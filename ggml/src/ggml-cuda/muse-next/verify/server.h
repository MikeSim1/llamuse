#pragma once
#include "interface.h"
#include "ggml-backend.h"
#include "muse-38g.h"
#include <cstdlib>

namespace muse_verify {
class request {
    uint64_t ticket=0;
    get read_proc=nullptr;
public:
    tree plan;
    struct guard {
        uint64_t ticket=0;
        end stop=nullptr;
        guard()=default;
        guard(uint64_t id,end fn):ticket(id),stop(fn) {}
        guard(const guard &)=delete;
        guard & operator=(const guard &)=delete;
        ~guard() { if (ticket) stop(ticket); }
    };
    guard arm(bool sampled, int width, const int * parent, const int32_t * token, bool eligible = false,
              bool device_commit = false, bool recycle = false, bool gpu_profile = false) {
        ticket=0;
        read_proc=nullptr;
        static const bool enabled=[] {
            const char * value=std::getenv("MUSE_NEXT_GPU_VERIFY");
            return value && value[0]=='1' && value[1]==0;
        }();
        static const bool gpu = muse38g::flag_one("MUSE_38J") && muse38g::flag_one("MUSE_38J_GPU");
        static const bool validate_commit = muse38g::flag_one("MUSE_38J_VALIDATE") ||
                std::getenv("MUSE_NEXT_GPU_VERIFY_CHECK") != nullptr;
        plan.device_commit = eligible && device_commit && gpu && gpu_profile;
        plan.shadow_commit = plan.device_commit && validate_commit;
        plan.recycle = eligible && recycle && muse_recycle::enabled();
        const bool compact=eligible && (muse38g::enabled("MUSE_38G_COMMIT") || (gpu && gpu_profile));
        if ((!enabled && !compact && !plan.recycle) || sampled || width<1 || width>max_rows) return {};
        if (!parent || !token) return {};
        plan.compact=compact;
        plan.size=width;
        for (int i=0; i<width; ++i) {
            plan.parent[i]=parent[i];
            plan.token[i]=token[i];
        }
        if (!valid_tree(plan)) return {};
        auto reg=ggml_backend_reg_by_name("CUDA");
        if (!reg) return {};
        auto start=reinterpret_cast<begin>(ggml_backend_reg_get_proc_address(reg,"muse_verify_begin"));
        auto stop=reinterpret_cast<end>(ggml_backend_reg_get_proc_address(reg,"muse_verify_end"));
        read_proc=reinterpret_cast<get>(ggml_backend_reg_get_proc_address(reg,"muse_verify_get"));
        if (!start || !stop || !read_proc) return {};
        ticket=start(&plan);
        return guard(ticket,stop);
    }
    bool read(answer & out) {
        const uint64_t id=ticket;
        ticket=0;
        return id && read_proc && read_proc(id,&out);
    }
};
}
