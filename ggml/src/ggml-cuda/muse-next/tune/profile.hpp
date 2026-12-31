#pragma once

#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <istream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>

namespace muse_tune {
// Change this identifier when candidate geometry or arithmetic changes.
inline constexpr const char * profile_marker = "muse-iq2-wmma-v1";

struct Key {
    std::string gpu;
    int driver, runtime, rows, columns, tokens;
    bool packed;

    bool operator<(const Key & other) const {
        return std::tie(gpu,driver,runtime,rows,columns,tokens,packed) <
               std::tie(other.gpu,other.driver,other.runtime,other.rows,other.columns,other.tokens,other.packed);
    }
};

inline bool valid_key(const Key & k) {
    return k.gpu.size()==32 && k.gpu.find_first_not_of("0123456789abcdef")==std::string::npos &&
        k.gpu != std::string(32,'0') && k.driver>0 && k.runtime>0 &&
        k.rows>0 && k.rows<=262144 && k.columns>=256 && k.columns<=32768 &&
        k.columns%256==0 && k.tokens>=1 && k.tokens<=16;
}

using Profile = std::map<Key,int>;
inline Profile read_profile(std::istream & input) {
    Profile result;
    std::array<char,512> line{};
    while (input.getline(line.data(),line.size())) {
        const std::string text(line.data(),std::size_t(input.gcount()) - (input.eof() ? 0 : 1));
        if (text.find('\0')!=std::string::npos) return {};
        const auto first = text.find_first_not_of(" \t\r");
        if (first==std::string::npos || text[first]=='#') continue;
        if (result.size()>=4096) return {};
        std::istringstream fields(text);
        std::string version, layout, extra;
        Key key{};
        int variant = 0;
        if (!(fields>>version>>key.gpu>>key.driver>>key.runtime>>key.rows>>key.columns>>
            key.tokens>>layout>>variant) || (fields>>extra) || version!=profile_marker ||
            (layout!="canonical" && layout!="packed") || (variant!=1 && variant!=2) ||
            !valid_key(key)) return {};
        key.packed=layout=="packed";
        if (!result.emplace(std::move(key),variant).second) return {};
    }
    if (input.bad() || !input.eof() || input.gcount()!=0) return {};
    return result;
}

inline int lookup(const Profile & profile,const Key & key) {
    const auto match=profile.find(key);
    return match==profile.end() ? 0 : match->second;
}
} // namespace muse_tune

#ifdef __CUDACC__
#include <cuda_runtime_api.h>
#include <mutex>

namespace muse_tune {
inline Key identify(int device) {
    Key result{};
    cudaDeviceProp property{};
    if (cudaGetDeviceProperties(&property,device)!=cudaSuccess ||
        cudaDriverGetVersion(&result.driver)!=cudaSuccess ||
        cudaRuntimeGetVersion(&result.runtime)!=cudaSuccess) return {};
    constexpr char hex[]="0123456789abcdef";
    for (unsigned char byte : property.uuid.bytes) {
        result.gpu.push_back(hex[byte >> 4]);
        result.gpu.push_back(hex[byte & 15]);
    }
    return result;
}

inline const Profile & configured_profile() {
    static const Profile profile=[] {
        const char * path=std::getenv("MUSE_NEXT_TUNING_PROFILE");
        if (!path || !*path) return Profile{};
        std::ifstream input(path,std::ios::binary);
        return read_profile(input);
    }();
    return profile;
}

inline const Key & runtime_device(int device) {
    struct Entry { std::once_flag ready; Key key{}; };
    static std::array<Entry,32> devices;
    static const Key unknown{};
    if (device<0 || device>=int(devices.size())) return unknown;
    auto & entry=devices[device];
    std::call_once(entry.ready,[&] { entry.key=identify(device); });
    return entry.key;
}

inline void prime(int device) noexcept {
    try {
        if (!configured_profile().empty()) (void)runtime_device(device);
    } catch (...) {}
}

inline int selected_variant(int device,int rows,int columns,int tokens,bool packed) noexcept {
    try {
        const auto & profile=configured_profile();
        if (profile.empty()) return 0;
        auto key=runtime_device(device);
        if (key.gpu.empty()) return 0;
        key.rows=rows; key.columns=columns; key.tokens=tokens; key.packed=packed;
        return lookup(profile,key);
    } catch (...) { return 0; }
}
} // namespace muse_tune
#endif
