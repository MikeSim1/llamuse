#pragma once
#include "../packing/iq2_pack.hpp"
#include <iomanip>
#include <istream>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>

namespace muse_native {
constexpr std::size_t grid_bytes = 1024 * sizeof(uint64_t);
constexpr unsigned limit = 32768;
inline bool ffn_weight(const std::string & name) {
    std::size_t i=4;
    if (name.compare(0,i,"blk.")) return false;
    for (;i<name.size() && name[i]>='0' && name[i]<='9';++i) {}
    if (i<=4) return false;
    const auto suffix=name.substr(i);
    return suffix==".ffn_up.weight" || suffix==".ffn_gate.weight" || suffix==".ffn_down.weight";
}
inline uint64_t checksum(const uint8_t * bytes, std::size_t n) {
    uint64_t value=14695981039346656037ull;
    for (std::size_t i=0;i<n;++i) {
        value ^= bytes[i];
        value *= 1099511628211ull;
    }
    return value;
}
struct entry {
    std::string name;
    unsigned columns=0, rows=0;
    std::size_t payload_words=0;
    uint64_t hash=0;
    muse_iq2_pack::Layout layout{};
    unsigned blocks() const { return columns/256; }
    unsigned tiles() const { return (blocks()+31)/32; }
    std::size_t canonical_bytes() const { return std::size_t(rows)*blocks()*82; }
    std::size_t offsets_words() const { return std::size_t(rows)*tiles(); }
    std::size_t stored_bytes() const { return grid_bytes+4*(offsets_words()+payload_words); }
};
inline bool valid(const entry & e) {
    if (!ffn_weight(e.name) || !e.columns || e.columns>limit || e.columns%256 ||
        !e.rows || e.rows>limit || !e.payload_words || e.payload_words>e.canonical_bytes()/4 ||
        e.stored_bytes() > e.canonical_bytes()-(e.canonical_bytes()+19)/20 || !e.layout.sparse ||
        e.layout.sparse>82 || e.layout.dense != 82-e.layout.sparse)
        return false;
    std::array<bool,82> seen{};
    for (auto i : e.layout.index) {
        const bool sparse=i>=128;
        const unsigned index=sparse ? i-128+e.layout.dense : i;
        if (index>=82 || (!sparse && index>=e.layout.dense) || seen[index]) return false;
        seen[index]=true;
    }
    return true;
}
inline bool same_layout(const muse_iq2_pack::Layout & a,const muse_iq2_pack::Layout & b) {
    return a.dense==b.dense && a.sparse==b.sparse &&
        !std::memcmp(a.index,b.index,82) && !std::memcmp(a.fill,b.fill,82);
}
inline bool matches(const entry & e,const muse_iq2_pack::PackedMatrix & matrix) {
    return matrix.rows==e.rows && matrix.blocks_per_row==e.blocks() &&
        matrix.tiles_per_row==e.tiles() && matrix.offsets.size()==e.offsets_words() &&
        matrix.payload.size()==e.payload_words && same_layout(e.layout,matrix.layout);
}
inline std::vector<entry> read_plan(std::istream & in) {
    std::string line;
    if (!std::getline(in,line) || line!="muse-iq2-allocation-v1")
        throw std::invalid_argument("invalid IQ2 allocation plan header");
    std::vector<entry> out;
    while (std::getline(in,line)) {
        if (line.empty() || line.size()>2048 || out.size()>=2048)
            throw std::invalid_argument("invalid IQ2 allocation plan row");
        std::istringstream row(line);
        entry e;
        std::string extra;
        if (!(row>>e.name>>e.columns>>e.rows>>e.payload_words>>e.hash>>e.layout.sparse>>e.layout.dense))
            throw std::invalid_argument("invalid IQ2 allocation plan fields");
        for (auto * data : {e.layout.index,e.layout.fill}) {
            for (unsigned i=0;i<82;++i) {
                unsigned value;
                if (!(row>>value) || value>255) throw std::invalid_argument("invalid IQ2 allocation layout");
                data[i]=uint8_t(value);
            }
        }
        if ((row>>extra) || !valid(e) || std::any_of(out.begin(),out.end(),[&](const entry & prev) {
                return prev.name==e.name;
            })) throw std::invalid_argument("invalid or duplicate IQ2 allocation entry");
        out.push_back(std::move(e));
    }
    if (in.bad() || out.empty()) throw std::invalid_argument("empty or incomplete IQ2 allocation plan");
    return out;
}
inline void write_entry(std::ostream & out,const entry & e) {
    out<<e.name<<' '<<e.columns<<' '<<e.rows<<' '<<e.payload_words<<' '<<e.hash
        <<' '<<e.layout.sparse<<' '<<e.layout.dense;
    for (const auto * data : {e.layout.index,e.layout.fill})
        for (unsigned i=0;i<82;++i) out<<' '<<unsigned(data[i]);
    out<<'\n';
}
}
