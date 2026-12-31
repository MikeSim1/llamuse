#pragma once

#include "muse-38kn-slot-file.h"

#if defined(_WIN32)

#include "llama-cparams.h"
#include "llama-io.h"
#include "llama-mmap.h"
#include "muse-38k-io.h"

#include <map>
#include <memory>
#include <utility>

namespace muse38kn_slot {

static_assert(shared_version != LLAMA_STATE_SEQ_VERSION, "shared and legacy KV snapshot versions must differ");

inline identity context_identity(const identity & model, const llama_cparams & params) {
    if (model.empty() || params.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT ||
            !params.causal_attn || params.n_seq_max != 1 || params.training || params.moe_random_routing) {
        return {};
    }
    const auto word = [](float value) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    };
    identity result = model;
    result.insert(result.end(), {
        params.n_ctx_seq,
        params.n_ctx_orig_yarn,
        static_cast<uint32_t>(params.rope_scaling_type),
        word(params.rope_freq_base),
        word(params.rope_freq_scale),
        word(params.yarn_ext_factor),
        word(params.yarn_attn_factor),
        word(params.yarn_beta_fast),
        word(params.yarn_beta_slow),
        params.kv_unified,
        params.kv_quantized,
        muse38kn::enabled(33),
    });
    return result;
}

template<class File>
void write_identity(File & file, const identity & model) {
    require(!model.empty() && model.size() <= max_identity_words, "shared KV model identity is unavailable");
    file.write_u32(static_cast<uint32_t>(model.size()));
    file.write_raw(model.data(), model.size() * sizeof(uint64_t));
}

template<class File>
void read_identity(File & file, const identity & expected) {
    const uint32_t count = file.read_u32();
    require(count != 0 && count <= max_identity_words && count == expected.size(),
            "shared KV snapshot model or context does not match");
    identity actual(count);
    file.read_raw(actual.data(), actual.size() * sizeof(uint64_t));
    require(actual == expected, "shared KV snapshot model or context does not match");
}

struct tensor_extent {
    const ggml_tensor * tensor;
    size_t logical_offset;
    extent source;
};

struct context_cache {
    std::shared_ptr<const anchor_file> anchor;
    std::vector<tensor_extent> extents;

    void remember(const ggml_tensor * tensor, size_t logical_offset, extent source) {
        if (source.size >= comparison_block && extents.size() < max_extents) {
            extents.push_back({tensor, logical_offset, source});
        }
    }

    extent find(const ggml_tensor * tensor, size_t logical_offset) const {
        for (const auto & entry : extents) {
            if (entry.tensor != tensor || logical_offset < entry.logical_offset) {
                continue;
            }
            const size_t delta = logical_offset - entry.logical_offset;
            if (delta < entry.source.size) {
                return {entry.source.offset + delta, entry.source.size - delta};
            }
        }
        return {};
    }
};

class byte_cursor {
public:
    byte_cursor(llama_file & file, view bytes, size_t start) : file(file), bytes(bytes), position(start) {
        seek(start, SEEK_SET);
    }

    size_t tell() const { return position; }
    size_t size() const { return bytes.data ? bytes.size : file.size(); }

    void seek(size_t offset, int whence) {
        require(whence == SEEK_SET && offset <= size(), "invalid KV file offset");
        if (!bytes.data) {
            file.seek(offset, SEEK_SET);
        }
        position = offset;
    }

    void skip(size_t length) {
        require(position <= size() && length <= size() - position, "truncated KV file");
        seek(position + length, SEEK_SET);
    }

    void read_raw(void * dst, size_t length) {
        if (bytes.data) {
            bytes.copy(dst, position, length);
        } else {
            file.read_raw(dst, length);
        }
        position += length;
    }

private:
    llama_file & file;
    const view bytes;
    size_t position;
};

class legacy_reader : public llama_io_read_i {
public:
    explicit legacy_reader(byte_cursor & cursor, bool preflight = false) :
        cursor(cursor), start(cursor.tell()), preflight(preflight) {}

    void read(void * dst, size_t size) override {
        cursor.read_raw(dst, size);
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (preflight) {
            cursor.skip(size);
            return;
        }
        require(size <= cursor.size() - cursor.tell(), "truncated KV tensor");
        if (auto * mapped = muse38k_io::mapped(tensor, offset, size, true)) {
            read(mapped, size);
        } else {
            scratch.resize(size);
            read(scratch.data(), size);
            ggml_backend_tensor_set(tensor, scratch.data(), offset, size);
        }
    }

    size_t n_bytes() override {
        return cursor.tell() - start;
    }

private:
    byte_cursor & cursor;
    const size_t start;
    const bool preflight;
    std::vector<uint8_t> scratch;
};

class shared_writer : public llama_io_write_i {
public:
    shared_writer(llama_file & output, const context_cache * previous, llama_file * new_anchor, context_cache & next) :
        stream(output), previous(previous), new_anchor(new_anchor), next(next) {}

    void write(const void * source, size_t size) override {
        stream.write(source, size);
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        auto & logical = tensor_positions[tensor];
        require(size <= max_payload - logical, "invalid shared slot tensor length");
        if (auto * mapped = static_cast<const uint8_t *>(muse38k_io::mapped(tensor, offset, size, false))) {
            store_mapped(tensor, mapped, size, logical);
        } else {
            scratch.resize(size);
            ggml_backend_tensor_get(tensor, scratch.data(), offset, size);
            write(scratch.data(), size);
        }
        logical += size;
    }

    size_t n_bytes() override { return stream.logical_size(); }
    void finish() { stream.finish(); }
    size_t shared_bytes() const { return shared; }

private:
    void store_mapped(const ggml_tensor * tensor, const uint8_t * mapped, size_t size, size_t logical) {
        if (new_anchor && size >= comparison_block) {
            const uint64_t first = new_anchor->tell();
            require(first <= max_payload && size <= max_payload - first, "shared KV anchor is too large");
            new_anchor->write_raw(mapped, size);
            stream.reference({first, size});
            next.remember(tensor, logical, {first, size});
            return;
        }
        if (previous) {
            const auto run = previous->find(tensor, logical);
            const auto prefix = matching_prefix(mapped, size, previous->anchor->bytes(), run);
            if (prefix >= comparison_block) {
                stream.reference({run.offset, prefix});
                shared += prefix;
                mapped += prefix;
                size -= prefix;
            }
        }
        write(mapped, size);
    }

    writer<llama_file> stream;
    const context_cache * previous;
    llama_file * new_anchor;
    context_cache & next;
    std::map<const ggml_tensor *, size_t> tensor_positions;
    std::vector<uint8_t> scratch;
    size_t shared = 0;
};

class shared_reader : public llama_io_read_i {
public:
    shared_reader(byte_cursor & input, context_cache & cache, bool preflight = false) :
        stream(input, cache.anchor->bytes(), anchor_file::header_size), cache(cache), preflight(preflight) {}

    void read(void * dst, size_t size) override {
        stream.read(dst, size);
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (preflight) {
            stream.skip(size);
            return;
        }
        auto & logical = tensor_positions[tensor];
        require(size <= max_payload - logical, "invalid shared slot tensor length");
        if (auto * mapped = muse38k_io::mapped(tensor, offset, size, true)) {
            const auto run = stream.read(mapped, size);
            cache.remember(tensor, logical, run);
        } else {
            scratch.resize(size);
            read(scratch.data(), size);
            ggml_backend_tensor_set(tensor, scratch.data(), offset, size);
        }
        logical += size;
    }

    size_t n_bytes() override { return stream.logical_size(); }
    void finish() { stream.finish(); }

private:
    reader<byte_cursor> stream;
    context_cache & cache;
    const bool preflight;
    std::map<const ggml_tensor *, size_t> tensor_positions;
    std::vector<uint8_t> scratch;
};

} // namespace muse38kn_slot

#endif
