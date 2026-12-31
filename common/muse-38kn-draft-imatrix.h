#pragma once

#include "../ggml/src/muse-38kn.h"
#include "ggml-backend.h"
#include "log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace muse38kn::draft_imatrix {

constexpr int layers = 5;
constexpr int width = 6656;
constexpr int ffn_width = 19968;
constexpr int minimum_rows = 512;
constexpr int target_rows = 4096;
constexpr int max_batch_rows = 512;
constexpr std::array<std::string_view, 3> projections{
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
};

inline int projection_index(std::string_view name) {
    if (name.size() < 7 || name.substr(0, 4) != "blk." ||
            name[4] < '0' || name[4] >= '0' + layers || name[5] != '.') {
        return -1;
    }
    for (int i = 0; i < int(projections.size()); ++i) {
        if (name.substr(6) == projections[i]) return 3 * (name[4] - '0') + i;
    }
    return -1;
}

inline constexpr int columns(int index) {
    return index % 3 == 2 ? ffn_width : width;
}

struct statistics {
    std::vector<double> sum_of_squares;
    int rows = 0;

    void append(const float * data, int n_rows, int n_columns) {
        if (sum_of_squares.empty()) sum_of_squares.resize(n_columns);
        for (int row = 0; row < n_rows && rows < target_rows; ++row) {
            const float * in = data + size_t(row) * n_columns;
            if (!std::all_of(in, in + n_columns, [](float v) {
                return std::isfinite(v) && std::abs(v) <= 65504.0f;
            })) continue;
            for (int col = 0; col < n_columns; ++col) {
                const double v = in[col];
                sum_of_squares[col] += v * v;
            }
            ++rows;
        }
    }
};

inline std::filesystem::path configured_path() {
    if (!enabled(31)) return {};
#ifdef _WIN32
    wchar_t * value = nullptr;
    size_t length = 0;
    if (_wdupenv_s(&value, &length, L"MUSE_38KN_DRAFT_IMATRIX") != 0 || value == nullptr) return {};
    std::unique_ptr<wchar_t, decltype(&std::free)> owned(value, std::free);
    return length > 1 ? std::filesystem::path(owned.get()) : std::filesystem::path{};
#else
    const char * value = std::getenv("MUSE_38KN_DRAFT_IMATRIX");
    return value && *value ? std::filesystem::u8path(value) : std::filesystem::path{};
#endif
}

inline void write_u32(std::ostream & out, uint32_t v) {
    const char bytes[] = {char(v), char(v >> 8), char(v >> 16), char(v >> 24)};
    out.write(bytes, sizeof(bytes));
}

struct capture_file {
    std::array<statistics, layers * projections.size()> entries;

    bool ready(int minimum) const {
        return std::all_of(entries.begin(), entries.end(), [minimum](const statistics & entry) {
            return entry.rows >= minimum &&
                std::any_of(entry.sum_of_squares.begin(), entry.sum_of_squares.end(), [](double value) {
                    return value > 0.0;
                });
        });
    }

    void write(std::ostream & out) const {
        static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559,
                      "legacy imatrix requires IEEE float32");
        write_u32(out, uint32_t(entries.size()));
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto & stats = entries[i];
            const auto name = "blk." + std::to_string(i / 3) + "." + std::string(projections[i % 3]);
            write_u32(out, uint32_t(name.size()));
            out.write(name.data(), std::streamsize(name.size()));
            write_u32(out, uint32_t(stats.rows));
            write_u32(out, uint32_t(stats.sum_of_squares.size()));
            for (double value : stats.sum_of_squares) {
                const float stored = static_cast<float>(value);
                uint32_t bits;
                std::memcpy(&bits, &stored, sizeof(bits));
                write_u32(out, bits);
            }
        }
    }

    bool publish(const std::filesystem::path & output, std::error_code & error) const {
        namespace fs = std::filesystem;
        // A same-directory hard link publishes a complete file without
        // replacing a file or symlink created since configuration.
        if (fs::exists(fs::symlink_status(output, error))) {
            error = std::make_error_code(std::errc::file_exists);
            return false;
        }
        if (error && error != std::errc::no_such_file_or_directory) return false;
        std::filesystem::path staging;
        std::filesystem::path candidate;
        bool acquired = false;
        for (int i = 0; i < 32; ++i) {
            candidate = output.parent_path() / (".muse-draft-imatrix-" + std::to_string(i));
            if (fs::create_directory(candidate, error)) {
                acquired = true;
                staging = candidate / "matrix.bin";
                break;
            }
            if (error && error != std::errc::file_exists) return false;
        }
        if (!acquired) {
            error = std::make_error_code(std::errc::file_exists);
            return false;
        }
        struct cleanup {
            const fs::path & file;
            const fs::path & directory;
            ~cleanup() {
                std::error_code ignored;
                fs::remove(file, ignored);
                fs::remove(directory, ignored);
            }
        } remove_temp{staging, candidate};
        std::ofstream out(staging, std::ios::binary);
        write(out);
        out.close();
        if (!out) {
            error = std::make_error_code(std::errc::io_error);
            return false;
        }
        fs::create_hard_link(staging, output, error);
        return !error;
    }
};

class collector {
public:
    explicit collector(std::filesystem::path path) : output(std::move(path)) {}

    ~collector() {
        if (active && !finished) {
            try {
                finish(minimum_rows);
            } catch (...) {
                LOG_ERR("Muse draft calibration could not publish its importance matrix\n");
            }
            if (!finished) LOG_WRN("Muse draft calibration ended before every FFN tensor had sufficient data\n");
        }
    }

    void activate() {
        active = true;
    }

    static bool callback(ggml_tensor * node, bool ask, void * self) {
        collector & session = *static_cast<collector *>(self);
        try {
            return session.observe(node, ask);
        } catch (const std::exception & err) {
            session.finished = true;
            LOG_ERR("Muse draft calibration failed: %s\n", err.what());
            // Returning false during data delivery would stop graph execution.
            return !ask;
        }
    }

private:
    std::filesystem::path output;
    capture_file stored;
    std::vector<float> row_buffer;
    std::mutex mutex;
    std::atomic_bool active{false};
    std::atomic_bool finished{false};

    void finish(int minimum) {
        if (!stored.ready(minimum)) return;
        finished = true;
        std::error_code error;
        if (!stored.publish(output, error)) {
            LOG_ERR("Muse draft calibration could not publish the importance matrix: %s\n", error.message().c_str());
        } else {
            LOG_INF("Muse draft calibration saved activation importance for all 15 FFN projections\n");
        }
    }

    bool observe(ggml_tensor * node, bool ask) {
        if (!active || finished || !node || node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1]) {
            return !ask;
        }
        const int index = projection_index(node->src[0]->name);
        if (index < 0) return !ask;
        const ggml_tensor * input = node->src[1];
        const int cols = columns(index);
        if (input->type != GGML_TYPE_F32 || input->ne[0] != cols || input->ne[1] < 1 ||
                input->ne[1] > max_batch_rows || !ggml_is_matrix(input) || !ggml_is_contiguous(input)) {
            return !ask;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (finished) return !ask;
        auto & stat = stored.entries[index];
        if (stat.rows >= target_rows) return !ask;
        if (ask) return true;
        const int rows = std::min(int(input->ne[1]), target_rows - stat.rows);
        if (!input->data || !(input->view_src ? input->view_src->buffer : input->buffer)) return true;
        const size_t count = size_t(cols) * rows;
        row_buffer.resize(count);
        ggml_backend_tensor_get(input, row_buffer.data(), 0, count * sizeof(float));
        stat.append(row_buffer.data(), rows, cols);
        finish(target_rows);
        return true;
    }
};

} // namespace muse38kn::draft_imatrix

