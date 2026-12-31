#pragma once

#include "muse-38kn-slot-format.h"
#include "../ggml/src/muse-38kn.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <random>
#endif

namespace muse38kn_slot {

inline bool available() {
#if defined(_WIN32)
    return sizeof(size_t) >= 8 && muse38kn::enabled(30);
#else
    return false;
#endif
}

inline bool incremental_writes() {
    static const bool opt_in = [] {
        const auto * s = std::getenv("MUSE_38KN_INCREMENTAL_SLOTS");
        return s && std::strcmp(s, "1") == 0;
    }();
    return available() && opt_in;
}

#if defined(_WIN32)

constexpr wchar_t support_dirname[] = L".muse-shared-kv";
constexpr uint32_t anchor_magic = 0x4b4e4b56;
constexpr uint32_t anchor_version = 1;

struct file_stamp {
    uint64_t volume = 0;
    uint64_t index = 0;
    uint64_t length = 0;
    uint64_t modified = 0;
    uint64_t created = 0;

    bool operator==(const file_stamp & rhs) const {
        return volume == rhs.volume && index == rhs.index && length == rhs.length &&
            modified == rhs.modified && created == rhs.created;
    }
};

static_assert(sizeof(file_stamp) == 5 * sizeof(uint64_t), "unexpected slot file identity layout");

inline file_stamp identify(HANDLE file) {
    BY_HANDLE_FILE_INFORMATION info{};
    if (file == INVALID_HANDLE_VALUE || !GetFileInformationByHandle(file, &info) ||
            (info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY))) {
        return {};
    }
    const auto pair = [](DWORD hi, DWORD lo) { return (uint64_t(hi) << 32) | lo; };
    return {info.dwVolumeSerialNumber, pair(info.nFileIndexHigh, info.nFileIndexLow),
        pair(info.nFileSizeHigh, info.nFileSizeLow),
        pair(info.ftLastWriteTime.dwHighDateTime, info.ftLastWriteTime.dwLowDateTime),
        pair(info.ftCreationTime.dwHighDateTime, info.ftCreationTime.dwLowDateTime)};
}

inline file_stamp identify_fd(int fd) {
    if (fd < 0) {
        return {};
    }
    return identify(reinterpret_cast<HANDLE>(_get_osfhandle(fd)));
}

class file_handle {
public:
    explicit file_handle(HANDLE value = INVALID_HANDLE_VALUE) : value(value) {}
    file_handle(const file_handle &) = delete;
    file_handle & operator=(const file_handle &) = delete;

    ~file_handle() {
        if (open()) {
            CloseHandle(value);
        }
    }

    bool open() const { return value && value != INVALID_HANDLE_VALUE; }
    HANDLE get() const { return value; }

private:
    HANDLE value;
};

inline std::filesystem::path normalize(const char * path) {
    return std::filesystem::absolute(std::filesystem::u8path(path)).lexically_normal();
}

inline object_id new_object_id() {
    std::random_device random;
    object_id id{};
    do {
        for (size_t i = 0; i < id.size(); i += sizeof(uint32_t)) {
            const auto word = static_cast<uint32_t>(random());
            std::memcpy(id.data() + i, &word, sizeof(word));
        }
    } while (id == object_id{});
    return id;
}

inline std::wstring name_for(const object_id & id) {
    std::wstring result;
    result.reserve(2 * id.size());
    for (uint8_t b : id) {
        const wchar_t digits[] = L"0123456789abcdef";
        result.push_back(digits[b >> 4]);
        result.push_back(digits[b & 15]);
    }
    return result;
}

class directory_lock {
public:
    explicit directory_lock(const std::filesystem::path & dir, bool create) :
        handle(open_directory(dir, create)) {
        BY_HANDLE_FILE_INFORMATION info{};
        require(handle.open() && GetFileInformationByHandle(handle.get(), &info) &&
                (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
                !(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT),
                "shared KV directory is unavailable or redirected");
    }

private:
    static HANDLE open_directory(const std::filesystem::path & dir, bool create) {
        if (create && !CreateDirectoryW(dir.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS) {
            return INVALID_HANDLE_VALUE;
        }
        return CreateFileW(dir.c_str(), FILE_READ_ATTRIBUTES,
                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    }

    file_handle handle;
};

#if defined(_MSC_VER)
inline bool copy_mapped(void * dst, const void * src, size_t size) {
    __try {
        std::memcpy(dst, src, size);
        return true;
    } __except (GetExceptionCode() == EXCEPTION_IN_PAGE_ERROR ?
            EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}

inline bool equal_mapped(const void * a, const void * b, size_t size, bool & result) {
    __try {
        result = std::memcmp(a, b, size) == 0;
        return true;
    } __except (GetExceptionCode() == EXCEPTION_IN_PAGE_ERROR ?
            EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}
#endif

class mapped_file {
public:
    explicit mapped_file(const std::filesystem::path & path) :
        file(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr)),
        stamp(identify(file.get())),
        mapping(stamp.index && stamp.length && stamp.length <= max_payload ?
            CreateFileMappingW(file.get(), nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr) {
        if (mapping.open()) {
            data = static_cast<const uint8_t *>(MapViewOfFile(mapping.get(), FILE_MAP_READ, 0, 0, 0));
        }
    }

    mapped_file(const mapped_file &) = delete;
    mapped_file & operator=(const mapped_file &) = delete;

    ~mapped_file() {
        if (data) {
            UnmapViewOfFile(data);
        }
    }

    view bytes() const {
        const size_t length = data ? static_cast<size_t>(stamp.length) : 0;
#if defined(_MSC_VER)
        return {data, length, copy_mapped, equal_mapped};
#else
        return {data, length};
#endif
    }
    const file_stamp & identity() const { return stamp; }

private:
    file_handle file;
    file_stamp stamp;
    file_handle mapping;
    const uint8_t * data = nullptr;
};

// Distinguish an absent path from an unreadable file. A nested server save
// can target its outer transaction's empty, exclusively created reservation.
inline bool inspect_destination(const std::filesystem::path & path, uint32_t slot_magic, file_stamp & stamp) {
    stamp = {};
    const file_handle existing(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
    if (!existing.open()) {
        return GetLastError() == ERROR_FILE_NOT_FOUND;
    }
    stamp = identify(existing.get());
    if (!stamp.index) {
        return false;
    }
    if (stamp.length == 0) {
        return path.filename().native().rfind(L".muse-slot-tmp-", 0) == 0;
    }
    std::array<uint32_t, 2> header{};
    DWORD actual = 0;
    return ReadFile(existing.get(), header.data(), sizeof(header), &actual, nullptr) &&
        actual == sizeof(header) && header[0] == slot_magic && header[1] == shared_version;
}

inline bool compatible_destination(const std::filesystem::path & path, uint32_t magic) {
    file_stamp unused;
    return inspect_destination(path, magic, unused);
}

// Serialize writers across independent server processes. CREATE_NEW prevents
// us from truncating or removing a pre-existing file at the lock path. A
// failed or terminated save drops the lease when its kernel handle closes.
class destination_lease {
public:
    destination_lease(const std::filesystem::path & path, uint32_t magic) :
        lock(CreateFileW((path.native() + L".muse-saving").c_str(), GENERIC_WRITE | DELETE,
                0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE |
                FILE_FLAG_OPEN_REPARSE_POINT, nullptr)), magic(magic) {
        require(lock.open(), "shared KV destination is busy or unavailable");
        require(inspect_destination(path, magic, expected),
                "use a new shared KV filename to preserve the existing file");
    }

    bool replacement(const std::filesystem::path & path) const {
        file_stamp actual;
        require(inspect_destination(path, magic, actual) && actual == expected,
                "shared KV destination changed during save");
        return expected.index != 0;
    }

    bool complete_header(const std::filesystem::path & staged) const {
        file_stamp actual;
        return inspect_destination(staged, magic, actual) && actual.length >= 2 * sizeof(uint32_t);
    }

private:
    file_handle lock;
    uint32_t magic;
    file_stamp expected;
};

class staged_file {
public:
    explicit staged_file(const std::filesystem::path & dest, uint32_t slot_magic = 0) : dest(dest) {
        if (slot_magic) {
            lease = std::make_unique<destination_lease>(dest, slot_magic);
        }
        for (int attempt = 0; attempt < 4; ++attempt) {
            temp = dest.parent_path() / (L".muse-slot-tmp-" + name_for(new_object_id()));
            const file_handle reservation(CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr,
                            CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr));
            if (reservation.open()) {
                return;
            }
            const auto error = GetLastError();
            if (error != ERROR_FILE_EXISTS && error != ERROR_ALREADY_EXISTS) {
                break;
            }
        }
        throw std::runtime_error("cannot stage shared KV snapshot");
    }

    staged_file(const staged_file &) = delete;
    staged_file & operator=(const staged_file &) = delete;

    ~staged_file() {
        if (!published) {
            DeleteFileW(temp.c_str());
        }
    }

    const std::filesystem::path & path() const { return temp; }
    bool is_published() const { return published; }

    void publish(bool replace) {
        {
            const file_handle written(CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr,
                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
            require(written.open() && identify(written.get()).index && FlushFileBuffers(written.get()),
                    "cannot flush staged shared KV snapshot");
        }
        if (replace) {
            require(lease && lease->complete_header(temp), "missing shared KV reservation or header");
            // Never set REPLACE_EXISTING for a destination absent at open.
            replace = lease->replacement(dest);
        }
        const DWORD flags = MOVEFILE_WRITE_THROUGH | (replace ? MOVEFILE_REPLACE_EXISTING : 0);
        require(MoveFileExW(temp.c_str(), dest.c_str(), flags), "cannot publish shared KV snapshot");
        published = true;
    }

private:
    std::filesystem::path dest;
    std::unique_ptr<destination_lease> lease;
    std::filesystem::path temp;
    bool published = false;
};

class anchor_file {
public:
    anchor_file(const std::filesystem::path & dir, const object_id & id) :
        directory(dir, false), mapping(anchor_path(dir, id)), id(id), dir(dir) {
        const view data = mapping.bytes();
        require(id != object_id{} && data.contains(0, header_size), "missing shared KV anchor");
        std::array<uint32_t, 2> header{};
        data.copy(header.data(), 0, sizeof(header));
        require(header[0] == anchor_magic && header[1] == anchor_version &&
                data.equal(id.data(), sizeof(header), id.size()),
                "invalid shared KV anchor");
    }

    static std::filesystem::path anchor_path(const std::filesystem::path & dir, const object_id & id) {
        return dir / (name_for(id) + L".kv");
    }

    static constexpr size_t header_size = 2 * sizeof(uint32_t) + sizeof(object_id);

    view bytes() const { return mapping.bytes(); }
    const file_stamp & identity() const { return mapping.identity(); }
    const object_id & object() const { return id; }
    const std::filesystem::path & directory_path() const { return dir; }

private:
    directory_lock directory;
    mapped_file mapping;
    object_id id;
    std::filesystem::path dir;
};

#endif

} // namespace muse38kn_slot
