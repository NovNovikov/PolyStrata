// Cheap identity of an open file revision, not a content hash.
#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#pragma push_macro("far")
#pragma push_macro("near")
#include <windows.h>
#pragma pop_macro("near")
#pragma pop_macro("far")
#include <io.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata {

using FileRevision = std::array<uint64_t, 8>;

#ifdef _WIN32
inline std::optional<FileRevision> file_revision(HANDLE h) {
    BY_HANDLE_FILE_INFORMATION id{};
    FILE_BASIC_INFO basic{};
    if (!h || h == INVALID_HANDLE_VALUE || GetFileType(h) != FILE_TYPE_DISK ||
        !GetFileInformationByHandle(h, &id) || (id.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
        !GetFileInformationByHandleEx(h, FileBasicInfo, &basic, sizeof basic) ||
        !(id.nFileIndexHigh || id.nFileIndexLow) || !basic.ChangeTime.QuadPart)
        return std::nullopt;
    return FileRevision{2, id.dwVolumeSerialNumber,
                        (uint64_t(id.nFileIndexHigh) << 32) | id.nFileIndexLow,
                        (uint64_t(id.nFileSizeHigh) << 32) | id.nFileSizeLow,
                        uint64_t(basic.LastWriteTime.QuadPart), uint64_t(basic.ChangeTime.QuadPart),
                        uint64_t(basic.CreationTime.QuadPart), 0};
}
#else
inline std::optional<FileRevision> file_revision(int fd) {
    struct stat s{};
    if (fd < 0 || fstat(fd, &s) || !S_ISREG(s.st_mode) || !s.st_ino || s.st_size < 0) return std::nullopt;
#if defined(__APPLE__)
    const auto mt = s.st_mtimespec, ct = s.st_ctimespec;
#else
    const auto mt = s.st_mtim, ct = s.st_ctim;
#endif
    return FileRevision{1, uint64_t(s.st_dev), uint64_t(s.st_ino), uint64_t(s.st_size),
                        uint64_t(mt.tv_sec), uint64_t(mt.tv_nsec), uint64_t(ct.tv_sec), uint64_t(ct.tv_nsec)};
}
#endif

inline std::optional<FileRevision> stream_revision(FILE* f) {
    if (!f) return std::nullopt;
#ifdef _WIN32
    return file_revision(reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(f))));
#else
    return file_revision(fileno(f));
#endif
}

} // namespace strata
