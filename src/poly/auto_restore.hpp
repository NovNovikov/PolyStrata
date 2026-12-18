#pragma once

#include <cstddef>
#include <charconv>
#include <cstdint>
#include <string_view>
#include <vector>

namespace strata::poly {

// Optional text-only pre-GEN comparison. The index is a hint, not proof:
// an old auto file can diverge right after the first shared anchor.
struct AutoRestore {
    std::vector<int32_t> ids;
    std::vector<int64_t> anchors;
    std::string_view picture; // borrowed from the command line until the comparison is complete
    int32_t pad = -1;
    int64_t live = 0, candidate = 0;

    // AUTORESTORE <count> <id,id,...> <checkpoint,...|-> <unquoted path>
    // The path is last and retains spaces. Reject partial lists before any file access.
    bool parse(std::string_view line, int64_t context, size_t& path_at, int64_t vocab = INT64_MAX) {
        picture = {};
        pad = -1;
        ids.clear();
        anchors.clear();
        const auto token = [&]() {
            const auto space = line.find(' ');
            if (space == line.npos) return std::string_view{};
            const auto s = line.substr(0, space);
            line.remove_prefix(space + 1);
            return s;
        };
        const auto number = [](std::string_view s, auto& n) {
            if (s.empty() || s.front() < '0' || s.front() > '9') return false;
            const auto end = s.data() + s.size();
            const auto r = std::from_chars(s.data(), end, n);
            return r.ec == std::errc{} && r.ptr == end;
        };
        const auto list = [&](std::string_view s, auto& out, bool sorted) {
            for (;;) {
                const auto comma = s.find(',');
                int32_t n;
                if (!number(s.substr(0, comma), n) || out.size() >= (size_t) context) return false;
                if (!sorted && n >= vocab) return false;
                if (sorted && (n <= 0 || (size_t) n >= ids.size() - 1 ||
                               (!out.empty() && n <= out.back()))) return false;
                out.push_back(n);
                if (comma == s.npos) return true;
                s.remove_prefix(comma + 1);
            }
        };
        const size_t size = line.size();
        int64_t count;
        // A GEN must leave room for at least one new token.
        const auto cmd = token();
        if (cmd == "AUTORESTOREI") {
            size_t bytes = 0;
            if (!number(token(), pad) || pad >= vocab || !number(token(), bytes) || !bytes ||
                bytes >= line.size() || line[bytes] != ' ') return false;
            picture = line.substr(0, bytes);
            line.remove_prefix(bytes + 1);
        } else if (cmd != "AUTORESTORE") return false;
        if (!number(token(), count) || count <= 0 || count >= context ||
            !list(token(), ids, false) || (int64_t) ids.size() != count) return false;
        const auto points = token();
        if (points != "-" && !list(points, anchors, true)) return false;
        path_at = size - line.size();
        return !line.empty();
    }
};

}  // namespace strata::poly
