#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <unistd.h>
#endif
namespace strata::hy4_flash {
/// Read stdin on a separate thread so STOP can interrupt active generation.
class Lines {
public:
    // QUIT may arrive while the client still holds stdin open. The reader owns
    // the queue until EOF, including when serve_loop has already returned.
    static std::shared_ptr<Lines> start() {
        auto lines = std::make_shared<Lines>();
        std::thread([lines] { lines->read(); }).detach();
        return lines;
    }

    /// The next line, or false when stdin has ended and nothing is queued.
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return !q_.empty() || eof_; });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

    /// Poll control messages without consuming a queued generation request.
    bool poll_control(std::string& out) {
        std::lock_guard<std::mutex> lk(m_);
        if (q_.empty()) return false;
        if (q_.front() != "STOP" && q_.front() != "QUIT") return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

    /// Plan 3 S11: true when another GEN/GENI request is waiting behind the current turn.
    bool has_queued_request() {
        std::lock_guard<std::mutex> lk(m_);
        for (const auto& s : q_) {
            if (s.rfind("GEN ", 0) == 0 || s.rfind("GENI ", 0) == 0) return true;
        }
        return false;
    }

    bool eof() const { return eof_.load(); }

private:
    void read() {
        // Read stdin via raw OS handle (never holding std::cin / FILE* stdin lock) so returning
        // from serve_loop (e.g. rc=3 restart_worker while parent still holds stdin open) never
        // deadlocks inside CRT exit/_IO_cleanup().
        std::string line;
        char buf[65536];
        auto push_line = [&] {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
            {
                std::lock_guard<std::mutex> lk(m_);
                q_.push_back(std::move(line));
            }
            line.clear();
            cv_.notify_one();
        };
#ifdef _WIN32
        HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
        if (h != INVALID_HANDLE_VALUE && h != nullptr) {
            for (;;) {
                DWORD got = 0;
                if (!ReadFile(h, buf, sizeof(buf), &got, nullptr) || got == 0) break;
                for (DWORD i = 0; i < got; ++i) {
                    if (buf[i] == '\n') push_line();
                    else line.push_back(buf[i]);
                }
            }
        }
#else
        for (;;) {
            const ssize_t got = ::read(STDIN_FILENO, buf, sizeof(buf));
            if (got < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (got == 0) break;
            for (ssize_t i = 0; i < got; ++i) {
                if (buf[i] == '\n') push_line();
                else line.push_back(buf[i]);
            }
        }
#endif
        if (!line.empty()) push_line();
        eof_ = true;
        cv_.notify_all();
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    std::atomic<bool> eof_{false};
};

} // namespace strata::hy4_flash
