#include "resident_cache_grid.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <new>
#include <vector>

using namespace strata::poly;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Call> static void rejects(Call call) {
    bool rejected = false;
    try { call(); } catch (const std::exception&) { rejected = true; }
    check(rejected, "unsafe action was allowed");
}

int main() {
    try {
        constexpr size_t slot = 24;
        std::array<uint8_t, slot * 3 + 5> stage{};
        std::array<uint8_t, slot * 2 + 9> rows{};
        stage.fill(0x71);
        rows.fill(0x91);
        const ResidentCacheGrid grid{stage.data(), rows.data(), slot, stage.size() / slot, rows.size() / slot};
        const ResidentCacheGrid old{stage.data(), nullptr, slot, stage.size() / slot, 0};
        check(grid.size() == 5 && grid.row_slot(3) && grid.row_slot(4) && !grid.row_slot(5), "row slot bounds");
        for (size_t j = 0; j < grid.size(); ++j)
            check(grid.index(grid.at(j)) == j, "device owner grid round-trip");
        for (size_t j = 0; j < old.size(); ++j)
            check(old.at(j) == grid.at(j), "off mode and scratch keep original staging indexes");
        for (uint8_t* p : {stage.data() + 1, rows.data() + slot * 2, rows.data() + 1})
            check(grid.index(p) == grid.size(), "unaligned or partial tail is not a cache slot");
        check(old.index(rows.data()) == old.size(), "flag-off grid does not expose read rows");
        rejects([&] { (void) grid.at(5); });

        ResidentRowsFence boundary;
        std::vector<char> order;
        bool uploads = false, readers = false, residual = false, prefill = false;
        int owners = 0;
        const auto drain = [&] {
            check(prefill, "drain outside residual phase");
            order.push_back('r');
            residual = false;
            order.push_back('c');
            prefill = false;
        };
        const auto reclaim = [&] {
            check(!residual && !prefill, "reclaim before previous residual work finished");
            order.push_back('u');
            uploads = false;
            order.push_back('d');
            readers = false;
            check(!uploads && !readers, "prefill raced with borrowed weight users");
            owners = 0;
        };
        const auto decode = [&] {
            boundary.drain(drain);
            check(!prefill && !residual, "borrowed a row before residual readers retired");
            // Upload disposable RAM copies. Stage scratch and residual tail are outside the slots.
            for (size_t i = 1; i < grid.size(); ++i)
                std::fill_n(grid.at(i), slot, static_cast<uint8_t>(i + 1));
            owners = 4;
            uploads = readers = true;
        };
        const auto read = [&] {
            boundary.begin_prefill(drain, reclaim);
            prefill = residual = true;
            check(!uploads && !readers && owners == 0, "prefill exposed old owners");
            for (size_t i = 0; i < 3; ++i) // three residual calls, queued before compute finishes
                std::fill_n(rows.data() + i * 19, 19, static_cast<uint8_t>(i + 32));
        };
        decode();
        read();
        // Cancel or throw before completion: next decode independently drains both streams.
        decode();
        check((order == std::vector<char>{'u','d','r','c'}), "decode/read/cancel fence order");
        read();
        read(); // a new prefill after an interrupted prefill also fences old residual work
        boundary.drain(drain);
        check((order == std::vector<char>{'u','d','r','c','u','d','r','c','u','d','r','c'}),
              "repeated/cancelled read phase order");
        for (size_t i = 0; i < 57; ++i)
            check(rows[i] == i / 19 + 32, "residual bytes lost across reclaim");
        for (size_t i = 0; i < slot; ++i) check(stage[i] == 0x71, "exchange scratch overwritten");
        for (size_t i = slot * 3; i < stage.size(); ++i) check(stage[i] == 0x71, "staging tail overwritten");

        boundary.begin_prefill(drain, [] {});
        rejects([&] { boundary.drain([] { throw std::runtime_error("injected unresolved residual transfer"); }); });
        bool retried = false;
        rejects([&] { boundary.drain([&] { retried = true; }); });
        rejects([&] { boundary.begin_prefill([&] { retried = true; }, [&] { retried = true; }); });
        check(!retried, "failed residual fence did not poison the loan");
        ResidentRowsFence failed_reclaim;
        rejects([&] { failed_reclaim.begin_prefill([] {}, [] { throw std::runtime_error("staging upload fence"); }); });
        rejects([&] { failed_reclaim.check(); });
        for (const int submitted : {0, 1}) {
            ResidentRowsFence upload;
            bool reserved = false, retried_upload = false;
            int sent = 0;
            rejects([&] {
                ResidentRowsFailureScope operation(&upload);
                reserved = true; // kAsked published before preparation or any H2D
                sent = submitted; // none, or partial work before the arrival event
                // The real upload scope also catches allocation failure while
                // its caller cannot allocate or publish a diagnostic string.
                throw std::bad_alloc();
            });
            check(reserved && sent == submitted && upload.failed(), "upload error did not latch without allocations");
            rejects([&] { ResidentRowsFailureScope operation(&upload); retried_upload = true; });
            check(!retried_upload, "worker reentered a failed upload");
        }
        ResidentRowsFence early_drop;
        rejects([&] {
            ResidentRowsFailureScope operation(&early_drop);
            throw std::runtime_error("early staging upload wait failed"); // before begin_prefill
        });
        check(early_drop.failed(), "early reclaim failure escaped the operation scope");
        rejects([&] { early_drop.begin_prefill([] {}, [] {}); });
        ResidentRowsFence clean_stop;
        {
            ResidentRowsFailureScope operation(&clean_stop);
            clean_stop.begin_prefill([] {}, [] {});
            clean_stop.drain([] {});
        }
        check(!clean_stop.failed(), "ordinary cancellation incorrectly poisoned the worker");
        std::puts("resident cache grid and ordered row-loan ownership: PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
