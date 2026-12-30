// src/poly/main.cpp - strata-poly: GLM 5.3 Flash from its GGUF.
//
//   strata-poly --model M.gguf --tokens 1,2,3 [--max-new N]   one prompt; prints the generated ids
//   strata-poly --model M.gguf --serve                        the line protocol serve/server.py speaks
//
// The protocol is the one `strata --serve` speaks (src/program/generate.cpp): GEN, GENI for a prompt with pictures,
// STOP and QUIT in, and RESUME, PP, T, DONE and ERR out.
#include "conversations.hpp"
#include "engine.hpp"
#include "checkpoint_identity.hpp"
#include "mimo2_attn.hpp"
#include "transfer_audit_cuda.hpp"
#include "guesses.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"

#ifdef STRATA_POLY_CUDA_PROFILER
#include <cuda_profiler_api.h>
#endif
#ifdef STRATA_GPU_PHASE_PROBE
#include "gpu_phase_probe.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef far   // a word of this file's
#endif

#ifndef STRATA_VERSION
#define STRATA_VERSION "dev"
#endif

namespace {

using strata::poly::CacheOptions;
using strata::poly::Conversations;
using strata::poly::Engine;
using strata::poly::Guesses;
using strata::poly::KvFmt;
using strata::poly::Options;
using strata::poly::SessionFile;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// serve() saves the experts' use after its first answer and then after an answer when the last save is this long
// ago, and not only when it is told to quit: a server that is ended on Windows takes its engine with it at once.
// A save is a file of some 40 KB and a rename.
constexpr double kProfileSaveMs = 10000.0;

// The most tokens of a window whose guesses are the block's: the token the model has and three guesses, each
// from the one before.  A repeat of the conversation may fill a longer window (Options::window), and so may a
// model whose guesses come together (Engine::guesses_at_once()).
constexpr int kBlockWindow = 4;

// A window longer than that is for a copy: a repeat of the conversation whose match is this many tokens or more.
// A repeat of a few tokens is in any text, and what followed it there is seldom what follows here for long.
constexpr int kCopyMatch = 8;

// With batch slots a prompt is read in pieces: between two, a BYIELD can stop the read and the slots write for half
// the time the piece took.  A piece is a call (max_rows()) while slots write, so that they are not held up long,
// and this many calls while none does, as Strata's engine reads its chunks.
constexpr int kPiece = 8;

struct Sampling {
    float temperature = 0.f;   // 0: the most likely token
    float top_p = 1.f, min_p = 0.f;
    int top_k = 20;            // 0: no limit
    int penalty_last_n = 0;
    float penalty_repeat = 1.f, penalty_freq = 0.f, penalty_present = 0.f;
    unsigned long long seed = 0;
};

// llama.cpp's sampler chain in its default order: penalties, top-k, top-p, min-p, temperature, then the draw.
class Sampler {
public:
    int pick(const float* logits, int n_vocab, const Sampling& s, const std::vector<int32_t>& history,
             std::mt19937_64& rng) {
        if (penalizes(s)) {
            pen_.assign(logits, logits + n_vocab);
            penalize(s, history);
            logits = pen_.data();
        }
        if (s.temperature <= 0.f) return strata::poly::most_likely(logits, n_vocab);

        // The k best, the best first and of equals the lower id.  A token is a candidate only when it beats the
        // worst of the k so far, which is the heap's first; most of a vocabulary never does.
        auto by_logit = [](const Cand& a, const Cand& b) { return a.logit != b.logit ? a.logit > b.logit : a.id < b.id; };
        const size_t k = s.top_k > 0 ? std::min((size_t) s.top_k, (size_t) n_vocab) : (size_t) n_vocab;
        cand_.clear();
        for (int i = 0; i < n_vocab; ++i) {
            if (cand_.size() == k) {
                if (!(logits[i] > cand_.front().logit)) continue;   // an equal with a higher id is no better
                std::pop_heap(cand_.begin(), cand_.end(), by_logit);
                cand_.back() = {logits[i], i};
            } else {
                cand_.push_back({logits[i], i});
            }
            std::push_heap(cand_.begin(), cand_.end(), by_logit);
        }
        std::sort_heap(cand_.begin(), cand_.end(), by_logit);

        if (s.top_p < 1.f) {
            softmax();
            double cum = 0.0;
            size_t keep = cand_.size();
            for (size_t i = 0; i < cand_.size(); ++i) {
                cum += p_[i];
                if (cum >= s.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            cand_.resize(keep);
        }
        if (s.min_p > 0.f) {
            const float floor = cand_[0].logit + std::log(s.min_p);
            size_t keep = 1;
            while (keep < cand_.size() && cand_[keep].logit >= floor) ++keep;
            cand_.resize(keep);
        }
        for (Cand& c : cand_) c.logit /= s.temperature;
        softmax();
        return cand_[std::discrete_distribution<size_t>(p_.begin(), p_.end())(rng)].id;
    }

private:
    struct Cand {
        float logit;
        int id;
    };

    static bool penalizes(const Sampling& s) {
        return s.penalty_last_n != 0 &&
               (s.penalty_repeat != 1.f || s.penalty_freq != 0.f || s.penalty_present != 0.f);
    }

    // on pen_, the logits' copy
    void penalize(const Sampling& s, const std::vector<int32_t>& history) {
        const size_t n = s.penalty_last_n < 0 ? history.size() : std::min(history.size(), (size_t) s.penalty_last_n);
        seen_.clear();
        for (size_t i = history.size() - n; i < history.size(); ++i) ++seen_[history[i]];
        for (const auto& [id, count] : seen_) {
            float& l = pen_[(size_t) id];
            l = l <= 0.f ? l * s.penalty_repeat : l / s.penalty_repeat;
            l -= (float) count * s.penalty_freq + s.penalty_present;
        }
    }

    void softmax() {
        p_.resize(cand_.size());
        float mx = cand_[0].logit;
        for (const Cand& c : cand_) mx = std::max(mx, c.logit);
        double sum = 0.0;
        for (size_t i = 0; i < cand_.size(); ++i) sum += p_[i] = std::exp((double) (cand_[i].logit - mx));
        for (double& p : p_) p /= sum;
    }

    std::vector<Cand> cand_;
    std::vector<float> pen_;
    std::vector<double> p_;
    std::unordered_map<int32_t, int> seen_;
};

bool parse_ids(const char* s, std::vector<int32_t>& out) {
    out.clear();
    while (*s == ' ') ++s;
    while (*s != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v < 0 || v > INT32_MAX) return false;
        out.push_back((int32_t) v);
        s = end;
        while (*s == ' ') ++s;
        if (*s == ',') ++s;
        else if (*s != '\0') return false;
    }
    return !out.empty();
}

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// A request's pictures: strata-vision's records (tools/vision/strata_vision.cpp), one after the other in the
// order of the prompt.
struct Pictures {
    std::vector<float> rows;
    std::vector<strata::poly::Image> at;
};

// Reads a request's pictures and finds their places: each takes the next run of `pad` in ids, a token a row.
// Those ids then become numbers below zero made from the picture, so that the conversation cache tells a picture
// from another one of the same size.  Returns what is wrong, or nothing.
std::string take_pictures(const std::string& path, int32_t pad, int n_embd, std::vector<int32_t>& ids, Pictures* out) {
    struct Record { int n, nx; size_t off, at; };
    std::vector<Record> records;
    if (out) *out = Pictures{};
    struct Close { void operator()(FILE* file) const { std::fclose(file); } };
    std::unique_ptr<FILE, Close> f(std::fopen(path.c_str(), "rb"));
    if (!f) return "cannot open " + path;
    size_t i = 0;
    for (;;) {
        int32_t hdr[5];
        const size_t got = std::fread(hdr, 1, sizeof hdr, f.get());
        if (!got && std::feof(f.get())) break;
        if (got != sizeof hdr || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > 1 << 20 ||
            hdr[2] < 1 || hdr[3] < 1 || (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != n_embd)
            return "bad embeddings file (expected strata-vision records of width " + std::to_string(n_embd) + ")";
        const int n = hdr[1], nx = hdr[2];
        while (i < ids.size() && ids[i] != pad) ++i;
        for (int j = 0; j < n; ++j)
            if ((size_t) j >= ids.size() - i || ids[i + (size_t) j] != pad)
                return "picture " + std::to_string(records.size() + 1) + " has " + std::to_string(n) +
                       " rows and the prompt fewer places for it";
        const size_t count = (size_t) n * n_embd;
        const int32_t grid[2] = {n, nx};
        uint64_t h = fnv1a(grid, sizeof grid);
        if (out) {
            const size_t off = out->rows.size();
            out->rows.resize(off + count);
            float* rows = out->rows.data() + off;
            if (std::fread(rows, sizeof(float), count, f.get()) != count) return "short embeddings file";
            h = fnv1a(rows, count * sizeof(float), h);
            records.push_back({n, nx, off, i});  // install the pointers after the last resize
        } else {
            // AUTORESTOREI: compare the very same native identities without a second resident image tensor.
            uint8_t buf[16384];
            for (size_t left = count * sizeof(float); left;) {
                const size_t part = std::min(left, sizeof buf);
                if (std::fread(buf, 1, part, f.get()) != part) return "short embeddings file";
                h = fnv1a(buf, part, h);
                left -= part;
            }
        }
        for (int j = 0; j < n; ++j)
            ids[i + j] = -1 - (int32_t) ((h + (uint64_t) j * 0x9E3779B97F4A7C15ull) >> 33);
        i += n;
    }
    if (std::find(ids.begin() + (std::ptrdiff_t) i, ids.end(), pad) != ids.end())
        return "the prompt has more pictures than the embeddings file";
    if (!ids.empty() && ids.back() < 0) return "a prompt cannot end in a picture";
    if (out) for (const Record& r : records)
        out->at.push_back({(int64_t) r.at, r.n, r.nx, out->rows.data() + r.off});
    return {};
}

// stdin on its own thread, so a STOP is seen while a request runs
class Lines {
public:
    Lines() : th_([this] { read(); }) { th_.detach(); }

    std::string pop() {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [this] { return !q_.empty(); });
        std::string s = std::move(q_.front());
        q_.pop_front();
        return s;
    }
    /// The next line when there is one.
    bool try_pop(std::string& s) {
        std::lock_guard<std::mutex> l(m_);
        if (q_.empty()) return false;
        s = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    /// The lines waiting that start with `head`, out of the queue, the others left in their order.
    std::vector<std::string> take(const char* head) {
        std::lock_guard<std::mutex> l(m_);
        std::vector<std::string> out;
        for (auto it = q_.begin(); it != q_.end();) {
            if (it->rfind(head, 0) == 0) {
                out.push_back(std::move(*it));
                it = q_.erase(it);
            } else {
                ++it;
            }
        }
        return out;
    }

    std::atomic<bool> stop{false};

private:
    void read() {
        std::string l;
        while (std::getline(std::cin, l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP") stop.store(true);
            else push(l);
        }
        push("QUIT");
    }
    void push(std::string s) {
        { std::lock_guard<std::mutex> l(m_); q_.push_back(std::move(s)); }
        cv_.notify_one();
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    std::thread th_;
};

// What the conversation cache is told on the command line.
struct CacheFlags {
    CacheOptions o;
    long long min_free_mib = 2560;       // parking leaves this much physical RAM free
    long long min_save_free_mib = 4096;  // a session save and the disk, this much between them
    bool park_auto = false;          // --conversation-cache-mib auto: park_mib from the RAM free once loaded
};

// The Qwen engine's (strata::core's) bounded allowances for the line protocol's session steps: 60 s plus one
// second per 4 MiB (a slow disk or network folder at 4 MiB/s), at most an hour.
int64_t session_phase_limit_s(uint64_t bytes) {
    return std::min<int64_t>(3600, 60 + (int64_t) (bytes >> 22));
}

struct Session {
    Engine& engine;
    std::vector<int32_t> eos;
    CacheFlags flags;
    Conversations<Engine> kept;   // the conversation in the engine, and the parked ones
    Sampler sampler;
    std::mt19937_64 rng{std::random_device{}()};
    const std::vector<int32_t>* follow = nullptr;   // --follow: the answer's tokens, taken in place of the picks
    const float* picked_from = nullptr;             // the logits of the last token picked
    long long asked = 0, reused = 0;   // prompt tokens of every request, and those of them not read again
    // Guesses at the tokens to come, checked a window at a time (Engine::window).  They come from the block some
    // files carry for it (Engine::draft), and from the conversation: when the last tokens repeat an earlier stretch
    // of it, what followed there is the guess.  The policy learns from the windows so far, their hits and their
    // time, which of the two pays.  It and the repeats are the other engine's (strata/spec).
    int most;                             // the tokens of a window at most; 1: no guesses
    bool look;                            // guess from repeats
    strata::spec::SuffixDrafter repeats;
    strata::spec::DraftPolicy policy;
    Guesses guesses;                      // whether the block is asked in a round, and for how many (guesses.hpp)
    bool trace_policy = [] {
        const char* v = std::getenv("STRATA_TRACE_DRAFT_POLICY");
        return v && std::strcmp(v, "1") == 0;
    }();
    int piece_calls = kPiece;             // generate()'s pieces when it is given `between`

    Session(Engine& e, std::vector<int32_t> eos_ids, const CacheFlags& f, int lookup)
        : engine(e), eos(std::move(eos_ids)), flags(f), kept(e, with_floor(f, e.max_context())),
          most(lookup > 0 || e.drafts() ? std::min<int>(e.max_window(), strata::spec::DraftPolicy::kMaxT) : 1),
          look(lookup > 0 && most > 1),
          repeats(std::max(lookup, 3), 64, (size_t) e.max_context() + 4096),
          policy(most, 0.03, [] {
              const char* v = std::getenv("STRATA_REFRESH_DRAFT_COSTS");
              return v && std::strcmp(v, "1") == 0;
          }()) {}

    static CacheOptions with_floor(const CacheFlags& f, int max_context) {
        CacheOptions o = f.o;
        o.log = stderr;
        o.restore_wait = [](const char* phase, uint64_t bytes) {
            std::printf("SWAIT %s %lld\n", phase, (long long)session_phase_limit_s(bytes));
            std::fflush(stdout);
        };
        o.restore_max_tokens = (uint64_t) max_context;
        o.restore_floor_bytes = (uint64_t) f.min_free_mib << 20;
        o.restore_available = [] { return strata::core::available_host_bytes(); };
        o.session_min_free_bytes = (uint64_t) f.min_save_free_mib << 20;
        o.admit = [floor = (uint64_t) f.min_free_mib << 20](size_t bytes) {
            return strata::core::conversation_memory_admit(strata::core::available_host_bytes(), bytes, floor);
        };
        return o;
    }

    bool is_eos(int32_t t) const { return std::find(eos.begin(), eos.end(), t) != eos.end(); }

    struct Result {
        int64_t produced = 0, resume = 0, read = 0;
        int64_t prompt_end = 0, saved_end = 0;
        int64_t gave_way = -1;   // where `between` stopped the read
        int64_t guessed = 0, guessed_right = 0;
        double prompt_ms = 0, decode_ms = 0;
        const char* finish = "length";
    };

    // Reads the prompt and generates.  on_token gets every token, the end-of-sequence one included.  The rows of
    // the prompt's pictures have ids below zero (take_pictures()); `pad` is the token they stand in for.
    // `between`, when given, reads the prompt in pieces of piece_calls calls and is asked after each but the last
    // one, with where the read is: false stops it there, as a cancel does, and the conversation holds what was read.
    template<class OnToken, class OnProgress>
    Result generate(const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad,
                    const std::vector<int64_t>& checkpoints,
                    int64_t max_new, const Sampling& s, const std::atomic<bool>& stop, OnToken on_token,
                    OnProgress on_progress, const std::function<bool(int64_t)>* between = nullptr, bool milestone = false,
                    const std::vector<int64_t>* retain = nullptr, bool end_mode = false) {
        Result r;
        const int64_t n = (int64_t) ids.size();
        Clock::time_point t0 = Clock::now(), shown = t0;   // bringing a parked conversation back is prompt time
        engine.images(pictures.at.data(), (int) pictures.at.size());
        r.resume = kept.resume(ids, &checkpoints, end_mode ? retain : nullptr);
        if (const size_t freed = engine.trim_kv(n)) {
            const int had = engine.cached_experts();
            engine.mind_vram();
            std::fprintf(stderr, "strata-poly: the attention caches gave back %.2f GiB that this request and the one "
                                 "before do not reach; the expert cache %d -> %d experts\n",
                         double(freed) / double(1ull << 30), had, engine.cached_experts());
        }
        strata::poly::audit::set_phase("prefill");
        asked += n;
        reused += r.resume;
        on_progress(r.resume, n, 0.0, true);
        if (s.seed != 0) rng.seed(s.seed);

        // The last token goes in alone, for the logits that come with it.  The tokens before it go in as many at
        // a time as the engine takes.  A prompt without pictures goes in several calls' worth at once, which the
        // engine reads faster than the calls (read()), and the checkpoints due inside are the engine's to write.
        // One with pictures goes in a call at a time up to the next checkpoint, a picture whole.
        const bool text = pictures.at.empty();
        std::vector<std::pair<int64_t, uint8_t*>> due;
        std::vector<Engine::Mark> marks;
        for (int64_t i = r.resume; i < n;) {
            if (stop.load()) {
                r.finish = "cancel";
                break;
            }
            const bool last = i == n - 1;
            const int64_t most = between ? (int64_t) piece_calls * engine.max_rows() : INT64_MAX;
            const int64_t room = std::min<int64_t>({n - 1 - i, text ? engine.max_read() : engine.max_rows(), most});
            const int64_t m = last ? 1 : text ? room : engine.whole(i, kept.until_checkpoint(i, room));
            kept.before(i, last, milestone ? retain : nullptr);
            if (text && !last) {
                kept.inside(i, m, due);
                marks.clear();
                for (const auto& d : due) marks.push_back({(int) d.first, d.second});
                // A long prompt is one read.  Between its layers the read says how far it is, and a request that
                // was stopped gives it up there: the conversation is then at its last checkpoint.
                const std::function<bool(int, int)> turn = [&](int done, int of) {
                    if (stop.load()) return false;
                    if (ms_since(shown) >= 500.0) {
                        on_progress(i + m * done / of, n, ms_since(t0), false);
                        shown = Clock::now();
                    }
                    return true;
                };
                if (!engine.read(ids.data() + i, (int) m, marks.data(), (int) marks.size(), &turn)) {
                    kept.rewind();
                    r.finish = "cancel";
                    break;
                }
            } else {
                if (last) engine.end_read();   // the last token, as the answer's, with the whole expert cache
                engine.eval(ids.data() + i, (int) m, last);
            }
            kept.read(ids.data() + i, m);
            i += m;
            r.read += m;
            if (ms_since(shown) >= 500.0 || last) {
                on_progress(i, n, ms_since(t0), false);
                shown = Clock::now();
            }
            if (between && i < n - 1 && !(*between)(i)) {
                r.gave_way = i;
                r.finish = "cancel";
                break;
            }
        }
        engine.end_read();
        if (end_mode && std::strcmp(r.finish, "cancel") != 0)
            r.prompt_end = kept.full_prompt_was(n);
        else kept.prompt_was(n, milestone && std::strcmp(r.finish, "cancel") != 0, retain);
        r.prompt_ms = ms_since(t0);
        if (std::strcmp(r.finish, "cancel") == 0) return r;

        strata::poly::audit::set_phase("decode");
        t0 = Clock::now();
        // Buffer numeric diagnostics until decode_ms is sealed. No prompt or token IDs are logged.
        struct PolicyRound {
            int offered, match, chosen = 0, accepted = 0;
            bool lookup = false, setup = false;
            double q, elapsed = 0, counted = 0;
            double cost[9] = {}, samples[9] = {}, age[9] = {};
        };
        std::vector<PolicyRound> policy_trace;
        std::vector<int32_t> history = kept.seq();
        std::replace_if(history.begin(), history.end(), [](int32_t t) { return t < 0; }, pad);
        if (look) {
            repeats.reset();
            repeats.append(history.data(), history.size());
        }
        const auto pick = [&](const float* logits) {
            picked_from = logits;
            if (follow && r.produced < (int64_t) follow->size()) return (*follow)[(size_t) r.produced];
            return (int32_t) sampler.pick(logits, engine.n_vocab(), s, history, rng);
        };
        // Shows a token.  False when the answer ends with it.
        const auto show = [&](int32_t t) {
            on_token(t);
            ++r.produced;
            history.push_back(t);
            if (look) repeats.append(t);
            if (is_eos(t)) r.finish = "stop";
            else if (stop.load()) r.finish = "cancel";
            else return r.produced < max_new;
            return false;
        };
        if (max_new > 0) {
            int32_t w[strata::spec::DraftPolicy::kMaxT], d[strata::spec::DraftPolicy::kMaxT];
            const int block_window = engine.guesses_at_once() ? most : kBlockWindow;
            int32_t t = pick(engine.logits());   // picked, and not shown yet
            while (show(t)) {
                // t goes into the model now, and with it guesses at what follows when there are any that pay
                const Clock::time_point round = Clock::now();
                const int span = engine.compact_graphs() ? (int) std::min<int64_t>(most, max_new - r.produced) : most;
                const bool room = engine.pos() + span <= engine.max_context();
                const int offered = look && room ? repeats.propose(span - 1, w + 1) : 0;
                const int match = repeats.last_match();
                const int widest = match >= kCopyMatch ? span : std::min(span, block_window);   // this round's window
                const int k = std::min(offered, widest - 1);
                if (trace_policy) {
                    PolicyRound sample{};
                    sample.offered = k;
                    sample.match = match;
                    sample.q = policy.lookup_rate(match);
                    for (int j = 1; j <= most; ++j) {
                        sample.cost[j] = policy.cost_ms(j);
                        sample.samples[j] = policy.cost_samples(j);
                        sample.age[j] = policy.cost_age(j);
                    }
                    policy_trace.push_back(sample);
                }
                // A repeat that fills the window, from a match of a length that has been right nine times in ten,
                // is taken as it is: the block would mostly say the same, and asking it takes time.  Otherwise the
                // block guesses, each guess from the one before, while a guess more pays (Guesses).
                const bool blocks = engine.drafts() && room && !(k == widest - 1 && policy.lookup_rate(match) >= 0.9);
                const bool ask = guesses.begin(blocks, policy, engine.mimo_dflash_enabled());
                // the round's time, as the policy counts it: a window of `in` tokens wrote n of them
                const auto count = [&](int in, int n) {
                    const double elapsed = ms_since(round);
                    const bool setup = engine.took_record();
                    const double counted = guesses.end(in, n, elapsed, setup);
                    if (trace_policy) {
                        auto& sample = policy_trace.back();
                        sample.chosen = in;
                        sample.accepted = n - 1;
                        sample.elapsed = elapsed;
                        sample.counted = counted;
                        sample.setup = setup;
                    }
                    return counted;
                };
                strata::spec::DraftPolicy::Pick use = policy.choose(1, k, match);
                if (ask) {
                    int n_d = 0;
                    for (int32_t from = t; n_d < std::min(span, block_window) - 1 && guesses.wants(n_d); from = d[n_d++]) {
                        float p = 0.f;
                        const Clock::time_point asked_at = Clock::now();
                        d[n_d] = engine.draft(from, n_d, &p);
                        if (!guesses.takes(n_d, p, ms_since(asked_at))) break;
                    }
                    use = policy.choose(1 + n_d, k, match);
                }
                if (trace_policy) policy_trace.back().lookup = use.lookup;
                if (use.t == 1) {
                    engine.eval(&t, 1, true);
                    kept.read(&t, 1);
                    t = pick(engine.logits());
                    policy.observe(false, 1, 0, 0, count(1, 1));
                    continue;
                }
                w[0] = t;
                if (!use.lookup) std::copy(d, d + use.t - 1, w + 1);
                engine.window(w, use.t);
                // logits_of(i) is what follows w[i].  A guess that is what was picked has been through the model
                // already; the token an answer ends with is shown and never fed, as without guesses.
                int right = 0;
                bool more = true;
                t = pick(engine.logits_of(0));
                while (right < use.t - 1 && t == w[right + 1] && (more = show(t))) t = pick(engine.logits_of(++right));
                strata::poly::audit::count("speculation-offered", use.t - 1);
                strata::poly::audit::count("speculation-accepted", right);
                strata::poly::audit::count("speculation-rejected", use.t - 1 - right);
                engine.keep(right + 1);
                kept.read(w, right + 1);
                r.guessed += use.t - 1;
                r.guessed_right += right + (more ? 0 : 1);
                policy.observe(use.lookup, use.t, right, match, count(use.t, right + 1));
                if (!more) break;
            }
        }
        r.decode_ms = ms_since(t0);
        if (end_mode) r.saved_end = kept.full_end();
        if (trace_policy) {
            std::fprintf(stderr, "strata-poly: draft-policy begin produced=%lld rounds=%zu decode_ms=%.3f\n",
                         (long long) r.produced, policy_trace.size(), r.decode_ms);
            for (size_t i = 0; i < policy_trace.size(); ++i) {
                const auto& x = policy_trace[i];
                std::fprintf(stderr, "strata-poly: draft-policy round=%zu offered=%d match=%d q=%.6f chosen=%d lookup=%d accepted=%d setup=%d elapsed_ms=%.3f counted_ms=%.3f costs=",
                             i, x.offered, x.match, x.q, x.chosen, x.lookup, x.accepted, x.setup, x.elapsed, x.counted);
                for (int j = 1; j <= most; ++j)
                    std::fprintf(stderr, "%s%d:%.3f/%.0f/%.0f", j == 1 ? "" : ",", j, x.cost[j], x.samples[j], x.age[j]);
                std::fputc('\n', stderr);
            }
            std::fprintf(stderr, "strata-poly: draft-policy end\n");
        }
        return r;
    }
};

// GEN <max_new> [key=value ...] <id,id,...>, or GENI with the file of the prompt's pictures ahead of the ids and
// the key image_pad, the token whose runs in the ids are the pictures' places. `checkpoints` holds semantic chat
// boundary positions, as token-prefix lengths, supplied by the server after rendering the template.
bool parse_gen(const std::string& line, long long& max_new, Sampling& s, int32_t& pad, std::vector<int64_t>& checkpoints,
               std::string& pictures, std::vector<int32_t>& ids, bool& milestone, std::vector<int64_t>& retain, bool& end_mode) {
    const bool geni = line.rfind("GENI ", 0) == 0;
    char* p = nullptr;
    max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &p, 10);
    if (max_new < 1) return false;
    pad = -1;
    checkpoints.clear();
    retain.clear();
    milestone = false;
    end_mode = false;
    for (;;) {   // key=value tokens, then the file and the ids
        while (*p == ' ') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ' ') ++p;
        const std::string tok(start, (size_t) (p - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            p = const_cast<char*>(start);
            break;
        }
        const std::string key = tok.substr(0, eq);
        const char* v = tok.c_str() + eq + 1;
        if (key == "temperature") s.temperature = std::strtof(v, nullptr);
        else if (key == "top_p") s.top_p = std::strtof(v, nullptr);
        else if (key == "top_k") s.top_k = std::atoi(v);
        else if (key == "min_p") s.min_p = std::strtof(v, nullptr);
        else if (key == "penalty_last_n") s.penalty_last_n = std::atoi(v);
        else if (key == "penalty_repeat") s.penalty_repeat = std::strtof(v, nullptr);
        else if (key == "penalty_freq") s.penalty_freq = std::strtof(v, nullptr);
        else if (key == "penalty_present") s.penalty_present = std::strtof(v, nullptr);
        else if (key == "seed") s.seed = std::strtoull(v, nullptr, 10);
        else if (key == "image_pad") pad = (int32_t) std::atoi(v);
        else if (key == "milestone") milestone = std::string_view(v) == "1";
        else if (key == "end_mode") end_mode = std::string_view(v) == "1";
        else if (key == "checkpoints" || key == "retain") {
            auto& points = key == "retain" ? retain : checkpoints;
            const char* q = v;
            while (*q != '\0') {
                char* end = nullptr;
                const long long at = std::strtoll(q, &end, 10);
                if (end == q || at < 1) return false;
                points.push_back(at);
                if (*end == '\0') break;
                if (*end != ',') return false;
                q = end + 1;
            }
        }
        // other keys belong to the other engine and are skipped
    }
    pictures.clear();
    if (geni) {
        const char* end = end_mode ? std::strrchr(p, ' ') : std::strchr(p, ' ');
        if (!end || end == p || pad < 0) return false;
        pictures.assign(p, (size_t) (end - p));
        p = const_cast<char*>(end);
    }
    return parse_ids(p, ids);
}

// A batch slot (--batch): a request that goes on in a sequence of its own, slot b in sequence b + 1, written with
// the others a token each at a time (Engine::step()).  Its prompt is read in sequence 0, which the conversation
// cache knows, and copied over.
struct Slot {
    bool active = false, stop = false;
    int32_t next = 0;               // picked and not fed yet
    long long produced = 0, max_new = 0;
    Sampling s;
    std::mt19937_64 rng{std::random_device{}()};
    std::vector<int32_t> held;      // what its sequence has read: the prompt and the tokens fed since
    Clock::time_point t0;
};

int serve(Session& ss, const Options& o) {
    Engine& engine = ss.engine;
    std::vector<Slot> slots((size_t) engine.sequences() - 1);
    engine.trim();
    std::printf("INFO context=%d expert_slots=%d expert_cache_mib=%lld pool_workers=%d conversation_cache_mib=%lld "
                "conversation_cache_slots=%d conversation_cache_min_free_mib=%lld vram_free_mib=%lld vram_elastic=%d "
                "batch_slots=%d engine=" STRATA_VERSION "\n",
                engine.max_context(), engine.cached_experts(), (long long) (engine.cached_gib() * 1024.0),
                engine.threads(), (long long) ss.flags.o.park_mib, ss.flags.o.park_slots, ss.flags.min_free_mib,
                (long long) engine.vram_free_mib(), o.no_disk ? 0 : 1, (int) slots.size());
    if (!o.mimo_dflash.empty())
        std::printf("INFO speculation=dflash max_draft_tokens=%d\n", engine.max_window() - 1);
    if (!ss.flags.o.session_dir.empty())
        std::printf("INFO session_dir=%s session_max_mib=%lld\n", SessionFile::to_utf8(ss.flags.o.session_dir).c_str(),
                    (long long) ss.flags.o.session_max_mib);
    std::printf("READY %d stop poly_auto_v1 poly_milestones=%d poly_prompt_end_v1 poly_auto_images_v1 poly_disk_sessions_v1",
                engine.max_context(), ss.flags.o.checkpoints);
    if (ss.flags.o.session_identity_required) {
        const auto& identity = ss.flags.o.session_identity;
        const auto hint = identity.empty() ? std::string("unavailable") : strata::poly::checkpoint_hint(identity);
        std::printf(" poly_mimo_state_v1=%s", hint.c_str());
    }
    std::putchar('\n');
    std::fflush(stdout);

    static Lines lines;   // its thread may still be in a read when this function returns
    Pictures pictures;    // the engine reads the last request's until the next one's are set
    // the experts' use (--expert-profile): as if it was last saved long ago, so that the first answer saves it
    Clock::time_point saved = Clock::now() - std::chrono::milliseconds((long long) kProfileSaveMs);
    const auto writing = [&] {
        return std::any_of(slots.begin(), slots.end(), [](const Slot& sl) { return sl.active; });
    };
    // A token for every slot that writes: BT <slot> <token> each, and BDONE <slot> <produced> <finish> <ms> for a
    // slot that ends with it.  False when the engine failed, which leaves it in no known state.
    Sampler slot_sampler;
    std::vector<int> seqs;
    std::vector<int32_t> feed;
    std::vector<size_t> which;
    const auto step = [&] {
        seqs.clear();
        feed.clear();
        which.clear();
        for (size_t b = 0; b < slots.size(); ++b)
            if (slots[b].active) {
                seqs.push_back((int) b + 1);
                feed.push_back(slots[b].next);
                which.push_back(b);
            }
        try {
            engine.step(seqs.data(), feed.data(), (int) seqs.size());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata-poly: batch: %s\n", e.what());
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            return false;
        }
        for (size_t i = 0; i < which.size(); ++i) {
            Slot& sl = slots[which[i]];
            sl.held.push_back(feed[i]);
            const int32_t t = (int32_t) slot_sampler.pick(engine.logits_of((int) i), engine.n_vocab(), sl.s, sl.held, sl.rng);
            ++sl.produced;
            std::printf("BT %zu %d\n", which[i], (int) t);
            const char* fin = ss.is_eos(t) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                            : (long long) sl.held.size() + 2 > engine.max_context() ? "length" : nullptr;
            if (fin) {
                std::printf("BDONE %zu %lld %s %.1f\n", which[i], sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
            }
            sl.next = t;
        }
        std::fflush(stdout);
        return true;
    };
    // A prompt that goes on from what a slot's sequence holds, further than from what sequence 0 holds, starts
    // from a copy of that: a request that left its slot to write alone again (with guesses), or the next turn of
    // a conversation a slot answered.
    const auto from_slot = [&](const std::vector<int32_t>& ids) {
        const auto common = [&](const std::vector<int32_t>& a) {
            size_t n = 0;
            while (n < a.size() && n < ids.size() && a[n] == ids[n]) ++n;
            return n;
        };
        size_t best = slots.size(), most = common(ss.kept.seq());
        for (size_t b = 0; b < slots.size(); ++b) {
            const std::vector<int32_t>& h = slots[b].held;
            if (!h.empty() && h.size() < ids.size() && common(h) == h.size() && h.size() > most) best = b, most = h.size();
        }
        if (best == slots.size()) return;
        engine.bind(0);
        ss.kept.leave();
        engine.copy_seq((int) best + 1, 0);
        ss.kept.adopt(slots[best].held);
    };
    // Between two pieces of a prompt read (Session::generate()): BSTOPs that came meanwhile, a BYIELD <slot> that
    // stops the read there to wait in that slot (YIELDED <slot> <tokens read>), and the slots' tokens for half the
    // time the piece took.  A read gives way only to a slot that does not write, with text alone, and with more than
    // a piece left: the rest is read the same way after it.
    int admit = -1, gives_to = -1;
    long long ids_n = 0;
    bool text = true, failed = false;
    Clock::time_point piece_t0;
    const std::function<bool(int64_t)> between = [&](int64_t at) {
        for (const std::string& l : lines.take("BSTOP ")) {
            const int b = std::atoi(l.c_str() + 6);
            if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
        }
        int to = -1;
        for (const std::string& l : lines.take("BYIELD")) to = l.size() > 7 ? std::atoi(l.c_str() + 7) : -1;
        if (to >= 0 && to < (int) slots.size() && !slots[(size_t) to].active && (admit < 0 || to == admit) && text &&
            ids_n - at > (long long) engine.max_rows()) {
            gives_to = to;
            return false;
        }
        const double piece_ms = ms_since(piece_t0);
        const Clock::time_point t0 = Clock::now();
        while (writing() && ms_since(t0) < 0.5 * piece_ms)
            if (!step()) {
                failed = true;
                throw std::runtime_error("a batch step failed");
            }
        ss.piece_calls = writing() ? 1 : kPiece;
        piece_t0 = Clock::now();
        return true;
    };
    for (;;) {
        std::string line;
        if (!writing()) {
            line = lines.pop();
        } else if (!lines.try_pop(line)) {
            if (!step()) return 1;
            continue;
        }
        if (line == "QUIT") break;
        if (line.empty()) continue;
        // BSTOP <slot>: the slot ends with its next token.  BYIELD: a long read gives way to a shorter one in the
        // other engine only; this one reads it to its end.
        if (line.rfind("BSTOP ", 0) == 0) {
            const int b = std::atoi(line.c_str() + 6);
            if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            continue;
        }
        if (line.rfind("BYIELD", 0) == 0) continue;
        lines.stop.store(false);   // a STOP that came between requests is stale
        // SAVE <path> and RESTORE <path>: the line protocol's session files.  The server's auto checkpoints
        // write whole sessions to their store and come back with them.  The answers' shapes and refusal words
        // are the Qwen engine's (src/program/generate.cpp): the server reads the lines without caring which
        // engine speaks them, and the same store gives it both.
        const bool compare = line.rfind("AUTORESTORE ", 0) == 0 || line.rfind("AUTORESTOREI ", 0) == 0;
        const bool prompt_only = line.rfind("AUTOSAVE ", 0) == 0;
        if (compare || prompt_only || line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool want = prompt_only || line.rfind("SAVE ", 0) == 0;
            strata::poly::AutoRestore query;
            size_t start = prompt_only ? 9 : want ? 5 : 8;
            std::string path;
            try {
                if (!compare || (query.parse(line, engine.max_context(), start, engine.n_vocab()) &&
                    (query.picture.empty() || (engine.sees() && take_pictures(std::string(query.picture), query.pad,
                        engine.n_embd(), query.ids, nullptr).empty()))))
                    path = SessionFile::path_argument(line, start);
            } catch (const std::bad_alloc&) {
                std::printf("SERR memory 0 cannot allocate session command\n");
                std::fflush(stdout);
                continue;
            }
            const auto refuse = [](const char* kind, bool published, const std::string& reason) {
                std::printf("SERR %s %c %s\n", kind, published ? '1' : '0', reason.c_str());
            };
            // what the Qwen engine refuses on its own flags, with its own words
            if (compare && (o.batch > 0 || !o.layer_split.empty() || path.empty())) {
                // A protocol/feature mismatch says nothing about the file.
                std::printf("AUTOSKIP unsupported\n");
            } else if (o.batch > 0) {
                refuse("invalid", false, "session files do not support --batch (parallel requests)");
            } else if (!o.layer_split.empty()) {
                refuse("invalid", false, "session files do not support --layer-split");
            } else if (path.empty()) {
                refuse("invalid", false, "missing path");
            } else if (want) {
                bool published = false;
                size_t bytes = 0;
                try {
                    const auto p = SessionFile::from_utf8(path);
                    const std::filesystem::path dir = p.parent_path();
                    const std::string name = SessionFile::to_utf8(p.filename());
                    const std::filesystem::path home = dir.empty() ? std::filesystem::path(".") : dir;
                    if (name.empty()) {   // a path without a file name is not a file: no save
                        refuse("invalid", false, "missing path");
                    } else {
                        std::error_code ec;
                        const auto fs = std::filesystem::space(home, ec);
                        // A full-end SAVE has E already, and also writes previously backed
                        // rows. Enforce the space actually consumed by its packed staging file.
                        const bool packed_cap = !prompt_only && ss.kept.full_end_mode();
                        const uint64_t floor = (uint64_t) ss.flags.min_save_free_mib << 20;
                        const uint64_t ceiling = ec ? UINT64_MAX : fs.available > floor ? fs.available - floor : 0;
                        const size_t need = packed_cap ? 1 : ss.kept.save_bytes(prompt_only);
                        if (!ec && ceiling < need) {
                            std::fprintf(stderr, "strata-poly: the file needs %zu MiB, %lld of the disk besides; %s "
                                                 "has %llu MiB free\n",
                                         need >> 20, ss.flags.min_save_free_mib, path.c_str(),
                                         (unsigned long long) (fs.available >> 20));
                            refuse("storage", false, "the disk does not have the room the session file takes");
                        } else {
                            const Clock::time_point t0 = Clock::now();
                            std::printf("SWAIT capture %lld\n",   // the state comes off the device in one copy
                                        (long long) session_phase_limit_s(engine.state_bytes()));
                            std::fflush(stdout);
                            const char* flaw = nullptr;
                            std::vector<int64_t> written_marks;
                            const auto out = ss.kept.snapshot(home, name,
                                                             [&](uint64_t done, uint64_t total) {
                                                                 std::printf("SESSION %llu %llu\n",
                                                                             (unsigned long long) done,
                                                                             (unsigned long long) total);
                                                                 std::fflush(stdout);
                                                             },
                                                             bytes, published, &flaw, &written_marks, prompt_only,
                                                             packed_cap ? ceiling : UINT64_MAX);
                            if (out == strata::poly::Conversations<Engine>::SOut::empty) {
                                refuse("invalid", false, "no complete session to save");
                            } else if (out == strata::poly::Conversations<Engine>::SOut::checkpoint) {
                                refuse("invalid", false, flaw ? flaw : "a requested checkpoint state is missing");
                            } else if (out == strata::poly::Conversations<Engine>::SOut::memory) {
                                // "not enough RAM" in the reason: the server's own handler looks for those words
                                refuse("memory", false, "not enough RAM to save the session");
                            } else if (out == strata::poly::Conversations<Engine>::SOut::storage) {
                                refuse("storage", published,
                                       "the disk does not have the room the session file takes");
                            } else if (out == strata::poly::Conversations<Engine>::SOut::io) {
                                refuse("io", published,
                                       published ? "the file is saved whole, but its folder could not be flushed" :
                                                   flaw ? "the file could not be written: " + std::string(flaw) :
                                                          "the file could not be written");
                            } else {
                                std::fprintf(stderr, "strata-poly: session saved %zu bytes to %s in %.1f ms\n",
                                             bytes, path.c_str(), ms_since(t0));
                                std::printf("INFO session_checkpoints=");
                                for (size_t i = 0; i < written_marks.size(); ++i)
                                    std::printf("%s%lld", i ? "," : "", (long long) written_marks[i]);
                                std::printf("\nSAVED %lld %zu %.1f\n", (long long) ss.kept.save_depth(prompt_only), bytes,
                                            ms_since(t0));
                            }
                        }
                    }
                } catch (const std::bad_alloc&) {
                    refuse("memory", false, "not enough RAM to save the session");
                } catch (const strata::poly::Mimo2AttentionError& e) {
                    // A failed device capture is not an ordinary disk error; never retain a poisoned worker.
                    std::printf("FATAL capturing the session state: %s\n", e.what());
                    std::fflush(stdout);
                    return 1;
                } catch (const std::exception& e) {
                    refuse("io", false, e.what());
                }
            } else {
                // ALREADY-HELD short-circuit, the shape the Qwen engine answers RESTORE with: when the live
                // conversation IS this file's conversation at the file's depth, the sideload below would read
                // gigabytes to rebuild what this process already holds - and the staging it drops costs the
                // next prefill seconds of rewarming, which is what reads as a slow prompt.  The peek touches
                // the file's head only; any doubt falls through to the sideload, which reports refusals
                // exactly as it always did.
                bool touched = false;   // the engine's writes began: the answer to all failures after is fatal
                int64_t tokens = 0;
                size_t bytes = 0;
                std::string err;
                try {
                    std::error_code ec;
                    const auto source = SessionFile::from_utf8(path);
                    {
                        int64_t held_tokens = 0;
                        size_t held_bytes = 0;
                        const Clock::time_point t_hold = Clock::now();
                        if (!compare && ss.kept.holds_file(source, held_tokens, held_bytes)) {
                            std::fprintf(stderr, "strata-poly: session restore %s: the live session already holds it "
                                                 "(%lld tokens), nothing read\n",
                                         path.c_str(), (long long) held_tokens);
                            std::printf("RESTORED %lld %zu %.1f\n", (long long) held_tokens, held_bytes,
                                        ms_since(t_hold));
                            std::fflush(stdout);
                            continue;
                        }
                    }
                    const uint64_t file_bytes = std::filesystem::file_size(source, ec);
                    const Clock::time_point t0 = Clock::now();
                    std::printf("SWAIT read %lld\n",
                                (long long) session_phase_limit_s(ec ? 0 : file_bytes));
                    std::fflush(stdout);
                    strata::poly::Conversations<Engine>::SLoad in =
                        ss.kept.sideload(source, ss.flags.min_free_mib, err, tokens, bytes,
                                         touched, compare ? &query : nullptr);
                    if (in == Conversations<Engine>::SLoad::keep_live) {
                        std::printf("AUTOSKIP %lld %lld\n", (long long) query.live, (long long) query.candidate);
                    } else if (in != strata::poly::Conversations<Engine>::SLoad::ok) {
                        if (touched) {
                            std::printf("FATAL restoring the session file failed after the device state was "
                                        "changed: %s\n", err.c_str());
                            std::fflush(stdout);
                            return 1;
                        }
                        using Load = strata::poly::Conversations<Engine>::SLoad;
                        refuse(in == Load::no_ram ? "memory" : in == Load::io ? "io" :
                               in == Load::foreign ? "incompatible" : "invalid", false, err);
                    } else {
                        std::fprintf(stderr, "strata-poly: session restored %lld tokens, %zu bytes from %s in "
                                             "%.1f ms\n",
                                     (long long) tokens, bytes, path.c_str(), ms_since(t0));
                        std::printf("RESTORED %lld %zu %.1f\n", (long long) tokens, bytes, ms_since(t0));
                    }
                } catch (const std::exception& e) {   // the device state may have changed halfway: answer to none
                    std::fprintf(stderr, "strata-poly: session restore %s failed: %s\n", path.c_str(), e.what());
                    std::printf(touched ? "FATAL restoring the session file failed after the device state was "
                                          "changed: %s\n" :
                                          "SERR memory 0 %s\n",
                                e.what());
                    if (touched) {
                        std::fflush(stdout);
                        return 1;
                    }
                }
            }
            std::fflush(stdout);
            continue;
        }
        // BGEN <slot> <max_new> ... reads the prompt and picks its first token as GEN 1 does, then the request goes
        // on in that slot (BADM <slot> 1), or ends there (BADM <slot> 0)
        admit = -1;
        gives_to = -1;
        long long admit_max = 0;
        if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            const bool img = line[4] == 'I';
            char* e1 = nullptr;
            const long b = std::strtol(line.c_str() + (img ? 6 : 5), &e1, 10);
            char* e2 = nullptr;
            const long long mn = std::strtoll(e1, &e2, 10);
            if (b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || mn < 1 || e2 == e1) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", (int) slots.size());
                std::fflush(stdout);
                continue;
            }
            admit = (int) b;
            admit_max = mn;
            line = std::string(img ? "GENI 1" : "GEN 1") + e2;
        }
        long long max_new = 0;
        Sampling s;
        std::vector<int32_t> ids;
        int32_t pad = -1;
        std::vector<int64_t> checkpoints;
        std::string file;
        // VRAM [reserve_mib], the server's POST /v1/vram: the expert cache sized again between requests, to leave
        // that much VRAM to other programs; alone, back to what the engine started with
        if (line.rfind("VRAM", 0) == 0 && (line.size() == 4 || line[4] == ' ')) {
            if (o.no_disk) {
                std::printf("ERR VRAM: no-disk permanent expert placement cannot be resized\n");
                std::fflush(stdout);
                continue;
            }
            if (writing()) {
                std::printf("ERR VRAM: not while batch slots are writing\n");
                std::fflush(stdout);
                continue;
            }
            char* end = nullptr;
            const bool bare = line.find_first_not_of(' ', 4) == std::string::npos;
            const long long reserve = bare ? -1 : std::strtoll(line.c_str() + 4, &end, 10);
            if (!bare && (end == line.c_str() + 4 || reserve < 0 || reserve > (1LL << 24))) {
                std::printf("ERR expected: VRAM [reserve_mib]\n");
                std::fflush(stdout);
                continue;
            }
            try {
                const Clock::time_point t0 = Clock::now();
                const int before = engine.cached_experts();
                // The operator's resize is the one thing a freeze gives way to (STRATA_FREEZE_EXPERTS):
                // the cache it leaves is what every request after reads, and stays frozen again.
                engine.unfreeze_experts();
                engine.resize_cache((int) reserve);
                engine.refreeze_experts();
                const long long free_mib = (long long) engine.vram_free_mib();
                std::fprintf(stderr, "strata-poly: VRAM %d MiB kept free: the expert cache %d -> %d of %d experts "
                                     "(%.2f of %.2f GiB), %lld MiB free now, in %.0f ms\n",
                             engine.reserve_mib(), before, engine.cached_experts(), engine.full_experts(),
                             engine.cached_gib(), engine.full_gib(), free_mib, ms_since(t0));
                std::printf("VRAM reserve_mib=%d expert_slots=%d expert_slots_full=%d expert_cache_mib=%lld "
                            "expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%d\n",
                            engine.reserve_mib(), engine.cached_experts(), engine.full_experts(),
                            (long long) (engine.cached_gib() * 1024.0), (long long) (engine.full_gib() * 1024.0),
                            free_mib, engine.max_rows());
            } catch (const std::exception& e) {
                std::printf("ERR VRAM: %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if ((line == "EXCHANGE" || line.rfind("EXCHANGE ", 0) == 0) && std::getenv("STRATA_EXCHANGE_TEST_MODE")) {
            try {
                if (writing()) throw std::runtime_error("EXCHANGE: batch slots are active");
                const auto before = engine.exchange_stats();
                const int fault = line.size() > 8 ? std::atoi(line.c_str() + 8) : 0;
                if (fault < -1 || fault > 3) throw std::runtime_error("EXCHANGE fault must be -1..3");
                engine.exchange_test(fault);
                engine.print_exchange_stats(before);
                engine.print_memory("forced-exchange");
                std::printf("EXCHANGED %llu\n", (unsigned long long) engine.exchange_stats().completed);
            } catch (const std::exception& e) { std::printf("ERR EXCHANGE: %s\n", e.what()); }
            std::fflush(stdout);
            continue;
        }
        // Disk sessions: this engine speaks the line protocol's SAVE and RESTORE itself (see the handler above);
        // upstream's refusal of them (issue 114) is for engines that do not, and would break ours.
        if (line.rfind("GEN ", 0) != 0 && line.rfind("GENI ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> image_pad=<id> <file> <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        bool milestone = false, end_mode = false;
        std::vector<int64_t> retain;
        if (!parse_gen(line, max_new, s, pad, checkpoints, file, ids, milestone, retain, end_mode)) {
            std::printf("ERR bad request\n");
            std::fflush(stdout);
            continue;
        }
        const long long n = (long long) ids.size();
        if (n + max_new > engine.max_context()) {
            std::printf("ERR prompt (%lld tokens) + max_new (%lld) exceeds the context (%d)\n", n, max_new,
                        engine.max_context());
            std::fflush(stdout);
            continue;
        }
        if (std::any_of(ids.begin(), ids.end(), [&](int32_t t) { return t >= engine.n_vocab(); })) {
            std::printf("ERR a token id is outside the vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        std::string wrong;
        if (file.empty()) pictures = Pictures{};
        else if (!engine.sees()) wrong = "this model does not read pictures";
        else wrong = take_pictures(file, pad, engine.n_embd(), ids, &pictures);
        if (!wrong.empty()) {
            std::printf("ERR %s\n", wrong.c_str());
            std::fflush(stdout);
            continue;
        }

        end_mode = end_mode && slots.empty() && ss.flags.o.checkpoints > 0;
        const auto exchange_before = engine.exchange_stats();
        strata::poly::audit::begin_request();
        engine.reset_stage_stats();   // the staging counters are per request
        const strata::poly::Stats before = engine.stats();
        const bool trace_decode_costs = std::getenv("STRATA_TRACE_DECODE_COSTS") != nullptr;
        strata::poly::Stats decode_before = before, cache_interval = before;
        int64_t emitted = 0;
        auto cache_at = Clock::now();
        int64_t resume = 0;
        Session::Result r;
        int32_t first = -1;   // the token BGEN's read picks
#ifdef STRATA_POLY_CUDA_PROFILER
        // Capture decode kernels without tracing model loading or prompt processing.
        struct DecodeCapture {
            bool active = false;
            void start() {
                if (!active && std::getenv("STRATA_PROFILE_DECODE")) {
                    const auto status = cudaProfilerStart();
                    std::fprintf(stderr, "strata-poly: decode profiler start status=%d\n", (int) status);
                    active = status == cudaSuccess;
                }
            }
            void stop() {
                if (active) {
                    std::fprintf(stderr, "strata-poly: decode profiler stop status=%d\n", (int) cudaProfilerStop());
                    active = false;
                }
            }
            ~DecodeCapture() { stop(); }
        } capture;
#endif
        try {
            engine.bind(0);
            from_slot(ids);
            ids_n = n;
            text = pictures.at.empty();
            ss.piece_calls = writing() ? 1 : kPiece;
            piece_t0 = Clock::now();
            const int had = engine.cached_experts();
            if (engine.mind_vram())
                std::fprintf(stderr, "strata-poly: the expert cache %d -> %d experts (%.2f GiB) for the VRAM free "
                                     "now, %lld MiB left\n",
                             had, engine.cached_experts(), engine.cached_gib(), (long long) engine.vram_free_mib());
            checkpoints.erase(std::remove_if(checkpoints.begin(), checkpoints.end(), [&](int64_t at) {
                return at >= n - 1;
            }), checkpoints.end());
            r = ss.generate(
                ids, pictures, pad, checkpoints, max_new, s, lines.stop,
                [&](int32_t t) {
#ifdef STRATA_POLY_CUDA_PROFILER
                    if (first < 0) capture.start();
#endif
                    if (o.no_disk || trace_decode_costs) {
                        const strata::poly::Stats current = engine.stats();
                        if (emitted == 0) {
                            decode_before = cache_interval = current;
                            cache_at = Clock::now();
                        } else if (emitted % 128 == 0) {
                            const auto hits = current.gpu_experts - cache_interval.gpu_experts;
                            const auto misses = current.cpu_experts - cache_interval.cpu_experts;
                            std::fprintf(stderr, "strata-poly: expert-cache decode: tokens=%lld interval=128 "
                                                 "GPU=%lld CPU=%lld hit=%.2f%% uploads=%lld speed=%.2f tok/s\n",
                                         (long long) emitted, (long long) hits, (long long) misses,
                                         100.0 * double(hits) / double(std::max<int64_t>(1, hits + misses)),
                                         (long long) (current.swapped_experts - cache_interval.swapped_experts),
                                         128000.0 / std::max(0.001, ms_since(cache_at)));
                            cache_interval = current;
                            cache_at = Clock::now();
                        }
                        ++emitted;
                    }
                    first = t;
                    std::printf("T %d\n", (int) t);
                    std::fflush(stdout);
                },
                [&](int64_t at, int64_t total, double ms, bool first) {
                    if (first) {
                        resume = at;
                        std::printf("RESUME %lld\n", (long long) at);
                    } else {
                        // the last fields are the request's totals so far: a slow read is CPU experts or it is not
                        const strata::poly::Stats now = engine.stats();
                        std::printf("PP %lld %lld %.0f %.1f cpu_ms=%.0f route_ms=%.0f experts=%lld/%lld\n",
                                    (long long) at, (long long) total, ms,
                                    ms > 0.0 ? 1000.0 * (double) (at - resume) / ms : 0.0,
                                    now.cpu_ms - before.cpu_ms, now.route_wait_ms - before.route_wait_ms,
                                    (long long) (now.gpu_experts - before.gpu_experts),
                                    (long long) (now.cpu_experts - before.cpu_experts));
                    }
                    std::fflush(stdout);
                },
                slots.empty() ? nullptr : &between, milestone, &retain, end_mode);
#ifdef STRATA_POLY_CUDA_PROFILER
            capture.stop();
#endif
            if (r.gave_way >= 0) {
                engine.copy_seq(0, gives_to + 1);
                slots[(size_t) gives_to] = Slot{};
                slots[(size_t) gives_to].held = ss.kept.seq();
                std::printf("YIELDED %d %lld\n", gives_to, (long long) r.gave_way);
            }
        } catch (const std::exception& e) {
            if (failed) return 1;   // step() said ERR: the slots' sequences are in no known state
            if (engine.resident_rows_loan_failed() || dynamic_cast<const strata::poly::Mimo2AttentionError*>(&e)) {
                // A failed CUDA dispatch can leave a partially updated KV,
                // invalidated capture, or unfinished row/cache ownership transfer.
                // Do not recover by reusing any slot.
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                return 1;
            }
            // the engine's state is unknown now: the conversation it was reading is lost
            ss.kept.drop();
            try { engine.reset(); } catch (const std::exception&) {}
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            continue;
        }
        // STRATA_REQUEST_LINES=1: one stdout line per finished request, like Strata's own engine (the same summary, to
        // the log on stderr so echo_requests picks it up): prompts, cached, fresh tokens read, and both rates.  Any
        // drafts go in the tail (the server reads them from that; DONE below is what it uses for its figures).
        const double pp = r.prompt_ms > 0 ? 1000.0 * r.read / r.prompt_ms : 0.0;
        const double tg = r.decode_ms > 0 ? 1000.0 * r.produced / r.decode_ms : 0.0;
        std::fprintf(stderr, "strata serve: prompt %lld tokens = %lld reused + %lld read in %.0f ms (%.1f tok/s), %lld generated in %.0f ms (%.1f tok/s)",
                     n, (long long) r.resume, (long long) r.read, r.prompt_ms, pp, (long long) r.produced, r.decode_ms, tg);
        if (r.guessed > 0)   // MTP drafts: the ones guessed right of the total guesses made
            std::fprintf(stderr, ", drafts accepted %lld of %lld\n", (long long) r.guessed_right, (long long) r.guessed);
        else
            std::fprintf(stderr, "\n");
        // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused>
        //      <experts from VRAM> <experts> <RAM blobs> <file blobs> <file MB> <prompt tokens read> <offloaded>
        const strata::poly::Stats& now = engine.stats();
        // the cache's share of the experts looked up while answering: a prompt batch's go through VRAM either way
        engine.print_exchange_stats(exchange_before);
        const auto& answer_before = o.no_disk ? (emitted ? decode_before : now) : before;
        const long long hits = now.gpu_experts - answer_before.gpu_experts;
        const long long misses = now.cpu_experts - answer_before.cpu_experts;
        if (trace_decode_costs) {
            const auto& traced_before = emitted ? decode_before : now;
            // Existing accumulated host timers; CPU work can overlap GPU work. These are
            // not additive pieces of decode_ms, and prompt work is excluded by the snapshot.
            std::fprintf(stderr, "strata-poly: decode-costs generated=%lld accounted_tokens=%lld wall_ms=%.3f "
                                 "cpu_expert_ms=%.3f route_wait_ms=%.3f uploads=%lld drafts_offered=%lld drafts_accepted=%lld "
                                 "gpu_experts=%lld cpu_experts=%lld\n",
                         (long long) r.produced, (long long) (now.tokens - traced_before.tokens), r.decode_ms,
                         now.cpu_ms - traced_before.cpu_ms, now.route_wait_ms - traced_before.route_wait_ms,
                         (long long) (now.swapped_experts - traced_before.swapped_experts),
                         (long long) r.guessed, (long long) r.guessed_right,
                         (long long) (now.gpu_experts - traced_before.gpu_experts),
                         (long long) (now.cpu_experts - traced_before.cpu_experts));
        }
        if (o.no_disk)
            std::fprintf(stderr, "strata-poly: expert-cache answer: generated=%lld GPU=%lld CPU=%lld hit=%.2f%% "
                                 "uploads=%lld; prompt work excluded\n", (long long) r.produced, hits, misses,
                         100.0 * double(hits) / double(std::max<long long>(1, hits + misses)),
                         (long long) (now.swapped_experts - answer_before.swapped_experts));
        strata::poly::audit::collect();
        strata::poly::audit::report("request");
        engine.print_stage_stats("request");   // the staging and the DMA window over the whole request
        std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld 0 0 0.0 %lld 0", (long long) r.produced, n,
                    r.prompt_ms, r.decode_ms, r.finish, (long long) r.guessed_right, (long long) r.guessed,
                    (long long) r.resume, hits, hits + misses, (long long) r.read);
        if (end_mode) {
            std::printf(" prompt_end=%lld saved_end=%lld kept_marks=", (long long) r.prompt_end,
                        (long long) r.saved_end);
            bool first_mark = true;
            if (r.prompt_end) ss.kept.full_marks([&](int64_t p) {
                std::printf("%s%lld", first_mark ? "" : ",", (long long) p);
                first_mark = false;
            });
        }
        std::putchar('\n');
        std::fflush(stdout);
        engine.print_memory("request");
        engine.trim();
        ss.kept.release();
        if (admit >= 0) {
            Slot& sl = slots[(size_t) admit];
            const bool goes_on = std::strcmp(r.finish, "length") == 0 && first >= 0 && admit_max > 1 &&
                                 n + 2 <= engine.max_context();
            sl = Slot{};
            try {
                engine.copy_seq(0, admit + 1);
                sl.held = ss.kept.seq();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "strata-poly: batch: %s\n", e.what());
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
                return 1;
            }
            if (goes_on) {
                sl.active = true;
                sl.next = first;
                sl.produced = 1;
                sl.max_new = admit_max;
                sl.s = s;
                if (s.seed != 0) sl.rng.seed(s.seed + 1);
                sl.t0 = Clock::now();
            }
            std::printf("BADM %d %d\n", admit, goes_on ? 1 : 0);
            std::fflush(stdout);
        }
        if (ms_since(saved) >= kProfileSaveMs) {
            try {
                engine.save_profile();
            } catch (const std::exception& e) {   // the next start's cache is the worse for it, this run is not
                std::fprintf(stderr, "strata-poly: %s\n", e.what());
            }
            saved = Clock::now();
        }
    }
    std::fprintf(stderr, "strata-poly: %lld of %lld prompt tokens were not read again (%.1f%%); %zu conversations "
                         "parked in %zu MiB, %zu pushed out; %lld MiB of VRAM free at the end\n",
                 ss.reused, ss.asked, ss.asked > 0 ? 100.0 * (double) ss.reused / (double) ss.asked : 0.0,
                 ss.kept.parked(), ss.kept.parked_bytes() >> 20, ss.kept.evictions(), (long long) engine.vram_free_mib());
    return 0;
}

// The n most likely next tokens with their probabilities, to hold against another engine's on the same prompt.
void print_top(const float* logits, int n_vocab, int n) {
    std::vector<int> order((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) order[(size_t) i] = i;
    n = std::min(n, n_vocab);
    std::partial_sort(order.begin(), order.begin() + n, order.end(),
                      [logits](int a, int b) { return logits[a] > logits[b]; });
    const float top = logits[order[0]];
    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum += std::exp((double) (logits[i] - top));
    std::fprintf(stderr, "top");
    for (int i = 0; i < n; ++i)
        std::fprintf(stderr, " %d:%.6g", order[(size_t) i], std::exp((double) (logits[order[(size_t) i]] - top)) / sum);
    std::fprintf(stderr, "\n");
}

int once(Session& ss, const std::vector<int32_t>& ids, const Pictures& pictures, int32_t pad, long long max_new,
         const Sampling& s, int top_probs) {
    std::atomic<bool> stop{false};
    std::string out;
    const Session::Result r = ss.generate(
        ids, pictures, pad, {}, max_new, s, stop,
        [&](int32_t t) {
            if (top_probs > 0) print_top(ss.picked_from, ss.engine.n_vocab(), top_probs);
            out += (out.empty() ? "" : ",") + std::to_string(t);
        },
        [](int64_t, int64_t, double, bool) {});
    std::printf("%s\n", out.c_str());
    const strata::poly::Stats& st = ss.engine.stats();
    const double experts = (double) std::max<int64_t>(st.gpu_experts + st.cpu_experts, 1);
    std::fprintf(stderr,
                 "prompt %lld tokens %.1f tok/s, generated %lld tokens %.2f tok/s (%s); experts from VRAM %.1f%%, "
                 "CPU experts %.1f ms/token, router wait %.1f ms/token, %lld experts swapped into VRAM, "
                 "%lld left out, %lld of %lld guessed tokens right\n",
                 (long long) r.read, r.prompt_ms > 0 ? 1000.0 * (double) r.read / r.prompt_ms : 0.0,
                 (long long) r.produced, r.decode_ms > 0 ? 1000.0 * (double) (r.produced - 1) / r.decode_ms : 0.0,
                 r.finish, 100.0 * (double) st.gpu_experts / experts, st.cpu_ms / (double) std::max<int64_t>(st.tokens, 1),
                 st.route_wait_ms / (double) std::max<int64_t>(st.tokens, 1), (long long) st.swapped_experts,
                 (long long) st.tail_experts, (long long) r.guessed_right, (long long) r.guessed);
    ss.engine.print_memory("request");
    return 0;
}

// --check-batch K: K prompts, the --tokens one without its first 0, 1, ... K-1 tokens, each answered greedily on
// its own and then all of them together in their own sequences (Engine::step()).  Returns 1 when a token differs.
int check_batch(Engine& engine, const std::vector<int32_t>& ids, int k, long long max_new) {
    const auto read = [&](const std::vector<int32_t>& p) {
        engine.reset();
        for (size_t i = 0; i < p.size(); i += (size_t) engine.max_rows()) {
            const int m = (int) std::min(p.size() - i, (size_t) engine.max_rows());
            engine.eval(p.data() + i, m, i + (size_t) m == p.size());
        }
        return (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
    };
    std::vector<std::vector<int32_t>> want((size_t) k), got((size_t) k);
    std::vector<int> seqs((size_t) k);
    std::vector<int32_t> next((size_t) k);
    for (int j = 0; j < k; ++j) {
        const std::vector<int32_t> p(ids.begin() + j, ids.end());
        engine.bind(0);
        int32_t t = read(p);
        for (long long n = 0; n < max_new; ++n) {
            want[(size_t) j].push_back(t);
            engine.eval(&t, 1, true);
            t = (int32_t) strata::poly::most_likely(engine.logits(), engine.n_vocab());
        }
    }
    const Clock::time_point t0 = Clock::now();
    for (int j = 0; j < k; ++j) {
        seqs[(size_t) j] = j + 1;
        engine.bind(j + 1);
        next[(size_t) j] = read(std::vector<int32_t>(ids.begin() + j, ids.end()));
    }
    engine.bind(0);
    const double read_ms = ms_since(t0);
    const Clock::time_point t1 = Clock::now();
    for (long long n = 0; n < max_new; ++n) {
        for (int j = 0; j < k; ++j) got[(size_t) j].push_back(next[(size_t) j]);
        engine.step(seqs.data(), next.data(), k);
        for (int j = 0; j < k; ++j)
            next[(size_t) j] = (int32_t) strata::poly::most_likely(engine.logits_of(j), engine.n_vocab());
    }
    const double step_ms = ms_since(t1);
    int rc = 0;
    for (int j = 0; j < k; ++j) {
        size_t same = 0;
        while (same < want[(size_t) j].size() && want[(size_t) j][same] == got[(size_t) j][same]) ++same;
        std::fprintf(stderr, "check-batch: sequence %d: the first %zu of %lld tokens as on its own\n", j + 1, same,
                     max_new);
        if (same < want[(size_t) j].size()) rc = 1;
    }
    std::fprintf(stderr, "check-batch: %d prompts read in %.0f ms, %lld steps of %d tokens in %.0f ms (%.1f tok/s "
                         "together)\n",
                 k, read_ms, max_new, k, step_ms, step_ms > 0 ? 1000.0 * (double) (max_new * k) / step_ms : 0.0);
    return rc;
}

void usage() {
#if defined(STRATA_GPU_METAL)
    std::fprintf(stderr, "Metal defaults: optimized expert overlap and compact MMQ (disable: --no-metal-optimize), "
                         "--metal-memory legacy|balanced (default balanced)\n");
#endif
    std::fprintf(stderr,
                 "usage: strata-poly --model FILE.gguf (--serve | --tokens ID,ID,... [--max-new N])\n"
                 "  --no-disk              load weights into locked RAM / fixed VRAM and close model files\n"
                 "  --no-disk-vram-margin-mib N  extra loading headroom, separate from VRAM reserve (default 512)\n"
                 "  --ram-limit-mib N      cap no-disk RAM allocations (0: available RAM)\n"
                 "  --rows-vram            reserve intermediate rows for the full context in VRAM\n"
                 "  --max-context N        tokens the attention caches hold (default 8192)\n"
                 "  --threads N            CPU threads for the experts that are not in VRAM (default: 70%% of the usable\n"
                 "                         CPUs; all of them in a container with a CPU quota)\n"
                 "  --vram-reserve-mib N   VRAM left free beside the expert cache, 256 at least (default: a\n"
                 "                         thirty-second of the card, 256 to 768, or a sixteenth, 512 to 1024,\n"
                 "                         when the PC's free RAM is within 4 GiB of the model's files, and then\n"
                 "                         kept whole; else half of it after the first request)\n"
                 "  --vram-pool            claim the card's VRAM once at load (what is free but for the reserve above,\n"
                 "                         which is then the margin left outside), keep it for the whole run and move\n"
                 "                         it between the expert cache and the attention caches as the context grows\n"
                 "                         and shrinks, in 2 MiB pieces; nothing is given back to the card (needs VMM)\n"
                 "  --layer-split S        the model's layers across the CUDA devices this process sees, in their\n"
                 "                         order: S is auto (by each card's free VRAM) or the first layer of each\n"
                 "                         later card, as 20 or 20,30 (default: the first card alone)\n"
                 "  --expert-profile FILE  expert use counts: read to choose the cached experts, written back on\n"
                 "                         exit and by --serve after an answer, every 10 s at most\n"
                 "  --no-disk-expert-exchange  exchange RAM/main GPU experts during decode (requires --no-disk)\n"
        "  --no-disk-exchange-cache   with the exchange: staging's spare slots cache RAM-expert copies\n"
        "                             during decode too (the first slot stays the swap's scratch)\n"
        "  --no-disk-exchange-cache-rows  also borrow the existing --rows-vram buffer during decode\n"
        "                             (experimental; requires --no-disk-exchange-cache and --rows-vram)\n"
                 "  --coalesce-expert-dma  prepare bounded layer DMA before attention; merge gate/up H2D (requires --no-disk)\n"
                 "  --no-disk-exchange-max N  exchanges per eval, 1..64 (default 1)\n"
                 "  --no-disk-exchange-cooldown N  evaluated decode rows before exchanging again (default 0)\n"
                 "  --no-disk-exchange-budget-pct F  soft budget after first exchange, 0<F<=100 (default 10)\n"
                 "  --no-gpu-experts       keep every routed expert on the CPU\n"
                 "  --any-node             on a PC with several NUMA nodes, let the CPU threads run on any of them\n"
                 "                         (default: on the node whose memory holds most of the experts)\n"
                 "  --window N             the most tokens that go through the model at once while an answer is\n"
                 "                         written: the one that is known and guesses at the ones after it, which\n"
                 "                         count when they turn out right (1 = no guesses; default 8, of which\n"
                 "                         the block guesses 3, and 4 for GLM 5.3 Flash)\n"
                 "  --lookup N             guess what followed an earlier repeat of the last N or more tokens\n"
                 "                         (default 3, 0 = never)\n"
                 "  --no-draft             do not run the block that guesses ahead\n"
                 "  --mimo-dflash FILE     MiMo-V2.6-Flash DFlash GGUF (CUDA, one GPU, no --draft-model)\n"
                 "  --mimo-dflash-preflight  validate MiMo DFlash GGUF geometry without allocating model weights\n"
                 "  --draft-model FILE     a file of the same model to take that block from, when --model has none;\n"
                 "                         for Gemma 4, its draft model (a gemma4-assistant file)\n"
                 "  --draft-vocab N        the block guesses among the vocabulary's first N tokens (default:\n"
                 "                         131072 for Qwen3.6, Ornith and Tiel, all of it for the others; 0 = all)\n"
                 "  --no-graphs            launch a token's kernels one by one (default: a layer's are recorded once\n"
                 "                         as a CUDA graph and replayed)\n"
                 "  --compact-graphs       DeepSeek4/MiMo/CUDA: combine GPU intervals and reuse graphs across attention sizes\n"
                 "  --trace-graphs         synchronize and trace graph creation (diagnostic; affects timings)\n"
                 "  --kv-whole             give the attention caches VRAM for the whole context at load (default: as\n"
                 "                         the conversation grows, the expert cache having the rest until then)\n"
                 "  --kv fmt               the K and V attention caches' format, opt-in: fp16 (default,\n"
                 "                         unchanged); q8_0 (ggml Q8_0 blocks: half the KV VRAM, slightly\n"
                 "                         different answers; qwen35moe's, kolibri1's and Flint's); int8 / int8k (Gemma 4's:\n"
                 "                         the same Q8_0 rule with the codes and their deltas in two arrays, so a\n"
                 "                         reader takes four codes to a load; int8k keeps the keys' side\n"
                 "                         quantized and the values' in fp16)\n"
#if defined(STRATA_GPU_METAL)
                 "                         Metal default: q8_0 for a compatible Qwen35MoE geometry, else fp16\n"
#endif
                 "  --expert-swaps N       while an answer is written, up to N experts it keeps using are on their way\n"
                 "                         into VRAM, in place of cached ones it uses less (default 64, 0 = the cache\n"
                 "                         stays as it was loaded)\n"
                 "  --ram-experts-mib N    hold N MiB of RAM for the experts outside VRAM, during answers too: the ones\n"
                 "                         used most lately; the rest stay in the file cache for other programs to take,\n"
                 "                         and are read back when a token needs them (default: all of them when they\n"
                 "                         fit in the RAM that is free, else what is free less 4 GiB; -1: all of them)\n"
                 "  --lock-experts         lock the experts outside VRAM in RAM, so the system cannot drop them from the\n"
                 "                         file cache when other programs want the memory (Linux: up to ulimit -l)\n"
                 "  --prompt-batch N       prompt tokens read at a time (default 1024); about 1.4 MiB of VRAM each\n"
                 "  --read-chunk N         prompt tokens in one layer-by-layer read() pass at most (default 0 =\n"
                 "                         full context / 512 MiB RAM limit; --read-chunk-tokens is an alias)\n"
                 "  --stage-mib N          VRAM the experts outside the cache pass through in a prompt batch (default\n"
                 "                         128 on an NVIDIA card where a longer read widens it, else 2048; never more\n"
                 "                         than a layer's experts take); with less, more of them are copied after the\n"
                 "                         layer has routed\n"
                 "                         With --no-disk an explicit N also sizes the adaptive decode cache and\n"
                 "                         may exceed one layer, leaving less VRAM for permanent experts.\n"
                 "  --stage-ahead N        from N tokens, a batch copies those experts before it routes (default 1024,\n"
                 "                         0 = never)\n"
                 "  --stage-read-mib N     a prompt read of several batches grows the staging buffer to N MiB (at\n"
                 "                         most a layer's experts) with VRAM the expert cache lends it until the\n"
                 "                         answer starts (default 2048 with the 128 MiB --stage-mib default; 0 = never)\n"
                 "  --cpu-share F          under that, the share of those experts the CPU computes meanwhile, the\n"
                 "                         ones the fewest tokens chose (default: as the times say; 0 = none)\n"
                 "  --decode-attn-warps W  warps a block of an answer's attention takes: auto fills the card with\n"
                 "                         them (one global layer's attend at 50 000 keys: 18.4 ms to 2.6 ms, and\n"
                 "                         9.30 to 17.71 tokens a second on a 50 000-token context), or 4, 8, 16,\n"
                 "                         32 (default 4, the launch every build before this one used; MiMo only)\n"
                 "  --prompt-cache N       checkpoints kept of a conversation, about 150 MB of RAM each (default 6;\n"
                 "                         0 = a prompt is read from its start unless it goes on from the last token)\n"
                 "  --prompt-cache-every N accepted for older launch scripts; semantic assistant-history checkpoints\n"
                 "                         are used instead (the value has no effect)\n"
                 "  --conversation-cache-mib N   RAM for parked conversations, so that several can take turns\n"
                 "                         without being read again (default 0 = off; auto: 40%% of the RAM free\n"
                 "                         once loaded, above the floor below, at most 8192)\n"
                 "  --conversation-cache-slots N        parked conversations at most (default 4)\n"
                 "  --conversation-cache-min-tokens N   a conversation shorter than this is not parked (default 1024)\n"
                 "  --conversation-cache-min-free-mib N park only while this much physical RAM stays free (default\n"
                 "                         2560)\n"
                 "  --conversation-cache-no-branch     a conversation the client changed replaces the old version\n"
                 "                         instead of keeping it as a branch (the client's own branching does that)\n"
                 "  --session-max-mib N          disk budget for parked sessions (0: unlimited)\n"
                 "  --session-min-free-mib N     free disk kept around a saved or parked file\n"
                 "                         (default 4096, 0 = nothing)\n"
                 "  --batch N              N answers written together, each in a sequence of its own with its own\n"
                 "                         state and attention rows (default 0 = one at a time; at most 8);\n"
                 "                         --slots N is the same\n"
                 "  --check-batch K        with --tokens and --batch K or more: K prompts answered on their own and\n"
                 "                         then together, compared token by token (takes --kv-whole, so the expert\n"
                 "                         cache stays as it is)\n"
                 "  --eos-ids ID,ID,...    tokens that end a reply (default: the GGUF's eos, eot and eom)\n"
                 "  --temperature F --top-k N --top-p F --min-p F --seed N   sampling for --tokens (default greedy)\n"
                 "  --images FILE          with --tokens: the prompt's pictures, as strata-vision writes them\n"
                 "  --image-pad ID         the token whose runs in --tokens are the pictures' places, a token a row\n"
                 "  --dump-layers          print a checksum of every layer's stages to stderr\n"
                 "  --dump-buffers         print every allocation and scratch slice with its size and call site\n"
                 "  --compact-scratch      DeepSeek4, GLM 5.3 Flash and MiMo: reuse attention scratch between phases (opt-in)\n"
                 "  --top-probs N          with --tokens: print the N most likely ids of every step to stderr\n"
                 "  --follow ID,ID,...     with --tokens: write these tokens in place of the ones picked, for\n"
                 "                         --top-probs of the same answer under other settings\n"
                 "  --tail-skip N          an expert outside VRAM that every token of a window ranks at place N+1\n"
                 "                         or later among its experts is left out: faster, and the answers move a\n"
                 "                         little (default 0 = none is; setup gives Qwen3.6 6)\n"
                 "  --skip-weight F        in place of --tail-skip: an expert outside VRAM that every token of a\n"
                 "                         window weighs under F of its experts' weight is left out (default 0 = off)\n"
                 "environment: STRATA_TRACE_DECODE_COSTS=1  numeric CPU-expert and router-wait timers after each answer\n"
#ifdef STRATA_POLY_CUDA_PROFILER
                 "environment: STRATA_PROFILE_DECODE=1  cudaProfilerStart/Stop around each GEN decode, for external profilers\n"
#endif
                 "environment: STRATA_TRACE_DRAFT_POLICY=1  numeric window choices/costs after each answer\n"
                 "environment: STRATA_REFRESH_DRAFT_COSTS=1  remeasure stale intermediate lookup windows\n"
                 "  --cache-bias F         qwen35moe: a token's router scores get F added for each expert in VRAM\n"
                 "                         before it picks, as it comes a few at a time; the weights stay the\n"
                 "                         router's own: fewer experts on the CPU, and the answers move (default 0\n"
                 "                         = off)\n"
                 "environment: STRATA_ROUTE_TAIL_SKIP=N  in place of --tail-skip (0 turns it off)\n"
                 "environment: STRATA_FREEZE_EXPERTS=1  hold the split of the routed experts between the card\n"
                 "                         and the CPU still, so the same request gives the same greedy answer\n"
                 "                         bit for bit; with guesses on, add --window 1 for a repeat everywhere\n");
}

}  // namespace

// Windows holds the threads of a process it takes for background work to the efficiency cores (power throttling):
// on a laptop with both kinds an answer after a long prompt came at 39 tokens/s where 58.  serve/winjob.py takes the
// engines the server starts out of it; this does the same for an engine anything else starts.
void no_power_throttling() {
#ifdef _WIN32
    for (const ULONG speed_and_timer : {0x1ul | 0x4ul, 0x1ul}) {   // Windows 10 knows the first bit only
        PROCESS_POWER_THROTTLING_STATE off{PROCESS_POWER_THROTTLING_CURRENT_VERSION, speed_and_timer, 0};
        if (SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &off, sizeof(off))) return;
    }
#endif
}

int main(int argc, char** argv) {
    no_power_throttling();
#ifdef STRATA_GPU_PHASE_PROBE
    if (argc == 2 && std::strcmp(argv[1], "--probe-self-test") == 0) return strata::poly::gpu_probe::self_test();
#endif
    Options o;
    CacheFlags cache;
    Sampling s;
    bool want_serve = false;
    long long max_new = 32;
    int top_probs = 0, lookup = 3, image_pad = -1, check = 0;
    bool dflash_preflight = false;
    std::string images;
    std::vector<int32_t> ids, eos, follow;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-poly: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") o.model = val();
        else if (a == "--serve") want_serve = true;
#if defined(STRATA_GPU_METAL)
        else if (a == "--metal-optimize") o.metal_optimize = true;
        else if (a == "--no-metal-optimize") o.metal_optimize = false;
        else if (a == "--metal-memory") {
            const std::string policy = val();
            if (policy != "legacy" && policy != "balanced") {
                std::fprintf(stderr, "strata-poly: --metal-memory requires legacy or balanced\n");
                return 2;
            }
            o.metal_balanced = policy == "balanced";
        }
#endif
        else if (a == "--max-context") o.max_context = std::atoi(val());
        else if (a == "--threads") o.threads = std::atoi(val());
        else if (a == "--vram-reserve-mib") o.vram_reserve_mib = std::atoi(val());
        else if (a == "--vram-pool") o.vram_pool = true;
        else if (a == "--expert-profile") o.profile = val();
        else if (a == "--no-gpu-experts") o.gpu_experts = false;
        else if (a == "--no-disk") o.no_disk = true;
        else if (a == "--coalesce-expert-dma") o.coalesce_expert_dma = true;
        else if (a == "--no-disk-expert-exchange") o.no_disk_expert_exchange = true;
        else if (a == "--no-disk-exchange-cache") o.no_disk_exchange_cache = true;
        else if (a == "--no-disk-exchange-cache-rows") o.no_disk_exchange_cache_rows = true;
        else if (a == "--no-disk-exchange-max") o.exchange_max = std::atoi(val());
        else if (a == "--no-disk-exchange-cooldown") o.exchange_cooldown = std::atoi(val());
        else if (a == "--no-disk-exchange-budget-pct") o.exchange_budget_pct = (float) std::atof(val());
        else if (a == "--no-disk-vram-margin-mib") {
            const char* v = val();
            char* end = nullptr;
            const long long n = std::strtoll(v, &end, 10);
            if (end == v || !end || *end != '\0' || n < 0 || n > 2147483647LL) {
                std::fprintf(stderr, "strata-poly: %s takes a nonnegative integer in MiB\n", a.c_str());
                return 2;
            }
            o.no_disk_vram_margin_mib = (int) n;
        }
        else if (a == "--rows-vram") o.rows_vram = true;
        else if (a == "--ram-limit-mib") o.ram_limit_mib = std::atoll(val());
        else if (a == "--any-node") o.stay_near = false;
        else if (a == "--lock-experts") o.lock_experts = true;
        else if (a == "--no-graphs") o.graphs = false;
        else if (a == "--trace-graphs") o.trace_graphs = true;
        else if (a == "--compact-graphs") o.compact_graphs = true;
        else if (a == "--kv-whole") o.kv_grow = false;
        else if (a == "--kv") {
            const std::string fmt = val();
            if (fmt == "fp16") o.kv_format = KvFmt::kFp16;
            else if (fmt == "q8_0") o.kv_format = KvFmt::kQ8_0;
            else if (fmt == "int8") o.kv_format = KvFmt::kInt8;
            else if (fmt == "int8k") o.kv_format = KvFmt::kInt8K;
            else {
                std::fprintf(stderr, "strata-poly: --kv %s: unknown format (use fp16, q8_0, int8 or int8k)\n",
                             fmt.c_str());
                std::exit(2);
            }
        }
        else if (a == "--window") o.window = std::atoi(val());
        else if (a == "--lookup") lookup = std::atoi(val());
        else if (a == "--no-draft") o.draft = false;
        else if (a == "--draft-model") o.draft_model = val();
        else if (a == "--mimo-dflash-preflight") dflash_preflight = true;
        else if (a == "--mimo-dflash") {
            o.mimo_dflash = val();
            if (o.mimo_dflash.empty()) {
                std::fprintf(stderr, "strata-poly: --mimo-dflash requires a GGUF path\n");
                return 2;
            }
        }
        else if (a == "--expert-swaps") o.expert_swaps = std::atoi(val());
        else if (a == "--ram-experts-mib") o.ram_experts_mib = std::atoll(val());
        else if (a == "--tail-skip") o.tail_skip = std::atoi(val());
        else if (a == "--skip-weight") o.skip_weight = (float) std::atof(val());
        else if (a == "--cache-bias") o.cache_bias = (float) std::atof(val());
        else if (a == "--layer-split") o.layer_split = val();
        else if (a == "--batch" || a == "--slots") o.batch = std::atoi(val());
        else if (a == "--check-batch") check = std::atoi(val());
        else if (a == "--draft-vocab") o.draft_vocab = std::atoi(val());
        else if (a == "--prompt-batch") o.prompt_batch = std::atoi(val());
        else if (a == "--read-chunk" || a == "--read-chunk-tokens") {
            const char* v = val();
            char* end = nullptr;
            const long long n = std::strtoll(v, &end, 10);
            if (!end || *end != '\0' || n < 1 || n > 10000000) {
                std::fprintf(stderr, "strata-poly: %s takes a positive integer\n", a.c_str());
                return 2;
            }
            o.read_chunk_tokens = (int) n;
        }
        else if (a == "--stage-mib") {
            const char* v = val();
            char* end = nullptr;
            const long long n = std::strtoll(v, &end, 10);
            if (end == v || !end || *end != '\0' || n < 1 || n > 2147483647LL) {
                std::fprintf(stderr, "strata-poly: --stage-mib takes a positive integer in MiB\n");
                return 2;
            }
            o.stage_mib = (int) n;
            o.stage_mib_explicit = true;
        }
        else if (a == "--stage-ahead") o.stage_ahead = std::atoi(val());
        else if (a == "--stage-read-mib") o.stage_read_mib = std::atoi(val());
        else if (a == "--cpu-share") o.cpu_share = (float) std::atof(val());
        else if (a == "--decode-attn-warps") {
            o.decode_attn_warps = val();
            const std::string& w = o.decode_attn_warps;
            if (w != "auto" && w != "4" && w != "8" && w != "16" && w != "32") {
                std::fprintf(stderr, "strata-poly: --decode-attn-warps wants auto or 4, 8, 16 or 32\n");
                return 2;
            }
            strata::poly::mimo2_attend_warps(w.c_str());   // the kernel takes it from here; the environment,
        }                                                 // when set, still answers in front of it
        else if (a == "--prompt-cache") cache.o.checkpoints = std::atoi(val());
        else if (a == "--prompt-cache-every") cache.o.every = std::atoll(val());
        else if (a == "--conversation-cache-mib") {
            const std::string v = val();
            cache.park_auto = v == "auto";
            cache.o.park_mib = cache.park_auto ? 0 : std::atoll(v.c_str());
        }
        else if (a == "--conversation-cache-slots") cache.o.park_slots = std::atoi(val());
        else if (a == "--conversation-cache-min-tokens") cache.o.park_min = std::atoll(val());
        else if (a == "--conversation-cache-min-free-mib") cache.min_free_mib = std::atoll(val());
        else if (a == "--conversation-cache-no-branch") cache.o.keep_branches = false;
        else if (a == "--session-dir") cache.o.session_dir = val();
        else if (a == "--session-max-mib") cache.o.session_max_mib = std::atoll(val());
        else if (a == "--session-min-free-mib") cache.min_save_free_mib = std::atoll(val());
        else if (a == "--dump-layers") o.dump = true;
        else if (a == "--dump-buffers") o.dump_buffers = true;
        else if (a == "--compact-scratch") o.compact_scratch = true;
        else if (a == "--images") images = val();
        else if (a == "--image-pad") image_pad = std::atoi(val());
        else if (a == "--top-probs") top_probs = std::atoi(val());
        else if (a == "--max-new") max_new = std::atoll(val());
        else if (a == "--temperature") s.temperature = std::strtof(val(), nullptr);
        else if (a == "--top-k") s.top_k = std::atoi(val());
        else if (a == "--top-p") s.top_p = std::strtof(val(), nullptr);
        else if (a == "--min-p") s.min_p = std::strtof(val(), nullptr);
        else if (a == "--seed") s.seed = std::strtoull(val(), nullptr, 10);
        else if (a == "--tokens" || a == "--eos-ids" || a == "--follow") {
            if (!parse_ids(val(), a == "--tokens" ? ids : a == "--eos-ids" ? eos : follow)) {
                std::fprintf(stderr, "strata-poly: %s takes token ids separated by commas\n", a.c_str());
                return 2;
            }
        } else {
            if (a != "--help" && a != "-h") std::fprintf(stderr, "strata-poly: unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (o.model.empty() || (!want_serve && ids.empty() && !dflash_preflight) || max_new < 1) {
        usage();
        return 2;
    }
    if (o.batch < 0 || o.batch > 8 || check < 0 || check > o.batch || (check > 0 && (int) ids.size() <= check)) {
        std::fprintf(stderr, "strata-poly: --batch takes 0 to 8, and --check-batch at most --batch prompts, each "
                             "with tokens left of --tokens\n");
        return 2;
    }
    // --check-batch: K sequences growing together would take VRAM from the expert cache that the single runs had,
    // and an expert moved to the CPU rounds differently (issue 55).  Their attention rows get VRAM at load instead.
    if (check > 0) o.kv_grow = false;
    // over --tail-skip, as Strata's engine reads it: =0 turns a model's default off
    if (const char* v = std::getenv("STRATA_ROUTE_TAIL_SKIP")) o.tail_skip = std::atoi(v);
    const long long most = 1LL << 24;   // MiB: 16 TiB
    if (cache.o.checkpoints < 0 || cache.o.every < 0 || cache.o.park_mib < 0 || cache.o.park_mib > most ||
        cache.o.park_slots < 0 || cache.o.park_slots > 1024 || cache.o.park_min < 0 || cache.min_free_mib < 0 ||
        cache.min_free_mib > most || cache.min_save_free_mib < 0 || cache.min_save_free_mib > most ||
        cache.o.session_max_mib < 0 || cache.o.session_max_mib > most) {
        std::fprintf(stderr, "strata-poly: a cache option is negative or too large\n");
        return 2;
    }

    std::unique_ptr<Engine> loaded;
    try {
        const Clock::time_point t0 = Clock::now();
        loaded = Engine::open(o, dflash_preflight);
        if (dflash_preflight) {
            std::puts("MIMO_DFLASH_OK");
            return 0;
        }
        Engine& engine = *loaded;
        std::fprintf(stderr, "strata-poly: loaded in %.1f s; %d of %d routed experts in VRAM (%.1f GiB), %d CPU threads\n",
                     ms_since(t0) / 1000.0, engine.cached_experts(), engine.total_experts(), engine.cached_gib(),
                     engine.threads());
        if (engine.ram_experts_mib() >= 0)
            std::fprintf(stderr, "strata-poly: %lld MiB of RAM for the %.1f GiB of experts outside VRAM; the others "
                                 "come from the file cache when a token needs them (--ram-experts-mib, -1 for all)\n",
                         (long long) engine.ram_experts_mib(), engine.outside_gib());
        if (o.cache_bias > 0)
            std::fprintf(stderr, "strata-poly: cache bias %.2f: a token that comes a few at a time routes with %.2f "
                                 "added to the score of each expert in VRAM; the weights stay the router's own\n",
                         o.cache_bias, o.cache_bias);
        if (o.skip_weight > 0)
            std::fprintf(stderr, "strata-poly: skip weight %.3f: an expert outside VRAM that every token of a window "
                                 "weighs under %.1f%% of its experts' weight is left out (in place of --tail-skip)\n",
                         o.skip_weight, 100.0 * o.skip_weight);
        else if (o.tail_skip > 0)
            std::fprintf(stderr, "strata-poly: tail skip %d: an expert outside VRAM that every token of a window ranks "
                                 "at place %d or later among its experts is left out; STRATA_ROUTE_TAIL_SKIP=0 turns "
                                 "it off\n",
                         o.tail_skip, o.tail_skip + 1);
        // Pages on another node than the threads are read at about two thirds of the speed.  The file cache puts a
        // page on the node of whatever read it first, so a file read back by something else lands on any.
        const bool far = engine.numa_share() > 0.0 && engine.numa_share() < 0.95;
        if (engine.numa_node() >= 0)
            std::fprintf(stderr, "strata-poly: the CPU threads stay on NUMA node %d, which has %.0f%% of the experts' "
                                 "pages%s\n", engine.numa_node(), 100.0 * engine.numa_share(),
                         far ? "; the rest is read from another node, more slowly" : "");
        else if (far)
            std::fprintf(stderr, "strata-poly: the experts' pages are on several NUMA nodes, %.0f%% on the fullest; "
                                 "the CPU reads the ones far from it more slowly\n", 100.0 * engine.numa_share());
        if (eos.empty())
            for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                    "tokenizer.ggml.eom_token_id"}) {
                const int64_t id = engine.meta_u(key, -1);
                if (id >= 0 && std::find(eos.begin(), eos.end(), (int32_t) id) == eos.end()) eos.push_back((int32_t) id);
            }
        // A fixed 8 GiB on a PC whose RAM the model's file already fills pushed that file out of the file cache.
        // Sized as Strata's engine sizes it (#3493); admit() still keeps min_free_mib free at every park.
        if (cache.park_auto && want_serve && cache.o.checkpoints > 0 && cache.o.park_slots > 0) {
            cache.o.park_mib = strata::core::auto_conversation_cache_mib(strata::core::available_host_bytes(),
                                                                        cache.min_free_mib);
            if (cache.o.park_mib > 0)
                std::fprintf(stderr, "strata-poly: conversation cache sized from the free RAM: %lld MiB for up to %d "
                                     "parked conversations (--conversation-cache-mib N sets it, 0 turns it off)\n",
                             (long long) cache.o.park_mib, cache.o.park_slots);
            else
                std::fprintf(stderr, "strata-poly: conversation cache off: not enough free RAM to park conversations "
                                     "(--conversation-cache-mib N asks for one anyway)\n");
        }
        if (engine.checkpoint_identity_required()) {
            cache.o.session_identity_required = true;
            cache.o.session_identity = engine.checkpoint_identity();
            if (cache.o.session_identity.size() > SessionFile::kIdentityMax) cache.o.session_identity.clear();
            cache.o.session_sources_current = [&engine] { return engine.checkpoint_sources_current(); };
            if (cache.o.session_identity.empty())
                std::fprintf(stderr, "strata-poly: MiMo disk sessions disabled: unverified input revision "
                                     "or routing that depends on live expert residency\n");
        }
        Session ss(engine, eos, cache, lookup);
        if (!follow.empty()) ss.follow = &follow; // explicit replay also applies to GEN in --serve tests
        int rc = 0;
        if (want_serve) {
            rc = serve(ss, o);
        } else if ((long long) ids.size() + max_new > engine.max_context()) {
            throw std::runtime_error("the prompt and --max-new together exceed --max-context");
        } else if (check > 0) {
            rc = check_batch(engine, ids, check, max_new);
        } else {
            Pictures pictures;
            if (!images.empty()) {
                if (!engine.sees()) throw std::runtime_error("this model does not read pictures");
                if (image_pad < 0) throw std::runtime_error("--images needs --image-pad");
                const std::string wrong = take_pictures(images, image_pad, engine.n_embd(), ids, &pictures);
                if (!wrong.empty()) throw std::runtime_error(wrong);
            }
            rc = once(ss, ids, pictures, image_pad, max_new, s, top_probs);
        }
        engine.save_profile();
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-poly: %s\n", e.what());
        if (want_serve) {
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
        }
        return 1;
    }
}
