// Project Maya - qwen4moe
//
// q4_rhelper.h - the cross-vendor experts-helper channel: one process (the lead, e.g. the Intel SYCL build)
// ships routed-expert work (layer, expert ids, token rows, router weights) over a named shared memory section to
// another process (the CUDA build running --rhelper-serve) that holds those experts' weights and answers with the
// expert outputs.  Same idea as nemochonk's nc_rhelper.h, kept small: one request/response ring, no first version of
// promotion/profiling.
//
// Layout (all offsets relative to the mapping base):
//   [Hdr] [JobSlot x job_slots] [payloads: for each slot: hidden T*embd floats, out T*embd floats,
//                                                   slot arrays (expert id, token, weight) x max_slots]
// A job slot is claimed by the lead (state: FREE -> POSTED, seq = ++seq), filled and handed over; the helper waits for
// POSTED, computes, writes `out` and sets state DONE (keeping seq).  The lead waits for DONE on its seq, reads `out`,
// then sets FREE.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace q4rh {

static constexpr uint32_t kMagic   = 0x51454852u;  // "QEHR"
static constexpr uint32_t kVersion = 1u;

enum : uint32_t { kFree = 0, kClaimed = 1, kPosted = 2, kDone = 3 };

struct Config {
    uint32_t job_slots    = 2;       // ring length
    uint32_t max_slots    = 256;     // expert slots (token-expert pairs) a job may carry
    uint32_t max_tokens   = 256;     // token rows (T) a job may carry
    uint32_t embd         = 0;       // hidden width (model's n_embd)
    uint32_t layers       = 0;       // model layers (for the layer field bound)
    uint32_t experts      = 0;       // experts per layer (for the expert id bound)
};

static inline bool is_valid_name(const std::string & n) {
    if (n.empty() || n.size() > 200) return false;
    for (char c : n) {
        if (!(c == '_' || c == '-' || c == '.' || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')))
            return false;
    }
    return true;
}

static inline bool validate(const Config & c, std::string & err) {
    if (c.job_slots < 1 || c.job_slots > 64) { err = "job_slots out of range"; return false; }
    if (c.max_slots < 1 || c.max_slots > 65536) { err = "max_slots out of range"; return false; }
    if (c.max_tokens < 1 || c.max_tokens > 65536) { err = "max_tokens out of range"; return false; }
    if (c.embd < 1 || c.embd > 65536) { err = "embd out of range"; return false; }
    if (c.layers < 1 || c.layers > 4096) { err = "layers out of range"; return false; }
    if (c.experts < 1 || c.experts > 65536) { err = "experts out of range"; return false; }
    return true;
}

struct Slot {
    uint32_t expert;   // expert id < config.experts
    uint32_t token;    // token row < config.max_tokens
    float    weight;   // router weight
};

struct alignas(64) Hdr {
    uint32_t magic;
    uint32_t version;
    Config   cfg;
    uint32_t ready;       // helper: 1 once it is serving (informational)
    uint32_t quit;        // set by the lead to ask the helper to stop
    uint64_t payload_off; // offset of the first job slot
    uint64_t slot_stride; // bytes per job slot
    uint64_t total_bytes;
};

// A job slot: state/seq + sizes + offsets into the same slot's payload area.
struct alignas(64) Job {
    std::atomic<uint32_t> state;
    uint32_t seq;        // written by the lead before state becomes kPosted
    uint32_t layer;
    uint32_t n_tokens;   // T
    uint32_t n_slots;    // slots (token-expert pairs)
    uint32_t reserved;
    // within the payload area of this slot:
    uint64_t hidden_off; // float[n_tokens * embd]  (lead -> helper)
    uint64_t out_off;    // float[n_tokens * embd]  (helper -> lead, the weighted expert sum)
    uint64_t slots_off;  // Slot[n_slots]
};

static inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

struct Plan {
    Config cfg;
    uint64_t hdr_size = 0, job_size = 0, stride = 0, payload_off = 0, total = 0;
    uint64_t hidden_off = 0, out_off = 0, slots_off = 0;
};

static inline Plan plan(const Config & c) {
    Plan p;
    p.cfg = c;
    p.hdr_size = sizeof(Hdr);
    p.job_size = sizeof(Job);
    p.hidden_off = 0;
    p.out_off = align_up((uint64_t) c.max_tokens * c.embd * sizeof(float), 64);
    p.slots_off = p.out_off + (uint64_t) c.max_tokens * c.embd * sizeof(float);
    p.stride = align_up(p.slots_off + (uint64_t) c.max_slots * sizeof(Slot), 64);
    p.payload_off = align_up(p.hdr_size + (uint64_t) c.job_slots * p.job_size, 64);
    p.total = p.payload_off + (uint64_t) c.job_slots * p.stride;
    return p;
}

// One mapped channel endpoint (lead or helper share this class).
class Channel {
public:
    ~Channel() { close(); }
    Channel() = default;
    Channel(const Channel &) = delete;
    Channel & operator=(const Channel &) = delete;

    // create = true: the lead creates the section (fails if it exists unless `recreate`).
    bool open(const std::string & name, const Config & cfg, bool create, std::string & err, bool recreate = false) {
        close();
        std::string e;
        if (!is_valid_name(name)) { err = "bad channel name"; return false; }
        Plan p = q4rh::plan(cfg);
        if (!create && p.total == 0) { err = "empty plan"; return false; }
#if defined(_WIN32)
        handle_ = INVALID_HANDLE_VALUE;
        view_ = nullptr;
        if (create) {
            const std::wstring wname = L"Local\\" + std::wstring(name.begin(), name.end());
            handle_ = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                         (DWORD) (p.total >> 32), (DWORD) (p.total & 0xFFFFFFFFu), wname.c_str());
            if (!handle_) { err = "CreateFileMappingW failed"; return false; }
            view_ = MapViewOfFile(handle_, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T) p.total);
        } else {
            const std::wstring wname = L"Local\\" + std::wstring(name.begin(), name.end());
            handle_ = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, wname.c_str());
            if (!handle_) { err = "OpenFileMappingW failed (helper: is the lead running?)"; return false; }
            view_ = MapViewOfFile(handle_, FILE_MAP_ALL_ACCESS, 0, 0, 0);
        }
#else
        (void) recreate;
        fd_ = -1;
        if (create) {
            shm_unlink(name.c_str());
            fd_ = shm_open(name.c_str(), O_CREAT | O_RDWR, 0600);
            if (fd_ < 0 || ftruncate(fd_, (off_t) p.total) != 0) { err = "shm_open/ftruncate failed"; return false; }
            view_ = mmap(nullptr, p.total, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        } else {
            fd_ = shm_open(name.c_str(), O_RDWR, 0600);
            if (fd_ < 0) { err = "shm_open failed (helper: is the lead running?)"; return false; }
            view_ = mmap(nullptr, p.total, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        }
#endif
        if (!view_ || view_ == (void *) -1) { err = "MapViewOfFile/mmap failed"; close(); return false; }
        size_ = p.total;
        base_ = static_cast<uint8_t *>(view_);
        if (create) {
            std::memset(base_, 0, (size_t) p.total);
            Hdr & h = hdr();
            h.magic = kMagic;
            h.version = kVersion;
            h.cfg = cfg;
            h.ready = 0;
            h.quit = 0;
            h.payload_off = p.payload_off;
            h.slot_stride = p.stride;
            h.total_bytes = p.total;
            for (uint32_t i = 0; i < cfg.job_slots; i++) job(i).state.store(kFree, std::memory_order_relaxed);
        } else {
            const Hdr & h = hdr_const();
            if (h.magic != kMagic || h.version != kVersion) { err = "channel magic/version mismatch"; close(); return false; }
            Plan p2 = q4rh::plan(h.cfg);
            if (p2.total != size_) { err = "channel size does not match its header"; close(); return false; }
        }
        return true;
    }

    void close() {
        if (!view_ || view_ == (void *) -1) {
#if defined(_WIN32)
            if (handle_ && handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
            handle_ = nullptr;
#else
            if (fd_ >= 0) ::close(fd_);
            fd_ = -1;
#endif
            view_ = nullptr;
            base_ = nullptr;
            size_ = 0;
            return;
        }
#if defined(_WIN32)
        UnmapViewOfFile(view_);
        if (handle_ && handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
        handle_ = nullptr;
#else
        munmap(view_, size_);
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
        view_ = nullptr;
        base_ = nullptr;
        size_ = 0;
    }

    bool is_open() const { return base_ != nullptr; }
    Hdr & hdr() { return *reinterpret_cast<Hdr *>(base_); }
    const Hdr & hdr_const() const { return *reinterpret_cast<const Hdr *>(base_); }
    Plan plan() const { return q4rh::plan(hdr_const().cfg); }

    Job & job(uint32_t i) {
        // the Job headers sit right after the Hdr; payload_off is where the per-slot payloads start
        return *reinterpret_cast<Job *>(base_ + sizeof(Hdr) + (uint64_t) i * sizeof(Job));
    }
    uint8_t * slot_base(uint32_t i) { return base_ + hdr_const().payload_off + (uint64_t) i * hdr_const().slot_stride; }

    // lead: claim a free job slot (returns index or -1), stamping the given fields.  The caller fills the payload
    // through hidden(i), out(i), slots(i), then calls post(i) which publishes seq and state=kPosted.
    int claim(uint32_t layer, uint32_t n_tokens, uint32_t n_slots) {
        const Config & c = hdr().cfg;
        if (n_tokens > c.max_tokens || n_slots > c.max_slots) return -1;
        for (uint32_t i = 0; i < c.job_slots; i++) {
            Job & j = job(i);
            if (j.state.load(std::memory_order_acquire) == kFree &&
                j.state.exchange(kClaimed, std::memory_order_acq_rel) == kFree) {
                j.seq = 0;                               // not visible to the helper until post()
                return (int) i;
            }
        }
        return -1;
    }
    void fill_header(int i, uint32_t layer, uint32_t n_tokens, uint32_t n_slots) {
        Job & j = job((uint32_t) i);
        const Config & c = hdr().cfg;
        j.layer = layer; j.n_tokens = n_tokens; j.n_slots = n_slots; j.reserved = 0;
        j.hidden_off = plan().hidden_off; j.out_off = plan().out_off; j.slots_off = plan().slots_off;
        (void) c;
    }
    float * hidden(int i) { return reinterpret_cast<float *>(slot_base((uint32_t) i) + plan().hidden_off); }
    float * out(int i) { return reinterpret_cast<float *>(slot_base((uint32_t) i) + plan().out_off); }
    Slot * slots(int i) { return reinterpret_cast<Slot *>(slot_base((uint32_t) i) + plan().slots_off); }
    uint32_t next_seq() { return ++seq_; }
    void post(int i, uint32_t seq) {
        Job & j = job((uint32_t) i);
        j.seq = seq;
        j.state.store(kPosted, std::memory_order_release);
    }
    // lead: wait for the helper's answer on slot i with the given seq; false on timeout (ms) or quit.
    bool wait_done(int i, uint32_t seq, int timeout_ms, int sleep_ms = 1) {
        Job & j = job((uint32_t) i);
        for (int waited = 0;; waited += sleep_ms) {
            if (j.state.load(std::memory_order_acquire) == kDone && j.seq == seq) return true;
            if (timeout_ms >= 0 && waited >= timeout_ms) return false;
            sleep(sleep_ms);
        }
    }
    void release(int i) { job((uint32_t) i).state.store(kFree, std::memory_order_release); }

    // helper: find a posted job (state kPosted and seq != 0); returns index or -1.
    int take_ready(bool & quit, int sleep_ms = 1) {
        quit = hdr().quit != 0;
        const Config & c = hdr().cfg;
        for (uint32_t i = 0; i < c.job_slots; i++) {
            Job & j = job(i);
            if (j.state.load(std::memory_order_acquire) == kPosted && j.seq != 0) return (int) i;
        }
        sleep(sleep_ms);
        return -1;
    }
    void finish(int i, uint32_t seq) {
        Job & j = job((uint32_t) i);
        j.seq = seq;
        j.state.store(kDone, std::memory_order_release);
    }

private:
    static void sleep(int ms) {
#if defined(_WIN32)
        Sleep((DWORD) ms);
#else
        usleep((useconds_t) ms * 1000);
#endif
    }
    void * view_ = nullptr;
    uint8_t * base_ = nullptr;
    size_t size_ = 0;
#if defined(_WIN32)
    HANDLE handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    uint32_t seq_ = 0;
};

}  // namespace q4rh
