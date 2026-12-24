// Project Maya - nemochonk
// nc_kv_pool.h - the unified KV cache's row allocator (experimental: --kv-unified, see issue #2159).
//
// With --parallel N the engine normally gives every conversation its own full-context KV slab
// (n_seq_max_ * kv_layer_bytes(n_ctx)).  The unified pool is ONE set of n_ctx rows shared by the conversations: each
// sequence owns a contiguous run (base, base + cap) that it may grow, while the sum of every run's capacity stays
// <= n_ctx.  A row is a plain index: a sequence's KV buffers start at its base row and the kernels index rows from 0
// inside that slice (no kernel change for the plain row access).
//
// The allocator knows nothing about the samples: the backend keeps one pool instance per KV plan (it decides the
// byte offsets of a base row per layer from the same row-width functions the slabs use today).
#pragma once

#include <cstdint>
#include <iterator>
#include <map>

namespace nc {

class kv_row_pool {
public:
    kv_row_pool() = default;
    explicit kv_row_pool(int64_t total) { reset(total); }

    void reset(int64_t total) {
        total_ = total < 0 ? 0 : total;
        runs_.clear();
    }

    int64_t total() const { return total_; }

    // rows in use now: the sum of every run's capacity (a grown run holds its whole capacity, used or not)
    int64_t used() const {
        int64_t u = 0;
        for (const auto & r : runs_) { u += r.second; }
        return u;
    }

    // the capacity of the run starting at base (0: there is no run there)
    int64_t cap(int64_t base) const {
        auto it = runs_.find(base);
        return it == runs_.end() ? 0 : it->second;
    }

    int run_count() const { return (int) runs_.size(); }

    // A new run of `cap` rows; first fit from the bottom.  -1 when the pool cannot hold it.
    int64_t alloc(int64_t cap) {
        if (cap <= 0 || cap > total_) { return -1; }
        int64_t cursor = 0;
        for (const auto & r : runs_) {
            if (r.first - cursor >= cap) {
                runs_[cursor] = cap;
                return cursor;
            }
            cursor = r.first + r.second;
        }
        if (total_ - cursor >= cap) {
            runs_[cursor] = cap;
            return cursor;
        }
        return -1;
    }

    // Grow the run at base to `want` rows.  In place when the rows after it are free (the next run's start or the
    // pool's end); otherwise moved to a new run of `want` rows (the old run is released) and *moved set: the caller
    // copies its live rows to the new base.  -1 when the pool has no room for a run of that size.
    int64_t grow(int64_t base, int64_t want, bool * moved = nullptr) {
        if (moved) { *moved = false; }
        auto it = runs_.find(base);
        if (it == runs_.end() || want <= 0) { return -1; }
        if (want <= it->second) { return base; }
        auto nx = std::next(it);
        const int64_t end = nx == runs_.end() ? total_ : nx->first;
        if (end - (base + it->second) >= want - it->second) {
            it->second = want;
            return base;
        }
        const int64_t nb = alloc(want);
        if (nb < 0) { return -1; }
        runs_.erase(it);
        if (moved) { *moved = true; }
        return nb;
    }

    // Return the run at base to the pool.
    void release(int64_t base) { runs_.erase(base); }

private:
    int64_t                    total_ = 0;
    std::map<int64_t, int64_t> runs_;   // base -> capacity, in base order, never overlapping
};

}  // namespace nc
