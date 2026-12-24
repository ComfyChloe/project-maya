// Unit tests for the unified KV cache's row allocator (nc_kv_pool.h; experimental --kv-unified, issue #2159).
// One pool of n_ctx rows shared by the --parallel conversations: alloc / grow (in place and moved) / release, first
// fit, the sum of runs never over the pool, growth refused when no room.

#include "nc_kv_pool.h"

#include <cstdint>
#include <cstdio>

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    // empty pool, basic alloc/free
    {
        nc::kv_row_pool p(1000);
        check(p.total() == 1000 && p.used() == 0 && p.run_count() == 0, "empty pool");
        const int64_t a = p.alloc(300);
        check(a == 0 && p.cap(a) == 300 && p.used() == 300, "first alloc at 0");
        const int64_t b = p.alloc(200);
        check(b == 300 && p.cap(b) == 200 && p.used() == 500, "second alloc after it");
        p.release(a);
        check(p.cap(a) == 0 && p.used() == 200, "release");
        const int64_t c = p.alloc(250);                    // first fit: the freed 300 at the bottom
        check(c == 0 && p.used() == 450, "first fit reuses the freed run");
        check(p.alloc(600) == -1, "too big refused");      // 200 + 250 used: 550 free, but not in one run after 450
        check(p.used() == 450, "refusal changes nothing");
        check(p.alloc(0) == -1 && p.alloc(-5) == -1, "non-positive refused");
        check(p.alloc(551) == -1, "bigger than the pool refused");
    }

    // grow: in place when the next run has room, moved otherwise; the sum never passes the pool
    {
        nc::kv_row_pool p(1024);
        const int64_t a = p.alloc(256);                    // a at 0..256
        const int64_t b = p.alloc(256);                    // b at 256..512
        bool moved = false;
        const int64_t na = p.grow(a, 512, &moved);         // no gap after a (b right after); first fit of 512: 512..1024
        check(na == 512 && moved && p.cap(na) == 512, "grow moves when the gap after the run is too small");
        check(p.cap(a) == 0, "the old run is released");
        check(p.used() == 256 + 512, "used = both runs");
        check(p.grow(b, 300, &moved) == -1, "growth with no room for a move is refused");
        check(p.grow(b, 256, &moved) == b && !moved, "grow to the same capacity is a no-op");
        p.release(na);
        check(p.grow(b, 768, &moved) == b && !moved && p.cap(b) == 768, "grow in place to the pool's end");
        check(p.used() == 768, "in-place growth counted");
        check(p.grow(b, 1025, &moved) == -1, "growth past the pool refused");
        check(p.cap(b) == 768, "refused growth leaves the run");
    }

    // a grow that needs the whole pool: only when the other run is gone
    {
        nc::kv_row_pool p(4096);
        const int64_t a = p.alloc(1024);
        const int64_t b = p.alloc(1024);
        bool moved = false;
        check(p.grow(a, 4096, &moved) == -1, "4096 while 1024 is held elsewhere: refused");
        p.release(b);
        check(p.grow(a, 4096, &moved) == a && !moved && p.cap(a) == 4096, "after the other run is freed: in place to full");
        check(p.used() == 4096, "one run holds the pool");
        check(p.alloc(1) == -1, "nothing left");
    }

    // many runs, release in the middle, coalesce by first fit, the 2-slot 256K case: pool 262144
    {
        nc::kv_row_pool p(262144);
        const int64_t a = p.alloc(65536);
        const int64_t b = p.alloc(65536);
        check(a == 0 && b == 65536 && p.used() == 131072, "two initial slices");
        // a grows to 200000: neighbours? b sits at 65536 -> move to the free 131072..262144 (size 131072 < 200000): -1?
        bool moved = false;
        check(p.grow(a, 200000, &moved) == -1, "200000 needs 200000 contiguous free: none");
        p.release(b);
        check(p.grow(a, 200000, &moved) == a && !moved && p.cap(a) == 200000, "after release: 200000 in place at 0");
        check(p.grow(a, 262144, &moved) == a && !moved && p.cap(a) == 262144, "and then the whole context in place");
        p.release(a);
        check(p.used() == 0 && p.run_count() == 0, "all released");
    }

    // reset
    {
        nc::kv_row_pool p(100);
        check(p.alloc(100) == 0, "alloc all");
        p.reset(200);
        check(p.total() == 200 && p.used() == 0 && p.alloc(200) == 0, "reset clears the runs");
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "nc_test_kv_pool: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("nc_test_kv_pool: PASS (all unified KV row pool cases verified)\n");
    return 0;
}
