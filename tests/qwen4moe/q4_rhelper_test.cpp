// q4_rhelper.h loopback test: one process opens the channel twice (lead creates, helper attaches), posts a job with
// two tokens / two expert slots, the "helper" side computes out = hidden * sum(weights of that token) and answers;
// the lead waits for DONE and checks the numbers.  No GPU, no model.
#include "q4_rhelper.h"

#include <cmath>
#include <cstdio>
#include <string>

static int fail(const char * what) {
    std::printf("q4_rhelper selftest FAILED: %s\n", what);
    return 1;
}

int main() {
    q4rh::Config c;
    c.job_slots = 2; c.max_slots = 8; c.max_tokens = 4; c.embd = 8; c.layers = 4; c.experts = 16;
    std::string err;
    const std::string name = "q4rh_selftest_1";

    q4rh::Channel lead, helper;
    if (!lead.open(name, c, true, err)) return fail(err.c_str());
    if (!helper.open(name, c, false, err)) return fail(err.c_str());

    const int i = lead.claim(1, 2, 2);
    if (i < 0) return fail("claim: no free job slot");
    lead.fill_header(i, 1, 2, 2);
    float * h = lead.hidden(i);
    for (int k = 0; k < 2 * 8; k++) h[k] = float(k + 1);
    q4rh::Slot * sl = lead.slots(i);
    sl[0] = {3, 0, 0.5f};
    sl[1] = {7, 1, 0.25f};
    const uint32_t seq = lead.next_seq();
    lead.post(i, seq);

    // helper: pick the posted job, verify fields, compute, answer
    bool quit = false;
    int r = -1;
    for (int tries = 0; tries < 5000 && r < 0; tries++) r = helper.take_ready(quit);
    if (r < 0) return fail("helper: take_ready found no job");
    {
        const q4rh::Job & j = helper.job(r);
        if (j.layer != 1 || j.n_tokens != 2 || j.n_slots != 2) { std::printf("DEBUG r=%d layer=%u T=%u slots=%u seq=%u state=%u\n", r, (unsigned) j.layer, (unsigned) j.n_tokens, (unsigned) j.n_slots, (unsigned) j.seq, (unsigned) j.state.load()); return fail("helper: job fields wrong"); }
        const float * hi = helper.hidden(r);
        float * ho = helper.out(r);
        const q4rh::Slot * hs = helper.slots(r);
        if (hs[0].expert != 3 || hs[0].token != 0 || hs[0].weight != 0.5f) return fail("helper: slot 0 wrong");
        if (hs[1].expert != 7 || hs[1].token != 1 || hs[1].weight != 0.25f) return fail("helper: slot 1 wrong");
        for (int t = 0; t < 2; t++) {
            float wsum = 0.f;
            for (int s = 0; s < 2; s++) if ((int) hs[s].token == t) wsum += hs[s].weight;
            for (int e = 0; e < 8; e++) ho[t * 8 + e] = hi[t * 8 + e] * wsum;
        }
        helper.finish(r, seq);
    }

    if (!lead.wait_done(i, seq, 3000)) return fail("lead: wait_done timed out");
    const float * o = lead.out(i);
    for (int t = 0; t < 2; t++) {
        const float wsum = t == 0 ? 0.5f : 0.25f;
        for (int e = 0; e < 8; e++) {
            const float want = float(t * 8 + e + 1) * wsum;
            if (std::fabs(o[t * 8 + e] - want) > 1e-6f) return fail("lead: out value wrong");
        }
    }
    lead.release(i);

    // a second job on the released slot must work (ring reuse)
    const int i2 = lead.claim(2, 1, 1);
    if (i2 < 0) return fail("claim after release failed");
    lead.fill_header(i2, 2, 1, 1);
    lead.hidden(i2)[0] = 3.f;
    lead.slots(i2)[0] = {5, 0, 1.f};
    const uint32_t seq2 = lead.next_seq();
    lead.post(i2, seq2);
    r = -1;
    for (int tries = 0; tries < 5000 && r < 0; tries++) r = helper.take_ready(quit);
    if (r < 0) return fail("helper: second job not seen");
    helper.out(r)[0] = helper.hidden(r)[0] * 2.f;
    helper.finish(r, seq2);
    if (!lead.wait_done(i2, seq2, 3000)) return fail("lead: second wait_done timed out");
    if (lead.out(i2)[0] != 6.f) return fail("lead: second out wrong");
    lead.release(i2);

    // version/size checks: a second creator's header is rejected by an attacher with a wrong config
    q4rh::Config bad = c; bad.embd = 16;
    q4rh::Channel sneaky;
    if (sneaky.open(name, bad, false, err)) return fail("attach with mismatched config should fail");

    std::printf("q4_rhelper selftest OK (jobs, slots, ring reuse, header checks)\n");
    return 0;
}

