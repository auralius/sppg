#pragma once
// Display-only history of the dense INT8 confidence masks. Caller owns locking.
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "peaknet_live.h"
namespace peaknet_regions {
constexpr uint8_t S = 1, D = 2, VALID = 4;
constexpr size_t CONTEXT = 128;
constexpr uint32_t MAX_PAIR_DISTANCE = 70; // Existing display-only pairing limit at 100 Hz.
constexpr size_t WIDTH = peaknet_live::LAST_DECODE_EXCLUSIVE - peaknet_live::FIRST_DECODE;
static_assert(WIDTH == peaknet_live::HOP, "Decoded regions must tile the timeline");
class History {
    static constexpr size_t CAPACITY = 8;
    struct Block { uint32_t start; bool valid; uint8_t bits[WIDTH]; };
    Block blocks_[CAPACITY] = {};
    size_t next_ = 0;
public:
    void clear() { for (auto &b : blocks_) b.valid = false; next_ = 0; }
    void append(const int8_t *logits, uint32_t windowStart, int8_t sMin, int8_t dMin) {
        Block &b = blocks_[next_];
        b.start = windowStart + peaknet_live::FIRST_DECODE;
        for (size_t i = 0; i < WIDTH; ++i) {
            const size_t j = i + peaknet_live::FIRST_DECODE;
            b.bits[i] = (logits[j] >= sMin ? S : 0) |
                         (logits[peaknet_live::WINDOW+j] >= dMin ? D : 0);
        }
        b.valid = true;
        next_ = (next_ + 1) % CAPACITY;
    }
    // Modular uint32 indexing supports sample-counter wraparound. Newest block wins.
    void snapshot(uint32_t start, size_t count, uint8_t *out, bool markValid = false) const {
        memset(out, 0, count);
        for (size_t k = 0; k < CAPACITY; ++k) {
            const Block &b = blocks_[(next_+k)%CAPACITY];
            if (!b.valid) continue;
            // Each block is only 128 samples. Unsigned subtraction is intentional.
            for (size_t i = 0; i < WIDTH; ++i) {
                const uint32_t offset = (b.start + uint32_t(i)) - start;
                if (offset < count) out[offset] = b.bits[i] | (markValid ? VALID : 0);
            }
        }
    }
};
// Input is a chronological snapshot with VALID bits, including context on both
// sides of the page. Events are the existing *guarded* decoder output.
// Keep every S-confidence sample, and bridge only a valid accepted S/D pair.
// Unpaired D regions and unknown inference gaps are never painted red.
inline void build_red_mask(const uint8_t *bits, size_t count, uint32_t start,
                           const peaknet_live::Candidate *events, size_t eventCount,
                           size_t pageOffset, size_t pageCount, uint8_t *out) {
    memset(out, 0, pageCount);
    if (pageOffset > count || pageCount > count-pageOffset) return;
    for (size_t k=0; k<pageCount; ++k)
        out[k] = ((bits[pageOffset+k] & (VALID|S)) == (VALID|S));
    for (size_t i=0; i<eventCount; ++i) {
        if (events[i].channel != 0) continue;
        const size_t s = uint32_t(events[i].sample_idx - start);
        if (s >= count || (bits[s] & (VALID|S)) != (VALID|S)) continue;
        size_t nextS=count, nextD=count;
        for (size_t j=0; j<eventCount; ++j) {
            const size_t t=uint32_t(events[j].sample_idx-start);
            if (t<=s || t>=count) continue;
            if (events[j].channel==0 && t<nextS) nextS=t;
            if (events[j].channel==1 && t<nextD) nextD=t;
        }
        if (nextD>=nextS || nextD>=count || nextD-s>MAX_PAIR_DISTANCE ||
            (bits[nextD] & (VALID|D)) != (VALID|D)) continue;
        // Do not connect across a missing inference block.
        bool continuous=true;
        for(size_t k=s; k<=nextD; ++k)
            if (!(bits[k]&VALID)) { continuous=false; break; }
        if (!continuous) continue;
        size_t first=s, last=nextD;
        while(first>0 && (bits[first-1]&(VALID|S))==(VALID|S)) --first;
        // Stop before the next accepted S region begins (not just its center).
        size_t limit=nextS;
        if(nextS<count && (bits[nextS]&(VALID|S))==(VALID|S)) {
            while(limit>s+1 && (bits[limit-1]&(VALID|S))==(VALID|S)) --limit;
        }
        if (nextD>=limit) continue;
        while(last+1<limit && (bits[last+1]&(VALID|D))==(VALID|D)) ++last;
        for(size_t k=first; k<=last; ++k)
            if(k>=pageOffset && k-pageOffset<pageCount) out[k-pageOffset]=1;
    }
}
} // namespace peaknet_regions
