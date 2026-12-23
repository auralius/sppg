#pragma once
// S? -> D? waveform coloring only. No changes to INT8 inference or decoding.
// This is intentionally platform-independent for host unit testing.
#include <stddef.h>
#include <stdint.h>
#include <limits.h>
#include "peaknet_live.h"

namespace peaknet_segments {
// Reject very distant pairs (0.70s at 100Hz) and never color across a
// newer S? candidate. This is a visual association, NOT a physiological label.
static const uint32_t MAX_S_TO_D_SAMPLES = 70;

inline void build_highlight_mask(const peaknet_live::Candidate *events,
                                 size_t eventCount,
                                 uint32_t frameStart,
                                 size_t frameSamples,
                                 uint8_t *mask) {
    for (size_t i=0;i<frameSamples;++i) mask[i]=0;
    if (frameSamples < 2 || !events) return;
    const uint32_t frameEnd=frameStart+uint32_t(frameSamples-1);
    for (size_t i=0;i<eventCount;++i) {
        if (events[i].channel!=0) continue;
        const uint32_t s=events[i].sample_idx;
        uint32_t nextS=UINT32_MAX;
        uint32_t nextD=UINT32_MAX;
        // NN event log is not time-sorted (it arrives channel-by-channel).
        for (size_t j=0;j<eventCount;++j) {
            const uint32_t t=events[j].sample_idx;
            if (t<=s) continue;
            if (events[j].channel==0 && t<nextS) nextS=t;
            if (events[j].channel==1 && t<nextD) nextD=t;
        }
        if (nextD==UINT32_MAX || nextD>=nextS ||
            nextD-s>MAX_S_TO_D_SAMPLES ||
            s>=frameEnd || nextD<=frameStart) continue;

        // mask[k] is for the segment connecting samples k-1 and k,
        // so the colored span begins immediately AFTER S and ends AT D.
        const size_t first=(s<frameStart) ? 1 : size_t(s-frameStart+1);
        const size_t last=(nextD>frameEnd) ? frameSamples-1
                                            : size_t(nextD-frameStart);
        for (size_t k=first;k<=last;++k) mask[k]=1;
    }
}
} // namespace peaknet_segments
