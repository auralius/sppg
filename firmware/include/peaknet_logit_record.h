#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "peaknet_live.h"

// All mutating operations and status reads are protected by the caller's lock.
// After seal(), the captured arrays are immutable until the next begin().
namespace peaknet_logit_record {
template<size_t N> class Capture {
    int8_t s_[N], d_[N];
    uint8_t valid_[(N+7)/8];
    uint32_t start_=0, last_=0;
    bool active_=false, submitted_=false, finished_=false;
    size_t count_=0;
public:
    void begin(uint32_t start) {
        start_=start; last_=0; count_=0;
        memset(valid_,0,sizeof(valid_));
        active_=true; submitted_=false; finished_=false;
    }
    void submit(uint32_t start) {
        if (!active_) return;
        last_=start; submitted_=true; finished_=false;
    }
    void finish(uint32_t start) {
        if(active_ && submitted_ && start==last_) finished_=true;
    }
    bool drained() const { return !submitted_ || finished_; }
    bool tailReady() const {
        // Signed relative distance is safe for short recordings across uint32 wrap.
        return submitted_ && int32_t(last_+uint32_t(peaknet_live::LAST_DECODE_EXCLUSIVE)-start_)>=int32_t(N);
    }
    void append(const int8_t* output,uint32_t windowStart) {
        if(!active_) return;
        for(size_t j=peaknet_live::FIRST_DECODE;j<peaknet_live::LAST_DECODE_EXCLUSIVE;++j) {
            const uint32_t i=windowStart+uint32_t(j)-start_;
            if(i>=N) continue;
            const uint8_t mask=uint8_t(1u<<(i&7u));
            if(!(valid_[i/8]&mask)) { valid_[i/8]|=mask; ++count_; }
            s_[i]=output[j]; d_[i]=output[peaknet_live::WINDOW+j];
        }
    }
    void seal() { active_=false; }
    bool get(size_t i,int8_t& s,int8_t& d) const {
        if(i>=N || !(valid_[i/8]&(1u<<(i&7u)))) return false;
        s=s_[i]; d=d_[i]; return true;
    }
    size_t count() const { return count_; }
    uint32_t start() const { return start_; }
    bool hasSubmission() const { return submitted_; }
    uint32_t lastSubmission() const { return last_; }
};
} // namespace peaknet_logit_record
