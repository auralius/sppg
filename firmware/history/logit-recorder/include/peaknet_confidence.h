#pragma once
// Display-only confidence heatmap. Caller owns synchronization of History.
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include "peaknet_live.h"

namespace peaknet_confidence {
constexpr uint16_t MISSING = 256; // distinct from every valid 8-bit score
constexpr uint16_t MISSING_COLOR = 0x7BEF; // grey
constexpr size_t WIDTH = peaknet_live::LAST_DECODE_EXCLUSIVE - peaknet_live::FIRST_DECODE;
static_assert(WIDTH == peaknet_live::HOP, "Decoded regions must tile the timeline");
inline uint16_t rgb565(unsigned r, unsigned g, unsigned b) {
    return uint16_t(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3));
}
// Fixed scale: cyan -> green -> red -> yellow.
// Interpolate in RGB so the lower half does not retrace the upper half.
inline uint16_t palette(uint8_t c) {
    if (c <= 64) return rgb565(0, 255, 255-unsigned(c)*255u/64u);
    if (c <= 128) {
        const unsigned r=unsigned(c-64)*255u/64u;
        return rgb565(r,255-r,0);
    }
    return rgb565(255, unsigned(c-128)*255u/127u, 0);
}
class Mapping {
    uint16_t probability_[256] = {};
    uint16_t color_[256] = {};
public:
    void init(float outputScale) {
        for (unsigned i=0; i<256; ++i) {
            const float z = float(int(i)-128)*outputScale;
            const float p = 1.0f/(1.0f+expf(-z));
            probability_[i] = uint16_t(p*65535.0f+0.5f);
            color_[i] = palette(uint8_t(i));
        }
    }
    uint8_t combine(int8_t s, int8_t d) const {
        const uint32_t sum = uint32_t(probability_[int(s)+128])+probability_[int(d)+128];
        return uint8_t((sum*255u+65535u)/131070u);
    }
    uint16_t color(uint16_t score) const { return score<256 ? color_[score] : MISSING_COLOR; }
    uint16_t lineColor(uint16_t a, uint16_t b) const {
        if (a>=256 || b>=256) return MISSING_COLOR;
        return color_[ (a+b+1u)/2u ];
    }
};
class History {
    static constexpr size_t CAPACITY=8;
    struct Block { uint32_t start; bool valid; uint8_t score[WIDTH]; };
    Block blocks_[CAPACITY] = {};
    size_t next_=0;
public:
    void clear() { for(auto &b:blocks_) b.valid=false; next_=0; }
    void append(const int8_t* logits, uint32_t windowStart, const Mapping& mapping) {
        Block &b=blocks_[next_];
        b.start=windowStart+peaknet_live::FIRST_DECODE;
        for(size_t i=0;i<WIDTH;++i) {
            const size_t j=i+peaknet_live::FIRST_DECODE;
            b.score[i]=mapping.combine(logits[j],logits[peaknet_live::WINDOW+j]);
        }
        b.valid=true;
        next_=(next_+1)%CAPACITY;
    }
    void snapshot(uint32_t start,size_t count,uint16_t* out) const {
        for(size_t i=0;i<count;++i) out[i]=MISSING;
        for(size_t k=0;k<CAPACITY;++k) {
            const Block& b=blocks_[(next_+k)%CAPACITY];
            if(!b.valid) continue;
            for(size_t i=0;i<WIDTH;++i) {
                const uint32_t offset=(b.start+uint32_t(i))-start;
                if(offset<count) out[offset]=b.score[i];
            }
        }
    }
};
} // namespace peaknet_confidence
