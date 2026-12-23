#include "peaknet_confidence.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
using namespace peaknet_confidence;
int main() {
    Mapping m; const float scale=.1346057952f; m.init(scale);
    double worst=0;
    for(int s=-128;s<128;++s) for(int d=-128;d<128;++d) {
        double ref=(1/(1+exp(-s*double(scale)))+1/(1+exp(-d*double(scale))))/2;
        double err=fabs(m.combine(s,d)/255.0-ref); if(err>worst) worst=err;
        assert(err<.0021); assert(m.combine(s,d)==m.combine(d,s));
    }
    assert(m.combine(-128,-128)==0 && m.combine(127,127)==255);
    assert(m.combine(0,0)==128 && m.color(128)==0xf800);
    assert(m.color(0)==0x07ff && m.color(255)==0xffe0);
    assert(m.lineColor(0,256)==MISSING_COLOR && m.lineColor(0,255)==m.color(128));
    History h; int8_t logits[512]; memset(logits,-128,sizeof(logits));
    logits[96]=127; logits[256+97]=127;
    uint16_t out[400]; h.snapshot(90,400,out); for(auto c:out) assert(c==MISSING);
    h.append(logits,0,m); h.append(logits,256,m); h.snapshot(90,400,out);
    assert(out[5]==MISSING && out[6]==m.combine(127,-128) && out[7]==m.combine(-128,127));
    assert(out[133]==0 && out[134]==MISSING && out[261]==MISSING && out[262]==m.combine(127,-128));
    h.clear(); h.snapshot(90,400,out); for(auto c:out) assert(c==MISSING);
    h.append(logits,UINT32_MAX-99,m); h.snapshot(UINT32_MAX-4,10,out);
    assert(out[0]==MISSING && out[1]==m.combine(127,-128) && out[3]==0);
    h.clear(); for(unsigned i=0;i<9;++i) h.append(logits,128*i,m);
    h.snapshot(96,256,out); assert(out[0]==MISSING && out[128]==m.combine(127,-128));
    printf("PASS: 65536 logit pairs, palette, line color, gaps, clear, wraparound, eviction; worst score error %.7f; history %zu bytes, LUTs %zu bytes\n",worst,sizeof(h),sizeof(m));
}
