#include <initializer_list>
#include <assert.h>
#include <stdio.h>
#include "peaknet_logit_record.h"
using namespace peaknet_logit_record;
constexpr size_t N=1001;
static int8_t qs(uint32_t n) {return int8_t(int(n%256)-128);}
static int8_t qd(uint32_t n) {return int8_t(127-int(n%256));}
static void fill(int8_t* out,uint32_t w) {
    for(unsigned j=0;j<peaknet_live::WINDOW;++j) {out[j]=qs(w+j);out[j+peaknet_live::WINDOW]=qd(w+j);}
}
int main() {
    Capture<N> r;
    int8_t out[512], s=0,d=0;
    for(uint32_t base : {uint32_t(4096),uint32_t(0xFFFFFF00u)}) {
        for(unsigned phase=0;phase<128;++phase) {
            const uint32_t start=base+phase;
            r.begin(start);
            assert(r.count()==0 && r.drained() && !r.tailReady());
            uint32_t w=base-256;
            unsigned jobs=0;
            for(;jobs<20;w+=128,++jobs) {
                // windows already completed before BOOT cannot cover future samples.
                if(int32_t(w+256-start)<=0) continue;
                r.submit(w); assert(!r.drained());
                r.finish(w-128); assert(!r.drained());
                fill(out,w); r.append(out,w); r.finish(w); assert(r.drained());
                if(r.tailReady()) break;
            }
            assert(jobs<20); assert(r.count()==N);
            unsigned tail=w+256-(start+N); assert(tail>=32 && tail<=159);
            for(unsigned i=0;i<N;++i) {assert(r.get(i,s,d));assert(s==qs(start+i)&&d==qd(start+i));}
            r.seal();fill(out,w);out[96]=0;r.append(out,w);assert(r.count()==N);
        }
    }
    // Simulate latest-window overwrite, contact skip, valid zero and a timeout seal.
    r.begin(1000);r.submit(904);fill(out,904);out[96]=0;out[352]=0;r.append(out,904);r.finish(904);
    assert(r.get(0,s,d)&&s==0&&d==0);assert(r.count()==128);
    r.submit(1032);r.submit(1160);r.finish(1032);assert(!r.drained());
    r.finish(1160);assert(r.drained()); // contact skip: no append
    assert(!r.get(128,s,d)&&!r.get(256,s,d));
    r.submit(1288);fill(out,1288);r.append(out,1288);r.finish(1288);
    assert(r.count()==256);assert(r.get(384,s,d));
    r.submit(1416);r.seal();fill(out,1416);r.append(out,1416);r.finish(1416);
    assert(r.count()==256&&!r.get(512,s,d));
    r.begin(7000); assert(r.count()==0&&!r.get(0,s,d));
    printf("PASS: 256 phase/wrap scenarios, full alignment, tail 32..159, gaps, zero logits, drain and seal. Capture size %zu bytes.\n",sizeof(r));
}
