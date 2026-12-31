#pragma once
#include <algorithm>
#include <array>
#include <vector>
#include <fstream>
#include <cstdio>
#include <cmath>
#include <cassert>
#include <cstring>
#include <cstdint>
#include <string>
#include <utility>
namespace muse {
using u32=uint32_t;
using u16=uint16_t;
using u8=uint8_t;
struct Q4 {
  u16 d, m;
  u8 sc[12], q[128];
  int scale() const {return sc[0]&63;}
  int minscale() const {return sc[4]&63;}
  bool uniform() const {
    u32 a,b,c; memcpy(&a,sc,4);memcpy(&b,sc+4,4);memcpy(&c,sc+8,4);
    return (a==sc[0]*0x01010101u) && (b==sc[4]*0x01010101u) && (c==sc[8]*0x01010101u)
        && ((sc[8]&15)+(sc[0]>>6)*16==scale()) && ((sc[8]>>4)+(sc[4]>>6)*16==minscale());
  }
  int at(int n) const {return (q[n/64*32+n%32]>>(n&32?4:0))&15;}
  u16 group4(int n) const {
    u32 b;
    memcpy(&b,q+n/64*32+n%32,4);
    b=(b>>(n&32?4:0))&0x0f0f0f0fu;
    return (u16)(((b>>4)&0x00f0) | (b&15) | ((b>>8)&0x0f00) | ((b>>12)&0xf000));
  }
};
static_assert(sizeof(Q4)==144,"Q4_K expected");
struct Dict {
  u16 codes[65536]; u32 decode[4096]; u16 freq[65536];
  Dict(){
    double p[]={.297327,.254975,.189178,.122831,.070551,.036114,.016798,.012224};
    std::vector<std::pair<double,int>> a;
    for(int i=0;i<4096;i++){
      int k=i;
      double pr=1;
      for(int j=0;j<4;j++,k>>=3)pr*=p[k&7];
      a.push_back({-pr,i});
    }
    std::sort(a.begin(),a.end());
    int enc[4096];
    for(int i=0;i<4096;i++){
      int x=a[i].second; enc[x]=i;
      u32 m=0;
      for(int j=0;j<4;j++,x>>=3)m|=(8u+(x&7))<<(j*8);
      decode[i]=m;
    }
    for(int v=0;v<65536;v++){
      int s=0,m=0;
      for(int j=0;j<4;j++){
        int q=(v>>(j*4))&15;
        s|=(q<8)<<j;m|=(q>=8?q-8:7-q)<<(3*j);
      }
      int r=enc[m];
      codes[v]=(u16)(r*16+s);freq[v]=(r>=819);
      u32 dec=decode[r]^(((s*0x00204081u)&0x01010101u)*15);
      for(int j=0;j<4;j++)if(((dec>>(8*j))&255)!=((v>>(j*4))&15))abort();
    }
  }
};
}

