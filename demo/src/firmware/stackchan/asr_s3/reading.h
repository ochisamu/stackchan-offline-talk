#pragma once
#include <string>
#include <cstddef>

// Only the 87 known kana-CTC tokens can reach this conversion. The v5 input
// is hiragana, so skip the head's boundary and question symbols.
inline bool to_hiragana(const std::string &str,char *out,size_t cap) {
    if(!out || !cap) return false;
    size_t n=0;
    out[0]=0;
    for(size_t i=0;i<str.size();) {
        if(str[i]=='_') {++i;continue;}
        if(str.size()-i<3) return false;
        const auto *p=reinterpret_cast<const unsigned char *>(str.data()+i);
        i+=3;
        if(p[0]==0xef && p[1]==0xbc && p[2]==0x9f) continue;
        if(n+3>=cap || p[0]!=0xe3 || (p[1]&192)!=128 || (p[2]&192)!=128) return false;
        unsigned c=((p[0]&15)<<12)|((p[1]&63)<<6)|(p[2]&63);
        if(c>=0x30a1 && c<=0x30f6) c-=0x60;
        else if(c!=0x30fc) return false;
        out[n++]=char(0xe0|(c>>12));out[n++]=char(0x80|((c>>6)&63));out[n++]=char(0x80|(c&63));
    }
    out[n]=0;
    return n!=0;
}
