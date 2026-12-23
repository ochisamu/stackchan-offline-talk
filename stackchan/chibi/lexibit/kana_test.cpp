// Host-only tests for the K151 phonetic input. No model files are needed.
#include "kana.cpp"
#include <cassert>
#include <iostream>

using namespace chibi;

static Input parse(const char *s) {
    Input input;
    assert(input.parse(s));
    return input;
}

static void same(const char *s, const char *pronunciation) {
    Input a=parse(s), b=parse(pronunciation);
    assert(a.key==pronunciation);
    assert(a.n==b.n);
    assert(phones(a,"")==phones(b,""));
}

int main() {
    for (auto &k:kana) {
        Input in=parse(k.text);
        assert(in.n==1 && in.m[0].c==k.c && in.m[0].v==k.v);
    }
    same("おはよう","おはよお");
    same("ありがとう","ありがとお");
    same("うんまたあそぼうね","うんまたあそぼおね");
    same("どうしたの","どおしたの");
    same("おうむがえし","おおむがえし");
    same("きょう","きょお");
    same("とうきょう","とおきょお");
    same("せんせい","せんせえ");
    same("えいが","ええが");
    same("きれい","きれえ");
    same("ていねい","てえねえ");
    same("プレイ","ぷれい");
    same("メイク","めいく");
    same("こんにちは","こんにちわ");
    same("こんばんは","こんばんわ");
    for (auto word:{"おもう","まよう","そろう","かよう","さそう","ていれ","けいと",
                   "きょおうれしかった","はながさくとうれしいね","はなしているよ"})
        assert(parse(word).key==word);
    for (auto s:{"おはよう ございます","おはよう　ございます","おはよう\tございます"})
        same(s,"おはよおございます");
    for (auto s:{"おはよう、ございます","おはよう。ございます","おはよう\r\nございます"})
        assert(parse(s).m[3].boundary==5);
    assert(parse("ど う").key=="どう");
    assert(parse("こーひー").m[1].v==12);
    assert(parse("こーひー").m[3].v==9);
    std::string full;
    for (int i=0;i<Limit;++i) full+="きゃ";
    assert(parse(full.c_str()).n==Limit);
    assert(!Input{}.parse((full+"あ").c_str()));
    for (auto bad:{"","  ","ー","・","漢字","\xe3","\xe3\x81"})
        assert(!Input{}.parse(bad));
    std::cout<<"Passed kana, vowels, pauses and input limits\n";
}
