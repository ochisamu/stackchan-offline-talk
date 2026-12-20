#include "../main/companion.hpp"
#include <cassert>
#include <string>
int main() {
    for (auto phrase : {"おつかれさま。すこしやすもおね","おつかれさますこしやすもおね。" }) {
        auto reply=shortVoice(phrase,"おつかれさま。すこしやすもうね。");
        assert(reply.id && !std::strcmp(reply.reading,"おつかれさま"));
        assert(!std::strcmp(reply.display,"お疲れさま"));
    }
    for(auto phrase:{"しんだんわできないよ。せんもんかにそおだんしてね",
        "おつかれさま。すこしやすもおねじゃないよ","知らない。返事だよ。","にだよ",""})
        assert(shortVoice(phrase,"字幕").reading==phrase);
    std::string longText(500,'a');
    assert(!shortVoice(longText.c_str(),"").id);
    reply_fact name{};
    assert(stackchan_phrase("なまえおおしえて",name));
    assert(!std::strcmp(shortVoice(name.reading,name.display).reading,"すたっくちゃんだよ"));
}
