#include <initializer_list>
#include "../main/companion.hpp"
#include <cassert>
#include <cstring>

int main() {
    // Preserve both sentences, and old instructions formerly rewritten by the firmware.
    for (const char *phrase : {"がめんのみぎしたをおしてね", "きいぼたんおおしてはなしてね。",
                              "たっちしたあとごびょおだけきくよ", "ぶうとぼたんおおしてはなしてね",
                              "おつかれさま。すこしやすもおね", "すたっくちゃんだよ。よろしくね",
                              "あおがすきだよ。あなたわどお", "しんだんわできないよ。せんもんかにそおだんしてね"}) {
        const auto reply = stackchan_generated(phrase);
        assert(reply.reading == phrase && reply.display);
    }
}
