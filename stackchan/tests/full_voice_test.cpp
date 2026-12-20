#include <initializer_list>
#include "../main/companion.hpp"
#include <cassert>
#include <cstring>

int main() {
    // Replies containing a second sentence retain both sentences in the reading.
    for (const char *phrase : {"おつかれさま。すこしやすもおね", "すたっくちゃんだよ。よろしくね",
                              "あおがすきだよ。あなたわどお", "しんだんわできないよ。せんもんかにそおだんしてね"}) {
        const auto reply = stackchan_generated(phrase);
        assert(!std::strcmp(reply.reading, phrase));
    }
    reply_fact name{};
    assert(stackchan_phrase("なまえおおしえて", name));
    assert(!std::strcmp(name.reading, "すたっくちゃんだよ。よろしくね"));
}
