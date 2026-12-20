#pragma once
#include <cstring>
#include "reply_support.h"

// Ralomi emits phonetic kana. Match whole utterances, so an unrecognized
// negation or an embedded phrase cannot trigger an unrelated canned reply.
inline bool stackchan_phrase(const char *text, reply_fact &reply) {
    struct Phrase {
        const char *id, *reading, *display;
        const char *forms[8];
    };
    static constexpr Phrase phrases[] = {
        {"name", "すたっくちゃんだよ。よろしくね", "スタックチャンだよ。よろしくね。",
         {"なまえおおしえて","なまえをおしえて","おなまえわ","おなまえは","なまえわなに","なまえはなに","きみのなまえわ"}},
        {"comfortable", "そっか。ちょおどいいのかな", "そっか。ちょうどいいのかな。",
         {"さむくない","さむくないよ","さむくないです","さむくわないよ","さむくはないよ","あつくないよ"}},
        {"not_tired", "げんきがあるんだね。なにしてあそぼっか", "元気があるんだね。なにして遊ぼっか。",
         {"つかれてない","つかれてないよ","つかれていないよ","つかれてないです"}},
        {"play", "いいよ。どんなあそびがすき", "いいよ。どんな遊びが好き？",
         {"いっしょにあそぼう","いっしょにあそぼお","いっしょにあそぼー","いっしょにあそぼ","あそぼう","あそぼー","あそぼ"}},
    };
    size_t n = std::strlen(text);
    while (n >= 3 && (!std::memcmp(text+n-3,"。",3) || !std::memcmp(text+n-3,"？",3))) n -= 3;
    for (const auto &p : phrases) for (const char *form : p.forms) {
        if (form && std::strlen(form) == n && !std::memcmp(text, form, n)) {
            reply = {p.id, p.reading, p.display};
            return true;
        }
    }
    return false;
}

// Shared knowledge still recognizes the same questions. Three hardware answers
// differ on K151, and its generated answers can use the same display captions.
inline constexpr reply_fact stackchan_facts[] = {
    {"echo_button", "たっちしておはなししよお", "タッチしてお話ししよう。"},
    {"reply_button", "あたまかかおにたっちしてね", "頭か顔にタッチしてね。"},
    {"recording", "たっちしてから。はなしおわるまできくよ", "タッチしてから、話し終わるまで聞くよ。"},
    {"identity", "すたっくちゃんだよ。おはなしができるよ", "スタックチャンだよ。お話ができるよ。"},
    {"name", "すたっくちゃんだよ。よろしくね", "スタックチャンだよ。よろしくね。"},
};

inline bool stackchan_lookup(const char *question, reply_fact &fact) {
    if (stackchan_phrase(question, fact)) return true;
    if (!reply_knowledge_lookup(question, &fact)) return false;
    for (const auto &local : stackchan_facts) {
        if (std::strcmp(local.id, fact.id) == 0) {
            fact = local;
            break;
        }
    }
    return true;
}

inline const char *stackchan_caption(const char *reading) {
    for (const auto &local : stackchan_facts) {
        if (std::strcmp(local.reading, reading) == 0) return local.display;
    }
    return reply_display_text(reading);
}

// The v5 weights learned the earlier hardware instructions. Keep spoken answers
// and subtitles together when the generated sentence exactly matches one of them.
inline reply_fact stackchan_generated(const char *reading) {
    struct Legacy { const char *reading, *id; };
    static constexpr Legacy previous[] = {
        {"がめんのみぎしたをおしてね", "echo_button"}, {"がめんのみぎしたおおしてね", "echo_button"},
        {"きいぼたんおおしてはなしてね", "echo_button"},
        {"たっちしたあとごびょうだけきくよ", "recording"}, {"たっちしたあとごびょおだけきくよ", "recording"},
        {"ぼたんおおしたのちだけろくおんするよ", "recording"},
        {"ぶうとぼたんおおしてはなしてね", "reply_button"}
    };
    for (const auto &old : previous) {
        size_t n = std::strlen(old.reading);
        if (!std::strncmp(reading, old.reading, n) && (!reading[n] || !std::strcmp(reading + n, "。"))) {
            for (const auto &local : stackchan_facts)
                if (!std::strcmp(old.id, local.id)) return local;
        }
    }
    return {nullptr, reading, stackchan_caption(reading)};
}
