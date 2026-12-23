#pragma once
#include "reply_support.h"

// Input is the completed SLM output. Only the display may use a caption.
// Never replace a generated reading, even for obsolete hardware advice.
struct StackChanReply { const char *reading, *display; };
inline StackChanReply stackchan_generated(const char *reading) {
    return {reading, reply_display_text(reading)};
}
