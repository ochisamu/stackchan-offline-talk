#pragma once
#ifdef K151_MAME_HYBRID
#define CHIBI_PROFILE "MIO_MAME_HYBRID"
#define CHIBI_SUFFIX "-hybrid"
#else
#define CHIBI_PROFILE "MIO_DISTILL"
#define CHIBI_SUFFIX "-distill"
#endif
constexpr bool distilledVoice = true;
#define CHIBI_VOICE "mio"
constexpr bool enableSano = false;
