set(RALOMI_SOURCE "${CMAKE_CURRENT_LIST_DIR}/../.cache/ralomi/esp32s3/firmware/main")
if(NOT EXISTS "${RALOMI_SOURCE}/features.cpp")
    message(FATAL_ERROR "Run python3 tools/fetch_ralomi.py from offline-voice first")
endif()
idf_component_register(SRCS "ralomi_bridge.cpp" "${RALOMI_SOURCE}/features.cpp"
    INCLUDE_DIRS "." "${RALOMI_SOURCE}" REQUIRES esp-dl esp-dsp esp_timer esp_partition)
target_compile_features(${COMPONENT_LIB} PRIVATE cxx_std_17)
