cmake_minimum_required(VERSION 3.16)
set(K151_LEXIBIT ON)
set(K151_STREAM_MODEL "${CMAKE_CURRENT_LIST_DIR}/models/asr.bin" CACHE FILEPATH "Reassembled chibi-asr model")
foreach(asset IN ITEMS "${K151_STREAM_MODEL}" "${CMAKE_CURRENT_LIST_DIR}/models/c105.bin")
    if(NOT EXISTS "${asset}")
        message(FATAL_ERROR "Missing ${asset}. Run prepare_models.py on the v0.10.0 release first.")
    endif()
endforeach()
file(SHA256 "${K151_STREAM_MODEL}" asr_hash)
file(SHA256 "${CMAKE_CURRENT_LIST_DIR}/models/c105.bin" reply_hash)
if(NOT asr_hash STREQUAL "6df2da097e46be9325113567fcc9006960184fe6e1936afb2997c5f4e40ab7a7"
   OR NOT reply_hash STREQUAL "f06b0faa7a1b6501c39fc261b2aad9fdb0a5d72d625cc1c8897e87b941fd29c0")
    message(FATAL_ERROR "v0.10.0 model mismatch. Run prepare_models.py with the matching release ZIP.")
endif()
set(EXTRA_COMPONENT_DIRS
    "${CMAKE_CURRENT_LIST_DIR}/asr_s3"
    "${CMAKE_CURRENT_LIST_DIR}/../third_party/sanoTTS-jp/esp32/components")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
include(FetchContent)
FetchContent_Declare(stackchan_fvad
    URL https://codeload.github.com/dpirch/libfvad/tar.gz/refs/tags/v1.0
    URL_HASH SHA256=8c8a1e4911a454b1a8e3ed062abbce4865eea3fc794417e2c96373309174215c)
FetchContent_MakeAvailable(stackchan_fvad)
idf_build_set_property(STACKCHAN_COMPACT_MEL ON)
idf_build_set_property(STACKCHAN_FVAD_SOURCE "${stackchan_fvad_SOURCE_DIR}")
FetchContent_Declare(stackchan_bsp
    URL https://codeload.github.com/m5stack/StackChan-BSP/tar.gz/e2f3b02dbe7f28e26a02adc72bef3aa2c545e4a0
    URL_HASH SHA256=ff26feeea9a61d224a5f5baa122d6c93005d937475e70fa547445bf96dd6d81a)
FetchContent_MakeAvailable(stackchan_bsp)
idf_build_set_property(STACKCHAN_SERVO_SOURCE "${stackchan_bsp_SOURCE_DIR}/src/drivers/FTServo_Arduino/src")
set(PROJECT_VER "0.10.0")
project(stackchan_offline_voice)

# The nominal 4 MiB app partition also holds a chibi weight region.
add_custom_target(check_stackchan_app
    COMMAND "${CMAKE_COMMAND}" "-DIMAGE=${CMAKE_BINARY_DIR}/${PROJECT_NAME}.bin"
            -P "${CMAKE_CURRENT_LIST_DIR}/check_app_size.cmake"
    DEPENDS gen_project_binary
    VERBATIM)
add_dependencies(app check_stackchan_app)
if(TARGET flash)
    add_dependencies(flash check_stackchan_app)
endif()
if(TARGET app-flash)
    add_dependencies(app-flash check_stackchan_app)
endif()
