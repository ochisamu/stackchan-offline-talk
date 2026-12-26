cmake_minimum_required(VERSION 3.16)
option(K151_LEXIBIT "Use the v0.4.0 kana model and distilled mio" ON)
set(K151_MAME_ENCODER "" CACHE FILEPATH "Optional 469840-byte mame hybrid encoder paired with the mio decoder")
if(K151_MAME_ENCODER)
    if(NOT K151_LEXIBIT OR NOT K151_STREAM_MODEL)
        message(FATAL_ERROR "The hybrid build needs K151_LEXIBIT and K151_STREAM_MODEL")
    endif()
    file(SIZE "${K151_MAME_ENCODER}" enc_bytes)
    if(NOT enc_bytes EQUAL 469840)
        message(FATAL_ERROR "Expected the exported 469840-byte hybrid encoder")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${K151_MAME_ENCODER}")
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
if(K151_STREAM_MODEL)
    set(PROJECT_VER "0.8.1")
else()
    set(PROJECT_VER "0.6.0-asr6")
endif()
if(K151_MAME_ENCODER)
    set(PROJECT_VER "mame-hybrid")
endif()
project(stackchan_offline_voice)
if(K151_MAME_ENCODER)
    idf_build_get_property(python PYTHON)
    execute_process(COMMAND "${python}" -c
        "import pathlib,sys,zlib;print(zlib.crc32(pathlib.Path(sys.argv[1]).read_bytes()))"
        "${K151_MAME_ENCODER}" OUTPUT_VARIABLE enc_crc OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE crc_result)
    if(NOT crc_result EQUAL 0 OR NOT enc_crc MATCHES "^[0-9]+$")
        message(FATAL_ERROR "Cannot compute hybrid encoder CRC")
    endif()
    idf_component_get_property(main_lib main COMPONENT_LIB)
    target_compile_definitions(${main_lib} PRIVATE K151_MAME_HYBRID=1 K151_MAME_CRC=${enc_crc}u)
endif()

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
