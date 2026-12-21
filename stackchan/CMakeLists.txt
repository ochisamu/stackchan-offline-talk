cmake_minimum_required(VERSION 3.16)
option(K151_LEXIBIT "Use the v0.4.0 kana model and distilled mio" ON)
set(EXTRA_COMPONENT_DIRS
    "${CMAKE_CURRENT_LIST_DIR}/../ralomi"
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
set(PROJECT_VER "0.4.0")
project(stackchan_offline_voice)

# Keep the standalone StackChan decoder separate from the RLCD build.
idf_component_get_property(ralomi_lib ralomi COMPONENT_LIB)
target_compile_definitions(${ralomi_lib} PRIVATE STACKCHAN_MORA_BEAM=1)

# The Ralomi component lives outside the IDF project root. Keep its assertion
# paths relative in the distributable image, including GCC's // form.
get_filename_component(ralomi_path "${CMAKE_CURRENT_LIST_DIR}/../ralomi" ABSOLUTE)
target_compile_options(${ralomi_lib} PRIVATE
    "-fmacro-prefix-map=${ralomi_path}=ralomi"
    "-fmacro-prefix-map=/${ralomi_path}=ralomi")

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
