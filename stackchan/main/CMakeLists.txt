set(LAB "${CMAKE_CURRENT_LIST_DIR}/../..")
set(yomi "../chibi/chibi.cpp")
set(voice_headers "${LAB}/.cache/chibi-lab")
if(K151_LEXIBIT)
    set(yomi "../chibi/lexibit/kana.cpp")
    set(voice_headers "../chibi/lexibit")
endif()
idf_component_register(SRCS "../chibi/student/tts.cpp" "../chibi/student/synth.cpp" "main.cpp" "lm_project.cpp" "${yomi}" "../chibi/dot16.S" "speech.c" "speech_output.c"
    "${LAB}/firmware/main/lm_bridge.c" "${LAB}/tiny_lm/klm.c"
    "${LAB}/runtime/reply_support.c"
    INCLUDE_DIRS "." "../chibi" "${voice_headers}" "${LAB}/firmware/main" "${LAB}/tiny_lm" "${LAB}/runtime" "${CMAKE_CURRENT_LIST_DIR}/../generated"
    REQUIRES esp-dsp spi_flash nvs_flash ftservo fvad mbedtls ralomi saanotts_core esp_driver_usb_serial_jtag esp_partition esp_timer esp_psram)
target_compile_definitions(${COMPONENT_LIB} PRIVATE KLM_BATCH=12 KLM_S3_PROJECT=1 KLM_PAIR_HINTS=1 KLM_BPE=1 KLM_DIM=256 KLM_HEADS=8 KLM_FF=768)

# Limit ESP-DL registration to the fixed Ralomi graph on StackChan.
# The RLCD target has its own build and does not use this manifest.
idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
include("${espdl_dir}/cmake/compile_register.cmake")
esp_dl_compile_add_yml("${CMAKE_CURRENT_LIST_DIR}/ralomi.compile_req.yml")

set_source_files_properties("../chibi/student/tts.cpp" "../chibi/student/synth.cpp"
    PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math;-fno-math-errno;-std=gnu++17"
               COMPILE_DEFINITIONS "chibi=student;CHIBI_MAPPED=1")

if(K151_LEXIBIT)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE K151_LEXIBIT=1)
    target_add_binary_data(${COMPONENT_LIB} "${CMAKE_CURRENT_LIST_DIR}/../chibi/lexibit/fade48.bin" BINARY)
endif()
