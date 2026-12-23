idf_component_register(SRCS "bridge.cpp" "src/quant_s3.S" "src/recognizer.cpp" "src/runtime.cpp"
  "src/kernels_ref.cpp" "src/nn_ops.cpp" "src/ctc.cpp" "src/encoder.cpp"
  "src/subsample.cpp" "src/fbank.cpp" "src/matmul_q4.cpp" "src/matmul_q8.cpp"
  "src/model_loader.cpp"
  INCLUDE_DIRS "include" "../../ralomi" REQUIRES spi_flash esp_timer esp_rom esp_driver_usb_serial_jtag)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -ffp-contract=off)
target_compile_definitions(${COMPONENT_LIB} PUBLIC K151_CHIBI_ASR=1)

# The release pins the paired model. Omit the path for six-layer comparisons.
if(K151_STREAM_MODEL)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${K151_STREAM_MODEL}" "${CMAKE_CURRENT_LIST_DIR}/distill/model_id.py")
    execute_process(COMMAND "${PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/distill/model_id.py"
        "${K151_STREAM_MODEL}" RESULT_VARIABLE status OUTPUT_VARIABLE model_id
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT status EQUAL 0 OR NOT model_id)
        message(FATAL_ERROR "Invalid K151 streaming student")
    endif()
    target_compile_definitions(${COMPONENT_LIB} PUBLIC K151_ENC_PREVIEW=1)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ${model_id})
    if("K151_FULL_Q3=1" IN_LIST model_id)
        target_compile_definitions(${COMPONENT_LIB} PUBLIC K151_ASR12=1)
    endif()
    if("K151_DEEP_ASR=1" IN_LIST model_id)
        target_compile_definitions(${COMPONENT_LIB} PUBLIC K151_PCM_FIXTURE=1)
    endif()
endif()
