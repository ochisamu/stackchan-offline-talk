idf_component_register(SRCS "bridge.cpp" "src/quant_s3.S" "src/recognizer.cpp" "src/runtime.cpp"
  "src/kernels_ref.cpp" "src/nn_ops.cpp" "src/ctc.cpp" "src/encoder.cpp"
  "src/subsample.cpp" "src/fbank.cpp" "src/matmul_q4.cpp" "src/matmul_q8.cpp"
  "src/model_loader.cpp"
  INCLUDE_DIRS "include" "../../ralomi" REQUIRES spi_flash esp_timer esp_rom esp_driver_usb_serial_jtag)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -ffp-contract=off)
target_compile_definitions(${COMPONENT_LIB} PUBLIC K151_CHIBI_ASR=1)
