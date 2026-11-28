idf_build_get_property(servo_src STACKCHAN_SERVO_SOURCE)
idf_component_register(SRCS "${servo_src}/SCS.cpp" "${servo_src}/SCSerial.cpp" "${servo_src}/SCSCL.cpp"
                       INCLUDE_DIRS "${servo_src}" REQUIRES esp_driver_uart esp_driver_gpio esp_timer)
