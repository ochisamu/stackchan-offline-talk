idf_build_get_property(fvad_src STACKCHAN_FVAD_SOURCE)
idf_component_register(SRC_DIRS "${fvad_src}/src" "${fvad_src}/src/vad" "${fvad_src}/src/signal_processing"
                       INCLUDE_DIRS "${fvad_src}/include")

# Keep assertion filenames portable in release images.
target_compile_options(${COMPONENT_LIB} PRIVATE "-fmacro-prefix-map=${fvad_src}=libfvad")
