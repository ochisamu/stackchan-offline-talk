# Flash layout from partitions.csv and chibi/prepare.py, end exclusive.
math(EXPR limit "0x210000 - 0x10000")
file(SIZE "${IMAGE}" bytes)
if(bytes GREATER limit)
    message(FATAL_ERROR "StackChan app is ${bytes} bytes. Above ${limit} it overlaps chibi weights at 0x210000.")
endif()
math(EXPR free_bytes "${limit} - ${bytes}")
message(STATUS "StackChan app: ${bytes} bytes, ${free_bytes} bytes free before chibi weights")
