set(TARGET sdcpp-te)

add_executable(${TARGET}
    main.cpp
)
target_include_directories(${TARGET} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
    "${CMAKE_SOURCE_DIR}/src"
)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE stable-diffusion ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PUBLIC c_std_11 cxx_std_17)

if(SD_BUILD_TE_RUNTIME)
    add_library(sdcpp-te-runtime SHARED runtime.cpp)
    target_include_directories(sdcpp-te-runtime PRIVATE "${CMAKE_SOURCE_DIR}/src")
    target_link_libraries(sdcpp-te-runtime PRIVATE stable-diffusion)
    target_compile_features(sdcpp-te-runtime PRIVATE cxx_std_17)
    install(TARGETS sdcpp-te-runtime RUNTIME LIBRARY)
endif()
