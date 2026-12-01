include_directories(${CMAKE_CURRENT_SOURCE_DIR})

add_subdirectory(cli)
add_subdirectory(server)
add_subdirectory(te_dump)

if(SD_CUDA AND NOT SD_BUILD_SHARED_LIBS)
    add_executable(h3-light-vae-probe EXCLUDE_FROM_ALL h3_vae_probe.cpp)
    target_include_directories(h3-light-vae-probe PRIVATE "${CMAKE_SOURCE_DIR}/src")
    target_link_libraries(h3-light-vae-probe PRIVATE stable-diffusion)
    if(MSVC)
        target_compile_options(h3-light-vae-probe PRIVATE /bigobj)
    endif()
endif()
