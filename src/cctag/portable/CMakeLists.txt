target_sources(CCTag PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/Detection.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/Identify.cpp)

add_subdirectory(sycl)
