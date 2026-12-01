cmake_minimum_required(VERSION 3.18)
project(my_gbp_cpp LANGUAGES CXX)

option(MY_GBP_BUILD_PYTHON "Build the Python bindings" ON)

find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(my_gbp_cpp STATIC src/gbp.cpp src/manifold.cpp)
target_include_directories(my_gbp_cpp PUBLIC include)
target_compile_features(my_gbp_cpp PUBLIC cxx_std_17)
target_compile_definitions(my_gbp_cpp PUBLIC EIGEN_DONT_PARALLELIZE)
target_link_libraries(my_gbp_cpp PUBLIC Eigen3::Eigen OpenMP::OpenMP_CXX)
set_target_properties(my_gbp_cpp PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MY_GBP_BUILD_PYTHON)
    find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_VARIABLE MY_GBP_NANOBIND_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE MY_GBP_NANOBIND_STATUS
    )
    if(NOT MY_GBP_NANOBIND_STATUS EQUAL 0)
        message(FATAL_ERROR "Install nanobind using ${Python_EXECUTABLE} -m pip install nanobind")
    endif()
    find_package(nanobind CONFIG REQUIRED PATHS "${MY_GBP_NANOBIND_DIR}")
    nanobind_add_module(_my_gbp_cpp NB_STATIC src/bindings.cpp)
    target_link_libraries(_my_gbp_cpp PRIVATE my_gbp_cpp)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
                "import os, sys, sysconfig; print(os.path.relpath(sysconfig.get_path('platlib'), sys.prefix))"
        OUTPUT_VARIABLE MY_GBP_PYTHON_INSTALL_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE MY_GBP_PYTHON_INSTALL_STATUS
    )
    if(NOT MY_GBP_PYTHON_INSTALL_STATUS EQUAL 0 OR NOT MY_GBP_PYTHON_INSTALL_DIR)
        message(FATAL_ERROR "Could not find the site-packages path for ${Python_EXECUTABLE}")
    endif()
    install(TARGETS _my_gbp_cpp
        LIBRARY DESTINATION "${MY_GBP_PYTHON_INSTALL_DIR}"
        RUNTIME DESTINATION "${MY_GBP_PYTHON_INSTALL_DIR}")
endif()
