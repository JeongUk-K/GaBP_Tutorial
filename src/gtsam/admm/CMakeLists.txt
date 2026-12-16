cmake_minimum_required(VERSION 3.18)
project(admm_gtsam LANGUAGES CXX)

find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(Eigen3 3.4 REQUIRED NO_MODULE)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE nano_status)
if(NOT nano_status EQUAL 0)
    message(FATAL_ERROR "Install nanobind in the selected Python environment")
endif()
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_admm_gtsam NB_STATIC ConsensusADMM.cpp bindings.cpp)
target_include_directories(_admm_gtsam PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../include")
target_link_libraries(_admm_gtsam PRIVATE Eigen3::Eigen)
target_compile_features(_admm_gtsam PRIVATE cxx_std_17)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
            "import os, sys, sysconfig; print(os.path.relpath(sysconfig.get_path('platlib'), sys.prefix))"
    OUTPUT_VARIABLE python_install_dir OUTPUT_STRIP_TRAILING_WHITESPACE)
install(TARGETS _admm_gtsam LIBRARY DESTINATION "${python_install_dir}")
