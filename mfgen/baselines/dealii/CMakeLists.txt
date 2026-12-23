# Build the deal.II matrix-free BP baseline:
#   cmake -S mfgen/baselines/dealii -B build_dealii_bp -DDEAL_II_DIR=<prefix>/install
#   cmake --build build_dealii_bp
# DEALII_BP_MAX_DEGREE (default 8) limits the compiled degrees (smoke tests use 2).
cmake_minimum_required(VERSION 3.13.4)
find_package(deal.II 9.5 REQUIRED HINTS ${DEAL_II_DIR} $ENV{DEAL_II_DIR})
deal_ii_initialize_cached_variables()
project(dealii_bp CXX)
set(DEALII_BP_MAX_DEGREE 8 CACHE STRING "highest polynomial degree compiled")
add_executable(dealii_bp dealii_bp.cc)
target_compile_definitions(dealii_bp PRIVATE DEALII_BP_MAX_DEGREE=${DEALII_BP_MAX_DEGREE})
deal_ii_setup_target(dealii_bp RELEASE)
