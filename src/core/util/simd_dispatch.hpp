#pragma once

/*
 * GCC supports target_clones cleanly on C++ templates, whereas Clang's
 * target_clones lowering on Linux x86_64 can omit comdat definitions of inline
 * member functions (e.g. BufferPtr copy ctor/dtor) reached through template
 * callees, causing undefined references when linking static archives.
 */
#if defined(__linux__) && defined(__x86_64__) && \
    defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9 && \
    !defined(__AVX2__)
#  define YAAP_SIMD_MULTIVERSION __attribute__((target_clones("avx2", "avx512f", "default")))
#  define YAAP_SIMD_HOT_FN static YAAP_SIMD_MULTIVERSION
#  define YAAP_HAS_RUNTIME_SIMD_MULTIVERSION 1
#else
#  define YAAP_SIMD_MULTIVERSION
#  define YAAP_SIMD_HOT_FN static inline
#  define YAAP_HAS_RUNTIME_SIMD_MULTIVERSION 0
#endif

namespace yaap::core {

inline constexpr bool kHasRuntimeSimdMultiversion = (YAAP_HAS_RUNTIME_SIMD_MULTIVERSION != 0);

}  // namespace yaap::core
