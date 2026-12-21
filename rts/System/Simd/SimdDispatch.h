/*-------------------------------------------------------------------------
 *
 * SimdDispatch.h
 *	  Runtime CPU feature detection and SIMD helper functions.
 *
 * Recoil runs on many different x86-64 CPUs: older chips only have SSE2,
 * while newer ones (Haswell/Ryzen and up) support AVX2 and FMA instructions
 * that process 8 floats at once. Rather than shipping two separate game
 * binaries, this header detects CPU support at runtime once and picks the
 * fast AVX2+FMA path or the safe scalar fallback automatically.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/System/Simd/SimdDispatch.h
 *
 *-------------------------------------------------------------------------
 */

#pragma once

#include <cstdint>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
	#define RECOIL_HAS_X86_AVX2_DISPATCH 1
	#define RECOIL_TARGET_AVX2_FMA __attribute__((target("avx2,fma")))
	#include <immintrin.h>
#else
	#define RECOIL_HAS_X86_AVX2_DISPATCH 0
	#define RECOIL_TARGET_AVX2_FMA
#endif

namespace RecoilSimd {

// Runtime CPUID check for x86-64-v3 (Haswell / Ryzen / Skylake and newer: AVX2 + FMA + BMI2).
// Allows a single portable binary to use AVX2+FMA on modern CPUs while falling back cleanly on older CPUs.
inline bool HasAvx2Fma()
{
#if RECOIL_HAS_X86_AVX2_DISPATCH
	static const bool supported = []() {
		__builtin_cpu_init();
		return (__builtin_cpu_supports("avx2") != 0) && (__builtin_cpu_supports("fma") != 0);
	}();
	return supported;
#else
	return false;
#endif
}

inline const char* ActiveSimdLevelName()
{
	return HasAvx2Fma() ? "x86-64-v3 (AVX2+FMA)" : "baseline x86-64 (SSE2 fallback)";
}

#if RECOIL_HAS_X86_AVX2_DISPATCH

// Tests 8 bounding spheres against 6 frustum planes simultaneously using AVX2+FMA.
// Returns an 8-bit mask where bit i is 1 iff sphere i is inside or intersecting all 6 planes.
RECOIL_TARGET_AVX2_FMA
inline uint32_t CullSpheres8Avx2(
	const float cx[8],
	const float cy[8],
	const float cz[8],
	const float rad[8],
	const float planes[6][4]
)
{
	const __m256 vx = _mm256_loadu_ps(cx);
	const __m256 vy = _mm256_loadu_ps(cy);
	const __m256 vz = _mm256_loadu_ps(cz);
	const __m256 negR = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_loadu_ps(rad));
	__m256 vis = _mm256_cmp_ps(vx, vx, _CMP_EQ_OQ); // all-1s mask

	for (int p = 0; p < 6; ++p) {
		const __m256 nx = _mm256_set1_ps(planes[p][0]);
		const __m256 ny = _mm256_set1_ps(planes[p][1]);
		const __m256 nz = _mm256_set1_ps(planes[p][2]);
		const __m256 pd = _mm256_set1_ps(planes[p][3]);
		__m256 dist = _mm256_fmadd_ps(nx, vx, pd);
		dist = _mm256_fmadd_ps(ny, vy, dist);
		dist = _mm256_fmadd_ps(nz, vz, dist);
		vis = _mm256_and_ps(vis, _mm256_cmp_ps(dist, negR, _CMP_GE_OQ));
	}
	return static_cast<uint32_t>(_mm256_movemask_ps(vis));
}

#endif // RECOIL_HAS_X86_AVX2_DISPATCH

inline uint32_t CullSpheres8Scalar(
	const float cx[8],
	const float cy[8],
	const float cz[8],
	const float rad[8],
	const float planes[6][4]
)
{
	uint32_t mask = 0u;
	for (int i = 0; i < 8; ++i) {
		const float negR = -rad[i];
		bool vis = true;
		for (int p = 0; p < 6; ++p) {
			if (planes[p][0] * cx[i] + planes[p][1] * cy[i] + planes[p][2] * cz[i] + planes[p][3] < negR) {
				vis = false;
				break;
			}
		}
		if (vis)
			mask |= (1u << i);
	}
	return mask;
}

inline uint32_t CullSpheres8(
	const float cx[8],
	const float cy[8],
	const float cz[8],
	const float rad[8],
	const float planes[6][4]
)
{
#if RECOIL_HAS_X86_AVX2_DISPATCH
	if (HasAvx2Fma())
		return CullSpheres8Avx2(cx, cy, cz, rad, planes);
#endif
	return CullSpheres8Scalar(cx, cy, cz, rad, planes);
}

} // namespace RecoilSimd
