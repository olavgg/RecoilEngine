/*-------------------------------------------------------------------------
 *
 * SimSimd.h
 *	  Deterministic AVX2 helpers for synced game simulation loops.
 *
 * Synced simulation code (line-of-sight grids, unit radius queries) must
 * produce the exact same result bit-for-bit on every player's machine so
 * multiplayer games never desync. The functions here use AVX2 strictly
 * without FMA (fused multiply-add) or floating-point reassociation so the
 * math matches the plain scalar loop identically.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/Sim/Misc/SimSimd.h
 *
 *-------------------------------------------------------------------------
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define RECOIL_SIM_SIMD_X86 1
#endif

namespace SimSimd {

inline bool HasAVX2()
{
#if defined(RECOIL_SIM_SIMD_X86) && (defined(__GNUC__) || defined(__clang__))
	static const bool supported = []() {
		__builtin_cpu_init();
		return __builtin_cpu_supports("avx2") != 0;
	}();
	return supported;
#elif defined(__AVX2__)
	return true;
#else
	return false;
#endif
}

#if defined(RECOIL_SIM_SIMD_X86) && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2"), noinline))
inline void AddU16SpanAVX2(uint16_t* dst, size_t count, int16_t amount)
{
	const __m256i vAmt = _mm256_set1_epi16(amount);
	size_t i = 0;
	for (; i + 16u <= count; i += 16u) {
		__m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
		v = _mm256_add_epi16(v, vAmt);
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
	}
	for (; i < count; ++i) {
		dst[i] = static_cast<uint16_t>(dst[i] + amount);
	}
}

// Adds `amount` (>0) to 16 uint16_t LOS entries at a time and returns a 16-bit mask of newly-entered squares (dst[k] == amount).
__attribute__((target("avx2"), noinline))
inline uint32_t AddU16Chunk16CheckNewAVX2(uint16_t* dst, uint16_t amount)
{
	const __m256i vAmt = _mm256_set1_epi16(static_cast<int16_t>(amount));
	__m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst));
	v = _mm256_add_epi16(v, vAmt);
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v);
	const __m256i eq = _mm256_cmpeq_epi16(v, vAmt);
	return static_cast<uint32_t>(_mm256_movemask_epi8(eq));
}

// Strict IEEE-754 (no FMA, no reassociation) 8-wide LOS angle row precalculation:
// outAngles[k] = ((max(0.0f, mipHM[k]) - losHeight) + bonusHeight) * isqrtTbl[x*x + y2]
__attribute__((target("avx2"), noinline))
inline void ComputeLosAnglesRowAVX2(
	const float* __restrict mipHM,
	const float* __restrict isqrtTbl,
	float* __restrict outAngles,
	int startOffX,
	size_t count,
	int y2,
	float losHeight,
	float bonusHeight
)
{
	const __m256 vZero = _mm256_setzero_ps();
	const __m256 vLosH = _mm256_set1_ps(losHeight);
	const __m256 vBonus = _mm256_set1_ps(bonusHeight);
	size_t i = 0;
	for (; i + 8u <= count; i += 8u) {
		const int x0 = startOffX + static_cast<int>(i);
		alignas(32) float invR[8];
		for (int k = 0; k < 8; ++k) {
			const int ox = x0 + k;
			invR[k] = isqrtTbl[ox * ox + y2];
		}
		const __m256 vH = _mm256_loadu_ps(mipHM + i);
		const __m256 vInvR = _mm256_load_ps(invR);
		const __m256 vDh = _mm256_sub_ps(_mm256_max_ps(vZero, vH), vLosH);
		const __m256 vAng = _mm256_mul_ps(_mm256_add_ps(vDh, vBonus), vInvR);
		_mm256_storeu_ps(outAngles + i, vAng);
	}
	for (; i < count; ++i) {
		const int ox = startOffX + static_cast<int>(i);
		const float invR = isqrtTbl[ox * ox + y2];
		const float dh = std::max(0.0f, mipHM[i]) - losHeight;
		outAngles[i] = (dh + bonusHeight) * invR;
	}
}

// Strict IEEE-754 8-wide radius filter matching `pos.SqDistance(u->pos) < (radius + u->radius)^2` bit-for-bit.
__attribute__((target("avx2"), noinline))
inline uint32_t FilterRadiusBatch8AVX2(
	const float px[8], const float py[8], const float pz[8], const float rad[8],
	float qx, float qy, float qz, float qRad, bool spherical
)
{
	const __m256 vQx = _mm256_set1_ps(qx);
	const __m256 vQz = _mm256_set1_ps(qz);
	const __m256 vQRad = _mm256_set1_ps(qRad);

	const __m256 dx = _mm256_sub_ps(vQx, _mm256_loadu_ps(px));
	const __m256 dz = _mm256_sub_ps(vQz, _mm256_loadu_ps(pz));
	__m256 distSq;
	if (spherical) {
		const __m256 vQy = _mm256_set1_ps(qy);
		const __m256 dy = _mm256_sub_ps(vQy, _mm256_loadu_ps(py));
		distSq = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
	} else {
		distSq = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dz, dz));
	}
	const __m256 totRad = _mm256_add_ps(vQRad, _mm256_loadu_ps(rad));
	const __m256 totRadSq = _mm256_mul_ps(totRad, totRad);
	const __m256 cmp = _mm256_cmp_ps(distSq, totRadSq, _CMP_LT_OQ);
	return static_cast<uint32_t>(_mm256_movemask_ps(cmp));
}

// 32-byte AVX2 non-zero bitmask for fast RLE scanning of `char*` LOS ray visibility maps.
__attribute__((target("avx2"), noinline))
inline uint32_t NonZeroMask32AVX2(const char* ptr)
{
	const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
	const __m256i eq0 = _mm256_cmpeq_epi8(v, _mm256_setzero_si256());
	return ~static_cast<uint32_t>(_mm256_movemask_epi8(eq0));
}

#endif

inline void AddU16Span(uint16_t* dst, size_t count, int16_t amount)
{
#if defined(RECOIL_SIM_SIMD_X86) && (defined(__GNUC__) || defined(__clang__))
	if (count >= 16u && HasAVX2()) {
		AddU16SpanAVX2(dst, count, amount);
		return;
	}
#endif
	for (size_t i = 0; i < count; ++i) {
		dst[i] = static_cast<uint16_t>(dst[i] + amount);
	}
}

inline void ComputeLosAnglesRow(
	const float* __restrict mipHM,
	const float* __restrict isqrtTbl,
	float* __restrict outAngles,
	int startOffX,
	size_t count,
	int y2,
	float losHeight,
	float bonusHeight
)
{
#if defined(RECOIL_SIM_SIMD_X86) && (defined(__GNUC__) || defined(__clang__))
	if (count >= 8u && HasAVX2()) {
		ComputeLosAnglesRowAVX2(mipHM, isqrtTbl, outAngles, startOffX, count, y2, losHeight, bonusHeight);
		return;
	}
#endif
	for (size_t i = 0; i < count; ++i) {
		const int ox = startOffX + static_cast<int>(i);
		const float invR = isqrtTbl[ox * ox + y2];
		const float dh = std::max(0.0f, mipHM[i]) - losHeight;
		outAngles[i] = (dh + bonusHeight) * invR;
	}
}

inline uint32_t FilterRadiusBatch8(
	const float px[8], const float py[8], const float pz[8], const float rad[8],
	float qx, float qy, float qz, float qRad, bool spherical
)
{
#if defined(RECOIL_SIM_SIMD_X86) && (defined(__GNUC__) || defined(__clang__))
	if (HasAVX2()) {
		return FilterRadiusBatch8AVX2(px, py, pz, rad, qx, qy, qz, qRad, spherical);
	}
#endif
	uint32_t mask = 0;
	for (int k = 0; k < 8; ++k) {
		const float dx = qx - px[k];
		const float dz = qz - pz[k];
		float distSq;
		if (spherical) {
			const float dy = qy - py[k];
			distSq = (dx * dx + dy * dy) + dz * dz;
		} else {
			distSq = dx * dx + dz * dz;
		}
		const float totRad = qRad + rad[k];
		if (distSq < totRad * totRad)
			mask |= (1u << k);
	}
	return mask;
}

} // namespace SimSimd
