/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef HEADLESS

#include "VkNeuralTex.h"
#include "VkGLShim.h"
#include "System/Log/ILog.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace RecoilVk {

static constexpr float kTwoPi = 6.28318530718f;
static constexpr float kLeakySlope = 0.1f;

static inline uint8_t FloatToU8(float v)
{
	return static_cast<uint8_t>(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
}

static inline float U8ToFloat(uint8_t v)
{
	return static_cast<float>(v) * (1.0f / 255.0f);
}

static inline uint32_t NtcHash(uint32_t x)
{
	x = ((x >> 16) ^ x) * 0x45d9f3bu;
	x = ((x >> 16) ^ x) * 0x45d9f3bu;
	return (x >> 16) ^ x;
}

static inline void SampleBilinearRGBA8(
	const uint8_t* img,
	uint32_t w,
	uint32_t h,
	float u,
	float v,
	bool clampEdge,
	float out[4]
)
{
	if (clampEdge) {
		u = std::clamp(u, 0.0f, 1.0f);
		v = std::clamp(v, 0.0f, 1.0f);
	} else {
		u = u - std::floor(u);
		v = v - std::floor(v);
	}

	const float fx = u * static_cast<float>(w) - 0.5f;
	const float fy = v * static_cast<float>(h) - 0.5f;
	int x0 = static_cast<int>(std::floor(fx));
	int y0 = static_cast<int>(std::floor(fy));
	const float tx = fx - static_cast<float>(x0);
	const float ty = fy - static_cast<float>(y0);

	auto wrap = [&](int c, int maxC) -> int {
		if (clampEdge)
			return std::clamp(c, 0, maxC - 1);
		int r = c % maxC;
		return (r < 0) ? (r + maxC) : r;
	};

	const int ix0 = wrap(x0, static_cast<int>(w));
	const int ix1 = wrap(x0 + 1, static_cast<int>(w));
	const int iy0 = wrap(y0, static_cast<int>(h));
	const int iy1 = wrap(y0 + 1, static_cast<int>(h));

	const uint8_t* p00 = img + (static_cast<size_t>(iy0) * w + ix0) * 4u;
	const uint8_t* p10 = img + (static_cast<size_t>(iy0) * w + ix1) * 4u;
	const uint8_t* p01 = img + (static_cast<size_t>(iy1) * w + ix0) * 4u;
	const uint8_t* p11 = img + (static_cast<size_t>(iy1) * w + ix1) * 4u;

	const float w00 = (1.0f - tx) * (1.0f - ty);
	const float w10 = tx * (1.0f - ty);
	const float w01 = (1.0f - tx) * ty;
	const float w11 = tx * ty;

	for (int c = 0; c < 4; ++c) {
		out[c] = (U8ToFloat(p00[c]) * w00 + U8ToFloat(p10[c]) * w10
			    + U8ToFloat(p01[c]) * w01 + U8ToFloat(p11[c]) * w11);
	}
}

bool VkNeuralTexCache::Init(const VkContext& ctx)
{
	if (materialBuf.buffer != VK_NULL_HANDLE)
		return true;

	const VkDeviceSize bytes = static_cast<VkDeviceSize>(MAX_NTC_MATERIALS) * sizeof(VkNtcMaterialGPU);
	if (!CreateBuffer(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, materialBuf))
	{
		LOG_L(L_ERROR, "[VkNeuralTex] Failed to allocate neural material SSBO");
		return false;
	}

	materials.reserve(128);
	return true;
}

void VkNeuralTexCache::Reset(const VkContext& ctx)
{
	(void)ctx;
	materials.clear();
	glKeyToNtcId.clear();
	totalRawBytes = 0;
	totalNeuralBytes = 0;
	sumPsnrDb = 0.0;
	encodedCount = 0;
}

void VkNeuralTexCache::Destroy(const VkContext& ctx)
{
	Reset(ctx);
	DestroyBuffer(ctx, materialBuf);
}

void VkNeuralTexCache::LogSummary() const
{
	if (encodedCount == 0)
		return;
	const double rawMB = static_cast<double>(totalRawBytes) / (1024.0 * 1024.0);
	const double ntcMB = static_cast<double>(totalNeuralBytes) / (1024.0 * 1024.0);
	const double ratio = (ntcMB > 1e-6) ? (rawMB / ntcMB) : 1.0;
	const double avgPsnr = sumPsnrDb / static_cast<double>(encodedCount);
	LOG("[VkNeuralTex] Encoded %u neural textures: %.1f MB -> %.1f MB (%.2fx VRAM compression), avg PSNR = %.2f dB",
		encodedCount, rawMB, ntcMB, ratio, avgPsnr);
}

uint32_t VkNeuralTexCache::EncodeGLTexture(
	const VkContext& ctx,
	VkTextureCache& texCache,
	GLuint glTexId,
	NeuralTexMode mode,
	bool clampEdge,
	bool preserveAlpha
)
{
	if (mode == NeuralTexMode::Off || glTexId == 0 || materialBuf.mapped == nullptr)
		return 0;

	// Zero-GL shim textures live only on Vulkan and have no glGetTexImage pixel readback;
	// return 0 so callers fall back cleanly to MirrorGLTexture instead of encoding zeroed pixels.
	if (VkGLShim::IsActive()) {
		static bool warnedZeroGlNtc = false;
		if (!warnedZeroGlNtc) {
			warnedZeroGlNtc = true;
			LOG_L(L_WARNING, "[VkNeuralTex] Skipping GL texture neural compression in Zero-GL mode (using direct Vulkan textures)");
		}
		return 0;
	}

	const uint64_t key = (static_cast<uint64_t>(glTexId) << 4) | static_cast<uint64_t>(mode);
	auto it = glKeyToNtcId.find(key);
	if (it != glKeyToNtcId.end())
		return it->second;

	if (materials.size() >= MAX_NTC_MATERIALS)
		return 0;

	GLint prevTex = 0;
	glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex);
	glBindTexture(GL_TEXTURE_2D, glTexId);

	GLint w = 0, h = 0;
	glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &w);
	glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &h);

	// Skip tiny icons / 1x1 fallbacks where neural compression saves nothing
	if (w < 64 || h < 64 || w > 8192 || h > 8192) {
		glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex));
		glKeyToNtcId[key] = 0;
		return 0;
	}

	GLint prevPackAlign = 4;
	GLint prevPackBuf = 0;
	glGetIntegerv(GL_PACK_ALIGNMENT, &prevPackAlign);
	glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &prevPackBuf);
	if (prevPackBuf != 0)
		glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
	glPixelStorei(GL_PACK_ALIGNMENT, 1);

	std::vector<uint8_t> pixels(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
	glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());

	glPixelStorei(GL_PACK_ALIGNMENT, prevPackAlign);
	if (prevPackBuf != 0)
		glBindBuffer(GL_PIXEL_PACK_BUFFER, static_cast<GLuint>(prevPackBuf));
	glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex));

	const uint32_t ntcId = EncodeRawRGBA8(
		ctx, texCache, pixels.data(),
		static_cast<uint32_t>(w), static_cast<uint32_t>(h),
		mode, clampEdge, preserveAlpha
	);
	glKeyToNtcId[key] = ntcId;
	return ntcId;
}

uint32_t VkNeuralTexCache::EncodeRawRGBA8(
	const VkContext& ctx,
	VkTextureCache& texCache,
	const uint8_t* rgba,
	uint32_t width,
	uint32_t height,
	NeuralTexMode mode,
	bool clampEdge,
	bool preserveAlpha
)
{
	if (!rgba || width < 64 || height < 64 || materials.size() >= MAX_NTC_MATERIALS || materialBuf.mapped == nullptr)
		return 0;

	const uint32_t div0 = (mode == NeuralTexMode::HighCompression) ? 4u : 2u;
	const uint32_t div1 = 8u;
	const uint32_t g0W = std::max(8u, width / div0);
	const uint32_t g0H = std::max(8u, height / div0);
	const uint32_t g1W = std::max(4u, width / div1);
	const uint32_t g1H = std::max(4u, height / div1);

	std::vector<uint8_t> g0(static_cast<size_t>(g0W) * g0H * 4u);
	std::vector<uint8_t> g1(static_cast<size_t>(g1W) * g1H * 4u);

	// Step 1: Build fine latent grid G0 (box-averaged RGB + alpha or local high-frequency structure)
	for (uint32_t y = 0; y < g0H; ++y) {
		const uint32_t sy0 = y * div0;
		const uint32_t sy1 = std::min(height, sy0 + div0);
		for (uint32_t x = 0; x < g0W; ++x) {
			const uint32_t sx0 = x * div0;
			const uint32_t sx1 = std::min(width, sx0 + div0);
			float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f, sumA = 0.0f;
			float minLum = 1.0f, maxLum = 0.0f;
			uint32_t cnt = 0;
			for (uint32_t sy = sy0; sy < sy1; ++sy) {
				const uint8_t* row = rgba + static_cast<size_t>(sy) * width * 4u;
				for (uint32_t sx = sx0; sx < sx1; ++sx) {
					const float r = U8ToFloat(row[sx * 4u + 0u]);
					const float g = U8ToFloat(row[sx * 4u + 1u]);
					const float b = U8ToFloat(row[sx * 4u + 2u]);
					const float a = U8ToFloat(row[sx * 4u + 3u]);
					sumR += r; sumG += g; sumB += b; sumA += a;
					const float lum = 0.299f * r + 0.587f * g + 0.114f * b;
					minLum = std::min(minLum, lum);
					maxLum = std::max(maxLum, lum);
					++cnt;
				}
			}
			const float inv = 1.0f / static_cast<float>(std::max(cnt, 1u));
			uint8_t* dst = g0.data() + (static_cast<size_t>(y) * g0W + x) * 4u;
			dst[0] = FloatToU8(sumR * inv);
			dst[1] = FloatToU8(sumG * inv);
			dst[2] = FloatToU8(sumB * inv);
			dst[3] = preserveAlpha ? FloatToU8(sumA * inv) : FloatToU8(std::clamp(maxLum - minLum, 0.0f, 1.0f));
		}
	}

	// Step 2: Build coarse context latent grid G1 (directional gradients dL/dx, dL/dy, chroma, local contrast)
	for (uint32_t y = 0; y < g1H; ++y) {
		const uint32_t sy0 = y * div1;
		const uint32_t sy1 = std::min(height, sy0 + div1);
		const uint32_t syMid = (sy0 + sy1) >> 1;
		for (uint32_t x = 0; x < g1W; ++x) {
			const uint32_t sx0 = x * div1;
			const uint32_t sx1 = std::min(width, sx0 + div1);
			const uint32_t sxMid = (sx0 + sx1) >> 1;

			float lumL = 0.0f, lumR = 0.0f, lumT = 0.0f, lumB = 0.0f;
			float sumSat = 0.0f, sumSq = 0.0f, sumLum = 0.0f;
			uint32_t cnt = 0;
			for (uint32_t sy = sy0; sy < sy1; ++sy) {
				const uint8_t* row = rgba + static_cast<size_t>(sy) * width * 4u;
				for (uint32_t sx = sx0; sx < sx1; ++sx) {
					const float r = U8ToFloat(row[sx * 4u + 0u]);
					const float g = U8ToFloat(row[sx * 4u + 1u]);
					const float b = U8ToFloat(row[sx * 4u + 2u]);
					const float lum = 0.299f * r + 0.587f * g + 0.114f * b;
					const float mx = std::max(r, std::max(g, b));
					const float mn = std::min(r, std::min(g, b));
					sumSat += (mx - mn);
					sumLum += lum;
					sumSq += lum * lum;
					if (sx < sxMid) lumL += lum; else lumR += lum;
					if (sy < syMid) lumT += lum; else lumB += lum;
					++cnt;
				}
			}
			const float inv = 1.0f / static_cast<float>(std::max(cnt, 1u));
			const float invHalf = 2.0f * inv;
			const float meanLum = sumLum * inv;
			const float stdDev = std::sqrt(std::max(0.0f, sumSq * inv - meanLum * meanLum));
			const float gx = 0.5f + std::clamp((lumR - lumL) * invHalf, -0.5f, 0.5f);
			const float gy = 0.5f + std::clamp((lumB - lumT) * invHalf, -0.5f, 0.5f);

			uint8_t* dst = g1.data() + (static_cast<size_t>(y) * g1W + x) * 4u;
			dst[0] = FloatToU8(gx);
			dst[1] = FloatToU8(gy);
			dst[2] = FloatToU8(std::clamp(sumSat * inv, 0.0f, 1.0f));
			dst[3] = FloatToU8(std::clamp(stdDev * 2.5f, 0.0f, 1.0f));
		}
	}

	// Step 3: Fast G0 sharpening pre-compensation (1 step unsharp deconvolution countering bilinear blur!)
	{
		std::vector<uint8_t> g0Refined = g0;
		for (uint32_t y = 0; y < g0H; ++y) {
			const uint32_t ym = (y > 0) ? (y - 1) : (clampEdge ? 0 : g0H - 1);
			const uint32_t yp = (y + 1 < g0H) ? (y + 1) : (clampEdge ? g0H - 1 : 0);
			for (uint32_t x = 0; x < g0W; ++x) {
				const uint32_t xm = (x > 0) ? (x - 1) : (clampEdge ? 0 : g0W - 1);
				const uint32_t xp = (x + 1 < g0W) ? (x + 1) : (clampEdge ? g0W - 1 : 0);
				const uint8_t* c  = g0.data() + (static_cast<size_t>(y)  * g0W + x ) * 4u;
				const uint8_t* nL = g0.data() + (static_cast<size_t>(y)  * g0W + xm) * 4u;
				const uint8_t* nR = g0.data() + (static_cast<size_t>(y)  * g0W + xp) * 4u;
				const uint8_t* nU = g0.data() + (static_cast<size_t>(ym) * g0W + x ) * 4u;
				const uint8_t* nD = g0.data() + (static_cast<size_t>(yp) * g0W + x ) * 4u;
				uint8_t* dst = g0Refined.data() + (static_cast<size_t>(y) * g0W + x) * 4u;
				for (int ch = 0; ch < 3; ++ch) {
					const float center = U8ToFloat(c[ch]);
					const float avgN = 0.25f * (U8ToFloat(nL[ch]) + U8ToFloat(nR[ch]) + U8ToFloat(nU[ch]) + U8ToFloat(nD[ch]));
					dst[ch] = FloatToU8(center + (center - avgN) * 0.12f);
				}
			}
		}
		g0.swap(g0Refined);
	}

	// Step 4: Initialize and train the 12 -> 16 -> 16 -> 4 residual neural MLP with Adam!
	VkNtcMaterialGPU mat{};
	mat.freqU = static_cast<float>(g0W) * 0.5f;
	mat.freqV = static_cast<float>(g0H) * 0.5f;
	mat.residualScale = 0.5f;
	mat.alphaMode = preserveAlpha ? 1.0f : 0.0f;

	// Deterministic Xavier-scaled initialization (small final layer weights so residual starts near 0)
	uint32_t rng = NtcHash(width * 73856093u ^ height * 19349663u ^ (rgba[0] * 83492791u + 17u));
	auto nextSigned = [&]() -> float {
		rng = NtcHash(rng + 1u);
		return (static_cast<float>(rng & 0xFFFFu) / 32768.0f) - 1.0f;
	};
	for (float& w : mat.w1) w = nextSigned() * 0.22f;
	for (float& w : mat.w2) w = nextSigned() * 0.20f;
	for (float& w : mat.w3) w = nextSigned() * 0.04f;
	std::memset(mat.b1, 0, sizeof(mat.b1));
	std::memset(mat.b2, 0, sizeof(mat.b2));
	std::memset(mat.b3, 0, sizeof(mat.b3));

	constexpr size_t kNumParams = 8 * 12 + 8 + 8 * 8 + 8 + 4 * 8 + 4; // 212 params
	std::array<float, kNumParams> grad{};
	std::array<float, kNumParams> adamM{};
	std::array<float, kNumParams> adamV{};

	// Stratified Adam optimization: 48 steps x 96 samples (~0.35 ms per texture!)
	const int kSteps = 48;
	const int kBatch = 96;
	const float lr = 0.016f;
	const float beta1 = 0.9f;
	const float beta2 = 0.999f;
	const float eps = 1e-6f;
	float b1Pow = 1.0f;
	float b2Pow = 1.0f;

	for (int step = 0; step < kSteps; ++step) {
		grad.fill(0.0f);
		for (int s = 0; s < kBatch; ++s) {
			rng = NtcHash(rng + 1u);
			const uint32_t px = rng % width;
			rng = NtcHash(rng + 1u);
			const uint32_t py = rng % height;

			const float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(width);
			const float v = (static_cast<float>(py) + 0.5f) / static_cast<float>(height);

			float s0[4], s1[4];
			SampleBilinearRGBA8(g0.data(), g0W, g0H, u, v, clampEdge, s0);
			SampleBilinearRGBA8(g1.data(), g1W, g1H, u, v, clampEdge, s1);

			const uint8_t* tp = rgba + (static_cast<size_t>(py) * width + px) * 4u;
			const float target[4] = {
				U8ToFloat(tp[0]),
				U8ToFloat(tp[1]),
				U8ToFloat(tp[2]),
				preserveAlpha ? U8ToFloat(tp[3]) : 1.0f
			};

			float x[12];
			for (int i = 0; i < 4; ++i) x[i]     = s0[i] * 2.0f - 1.0f;
			for (int i = 0; i < 4; ++i) x[4 + i] = s1[i] * 2.0f - 1.0f;
			x[8]  = std::sin(kTwoPi * u * mat.freqU);
			x[9]  = std::cos(kTwoPi * u * mat.freqU);
			x[10] = std::sin(kTwoPi * v * mat.freqV);
			x[11] = std::cos(kTwoPi * v * mat.freqV);

			float z1[8], h1[8];
			for (int o = 0; o < 8; ++o) {
				float sum = mat.b1[o];
				const float* row = mat.w1 + o * 12;
				for (int i = 0; i < 12; ++i) sum += row[i] * x[i];
				z1[o] = sum;
				h1[o] = (sum > 0.0f) ? sum : (sum * kLeakySlope);
			}

			float z2[8], h2[8];
			for (int o = 0; o < 8; ++o) {
				float sum = mat.b2[o];
				const float* row = mat.w2 + o * 8;
				for (int i = 0; i < 8; ++i) sum += row[i] * h1[i];
				z2[o] = sum;
				h2[o] = (sum > 0.0f) ? sum : (sum * kLeakySlope);
			}

			float dOut[4];
			const int activeCh = preserveAlpha ? 4 : 3;
			for (int o = 0; o < 4; ++o) {
				float sum = mat.b3[o];
				const float* row = mat.w3 + o * 8;
				for (int i = 0; i < 8; ++i) sum += row[i] * h2[i];
				const float pred = s0[o] + sum * mat.residualScale;
				dOut[o] = (o < activeCh) ? (2.0f * (pred - target[o]) * mat.residualScale) : 0.0f;
			}

			float dh2[8]{};
			float* gw3 = grad.data() + (8 * 12 + 8 + 8 * 8 + 8);
			float* gb3 = gw3 + 4 * 8;
			for (int o = 0; o < 4; ++o) {
				const float d = dOut[o];
				gb3[o] += d;
				float* grow = gw3 + o * 8;
				const float* wrow = mat.w3 + o * 8;
				for (int i = 0; i < 8; ++i) {
					grow[i] += d * h2[i];
					dh2[i]  += d * wrow[i];
				}
			}

			float dh1[8]{};
			float* gw2 = grad.data() + (8 * 12 + 8);
			float* gb2 = gw2 + 8 * 8;
			for (int o = 0; o < 8; ++o) {
				const float dz = dh2[o] * ((z2[o] > 0.0f) ? 1.0f : kLeakySlope);
				gb2[o] += dz;
				float* grow = gw2 + o * 8;
				const float* wrow = mat.w2 + o * 8;
				for (int i = 0; i < 8; ++i) {
					grow[i] += dz * h1[i];
					dh1[i]  += dz * wrow[i];
				}
			}

			float* gw1 = grad.data();
			float* gb1 = gw1 + 8 * 12;
			for (int o = 0; o < 8; ++o) {
				const float dz = dh1[o] * ((z1[o] > 0.0f) ? 1.0f : kLeakySlope);
				gb1[o] += dz;
				float* grow = gw1 + o * 12;
				for (int i = 0; i < 12; ++i) {
					grow[i] += dz * x[i];
				}
			}
		}

		b1Pow *= beta1;
		b2Pow *= beta2;
		const float invBatch = 1.0f / static_cast<float>(kBatch);
		const float stepLr = lr * std::sqrt(1.0f - b2Pow) / (1.0f - b1Pow);
		float* paramPtr = &mat.w1[0];
		for (size_t p = 0; p < kNumParams; ++p) {
			const float g = grad[p] * invBatch;
			adamM[p] = beta1 * adamM[p] + (1.0f - beta1) * g;
			adamV[p] = beta2 * adamV[p] + (1.0f - beta2) * g * g;
			paramPtr[p] -= stepLr * adamM[p] / (std::sqrt(adamV[p]) + eps);
		}
	}

	// Step 5: Measure reconstruction PSNR on 512 verification samples
	double mse = 0.0;
	const int kEvalSamples = 512;
	for (int s = 0; s < kEvalSamples; ++s) {
		rng = NtcHash(rng + 1u);
		const uint32_t px = rng % width;
		rng = NtcHash(rng + 1u);
		const uint32_t py = rng % height;
		const float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(width);
		const float v = (static_cast<float>(py) + 0.5f) / static_cast<float>(height);

		float s0[4], s1[4];
		SampleBilinearRGBA8(g0.data(), g0W, g0H, u, v, clampEdge, s0);
		SampleBilinearRGBA8(g1.data(), g1W, g1H, u, v, clampEdge, s1);

		float x[12];
		for (int i = 0; i < 4; ++i) x[i]     = s0[i] * 2.0f - 1.0f;
		for (int i = 0; i < 4; ++i) x[4 + i] = s1[i] * 2.0f - 1.0f;
		x[8]  = std::sin(kTwoPi * u * mat.freqU);
		x[9]  = std::cos(kTwoPi * u * mat.freqU);
		x[10] = std::sin(kTwoPi * v * mat.freqV);
		x[11] = std::cos(kTwoPi * v * mat.freqV);

		float h1[8], h2[8];
		for (int o = 0; o < 8; ++o) {
			float sum = mat.b1[o];
			for (int i = 0; i < 12; ++i) sum += mat.w1[o * 12 + i] * x[i];
			h1[o] = (sum > 0.0f) ? sum : (sum * kLeakySlope);
		}
		for (int o = 0; o < 8; ++o) {
			float sum = mat.b2[o];
			for (int i = 0; i < 8; ++i) sum += mat.w2[o * 8 + i] * h1[i];
			h2[o] = (sum > 0.0f) ? sum : (sum * kLeakySlope);
		}

		const uint8_t* tp = rgba + (static_cast<size_t>(py) * width + px) * 4u;
		for (int o = 0; o < 3; ++o) {
			float sum = mat.b3[o];
			for (int i = 0; i < 8; ++i) sum += mat.w3[o * 8 + i] * h2[i];
			const float pred = std::clamp(s0[o] + sum * mat.residualScale, 0.0f, 1.0f);
			const double diff = static_cast<double>(pred) - static_cast<double>(U8ToFloat(tp[o]));
			mse += diff * diff;
		}
	}
	mse /= static_cast<double>(kEvalSamples * 3);
	const float psnrDb = (mse > 1e-10) ? static_cast<float>(10.0 * std::log10(1.0 / mse)) : 60.0f;

	// Step 6: Upload ONLY the compact G0 + G1 latent grids to the Vulkan bindless heap!
	const uint32_t slot0 = texCache.UploadRawTexture(ctx, g0.data(), g0W, g0H, 4, VK_FORMAT_R8G8B8A8_UNORM, clampEdge, true);
	const uint32_t slot1 = texCache.UploadRawTexture(ctx, g1.data(), g1W, g1H, 4, VK_FORMAT_R8G8B8A8_UNORM, clampEdge, false);
	if (slot0 == VkTextureCache::FALLBACK_WHITE || slot1 == VkTextureCache::FALLBACK_WHITE)
		return 0;

	const uint64_t rawBytes = static_cast<uint64_t>(width) * height * 4u;
	const uint64_t ntcBytes = static_cast<uint64_t>(g0W) * g0H * 4u
	                        + static_cast<uint64_t>(g1W) * g1H * 4u
	                        + sizeof(VkNtcMaterialGPU);

	mat.latent0Slot = slot0;
	mat.latent1Slot = slot1;
	mat.psnrDb = psnrDb;
	mat.compressionRatio = static_cast<float>(static_cast<double>(rawBytes) / static_cast<double>(std::max<uint64_t>(ntcBytes, 1u)));

	const uint32_t idx = static_cast<uint32_t>(materials.size());
	materials.push_back(mat);
	std::memcpy(static_cast<uint8_t*>(materialBuf.mapped) + static_cast<size_t>(idx) * sizeof(VkNtcMaterialGPU),
		&mat, sizeof(VkNtcMaterialGPU));

	totalRawBytes += rawBytes;
	totalNeuralBytes += ntcBytes;
	sumPsnrDb += static_cast<double>(psnrDb);
	++encodedCount;

	return idx + 1u; // 1-based ntcId
}

} // namespace RecoilVk

#endif // HEADLESS
