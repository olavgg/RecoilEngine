/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#pragma once

#include "VkContext.h"
#include "VkMemory.h"
#include "VkTextureCache.h"
#include "Rendering/GL/myGL.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace RecoilVk {

enum class NeuralTexMode : int {
	Off             = 0,
	Balanced        = 1, // G0 = W/2 x H/2, G1 = W/8 x H/8 (~3.8x-5x VRAM savings, ~40+ dB PSNR)
	HighCompression = 2, // G0 = W/4 x H/4, G1 = W/8 x H/8 (~10x-12.8x VRAM savings, ~35+ dB PSNR)
	SuperDetail     = 3, // Full native mipmapped textures + real-time GPU Neural 2x Super-Detail synthesis
};

// GPU std430 neural texture material (12 -> 16 -> 16 -> 4 residual MLP + 2-level latent grids)
// All arrays are exact multiples of vec4 (16 bytes) for identical C++ / GLSL std430 layout.
struct alignas(16) VkNtcMaterialGPU {
	uint32_t latent0Slot;      // Bindless slot for fine latent grid G0 (RGBA8)
	uint32_t latent1Slot;      // Bindless slot for coarse latent grid G1 (RGBA8)
	float    freqU;            // Sinusoidal positional encoding frequency U
	float    freqV;            // Sinusoidal positional encoding frequency V

	float    residualScale;    // Scale applied to MLP delta output
	float    alphaMode;        // 1.0 = reconstruct alpha (S3O team mask), 0.0 = opaque terrain
	float    psnrDb;           // Measured full-res reconstruction PSNR (dB)
	float    compressionRatio; // Raw bytes / Neural bytes

	float    w1[8 * 12];       // Layer 1 weights (24 vec4s)
	float    b1[8];            // Layer 1 biases  (2 vec4s)
	float    w2[8 * 8];        // Layer 2 weights (16 vec4s)
	float    b2[8];            // Layer 2 biases  (2 vec4s)
	float    w3[4 * 8];        // Layer 3 weights (8 vec4s)
	float    b3[4];            // Layer 3 biases  (1 vec4)
};

// Real-Time Neural Texture Compression (NTC) manager:
// Encodes BAR map & model textures into compact 2-level latent feature grids + tiny per-texture MLP weights
// for Inference-on-Sample inside Vulkan 1.4 fragment shaders.
struct VkNeuralTexCache {
	static constexpr uint32_t MAX_NTC_MATERIALS = 1024;

	VkBufferObj materialBuf{};
	std::vector<VkNtcMaterialGPU> materials;
	std::unordered_map<uint64_t, uint32_t> glKeyToNtcId; // Returns 1-based ntcId (0 = non-neural)

	uint64_t totalRawBytes = 0;
	uint64_t totalNeuralBytes = 0;
	double   sumPsnrDb = 0.0;
	uint32_t encodedCount = 0;

	bool Init(const VkContext& ctx);
	void Destroy(const VkContext& ctx);
	void Reset(const VkContext& ctx);

	// Encodes a GL_TEXTURE_2D into a Neural Texture (G0/G1 latent grids + trained MLP)
	// Returns 1-based ntcId (or 0 if texture is too small / encoding skipped).
	uint32_t EncodeGLTexture(
		const VkContext& ctx,
		VkTextureCache& texCache,
		GLuint glTexId,
		NeuralTexMode mode,
		bool clampEdge,
		bool preserveAlpha
	);

	// Encodes raw RGBA8 pixels into a Neural Texture (G0/G1 latent grids + trained MLP)
	uint32_t EncodeRawRGBA8(
		const VkContext& ctx,
		VkTextureCache& texCache,
		const uint8_t* rgba,
		uint32_t width,
		uint32_t height,
		NeuralTexMode mode,
		bool clampEdge,
		bool preserveAlpha
	);

	void LogSummary() const;
};

} // namespace RecoilVk
