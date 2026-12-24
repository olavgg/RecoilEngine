/*-------------------------------------------------------------------------
 *
 * VkGL4Runtime.h
 *    Runtime compiler and executor for Lua GL4 shaders in Zero-GL Vulkan.
 *
 * Why this file exists:
 *    Many Beyond All Reason widgets and gadgets ship custom OpenGL 4.x
 *    GLSL shaders (for decals, range circles, build squares, selection
 *    rings, etc.).  When the engine runs in pure Zero-OpenGL Vulkan mode,
 *    there is no OpenGL driver to compile or run those shaders.
 *
 * How it works (at a high level):
 *    1. Load libshaderc dynamically at runtime (no hard link dependency).
 *    2. Preprocess each OpenGL GLSL stage (vertex, optional geometry,
 *       fragment) so all #defines, #ifdefs, and comments are expanded.
 *    3. Rewrite OpenGL idioms into Vulkan GLSL rules:
 *         - Uniform blocks (UBOs)    -> descriptor set 0, bindings 0..15
 *         - Loose uniform variables  -> packed into _VkDefaultUniforms
 *                                       at descriptor set 0, binding 16
 *         - Storage blocks (SSBOs)   -> descriptor set 1, bindings 0..15
 *         - Samplers                 -> descriptor set 2, bindings 0..15
 *         - Unnumbered varyings      -> matched layout(location = N)
 *         - gl_VertexID/gl_InstanceID -> Vulkan Index equivalents
 *         - gl_FragCoord.y           -> optional screen-space Y flip
 *         - Geometry EmitVertex()    -> save/restore all output variables
 *                                       (SPIR-V clears outputs on emit)
 *         - Legacy varying/gl_Vertex/gl_ModelViewProjectionMatrix
 *    4. Compile to SPIR-V (cached on disk in cache/vk_gl4_spv).
 *    5. On each draw call (QueueDraw), snapshot buffer slices, uniform
 *       bytes, descriptor sets, and GL pipeline state.  Later, RecordDraw
 *       creates/reuses the matching VkPipeline and emits the draw.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 *-------------------------------------------------------------------------
 */

#pragma once

#ifndef HEADLESS

#include "VkContext.h"
#include "VkMemory.h"
#include "VkTextureCache.h"
#include "Rendering/GL/myGL.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace RecoilVk {

/*
 * Reflection entry for a single loose (non-UBO-block) GLSL uniform that
 * was packed into our synthetic _VkDefaultUniforms std140 buffer.
 */

struct VkGL4UniformVar {
	std::string name;
	uint32_t offset = 0;      // std140 byte offset inside _VkDefaultUniforms
	uint32_t size = 0;        // total byte size
	uint32_t elemStride = 16; // std140 array stride
	uint32_t arrayCount = 1;
	uint8_t baseType = 0;     // 0=float, 1=int, 2=uint, 3=bool
	uint8_t rows = 1;         // 1..4
	uint8_t cols = 1;         // 1..4
};

struct VkGL4SamplerBinding {
	std::string name;
	uint32_t binding = 0; // set=2, binding=0..15
	uint32_t texUnit = 0; // GL texture unit assigned via glUniform1i
	uint8_t dim = 0;      // 0=2D, 1=2DArray, 2=Cube, 3=3D
	bool isShadow = false;
};

// Makes the alpha written to the on-screen UI layer track how much of the world the UI hides, which the HDR
// composite relies on. OpenGL's usual blend functions store alpha squared, and count additive glow as cover.
inline void TrackUiCoverage(VkPipelineColorBlendAttachmentState& att) {
	if (att.blendEnable == VK_FALSE || att.colorBlendOp != VK_BLEND_OP_ADD || att.alphaBlendOp != VK_BLEND_OP_ADD)
		return;
	const bool srcScaled = (att.srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA);
	if (att.dstColorBlendFactor == VK_BLEND_FACTOR_ONE && (srcScaled || att.srcColorBlendFactor == VK_BLEND_FACTOR_ONE)) {
		att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
		att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
	} else if (srcScaled && att.dstColorBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
			&& att.srcAlphaBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA && att.dstAlphaBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA) {
		att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
	}
}

struct VkGL4VertexAttrKey {
	uint8_t location = 0;
	uint8_t binding = 0;
	uint8_t vkFormatIdx = 0;
	uint8_t pad = 0;
	uint32_t offset = 0;
};

struct VkGL4PipelineKey {
	uint32_t progId = 0;
	uint32_t colorFormat = 0;
	uint32_t depthFormat = 0;
	uint8_t topology = 0;
	uint8_t cullMode = 0;
	uint8_t frontFace = 0;
	uint8_t polygonMode = 0;
	uint8_t blendEnable = 0;
	uint8_t srcColorBlend = 0;
	uint8_t dstColorBlend = 0;
	uint8_t srcAlphaBlend = 0;
	uint8_t dstAlphaBlend = 0;
	uint8_t blendOpColor = 0;
	uint8_t blendOpAlpha = 0;
	uint8_t colorWriteMask = 0xF;
	uint8_t depthTestEnable = 0;
	uint8_t depthWriteEnable = 0;
	uint8_t depthCompareOp = 0;
	uint8_t depthBiasEnable = 0;
	uint8_t stencilTestEnable = 0;
	uint8_t stencilCompareOpFront = 0;
	uint8_t stencilFailOpFront = 0;
	uint8_t stencilDepthFailOpFront = 0;
	uint8_t stencilPassOpFront = 0;
	uint8_t stencilCompareOpBack = 0;
	uint8_t stencilFailOpBack = 0;
	uint8_t stencilDepthFailOpBack = 0;
	uint8_t stencilPassOpBack = 0;
	uint8_t numBindings = 0;
	uint8_t numAttribs = 0;
	uint8_t primitiveRestartEnable = 0;
	uint8_t screenTarget = 0; // 1 = draws into the on-screen UI layer
	uint8_t clampOutput = 0;  // 1 = floating-point target that has to behave like OpenGL's fixed-point one
	uint8_t pad[2]{};         // keys are compared bytewise, no implicit padding allowed
	uint16_t bindingStride[4]{};
	uint8_t bindingRate[4]{};
	VkGL4VertexAttrKey attribs[16]{};

	bool operator==(const VkGL4PipelineKey& o) const {
		static_assert(std::has_unique_object_representations_v<VkGL4PipelineKey>);
		return std::memcmp(this, &o, sizeof(VkGL4PipelineKey)) == 0;
	}
};

struct VkGL4PipelineKeyHash {
	size_t operator()(const VkGL4PipelineKey& k) const {
		const auto* p = reinterpret_cast<const uint8_t*>(&k);
		uint64_t h = 14695981039346656037ull;
		for (size_t i = 0; i < sizeof(VkGL4PipelineKey); ++i) {
			h ^= p[i];
			h *= 1099511628211ull;
		}
		return static_cast<size_t>(h);
	}
};

struct VkGL4BufferRef {
	static constexpr size_t LARGE_SIZE = 512u * 1024u; // from here on a buffer keeps its own VkBuffer between frames
	static constexpr size_t CHUNK_SIZE = 16u * 1024u;

	uint32_t glBufId = 0;
	uint64_t version = 0;
	const uint64_t* chunkVersions = nullptr; // the version that last wrote to each chunk, for large buffers
	const void* cpuData = nullptr;
	uint32_t cpuSize = 0;
	uint32_t rangeOffset = 0;
	uint32_t rangeSize = 0;
};

struct VkGL4DrawInput {
	uint32_t progId = 0;
	GLenum glMode = GL_TRIANGLES;
	bool indexed = false;
	GLenum indexType = GL_UNSIGNED_INT;
	uint32_t count = 0;
	uint32_t firstVertexOrIndex = 0; // firstVertex (arrays) or index byte offset (indexed)
	int32_t vertexOffset = 0;        // baseVertex (indexed)
	uint32_t instanceCount = 1;
	uint32_t firstInstance = 0;
	bool primitiveRestartEnable = false;
	uint32_t primitiveRestartIndex = 0xFFFFFFFFu;

	// Vertex/instance/index buffers
	uint8_t numVertBindings = 0;
	uint8_t numVertAttribs = 0;
	VkGL4BufferRef vertBufs[4]{};
	uint16_t vertStride[4]{};
	uint8_t vertRate[4]{}; // 0=vertex, 1=instance
	VkGL4VertexAttrKey vertAttribs[16]{};
	VkGL4BufferRef indexBuf{};

	// UBO (0..15) and SSBO (0..15) bindings
	VkGL4BufferRef ubos[16]{};
	VkGL4BufferRef ssbos[16]{};

	// Texture bindless slots for GL texture units 0..15
	uint32_t texUnitSlots[16]{};
	uint32_t texUnitVolumeSlots[16]{}; // GL_TEXTURE_3D bindings of the same units

	// Depth buffer snapshot view & bitmask of GL texture units binding depth textures
	VkImageView depthCopyView = VK_NULL_HANDLE;
	uint16_t depthUnitMask = 0;

	// Same for units binding $map_gbuffer_zvaltex, which must not contain models
	VkImageView mapDepthView = VK_NULL_HANDLE;
	uint16_t mapDepthUnitMask = 0;

	// Same for units binding $model_gbuffer_zvaltex, which must not contain the ground
	VkImageView modelDepthView = VK_NULL_HANDLE;
	uint16_t modelDepthUnitMask = 0;

	// Shadow map view & bitmask of GL texture units binding $shadow
	VkImageView shadowMapView = VK_NULL_HANDLE;
	uint16_t shadowUnitMask = 0;

	// Fixed-function pipeline state
	bool blendEnable = true;
	GLenum blendSrcC = GL_SRC_ALPHA;
	GLenum blendDstC = GL_ONE_MINUS_SRC_ALPHA;
	GLenum blendSrcA = GL_SRC_ALPHA;
	GLenum blendDstA = GL_ONE_MINUS_SRC_ALPHA;
	GLenum blendEqC = GL_FUNC_ADD;
	GLenum blendEqA = GL_FUNC_ADD;
	uint8_t colorWriteMask = 0xF;
	bool depthTest = false;
	bool depthWrite = false;
	GLenum depthFunc = GL_LEQUAL;
	bool stencilTest = false;
	GLenum stencilFuncFront = GL_ALWAYS;
	GLint  stencilRefFront = 0;
	GLuint stencilReadMaskFront = 0xFFu;
	GLuint stencilWriteMaskFront = 0xFFu;
	GLenum stencilFailFront = GL_KEEP;
	GLenum stencilZFailFront = GL_KEEP;
	GLenum stencilZPassFront = GL_KEEP;
	GLenum stencilFuncBack = GL_ALWAYS;
	GLint  stencilRefBack = 0;
	GLuint stencilReadMaskBack = 0xFFu;
	GLuint stencilWriteMaskBack = 0xFFu;
	GLenum stencilFailBack = GL_KEEP;
	GLenum stencilZFailBack = GL_KEEP;
	GLenum stencilZPassBack = GL_KEEP;
	bool cullEnable = false;
	GLenum cullFace = GL_BACK;
	GLenum frontFace = GL_CCW;
	GLenum polygonMode = GL_FILL;
	bool polygonOffsetEnable = false;
	float polygonOffsetFactor = 0.0f;
	float polygonOffsetUnits = 0.0f;
	float lineWidth = 1.0f;

	// Viewport / scissor (OpenGL bottom-left coordinates)
	int viewport[4]{ 0, 0, 0, 0 };
	bool hasViewport = false;
	bool scissorEnable = false;
	int scissor[4]{ 0, 0, 0, 0 };
};

// Native Vulkan 1.4 GLSL 4.x Shader + VAO/VBO/UBO/SSBO Execution Runtime for Pure Zero-GL Mode.
// Dynamically loads libshaderc_shared.so.1 (with persistent on-disk SPIR-V cache) to compile
// BAR's GL4 LuaShader widgets & gadgets directly into Vulkan 1.4 graphics pipelines!
struct VkGL4Runtime {
	static constexpr uint32_t MAX_UBOS = 17u;      // 0..15 GL UBOs + 16 _VkDefaultUniforms
	static constexpr uint32_t MAX_SSBOS = 16u;     // 0..15 GL SSBOs
	static constexpr uint32_t MAX_SAMPLERS = 16u;  // 0..15 shader samplers
	static constexpr VkDeviceSize RING_BYTES = 64u * 1024u * 1024u;
	static constexpr uint32_t MAX_DESC_SETS_PER_FRAME = 6144u;
	static constexpr int32_t SAMPLER_LOC_BASE = 10000;

	// Vertex inputs of compatibility-profile shaders, at the generic locations NVIDIA's OpenGL driver aliases them to
	static constexpr uint32_t COMPAT_LOC_VERTEX = 0u;
	static constexpr uint32_t COMPAT_LOC_COLOR = 3u;
	static constexpr uint32_t COMPAT_LOC_TEXCOORD0 = 8u;
	static constexpr uint32_t COMPAT_LOC_TEXCOORD1 = 9u;
	static constexpr uint32_t MAX_COMPAT_TEXCOORDS = 8u;

	struct CompatMatrix {
		const char* glName;
		const char* uniform;
		bool projection, modelView, inverse;
	};
	static constexpr CompatMatrix COMPAT_MATRICES[] = {
		{ "gl_ModelViewProjectionMatrix",        "_vk_gl_ModelViewProjectionMatrix",        true,  true,  false },
		{ "gl_ModelViewMatrix",                  "_vk_gl_ModelViewMatrix",                  false, true,  false },
		{ "gl_ProjectionMatrix",                 "_vk_gl_ProjectionMatrix",                 true,  false, false },
		{ "gl_ModelViewProjectionMatrixInverse", "_vk_gl_ModelViewProjectionMatrixInverse", true,  true,  true },
		{ "gl_ModelViewMatrixInverse",           "_vk_gl_ModelViewMatrixInverse",           false, true,  true },
		{ "gl_ProjectionMatrixInverse",          "_vk_gl_ProjectionMatrixInverse",          true,  false, true },
	};
	static constexpr const char* COMPAT_TEXTURE_MATRIX = "_vk_gl_TextureMatrix0";
	static constexpr const char* COMPAT_POINT_SPRITE = "_vk_gl_PointSprite";

	struct Program {
		uint32_t id = 0;
		VkShaderModule vertMod = VK_NULL_HANDLE;
		VkShaderModule geomMod = VK_NULL_HANDLE;
		VkShaderModule fragMod = VK_NULL_HANDLE;
		bool valid = false;
		bool hasGeom = false;
		std::string errorLog;

		std::vector<VkGL4UniformVar> uniforms;
		std::unordered_map<std::string, int32_t> uniformLocMap;
		std::vector<uint8_t> uniformBytes;
		uint32_t uniformBlockSize = 0;

		std::vector<VkGL4SamplerBinding> samplers;
		std::unordered_map<std::string, int32_t> samplerLocMap;

		uint32_t uboMask = 0;
		uint32_t ssboMask = 0;
		uint32_t samplerMask = 0;

		uint32_t compatInputs = 0; // bitmask of COMPAT_LOC_* inputs the vertex stage reads
		int32_t compatMatrixLocs[std::size(COMPAT_MATRICES)]{};
		int32_t compatTexMatrixLoc = -1;
		int32_t compatPointSpriteLoc = -1;

		std::unordered_map<VkGL4PipelineKey, VkPipeline, VkGL4PipelineKeyHash> pipelines;
	};

	struct RingSlice {
		VkBuffer buffer = VK_NULL_HANDLE;
		VkDeviceSize offset = 0;
		VkDeviceSize size = 0;
	};

	struct StaticBufEntry {
		VkBufferObj buf{};
		uint32_t glBufId = 0; // whose contents it holds
		uint64_t version = 0;
		uint32_t size = 0;
	};

	struct QueuedDraw {
		uint32_t progId = 0;
		VkGL4PipelineKey pipeKey{};
		bool indexed = false;
		VkIndexType vkIndexType = VK_INDEX_TYPE_UINT32;
		uint32_t count = 0;
		uint32_t firstVertexOrIndex = 0;
		int32_t vertexOffset = 0;
		uint32_t instanceCount = 1;
		uint32_t firstInstance = 0;

		uint8_t numVertBindings = 0;
		VkBuffer vertVkBufs[4]{};
		VkDeviceSize vertOffsets[4]{};
		VkBuffer indexVkBuf = VK_NULL_HANDLE;
		VkDeviceSize indexOffset = 0;

		VkDescriptorSet uboSet = VK_NULL_HANDLE;
		VkDescriptorSet ssboSet = VK_NULL_HANDLE;
		VkDescriptorSet samplerSet = VK_NULL_HANDLE;

		int viewport[4]{ 0, 0, 0, 0 };
		bool hasViewport = false;
		bool scissorEnable = false;
		int scissor[4]{ 0, 0, 0, 0 };
		bool polygonOffsetEnable = false;
		float polygonOffsetFactor = 0.0f;
		float polygonOffsetUnits = 0.0f;
		float lineWidth = 1.0f;
		uint32_t stencilReadMaskFront = 0xFFu;
		uint32_t stencilWriteMaskFront = 0xFFu;
		uint32_t stencilRefFront = 0u;
		uint32_t stencilReadMaskBack = 0xFFu;
		uint32_t stencilWriteMaskBack = 0xFFu;
		uint32_t stencilRefBack = 0u;
	};

	// Dynamic libshaderc function table
	void* shadercLib = nullptr;
	void* shadercCompiler = nullptr;
	bool shadercAvailable = false;
	std::string spvCacheDir;

	bool initialized = false;
	VkDescriptorSetLayout uboSetLayout = VK_NULL_HANDLE;
	VkDescriptorSetLayout ssboSetLayout = VK_NULL_HANDLE;
	VkDescriptorSetLayout samplerSetLayout = VK_NULL_HANDLE;
	VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
	VkPipelineCache pipeCache = VK_NULL_HANDLE;

	VkBufferObj dummyBuf{};
	VkImageObj dummyDepthOneImg{};
	VkSampler shadowFallbackSampler = VK_NULL_HANDLE;
	PFN_vkCmdSetStencilCompareMask cmdSetStencilCompareMask = nullptr;
	PFN_vkCmdSetStencilWriteMask cmdSetStencilWriteMask = nullptr;
	PFN_vkCmdSetStencilReference cmdSetStencilReference = nullptr;
	VkBufferObj ringBufs[MAX_FRAMES_IN_FLIGHT]{};
	VkDescriptorPool frameDescPools[MAX_FRAMES_IN_FLIGHT]{};
	VkDescriptorPool emptyDescPool = VK_NULL_HANDLE;
	VkDescriptorSet emptyUboSet = VK_NULL_HANDLE;
	VkDescriptorSet emptySsboSet = VK_NULL_HANDLE;
	VkDescriptorSet emptySamplerSet = VK_NULL_HANDLE;
	bool partialBindEnabled = false;

	uint32_t activeFrame = 0;
	VkDeviceSize ringCursor = 0;
	VkDeviceSize minUboAlign = 256;
	VkDeviceSize minSsboAlign = 256;
	bool descPoolExhaustedWarned = false;
	bool ringExhaustedWarned = false;

	std::unordered_map<uint64_t, RingSlice> frameBufCache;
	std::unordered_map<uint32_t, StaticBufEntry> staticBufs;
	std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> bufferVersions; // version and the frame it was first seen in, by OpenGL id
	uint64_t frameNumber = 0;
	std::unordered_map<uint32_t, Program> programs;
	std::vector<QueuedDraw> queuedDraws;
	std::vector<uint32_t> retiredPrograms; // deleted while draws were queued with them

	// Deferred cleanup of deleted programs and replaced static buffers (retired after MAX_FRAMES_IN_FLIGHT fence waits)
	std::vector<VkPipeline> deferredPipelines[MAX_FRAMES_IN_FLIGHT];
	std::vector<VkShaderModule> deferredModules[MAX_FRAMES_IN_FLIGHT];
	std::vector<StaticBufEntry> deferredBuffers[MAX_FRAMES_IN_FLIGHT];
	std::vector<StaticBufEntry> freeLargeBufs;

	bool Init(const VkContext& ctx);
	void Destroy(const VkContext& ctx);
	bool IsCompilerAvailable() const { return initialized && shadercAvailable; }

	void BeginFrame(const VkContext& ctx, uint32_t frameIdx);

	// Compiles & links a GLSL program of any version (optional VS + optional GS + FS) into Vulkan SPIR-V modules.
	// attribLocs holds the glBindAttribLocation requests and receives the location of every named vertex input.
	bool LinkProgram(
		const VkContext& ctx,
		uint32_t progId,
		const std::string& vertSrc,
		const std::string& geomSrc,
		const std::string& fragSrc,
		std::unordered_map<std::string, int32_t>& attribLocs,
		std::string& outLog
	);
	void DeleteProgram(const VkContext& ctx, uint32_t progId);
	void NotifyBufferDeleted(uint32_t glBufId);
	bool HasValidProgram(uint32_t progId) const;

	// Uniform reflection & updates
	int32_t GetUniformLocation(uint32_t progId, const char* name) const;
	uint32_t GetActiveUniformCount(uint32_t progId) const;
	uint32_t GetSampledUnits(uint32_t progId) const; // bitmask of the texture units its samplers read
	uint32_t GetActiveUniformMaxLength(uint32_t progId) const;
	bool GetActiveUniform(uint32_t progId, uint32_t index, int32_t bufSize, int32_t* outLen, int32_t* outSize, uint32_t* outType, char* outName) const;
	void SetUniformFloat(uint32_t progId, int32_t loc, int comps, int count, const float* vals);
	void SetUniformInt(uint32_t progId, int32_t loc, int comps, int count, const int32_t* vals);
	void SetUniformUInt(uint32_t progId, int32_t loc, int comps, int count, const uint32_t* vals);
	void SetUniformMatrix(uint32_t progId, int32_t loc, int dim, int count, bool transpose, const float* vals);
	uint32_t GetCompatInputs(uint32_t progId) const;
	void SetCompatState(uint32_t progId, const float* modelView, const float* projection, const float* texture, bool pointSprite);

	// Snapshots all draw state/buffers/descriptors into the current frame's ring buffer.
	// Returns index into queuedDraws (>= 0) or -1 if skipped/failed.
	int32_t QueueDraw(
		const VkContext& ctx,
		const VkTextureCache& texCache,
		const VkGL4DrawInput& in
	);

	// Records a previously queued GL4 draw inside an active VkRendering pass (screen or offscreen FBO)
	void RecordDraw(
		const VkContext& ctx,
		VkCommandBuffer cmd,
		int32_t drawIdx,
		VkFormat colorFormat,
		VkFormat depthFormat,
		VkExtent2D targetExtent,
		bool isOffscreenFbo,
		bool clampOutput = false,
		bool forGlow = false, // into an image whose alpha is only the cover of what is not purely additive
		const VkViewport* sceneViewport = nullptr // replaces the draw's, and what is drawn gets 1 in the stencil
	);

	// Whether a queued draw can add light to the world, like beams, plasma and fire do
	bool CanGlow(int32_t drawIdx) const;

private:
	bool LoadShaderc();
	void UnloadShaderc();
	bool PreprocessGLSL(const std::string& src, int shadercKind, std::string& outPreprocessed, std::string& outErr);
	bool CompileGLSLToSpv(const std::string& glsl, int shadercKind, const char* tag, std::vector<uint32_t>& outSpv, std::string& outErr);
	VkDeviceSize AllocRing(VkDeviceSize size, VkDeviceSize align);
	bool IsUnchangedForLong(const VkGL4BufferRef& ref);
	RingSlice UploadOrReuseBuffer(const VkContext& ctx, const VkGL4BufferRef& ref, VkDeviceSize align);
	VkPipeline GetOrCreatePipeline(const VkContext& ctx, Program& prog, const VkGL4PipelineKey& key);
};

} // namespace RecoilVk

#endif // HEADLESS
