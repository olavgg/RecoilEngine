/*-------------------------------------------------------------------------
 *
 * VkOverlayRenderer.h
 *	  Native Vulkan renderer for 2D UI, fonts, RmlUi, minimaps, and overlays.
 *
 * In Zero-GL Vulkan mode, everything that OpenGL normally drew on top of
 * or alongside the 3D scene—LuaUI panels, text, cursors, selection rings,
 * minimap FBOs, and native GL4 LuaShader widgets—is batched here instead
 * of hitting the GPU immediately.
 *
 * How a frame works:
 *   1. BeginFrame() resets ring-buffer cursors for the current frame slot.
 *   2. Callers submit triangles/lines (via VkGLShim or RmlUi_Renderer_Vk)
 *      into persistently mapped per-frame vertex/index buffers, recording
 *      lightweight QueuedCmd entries in exact painter's order.
 *   3. Offscreen FBO work (minimap cache, texture atlases, mipmap gens)
 *      is recorded into QueuedOffscreenPass entries and flushed before the
 *      screen pass with zero vkQueueWaitIdle stalls.
 *   4. RecordScreenPass() replays screen commands in order, switching
 *      depth/color attachments at two split markers:
 *        - MarkPostUnitPhase(): switches from occluded PreUnit world
 *          overlays to PostUnit DrawWorld overlays.
 *        - MarkScreenUiPhase(): in HDR mode, switches from the FP16 HDR
 *          world target to a dedicated RGBA8_UNORM 2D UI layer so text and
 *          translucent panels blend in standard sRGB without PQ artifacts.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/Rendering/Vulkan/VkOverlayRenderer.h
 *
 *-------------------------------------------------------------------------
 */

#pragma once

#ifndef HEADLESS

#include "VkContext.h"
#include "VkMemory.h"
#include "VkTextureCache.h"

#include <cstdint>
#include <cstring>
#include <functional>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace RecoilVk {

struct VkGL4Runtime;

struct VkUiVertex {
	float x, y, z;
	float u, v;
	uint32_t rgba; // packed R8G8B8A8_UNORM (r | g<<8 | b<<16 | a<<24)
};
static_assert(sizeof(VkUiVertex) == 24u);

struct alignas(16) VkUiPushConstants {
	float mvp[16];
	float colorMod[4];
	float srcClamp[4];
	uint32_t texSlot;
	uint32_t mode;
	uint32_t flags;
	float alphaRef;
};
static_assert(sizeof(VkUiPushConstants) == 112u);

enum class VkUiTopology : uint8_t {
	Triangles = 0,
	Lines = 1,
	Count = 2,
};

enum class VkUiBlend : uint8_t {
	None = 0,        // opaque replace
	Alpha = 1,       // SRC_ALPHA, ONE_MINUS_SRC_ALPHA
	PremulAlpha = 2, // ONE, ONE_MINUS_SRC_ALPHA (RmlUi, R2T BlendTexRect)
	Additive = 3,    // SRC_ALPHA, ONE
	AdditiveOne = 4, // ONE, ONE
	R2tPremul = 5,   // SRC_ALPHA, ONE_MINUS_SRC_ALPHA | alpha: ONE_MINUS_DST_ALPHA, ONE (BAR R2tHelper)
	RevSubtract = 6, // ONE, ONE, REVERSE_SUBTRACT | alpha: ZERO, ONE, ADD (PIP LOS darkening)
	Multiply = 7,    // DST_COLOR, ZERO | alpha: ZERO, ONE (PIP decal overlay)
	Count = 8,
};

enum class VkUiDepth : uint8_t {
	Off = 0,       // depth test disabled (2D UI / RmlUi / fonts)
	TestRead = 1,  // depth test LEQUAL, write disabled (3D world overlays)
	TestWrite = 2, // depth test LEQUAL, write enabled
	Count = 3,
};

enum class VkUiMode : uint32_t {
	Solid = 0,
	TexRGBA = 1,
	FontAlphaTexel = 2,
	FontColorTexel = 3,
	TexR8Alpha = 4,
	TexClampedLod0 = 5,
	TexPremulRGBA = 6,
	PipLosDarken = 7,
};

static constexpr uint32_t VK_UI_FLAG_GL_NDC_YFLIP = 1u << 0;
static constexpr uint32_t VK_UI_FLAG_ALPHA_TEST   = 1u << 1;

struct VkOverlayCustomState {
	uint8_t colorWriteMask = 0xFu;
	uint8_t cullMode = 0u;   // 0=NONE, 1=FRONT, 2=BACK, 3=FRONT_AND_BACK
	uint8_t frontFace = 0u;  // 0=CCW, 1=CW
	uint8_t depthFunc = 3u;  // VkCompareOp (3=LEQUAL)
	uint8_t useCustomBlend = 0u;
	uint8_t blendEnable = 0u;
	uint8_t srcColor = 6u;   // VK_BLEND_FACTOR_SRC_ALPHA
	uint8_t dstColor = 7u;   // VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
	uint8_t colorOp = 0u;    // VK_BLEND_OP_ADD
	uint8_t srcAlpha = 1u;   // VK_BLEND_FACTOR_ONE
	uint8_t dstAlpha = 7u;   // VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA
	uint8_t alphaOp = 0u;    // VK_BLEND_OP_ADD
	uint8_t logicOpEnable = 0u;
	uint8_t logicOp = 3u;    // VkLogicOp (3=COPY)
	uint8_t stencilEnable = 0u;
	uint8_t stencilCompareFront = 7u; // VK_COMPARE_OP_ALWAYS
	uint8_t stencilFailFront = 0u;    // VK_STENCIL_OP_KEEP
	uint8_t stencilZFailFront = 0u;
	uint8_t stencilZPassFront = 0u;
	uint8_t stencilCompareBack = 7u;
	uint8_t stencilFailBack = 0u;
	uint8_t stencilZFailBack = 0u;
	uint8_t stencilZPassBack = 0u;
	uint8_t stencilCompareMaskFront = 0xFFu;
	uint8_t stencilWriteMaskFront = 0xFFu;
	uint8_t stencilRefFront = 0u;
	uint8_t stencilCompareMaskBack = 0xFFu;
	uint8_t stencilWriteMaskBack = 0xFFu;
	uint8_t stencilRefBack = 0u;
	uint8_t polygonOffsetEnable = 0u;
	float polygonOffsetFactor = 0.0f;
	float polygonOffsetUnits = 0.0f;
};

struct VkOverlayDrawDesc {
	float mvp[16];
	float colorMod[4]{ 1.0f, 1.0f, 1.0f, 1.0f };
	float srcClamp[4]{ 0.0f, 0.0f, 1.0f, 1.0f };
	uint32_t texSlot = VkTextureCache::FALLBACK_WHITE;
	VkUiMode mode = VkUiMode::Solid;
	uint32_t flags = 0;
	float alphaRef = 0.0f;
	VkUiTopology topology = VkUiTopology::Triangles;
	float lineWidth = 1.0f; // pixels, for VkUiTopology::Lines
	VkUiBlend blend = VkUiBlend::Alpha;
	VkUiDepth depth = VkUiDepth::Off;
	bool hasScissor = false;
	VkRect2D scissor{ {0, 0}, {0, 0} };
	bool hasViewport = false;
	VkViewport viewport{ 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f };
	bool hasCustomState = false;
	VkOverlayCustomState customState{};
};

// Native Vulkan 2D/3D UI, Font, RmlUi, MiniMap, and World-Overlay Renderer.
// Records batched draws into triple-buffered persistently mapped ring buffers
// and flushes everything in a single dynamic-rendering pass inside the main frame command buffer.
struct VkOverlayRenderer {
	static constexpr uint32_t MAX_VERTS_PER_FRAME = 1048576u;
	static constexpr uint32_t MAX_INDCS_PER_FRAME = 1572864u;
	static constexpr uint32_t NUM_SCREEN_PIPES =
		static_cast<uint32_t>(VkUiTopology::Count) *
		static_cast<uint32_t>(VkUiBlend::Count) *
		static_cast<uint32_t>(VkUiDepth::Count);

	VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
	VkShaderModule uiVertMod = VK_NULL_HANDLE;
	VkShaderModule uiFragMod = VK_NULL_HANDLE;
	VkPipeline screenPipes[NUM_SCREEN_PIPES]{};
	VkPipeline screenNoDepthPipes[NUM_SCREEN_PIPES]{};
	VkPipeline screenHdrPipes[NUM_SCREEN_PIPES]{};
	VkPipeline screenHdrNoDepthPipes[NUM_SCREEN_PIPES]{};
	VkPipeline offscreenRgba8Pipe = VK_NULL_HANDLE;
	VkPipeline offscreenRgb10A2Pipe = VK_NULL_HANDLE;
	struct CustomPipeKey {
		VkFormat colorFmt = VK_FORMAT_R8G8B8A8_UNORM;
		VkFormat depthFmt = VK_FORMAT_UNDEFINED;
		uint8_t pipeIdx = 0;
		uint8_t colorWriteMask = 0xFu;
		uint8_t cullMode = 0u;
		uint8_t frontFace = 0u;
		uint8_t depthFunc = 3u;
		uint8_t useCustomBlend = 0u;
		uint8_t blendEnable = 0u;
		uint8_t srcColor = 0u;
		uint8_t dstColor = 0u;
		uint8_t colorOp = 0u;
		uint8_t srcAlpha = 0u;
		uint8_t dstAlpha = 0u;
		uint8_t alphaOp = 0u;
		uint8_t logicOpEnable = 0u;
		uint8_t logicOp = 3u;
		uint8_t stencilEnable = 0u;
		uint8_t stencilCompareFront = 7u;
		uint8_t stencilFailFront = 0u;
		uint8_t stencilZFailFront = 0u;
		uint8_t stencilZPassFront = 0u;
		uint8_t stencilCompareBack = 7u;
		uint8_t stencilFailBack = 0u;
		uint8_t stencilZFailBack = 0u;
		uint8_t stencilZPassBack = 0u;
		uint8_t polygonOffsetEnable = 0u;
		uint8_t pad[3]{ 0u, 0u, 0u };
		bool operator==(const CustomPipeKey& o) const {
			return std::memcmp(this, &o, sizeof(CustomPipeKey)) == 0;
		}
	};
	static_assert(std::has_unique_object_representations_v<CustomPipeKey>);
	struct CustomPipeKeyHash {
		size_t operator()(const CustomPipeKey& k) const {
			const auto* p = reinterpret_cast<const uint8_t*>(&k);
			uint64_t h = 14695981039346656037ull;
			for (size_t i = 0; i < sizeof(CustomPipeKey); ++i) {
				h ^= static_cast<uint64_t>(p[i]);
				h *= 1099511628211ull;
			}
			return static_cast<size_t>(h);
		}
	};

	std::unordered_map<uint64_t, VkPipeline> offscreenFormatPipes;
	std::unordered_map<CustomPipeKey, VkPipeline, CustomPipeKeyHash> customStatePipes;
	VkFormat screenDepthFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;

	bool BuildPipeline(
		const VkContext& ctx,
		VkUiTopology topo,
		VkUiBlend blendMode,
		VkUiDepth depthMode,
		VkFormat colorFmt,
		VkFormat depthFmt,
		VkPipeline& outPipe,
		const VkOverlayCustomState* custom = nullptr
	) const;
	VkPipeline GetOrCreateOffscreenPipe(const VkContext& ctx, VkFormat colorFmt, uint8_t pipeIdx);
	VkPipeline GetOrCreateCustomPipe(
		const VkContext& ctx,
		VkFormat colorFmt,
		VkFormat depthFmt,
		uint8_t pipeIdx,
		const VkOverlayCustomState& custom
	);

	VkBufferObj vertBufs[MAX_FRAMES_IN_FLIGHT]{};
	VkBufferObj indxBufs[MAX_FRAMES_IN_FLIGHT]{};
	VkBufferObj offscreenVertBuf{};
	VkBufferObj offscreenIndxBuf{};

	struct QueuedCmd {
		VkUiPushConstants pc{};
		uint32_t firstIndex = 0;
		uint32_t indexCount = 0;
		int32_t gl4DrawIdx = -1;
		bool isGrass = false;
		bool isMapExtension = false;
		bool isInScene = false; // see TakeMapExtensionDraws()
		uint8_t pipeIdx = 0;
		float lineWidth = 0.0f; // 0: not lines
		bool hasScissor = false;
		VkRect2D scissor{};
		bool hasViewport = false;
		VkViewport viewport{};
		bool isGroundDecalsSplit = false;
		bool isPostUnitSplit = false;
		bool isWorldDrawn = false;
		bool isScreenUiSplit = false;
		bool isClear = false;
		uint8_t clearAspectFlags = 0; // bit 0: color, bit 1: depth, bit 2: stencil
		float clearRgba[4]{ 0.0f, 0.0f, 0.0f, 1.0f };
		float clearDepthVal = 1.0f;
		uint32_t clearStencilVal = 0u;
		bool hasCustomState = false;
		VkOverlayCustomState customState{};
		bool isScreenCopy = false;
		VkImage copyDstImage = VK_NULL_HANDLE;
		VkImageView copyDstView = VK_NULL_HANDLE; // null when the destination cannot be rendered to
		VkFormat copyDstFormat = VK_FORMAT_UNDEFINED;
		VkExtent2D copyDstExtent{ 0, 0 };
		uint32_t copyDstMip = 0u;
		int32_t copyDstX = 0;
		int32_t copyDstY = 0;
		int32_t copySrcX = 0;
		int32_t copySrcY = 0;
		uint32_t copyWidth = 0u;
		uint32_t copyHeight = 0u;
	};

	struct QueuedOffscreenPass {
		VkImage targetImage = VK_NULL_HANDLE;
		VkImageView targetView = VK_NULL_HANDLE;
		VkFormat targetFormat = VK_FORMAT_R8G8B8A8_UNORM;
		VkExtent2D targetExtent{ 0, 0 };
		uint32_t mipLevel = 0;
		uint32_t arrayLayer = 0;
		bool clearColor = false;
		bool clearScissored = false;
		float clearRgba[4]{ 0.0f, 0.0f, 0.0f, 0.0f };
		VkRect2D clearRect{ {0, 0}, {0, 0} };
		bool isMipGen = false;
		uint32_t mipGenLevels = 1u;
		bool isImageCopy = false;
		VkImage copySrcImage = VK_NULL_HANDLE;
		VkExtent2D copySrcExtent{ 0, 0 };
		uint32_t copySrcMip = 0u;
		int32_t copySrcX = 0;
		int32_t copySrcY = 0;
		int32_t copyDstX = 0;
		int32_t copyDstY = 0;
		uint32_t copyWidth = 0u;
		uint32_t copyHeight = 0u;
		bool hasDepth = false;
		bool clearDepth = false;
		float clearDepthVal = 1.0f;
		uint32_t afterScreenCmdIdx = 0u;
		std::vector<QueuedCmd> cmds;
	};

	struct OffscreenDepthEntry {
		VkImage keyImage = VK_NULL_HANDLE;
		VkImageObj img{};
		bool initialized = false;
		uint64_t lastUsedFrame = 0;
	};

	std::vector<OffscreenDepthEntry> offscreenDepthCache;

	std::vector<QueuedCmd> queuedCmds;
	std::vector<QueuedOffscreenPass> queuedOffscreenPasses;
	uint32_t numRecordedCmds = 0u;    // by RecordGroundPass()
	size_t numRecordedOffscreen = 0u;
	bool recordingGround = false;
	bool inGroundPhase = false; // set by CVkRenderer while what is queued goes between the ground and the units
	uint32_t activeFrame = 0;
	uint64_t frameSeq = 0;
	uint32_t vertCursor = 0;
	uint32_t indxCursor = 0;
	bool initialized = false;

	// Pending full-screen clear requested before draws (for menu / loading screens)
	bool pendingClear = false;
	float pendingClearColor[4]{ 0.0f, 0.0f, 0.0f, 1.0f };
	uint32_t pendingClearStencil = 0u;

	bool Init(const VkContext& ctx, const VkTextureCache& texCache, VkFormat depthStencilFmt = VK_FORMAT_D32_SFLOAT_S8_UINT);
	void Destroy(const VkContext& ctx);

	void BeginFrame(uint32_t frameIdx);
	void RequestClear(float r, float g, float b, float a, uint32_t stencilVal = 0u);
	void QueueScreenClear(
		bool clearColor,
		const float rgba[4],
		bool clearDepth,
		float depthVal,
		bool clearStencil,
		uint32_t stencilVal,
		bool hasScissor,
		VkRect2D scissor
	);
	void ClearPendingClear();
	void DiscardQueuedDraws();
	void ClearOffscreenState(const VkContext& ctx);
	void ResetMatchState(const VkContext& ctx);

	void SubmitIndexed(
		const VkOverlayDrawDesc& desc,
		const VkUiVertex* verts,
		uint32_t vertCount,
		const uint32_t* indcs,
		uint32_t indxCount
	);

	void SubmitArrays(
		const VkOverlayDrawDesc& desc,
		const VkUiVertex* verts,
		uint32_t vertCount
	);

	void SubmitQuads(
		const VkOverlayDrawDesc& desc,
		const VkUiVertex* verts,
		uint32_t vertCount
	);

	// Interleaves a native Vulkan GL4 LuaShader draw in exact submission order
	void SubmitGL4Draw(int32_t gl4DrawIdx, bool isGrass, bool isMapExtension);
	// Marks the end of DrawPreDecals, where OpenGL draws the engine's decals and the ground flashes
	void MarkGroundDecalsPhase();
	// Marks the transition from DrawWorldPreUnit to DrawWorld so RecordScreenPass can switch depth resolve mode
	void MarkPostUnitPhase();
	// Marks the end of DrawWorld, before the icons, health bars and command lines
	void MarkWorldDrawn();
	// Marks the transition from 3D DrawWorld overlays to 2D DrawScreen UI (routes HDR UI into RGBA8_UNORM layer)
	void MarkScreenUiPhase();
	void QueueOffscreenGL4Draw(
		VkImage targetImage,
		VkImageView targetView,
		VkFormat targetFormat,
		VkExtent2D targetExtent,
		uint32_t mipLevel,
		uint32_t arrayLayer,
		int32_t gl4DrawIdx,
		bool hasDepth = false
	);

	// Queues an offscreen FBO clear into the main frame command buffer (zero vkQueueWaitIdle stall!)
	void QueueOffscreenClear(
		VkImage targetImage,
		VkImageView targetView,
		VkFormat targetFormat,
		VkExtent2D targetExtent,
		uint32_t mipLevel,
		uint32_t arrayLayer,
		const float clearRgba[4],
		bool scissored,
		VkRect2D scissorRect,
		bool hasDepth = false,
		bool clearDepth = false,
		float clearDepthVal = 1.0f
	);

	// Queues an offscreen FBO draw into the main frame ring buffer (batched per target, zero GPU stall!)
	void QueueOffscreenIndexed(
		VkImage targetImage,
		VkImageView targetView,
		VkFormat targetFormat,
		VkExtent2D targetExtent,
		uint32_t mipLevel,
		uint32_t arrayLayer,
		const VkOverlayDrawDesc& desc,
		const VkUiVertex* verts,
		uint32_t vertCount,
		const uint32_t* indcs,
		uint32_t indxCount
	);

	// Queues mipmap generation in exact order after any preceding offscreen draws to the same image!
	void QueueMipGen(VkImage image, VkExtent2D extent, uint32_t mipLevels);

	// Queues a live screen-to-texture copy (glCopyTexImage2D / glCopyTexSubImage2D from screen) in painter's order.
	void QueueScreenImageCopy(
		VkImage dstImage,
		VkImageView dstView,
		VkFormat dstFormat,
		VkExtent2D dstExtent,
		uint32_t dstMip,
		int32_t dstX,
		int32_t dstY,
		int32_t srcX,
		int32_t srcY,
		uint32_t width,
		uint32_t height
	);

	// Queues an FBO-to-texture copy (glCopyTexImage2D / glCopyTexSubImage2D with read FBO bound).
	void QueueOffscreenImageCopy(
		VkImage srcImage,
		VkExtent2D srcExtent,
		uint32_t srcMip,
		VkImage dstImage,
		VkExtent2D dstExtent,
		uint32_t dstMip,
		int32_t dstX,
		int32_t dstY,
		int32_t srcX,
		int32_t srcY,
		uint32_t width,
		uint32_t height
	);

	// Immediately executes and clears any queued offscreen passes via a one-shot submit (used before FBO glReadPixels).
	void FlushOffscreenPassesImmediate(
		const VkContext& ctx,
		const VkTextureCache& texCache,
		VkGL4Runtime* gl4 = nullptr
	);

	// Bindless slot of the HDR UI layer for each frame in flight (0 without HDR)
	uint32_t uiLayerSlots[MAX_FRAMES_IN_FLIGHT]{};

	// Draws queued before MarkPostUnitPhase(), which the water has to cover
	bool HasPreUnitDraws() const;

	// Hands over the terrain that a widget draws around the map, which RecordScreenPass() then leaves out
	std::vector<int32_t> TakeMapExtensionDraws();

	// Records those draws into the scene, so that the next RecordScreenPass() continues behind them.
	// onGroundDecals is called at MarkGroundDecalsPhase().
	void RecordGroundPass(
		const VkContext& ctx,
		const VkTextureCache& texCache,
		VkCommandBuffer cmd,
		VkImage colorImage,
		VkImageView colorView,
		VkFormat colorFormat,
		VkImageView depthView,
		VkExtent2D extent,
		VkGL4Runtime* gl4,
		const std::function<void(VkCommandBuffer)>& onGroundDecals
	);

	bool HasOffscreenWork() const { return !queuedOffscreenPasses.empty(); }
	bool HasOffscreenWorkForImage(VkImage image) const {
		for (const auto& p : queuedOffscreenPasses) {
			if (!p.isMipGen && p.targetImage == image)
				return true;
		}
		return false;
	}
	bool HasPendingScreenCopies() const {
		for (const auto& c : queuedCmds) {
			if (c.isScreenCopy)
				return true;
		}
		return false;
	}
	bool HasWork() const { return !queuedCmds.empty() || !queuedOffscreenPasses.empty() || pendingClear; }
	void ClearQueuedCommandsKeepRing() {
		ClearQueuedCmds();
		ClearQueuedOffscreenPasses();
		pendingClear = false;
	}

	void ClearQueuedCmds() {
		queuedCmds.clear();
		numRecordedCmds = 0u;
	}
	void ClearQueuedOffscreenPasses() {
		queuedOffscreenPasses.clear();
		numRecordedOffscreen = 0u;
	}

	void FinishOffscreenPasses(const VkContext& ctx);

	// Records a contiguous range of queued offscreen passes into the active command buffer
	void RecordOffscreenPassRange(
		const VkContext& ctx,
		const VkTextureCache& texCache,
		VkCommandBuffer cmd,
		VkGL4Runtime* gl4,
		size_t beginIdx,
		size_t endIdx
	);

	// Records all queued offscreen FBO passes and mipmap generations into the active main command buffer
	void RecordOffscreenPasses(
		const VkContext& ctx,
		const VkTextureCache& texCache,
		VkCommandBuffer cmd,
		VkGL4Runtime* gl4 = nullptr
	);

	// Gets the GL4 draws of the world that can glow, before the UI covers it
	using GlowCallback = std::function<void(VkCommandBuffer, const std::vector<int32_t>&)>;

	void RecordScreenPass(
		const VkContext& ctx,
		const VkTextureCache& texCache,
		VkCommandBuffer cmd,
		VkImageView colorView,
		VkImageView depthView,
		VkExtent2D extent,
		bool forceClearColor,
		const float fallbackClearRgba[4],
		VkGL4Runtime* gl4 = nullptr,
		bool clearDepth = false,
		const std::function<void(VkCommandBuffer)>& onPostUnitPhase = {},
		VkFormat colorFormat = VK_FORMAT_R8G8B8A8_UNORM,
		VkImageView uiColorView = VK_NULL_HANDLE,
		VkImage colorImage = VK_NULL_HANDLE,
		VkImage uiColorImage = VK_NULL_HANDLE,
		bool preserveStencil = false,
		bool* inOutDidPostUnit = nullptr,
		bool* inOutDidScreenUi = nullptr,
		const GlowCallback& onWorldDone = {},
		const std::function<void(VkCommandBuffer)>& onGrass = {}, // called once, before grass that is drawn over the units
		const std::function<void(VkCommandBuffer)>& onWorldDrawn = {}, // called at MarkWorldDrawn()
		const std::function<void(VkCommandBuffer)>& onGroundDecals = {}
	);

	// One-shot offscreen render into a VkImageView (used by TextureRenderAtlas & offscreen FBOs)
	bool RenderOffscreenImmediate(
		const VkContext& ctx,
		const VkTextureCache& texCache,
		VkImage targetImage,
		VkImageView targetView,
		VkFormat targetFormat,
		VkExtent2D targetExtent,
		uint32_t mipLevel,
		uint32_t arrayLayer,
		bool clearColor,
		const float clearRgba[4],
		const VkOverlayDrawDesc& desc,
		const VkUiVertex* verts,
		uint32_t vertCount,
		const uint32_t* indcs,
		uint32_t indxCount
	);

	void BlendUiLayerIntoScreenCopy(const VkContext& ctx, const VkTextureCache& texCache, VkCommandBuffer cmd, const QueuedCmd& qc, VkImage uiImage, VkExtent2D screenExtent);

	static uint32_t PackRGBA8(float r, float g, float b, float a);
	static float LineWidth(const VkOverlayDrawDesc& desc) { return (desc.topology == VkUiTopology::Lines) ? desc.lineWidth : 0.0f; }
	static void SetLineWidth(const VkContext& ctx, VkCommandBuffer cmd, float width);
	static uint8_t PipeIndex(VkUiTopology topo, VkUiBlend blend, VkUiDepth depth);
};

} // namespace RecoilVk

#endif // HEADLESS
