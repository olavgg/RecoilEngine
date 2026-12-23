/*-------------------------------------------------------------------------
 *
 * VkTextureCache.h
 *    Global "bindless" texture heap for the Vulkan renderer.
 *
 * What is a bindless texture heap?
 *    Instead of re-binding textures before every single draw call, Vulkan
 *    lets us keep one big array of sampled images (uBindlessTex[]) bound
 *    at all times.  Each texture gets a plain integer index ("slot"), and
 *    shaders simply pass that number to look up the texture they want.
 *
 * Slot layout:
 *    0  FALLBACK_WHITE   1x1 solid white (safe default when no color map)
 *    1  FALLBACK_NORMAL  1x1 flat tangent-space normal (0.5, 0.5, 1.0)
 *    2  FALLBACK_BLACK   1x1 solid black
 *    3  FALLBACK_GREY    1x1 mid-grey
 *    4+ FIRST_DYNAMIC_SLOT and up: textures loaded from VFS, mirrored from
 *       OpenGL, or created directly by VkGLShim / RmlUi.
 *
 * How uploads stay fast (no GPU stalls):
 *    Dynamic textures and UI updates are copied into a per-frame CPU-
 *    writable "upload ring" buffer (uploadRings[]) and queued onto the
 *    current frame's command buffer.  Deleted images and freed slots are
 *    held in deferred lists until the GPU finishes all in-flight frames
 *    that could still be reading them.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 *-------------------------------------------------------------------------
 */

#pragma once

#include "VkContext.h"
#include "VkMemory.h"
#include "Rendering/GL/myGL.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace RecoilVk {

/*
 * Global bindless texture heap (descriptor set 0, binding 0:
 * `sampler2D uBindlessTex[MAX_BINDLESS_TEXTURES]`).
 *
 * Also handles lazy mirroring of OpenGL textures (model skins, map tiles,
 * normals, detail, splat maps, info textures) and direct VFS texture loads.
 */
struct VkTextureCache {
	static constexpr uint32_t FALLBACK_WHITE = 0;
	static constexpr uint32_t FALLBACK_NORMAL = 1;
	static constexpr uint32_t FALLBACK_BLACK = 2;
	static constexpr uint32_t FALLBACK_GREY = 3;
	static constexpr uint32_t FIRST_DYNAMIC_SLOT = 4;

	VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
	VkDescriptorPool descPool = VK_NULL_HANDLE;
	VkDescriptorSet bindlessSet = VK_NULL_HANDLE;

	VkSampler linearRepeatSampler = VK_NULL_HANDLE;
	VkSampler linearClampSampler = VK_NULL_HANDLE;
	VkSampler linearRepeatNoMipSampler = VK_NULL_HANDLE;
	VkSampler linearClampNoMipSampler = VK_NULL_HANDLE;
	VkSampler nearestClampSampler = VK_NULL_HANDLE;
	VkSampler nearestRepeatSampler = VK_NULL_HANDLE;
	// Textures that wrap differently per axis or mirror: [linear, linear without mips, nearest, linear isotropic][S * WRAP_COUNT + T]
	enum WrapMode : uint8_t { WRAP_REPEAT = 0, WRAP_CLAMP = 1, WRAP_MIRROR = 2, WRAP_COUNT = 3 };
	VkSampler axisWrapSamplers[4][WRAP_COUNT * WRAP_COUNT]{};
	VkSampler linearRepeatSamplers[4]{};
	VkSampler linearClampSamplers[4]{};
	uint32_t activeAnisoTier = 3;

	void SetAnisotropyTier(const VkContext& ctx, uint32_t tier);

	struct Entry {
		VkImageObj image{};
		GLuint sourceGlTex = 0;
		bool clampEdge = false;
		bool nearest = false;
		bool useMipmaps = true;
		bool pinned = false;
		VkImageView externalView = VK_NULL_HANDLE; // BindExternalView, image is empty then
		bool inUse = false;
		bool needsLayoutInit = false;
		// 0: both axes follow clampEdge, else index + 1 into axisWrapSamplers
		uint8_t axisWrap = 0;
		// Sampler tier the GL texture asked for with GL_TEXTURE_MAX_ANISOTROPY; see SamplerForGLDraw
		uint8_t glAnisoTier = 0;
	};

	struct PendingLayoutInit {
		uint32_t slot = 0;
		VkImage image = VK_NULL_HANDLE;
		uint32_t mipLevels = 1;
		VkFormat format = VK_FORMAT_UNDEFINED;
	};

	struct PendingUpload {
		VkImage image = VK_NULL_HANDLE;
		VkDeviceSize stagingOffset = 0;
		uint32_t x = 0;
		uint32_t y = 0;
		uint32_t w = 0;
		uint32_t h = 0;
		uint32_t mipLevel = 0;
		uint32_t ringFrame = 0;
	};

	static constexpr VkDeviceSize UPLOAD_RING_BYTES = 128u * 1024u * 1024u;
	VkBufferObj uploadRings[MAX_FRAMES_IN_FLIGHT]{};
	uint32_t uploadRingFrame = 0;
	VkDeviceSize uploadRingCursor = 0;
	bool uploadRingsInitialized = false;
	bool frameCmdTouchedUploads = false;
	std::vector<PendingLayoutInit> pendingLayoutInits;
	std::vector<PendingUpload> pendingUploads;
	struct PendingMipGen {
		uint32_t slot = 0;
		VkImage image = VK_NULL_HANDLE;
		VkExtent2D extent{ 0, 0 };
		uint32_t mipLevels = 1;
	};
	std::vector<PendingMipGen> pendingMipGens;
	std::vector<VkImageMemoryBarrier2> scratchInitBars;
	std::vector<VkImageMemoryBarrier2> scratchToDstBars;
	std::vector<VkImageMemoryBarrier2> scratchToReadBars;
	std::vector<uint8_t> scratchNeedsIntra;
	std::vector<VkImageObj> deferredDestroyImages[MAX_FRAMES_IN_FLIGHT];
	std::vector<VkImageView> deferredDestroyViews[MAX_FRAMES_IN_FLIGHT];
	std::vector<uint32_t> deferredFreeSlots[MAX_FRAMES_IN_FLIGHT];
	// Slots released during the current frame stay live until BeginFrameUploads so queued offscreen/screen draws
	// (e.g. AtlasOnDemand icons/blank.png -> MetalSpotTextAtlas) finish sampling their uploaded pixels first.
	std::vector<uint32_t> pendingReleaseSlots;

	std::vector<Entry> slots;
	std::vector<uint32_t> freeSlots;
	uint64_t slotReallocGeneration = 0u;
	std::unordered_map<GLuint, uint32_t> glToSlot;
	std::unordered_map<std::string, uint32_t> vfsToSlot;
	// Zero-GL: GL textures created by LoadVfsTexture whose shim slots back vfsToSlot entries
	std::vector<GLuint> shimOwnedGlTextures;

	bool Init(const VkContext& ctx);
	void Destroy(const VkContext& ctx);

	// Clears all map/match-specific mirrored textures while preserving slots 0..3 fallbacks
	void ResetDynamic(const VkContext& ctx);

	// Lazily mirrors a GL_TEXTURE_2D into a bindless slot (returns fallback slot on failure)
	uint32_t MirrorGLTexture(
		const VkContext& ctx,
		GLuint glTexId,
		bool clampEdge = false,
		bool generateMips = true,
		uint32_t fallbackSlot = FALLBACK_WHITE
	);

	struct VfsBatchReq {
		std::string path;
		bool clampEdge = false;
		bool generateMips = true;
		uint32_t fallbackSlot = FALLBACK_NORMAL;
	};

	// Loads a texture from VFS (e.g., BAR unit normal maps like "unittextures/arm_normal.dds") into a bindless slot
	uint32_t LoadVfsTexture(
		const VkContext& ctx,
		const std::string& vfsPath,
		bool clampEdge = false,
		bool generateMips = true,
		uint32_t fallbackSlot = FALLBACK_NORMAL
	);

	// Parallel-decodes and uploads a batch of VFS textures in a single GPU staging flush
	void LoadVfsTexturesBatch(
		const VkContext& ctx,
		const std::vector<VfsBatchReq>& reqs,
		std::vector<uint32_t>& outSlots
	);

	// Mirrors a GL_TEXTURE_2D or GL_TEXTURE_2D_ARRAY (e.g., projectile particle atlas) into 1..N bindless slots
	bool MirrorGLTextureArrayPages(
		const VkContext& ctx,
		GLuint glTexId,
		GLenum glTarget,
		uint32_t numPages,
		bool clampEdge,
		bool generateMips,
		std::vector<uint32_t>& outSlots
	);

	// Mirrors a GL_TEXTURE_CUBE_MAP (e.g., $reflection skybox+map cubemap) into a mipmapped equirectangular 2D bindless slot
	uint32_t MirrorGLCubeMapToEquirect(
		const VkContext& ctx,
		GLuint glCubeTexId,
		uint32_t existingSlot = UINT32_MAX,
		uint32_t fallbackSlot = FALLBACK_GREY
	);

	// Re-uploads a dynamic GL_TEXTURE_2D (e.g., LOS/metal infoTexture) asynchronously via GL PBO + current frame cmd (ZERO GPU stall!)
	uint32_t QueueAsyncDynamicGLTexture(
		const VkContext& ctx,
		VkCommandBuffer cmd,
		GLuint glTexId,
		uint32_t existingSlot,
		bool clampEdge = true
	);

	// Persistent async PBO + Vulkan staging buffer + zero-copy VRAM GL handle for zero-stall dynamic texture streaming
	GLuint asyncPbos[2]{ 0, 0 };
	uint32_t asyncPboIdx = 0;
	uint32_t asyncPboW = 0;
	uint32_t asyncPboH = 0;
	bool asyncPboPrimed = false;
	VkBufferObj asyncStagingBuf{};
	GLuint asyncZeroCopyMem = 0;
	GLuint asyncZeroCopyTex = 0;
	uint32_t asyncZeroCopySlot = UINT32_MAX;
	uint32_t asyncZeroCopyW = 0;
	uint32_t asyncZeroCopyH = 0;

	// Uploads pre-compressed BC1/DXT1 mip levels directly (zero GL round-trip, 8x less VRAM & bandwidth!)
	uint32_t UploadBC1Mips(
		const VkContext& ctx,
		const void* const* mipData,
		const uint32_t* mipSizes,
		uint32_t mipCount,
		uint32_t baseWidth,
		uint32_t baseHeight,
		bool clampEdge,
		uint32_t existingSlot = UINT32_MAX,
		bool deferFlush = false
	);

	// Uploads raw RGBA8 or R32F pixels into a specific slot (allocating a new slot if existingSlot == UINT32_MAX)
	uint32_t UploadRawTexture(
		const VkContext& ctx,
		const void* pixels,
		uint32_t width,
		uint32_t height,
		uint32_t bytesPerPixel,
		VkFormat format,
		bool clampEdge,
		bool generateMips,
		uint32_t existingSlot = UINT32_MAX,
		bool pinned = false
	);

	// Zero-GL native texture lifecycle helpers (used by VkGLShim & RmlUi_Renderer_Vk)
	uint32_t AllocateEmptyTexture(
		const VkContext& ctx,
		uint32_t width,
		uint32_t height,
		VkFormat format,
		uint32_t mipLevels,
		bool clampEdge,
		bool nearest,
		bool renderTarget,
		uint32_t existingSlot = UINT32_MAX,
		bool pinned = true,
		bool useMipmaps = true,
		bool cube = false
	);

	bool UploadSubImage2D(
		const VkContext& ctx,
		uint32_t slot,
		uint32_t x,
		uint32_t y,
		uint32_t w,
		uint32_t h,
		uint32_t mipLevel,
		const void* pixels,
		uint32_t bytesPerPixel,
		uint32_t layer = 0 // cube map face
	);

	bool UploadCompressedMip(
		const VkContext& ctx,
		uint32_t slot,
		uint32_t mipLevel,
		uint32_t width,
		uint32_t height,
		const void* data,
		uint32_t dataSize,
		uint32_t layer = 0 // cube map face
	);

	bool GenerateMipmapsForSlot(const VkContext& ctx, uint32_t slot);
	bool QueueMipGen(uint32_t slot);
	void UpdateSamplerForSlot(const VkContext& ctx, uint32_t slot, bool clampEdge, bool nearest, bool useMipmaps = true);
	void SetSlotWrap(const VkContext& ctx, uint32_t slot, WrapMode wrapS, WrapMode wrapT);
	// Single-mip 3D texture holding w * h * d tightly packed texels; FALLBACK_WHITE when it can't be created
	uint32_t CreateVolumeTexture(const VkContext& ctx, uint32_t w, uint32_t h, uint32_t d, VkFormat format,
		const void* pixels, uint32_t bytesPerPixel, bool clampEdge, bool nearest);
	VkSampler SamplerForEntry(const Entry& entry) const;
	// Scripted shaders get the anisotropy their texture asked for (none by default), as in OpenGL.
	// Foliage sparkles when it is filtered more sharply than its author saw it.
	VkSampler SamplerForGLDraw(const Entry& entry) const;
	void SetSlotAnisotropy(uint32_t slot, float anisotropy);
	void ReleaseSlot(const VkContext& ctx, uint32_t slot);
	// Makes an image owned by someone else sampleable through the bindless set. Returns the (reserved) slot.
	uint32_t BindExternalView(const VkContext& ctx, VkImageView view, uint32_t slot, bool nearest = true);

	// Zero-stall async upload ring & deferred resource retirement for Zero-GL single-cmd loop
	void BeginFrameUploads(const VkContext& ctx, uint32_t frameIdx);
	bool EnsureUploadRings(const VkContext& ctx);
	bool FlushPendingUploadsNow(const VkContext& ctx);
	bool QueueSubImageUpload(
		const VkContext& ctx,
		uint32_t slot,
		uint32_t x,
		uint32_t y,
		uint32_t w,
		uint32_t h,
		uint32_t mipLevel,
		const void* pixels,
		uint32_t bytesPerPixel
	);
	bool QueueCompressedMipUpload(
		const VkContext& ctx,
		uint32_t slot,
		uint32_t mipLevel,
		uint32_t width,
		uint32_t height,
		const void* data,
		uint32_t dataSize
	);
	void RecordPendingUploads(const VkContext& ctx, VkCommandBuffer cmd);
	void DeferDestroyImageView(VkImageView view);
	bool HasPendingUploads() const { return !pendingLayoutInits.empty() || !pendingUploads.empty() || !pendingMipGens.empty(); }

private:
	uint32_t AllocSlotIndex();
	VkSampler SelectSampler(bool clampEdge, bool nearest, bool useMipmaps) const;
	void WriteDescriptor(const VkContext& ctx, uint32_t slot, VkImageView view, VkSampler sampler);
	void RecordPendingUploadsInternal(const VkContext& ctx, VkCommandBuffer cmd);
};

} // namespace RecoilVk
