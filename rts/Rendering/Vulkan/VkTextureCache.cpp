/*-------------------------------------------------------------------------
 *
 * VkTextureCache.cpp
 *    Implementation of the global bindless texture heap and async upload
 *    ring.
 *
 * See VkTextureCache.h for the slot layout (0..3 fallbacks, 4+ dynamic).
 * Key sections in this file:
 *    - Init / ResetDynamic / Destroy: descriptor heap, samplers, cleanup
 *    - SelectSampler / SetAnisotropyTier: live anisotropy quality switch
 *    - UploadRawTexture / MirrorGLTexture / LoadVfsTexture*: populate slots
 *    - MirrorGLTextureArrayPages / MirrorGLCubeMapToEquirect: special types
 *    - QueueAsyncDynamicGLTexture: zero-stall LOS/metal info-map streaming
 *    - AllocateEmptyTexture / UploadSubImage2D / UploadCompressedMip:
 *      low-level lifecycle helpers used by VkGLShim and RmlUi
 *    - BeginFrameUploads / Queue* / RecordPendingUploadsInternal:
 *      single-command-buffer async upload ring and deferred destruction
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 *-------------------------------------------------------------------------
 */

#ifndef HEADLESS

#include "VkTextureCache.h"
#include "VkGLShim.h"
#include "Rendering/Textures/Bitmap.h"
#include "System/Log/ILog.h"
#include "System/Threading/ThreadPool.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace RecoilVk {

static bool IsBlockCompressedVkFormat(VkFormat fmt)
{
	return fmt >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && fmt <= VK_FORMAT_BC7_SRGB_BLOCK;
}

/*
 * Init
 *    Creates the shared samplers (4 anisotropy tiers plus no-mip/nearest
 *    variants), the bindless descriptor set layout/pool/set, and the four
 *    permanent 1x1 fallback textures (slots 0..3).
 */
bool VkTextureCache::Init(const VkContext& ctx)
{
	if (bindlessSet != VK_NULL_HANDLE)
		return true;

	// Create shared samplers across 4 anisotropy tiers (0=1x, 1=4x, 2=8x, 3=16x) for live quality switching
	auto makeAxisSampler = [&](VkFilter filter, VkSamplerMipmapMode mipMode, VkSamplerAddressMode addrS, VkSamplerAddressMode addrT, float anisoMax, float lodBias, float maxLod, VkSampler& out) -> bool {
		VkSamplerCreateInfo ci{};
		ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
		ci.magFilter = filter;
		ci.minFilter = filter;
		ci.mipmapMode = mipMode;
		ci.addressModeU = addrS;
		ci.addressModeV = addrT;
		ci.addressModeW = addrS;
		ci.mipLodBias = lodBias;
		ci.maxLod = maxLod;
		const bool useAniso = (anisoMax > 1.0f) && ctx.hasAnisotropy;
		ci.anisotropyEnable = useAniso ? VK_TRUE : VK_FALSE;
		ci.maxAnisotropy = useAniso ? std::min(ctx.maxAnisotropy, anisoMax) : 1.0f;
		return ctx.fn.vkCreateSampler(ctx.device, &ci, nullptr, &out) == VK_SUCCESS;
	};
	auto makeSampler = [&](VkFilter filter, VkSamplerMipmapMode mipMode, VkSamplerAddressMode addr, float anisoMax, float lodBias, float maxLod, VkSampler& out) -> bool {
		return makeAxisSampler(filter, mipMode, addr, addr, anisoMax, lodBias, maxLod, out);
	};

	static constexpr float kAnisoTiers[4] = { 1.0f, 4.0f, 8.0f, 16.0f };
	for (uint32_t t = 0; t < 4u; ++t) {
		if (!makeSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, kAnisoTiers[t], 0.0f, VK_LOD_CLAMP_NONE, linearRepeatSamplers[t])
		 || !makeSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, kAnisoTiers[t], 0.0f, VK_LOD_CLAMP_NONE, linearClampSamplers[t])) {
			LOG_L(L_ERROR, "[VkTextureCache] Failed to create tiered samplers");
			Destroy(ctx);
			return false;
		}
	}
	if (!makeSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, 1.0f, 0.0f, 0.0f, linearRepeatNoMipSampler)
	 || !makeSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f, 0.0f, 0.0f, linearClampNoMipSampler)
	 || !makeSampler(VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f, 0.0f, 0.0f, nearestClampSampler)
	 || !makeSampler(VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, 1.0f, 0.0f, 0.0f, nearestRepeatSampler)) {
		LOG_L(L_ERROR, "[VkTextureCache] Failed to create no-mip/nearest samplers");
		Destroy(ctx);
		return false;
	}
	static constexpr VkSamplerAddressMode kWrapModes[WRAP_COUNT] = {
		VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT
	};
	for (uint32_t w = 0; w < WRAP_COUNT * WRAP_COUNT; ++w) {
		const VkSamplerAddressMode addrS = kWrapModes[w / WRAP_COUNT];
		const VkSamplerAddressMode addrT = kWrapModes[w % WRAP_COUNT];
		if (!makeAxisSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, addrS, addrT, kAnisoTiers[3], 0.0f, VK_LOD_CLAMP_NONE, axisWrapSamplers[0][w])
		 || !makeAxisSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, addrS, addrT, 1.0f, 0.0f, 0.0f, axisWrapSamplers[1][w])
		 || !makeAxisSampler(VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST, addrS, addrT, 1.0f, 0.0f, 0.0f, axisWrapSamplers[2][w])
		 || !makeAxisSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, addrS, addrT, 1.0f, 0.0f, VK_LOD_CLAMP_NONE, axisWrapSamplers[3][w])) {
			LOG_L(L_ERROR, "[VkTextureCache] Failed to create per-axis wrap samplers");
			Destroy(ctx);
			return false;
		}
	}
	activeAnisoTier = 3u;
	linearRepeatSampler = linearRepeatSamplers[activeAnisoTier];
	linearClampSampler  = linearClampSamplers[activeAnisoTier];

	// Bindless descriptor set layout (set 0, binding 0: combined image sampler array)
	VkDescriptorSetLayoutBinding binding{};
	binding.binding = 0;
	binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	binding.descriptorCount = MAX_BINDLESS_TEXTURES;
	binding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
	if (ctx.hasMeshShader) {
		binding.stageFlags |= VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
	}
	if (ctx.hasTessellation) {
		binding.stageFlags |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
	}

	VkDescriptorBindingFlags bindFlags =
		VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
		VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;

	VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{};
	flagsInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
	flagsInfo.bindingCount = 1;
	flagsInfo.pBindingFlags = &bindFlags;

	VkDescriptorSetLayoutCreateInfo dslCi{};
	dslCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	dslCi.pNext = &flagsInfo;
	dslCi.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
	dslCi.bindingCount = 1;
	dslCi.pBindings = &binding;

	if (ctx.fn.vkCreateDescriptorSetLayout(ctx.device, &dslCi, nullptr, &setLayout) != VK_SUCCESS) {
		LOG_L(L_ERROR, "[VkTextureCache] Failed to create bindless descriptor set layout");
		Destroy(ctx);
		return false;
	}

	VkDescriptorPoolSize poolSize{};
	poolSize.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	poolSize.descriptorCount = MAX_BINDLESS_TEXTURES;

	VkDescriptorPoolCreateInfo dpCi{};
	dpCi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	dpCi.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
	dpCi.maxSets = 1;
	dpCi.poolSizeCount = 1;
	dpCi.pPoolSizes = &poolSize;

	if (ctx.fn.vkCreateDescriptorPool(ctx.device, &dpCi, nullptr, &descPool) != VK_SUCCESS) {
		LOG_L(L_ERROR, "[VkTextureCache] Failed to create bindless descriptor pool");
		Destroy(ctx);
		return false;
	}

	VkDescriptorSetAllocateInfo allocInfo{};
	allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	allocInfo.descriptorPool = descPool;
	allocInfo.descriptorSetCount = 1;
	allocInfo.pSetLayouts = &setLayout;

	if (ctx.fn.vkAllocateDescriptorSets(ctx.device, &allocInfo, &bindlessSet) != VK_SUCCESS) {
		LOG_L(L_ERROR, "[VkTextureCache] Failed to allocate bindless descriptor set");
		Destroy(ctx);
		return false;
	}

	// Create 4 fallback 1x1 textures
	const uint8_t whitePx[4]  = { 255, 255, 255, 255 };
	const uint8_t normPx[4]   = { 128, 128, 255, 255 };
	const uint8_t blackPx[4]  = {   0,   0,   0, 255 };
	const uint8_t greyPx[4]   = { 128, 128, 128, 255 };

	slots.clear();
	freeSlots.clear();
	glToSlot.clear();
	vfsToSlot.clear();
	pendingReleaseSlots.clear();
	if (UploadRawTexture(ctx, whitePx, 1, 1, 4, VK_FORMAT_R8G8B8A8_UNORM, false, false, UINT32_MAX, true) != FALLBACK_WHITE
	 || UploadRawTexture(ctx, normPx,  1, 1, 4, VK_FORMAT_R8G8B8A8_UNORM, false, false, UINT32_MAX, true) != FALLBACK_NORMAL
	 || UploadRawTexture(ctx, blackPx, 1, 1, 4, VK_FORMAT_R8G8B8A8_UNORM, false, false, UINT32_MAX, true) != FALLBACK_BLACK
	 || UploadRawTexture(ctx, greyPx,  1, 1, 4, VK_FORMAT_R8G8B8A8_UNORM, false, false, UINT32_MAX, true) != FALLBACK_GREY) {
		Destroy(ctx);
		return false;
	}

	return true;
}

/*
 * ResetDynamic
 *    Drops all per-match dynamic textures (slot 4+) while keeping the
 *    four permanent fallback textures alive so a map reload starts clean.
 */
void VkTextureCache::ResetDynamic(const VkContext& ctx)
{
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	if (ctx.device != VK_NULL_HANDLE && HasPendingUploads()) {
		if (!FlushPendingUploadsNow(ctx)) {
			pendingLayoutInits.clear();
			pendingUploads.clear();
			pendingMipGens.clear();
			uploadRingCursor = 0;
			frameCmdTouchedUploads = false;
		}
	}

	for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
		for (VkImageView v : deferredDestroyViews[f]) {
			if (v != VK_NULL_HANDLE && ctx.device != VK_NULL_HANDLE)
				ctx.fn.vkDestroyImageView(ctx.device, v, nullptr);
		}
		deferredDestroyViews[f].clear();
		for (auto& im : deferredDestroyImages[f]) {
			DestroyImage(ctx, im);
		}
		deferredDestroyImages[f].clear();
		deferredFreeSlots[f].clear();
	}

	freeSlots.clear();
	for (size_t i = FIRST_DYNAMIC_SLOT; i < slots.size(); ++i) {
		if (slots[i].pinned && slots[i].inUse)
			continue;
		DestroyImage(ctx, slots[i].image);
		slots[i].sourceGlTex = 0;
		slots[i].inUse = false;
		slots[i].axisWrap = 0u;
		slots[i].pinned = false;
		if (bindlessSet != VK_NULL_HANDLE && !slots.empty()) {
			WriteDescriptor(ctx, static_cast<uint32_t>(i), slots[FALLBACK_WHITE].image.view, linearRepeatSampler);
		}
		freeSlots.push_back(static_cast<uint32_t>(i));
	}
	glToSlot.clear();
	vfsToSlot.clear();
	pendingReleaseSlots.erase(
		std::remove_if(pendingReleaseSlots.begin(), pendingReleaseSlots.end(),
			[this](uint32_t s) { return s >= slots.size() || !slots[s].inUse; }),
		pendingReleaseSlots.end()
	);
	if (!shimOwnedGlTextures.empty()) {
		glDeleteTextures(static_cast<GLsizei>(shimOwnedGlTextures.size()), shimOwnedGlTextures.data());
		shimOwnedGlTextures.clear();
	}
	if (!VkGLShim::IsActive()) {
		if (asyncZeroCopyTex != 0) { glDeleteTextures(1, &asyncZeroCopyTex); asyncZeroCopyTex = 0; }
		if (asyncZeroCopyMem != 0) { glDeleteMemoryObjectsEXT(1, &asyncZeroCopyMem); asyncZeroCopyMem = 0; }
	}
	asyncZeroCopySlot = UINT32_MAX;
	asyncZeroCopyW = 0;
	asyncZeroCopyH = 0;
	asyncPboPrimed = false;
}

void VkTextureCache::Destroy(const VkContext& ctx)
{
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	if (!VkGLShim::IsActive()) {
		if (asyncZeroCopyTex != 0) { glDeleteTextures(1, &asyncZeroCopyTex); asyncZeroCopyTex = 0; }
		if (asyncZeroCopyMem != 0) { glDeleteMemoryObjectsEXT(1, &asyncZeroCopyMem); asyncZeroCopyMem = 0; }
		if (asyncPbos[0] != 0 || asyncPbos[1] != 0) {
			glDeleteBuffers(2, asyncPbos);
			asyncPbos[0] = 0;
			asyncPbos[1] = 0;
		}
	}
	asyncZeroCopyTex = 0;
	asyncZeroCopyMem = 0;
	asyncZeroCopySlot = UINT32_MAX;
	asyncZeroCopyW = 0;
	asyncZeroCopyH = 0;
	asyncPbos[0] = 0;
	asyncPbos[1] = 0;
	asyncPboW = 0;
	asyncPboH = 0;
	asyncPboPrimed = false;
	DestroyBuffer(ctx, asyncStagingBuf);

	for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
		for (VkImageView v : deferredDestroyViews[f]) {
			if (v != VK_NULL_HANDLE && ctx.device != VK_NULL_HANDLE)
				ctx.fn.vkDestroyImageView(ctx.device, v, nullptr);
		}
		deferredDestroyViews[f].clear();
		for (auto& im : deferredDestroyImages[f]) {
			DestroyImage(ctx, im);
		}
		deferredDestroyImages[f].clear();
		deferredFreeSlots[f].clear();
		DestroyBuffer(ctx, uploadRings[f]);
	}
	uploadRingsInitialized = false;
	uploadRingCursor = 0;
	frameCmdTouchedUploads = false;
	pendingLayoutInits.clear();
	pendingUploads.clear();
	pendingMipGens.clear();
	pendingReleaseSlots.clear();

	for (auto& s : slots) {
		DestroyImage(ctx, s.image);
	}
	slots.clear();
	freeSlots.clear();
	glToSlot.clear();
	vfsToSlot.clear();
	pendingReleaseSlots.clear();

	if (descPool != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorPool(ctx.device, descPool, nullptr); descPool = VK_NULL_HANDLE; }
	bindlessSet = VK_NULL_HANDLE;
	if (setLayout != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorSetLayout(ctx.device, setLayout, nullptr); setLayout = VK_NULL_HANDLE; }
	for (uint32_t t = 0; t < 4u; ++t) {
		if (linearRepeatSamplers[t] != VK_NULL_HANDLE) { ctx.fn.vkDestroySampler(ctx.device, linearRepeatSamplers[t], nullptr); linearRepeatSamplers[t] = VK_NULL_HANDLE; }
		if (linearClampSamplers[t]  != VK_NULL_HANDLE) { ctx.fn.vkDestroySampler(ctx.device, linearClampSamplers[t],  nullptr); linearClampSamplers[t]  = VK_NULL_HANDLE; }
	}
	for (auto& samplers : axisWrapSamplers) {
		for (VkSampler& s : samplers) {
			if (s != VK_NULL_HANDLE) { ctx.fn.vkDestroySampler(ctx.device, s, nullptr); s = VK_NULL_HANDLE; }
		}
	}
	linearRepeatSampler = VK_NULL_HANDLE;
	linearClampSampler  = VK_NULL_HANDLE;
	if (linearRepeatNoMipSampler != VK_NULL_HANDLE) { ctx.fn.vkDestroySampler(ctx.device, linearRepeatNoMipSampler, nullptr); linearRepeatNoMipSampler = VK_NULL_HANDLE; }
	if (linearClampNoMipSampler  != VK_NULL_HANDLE) { ctx.fn.vkDestroySampler(ctx.device, linearClampNoMipSampler,  nullptr); linearClampNoMipSampler  = VK_NULL_HANDLE; }
	if (nearestClampSampler      != VK_NULL_HANDLE) { ctx.fn.vkDestroySampler(ctx.device, nearestClampSampler,      nullptr); nearestClampSampler      = VK_NULL_HANDLE; }
	if (nearestRepeatSampler     != VK_NULL_HANDLE) { ctx.fn.vkDestroySampler(ctx.device, nearestRepeatSampler,     nullptr); nearestRepeatSampler     = VK_NULL_HANDLE; }
}

VkSampler VkTextureCache::SelectSampler(bool clampEdge, bool nearest, bool useMipmaps) const
{
	if (nearest)
		return clampEdge ? nearestClampSampler : nearestRepeatSampler;
	if (!useMipmaps)
		return clampEdge ? linearClampNoMipSampler : linearRepeatNoMipSampler;
	return clampEdge ? linearClampSampler : linearRepeatSampler;
}

VkSampler VkTextureCache::SamplerForEntry(const Entry& entry) const
{
	if (entry.axisWrap == 0u)
		return SelectSampler(entry.clampEdge, entry.nearest, entry.useMipmaps);
	return axisWrapSamplers[entry.nearest ? 2u : (entry.useMipmaps ? 0u : 1u)][entry.axisWrap - 1u];
}

VkSampler VkTextureCache::SamplerForGLDraw(const Entry& entry) const
{
	if (entry.nearest || !entry.useMipmaps)
		return SamplerForEntry(entry);
	if (entry.axisWrap != 0u)
		return axisWrapSamplers[entry.glAnisoTier == 0u ? 3u : 0u][entry.axisWrap - 1u];
	return entry.clampEdge ? linearClampSamplers[entry.glAnisoTier] : linearRepeatSamplers[entry.glAnisoTier];
}

void VkTextureCache::SetSlotAnisotropy(uint32_t slot, float anisotropy)
{
	if (slot >= FIRST_DYNAMIC_SLOT && slot < slots.size())
		slots[slot].glAnisoTier = (anisotropy <= 1.0f) ? 0u : ((anisotropy <= 4.0f) ? 1u : ((anisotropy <= 8.0f) ? 2u : 3u));
}

void VkTextureCache::SetSlotWrap(const VkContext& ctx, uint32_t slot, WrapMode wrapS, WrapMode wrapT)
{
	if (slot < FIRST_DYNAMIC_SLOT || slot >= slots.size() || !slots[slot].inUse || slots[slot].image.view == VK_NULL_HANDLE)
		return;
	Entry& entry = slots[slot];
	const uint8_t axisWrap = (wrapS == wrapT && wrapS != WRAP_MIRROR) ? 0u : static_cast<uint8_t>(wrapS * WRAP_COUNT + wrapT + 1u);
	const bool clampEdge = (wrapS == WRAP_CLAMP);
	if (entry.axisWrap == axisWrap && entry.clampEdge == clampEdge)
		return;
	entry.axisWrap = axisWrap;
	entry.clampEdge = clampEdge;
	WriteDescriptor(ctx, slot, entry.image.view, SamplerForEntry(entry));
}

void VkTextureCache::SetAnisotropyTier(const VkContext& ctx, uint32_t tier)
{
	tier = std::min(tier, 3u);
	if (tier == activeAnisoTier || bindlessSet == VK_NULL_HANDLE
	 || linearRepeatSamplers[tier] == VK_NULL_HANDLE || linearClampSamplers[tier] == VK_NULL_HANDLE)
		return;
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	activeAnisoTier = tier;
	linearRepeatSampler = linearRepeatSamplers[tier];
	linearClampSampler  = linearClampSamplers[tier];

	for (size_t i = 0; i < slots.size(); ++i) {
		if (!slots[i].inUse || slots[i].nearest || slots[i].axisWrap != 0u || !slots[i].useMipmaps || slots[i].image.view == VK_NULL_HANDLE)
			continue;
		WriteDescriptor(ctx, static_cast<uint32_t>(i), slots[i].image.view,
			slots[i].clampEdge ? linearClampSampler : linearRepeatSampler);
	}
}

void VkTextureCache::WriteDescriptor(const VkContext& ctx, uint32_t slot, VkImageView view, VkSampler sampler)
{
	VkDescriptorImageInfo imgInfo{};
	imgInfo.sampler = sampler;
	imgInfo.imageView = view;
	imgInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

	VkWriteDescriptorSet write{};
	write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	write.dstSet = bindlessSet;
	write.dstBinding = 0;
	write.dstArrayElement = slot;
	write.descriptorCount = 1;
	write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	write.pImageInfo = &imgInfo;

	ctx.fn.vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
}

uint32_t VkTextureCache::AllocSlotIndex()
{
	while (!freeSlots.empty()) {
		const uint32_t idx = freeSlots.back();
		freeSlots.pop_back();
		if (idx >= FIRST_DYNAMIC_SLOT && idx < slots.size() && !slots[idx].inUse)
			return idx;
	}
	if (slots.size() >= MAX_BINDLESS_TEXTURES)
		return UINT32_MAX;
	const uint32_t idx = static_cast<uint32_t>(slots.size());
	slots.emplace_back();
	return idx;
}

uint32_t VkTextureCache::UploadRawTexture(
	const VkContext& ctx,
	const void* pixels,
	uint32_t width,
	uint32_t height,
	uint32_t bytesPerPixel,
	VkFormat format,
	bool clampEdge,
	bool generateMips,
	uint32_t existingSlot,
	bool pinned
)
{
	if (!pixels || width == 0 || height == 0)
		return FALLBACK_WHITE;

	uint32_t slot = existingSlot;
	if (slot == UINT32_MAX) {
		slot = AllocSlotIndex();
		if (slot == UINT32_MAX)
			return FALLBACK_WHITE;
	} else if (slot < slots.size()) {
		if (ctx.fn.vkDeviceWaitIdle != nullptr)
			ctx.fn.vkDeviceWaitIdle(ctx.device);
		DestroyImage(ctx, slots[slot].image);
	} else {
		return FALLBACK_WHITE;
	}

	VkImageObj img{};
	const bool allowMips = generateMips && (format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_R8G8B8A8_SRGB);
	if (!UploadTexture2D(ctx, pixels, width, height, bytesPerPixel, format, img, allowMips)) {
		return FALLBACK_WHITE;
	}

	slots[slot].image = img;
	slots[slot].clampEdge = clampEdge;
	slots[slot].nearest = false;
	slots[slot].pinned = pinned;
	slots[slot].inUse = true;

	VkSampler samp = clampEdge ? linearClampSampler : linearRepeatSampler;
	if (format == VK_FORMAT_R32_SFLOAT)
		samp = linearClampSampler;
	WriteDescriptor(ctx, slot, img.view, samp);
	return slot;
}

/*
 * MirrorGLTexture
 *    Lazily copies an OpenGL 2D texture into a bindless Vulkan slot and
 *    caches the mapping in glToSlot.  In Zero-GL mode, looks up the
 *    shim-owned slot directly via VkGLShim instead of reading back pixels.
 */
uint32_t VkTextureCache::MirrorGLTexture(
	const VkContext& ctx,
	GLuint glTexId,
	bool clampEdge,
	bool generateMips,
	uint32_t fallbackSlot
)
{
	if (glTexId == 0)
		return fallbackSlot;

	if (VkGLShim::IsActive()) {
		return VkGLShim::GetBindlessSlot(glTexId, fallbackSlot);
	}

	auto it = glToSlot.find(glTexId);
	if (it != glToSlot.end())
		return it->second;

	if (slots.size() >= MAX_BINDLESS_TEXTURES)
		return fallbackSlot;

	GLint prevTex = 0;
	glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex);
	glBindTexture(GL_TEXTURE_2D, glTexId);

	GLint w = 0, h = 0;
	glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &w);
	glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &h);

	if (w <= 0 || h <= 0 || w > 16384 || h > 16384) {
		glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex));
		glToSlot[glTexId] = fallbackSlot;
		return fallbackSlot;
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

	// Preserve BAR's authored sharpened DDS/SMT mipmap chain whenever OpenGL already has mip levels,
	// AND synthesize the remaining far mip tail down to 1x1 (e.g. SMF tiles only author mips 0..3 = 1024..128)
	// so zoomed-out terrain NEVER shimmers or aliases!
	std::vector<std::vector<uint8_t>> extraMips;
	std::vector<VkMipUploadLevel> mipLevels;
	if (generateMips && (w > 1 || h > 1)) {
		mipLevels.push_back({ pixels.data(), static_cast<uint32_t>(w), static_cast<uint32_t>(h) });
		GLint expW = std::max(1, w >> 1);
		GLint expH = std::max(1, h >> 1);
		for (GLint lvl = 1; lvl < 16; ++lvl) {
			GLint mw = 0, mh = 0;
			glGetTexLevelParameteriv(GL_TEXTURE_2D, lvl, GL_TEXTURE_WIDTH, &mw);
			glGetTexLevelParameteriv(GL_TEXTURE_2D, lvl, GL_TEXTURE_HEIGHT, &mh);
			if (mw != expW || mh != expH)
				break;
			extraMips.emplace_back(static_cast<size_t>(mw) * static_cast<size_t>(mh) * 4u);
			glGetTexImage(GL_TEXTURE_2D, lvl, GL_RGBA, GL_UNSIGNED_BYTE, extraMips.back().data());
			mipLevels.push_back({ extraMips.back().data(), static_cast<uint32_t>(mw), static_cast<uint32_t>(mh) });
			if (mw == 1 && mh == 1)
				break;
			expW = std::max(1, mw >> 1);
			expH = std::max(1, mh >> 1);
		}
		if (mipLevels.size() >= 2u) {
			uint32_t curW = mipLevels.back().width;
			uint32_t curH = mipLevels.back().height;
			while ((curW > 1u || curH > 1u) && mipLevels.size() < 16u) {
				const uint32_t nextW = std::max(1u, curW >> 1);
				const uint32_t nextH = std::max(1u, curH >> 1);
				const uint8_t* src = extraMips.back().data();
				std::vector<uint8_t> dst(static_cast<size_t>(nextW) * static_cast<size_t>(nextH) * 4u);
				for (uint32_t y = 0; y < nextH; ++y) {
					const uint32_t sy0 = std::min(curH - 1u, y * 2u);
					const uint32_t sy1 = std::min(curH - 1u, y * 2u + 1u);
					for (uint32_t x = 0; x < nextW; ++x) {
						const uint32_t sx0 = std::min(curW - 1u, x * 2u);
						const uint32_t sx1 = std::min(curW - 1u, x * 2u + 1u);
						const uint8_t* p00 = src + (static_cast<size_t>(sy0) * curW + sx0) * 4u;
						const uint8_t* p10 = src + (static_cast<size_t>(sy0) * curW + sx1) * 4u;
						const uint8_t* p01 = src + (static_cast<size_t>(sy1) * curW + sx0) * 4u;
						const uint8_t* p11 = src + (static_cast<size_t>(sy1) * curW + sx1) * 4u;
						uint8_t* out = dst.data() + (static_cast<size_t>(y) * nextW + x) * 4u;
						for (int c = 0; c < 4; ++c) {
							out[c] = static_cast<uint8_t>((uint32_t(p00[c]) + p10[c] + p01[c] + p11[c] + 2u) >> 2);
						}
					}
				}
				extraMips.emplace_back(std::move(dst));
				mipLevels.push_back({ extraMips.back().data(), nextW, nextH });
				curW = nextW;
				curH = nextH;
			}
		}
	}

	glPixelStorei(GL_PACK_ALIGNMENT, prevPackAlign);
	if (prevPackBuf != 0)
		glBindBuffer(GL_PIXEL_PACK_BUFFER, static_cast<GLuint>(prevPackBuf));
	glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex));

	uint32_t slot = fallbackSlot;
	if (mipLevels.size() >= 2u) {
		// Re-anchor pointers in case extraMips reallocated
		for (size_t i = 1; i < mipLevels.size(); ++i)
			mipLevels[i].pixels = extraMips[i - 1].data();
		if (slots.size() < MAX_BINDLESS_TEXTURES) {
			VkImageObj img{};
			bool uploaded = UploadTexture2DMips(ctx, mipLevels.data(), static_cast<uint32_t>(mipLevels.size()), 4, VK_FORMAT_R8G8B8A8_UNORM, img);
			if (!uploaded && mipLevels.size() >= 3u) {
				// Graceful fallback to mip 1 if an 8K-16K full chain exceeds low-VRAM staging budget
				uploaded = UploadTexture2DMips(ctx, mipLevels.data() + 1, static_cast<uint32_t>(mipLevels.size() - 1u), 4, VK_FORMAT_R8G8B8A8_UNORM, img);
			}
			if (uploaded) {
				slot = static_cast<uint32_t>(slots.size());
				slots.emplace_back();
				slots[slot].image = img;
				slots[slot].clampEdge = clampEdge;
				WriteDescriptor(ctx, slot, img.view, clampEdge ? linearClampSampler : linearRepeatSampler);
			}
		}
	} else {
		slot = UploadRawTexture(
			ctx,
			pixels.data(),
			static_cast<uint32_t>(w),
			static_cast<uint32_t>(h),
			4,
			VK_FORMAT_R8G8B8A8_UNORM,
			clampEdge,
			generateMips,
			UINT32_MAX
		);
	}
	if (slot < slots.size()) {
		slots[slot].sourceGlTex = glTexId;
	}
	glToSlot[glTexId] = slot;
	return slot;
}

uint32_t VkTextureCache::LoadVfsTexture(
	const VkContext& ctx,
	const std::string& vfsPath,
	bool clampEdge,
	bool generateMips,
	uint32_t fallbackSlot
)
{
	if (vfsPath.empty())
		return fallbackSlot;

	std::string key = vfsPath;
	std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	if (auto it = vfsToSlot.find(key); it != vfsToSlot.end())
		return it->second;

	if (slots.size() >= MAX_BINDLESS_TEXTURES) {
		vfsToSlot[key] = fallbackSlot;
		return fallbackSlot;
	}

	CBitmap bm;
	if (!bm.Load(vfsPath)) {
		vfsToSlot[key] = fallbackSlot;
		return fallbackSlot;
	}

	uint32_t slot = fallbackSlot;
	if (!bm.compressed && bm.GetRawMem() != nullptr && bm.xsize > 0 && bm.ysize > 0 && bm.channels == 4) {
		slot = UploadRawTexture(
			ctx, bm.GetRawMem(),
			static_cast<uint32_t>(bm.xsize), static_cast<uint32_t>(bm.ysize),
			4, VK_FORMAT_R8G8B8A8_UNORM, clampEdge, generateMips, UINT32_MAX
		);
	} else {
		// Compressed DDS (DXT1/DXT5/BC5/3Dc): let GL upload & decompress cleanly, then mirror into Vulkan
		const GLuint tmpGl = bm.CreateMipMapTexture();
		if (tmpGl != 0) {
			slot = MirrorGLTexture(ctx, tmpGl, clampEdge, generateMips, fallbackSlot);
			glToSlot.erase(tmpGl);
			if (VkGLShim::IsActive()) {
				// In Zero-GL the slot is owned by the shim texture; deleting it would recycle the slot
				shimOwnedGlTextures.push_back(tmpGl);
			} else {
				glDeleteTextures(1, &tmpGl);
			}
		}
	}

	vfsToSlot[key] = slot;
	return slot;
}

/*
 * LoadVfsTexturesBatch
 *    Decodes many texture files from the game's VFS in parallel using the
 *    engine thread pool, then uploads them in a single GPU staging flush.
 */
void VkTextureCache::LoadVfsTexturesBatch(
	const VkContext& ctx,
	const std::vector<VfsBatchReq>& reqs,
	std::vector<uint32_t>& outSlots
)
{
	outSlots.assign(reqs.size(), FALLBACK_BLACK);
	if (reqs.empty())
		return;

	struct UncachedItem {
		size_t reqIdx = 0;
		std::string key;
		CBitmap bm;
		bool loaded = false;
	};

	std::vector<UncachedItem> uncached;
	uncached.reserve(reqs.size());
	std::unordered_map<std::string, size_t> seenKeyToUncached;
	std::vector<size_t> dupOf(reqs.size(), SIZE_MAX);

	for (size_t i = 0; i < reqs.size(); ++i) {
		outSlots[i] = reqs[i].fallbackSlot;
		if (reqs[i].path.empty())
			continue;
		std::string key = reqs[i].path;
		std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
		if (auto it = vfsToSlot.find(key); it != vfsToSlot.end()) {
			outSlots[i] = it->second;
			continue;
		}
		if (auto it = seenKeyToUncached.find(key); it != seenKeyToUncached.end()) {
			dupOf[i] = it->second;
			continue;
		}
		seenKeyToUncached[key] = uncached.size();
		UncachedItem item;
		item.reqIdx = i;
		item.key = std::move(key);
		uncached.push_back(std::move(item));
	}

	if (uncached.empty())
		return;

	if (uncached.size() >= 2u && ThreadPool::HasThreads() && !ThreadPool::IsInMultiThreadedSection()) {
		for_mt(0, static_cast<int>(uncached.size()), [&](int idx) {
			auto& it = uncached[static_cast<size_t>(idx)];
			it.loaded = it.bm.Load(reqs[it.reqIdx].path);
		});
	} else {
		for (auto& it : uncached) {
			it.loaded = it.bm.Load(reqs[it.reqIdx].path);
		}
	}

	bool queuedAny = false;
	for (auto& it : uncached) {
		const VfsBatchReq& req = reqs[it.reqIdx];
		if (!it.loaded || slots.size() >= MAX_BINDLESS_TEXTURES) {
			vfsToSlot[it.key] = req.fallbackSlot;
			outSlots[it.reqIdx] = req.fallbackSlot;
			continue;
		}

		uint32_t slot = req.fallbackSlot;
		if (!it.bm.compressed && it.bm.GetRawMem() != nullptr && it.bm.xsize > 0 && it.bm.ysize > 0 && it.bm.channels == 4) {
			const uint32_t w = static_cast<uint32_t>(it.bm.xsize);
			const uint32_t h = static_cast<uint32_t>(it.bm.ysize);
			const uint32_t mipLevels = req.generateMips
				? (static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(w, h))))) + 1u)
				: 1u;
			const uint32_t allocSlot = AllocateEmptyTexture(
				ctx, w, h, VK_FORMAT_R8G8B8A8_UNORM, mipLevels,
				req.clampEdge, false, false, UINT32_MAX, false
			);
			if (allocSlot >= FIRST_DYNAMIC_SLOT
			 && QueueSubImageUpload(ctx, allocSlot, 0u, 0u, w, h, 0u, it.bm.GetRawMem(), 4u)) {
				slot = allocSlot;
				queuedAny = true;
				if (mipLevels > 1u) {
					pendingMipGens.push_back({ slot, slots[slot].image.image, { w, h }, mipLevels });
				}
			} else {
				if (allocSlot >= FIRST_DYNAMIC_SLOT)
					ReleaseSlot(ctx, allocSlot);
				slot = UploadRawTexture(
					ctx, it.bm.GetRawMem(), w, h,
					4, VK_FORMAT_R8G8B8A8_UNORM, req.clampEdge, req.generateMips, UINT32_MAX
				);
			}
		} else {
			const GLuint tmpGl = it.bm.CreateMipMapTexture();
			if (tmpGl != 0) {
				slot = MirrorGLTexture(ctx, tmpGl, req.clampEdge, req.generateMips, req.fallbackSlot);
				glToSlot.erase(tmpGl);
				if (VkGLShim::IsActive()) {
					shimOwnedGlTextures.push_back(tmpGl);
				} else {
					glDeleteTextures(1, &tmpGl);
				}
			}
		}

		vfsToSlot[it.key] = slot;
		outSlots[it.reqIdx] = slot;
	}

	for (size_t i = 0; i < reqs.size(); ++i) {
		if (dupOf[i] != SIZE_MAX) {
			outSlots[i] = outSlots[uncached[dupOf[i]].reqIdx];
		}
	}

	if (queuedAny && HasPendingUploads()) {
		FlushPendingUploadsNow(ctx);
	}
}

bool VkTextureCache::MirrorGLTextureArrayPages(
	const VkContext& ctx,
	GLuint glTexId,
	GLenum glTarget,
	uint32_t numPages,
	bool clampEdge,
	bool generateMips,
	std::vector<uint32_t>& outSlots
)
{
	outSlots.clear();
	if (glTexId == 0 || numPages == 0)
		return false;

	if (VkGLShim::IsActive()) {
		return VkGLShim::GetLayerBindlessSlots(glTexId, outSlots);
	}

	if (glTarget == GL_TEXTURE_2D || numPages == 1u) {
		const uint32_t slot = MirrorGLTexture(ctx, glTexId, clampEdge, generateMips, FALLBACK_BLACK);
		if (slot < FIRST_DYNAMIC_SLOT)
			return false;
		outSlots.push_back(slot);
		return true;
	}

	// GL_TEXTURE_2D_ARRAY: read all layers once and upload each layer to its own bindless 2D slot
	const uint32_t clampedPages = std::min<uint32_t>(numPages, 8u);
	GLint prevTexArr = 0;
	glGetIntegerv(GL_TEXTURE_BINDING_2D_ARRAY, &prevTexArr);
	glBindTexture(GL_TEXTURE_2D_ARRAY, glTexId);

	GLint w = 0, h = 0, d = 0;
	glGetTexLevelParameteriv(GL_TEXTURE_2D_ARRAY, 0, GL_TEXTURE_WIDTH, &w);
	glGetTexLevelParameteriv(GL_TEXTURE_2D_ARRAY, 0, GL_TEXTURE_HEIGHT, &h);
	glGetTexLevelParameteriv(GL_TEXTURE_2D_ARRAY, 0, GL_TEXTURE_DEPTH, &d);

	if (w <= 0 || h <= 0 || d <= 0 || w > 8192 || h > 8192) {
		glBindTexture(GL_TEXTURE_2D_ARRAY, static_cast<GLuint>(prevTexArr));
		return false;
	}

	const uint32_t actualDepth = static_cast<uint32_t>(d);
	const size_t layerBytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
	std::vector<uint8_t> pixels(layerBytes * static_cast<size_t>(actualDepth));

	GLint prevPackAlign = 4;
	GLint prevPackBuf = 0;
	glGetIntegerv(GL_PACK_ALIGNMENT, &prevPackAlign);
	glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &prevPackBuf);
	if (prevPackBuf != 0)
		glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
	glPixelStorei(GL_PACK_ALIGNMENT, 1);

	glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());

	glPixelStorei(GL_PACK_ALIGNMENT, prevPackAlign);
	if (prevPackBuf != 0)
		glBindBuffer(GL_PIXEL_PACK_BUFFER, static_cast<GLuint>(prevPackBuf));
	glBindTexture(GL_TEXTURE_2D_ARRAY, static_cast<GLuint>(prevTexArr));

	const uint32_t uploadPages = std::min(clampedPages, actualDepth);
	outSlots.reserve(uploadPages);
	for (uint32_t p = 0; p < uploadPages; ++p) {
		const uint32_t slot = UploadRawTexture(
			ctx,
			pixels.data() + static_cast<size_t>(p) * layerBytes,
			static_cast<uint32_t>(w),
			static_cast<uint32_t>(h),
			4,
			VK_FORMAT_R8G8B8A8_UNORM,
			clampEdge,
			generateMips,
			UINT32_MAX
		);
		outSlots.push_back(slot);
	}
	return !outSlots.empty();
}

uint32_t VkTextureCache::MirrorGLCubeMapToEquirect(
	const VkContext& ctx,
	GLuint glCubeTexId,
	uint32_t existingSlot,
	uint32_t fallbackSlot
)
{
	if (glCubeTexId == 0)
		return fallbackSlot;

	GLint prevCube = 0;
	glGetIntegerv(GL_TEXTURE_BINDING_CUBE_MAP, &prevCube);
	glBindTexture(GL_TEXTURE_CUBE_MAP, glCubeTexId);

	GLint fw = 0, fh = 0;
	glGetTexLevelParameteriv(GL_TEXTURE_CUBE_MAP_POSITIVE_X, 0, GL_TEXTURE_WIDTH, &fw);
	glGetTexLevelParameteriv(GL_TEXTURE_CUBE_MAP_POSITIVE_X, 0, GL_TEXTURE_HEIGHT, &fh);
	if (fw <= 0 || fh <= 0 || fw != fh || fw > 2048) {
		glBindTexture(GL_TEXTURE_CUBE_MAP, static_cast<GLuint>(prevCube));
		return (existingSlot != UINT32_MAX) ? existingSlot : fallbackSlot;
	}

	const uint32_t fSize = static_cast<uint32_t>(fw);
	const size_t faceBytes = static_cast<size_t>(fSize) * fSize * 4u;
	std::vector<uint8_t> faces[6];

	GLint prevPackAlign = 4;
	GLint prevPackBuf = 0;
	glGetIntegerv(GL_PACK_ALIGNMENT, &prevPackAlign);
	glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &prevPackBuf);
	if (prevPackBuf != 0)
		glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
	glPixelStorei(GL_PACK_ALIGNMENT, 1);

	for (int f = 0; f < 6; ++f) {
		faces[f].resize(faceBytes);
		glGetTexImage(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, GL_RGBA, GL_UNSIGNED_BYTE, faces[f].data());
	}

	glPixelStorei(GL_PACK_ALIGNMENT, prevPackAlign);
	if (prevPackBuf != 0)
		glBindBuffer(GL_PIXEL_PACK_BUFFER, static_cast<GLuint>(prevPackBuf));
	glBindTexture(GL_TEXTURE_CUBE_MAP, static_cast<GLuint>(prevCube));

	// Convert OpenGL cubemap to a crisp 512x256 equirectangular map with full hardware mip chain for PBR roughness IBL!
	constexpr uint32_t eqW = 512u;
	constexpr uint32_t eqH = 256u;
	std::vector<uint8_t> eqPixels(static_cast<size_t>(eqW) * eqH * 4u);

	auto sampleFace = [&](int face, float u, float v, uint8_t out[4]) {
		const float fx = std::clamp(u * 0.5f + 0.5f, 0.0f, 1.0f) * static_cast<float>(fSize - 1u);
		const float fy = std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f) * static_cast<float>(fSize - 1u);
		const uint32_t x0 = static_cast<uint32_t>(fx);
		const uint32_t y0 = static_cast<uint32_t>(fy);
		const uint32_t x1 = std::min(x0 + 1u, fSize - 1u);
		const uint32_t y1 = std::min(y0 + 1u, fSize - 1u);
		const float tx = fx - static_cast<float>(x0);
		const float ty = fy - static_cast<float>(y0);
		const uint8_t* p00 = faces[face].data() + (static_cast<size_t>(y0) * fSize + x0) * 4u;
		const uint8_t* p10 = faces[face].data() + (static_cast<size_t>(y0) * fSize + x1) * 4u;
		const uint8_t* p01 = faces[face].data() + (static_cast<size_t>(y1) * fSize + x0) * 4u;
		const uint8_t* p11 = faces[face].data() + (static_cast<size_t>(y1) * fSize + x1) * 4u;
		for (int c = 0; c < 4; ++c) {
			const float a = p00[c] * (1.0f - tx) + p10[c] * tx;
			const float b = p01[c] * (1.0f - tx) + p11[c] * tx;
			out[c] = static_cast<uint8_t>(std::clamp(a * (1.0f - ty) + b * ty + 0.5f, 0.0f, 255.0f));
		}
	};

	constexpr float kPi = 3.14159265359f;
	for (uint32_t y = 0; y < eqH; ++y) {
		const float theta = (static_cast<float>(y) + 0.5f) / static_cast<float>(eqH) * kPi; // 0 = +Y (zenith), pi = -Y (nadir)
		const float sinT = std::sin(theta);
		const float dy = std::cos(theta);
		for (uint32_t x = 0; x < eqW; ++x) {
			const float phi = ((static_cast<float>(x) + 0.5f) / static_cast<float>(eqW) - 0.5f) * (2.0f * kPi);
			const float dx = sinT * std::cos(phi);
			const float dz = sinT * std::sin(phi);
			const float ax = std::fabs(dx), ay = std::fabs(dy), az = std::fabs(dz);

			int face = 0;
			float sc = 0.0f, tc = 0.0f, ma = 1.0f;
			// Exact OpenGL GL_TEXTURE_CUBE_MAP face UV convention (Spec Table 8.19)
			if (ax >= ay && ax >= az) {
				ma = ax;
				if (dx >= 0.0f) { face = 0; sc = -dz; tc = -dy; } // +X
				else            { face = 1; sc =  dz; tc = -dy; } // -X
			} else if (ay >= ax && ay >= az) {
				ma = ay;
				if (dy >= 0.0f) { face = 2; sc =  dx; tc =  dz; } // +Y
				else            { face = 3; sc =  dx; tc = -dz; } // -Y
			} else {
				ma = az;
				if (dz >= 0.0f) { face = 4; sc =  dx; tc = -dy; } // +Z
				else            { face = 5; sc = -dx; tc = -dy; } // -Z
			}
			const float invMa = 1.0f / std::max(ma, 1e-6f);
			sampleFace(face, sc * invMa, tc * invMa, eqPixels.data() + (static_cast<size_t>(y) * eqW + x) * 4u);
		}
	}

	return UploadRawTexture(
		ctx,
		eqPixels.data(),
		eqW, eqH,
		4,
		VK_FORMAT_R8G8B8A8_UNORM,
		false, // repeat horizontally across phi seam, smooth clamp handled in shader
		true,  // generate full mipmap chain for PBR roughness IBL!
		existingSlot
	);
}

uint32_t VkTextureCache::UploadBC1Mips(
	const VkContext& ctx,
	const void* const* mipData,
	const uint32_t* mipSizes,
	uint32_t mipCount,
	uint32_t baseWidth,
	uint32_t baseHeight,
	bool clampEdge,
	uint32_t existingSlot,
	bool deferFlush
)
{
	if (mipData == nullptr || mipSizes == nullptr || mipCount == 0 || baseWidth == 0 || baseHeight == 0)
		return FALLBACK_GREY;

	uint32_t slot = existingSlot;
	if (slot == UINT32_MAX) {
		slot = AllocSlotIndex();
		if (slot == UINT32_MAX)
			return FALLBACK_GREY;
	} else if (slot < slots.size()) {
		DestroyImage(ctx, slots[slot].image);
	}

	VkImageObj img{};
	if (!CreateImage2D(ctx, { baseWidth, baseHeight }, VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
		VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		VK_IMAGE_ASPECT_COLOR_BIT, img, false, mipCount))
	{
		return FALLBACK_GREY;
	}

	slots[slot].image = img;
	slots[slot].sourceGlTex = 0;
	slots[slot].clampEdge = clampEdge;
	slots[slot].nearest = false;
	slots[slot].pinned = false;
	slots[slot].inUse = true;
	slots[slot].needsLayoutInit = true;
	pendingLayoutInits.push_back({ slot, img.image, mipCount, VK_FORMAT_BC1_RGBA_UNORM_BLOCK });

	bool allQueued = true;
	for (uint32_t m = 0; m < mipCount; ++m) {
		const uint32_t mw = std::max(1u, baseWidth >> m);
		const uint32_t mh = std::max(1u, baseHeight >> m);
		if (!QueueCompressedMipUpload(ctx, slot, m, mw, mh, mipData[m], mipSizes[m])) {
			allQueued = false;
			if (!UploadCompressedMip(ctx, slot, m, mw, mh, mipData[m], mipSizes[m])) {
				DestroyImage(ctx, slots[slot].image);
				slots[slot].inUse = false;
				slots[slot].axisWrap = 0u;
				return FALLBACK_GREY;
			}
		}
	}
	if (!deferFlush && allQueued && HasPendingUploads() && !frameCmdTouchedUploads)
		FlushPendingUploadsNow(ctx);

	WriteDescriptor(ctx, slot, img.view, clampEdge ? linearClampSampler : linearRepeatSampler);
	return slot;
}

uint32_t VkTextureCache::QueueAsyncDynamicGLTexture(
	const VkContext& ctx,
	VkCommandBuffer cmd,
	GLuint glTexId,
	uint32_t existingSlot,
	bool clampEdge
)
{
	if (glTexId == 0)
		return FALLBACK_BLACK;

	if (VkGLShim::IsActive()) {
		return VkGLShim::GetBindlessSlot(glTexId, FALLBACK_WHITE);
	}

	GLint prevTex = 0;
	glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex);
	glBindTexture(GL_TEXTURE_2D, glTexId);

	GLint w = 0, h = 0, internalFmt = 0;
	glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &w);
	glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &h);
	glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &internalFmt);

	if (w <= 0 || h <= 0 || w > 4096 || h > 4096) {
		glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex));
		return (existingSlot != UINT32_MAX) ? existingSlot : FALLBACK_WHITE;
	}

	const uint32_t uw = static_cast<uint32_t>(w);
	const uint32_t uh = static_cast<uint32_t>(h);

	// Fast path: 100% GPU-only VRAM-to-VRAM copy via VK_KHR_external_memory_fd + glCopyImageSubData (~0.01ms, ZERO CPU/PCIe!)
	const bool isRgb10A2 = (internalFmt == GL_RGB10_A2);
	const bool isRgba8   = (internalFmt == GL_RGBA8 || internalFmt == GL_RGBA);
	const bool canZeroCopyInfo = ctx.hasExternalMemoryFd
		&& (ctx.fn.vkGetMemoryFdKHR != nullptr)
		&& (GLAD_GL_EXT_memory_object != 0)
		&& (GLAD_GL_EXT_memory_object_fd != 0)
		&& (GLAD_GL_ARB_copy_image != 0 || GLAD_GL_VERSION_4_3 != 0)
		&& (isRgb10A2 || isRgba8);

	if (canZeroCopyInfo) {
		const VkFormat vkInfoFmt = isRgb10A2 ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
		const GLenum glInfoFmt   = isRgb10A2 ? GL_RGB10_A2 : GL_RGBA8;
		glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex));
		bool ready = (asyncZeroCopyTex != 0 && asyncZeroCopySlot != UINT32_MAX
			&& asyncZeroCopySlot < slots.size()
			&& asyncZeroCopyW == uw && asyncZeroCopyH == uh);

		if (!ready) {
			if (asyncZeroCopyTex != 0) { glDeleteTextures(1, &asyncZeroCopyTex); asyncZeroCopyTex = 0; }
			if (asyncZeroCopyMem != 0) { glDeleteMemoryObjectsEXT(1, &asyncZeroCopyMem); asyncZeroCopyMem = 0; }
			asyncZeroCopySlot = UINT32_MAX;

			uint32_t slot = existingSlot;
			if (slot == UINT32_MAX || slot >= slots.size()) {
				if (slots.size() < MAX_BINDLESS_TEXTURES) {
					slot = static_cast<uint32_t>(slots.size());
					slots.emplace_back();
				} else {
					slot = UINT32_MAX;
				}
			} else {
				DestroyImage(ctx, slots[slot].image);
			}

			if (slot != UINT32_MAX) {
				VkImageObj img{};
				if (CreateImage2D(ctx, { uw, uh }, vkInfoFmt,
					VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
					VK_IMAGE_ASPECT_COLOR_BIT, img, true, 1))
				{
					int fd = -1;
					VkMemoryGetFdInfoKHR fdInfo{};
					fdInfo.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
					fdInfo.memory = img.memory;
					fdInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
					if (ctx.fn.vkGetMemoryFdKHR(ctx.device, &fdInfo, &fd) == VK_SUCCESS && fd >= 0) {
						while (glGetError() != GL_NO_ERROR) {}
						glCreateMemoryObjectsEXT(1, &asyncZeroCopyMem);
						GLint dedicated = GL_TRUE;
						glMemoryObjectParameterivEXT(asyncZeroCopyMem, GL_DEDICATED_MEMORY_OBJECT_EXT, &dedicated);
						glImportMemoryFdEXT(asyncZeroCopyMem, img.allocSize, GL_HANDLE_TYPE_OPAQUE_FD_EXT, fd);

						glGenTextures(1, &asyncZeroCopyTex);
						glBindTexture(GL_TEXTURE_2D, asyncZeroCopyTex);
						glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_TILING_EXT, GL_OPTIMAL_TILING_EXT);
						glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
						glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
						glTexStorageMem2DEXT(GL_TEXTURE_2D, 1, glInfoFmt, static_cast<GLsizei>(uw), static_cast<GLsizei>(uh), asyncZeroCopyMem, 0);
						glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex));

						if (glGetError() == GL_NO_ERROR) {
							VkCommandBuffer initCmd = ctx.BeginOneShot();
							if (initCmd != VK_NULL_HANDLE) {
								ctx.TransitionImage(initCmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
									VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
									VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
									VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 1, 1);
								ctx.EndOneShot(initCmd);
							}
							slots[slot].image = img;
							slots[slot].sourceGlTex = glTexId;
							slots[slot].clampEdge = clampEdge;
							WriteDescriptor(ctx, slot, img.view, clampEdge ? linearClampSampler : linearRepeatSampler);
							asyncZeroCopySlot = slot;
							asyncZeroCopyW = uw;
							asyncZeroCopyH = uh;
							ready = true;
						} else {
							glDeleteTextures(1, &asyncZeroCopyTex); asyncZeroCopyTex = 0;
							glDeleteMemoryObjectsEXT(1, &asyncZeroCopyMem); asyncZeroCopyMem = 0;
							DestroyImage(ctx, img);
						}
					} else {
						DestroyImage(ctx, img);
					}
				}
			}
		}

		if (ready) {
			glCopyImageSubData(
				glTexId, GL_TEXTURE_2D, 0, 0, 0, 0,
				asyncZeroCopyTex, GL_TEXTURE_2D, 0, 0, 0, 0,
				static_cast<GLsizei>(uw), static_cast<GLsizei>(uh), 1
			);
			return asyncZeroCopySlot;
		}
		glBindTexture(GL_TEXTURE_2D, glTexId);
	}

	const size_t byteSize = static_cast<size_t>(uw) * static_cast<size_t>(uh) * 4u;

	// Ensure Vulkan target slot exists with matching dimensions (only allocates once!)
	uint32_t slot = existingSlot;
	if (slot == UINT32_MAX || slot >= slots.size()
		|| slots[slot].image.image == VK_NULL_HANDLE
		|| slots[slot].image.extent.width != uw
		|| slots[slot].image.extent.height != uh)
	{
		std::vector<uint8_t> initPx(byteSize, 255);
		slot = UploadRawTexture(ctx, initPx.data(), uw, uh, 4, VK_FORMAT_R8G8B8A8_UNORM, clampEdge, false,
			(slot < slots.size()) ? slot : UINT32_MAX);
		if (slot < slots.size())
			slots[slot].sourceGlTex = glTexId;
	}

	// Ensure double-buffered GL PBOs and persistent Vulkan staging buffer match dimensions
	if (asyncPboW != uw || asyncPboH != uh || asyncPbos[0] == 0 || asyncStagingBuf.mapped == nullptr) {
		if (asyncPbos[0] == 0)
			glGenBuffers(2, asyncPbos);
		GLint prevPackBuf = 0;
		glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &prevPackBuf);
		for (int i = 0; i < 2; ++i) {
			glBindBuffer(GL_PIXEL_PACK_BUFFER, asyncPbos[i]);
			glBufferData(GL_PIXEL_PACK_BUFFER, static_cast<GLsizeiptr>(byteSize), nullptr, GL_STREAM_READ);
		}
		glBindBuffer(GL_PIXEL_PACK_BUFFER, static_cast<GLuint>(prevPackBuf));

		if (asyncStagingBuf.size < byteSize) {
			DestroyBuffer(ctx, asyncStagingBuf);
			CreateBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, asyncStagingBuf);
		}
		asyncPboW = uw;
		asyncPboH = uh;
		asyncPboPrimed = false;
	}

	// Queue non-blocking DMA readback into asyncPbos[curIdx] and read previous completed PBO (ZERO GPU stall!)
	GLint prevPackAlign = 4;
	GLint prevPackBuf = 0;
	glGetIntegerv(GL_PACK_ALIGNMENT, &prevPackAlign);
	glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &prevPackBuf);
	glPixelStorei(GL_PACK_ALIGNMENT, 1);

	const uint32_t writePbo = asyncPboIdx;
	const uint32_t readPbo  = asyncPboIdx ^ 1u;

	glBindBuffer(GL_PIXEL_PACK_BUFFER, asyncPbos[writePbo]);
	glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);

	bool copiedToVk = false;
	if (asyncPboPrimed && asyncStagingBuf.mapped != nullptr && cmd != VK_NULL_HANDLE && slot < slots.size()) {
		glBindBuffer(GL_PIXEL_PACK_BUFFER, asyncPbos[readPbo]);
		const void* ptr = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, static_cast<GLsizeiptr>(byteSize), GL_MAP_READ_BIT);
		if (ptr != nullptr) {
			std::memcpy(asyncStagingBuf.mapped, ptr, byteSize);
			glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
			copiedToVk = true;
		}
	}

	glPixelStorei(GL_PACK_ALIGNMENT, prevPackAlign);
	glBindBuffer(GL_PIXEL_PACK_BUFFER, static_cast<GLuint>(prevPackBuf));
	glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prevTex));

	asyncPboIdx = readPbo;
	asyncPboPrimed = true;

	if (copiedToVk) {
		auto& img = slots[slot].image;
		ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, 1, 1);
		VkBufferImageCopy region{};
		region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		region.imageSubresource.layerCount = 1;
		region.imageExtent = { uw, uh, 1 };
		ctx.fn.vkCmdCopyBufferToImage(cmd, asyncStagingBuf.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
		ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 1, 1);
	}

	return slot;
}

uint32_t VkTextureCache::AllocateEmptyTexture(
	const VkContext& ctx,
	uint32_t width,
	uint32_t height,
	VkFormat format,
	uint32_t mipLevels,
	bool clampEdge,
	bool nearest,
	bool renderTarget,
	uint32_t existingSlot,
	bool pinned,
	bool useMipmaps,
	bool cube
)
{
	if (width == 0 || height == 0)
		return FALLBACK_WHITE;
	mipLevels = std::max(1u, mipLevels);

	uint32_t slot = existingSlot;
	uint32_t oldSlotToRelease = UINT32_MAX;
	bool allocatedNewSlot = false;
	if (slot == UINT32_MAX) {
		slot = AllocSlotIndex();
		if (slot == UINT32_MAX)
			return FALLBACK_WHITE;
		allocatedNewSlot = true;
	} else if (slot < slots.size()) {
		if (VkGLShim::IsActive()) {
			// Allocate a fresh slot and defer-release the old slot so in-flight frames never race on a rewritten descriptor.
			oldSlotToRelease = slot;
			slot = AllocSlotIndex();
			if (slot == UINT32_MAX) {
				ReleaseSlot(ctx, oldSlotToRelease);
				return FALLBACK_WHITE;
			}
			allocatedNewSlot = true;
		} else {
			if (ctx.fn.vkDeviceWaitIdle != nullptr)
				ctx.fn.vkDeviceWaitIdle(ctx.device);
			DestroyImage(ctx, slots[slot].image);
		}
	} else {
		return FALLBACK_WHITE;
	}

	VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	if (renderTarget)
		usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

	VkImageObj img{};
	if (!CreateImage2D(ctx, { width, height }, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, img, false, mipLevels, cube)) {
		if (allocatedNewSlot)
			freeSlots.push_back(slot);
		if (oldSlotToRelease != UINT32_MAX)
			ReleaseSlot(ctx, oldSlotToRelease);
		return FALLBACK_WHITE;
	}
	if (oldSlotToRelease != UINT32_MAX) {
		ReleaseSlot(ctx, oldSlotToRelease);
		++slotReallocGeneration;
	}

	if (VkGLShim::IsActive() && !cube) {
		slots[slot].needsLayoutInit = true;
		pendingLayoutInits.push_back({ slot, img.image, mipLevels, format });
	} else {
		slots[slot].needsLayoutInit = false;
		VkCommandBuffer cmd = ctx.BeginOneShot();
		if (cmd != VK_NULL_HANDLE) {
			if (!IsBlockCompressedVkFormat(format) && ctx.fn.vkCmdClearColorImage != nullptr) {
				ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					mipLevels, img.layerCount);
				const VkClearColorValue zeroClear{};
				const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, mipLevels, 0u, img.layerCount };
				ctx.fn.vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1, &range);
				ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
						| VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
					VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
						| VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
					mipLevels, img.layerCount);
			} else {
				ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
					VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
					VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
					mipLevels, img.layerCount);
			}
			ctx.EndOneShot(cmd);
		}
	}

	slots[slot].image = img;
	slots[slot].clampEdge = clampEdge;
	slots[slot].axisWrap = 0u;
	slots[slot].nearest = nearest;
	slots[slot].useMipmaps = useMipmaps && (mipLevels > 1u);
	slots[slot].pinned = pinned;
	slots[slot].inUse = true;

	VkSampler samp = SelectSampler(clampEdge, nearest, slots[slot].useMipmaps);
	WriteDescriptor(ctx, slot, img.view, samp);
	return slot;
}

uint32_t VkTextureCache::CreateVolumeTexture(
	const VkContext& ctx, uint32_t w, uint32_t h, uint32_t d, VkFormat format,
	const void* pixels, uint32_t bytesPerPixel, bool clampEdge, bool nearest
)
{
	if (w == 0u || h == 0u || d < 2u || pixels == nullptr || bytesPerPixel == 0u)
		return FALLBACK_WHITE;

	const VkDeviceSize byteSize = static_cast<VkDeviceSize>(w) * h * d * bytesPerPixel;
	VkBufferObj staging{};
	if (!CreateBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, staging))
		return FALLBACK_WHITE;
	std::memcpy(staging.mapped, pixels, static_cast<size_t>(byteSize));

	VkImageObj img{};
	const uint32_t slot = AllocSlotIndex();
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	const bool created = slot != UINT32_MAX
		&& CreateImage2D(ctx, { w, h }, format, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
			VK_IMAGE_ASPECT_COLOR_BIT, img, false, 1u, false, d)
		&& (cmd = ctx.BeginOneShot()) != VK_NULL_HANDLE;
	if (!created) {
		DestroyImage(ctx, img);
		DestroyBuffer(ctx, staging);
		if (slot != UINT32_MAX)
			freeSlots.push_back(slot);
		return FALLBACK_WHITE;
	}

	ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, 1u, 1u);
	VkBufferImageCopy region{};
	region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
	region.imageExtent = { w, h, d };
	ctx.fn.vkCmdCopyBufferToImage(cmd, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
	ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 1u, 1u);
	ctx.EndOneShot(cmd);
	DestroyBuffer(ctx, staging);

	Entry& entry = slots[slot];
	entry = {};
	entry.image = img;
	entry.clampEdge = clampEdge;
	entry.nearest = nearest;
	entry.useMipmaps = false;
	entry.pinned = true;
	entry.inUse = true;
	WriteDescriptor(ctx, slot, img.view, SamplerForEntry(entry));
	return slot;
}

bool VkTextureCache::UploadSubImage2D(
	const VkContext& ctx,
	uint32_t slot,
	uint32_t x,
	uint32_t y,
	uint32_t w,
	uint32_t h,
	uint32_t mipLevel,
	const void* pixels,
	uint32_t bytesPerPixel,
	uint32_t layer
)
{
	if (slot >= slots.size() || !slots[slot].inUse || slots[slot].image.image == VK_NULL_HANDLE
	 || pixels == nullptr || w == 0 || h == 0 || bytesPerPixel == 0)
		return false;

	const VkImageObj& img = slots[slot].image;
	if (mipLevel >= img.mipLevels || layer >= img.layerCount)
		return false;
	const uint32_t mipW = std::max(1u, img.extent.width >> mipLevel);
	const uint32_t mipH = std::max(1u, img.extent.height >> mipLevel);
	if (x >= mipW || y >= mipH)
		return false;
	const uint32_t cw = std::min(w, mipW - x);
	const uint32_t ch = std::min(h, mipH - y);
	const VkDeviceSize byteSize = static_cast<VkDeviceSize>(cw) * static_cast<VkDeviceSize>(ch) * static_cast<VkDeviceSize>(bytesPerPixel);

	VkBufferObj staging{};
	if (!CreateBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, staging))
		return false;

	if (cw == w) {
		std::memcpy(staging.mapped, pixels, static_cast<size_t>(byteSize));
	} else {
		const auto* src = static_cast<const uint8_t*>(pixels);
		auto* dst = static_cast<uint8_t*>(staging.mapped);
		for (uint32_t row = 0; row < ch; ++row) {
			std::memcpy(dst + static_cast<size_t>(row) * cw * bytesPerPixel,
			            src + static_cast<size_t>(row) * w  * bytesPerPixel,
			            static_cast<size_t>(cw) * bytesPerPixel);
		}
	}

	VkCommandBuffer cmd = ctx.BeginOneShot();
	bool ok = false;
	if (cmd != VK_NULL_HANDLE) {
		if (slots[slot].needsLayoutInit) {
			if (!IsBlockCompressedVkFormat(img.format) && ctx.fn.vkCmdClearColorImage != nullptr) {
				ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					img.mipLevels, 1u);
				const VkClearColorValue zeroClear{};
				const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, img.mipLevels, 0u, 1u };
				ctx.fn.vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1, &range);
				ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					img.mipLevels, 1u);
			} else {
				ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					img.mipLevels, 1u);
			}
			slots[slot].needsLayoutInit = false;
			pendingLayoutInits.erase(
				std::remove_if(pendingLayoutInits.begin(), pendingLayoutInits.end(),
					[target = img.image](const PendingLayoutInit& it) { return it.image == target; }),
				pendingLayoutInits.end()
			);
		}
		VkPipelineStageFlags2 shaderReadStages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
			| VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
			| VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		if (ctx.hasMeshShader)
			shaderReadStages |= VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;

		VkImageMemoryBarrier2 toDst{};
		toDst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
		toDst.srcStageMask = shaderReadStages;
		toDst.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		toDst.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		toDst.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		toDst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		toDst.image = img.image;
		toDst.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, 1u, layer, 1u };
		VkDependencyInfo dep{};
		dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
		dep.imageMemoryBarrierCount = 1;
		dep.pImageMemoryBarriers = &toDst;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

		VkBufferImageCopy region{};
		region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, layer, 1u };
		region.imageOffset = { static_cast<int32_t>(x), static_cast<int32_t>(y), 0 };
		region.imageExtent = { cw, ch, 1u };
		ctx.fn.vkCmdCopyBufferToImage(cmd, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

		VkImageMemoryBarrier2 toRead = toDst;
		toRead.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		toRead.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		toRead.dstStageMask = shaderReadStages;
		toRead.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		toRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		toRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dep.pImageMemoryBarriers = &toRead;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

		ok = ctx.EndOneShot(cmd);
	}
	DestroyBuffer(ctx, staging);
	return ok;
}

bool VkTextureCache::UploadCompressedMip(
	const VkContext& ctx,
	uint32_t slot,
	uint32_t mipLevel,
	uint32_t width,
	uint32_t height,
	const void* data,
	uint32_t dataSize,
	uint32_t layer
)
{
	if (slot >= slots.size() || !slots[slot].inUse || slots[slot].image.image == VK_NULL_HANDLE
	 || data == nullptr || dataSize == 0 || width == 0 || height == 0)
		return false;

	const VkImageObj& img = slots[slot].image;
	if (mipLevel >= img.mipLevels || layer >= img.layerCount)
		return false;

	VkBufferObj staging{};
	if (!CreateBuffer(ctx, dataSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, staging))
		return false;
	std::memcpy(staging.mapped, data, dataSize);

	VkCommandBuffer cmd = ctx.BeginOneShot();
	bool ok = false;
	if (cmd != VK_NULL_HANDLE) {
		if (slots[slot].needsLayoutInit) {
			if (!IsBlockCompressedVkFormat(img.format) && ctx.fn.vkCmdClearColorImage != nullptr) {
				ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					img.mipLevels, 1u);
				const VkClearColorValue zeroClear{};
				const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, img.mipLevels, 0u, 1u };
				ctx.fn.vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1, &range);
				ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					img.mipLevels, 1u);
			} else {
				ctx.TransitionImage(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT,
					VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					img.mipLevels, 1u);
			}
			slots[slot].needsLayoutInit = false;
			pendingLayoutInits.erase(
				std::remove_if(pendingLayoutInits.begin(), pendingLayoutInits.end(),
					[target = img.image](const PendingLayoutInit& it) { return it.image == target; }),
				pendingLayoutInits.end()
			);
		}
		VkImageMemoryBarrier2 toDst{};
		toDst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
		toDst.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		toDst.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		toDst.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		toDst.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		toDst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		toDst.image = img.image;
		toDst.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, 1u, layer, 1u };
		VkDependencyInfo dep{};
		dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
		dep.imageMemoryBarrierCount = 1;
		dep.pImageMemoryBarriers = &toDst;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

		VkBufferImageCopy region{};
		region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, layer, 1u };
		region.imageExtent = { width, height, 1u };
		ctx.fn.vkCmdCopyBufferToImage(cmd, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

		VkImageMemoryBarrier2 toRead = toDst;
		toRead.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		toRead.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		toRead.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		toRead.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		toRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		toRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		dep.pImageMemoryBarriers = &toRead;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

		ok = ctx.EndOneShot(cmd);
	}
	DestroyBuffer(ctx, staging);
	return ok;
}

bool VkTextureCache::GenerateMipmapsForSlot(const VkContext& ctx, uint32_t slot)
{
	if (slot >= slots.size() || !slots[slot].inUse || slots[slot].image.image == VK_NULL_HANDLE)
		return false;
	const VkImageObj& img = slots[slot].image;
	if (img.mipLevels <= 1u)
		return true;
	// Only blit-generate for uncompressed color formats
	if (img.format != VK_FORMAT_R8G8B8A8_UNORM && img.format != VK_FORMAT_B8G8R8A8_UNORM
	 && img.format != VK_FORMAT_R8_UNORM && img.format != VK_FORMAT_R8G8_UNORM
	 && img.format != VK_FORMAT_A2B10G10R10_UNORM_PACK32)
		return false;

	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd == VK_NULL_HANDLE)
		return false;

	VkImageMemoryBarrier2 bar{};
	bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
	bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	bar.image = img.image;
	VkDependencyInfo dep{};
	dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &bar;

	// Transition mip 0 to TRANSFER_SRC and mips 1..N-1 to TRANSFER_DST
	bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
	bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	bar.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	bar.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
	bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
	ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

	int32_t mw = static_cast<int32_t>(img.extent.width);
	int32_t mh = static_cast<int32_t>(img.extent.height);
	for (uint32_t lvl = 1u; lvl < img.mipLevels; ++lvl) {
		bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, lvl, 1u, 0u, 1u };
		bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		bar.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
		bar.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		bar.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

		const int32_t nw = std::max(1, mw >> 1);
		const int32_t nh = std::max(1, mh >> 1);
		VkImageBlit blit{};
		blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, lvl - 1u, 0u, 1u };
		blit.srcOffsets[1] = { mw, mh, 1 };
		blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, lvl, 0u, 1u };
		blit.dstOffsets[1] = { nw, nh, 1 };
		ctx.fn.vkCmdBlitImage(cmd,
			img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			1, &blit, VK_FILTER_LINEAR);

		// Transition lvl-1 to SHADER_READ_ONLY, and lvl to TRANSFER_SRC for next iteration
		bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, lvl - 1u, 1u, 0u, 1u };
		bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		bar.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
		bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
		bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

		bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, lvl, 1u, 0u, 1u };
		bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

		mw = nw;
		mh = nh;
	}

	bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, img.mipLevels - 1u, 1u, 0u, 1u };
	bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	bar.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
	bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
	ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

	return ctx.EndOneShot(cmd);
}

bool VkTextureCache::QueueMipGen(uint32_t slot)
{
	if (slot >= slots.size() || !slots[slot].inUse || slots[slot].image.image == VK_NULL_HANDLE)
		return false;
	const VkImageObj& img = slots[slot].image;
	if (img.mipLevels <= 1u)
		return true;
	if (img.format != VK_FORMAT_R8G8B8A8_UNORM && img.format != VK_FORMAT_B8G8R8A8_UNORM
	 && img.format != VK_FORMAT_R8_UNORM && img.format != VK_FORMAT_R8G8_UNORM
	 && img.format != VK_FORMAT_A2B10G10R10_UNORM_PACK32)
		return false;
	pendingMipGens.push_back({ slot, img.image, img.extent, img.mipLevels });
	return true;
}

void VkTextureCache::UpdateSamplerForSlot(const VkContext& ctx, uint32_t slot, bool clampEdge, bool nearest, bool useMipmaps)
{
	if (slot >= slots.size() || !slots[slot].inUse || slots[slot].image.view == VK_NULL_HANDLE)
		return;
	const bool effMip = useMipmaps && (slots[slot].image.mipLevels > 1u);
	if (slots[slot].clampEdge == clampEdge && slots[slot].nearest == nearest && slots[slot].useMipmaps == effMip)
		return;
	slots[slot].clampEdge = clampEdge;
	slots[slot].nearest = nearest;
	slots[slot].useMipmaps = effMip;
	WriteDescriptor(ctx, slot, slots[slot].image.view, SamplerForEntry(slots[slot]));
}

/*
 * ReleaseSlot
 *    Marks a dynamic slot for deferred release.  Keeping the image and
 *    descriptor alive through the current frame prevents queued UI/overlay
 *    draws from sampling freed memory, and deferred destruction waits for
 *    in-flight GPU frames to finish.
 */
void VkTextureCache::ReleaseSlot(const VkContext& ctx, uint32_t slot)
{
	if (slot < FIRST_DYNAMIC_SLOT || slot >= slots.size() || !slots[slot].inUse)
		return;
	if (VkGLShim::IsActive()) {
		// Keep image, inUse, pinned, and needsLayoutInit intact for the rest of this frame so same-frame
		// ResetDynamic / RecordPendingUploads / RecordOffscreenPasses / RecordScreenPass see valid pixels.
		slots[slot].sourceGlTex = 0;
		pendingReleaseSlots.push_back(slot);
		++slotReallocGeneration;
		return;
	}
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	if (HasPendingUploads())
		FlushPendingUploadsNow(ctx);
	DestroyImage(ctx, slots[slot].image);
	slots[slot].sourceGlTex = 0;
	slots[slot].inUse = false;
	slots[slot].axisWrap = 0u;
	slots[slot].glAnisoTier = 0u;
	slots[slot].pinned = false;
	slots[slot].needsLayoutInit = false;
	if (bindlessSet != VK_NULL_HANDLE && !slots.empty()) {
		WriteDescriptor(ctx, slot, slots[FALLBACK_WHITE].image.view, linearRepeatSampler);
	}
	freeSlots.push_back(slot);
}

uint32_t VkTextureCache::BindExternalView(const VkContext& ctx, VkImageView view, uint32_t slot, bool nearest)
{
	if (slot == UINT32_MAX) {
		slot = AllocSlotIndex();
		if (slot == UINT32_MAX)
			return UINT32_MAX;
		slots[slot] = {};
		slots[slot].inUse = true;
		slots[slot].pinned = true;
		slots[slot].clampEdge = true;
		slots[slot].nearest = nearest;
	}
	slots[slot].externalView = view;
	WriteDescriptor(ctx, slot, view, nearest ? nearestClampSampler : linearClampSampler);
	return slot;
}

void VkTextureCache::DeferDestroyImageView(VkImageView view)
{
	if (view == VK_NULL_HANDLE)
		return;
	deferredDestroyViews[uploadRingFrame].push_back(view);
}

/*
 * BeginFrameUploads
 *    Called once per frame after waiting on this frame's GPU fence.
 *    Reclaims image views, images, and slots retired MAX_FRAMES_IN_FLIGHT
 *    frames ago, promotes slots released during the previous frame, and
 *    rewinds this frame's staging upload ring cursor to byte 0.
 */
void VkTextureCache::BeginFrameUploads(const VkContext& ctx, uint32_t frameIdx)
{
	// Move slots released during the just-submitted uploadRingFrame into its deferred-retire queues
	// so their descriptors/images stay valid until that frame's fence completes.
	for (uint32_t s : pendingReleaseSlots) {
		if (s < FIRST_DYNAMIC_SLOT || s >= slots.size() || !slots[s].inUse)
			continue;
		if (slots[s].image.image != VK_NULL_HANDLE) {
			deferredDestroyImages[uploadRingFrame].push_back(slots[s].image);
			slots[s].image = {};
		}
		slots[s].inUse = false;
		slots[s].axisWrap = 0u;
		slots[s].pinned = false;
		slots[s].needsLayoutInit = false;
		deferredFreeSlots[uploadRingFrame].push_back(s);
	}
	pendingReleaseSlots.clear();

	uploadRingFrame = frameIdx % MAX_FRAMES_IN_FLIGHT;
	uploadRingCursor = 0;
	frameCmdTouchedUploads = false;

	// Retire deferred bindless descriptors before destroying underlying views/images (guaranteed idle after fence wait)
	for (uint32_t s : deferredFreeSlots[uploadRingFrame]) {
		if (bindlessSet != VK_NULL_HANDLE && s < slots.size() && !slots[s].inUse) {
			WriteDescriptor(ctx, s, slots[FALLBACK_WHITE].image.view, linearRepeatSampler);
		}
		freeSlots.push_back(s);
	}
	deferredFreeSlots[uploadRingFrame].clear();

	for (VkImageView v : deferredDestroyViews[uploadRingFrame]) {
		if (v != VK_NULL_HANDLE && ctx.device != VK_NULL_HANDLE)
			ctx.fn.vkDestroyImageView(ctx.device, v, nullptr);
	}
	deferredDestroyViews[uploadRingFrame].clear();

	for (auto& im : deferredDestroyImages[uploadRingFrame]) {
		DestroyImage(ctx, im);
	}
	deferredDestroyImages[uploadRingFrame].clear();
}

bool VkTextureCache::EnsureUploadRings(const VkContext& ctx)
{
	if (uploadRingsInitialized)
		return true;
	const VkMemoryPropertyFlags hostMem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	bool allOk = true;
	for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
		if (!CreateBuffer(ctx, UPLOAD_RING_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostMem, true, uploadRings[f])) {
			allOk = false;
			break;
		}
	}
	if (!allOk) {
		for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) DestroyBuffer(ctx, uploadRings[f]);
		return false;
	}
	uploadRingsInitialized = true;
	return true;
}

bool VkTextureCache::FlushPendingUploadsNow(const VkContext& ctx)
{
	if (pendingLayoutInits.empty() && pendingUploads.empty() && pendingMipGens.empty()) {
		if (!frameCmdTouchedUploads)
			uploadRingCursor = 0;
		return true;
	}
	if (frameCmdTouchedUploads)
		return false;

	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd == VK_NULL_HANDLE)
		return false;
	RecordPendingUploadsInternal(ctx, cmd);
	const bool ok = ctx.EndOneShot(cmd);
	uploadRingCursor = 0;
	return ok;
}

bool VkTextureCache::QueueSubImageUpload(
	const VkContext& ctx,
	uint32_t slot,
	uint32_t x,
	uint32_t y,
	uint32_t w,
	uint32_t h,
	uint32_t mipLevel,
	const void* pixels,
	uint32_t bytesPerPixel
)
{
	if (slot >= slots.size() || !slots[slot].inUse || slots[slot].image.image == VK_NULL_HANDLE
	 || pixels == nullptr || w == 0 || h == 0 || bytesPerPixel == 0)
		return false;

	const VkImageObj& img = slots[slot].image;
	if (mipLevel >= img.mipLevels)
		return false;
	const uint32_t mipW = std::max(1u, img.extent.width >> mipLevel);
	const uint32_t mipH = std::max(1u, img.extent.height >> mipLevel);
	if (x >= mipW || y >= mipH)
		return false;
	const uint32_t cw = std::min(w, mipW - x);
	const uint32_t ch = std::min(h, mipH - y);
	const VkDeviceSize byteSize = static_cast<VkDeviceSize>(cw) * static_cast<VkDeviceSize>(ch) * static_cast<VkDeviceSize>(bytesPerPixel);

	if (!EnsureUploadRings(ctx))
		return false;

	VkDeviceSize alignedOff = (uploadRingCursor + 15u) & ~VkDeviceSize(15u);
	if (alignedOff + byteSize > UPLOAD_RING_BYTES) {
		if (!frameCmdTouchedUploads && (!pendingUploads.empty() || !pendingLayoutInits.empty())) {
			if (FlushPendingUploadsNow(ctx))
				alignedOff = (uploadRingCursor + 15u) & ~VkDeviceSize(15u);
		}
		if (alignedOff + byteSize > UPLOAD_RING_BYTES)
			return false;
	}

	auto* dst = static_cast<uint8_t*>(uploadRings[uploadRingFrame].mapped) + alignedOff;
	if (cw == w) {
		std::memcpy(dst, pixels, static_cast<size_t>(byteSize));
	} else {
		const auto* src = static_cast<const uint8_t*>(pixels);
		for (uint32_t row = 0; row < ch; ++row) {
			std::memcpy(dst + static_cast<size_t>(row) * cw * bytesPerPixel,
			            src + static_cast<size_t>(row) * w  * bytesPerPixel,
			            static_cast<size_t>(cw) * bytesPerPixel);
		}
	}

	uploadRingCursor = alignedOff + byteSize;
	pendingUploads.push_back({ img.image, alignedOff, x, y, cw, ch, mipLevel, uploadRingFrame });
	return true;
}

bool VkTextureCache::QueueCompressedMipUpload(
	const VkContext& ctx,
	uint32_t slot,
	uint32_t mipLevel,
	uint32_t width,
	uint32_t height,
	const void* data,
	uint32_t dataSize
)
{
	if (slot >= slots.size() || !slots[slot].inUse || slots[slot].image.image == VK_NULL_HANDLE
	 || data == nullptr || dataSize == 0 || width == 0 || height == 0)
		return false;

	const VkImageObj& img = slots[slot].image;
	if (mipLevel >= img.mipLevels)
		return false;

	const uint32_t mipW = std::max(1u, img.extent.width >> mipLevel);
	const uint32_t mipH = std::max(1u, img.extent.height >> mipLevel);
	const uint32_t cw = std::min(width, mipW);
	const uint32_t ch = std::min(height, mipH);
	const VkDeviceSize byteSize = static_cast<VkDeviceSize>(dataSize);

	if (!EnsureUploadRings(ctx))
		return false;

	VkDeviceSize alignedOff = (uploadRingCursor + 15u) & ~VkDeviceSize(15u);
	if (alignedOff + byteSize > UPLOAD_RING_BYTES) {
		if (!frameCmdTouchedUploads && (!pendingUploads.empty() || !pendingLayoutInits.empty())) {
			if (FlushPendingUploadsNow(ctx))
				alignedOff = (uploadRingCursor + 15u) & ~VkDeviceSize(15u);
		}
		if (alignedOff + byteSize > UPLOAD_RING_BYTES)
			return false;
	}

	std::memcpy(static_cast<uint8_t*>(uploadRings[uploadRingFrame].mapped) + alignedOff, data, dataSize);
	uploadRingCursor = alignedOff + byteSize;
	pendingUploads.push_back({ img.image, alignedOff, 0u, 0u, cw, ch, mipLevel, uploadRingFrame });
	return true;
}

void VkTextureCache::RecordPendingUploads(const VkContext& ctx, VkCommandBuffer cmd)
{
	if (pendingLayoutInits.empty() && pendingUploads.empty() && pendingMipGens.empty())
		return;
	RecordPendingUploadsInternal(ctx, cmd);
	frameCmdTouchedUploads = true;
}

/*
 * RecordPendingUploadsInternal
 *    Records all queued layout initializations, staging-buffer-to-image
 *    copies, and mipmap blit chains into one command buffer with batched
 *    pipeline barriers so textures are ready to sample before rendering.
 */
void VkTextureCache::RecordPendingUploadsInternal(const VkContext& ctx, VkCommandBuffer cmd)
{
	if (!pendingLayoutInits.empty()) {
		scratchInitBars.clear();
		scratchInitBars.reserve(pendingLayoutInits.size());
		std::vector<PendingLayoutInit> toClear;
		toClear.reserve(pendingLayoutInits.size());
		std::unordered_map<VkImage, uint8_t> seenInitImages;
		seenInitImages.reserve(pendingLayoutInits.size());
		for (const auto& item : pendingLayoutInits) {
			if (item.image == VK_NULL_HANDLE)
				continue;
			// Initialize every queued image even if ReleaseSlot deferred-freed its slot later in the same frame;
			// deferredDestroyImages keeps the VkImage alive until the fence wait.
			if (!seenInitImages.emplace(item.image, 1u).second)
				continue;
			if (item.slot < slots.size() && slots[item.slot].image.image == item.image)
				slots[item.slot].needsLayoutInit = false;

			const bool doClear = !IsBlockCompressedVkFormat(item.format) && (ctx.fn.vkCmdClearColorImage != nullptr);
			VkImageMemoryBarrier2 b{};
			b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			b.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
			b.srcAccessMask = 0;
			if (doClear) {
				b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
				b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
				b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
				toClear.push_back(item);
			} else {
				b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
					| VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
				b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
					| VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
				b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
				b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			}
			b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			b.image = item.image;
			b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, item.mipLevels, 0u, 1u };
			scratchInitBars.push_back(b);
		}
		if (!scratchInitBars.empty()) {
			VkDependencyInfo dep{};
			dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dep.imageMemoryBarrierCount = static_cast<uint32_t>(scratchInitBars.size());
			dep.pImageMemoryBarriers = scratchInitBars.data();
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
		}
		if (!toClear.empty()) {
			const VkClearColorValue zeroClear{};
			scratchInitBars.clear();
			scratchInitBars.reserve(toClear.size());
			for (const auto& item : toClear) {
				const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, item.mipLevels, 0u, 1u };
				ctx.fn.vkCmdClearColorImage(cmd, item.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1, &range);
				VkImageMemoryBarrier2 b{};
				b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
				b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
				b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
					| VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
				b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
					| VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
				b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
				b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				b.image = item.image;
				b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, item.mipLevels, 0u, 1u };
				scratchInitBars.push_back(b);
			}
			VkDependencyInfo dep{};
			dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dep.imageMemoryBarrierCount = static_cast<uint32_t>(scratchInitBars.size());
			dep.pImageMemoryBarriers = scratchInitBars.data();
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
		}
		pendingLayoutInits.clear();
	}

	if (!pendingUploads.empty() && uploadRingsInitialized) {
		VkPipelineStageFlags2 shaderReadStages =
			VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
			| VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		if (ctx.hasMeshShader) {
			shaderReadStages |= VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
		}
		// Fast zero-alloc path for the common 1-upload gameplay frame (e.g., single font glyph or icon update)
		if (pendingUploads.size() == 1u) {
			const auto& up = pendingUploads[0];
			const VkBuffer ringBuf = uploadRings[up.ringFrame % MAX_FRAMES_IN_FLIGHT].buffer;
			VkImageMemoryBarrier2 toDst{};
			toDst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			toDst.srcStageMask = shaderReadStages | VK_PIPELINE_STAGE_2_TRANSFER_BIT
				| VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
			toDst.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT
				| VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
			toDst.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			toDst.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			toDst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			toDst.image = up.image;
			toDst.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, up.mipLevel, 1u, 0u, 1u };
			VkDependencyInfo dep{};
			dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dep.imageMemoryBarrierCount = 1;
			dep.pImageMemoryBarriers = &toDst;
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

			VkBufferImageCopy region{};
			region.bufferOffset = up.stagingOffset;
			region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, up.mipLevel, 0u, 1u };
			region.imageOffset = { static_cast<int32_t>(up.x), static_cast<int32_t>(up.y), 0 };
			region.imageExtent = { up.w, up.h, 1u };
			ctx.fn.vkCmdCopyBufferToImage(cmd, ringBuf, up.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

			VkImageMemoryBarrier2 toRead = toDst;
			toRead.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			toRead.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			toRead.dstStageMask = shaderReadStages | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
			toRead.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
			toRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			toRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			dep.pImageMemoryBarriers = &toRead;
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
			pendingUploads.clear();
		} else {
			// Batched multi-upload path: 1 pre-barrier -> all copies -> 1 post-barrier (massively faster during map load)
			scratchToDstBars.clear();
			scratchToReadBars.clear();
			scratchNeedsIntra.assign(pendingUploads.size(), 0u);
			scratchToDstBars.reserve(pendingUploads.size());
			scratchToReadBars.reserve(pendingUploads.size());

			std::unordered_map<VkImage, uint32_t> seenMips;
			seenMips.reserve(pendingUploads.size());

			for (size_t i = 0; i < pendingUploads.size(); ++i) {
				const auto& up = pendingUploads[i];
				const uint32_t bit = 1u << (up.mipLevel & 31u);
				uint32_t& mask = seenMips[up.image];
				if ((mask & bit) != 0u) {
					scratchNeedsIntra[i] = 1u;
					continue;
				}
				mask |= bit;

				VkImageMemoryBarrier2 toDst{};
				toDst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
				toDst.srcStageMask = shaderReadStages | VK_PIPELINE_STAGE_2_TRANSFER_BIT
					| VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
				toDst.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT
					| VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
				toDst.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				toDst.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
				toDst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
				toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
				toDst.image = up.image;
				toDst.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, up.mipLevel, 1u, 0u, 1u };
				scratchToDstBars.push_back(toDst);

				VkImageMemoryBarrier2 toRead = toDst;
				toRead.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				toRead.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
				toRead.dstStageMask = shaderReadStages | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
				toRead.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
				toRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
				toRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				scratchToReadBars.push_back(toRead);
			}

			if (!scratchToDstBars.empty()) {
				VkDependencyInfo dep{};
				dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
				dep.imageMemoryBarrierCount = static_cast<uint32_t>(scratchToDstBars.size());
				dep.pImageMemoryBarriers = scratchToDstBars.data();
				ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
			}

			for (size_t i = 0; i < pendingUploads.size(); ++i) {
				if (scratchNeedsIntra[i] != 0u) {
					VkMemoryBarrier2 mb{};
					mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
					mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
					mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
					mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
					mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
					VkDependencyInfo dep{};
					dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
					dep.memoryBarrierCount = 1;
					dep.pMemoryBarriers = &mb;
					ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
				}
				const auto& up = pendingUploads[i];
				const VkBuffer ringBuf = uploadRings[up.ringFrame % MAX_FRAMES_IN_FLIGHT].buffer;
				VkBufferImageCopy region{};
				region.bufferOffset = up.stagingOffset;
				region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, up.mipLevel, 0u, 1u };
				region.imageOffset = { static_cast<int32_t>(up.x), static_cast<int32_t>(up.y), 0 };
				region.imageExtent = { up.w, up.h, 1u };
				ctx.fn.vkCmdCopyBufferToImage(cmd, ringBuf, up.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
			}

			if (!scratchToReadBars.empty()) {
				VkDependencyInfo dep{};
				dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
				dep.imageMemoryBarrierCount = static_cast<uint32_t>(scratchToReadBars.size());
				dep.pImageMemoryBarriers = scratchToReadBars.data();
				ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
			}
			pendingUploads.clear();
		}
	}

	if (!pendingMipGens.empty()) {
		for (const auto& mg : pendingMipGens) {
			if (mg.image == VK_NULL_HANDLE || mg.mipLevels <= 1u)
				continue;
			if (mg.slot >= slots.size() || !slots[mg.slot].inUse || slots[mg.slot].image.image != mg.image)
				continue;

			VkImageMemoryBarrier2 bar{};
			bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			bar.image = mg.image;
			VkDependencyInfo dep{};
			dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dep.imageMemoryBarrierCount = 1;
			dep.pImageMemoryBarriers = &bar;

			bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
			bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
			bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

			int32_t mw = static_cast<int32_t>(mg.extent.width);
			int32_t mh = static_cast<int32_t>(mg.extent.height);
			for (uint32_t lvl = 1u; lvl < mg.mipLevels; ++lvl) {
				bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, lvl, 1u, 0u, 1u };
				bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
				bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
				bar.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
				bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bar.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
				ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

				const int32_t nw = std::max(1, mw >> 1);
				const int32_t nh = std::max(1, mh >> 1);
				VkImageBlit blit{};
				blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, lvl - 1u, 0u, 1u };
				blit.srcOffsets[1] = { mw, mh, 1 };
				blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, lvl, 0u, 1u };
				blit.dstOffsets[1] = { nw, nh, 1 };
				ctx.fn.vkCmdBlitImage(cmd,
					mg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
					mg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					1, &blit, VK_FILTER_LINEAR);

				bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, lvl - 1u, 1u, 0u, 1u };
				bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
				bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bar.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
				bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
				bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
				ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

				bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, lvl, 1u, 0u, 1u };
				bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
				bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
				bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
				bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
				bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
				ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

				mw = nw;
				mh = nh;
			}

			bar.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, mg.mipLevels - 1u, 1u, 0u, 1u };
			bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			bar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			bar.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
			bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
		}
		pendingMipGens.clear();
	}
}

} // namespace RecoilVk

#endif // HEADLESS
