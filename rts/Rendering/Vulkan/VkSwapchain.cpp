/*-------------------------------------------------------------------------
 *
 * VkSwapchain.cpp
 *	  Swapchain creation, resize/vsync/HDR recreation, and frame presentation.
 *
 * Key safety rules:
 *	  - Live HDR <-> SDR switches are applied at frame start before opening
 *		the frame command buffer (never mid-frame), via SetHdrConfig() and
 *		SyncHdrState().
 *	  - Before recreating an active swapchain we wait for the GPU to go idle.
 *		If a Wayland compositor rejects reusing oldSwapchain across a format or
 *		colorspace change, we destroy the old swapchain first and retry once
 *		with oldSwapchain = VK_NULL_HANDLE.
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef HEADLESS

#include "VkSwapchain.h"
#include "System/Log/ILog.h"

#include <SDL_vulkan.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace RecoilVk {

const char* VkSwapchain::GetPresentModeName() const
{
	switch (activePresentMode) {
		case VK_PRESENT_MODE_IMMEDIATE_KHR:    return "IMMEDIATE";
		case VK_PRESENT_MODE_MAILBOX_KHR:      return "MAILBOX";
		case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "FIFO_RELAXED";
		case VK_PRESENT_MODE_FIFO_KHR:
		default:                               return "FIFO";
	}
}

const char* VkSwapchain::GetColorSpaceName() const
{
	switch (activeColorSpace) {
		case VK_COLOR_SPACE_SRGB_NONLINEAR_KHR:        return "SRGB_NONLINEAR";
		case VK_COLOR_SPACE_HDR10_ST2084_EXT:          return "HDR10_ST2084";
		case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:  return "EXTENDED_SRGB_LINEAR";
		case VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT:  return "DISPLAY_P3_NONLINEAR";
		case VK_COLOR_SPACE_BT2020_LINEAR_EXT:         return "BT2020_LINEAR";
		default:                                       return "OTHER";
	}
}

void VkSwapchain::ApplyHdrMetadata(const VkContext& ctx)
{
	if (!active || activeHdrMode == 0u || swapchain == VK_NULL_HANDLE || !ctx.hasHdrMetadata || ctx.fn.vkSetHdrMetadataEXT == nullptr)
		return;
	VkHdrMetadataEXT meta{};
	meta.sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT;
	// Standard BT.2020 display primaries + D65 white point (CIE 1931 xy)
	meta.displayPrimaryRed   = { 0.708f, 0.292f };
	meta.displayPrimaryGreen = { 0.170f, 0.797f };
	meta.displayPrimaryBlue  = { 0.131f, 0.046f };
	meta.whitePoint          = { 0.3127f, 0.3290f };
	meta.maxLuminance              = std::clamp(hdrPeakNits, 300.0f, 4000.0f);
	meta.minLuminance              = 0.001f;
	meta.maxContentLightLevel      = meta.maxLuminance;
	meta.maxFrameAverageLightLevel = std::clamp(hdrUiNits, 80.0f, meta.maxLuminance);
	ctx.fn.vkSetHdrMetadataEXT(ctx.device, 1u, &swapchain, &meta);
}

void VkSwapchain::SetHdrConfig(const VkContext& ctx, bool enable, float peakNits, float uiNits)
{
	const float clampedPeak = std::clamp(peakNits, 300.0f, 4000.0f);
	const float clampedUi   = std::clamp(uiNits, 80.0f, std::min(1000.0f, clampedPeak));
	const bool changed = (wantHdr != enable) || (std::fabs(hdrPeakNits - clampedPeak) > 0.5f) || (std::fabs(hdrUiNits - clampedUi) > 0.5f);
	if (wantHdr != enable)
		warnedHdrFallback = false;
	wantHdr = enable;
	hdrPeakNits = clampedPeak;
	hdrUiNits = clampedUi;
	if (changed && active && activeHdrMode != 0u)
		ApplyHdrMetadata(ctx);
}

void VkSwapchain::SyncHdrState(const VkContext& ctx, uint32_t winW, uint32_t winH, int vsync)
{
	if (!active || !zeroGlMode || swapchain == VK_NULL_HANDLE || winW == 0 || winH == 0)
		return;
	if (wantHdr != configuredWantHdr)
		CreateSwapchainImages(ctx, winW, winH, vsync);
}

void VkSwapchain::DestroySwapchainImages(const VkContext& ctx)
{
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	for (VkImageView iv : swapImageViews) {
		if (iv != VK_NULL_HANDLE)
			ctx.fn.vkDestroyImageView(ctx.device, iv, nullptr);
	}
	swapImageViews.clear();
	for (VkSemaphore sem : renderFinishedSems) {
		if (sem != VK_NULL_HANDLE)
			ctx.fn.vkDestroySemaphore(ctx.device, sem, nullptr);
	}
	renderFinishedSems.clear();
	swapImages.clear();

	if (swapchain != VK_NULL_HANDLE) {
		ctx.fn.vkDestroySwapchainKHR(ctx.device, swapchain, nullptr);
		swapchain = VK_NULL_HANDLE;
	}
	swapExtent = { 0, 0 };
}

void VkSwapchain::Destroy(const VkContext& ctx)
{
	for (uint32_t i = 0; i < NUM_SLOTS; ++i) {
		if (zeroGlImgAvailSems[i] != VK_NULL_HANDLE && ctx.device != VK_NULL_HANDLE) {
			ctx.fn.vkDestroySemaphore(ctx.device, zeroGlImgAvailSems[i], nullptr);
			zeroGlImgAvailSems[i] = VK_NULL_HANDLE;
		}
	}
	DestroySwapchainImages(ctx);
	if (surface != VK_NULL_HANDLE && ctx.instance != VK_NULL_HANDLE && ctx.fn.vkDestroySurfaceKHR != nullptr) {
		ctx.fn.vkDestroySurfaceKHR(ctx.instance, surface, nullptr);
		surface = VK_NULL_HANDLE;
	}
	active = false;
	zeroGlMode = false;
}

bool VkSwapchain::CreateSwapchainImages(const VkContext& ctx, uint32_t w, uint32_t h, int vsync)
{
	if (surface == VK_NULL_HANDLE || w == 0 || h == 0)
		return false;

	VkSurfaceCapabilitiesKHR caps{};
	if (ctx.fn.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.physicalDevice, surface, &caps) != VK_SUCCESS)
		return false;

	uint32_t fmtCount = 0;
	ctx.fn.vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physicalDevice, surface, &fmtCount, nullptr);
	if (fmtCount == 0)
		return false;
	std::vector<VkSurfaceFormatKHR> formats(fmtCount);
	ctx.fn.vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physicalDevice, surface, &fmtCount, formats.data());

	if (!loggedSurfaceFormats || wantHdr != configuredWantHdr) {
		loggedSurfaceFormats = true;
		for (uint32_t fi = 0; fi < fmtCount; ++fi) {
			LOG("[VkSwapchain] Surface format[%u]: vkFormat=%d colorSpace=%d",
				fi, static_cast<int>(formats[fi].format), static_cast<int>(formats[fi].colorSpace));
		}
	}

	VkSurfaceFormatKHR chosenFmt = formats[0];
	uint32_t chosenHdrMode = 0u;

	if (wantHdr && ctx.hasSwapchainColorspace) {
		// Prefer HDR10 ST.2084 (10-bit BT.2020 PQ / FP16), else extended linear sRGB (scRGB FP16)
		static constexpr VkFormat kHdr10Order[3] = {
			VK_FORMAT_A2B10G10R10_UNORM_PACK32,
			VK_FORMAT_A2R10G10B10_UNORM_PACK32,
			VK_FORMAT_R16G16B16A16_SFLOAT,
		};
		for (VkFormat candidate : kHdr10Order) {
			for (const auto& f : formats) {
				if (f.format == candidate && f.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT) {
					chosenFmt = f;
					chosenHdrMode = 1u;
					break;
				}
			}
			if (chosenHdrMode != 0u)
				break;
		}
		if (chosenHdrMode == 0u) {
			for (const auto& f : formats) {
				if (f.format == VK_FORMAT_R16G16B16A16_SFLOAT && f.colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT) {
					chosenFmt = f;
					chosenHdrMode = 2u;
					break;
				}
			}
		}
		if (chosenHdrMode == 0u && !warnedHdrFallback) {
			warnedHdrFallback = true;
			LOG_L(L_WARNING, "[VkSwapchain] VulkanHDR enabled, but display/compositor exposes no HDR surface format; falling back to SDR");
		}
	} else if (wantHdr && !ctx.hasSwapchainColorspace && !warnedHdrFallback) {
		warnedHdrFallback = true;
		LOG_L(L_WARNING, "[VkSwapchain] VulkanHDR enabled, but VK_EXT_swapchain_colorspace unavailable; falling back to SDR");
	}

	if (chosenHdrMode == 0u) {
		// Prefer R8G8B8A8_UNORM so Zero-GL presentColorImg (R8G8B8A8_UNORM) can use direct DMA vkCmdCopyImage!
		bool foundExactRgba = false;
		for (const auto& f : formats) {
			if (f.format == VK_FORMAT_R8G8B8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
				chosenFmt = f;
				foundExactRgba = true;
				break;
			}
		}
		if (!foundExactRgba) {
			for (const auto& f : formats) {
				if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
					chosenFmt = f;
					break;
				}
			}
		}
	}

	uint32_t modeCount = 0;
	ctx.fn.vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physicalDevice, surface, &modeCount, nullptr);
	std::vector<VkPresentModeKHR> modes(modeCount);
	if (modeCount > 0)
		ctx.fn.vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physicalDevice, surface, &modeCount, modes.data());

	auto hasMode = [&](VkPresentModeKHR m) {
		return std::find(modes.begin(), modes.end(), m) != modes.end();
	};

	VkPresentModeKHR chosenMode = VK_PRESENT_MODE_FIFO_KHR;
	if (vsync == 0) {
		if (hasMode(VK_PRESENT_MODE_IMMEDIATE_KHR))
			chosenMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
		else if (hasMode(VK_PRESENT_MODE_MAILBOX_KHR))
			chosenMode = VK_PRESENT_MODE_MAILBOX_KHR;
	} else if (vsync < 0) {
		if (hasMode(VK_PRESENT_MODE_MAILBOX_KHR))
			chosenMode = VK_PRESENT_MODE_MAILBOX_KHR;
		else if (hasMode(VK_PRESENT_MODE_FIFO_RELAXED_KHR))
			chosenMode = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
	}

	VkExtent2D extent{};
	if (caps.currentExtent.width != UINT32_MAX && caps.currentExtent.width > 0 && caps.currentExtent.height > 0) {
		extent = caps.currentExtent;
	} else {
		extent.width  = std::clamp(w, caps.minImageExtent.width,  caps.maxImageExtent.width);
		extent.height = std::clamp(h, caps.minImageExtent.height, caps.maxImageExtent.height);
	}
	if (extent.width == 0 || extent.height == 0)
		return false;

	uint32_t desiredImages = std::max(caps.minImageCount + 1u, 3u);
	if (caps.maxImageCount > 0 && desiredImages > caps.maxImageCount)
		desiredImages = caps.maxImageCount;

	if (swapchain != VK_NULL_HANDLE && ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	VkSwapchainKHR oldSwapchain = swapchain;
	VkSwapchainCreateInfoKHR scCi{};
	scCi.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
	scCi.surface = surface;
	scCi.minImageCount = desiredImages;
	scCi.imageFormat = chosenFmt.format;
	scCi.imageColorSpace = chosenFmt.colorSpace;
	scCi.imageExtent = extent;
	scCi.imageArrayLayers = 1;
	scCi.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	scCi.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
	scCi.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
		? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR : caps.currentTransform;
	scCi.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
	scCi.presentMode = chosenMode;
	scCi.clipped = VK_TRUE;
	scCi.oldSwapchain = oldSwapchain;

	VkSwapchainKHR newSwapchain = VK_NULL_HANDLE;
	if (ctx.fn.vkCreateSwapchainKHR(ctx.device, &scCi, nullptr, &newSwapchain) != VK_SUCCESS) {
		if (oldSwapchain == VK_NULL_HANDLE)
			return false;
		DestroySwapchainImages(ctx);
		scCi.oldSwapchain = VK_NULL_HANDLE;
		if (ctx.fn.vkCreateSwapchainKHR(ctx.device, &scCi, nullptr, &newSwapchain) != VK_SUCCESS)
			return false;
	}

	DestroySwapchainImages(ctx);
	swapchain = newSwapchain;
	swapFormat = chosenFmt.format;
	activeColorSpace = chosenFmt.colorSpace;
	activeHdrMode = chosenHdrMode;
	configuredWantHdr = wantHdr;
	swapExtent = extent;
	activePresentMode = chosenMode;
	configuredVsync = vsync;

	uint32_t imgCount = 0;
	ctx.fn.vkGetSwapchainImagesKHR(ctx.device, swapchain, &imgCount, nullptr);
	swapImages.resize(imgCount);
	ctx.fn.vkGetSwapchainImagesKHR(ctx.device, swapchain, &imgCount, swapImages.data());

	swapImageViews.resize(imgCount, VK_NULL_HANDLE);
	for (uint32_t i = 0; i < imgCount; ++i) {
		VkImageViewCreateInfo ivCi{};
		ivCi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		ivCi.image = swapImages[i];
		ivCi.viewType = VK_IMAGE_VIEW_TYPE_2D;
		ivCi.format = swapFormat;
		ivCi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
		if (ctx.fn.vkCreateImageView(ctx.device, &ivCi, nullptr, &swapImageViews[i]) != VK_SUCCESS)
			return false;
	}

	renderFinishedSems.resize(imgCount, VK_NULL_HANDLE);
	VkSemaphoreCreateInfo semCi{};
	semCi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
	for (uint32_t i = 0; i < imgCount; ++i) {
		if (ctx.fn.vkCreateSemaphore(ctx.device, &semCi, nullptr, &renderFinishedSems[i]) != VK_SUCCESS)
			return false;
	}
	if (activeHdrMode != 0u)
		ApplyHdrMetadata(ctx);
	LOG("[VkSwapchain] Swapchain configured: %ux%u fmt=%d colorSpace=%s hdrMode=%u mode=%s",
		swapExtent.width, swapExtent.height, static_cast<int>(swapFormat), GetColorSpaceName(), activeHdrMode, GetPresentModeName());
	return true;
}

bool VkSwapchain::InitZeroGL(const VkContext& ctx, SDL_Window* vulkanWindow, uint32_t w, uint32_t h, int vsync)
{
	if (active && zeroGlMode)
		return true;
	if (!ctx.initialized || !ctx.hasSwapchain || vulkanWindow == nullptr || w == 0 || h == 0)
		return false;

	if (!SDL_Vulkan_CreateSurface(vulkanWindow, ctx.instance, &surface)) {
		LOG_L(L_ERROR, "[VkSwapchain] SDL_Vulkan_CreateSurface failed: %s", SDL_GetError());
		return false;
	}

	VkBool32 presentSupported = VK_FALSE;
	ctx.fn.vkGetPhysicalDeviceSurfaceSupportKHR(ctx.physicalDevice, ctx.graphicsFamily, surface, &presentSupported);
	if (!presentSupported) {
		LOG_L(L_ERROR, "[VkSwapchain] Graphics queue family does not support WSI presentation");
		Destroy(ctx);
		return false;
	}

	if (!CreateSwapchainImages(ctx, w, h, vsync)) {
		LOG_L(L_ERROR, "[VkSwapchain] Failed to create native Zero-GL VK_KHR_swapchain");
		Destroy(ctx);
		return false;
	}

	VkSemaphoreCreateInfo semCi{};
	semCi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
	for (uint32_t i = 0; i < NUM_SLOTS; ++i) {
		if (ctx.fn.vkCreateSemaphore(ctx.device, &semCi, nullptr, &zeroGlImgAvailSems[i]) != VK_SUCCESS) {
			Destroy(ctx);
			return false;
		}
	}

	active = true;
	zeroGlMode = true;
	LOG("[VkSwapchain] Pure Zero-OpenGL VK_KHR_swapchain active: %ux%u (%zu images, mode=%s, ZERO compat FBOs)",
		swapExtent.width, swapExtent.height, swapImages.size(), GetPresentModeName());
	return true;
}

bool VkSwapchain::AcquireZeroGL(
	const VkContext& ctx,
	uint32_t frameIdx,
	uint32_t winW,
	uint32_t winH,
	int vsync,
	uint32_t& outImgIdx,
	VkSemaphore& outImgAvailSem
)
{
	if (!active || !zeroGlMode || winW == 0 || winH == 0)
		return false;

	if (swapchain == VK_NULL_HANDLE || winW != swapExtent.width || winH != swapExtent.height || vsync != configuredVsync || wantHdr != configuredWantHdr) {
		if (!CreateSwapchainImages(ctx, winW, winH, vsync))
			return false;
	}

	outImgAvailSem = zeroGlImgAvailSems[frameIdx % NUM_SLOTS];
	VkResult res = ctx.fn.vkAcquireNextImageKHR(ctx.device, swapchain, UINT64_MAX, outImgAvailSem, VK_NULL_HANDLE, &outImgIdx);
	if (res == VK_ERROR_OUT_OF_DATE_KHR) {
		if (!CreateSwapchainImages(ctx, winW, winH, vsync))
			return false;
		res = ctx.fn.vkAcquireNextImageKHR(ctx.device, swapchain, UINT64_MAX, outImgAvailSem, VK_NULL_HANDLE, &outImgIdx);
	}
	return (res == VK_SUCCESS || res == VK_SUBOPTIMAL_KHR);
}

bool VkSwapchain::SubmitAndPresentZeroGL(
	const VkContext& ctx,
	uint32_t imgIdx,
	VkSemaphore imgAvailSem,
	VkCommandBuffer cmd,
	VkFence fence,
	uint32_t winW,
	uint32_t winH,
	int vsync
)
{
	if (!active || !zeroGlMode || swapchain == VK_NULL_HANDLE || imgIdx >= renderFinishedSems.size())
		return false;

	VkSemaphoreSubmitInfo waitSem{};
	waitSem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
	waitSem.semaphore = imgAvailSem;
	waitSem.stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

	VkCommandBufferSubmitInfo cbSub{};
	cbSub.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
	cbSub.commandBuffer = cmd;

	VkSemaphoreSubmitInfo sigSem{};
	sigSem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
	sigSem.semaphore = renderFinishedSems[imgIdx];
	sigSem.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

	VkSubmitInfo2 sub{};
	sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
	sub.waitSemaphoreInfoCount = 1;
	sub.pWaitSemaphoreInfos = &waitSem;
	sub.commandBufferInfoCount = 1;
	sub.pCommandBufferInfos = &cbSub;
	sub.signalSemaphoreInfoCount = 1;
	sub.pSignalSemaphoreInfos = &sigSem;

	if (ctx.fn.vkQueueSubmit2(ctx.graphicsQueue, 1, &sub, fence) != VK_SUCCESS)
		return false;

	VkPresentInfoKHR pi{};
	pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
	pi.waitSemaphoreCount = 1;
	pi.pWaitSemaphores = &renderFinishedSems[imgIdx];
	pi.swapchainCount = 1;
	pi.pSwapchains = &swapchain;
	pi.pImageIndices = &imgIdx;

	const VkResult presRes = ctx.fn.vkQueuePresentKHR(ctx.graphicsQueue, &pi);
	if (presRes == VK_ERROR_OUT_OF_DATE_KHR || presRes == VK_SUBOPTIMAL_KHR) {
		CreateSwapchainImages(ctx, winW, winH, vsync);
	}
	return true;
}

} // namespace RecoilVk

#endif // HEADLESS
