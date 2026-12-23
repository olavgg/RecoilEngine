/*-------------------------------------------------------------------------
 *
 * VkSwapchain.h
 *	  Native Vulkan window presentation (WSI) with SDR and HDR10 support.
 *
 * In Pure Zero-OpenGL mode, the game window is created with SDL_WINDOW_VULKAN
 * and frames are presented directly through vkQueuePresentKHR -- no OpenGL
 * context or swap-buffer bridge is involved.
 *
 * HDR modes tracked by activeHdrMode:
 *	  0 = SDR (sRGB nonlinear 8-bit)
 *	  1 = HDR10 ST.2084 (BT.2020 PQ 10-bit or FP16)
 *	  2 = Extended linear sRGB / scRGB (FP16)
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#pragma once

#include "VkContext.h"
#include "VkMemory.h"
#include "Rendering/GL/myGL.h"

#include <cstdint>
#include <span>
#include <vector>

struct SDL_Window;

namespace RecoilVk {

// True Native Vulkan 1.4 WSI Swapchain (VK_KHR_swapchain) presenting directly to the visible SDL_WINDOW_VULKAN
// window via vkQueuePresentKHR (Pure Zero-OpenGL: zero SDL_GL_SwapWindow, zero GLX, zero compat FBOs).
struct VkSwapchain {
	static constexpr uint32_t NUM_SLOTS = MAX_FRAMES_IN_FLIGHT;

	VkSurfaceKHR surface = VK_NULL_HANDLE;
	VkSwapchainKHR swapchain = VK_NULL_HANDLE;
	VkFormat swapFormat = VK_FORMAT_B8G8R8A8_UNORM;
	VkColorSpaceKHR activeColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
	uint32_t activeHdrMode = 0u; // 0=SDR, 1=HDR10_ST2084, 2=EXTENDED_SRGB_LINEAR
	VkExtent2D swapExtent{ 0, 0 };
	VkPresentModeKHR activePresentMode = VK_PRESENT_MODE_FIFO_KHR;
	int configuredVsync = -1;
	bool wantHdr = false;
	bool configuredWantHdr = false;
	float hdrPeakNits = 1000.0f;
	float hdrUiNits = 250.0f;
	bool loggedSurfaceFormats = false;
	bool warnedHdrFallback = false;

	std::vector<VkImage> swapImages;
	std::vector<VkImageView> swapImageViews;
	std::vector<VkSemaphore> renderFinishedSems;
	VkSemaphore zeroGlImgAvailSems[NUM_SLOTS]{};

	bool active = false;
	bool zeroGlMode = false;

	bool InitZeroGL(const VkContext& ctx, SDL_Window* vulkanWindow, uint32_t w, uint32_t h, int vsync);
	void Destroy(const VkContext& ctx);

	// Zero-GL single-command-buffer acquire + submit + present (ZERO OpenGL!)
	bool AcquireZeroGL(const VkContext& ctx, uint32_t frameIdx, uint32_t winW, uint32_t winH, int vsync, uint32_t& outImgIdx, VkSemaphore& outImgAvailSem);
	bool SubmitAndPresentZeroGL(const VkContext& ctx, uint32_t imgIdx, VkSemaphore imgAvailSem, std::span<const VkCommandBufferSubmitInfo> cmdBufs, VkFence fence, uint32_t winW, uint32_t winH, int vsync);

	bool IsActive() const { return active; }
	bool IsZeroGL() const { return active && zeroGlMode; }
	bool IsHdrActive() const { return active && activeHdrMode != 0u; }
	const char* GetPresentModeName() const;
	const char* GetColorSpaceName() const;
	void SetHdrConfig(const VkContext& ctx, bool enable, float peakNits, float uiNits);
	void SyncHdrState(const VkContext& ctx, uint32_t winW, uint32_t winH, int vsync);
	void ApplyHdrMetadata(const VkContext& ctx);

private:
	bool CreateSwapchainImages(const VkContext& ctx, uint32_t w, uint32_t h, int vsync);
	void DestroySwapchainImages(const VkContext& ctx);
};

} // namespace RecoilVk
