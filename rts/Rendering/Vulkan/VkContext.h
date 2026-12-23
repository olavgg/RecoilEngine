/*-------------------------------------------------------------------------
 *
 * VkContext.h
 *	  Shared Vulkan device state owned by CVkRenderer.
 *
 * Holds the instance, chosen physical GPU, logical device, graphics queue,
 * triple-buffered command pools/buffers/fences (VkFrameSlot), feature flags
 * detected at startup (mesh shaders, ray tracing, HDR colorspace, etc.), and
 * small helpers for pipeline barriers and one-shot GPU commands.
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#pragma once

#include "VkLoader.h"
#include <cstdint>
#include <string>

namespace RecoilVk {

static constexpr uint32_t MAX_FRAMES_IN_FLIGHT = 3;
static constexpr uint32_t MAX_BINDLESS_TEXTURES = 8192;

struct VkFrameSlot {
	static constexpr uint32_t MAX_CMD_BUFS = 3;

	VkCommandPool cmdPool = VK_NULL_HANDLE;
	VkCommandBuffer cmdBufs[MAX_CMD_BUFS]{};
	VkCommandBuffer cmdBuf = VK_NULL_HANDLE;                 // the one of cmdBufs that is being recorded
	VkCommandBuffer finishedCmdBufs[MAX_CMD_BUFS - 1]{}; // submitted along with it, to run before it
	uint32_t numFinishedCmdBufs = 0;
	VkFence inFlight = VK_NULL_HANDLE;
};

struct VkContext {
	VkFuncs fn;

	bool initialized = false;
	uint32_t apiVersion = 0;

	VkInstance instance = VK_NULL_HANDLE;
	VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
	VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
	VkPhysicalDeviceProperties deviceProps{};
	VkPhysicalDeviceMemoryProperties memProps{};
	VkDevice device = VK_NULL_HANDLE;

	uint32_t graphicsFamily = UINT32_MAX;
	VkQueue graphicsQueue = VK_NULL_HANDLE;

	VkCommandPool uploadPool = VK_NULL_HANDLE;
	VkFence uploadFence = VK_NULL_HANDLE;
	VkPipelineCache pipelineCache = VK_NULL_HANDLE;
	std::string pipelineCachePath;

	void LoadPipelineCache(const std::string& cachePath);
	void SavePipelineCache() const;

	VkFrameSlot frames[MAX_FRAMES_IN_FLIGHT]{};
	uint32_t frameIndex = 0;

	// Capabilities discovered at init
	bool hasExternalMemoryFd = false;
	bool hasExternalSemaphoreFd = false;
	bool hasSurface = false;
	bool hasSwapchain = false;
	bool hasSwapchainColorspace = false;
	bool hasHdrMetadata = false;
	bool hasRayQuery = false;
	bool hasAccelStruct = false;
	bool hasMeshShader = false;
	bool hasUnusedAttachments = false; // pipelines may write to attachments that a pass leaves out
	bool hasSeparateDepthStencilLayouts = false;
	bool hasTessellation = false;
	bool hasBindless = false;
	bool hasMultiDrawIndirect = false;
	bool hasGeometryShader = false;
	bool hasWideLines = false;
	bool hasFillModeNonSolid = false;
	bool hasLogicOp = false;
	bool hasShaderClipDistance = false;
	bool hasShaderDrawParameters = false;
	bool hasNvxDlssExts = false;
	bool hasAnisotropy = false;
	float maxAnisotropy = 1.0f;
	uint64_t deviceLocalVramKB = 0;
	bool hasHostVisibleVram = false; // the CPU can map all video memory

	std::string deviceName;

	bool Init(bool enableValidation = false);
	void Destroy();

	bool FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags props, uint32_t& outIndex) const;

	VkCommandBuffer BeginOneShot() const;
	bool EndOneShot(VkCommandBuffer cmd) const;

	void TransitionImage(
		VkCommandBuffer cmd,
		VkImage image,
		VkImageAspectFlags aspect,
		VkImageLayout oldLayout,
		VkImageLayout newLayout,
		VkPipelineStageFlags2 srcStage,
		VkAccessFlags2 srcAccess,
		VkPipelineStageFlags2 dstStage,
		VkAccessFlags2 dstAccess,
		uint32_t mipLevels = 1,
		uint32_t layerCount = 1
	) const;
};

} // namespace RecoilVk
