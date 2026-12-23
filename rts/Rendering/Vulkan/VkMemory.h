/*-------------------------------------------------------------------------
 *
 * VkMemory.h
 *	  Simple wrappers for GPU buffers (VkBufferObj) and images (VkImageObj).
 *
 * These helpers bundle the Vulkan handle, its backing VkDeviceMemory, its
 * default VkImageView (for images), optional CPU-mapped pointer (for host
 * visible staging/ring buffers), and optional GPU device address (for ray
 * tracing buffers). Always pair Create* with Destroy* so GPU memory is
 * released cleanly.
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#pragma once

#include "VkContext.h"
#include <cstddef>
#include <cstdint>

namespace RecoilVk {

struct VkBufferObj {
	VkBuffer buffer = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	VkDeviceSize size = 0;
	VkDeviceAddress deviceAddress = 0;
	void* mapped = nullptr;
};

struct VkImageObj {
	VkImage image = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	VkFormat format = VK_FORMAT_UNDEFINED;
	VkExtent2D extent{0, 0};
	VkDeviceSize allocSize = 0;
	uint32_t mipLevels = 1;
	uint32_t layerCount = 1;
	uint32_t depth = 1; // more than 1 for 3D textures
	bool exportable = false;
};

bool CreateBuffer(
	const VkContext& ctx,
	VkDeviceSize size,
	VkBufferUsageFlags usage,
	VkMemoryPropertyFlags memProps,
	bool persistentMap,
	VkBufferObj& outBuf
);

bool UploadBufferStaged(
	const VkContext& ctx,
	const void* data,
	VkDeviceSize size,
	VkBufferUsageFlags usage,
	VkBufferObj& outBuf
);

void DestroyBuffer(const VkContext& ctx, VkBufferObj& buf);

bool CreateImage2D(
	const VkContext& ctx,
	VkExtent2D extent,
	VkFormat format,
	VkImageUsageFlags usage,
	VkImageAspectFlags aspect,
	VkImageObj& outImg,
	bool exportOpaqueFd = false,
	uint32_t mipLevels = 1,
	bool cube = false, // six layers, viewed as a cube map
	uint32_t depth = 1 // more than 1 makes it a 3D texture
);

bool UploadTexture2D(
	const VkContext& ctx,
	const void* pixels,
	uint32_t width,
	uint32_t height,
	uint32_t bytesPerPixel,
	VkFormat format,
	VkImageObj& outImg,
	bool generateMips = false
);

struct VkMipUploadLevel {
	const void* pixels = nullptr;
	uint32_t width = 0;
	uint32_t height = 0;
};

bool UploadTexture2DMips(
	const VkContext& ctx,
	const VkMipUploadLevel* levels,
	uint32_t levelCount,
	uint32_t bytesPerPixel,
	VkFormat format,
	VkImageObj& outImg
);

void DestroyImage(const VkContext& ctx, VkImageObj& img);

bool CreateShaderModule(const VkContext& ctx, const uint32_t* spvWords, size_t wordCount, VkShaderModule& outMod);

} // namespace RecoilVk
