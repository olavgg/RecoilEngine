/*-------------------------------------------------------------------------
 *
 * VkMemory.cpp
 *	  GPU memory allocation, buffer/image creation, and cleanup helpers.
 *
 * Note on memory types:
 *	  Discrete GPUs offer fast DEVICE_LOCAL memory that the CPU cannot read
 *	  directly, plus HOST_VISIBLE memory for uploads and uniform buffers.
 *	  CreateBuffer/CreateImage2D pick the first memory type matching both the
 *	  driver's memoryTypeBits and the caller's requested flags.
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef HEADLESS

#include "VkMemory.h"
#include "System/Log/ILog.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace RecoilVk {

bool CreateBuffer(
	const VkContext& ctx,
	VkDeviceSize size,
	VkBufferUsageFlags usage,
	VkMemoryPropertyFlags memProps,
	bool persistentMap,
	VkBufferObj& outBuf
) {
	outBuf = {};
	if (size == 0)
		return false;

	VkBufferCreateInfo bufCi{};
	bufCi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bufCi.size = size;
	bufCi.usage = usage;
	bufCi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	if (ctx.fn.vkCreateBuffer(ctx.device, &bufCi, nullptr, &outBuf.buffer) != VK_SUCCESS)
		return false;

	VkMemoryRequirements memReq{};
	ctx.fn.vkGetBufferMemoryRequirements(ctx.device, outBuf.buffer, &memReq);

	// What the GPU reads every frame belongs in video memory when the CPU can write all of that (resizable BAR);
	// from system memory each fetch crosses the PCIe bus
	constexpr VkBufferUsageFlags GPU_READ_USAGE =
		VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT
		| VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
		| VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
	const bool preferVram = ctx.hasHostVisibleVram && (usage & GPU_READ_USAGE) != 0 && (memProps & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;

	// Only the CPU reads what the GPU can do nothing but copy into; without the CPU cache each such read is about a
	// hundred times slower
	const bool cpuReads = usage == VK_BUFFER_USAGE_TRANSFER_DST_BIT && (memProps & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;

	uint32_t memType = 0;
	uint32_t vramType = 0;
	if (!(cpuReads && ctx.FindMemoryType(memReq.memoryTypeBits, memProps | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, memType))
		&& !ctx.FindMemoryType(memReq.memoryTypeBits, memProps, memType)) {
		ctx.fn.vkDestroyBuffer(ctx.device, outBuf.buffer, nullptr);
		outBuf = {};
		return false;
	}

	VkMemoryAllocateFlagsInfo flagsInfo{};
	flagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
	flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

	VkMemoryAllocateInfo allocCi{};
	allocCi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	allocCi.pNext = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ? &flagsInfo : nullptr;
	allocCi.allocationSize = memReq.size;
	allocCi.memoryTypeIndex = memType;

	bool allocated = false;
	if (preferVram && ctx.FindMemoryType(memReq.memoryTypeBits, memProps | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, vramType)) {
		allocCi.memoryTypeIndex = vramType;
		allocated = (ctx.fn.vkAllocateMemory(ctx.device, &allocCi, nullptr, &outBuf.memory) == VK_SUCCESS);
		allocCi.memoryTypeIndex = memType;
	}
	if (!allocated && ctx.fn.vkAllocateMemory(ctx.device, &allocCi, nullptr, &outBuf.memory) != VK_SUCCESS) {
		ctx.fn.vkDestroyBuffer(ctx.device, outBuf.buffer, nullptr);
		outBuf = {};
		return false;
	}

	if (ctx.fn.vkBindBufferMemory(ctx.device, outBuf.buffer, outBuf.memory, 0) != VK_SUCCESS) {
		DestroyBuffer(ctx, outBuf);
		return false;
	}

	outBuf.size = size;

	if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT && ctx.fn.vkGetBufferDeviceAddress != nullptr) {
		VkBufferDeviceAddressInfo addrInfo{};
		addrInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
		addrInfo.buffer = outBuf.buffer;
		outBuf.deviceAddress = ctx.fn.vkGetBufferDeviceAddress(ctx.device, &addrInfo);
	}

	if (persistentMap) {
		if (ctx.fn.vkMapMemory(ctx.device, outBuf.memory, 0, size, 0, &outBuf.mapped) != VK_SUCCESS) {
			DestroyBuffer(ctx, outBuf);
			return false;
		}
	}

	return true;
}

bool UploadBufferStaged(
	const VkContext& ctx,
	const void* data,
	VkDeviceSize size,
	VkBufferUsageFlags usage,
	VkBufferObj& outBuf
) {
	VkBufferObj staging{};
	if (!CreateBuffer(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		true, staging))
	{
		return false;
	}
	std::memcpy(staging.mapped, data, static_cast<size_t>(size));

	if (!CreateBuffer(ctx, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, outBuf))
	{
		DestroyBuffer(ctx, staging);
		return false;
	}

	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd == VK_NULL_HANDLE) {
		DestroyBuffer(ctx, staging);
		DestroyBuffer(ctx, outBuf);
		return false;
	}

	VkBufferCopy region{};
	region.size = size;
	ctx.fn.vkCmdCopyBuffer(cmd, staging.buffer, outBuf.buffer, 1, &region);

	const bool ok = ctx.EndOneShot(cmd);
	DestroyBuffer(ctx, staging);
	if (!ok)
		DestroyBuffer(ctx, outBuf);
	return ok;
}

void DestroyBuffer(const VkContext& ctx, VkBufferObj& buf)
{
	if (ctx.device == VK_NULL_HANDLE) {
		buf = {};
		return;
	}
	if (buf.mapped != nullptr && buf.memory != VK_NULL_HANDLE)
		ctx.fn.vkUnmapMemory(ctx.device, buf.memory);
	if (buf.buffer != VK_NULL_HANDLE)
		ctx.fn.vkDestroyBuffer(ctx.device, buf.buffer, nullptr);
	if (buf.memory != VK_NULL_HANDLE)
		ctx.fn.vkFreeMemory(ctx.device, buf.memory, nullptr);
	buf = {};
}

bool CreateImage2D(
	const VkContext& ctx,
	VkExtent2D extent,
	VkFormat format,
	VkImageUsageFlags usage,
	VkImageAspectFlags aspect,
	VkImageObj& outImg,
	bool exportOpaqueFd,
	uint32_t mipLevels,
	bool cube,
	uint32_t depth
) {
	outImg = {};
	if (extent.width == 0 || extent.height == 0)
		return false;

	VkExternalMemoryImageCreateInfo extImgCi{};
	extImgCi.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
	extImgCi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

	VkImageCreateInfo imgCi{};
	imgCi.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	imgCi.pNext = exportOpaqueFd ? &extImgCi : nullptr;
	imgCi.imageType = (depth > 1u) ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
	imgCi.format = format;
	imgCi.extent = { extent.width, extent.height, depth };
	imgCi.mipLevels = mipLevels;
	imgCi.arrayLayers = cube ? 6u : 1u;
	imgCi.flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
	imgCi.samples = VK_SAMPLE_COUNT_1_BIT;
	imgCi.tiling = VK_IMAGE_TILING_OPTIMAL;
	imgCi.usage = usage;
	imgCi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	imgCi.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

	if (ctx.fn.vkCreateImage(ctx.device, &imgCi, nullptr, &outImg.image) != VK_SUCCESS)
		return false;

	VkMemoryRequirements memReq{};
	ctx.fn.vkGetImageMemoryRequirements(ctx.device, outImg.image, &memReq);

	uint32_t memType = 0;
	if (!ctx.FindMemoryType(memReq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memType)) {
		ctx.fn.vkDestroyImage(ctx.device, outImg.image, nullptr);
		outImg = {};
		return false;
	}

	VkMemoryDedicatedAllocateInfo dedCi{};
	dedCi.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
	dedCi.image = outImg.image;

	VkExportMemoryAllocateInfo expAllocCi{};
	expAllocCi.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
	expAllocCi.pNext = &dedCi;
	expAllocCi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

	VkMemoryAllocateInfo allocCi{};
	allocCi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	allocCi.pNext = exportOpaqueFd ? &expAllocCi : nullptr;
	allocCi.allocationSize = memReq.size;
	allocCi.memoryTypeIndex = memType;

	if (ctx.fn.vkAllocateMemory(ctx.device, &allocCi, nullptr, &outImg.memory) != VK_SUCCESS) {
		ctx.fn.vkDestroyImage(ctx.device, outImg.image, nullptr);
		outImg = {};
		return false;
	}

	if (ctx.fn.vkBindImageMemory(ctx.device, outImg.image, outImg.memory, 0) != VK_SUCCESS) {
		DestroyImage(ctx, outImg);
		return false;
	}

	VkImageViewCreateInfo viewCi{};
	viewCi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	viewCi.image = outImg.image;
	viewCi.viewType = cube ? VK_IMAGE_VIEW_TYPE_CUBE : ((depth > 1u) ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D);
	viewCi.format = format;
	viewCi.subresourceRange.aspectMask = aspect;
	viewCi.subresourceRange.baseMipLevel = 0;
	viewCi.subresourceRange.levelCount = mipLevels;
	viewCi.subresourceRange.baseArrayLayer = 0;
	viewCi.subresourceRange.layerCount = imgCi.arrayLayers;

	if (ctx.fn.vkCreateImageView(ctx.device, &viewCi, nullptr, &outImg.view) != VK_SUCCESS) {
		DestroyImage(ctx, outImg);
		return false;
	}

	outImg.format = format;
	outImg.extent = extent;
	outImg.allocSize = memReq.size;
	outImg.mipLevels = mipLevels;
	outImg.layerCount = imgCi.arrayLayers;
	outImg.depth = depth;
	outImg.exportable = exportOpaqueFd;
	return true;
}

bool UploadTexture2D(
	const VkContext& ctx,
	const void* pixels,
	uint32_t width,
	uint32_t height,
	uint32_t bytesPerPixel,
	VkFormat format,
	VkImageObj& outImg,
	bool generateMips
) {
	if (pixels == nullptr || width == 0 || height == 0)
		return false;

	const uint32_t mipLevels = generateMips
		? (static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(width, height))))) + 1u)
		: 1u;

	const VkDeviceSize byteSize = static_cast<VkDeviceSize>(width) * height * bytesPerPixel;

	VkBufferObj staging{};
	if (!CreateBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		true, staging))
	{
		return false;
	}
	std::memcpy(staging.mapped, pixels, static_cast<size_t>(byteSize));

	VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	if (mipLevels > 1)
		usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

	if (!CreateImage2D(ctx, { width, height }, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, outImg, false, mipLevels)) {
		DestroyBuffer(ctx, staging);
		return false;
	}

	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd == VK_NULL_HANDLE) {
		DestroyBuffer(ctx, staging);
		DestroyImage(ctx, outImg);
		return false;
	}

	ctx.TransitionImage(cmd, outImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		mipLevels, 1);

	VkBufferImageCopy region{};
	region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	region.imageSubresource.mipLevel = 0;
	region.imageSubresource.baseArrayLayer = 0;
	region.imageSubresource.layerCount = 1;
	region.imageExtent = { width, height, 1 };
	ctx.fn.vkCmdCopyBufferToImage(cmd, staging.buffer, outImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

	if (mipLevels > 1) {
		int32_t mipW = static_cast<int32_t>(width);
		int32_t mipH = static_cast<int32_t>(height);

		for (uint32_t i = 1; i < mipLevels; ++i) {
			VkImageMemoryBarrier2 b{};
			b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
			b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			b.image = outImg.image;
			b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, i - 1, 1, 0, 1 };
			VkDependencyInfo dep{};
			dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dep.imageMemoryBarrierCount = 1;
			dep.pImageMemoryBarriers = &b;
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

			const int32_t nextW = std::max(1, mipW >> 1);
			const int32_t nextH = std::max(1, mipH >> 1);
			VkImageBlit blit{};
			blit.srcOffsets[0] = { 0, 0, 0 };
			blit.srcOffsets[1] = { mipW, mipH, 1 };
			blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, i - 1, 0, 1 };
			blit.dstOffsets[0] = { 0, 0, 0 };
			blit.dstOffsets[1] = { nextW, nextH, 1 };
			blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, i, 0, 1 };
			ctx.fn.vkCmdBlitImage(cmd, outImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				outImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

			b.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
			b.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
			b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);

			mipW = nextW;
			mipH = nextH;
		}

		VkImageMemoryBarrier2 lastB{};
		lastB.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
		lastB.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		lastB.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		lastB.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		lastB.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		lastB.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		lastB.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		lastB.image = outImg.image;
		lastB.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, mipLevels - 1, 1, 0, 1 };
		VkDependencyInfo dep{};
		dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
		dep.imageMemoryBarrierCount = 1;
		dep.pImageMemoryBarriers = &lastB;
		ctx.fn.vkCmdPipelineBarrier2(cmd, &dep);
	} else {
		ctx.TransitionImage(cmd, outImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 1, 1);
	}

	const bool ok = ctx.EndOneShot(cmd);
	DestroyBuffer(ctx, staging);
	if (!ok)
		DestroyImage(ctx, outImg);
	return ok;
}

bool UploadTexture2DMips(
	const VkContext& ctx,
	const VkMipUploadLevel* levels,
	uint32_t levelCount,
	uint32_t bytesPerPixel,
	VkFormat format,
	VkImageObj& outImg
) {
	if (!levels || levelCount == 0 || levels[0].pixels == nullptr || levels[0].width == 0 || levels[0].height == 0)
		return false;

	VkDeviceSize totalBytes = 0;
	for (uint32_t i = 0; i < levelCount; ++i) {
		totalBytes += static_cast<VkDeviceSize>(levels[i].width) * levels[i].height * bytesPerPixel;
	}

	VkBufferObj staging{};
	if (!CreateBuffer(ctx, totalBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		true, staging))
	{
		return false;
	}

	std::vector<VkBufferImageCopy> copies(levelCount);
	VkDeviceSize offset = 0;
	auto* dstBytes = static_cast<uint8_t*>(staging.mapped);
	for (uint32_t i = 0; i < levelCount; ++i) {
		const VkDeviceSize lvlBytes = static_cast<VkDeviceSize>(levels[i].width) * levels[i].height * bytesPerPixel;
		std::memcpy(dstBytes + offset, levels[i].pixels, static_cast<size_t>(lvlBytes));
		VkBufferImageCopy& c = copies[i];
		c = {};
		c.bufferOffset = offset;
		c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		c.imageSubresource.mipLevel = i;
		c.imageSubresource.baseArrayLayer = 0;
		c.imageSubresource.layerCount = 1;
		c.imageExtent = { levels[i].width, levels[i].height, 1 };
		offset += lvlBytes;
	}

	const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	if (!CreateImage2D(ctx, { levels[0].width, levels[0].height }, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, outImg, false, levelCount)) {
		DestroyBuffer(ctx, staging);
		return false;
	}

	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd == VK_NULL_HANDLE) {
		DestroyBuffer(ctx, staging);
		DestroyImage(ctx, outImg);
		return false;
	}

	ctx.TransitionImage(cmd, outImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		levelCount, 1);

	ctx.fn.vkCmdCopyBufferToImage(cmd, staging.buffer, outImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		levelCount, copies.data());

	ctx.TransitionImage(cmd, outImg.image, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
		levelCount, 1);

	const bool ok = ctx.EndOneShot(cmd);
	DestroyBuffer(ctx, staging);
	if (!ok)
		DestroyImage(ctx, outImg);
	return ok;
}

void DestroyImage(const VkContext& ctx, VkImageObj& img)
{
	if (ctx.device == VK_NULL_HANDLE) {
		img = {};
		return;
	}
	if (img.view != VK_NULL_HANDLE)
		ctx.fn.vkDestroyImageView(ctx.device, img.view, nullptr);
	if (img.image != VK_NULL_HANDLE)
		ctx.fn.vkDestroyImage(ctx.device, img.image, nullptr);
	if (img.memory != VK_NULL_HANDLE)
		ctx.fn.vkFreeMemory(ctx.device, img.memory, nullptr);
	img = {};
}

bool CreateShaderModule(const VkContext& ctx, const uint32_t* spvWords, size_t wordCount, VkShaderModule& outMod)
{
	outMod = VK_NULL_HANDLE;
	VkShaderModuleCreateInfo ci{};
	ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	ci.codeSize = wordCount * sizeof(uint32_t);
	ci.pCode = spvWords;
	return (ctx.fn.vkCreateShaderModule(ctx.device, &ci, nullptr, &outMod) == VK_SUCCESS);
}

} // namespace RecoilVk

#endif // HEADLESS
