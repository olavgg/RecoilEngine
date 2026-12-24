/*-------------------------------------------------------------------------
 *
 * VkRayTracing.cpp
 *	  BLAS caching, terrain heightmap triangulation, and per-frame TLAS builds.
 *
 * Uses VK_KHR_acceleration_structure and VK_KHR_ray_query (inline ray
 * tracing from compute shaders). If the GPU lacks either extension, Init()
 * leaves supported = false and CVkRenderer seamlessly falls back to standard
 * raster shadows and lighting.
 *
 * Note on vertex attributes:
 *	  Quality Path Tracing shades bounced hits using the real unit/feature
 *	  bindless textures, so each cached BLAS also records its vertex attribute
 *	  base index (vertAttrBase) inside rtVertAttrBuf.
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef HEADLESS

#include "VkRayTracing.h"
#include "Rendering/Models/VertexData.hpp"
#include "System/Log/ILog.h"
#include "System/Transform.hpp"

#include <algorithm>
#include <cstring>

namespace RecoilVk {

static VkDeviceSize AlignUpVk(VkDeviceSize v, VkDeviceSize a)
{
	return (v + a - 1u) & ~(a - 1u);
}

bool VkRayTracing::Init(const VkContext& ctx)
{
	supported = ctx.hasAccelStruct && ctx.hasRayQuery
		&& (ctx.fn.vkCreateAccelerationStructureKHR != nullptr)
		&& (ctx.fn.vkDestroyAccelerationStructureKHR != nullptr)
		&& (ctx.fn.vkGetAccelerationStructureBuildSizesKHR != nullptr)
		&& (ctx.fn.vkCmdBuildAccelerationStructuresKHR != nullptr)
		&& (ctx.fn.vkGetAccelerationStructureDeviceAddressKHR != nullptr);

	if (!supported) {
		LOG("[VkRayTracing] Hardware RT extensions not available on this GPU; RTX features will be inactive.");
		return true;
	}

	const VkDeviceSize instBytes = static_cast<VkDeviceSize>(MAX_TLAS_INSTANCES) * sizeof(VkAccelerationStructureInstanceKHR);
	const VkDeviceSize metaBytes = static_cast<VkDeviceSize>(MAX_TLAS_INSTANCES) * sizeof(VkRTInstanceMeta);

	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		if (!CreateBuffer(ctx, instBytes,
				VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, tlasInstanceBuf[i])
		 || !CreateBuffer(ctx, metaBytes,
				VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, rtMetaBuf[i]))
		{
			Destroy(ctx);
			supported = false;
			return false;
		}
	}

	// Device-local VRAM pool of per-triangle vertex normals, positions & UVs for exact Quality PT hit shading!
	const VkDeviceSize attrBytes = static_cast<VkDeviceSize>(MAX_RT_VERT_ATTRS) * sizeof(VkRTVertAttr);
	if (!CreateBuffer(ctx, attrBytes,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, rtVertAttrBuf))
	{
		Destroy(ctx);
		supported = false;
		return false;
	}
	rtVertAttrCount = 0;

	// Pre-size per-frame TLAS objects for MAX_TLAS_INSTANCES so per-frame rebuilds allocate ZERO memory!
	VkAccelerationStructureGeometryInstancesDataKHR instData{};
	instData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
	instData.arrayOfPointers = VK_FALSE;
	instData.data.deviceAddress = tlasInstanceBuf[0].deviceAddress;

	VkAccelerationStructureGeometryKHR geom{};
	geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
	geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
	geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
	geom.geometry.instances = instData;

	VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
	buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
	buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
	buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
	buildInfo.geometryCount = 1;
	buildInfo.pGeometries = &geom;

	uint32_t maxPrims = MAX_TLAS_INSTANCES;
	VkAccelerationStructureBuildSizesInfoKHR sizes{};
	sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
	ctx.fn.vkGetAccelerationStructureBuildSizesKHR(
		ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &maxPrims, &sizes);

	const VkDeviceSize tlasBufSize = AlignUpVk(std::max<VkDeviceSize>(sizes.accelerationStructureSize, 4096), 256);
	const VkDeviceSize scratchSize = AlignUpVk(std::max<VkDeviceSize>(sizes.buildScratchSize, 65536), 256);

	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		if (!CreateBuffer(ctx, tlasBufSize,
				VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
				VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, tlasBuffer[i])
		 || !CreateBuffer(ctx, scratchSize,
				VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
				VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, tlasScratchBuf[i]))
		{
			Destroy(ctx);
			supported = false;
			return false;
		}

		VkAccelerationStructureCreateInfoKHR asCi{};
		asCi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
		asCi.buffer = tlasBuffer[i].buffer;
		asCi.size = tlasBufSize;
		asCi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

		if (ctx.fn.vkCreateAccelerationStructureKHR(ctx.device, &asCi, nullptr, &tlas[i]) != VK_SUCCESS) {
			Destroy(ctx);
			supported = false;
			return false;
		}
	}

	cpuInstances.reserve(4096);
	cpuMeta.reserve(4096);
	LOG("[VkRayTracing] Hardware RT initialized (max TLAS instances=%u, TLAS=%.1f MB)",
		MAX_TLAS_INSTANCES, static_cast<double>(tlasBufSize) / (1024.0 * 1024.0));
	return true;
}

void VkRayTracing::ResetScene(const VkContext& ctx)
{
	if (!supported || ctx.device == VK_NULL_HANDLE)
		return;
	if (ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	if (terrainBlas.handle != VK_NULL_HANDLE) {
		ctx.fn.vkDestroyAccelerationStructureKHR(ctx.device, terrainBlas.handle, nullptr);
		terrainBlas.handle = VK_NULL_HANDLE;
		terrainBlas.deviceAddress = 0;
	}
	DestroyBuffer(ctx, terrainBlas.buffer);
	DestroyBuffer(ctx, terrainVertBuf);
	DestroyBuffer(ctx, terrainIndxBuf);
	DestroyBuffer(ctx, terrainUpdateScratchBuf);
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i)
		DestroyBuffer(ctx, terrainStagingBufs[i]);
	cpuTerrainVerts.clear();
	terrainGridX = 0;
	terrainGridZ = 0;
	terrainHmWidth = 0;
	terrainHmHeight = 0;
	terrainTriCount = 0;

	for (auto& kv : modelBlases) {
		if (kv.second.handle != VK_NULL_HANDLE)
			ctx.fn.vkDestroyAccelerationStructureKHR(ctx.device, kv.second.handle, nullptr);
		DestroyBuffer(ctx, kv.second.buffer);
		DestroyBuffer(ctx, kv.second.bakedVertBuf);
	}
	modelBlases.clear();
	for (auto& kv : modelPieceBlases) {
		for (auto& pb : kv.second) {
			if (pb.blas.handle != VK_NULL_HANDLE)
				ctx.fn.vkDestroyAccelerationStructureKHR(ctx.device, pb.blas.handle, nullptr);
			DestroyBuffer(ctx, pb.blas.buffer);
			DestroyBuffer(ctx, pb.blas.bakedVertBuf);
		}
	}
	modelPieceBlases.clear();
	rtVertAttrCount = 0;
	cachedModelVertCount = 0;
	cachedModelIndxCount = 0;
	tlasBuilt = false;
}

void VkRayTracing::Destroy(const VkContext& ctx)
{
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	ResetScene(ctx);

	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		if (tlas[i] != VK_NULL_HANDLE && ctx.fn.vkDestroyAccelerationStructureKHR != nullptr) {
			ctx.fn.vkDestroyAccelerationStructureKHR(ctx.device, tlas[i], nullptr);
			tlas[i] = VK_NULL_HANDLE;
		}
		DestroyBuffer(ctx, tlasBuffer[i]);
		DestroyBuffer(ctx, tlasScratchBuf[i]);
		DestroyBuffer(ctx, tlasInstanceBuf[i]);
		DestroyBuffer(ctx, rtMetaBuf[i]);
	}
	DestroyBuffer(ctx, rtVertAttrBuf);
	rtVertAttrCount = 0;
	DestroyBuffer(ctx, blasScratchBuf);
	blasScratchSize = 0;
	supported = false;
}

bool VkRayTracing::EnsureBlasScratch(const VkContext& ctx, VkDeviceSize requiredSize)
{
	const VkDeviceSize aligned = AlignUpVk(std::max<VkDeviceSize>(requiredSize, 256u * 1024u), 256);
	if (blasScratchBuf.buffer != VK_NULL_HANDLE && blasScratchSize >= aligned)
		return true;
	DestroyBuffer(ctx, blasScratchBuf);
	blasScratchSize = 0;
	if (!CreateBuffer(ctx, aligned,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, blasScratchBuf))
		return false;
	blasScratchSize = aligned;
	return true;
}

uint32_t VkRayTracing::AppendVertAttrs(const VkContext& ctx, const std::vector<VkRTVertAttr>& attrs)
{
	const uint32_t count = static_cast<uint32_t>(attrs.size());
	if (count == 0 || rtVertAttrBuf.buffer == VK_NULL_HANDLE || rtVertAttrCount + count > MAX_RT_VERT_ATTRS)
		return 0u;

	const uint32_t base = rtVertAttrCount;
	const VkDeviceSize byteSize = static_cast<VkDeviceSize>(count) * sizeof(VkRTVertAttr);
	const VkDeviceSize dstOffset = static_cast<VkDeviceSize>(base) * sizeof(VkRTVertAttr);

	VkBufferObj staging{};
	if (!CreateBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, staging))
		return 0u;

	std::memcpy(staging.mapped, attrs.data(), static_cast<size_t>(byteSize));
	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd == VK_NULL_HANDLE) {
		DestroyBuffer(ctx, staging);
		return 0u;
	}
	VkBufferCopy region{ 0, dstOffset, byteSize };
	ctx.fn.vkCmdCopyBuffer(cmd, staging.buffer, rtVertAttrBuf.buffer, 1, &region);
	const bool ok = ctx.EndOneShot(cmd);
	DestroyBuffer(ctx, staging);
	if (!ok)
		return 0u;

	rtVertAttrCount += count;
	return base;
}

bool VkRayTracing::BuildTerrainBlas(
	const VkContext& ctx,
	const float* heightMap,
	int hmWidth,
	int hmHeight,
	float squareSize
)
{
	if (!supported || !heightMap || hmWidth < 2 || hmHeight < 2)
		return false;

	// High-res terrain BLAS up to 512x512 quads so cliffs match rasterized terrain closely (zero self-hits!)
	const uint32_t maxCells = 512u;
	const uint32_t stepX = std::max(1u, static_cast<uint32_t>(hmWidth - 1) / maxCells);
	const uint32_t stepZ = std::max(1u, static_cast<uint32_t>(hmHeight - 1) / maxCells);
	const uint32_t gx = (static_cast<uint32_t>(hmWidth - 1) + stepX - 1u) / stepX + 1u;
	const uint32_t gz = (static_cast<uint32_t>(hmHeight - 1) + stepZ - 1u) / stepZ + 1u;

	std::vector<float> verts;
	verts.reserve(static_cast<size_t>(gx) * gz * 3u);
	for (uint32_t z = 0; z < gz; ++z) {
		const int hz = std::min(hmHeight - 1, static_cast<int>(z * stepZ));
		for (uint32_t x = 0; x < gx; ++x) {
			const int hx = std::min(hmWidth - 1, static_cast<int>(x * stepX));
			verts.push_back(static_cast<float>(hx) * squareSize);
			verts.push_back(heightMap[hz * hmWidth + hx]);
			verts.push_back(static_cast<float>(hz) * squareSize);
		}
	}

	const uint32_t quadCount = (gx - 1u) * (gz - 1u);
	std::vector<uint32_t> indices;
	indices.reserve(static_cast<size_t>(quadCount) * 6u);
	for (uint32_t z = 0; z < gz - 1u; ++z) {
		for (uint32_t x = 0; x < gx - 1u; ++x) {
			const uint32_t i0 = z * gx + x;
			const uint32_t i1 = i0 + 1u;
			const uint32_t i2 = i0 + gx;
			const uint32_t i3 = i2 + 1u;
			indices.push_back(i0); indices.push_back(i2); indices.push_back(i1);
			indices.push_back(i1); indices.push_back(i2); indices.push_back(i3);
		}
	}

	if (terrainBlas.handle != VK_NULL_HANDLE) {
		ctx.fn.vkDeviceWaitIdle(ctx.device);
		ctx.fn.vkDestroyAccelerationStructureKHR(ctx.device, terrainBlas.handle, nullptr);
		terrainBlas.handle = VK_NULL_HANDLE;
		terrainBlas.deviceAddress = 0;
	}
	DestroyBuffer(ctx, terrainBlas.buffer);
	DestroyBuffer(ctx, terrainVertBuf);
	DestroyBuffer(ctx, terrainIndxBuf);
	DestroyBuffer(ctx, terrainUpdateScratchBuf);
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i)
		DestroyBuffer(ctx, terrainStagingBufs[i]);

	const VkBufferUsageFlags rtGeoUsage =
		VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
		| VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
		| VK_BUFFER_USAGE_TRANSFER_DST_BIT;

	if (!UploadBufferStaged(ctx, verts.data(), verts.size() * sizeof(float), rtGeoUsage, terrainVertBuf)
	 || !UploadBufferStaged(ctx, indices.data(), indices.size() * sizeof(uint32_t), rtGeoUsage, terrainIndxBuf))
		return false;

	const uint32_t triCount = static_cast<uint32_t>(indices.size() / 3u);

	VkAccelerationStructureGeometryTrianglesDataKHR tris{};
	tris.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
	tris.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
	tris.vertexData.deviceAddress = terrainVertBuf.deviceAddress;
	tris.vertexStride = sizeof(float) * 3u;
	tris.maxVertex = (gx * gz) - 1u;
	tris.indexType = VK_INDEX_TYPE_UINT32;
	tris.indexData.deviceAddress = terrainIndxBuf.deviceAddress;

	VkAccelerationStructureGeometryKHR geom{};
	geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
	geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
	geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
	geom.geometry.triangles = tris;

	VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
	buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
	buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
	buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
		| VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
	buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	buildInfo.geometryCount = 1;
	buildInfo.pGeometries = &geom;

	VkAccelerationStructureBuildSizesInfoKHR sizes{};
	sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
	ctx.fn.vkGetAccelerationStructureBuildSizesKHR(
		ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &triCount, &sizes);

	if (!EnsureBlasScratch(ctx, sizes.buildScratchSize))
		return false;

	const VkDeviceSize updScratchSize = AlignUpVk(std::max<VkDeviceSize>(sizes.updateScratchSize, 256u * 1024u), 256);
	if (!CreateBuffer(ctx, updScratchSize,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, terrainUpdateScratchBuf))
		return false;

	const VkDeviceSize blasSize = AlignUpVk(sizes.accelerationStructureSize, 256);
	if (!CreateBuffer(ctx, blasSize,
			VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, terrainBlas.buffer))
		return false;

	VkAccelerationStructureCreateInfoKHR asCi{};
	asCi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
	asCi.buffer = terrainBlas.buffer.buffer;
	asCi.size = blasSize;
	asCi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
	if (ctx.fn.vkCreateAccelerationStructureKHR(ctx.device, &asCi, nullptr, &terrainBlas.handle) != VK_SUCCESS)
		return false;

	buildInfo.dstAccelerationStructure = terrainBlas.handle;
	buildInfo.scratchData.deviceAddress = blasScratchBuf.deviceAddress;

	VkAccelerationStructureBuildRangeInfoKHR range{};
	range.primitiveCount = triCount;
	const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd == VK_NULL_HANDLE)
		return false;
	ctx.fn.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);
	if (!ctx.EndOneShot(cmd))
		return false;

	VkAccelerationStructureDeviceAddressInfoKHR addrInfo{};
	addrInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
	addrInfo.accelerationStructure = terrainBlas.handle;
	terrainBlas.deviceAddress = ctx.fn.vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &addrInfo);
	cpuTerrainVerts = std::move(verts);
	terrainGridX = gx;
	terrainGridZ = gz;
	terrainStepX = stepX;
	terrainStepZ = stepZ;
	terrainHmWidth = hmWidth;
	terrainHmHeight = hmHeight;
	terrainTriCount = triCount;
	LOG("[VkRayTracing] Terrain BLAS built (%ux%u grid, %u tris, in-place refit enabled)", gx, gz, triCount);
	return (terrainBlas.deviceAddress != 0);
}

bool VkRayTracing::RecordUpdateTerrainBlas(
	const VkContext& ctx,
	VkCommandBuffer cmd,
	uint32_t frameIdx,
	const float* heightMap,
	int hmWidth,
	int hmHeight,
	bool hasDirtyRect,
	int x1,
	int z1,
	int x2,
	int z2
)
{
	if (!supported || cmd == VK_NULL_HANDLE || heightMap == nullptr
	 || terrainBlas.handle == VK_NULL_HANDLE || terrainVertBuf.buffer == VK_NULL_HANDLE
	 || terrainIndxBuf.buffer == VK_NULL_HANDLE || terrainUpdateScratchBuf.buffer == VK_NULL_HANDLE
	 || terrainGridX < 2u || terrainGridZ < 2u || terrainTriCount == 0u
	 || hmWidth != terrainHmWidth || hmHeight != terrainHmHeight
	 || cpuTerrainVerts.size() != static_cast<size_t>(terrainGridX) * terrainGridZ * 3u)
		return false;

	const uint32_t fi = frameIdx % MAX_FRAMES_IN_FLIGHT;
	const VkDeviceSize fullVertBytes = static_cast<VkDeviceSize>(cpuTerrainVerts.size()) * sizeof(float);
	if (terrainStagingBufs[fi].buffer == VK_NULL_HANDLE || terrainStagingBufs[fi].size < fullVertBytes) {
		DestroyBuffer(ctx, terrainStagingBufs[fi]);
		if (!CreateBuffer(ctx, fullVertBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, terrainStagingBufs[fi]))
			return false;
	}

	uint32_t gx0 = 0u, gx1 = terrainGridX - 1u;
	uint32_t gz0 = 0u, gz1 = terrainGridZ - 1u;
	if (hasDirtyRect) {
		const int cx1 = std::clamp(x1, 0, hmWidth - 1);
		const int cz1 = std::clamp(z1, 0, hmHeight - 1);
		const int cx2 = std::clamp(x2, cx1, hmWidth - 1);
		const int cz2 = std::clamp(z2, cz1, hmHeight - 1);
		gx0 = static_cast<uint32_t>(cx1) / terrainStepX;
		gz0 = static_cast<uint32_t>(cz1) / terrainStepZ;
		gx1 = std::min(terrainGridX - 1u, (static_cast<uint32_t>(cx2) + terrainStepX - 1u) / terrainStepX);
		gz1 = std::min(terrainGridZ - 1u, (static_cast<uint32_t>(cz2) + terrainStepZ - 1u) / terrainStepZ);
	}

	for (uint32_t z = gz0; z <= gz1; ++z) {
		const int hz = std::min(hmHeight - 1, static_cast<int>(z * terrainStepZ));
		const float* hmRow = heightMap + static_cast<size_t>(hz) * static_cast<size_t>(hmWidth);
		float* vRow = cpuTerrainVerts.data() + static_cast<size_t>(z) * terrainGridX * 3u;
		for (uint32_t x = gx0; x <= gx1; ++x) {
			const int hx = std::min(hmWidth - 1, static_cast<int>(x * terrainStepX));
			vRow[x * 3u + 1u] = hmRow[hx];
		}
	}

	const VkDeviceSize rowBytes = static_cast<VkDeviceSize>(terrainGridX) * 3u * sizeof(float);
	const VkDeviceSize dstByteOff = static_cast<VkDeviceSize>(gz0) * rowBytes;
	const VkDeviceSize copyBytes = static_cast<VkDeviceSize>(gz1 - gz0 + 1u) * rowBytes;
	std::memcpy(terrainStagingBufs[fi].mapped,
		reinterpret_cast<const uint8_t*>(cpuTerrainVerts.data()) + dstByteOff,
		static_cast<size_t>(copyBytes));

	// Wait for prior frame's RT reads of terrainVertBuf / terrainBlas before mutating in place
	VkMemoryBarrier2 preCopy{};
	preCopy.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
	preCopy.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
	preCopy.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT;
	preCopy.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	preCopy.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	VkDependencyInfo depPre{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	depPre.memoryBarrierCount = 1u;
	depPre.pMemoryBarriers = &preCopy;
	ctx.fn.vkCmdPipelineBarrier2(cmd, &depPre);

	VkBufferCopy copyReg{ 0u, dstByteOff, copyBytes };
	ctx.fn.vkCmdCopyBuffer(cmd, terrainStagingBufs[fi].buffer, terrainVertBuf.buffer, 1u, &copyReg);

	VkMemoryBarrier2 copyToAs{};
	copyToAs.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
	copyToAs.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	copyToAs.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	copyToAs.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
	copyToAs.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
	VkDependencyInfo depBuild{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	depBuild.memoryBarrierCount = 1u;
	depBuild.pMemoryBarriers = &copyToAs;
	ctx.fn.vkCmdPipelineBarrier2(cmd, &depBuild);

	VkAccelerationStructureGeometryTrianglesDataKHR tris{};
	tris.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
	tris.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
	tris.vertexData.deviceAddress = terrainVertBuf.deviceAddress;
	tris.vertexStride = sizeof(float) * 3u;
	tris.maxVertex = (terrainGridX * terrainGridZ) - 1u;
	tris.indexType = VK_INDEX_TYPE_UINT32;
	tris.indexData.deviceAddress = terrainIndxBuf.deviceAddress;

	VkAccelerationStructureGeometryKHR geom{};
	geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
	geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
	geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
	geom.geometry.triangles = tris;

	VkAccelerationStructureBuildGeometryInfoKHR updInfo{};
	updInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
	updInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
	updInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
		| VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
	updInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
	updInfo.srcAccelerationStructure = terrainBlas.handle;
	updInfo.dstAccelerationStructure = terrainBlas.handle;
	updInfo.geometryCount = 1u;
	updInfo.pGeometries = &geom;
	updInfo.scratchData.deviceAddress = terrainUpdateScratchBuf.deviceAddress;

	VkAccelerationStructureBuildRangeInfoKHR range{};
	range.primitiveCount = terrainTriCount;
	const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
	ctx.fn.vkCmdBuildAccelerationStructuresKHR(cmd, 1u, &updInfo, &pRange);

	VkMemoryBarrier2 blasToTlas{};
	blasToTlas.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
	blasToTlas.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
	blasToTlas.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
	blasToTlas.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	blasToTlas.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
	VkDependencyInfo depPost{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	depPost.memoryBarrierCount = 1u;
	depPost.pMemoryBarriers = &blasToTlas;
	ctx.fn.vkCmdPipelineBarrier2(cmd, &depPost);

	return true;
}

VkDeviceAddress VkRayTracing::GetOrBuildModelBlas(
	const VkContext& ctx,
	const void* cpuVertsRaw,
	uint32_t totalVertCount,
	const uint32_t* cpuIndcs,
	uint32_t totalIndxCount,
	const void* cpuTransformsRaw,
	size_t totalTransforms,
	size_t bposeOffset,
	uint32_t indxStart,
	uint32_t indxCount,
	uint32_t* outVertAttrBase
)
{
	if (!supported || !cpuVertsRaw || !cpuIndcs || indxCount < 3u || totalVertCount == 0
	 || indxStart + indxCount > totalIndxCount)
		return 0;

	const uint64_t key = (static_cast<uint64_t>(indxStart) << 32) | static_cast<uint64_t>(indxCount);
	auto it = modelBlases.find(key);
	if (it != modelBlases.end()) {
		if (outVertAttrBase)
			*outVertAttrBase = it->second.vertAttrBase;
		return it->second.deviceAddress;
	}

	const uint32_t triCount = indxCount / 3u;
	if (triCount == 0)
		return 0;

	// Bake bind-pose piece transforms into triangle vertices + normals/UVs for exact Quality PT hit shading!
	const auto* verts = static_cast<const SVertexData*>(cpuVertsRaw);
	const auto* transforms = static_cast<const Transform*>(cpuTransformsRaw);
	std::vector<float> bakedPos;
	bakedPos.resize(static_cast<size_t>(indxCount) * 3u);
	std::vector<VkRTVertAttr> bakedAttrs;
	bakedAttrs.resize(indxCount);

	for (uint32_t k = 0; k < indxCount; ++k) {
		const uint32_t vi = cpuIndcs[indxStart + k];
		if (vi >= totalVertCount) {
			bakedPos[k * 3u + 0u] = 0.0f;
			bakedPos[k * 3u + 1u] = 0.0f;
			bakedPos[k * 3u + 2u] = 0.0f;
			bakedAttrs[k] = { { 0.0f, 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
			continue;
		}
		const SVertexData& vd = verts[vi];
		float3 p = vd.pos;
		float3 n = vd.normal;
		if (transforms != nullptr) {
			const uint32_t bID0 = static_cast<uint32_t>(vd.boneIDsLow[0]) + (static_cast<uint32_t>(vd.boneIDsHigh[0]) << 8u);
			const size_t tIdx = bposeOffset + static_cast<size_t>(bID0);
			if (tIdx < totalTransforms) {
				const Transform& tx = transforms[tIdx];
				if (tx.s > 0.0f) {
					p = tx * p;
					n = tx.r.Rotate(n);
				}
			}
		}
		bakedPos[k * 3u + 0u] = p.x;
		bakedPos[k * 3u + 1u] = p.y;
		bakedPos[k * 3u + 2u] = p.z;
		bakedAttrs[k].nrmU[0] = n.x;
		bakedAttrs[k].nrmU[1] = n.y;
		bakedAttrs[k].nrmU[2] = n.z;
		bakedAttrs[k].nrmU[3] = vd.texCoords[0].x;
		bakedAttrs[k].posV[0] = p.x;
		bakedAttrs[k].posV[1] = p.y;
		bakedAttrs[k].posV[2] = p.z;
		bakedAttrs[k].posV[3] = vd.texCoords[0].y;
	}

	VkBlasEntry entry{};
	const VkBufferUsageFlags rtGeoUsage =
		VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	if (!UploadBufferStaged(ctx, bakedPos.data(), bakedPos.size() * sizeof(float), rtGeoUsage, entry.bakedVertBuf))
		return 0;

	VkAccelerationStructureGeometryTrianglesDataKHR tris{};
	tris.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
	tris.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
	tris.vertexData.deviceAddress = entry.bakedVertBuf.deviceAddress;
	tris.vertexStride = sizeof(float) * 3u;
	tris.maxVertex = indxCount - 1u;
	tris.indexType = VK_INDEX_TYPE_NONE_KHR;

	VkAccelerationStructureGeometryKHR geom{};
	geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
	geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
	geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
	geom.geometry.triangles = tris;

	VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
	buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
	buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
	buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
	buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	buildInfo.geometryCount = 1;
	buildInfo.pGeometries = &geom;

	VkAccelerationStructureBuildSizesInfoKHR sizes{};
	sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
	ctx.fn.vkGetAccelerationStructureBuildSizesKHR(
		ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &triCount, &sizes);

	if (!EnsureBlasScratch(ctx, sizes.buildScratchSize)) {
		DestroyBuffer(ctx, entry.bakedVertBuf);
		return 0;
	}

	const VkDeviceSize blasSize = AlignUpVk(std::max<VkDeviceSize>(sizes.accelerationStructureSize, 256), 256);
	if (!CreateBuffer(ctx, blasSize,
			VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
			VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, entry.buffer)) {
		DestroyBuffer(ctx, entry.bakedVertBuf);
		return 0;
	}

	VkAccelerationStructureCreateInfoKHR asCi{};
	asCi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
	asCi.buffer = entry.buffer.buffer;
	asCi.size = blasSize;
	asCi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
	if (ctx.fn.vkCreateAccelerationStructureKHR(ctx.device, &asCi, nullptr, &entry.handle) != VK_SUCCESS) {
		DestroyBuffer(ctx, entry.buffer);
		DestroyBuffer(ctx, entry.bakedVertBuf);
		return 0;
	}

	buildInfo.dstAccelerationStructure = entry.handle;
	buildInfo.scratchData.deviceAddress = blasScratchBuf.deviceAddress;

	VkAccelerationStructureBuildRangeInfoKHR range{};
	range.primitiveCount = triCount;
	const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

	VkCommandBuffer cmd = ctx.BeginOneShot();
	if (cmd == VK_NULL_HANDLE) {
		ctx.fn.vkDestroyAccelerationStructureKHR(ctx.device, entry.handle, nullptr);
		DestroyBuffer(ctx, entry.buffer);
		DestroyBuffer(ctx, entry.bakedVertBuf);
		return 0;
	}
	ctx.fn.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);
	if (!ctx.EndOneShot(cmd)) {
		ctx.fn.vkDestroyAccelerationStructureKHR(ctx.device, entry.handle, nullptr);
		DestroyBuffer(ctx, entry.buffer);
		DestroyBuffer(ctx, entry.bakedVertBuf);
		return 0;
	}

	VkAccelerationStructureDeviceAddressInfoKHR addrInfo{};
	addrInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
	addrInfo.accelerationStructure = entry.handle;
	entry.deviceAddress = ctx.fn.vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &addrInfo);
	entry.vertAttrBase = AppendVertAttrs(ctx, bakedAttrs);
	if (outVertAttrBase)
		*outVertAttrBase = entry.vertAttrBase;

	modelBlases.emplace(key, entry);
	return entry.deviceAddress;
}

const std::vector<VkPieceBlas>* VkRayTracing::GetOrBuildModelPieceBlases(
	const VkContext& ctx,
	const void* cpuVertsRaw,
	uint32_t totalVertCount,
	const uint32_t* cpuIndcs,
	uint32_t totalIndxCount,
	uint32_t indxStart,
	uint32_t indxCount
)
{
	if (!supported || !cpuVertsRaw || !cpuIndcs || indxCount < 3u || totalVertCount == 0
	 || indxStart + indxCount > totalIndxCount)
		return nullptr;

	const uint64_t key = (static_cast<uint64_t>(indxStart) << 32) | static_cast<uint64_t>(indxCount);
	auto it = modelPieceBlases.find(key);
	if (it != modelPieceBlases.end())
		return &it->second;

	const auto* verts = static_cast<const SVertexData*>(cpuVertsRaw);
	const uint32_t triCountTotal = indxCount / 3u;
	if (triCountTotal == 0)
		return nullptr;

	// Bucket triangles by primary piece index in raw piece-local space (zero per-frame BLAS rebuilds!)
	struct PieceGeoData {
		std::vector<float> pos;
		std::vector<VkRTVertAttr> attrs;
	};
	std::unordered_map<uint32_t, PieceGeoData> pieceVerts;
	for (uint32_t t = 0; t < triCountTotal; ++t) {
		const uint32_t i0 = cpuIndcs[indxStart + t * 3u + 0u];
		const uint32_t i1 = cpuIndcs[indxStart + t * 3u + 1u];
		const uint32_t i2 = cpuIndcs[indxStart + t * 3u + 2u];
		if (i0 >= totalVertCount || i1 >= totalVertCount || i2 >= totalVertCount)
			continue;
		const SVertexData& v0 = verts[i0];
		const SVertexData& v1 = verts[i1];
		const SVertexData& v2 = verts[i2];
		const uint32_t pieceIdx = static_cast<uint32_t>(v0.boneIDsLow[0]) + (static_cast<uint32_t>(v0.boneIDsHigh[0]) << 8u);
		auto& dst = pieceVerts[pieceIdx];
		dst.pos.push_back(v0.pos.x); dst.pos.push_back(v0.pos.y); dst.pos.push_back(v0.pos.z);
		dst.pos.push_back(v1.pos.x); dst.pos.push_back(v1.pos.y); dst.pos.push_back(v1.pos.z);
		dst.pos.push_back(v2.pos.x); dst.pos.push_back(v2.pos.y); dst.pos.push_back(v2.pos.z);
		dst.attrs.push_back({ { v0.normal.x, v0.normal.y, v0.normal.z, v0.texCoords[0].x }, { v0.pos.x, v0.pos.y, v0.pos.z, v0.texCoords[0].y } });
		dst.attrs.push_back({ { v1.normal.x, v1.normal.y, v1.normal.z, v1.texCoords[0].x }, { v1.pos.x, v1.pos.y, v1.pos.z, v1.texCoords[0].y } });
		dst.attrs.push_back({ { v2.normal.x, v2.normal.y, v2.normal.z, v2.texCoords[0].x }, { v2.pos.x, v2.pos.y, v2.pos.z, v2.texCoords[0].y } });
	}

	std::vector<VkPieceBlas> built;
	built.reserve(pieceVerts.size());

	const VkBufferUsageFlags rtGeoUsage =
		VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

	for (auto& kv : pieceVerts) {
		const uint32_t pIdx = kv.first;
		const std::vector<float>& posData = kv.second.pos;
		const uint32_t vCount = static_cast<uint32_t>(posData.size() / 3u);
		const uint32_t tCount = vCount / 3u;
		if (tCount == 0)
			continue;

		VkBlasEntry entry{};
		if (!UploadBufferStaged(ctx, posData.data(), posData.size() * sizeof(float), rtGeoUsage, entry.bakedVertBuf))
			continue;

		VkAccelerationStructureGeometryTrianglesDataKHR tris{};
		tris.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
		tris.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
		tris.vertexData.deviceAddress = entry.bakedVertBuf.deviceAddress;
		tris.vertexStride = sizeof(float) * 3u;
		tris.maxVertex = vCount - 1u;
		tris.indexType = VK_INDEX_TYPE_NONE_KHR;

		VkAccelerationStructureGeometryKHR geom{};
		geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
		geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
		geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
		geom.geometry.triangles = tris;

		VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
		buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
		buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
		buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
		buildInfo.geometryCount = 1;
		buildInfo.pGeometries = &geom;

		VkAccelerationStructureBuildSizesInfoKHR sizes{};
		sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
		ctx.fn.vkGetAccelerationStructureBuildSizesKHR(
			ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &tCount, &sizes);

		if (!EnsureBlasScratch(ctx, sizes.buildScratchSize)) {
			DestroyBuffer(ctx, entry.bakedVertBuf);
			continue;
		}

		const VkDeviceSize blasSize = AlignUpVk(std::max<VkDeviceSize>(sizes.accelerationStructureSize, 256), 256);
		if (!CreateBuffer(ctx, blasSize,
				VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
				VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, entry.buffer)) {
			DestroyBuffer(ctx, entry.bakedVertBuf);
			continue;
		}

		VkAccelerationStructureCreateInfoKHR asCi{};
		asCi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
		asCi.buffer = entry.buffer.buffer;
		asCi.size = blasSize;
		asCi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		if (ctx.fn.vkCreateAccelerationStructureKHR(ctx.device, &asCi, nullptr, &entry.handle) != VK_SUCCESS) {
			DestroyBuffer(ctx, entry.buffer);
			DestroyBuffer(ctx, entry.bakedVertBuf);
			continue;
		}

		buildInfo.dstAccelerationStructure = entry.handle;
		buildInfo.scratchData.deviceAddress = blasScratchBuf.deviceAddress;

		VkAccelerationStructureBuildRangeInfoKHR range{};
		range.primitiveCount = tCount;
		const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

		VkCommandBuffer cmd = ctx.BeginOneShot();
		if (cmd == VK_NULL_HANDLE) {
			ctx.fn.vkDestroyAccelerationStructureKHR(ctx.device, entry.handle, nullptr);
			DestroyBuffer(ctx, entry.buffer);
			DestroyBuffer(ctx, entry.bakedVertBuf);
			continue;
		}
		ctx.fn.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);
		if (!ctx.EndOneShot(cmd)) {
			ctx.fn.vkDestroyAccelerationStructureKHR(ctx.device, entry.handle, nullptr);
			DestroyBuffer(ctx, entry.buffer);
			DestroyBuffer(ctx, entry.bakedVertBuf);
			continue;
		}

		VkAccelerationStructureDeviceAddressInfoKHR addrInfo{};
		addrInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
		addrInfo.accelerationStructure = entry.handle;
		entry.deviceAddress = ctx.fn.vkGetAccelerationStructureDeviceAddressKHR(ctx.device, &addrInfo);
		entry.vertAttrBase = AppendVertAttrs(ctx, kv.second.attrs);

		built.push_back({ pIdx, entry });
	}

	auto res = modelPieceBlases.emplace(key, std::move(built));
	return &res.first->second;
}

void VkRayTracing::BeginFrameInstances(float terrainR, float terrainG, float terrainB)
{
	cpuInstances.clear();
	cpuMeta.clear();

	if (!supported || terrainBlas.deviceAddress == 0)
		return;

	VkAccelerationStructureInstanceKHR inst{};
	inst.transform.matrix[0][0] = 1.0f;
	inst.transform.matrix[1][1] = 1.0f;
	inst.transform.matrix[2][2] = 1.0f;
	inst.instanceCustomIndex = 0;
	inst.mask = 0xFF;
	inst.instanceShaderBindingTableRecordOffset = 0;
	// Terrain uses front-face culling (upward +Y winding) so rays starting slightly below a cliff NEVER self-trap!
	inst.flags = 0;
	inst.accelerationStructureReference = terrainBlas.deviceAddress;
	cpuInstances.push_back(inst);

	VkRTInstanceMeta meta{};
	meta.albedo[0] = terrainR;
	meta.albedo[1] = terrainG;
	meta.albedo[2] = terrainB;
	meta.albedo[3] = 0.0f;
	meta.matParams[0] = 0.85f; // roughness
	meta.matParams[1] = 0.0f;  // metallic
	meta.matParams[2] = 1.0f;  // isTerrain
	meta.texInfo[0] = terrainStepX;
	meta.texInfo[1] = terrainStepZ;
	cpuMeta.push_back(meta);
}

void VkRayTracing::AddInstance(
	VkDeviceAddress blasAddr,
	const float matrix3x4[12],
	const float albedo[4],
	float roughness,
	float metallic,
	uint32_t tex1Slot,
	uint32_t tex2Slot,
	uint32_t vertAttrBase,
	uint32_t normalTexSlot,
	bool cutout,
	uint32_t owner,
	uint8_t mask
)
{
	if (!supported || blasAddr == 0 || cpuInstances.size() >= MAX_TLAS_INSTANCES)
		return;

	const uint32_t idx = static_cast<uint32_t>(cpuInstances.size());

	VkAccelerationStructureInstanceKHR inst{};
	std::memcpy(&inst.transform.matrix[0][0], matrix3x4, sizeof(float) * 12u);
	inst.instanceCustomIndex = idx & 0xFFFFFFu;
	inst.mask = mask;
	inst.instanceShaderBindingTableRecordOffset = 0;
	// Disable back-face culling on model/piece instances so thin wind turbine blades & CW-wound S3O turrets cast complete RT shadows!
	inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
	if (cutout)
		inst.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR; // see vk_sun_ray.glsl
	inst.accelerationStructureReference = blasAddr;
	cpuInstances.push_back(inst);

	VkRTInstanceMeta meta{};
	std::memcpy(meta.albedo, albedo, sizeof(float) * 4u);
	meta.matParams[0] = roughness;
	meta.matParams[1] = metallic;
	meta.matParams[2] = 0.0f;
	meta.matParams[3] = static_cast<float>(owner);
	meta.texInfo[0] = tex1Slot;
	meta.texInfo[1] = tex2Slot;
	meta.texInfo[2] = vertAttrBase;
	meta.texInfo[3] = normalTexSlot;
	cpuMeta.push_back(meta);
}

void VkRayTracing::RecordBuildTlas(const VkContext& ctx, VkCommandBuffer cmd, uint32_t frameIdx)
{
	const uint32_t fi = frameIdx % MAX_FRAMES_IN_FLIGHT;
	if (!supported || tlas[fi] == VK_NULL_HANDLE)
		return;

	const uint32_t count = static_cast<uint32_t>(cpuInstances.size());
	if (count == 0) {
		tlasBuilt = false;
		return;
	}

	std::memcpy(tlasInstanceBuf[fi].mapped, cpuInstances.data(), count * sizeof(VkAccelerationStructureInstanceKHR));
	std::memcpy(rtMetaBuf[fi].mapped, cpuMeta.data(), count * sizeof(VkRTInstanceMeta));

	VkMemoryBarrier2 hostToAs{};
	hostToAs.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
	hostToAs.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
	hostToAs.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
	hostToAs.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
	hostToAs.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;

	VkDependencyInfo dep0{};
	dep0.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
	dep0.memoryBarrierCount = 1;
	dep0.pMemoryBarriers = &hostToAs;
	ctx.fn.vkCmdPipelineBarrier2(cmd, &dep0);

	VkAccelerationStructureGeometryInstancesDataKHR instData{};
	instData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
	instData.arrayOfPointers = VK_FALSE;
	instData.data.deviceAddress = tlasInstanceBuf[fi].deviceAddress;

	VkAccelerationStructureGeometryKHR geom{};
	geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
	geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
	geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
	geom.geometry.instances = instData;

	VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
	buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
	buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
	buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
	buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	buildInfo.dstAccelerationStructure = tlas[fi];
	buildInfo.geometryCount = 1;
	buildInfo.pGeometries = &geom;
	buildInfo.scratchData.deviceAddress = tlasScratchBuf[fi].deviceAddress;

	VkAccelerationStructureBuildRangeInfoKHR range{};
	range.primitiveCount = count;
	const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

	ctx.fn.vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);

	VkMemoryBarrier2 asToComp{};
	asToComp.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
	asToComp.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
	asToComp.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
	asToComp.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	asToComp.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

	VkDependencyInfo dep1{};
	dep1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
	dep1.memoryBarrierCount = 1;
	dep1.pMemoryBarriers = &asToComp;
	ctx.fn.vkCmdPipelineBarrier2(cmd, &dep1);

	tlasBuilt = true;
}

} // namespace RecoilVk

#endif // HEADLESS
