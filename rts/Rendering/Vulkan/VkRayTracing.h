/*-------------------------------------------------------------------------
 *
 * VkRayTracing.h
 *	  Hardware ray-tracing acceleration structures (BLAS / TLAS) manager.
 *
 * Vulkan ray tracing splits geometry into two levels:
 *	  - BLAS (Bottom-Level Acceleration Structure): triangles for one piece
 *		of static geometry (the terrain mesh, one map feature, or one moving
 *		piece of a unit model). Built once and cached.
 *	  - TLAS (Top-Level Acceleration Structure): a lightweight per-frame list
 *		of BLAS pointers + 3x4 world transform matrices + material metadata.
 *		Rebuilt every frame so moving units, turrets, and wrecks cast accurate
 *		real-time shadows, reflections, and path-traced bounce light.
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#pragma once

#include "VkContext.h"
#include "VkMemory.h"
#include "VkSharedTypes.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace RecoilVk {

struct VkBlasEntry {
	VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
	VkBufferObj buffer{};
	VkBufferObj bakedVertBuf{}; // Optional bind-pose baked model vertices for accurate RT silhouette
	VkDeviceAddress deviceAddress = 0;
	uint32_t vertAttrBase = 0;  // Base vertex index into VkRayTracing::rtVertAttrBuf
};

struct VkPieceBlas {
	uint32_t pieceIdx = 0;
	VkBlasEntry blas{};
};

// Hardware Ray Tracing (VK_KHR_acceleration_structure + VK_KHR_ray_query)
// Builds Terrain BLAS + lazy per-model/per-piece BLASes + dynamic per-frame TLAS.
struct VkRayTracing {
	static constexpr uint32_t MAX_TLAS_INSTANCES = 65536;
	static constexpr uint32_t MAX_RT_VERT_ATTRS = 2097152u; // 2M triangle verts (~64 MB VRAM) for exact Quality PT hits

	bool supported = false;
	bool tlasBuilt = false;

	// Terrain mesh & BLAS (supports zero-stall in-place GPU refit on craters!)
	VkBufferObj terrainVertBuf{};
	VkBufferObj terrainIndxBuf{};
	VkBufferObj terrainUpdateScratchBuf{};
	VkBufferObj terrainStagingBufs[MAX_FRAMES_IN_FLIGHT]{};
	VkBlasEntry terrainBlas{};
	std::vector<float> cpuTerrainVerts;
	uint32_t terrainGridX = 0;
	uint32_t terrainGridZ = 0;
	uint32_t terrainStepX = 1;
	uint32_t terrainStepZ = 1;
	int terrainHmWidth = 0;
	int terrainHmHeight = 0;
	uint32_t terrainTriCount = 0;
	uint32_t terrainRebuildCooldown = 0;

	// Per-S3DModel BLAS cache (static bind-pose for features) + Per-Piece BLAS cache (live animated units!)
	std::unordered_map<uint64_t, VkBlasEntry> modelBlases;
	std::unordered_map<uint64_t, std::vector<VkPieceBlas>> modelPieceBlases;
	uint32_t cachedModelVertCount = 0;
	uint32_t cachedModelIndxCount = 0;

	// Dynamic TLAS + persistent host-visible instance & metadata buffers (per frame-in-flight slot)
	// plus device-local RT vertex attribute pool
	VkAccelerationStructureKHR tlas[MAX_FRAMES_IN_FLIGHT]{};
	VkBufferObj tlasBuffer[MAX_FRAMES_IN_FLIGHT]{};
	VkBufferObj tlasScratchBuf[MAX_FRAMES_IN_FLIGHT]{};
	VkBufferObj tlasInstanceBuf[MAX_FRAMES_IN_FLIGHT]{};
	VkBufferObj rtMetaBuf[MAX_FRAMES_IN_FLIGHT]{};
	VkBufferObj rtVertAttrBuf{};
	uint32_t rtVertAttrCount = 0;

	// Reusable BLAS build scratch buffer
	VkBufferObj blasScratchBuf{};
	VkDeviceSize blasScratchSize = 0;

	// CPU staging arrays reused each frame (zero per-frame heap churn)
	std::vector<VkAccelerationStructureInstanceKHR> cpuInstances;
	std::vector<VkRTInstanceMeta> cpuMeta;

	bool Init(const VkContext& ctx);
	void Destroy(const VkContext& ctx);
	void ResetScene(const VkContext& ctx);

	// Build terrain BLAS from RecoilEngine's unsynced heightmap (initial build, allows in-place refit)
	bool BuildTerrainBlas(
		const VkContext& ctx,
		const float* heightMap,
		int hmWidth,
		int hmHeight,
		float squareSize
	);

	// Record zero-stall in-place GPU vertex copy + BLAS refit (MODE_UPDATE_KHR) into the main frame cmd
	bool RecordUpdateTerrainBlas(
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
	);

	// Lazily builds a bind-pose-baked BLAS for a model range (accurate piece offsets, zero self-intersection!)
	VkDeviceAddress GetOrBuildModelBlas(
		const VkContext& ctx,
		const void* cpuVerts,
		uint32_t totalVertCount,
		const uint32_t* cpuIndcs,
		uint32_t totalIndxCount,
		const void* cpuTransforms,
		size_t totalTransforms,
		size_t bposeOffset,
		uint32_t indxStart,
		uint32_t indxCount,
		uint32_t* outVertAttrBase = nullptr
	);

	// Lazily builds per-piece local-space BLASes for animated units (rotating wind blades, turrets, legs!)
	const std::vector<VkPieceBlas>* GetOrBuildModelPieceBlases(
		const VkContext& ctx,
		const void* cpuVerts,
		uint32_t totalVertCount,
		const uint32_t* cpuIndcs,
		uint32_t totalIndxCount,
		uint32_t indxStart,
		uint32_t indxCount
	);

	// Begins building per-frame TLAS instance list (adds terrain instance 0 automatically if built)
	void BeginFrameInstances(float terrainR, float terrainG, float terrainB);

	// Appends a unit/feature instance to the TLAS (matrix3x4 is row-major 3x4 world transform)
	void AddInstance(
		VkDeviceAddress blasAddr,
		const float matrix3x4[12],
		const float albedo[4],
		float roughness,
		float metallic,
		uint32_t tex1Slot = 0,
		uint32_t tex2Slot = 0,
		uint32_t vertAttrBase = 0,
		uint32_t normalTexSlot = 0,
		bool cutout = false, // leaves cut out by the alpha of tex2
		uint32_t owner = 0, // of lights that it doesn't block, see VkDynamicLight::params
		uint8_t mask = 0xFF
	);

	// Records the dynamic TLAS build into `cmd` for `frameIdx` (must be called outside a render pass)
	void RecordBuildTlas(const VkContext& ctx, VkCommandBuffer cmd, uint32_t frameIdx);

private:
	bool EnsureBlasScratch(const VkContext& ctx, VkDeviceSize requiredSize);
	uint32_t AppendVertAttrs(const VkContext& ctx, const std::vector<VkRTVertAttr>& attrs);
};

} // namespace RecoilVk
