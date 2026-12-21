/*-------------------------------------------------------------------------
 *
 * VkRenderer.h
 *	  Main Pure Zero-OpenGL Vulkan 1.4 world renderer coordinator.
 *
 * High-level overview:
 *	  CVkRenderer owns the Vulkan device (VkContext), window swapchain
 *	  (VkSwapchain), bindless texture heap (VkTextureCache), 2D/3D UI overlay
 *	  batcher (VkOverlayRenderer), GLSL-to-Vulkan runtime (VkGL4Runtime),
 *	  hardware ray tracing (VkRayTracing), and optional DLSS/upscaler (VkDlss).
 *
 *	  When VulkanRenderer=1, the entire game renders through Vulkan with no
 *	  OpenGL context. When VulkanRenderer=0, none of the Vulkan objects are
 *	  created and stock OpenGL runs completely untouched.
 *
 *	  Look at CVkRenderer::RenderWorld() and PresentSwapchain() in
 *	  VkRenderer.cpp for the step-by-step frame pipeline.
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#pragma once

#include <cstdint>
#include <string>

#ifndef HEADLESS
#include "VkContext.h"
#include "VkMemory.h"
#include "VkSwapchain.h"
#include "VkOverlayRenderer.h"
#include "VkGL4Runtime.h"
#include "VkTextureCache.h"
#include "VkDlss.h"
#include "VkRayTracing.h"
#include "VkNeuralTex.h"
#include "VkSharedTypes.h"
#include <vector>
#endif

class CUnit;
class CFeature;
class CMatrix44f;
struct S3DModel;

class CVkRenderer {
public:
	CVkRenderer();
	~CVkRenderer();

	void Init();
	void Kill();
	void FlushReloadTransient();
	void ShutdownAll();

	// Native VK_KHR_swapchain presentation (Pure Zero-OpenGL mode)
	const char* GetVulkanLoaderPath();
	bool InitZeroGLContext(struct SDL_Window* vulkanWindow, uint32_t w, uint32_t h);
	bool PresentSwapchain();
	bool HasNativeSwapchain() const;
	bool IsZeroGLMode() const { return zeroGlMode; }
	bool GetZeroGLShadowViewMatrix(CMatrix44f& outMat) const;
	void QueueGhostModel(const S3DModel* model, const CMatrix44f& worldMat, const float tintRgba[4], int team);

	// Native Zero-GL accessors (used by VkGLShim & RmlUi_Renderer_Vk_Recoil)
	uint32_t ResolveGLTexToBindlessSlot(uint32_t glTexId, uint32_t fallbackSlot = 0u) const;
	bool ReadbackScreenPixels(int x, int y, uint32_t w, uint32_t h, void* outRgbaBottomUp);
	bool ReadbackScreenDepth(int x, int y, uint32_t w, uint32_t h, float* outDepthBottomUp);
#ifndef HEADLESS
	bool ReadbackImagePixels(
		VkImage srcImg,
		VkFormat srcFmt,
		VkExtent2D srcExt,
		uint32_t srcMip,
		int x,
		int y,
		uint32_t w,
		uint32_t h,
		bool flipY,
		bool flushOffscreen,
		std::vector<float>& outRgbaFloat
	);
	RecoilVk::VkContext& GetContext() { return ctx; }
	RecoilVk::VkTextureCache& GetTextureCache() { return texCache; }
	RecoilVk::VkOverlayRenderer& GetOverlayRenderer() { return overlay; }
	RecoilVk::VkGL4Runtime& GetGL4Runtime() { return gl4Runtime; }
	VkImageView GetGL4DepthCopyView() const { return gl4DepthCopyImg.view; }
	VkImageView GetShadowMapView() const { return shadowMap.view; }
#endif

	void ConfigNotify(const std::string& key, const std::string& value);

	// True only in Pure Zero-OpenGL Vulkan mode (switching OpenGL <-> Vulkan always requires restart)
	bool IsEnabled() const { return zeroGlMode && enabledConfig && !initFailed; }
	bool IsActive() const { return zeroGlMode && enabledConfig && initialized && !initFailed; }
	bool HasInitFailed() const { return initFailed; }
	void MarkInitFailed() { initFailed = true; }

	// Called when a map changes / reloads to invalidate cached map textures & RT terrain BLAS
	void OnMapChanged();

	// Called when explosions or terraforming deform the heightmap so Vulkan terrain & RT BLAS update live
	void NotifyHeightMapChanged();
	void NotifyHeightMapChanged(int x1, int z1, int x2, int z2);

	// Called when Spring.SetMapSquareTexture binds or clears a Lua texture on a map square
	void NotifyMapSquareTextureChanged(int texSquareX, int texSquareY, unsigned int glTexID);

	// Called when sun direction, sun lighting, or water rendering changes so Vulkan $shading updates live
	void NotifySunOrShadingChanged();

	// Renders the entire 3D world (Sky, Terrain, Shadows/RTX Shadows, Units, Features, Water,
	// RTX GI, RTX Path Tracing, DLSS TAAU, Frame Gen) in Pure Zero-GL Vulkan 1.4.
	// Returns true if Vulkan handled the opaque+water world pass (caller should skip GL opaque/water passes).
	bool RenderWorld();

	// Returns true when Vulkan handles its own shadow pass (so GL shadowHandler.CreateShadows() can be skipped)
	bool HandlesShadows() const;

	// Returns true when Vulkan handles water rendering (so GL IWater::UpdateWater/Draw can be skipped)
	bool HandlesWater() const { return IsActive(); }

	// Returns true when Vulkan renders alpha particles & nano-spray directly in its HDR pass
	bool HandlesParticles() const { return IsActive() && particleAtlasReady; }
	bool HandlesNanoParticles() const { return IsActive() && nanoPipelineReady; }

	// True when the most recent RenderWorld() output was an interpolated 2x Frame Gen frame
	bool IsLastFrameGenerated() const { return lastFrameWasGenerated; }

	// True when the upcoming RenderWorld() call will emit an interpolated 2x Frame Gen frame
	bool IsNextFrameGenerated() const { return nextFrameIsGenerated; }

private:
	bool enabledConfig = false;
	int  qualityConfig = 3; // 0=Low (legacy/iGPU), 1=Medium, 2=High, 3=Ultra (default)
	bool rtxShadowsConfig = false;
	bool rtxGiConfig = false;
	int  rtxPathTracingConfig = 0; // 0=Off, 1=Fast, 2=Quality (per-triangle textured PT + SVGF)
	int  recoilLightsConfig = 1;     // 0=Off, 1=Standard, 2=Cinematic (Tiled stochastic 2048 tiled shadow-casting lights)
	int  dlssModeConfig = 0;
	bool dlssRrConfig = true;
	bool frameGenConfig = false;
	int  neuralTexModeConfig = 0;
	bool hdrConfig = false;
	float hdrPeakNitsConfig = 1000.0f;
	float hdrUiNitsConfig = 250.0f;

	bool initialized = false;
	bool initFailed = false;
	bool zeroGlMode = false;
	bool configRegistered = false;
	bool particleAtlasReady = false;
	bool nanoPipelineReady = false;
	bool lastFrameWasGenerated = false;
	bool nextFrameIsGenerated = false;

#ifndef HEADLESS
	static constexpr uint32_t SHADOW_MAP_SIZE = 2048;
	static constexpr uint32_t WATER_REFL_SIZE = 512;
	static constexpr uint32_t MAX_INSTANCES = 32768;
	static constexpr uint32_t MAX_TRANSFORMS = 1u << 19; // 512k transforms = 16 MB
	static constexpr uint32_t MAX_PARTICLE_VERTS = 131072;
	static constexpr uint32_t MAX_PARTICLE_INDCS = 196608;
	static constexpr uint32_t MAX_NANO_PARTICLES = 65536;
	static constexpr uint32_t MAX_GROUND_DECALS  = 4096;
	static constexpr uint32_t MAX_GHOSTS         = 1024;
	static constexpr uint32_t GHOST_TRA_RESERVE  = 32768;

	RecoilVk::VkContext ctx{};
	RecoilVk::VkTextureCache texCache{};
	RecoilVk::VkOverlayRenderer overlay{};
	RecoilVk::VkGL4Runtime gl4Runtime{};
	RecoilVk::VkDlss dlss{};
	RecoilVk::VkRayTracing rt{};
	RecoilVk::VkNeuralTexCache neuralTex{};
	RecoilVk::VkSwapchain swapchain{};

	// Descriptor set layouts & pools
	VkDescriptorSetLayout sceneSetLayout = VK_NULL_HANDLE;
	VkDescriptorSetLayout rtSetLayout = VK_NULL_HANDLE;
	VkDescriptorSetLayout svgfSetLayout = VK_NULL_HANDLE;
	VkDescriptorSetLayout postSetLayout = VK_NULL_HANDLE;
	VkDescriptorSetLayout depthResolveSetLayout = VK_NULL_HANDLE;
	VkDescriptorSetLayout hdrPresentSetLayout = VK_NULL_HANDLE;
	VkDescriptorPool frameDescPool = VK_NULL_HANDLE;

	// Per-frame-in-flight descriptor sets
	VkDescriptorSet sceneSets[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	VkDescriptorSet waterReflSets[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	VkDescriptorSet rtSets[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	VkDescriptorSet svgfSets[RecoilVk::MAX_FRAMES_IN_FLIGHT][4]{};
	VkDescriptorSet denoiseSets[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	VkDescriptorSet taauSets[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	VkDescriptorSet postSets[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	VkDescriptorSet frameGenSets[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	VkDescriptorSet depthResolveSets[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	VkDescriptorSet hdrPresentSets[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};

	// Pipeline layouts & pipelines
	VkPipelineLayout scenePipeLayout = VK_NULL_HANDLE;
	VkPipelineLayout rtPipeLayout = VK_NULL_HANDLE;
	VkPipelineLayout svgfPipeLayout = VK_NULL_HANDLE;
	VkPipelineLayout postPipeLayout = VK_NULL_HANDLE;
	VkPipelineLayout depthResolvePipeLayout = VK_NULL_HANDLE;
	VkPipelineLayout hdrPresentPipeLayout = VK_NULL_HANDLE;

	VkPipeline shadowPipe = VK_NULL_HANDLE;
	VkPipeline terrainShadowPipe = VK_NULL_HANDLE;
	VkPipeline skyPipe = VK_NULL_HANDLE;
	VkPipeline terrainPipe = VK_NULL_HANDLE;
	VkPipeline terrainMeshPipe = VK_NULL_HANDLE;
	VkPipeline modelUnitPipe = VK_NULL_HANDLE;
	VkPipeline modelPipe = VK_NULL_HANDLE;
	VkPipeline modelBuildPipe = VK_NULL_HANDLE;
	VkPipeline ghostPipe = VK_NULL_HANDLE;
	VkFormat ghostPipeColorFmt = VK_FORMAT_UNDEFINED;
	VkPipeline waterPipe = VK_NULL_HANDLE;
	// 1-attachment (hdrA-only, 8 B/px vs 24 B/px) fast pipelines for water reflection & Zero-GL non-RTX/non-DLSS!
	VkPipeline skyPipe1 = VK_NULL_HANDLE;
	VkPipeline terrainPipe1 = VK_NULL_HANDLE;
	VkPipeline terrainMeshPipe1 = VK_NULL_HANDLE;
	VkPipeline modelUnitPipe1 = VK_NULL_HANDLE;
	VkPipeline modelPipe1 = VK_NULL_HANDLE;
	VkPipeline waterPipe1 = VK_NULL_HANDLE;
	VkPipeline depthResolvePipe = VK_NULL_HANDLE;
	VkPipeline particlePipe = VK_NULL_HANDLE;
	VkPipeline groundFlashPipe = VK_NULL_HANDLE;
	VkPipeline nanoPipe = VK_NULL_HANDLE;
	VkPipeline decalPipe = VK_NULL_HANDLE;

	VkPipeline rtxShadowsPipe = VK_NULL_HANDLE;
	VkPipeline rtxGiPipe = VK_NULL_HANDLE;
	VkPipeline rtxRecoilLightsCullPipe = VK_NULL_HANDLE;
	VkPipeline rtxPathPipe = VK_NULL_HANDLE;
	VkPipeline rtxPathQualityPipe = VK_NULL_HANDLE;
	VkPipeline rtxSvgfAtrousPipe = VK_NULL_HANDLE;
	VkPipeline rtxSvgfCompositePipe = VK_NULL_HANDLE;
	VkPipeline rtxDenoisePipe = VK_NULL_HANDLE;
	VkPipeline taauPipe = VK_NULL_HANDLE;
	VkPipeline postPipe = VK_NULL_HANDLE;
	VkPipeline frameGenPipe = VK_NULL_HANDLE;
	VkPipeline hdrPresentPipe = VK_NULL_HANDLE;
	VkFormat hdrPresentPipeFmt = VK_FORMAT_UNDEFINED;

	// Render targets
	VkExtent2D curRenderExtent{0, 0};
	VkExtent2D curDisplayExtent{0, 0};

	RecoilVk::VkImageObj shadowMap{};
	RecoilVk::VkImageObj waterReflColorImg{};
	RecoilVk::VkImageObj waterReflDepthImg{};
	RecoilVk::VkImageObj waterRefractImg{};
	RecoilVk::VkImageObj waterDepthCopyImg{};
	RecoilVk::VkImageObj gl4DepthCopyImg{};
	RecoilVk::VkImageObj screenDepthStencilImg{};
	VkFormat screenDepthStencilFmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
	bool screenDepthStencilBlitDst = false;
	RecoilVk::VkImageObj hdrA{};
	RecoilVk::VkImageObj hdrB{};
	RecoilVk::VkImageObj gAlbedo{};
	RecoilVk::VkImageObj gNormal{};
	RecoilVk::VkImageObj gMotion{};
	RecoilVk::VkImageObj gDepth{};
	RecoilVk::VkImageObj rtxHistory[2]{};
	RecoilVk::VkImageObj rtxSpecHistory[2]{};
	RecoilVk::VkImageObj rtxMoments[2]{};
	RecoilVk::VkImageObj rtxPrevNormal{};
	RecoilVk::VkImageObj rtxDiffPing{};
	RecoilVk::VkImageObj rtxDiffPong{};
	RecoilVk::VkImageObj rtxSpecPing{};
	RecoilVk::VkImageObj rtxSpecPong{};
	RecoilVk::VkImageObj rtxMomPing{};
	RecoilVk::VkImageObj rtxMomPong{};
	RecoilVk::VkImageObj rtxSpecHitDist{};
	RecoilVk::VkImageObj taauHistory[2]{};
	RecoilVk::VkImageObj fgFrames[2]{};
	RecoilVk::VkImageObj presentColorImgs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkImageObj presentHdrImgs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkImageObj presentUiImgs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	bool presentHdrAllocated = false;
	bool frameHdrActive = false;
	bool lastPresentedWasHdr = false;
	bool hasValidPresentSlot = false;
	uint32_t lastPresentedSlot = 0u;
	VkImageLayout presentSlotLayouts[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	VkImageLayout uiSlotLayouts[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	bool midFrameFlushedThisFrame = false;
	bool uiImgClearedThisFrame = false;
	bool depthResolvedThisFrame = false;
	bool didPostUnitThisFrame = false;
	bool didScreenUiThisFrame = false;
	bool drewGhostsThisFrame = false;
	void RunDepthResolve(VkCommandBuffer cb, uint32_t fi, const RecoilVk::VkImageObj& curPresentImg, uint32_t occludeModels, bool firstPass);
	void CloseOpenFrameBeforeWorld();
	bool FlushCurrentFrameForReadback(bool forOffscreenFbo);
	RecoilVk::VkImageObj dummyZeroGlDepthImg{};
	RecoilVk::VkImageObj dummyZeroGlNormImg{};
	RecoilVk::VkImageObj subViewColorImg{};
	RecoilVk::VkImageObj subViewHdrImg{};
	VkRect2D worldViewRect{ {0, 0}, {0, 0} };
	bool targetsInitialized = false;
	bool gDepthValid = false;
	bool auxGbufLayoutReady = false;
	bool d32DepthBlitChecked = false;
	bool d32DepthBlitSupported = false;
	bool curNeedRtxTargets = false;
	bool curNeedTaauTargets = false;
	bool curNeedFgTargets = false;
	bool curNeedAuxGbufTargets = false;
	uint32_t curShadowMapSize = 0;
	uint32_t curWaterReflSize = 0;
	bool shadowMapValid = false;
	float cachedShadowVP[16]{};

	// Cached descriptor-set bindings to eliminate redundant per-frame vkUpdateDescriptorSets calls
	struct CachedDescKey {
		VkDescriptorSet set = VK_NULL_HANDLE;
		uint32_t count = 0;
		uint64_t handles[24]{};
	};
	std::vector<CachedDescKey> descWriteCache;
	bool IsDescCacheHit(VkDescriptorSet set, const uint64_t* handles, uint32_t count);
	void ClearDescWriteCache() { descWriteCache.clear(); }

	bool cmdOpenThisFrame = false;
	uint32_t openFrameIdx = 0;
	bool presentImgHasWorld = false;
	bool triedBuildDecalAtlas = false;

	// Per-frame-in-flight GPU buffers
	RecoilVk::VkBufferObj uboBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj fgUboBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj waterReflUboBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkFrameUBO lastRealFrameUbo{};
	bool hasLastRealFrameUbo = false;
	RecoilVk::VkBufferObj transformBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj instanceBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj indirectBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj particleVertBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj particleIndxBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj groundFlashVertBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj groundFlashIndxBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj nanoInstBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj dynLightBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj recoilLightTileBuf{};
	uint32_t recoilLightTileCapacity = 0u;
	RecoilVk::VkBufferObj decalBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj terrainSquareBuf{};

	// Mirrored unified S3DModelVAO geometry buffers
	RecoilVk::VkBufferObj modelVertBuf{};
	RecoilVk::VkBufferObj modelIndxBuf{};
	std::vector<uint8_t> cpuModelVerts;
	std::vector<uint32_t> cpuModelIndcs;
	size_t mirroredVertCount = 0;
	size_t mirroredIndxCount = 0;

	// Cached map bindless texture slots
	const void* cachedReadMapPtr = nullptr;
	uint32_t heightTexSlot = UINT32_MAX;
	uint32_t minimapTexSlot = 0;
	uint32_t normalsTexSlot = 1;
	uint32_t detailTexSlot = 3;
	uint32_t shadingTexSlot = 0;
	uint32_t specularTexSlot = 2;
	uint32_t splatDistrTexSlot = 2;
	uint32_t splatDetailTexSlot = 3;
	uint32_t splatNormalTexSlots[4]{ 1, 1, 1, 1 };
	uint32_t blendNormalsTexSlot = 1;
	uint32_t skyReflectModTexSlot = 2;
	uint32_t lightEmissionTexSlot = 2;
	uint32_t grassDensityTexSlot = 2;
	uint32_t envCubeSlot = UINT32_MAX;
	uint32_t lastEnvCubeFrame = 0;
	uint32_t infoTexSlot = UINT32_MAX;
	uint32_t lastInfoTexFrame = 0;
	std::string lastInfoTexMode;
	uint32_t waterNormalSlot = 1;
	uint32_t waterFoamSlot = 2;
	uint32_t waterWaveRandSlot = 0;
	uint32_t waterCoastSlot = UINT32_MAX;
	std::vector<uint32_t> waterCausticSlots;
	bool waterCoastDirty = false;
	uint32_t numBigTexX = 1;
	uint32_t numBigTexY = 1;
	bool hasSplatTextures = false;
	bool hasSplatNormalTextures = false;
	bool splatNormalDiffuseAlpha = false;
	bool hasBlendNormalsTexture = false;
	bool hasSkyReflectModTexture = false;
	bool hasLightEmissionTexture = false;
	bool hasSpecularTexture = false;
	bool hasNormalsTexture = false;
	int  syncedNeuralTexMode = -1;
	std::vector<uint32_t> squareTexSlots;
	std::vector<uint32_t> ownedBc1SquareSlots;
	std::vector<uint32_t> luaSquareTexGlIds;
	uint64_t cachedSlotReallocGen = 0u;
	void RefreshSlotCachesIfReallocated();
	bool infoTexSupported = false;

	// O(1) unit/feature normal-map slot caches & commander flag cache (indexed by unitDef->id / featureDef->id)
	std::vector<uint32_t> unitDefNormalSlots;
	std::vector<uint32_t> featureDefNormalSlots;
	std::vector<uint8_t> unitDefIsCommander;

	// Mirrored projectile particle & groundFX atlas pages (bindless slots)
	GLuint cachedParticleAtlasGlId = 0;
	std::vector<uint32_t> particleAtlasSlots;
	GLuint cachedGroundFxAtlasGlId = 0;
	std::vector<uint32_t> groundFxAtlasSlots;

	// O(1) model texture cache indexed by S3DModel::textureType
	struct ModelTexCacheEntry {
		uint32_t tex1 = 0;
		uint32_t tex2 = 0;
		uint32_t ntcId = 0;
		bool valid = false;
	};
	std::vector<ModelTexCacheEntry> modelTexCache;
	uint32_t cached3doTex1 = 0;
	uint32_t cached3doTex2 = 0;
	uint32_t cached3doNtcId = 0;
	bool cached3doValid = false;

	// Reusable per-frame model instance batching buffers (1 indirect draw per unique model mesh)
	struct MeshBatch {
		uint32_t firstIndex = 0;
		uint32_t indexCount = 0;
		std::vector<RecoilVk::VkModelInstance> instances;
	};
	std::vector<MeshBatch> meshBatches;
	std::vector<uint32_t> modelIdToBatch;
	std::vector<uint32_t> buildModelIdToBatch;
	std::vector<uint32_t> activeBatchIds;
	std::vector<VkDrawIndexedIndirectCommand> cpuIndirectCmds;
	uint32_t unitIndirectCmdCount = 0;
	uint32_t buildIndirectCmdStart = 0;
	uint32_t buildIndirectCmdCount = 0;
	struct GhostDraw {
		const S3DModel* model = nullptr;
		float worldMat[16]{};
		float tint[4]{ 1.0f, 1.0f, 1.0f, 0.35f };
		int team = 0;
	};
	std::vector<GhostDraw> queuedGhosts;
	struct NuclearAfterglow {
		float pos[3]{};
		float radius = 0.0f;
		float color[3]{ 1.0f, 0.72f, 0.32f };
		float peakIntensity = 0.0f;
		double startSecs = 0.0;
	};
	std::vector<NuclearAfterglow> nuclearAfterglows;
	uint32_t lastPackedTraEnd = 0u;
	uint32_t lastInstanceCount = 0u;

	// Temporal state
	float prevViewProjMat[16]{};
	float prevPrevViewProjMat[16]{};
	float prevFrameTimeOffset = 0.0f;
	bool hasPrevFrame = false;
	uint32_t frameCounter = 0;
	bool pausedSeedValid = false;
	uint32_t pausedSeedFrame = 0;
	uint32_t rtxHistIdx = 0;
	uint32_t taauHistIdx = 0;
	uint32_t fgFrameIdx = 0;
	int lastInfoSimFrame = -999;
	int lastInfoAllyTeam = -999;
	bool lastInfoFullView = false;
	uint32_t lastInfoColorsHash = 0;
	bool fgHasTwoRealFrames = false;
	bool fgNextIsGenerated = false;
	bool heightMapDirty = false;
	bool hasDirtyHmRect = false;
	int dirtyHmX1 = 0, dirtyHmZ1 = 0, dirtyHmX2 = 0, dirtyHmZ2 = 0;
	bool shadingTexDirty = false;
	bool terrainBlasDirty = false;
	bool hasDirtyBlasRect = false;
	int dirtyBlasX1 = 0, dirtyBlasZ1 = 0, dirtyBlasX2 = 0, dirtyBlasZ2 = 0;
	bool terrainBlasBuilt = false;
	bool waterTexturesLoaded = false;
	uint32_t lastTerrainBlasFrame = 0;
	uint32_t lastWaterCoastFrame = 0;

	// Reusable scratch buffers for zero-alloc heightmap/normal/coastmap/info-texture updates
	std::vector<float> scratchHmPatch;
	std::vector<uint16_t> scratchNormHalf;
	std::vector<uint8_t> scratchShadRgba;
	std::vector<float> scratchCoastR0;
	std::vector<float> scratchCoastR1;
	std::vector<float> scratchCoastB;
	std::vector<float> scratchCoastDist;
	std::vector<float> scratchCoastG0;
	std::vector<float> scratchCoastG1;
	std::vector<uint8_t> scratchCoastRgba;
	std::vector<uint8_t> scratchInfoU8;
	std::vector<float> scratchInfoF32;

	bool EnsureInitialized();
	bool CreateDescriptorLayoutsAndPools();
	bool CreatePipelines();
	bool EnsureComputePipeline(const uint32_t* spvWords, size_t spvLen, VkPipelineLayout layout, VkPipeline& outPipe);
	bool CreateRenderTargets(
		VkExtent2D renderExt,
		VkExtent2D displayExt,
		bool needRtxTargets,
		bool needTaauTargets,
		bool needFgTargets,
		bool needAuxGbufTargets,
		uint32_t reqShadowSize,
		uint32_t reqWaterReflSize
	);
	void DestroyRenderTargets();

	void SyncMapResources();
	void SyncMapNormalsAndShading(bool partialRect = false, int x1 = 0, int z1 = 0, int x2 = 0, int z2 = 0);
	void SyncInfoTextures();
	void SyncWaterTextures();
	void SyncWaterCoastmap();
	void SyncModelBuffers();
	void GatherVisibleModels(
		uint32_t frameIdx,
		bool buildTlas,
		bool needShadowCasters,
		const std::vector<const CUnit*>* preCulledUnits = nullptr,
		uint32_t preCulledUnitSlices = 0u,
		const std::vector<const CFeature*>* preCulledFeatures = nullptr,
		uint32_t preCulledFeatureSlices = 0u
	);
	uint32_t GatherDynamicLights(uint32_t frameIdx, bool includeUnitLights, bool highRecoilLights = false, uint32_t* outSpotCount = nullptr);
	uint32_t GatherGroundDecals(
		uint32_t frameIdx,
		uint32_t maxDecals,
		uint32_t baseSlot,
		const std::vector<uint32_t>& layerSlots
	);
	size_t GatherGroundFlashes(uint32_t frameIdx);
	bool EnsurePresentTarget(uint32_t w, uint32_t h);
	bool EnsureSubViewTargets(uint32_t w, uint32_t h);
	bool EnsureHdrPresentPipeline(VkFormat swapFmt);
	void EnsureGhostPipeline(VkFormat colorFmt);
	void RecordDrawGhostModels(VkCommandBuffer cb, uint32_t fi, const RecoilVk::VkImageObj& colorTarget);
	void WriteComputeSet(
		VkDescriptorSet dstSet,
		VkBuffer uboBuf,
		VkImageView in0, VkImageView in1, VkImageView in2, VkImageView in3, VkImageView in4,
		VkImageView outHdr, VkImageView outLdr, VkImageView outDepth, VkImageView outNormal
	);
	void WriteRtSet(
		uint32_t frameIdx,
		VkDescriptorSet dstSet,
		VkBuffer uboBuf,
		VkBuffer dynLightBuf,
		VkImageView gDepthView, VkImageView gAlbedoView, VkImageView gNormalView,
		VkImageView gMotionView, VkImageView rtxHistView, VkImageView hdrInView,
		VkImageView rtxOutView, VkImageView hdrOutView,
		VkImageView rtxSpecHistView, VkImageView rtxMomHistView, VkImageView prevNrmDepthView,
		VkImageView rtxSpecOutView, VkImageView rtxMomOutView
	);
	void WriteSvgfSet(
		VkDescriptorSet dstSet,
		VkBuffer uboBuf,
		VkImageView diffIn, VkImageView specIn, VkImageView momIn,
		VkImageView gNormalView, VkImageView gAlbedoView, VkImageView gDepthView, VkImageView directIn,
		VkImageView out0, VkImageView out1, VkImageView out2,
		VkImageView out3 = VK_NULL_HANDLE, VkImageView out4 = VK_NULL_HANDLE
	);
	bool RenderFrameGenIntermediate();
#endif
};

extern CVkRenderer vkRenderer;
