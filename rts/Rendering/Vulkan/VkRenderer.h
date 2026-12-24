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

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_set>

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
#include "System/AABB.hpp"
#include "System/float3.h"
#include "System/UnorderedMap.hpp"
#include <vector>
#endif

class CUnit;
class CFeature;
struct AtlasedTexture;
class CSolidObject;
struct FeatureDef;
struct SolidObjectDef;
struct UnitDef;
class CMatrix44f;
struct S3DModel;
struct S3DModelPiece;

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
	// What is drawn before the units only sees the ground
	VkImageView GetGL4DepthCopyView() const { return overlay.inGroundPhase ? gl4MapDepthImg.view : gl4DepthCopyImg.view; }
	VkImageView GetGL4MapDepthView() const { return gl4MapDepthImg.view; }
	VkImageView GetGL4ModelDepthView() const { return overlay.inGroundPhase ? gl4MapDepthImg.view : gl4ModelDepthImg.view; }
	VkImageView GetShadowMapView() const { return shadowMapValid ? shadowMap.view : VK_NULL_HANDLE; } // null: everything is lit
	// Bindless slot of what's behind $map_gbuffer_* and $model_gbuffer_*, 0 without it
	uint32_t GetWidgetGbufferSlot(uint32_t output) const { return widgetGbufferSlots[output]; }
#endif

	void ConfigNotify(const std::string& key, const std::string& value);

	// True only in Pure Zero-OpenGL Vulkan mode (switching OpenGL <-> Vulkan always requires restart)
	bool IsEnabled() const { return zeroGlMode && enabledConfig && !initFailed; }
	// A widget sharpens the finished image, so vk_post.comp must not do it as well
	void NotifyWidgetSharpening();
	// A shader reads the scene depth, the one without models or the one with nothing else. They are only made on demand.
	void NotifySceneDepthUse();
	void NotifyMapDepthUse();
	void NotifyModelDepthUse();
	static constexpr uint32_t BLOOM_LEVELS = 6u;
	static constexpr uint32_t BLOOM_STEPS = 2u * BLOOM_LEVELS - 1u;
	enum WidgetGbufferOutput : uint32_t { WIDGET_GBUFFER_NORM, WIDGET_GBUFFER_DIFF, WIDGET_GBUFFER_EMIT, WIDGET_GBUFFER_MISC, WIDGET_GBUFFER_COUNT };
	// Same for the G-buffer colours. Path tracing doesn't provide them, as it makes the effects that need them itself.
	bool HasWidgetGbuffer() const;
	/// Same, but for the settings as they are now: ConfigNotify hears of a change only on the next update
	bool WillHaveWidgetGbuffer() const;
	void NotifyWidgetGbufferUse(uint32_t output);

	// The lights of BAR's gfx_deferred_rendering_GL4.lua, which quality path tracing takes instead of drawing them
	enum WidgetLightShape : uint32_t { WIDGET_LIGHT_POINT, WIDGET_LIGHT_BEAM, WIDGET_LIGHT_CONE };
	struct WidgetLight { // an instance of deferred_lights_gl4.vert.glsl
		float posRadius[4];
		float posRadius2[4];  // points: movement, beams: the other end, cones: direction and half the opening angle
		float color[4];
		float factors[4];     // model factor, specular, scattering, lens flare
		float timing[4];      // first frame, life time, sustain, self shadowing
		float color2[4];      // w: color time
		uint32_t piece;       // counts from 1
		uint32_t instData[4]; // offsets of the transforms and of the uniforms, team
	};
	struct WidgetLightGroup {
		WidgetLightShape shape = WIDGET_LIGHT_POINT;
		bool onUnits = false; // positions are relative to a piece of the unit in instData
		float radiusScale = 1.0f;
		float intensityScale = 1.0f;
		uint32_t count = 0u;
	};
	struct FireParticle { // an instance of gfx_fire_gl4.lua and gfx_fire_smoke_gl4.lua
		float posBirth[4];
		float velLife[4];
		float size;
		float type;
		float seed;
		float rotation;
		float tintAlpha[4];
	};
	// The particles light up their surroundings in quality path tracing
	void QueueFire(float fireType, const FireParticle* particles, uint32_t count);

	void SetWidgetLightsActive(bool active) { widgetLightsActive = active; }
	void QueueWidgetLights(const WidgetLightGroup& group, const WidgetLight* lights);
	/// For the settings as they are now, like WillHaveWidgetGbuffer
	bool WillPathTraceQuality() const;
	bool IsPresentTargetHdr() const;

	bool IsActive() const { return zeroGlMode && enabledConfig && initialized && !initFailed; }
	bool HasInitFailed() const { return initFailed; }
	void MarkInitFailed() { initFailed = true; }

	// Called when a map changes / reloads to invalidate cached map textures & RT terrain BLAS
	void OnMapChanged();

	// Called before transformsUploader clears the update list of transformsMemStorage
	void NotifyTransformsChanged();

	// Called when explosions or terraforming deform the heightmap so Vulkan terrain & RT BLAS update live
	void NotifyHeightMapChanged();
	void NotifyHeightMapChanged(int x1, int z1, int x2, int z2);

	// Called when Spring.SetMapSquareTexture binds or clears a Lua texture on a map square
	void NotifyMapSquareTextureChanged(int texSquareX, int texSquareY, unsigned int glTexID);
	void NotifyMapShadingTextureChanged();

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
	float featureBrightnessConfig = 1.0f;

	bool initialized = false;
	bool initFailed = false;
	bool zeroGlMode = false;
	bool configRegistered = false;
	bool particleAtlasReady = false;
	bool nanoPipelineReady = false;
	bool lastFrameWasGenerated = false;
	bool nextFrameIsGenerated = false;
	bool widgetLightsActive = false;

#ifndef HEADLESS
	static constexpr uint32_t SHADOW_MAP_SIZE = 2048;
	static constexpr uint32_t WATER_REFL_SIZE = 512;
	static constexpr uint32_t MAX_INSTANCES = 32768;
	static constexpr uint32_t SMOKE_SHADOW_CMD = MAX_INSTANCES; // in indirectBufs
	static constexpr VkFormat SMOKE_SHADOW_FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
	static constexpr uint32_t MAX_TRANSFORMS = 1u << 19; // 512k transforms = 16 MB
	static constexpr uint32_t MAX_STORED_TRANSFORMS = 1u << 20; // a larger transformsMemStorage is copied per object
	static constexpr VkDeviceSize TRANSFORM_COPY_SIZE = 65536; // at most, in bytes
	static constexpr uint32_t MAX_PARTICLE_VERTS = 131072;
	static constexpr uint32_t MAX_PARTICLE_INDCS = 196608;
	static constexpr uint32_t MAX_NANO_PARTICLES = 65536;
	static constexpr uint32_t MAX_GROUND_DECALS  = 4096;
	static constexpr uint32_t MAX_TERRAIN_PATCHES = 512 * 512; // a 64x64 map; beyond that patches keep full detail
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
	VkDescriptorSet bloomSets[RecoilVk::MAX_FRAMES_IN_FLIGHT][2u * BLOOM_STEPS + 2u]{}; // the scene, then the game's effects and RecordLightGlow()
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
	VkPipeline smokeShadowPipe = VK_NULL_HANDLE;
	VkPipeline shadowCutoutPipe = VK_NULL_HANDLE;
	VkPipeline terrainShadowPipe = VK_NULL_HANDLE;
	VkPipeline skyPipe = VK_NULL_HANDLE;
	// [water reflection][map with voidGround or voidWater][neither ray tracing nor neural textures nor motion vectors]
	VkPipeline terrainPipes[2][2][2]{};
	VkPipeline terrainMeshPipes[2][2][2]{};
	enum ModelPipeKind : uint32_t {
		MODEL_PIPE_SOLID_UNITS, // finished units that aren't cloaked
		MODEL_PIPE_OTHER,       // features and projectiles
		MODEL_PIPE_TRANSLUCENT, // units under construction or cloaked
		MODEL_PIPE_DEPTH_UNITS, // only the depth of MODEL_PIPE_SOLID_UNITS
		MODEL_PIPE_DEPTH_OTHER,
		MODEL_PIPE_COUNT
	};
	// [neither ray tracing nor neural textures nor motion vectors]
	VkPipeline modelPipes[2][MODEL_PIPE_COUNT]{};
	VkPipeline modelReflectionPipes[2][MODEL_PIPE_TRANSLUCENT]{};
	VkPipeline modelBuildPipe = VK_NULL_HANDLE;
	VkPipeline modelBuildWaterPipe = VK_NULL_HANDLE; // only draws what is below the water surface
	VkPipeline ghostPipe = VK_NULL_HANDLE;
	VkFormat ghostPipeColorFmt = VK_FORMAT_UNDEFINED;
	VkPipeline waterPipe = VK_NULL_HANDLE;
	// 1-attachment (hdrA-only, 8 B/px vs 24 B/px) fast pipelines for water reflection & Zero-GL non-RTX/non-DLSS!
	VkPipeline skyPipe1 = VK_NULL_HANDLE;
	VkPipeline mapBorderPipe = VK_NULL_HANDLE;
	VkPipeline mapExtensionPipe = VK_NULL_HANDLE; // see RecordMapExtension()
	VkPipeline waterColorPipe = VK_NULL_HANDLE; // for overlaysInScene
	VkPipeline depthResolvePipe = VK_NULL_HANDLE;
	VkPipeline gl4DepthResolvePipe = VK_NULL_HANDLE;
	VkPipeline coveredOverlayPipes[2]{}; // [HDR present target]
	VkPipeline widgetGbufferPipes[4u << WIDGET_GBUFFER_COUNT]{}; // [outputs in use, see RunWidgetGbufferPass], made on first use
	enum WaterSide : uint32_t { WATER_SIDE_BOTH, WATER_SIDE_BELOW, WATER_SIDE_ABOVE, WATER_SIDE_COUNT };
	VkPipeline particlePipes[WATER_SIDE_COUNT]{};
	VkPipeline particleLayerPipe = VK_NULL_HANDLE; // blends particleLayerImg into the scene
	VkPipeline flashLayerPipes[2]{}; // [HDR present target], add groundFlashImg to the finished image
	VkPipeline groundFlashPipe = VK_NULL_HANDLE;
	VkPipeline lateGroundFlashPipe = VK_NULL_HANDLE; // for groundFlashImg, which leaves out what the units cover
	VkPipeline nanoPipes[WATER_SIDE_COUNT]{};
	VkPipeline decalPipe = VK_NULL_HANDLE;
	VkPipeline decalAlbedoPipe = VK_NULL_HANDLE; // blends their colour into gAlbedo for the path tracer to light it

	VkPipeline rtxShadowsPipe = VK_NULL_HANDLE;
	VkPipeline rtxGiPipe = VK_NULL_HANDLE;
	VkPipeline rtxRecoilLightsCullPipe = VK_NULL_HANDLE;
	VkPipeline rtxPathPipe = VK_NULL_HANDLE;
	VkPipeline rtxPathQualityPipe = VK_NULL_HANDLE;
	VkPipeline rtxSvgfAtrousPipe = VK_NULL_HANDLE;
	VkPipeline rtxSvgfCompositePipe = VK_NULL_HANDLE;
	VkPipeline rtxQualityCompositePipe = VK_NULL_HANDLE;
	VkPipeline bloomPipe = VK_NULL_HANDLE;
	VkPipeline effectGlowPipe = VK_NULL_HANDLE;
	VkPipeline lightGlowPipe = VK_NULL_HANDLE;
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
	RecoilVk::VkImageObj smokeShadowImg{}; // light left by the particles that cast shadows, in the view of shadowMap
	RecoilVk::VkImageObj waterReflColorImg{};
	RecoilVk::VkImageObj waterReflDepthImg{};
	RecoilVk::VkImageObj waterRefractImg{};
	RecoilVk::VkImageObj waterDepthCopyImg{};
	RecoilVk::VkImageObj gl4DepthCopyImg{}; // full scene depth for LuaUI shaders, display-res, GL texture origin
	RecoilVk::VkImageObj gl4MapDepthImg{};  // same, with models left out like $map_gbuffer_zvaltex
	RecoilVk::VkImageObj gl4ModelDepthImg{}; // same, with nothing but models like $model_gbuffer_zvaltex
	RecoilVk::VkImageObj widgetGbufferImgs[WIDGET_GBUFFER_COUNT]{};
	uint32_t widgetGbufferSlots[WIDGET_GBUFFER_COUNT]{};
	RecoilVk::VkImageObj screenDepthStencilImg{};
	VkFormat screenDepthStencilFmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
	VkFormat sceneDepthFmt = VK_FORMAT_D32_SFLOAT;
	VkFormat sceneColorFmt = VK_FORMAT_R16G16B16A16_SFLOAT; // of hdrA and what is copied from or reflected in it
	RecoilVk::VkImageObj hdrA{};
	RecoilVk::VkImageObj hdrB{};
	RecoilVk::VkImageObj particleLayerImg{};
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
	RecoilVk::VkImageObj bloomImgs[BLOOM_LEVELS]{}; // half the display's resolution, a quarter and so on
	RecoilVk::VkImageObj effectGlowImg{};
	RecoilVk::VkImageObj lightGlowImg{}; // written by vk_rtx_pathtrace_quality.comp
	RecoilVk::VkImageObj groundFlashImg{}; // without overlaysInScene, for RecordFlashLayer()
	bool hasLightGlow = false;           // in the last rendered frame
	bool hasFlashLayer = false;          // likewise
	bool lightGlowPending = false;       // for the overlays of this frame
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
	// The world is drawn in OpenGL's order, with the widgets' ground overlays in the scene between the ground and the
	// units. That needs a scene in the resolution of the screen and without ray tracing. Otherwise the overlays are
	// drawn onto the finished image, with copies of the scene depth to put them below units, water and particles.
	bool overlaysInScene = false;
	uint32_t pendingGroundDecals = 0u;       // with overlaysInScene, for RecordGroundDecals()
	uint32_t pendingGroundFlashIndices = 0u;
	bool sceneStencilCleared = false; // for this frame's overlays
	VkImageLayout gDepthLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL; // after RenderWorld()
	VkFormat GetParticleLayerFormat() const;
	void DrawDepthResolve(VkCommandBuffer cb, uint32_t fi, VkPipeline pipe, uint32_t flags);
	void RecordSmokeShadow(VkCommandBuffer cb, uint32_t fi, const VkDescriptorSet (&sceneBind)[2]);
	void SetWorldViewport(VkCommandBuffer cb, VkExtent2D targetExtent);
	void ResolveWidgetDepth(VkCommandBuffer cb, uint32_t fi, const RecoilVk::VkImageObj& img, VkPipeline pipe, uint32_t flags);
	void RunGL4DepthResolve(VkCommandBuffer cb, uint32_t fi);
	void RunWidgetGbufferPass(VkCommandBuffer cb, uint32_t fi, uint32_t outputs);
	bool CreateWidgetGbufferPipeline(uint32_t outputs);
	void RunDepthResolve(VkCommandBuffer cb, uint32_t fi, const RecoilVk::VkImageObj& curPresentImg, VkPipeline pipe, bool firstPass);
	// Scene before the pre-unit overlays, for drawing those beneath the water and the particles, and for vk_light_glow.comp
	RecoilVk::VkImageObj coveredOverlayImg;
	bool coveredOverlayPending = false;
	std::array<VkRect2D, 2> coveredOverlayAreas{};
	uint32_t numCoveredOverlayAreas = 0;
	uint32_t uiLayerSlots[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	void UpdatePresentTargetDescriptors();
	void UpdateTerrainPatches(int x1, int z1, int x2, int z2);
	uint64_t GetWaterCells(int patchX, int patchZ);
	float4 GetWaterScreenBounds();
	CMatrix44f waterBoundsViewProj;
	float4 waterBounds; // for waterBoundsViewProj
	bool waterBoundsValid = false;
	void UpdateCoveredOverlayAreas(VkExtent2D targetExtent, bool drewWater);
	std::vector<uint64_t> waterCells; // per map patch, see GetWaterCells
	std::vector<uint8_t> waterCellsDirty;
	bool MayWaterBeOnScreen();
	bool waterDrawnLastRender = false;
	bool translucentUnitsLastRender = false;
	bool particlesDrawnLastRender = false;
	AABB particleBounds; // of the last rendered frame
	float4 particleScreenBounds; // particleBounds seen by the camera of that frame
	bool renderedJittered = false;
	VkPipeline depthResolveOccluderPipe = VK_NULL_HANDLE; // models write 0.0
	VkPipeline depthResolveGrassPipe = VK_NULL_HANDLE; // models write 0.0, except close to the ground
	VkPipeline gl4MapDepthResolvePipe = VK_NULL_HANDLE;
	VkPipeline gl4ModelDepthResolvePipe = VK_NULL_HANDLE;
	VkPipeline gl4MapDepthCopyPipe = VK_NULL_HANDLE; // of a scene that has no models yet
	void CopyPresentImage(VkCommandBuffer cb, const RecoilVk::VkImageObj& presentImg, const RecoilVk::VkImageObj& dst, std::span<const VkRect2D> areas);
	void BeginCoveredOverlays(VkCommandBuffer cb, const RecoilVk::VkImageObj& curPresentImg);
	void FinishCoveredOverlays(VkCommandBuffer cb, uint32_t fi, const RecoilVk::VkImageObj& curPresentImg);
	void RecordFlashLayer(VkCommandBuffer cb, uint32_t fi, const RecoilVk::VkImageObj& curPresentImg);
	void CloseOpenFrameBeforeWorld();
	void SubmitFrame(RecoilVk::VkFrameSlot& slot);
	void RecordGroundOverlays(RecoilVk::VkFrameSlot& slot, uint32_t fi);
	void RecordGroundDecals(VkCommandBuffer cmd, uint32_t fi);
	void DrawGroundFlashes(VkCommandBuffer cmd, uint32_t fi, VkPipeline pipe, uint32_t numIndices) const;
	void RecordMapExtension(RecoilVk::VkFrameSlot& slot);
	void RecordQueuedOverlays(VkCommandBuffer cmd, uint32_t fi, bool endOfFrame);
	bool FlushCurrentFrameForReadback(bool forOffscreenFbo);
	RecoilVk::VkImageObj dummyZeroGlDepthImg{};
	RecoilVk::VkImageObj dummyZeroGlNormImg{};
	RecoilVk::VkImageObj subViewColorImg{};
	RecoilVk::VkImageObj subViewHdrImg{};
	VkRect2D worldViewRect{ {0, 0}, {0, 0} };
	bool targetsInitialized = false;
	bool gDepthValid = false;
	bool curNeedRtxTargets = false;
	bool curNeedTaauTargets = false;
	bool curNeedBloomTargets = false;
	bool curNeedFgTargets = false;
	bool curNeedAuxGbufTargets = false;
	uint32_t curShadowMapSize = 0;
	uint32_t curWaterReflSize = 0;
	bool shadowMapValid = false;
	uint32_t smokeShadowSlot = 0u;
	size_t smokeShadowIndxCount = 0u; // of the last frame
	bool smokeShadowValid = false;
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
	// A copy of transformsMemStorage, followed by MAX_TRANSFORMS for each frame in flight that the CPU writes
	RecoilVk::VkBufferObj transformBuf{};
	RecoilVk::VkBufferObj transformStagingBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	std::vector<std::pair<uint32_t, uint32_t>> changedTransforms; // first, end
	std::vector<VkBufferCopy> transformCopies;
	RecoilVk::VkBufferObj instanceBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj indirectBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj particleVertBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj particleIndxBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj terrainPatchIndxBuf{}; // one 16x16 patch of the terrain shadow pass
	RecoilVk::VkBufferObj groundFlashVertBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj groundFlashIndxBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj nanoInstBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj dynLightBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj recoilLightTileBuf{};
	uint32_t recoilLightTileCapacity = 0u;
	RecoilVk::VkBufferObj decalBufs[RecoilVk::MAX_FRAMES_IN_FLIGHT]{};
	RecoilVk::VkBufferObj terrainSquareBuf{};
	RecoilVk::VkBufferObj terrainPatchBuf{}; // VkTerrainPatch per 8x8 heightmap quads
	std::vector<RecoilVk::VkTerrainPatch> terrainPatches; // same, before halfDetailDist takes the neighbours into account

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

	// O(1) unit/feature normal-map slot caches & commander flag cache (indexed by unitDef->id / featureDef->id)
	std::vector<uint32_t> unitDefNormalSlots;
	std::vector<uint32_t> featureDefNormalSlots;
	std::vector<uint8_t> featureDefKinds; // VkFeatureKind by FeatureDef id
	std::unordered_set<std::string> knownTreeNames;
	struct UnitDefMaterial {
		bool resolved = false;
		uint32_t kind = 0u; // VkUnitKind | isScavenger << 4
		uint32_t wreck[3] = {}; // bindless slots, see VkModelInstance::wreck
	};
	std::vector<UnitDefMaterial> unitDefMaterials; // by UnitDef id
	uint32_t damageNoiseSlot = 0u; // 3D noise that spreads damage over units, 0 = not loaded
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
		uint32_t instanceCount = 0;
		uint32_t firstInstance = 0;
	};
	// A unit or feature that is in view or casts a shadow into the view
	struct VisibleModel {
		const CSolidObject* object;
		const S3DModel* model;
		const SolidObjectDef* def;
		size_t srcTransform; // in transformsMemStorage
		bool inMainView;
		bool translucent; // under construction or cloaked
	};
	// One instance to draw. FillModelItems completes those that have an object.
	struct ModelItem {
		const CSolidObject* object;
		const S3DModel* model;
		size_t srcTransform;
		uint32_t packedTransform; // UINT32_MAX: the copy of transformsMemStorage is used
		uint32_t batchId;
		uint32_t indexInBatch;
		uint32_t featureKind;
		bool isFeature;
		bool inMainView;
		RecoilVk::VkModelInstance instance;
	};
	static constexpr size_t MODEL_ITEMS_PER_BLOCK = 64;
	std::vector<ModelItem> modelItems;
	struct TracedProjectile { // for AddModelItemsToTlas
		uint32_t item;
		const S3DModel* model;
		const S3DModelPiece* piece; // null: the whole model
		Transform transform;
	};
	std::vector<TracedProjectile> tracedProjectiles;
	std::vector<float4> teamColors;
	std::vector<MeshBatch> meshBatches;
	std::vector<uint32_t> modelIdToBatch;
	std::vector<uint32_t> buildModelIdToBatch;
	spring::unordered_map<uint32_t, uint32_t> pieceToBatch; // flying pieces, by S3DModelPiece::indxStart
	std::vector<uint32_t> activeBatchIds;
	std::vector<VkDrawIndexedIndirectCommand> cpuIndirectCmds;
	uint32_t unitIndirectCmdCount = 0;
	uint32_t treeIndirectCmdStart = 0; // trees come last before the units under construction
	uint32_t buildIndirectCmdStart = 0;
	uint32_t buildIndirectCmdCount = 0;
	bool translucentBelowWater = false;
	struct GhostDraw {
		const S3DModel* model = nullptr;
		float worldMat[16]{};
		float tint[4]{ 1.0f, 1.0f, 1.0f, 0.35f };
		int team = 0;
	};
	std::vector<GhostDraw> queuedGhosts;
	std::vector<WidgetLight> widgetLights;
	std::vector<WidgetLightGroup> widgetLightGroups;
	uint32_t widgetLightsFrame = 0u;
	int widgetLightsSimFrame = 0;
	struct RankedLight {
		RecoilVk::VkDynamicLight light;
		float priority;
	};
	std::vector<RankedLight> rankedLights;
	void AddWidgetLights();
	// What glows on after an explosion
	struct Ember {
		float3 pos;
		float radius = 0.0f;
		float startFrame = 0.0f;
	};
	std::vector<Ember> embers;
	void AddEmberLights();
	// Flames next to each other share a light
	struct Fire {
		float3 posSum;
		float strength = 0.0f;
	};
	spring::unordered_map<uint64_t, Fire> fires;
	spring::unordered_map<uint64_t, Fire> fireGroups;
	std::vector<const AtlasedTexture*> fireTextures;
	void AddFlame(const float3& origin, const float3& pos, float strength);
	void AddFireLights();
	struct NuclearAfterglow {
		float pos[3]{};
		float radius = 0.0f;
		float color[3]{ 1.0f, 0.72f, 0.32f };
		float peakIntensity = 0.0f;
		double startSecs = 0.0;
	};
	std::vector<NuclearAfterglow> nuclearAfterglows;
	struct CrystalGlow {
		float color[3]{};
		float intensity = 0.0f;
		float pulseRate = 0.0f; // radians per sim-frame
		float size = 0.0f; // 1 to 3
	};
	std::vector<CrystalGlow> crystalGlows; // by FeatureDef id
	std::vector<std::pair<int, int>> crystalFeatures; // ids of features and their FeatureDefs
	uint32_t nextCrystalScanFrame = 0u;
	uint32_t lastPackedTraEnd = 0u;
	uint32_t lastInstanceCount = 0u;

	// Temporal state
	float prevViewProjMat[16]{};
	float prevPrevViewProjMat[16]{};
	float prevFrameTimeOffset = 0.0f;
	float3 prevCameraPos;
	float3 prevCameraDir;
	int prevDrawnSimFrame = 0;
	bool hasPrevFrame = false;
	uint32_t frameCounter = 0;
	uint32_t widgetSharpenFrame = UINT32_MAX / 2u; // last frame a widget sharpened the image
	uint32_t sceneDepthUseFrame = UINT32_MAX / 2u; // last frame a shader read gl4DepthCopyImg
	uint32_t mapDepthUseFrame = UINT32_MAX / 2u;   // same for gl4MapDepthImg
	uint32_t modelDepthUseFrame = UINT32_MAX / 2u; // same for gl4ModelDepthImg
	uint32_t widgetGbufferUseFrame[WIDGET_GBUFFER_COUNT] = { UINT32_MAX / 2u, UINT32_MAX / 2u, UINT32_MAX / 2u, UINT32_MAX / 2u };
	bool pausedSeedValid = false;
	uint32_t pausedSeedFrame = 0;
	uint32_t rtxHistIdx = 0;
	uint32_t taauHistIdx = 0;
	uint32_t fgFrameIdx = 0;
	int lastInfoSimFrame = -999;
	int lastInfoAllyTeam = -999;
	bool lastInfoFullView = false;
	bool fgHasTwoRealFrames = false;
	bool fgNextIsGenerated = false;
	bool heightMapDirty = false;
	bool hasDirtyHmRect = false;
	int dirtyHmX1 = 0, dirtyHmZ1 = 0, dirtyHmX2 = 0, dirtyHmZ2 = 0;
	bool shadingTexDirty = false;
	bool mapTextureSlotsDirty = false;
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
	bool CreatePipelineLayouts();
	bool CreatePipelines();
	void DestroyPipelines();
	bool EnsureComputePipeline(const uint32_t* spvWords, size_t spvLen, VkPipelineLayout layout, VkPipeline& outPipe);
	bool CreateRenderTargets(
		VkFormat colorFmt,
		VkExtent2D renderExt,
		VkExtent2D displayExt,
		bool needRtxTargets,
		bool needTaauTargets,
		bool needFgTargets,
		bool needAuxGbufTargets,
		bool needBloomTargets,
		uint32_t reqShadowSize,
		uint32_t reqWaterReflSize
	);
	void DestroyRenderTargets();

	void SyncMapResources();
	void SyncMapTextureSlots();
	void SyncMapNormalsAndShading(bool partialRect = false, int x1 = 0, int z1 = 0, int x2 = 0, int z2 = 0);
	void SyncInfoTextures();
	void SyncWaterTextures();
	void SyncWaterCoastmap();
	void SyncModelBuffers();
	RecoilVk::VkFeatureKind GetFeatureKind(const FeatureDef* def);
	const UnitDefMaterial& GetUnitMaterial(const UnitDef* def, const S3DModel* model);
	// Assigns the models their places in the draw batches and returns the number of FillModelItems blocks to run
	int GatherVisibleModels(const std::vector<VisibleModel>* units, uint32_t numUnitSlices, const std::vector<VisibleModel>* features, uint32_t numFeatureSlices, uint32_t frameIdx);
	void FillModelItems(uint32_t frameIdx, int block); // thread-safe
	static constexpr uint32_t GetFrameTransformBase(uint32_t frameIdx) { return MAX_STORED_TRANSFORMS + frameIdx * MAX_TRANSFORMS; }
	int PrepareTransformCopies(uint32_t frameIdx); // returns the number of FillTransformCopy calls to make
	void FillTransformCopy(uint32_t frameIdx, int copy); // thread-safe
	void RecordTransformCopies(VkCommandBuffer cmd, uint32_t frameIdx);
	void AddModelItemsToTlas();
	const CrystalGlow& GetCrystalGlow(const FeatureDef* def);
	static float GetCrystalPulse(const CrystalGlow& glow);
	uint32_t GatherDynamicLights(uint32_t frameIdx, bool includeUnitLights, bool highRecoilLights, bool linearLight, uint32_t* outSpotCount);
	uint32_t GatherGroundDecals(
		uint32_t frameIdx,
		uint32_t maxDecals,
		uint32_t baseSlot,
		const std::vector<uint32_t>& layerSlots
	);
	size_t GatherGroundFlashes(uint32_t frameIdx, bool areTracedLights);
	bool EnsurePresentTarget(uint32_t w, uint32_t h);
	bool EnsureSubViewTargets(uint32_t w, uint32_t h);
	bool EnsureHdrPresentPipeline(VkFormat swapFmt);
	void EnsureGhostPipeline(VkFormat colorFmt);
	void RecordDrawGhostModels(VkCommandBuffer cb, uint32_t fi, const RecoilVk::VkImageObj& colorTarget, VkImageView depthView);
	// The glow of the bright parts of an image in the display's resolution, for vk_post.comp
	VkImageView RecordBloom(VkCommandBuffer cmd, uint32_t frameIdx, VkImageView source, bool ofEffects = false);
	void RecordEffectGlow(VkCommandBuffer cmd, uint32_t frameIdx, const RecoilVk::VkImageObj& screen, const std::vector<int32_t>& draws);
	void RecordLightGlow(VkCommandBuffer cmd, uint32_t frameIdx, const RecoilVk::VkImageObj& screen);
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
