/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#pragma once

#include "VkContext.h"
#include "VkMemory.h"
#include "Rendering/GL/myGL.h"

namespace RecoilVk {

// Zero-copy GPU-to-GPU VRAM bridge from Vulkan output images to OpenGL framebuffer,
// double-buffered across MAX_FRAMES_IN_FLIGHT slots so Vulkan frame N+1 overlaps GL Screen/HUD of frame N.
struct VkGLInterop {
	static constexpr uint32_t NUM_SLOTS = MAX_FRAMES_IN_FLIGHT;

	struct Slot {
		VkImageObj colorImage{};  // VK_FORMAT_R8G8B8A8_UNORM (final tonemapped display color)
		VkImageObj depthImage{};  // VK_FORMAT_R32_SFLOAT (NDC [0..1] depth for GL depth composite)
		VkImageObj normalImage{}; // VK_FORMAT_R8G8B8A8_UNORM (world normal*0.5+0.5, a=model/emissive meta)

		VkSemaphore vkDoneSem = VK_NULL_HANDLE;
		VkSemaphore glDoneSem = VK_NULL_HANDLE;

		GLuint glColorMem = 0;
		GLuint glDepthMem = 0;
		GLuint glNormalMem = 0;
		GLuint glColorTex = 0;
		GLuint glDepthTex = 0;
		GLuint glNormalTex = 0;
		GLuint glWaitSem = 0;
		GLuint glSignalSem = 0;

		// Fallback staging buffers (only used if external memory FD is unavailable)
		VkBufferObj fallbackColorStaging{};
		VkBufferObj fallbackDepthStaging{};
		VkBufferObj fallbackNormalStaging{};

		bool firstFrame = true;
	};

	Slot slots[NUM_SLOTS]{};

	// Fullscreen composite shader + VAO (writes both color and exact gl_FragDepth into active GL FBO)
	GLuint compositeProg = 0;
	GLuint modelOverlayProg = 0;
	GLuint decalShadowPrepProg = 0;
	GLuint decalShadowProg = 0;
	GLuint decalShadowRestoreProg = 0;
	GLuint gbufFillProg = 0;
	GLuint modelGBufFillProg = 0;
	GLuint compositeVao = 0;

	uint32_t width = 0;
	uint32_t height = 0;
	bool zeroCopyActive = false;
	bool hasSemaphores = false;
	bool modelGBufCleared = false;

	bool Init(const VkContext& ctx, uint32_t w, uint32_t h);
	bool Resize(const VkContext& ctx, uint32_t w, uint32_t h);
	void Destroy(const VkContext& ctx);

	// Called by OpenGL right after Vulkan submits frame `slotIdx` (signaling slots[slotIdx].vkDoneSem).
	// Composites color + depth into the currently bound GL framebuffer, preserving exact depth for Lua 3D overlays.
	void CompositeToGL(const VkContext& ctx, uint32_t slotIdx, bool skipGBufFill = false, bool deferSignal = false);

	// Pre-divides shadowed terrain pixels by effS before DrawPreDecals() so alpha-blended decals get
	// exact (1-a)*T + a*(effS*D) shadowing with zero terrain double-darkening at semi-transparent fringes.
	void PrepareDecalShadows(const VkContext& ctx, uint32_t slotIdx);

	// Applies exact Vulkan ShadowMap / RTX / PathTracing sun shadows onto stencil-marked (stencil == 1)
	// explosion & ground decal pixels right after DrawPreDecals() + groundDecals->Draw(), and restores
	// bit-exact original Vulkan terrain on non-decal pixels (stencil == 0).
	void CompositeDecalShadows(const VkContext& ctx, uint32_t slotIdx);

	// Re-composites Vulkan's 3D model pixels (units/buildings/features, normal.a >= 0.45) cleanly on top of
	// OpenGL pre-unit overlays (ground AO plates, ground decals, selection rings, BuildSquare) to match OpenGL's
	// exact draw order (Terrain -> Decals/PreUnit -> Models), then signals glSignalSem back to Vulkan.
	void CompositeModelsOverPreUnit(const VkContext& ctx, uint32_t slotIdx);

private:
	bool CreateCompositeShader();
	void DestroyTargets(const VkContext& ctx);
};

} // namespace RecoilVk
