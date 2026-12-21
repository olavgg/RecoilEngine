/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef HEADLESS

#include "VkInterop.h"
#include "Map/BaseGroundDrawer.h"
#include "Map/ReadMap.h"
#include "Rendering/Common/ModelDrawer.h"
#include "Rendering/GL/GeometryBuffer.h"
#include "System/Log/ILog.h"

#include <cstring>

namespace RecoilVk {

static const char* kCompositeVertSrc = R"GLSL(
#version 420 core
out vec2 vUV;
void main() {
	vec2 pos = vec2((gl_VertexID & 1) * 4.0 - 1.0, (gl_VertexID & 2) * 2.0 - 1.0);
	vUV = pos * 0.5 + 0.5;
	gl_Position = vec4(pos, 0.0, 1.0);
}
)GLSL";

static const char* kCompositeFragSrc = R"GLSL(
#version 420 core
layout(binding = 0) uniform sampler2D uVkColor;
layout(binding = 1) uniform sampler2D uVkDepth;
layout(binding = 2) uniform sampler2D uVkNormal;
in vec2 vUV;
out vec4 outColor;
void main() {
	// Flip Y when sampling Vulkan top-down render output into OpenGL bottom-up framebuffer.
	// Also pre-divide shadowed terrain pixels by effS in-place so PrepareDecalShadows() needs 0 extra passes!
	vec2 uv = vec2(vUV.x, 1.0 - vUV.y);
	vec4 col = texture(uVkColor, uv);
	float meta = texture(uVkNormal, uv).a;
	if (meta >= 0.04 && meta < 0.45) {
		float sunVis = clamp((meta - 0.05) / 0.35, 0.0, 1.0);
		float tMax = max(col.r, max(col.g, col.b));
		float effS = max(mix(0.50, 1.0, sunVis), tMax);
		if (effS < 0.995) {
			col.rgb = clamp(col.rgb / effS, 0.0, 1.0);
		}
	}
	outColor = col;
	gl_FragDepth = texture(uVkDepth, uv).r;
}
)GLSL";

// Populates OpenGL's deferred map GeometryBuffer with Vulkan's exact per-pixel normals, depth & diffuse
// so BAR's GL4 widgets (gfx_deferred_rendering_GL4, gfx_decals_gl4, gfx_distortion_gl4) work 1:1 with OpenGL!
static const char* kGBufFillFragSrc = R"GLSL(
#version 420 core
layout(binding = 0) uniform sampler2D uVkColor;
layout(binding = 1) uniform sampler2D uVkDepth;
layout(binding = 2) uniform sampler2D uVkNormal;
in vec2 vUV;
layout(location = 0) out vec4 outNorm;
layout(location = 1) out vec4 outDiff;
void main() {
	vec2 uv = vec2(vUV.x, 1.0 - vUV.y);
	vec4 nrm = texture(uVkNormal, uv);
	outNorm = vec4(nrm.rgb, 1.0);
	outDiff = vec4(texture(uVkColor, uv).rgb, 1.0);
	// Keep model pixels strictly closer in modelGBuf than mapGBuf (required by BAR deferred bloom/lights/outlines!)
	gl_FragDepth = (nrm.a >= 0.45) ? 1.0 : texture(uVkDepth, uv).r;
}
)GLSL";

// Populates OpenGL's deferred model GeometryBuffer (norm, diff, spec, emit, misc + depth) from Vulkan
// so BAR's GL4 dynamic unit lights, deferred bloom (gfx_bloom_shader_deferred), and unit outlines work identically!
static const char* kModelGBufFillFragSrc = R"GLSL(
#version 420 core
layout(binding = 0) uniform sampler2D uVkColor;
layout(binding = 1) uniform sampler2D uVkDepth;
layout(binding = 2) uniform sampler2D uVkNormal;
in vec2 vUV;
layout(location = 0) out vec4 outNorm;
layout(location = 1) out vec4 outDiff;
layout(location = 2) out vec4 outSpec;
layout(location = 3) out vec4 outEmit;
layout(location = 4) out vec4 outMisc;
void main() {
	vec2 uv = vec2(vUV.x, 1.0 - vUV.y);
	vec4 nrm = texture(uVkNormal, uv);
	if (nrm.a >= 0.45) {
		vec3 col = texture(uVkColor, uv).rgb;
		float emitAmt = clamp((nrm.a - 0.50) * 2.0, 0.0, 1.0);
		outNorm = vec4(nrm.rgb, 1.0);
		outDiff = vec4(col, 1.0);
		outSpec = vec4(col * 0.25, 1.0);
		outEmit = vec4(col * (emitAmt * 1.45), emitAmt);
		outMisc = vec4(0.0, 1.0, 0.0, 1.0); // green=1 marks unit pixels for gfx_outline_shader_gl4
		gl_FragDepth = texture(uVkDepth, uv).r;
	} else {
		outNorm = vec4(0.0);
		outDiff = vec4(0.0);
		outSpec = vec4(0.0);
		outEmit = vec4(0.0);
		outMisc = vec4(0.0);
		gl_FragDepth = 1.0;
	}
}
)GLSL";

// Restores Vulkan's 3D unit/building/feature pixels on top of GL pre-unit passes (ground AO plates,
// ground decals, selection rings, range circles) to match OpenGL's exact Terrain -> PreUnit -> Models order
static const char* kModelOverlayFragSrc = R"GLSL(
#version 420 core
layout(binding = 0) uniform sampler2D uVkColor;
layout(binding = 1) uniform sampler2D uVkDepth;
layout(binding = 2) uniform sampler2D uVkNormal;
in vec2 vUV;
out vec4 outColor;
void main() {
	vec2 uv = vec2(vUV.x, 1.0 - vUV.y);
	if (texture(uVkNormal, uv).a < 0.45)
		discard;
	outColor = texture(uVkColor, uv);
	gl_FragDepth = texture(uVkDepth, uv).r;
}
)GLSL";

// Pre-divides shadowed terrain pixels by effS before decals draw so alpha-blended decals resolve to
// exact ((1-a)*(T/effS) + a*D)*effS = (1-a)*T + a*(effS*D) with zero double-darkening at decal edges!
static const char* kDecalShadowPrepFragSrc = R"GLSL(
#version 420 core
layout(binding = 0) uniform sampler2D uVkColor;
layout(binding = 2) uniform sampler2D uVkNormal;
in vec2 vUV;
out vec4 outColor;
void main() {
	vec2 uv = vec2(vUV.x, 1.0 - vUV.y);
	float meta = texture(uVkNormal, uv).a;
	if (meta < 0.04 || meta >= 0.45)
		discard;
	float sunVis = clamp((meta - 0.05) / 0.35, 0.0, 1.0);
	vec3 T = texture(uVkColor, uv).rgb;
	float tMax = max(T.r, max(T.g, T.b));
	float effS = max(mix(0.50, 1.0, sunVis), tMax);
	if (effS >= 0.995)
		discard;
	outColor = vec4(clamp(T / effS, 0.0, 1.0), 1.0);
}
)GLSL";

// Multiplies stencil==1 decal pixels by effS (exact decals_gl4 shadow factor, zero terrain double-darkening!)
static const char* kDecalShadowFragSrc = R"GLSL(
#version 420 core
layout(binding = 0) uniform sampler2D uVkColor;
layout(binding = 2) uniform sampler2D uVkNormal;
in vec2 vUV;
out vec4 outColor;
void main() {
	vec2 uv = vec2(vUV.x, 1.0 - vUV.y);
	float meta = texture(uVkNormal, uv).a;
	if (meta < 0.04 || meta >= 0.45)
		discard;
	float sunVis = clamp((meta - 0.05) / 0.35, 0.0, 1.0);
	vec3 T = texture(uVkColor, uv).rgb;
	float tMax = max(T.r, max(T.g, T.b));
	float effS = max(mix(0.50, 1.0, sunVis), tMax);
	if (effS >= 0.995)
		discard;
	outColor = vec4(effS, effS, effS, 1.0);
}
)GLSL";

// Restores bit-exact original Vulkan terrain color on stencil==0 pixels that were pre-divided before decals
static const char* kDecalShadowRestoreFragSrc = R"GLSL(
#version 420 core
layout(binding = 0) uniform sampler2D uVkColor;
layout(binding = 2) uniform sampler2D uVkNormal;
in vec2 vUV;
out vec4 outColor;
void main() {
	vec2 uv = vec2(vUV.x, 1.0 - vUV.y);
	float meta = texture(uVkNormal, uv).a;
	if (meta < 0.04 || meta >= 0.45)
		discard;
	float sunVis = clamp((meta - 0.05) / 0.35, 0.0, 1.0);
	vec3 T = texture(uVkColor, uv).rgb;
	float tMax = max(T.r, max(T.g, T.b));
	float effS = max(mix(0.50, 1.0, sunVis), tMax);
	if (effS >= 0.995)
		discard;
	outColor = vec4(T, 1.0);
}
)GLSL";

static GLuint CompileGLShader(GLenum type, const char* src)
{
	GLuint sh = glCreateShader(type);
	glShaderSource(sh, 1, &src, nullptr);
	glCompileShader(sh);
	GLint ok = 0;
	glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
	if (!ok) {
		char buf[1024];
		glGetShaderInfoLog(sh, sizeof(buf), nullptr, buf);
		LOG_L(L_ERROR, "[VkGLInterop] GL shader compile failed: %s", buf);
		glDeleteShader(sh);
		return 0;
	}
	return sh;
}

bool VkGLInterop::CreateCompositeShader()
{
	if (compositeProg != 0)
		return true;

	GLuint vs = CompileGLShader(GL_VERTEX_SHADER, kCompositeVertSrc);
	GLuint fs = CompileGLShader(GL_FRAGMENT_SHADER, kCompositeFragSrc);
	if (vs == 0 || fs == 0) {
		if (vs != 0) glDeleteShader(vs);
		if (fs != 0) glDeleteShader(fs);
		return false;
	}

	compositeProg = glCreateProgram();
	glAttachShader(compositeProg, vs);
	glAttachShader(compositeProg, fs);
	glLinkProgram(compositeProg);
	glDeleteShader(vs);
	glDeleteShader(fs);

	GLint ok = 0;
	glGetProgramiv(compositeProg, GL_LINK_STATUS, &ok);
	if (!ok) {
		char buf[1024];
		glGetProgramInfoLog(compositeProg, sizeof(buf), nullptr, buf);
		LOG_L(L_ERROR, "[VkGLInterop] GL composite program link failed: %s", buf);
		glDeleteProgram(compositeProg);
		compositeProg = 0;
		return false;
	}

	glGenVertexArrays(1, &compositeVao);

	// Also build lightweight deferred map + model G-buffer fill shaders for BAR Lua GL4 compatibility
	auto linkFillProg = [&](const char* fragSrc) -> GLuint {
		GLuint fvs = CompileGLShader(GL_VERTEX_SHADER, kCompositeVertSrc);
		GLuint ffs = CompileGLShader(GL_FRAGMENT_SHADER, fragSrc);
		GLuint prog = 0;
		if (fvs != 0 && ffs != 0) {
			prog = glCreateProgram();
			glAttachShader(prog, fvs);
			glAttachShader(prog, ffs);
			glLinkProgram(prog);
			GLint fok = 0;
			glGetProgramiv(prog, GL_LINK_STATUS, &fok);
			if (!fok) {
				glDeleteProgram(prog);
				prog = 0;
			}
		}
		if (fvs != 0) glDeleteShader(fvs);
		if (ffs != 0) glDeleteShader(ffs);
		return prog;
	};
	modelOverlayProg = linkFillProg(kModelOverlayFragSrc);
	decalShadowPrepProg = linkFillProg(kDecalShadowPrepFragSrc);
	decalShadowProg = linkFillProg(kDecalShadowFragSrc);
	decalShadowRestoreProg = linkFillProg(kDecalShadowRestoreFragSrc);
	gbufFillProg = linkFillProg(kGBufFillFragSrc);
	modelGBufFillProg = linkFillProg(kModelGBufFillFragSrc);
	return true;
}

bool VkGLInterop::Init(const VkContext& ctx, uint32_t w, uint32_t h)
{
	if (!CreateCompositeShader())
		return false;
	return Resize(ctx, w, h);
}

void VkGLInterop::DestroyTargets(const VkContext& ctx)
{
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr)
		ctx.fn.vkDeviceWaitIdle(ctx.device);

	for (uint32_t i = 0; i < NUM_SLOTS; ++i) {
		Slot& s = slots[i];
		if (s.glWaitSem != 0) { glDeleteSemaphoresEXT(1, &s.glWaitSem); s.glWaitSem = 0; }
		if (s.glSignalSem != 0) { glDeleteSemaphoresEXT(1, &s.glSignalSem); s.glSignalSem = 0; }
		if (s.glColorTex != 0) { glDeleteTextures(1, &s.glColorTex); s.glColorTex = 0; }
		if (s.glDepthTex != 0) { glDeleteTextures(1, &s.glDepthTex); s.glDepthTex = 0; }
		if (s.glNormalTex != 0) { glDeleteTextures(1, &s.glNormalTex); s.glNormalTex = 0; }
		if (s.glColorMem != 0) { glDeleteMemoryObjectsEXT(1, &s.glColorMem); s.glColorMem = 0; }
		if (s.glDepthMem != 0) { glDeleteMemoryObjectsEXT(1, &s.glDepthMem); s.glDepthMem = 0; }
		if (s.glNormalMem != 0) { glDeleteMemoryObjectsEXT(1, &s.glNormalMem); s.glNormalMem = 0; }

		if (s.vkDoneSem != VK_NULL_HANDLE) { ctx.fn.vkDestroySemaphore(ctx.device, s.vkDoneSem, nullptr); s.vkDoneSem = VK_NULL_HANDLE; }
		if (s.glDoneSem != VK_NULL_HANDLE) { ctx.fn.vkDestroySemaphore(ctx.device, s.glDoneSem, nullptr); s.glDoneSem = VK_NULL_HANDLE; }

		DestroyImage(ctx, s.colorImage);
		DestroyImage(ctx, s.depthImage);
		DestroyImage(ctx, s.normalImage);
		DestroyBuffer(ctx, s.fallbackColorStaging);
		DestroyBuffer(ctx, s.fallbackDepthStaging);
		DestroyBuffer(ctx, s.fallbackNormalStaging);
		s.firstFrame = true;
	}

	width = 0;
	height = 0;
	zeroCopyActive = false;
	hasSemaphores = false;
	modelGBufCleared = false;
}

bool VkGLInterop::Resize(const VkContext& ctx, uint32_t w, uint32_t h)
{
	if (w == 0 || h == 0)
		return false;
	if (w == width && h == height && slots[0].colorImage.image != VK_NULL_HANDLE)
		return true;

	DestroyTargets(ctx);

	width = w;
	height = h;

	const bool canZeroCopy = ctx.hasExternalMemoryFd
		&& (ctx.fn.vkGetMemoryFdKHR != nullptr)
		&& (GLAD_GL_EXT_memory_object != 0)
		&& (GLAD_GL_EXT_memory_object_fd != 0);

	const VkImageUsageFlags colorUsage =
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
		VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

	const VkImageUsageFlags depthUsage =
		VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
		VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

	if (canZeroCopy) {
		bool allMemOk = true;
		while (glGetError() != GL_NO_ERROR) {}

		for (uint32_t i = 0; i < NUM_SLOTS && allMemOk; ++i) {
			Slot& s = slots[i];
			bool ok = CreateImage2D(ctx, { w, h }, VK_FORMAT_R8G8B8A8_UNORM, colorUsage, VK_IMAGE_ASPECT_COLOR_BIT, s.colorImage, true, 1)
				&& CreateImage2D(ctx, { w, h }, VK_FORMAT_R32_SFLOAT, depthUsage, VK_IMAGE_ASPECT_COLOR_BIT, s.depthImage, true, 1)
				&& CreateImage2D(ctx, { w, h }, VK_FORMAT_R8G8B8A8_UNORM, colorUsage, VK_IMAGE_ASPECT_COLOR_BIT, s.normalImage, true, 1);

			if (ok) {
				int colorFd = -1;
				int depthFd = -1;
				int normalFd = -1;
				VkMemoryGetFdInfoKHR fdInfo{};
				fdInfo.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
				fdInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

				fdInfo.memory = s.colorImage.memory;
				ok = (ctx.fn.vkGetMemoryFdKHR(ctx.device, &fdInfo, &colorFd) == VK_SUCCESS && colorFd >= 0);
				if (ok) {
					fdInfo.memory = s.depthImage.memory;
					ok = (ctx.fn.vkGetMemoryFdKHR(ctx.device, &fdInfo, &depthFd) == VK_SUCCESS && depthFd >= 0);
				}
				if (ok) {
					fdInfo.memory = s.normalImage.memory;
					ok = (ctx.fn.vkGetMemoryFdKHR(ctx.device, &fdInfo, &normalFd) == VK_SUCCESS && normalFd >= 0);
				}

				if (ok) {
					glCreateMemoryObjectsEXT(1, &s.glColorMem);
					glCreateMemoryObjectsEXT(1, &s.glDepthMem);
					glCreateMemoryObjectsEXT(1, &s.glNormalMem);
					GLint dedicated = GL_TRUE;
					glMemoryObjectParameterivEXT(s.glColorMem, GL_DEDICATED_MEMORY_OBJECT_EXT, &dedicated);
					glMemoryObjectParameterivEXT(s.glDepthMem, GL_DEDICATED_MEMORY_OBJECT_EXT, &dedicated);
					glMemoryObjectParameterivEXT(s.glNormalMem, GL_DEDICATED_MEMORY_OBJECT_EXT, &dedicated);
					glImportMemoryFdEXT(s.glColorMem, s.colorImage.allocSize, GL_HANDLE_TYPE_OPAQUE_FD_EXT, colorFd);
					glImportMemoryFdEXT(s.glDepthMem, s.depthImage.allocSize, GL_HANDLE_TYPE_OPAQUE_FD_EXT, depthFd);
					glImportMemoryFdEXT(s.glNormalMem, s.normalImage.allocSize, GL_HANDLE_TYPE_OPAQUE_FD_EXT, normalFd);

					glGenTextures(1, &s.glColorTex);
					glBindTexture(GL_TEXTURE_2D, s.glColorTex);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_TILING_EXT, GL_OPTIMAL_TILING_EXT);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
					glTexStorageMem2DEXT(GL_TEXTURE_2D, 1, GL_RGBA8, w, h, s.glColorMem, 0);

					glGenTextures(1, &s.glDepthTex);
					glBindTexture(GL_TEXTURE_2D, s.glDepthTex);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_TILING_EXT, GL_OPTIMAL_TILING_EXT);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
					glTexStorageMem2DEXT(GL_TEXTURE_2D, 1, GL_R32F, w, h, s.glDepthMem, 0);

					glGenTextures(1, &s.glNormalTex);
					glBindTexture(GL_TEXTURE_2D, s.glNormalTex);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_TILING_EXT, GL_OPTIMAL_TILING_EXT);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
					glTexStorageMem2DEXT(GL_TEXTURE_2D, 1, GL_RGBA8, w, h, s.glNormalMem, 0);
					glBindTexture(GL_TEXTURE_2D, 0);

					ok = (glGetError() == GL_NO_ERROR);
				}
			}
			allMemOk &= ok;
		}

		if (allMemOk) {
			zeroCopyActive = true;
		} else {
			LOG_L(L_WARNING, "[VkGLInterop] GL external memory import reported error; falling back to staging");
			DestroyTargets(ctx);
			width = w;
			height = h;
		}

		// Optional zero-copy GPU semaphores (one pair per slot!)
		if (zeroCopyActive && ctx.hasExternalSemaphoreFd && ctx.fn.vkGetSemaphoreFdKHR != nullptr
			&& GLAD_GL_EXT_semaphore != 0 && GLAD_GL_EXT_semaphore_fd != 0)
		{
			bool allSemOk = true;
			VkExportSemaphoreCreateInfo expSemCi{};
			expSemCi.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
			expSemCi.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

			VkSemaphoreCreateInfo semCi{};
			semCi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
			semCi.pNext = &expSemCi;

			for (uint32_t i = 0; i < NUM_SLOTS && allSemOk; ++i) {
				Slot& s = slots[i];
				if (ctx.fn.vkCreateSemaphore(ctx.device, &semCi, nullptr, &s.vkDoneSem) == VK_SUCCESS
					&& ctx.fn.vkCreateSemaphore(ctx.device, &semCi, nullptr, &s.glDoneSem) == VK_SUCCESS)
				{
					int fdVkDone = -1, fdGlDone = -1;
					VkSemaphoreGetFdInfoKHR sfd{};
					sfd.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
					sfd.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
					sfd.semaphore = s.vkDoneSem;
					bool sOk = (ctx.fn.vkGetSemaphoreFdKHR(ctx.device, &sfd, &fdVkDone) == VK_SUCCESS && fdVkDone >= 0);
					if (sOk) {
						sfd.semaphore = s.glDoneSem;
						sOk = (ctx.fn.vkGetSemaphoreFdKHR(ctx.device, &sfd, &fdGlDone) == VK_SUCCESS && fdGlDone >= 0);
					}
					if (sOk) {
						glGenSemaphoresEXT(1, &s.glWaitSem);
						glGenSemaphoresEXT(1, &s.glSignalSem);
						glImportSemaphoreFdEXT(s.glWaitSem, GL_HANDLE_TYPE_OPAQUE_FD_EXT, fdVkDone);
						glImportSemaphoreFdEXT(s.glSignalSem, GL_HANDLE_TYPE_OPAQUE_FD_EXT, fdGlDone);
						allSemOk &= (glGetError() == GL_NO_ERROR);
					} else {
						allSemOk = false;
					}
				} else {
					allSemOk = false;
				}
			}
			hasSemaphores = allSemOk;
		}
	}

	if (!zeroCopyActive) {
		for (uint32_t i = 0; i < NUM_SLOTS; ++i) {
			Slot& s = slots[i];
			if (!CreateImage2D(ctx, { w, h }, VK_FORMAT_R8G8B8A8_UNORM, colorUsage, VK_IMAGE_ASPECT_COLOR_BIT, s.colorImage, false, 1)
				|| !CreateImage2D(ctx, { w, h }, VK_FORMAT_R32_SFLOAT, depthUsage, VK_IMAGE_ASPECT_COLOR_BIT, s.depthImage, false, 1)
				|| !CreateImage2D(ctx, { w, h }, VK_FORMAT_R8G8B8A8_UNORM, colorUsage, VK_IMAGE_ASPECT_COLOR_BIT, s.normalImage, false, 1)
				|| !CreateBuffer(ctx, VkDeviceSize(w) * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
					VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, s.fallbackColorStaging)
				|| !CreateBuffer(ctx, VkDeviceSize(w) * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
					VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, s.fallbackDepthStaging)
				|| !CreateBuffer(ctx, VkDeviceSize(w) * h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
					VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, s.fallbackNormalStaging))
			{
				DestroyTargets(ctx);
				return false;
			}

			glGenTextures(1, &s.glColorTex);
			glBindTexture(GL_TEXTURE_2D, s.glColorTex);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, w, h);

			glGenTextures(1, &s.glDepthTex);
			glBindTexture(GL_TEXTURE_2D, s.glDepthTex);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, w, h);

			glGenTextures(1, &s.glNormalTex);
			glBindTexture(GL_TEXTURE_2D, s.glNormalTex);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
			glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
			glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, w, h);
			glBindTexture(GL_TEXTURE_2D, 0);
		}
	}

	LOG("[VkGLInterop] Ready %ux%u x%u slots (zeroCopyVRAM=%d, gpuSemaphores=%d)",
		w, h, NUM_SLOTS, int(zeroCopyActive), int(hasSemaphores));
	return true;
}

void VkGLInterop::Destroy(const VkContext& ctx)
{
	DestroyTargets(ctx);
	if (compositeVao != 0) { glDeleteVertexArrays(1, &compositeVao); compositeVao = 0; }
	if (compositeProg != 0) { glDeleteProgram(compositeProg); compositeProg = 0; }
	if (modelOverlayProg != 0) { glDeleteProgram(modelOverlayProg); modelOverlayProg = 0; }
	if (decalShadowPrepProg != 0) { glDeleteProgram(decalShadowPrepProg); decalShadowPrepProg = 0; }
	if (decalShadowProg != 0) { glDeleteProgram(decalShadowProg); decalShadowProg = 0; }
	if (decalShadowRestoreProg != 0) { glDeleteProgram(decalShadowRestoreProg); decalShadowRestoreProg = 0; }
	if (gbufFillProg != 0) { glDeleteProgram(gbufFillProg); gbufFillProg = 0; }
	if (modelGBufFillProg != 0) { glDeleteProgram(modelGBufFillProg); modelGBufFillProg = 0; }
}

void VkGLInterop::CompositeToGL(const VkContext& ctx, uint32_t slotIdx, bool skipGBufFill, bool deferSignal)
{
	Slot& s = slots[slotIdx % NUM_SLOTS];
	if (compositeProg == 0 || s.glColorTex == 0 || s.glDepthTex == 0 || s.glNormalTex == 0)
		return;

	if (zeroCopyActive && hasSemaphores) {
		GLuint textures[3] = { s.glColorTex, s.glDepthTex, s.glNormalTex };
		GLenum srcLayouts[3] = { GL_LAYOUT_SHADER_READ_ONLY_EXT, GL_LAYOUT_SHADER_READ_ONLY_EXT, GL_LAYOUT_SHADER_READ_ONLY_EXT };
		glWaitSemaphoreEXT(s.glWaitSem, 0, nullptr, 3, textures, srcLayouts);
	} else if (!zeroCopyActive) {
		// Fallback staging readback
		glBindTexture(GL_TEXTURE_2D, s.glColorTex);
		glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, s.fallbackColorStaging.mapped);
		glBindTexture(GL_TEXTURE_2D, s.glDepthTex);
		glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RED, GL_FLOAT, s.fallbackDepthStaging.mapped);
		glBindTexture(GL_TEXTURE_2D, s.glNormalTex);
		glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, s.fallbackNormalStaging.mapped);
		glBindTexture(GL_TEXTURE_2D, 0);
	}

	// Preserve GL state touched by composite pass
	GLint prevProg = 0, prevVao = 0, prevActiveTex = 0;
	GLint prevTex0 = 0, prevTex1 = 0, prevTex2 = 0;
	GLint prevSamp0 = 0, prevSamp1 = 0, prevSamp2 = 0;
	GLint prevDepthFunc = GL_LESS;
	GLboolean prevDepthTest = glIsEnabled(GL_DEPTH_TEST);
	GLboolean prevBlend = glIsEnabled(GL_BLEND);
	GLboolean prevCull = glIsEnabled(GL_CULL_FACE);
	GLboolean prevScissor = glIsEnabled(GL_SCISSOR_TEST);
	GLboolean prevDepthMask = GL_TRUE;

	glGetIntegerv(GL_CURRENT_PROGRAM, &prevProg);
	glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVao);
	glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);
	glGetIntegerv(GL_DEPTH_FUNC, &prevDepthFunc);
	glGetBooleanv(GL_DEPTH_WRITEMASK, &prevDepthMask);

	glActiveTexture(GL_TEXTURE0);
	glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex0);
	glGetIntegerv(GL_SAMPLER_BINDING, &prevSamp0);
	glBindSampler(0, 0);
	glBindTexture(GL_TEXTURE_2D, s.glColorTex);

	glActiveTexture(GL_TEXTURE1);
	glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex1);
	glGetIntegerv(GL_SAMPLER_BINDING, &prevSamp1);
	glBindSampler(1, 0);
	glBindTexture(GL_TEXTURE_2D, s.glDepthTex);

	glActiveTexture(GL_TEXTURE2);
	glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex2);
	glGetIntegerv(GL_SAMPLER_BINDING, &prevSamp2);
	glBindSampler(2, 0);
	glBindTexture(GL_TEXTURE_2D, s.glNormalTex);

	glDisable(GL_BLEND);
	glDisable(GL_CULL_FACE);
	glDisable(GL_SCISSOR_TEST);
	glEnable(GL_DEPTH_TEST);
	glDepthMask(GL_TRUE);
	glDepthFunc(GL_ALWAYS);

	glUseProgram(compositeProg);
	glBindVertexArray(compositeVao);
	glDrawArrays(GL_TRIANGLES, 0, 3);

	// Populate BOTH OpenGL deferred map & model GeometryBuffers with Vulkan's real per-pixel normals,
	// diffuse, emissive, outline mask, and exact depth so ALL BAR GL4 deferred effects work 1:1 with OpenGL!
	if (!skipGBufFill && gbufFillProg != 0) {
		GLint prevDrawFbo = 0, prevReadFbo = 0;
		glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevDrawFbo);
		glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prevReadFbo);

		if (readMap != nullptr && readMap->GetGroundDrawer() != nullptr) {
			GL::GeometryBuffer* mapGBuf = readMap->GetGroundDrawer()->GetGeometryBuffer();
			if (mapGBuf != nullptr && mapGBuf->Valid() && mapGBuf->HasAttachments()) {
				mapGBuf->Bind();
				static constexpr GLenum mapDrawBufs[2] = {
					GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1
				};
				glDrawBuffers(2, mapDrawBufs);
				glUseProgram(gbufFillProg);
				glDrawArrays(GL_TRIANGLES, 0, 3);
				mapGBuf->UnBind();
			}
		}

		if (modelGBufFillProg != 0) {
			GL::GeometryBuffer* modelGBuf = CModelDrawerConcept::GetGeometryBuffer();
			if (modelGBuf != nullptr && modelGBuf->Valid() && modelGBuf->HasAttachments()) {
				modelGBuf->Bind();
				static constexpr GLenum modelDrawBufs[5] = {
					GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2,
					GL_COLOR_ATTACHMENT3, GL_COLOR_ATTACHMENT4
				};
				glDrawBuffers(5, modelDrawBufs);
				glUseProgram(modelGBufFillProg);
				glDrawArrays(GL_TRIANGLES, 0, 3);
				modelGBuf->UnBind();
			}
		}

		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, static_cast<GLuint>(prevDrawFbo));
		glBindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(prevReadFbo));
	}

	// Restore GL state
	glBindVertexArray(prevVao);
	glUseProgram(prevProg);
	glDepthFunc(prevDepthFunc);
	glDepthMask(prevDepthMask);
	if (!prevDepthTest) glDisable(GL_DEPTH_TEST);
	if (prevBlend) glEnable(GL_BLEND);
	if (prevCull) glEnable(GL_CULL_FACE);
	if (prevScissor) glEnable(GL_SCISSOR_TEST);

	glActiveTexture(GL_TEXTURE2);
	glBindTexture(GL_TEXTURE_2D, prevTex2);
	glBindSampler(2, static_cast<GLuint>(prevSamp2));
	glActiveTexture(GL_TEXTURE1);
	glBindTexture(GL_TEXTURE_2D, prevTex1);
	glBindSampler(1, static_cast<GLuint>(prevSamp1));
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, prevTex0);
	glBindSampler(0, static_cast<GLuint>(prevSamp0));
	glActiveTexture(prevActiveTex);

	if (!deferSignal && zeroCopyActive && hasSemaphores) {
		GLuint textures[3] = { s.glColorTex, s.glDepthTex, s.glNormalTex };
		GLenum dstLayouts[3] = { GL_LAYOUT_GENERAL_EXT, GL_LAYOUT_GENERAL_EXT, GL_LAYOUT_GENERAL_EXT };
		glSignalSemaphoreEXT(s.glSignalSem, 0, nullptr, 3, textures, dstLayouts);
		glFlush();
		s.firstFrame = false;
	}
}

void VkGLInterop::PrepareDecalShadows(const VkContext& ctx, uint32_t slotIdx)
{
	// Merged directly into kCompositeFragSrc (zero extra full-screen 1080p GL pass!)
	(void)ctx;
	(void)slotIdx;
}

void VkGLInterop::CompositeDecalShadows(const VkContext& ctx, uint32_t slotIdx)
{
	Slot& s = slots[slotIdx % NUM_SLOTS];
	if (decalShadowProg == 0 || decalShadowRestoreProg == 0 || s.glColorTex == 0 || s.glNormalTex == 0)
		return;

	GLint prevProg = 0, prevVao = 0, prevActiveTex = 0;
	GLint prevTex0 = 0, prevSamp0 = 0, prevTex2 = 0, prevSamp2 = 0;
	GLint prevBlendSrcRgb = GL_SRC_ALPHA, prevBlendDstRgb = GL_ONE_MINUS_SRC_ALPHA;
	GLint prevBlendSrcA = GL_SRC_ALPHA, prevBlendDstA = GL_ONE_MINUS_SRC_ALPHA;
	GLboolean prevDepthTest = glIsEnabled(GL_DEPTH_TEST);
	GLboolean prevBlend = glIsEnabled(GL_BLEND);
	GLboolean prevCull = glIsEnabled(GL_CULL_FACE);
	GLboolean prevScissor = glIsEnabled(GL_SCISSOR_TEST);
	GLboolean prevDepthMask = GL_TRUE;

	glGetIntegerv(GL_CURRENT_PROGRAM, &prevProg);
	glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVao);
	glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);
	glGetIntegerv(GL_BLEND_SRC_RGB, &prevBlendSrcRgb);
	glGetIntegerv(GL_BLEND_DST_RGB, &prevBlendDstRgb);
	glGetIntegerv(GL_BLEND_SRC_ALPHA, &prevBlendSrcA);
	glGetIntegerv(GL_BLEND_DST_ALPHA, &prevBlendDstA);
	glGetBooleanv(GL_DEPTH_WRITEMASK, &prevDepthMask);

	glActiveTexture(GL_TEXTURE0);
	glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex0);
	glGetIntegerv(GL_SAMPLER_BINDING, &prevSamp0);
	glBindSampler(0, 0);
	glBindTexture(GL_TEXTURE_2D, s.glColorTex);

	glActiveTexture(GL_TEXTURE2);
	glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex2);
	glGetIntegerv(GL_SAMPLER_BINDING, &prevSamp2);
	glBindSampler(2, 0);
	glBindTexture(GL_TEXTURE_2D, s.glNormalTex);

	glDisable(GL_DEPTH_TEST);
	glDepthMask(GL_FALSE);
	glDisable(GL_CULL_FACE);
	glDisable(GL_SCISSOR_TEST);

	glBindVertexArray(compositeVao);

	// 1) Multiply stencil==1 decal pixels by effS: ((1-a)*(T/effS) + a*D) * effS = (1-a)*T + a*(effS*D)
	glStencilFunc(GL_EQUAL, 1, 0xFF);
	glEnable(GL_BLEND);
	glBlendFunc(GL_DST_COLOR, GL_ZERO);
	glUseProgram(decalShadowProg);
	glDrawArrays(GL_TRIANGLES, 0, 3);

	// 2) Restore bit-exact original Vulkan terrain on stencil==0 shadowed terrain pixels
	glStencilFunc(GL_EQUAL, 0, 0xFF);
	glDisable(GL_BLEND);
	glUseProgram(decalShadowRestoreProg);
	glDrawArrays(GL_TRIANGLES, 0, 3);

	glBindVertexArray(prevVao);
	glUseProgram(prevProg);
	glBlendFuncSeparate(prevBlendSrcRgb, prevBlendDstRgb, prevBlendSrcA, prevBlendDstA);
	if (prevBlend) glEnable(GL_BLEND);
	else glDisable(GL_BLEND);
	glDepthMask(prevDepthMask);
	if (prevDepthTest) glEnable(GL_DEPTH_TEST);
	if (prevCull) glEnable(GL_CULL_FACE);
	if (prevScissor) glEnable(GL_SCISSOR_TEST);

	glActiveTexture(GL_TEXTURE2);
	glBindTexture(GL_TEXTURE_2D, prevTex2);
	glBindSampler(2, static_cast<GLuint>(prevSamp2));
	glActiveTexture(GL_TEXTURE0);
	glBindTexture(GL_TEXTURE_2D, prevTex0);
	glBindSampler(0, static_cast<GLuint>(prevSamp0));
	glActiveTexture(prevActiveTex);
}

void VkGLInterop::CompositeModelsOverPreUnit(const VkContext& ctx, uint32_t slotIdx)
{
	Slot& s = slots[slotIdx % NUM_SLOTS];
	if (modelOverlayProg != 0 && s.glColorTex != 0 && s.glDepthTex != 0 && s.glNormalTex != 0) {
		GLint prevProg = 0, prevVao = 0, prevActiveTex = 0;
		GLint prevTex0 = 0, prevTex1 = 0, prevTex2 = 0;
		GLint prevSamp0 = 0, prevSamp1 = 0, prevSamp2 = 0;
		GLint prevDepthFunc = GL_LESS;
		GLboolean prevDepthTest = glIsEnabled(GL_DEPTH_TEST);
		GLboolean prevBlend = glIsEnabled(GL_BLEND);
		GLboolean prevCull = glIsEnabled(GL_CULL_FACE);
		GLboolean prevScissor = glIsEnabled(GL_SCISSOR_TEST);
		GLboolean prevStencil = glIsEnabled(GL_STENCIL_TEST);
		GLboolean prevDepthMask = GL_TRUE;

		glGetIntegerv(GL_CURRENT_PROGRAM, &prevProg);
		glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVao);
		glGetIntegerv(GL_ACTIVE_TEXTURE, &prevActiveTex);
		glGetIntegerv(GL_DEPTH_FUNC, &prevDepthFunc);
		glGetBooleanv(GL_DEPTH_WRITEMASK, &prevDepthMask);

		glActiveTexture(GL_TEXTURE0);
		glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex0);
		glGetIntegerv(GL_SAMPLER_BINDING, &prevSamp0);
		glBindSampler(0, 0);
		glBindTexture(GL_TEXTURE_2D, s.glColorTex);

		glActiveTexture(GL_TEXTURE1);
		glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex1);
		glGetIntegerv(GL_SAMPLER_BINDING, &prevSamp1);
		glBindSampler(1, 0);
		glBindTexture(GL_TEXTURE_2D, s.glDepthTex);

		glActiveTexture(GL_TEXTURE2);
		glGetIntegerv(GL_TEXTURE_BINDING_2D, &prevTex2);
		glGetIntegerv(GL_SAMPLER_BINDING, &prevSamp2);
		glBindSampler(2, 0);
		glBindTexture(GL_TEXTURE_2D, s.glNormalTex);

		glDisable(GL_BLEND);
		glDisable(GL_CULL_FACE);
		glDisable(GL_SCISSOR_TEST);
		glDisable(GL_STENCIL_TEST);
		glEnable(GL_DEPTH_TEST);
		glDepthMask(GL_TRUE);
		glDepthFunc(GL_ALWAYS);

		glUseProgram(modelOverlayProg);
		glBindVertexArray(compositeVao);
		glDrawArrays(GL_TRIANGLES, 0, 3);

		glBindVertexArray(prevVao);
		glUseProgram(prevProg);
		glDepthFunc(prevDepthFunc);
		glDepthMask(prevDepthMask);
		if (!prevDepthTest) glDisable(GL_DEPTH_TEST);
		if (prevBlend) glEnable(GL_BLEND);
		if (prevCull) glEnable(GL_CULL_FACE);
		if (prevScissor) glEnable(GL_SCISSOR_TEST);
		if (prevStencil) glEnable(GL_STENCIL_TEST);

		glActiveTexture(GL_TEXTURE2);
		glBindTexture(GL_TEXTURE_2D, prevTex2);
		glBindSampler(2, static_cast<GLuint>(prevSamp2));
		glActiveTexture(GL_TEXTURE1);
		glBindTexture(GL_TEXTURE_2D, prevTex1);
		glBindSampler(1, static_cast<GLuint>(prevSamp1));
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, prevTex0);
		glBindSampler(0, static_cast<GLuint>(prevSamp0));
		glActiveTexture(prevActiveTex);
	}

	if (zeroCopyActive && hasSemaphores) {
		GLuint textures[3] = { s.glColorTex, s.glDepthTex, s.glNormalTex };
		GLenum dstLayouts[3] = { GL_LAYOUT_GENERAL_EXT, GL_LAYOUT_GENERAL_EXT, GL_LAYOUT_GENERAL_EXT };
		glSignalSemaphoreEXT(s.glSignalSem, 0, nullptr, 3, textures, dstLayouts);
		glFlush();
		s.firstFrame = false;
	}
}

} // namespace RecoilVk

#endif // HEADLESS
