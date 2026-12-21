/*-------------------------------------------------------------------------
 *
 * VkGLShim.h
 *	  Zero-OpenGL GLAD shim interface redirecting GL calls to Vulkan.
 *
 * When the user runs with VulkanRenderer=1, the engine never creates an
 * OpenGL context. Instead, Install() replaces the global GLAD function
 * pointers (glBindTexture, glDrawArrays, glBegin/glEnd, glUseProgram,
 * etc.) with pure-CPU/Vulkan implementations in VkGLShim.cpp.
 *
 * Existing engine code (fonts, minimap, HUD, display lists) and LuaUI
 * widgets continue calling the same GL functions unchanged:
 *   - Legacy 2D/3D immediate calls and built-in shaders feed
 *     VkOverlayRenderer.
 *   - GLSL 4.x (and supported compatibility) shaders compile and run
 *     natively through VkGL4Runtime.
 *   - Virtual GL texture IDs map in O(1) to VkTextureCache bindless
 *     slots via GetBindlessSlot().
 *
 * When VulkanRenderer=0, Install() is never called and stock OpenGL runs
 * completely untouched.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/Rendering/Vulkan/VkGLShim.h
 *
 *-------------------------------------------------------------------------
 */

#pragma once

#ifndef HEADLESS

#include "Rendering/GL/myGL.h"
#include <cstdint>
#include <vector>

class CVkRenderer;

namespace RecoilVk {
namespace VkGLShim {

// Installs a 100% Zero-OpenGL Vulkan backend directly into GLAD's function pointers.
// Called ONLY when VulkanRenderer=1 (zero SDL_WINDOW_OPENGL / zero SDL_GL_CreateContext).
// Never called when VulkanRenderer=0 (stock OpenGL stays 100% untouched).
void Install(CVkRenderer* renderer);
void Uninstall();
bool IsActive();

// O(1) zero-copy resolution from a virtual GL texture ID to its live Vulkan bindless slot.
uint32_t GetBindlessSlot(GLuint glTexId, uint32_t fallbackSlot = 0u);
bool GetLayerBindlessSlots(GLuint glTexId, std::vector<uint32_t>& outSlots);
bool GetTextureDims(GLuint glTexId, uint32_t& outW, uint32_t& outH);
bool IsTextureAlphaOnly(GLuint glTexId);
const std::vector<uint8_t>* GetBufferCpuData(GLuint glBufId);

// Direct fast paths for hot LuaUI primitives (skips glBegin/glEnd state machine when not recording a display list)
bool SubmitTexRectFast(float x1, float y1, float x2, float y2, float s1, float t1, float s2, float t2);
bool SubmitRectFast(float x1, float y1, float x2, float y2);

// Called at swap boundary to clear per-frame transient flags if needed.
void NotifyFramePresented();

} // namespace VkGLShim
} // namespace RecoilVk

#endif // HEADLESS
