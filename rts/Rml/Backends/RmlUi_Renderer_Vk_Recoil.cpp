/*-------------------------------------------------------------------------
 *
 * RmlUi_Renderer_Vk_Recoil.cpp
 *    Implementation of the native Vulkan RmlUi RenderInterface.
 *
 * See RmlUi_Renderer_Vk_Recoil.h for the high-level design.  One subtle
 * detail to notice is how textures are tagged:
 *    RmlUi stores every texture handle as an opaque integer.  Handles
 *    uploaded directly into VkTextureCache have bit 31 set
 *    (kVkDirectTexTag) so RenderGeometry and ReleaseTexture can tell them
 *    apart from legacy OpenGL texture IDs without needing an extra map.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 *-------------------------------------------------------------------------
 */

#ifndef HEADLESS

#include "RmlUi_Renderer_Vk_Recoil.h"

#include "Rendering/Textures/Bitmap.h"
#include "Rendering/Vulkan/VkOverlayRenderer.h"
#include "Rendering/Vulkan/VkRenderer.h"
#include "System/Log/ILog.h"

#include <algorithm>
#include <cstring>

using namespace RecoilVk;

static constexpr Rml::TextureHandle kVkDirectTexTag = (Rml::TextureHandle(1) << 31);

RenderInterface_Vk_Recoil::RenderInterface_Vk_Recoil()
{
	valid = vkRenderer.IsZeroGLMode();
	if (valid) {
		LOG("[RmlUi::Vk] Native Vulkan 1.4 RmlUi RenderInterface active (zero OpenGL)");
	}
}

RenderInterface_Vk_Recoil::~RenderInterface_Vk_Recoil()
{
	geometries.clear();
	freeGeomIds.clear();
}

void RenderInterface_Vk_Recoil::UpdateProjection()
{
	const float w = static_cast<float>(std::max(1, viewport_width));
	const float h = static_cast<float>(std::max(1, viewport_height));
	// Direct Vulkan NDC orthographic projection:
	//   x in [0, w] -> [-1, +1]
	//   y in [0, h] -> [-1, +1] (Vulkan top-down: y=0 at top=-1, y=h at bottom=+1)
	//   z = 0
	projection = Rml::Matrix4f::Identity();
	projection[0][0] =  2.0f / w;
	projection[1][1] =  2.0f / h;
	projection[2][2] =  1.0f;
	projection[3][0] = -1.0f;
	projection[3][1] = -1.0f;
	projection[3][2] =  0.0f;
	projection[3][3] =  1.0f;
}

void RenderInterface_Vk_Recoil::SetViewport(int width, int height, int offset_x, int offset_y)
{
	viewport_width = std::max(1, width);
	viewport_height = std::max(1, height);
	viewport_offset_x = offset_x;
	viewport_offset_y = offset_y;
	UpdateProjection();
	if (!has_custom_transform) {
		transform = projection;
	}
}

void RenderInterface_Vk_Recoil::BeginFrame()
{
	UpdateProjection();
	transform = projection;
	has_custom_transform = false;
	scissor_enabled = false;
	scissor_region = Rml::Rectanglei::MakeInvalid();
}

void RenderInterface_Vk_Recoil::EndFrame()
{
	scissor_enabled = false;
	scissor_region = Rml::Rectanglei::MakeInvalid();
}

void RenderInterface_Vk_Recoil::Clear()
{
	// No-op: RmlUi composites on top of the live Vulkan world/background
}

/*
 * CompileGeometry
 *    Converts RmlUi's vertex/index buffers into VkUiVertex arrays stored
 *    in a reusable handle table (index 0 is kept reserved as "invalid").
 */
Rml::CompiledGeometryHandle RenderInterface_Vk_Recoil::CompileGeometry(
	Rml::Span<const Rml::Vertex> vertices,
	Rml::Span<const int> indices
)
{
	if (vertices.empty() || indices.empty())
		return {};

	uintptr_t id = 0;
	if (!freeGeomIds.empty()) {
		id = freeGeomIds.back();
		freeGeomIds.pop_back();
	} else {
		if (geometries.empty())
			geometries.resize(1); // Reserve 0 as invalid handle
		id = geometries.size();
		geometries.emplace_back();
	}

	CompiledGeom& g = geometries[id];
	g.vkVerts.resize(vertices.size());
	for (size_t i = 0; i < vertices.size(); ++i) {
		const Rml::Vertex& rv = vertices[i];
		VkUiVertex& dst = g.vkVerts[i];
		dst.x = rv.position.x;
		dst.y = rv.position.y;
		dst.z = 0.0f;
		dst.u = rv.tex_coord.x;
		dst.v = rv.tex_coord.y;
		dst.rgba = static_cast<uint32_t>(rv.colour.red)
			| (static_cast<uint32_t>(rv.colour.green) << 8u)
			| (static_cast<uint32_t>(rv.colour.blue)  << 16u)
			| (static_cast<uint32_t>(rv.colour.alpha) << 24u);
	}
	g.indices.resize(indices.size());
	for (size_t i = 0; i < indices.size(); ++i) {
		g.indices[i] = static_cast<uint32_t>(std::max(0, indices[i]));
	}
	g.alive = true;
	return static_cast<Rml::CompiledGeometryHandle>(id);
}

/*
 * RenderGeometry
 *    Queues one previously compiled UI mesh into VkOverlayRenderer with
 *    its per-draw translation, texture (or solid fallback), and optional
 *    screen-space scissor rectangle.
 */
void RenderInterface_Vk_Recoil::RenderGeometry(
	Rml::CompiledGeometryHandle handle,
	Rml::Vector2f translation,
	Rml::TextureHandle texture
)
{
	if (!valid || handle == 0)
		return;

	const uintptr_t id = static_cast<uintptr_t>(handle);
	if (id >= geometries.size() || !geometries[id].alive)
		return;
	const CompiledGeom& g = geometries[id];
	if (g.vkVerts.empty() || g.indices.empty())
		return;

	// Build translated MVP = transform * Translate(translation.x, translation.y, 0)
	const Rml::Matrix4f mvp = transform * Rml::Matrix4f::Translate(translation.x, translation.y, 0.0f);

	VkOverlayDrawDesc desc{};
	std::memcpy(desc.mvp, mvp.data(), sizeof(desc.mvp));
	desc.colorMod[0] = 1.0f;
	desc.colorMod[1] = 1.0f;
	desc.colorMod[2] = 1.0f;
	desc.colorMod[3] = 1.0f;
	desc.topology = VkUiTopology::Triangles;
	// RmlUi vertices carry premultiplied RGBA colors!
	desc.blend = VkUiBlend::PremulAlpha;
	desc.depth = VkUiDepth::Off;
	desc.flags = 0u; // projection is already native Vulkan top-down NDC

	if (texture != 0) {
		uint32_t slot = VkTextureCache::FALLBACK_WHITE;
		if ((texture & kVkDirectTexTag) != 0) {
			slot = static_cast<uint32_t>(texture & ~kVkDirectTexTag);
		} else {
			slot = vkRenderer.ResolveGLTexToBindlessSlot(static_cast<uint32_t>(texture), VkTextureCache::FALLBACK_WHITE);
		}
		desc.texSlot = slot;
		desc.mode = VkUiMode::TexPremulRGBA;
	} else {
		desc.texSlot = VkTextureCache::FALLBACK_WHITE;
		desc.mode = VkUiMode::Solid;
	}

	if (scissor_enabled && scissor_region.Valid()) {
		const int x0 = std::clamp(scissor_region.Left() + viewport_offset_x, 0, viewport_width);
		const int y0 = std::clamp(scissor_region.Top()  + viewport_offset_y, 0, viewport_height);
		const int x1 = std::clamp(scissor_region.Right()  + viewport_offset_x, x0, viewport_width);
		const int y1 = std::clamp(scissor_region.Bottom() + viewport_offset_y, y0, viewport_height);
		desc.hasScissor = true;
		desc.scissor.offset = { x0, y0 };
		desc.scissor.extent = { static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0) };
	}

	vkRenderer.GetOverlayRenderer().SubmitIndexed(
		desc,
		g.vkVerts.data(),
		static_cast<uint32_t>(g.vkVerts.size()),
		g.indices.data(),
		static_cast<uint32_t>(g.indices.size())
	);
}

void RenderInterface_Vk_Recoil::ReleaseGeometry(Rml::CompiledGeometryHandle handle)
{
	const uintptr_t id = static_cast<uintptr_t>(handle);
	if (id > 0 && id < geometries.size() && geometries[id].alive) {
		geometries[id].alive = false;
		geometries[id].vkVerts.clear();
		geometries[id].indices.clear();
		freeGeomIds.push_back(id);
	}
}

/*
 * LoadTexture
 *    Decodes an image file from disk/VFS and premultiplies RGB by alpha
 *    on the CPU so it blends cleanly with RmlUi's premultiplied pipeline.
 */
Rml::TextureHandle RenderInterface_Vk_Recoil::LoadTexture(Rml::Vector2i& texture_dimensions, const Rml::String& source)
{
	CBitmap bmp;
	if (!bmp.Load(source)) {
		return {};
	}
	texture_dimensions.x = bmp.xsize;
	texture_dimensions.y = bmp.ysize;

	// Premultiply alpha on CPU to match RmlUi's premultiplied blending convention cleanly!
	if (bmp.channels == 4 && bmp.GetRawMem() != nullptr && bmp.xsize > 0 && bmp.ysize > 0) {
		const size_t pxCount = static_cast<size_t>(bmp.xsize) * static_cast<size_t>(bmp.ysize);
		std::vector<uint8_t> premul(pxCount * 4u);
		const uint8_t* src = bmp.GetRawMem();
		for (size_t i = 0; i < pxCount; ++i) {
			const uint32_t a = src[i * 4u + 3u];
			premul[i * 4u + 0u] = static_cast<uint8_t>((static_cast<uint32_t>(src[i * 4u + 0u]) * a + 127u) / 255u);
			premul[i * 4u + 1u] = static_cast<uint8_t>((static_cast<uint32_t>(src[i * 4u + 1u]) * a + 127u) / 255u);
			premul[i * 4u + 2u] = static_cast<uint8_t>((static_cast<uint32_t>(src[i * 4u + 2u]) * a + 127u) / 255u);
			premul[i * 4u + 3u] = static_cast<uint8_t>(a);
		}
		const uint32_t slot = vkRenderer.GetTextureCache().UploadRawTexture(
			vkRenderer.GetContext(),
			premul.data(),
			static_cast<uint32_t>(bmp.xsize),
			static_cast<uint32_t>(bmp.ysize),
			4u,
			VK_FORMAT_R8G8B8A8_UNORM,
			true,
			false
		);
		if (slot >= VkTextureCache::FIRST_DYNAMIC_SLOT) {
			return kVkDirectTexTag | static_cast<Rml::TextureHandle>(slot);
		}
	}

	return static_cast<Rml::TextureHandle>(bmp.CreateTexture());
}

/*
 * GenerateTexture
 *    Uploads raw RGBA8 pixels generated by RmlUi itself (most commonly
 *    font glyph atlases) into a dynamic bindless slot.
 */
Rml::TextureHandle RenderInterface_Vk_Recoil::GenerateTexture(
	Rml::Span<const Rml::byte> source_data,
	Rml::Vector2i source_dimensions
)
{
	if (source_data.empty() || source_dimensions.x <= 0 || source_dimensions.y <= 0)
		return {};

	const uint32_t slot = vkRenderer.GetTextureCache().UploadRawTexture(
		vkRenderer.GetContext(),
		source_data.data(),
		static_cast<uint32_t>(source_dimensions.x),
		static_cast<uint32_t>(source_dimensions.y),
		4u,
		VK_FORMAT_R8G8B8A8_UNORM,
		false,
		false
	);
	if (slot < VkTextureCache::FIRST_DYNAMIC_SLOT)
		return {};

	return kVkDirectTexTag | static_cast<Rml::TextureHandle>(slot);
}

void RenderInterface_Vk_Recoil::ReleaseTexture(Rml::TextureHandle texture_handle)
{
	if (texture_handle == 0)
		return;
	if ((texture_handle & kVkDirectTexTag) != 0) {
		const uint32_t slot = static_cast<uint32_t>(texture_handle & ~kVkDirectTexTag);
		vkRenderer.GetTextureCache().ReleaseSlot(vkRenderer.GetContext(), slot);
	} else {
		GLuint glTex = static_cast<GLuint>(texture_handle);
		glDeleteTextures(1, &glTex);
	}
}

void RenderInterface_Vk_Recoil::EnableScissorRegion(bool enable)
{
	scissor_enabled = enable;
	if (!enable) {
		scissor_region = Rml::Rectanglei::MakeInvalid();
	}
}

void RenderInterface_Vk_Recoil::SetScissorRegion(Rml::Rectanglei region)
{
	scissor_region = region;
	scissor_enabled = region.Valid();
}

void RenderInterface_Vk_Recoil::SetTransform(const Rml::Matrix4f* new_transform)
{
	if (new_transform != nullptr) {
		transform = projection * (*new_transform);
		has_custom_transform = true;
	} else {
		transform = projection;
		has_custom_transform = false;
	}
}

void RenderInterface_Vk_Recoil::EnableClipMask(bool enable)
{
	if (enable) {
		static bool warned = false;
		if (!warned) {
			warned = true;
			LOG_L(L_WARNING, "[RmlUi::Vk] Clip masks (EnableClipMask) are not yet implemented in the Vulkan backend");
		}
	}
}

void RenderInterface_Vk_Recoil::RenderToClipMask(
	Rml::ClipMaskOperation /*operation*/,
	Rml::CompiledGeometryHandle /*geometry*/,
	Rml::Vector2f /*translation*/
)
{
	static bool warned = false;
	if (!warned) {
		warned = true;
		LOG_L(L_WARNING, "[RmlUi::Vk] Clip masks (RenderToClipMask) are not yet implemented in the Vulkan backend");
	}
}

Rml::LayerHandle RenderInterface_Vk_Recoil::PushLayer()
{
	static bool warned = false;
	if (!warned) {
		warned = true;
		LOG_L(L_WARNING, "[RmlUi::Vk] Offscreen layers (PushLayer) are not yet implemented in the Vulkan backend");
	}
	return {};
}

void RenderInterface_Vk_Recoil::CompositeLayers(
	Rml::LayerHandle /*source*/,
	Rml::LayerHandle /*destination*/,
	Rml::BlendMode /*blend_mode*/,
	Rml::Span<const Rml::CompiledFilterHandle> /*filters*/
)
{
	static bool warned = false;
	if (!warned) {
		warned = true;
		LOG_L(L_WARNING, "[RmlUi::Vk] Layer compositing (CompositeLayers) is not yet implemented in the Vulkan backend");
	}
}

void RenderInterface_Vk_Recoil::PopLayer()
{
	static bool warned = false;
	if (!warned) {
		warned = true;
		LOG_L(L_WARNING, "[RmlUi::Vk] Offscreen layers (PopLayer) are not yet implemented in the Vulkan backend");
	}
}

Rml::TextureHandle RenderInterface_Vk_Recoil::SaveLayerAsTexture()
{
	static bool warned = false;
	if (!warned) {
		warned = true;
		LOG_L(L_WARNING, "[RmlUi::Vk] SaveLayerAsTexture is not yet implemented in the Vulkan backend");
	}
	return {};
}

Rml::CompiledFilterHandle RenderInterface_Vk_Recoil::SaveLayerAsMaskImage()
{
	static bool warned = false;
	if (!warned) {
		warned = true;
		LOG_L(L_WARNING, "[RmlUi::Vk] SaveLayerAsMaskImage is not yet implemented in the Vulkan backend");
	}
	return {};
}

Rml::CompiledFilterHandle RenderInterface_Vk_Recoil::CompileFilter(const Rml::String& name, const Rml::Dictionary& /*parameters*/)
{
	static bool warned = false;
	if (!warned) {
		warned = true;
		LOG_L(L_WARNING, "[RmlUi::Vk] CSS filters (CompileFilter '%s') are not yet implemented in the Vulkan backend", name.c_str());
	}
	return {};
}

void RenderInterface_Vk_Recoil::ReleaseFilter(Rml::CompiledFilterHandle /*filter*/) {}

Rml::CompiledShaderHandle RenderInterface_Vk_Recoil::CompileShader(const Rml::String& name, const Rml::Dictionary& /*parameters*/)
{
	static bool warned = false;
	if (!warned) {
		warned = true;
		LOG_L(L_WARNING, "[RmlUi::Vk] Custom RmlUi shaders (CompileShader '%s') are not yet implemented in the Vulkan backend", name.c_str());
	}
	return {};
}

void RenderInterface_Vk_Recoil::RenderShader(
	Rml::CompiledShaderHandle /*shader*/,
	Rml::CompiledGeometryHandle /*geometry*/,
	Rml::Vector2f /*translation*/,
	Rml::TextureHandle /*texture*/
)
{
	static bool warned = false;
	if (!warned) {
		warned = true;
		LOG_L(L_WARNING, "[RmlUi::Vk] Custom RmlUi shaders (RenderShader) are not yet implemented in the Vulkan backend");
	}
}

void RenderInterface_Vk_Recoil::ReleaseShader(Rml::CompiledShaderHandle /*shader*/) {}

#endif // HEADLESS
