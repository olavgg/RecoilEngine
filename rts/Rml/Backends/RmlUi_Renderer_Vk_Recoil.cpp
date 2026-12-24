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

#include <RmlUi/Core/DecorationTypes.h>
#include <RmlUi/Core/Dictionary.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <set>
#include <string>

using namespace RecoilVk;

static constexpr Rml::TextureHandle kVkDirectTexTag = (Rml::TextureHandle(1) << 31);

namespace {

struct BlurFilter {
	float sigma = 0.0f;
};

struct GradientShader {
	RmlSoftware::Gradient gradient;
	Rml::Rectanglef area; // that the texture covers
	Rml::TextureHandle texture = 0;
};

void WarnOnce(bool condition, const char* feature)
{
	static std::set<std::string> warned;
	if (condition && warned.insert(feature).second)
		LOG_L(L_WARNING, "[RmlUi::Vk] The Vulkan backend draws elements without their %s", feature);
}

VkOverlayCustomState MakeStencilState(VkCompareOp compareOp, VkStencilOp passOp, uint32_t value)
{
	VkOverlayCustomState state;
	state.stencilEnable = 1u;
	state.stencilCompareFront = state.stencilCompareBack = static_cast<uint8_t>(compareOp);
	state.stencilZPassFront = state.stencilZPassBack = static_cast<uint8_t>(passOp);
	state.stencilRefFront = state.stencilRefBack = static_cast<uint8_t>(value);
	return state;
}

void ConvertVertices(Rml::Span<const Rml::Vertex> vertices, std::vector<VkUiVertex>& result)
{
	result.resize(vertices.size());
	for (size_t i = 0; i < vertices.size(); ++i) {
		const Rml::Vertex& rv = vertices[i];
		VkUiVertex& dst = result[i];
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
}

} // namespace

RenderInterface_Vk_Recoil::RenderInterface_Vk_Recoil()
{
	valid = vkRenderer.IsZeroGLMode();
	if (valid) {
		LOG("[RmlUi::Vk] Native Vulkan 1.4 RmlUi RenderInterface active (zero OpenGL)");
	}
}

RenderInterface_Vk_Recoil::~RenderInterface_Vk_Recoil()
{
	FreeUnusedLayers();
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
	element_transform = Rml::Matrix4f::Identity();
	has_custom_transform = false;
	scissor_enabled = false;
	scissor_region = Rml::Rectanglei::MakeInvalid();
	clip_mask = nullptr;
	screen_clip = {};
	stencil_used = false;
}

void RenderInterface_Vk_Recoil::EndFrame()
{
	if (stencil_used)
		ClearStencil();
	FreeUnusedLayers();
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
	ConvertVertices(vertices, g.vkVerts);
	g.indices.resize(indices.size());
	for (size_t i = 0; i < indices.size(); ++i) {
		g.indices[i] = static_cast<uint32_t>(std::max(0, indices[i]));
	}
	g.alive = true;
	return static_cast<Rml::CompiledGeometryHandle>(id);
}

const RenderInterface_Vk_Recoil::CompiledGeom* RenderInterface_Vk_Recoil::GetGeometry(Rml::CompiledGeometryHandle handle) const
{
	const uintptr_t id = static_cast<uintptr_t>(handle);
	if (!valid || id == 0 || id >= geometries.size() || !geometries[id].alive)
		return nullptr;
	return &geometries[id];
}

std::shared_ptr<const RmlSoftware::Shape> RenderInterface_Vk_Recoil::MakeShape(const CompiledGeom& geometry, Rml::Vector2f translation) const
{
	auto shape = std::make_shared<RmlSoftware::Shape>();
	shape->vertices.reserve(geometry.vkVerts.size());
	for (const VkUiVertex& src : geometry.vkVerts) {
		Rml::Vertex vertex;
		vertex.position = { src.x, src.y };
		vertex.colour = Rml::ColourbPremultiplied(src.rgba & 0xFFu, (src.rgba >> 8u) & 0xFFu, (src.rgba >> 16u) & 0xFFu, src.rgba >> 24u);
		vertex.tex_coord = { src.u, src.v };
		shape->vertices.push_back(vertex);
	}
	shape->indices.assign(geometry.indices.begin(), geometry.indices.end());
	shape->transform = element_transform * Rml::Matrix4f::Translate(translation.x, translation.y, 0.0f);
	return shape;
}

/*
 * SubmitToScreen
 *    Queues one mesh into VkOverlayRenderer with its texture (or solid
 *    fallback) and optional screen-space scissor rectangle.  Without a
 *    `state` of its own it obeys the mask of the last ApplyScreenClip().
 */
void RenderInterface_Vk_Recoil::SubmitToScreen(
	const CompiledGeom& g,
	const Rml::Matrix4f& mvp,
	Rml::TextureHandle texture,
	Rml::Rectanglei scissor,
	const VkOverlayCustomState* state
)
{
	if (g.vkVerts.empty() || g.indices.empty())
		return;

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

	if (scissor.Valid()) {
		const int x0 = std::clamp(scissor.Left() + viewport_offset_x, 0, viewport_width);
		const int y0 = std::clamp(scissor.Top()  + viewport_offset_y, 0, viewport_height);
		const int x1 = std::clamp(scissor.Right()  + viewport_offset_x, x0, viewport_width);
		const int y1 = std::clamp(scissor.Bottom() + viewport_offset_y, y0, viewport_height);
		desc.hasScissor = true;
		desc.scissor.offset = { x0, y0 };
		desc.scissor.extent = { static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0) };
	}

	if (state != nullptr) {
		desc.hasCustomState = true;
		desc.customState = *state;
	} else if (screen_clip.mask != nullptr) {
		desc.hasCustomState = true;
		desc.customState = MakeStencilState(screen_clip.inverse ? VK_COMPARE_OP_NOT_EQUAL : VK_COMPARE_OP_EQUAL, VK_STENCIL_OP_KEEP, screen_clip.value);
	}

	vkRenderer.GetOverlayRenderer().SubmitIndexed(
		desc,
		g.vkVerts.data(),
		static_cast<uint32_t>(g.vkVerts.size()),
		g.indices.data(),
		static_cast<uint32_t>(g.indices.size())
	);
}

RenderInterface_Vk_Recoil::CompiledGeom RenderInterface_Vk_Recoil::MakeGeometry(const RmlSoftware::Shape& shape)
{
	CompiledGeom geometry;
	ConvertVertices(shape.vertices, geometry.vkVerts);
	geometry.indices.assign(shape.indices.begin(), shape.indices.end());
	return geometry;
}

void RenderInterface_Vk_Recoil::DrawGeometry(const CompiledGeom& geometry, Rml::Vector2f translation, Rml::TextureHandle texture)
{
	const Rml::Rectanglei scissor = scissor_enabled ? scissor_region : Rml::Rectanglei::MakeInvalid();
	if (layers.empty()) {
		ApplyScreenClip(clip_mask);
		SubmitToScreen(geometry, transform * Rml::Matrix4f::Translate(translation.x, translation.y, 0.0f), texture, scissor, nullptr);
		return;
	}
	RmlSoftware::Draw draw;
	draw.shape = MakeShape(geometry, translation);
	draw.clipMask = clip_mask;
	draw.texture = texture;
	draw.scissor = scissor;
	layers.back().push_back(std::move(draw));
}

void RenderInterface_Vk_Recoil::RenderGeometry(
	Rml::CompiledGeometryHandle handle,
	Rml::Vector2f translation,
	Rml::TextureHandle texture
)
{
	if (const CompiledGeom* geometry = GetGeometry(handle))
		DrawGeometry(*geometry, translation, texture);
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

Rml::TextureHandle RenderInterface_Vk_Recoil::LoadTexture(Rml::Vector2i& texture_dimensions, const Rml::String& source)
{
	CBitmap bmp;
	if (!bmp.Load(source))
		return {};
	texture_dimensions.x = bmp.xsize;
	texture_dimensions.y = bmp.ysize;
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
		true, // clamp to the edge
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
	const auto saved = std::ranges::find(saved_layers, texture_handle, &SavedLayer::texture);
	if (saved != saved_layers.end() && saved->num_users > 0) {
		--saved->num_users;
		return;
	}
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
		element_transform = *new_transform;
		transform = projection * element_transform;
		has_custom_transform = true;
	} else {
		element_transform = Rml::Matrix4f::Identity();
		transform = projection;
		has_custom_transform = false;
	}
}

void RenderInterface_Vk_Recoil::ClearStencil()
{
	vkRenderer.GetOverlayRenderer().QueueScreenClear(false, nullptr, false, 1.0f, true, 0u, false, {});
	screen_clip.value = 0u;
}

void RenderInterface_Vk_Recoil::EnableClipMask(bool enable)
{
	if (!enable)
		clip_mask = nullptr;
}

void RenderInterface_Vk_Recoil::RenderToClipMask(Rml::ClipMaskOperation operation, Rml::CompiledGeometryHandle handle, Rml::Vector2f translation)
{
	const CompiledGeom* geometry = GetGeometry(handle);
	if (geometry == nullptr)
		return;
	auto clip = std::make_shared<RmlSoftware::ClipMask>();
	if (operation == Rml::ClipMaskOperation::Intersect && clip_mask != nullptr)
		*clip = *clip_mask;
	clip->push_back({ operation, MakeShape(*geometry, translation) });
	clip_mask = std::move(clip);
}

/*
 * ApplyScreenClip
 *    Every mask writes a higher value than the ones before it, so the stencil
 *    buffer only has to be cleared when they are about to run out.
 */
void RenderInterface_Vk_Recoil::ApplyScreenClip(const std::shared_ptr<const RmlSoftware::ClipMask>& mask)
{
	if (mask == screen_clip.mask)
		return;
	screen_clip.mask = mask;
	if (mask == nullptr)
		return;

	for (const RmlSoftware::ClipShape& clip : *mask) {
		const bool isIntersection = (clip.operation == Rml::ClipMaskOperation::Intersect);
		if (!stencil_used || (screen_clip.value >= 0xE0u && !isIntersection)) {
			stencil_used = true;
			ClearStencil(); // widgets use it as well
		}
		VkOverlayCustomState state = isIntersection
			? MakeStencilState(VK_COMPARE_OP_EQUAL, VK_STENCIL_OP_INCREMENT_AND_CLAMP, screen_clip.value)
			: MakeStencilState(VK_COMPARE_OP_ALWAYS, VK_STENCIL_OP_REPLACE, screen_clip.value + 1u);
		state.colorWriteMask = 0u;
		screen_clip.value += 1u;
		screen_clip.inverse = (clip.operation == Rml::ClipMaskOperation::SetInverse);
		// The scissor may change while the mask stays
		SubmitToScreen(MakeGeometry(*clip.shape), projection * clip.shape->transform, {}, Rml::Rectanglei::MakeInvalid(), &state);
	}
}

Rml::LayerHandle RenderInterface_Vk_Recoil::PushLayer()
{
	layers.emplace_back();
	return static_cast<Rml::LayerHandle>(layers.size()); // 0 is the screen
}

void RenderInterface_Vk_Recoil::CompositeLayers(
	Rml::LayerHandle source,
	Rml::LayerHandle destination,
	Rml::BlendMode /*blend_mode*/,
	Rml::Span<const Rml::CompiledFilterHandle> filters
)
{
	if (source == 0 || source > layers.size() || destination > layers.size()) {
		WarnOnce(source == 0, "backdrop filters");
		return;
	}
	if (destination != 0) {
		RmlSoftware::Draw draw;
		draw.layer = std::make_shared<RmlSoftware::Layer>(layers[source - 1]);
		draw.clipMask = clip_mask;
		for (const Rml::CompiledFilterHandle filter : filters)
			draw.blurSigma = reinterpret_cast<const BlurFilter*>(filter)->sigma;
		layers[destination - 1].push_back(std::move(draw));
		return;
	}

	WarnOnce(true, "filters");
	const std::function<void(const RmlSoftware::Layer&)> drawLayer = [&](const RmlSoftware::Layer& layer) {
		for (const RmlSoftware::Draw& draw : layer) {
			if (draw.layer != nullptr) {
				drawLayer(*draw.layer);
				continue;
			}
			ApplyScreenClip(draw.clipMask);
			SubmitToScreen(MakeGeometry(*draw.shape), projection * draw.shape->transform, draw.texture, draw.scissor, nullptr);
		}
	};
	drawLayer(layers[source - 1]);
}

void RenderInterface_Vk_Recoil::PopLayer()
{
	if (!layers.empty())
		layers.pop_back();
}

/*
 * SaveLayerAsTexture
 *    RmlUi releases a box shadow and asks for the same one again when the
 *    opacity of its element changes, which is every frame in an animation.
 *    So a texture stays until the end of the frame in which its last user
 *    has released it.
 */
Rml::TextureHandle RenderInterface_Vk_Recoil::SaveLayerAsTexture()
{
	if (layers.empty() || !scissor_region.Valid() || scissor_region.Width() <= 0 || scissor_region.Height() <= 0)
		return {};
	const auto isSame = [&](const SavedLayer& saved) { return saved.region == scissor_region && saved.contents == layers.back(); };
	auto saved = std::ranges::find_if(saved_layers, isSame);
	if (saved == saved_layers.end()) {
		const Rml::TextureHandle texture = GenerateTexture(RmlSoftware::Render(layers.back(), scissor_region), scissor_region.Size());
		if (texture == 0)
			return {};
		saved = saved_layers.insert(saved_layers.end(), SavedLayer{ layers.back(), scissor_region, texture });
	}
	++saved->num_users;
	return saved->texture;
}

void RenderInterface_Vk_Recoil::FreeUnusedLayers()
{
	const auto unused = std::ranges::partition(saved_layers, [](const SavedLayer& saved) { return saved.num_users > 0; });
	for (const SavedLayer& saved : unused)
		ReleaseTexture(saved.texture);
	saved_layers.erase(unused.begin(), unused.end());
}

Rml::CompiledFilterHandle RenderInterface_Vk_Recoil::SaveLayerAsMaskImage()
{
	WarnOnce(true, "mask images");
	return {};
}

Rml::CompiledFilterHandle RenderInterface_Vk_Recoil::CompileFilter(const Rml::String& name, const Rml::Dictionary& parameters)
{
	if (name != "blur") {
		WarnOnce(true, "filters");
		return {};
	}
	return reinterpret_cast<Rml::CompiledFilterHandle>(new BlurFilter{ Rml::Get(parameters, "sigma", 1.0f) });
}

void RenderInterface_Vk_Recoil::ReleaseFilter(Rml::CompiledFilterHandle filter)
{
	delete reinterpret_cast<BlurFilter*>(filter);
}

Rml::CompiledShaderHandle RenderInterface_Vk_Recoil::CompileShader(const Rml::String& name, const Rml::Dictionary& parameters)
{
	using RmlSoftware::Gradient;
	Gradient gradient;
	gradient.repeating = Rml::Get(parameters, "repeating", false);

	if (name == "linear-gradient") {
		gradient.type = Gradient::Type::Linear;
		gradient.origin = Rml::Get(parameters, "p0", Rml::Vector2f(0.0f));
		gradient.vector = Rml::Get(parameters, "p1", Rml::Vector2f(0.0f)) - gradient.origin;
	} else if (name == "radial-gradient") {
		gradient.type = Gradient::Type::Radial;
		gradient.origin = Rml::Get(parameters, "center", Rml::Vector2f(0.0f));
		gradient.vector = Rml::Vector2f(1.0f) / Rml::Get(parameters, "radius", Rml::Vector2f(1.0f));
	} else if (name == "conic-gradient") {
		gradient.type = Gradient::Type::Conic;
		gradient.origin = Rml::Get(parameters, "center", Rml::Vector2f(0.0f));
		const float angle = Rml::Get(parameters, "angle", 0.0f);
		gradient.vector = { Rml::Math::Cos(angle), Rml::Math::Sin(angle) };
	} else {
		WarnOnce(true, "shader decorators");
		return {};
	}

	const auto it = parameters.find("color_stop_list");
	if (it == parameters.end() || it->second.GetType() != Rml::Variant::COLORSTOPLIST)
		return {};
	for (const Rml::ColorStop& stop : it->second.GetReference<Rml::ColorStopList>()) {
		gradient.stopPositions.push_back(stop.position.number);
		Rml::Colourf color;
		for (int i = 0; i < 4; ++i)
			color[i] = stop.color[i] / 255.0f;
		gradient.stopColors.push_back(color);
	}
	if (gradient.stopPositions.empty())
		return {};
	return reinterpret_cast<Rml::CompiledShaderHandle>(new GradientShader{ std::move(gradient) });
}

void RenderInterface_Vk_Recoil::RenderShader(
	Rml::CompiledShaderHandle shader_handle,
	Rml::CompiledGeometryHandle handle,
	Rml::Vector2f translation,
	Rml::TextureHandle /*texture*/
)
{
	const CompiledGeom* geometry = GetGeometry(handle);
	if (geometry == nullptr || geometry->vkVerts.empty() || shader_handle == 0)
		return;
	GradientShader& shader = *reinterpret_cast<GradientShader*>(shader_handle);

	Rml::Rectanglef area = Rml::Rectanglef::FromPosition({ geometry->vkVerts[0].u, geometry->vkVerts[0].v });
	for (const VkUiVertex& vertex : geometry->vkVerts)
		area = area.Join({ vertex.u, vertex.v });
	if (area.Width() <= 0.0f || area.Height() <= 0.0f)
		return;

	if (shader.texture == 0 || area != shader.area) {
		ReleaseTexture(shader.texture);
		constexpr float MAX_SIZE = 2048.0f;
		const Rml::Vector2i size(
			static_cast<int>(std::clamp(std::ceil(area.Width()), 1.0f, MAX_SIZE)),
			static_cast<int>(std::clamp(std::ceil(area.Height()), 1.0f, MAX_SIZE))
		);
		shader.area = area;
		shader.texture = GenerateTexture(RmlSoftware::RenderGradient(shader.gradient, area, size), size);
	}

	CompiledGeom textured = *geometry;
	for (VkUiVertex& vertex : textured.vkVerts) {
		vertex.u = (vertex.u - area.Left()) / area.Width();
		vertex.v = (vertex.v - area.Top()) / area.Height();
	}
	DrawGeometry(textured, translation, shader.texture);
}

void RenderInterface_Vk_Recoil::ReleaseShader(Rml::CompiledShaderHandle shader_handle)
{
	const GradientShader* shader = reinterpret_cast<const GradientShader*>(shader_handle);
	if (shader == nullptr)
		return;
	ReleaseTexture(shader->texture);
	delete shader;
}

#endif // HEADLESS
