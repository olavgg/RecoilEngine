/*-------------------------------------------------------------------------
 *
 * RmlUi_Renderer_Vk_Recoil.h
 *    Pure Vulkan RmlUi rendering backend for RecoilEngine (zero OpenGL).
 *
 * RmlUi is the HTML/CSS-style UI library used by the game menus and HUD.
 * Instead of making OpenGL calls, this adapter translates RmlUi's draw
 * requests (compiled meshes, textures, scissor rectangles, transforms)
 * directly into VkOverlayRenderer submissions that draw on top of the
 * Vulkan frame.
 *
 * Coordinate convention:
 *    RmlUi lays out UI with (0, 0) at the top-left corner and y growing
 *    downward, which already matches Vulkan's native clip space — so we
 *    can use a direct top-down orthographic projection with no Y-flip.
 *
 * Blending convention:
 *    RmlUi passes vertex colors and textures in premultiplied RGBA form
 *    (color channels already multiplied by alpha), so we submit draws
 *    with VkUiBlend::PremulAlpha and VkUiMode::TexPremulRGBA.
 *
 *  - Clip masks use the stencil buffer of the screen.  There is none where
 *    no world is drawn, so nothing is clipped there.
 *  - Layers are drawn in software when RmlUi saves them as a texture, see
 *    RmlUi_SoftwareLayer.h.  That is how it makes box shadows.
 *  - Gradients are drawn into a texture of the element's size.
 *
 * Limitations:
 *    Elements with a filter, a mask image or a backdrop filter are drawn
 *    without it.  Missing features log a warning once.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 *-------------------------------------------------------------------------
 */

#ifndef RMLUI_BACKENDS_RENDERER_VK_RECOIL_H
#define RMLUI_BACKENDS_RENDERER_VK_RECOIL_H

#ifndef HEADLESS

#include "RmlUi_SoftwareLayer.h"

#include "Rendering/Vulkan/VkOverlayRenderer.h"

#include <RmlUi/Core/RenderInterface.h>
#include <RmlUi/Core/Types.h>

#include <cstdint>
#include <memory>
#include <vector>

// Pure Native Vulkan 1.4 Rml::RenderInterface for RecoilEngine (ZERO OpenGL).
// Submits compiled RmlUi geometry directly into CVkRenderer's VkOverlayRenderer ring buffer.
class RenderInterface_Vk_Recoil : public Rml::RenderInterface
{
public:
	RenderInterface_Vk_Recoil();
	~RenderInterface_Vk_Recoil() override;

	explicit operator bool() const { return valid; }

	void SetViewport(int viewport_width, int viewport_height, int viewport_offset_x = 0, int viewport_offset_y = 0);

	void BeginFrame();
	void EndFrame();
	void Clear();

	// -- Inherited from Rml::RenderInterface --
	Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex> vertices, Rml::Span<const int> indices) override;
	void RenderGeometry(Rml::CompiledGeometryHandle handle, Rml::Vector2f translation, Rml::TextureHandle texture) override;
	void ReleaseGeometry(Rml::CompiledGeometryHandle handle) override;

	Rml::TextureHandle LoadTexture(Rml::Vector2i& texture_dimensions, const Rml::String& source) override;
	Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte> source_data, Rml::Vector2i source_dimensions) override;
	void ReleaseTexture(Rml::TextureHandle texture_handle) override;

	void EnableScissorRegion(bool enable) override;
	void SetScissorRegion(Rml::Rectanglei region) override;

	void SetTransform(const Rml::Matrix4f* transform) override;

	void EnableClipMask(bool enable) override;
	void RenderToClipMask(Rml::ClipMaskOperation operation, Rml::CompiledGeometryHandle geometry, Rml::Vector2f translation) override;
	Rml::LayerHandle PushLayer() override;
	void CompositeLayers(Rml::LayerHandle source, Rml::LayerHandle destination, Rml::BlendMode blend_mode, Rml::Span<const Rml::CompiledFilterHandle> filters) override;
	void PopLayer() override;
	Rml::TextureHandle SaveLayerAsTexture() override;
	Rml::CompiledFilterHandle SaveLayerAsMaskImage() override;
	Rml::CompiledFilterHandle CompileFilter(const Rml::String& name, const Rml::Dictionary& parameters) override;
	void ReleaseFilter(Rml::CompiledFilterHandle filter) override;
	Rml::CompiledShaderHandle CompileShader(const Rml::String& name, const Rml::Dictionary& parameters) override;
	void RenderShader(Rml::CompiledShaderHandle shader, Rml::CompiledGeometryHandle geometry, Rml::Vector2f translation, Rml::TextureHandle texture) override;
	void ReleaseShader(Rml::CompiledShaderHandle shader) override;

private:
	struct CompiledGeom {
		std::vector<RecoilVk::VkUiVertex> vkVerts;
		std::vector<uint32_t> indices;
		bool alive = false;
	};

	struct ScreenClip {
		std::shared_ptr<const RmlSoftware::ClipMask> mask; // that the stencil buffer holds
		bool inverse = false;
		uint8_t value = 0u; // in the stencil buffer
	};

	struct SavedLayer {
		RmlSoftware::Layer contents;
		Rml::Rectanglei region;
		Rml::TextureHandle texture = 0;
		int num_users = 0;
	};

	void UpdateProjection();
	const CompiledGeom* GetGeometry(Rml::CompiledGeometryHandle handle) const;
	std::shared_ptr<const RmlSoftware::Shape> MakeShape(const CompiledGeom& geometry, Rml::Vector2f translation) const;
	static CompiledGeom MakeGeometry(const RmlSoftware::Shape& shape);
	void DrawGeometry(const CompiledGeom& geometry, Rml::Vector2f translation, Rml::TextureHandle texture);
	void SubmitToScreen(
		const CompiledGeom& geometry,
		const Rml::Matrix4f& mvp,
		Rml::TextureHandle texture,
		Rml::Rectanglei scissor,
		const RecoilVk::VkOverlayCustomState* state
	);
	void ApplyScreenClip(const std::shared_ptr<const RmlSoftware::ClipMask>& mask);
	void ClearStencil();
	void FreeUnusedLayers();

	bool valid = false;
	int viewport_width = 1;
	int viewport_height = 1;
	int viewport_offset_x = 0;
	int viewport_offset_y = 0;

	Rml::Matrix4f projection = Rml::Matrix4f::Identity();
	Rml::Matrix4f transform = Rml::Matrix4f::Identity(); // with the projection
	Rml::Matrix4f element_transform = Rml::Matrix4f::Identity();
	bool has_custom_transform = false;

	bool scissor_enabled = false;
	Rml::Rectanglei scissor_region = Rml::Rectanglei::MakeInvalid();

	std::vector<CompiledGeom> geometries;
	std::vector<uintptr_t> freeGeomIds;

	std::shared_ptr<const RmlSoftware::ClipMask> clip_mask; // for the screen and all layers
	ScreenClip screen_clip;
	bool stencil_used = false; // in this frame

	std::vector<RmlSoftware::Layer> layers;
	std::vector<SavedLayer> saved_layers;
};

#endif // HEADLESS
#endif // RMLUI_BACKENDS_RENDERER_VK_RECOIL_H
