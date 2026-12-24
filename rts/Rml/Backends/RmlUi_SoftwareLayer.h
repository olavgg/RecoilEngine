/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef RMLUI_BACKENDS_SOFTWARE_LAYER_H
#define RMLUI_BACKENDS_SOFTWARE_LAYER_H

#include <RmlUi/Core/Math.h>
#include <RmlUi/Core/RenderInterface.h>
#include <RmlUi/Core/Types.h>

#include <memory>
#include <vector>

// Draws what RmlUi puts into a layer without the graphics card. That is enough for box shadows, which are solid shapes,
// clip masks and a blur, and which RmlUi keeps as a texture until the element changes.
namespace RmlSoftware {

template<typename T>
bool HaveSameContents(const std::shared_ptr<const T>& a, const std::shared_ptr<const T>& b)
{
	return a == b || (a != nullptr && b != nullptr && *a == *b);
}

struct Shape {
	bool operator==(const Shape& other) const = default;

	std::vector<Rml::Vertex> vertices;
	std::vector<int> indices;
	Rml::Matrix4f transform = Rml::Matrix4f::Identity(); // to pixels
};

struct ClipShape {
	bool operator==(const ClipShape& other) const { return operation == other.operation && HaveSameContents(shape, other.shape); }

	Rml::ClipMaskOperation operation = Rml::ClipMaskOperation::Set;
	std::shared_ptr<const Shape> shape;
};
using ClipMask = std::vector<ClipShape>;

struct Draw;
using Layer = std::vector<Draw>;

struct Draw {
	bool operator==(const Draw& other) const
	{
		return blurSigma == other.blurSigma && texture == other.texture && scissor == other.scissor
			&& HaveSameContents(shape, other.shape) && HaveSameContents(layer, other.layer) && HaveSameContents(clipMask, other.clipMask);
	}

	std::shared_ptr<const Shape> shape; // or else
	std::shared_ptr<const Layer> layer; // blurred
	float blurSigma = 0.0f;
	std::shared_ptr<const ClipMask> clipMask;
	// Only for draws that end up on the screen after all
	Rml::TextureHandle texture = 0;
	Rml::Rectanglei scissor = Rml::Rectanglei::MakeInvalid();
};

// Returns RGBA with premultiplied alpha, the top row first. Textures are left out.
std::vector<Rml::byte> Render(const Layer& layer, Rml::Rectanglei region);

struct Gradient {
	enum class Type { Linear, Radial, Conic };
	Type type = Type::Linear;
	bool repeating = false;
	Rml::Vector2f origin; // linear: starting point, else the center
	Rml::Vector2f vector; // linear: to the ending point, radial: 1 / radius, conic: cosine and sine of the angle
	std::vector<float> stopPositions;
	std::vector<Rml::Colourf> stopColors; // premultiplied
};

// Same format as from Render(), for an area in the gradient's coordinates
std::vector<Rml::byte> RenderGradient(const Gradient& gradient, Rml::Rectanglef area, Rml::Vector2i size);

} // namespace RmlSoftware

#endif // RMLUI_BACKENDS_SOFTWARE_LAYER_H
