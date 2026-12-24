/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "RmlUi_SoftwareLayer.h"

#include "System/Threading/ThreadPool.h"
#include "System/simd_compat.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>

namespace RmlSoftware {

namespace {

constexpr int NUM_SAMPLES = 4;
const Rml::Vector2f SAMPLE_OFFSETS[NUM_SAMPLES] = { { 0.375f, 0.125f }, { 0.875f, 0.375f }, { 0.125f, 0.625f }, { 0.625f, 0.875f } };

using Pixel = std::array<uint8_t, 4>;

struct Canvas {
	Canvas(int width, int height) : width(width), height(height)
	{
		for (auto& sample : samples)
			sample.resize(static_cast<size_t>(width) * height, Pixel{});
	}

	int width;
	int height;
	std::array<std::vector<Pixel>, NUM_SAMPLES> samples;
};

struct Mask {
	std::shared_ptr<const ClipMask> source;
	std::array<std::vector<uint8_t>, NUM_SAMPLES> samples; // 1 = visible
};

void Blend(Pixel& dst, Pixel src)
{
	if (src[3] == 255u) {
		dst = src;
		return;
	}
	const uint32_t remaining = 255u - src[3];
	for (int i = 0; i < 4; ++i)
		dst[i] = static_cast<uint8_t>(std::min(255u, src[i] + (dst[i] * remaining + 127u) / 255u));
}

Pixel ToPixel(const Rml::ColourbPremultiplied& color) { return { color.red, color.green, color.blue, color.alpha }; }

struct ScreenVertex {
	Rml::Vector2f pos;
	Pixel color;
};

// Calls onSpan(sample, y, first x, end x, triangle) for the samples in every triangle. Those on an edge that two triangles
// share belong to one of them.
template<typename Func>
void ForEachSpan(const Shape& shape, Rml::Rectanglei region, const Func& onSpan)
{
	const auto toScreen = [&](const Rml::Vertex& vertex) {
		const Rml::Vector4f pos = shape.transform * Rml::Vector4f(vertex.position.x, vertex.position.y, 0.0f, 1.0f);
		return ScreenVertex{ Rml::Vector2f(pos.x, pos.y) - Rml::Vector2f(region.p0), ToPixel(vertex.colour) };
	};
	for (size_t i = 0; i + 2 < shape.indices.size(); i += 3) {
		std::array<ScreenVertex, 3> triangle;
		for (int corner = 0; corner < 3; ++corner)
			triangle[corner] = toScreen(shape.vertices[shape.indices[i + corner]]);
		const auto [minY, maxY] = std::minmax({ triangle[0].pos.y, triangle[1].pos.y, triangle[2].pos.y });

		for (int sample = 0; sample < NUM_SAMPLES; ++sample) {
			const Rml::Vector2f offset = SAMPLE_OFFSETS[sample];
			const int firstY = std::max(0, static_cast<int>(std::ceil(std::max(minY, 0.0f) - offset.y)));
			const int endY = static_cast<int>(std::ceil(std::min(maxY, static_cast<float>(region.Height())) - offset.y));
			for (int y = firstY; y < endY; ++y) {
				const float sampleY = y + offset.y;
				float minX = 1e9f;
				float maxX = -1e9f;
				for (int corner = 0; corner < 3; ++corner) {
					Rml::Vector2f a = triangle[corner].pos;
					Rml::Vector2f b = triangle[(corner + 1) % 3].pos;
					if (a.y > b.y)
						std::swap(a, b);
					if (sampleY < a.y || sampleY >= b.y)
						continue;
					const float x = a.x + (sampleY - a.y) * (b.x - a.x) / (b.y - a.y);
					minX = std::min(minX, x);
					maxX = std::max(maxX, x);
				}
				const int firstX = static_cast<int>(std::ceil(std::clamp(minX - offset.x, 0.0f, static_cast<float>(region.Width()))));
				const int endX = static_cast<int>(std::ceil(std::clamp(maxX - offset.x, 0.0f, static_cast<float>(region.Width()))));
				if (firstX < endX)
					onSpan(sample, y, firstX, endX, triangle);
			}
		}
	}
}

Mask MakeMask(std::shared_ptr<const ClipMask> source, Rml::Rectanglei region)
{
	Mask mask;
	const size_t numPixels = static_cast<size_t>(region.Width()) * region.Height();
	for (const ClipShape& clip : *source) {
		const bool inverse = (clip.operation == Rml::ClipMaskOperation::SetInverse);
		Mask shapeMask;
		for (auto& sample : shapeMask.samples)
			sample.resize(numPixels, inverse ? 1u : 0u);
		ForEachSpan(*clip.shape, region, [&](int sample, int y, int firstX, int endX, const auto&) {
			const auto row = shapeMask.samples[sample].begin() + static_cast<size_t>(y) * region.Width();
			std::fill(row + firstX, row + endX, inverse ? 0u : 1u);
		});
		if (clip.operation == Rml::ClipMaskOperation::Intersect && !mask.samples[0].empty()) {
			for (int sample = 0; sample < NUM_SAMPLES; ++sample) {
				for (size_t i = 0; i < numPixels; ++i)
					shapeMask.samples[sample][i] &= mask.samples[sample][i];
			}
		}
		mask.samples = std::move(shapeMask.samples);
	}
	mask.source = std::move(source);
	return mask;
}

void DrawShape(Canvas& canvas, const Shape& shape, const Mask* mask, Rml::Rectanglei region)
{
	ForEachSpan(shape, region, [&](int sample, int y, int firstX, int endX, const std::array<ScreenVertex, 3>& triangle) {
		const size_t rowStart = static_cast<size_t>(y) * canvas.width;
		Pixel* row = canvas.samples[sample].data() + rowStart;
		const uint8_t* maskRow = (mask != nullptr) ? mask->samples[sample].data() + rowStart : nullptr;
		const bool isPlain = triangle[0].color == triangle[1].color && triangle[0].color == triangle[2].color;
		if (isPlain) {
			for (int x = firstX; x < endX; ++x) {
				if (maskRow == nullptr || maskRow[x] != 0u)
					Blend(row[x], triangle[0].color);
			}
			return;
		}
		const Rml::Vector2f edge1 = triangle[1].pos - triangle[0].pos;
		const Rml::Vector2f edge2 = triangle[2].pos - triangle[0].pos;
		const float invArea = 1.0f / (edge1.x * edge2.y - edge1.y * edge2.x);
		for (int x = firstX; x < endX; ++x) {
			if (maskRow != nullptr && maskRow[x] == 0u)
				continue;
			const Rml::Vector2f pos = Rml::Vector2f(static_cast<float>(x), static_cast<float>(y)) + SAMPLE_OFFSETS[sample] - triangle[0].pos;
			const float weight1 = (pos.x * edge2.y - pos.y * edge2.x) * invArea;
			const float weight2 = (edge1.x * pos.y - edge1.y * pos.x) * invArea;
			Pixel color;
			for (int i = 0; i < 4; ++i) {
				const float value = triangle[0].color[i] * (1.0f - weight1 - weight2) + triangle[1].color[i] * weight1 + triangle[2].color[i] * weight2;
				color[i] = static_cast<uint8_t>(std::clamp(value + 0.5f, 0.0f, 255.0f));
			}
			Blend(row[x], color);
		}
	});
}

struct alignas(16) FloatPixel {
	float rgba[4]{};
};
using FloatImage = std::vector<FloatPixel>;

FloatImage Resolve(const Canvas& canvas)
{
	FloatImage image(canvas.samples[0].size());
	for (size_t i = 0; i < image.size(); ++i) {
		std::array<int, 4> sum{};
		for (const auto& sample : canvas.samples) {
			for (int c = 0; c < 4; ++c)
				sum[c] += sample[i][c];
		}
		for (int c = 0; c < 4; ++c)
			image[i].rgba[c] = sum[c] * (1.0f / NUM_SAMPLES);
	}
	return image;
}

Pixel ToPixel(const FloatPixel& color)
{
	Pixel pixel;
	for (int i = 0; i < 4; ++i)
		pixel[i] = static_cast<uint8_t>(std::clamp(color.rgba[i] + 0.5f, 0.0f, 255.0f));
	return pixel;
}

// Writes the blurred rows of `in` to the columns of `out`
void BlurRows(const FloatImage& in, FloatImage& out, int width, int height, int radius, float edgeWeight)
{
	const __m128 scale = _mm_set1_ps(1.0f / (2 * radius + 1 + 2.0f * edgeWeight));
	const __m128 edgeWeights = _mm_set1_ps(edgeWeight);
	constexpr int MIN_ROWS_PER_THREAD = 64;
	for_mt_chunk(0, height, [&](int y) {
		const FloatPixel* row = in.data() + static_cast<size_t>(y) * width;
		const auto at = [&](int x) { return (x >= 0 && x < width) ? _mm_load_ps(row[x].rgba) : _mm_setzero_ps(); };
		__m128 sum = _mm_setzero_ps();
		for (int x = 0; x < radius; ++x)
			sum = _mm_add_ps(sum, at(x));
		for (int x = 0; x < width; ++x) {
			sum = _mm_add_ps(sum, at(x + radius));
			const __m128 edges = _mm_mul_ps(edgeWeights, _mm_add_ps(at(x - radius - 1), at(x + radius + 1)));
			_mm_store_ps(out[static_cast<size_t>(x) * height + y].rgba, _mm_mul_ps(_mm_add_ps(sum, edges), scale));
			sum = _mm_sub_ps(sum, at(x - radius));
		}
	}, MIN_ROWS_PER_THREAD);
}

// Three box filters in a row are close to a Gaussian. Their outermost pixels get a weight that makes the width exact, see
// Gwosdek et al., "Theoretical Foundations of Gaussian Convolution by Extended Box Filtering".
void Blur(FloatImage& image, int width, int height, float sigma)
{
	constexpr int NUM_PASSES = 3;
	const float variance = sigma * sigma / NUM_PASSES;
	const int radius = static_cast<int>(0.5f * std::sqrt(12.0f * variance + 1.0f) - 0.5f);
	const float edgeWeight = (2 * radius + 1) * (radius * (radius + 1) - 3.0f * variance) / (6.0f * (variance - (radius + 1) * (radius + 1)));

	FloatImage other(image.size());
	for (int pass = 0; pass < NUM_PASSES; ++pass) {
		BlurRows(image, other, width, height, radius, edgeWeight);
		BlurRows(other, image, height, width, radius, edgeWeight);
	}
}

Canvas RenderToCanvas(const Layer& layer, Rml::Rectanglei region)
{
	Canvas canvas(region.Width(), region.Height());
	Mask mask;
	for (const Draw& draw : layer) {
		if (draw.clipMask != nullptr && draw.clipMask != mask.source)
			mask = MakeMask(draw.clipMask, region);
		const Mask* drawMask = (draw.clipMask != nullptr) ? &mask : nullptr;
		if (draw.shape != nullptr) {
			if (draw.texture == 0)
				DrawShape(canvas, *draw.shape, drawMask, region);
			continue;
		}
		FloatImage image = Resolve(RenderToCanvas(*draw.layer, region));
		if (draw.blurSigma > 0.0f)
			Blur(image, canvas.width, canvas.height, draw.blurSigma);
		for (size_t i = 0; i < image.size(); ++i) {
			const Pixel color = ToPixel(image[i]);
			if (color[3] == 0u)
				continue;
			for (int sample = 0; sample < NUM_SAMPLES; ++sample) {
				if (drawMask == nullptr || drawMask->samples[sample][i] != 0u)
					Blend(canvas.samples[sample][i], color);
			}
		}
	}
	return canvas;
}

} // namespace

std::vector<Rml::byte> Render(const Layer& layer, Rml::Rectanglei region)
{
	const FloatImage image = Resolve(RenderToCanvas(layer, region));
	std::vector<Rml::byte> result;
	result.reserve(image.size() * 4);
	for (const FloatPixel& color : image) {
		const Pixel pixel = ToPixel(color);
		result.insert(result.end(), pixel.begin(), pixel.end());
	}
	return result;
}

// The same formulas as in the OpenGL backend's gradient shader
std::vector<Rml::byte> RenderGradient(const Gradient& gradient, Rml::Rectanglef area, Rml::Vector2i size)
{
	const std::vector<float>& stops = gradient.stopPositions;
	const auto getPosition = [&](Rml::Vector2f pos) {
		const Rml::Vector2f toPos = pos - gradient.origin;
		const Rml::Vector2f v = gradient.vector;
		float t = 0.0f;
		switch (gradient.type) {
			case Gradient::Type::Linear: { t = v.DotProduct(toPos) / v.DotProduct(v); } break;
			case Gradient::Type::Radial: { t = (v * toPos).Magnitude(); } break;
			case Gradient::Type::Conic: {
				const Rml::Vector2f turned(v.x * toPos.x + v.y * toPos.y, -v.y * toPos.x + v.x * toPos.y);
				t = 0.5f + std::atan2(-turned.x, turned.y) / (2.0f * Rml::Math::RMLUI_PI);
			} break;
		}
		const float length = stops.back() - stops.front();
		if (gradient.repeating && length > 0.0f) {
			t = (t - stops.front()) / length;
			t = stops.front() + (t - std::floor(t)) * length;
		}
		return t;
	};

	std::vector<Rml::byte> result;
	if (stops.empty())
		return result;
	result.reserve(static_cast<size_t>(size.x) * size.y * 4);
	const Rml::Vector2f step = area.Size() / Rml::Vector2f(size);
	for (int y = 0; y < size.y; ++y) {
		for (int x = 0; x < size.x; ++x) {
			const float t = getPosition(area.TopLeft() + Rml::Vector2f(x + 0.5f, y + 0.5f) * step);
			Rml::Colourf color = gradient.stopColors[0];
			for (size_t i = 1; i < stops.size(); ++i) {
				const float width = stops[i] - stops[i - 1];
				float share = (width > 0.0f) ? std::clamp((t - stops[i - 1]) / width, 0.0f, 1.0f) : ((t >= stops[i]) ? 1.0f : 0.0f);
				share *= share * (3.0f - 2.0f * share);
				for (int c = 0; c < 4; ++c)
					color[c] += (gradient.stopColors[i][c] - color[c]) * share;
			}
			for (int c = 0; c < 4; ++c)
				result.push_back(static_cast<Rml::byte>(std::clamp(color[c] * 255.0f + 0.5f, 0.0f, 255.0f)));
		}
	}
	return result;
}

} // namespace RmlSoftware
