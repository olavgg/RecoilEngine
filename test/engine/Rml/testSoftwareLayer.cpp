/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "Rml/Backends/RmlUi_SoftwareLayer.h"

#include <catch_amalgamated.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

using namespace RmlSoftware;

namespace {
	using Color = std::array<int, 4>;

	const Rml::ColourbPremultiplied RED(255, 0, 0, 255);
	const Rml::ColourbPremultiplied HALF_BLUE(0, 0, 128, 128);

	std::shared_ptr<Shape> Box(float left, float top, float right, float bottom, Rml::ColourbPremultiplied color)
	{
		auto shape = std::make_shared<Shape>();
		for (const Rml::Vector2f pos : { Rml::Vector2f(left, top), Rml::Vector2f(right, top), Rml::Vector2f(right, bottom), Rml::Vector2f(left, bottom) }) {
			Rml::Vertex vertex;
			vertex.position = pos;
			vertex.colour = color;
			shape->vertices.push_back(vertex);
		}
		shape->indices = { 0, 1, 2, 0, 2, 3 };
		return shape;
	}

	Draw DrawOf(std::shared_ptr<const Shape> shape, std::shared_ptr<const ClipMask> clipMask = nullptr)
	{
		Draw draw;
		draw.shape = std::move(shape);
		draw.clipMask = std::move(clipMask);
		return draw;
	}

	struct Picture {
		Picture(const Layer& layer, int width, int height)
			: pixels(Render(layer, Rml::Rectanglei::FromSize({ width, height }))), width(width)
		{
			REQUIRE(pixels.size() == size_t(width) * height * 4);
		}

		Color At(int x, int y) const
		{
			const Rml::byte* pixel = &pixels[(size_t(y) * width + x) * 4];
			return { pixel[0], pixel[1], pixel[2], pixel[3] };
		}

		std::vector<Rml::byte> pixels;
		int width;
	};
}

TEST_CASE("SoftwareLayer_compares_contents")
{
	const auto mask = [](float right) {
		return std::make_shared<ClipMask>(ClipMask{ { Rml::ClipMaskOperation::Set, Box(0, 0, right, 5, RED) } });
	};
	const auto blurred = [&](float sigma) {
		Draw draw;
		draw.layer = std::make_shared<Layer>(Layer{ DrawOf(Box(1, 1, 3, 3, RED)) });
		draw.blurSigma = sigma;
		return draw;
	};
	const Layer layer = { DrawOf(Box(0, 0, 9, 9, RED), mask(5)), blurred(2) };
	CHECK(layer == Layer{ DrawOf(Box(0, 0, 9, 9, RED), mask(5)), blurred(2) });
	CHECK_FALSE(layer == Layer{ DrawOf(Box(0, 0, 9, 9, HALF_BLUE), mask(5)), blurred(2) });
	CHECK_FALSE(layer == Layer{ DrawOf(Box(0, 0, 9, 9, RED), mask(6)), blurred(2) });
	CHECK_FALSE(layer == Layer{ DrawOf(Box(0, 0, 9, 9, RED)), blurred(2) });
	CHECK_FALSE(layer == Layer{ DrawOf(Box(0, 0, 9, 9, RED), mask(5)), blurred(3) });
}

TEST_CASE("SoftwareLayer_fills_shapes")
{
	const Picture picture({ DrawOf(Box(1, 1, 3, 4, RED)) }, 5, 5);

	for (int y = 0; y < 5; ++y) {
		for (int x = 0; x < 5; ++x) {
			const bool inside = x >= 1 && x < 3 && y >= 1 && y < 4;
			CHECK(picture.At(x, y) == (inside ? Color{ 255, 0, 0, 255 } : Color{}));
		}
	}
}

TEST_CASE("SoftwareLayer_smooths_edges_and_leaves_no_seam_between_triangles")
{
	const Picture edge({ DrawOf(Box(0, 0, 1.5f, 1, RED)) }, 2, 1);
	CHECK(edge.At(1, 0) == Color{ 128, 0, 0, 128 });

	const Picture blended({ DrawOf(Box(0.3f, 0.2f, 40.7f, 23.1f, HALF_BLUE)) }, 41, 24);
	for (int y = 1; y < 23; ++y) {
		for (int x = 1; x < 40; ++x)
			REQUIRE(blended.At(x, y) == Color{ 0, 0, 128, 128 });
	}
}

TEST_CASE("SoftwareLayer_blends_in_order")
{
	const Picture picture({ DrawOf(Box(0, 0, 1, 1, RED)), DrawOf(Box(0, 0, 2, 1, HALF_BLUE)) }, 2, 1);

	CHECK(picture.At(0, 0) == Color{ 127, 0, 128, 255 });
	CHECK(picture.At(1, 0) == Color{ 0, 0, 128, 128 });
}

TEST_CASE("SoftwareLayer_mixes_the_colors_of_the_corners")
{
	auto box = Box(0, 0, 100, 1, RED);
	box->vertices[1].colour = box->vertices[2].colour = Rml::ColourbPremultiplied(0, 0, 0, 0);
	const Picture picture({ DrawOf(box) }, 100, 1);

	CHECK(std::abs(picture.At(0, 0)[0] - 254) <= 1);
	CHECK(std::abs(picture.At(50, 0)[0] - 126) <= 1);
	CHECK(picture.At(99, 0)[0] <= 2);
}

TEST_CASE("SoftwareLayer_moves_shapes")
{
	auto box = Box(0, 0, 1, 1, RED);
	box->transform = Rml::Matrix4f::Translate(12, 21, 0);
	const std::vector<Rml::byte> pixels = Render({ DrawOf(box) }, Rml::Rectanglei::FromPositionSize({ 10, 20 }, { 4, 4 }));

	CHECK(pixels[(1 * 4 + 2) * 4 + 3] == 255);
	CHECK(std::count(pixels.begin(), pixels.end(), 255) == 2);
}

TEST_CASE("SoftwareLayer_clips")
{
	using Operation = Rml::ClipMaskOperation;
	const auto left = Box(0, 0, 2, 4, RED);
	const auto top = Box(0, 0, 4, 2, RED);
	const auto render = [&](ClipMask clip) {
		return Picture({ DrawOf(Box(0, 0, 4, 4, RED), std::make_shared<ClipMask>(std::move(clip))) }, 4, 4);
	};
	const Color filled{ 255, 0, 0, 255 };

	const Picture set = render({ { Operation::Set, left } });
	CHECK(set.At(1, 3) == filled);
	CHECK(set.At(2, 3) == Color{});

	const Picture inverse = render({ { Operation::SetInverse, left } });
	CHECK(inverse.At(1, 3) == Color{});
	CHECK(inverse.At(2, 3) == filled);

	const Picture intersection = render({ { Operation::Set, left }, { Operation::Intersect, top } });
	CHECK(intersection.At(1, 1) == filled);
	CHECK(intersection.At(2, 1) == Color{});
	CHECK(intersection.At(1, 2) == Color{});
}

TEST_CASE("SoftwareLayer_blurs_like_a_gaussian")
{
	const float sigma = GENERATE(0.5f, 1.0f, 2.5f, 6.0f, 15.0f);
	constexpr int SIZE = 200;
	Draw blurred;
	blurred.layer = std::make_shared<Layer>(Layer{ DrawOf(Box(0, 0, 100, SIZE, RED)) });
	blurred.blurSigma = sigma;
	const Picture picture({ blurred }, SIZE, SIZE);

	const auto weight = [&](int distance) { return std::exp(-0.5f * distance * distance / (sigma * sigma)); };
	float sumOfWeights = 0.0f;
	for (int distance = -SIZE; distance <= SIZE; ++distance)
		sumOfWeights += weight(distance);

	float worst = 0.0f;
	for (int x = 60; x < 140; ++x) {
		float expected = 0.0f;
		for (int filled = 0; filled < 100; ++filled)
			expected += 255.0f * weight(x - filled) / sumOfWeights;
		worst = std::max(worst, std::abs(picture.At(x, SIZE / 2)[3] - expected));
	}
	CHECK(worst < 4.0f);
	CHECK(std::abs(picture.At(99, SIZE / 2)[3] + picture.At(100, SIZE / 2)[3] - 255) <= 2);
}

TEST_CASE("SoftwareLayer_leaves_out_textures")
{
	Draw text = DrawOf(Box(0, 0, 2, 2, RED));
	text.texture = 5;
	CHECK(Picture({ text }, 2, 2).At(0, 0) == Color{});
}

TEST_CASE("SoftwareLayer_gradients")
{
	Gradient gradient;
	gradient.stopPositions = { 0.0f, 1.0f };
	gradient.stopColors = { { 1, 0, 0, 1 }, { 0, 0, 0, 0 } };
	const auto redAt = [&](Rml::Vector2f pos) {
		return int(RenderGradient(gradient, Rml::Rectanglef::FromPositionSize(pos, { 0.01f, 0.01f }), { 1, 1 })[0]);
	};

	SECTION("linear")
	{
		gradient.origin = { 10, 0 };
		gradient.vector = { 20, 0 };
		CHECK(redAt({ 0, 0 }) == 255);
		CHECK(std::abs(redAt({ 20, 7 }) - 127) <= 1);
		CHECK(redAt({ 35, 0 }) == 0);
		gradient.repeating = true;
		CHECK(std::abs(redAt({ 40, 0 }) - 127) <= 1);
	}
	SECTION("radial")
	{
		gradient.type = Gradient::Type::Radial;
		gradient.origin = { 50, 50 };
		gradient.vector = { 1.0f / 10, 1.0f / 40 };
		CHECK(std::abs(redAt({ 55, 50 }) - 127) <= 1);
		CHECK(std::abs(redAt({ 50, 30 }) - 127) <= 1);
		CHECK(redAt({ 50, 95 }) == 0);
	}
	SECTION("conic")
	{
		gradient.type = Gradient::Type::Conic;
		gradient.vector = { 1, 0 };
		CHECK(redAt({ 1, -100 }) >= 254);
		CHECK(std::abs(redAt({ 0, 100 }) - 127) <= 1);
		CHECK(redAt({ -1, -100 }) <= 1);
	}
	SECTION("hard edges")
	{
		gradient.vector = { 10, 0 };
		gradient.stopPositions = { 0.0f, 0.5f, 0.5f, 1.0f };
		gradient.stopColors = { { 1, 0, 0, 1 }, { 1, 0, 0, 1 }, { 0, 0, 1, 1 }, { 0, 0, 1, 1 } };
		CHECK(redAt({ 4.9f, 0 }) == 255);
		CHECK(redAt({ 5.1f, 0 }) == 0);
	}
}
