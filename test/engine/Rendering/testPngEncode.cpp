/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <zlib.h>

#include "Rendering/Textures/PngEncode.h"

#include <catch_amalgamated.hpp>

namespace {
	struct Picture {
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t channels = 0;
		std::vector<uint8_t> pixels;
	};

	uint32_t GetBigEndian(const uint8_t* src)
	{
		return (uint32_t(src[0]) << 24) | (uint32_t(src[1]) << 16) | (uint32_t(src[2]) << 8) | uint32_t(src[3]);
	}

	// decodes by the PNG specification, all five row filters included
	Picture Decode(const std::vector<uint8_t>& file)
	{
		static constexpr uint8_t SIGNATURE[] = {137, 80, 78, 71, 13, 10, 26, 10};
		static constexpr uint32_t CHANNELS[] = {1, 0, 3, 0, 2, 0, 4};

		REQUIRE(file.size() > 8);
		REQUIRE(std::memcmp(file.data(), SIGNATURE, 8) == 0);

		Picture picture;
		std::vector<uint8_t> packed;
		std::string names;

		for (size_t pos = 8; pos < file.size(); ) {
			REQUIRE(pos + 12 <= file.size());
			const uint32_t size = GetBigEndian(&file[pos]);
			REQUIRE(pos + 12 + size <= file.size());
			const uint8_t* data = &file[pos + 8];
			REQUIRE(GetBigEndian(data + size) == crc32(0, data - 4, size + 4));

			const std::string name(reinterpret_cast<const char*>(data - 4), 4);
			names += name + " ";

			if (name == "IHDR") {
				REQUIRE(size == 13);
				picture.width = GetBigEndian(data);
				picture.height = GetBigEndian(data + 4);
				REQUIRE(data[8] == 8);
				REQUIRE(data[9] <= 6);
				picture.channels = CHANNELS[data[9]];
				REQUIRE((data[10] | data[11] | data[12]) == 0);
			} else if (name == "IDAT") {
				packed.insert(packed.end(), data, data + size);
			}
			pos += 12 + size;
		}
		REQUIRE(names == "IHDR IDAT IEND ");

		const size_t rowSize = size_t(picture.width) * picture.channels;
		std::vector<uint8_t> rows((rowSize + 1) * picture.height);
		uLongf unpackedSize = rows.size();
		REQUIRE(uncompress(rows.data(), &unpackedSize, packed.data(), packed.size()) == Z_OK);
		REQUIRE(unpackedSize == rows.size());

		picture.pixels.resize(rowSize * picture.height);

		for (size_t y = 0; y < picture.height; ++y) {
			const uint8_t* src = &rows[y * (rowSize + 1)];
			uint8_t* dst = &picture.pixels[y * rowSize];

			for (size_t i = 0; i < rowSize; ++i) {
				const int left = (i >= picture.channels) ? dst[i - picture.channels] : 0;
				const int above = (y > 0) ? *(dst + i - rowSize) : 0;
				const int corner = (i >= picture.channels && y > 0) ? *(dst + i - rowSize - picture.channels) : 0;
				const int toLeft = std::abs(above - corner);
				const int toAbove = std::abs(left - corner);
				const int toCorner = std::abs(left + above - 2 * corner);
				const int nearest = (toLeft <= toAbove && toLeft <= toCorner) ? left : (toAbove <= toCorner) ? above : corner;
				const int guesses[] = {0, left, above, (left + above) / 2, nearest};

				REQUIRE(src[0] <= 4);
				dst[i] = src[i + 1] + guesses[src[0]];
			}
		}
		return picture;
	}

	std::vector<uint8_t> MakePixels(uint32_t width, uint32_t height, uint32_t channels, bool noise)
	{
		std::vector<uint8_t> pixels(size_t(width) * height * channels);
		uint32_t state = 12345;

		for (size_t i = 0; i < pixels.size(); ++i) {
			state = state * 1664525u + 1013904223u;
			pixels[i] = noise ? (state >> 24) : (i / channels % width) * 3 + (i % channels) * 40;
		}
		return pixels;
	}
}

TEST_CASE("PngEncode_keeps_every_pixel")
{
	const uint32_t channels = GENERATE(1, 2, 3, 4);
	const bool noise = GENERATE(false, true);
	const auto [width, height] = GENERATE(table<uint32_t, uint32_t>({{1, 1}, {1, 7}, {5, 1}, {33, 17}, {700, 301}}));

	const std::vector<uint8_t> pixels = MakePixels(width, height, channels, noise);
	const Picture picture = Decode(EncodePng(pixels.data(), width, height, channels, false));

	CHECK(picture.width == width);
	CHECK(picture.height == height);
	CHECK(picture.channels == channels);
	CHECK(picture.pixels == pixels);
}

TEST_CASE("PngEncode_leaves_out_alpha")
{
	const uint32_t channels = GENERATE(2, 4);
	const std::vector<uint8_t> pixels = MakePixels(33, 17, channels, true);
	const Picture picture = Decode(EncodePng(pixels.data(), 33, 17, channels, true));

	std::vector<uint8_t> expected;
	for (size_t i = 0; i < pixels.size(); ++i) {
		if (i % channels != channels - 1)
			expected.push_back(pixels[i]);
	}

	CHECK(picture.channels == channels - 1);
	CHECK(picture.pixels == expected);
}

TEST_CASE("PngEncode_keeps_images_without_alpha_whole")
{
	const std::vector<uint8_t> pixels = MakePixels(33, 17, 3, true);
	const Picture picture = Decode(EncodePng(pixels.data(), 33, 17, 3, true));

	CHECK(picture.channels == 3);
	CHECK(picture.pixels == pixels);
}

TEST_CASE("PngEncode_refuses_what_a_PNG_cannot_hold")
{
	const uint8_t pixel[8] = {};

	CHECK(EncodePng(pixel, 0, 1, 1, false).empty());
	CHECK(EncodePng(pixel, 1, 0, 1, false).empty());
	CHECK(EncodePng(pixel, 1, 1, 0, false).empty());
	CHECK(EncodePng(pixel, 1, 1, 5, false).empty());
}
