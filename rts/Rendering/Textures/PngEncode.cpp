/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "PngEncode.h"

#include <algorithm>
#include <cstring>

#include <zlib.h>

namespace {
	constexpr uint32_t MAX_CHUNK_SIZE = 0x7FFFFFFF;
	constexpr uint8_t FILTER_AVERAGE = 3;

	void PutBigEndian(uint8_t* dst, uint32_t value)
	{
		dst[0] = value >> 24;
		dst[1] = value >> 16;
		dst[2] = value >> 8;
		dst[3] = value;
	}

	// a chunk is its length, its name, its data and a checksum of name and data
	size_t BeginChunk(std::vector<uint8_t>& file, const char* name)
	{
		const size_t start = file.size();
		file.resize(start + 8);
		std::memcpy(&file[start + 4], name, 4);
		return start;
	}

	bool EndChunk(std::vector<uint8_t>& file, size_t start)
	{
		const size_t size = file.size() - start - 8;

		if (size > MAX_CHUNK_SIZE)
			return false;

		PutBigEndian(&file[start], size);
		const uint32_t sum = crc32_z(0, &file[start + 4], size + 4);
		file.resize(file.size() + 4);
		PutBigEndian(&file[file.size() - 4], sum);
		return true;
	}

	// every byte becomes its difference to the mean of the pixels to its left and above
	void FilterRow(uint8_t* dst, const uint8_t* row, const uint8_t* above, size_t size, size_t pixelSize)
	{
		*(dst++) = FILTER_AVERAGE;

		for (size_t i = 0; i < pixelSize; ++i) {
			dst[i] = row[i] - (above[i] >> 1);
		}
		for (size_t i = pixelSize; i < size; ++i) {
			dst[i] = row[i] - ((row[i - pixelSize] + above[i]) >> 1);
		}
	}
}

std::vector<uint8_t> EncodePng(const uint8_t* pixels, uint32_t width, uint32_t height, uint32_t channels, bool dropAlpha)
{
	// gray, gray with alpha, RGB, RGBA
	static constexpr uint8_t COLOR_TYPES[] = {0, 0, 4, 2, 6};
	static constexpr uint8_t SIGNATURE[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};

	if (width == 0 || height == 0 || width > MAX_CHUNK_SIZE || height > MAX_CHUNK_SIZE || channels == 0 || channels > 4)
		return {};

	const bool hasAlpha = (channels % 2 == 0);
	const uint32_t outChannels = channels - uint32_t(dropAlpha && hasAlpha);
	const size_t rowSize = size_t(width) * outChannels;

	z_stream stream = {};

	// run-length matching is the fastest strategy, and filtered pictures lose little by it
	if (deflateInit2(&stream, Z_BEST_SPEED, Z_DEFLATED, MAX_WBITS, MAX_MEM_LEVEL, Z_RLE) != Z_OK)
		return {};

	std::vector<uint8_t> file(std::begin(SIGNATURE), std::end(SIGNATURE));

	const size_t header = BeginChunk(file, "IHDR");
	uint8_t info[13] = {};
	PutBigEndian(&info[0], width);
	PutBigEndian(&info[4], height);
	info[8] = 8; // bits per channel
	info[9] = COLOR_TYPES[outChannels];
	file.insert(file.end(), std::begin(info), std::end(info));
	EndChunk(file, header);

	const size_t data = BeginChunk(file, "IDAT");

	std::vector<uint8_t> packed(outChannels == channels ? 0 : rowSize * 2);
	std::vector<uint8_t> filtered(rowSize + 1);
	std::vector<uint8_t> output(std::max<size_t>(256 * 1024, rowSize));
	const std::vector<uint8_t> nothing(rowSize, 0);

	const uint8_t* above = nothing.data();
	bool success = true;

	for (uint32_t y = 0; y < height && success; ++y) {
		const uint8_t* row = pixels + size_t(y) * width * channels;

		if (outChannels != channels) {
			uint8_t* dst = &packed[(y % 2) * rowSize];

			for (size_t x = 0; x < width; ++x) {
				for (uint32_t c = 0; c < outChannels; ++c) {
					dst[x * outChannels + c] = row[x * channels + c];
				}
			}
			row = dst;
		}

		FilterRow(filtered.data(), row, above, rowSize, outChannels);
		above = row;

		const bool last = (y + 1 == height);
		stream.next_in = filtered.data();
		stream.avail_in = filtered.size();
		int result = Z_OK;

		do {
			stream.next_out = output.data();
			stream.avail_out = output.size();
			result = deflate(&stream, last ? Z_FINISH : Z_NO_FLUSH);
			file.insert(file.end(), output.data(), stream.next_out);
		} while (result == Z_OK && stream.avail_out == 0);

		success = (result == Z_OK || result == Z_BUF_ERROR || (last && result == Z_STREAM_END));
		success = success && (!last || result == Z_STREAM_END);
	}

	deflateEnd(&stream);

	if (!success || !EndChunk(file, data))
		return {};

	EndChunk(file, BeginChunk(file, "IEND"));
	return file;
}
