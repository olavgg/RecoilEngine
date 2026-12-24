/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#pragma once

#include <cstdint>
#include <vector>

/**
 * Encodes 8-bit pixels as a PNG file, tuned for speed: about eight times as fast as one pass of DevIL for files that
 * are some fifteen percent larger.
 *
 * @param pixels rows from top to bottom without padding, 1 (gray), 2 (gray, alpha), 3 (RGB) or 4 (RGBA) bytes per pixel
 * @param dropAlpha leaves the last channel out of an image that has alpha
 * @return the bytes of the file, empty on failure
 */
std::vector<uint8_t> EncodePng(const uint8_t* pixels, uint32_t width, uint32_t height, uint32_t channels, bool dropAlpha);
