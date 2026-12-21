/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "IconHandler.h"

#include <algorithm>
#include <cassert>
#include <locale>
#include <cctype>
#include <cmath>

#include <fmt/format.h>

#include "Rendering/GL/myGL.h"
#include "Rendering/GL/RenderBuffers.h"
#include "Rendering/GlobalRendering.h"
#include "System/Config/ConfigHandler.h"
#include "System/Log/ILog.h"
#include "System/UnorderedSet.hpp"
#include "System/UnorderedMap.hpp"
#include "System/StringUtil.h"
#include "System/FileSystem/DataDirsAccess.h"
#include "System/FileSystem/FileHandler.h"
#include "System/Threading/ThreadPool.h"
#include "Lua/LuaParser.h"
#include "Textures/AtlasCache.h"
#include "Textures/Bitmap.h"
#include "Textures/Texture.hpp"
#include "Textures/TextureRenderAtlas.h"
#include "System/Exceptions.h"

namespace icon {

CIconHandler iconHandler;

/******************************************************************************/
//
//  CIconHandler
//

void CIconHandler::Kill()
{
	defaultIconIdx = INVALID_ICON_INDEX;
	drawOrderIconCount = 0;

	glDeleteTextures(2, atlasTextureIDs.data());
	atlasTextureIDs = { 0 };
	atlasTextureSizes = { int2{0, 0}, int2{0, 0} };

	atlases = { nullptr };
	atlasNeedsUpdate = { false };

	iconsMap.clear();
	iconsData.clear();
}


void CIconHandler::DumpAtlasTextures(const std::string& fileExt) const
{
	if (atlasTextureIDs[0]) {
		for (int level = 0; level < DEFAULT_NUM_OF_TEXTURE_LEVELS; ++level) {
			glSaveTexture(atlasTextureIDs[0], fmt::format("IconsAtlas1-{}.{}", level, fileExt).c_str(), level);
		}
	}
	if (atlasTextureIDs[1]) {
		for (int level = 0; level < DEFAULT_NUM_OF_TEXTURE_LEVELS; ++level) {
			glSaveTexture(atlasTextureIDs[1], fmt::format("IconsAtlas2-{}.{}", level, fileExt).c_str(), level);
		}
	}
}

bool CIconHandler::UpdateAtlasData(size_t atlasIdx, bool* hadOomFailure)
{
	auto& atlas = atlases[atlasIdx];
	if (atlas)
		return true;

	atlas = std::make_unique<CTextureRenderAtlas>(CTextureAtlas::ATLAS_ALLOC_LEGACY, 0, 0, DEFAULT_NUM_OF_TEXTURE_LEVELS, GL_RGBA8, IntToString(atlasIdx, "IconsAtlas_%i"));

	spring::unordered_set<std::string> invalidIcons;

	// Sort icon names to ensure deterministic ordering across runs
	std::vector<std::string> sortedIconNames;
	sortedIconNames.reserve(iconsMap.size());
	for (const auto& [iconName, _] : iconsMap) {
		sortedIconNames.push_back(iconName);
	}
	std::sort(sortedIconNames.begin(), sortedIconNames.end());

	spring::unordered_map<std::string, size_t> fileToUniqueIdx;
	std::vector<std::string> uniqueFiles;
	uniqueFiles.reserve(sortedIconNames.size());

	for (const auto& iconName : sortedIconNames) {
		const auto iconIndex = iconsMap[iconName];
		const auto& iconData = iconsData[iconIndex];

		if (iconData.GetAtlasIndex() != atlasIdx)
			continue;

		const std::string& fileName = iconData.GetFileName();
		if (fileToUniqueIdx.find(fileName) == fileToUniqueIdx.end()) {
			fileToUniqueIdx.emplace(fileName, uniqueFiles.size());
			uniqueFiles.push_back(fileName);
		}
	}

	// Group icon entries by unique source file so we can decode in pool-bounded chunks and
	// release each chunk's CBitmaps before decoding the next chunk (with sequential OOM retry).
	std::vector<std::vector<std::string>> iconsPerUniqueFile(uniqueFiles.size());
	for (const auto& iconName : sortedIconNames) {
		const auto iconIndex = iconsMap[iconName];
		const auto& iconData = iconsData[iconIndex];
		if (iconData.GetAtlasIndex() != atlasIdx)
			continue;
		iconsPerUniqueFile[fileToUniqueIdx[iconData.GetFileName()]].push_back(iconName);
	}

	constexpr size_t CHUNK_SIZE = 16u;
	for (size_t chunkBeg = 0; chunkBeg < uniqueFiles.size(); chunkBeg += CHUNK_SIZE) {
		const size_t chunkEnd = std::min(chunkBeg + CHUNK_SIZE, uniqueFiles.size());
		const size_t chunkLen = chunkEnd - chunkBeg;

		std::vector<CBitmap> chunkBMs(chunkLen);
		std::vector<uint8_t> chunkLoaded(chunkLen, 0);
		std::vector<uint8_t> chunkOom(chunkLen, 0);

		if (chunkLen > 1) {
			for_mt_chunk(0, chunkLen, [chunkBeg, &uniqueFiles, &chunkBMs, &chunkLoaded, &chunkOom](const int localIdx) {
				const std::string& fn = uniqueFiles[chunkBeg + localIdx];
				try {
					if (CFileHandler::FileExists(fn, SPRING_VFS_ALL) && chunkBMs[localIdx].Load(fn))
						chunkLoaded[localIdx] = 1;
				} catch (const std::bad_alloc&) {
					chunkBMs[localIdx] = CBitmap();
					chunkOom[localIdx] = 1;
				}
			}, 1, 4);
		} else {
			const std::string& fn = uniqueFiles[chunkBeg];
			try {
				if (CFileHandler::FileExists(fn, SPRING_VFS_ALL) && chunkBMs[0].Load(fn))
					chunkLoaded[0] = 1;
			} catch (const std::bad_alloc&) {
				chunkBMs[0] = CBitmap();
				chunkOom[0] = 1;
			}
		}

		for (size_t localIdx = 0; localIdx < chunkLen; ++localIdx) {
			if (chunkOom[localIdx])
				continue;
			const size_t uIdx = chunkBeg + localIdx;
			const std::string& fileName = uniqueFiles[uIdx];
			for (const std::string& iconName : iconsPerUniqueFile[uIdx]) {
				const auto& iconData = iconsData[iconsMap[iconName]];
				if (!chunkLoaded[localIdx] || !atlas->AddTexFromBitmap(iconName, chunkBMs[localIdx], fileName, iconData.GetSrcTexCoords())) {
					LOG_L(L_WARNING, "[CIconHandler::%s] Failed to load icon=%s, bitmap=%s", __func__, iconName.c_str(), fileName.c_str());
					invalidIcons.emplace(iconName);
				}
			}
			chunkBMs[localIdx] = CBitmap();
		}
		chunkBMs.clear();

		for (size_t localIdx = 0; localIdx < chunkLen; ++localIdx) {
			if (!chunkOom[localIdx])
				continue;
			const size_t uIdx = chunkBeg + localIdx;
			const std::string& fileName = uniqueFiles[uIdx];
			CBitmap bm;
			bool ok = false;
			try {
				ok = CFileHandler::FileExists(fileName, SPRING_VFS_ALL) && bm.Load(fileName);
			} catch (const std::bad_alloc&) {
				ok = false;
			}
			if (!ok && hadOomFailure != nullptr)
				*hadOomFailure = true;
			for (const std::string& iconName : iconsPerUniqueFile[uIdx]) {
				const auto& iconData = iconsData[iconsMap[iconName]];
				if (!ok || !atlas->AddTexFromBitmap(iconName, bm, fileName, iconData.GetSrcTexCoords())) {
					LOG_L(L_WARNING, "[CIconHandler::%s] Failed to load icon=%s, bitmap=%s", __func__, iconName.c_str(), fileName.c_str());
					invalidIcons.emplace(iconName);
				}
			}
		}
	}

	// everything above was loaded from a single image atlas, no need to run CTextureRenderAtlas machinery
	if (auto allFiles = atlas->GetAllFileNames(); allFiles.size() == 1) {
		const auto& uniqueSubTexMap = atlas->GetUniqueSubTexMap();
		for (const auto& [iconName, uniqSubTexName] : atlas->GetNameToUniqueSubTexMap()) {
			auto it = uniqueSubTexMap.find(uniqSubTexName);
			auto& item = iconsData[*iconsMap.try_get(iconName)];
			item.SetTexCoords(AtlasedTexture{ it->second.subTexCoords, 0 });
		}
	}

	if (auto it = invalidIcons.find("default"); it != invalidIcons.end()) {
		bool res = atlas->AddTexFromFile("default", "bitmaps/defaultradardot.png");
		assert(res);
		invalidIcons.erase(it);
	}

	if (!atlas->CalculateAtlas()) {
		atlas = nullptr;
		return false;
	}

	for (const auto& [iconName, _] : atlas->GetNameToUniqueSubTexMap()) {
		auto& item = iconsData[*iconsMap.try_get(iconName)];
		item.SetTexCoords(atlas->GetTexture(iconName));
	}

	const auto& defTC = iconsData[defaultIconIdx].GetTexCoords();
	for (const auto& iconName : invalidIcons) {
		auto& item = iconsData[*iconsMap.try_get(iconName)];
		item.SetTexCoords(defTC);
	}

	return true;
}

bool CIconHandler::CreateAtlasTexture(size_t atlasIdx)
{
	auto& atlas = atlases[atlasIdx];

	if (!atlas)
		return false;

	if (auto allFiles = atlas->GetAllFileNames(); allFiles.size() == 1) {
		CBitmap bm;

		if (!bm.Load(*allFiles.begin()))
			return false;

		glDeleteTextures(1, &atlasTextureIDs[atlasIdx]);
		atlasTextureIDs[atlasIdx] = 0; // just in case
		atlasTextureIDs[atlasIdx] = bm.CreateMipMapTexture();
		atlasTextureSizes[atlasIdx] = int2(bm.xsize, bm.ysize);

		// CBitmap::CreateTexture defaults to GL_REPEAT, which is not what we want for atlas
		glBindTexture(GL_TEXTURE_2D, atlasTextureIDs[atlasIdx]);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

		return true;
	}

	if (!atlas->CreateAtlasTexture())
		return false;

	atlasTextureSizes[atlasIdx] = atlas->GetAtlasSize();

	if (atlasTextureIDs[atlasIdx]) {
		glDeleteTextures(1, &atlasTextureIDs[atlasIdx]);
		atlasTextureIDs[atlasIdx] = 0; // just in case
	}

	atlasTextureIDs[atlasIdx] = atlas->DisownTexture();
	atlas = nullptr;

	return true;
}

void CIconHandler::LoadIcons(const std::string& filename)
{
	LuaParser luaParser(filename, SPRING_VFS_MOD_BASE, SPRING_VFS_MOD_BASE);

	if (!luaParser.Execute())
		throw content_error(fmt::format("{}: {}", filename, luaParser.GetErrorLog()));

	const LuaTable iconTypes = luaParser.GetRoot();

	std::vector<std::string> iconNames;
	iconTypes.GetKeys(iconNames);

	for (const auto& iconName : iconNames) {
		const auto iconTable = iconTypes.SubTable(iconName);
		AddIcon(0,
			iconName,
			iconTable.GetString("bitmap", ""),
			iconTable.GetFloat("size", 1.0f),
			iconTable.GetFloat("distance", 1.0f),
			iconTable.GetBool("radiusAdjust", false),
			iconTable.GetFloat("u0", 0.0f),
			iconTable.GetFloat("v0", 0.0f),
			iconTable.GetFloat("u1", 1.0f),
			iconTable.GetFloat("v1", 1.0f),
			iconTable.GetFloat("drawOrder", 0.0f)
		);
	}

	atlasNeedsUpdate.set(0);

	// force Update()
	Update();
}

bool CIconHandler::AddIcon(
	uint32_t atlasIndex,
	const std::string& iconName,
	const std::string& texFileName,
	float size,
	float distance,
	bool radAdj,
	float u0, float v0, float u1, float v1,
	float drawOrder
) {
	auto it = iconsMap.find(iconName);
	if (it != iconsMap.end()) {
		FreeIcon(iconName);
	} else {
		it = iconsMap.emplace(iconName, iconsData.size()).first;
		iconsData.emplace_back();
	}

	iconsData[it->second] = IconData{
		iconName,
		texFileName,
		size,
		distance,
		atlasIndex,
		radAdj,
		float4{u0, v0, u1, v1},
		drawOrder
	};

	drawOrderIconCount += (drawOrder != 0.0f);

	// do basic check instead of the full load procedure
	return CFileHandler::FileExists(texFileName, SPRING_VFS_ALL);
}


bool CIconHandler::FreeIcon(const std::string& iconName)
{
	if (iconName == "default")
		return false;

	auto it = iconsMap.find(iconName);

	if (it == iconsMap.end())
		return false;

	if (const auto& ai = iconsData[it->second].GetAtlasIndex(); ai > 0) {
		atlasNeedsUpdate.set(ai);
	}

	drawOrderIconCount -= (iconsData[it->second].GetDrawOrder() != 0.0f);

	iconsData[it->second] = IconData{};
	it->second = defaultIconIdx;

	return true;
}

namespace {

struct IconAtlasCacheHeader {
	uint32_t magic;
	uint32_t version;
	int32_t width;
	int32_t height;
	int32_t numLevels;
	uint32_t numIcons;
	uint32_t isCompressed;
	uint32_t glInternalFormat;
	uint64_t gpuDriverHash;
	uint64_t dataOffset;
	uint64_t pixelBytes;
};

static constexpr uint32_t ICON_ATLAS_CACHE_MAGIC = 0x41434952u; // "RICA"
static constexpr uint32_t ICON_ATLAS_CACHE_VERSION = 4u;

static uint64_t ComputeMipChainBytes(int32_t w, int32_t h, int32_t numLevels) {
	uint64_t total = 0;
	for (int32_t lvl = 0; lvl < numLevels; ++lvl) {
		const uint64_t mw = static_cast<uint64_t>(std::max(w >> lvl, 1));
		const uint64_t mh = static_cast<uint64_t>(std::max(h >> lvl, 1));
		total += mw * mh * 4ull;
	}
	return total;
}

} // namespace

bool CIconHandler::TryLoadCachedAtlas(size_t atlasIdx, std::string& outCacheKey)
{
	outCacheKey.clear();
#ifdef HEADLESS
	return false;
#else
	if (!AtlasCache::IsEnabled() || atlases[atlasIdx] != nullptr)
		return false;

	const std::string modKey = SMFMapCache::GetCurrentModKey();
	const std::string mapKey = SMFMapCache::GetCurrentMapKey();
	if (modKey.empty() || mapKey.empty())
		return false;

	std::vector<std::string> sortedIconNames;
	sortedIconNames.reserve(iconsMap.size());
	for (const auto& [iconName, iconIndex] : iconsMap) {
		if (iconsData[iconIndex].GetAtlasIndex() == atlasIdx)
			sortedIconNames.push_back(iconName);
	}
	if (sortedIconNames.empty())
		return false;
	std::sort(sortedIconNames.begin(), sortedIconNames.end());

	uint64_t h = SMFMapCache::HashString64(modKey);
	h = SMFMapCache::HashString64(mapKey, h);
	h = SMFMapCache::HashU64(static_cast<uint64_t>(atlasIdx), h);
	h = SMFMapCache::HashU64(static_cast<uint64_t>(DEFAULT_NUM_OF_TEXTURE_LEVELS), h);
	h = SMFMapCache::HashU64(static_cast<uint64_t>(globalRendering->maxTextureSize), h);
	h = SMFMapCache::HashU64(globalRendering->compressTextures ? 1u : 0u, h);
	if (configHandler != nullptr) {
		h = SMFMapCache::HashU64(static_cast<uint64_t>(configHandler->GetInt("MaxTextureAtlasSizeX")), h);
		h = SMFMapCache::HashU64(static_cast<uint64_t>(configHandler->GetInt("MaxTextureAtlasSizeY")), h);
	}

	const bool hasRawIconsDir = !dataDirsAccess.LocateDir("icons").empty() || !dataDirsAccess.LocateDir("bitmaps").empty();
	spring::unordered_set<std::string> checkedRawFiles;
	for (const std::string& iconName : sortedIconNames) {
		const auto& iconData = iconsData[iconsMap[iconName]];
		const std::string& fn = iconData.GetFileName();
		if (hasRawIconsDir && !fn.empty() && checkedRawFiles.insert(fn).second) {
			// Skip disk cache if local raw filesystem overrides an icon texture
			if (CFileHandler::FileExists(fn, SPRING_VFS_RAW))
				return false;
		}
		h = SMFMapCache::HashString64(iconName, h);
		h = SMFMapCache::HashString64(fn, h);
		const float4& stc = iconData.GetSrcTexCoords();
		uint32_t bits[4];
		std::memcpy(bits, &stc.x, sizeof(bits));
		for (uint32_t b : bits)
			h = SMFMapCache::HashU64(b, h);
	}

	outCacheKey = "icons_" + std::to_string(atlasIdx) + "_" + SMFMapCache::FormatHash64(h);
	const std::string writeRoot = SMFMapCache::GetWriteRoot();
	if (writeRoot.empty())
		return false;

	const std::string path = writeRoot + "cache/atlases/" + outCacheKey + ".ratlas";
	AtlasCache::MappedFile mapped;
	if (!mapped.Open(path) || mapped.Size() < sizeof(IconAtlasCacheHeader))
		return false;

	const uint8_t* base = mapped.Data();
	const size_t fileSize = mapped.Size();
	size_t cursor = 0;

	IconAtlasCacheHeader hdr{};
	std::memcpy(&hdr, base, sizeof(hdr));
	cursor += sizeof(hdr);

	const uint32_t wantCompressed = globalRendering->compressTextures ? 1u : 0u;
	if (hdr.magic != ICON_ATLAS_CACHE_MAGIC || hdr.version != ICON_ATLAS_CACHE_VERSION
		|| hdr.width <= 0 || hdr.height <= 0 || hdr.width > globalRendering->maxTextureSize || hdr.height > globalRendering->maxTextureSize
		|| hdr.numLevels < 1 || hdr.numLevels > DEFAULT_NUM_OF_TEXTURE_LEVELS
		|| hdr.numIcons != sortedIconNames.size()
		|| hdr.isCompressed != wantCompressed
		|| hdr.dataOffset < sizeof(hdr) || hdr.dataOffset > fileSize)
	{
		return false;
	}

	if (hdr.isCompressed != 0u) {
		if (hdr.glInternalFormat == 0u || hdr.gpuDriverHash != AtlasCache::GetGpuDriverHash())
			return false;
	} else {
		const uint64_t expectedPixelBytes = ComputeMipChainBytes(hdr.width, hdr.height, hdr.numLevels);
		if (hdr.pixelBytes != expectedPixelBytes || hdr.pixelBytes > 256ull * 1024ull * 1024ull || hdr.dataOffset + hdr.pixelBytes > fileSize)
			return false;
	}

	std::vector<std::pair<std::string, AtlasedTexture>> cachedUVs;
	cachedUVs.reserve(hdr.numIcons);
	for (uint32_t i = 0; i < hdr.numIcons; ++i) {
		if (cursor + sizeof(uint32_t) > hdr.dataOffset)
			return false;
		uint32_t nameLen = 0;
		std::memcpy(&nameLen, base + cursor, sizeof(nameLen));
		cursor += sizeof(nameLen);
		if (nameLen > 4096 || cursor + nameLen + sizeof(float) * 4u + sizeof(uint32_t) > hdr.dataOffset)
			return false;
		std::string name(reinterpret_cast<const char*>(base + cursor), nameLen);
		cursor += nameLen;
		float tc[4]{};
		uint32_t pageNum = 0;
		std::memcpy(tc, base + cursor, sizeof(tc));
		cursor += sizeof(tc);
		std::memcpy(&pageNum, base + cursor, sizeof(pageNum));
		cursor += sizeof(pageNum);
		if (name != sortedIconNames[i])
			return false;
		cachedUVs.emplace_back(std::move(name), AtlasedTexture{ tc[0], tc[1], tc[2], tc[3], pageNum });
	}

	std::vector<uint32_t> compressedLevelSizes;
	if (hdr.isCompressed != 0u) {
		const size_t sizesBytes = static_cast<size_t>(hdr.numLevels) * sizeof(uint32_t);
		if (cursor + sizesBytes > hdr.dataOffset)
			return false;
		compressedLevelSizes.resize(static_cast<size_t>(hdr.numLevels));
		std::memcpy(compressedLevelSizes.data(), base + cursor, sizesBytes);
		uint64_t totalCompressed = 0;
		for (uint32_t sz : compressedLevelSizes) {
			if (sz == 0u)
				return false;
			totalCompressed += sz;
		}
		if (totalCompressed != hdr.pixelBytes || totalCompressed > 256ull * 1024ull * 1024ull || hdr.dataOffset + totalCompressed > fileSize)
			return false;
	}

	if (atlasTextureIDs[atlasIdx]) {
		glDeleteTextures(1, &atlasTextureIDs[atlasIdx]);
		atlasTextureIDs[atlasIdx] = 0;
	}

	GL::TextureCreationParams tcp{
		.texID = 0,
		.reqNumLevels = hdr.numLevels,
		.linearMipMapFilter = true,
		.linearTextureFilter = true,
		.wrapMirror = false
	};

	const uint8_t* payload = base + hdr.dataOffset;
	uint32_t newTexID = 0;

	if (hdr.isCompressed != 0u) {
		GL::Texture2D tex = GL::Texture2D::CreateCompressed(
			static_cast<uint32_t>(hdr.width), static_cast<uint32_t>(hdr.height), hdr.glInternalFormat, tcp
		);
		if (!tex.IsValid())
			return false;
		{
			auto binding = tex.ScopedBind();
			size_t offset = 0;
			for (int32_t lvl = 0; lvl < hdr.numLevels; ++lvl) {
				tex.UploadCompressedImage(payload + offset, static_cast<int32_t>(compressedLevelSizes[lvl]), lvl);
				offset += compressedLevelSizes[lvl];
			}
		}
		newTexID = tex.DisOwn();
	} else {
		GL::Texture2D tex(static_cast<uint32_t>(hdr.width), static_cast<uint32_t>(hdr.height), GL_RGBA8, tcp, false);
		if (!tex.IsValid())
			return false;
		{
			auto binding = tex.ScopedBind();
			size_t offset = 0;
			for (int32_t lvl = 0; lvl < hdr.numLevels; ++lvl) {
				const int32_t mw = std::max(hdr.width >> lvl, 1);
				const int32_t mh = std::max(hdr.height >> lvl, 1);
				tex.UploadSubImage(payload + offset, 0, 0, mw, mh, lvl);
				offset += static_cast<size_t>(mw) * static_cast<size_t>(mh) * 4u;
			}
		}
		newTexID = tex.DisOwn();
	}

	atlasTextureIDs[atlasIdx] = newTexID;
	atlasTextureSizes[atlasIdx] = int2(hdr.width, hdr.height);

	for (const auto& [iconName, tc] : cachedUVs) {
		iconsData[*iconsMap.try_get(iconName)].SetTexCoords(tc);
	}

	LOG("[CIconHandler::%s] loaded cached %s (%dx%d, %u icons, compressed=%u)", __func__, outCacheKey.c_str(), hdr.width, hdr.height, hdr.numIcons, hdr.isCompressed);
	return true;
#endif
}

void CIconHandler::SaveCachedAtlas(size_t atlasIdx, const std::string& cacheKey) const
{
#ifdef HEADLESS
	(void)atlasIdx;
	(void)cacheKey;
#else
	if (!AtlasCache::IsEnabled() || cacheKey.empty())
		return;
	if (atlasTextureIDs[atlasIdx] == 0)
		return;

	const int2 sz = atlasTextureSizes[atlasIdx];
	if (sz.x <= 0 || sz.y <= 0)
		return;

	const std::string dir = AtlasCache::EnsureAtlasCacheDir();
	if (dir.empty())
		return;

	std::vector<std::string> sortedIconNames;
	sortedIconNames.reserve(iconsMap.size());
	for (const auto& [iconName, iconIndex] : iconsMap) {
		if (iconsData[iconIndex].GetAtlasIndex() == atlasIdx)
			sortedIconNames.push_back(iconName);
	}
	if (sortedIconNames.empty())
		return;
	std::sort(sortedIconNames.begin(), sortedIconNames.end());

	glBindTexture(GL_TEXTURE_2D, atlasTextureIDs[atlasIdx]);
	const int32_t maxPossibleLevels = 1 + static_cast<int32_t>(std::floor(std::log2(static_cast<double>(std::max(sz.x, sz.y)))));
	int32_t numLevels = std::min<int32_t>(DEFAULT_NUM_OF_TEXTURE_LEVELS, std::max<int32_t>(1, maxPossibleLevels));
	GLint texMaxLevel = -1;
	glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, &texMaxLevel);
	if (texMaxLevel >= 0)
		numLevels = std::min<int32_t>(numLevels, texMaxLevel + 1);
	// Also verify each mip level actually has non-zero storage on the bound texture.
	int32_t validLevels = 0;
	for (int32_t lvl = 0; lvl < numLevels; ++lvl) {
		GLint lvlW = 0;
		glGetTexLevelParameteriv(GL_TEXTURE_2D, lvl, GL_TEXTURE_WIDTH, &lvlW);
		if (lvlW <= 0)
			break;
		++validLevels;
	}
	if (validLevels <= 0) {
		glBindTexture(GL_TEXTURE_2D, 0);
		return;
	}
	numLevels = validLevels;

	uint32_t isCompressed = 0u;
	uint32_t glInternalFormat = GL_RGBA8;
	uint64_t gpuDriverHash = 0ull;
	uint64_t pixelBytes = 0ull;
	std::vector<uint32_t> compressedLevelSizes;
	std::vector<std::vector<uint8_t>> compressedLevels;
	std::vector<uint8_t> pixels;

	if (globalRendering->compressTextures) {
		GLint compFlag = 0;
		GLint compFmt = 0;
		glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED, &compFlag);
		glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &compFmt);
		if (compFlag == GL_TRUE && compFmt != 0) {
			bool allLevelsOk = true;
			compressedLevelSizes.resize(static_cast<size_t>(numLevels));
			compressedLevels.resize(static_cast<size_t>(numLevels));
			uint64_t totalCompressed = 0ull;
			for (int32_t lvl = 0; lvl < numLevels; ++lvl) {
				GLint lvlSize = 0;
				glGetTexLevelParameteriv(GL_TEXTURE_2D, lvl, GL_TEXTURE_COMPRESSED_IMAGE_SIZE, &lvlSize);
				if (lvlSize <= 0) {
					allLevelsOk = false;
					break;
				}
				compressedLevelSizes[lvl] = static_cast<uint32_t>(lvlSize);
				compressedLevels[lvl].resize(static_cast<size_t>(lvlSize));
				glGetCompressedTexImage(GL_TEXTURE_2D, lvl, compressedLevels[lvl].data());
				totalCompressed += static_cast<uint64_t>(lvlSize);
			}
			if (allLevelsOk && totalCompressed > 0ull && totalCompressed <= 256ull * 1024ull * 1024ull) {
				isCompressed = 1u;
				glInternalFormat = static_cast<uint32_t>(compFmt);
				gpuDriverHash = AtlasCache::GetGpuDriverHash();
				pixelBytes = totalCompressed;
			} else {
				compressedLevelSizes.clear();
				compressedLevels.clear();
			}
		}
	}

	if (isCompressed == 0u) {
		pixelBytes = ComputeMipChainBytes(sz.x, sz.y, numLevels);
		if (pixelBytes == 0 || pixelBytes > 256ull * 1024ull * 1024ull) {
			glBindTexture(GL_TEXTURE_2D, 0);
			return;
		}
		pixels.resize(static_cast<size_t>(pixelBytes));
		size_t offset = 0;
		for (int32_t lvl = 0; lvl < numLevels; ++lvl) {
			const int32_t mw = std::max(sz.x >> lvl, 1);
			const int32_t mh = std::max(sz.y >> lvl, 1);
			glGetTexImage(GL_TEXTURE_2D, lvl, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data() + offset);
			offset += static_cast<size_t>(mw) * static_cast<size_t>(mh) * 4u;
		}
	}
	glBindTexture(GL_TEXTURE_2D, 0);

	std::vector<uint8_t> entriesBuf;
	entriesBuf.reserve(sortedIconNames.size() * 48u);
	for (const std::string& iconName : sortedIconNames) {
		const auto& tc = iconsData[*iconsMap.try_get(iconName)].GetTexCoords();
		const uint32_t nameLen = static_cast<uint32_t>(iconName.size());
		const float coords[4] = { tc.xstart, tc.ystart, tc.xend, tc.yend };
		const uint32_t pageNum = tc.pageNum;
		const size_t pos = entriesBuf.size();
		entriesBuf.resize(pos + sizeof(nameLen) + nameLen + sizeof(coords) + sizeof(pageNum));
		uint8_t* dst = entriesBuf.data() + pos;
		std::memcpy(dst, &nameLen, sizeof(nameLen)); dst += sizeof(nameLen);
		if (nameLen > 0) {
			std::memcpy(dst, iconName.data(), nameLen); dst += nameLen;
		}
		std::memcpy(dst, coords, sizeof(coords)); dst += sizeof(coords);
		std::memcpy(dst, &pageNum, sizeof(pageNum));
	}

	const uint64_t metaEnd = sizeof(IconAtlasCacheHeader) + entriesBuf.size()
		+ (isCompressed ? static_cast<uint64_t>(compressedLevelSizes.size()) * sizeof(uint32_t) : 0ull);
	const uint64_t dataOffset = AtlasCache::AlignUp64(metaEnd, 64ull);
	const uint64_t padBytes = dataOffset - metaEnd;

	const std::string fileName = cacheKey + ".ratlas";
	const std::string path = dir + fileName;
	const std::string tmpPath = SMFMapCache::UniqueTempPath(path);

	std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
	if (!ofs.is_open())
		return;

	IconAtlasCacheHeader hdr{};
	hdr.magic = ICON_ATLAS_CACHE_MAGIC;
	hdr.version = ICON_ATLAS_CACHE_VERSION;
	hdr.width = sz.x;
	hdr.height = sz.y;
	hdr.numLevels = numLevels;
	hdr.numIcons = static_cast<uint32_t>(sortedIconNames.size());
	hdr.isCompressed = isCompressed;
	hdr.glInternalFormat = glInternalFormat;
	hdr.gpuDriverHash = gpuDriverHash;
	hdr.dataOffset = dataOffset;
	hdr.pixelBytes = pixelBytes;

	ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
	if (!entriesBuf.empty())
		ofs.write(reinterpret_cast<const char*>(entriesBuf.data()), static_cast<std::streamsize>(entriesBuf.size()));
	if (isCompressed != 0u && !compressedLevelSizes.empty())
		ofs.write(reinterpret_cast<const char*>(compressedLevelSizes.data()), static_cast<std::streamsize>(compressedLevelSizes.size() * sizeof(uint32_t)));
	if (padBytes > 0) {
		static constexpr char ZERO_PAD[64]{};
		ofs.write(ZERO_PAD, static_cast<std::streamsize>(padBytes));
	}
	if (isCompressed != 0u) {
		for (const auto& lvlBuf : compressedLevels) {
			ofs.write(reinterpret_cast<const char*>(lvlBuf.data()), static_cast<std::streamsize>(lvlBuf.size()));
		}
	} else {
		ofs.write(reinterpret_cast<const char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
	}
	ofs.close();

	if (ofs.good() && SMFMapCache::AtomicReplaceFile(tmpPath, path)) {
		AtlasCache::EnforceBudget(fileName);
	} else {
		std::error_code rmEc;
		std::filesystem::remove(tmpPath, rmEc);
	}
#endif
}

void CIconHandler::Update()
{
	if (atlasNeedsUpdate.none())
		return;

	auto defIt = iconsMap.find("default");
	if (defIt == iconsMap.end()) {
		defIt = iconsMap.emplace("default", iconsData.size()).first;
		iconsData.emplace_back(
			"default",
			"bitmaps/defaultradardot.png",
			1.0f,
			1.0f,
			0,
			false,
			float4{
				0.0f,
				0.0f,
				1.0f,
				1.0f
			}
		);
	}

	defaultIconIdx = defIt->second;

#ifdef HEADLESS
	// Headless builds don't render icons; skip the atlas pipeline entirely.
	// Clearing the bits makes the atlasNeedsUpdate.none() check above short-circuit
	// all subsequent calls to Update().
	atlasNeedsUpdate.reset();
	return;
#endif

	for (size_t i = 0; i < atlasNeedsUpdate.size(); ++i) {
		if (!atlasNeedsUpdate.test(i))
			continue;

		std::string cacheKey;
		if (TryLoadCachedAtlas(i, cacheKey)) {
			atlasNeedsUpdate.reset(i);
			continue;
		}

		bool hadOomFailure = false;
		if (UpdateAtlasData(i, &hadOomFailure) && CreateAtlasTexture(i)) {
			if (!hadOomFailure)
				SaveCachedAtlas(i, cacheKey);
			atlasNeedsUpdate.reset(i);
		}
	}
}

std::pair<bool, spring::unordered_map<std::string, size_t>::const_iterator> CIconHandler::FindIconIdx(const std::string& iconName) const
{
	const auto it = iconsMap.find(iconName);
	return std::make_pair(it != iconsMap.end(), it);
}

const IconData& CIconHandler::GetIconData(const std::string& iconName) const
{
	const auto* ptrIconIdx = iconsMap.try_get(iconName);
	assert(ptrIconIdx != nullptr && (*ptrIconIdx) < iconsData.size());
	return iconsData[*ptrIconIdx];
}

const IconData& CIconHandler::GetIconData(size_t iconIdx) const
{
	assert(iconIdx < iconsData.size());
	return iconsData[iconIdx];
}

size_t CIconHandler::GetIconIdx(const std::string& iconName) const
{
	if (const auto& [found, it] = FindIconIdx(iconName); found)
		return it->second;
	else
		return INVALID_ICON_INDEX;
}

size_t CIconHandler::GetIconIdxOrDefault(const std::string& iconName) const
{
	if (const auto& [found, it] = FindIconIdx(iconName); found)
		return it->second;
	else
		return defaultIconIdx;
}

}