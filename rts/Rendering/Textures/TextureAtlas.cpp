/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */


#include "TextureAtlas.h"

#include "AtlasCache.h"
#include "Bitmap.h"
#include "LegacyAtlasAlloc.h"
#include "QuadtreeAtlasAlloc.h"
#include "RowAtlasAlloc.h"
#include "MultiPageAtlasAlloc.hpp"
#include "Rendering/GlobalRendering.h"
#include "Rendering/GL/myGL.h"
#include "System/Config/ConfigHandler.h"
#include "System/Log/ILog.h"
#include "System/StringUtil.h"
#include "System/Exceptions.h"
#include "System/SafeUtil.h"
#include "System/Threading/ThreadPool.h"
#include "System/UnorderedSet.hpp"

#include <cstring>
#include <fmt/format.h>

#include "System/Misc/TracyDefs.h"

CONFIG(int, MaxTextureAtlasSizeX).defaultValue(4096).minimumValue(512).maximumValue(32768).description("The max X size of the projectile and Lua texture atlasses");
CONFIG(int, MaxTextureAtlasSizeY).defaultValue(4096).minimumValue(512).maximumValue(32768).description("The max Y size of the projectile and Lua texture atlasses");

CTextureAtlas::CTextureAtlas(uint32_t allocType_, uint32_t atlasSizeX_, uint32_t atlasSizeY_, const std::string& name_, bool reloadable_)
	: allocType{ allocType_ }
	, atlasSizeX{ atlasSizeX_ }
	, atlasSizeY{ atlasSizeY_ }
	, reloadable{ reloadable_ }
	, name{ name_ }
{

	textures.reserve(256);
	memTextures.reserve(128);
	ReinitAllocator();
}

CTextureAtlas::~CTextureAtlas()
{
	RECOIL_DETAILED_TRACY_ZONE;

	memTextures.clear();
	files.clear();

	spring::SafeDelete(atlasAllocator);
}

void CTextureAtlas::ReinitAllocator()
{
	RECOIL_DETAILED_TRACY_ZONE;
	spring::SafeDelete(atlasAllocator);

	using MPLegacyAtlasAlloc   = MultiPageAtlasAlloc<CLegacyAtlasAlloc>;
	using MPQuadtreeAtlasAlloc = MultiPageAtlasAlloc<CQuadtreeAtlasAlloc>;
	using MPRowAtlasAlloc      = MultiPageAtlasAlloc<CRowAtlasAlloc>;

	static constexpr uint32_t MAX_TEXTURE_PAGES = 16;

	switch (allocType) {
		case ATLAS_ALLOC_LEGACY      : { atlasAllocator = new    CLegacyAtlasAlloc(                 ); } break;
		case ATLAS_ALLOC_QUADTREE    : { atlasAllocator = new  CQuadtreeAtlasAlloc(                 ); } break;
		case ATLAS_ALLOC_ROW         : { atlasAllocator = new       CRowAtlasAlloc(                 ); } break;
		case ATLAS_ALLOC_MP_LEGACY   : { atlasAllocator = new   MPLegacyAtlasAlloc(MAX_TEXTURE_PAGES); } break;
		case ATLAS_ALLOC_MP_QUADTREE : { atlasAllocator = new MPQuadtreeAtlasAlloc(MAX_TEXTURE_PAGES); } break;
		case ATLAS_ALLOC_MP_ROW      : { atlasAllocator = new      MPRowAtlasAlloc(MAX_TEXTURE_PAGES); } break;
		default:                       {                               assert(false); } break;
	}

	// NB: maxTextureSize can be as large as 32768, resulting in a 4GB atlas
	atlasSizeX = std::min(static_cast<uint32_t>(globalRendering->maxTextureSize), (atlasSizeX > 0) ? atlasSizeX : static_cast<uint32_t>(configHandler->GetInt("MaxTextureAtlasSizeX")));
	atlasSizeY = std::min(static_cast<uint32_t>(globalRendering->maxTextureSize), (atlasSizeY > 0) ? atlasSizeY : static_cast<uint32_t>(configHandler->GetInt("MaxTextureAtlasSizeY")));

	atlasAllocator->SetMaxSize(atlasSizeX, atlasSizeY);
}

size_t CTextureAtlas::AddTex(std::string texName, int xsize, int ysize, TextureType texType)
{
	RECOIL_DETAILED_TRACY_ZONE;
	MemTex& tex = memTextures.emplace_back();

	tex.xsize = xsize;
	tex.ysize = ysize;
	tex.texType = texType;
	tex.mem.resize((xsize * ysize * GetBPP(texType)) / 8, 0);

	StringToLowerInPlace(texName);
	tex.names.emplace_back(std::move(texName));

	atlasAllocator->AddEntry(tex.names.back(), int2(xsize, ysize));

	return (memTextures.size() - 1);
}

size_t CTextureAtlas::AddTexFromMem(std::string texName, int xsize, int ysize, TextureType texType, const void* data)
{
	RECOIL_DETAILED_TRACY_ZONE;
	const size_t texIdx = AddTex(std::move(texName), xsize, ysize, texType);

	MemTex& tex = memTextures[texIdx];

	std::memcpy(tex.mem.data(), data, tex.mem.size());
	return texIdx;
}

size_t CTextureAtlas::AddTexFromFile(std::string texName, const std::string& file)
{
	RECOIL_DETAILED_TRACY_ZONE;
	StringToLowerInPlace(texName);

	// if the file is already loaded, use that instead
	const std::string& lcFile = StringToLower(file);

	if (const auto it = files.find(lcFile); it != files.end()) {
		memTextures[it->second].names.emplace_back(texName);
		return (it->second);
	}

	CBitmap bitmap;
	if (!bitmap.Load(file)) {
		bitmap.Alloc(2, 2, 4);
		LOG_L(L_WARNING, "[TexAtlas::%s] could not load texture from file \"%s\"", __func__, file.c_str());
	}

	// only support RGBA for now
	if (bitmap.channels != 4 || bitmap.compressed)
		throw content_error("Unsupported bitmap format in file " + file);

	return (files[lcFile] = AddTexFromMem(std::move(texName), bitmap.xsize, bitmap.ysize, RGBA32, bitmap.GetRawMem()));
}

void CTextureAtlas::AddTexFromFilesBatch(const std::vector<std::pair<std::string, std::string>>& nameFilePairs)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (nameFilePairs.empty())
		return;

	spring::unordered_map<std::string, size_t> uniqueLcToIdx;
	std::vector<std::string> uniqueOrigFiles;
	std::vector<std::string> uniquePrimaryNames;
	uniqueOrigFiles.reserve(nameFilePairs.size());
	uniquePrimaryNames.reserve(nameFilePairs.size());

	for (const auto& [texName, file] : nameFilePairs) {
		const std::string lcFile = StringToLower(file);
		if (files.find(lcFile) != files.end())
			continue;
		if (uniqueLcToIdx.find(lcFile) == uniqueLcToIdx.end()) {
			uniqueLcToIdx.emplace(lcFile, uniqueOrigFiles.size());
			uniqueOrigFiles.push_back(file);
			uniquePrimaryNames.push_back(StringToLower(texName));
		}
	}

	// Decode unique source bitmaps in small pool-bounded chunks, copying each chunk into
	// memTextures and freeing its TexMemPool buffers before decoding the next chunk.
	// Any file hitting std::bad_alloc under parallel decoding is retried one at a time.
	constexpr size_t CHUNK_SIZE = 16u;
	for (size_t chunkBeg = 0; chunkBeg < uniqueOrigFiles.size(); chunkBeg += CHUNK_SIZE) {
		const size_t chunkEnd = std::min(chunkBeg + CHUNK_SIZE, uniqueOrigFiles.size());
		const size_t chunkLen = chunkEnd - chunkBeg;

		std::vector<CBitmap> chunkBMs(chunkLen);
		std::vector<uint8_t> chunkLoaded(chunkLen, 0);
		std::vector<uint8_t> chunkOom(chunkLen, 0);

		if (chunkLen > 1) {
			for_mt_chunk(0, chunkLen, [chunkBeg, &uniqueOrigFiles, &chunkBMs, &chunkLoaded, &chunkOom](const int localIdx) {
				try {
					if (chunkBMs[localIdx].Load(uniqueOrigFiles[chunkBeg + localIdx])) {
						chunkLoaded[localIdx] = 1;
					} else {
						chunkBMs[localIdx].Alloc(2, 2, 4);
					}
				} catch (const std::bad_alloc&) {
					chunkBMs[localIdx] = CBitmap();
					chunkOom[localIdx] = 1;
				}
			}, 1, 2);
		} else {
			try {
				if (chunkBMs[0].Load(uniqueOrigFiles[chunkBeg])) {
					chunkLoaded[0] = 1;
				} else {
					chunkBMs[0].Alloc(2, 2, 4);
				}
			} catch (const std::bad_alloc&) {
				chunkBMs[0] = CBitmap();
				chunkOom[0] = 1;
			}
		}

		// Copy non-OOM bitmaps and immediately release their pool memory before retrying any OOM slots.
		for (size_t localIdx = 0; localIdx < chunkLen; ++localIdx) {
			if (chunkOom[localIdx])
				continue;
			const std::string& file = uniqueOrigFiles[chunkBeg + localIdx];
			const std::string lcFile = StringToLower(file);
			if (!chunkLoaded[localIdx]) {
				LOG_L(L_WARNING, "[TexAtlas::%s] could not load texture from file \"%s\"", __func__, file.c_str());
			}
			const CBitmap& bitmap = chunkBMs[localIdx];
			if (bitmap.channels != 4 || bitmap.compressed)
				throw content_error("Unsupported bitmap format in file " + file);
			files[lcFile] = AddTexFromMem(uniquePrimaryNames[chunkBeg + localIdx], bitmap.xsize, bitmap.ysize, RGBA32, bitmap.GetRawMem());
			chunkBMs[localIdx] = CBitmap();
		}
		chunkBMs.clear();

		for (size_t localIdx = 0; localIdx < chunkLen; ++localIdx) {
			if (!chunkOom[localIdx])
				continue;
			const std::string& file = uniqueOrigFiles[chunkBeg + localIdx];
			const std::string lcFile = StringToLower(file);
			CBitmap bitmap;
			if (!bitmap.Load(file)) {
				LOG_L(L_WARNING, "[TexAtlas::%s] could not load texture from file \"%s\"", __func__, file.c_str());
				bitmap.Alloc(2, 2, 4);
			}
			if (bitmap.channels != 4 || bitmap.compressed)
				throw content_error("Unsupported bitmap format in file " + file);
			files[lcFile] = AddTexFromMem(uniquePrimaryNames[chunkBeg + localIdx], bitmap.xsize, bitmap.ysize, RGBA32, bitmap.GetRawMem());
		}
	}

	for (const auto& [rawTexName, file] : nameFilePairs) {
		std::string texName = StringToLower(rawTexName);
		const std::string lcFile = StringToLower(file);

		if (const auto it = files.find(lcFile); it != files.end()) {
			auto& names = memTextures[it->second].names;
			if (std::find(names.begin(), names.end(), texName) == names.end())
				names.emplace_back(std::move(texName));
		}
	}
}


bool CTextureAtlas::Finalize()
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (initialized && !reloadable)
		return true;

	const bool success = atlasAllocator->Allocate() && (initialized = CreateTexture());

	if (!reloadable) {
		memTextures.clear();
		files.clear();
	}

	return success;
}

namespace {

struct TextureAtlasCacheHeader {
	uint32_t magic;
	uint32_t version;
	int32_t width;
	int32_t height;
	uint32_t numPages;
	int32_t numLevels;
	uint32_t numEntries;
	uint32_t isCompressed;
	uint32_t glInternalFormat;
	uint32_t reserved;
	uint64_t gpuDriverHash;
	uint64_t dataOffset;
};

static constexpr uint32_t TEX_ATLAS_CACHE_MAGIC = 0x41585452u; // "RTXA"
static constexpr uint32_t TEX_ATLAS_CACHE_VERSION = 4u;

} // namespace

bool CTextureAtlas::TryLoadFromCache(const std::string& cacheKey)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (!AtlasCache::IsEnabled() || cacheKey.empty())
		return false;

	const std::string writeRoot = SMFMapCache::GetWriteRoot();
	if (writeRoot.empty())
		return false;

	const std::string path = writeRoot + "cache/atlases/" + cacheKey + ".ratlas";
	AtlasCache::MappedFile mapped;
	if (!mapped.Open(path) || mapped.Size() < sizeof(TextureAtlasCacheHeader))
		return false;

	const uint8_t* base = mapped.Data();
	const size_t fileSize = mapped.Size();
	size_t cursor = 0;

	TextureAtlasCacheHeader hdr{};
	std::memcpy(&hdr, base, sizeof(hdr));
	cursor += sizeof(hdr);

	const uint32_t wantCompressed = globalRendering->compressTextures ? 1u : 0u;
	if (hdr.magic != TEX_ATLAS_CACHE_MAGIC || hdr.version != TEX_ATLAS_CACHE_VERSION
		|| hdr.width <= 0 || hdr.height <= 0
		|| hdr.width > globalRendering->maxTextureSize || hdr.height > globalRendering->maxTextureSize
		|| hdr.numPages == 0 || hdr.numPages > 16
		|| hdr.numLevels < 1 || hdr.numLevels > 16
		|| hdr.isCompressed != wantCompressed
		|| hdr.dataOffset < sizeof(hdr) || hdr.dataOffset > fileSize)
	{
		return false;
	}

	if (hdr.isCompressed != 0u) {
		if (hdr.glInternalFormat == 0u || hdr.gpuDriverHash != AtlasCache::GetGpuDriverHash())
			return false;
	}

	spring::unordered_map<std::string, AtlasedTexture> loadedTextures;
	loadedTextures.reserve(hdr.numEntries);

	for (uint32_t i = 0; i < hdr.numEntries; ++i) {
		if (cursor + sizeof(uint32_t) > hdr.dataOffset)
			return false;
		uint32_t nameLen = 0;
		std::memcpy(&nameLen, base + cursor, sizeof(nameLen));
		cursor += sizeof(nameLen);
		if (nameLen > 4096 || cursor + nameLen + sizeof(float) * 4u + sizeof(uint32_t) > hdr.dataOffset)
			return false;

		std::string entryName(reinterpret_cast<const char*>(base + cursor), nameLen);
		cursor += nameLen;

		float tc[4]{};
		uint32_t pageNum = 0;
		std::memcpy(tc, base + cursor, sizeof(tc));
		cursor += sizeof(tc);
		std::memcpy(&pageNum, base + cursor, sizeof(pageNum));
		cursor += sizeof(pageNum);

		loadedTextures.emplace(std::move(entryName), AtlasedTexture{ tc[0], tc[1], tc[2], tc[3], pageNum });
	}

	std::vector<uint32_t> compressedLevelSizes;
	if (hdr.isCompressed != 0u) {
		const size_t sizesBytes = static_cast<size_t>(hdr.numLevels) * sizeof(uint32_t);
		if (cursor + sizesBytes > hdr.dataOffset)
			return false;
		compressedLevelSizes.resize(static_cast<size_t>(hdr.numLevels));
		std::memcpy(compressedLevelSizes.data(), base + cursor, sizesBytes);
		cursor += sizesBytes;

		uint64_t totalCompressed = 0;
		for (uint32_t sz : compressedLevelSizes) {
			if (sz == 0u)
				return false;
			totalCompressed += sz;
		}
		if (totalCompressed > 512ull * 1024ull * 1024ull || hdr.dataOffset + totalCompressed > fileSize)
			return false;
	} else {
		const uint64_t pageBytes = static_cast<uint64_t>(hdr.width) * static_cast<uint64_t>(hdr.height) * 4ull;
		const uint64_t totalPixelBytes = pageBytes * static_cast<uint64_t>(hdr.numPages);
		if (pageBytes == 0 || totalPixelBytes > 512ull * 1024ull * 1024ull || hdr.dataOffset + totalPixelBytes > fileSize)
			return false;
	}

	const int2 atlasSize(hdr.width, hdr.height);
	GL::TextureCreationParams tcp {
		.texID = atlasTex ? atlasTex->GetId() : 0,
		.reqNumLevels = hdr.numLevels,
		.linearMipMapFilter = true,
		.linearTextureFilter = true,
		.wrapMirror = false
	};

	const uint8_t* payload = base + hdr.dataOffset;

	if (hdr.isCompressed != 0u) {
		if (hdr.numPages > 1) {
			atlasTex = std::make_unique<GL::Texture2DArray>(
				GL::Texture2DArray::CreateCompressed(atlasSize.x, atlasSize.y, hdr.numPages, hdr.glInternalFormat, tcp)
			);
			auto binding = atlasTex->ScopedBind();
			const auto* atlasTexTyped = static_cast<GL::Texture2DArray*>(atlasTex.get());
			size_t offset = 0;
			for (int32_t lvl = 0; lvl < hdr.numLevels; ++lvl) {
				atlasTexTyped->UploadCompressedImage(payload + offset, static_cast<int32_t>(compressedLevelSizes[lvl]), lvl);
				offset += compressedLevelSizes[lvl];
			}
		} else {
			atlasTex = std::make_unique<GL::Texture2D>(
				GL::Texture2D::CreateCompressed(atlasSize.x, atlasSize.y, hdr.glInternalFormat, tcp)
			);
			auto binding = atlasTex->ScopedBind();
			const auto* atlasTexTyped = static_cast<GL::Texture2D*>(atlasTex.get());
			size_t offset = 0;
			for (int32_t lvl = 0; lvl < hdr.numLevels; ++lvl) {
				atlasTexTyped->UploadCompressedImage(payload + offset, static_cast<int32_t>(compressedLevelSizes[lvl]), lvl);
				offset += compressedLevelSizes[lvl];
			}
		}
	} else {
		const size_t pageBytes = static_cast<size_t>(hdr.width) * static_cast<size_t>(hdr.height) * 4u;
		if (hdr.numPages > 1) {
			atlasTex = std::make_unique<GL::Texture2DArray>(atlasSize, hdr.numPages, GL_RGBA8, tcp, false);
			auto binding = atlasTex->ScopedBind();
			const auto* atlasTexTyped = static_cast<GL::Texture2DArray*>(atlasTex.get());
			for (uint32_t pageNum = 0; pageNum < hdr.numPages; ++pageNum) {
				atlasTexTyped->UploadImage(payload + static_cast<size_t>(pageNum) * pageBytes, pageNum);
			}
			atlasTexTyped->ProduceMipmaps();
		} else {
			atlasTex = std::make_unique<GL::Texture2D>(atlasSize, GL_RGBA8, tcp, false);
			auto binding = atlasTex->ScopedBind();
			const auto* atlasTexTyped = static_cast<GL::Texture2D*>(atlasTex.get());
			atlasTexTyped->UploadImage(payload);
			atlasTexTyped->ProduceMipmaps();
		}
	}

	if (!atlasTex || atlasTex->GetId() == 0)
		return false;

	textures = std::move(loadedTextures);
	cachedAllocatorEntries.clear();
	cachedAllocatorEntries.reserve(textures.size());
	for (const auto& [entryName, tc] : textures) {
		// Invert IAtlasAllocator::GetTexCoordsCntr: uv = (texelIndex + 0.5) / atlasSize (inclusive indices).
		const float x1 = static_cast<float>(std::lround(tc.xstart * static_cast<float>(hdr.width) - 0.5f));
		const float y1 = static_cast<float>(std::lround(tc.ystart * static_cast<float>(hdr.height) - 0.5f));
		const float x2 = static_cast<float>(std::lround(tc.xend * static_cast<float>(hdr.width) - 0.5f));
		const float y2 = static_cast<float>(std::lround(tc.yend * static_cast<float>(hdr.height) - 0.5f));
		const int w = std::max(1, static_cast<int>(x2 - x1) + 1);
		const int h = std::max(1, static_cast<int>(y2 - y1) + 1);
		IAtlasAllocator::SAtlasEntry entry(int2(w, h), entryName);
		entry.texCoords = AtlasedTexture{ x1, y1, x2, y2, tc.pageNum };
		cachedAllocatorEntries.emplace(entryName, std::move(entry));
	}
	texToName.clear();
	initialized = true;
	loadedFromCache = true;
	cachedAtlasSize = atlasSize;
	cachedNumPages = hdr.numPages;
	cachedNumLevels = hdr.numLevels;

	LOG("[TextureAtlas::%s] loaded cached \"%s\" (%dx%dx%u, %u entries, compressed=%u)", __func__, name.c_str(), hdr.width, hdr.height, hdr.numPages, hdr.numEntries, hdr.isCompressed);
	return true;
}

uint32_t CTextureAtlas::GetTexTarget() const
{
	const uint32_t pages = loadedFromCache ? cachedNumPages : atlasAllocator->GetNumPages();
	return (pages > 1) ?
		GL_TEXTURE_2D_ARRAY :
		GL_TEXTURE_2D;
}

uint32_t CTextureAtlas::GetNumPages() const
{
	return loadedFromCache ? cachedNumPages : atlasAllocator->GetNumPages();
}

int CTextureAtlas::GetNumTexLevels() const
{
	RECOIL_DETAILED_TRACY_ZONE;
	return loadedFromCache ? cachedNumLevels : atlasAllocator->GetNumTexLevels();
}

void CTextureAtlas::SetMaxTexLevel(int maxLevels)
{
	RECOIL_DETAILED_TRACY_ZONE;
	atlasAllocator->SetMaxTexLevel(maxLevels);
}

bool CTextureAtlas::CreateTexture()
{
	RECOIL_DETAILED_TRACY_ZONE;
	const int2 atlasSize = atlasAllocator->GetAtlasSize();
	const int numLevels = atlasAllocator->GetNumTexLevels();
	const auto numPages = loadedFromCache ? cachedNumPages : atlasAllocator->GetNumPages();

	// ATI drivers like to *crash* in glTexImage if x=0 or y=0
	if (atlasSize.x <= 0 || atlasSize.y <= 0 || numPages == 0) {
		LOG_L(L_ERROR, "[TextureAtlas::%s] bad allocation for atlas \"%s\" (size=<%d,%d,%u>)", __func__, name.c_str(), atlasSize.x, atlasSize.y, numPages);
		return false;
	}

	// make spacing between textures black transparent to avoid ugly lines with linear filtering
	std::vector<std::vector<uint8_t>> atlasPages(
		numPages,
		std::vector<uint8_t>(atlasSize.x * atlasSize.y * 4, 0)
	);

	struct BlitJob {
		size_t texIdx;
		uint32_t pageNum;
		int xpos;
		int ypos;
	};
	std::vector<BlitJob> blitJobs;
	blitJobs.reserve(memTextures.size());

	for (size_t i = 0; i < memTextures.size(); ++i) {
		const MemTex& memTex = memTextures[i];
		auto it = atlasAllocator->FindEntry(memTex.names.front());
		const auto& pixCoords = atlasAllocator->GetEntry(it);

		if (pixCoords.pageNum > numPages)
			continue;

		auto texCoords = atlasAllocator->GetTexCoordsCntr(it);
		for (const auto& name: memTex.names) {
			textures[name] = texCoords;
		}

		blitJobs.push_back({i, pixCoords.pageNum, static_cast<int>(pixCoords.x), static_cast<int>(pixCoords.y)});
	}

	auto runBlit = [&](const BlitJob& job) {
		const MemTex& memTex = memTextures[job.texIdx];
		auto& atlasPage = atlasPages[job.pageNum];
		const size_t rowBytes = static_cast<size_t>(memTex.xsize) * 4;

		for (int y = 0; y < memTex.ysize; ++y) {
			int* dst = ((int*) atlasPage.data()) + job.xpos + (job.ypos + y) * atlasSize.x;
			const int* src = ((const int*) memTex.mem.data()) + y * memTex.xsize;
			memcpy(dst, src, rowBytes);
		}
	};

	if (blitJobs.size() > 8) {
		for_mt_chunk(0, blitJobs.size(), [&](const int idx) {
			runBlit(blitJobs[idx]);
		}, 1, 8);
	} else {
		for (const auto& job : blitJobs) {
			runBlit(job);
		}
	}

	if (debug) {
		for (auto atIt = atlasPages.begin(); atIt != atlasPages.end(); ++atIt) {
			CBitmap tex(atIt->data(), atlasSize.x, atlasSize.y);
			tex.Save(fmt::format("{}-{}-{}x{}.png", name, std::distance(atlasPages.begin(), atIt), atlasSize.x, atlasSize.y), true);
		}
	}

	GL::TextureCreationParams tcp {
		//make function re-entrant
		.texID = atlasTex ? atlasTex->GetId() : 0,
		.reqNumLevels = numLevels,
		.linearMipMapFilter = true,
		.linearTextureFilter = true,
		.wrapMirror = false
	};

	if (numPages > 1) {
		atlasTex = std::make_unique<GL::Texture2DArray>(atlasSize, numPages, GL_RGBA8, tcp, true);
		auto binding = atlasTex->ScopedBind();
		const auto* atlasTexTyped = static_cast<GL::Texture2DArray*>(atlasTex.get());
		for (uint32_t pageNum = 0; pageNum < numPages; ++pageNum) {
			atlasTexTyped->UploadImage(atlasPages[pageNum].data(), pageNum);
		}
		atlasTexTyped->ProduceMipmaps();
	}
	else {
		atlasTex = std::make_unique<GL::Texture2D     >(atlasSize, GL_RGBA8, tcp, true);
		auto binding = atlasTex->ScopedBind();
		const auto* atlasTexTyped = static_cast<GL::Texture2D*     >(atlasTex.get());
		atlasTexTyped->UploadImage(atlasPages.front().data());
		atlasTexTyped->ProduceMipmaps();
	}

	const bool ok = atlasTex && (atlasTex->GetId() > 0);
	if (ok && AtlasCache::IsEnabled() && !cacheKeyToSave.empty()) {
		const std::string dir = AtlasCache::EnsureAtlasCacheDir();
		if (!dir.empty()) {
			const std::string fileName = cacheKeyToSave + ".ratlas";
			const std::string path = dir + fileName;
			const std::string tmpPath = SMFMapCache::UniqueTempPath(path);

			uint32_t isCompressed = 0u;
			uint32_t glInternalFormat = GL_RGBA8;
			uint64_t gpuDriverHash = 0ull;
			std::vector<uint32_t> compressedLevelSizes;
			std::vector<std::vector<uint8_t>> compressedLevels;

#ifndef HEADLESS
			if (globalRendering->compressTextures) {
				auto binding = atlasTex->ScopedBind();
				const GLenum target = (numPages > 1) ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_2D;
				GLint compFlag = 0;
				GLint compFmt = 0;
				glGetTexLevelParameteriv(target, 0, GL_TEXTURE_COMPRESSED, &compFlag);
				glGetTexLevelParameteriv(target, 0, GL_TEXTURE_INTERNAL_FORMAT, &compFmt);
				if (compFlag == GL_TRUE && compFmt != 0) {
					bool allLevelsOk = true;
					compressedLevelSizes.resize(static_cast<size_t>(numLevels));
					compressedLevels.resize(static_cast<size_t>(numLevels));
					for (int lvl = 0; lvl < numLevels; ++lvl) {
						GLint lvlSize = 0;
						glGetTexLevelParameteriv(target, lvl, GL_TEXTURE_COMPRESSED_IMAGE_SIZE, &lvlSize);
						if (lvlSize <= 0) {
							allLevelsOk = false;
							break;
						}
						compressedLevelSizes[lvl] = static_cast<uint32_t>(lvlSize);
						compressedLevels[lvl].resize(static_cast<size_t>(lvlSize));
						glGetCompressedTexImage(target, lvl, compressedLevels[lvl].data());
					}
					if (allLevelsOk) {
						isCompressed = 1u;
						glInternalFormat = static_cast<uint32_t>(compFmt);
						gpuDriverHash = AtlasCache::GetGpuDriverHash();
					} else {
						compressedLevelSizes.clear();
						compressedLevels.clear();
					}
				}
			}
#endif

			std::vector<uint8_t> entriesBuf;
			entriesBuf.reserve(textures.size() * 48u);
			for (const auto& [entryName, tc] : textures) {
				const uint32_t nameLen = static_cast<uint32_t>(entryName.size());
				const float coords[4] = { tc.xstart, tc.ystart, tc.xend, tc.yend };
				const uint32_t pageNum = tc.pageNum;
				const size_t pos = entriesBuf.size();
				entriesBuf.resize(pos + sizeof(nameLen) + nameLen + sizeof(coords) + sizeof(pageNum));
				uint8_t* dst = entriesBuf.data() + pos;
				std::memcpy(dst, &nameLen, sizeof(nameLen)); dst += sizeof(nameLen);
				if (nameLen > 0) {
					std::memcpy(dst, entryName.data(), nameLen); dst += nameLen;
				}
				std::memcpy(dst, coords, sizeof(coords)); dst += sizeof(coords);
				std::memcpy(dst, &pageNum, sizeof(pageNum));
			}

			const uint64_t metaEnd = sizeof(TextureAtlasCacheHeader) + entriesBuf.size()
				+ (isCompressed ? static_cast<uint64_t>(compressedLevelSizes.size()) * sizeof(uint32_t) : 0ull);
			const uint64_t dataOffset = AtlasCache::AlignUp64(metaEnd, 64ull);
			const uint64_t padBytes = dataOffset - metaEnd;

			std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
			if (ofs.is_open()) {
				TextureAtlasCacheHeader hdr{};
				hdr.magic = TEX_ATLAS_CACHE_MAGIC;
				hdr.version = TEX_ATLAS_CACHE_VERSION;
				hdr.width = atlasSize.x;
				hdr.height = atlasSize.y;
				hdr.numPages = numPages;
				hdr.numLevels = numLevels;
				hdr.numEntries = static_cast<uint32_t>(textures.size());
				hdr.isCompressed = isCompressed;
				hdr.glInternalFormat = glInternalFormat;
				hdr.reserved = 0u;
				hdr.gpuDriverHash = gpuDriverHash;
				hdr.dataOffset = dataOffset;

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
					for (uint32_t pageNum = 0; pageNum < numPages; ++pageNum) {
						ofs.write(reinterpret_cast<const char*>(atlasPages[pageNum].data()), static_cast<std::streamsize>(atlasPages[pageNum].size()));
					}
				}
				ofs.close();
				if (ofs.good() && SMFMapCache::AtomicReplaceFile(tmpPath, path)) {
					AtlasCache::EnforceBudget(fileName);
				} else {
					std::error_code rmEc;
					std::filesystem::remove(tmpPath, rmEc);
				}
			}
		}
		cacheKeyToSave.clear();
	}

	return ok;
}


void CTextureAtlas::BindTexture()
{
	if (!initialized)
		return;

	atlasTex->Bind();
}

void CTextureAtlas::UnbindTexture()
{
	if (!initialized)
		return;

	atlasTex->Unbind();
}

bool CTextureAtlas::TextureExists(const std::string& name)
{
	RECOIL_DETAILED_TRACY_ZONE;
	return (textures.find(StringToLower(name)) != textures.end());
}

const spring::unordered_map<std::string, IAtlasAllocator::SAtlasEntry>& CTextureAtlas::GetTextures() const
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (loadedFromCache)
		return cachedAllocatorEntries;
	return atlasAllocator->GetEntries();
}

void CTextureAtlas::ReloadTextures()
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (!reloadable) {
		LOG_L(L_ERROR, "[CTextureAtlas::%s] Attempting to reload non-reloadable texture atlas name=\"%s\"", __func__, name.c_str());
		return;
	}

	if (loadedFromCache) {
		const int savedMaxLevels = cachedNumLevels;
		loadedFromCache = false;
		cachedAllocatorEntries.clear();
		initialized = false;
		ReinitAllocator();
		if (savedMaxLevels > 0)
			atlasAllocator->SetMaxTexLevel(savedMaxLevels);
		memTextures.clear();
		files.clear();
		// Keep existing `textures` map slots intact so raw AtlasedTexture* pointers held by
		// CProjectileDrawer / WeaponDef stay valid when CreateTexture() updates entries in place.
		AddTexFromFilesBatch(cachedReloadPairs);
		if (cachedReloadHasPerlin && cachedReloadPerlinSize > 0) {
			std::vector<char> perlinMem(4u * cachedReloadPerlinSize * cachedReloadPerlinSize, 70);
			AddTexFromMem("perlintex", cachedReloadPerlinSize, cachedReloadPerlinSize, RGBA32, perlinMem.data());
		}
		Finalize();
		return;
	}

	ReinitAllocator();

	spring::unordered_set<size_t> nonFileEntries;
	for (size_t i = 0; i < memTextures.size(); ++i) {
		nonFileEntries.emplace(i);
	}

	for (const auto& [filename, idx] : files) {
		assert(idx < memTextures.size());
		nonFileEntries.erase(idx);
		auto& memTex = memTextures[idx];

		CBitmap bitmap;
		if (!bitmap.Load(filename)) {
			LOG_L(L_WARNING, "[TexAtlas::%s] could not reload texture from file \"%s\"", __func__, filename.c_str());
			bitmap.Alloc(2, 2, 4);
			bitmap.Fill(SColor(1.0f, 0.0f, 0.0f, 1.0f));
		}

		memTex.xsize = bitmap.xsize;
		memTex.ysize = bitmap.ysize;
		memTex.texType = RGBA32;
		memTex.mem.resize(bitmap.GetMemSize(), 0);
		std::memcpy(memTex.mem.data(), bitmap.GetRawMem(), memTex.mem.size());

		atlasAllocator->AddEntry(memTex.names.front(), int2(memTex.xsize, memTex.ysize));
	}

	for (auto idx : nonFileEntries) {
		const auto& memTex = memTextures[idx];
		atlasAllocator->AddEntry(memTex.names.front(), int2(memTex.xsize, memTex.ysize));
	}

	Finalize();
}

void CTextureAtlas::DumpTexture(const char* newFileName, const std::string& fileExt) const
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (!initialized)
		return;

	std::string filename = newFileName ? newFileName : name.c_str();

	const auto numPages = loadedFromCache ? cachedNumPages : atlasAllocator->GetNumPages();

	if (numPages > 1) {
		for (uint32_t page = 0; page < numPages; ++page) {
			glSaveTextureArray(atlasTex->GetId(), fmt::format("{}_{}.{}", filename, page, fileExt).c_str(), page);
		}
	}
	else {
		filename += "." + fileExt;
		glSaveTexture(atlasTex->GetId(), filename.c_str());
	}
}


AtlasedTexture& CTextureAtlas::GetTexture(const std::string& name)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (TextureExists(name))
		return textures[StringToLower(name)];

	return const_cast<AtlasedTexture&>(AtlasedTexture::DefaultAtlasTexture);
}


AtlasedTexture& CTextureAtlas::GetTextureWithBackup(const std::string& name, const std::string& backupName)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (TextureExists(name))
		return textures[StringToLower(name)];

	if (TextureExists(backupName))
		return textures[StringToLower(backupName)];

	return const_cast<AtlasedTexture&>(AtlasedTexture::DefaultAtlasTexture);
}

std::string CTextureAtlas::GetTextureName(AtlasedTexture* tex)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (texToName.empty()) {
		for (auto& kv : textures)
			texToName[&kv.second] = kv.first;
	}
	const auto it = texToName.find(tex);
	return (it != texToName.end()) ? it->second : "";
}

int2 CTextureAtlas::GetSize() const {
	RECOIL_DETAILED_TRACY_ZONE;
	return loadedFromCache ? cachedAtlasSize : int2(atlasAllocator->GetAtlasSize());
}

