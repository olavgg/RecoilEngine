/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

/*-------------------------------------------------------------------------
 *
 * AtlasCache.h
 *	  Memory-mapped disk cache for packed texture atlases and cursors.
 *
 * Packing hundreds of unit icons, projectiles, and cursor images into
 * texture atlases repeats the exact same work on every launch. Under
 * classic OpenGL, this header saves the finished atlas image and layout
 * metadata to disk and maps it back with mmap() for near-instant loading.
 *
 * When the Zero-GL Vulkan shim (VkGLShim) is active, IsEnabled() returns
 * false because Vulkan manages its own bindless texture heap and mipmaps.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/Rendering/Textures/AtlasCache.h
 *
 *-------------------------------------------------------------------------
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifndef HEADLESS
#include "Rendering/GL/myGL.h"
#include "Rendering/Textures/Bitmap.h"
#include "Rendering/Textures/TextureCreationParams.hpp"
#endif

#include "Map/SMF/SMFMapCache.h"
#include "System/FileSystem/FileSystem.h"

namespace AtlasCache {

static constexpr uint64_t MAX_ATLAS_CACHE_BYTES = 768ull * 1024ull * 1024ull;
static constexpr uint64_t MAX_CURSOR_CACHE_BYTES = 64ull * 1024ull * 1024ull;

inline bool IsEnabled() {
#ifndef HEADLESS
	// Native Vulkan renderer manages textures without an OpenGL readback context.
	const GLubyte* renderer = glGetString(GL_RENDERER);
	if (renderer != nullptr) {
		std::string r(reinterpret_cast<const char*>(renderer));
		for (char& c : r)
			c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		if (r.find("vulkan") != std::string::npos && r.find("zink") == std::string::npos)
			return false;
	}
#endif
	return SMFMapCache::IsEnabled();
}

inline uint64_t GetGpuDriverHash() {
#ifdef HEADLESS
	return 0ull;
#else
	static uint64_t cachedHash = 0ull;
	static bool initialized = false;
	if (!initialized) {
		uint64_t h = 14695981039346656037ull;
		const GLubyte* vendor = glGetString(GL_VENDOR);
		const GLubyte* renderer = glGetString(GL_RENDERER);
		const GLubyte* version = glGetString(GL_VERSION);
		if (vendor != nullptr)
			h = SMFMapCache::HashString64(reinterpret_cast<const char*>(vendor), h);
		if (renderer != nullptr)
			h = SMFMapCache::HashString64(reinterpret_cast<const char*>(renderer), h);
		if (version != nullptr)
			h = SMFMapCache::HashString64(reinterpret_cast<const char*>(version), h);
		cachedHash = h;
		initialized = true;
	}
	return cachedHash;
#endif
}

inline uint64_t AlignUp64(uint64_t value, uint64_t align = 64ull) {
	return (value + align - 1ull) & ~(align - 1ull);
}

class MappedFile {
public:
	MappedFile() = default;
	~MappedFile() { Close(); }

	MappedFile(const MappedFile&) = delete;
	MappedFile& operator=(const MappedFile&) = delete;

	bool Open(const std::string& path) {
		Close();
#ifndef _WIN32
		const int fd = ::open(path.c_str(), O_RDONLY);
		if (fd < 0)
			return false;

		struct stat st{};
		if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
			::close(fd);
			return false;
		}

		const size_t sz = static_cast<size_t>(st.st_size);
		void* addr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
		::close(fd);
		if (addr == MAP_FAILED)
			return false;

#ifdef MADV_SEQUENTIAL
		::madvise(addr, sz, MADV_SEQUENTIAL);
#endif
#ifdef MADV_WILLNEED
		::madvise(addr, sz, MADV_WILLNEED);
#endif

		mappedData = static_cast<const uint8_t*>(addr);
		mappedSize = sz;
		return true;
#else
		std::ifstream ifs(path, std::ios::binary | std::ios::ate);
		if (!ifs.is_open())
			return false;
		const std::streamoff sz = ifs.tellg();
		if (sz <= 0)
			return false;
		ifs.seekg(0, std::ios::beg);
		fallbackBuf.resize(static_cast<size_t>(sz));
		ifs.read(reinterpret_cast<char*>(fallbackBuf.data()), sz);
		if (!ifs) {
			fallbackBuf.clear();
			return false;
		}
		mappedData = fallbackBuf.data();
		mappedSize = fallbackBuf.size();
		return true;
#endif
	}

	void Close() {
#ifndef _WIN32
		if (mappedData != nullptr && mappedSize > 0) {
			::munmap(const_cast<uint8_t*>(mappedData), mappedSize);
		}
#else
		fallbackBuf.clear();
		fallbackBuf.shrink_to_fit();
#endif
		mappedData = nullptr;
		mappedSize = 0;
	}

	const uint8_t* Data() const { return mappedData; }
	size_t Size() const { return mappedSize; }
	bool IsOpen() const { return mappedData != nullptr && mappedSize > 0; }

private:
	const uint8_t* mappedData = nullptr;
	size_t mappedSize = 0;
#ifdef _WIN32
	std::vector<uint8_t> fallbackBuf;
#endif
};

inline std::string EnsureSubdir(const char* relDir) {
	const std::string writeRoot = SMFMapCache::GetWriteRoot();
	if (writeRoot.empty())
		return {};

	const std::string dir = writeRoot + relDir;
	if (!FileSystem::CreateDirectory(dir))
		return {};
	return dir;
}

inline std::string EnsureAtlasCacheDir() {
	return EnsureSubdir("cache/atlases/");
}

inline std::string EnsureCursorCacheDir() {
	return EnsureSubdir("cache/cursors/");
}

inline void PrefetchCacheDir() {
#if defined(__linux__) && !defined(HEADLESS)
	if (!IsEnabled())
		return;

	const std::string writeRoot = SMFMapCache::GetWriteRoot();
	if (writeRoot.empty())
		return;

	const std::filesystem::path root(writeRoot + "cache/atlases");
	std::error_code ec;
	if (!std::filesystem::exists(root, ec))
		return;

	for (const auto& f : std::filesystem::directory_iterator(root, ec)) {
		if (!f.is_regular_file(ec))
			continue;
		if (f.path().extension() != ".ratlas")
			continue;
		const std::string p = f.path().string();
		const int fd = ::open(p.c_str(), O_RDONLY);
		if (fd >= 0) {
			::posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
			::close(fd);
		}
	}
#endif
}

inline void EnforceDirBudget(const char* relDirNoSlash, uint64_t maxBytes, const std::string& keepFileName) {
	if (!IsEnabled())
		return;

	const std::string writeRoot = SMFMapCache::GetWriteRoot();
	if (writeRoot.empty())
		return;

	const std::filesystem::path root(writeRoot + relDirNoSlash);
	std::error_code ec;
	if (!std::filesystem::exists(root, ec))
		return;

	struct Entry {
		std::filesystem::path path;
		std::string name;
		uint64_t bytes = 0;
		std::filesystem::file_time_type mtime{};
	};

	std::vector<Entry> entries;
	uint64_t totalBytes = 0;

	for (const auto& f : std::filesystem::directory_iterator(root, ec)) {
		if (!f.is_regular_file(ec))
			continue;
		const uint64_t sz = f.file_size(ec);
		if (ec)
			continue;
		entries.push_back({ f.path(), f.path().filename().string(), sz, f.last_write_time(ec) });
		totalBytes += sz;
	}

	if (totalBytes <= maxBytes)
		return;

	std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
		return a.mtime < b.mtime;
	});

	for (const auto& e : entries) {
		if (totalBytes <= maxBytes)
			break;
		if (e.name == keepFileName)
			continue;
		std::filesystem::remove(e.path, ec);
		if (!ec)
			totalBytes = (totalBytes > e.bytes) ? (totalBytes - e.bytes) : 0;
	}
}

inline void EnforceBudget(const std::string& keepFileName) {
	EnforceDirBudget("cache/atlases", MAX_ATLAS_CACHE_BYTES, keepFileName);
}

inline void EnforceCursorBudget(const std::string& keepFileName) {
	EnforceDirBudget("cache/cursors", MAX_CURSOR_CACHE_BYTES, keepFileName);
}

struct DdsMipCacheHeader {
	uint32_t magic;
	uint32_t version;
	int32_t width;
	int32_t height;
	int32_t numLevels;
	uint32_t glInternalFormat;
	uint64_t gpuDriverHash;
	uint64_t dataOffset;
};

static constexpr uint32_t DDS_MIP_CACHE_MAGIC = 0x504D4452u; // "RDMP"
static constexpr uint32_t DDS_MIP_CACHE_VERSION = 1u;

inline uint32_t CreateMapTextureCached(
	const std::string& mapKey,
	const std::string& vfsPath,
	const CBitmap& bm,
	const GL::TextureCreationParams& tcp = GL::TextureCreationParams{}
) {
#ifdef HEADLESS
	(void)mapKey;
	(void)vfsPath;
	return bm.CreateTexture(tcp);
#else
	if (!IsEnabled() || mapKey.empty() || vfsPath.empty()
		|| !bm.compressed
		|| bm.ddsimage.get_type() != nv_dds::TextureFlat
		|| !bm.ddsimage.is_compressed()
		|| bm.ddsimage.get_num_mipmaps() != 0)
	{
		return bm.CreateTexture(tcp);
	}

	const uint32_t minFilter = tcp.GetMinFilter(0);
	if (minFilter == GL_LINEAR || minFilter == GL_NEAREST)
		return bm.CreateTexture(tcp);

	const std::string writeRoot = SMFMapCache::GetWriteRoot();
	if (writeRoot.empty())
		return bm.CreateTexture(tcp);
	if (CFileHandler::FileExists(vfsPath, SPRING_VFS_RAW))
		return bm.CreateTexture(tcp);
	const std::string modKey = SMFMapCache::GetCurrentModKey();
	if (modKey.empty())
		return bm.CreateTexture(tcp);

	uint64_t pathHash = SMFMapCache::HashString64(vfsPath);
	pathHash = SMFMapCache::HashString64(modKey, pathHash);
	const std::string fileName = "ddsmip_" + SMFMapCache::FormatHash64(pathHash) + ".rdds";
	const std::string path = writeRoot + "cache/maps/" + mapKey + "/" + fileName;
	const uint64_t gpuHash = GetGpuDriverHash();

	// Fast path: load GPU-generated compressed mip chain directly via zero-copy mmap
	{
		MappedFile mapped;
		if (mapped.Open(path) && mapped.Size() >= sizeof(DdsMipCacheHeader)) {
			const uint8_t* base = mapped.Data();
			const size_t fileSize = mapped.Size();
			DdsMipCacheHeader hdr{};
			std::memcpy(&hdr, base, sizeof(hdr));

			if (hdr.magic == DDS_MIP_CACHE_MAGIC && hdr.version == DDS_MIP_CACHE_VERSION
				&& hdr.width == bm.xsize && hdr.height == bm.ysize
				&& hdr.numLevels >= 1 && hdr.numLevels <= 16
				&& hdr.glInternalFormat != 0u && hdr.gpuDriverHash == gpuHash
				&& hdr.dataOffset >= sizeof(hdr) + static_cast<size_t>(hdr.numLevels) * sizeof(uint32_t)
				&& hdr.dataOffset <= fileSize)
			{
				std::vector<uint32_t> lvlSizes(static_cast<size_t>(hdr.numLevels));
				std::memcpy(lvlSizes.data(), base + sizeof(hdr), lvlSizes.size() * sizeof(uint32_t));
				uint64_t totalBytes = 0;
				bool sizesOk = true;
				for (uint32_t sz : lvlSizes) {
					if (sz == 0u) {
						sizesOk = false;
						break;
					}
					totalBytes += sz;
				}
				if (sizesOk && hdr.dataOffset + totalBytes <= fileSize) {
					glPushAttrib(GL_TEXTURE_BIT);
					uint32_t texID = tcp.texID;
					if (texID == 0)
						glGenTextures(1, &texID);
					glEnable(GL_TEXTURE_2D);
					glBindTexture(GL_TEXTURE_2D, texID);

					const uint8_t* payload = base + hdr.dataOffset;
					size_t offset = 0;
					for (int32_t lvl = 0; lvl < hdr.numLevels; ++lvl) {
						const int32_t mw = std::max(hdr.width >> lvl, 1);
						const int32_t mh = std::max(hdr.height >> lvl, 1);
						glCompressedTexImage2D(GL_TEXTURE_2D, lvl, hdr.glInternalFormat, mw, mh, 0, static_cast<GLsizei>(lvlSizes[lvl]), payload + offset);
						offset += lvlSizes[lvl];
					}
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, hdr.numLevels - 1);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, minFilter);
					glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, tcp.GetMagFilter());
					if (tcp.lodBias != 0.0f)
						glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, tcp.lodBias);
					if (tcp.aniso > 0.0f)
						glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, tcp.aniso);
					glPopAttrib();
					return texID;
				}
			}
		}
	}

	// Cache miss: let OpenGL generate the mipmaps once, then persist all compressed levels
	const uint32_t texID = bm.CreateTexture(tcp);
	if (texID == 0 || bm.xsize <= 0 || bm.ysize <= 0)
		return texID;

	int32_t numLevels = 1;
	int32_t maxDim = std::max(bm.xsize, bm.ysize);
	while (maxDim > 1) {
		maxDim >>= 1;
		++numLevels;
	}

	glPushAttrib(GL_TEXTURE_BIT);
	glBindTexture(GL_TEXTURE_2D, texID);
	GLint compFlag = 0;
	GLint compFmt = 0;
	glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED, &compFlag);
	glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &compFmt);

	if (compFlag == GL_TRUE && compFmt != 0) {
		std::vector<uint32_t> lvlSizes(static_cast<size_t>(numLevels), 0u);
		std::vector<std::vector<uint8_t>> lvlData(static_cast<size_t>(numLevels));
		bool allOk = true;
		for (int32_t lvl = 0; lvl < numLevels; ++lvl) {
			GLint sz = 0;
			glGetTexLevelParameteriv(GL_TEXTURE_2D, lvl, GL_TEXTURE_COMPRESSED_IMAGE_SIZE, &sz);
			if (sz <= 0) {
				allOk = false;
				break;
			}
			lvlSizes[lvl] = static_cast<uint32_t>(sz);
			lvlData[lvl].resize(static_cast<size_t>(sz));
			glGetCompressedTexImage(GL_TEXTURE_2D, lvl, lvlData[lvl].data());
		}

		if (allOk) {
			const std::string dir = SMFMapCache::EnsureMapCacheDir(mapKey);
			if (!dir.empty()) {
				const std::string finalPath = dir + fileName;
				const std::string tmpPath = SMFMapCache::UniqueTempPath(finalPath);
				const uint64_t metaEnd = sizeof(DdsMipCacheHeader) + static_cast<uint64_t>(numLevels) * sizeof(uint32_t);
				const uint64_t dataOffset = AlignUp64(metaEnd, 64ull);
				const uint64_t padBytes = dataOffset - metaEnd;

				std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
				if (ofs.is_open()) {
					DdsMipCacheHeader hdr{};
					hdr.magic = DDS_MIP_CACHE_MAGIC;
					hdr.version = DDS_MIP_CACHE_VERSION;
					hdr.width = bm.xsize;
					hdr.height = bm.ysize;
					hdr.numLevels = numLevels;
					hdr.glInternalFormat = static_cast<uint32_t>(compFmt);
					hdr.gpuDriverHash = gpuHash;
					hdr.dataOffset = dataOffset;

					ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
					ofs.write(reinterpret_cast<const char*>(lvlSizes.data()), static_cast<std::streamsize>(lvlSizes.size() * sizeof(uint32_t)));
					if (padBytes > 0) {
						static constexpr char ZERO_PAD[64]{};
						ofs.write(ZERO_PAD, static_cast<std::streamsize>(padBytes));
					}
					for (const auto& buf : lvlData) {
						ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
					}
					ofs.close();
					if (ofs.good()) {
						SMFMapCache::AtomicReplaceFile(tmpPath, finalPath);
					} else {
						std::error_code rmEc;
						std::filesystem::remove(tmpPath, rmEc);
					}
				}
			}
		}
	}
	glPopAttrib();
	return texID;
#endif
}

} // namespace AtlasCache
