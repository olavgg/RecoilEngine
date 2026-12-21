/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

/*-------------------------------------------------------------------------
 *
 * SMFMapCache.h
 *	  Fast disk cache for unpacked SMF map files, tiles, and map textures.
 *
 * Reading a map archive normally means decompressing a .smf file, one or
 * more .smt tile archives, and several large textures from a zip/7z file
 * on every match load. This header caches the unpacked raw bytes under the
 * user's write directory, keyed by a hash of the map archive name, size,
 * and modification timestamp so updated maps automatically invalidate old
 * cache entries.
 *
 * If LobbyPreloader already loaded the map into RAM while the player was
 * waiting in the lobby, LoadSmf / LoadTiles hand that memory over in O(1)
 * without touching the disk again.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/Map/SMF/SMFMapCache.h
 *
 *-------------------------------------------------------------------------
 */

#ifndef SMF_MAP_CACHE_H
#define SMF_MAP_CACHE_H

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "Game/GameSetup.h"
#include "Map/MapInfo.h"
#include "Rendering/Textures/Bitmap.h"
#include "System/Config/ConfigHandler.h"
#include "System/FileSystem/ArchiveScanner.h"
#include "System/FileSystem/Archives/PoolArchive.h"
#include "System/FileSystem/DataDirLocater.h"
#include "System/FileSystem/FileHandler.h"
#include "System/FileSystem/FileSystem.h"
#include "System/LobbyPreloader.h"
#include "System/Log/ILog.h"

namespace SMFMapCache {

struct SmfCacheHeader {
	uint32_t magic;
	uint32_t version;
	uint64_t payloadSize;
	uint64_t payloadHash;
};

struct TilesCacheHeader {
	uint32_t magic;
	uint32_t version;
	uint64_t tilesBytes;
	uint64_t tileMapCount;
	uint64_t smtFilesHash;
};

struct BitmapCacheHeader {
	uint32_t magic;
	uint32_t version;
	int32_t xsize;
	int32_t ysize;
	int32_t channels;
	uint32_t dataType;
	int32_t textype;
	uint32_t reserved;
	uint64_t memSize;
};

static constexpr uint32_t SMF_MAGIC = 0x464d5352u; // "RSMF"
static constexpr uint32_t TILES_MAGIC = 0x49544d52u; // "RMTI"
static constexpr uint32_t BITMAP_MAGIC = 0x58455452u; // "RTEX"
static constexpr uint32_t CACHE_VERSION = 2u;
static constexpr uint64_t MAX_BITMAP_CACHE_BYTES = 512ull * 1024ull * 1024ull;
static constexpr uint64_t MIN_BITMAP_CACHE_BYTES = 128ull * 1024ull; // skip tiny textures
static constexpr uint64_t MAX_SMF_CACHE_BYTES = 256ull * 1024ull * 1024ull;

inline std::atomic<int>& CachedEnabledFlag() {
	static std::atomic<int> flag{ -1 }; // -1 = uninitialized, 0 = false, 1 = true
	return flag;
}

inline std::atomic<uint64_t>& CachedMaxBudgetBytes() {
	static std::atomic<uint64_t> maxBytes{ 2048ull * 1024ull * 1024ull };
	return maxBytes;
}

// Call on the main thread before spawning worker threads so workers never touch unsynchronized configHandler maps.
inline void RefreshConfigCache() {
	if (configHandler != nullptr) {
		const bool enabled = configHandler->GetBool("UseMapFastCache");
		CachedEnabledFlag().store(enabled ? 1 : 0, std::memory_order_release);
		CPoolArchive::SetFastCacheEnabled(enabled);
		const int maxMB = std::max(256, configHandler->GetInt("MapFastCacheMaxSizeMB"));
		CachedMaxBudgetBytes().store(static_cast<uint64_t>(maxMB) * 1024ull * 1024ull, std::memory_order_release);
	}
}

inline bool IsEnabled() {
	const int cached = CachedEnabledFlag().load(std::memory_order_acquire);
	if (cached >= 0)
		return (cached != 0);
	return (configHandler == nullptr || configHandler->GetBool("UseMapFastCache"));
}

inline uint64_t HashString64(std::string_view s, uint64_t seed = 14695981039346656037ull) {
	uint64_t h = seed;
	for (unsigned char c : s) {
		h ^= c;
		h *= 1099511628211ull;
	}
	return h;
}

inline std::string GetWriteRoot() {
	std::string writeDir = dataDirLocater.GetWriteDirPath();
	if (!writeDir.empty() && writeDir.back() != '/' && writeDir.back() != '\\')
		writeDir.push_back('/');
	return writeDir;
}

inline uint64_t HashU64(uint64_t v, uint64_t seed) {
	uint64_t h = seed;
	for (int i = 0; i < 8; ++i) {
		h ^= static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
		h *= 1099511628211ull;
	}
	return h;
}

inline uint64_t HashBytes64(const void* data, size_t len, uint64_t seed = 14695981039346656037ull) {
	uint64_t h = seed;
	const uint8_t* p = static_cast<const uint8_t*>(data);
	for (size_t i = 0; i < len; ++i) {
		h ^= p[i];
		h *= 1099511628211ull;
	}
	return h;
}

inline std::string UniqueTempPath(const std::string& basePath) {
	static std::atomic<uint64_t> seq{ 0 };
#ifdef _WIN32
	const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
	const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
	return basePath + ".tmp." + std::to_string(pid) + "." + std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
}

inline bool HashArchiveStampChecked(const std::string& archiveName, uint64_t& h) {
	if (archiveScanner == nullptr || archiveName.empty())
		return false;

	h = HashString64(archiveName, h);
	const std::string archiveDir = archiveScanner->GetArchivePath(archiveName);
	const std::filesystem::path fullPath = std::filesystem::path(archiveDir) / archiveName;

	std::error_code ec;
	// Disable caching for directory archives (.sdd) so local edits never serve stale or desynced data.
	if (!std::filesystem::is_regular_file(fullPath, ec) || ec)
		return false;

	const uint64_t sz = std::filesystem::file_size(fullPath, ec);
	if (ec)
		return false;
	h = HashU64(sz, h);

	const auto mtime = std::filesystem::last_write_time(fullPath, ec);
	if (ec)
		return false;
	h = HashU64(static_cast<uint64_t>(mtime.time_since_epoch().count()), h);
	return true;
}

inline uint64_t HashArchiveStamp(const std::string& versionedName, uint64_t seed = 14695981039346656037ull, bool* outCacheable = nullptr) {
	uint64_t h = HashString64(versionedName, seed);
	bool cacheable = false;
	if (archiveScanner != nullptr && !versionedName.empty()) {
		const std::string archiveName = archiveScanner->ArchiveFromName(versionedName);
		cacheable = HashArchiveStampChecked(archiveName, h);
	}
	if (outCacheable != nullptr)
		*outCacheable = cacheable;
	return h;
}

inline std::string FormatHash64(uint64_t h) {
	char buf[32];
	std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
	return std::string(buf);
}

inline std::string GetMapKeyForName(const std::string& mapName) {
	if (!IsEnabled() || archiveScanner == nullptr || mapName.empty())
		return {};

	uint64_t h = HashString64(mapName);
	const std::vector<std::string> archives = archiveScanner->GetAllArchivesUsedBy(mapName);
	if (archives.empty()) {
		bool cacheable = false;
		h = HashArchiveStamp(mapName, h, &cacheable);
		return cacheable ? FormatHash64(h) : std::string{};
	}
	for (const std::string& ar : archives) {
		if (!HashArchiveStampChecked(ar, h))
			return {};
	}
	return FormatHash64(h);
}

inline std::string GetCurrentMapKey() {
	if (!IsEnabled() || archiveScanner == nullptr)
		return {};

	std::string mapName;
	if (gameSetup != nullptr && !gameSetup->mapName.empty()) {
		mapName = gameSetup->mapName;
	} else if (mapInfo != nullptr && !mapInfo->map.name.empty()) {
		mapName = mapInfo->map.name;
	} else {
		return {};
	}

	return GetMapKeyForName(mapName);
}

inline std::string GetCurrentModKey() {
	if (!IsEnabled() || archiveScanner == nullptr)
		return {};
	if (gameSetup == nullptr || gameSetup->modName.empty())
		return {};

	uint64_t h = HashString64(gameSetup->modName);
	auto hashArchiveTree = [&](const std::string& rootName) -> bool {
		const std::vector<std::string> archives = archiveScanner->GetAllArchivesUsedBy(rootName);
		if (archives.empty()) {
			bool ok = false;
			h = HashArchiveStamp(rootName, h, &ok);
			return ok;
		}
		for (const std::string& ar : archives) {
			if (!HashArchiveStampChecked(ar, h))
				return false;
		}
		return true;
	};

	if (!hashArchiveTree(gameSetup->modName))
		return {};
	for (const std::string& mut : gameSetup->GetMutatorsCont()) {
		h = HashString64(mut, h);
		if (!hashArchiveTree(mut))
			return {};
	}
	return FormatHash64(h);
}

inline std::string EnsureMapCacheDir(const std::string& mapKey) {
	if (mapKey.empty())
		return {};
	const std::string writeRoot = GetWriteRoot();
	if (writeRoot.empty())
		return {};

	const std::string dir = writeRoot + "cache/maps/" + mapKey + "/";
	if (!FileSystem::CreateDirectory(dir))
		return {};
	return dir;
}

inline void TouchMapDir(const std::string& mapKey) {
	if (mapKey.empty())
		return;
	const std::string dir = EnsureMapCacheDir(mapKey);
	if (dir.empty())
		return;

	std::error_code ec;
	const std::string stampPath = dir + ".lastused";
	std::ofstream ofs(stampPath, std::ios::binary | std::ios::trunc);
	if (ofs.is_open()) {
		ofs.put('1');
		ofs.close();
	}
	std::filesystem::last_write_time(std::filesystem::path(dir), std::filesystem::file_time_type::clock::now(), ec);
}

inline void EnforceCacheBudget(const std::string& keepMapKey) {
	if (!IsEnabled())
		return;

	const std::string writeRoot = GetWriteRoot();
	if (writeRoot.empty())
		return;

	const uint64_t maxBytes = CachedMaxBudgetBytes().load(std::memory_order_acquire);

	const std::filesystem::path mapsRoot(writeRoot + "cache/maps");
	std::error_code ec;
	if (!std::filesystem::exists(mapsRoot, ec))
		return;

	struct Entry {
		std::filesystem::path path;
		std::string name;
		uint64_t bytes = 0;
		std::filesystem::file_time_type mtime{};
	};

	std::vector<Entry> entries;
	uint64_t totalBytes = 0;

	for (const auto& dirEntry : std::filesystem::directory_iterator(mapsRoot, ec)) {
		if (!dirEntry.is_directory(ec))
			continue;

		Entry e;
		e.path = dirEntry.path();
		e.name = e.path.filename().string();
		e.mtime = dirEntry.last_write_time(ec);

		for (const auto& f : std::filesystem::directory_iterator(e.path, ec)) {
			if (f.is_regular_file(ec)) {
				const uint64_t sz = f.file_size(ec);
				if (!ec)
					e.bytes += sz;
			}
		}

		totalBytes += e.bytes;
		entries.push_back(std::move(e));
	}

	if (totalBytes <= maxBytes)
		return;

	std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
		return a.mtime < b.mtime;
	});

	for (const auto& e : entries) {
		if (totalBytes <= maxBytes)
			break;
		if (e.name == keepMapKey)
			continue;
		std::filesystem::remove_all(e.path, ec);
		if (!ec)
			totalBytes = (totalBytes > e.bytes) ? (totalBytes - e.bytes) : 0;
	}
}

inline bool TryLoadSmf(const std::string& mapKey, std::vector<std::uint8_t>& outBuf) {
	if (!IsEnabled() || mapKey.empty())
		return false;

	if (LobbyPreloader::TakePreloadedSmf(mapKey, outBuf))
		return true;

	const std::string writeRoot = GetWriteRoot();
	if (writeRoot.empty())
		return false;

	const std::string path = writeRoot + "cache/maps/" + mapKey + "/map.rsmf";
	std::error_code ec;
	if (!std::filesystem::is_regular_file(path, ec) || ec)
		return false;

	const uint64_t sz = std::filesystem::file_size(path, ec);
	if (ec || sz < sizeof(SmfCacheHeader) + 64 || sz > sizeof(SmfCacheHeader) + MAX_SMF_CACHE_BYTES)
		return false;

	std::ifstream ifs(path, std::ios::binary);
	if (!ifs.is_open())
		return false;

	SmfCacheHeader hdr{};
	ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
	if (!ifs || hdr.magic != SMF_MAGIC || hdr.version != CACHE_VERSION
		|| hdr.payloadSize < 64 || hdr.payloadSize > MAX_SMF_CACHE_BYTES
		|| sizeof(SmfCacheHeader) + hdr.payloadSize != sz)
		return false;

	outBuf.resize(static_cast<size_t>(hdr.payloadSize));
	ifs.read(reinterpret_cast<char*>(outBuf.data()), static_cast<std::streamsize>(hdr.payloadSize));
	if (!ifs || HashBytes64(outBuf.data(), outBuf.size()) != hdr.payloadHash) {
		outBuf.clear();
		return false;
	}
	return true;
}

inline bool AtomicReplaceFile(const std::string& tmpPath, const std::string& finalPath) {
	std::error_code ec;
	std::filesystem::rename(tmpPath, finalPath, ec);
	if (!ec)
		return true;
	std::error_code rmEc;
	std::filesystem::remove(tmpPath, rmEc);
	return false;
}

inline void SaveSmf(const std::string& mapKey, const std::vector<std::uint8_t>& buf) {
	if (!IsEnabled() || mapKey.empty() || buf.size() < 64 || buf.size() > MAX_SMF_CACHE_BYTES)
		return;

	const std::string dir = EnsureMapCacheDir(mapKey);
	if (dir.empty())
		return;

	const std::string path = dir + "map.rsmf";
	const std::string tmpPath = UniqueTempPath(path);

	std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
	if (!ofs.is_open())
		return;

	SmfCacheHeader hdr{};
	hdr.magic = SMF_MAGIC;
	hdr.version = CACHE_VERSION;
	hdr.payloadSize = buf.size();
	hdr.payloadHash = HashBytes64(buf.data(), buf.size());

	ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
	ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
	ofs.close();

	if (ofs.good()) {
		AtomicReplaceFile(tmpPath, path);
	} else {
		std::error_code rmEc;
		std::filesystem::remove(tmpPath, rmEc);
	}
}

inline bool TryLoadTiles(
	const std::string& mapKey,
	size_t expectedTilesBytes,
	size_t expectedTileMapCount,
	uint64_t expectedSmtHash,
	std::vector<char>& outTiles,
	std::vector<int>& outTileMap
) {
	if (!IsEnabled() || mapKey.empty())
		return false;

	if (LobbyPreloader::TakePreloadedTiles(mapKey, expectedTilesBytes, expectedTileMapCount, expectedSmtHash, outTiles, outTileMap))
		return true;

	const std::string writeRoot = GetWriteRoot();
	if (writeRoot.empty())
		return false;

	const std::string path = writeRoot + "cache/maps/" + mapKey + "/tiles.rmap";
	std::ifstream ifs(path, std::ios::binary);
	if (!ifs.is_open())
		return false;

	TilesCacheHeader hdr{};
	ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
	if (!ifs || hdr.magic != TILES_MAGIC || hdr.version != CACHE_VERSION
		|| hdr.tilesBytes != expectedTilesBytes
		|| hdr.tileMapCount != expectedTileMapCount
		|| hdr.smtFilesHash != expectedSmtHash)
	{
		return false;
	}

	outTileMap.resize(expectedTileMapCount);
	outTiles.resize(expectedTilesBytes);

	if (expectedTileMapCount > 0)
		ifs.read(reinterpret_cast<char*>(outTileMap.data()), static_cast<std::streamsize>(expectedTileMapCount * sizeof(int)));
	if (expectedTilesBytes > 0)
		ifs.read(outTiles.data(), static_cast<std::streamsize>(expectedTilesBytes));

	return static_cast<bool>(ifs);
}

inline void SaveTiles(
	const std::string& mapKey,
	uint64_t smtFilesHash,
	const std::vector<char>& tiles,
	const std::vector<int>& tileMap
) {
	if (!IsEnabled() || mapKey.empty())
		return;

	const std::string dir = EnsureMapCacheDir(mapKey);
	if (dir.empty())
		return;

	const std::string path = dir + "tiles.rmap";
	const std::string tmpPath = UniqueTempPath(path);

	std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
	if (!ofs.is_open())
		return;

	TilesCacheHeader hdr{};
	hdr.magic = TILES_MAGIC;
	hdr.version = CACHE_VERSION;
	hdr.tilesBytes = tiles.size();
	hdr.tileMapCount = tileMap.size();
	hdr.smtFilesHash = smtFilesHash;

	ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
	if (!tileMap.empty())
		ofs.write(reinterpret_cast<const char*>(tileMap.data()), static_cast<std::streamsize>(tileMap.size() * sizeof(int)));
	if (!tiles.empty())
		ofs.write(tiles.data(), static_cast<std::streamsize>(tiles.size()));
	ofs.close();

	if (ofs.good()) {
		AtomicReplaceFile(tmpPath, path);
	} else {
		std::error_code rmEc;
		std::filesystem::remove(tmpPath, rmEc);
	}
}

inline bool LoadBitmapCached(const std::string& mapKey, const std::string& vfsPath, CBitmap& outBitmap) {
	if (!IsEnabled() || mapKey.empty() || vfsPath.empty())
		return outBitmap.Load(vfsPath);
	// Never serve cached bitmaps when a loose raw file overrides the VFS path.
	if (CFileHandler::FileExists(vfsPath, SPRING_VFS_RAW))
		return outBitmap.Load(vfsPath);

	const std::string writeRoot = GetWriteRoot();
	if (writeRoot.empty())
		return outBitmap.Load(vfsPath);

	// Mix the active mod key into the bitmap hash so fallback textures from the game archive
	// (e.g. default detail textures) invalidate cleanly across game versions and mutators.
	const std::string modKey = GetCurrentModKey();
	if (modKey.empty())
		return outBitmap.Load(vfsPath);
	uint64_t pathHash = HashString64(vfsPath);
	pathHash = HashString64(modKey, pathHash);
	char hashBuf[24];
	std::snprintf(hashBuf, sizeof(hashBuf), "%016llx", static_cast<unsigned long long>(pathHash));

	const bool isDDS = (FileSystem::GetExtensionLowerCase(vfsPath) == "dds");
	if (isDDS) {
#ifdef HEADLESS
		return outBitmap.Load(vfsPath);
#else
		const std::string relPath = "cache/maps/" + mapKey + "/dds_" + hashBuf + ".dds";
		const std::string absPath = writeRoot + relPath;

		std::error_code ec;
		if (std::filesystem::exists(absPath, ec) && !ec) {
			if (outBitmap.Load(relPath))
				return true;
		}

		// Cache miss: extract raw .dds once from VFS, persist atomically, then load from OS page cache
		CFileHandler file(vfsPath);
		if (!file.FileExists())
			return false;

		std::vector<uint8_t> rawBuf;
		if (file.IsBuffered()) {
			rawBuf = std::move(file.GetBuffer());
		} else {
			rawBuf.resize(static_cast<size_t>(file.FileSize()));
			file.Read(rawBuf.data(), static_cast<int>(rawBuf.size()));
		}

		if (rawBuf.size() >= MIN_BITMAP_CACHE_BYTES) {
			const std::string dir = EnsureMapCacheDir(mapKey);
			if (!dir.empty()) {
				const std::string tmpPath = UniqueTempPath(absPath);
				std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
				if (ofs.is_open()) {
					ofs.write(reinterpret_cast<const char*>(rawBuf.data()), static_cast<std::streamsize>(rawBuf.size()));
					ofs.close();
					if (ofs.good() && AtomicReplaceFile(tmpPath, absPath)) {
						if (outBitmap.Load(relPath))
							return true;
					} else {
						std::error_code rmEc;
						std::filesystem::remove(tmpPath, rmEc);
					}
				}
			}
		}

		return outBitmap.Load(vfsPath);
#endif
	}

	// Non-DDS (TGA/PNG/BMP): cache the post-DevIL decoded pixel buffer (.rtex)
	const std::string absPath = writeRoot + "cache/maps/" + mapKey + "/bmp_" + hashBuf + ".rtex";
	{
		std::ifstream ifs(absPath, std::ios::binary);
		if (ifs.is_open()) {
			BitmapCacheHeader hdr{};
			ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
			if (ifs && hdr.magic == BITMAP_MAGIC && hdr.version == CACHE_VERSION
				&& hdr.xsize > 0 && hdr.ysize > 0
				&& hdr.channels >= 1 && hdr.channels <= 4
				&& hdr.memSize > 0 && hdr.memSize <= MAX_BITMAP_CACHE_BYTES)
			{
				const uint64_t expectedSize = static_cast<uint64_t>(hdr.xsize)
					* static_cast<uint64_t>(hdr.ysize)
					* static_cast<uint64_t>(hdr.channels)
					* static_cast<uint64_t>(CBitmap::GetDataTypeSize(hdr.dataType));
				if (expectedSize == hdr.memSize) {
					outBitmap.compressed = false;
					outBitmap.textype = hdr.textype;
					outBitmap.Alloc(hdr.xsize, hdr.ysize, hdr.channels, hdr.dataType);
					ifs.read(reinterpret_cast<char*>(outBitmap.GetRawMem()), static_cast<std::streamsize>(hdr.memSize));
					if (ifs)
						return true;
				}
			}
		}
	}

	if (!outBitmap.Load(vfsPath))
		return false;

	if (!outBitmap.compressed && !outBitmap.Empty()
		&& outBitmap.xsize > 0 && outBitmap.ysize > 0
		&& outBitmap.GetMemSize() >= MIN_BITMAP_CACHE_BYTES
		&& outBitmap.GetMemSize() <= MAX_BITMAP_CACHE_BYTES)
	{
		const std::string dir = EnsureMapCacheDir(mapKey);
		if (!dir.empty()) {
			const std::string tmpPath = UniqueTempPath(absPath);
			std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
			if (ofs.is_open()) {
				BitmapCacheHeader hdr{};
				hdr.magic = BITMAP_MAGIC;
				hdr.version = CACHE_VERSION;
				hdr.xsize = outBitmap.xsize;
				hdr.ysize = outBitmap.ysize;
				hdr.channels = outBitmap.channels;
				hdr.dataType = outBitmap.dataType;
				hdr.textype = outBitmap.textype;
				hdr.reserved = 0;
				hdr.memSize = outBitmap.GetMemSize();

				ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
				ofs.write(reinterpret_cast<const char*>(outBitmap.GetRawMem()), static_cast<std::streamsize>(hdr.memSize));
				ofs.close();

				if (ofs.good()) {
					AtomicReplaceFile(tmpPath, absPath);
				} else {
					std::error_code rmEc;
					std::filesystem::remove(tmpPath, rmEc);
				}
			}
		}
	}

	return true;
}

} // namespace SMFMapCache

#endif // SMF_MAP_CACHE_H
