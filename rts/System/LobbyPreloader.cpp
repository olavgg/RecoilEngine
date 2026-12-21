/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

/*-------------------------------------------------------------------------
 *
 * LobbyPreloader.cpp
 *	  Low-priority background worker that warms map and game caches.
 *
 * Overview of how the worker operates:
 *   1. Main-thread entry points (RequestPreloadMap, RequestPreloadGame,
 *      WarmGlobalCaches) store the latest request under jobMtx and wake
 *      the worker thread via jobCv.
 *   2. An atomic generation counter (mapGen) lets a newly queued map
 *      cancel the previous map read cooperatively between chunks.
 *   3. WarmFilePageCache / WarmDirectoryByMtime touch recently used cache
 *      files so the OS keeps them hot in the page cache.
 *   4. PreloadColdSmfAndTilesFromArchive extracts the map's .smf into both
 *      disk cache (SMFMapCache) and an in-RAM handoff buffer protected by
 *      ramMtx (leaving .smt tiles to CSMFReadMap so mapinfo overrides apply).
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/System/LobbyPreloader.cpp
 *
 *-------------------------------------------------------------------------
 */

#include "LobbyPreloader.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#include "Lua/LuaBytecodeCache.h"
#include "Map/SMF/SMFFormat.h"
#include "Map/SMF/SMFMapCache.h"
#include "System/Config/ConfigHandler.h"
#include "System/FileSystem/ArchiveLoader.h"
#include "System/FileSystem/ArchiveScanner.h"
#include "System/FileSystem/Archives/IArchive.h"
#include "System/FileSystem/DataDirLocater.h"
#include "System/FileSystem/FileSystem.h"
#include "System/Log/ILog.h"
#include "System/Misc/SpringTime.h"
#include "System/Platform/byteorder.h"

namespace LobbyPreloader {

namespace {

struct State {
	std::mutex jobMtx;
	std::condition_variable jobCv;
	std::thread worker;
	bool started = false;
	bool stopRequested = false;

	std::string pendingMapName;
	std::string pendingGameName;
	bool pendingWarmGlobal = false;
	bool globalWarmedOnce = false;
	std::string lastQueuedMap;
	std::string lastQueuedGame;

	std::atomic<uint64_t> mapGen{ 0 };

	// Ready-to-consume RAM cache for the preloaded map
	std::mutex ramMtx;
	std::string ramMapKey;
	std::vector<std::uint8_t> ramSmf;
	std::vector<char> ramTiles;
	std::vector<int> ramTileMap;
	uint64_t ramTilesSmtHash = 0;
	bool ramSmfReady = false;
	bool ramTilesReady = false;
};

State& GetState()
{
	static State s;
	return s;
}

void WarmFilePageCache(const std::filesystem::path& filePath, const std::atomic<uint64_t>& gen, uint64_t myGen, size_t maxBytes = 256ull * 1024ull * 1024ull)
{
	if (gen.load(std::memory_order_relaxed) != myGen)
		return;

	std::error_code ec;
	const uint64_t sz = std::filesystem::file_size(filePath, ec);
	if (ec || sz == 0 || sz > maxBytes)
		return;

#ifndef _WIN32
	const int fd = ::open(filePath.c_str(), O_RDONLY);
	if (fd < 0)
		return;
	(void)::posix_fadvise(fd, 0, static_cast<off_t>(sz), POSIX_FADV_WILLNEED);
	constexpr size_t kChunk = 1024u * 1024u;
	static thread_local std::vector<char> scratch(kChunk);
	size_t total = 0;
	while (total < sz && gen.load(std::memory_order_relaxed) == myGen) {
		const ssize_t n = ::read(fd, scratch.data(), kChunk);
		if (n <= 0)
			break;
		total += static_cast<size_t>(n);
	}
	::close(fd);
#else
	std::ifstream ifs(filePath, std::ios::binary);
	if (!ifs.is_open())
		return;
	constexpr size_t kChunk = 1024u * 1024u;
	static thread_local std::vector<char> scratch(kChunk);
	while (ifs && gen.load(std::memory_order_relaxed) == myGen) {
		ifs.read(scratch.data(), static_cast<std::streamsize>(kChunk));
	}
#endif
}

void WarmDirectoryByMtime(const std::filesystem::path& dir, const char* extFilter, size_t maxTotalBytes, const std::atomic<uint64_t>& gen, uint64_t myGen)
{
	std::error_code ec;
	if (!std::filesystem::is_directory(dir, ec) || ec)
		return;

	struct FileEntry {
		std::filesystem::path path;
		uint64_t size = 0;
		std::filesystem::file_time_type mtime{};
	};

	std::vector<FileEntry> files;
	for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
		if (gen.load(std::memory_order_relaxed) != myGen)
			return;
		if (!entry.is_regular_file(ec) || ec)
			continue;
		if (extFilter != nullptr && entry.path().extension() != extFilter)
			continue;
		const uint64_t sz = entry.file_size(ec);
		if (ec || sz == 0)
			continue;
		files.push_back({ entry.path(), sz, entry.last_write_time(ec) });
	}

	std::sort(files.begin(), files.end(), [](const FileEntry& a, const FileEntry& b) {
		return a.mtime > b.mtime;
	});

	size_t budget = 0;
	for (const auto& f : files) {
		if (gen.load(std::memory_order_relaxed) != myGen)
			return;
		if (budget + f.size > maxTotalBytes)
			continue;
		WarmFilePageCache(f.path, gen, myGen);
		budget += static_cast<size_t>(f.size);
	}
}

bool PreloadColdSmfAndTilesFromArchive(
	const std::string& mapName,
	const std::string& mapKey,
	std::vector<std::uint8_t>& outSmf,
	std::vector<char>& outTiles,
	std::vector<int>& outTileMap,
	const std::atomic<uint64_t>& gen,
	uint64_t myGen
)
{
	if (archiveScanner == nullptr || mapName.empty())
		return false;

	const std::string archiveFile = archiveScanner->ArchiveFromName(mapName);
	if (archiveFile.empty())
		return false;
	const std::string fullPath = archiveScanner->GetArchivePath(archiveFile) + archiveFile;

	std::unique_ptr<IArchive> ar(archiveLoader.OpenArchive(fullPath));
	if (!ar || !ar->IsOpen())
		return false;

	// Resolve the exact .smf declared by the map's mapinfo instead of guessing the first .smf.
	const std::string expectedSmf = archiveScanner->MapNameToMapFile(mapName);
	if (expectedSmf.empty())
		return false;
	if (gen.load(std::memory_order_relaxed) != myGen)
		return false;

	if (!ar->GetFile(expectedSmf, outSmf) || outSmf.size() < sizeof(SMFHeader))
		return false;

	SMFMapCache::SaveSmf(mapKey, outSmf);
	SMFMapCache::EnforceCacheBudget(mapKey);
	// Leave .smt tile caching to CSMFReadMap so mapinfo smtFileName overrides are always respected.
	(void)outTiles;
	(void)outTileMap;
	return true;
}

void RunPreloadMap(State& st, const std::string& mapName, uint64_t myGen)
{
	if (!SMFMapCache::IsEnabled() || mapName.empty())
		return;

	const spring_time t0 = spring_gettime();
	const std::string mapKey = SMFMapCache::GetMapKeyForName(mapName);
	if (mapKey.empty())
		return;

	{
		std::lock_guard<std::mutex> lck(st.ramMtx);
		if (st.ramMapKey == mapKey && st.ramSmfReady && st.ramTilesReady)
			return;
	}

	const std::string writeRoot = SMFMapCache::GetWriteRoot();
	if (writeRoot.empty())
		return;

	const std::filesystem::path mapCacheDir = std::filesystem::path(writeRoot) / "cache" / "maps" / mapKey;
	std::vector<std::uint8_t> smfBuf;
	std::vector<char> tilesBuf;
	std::vector<int> tileMapBuf;

	bool haveSmf = false;
	bool haveTiles = false;
	uint64_t tilesSmtHash = 0;

	// Fast path: read cached map.rsmf (size + hash verified) and tiles.rmap directly into RAM
	{
		const std::filesystem::path smfFile = mapCacheDir / "map.rsmf";
		std::error_code ec;
		if (std::filesystem::is_regular_file(smfFile, ec) && !ec) {
			const uint64_t sz = std::filesystem::file_size(smfFile, ec);
			if (!ec && sz >= sizeof(SMFMapCache::SmfCacheHeader) + 64 && sz <= sizeof(SMFMapCache::SmfCacheHeader) + SMFMapCache::MAX_SMF_CACHE_BYTES) {
				std::ifstream ifs(smfFile, std::ios::binary);
				if (ifs.is_open()) {
					SMFMapCache::SmfCacheHeader hdr{};
					ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
					if (ifs && hdr.magic == SMFMapCache::SMF_MAGIC && hdr.version == SMFMapCache::CACHE_VERSION
						&& hdr.payloadSize >= 64 && sizeof(SMFMapCache::SmfCacheHeader) + hdr.payloadSize == sz) {
						smfBuf.resize(static_cast<size_t>(hdr.payloadSize));
						ifs.read(reinterpret_cast<char*>(smfBuf.data()), static_cast<std::streamsize>(hdr.payloadSize));
						haveSmf = static_cast<bool>(ifs) && (SMFMapCache::HashBytes64(smfBuf.data(), smfBuf.size()) == hdr.payloadHash);
						if (!haveSmf)
							smfBuf.clear();
					}
				}
			}
		}
	}

	if (st.mapGen.load(std::memory_order_relaxed) != myGen)
		return;

	if (haveSmf) {
		const std::filesystem::path tilesFile = mapCacheDir / "tiles.rmap";
		std::ifstream ifs(tilesFile, std::ios::binary);
		if (ifs.is_open()) {
			SMFMapCache::TilesCacheHeader hdr{};
			ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
			if (ifs && hdr.magic == SMFMapCache::TILES_MAGIC && hdr.version == SMFMapCache::CACHE_VERSION
			 && hdr.tilesBytes > 0 && hdr.tilesBytes <= 512ull * 1024ull * 1024ull
			 && hdr.tileMapCount > 0 && hdr.tileMapCount <= 32ull * 1024ull * 1024ull)
			{
				tileMapBuf.resize(static_cast<size_t>(hdr.tileMapCount));
				tilesBuf.resize(static_cast<size_t>(hdr.tilesBytes));
				ifs.read(reinterpret_cast<char*>(tileMapBuf.data()), static_cast<std::streamsize>(hdr.tileMapCount * sizeof(int)));
				ifs.read(tilesBuf.data(), static_cast<std::streamsize>(hdr.tilesBytes));
				haveTiles = static_cast<bool>(ifs);
				if (haveTiles) {
					tilesSmtHash = hdr.smtFilesHash;
				} else {
					tilesBuf.clear();
					tileMapBuf.clear();
				}
			}
		}
	} else {
		// Cold map never played before: unpack .smf in the background while in the lobby
		// (tiles are cached by CSMFReadMap after mapinfo overrides are parsed).
		if (PreloadColdSmfAndTilesFromArchive(mapName, mapKey, smfBuf, tilesBuf, tileMapBuf, st.mapGen, myGen)) {
			haveSmf = !smfBuf.empty();
			haveTiles = !tilesBuf.empty() && !tileMapBuf.empty();
		}
	}

	if (st.mapGen.load(std::memory_order_relaxed) != myGen)
		return;

	if (haveSmf) {
		std::lock_guard<std::mutex> lck(st.ramMtx);
		st.ramMapKey = mapKey;
		st.ramSmf = std::move(smfBuf);
		st.ramSmfReady = true;
		if (haveTiles) {
			st.ramTiles = std::move(tilesBuf);
			st.ramTileMap = std::move(tileMapBuf);
			st.ramTilesSmtHash = tilesSmtHash;
			st.ramTilesReady = true;
		} else {
			st.ramTiles.clear();
			st.ramTileMap.clear();
			st.ramTilesSmtHash = 0;
			st.ramTilesReady = false;
		}
	}

	// Warm pre-decoded SMF textures & QTPFS pathing cache into OS page cache RAM
	WarmDirectoryByMtime(mapCacheDir, ".rtex", 192ull * 1024ull * 1024ull, st.mapGen, myGen);
	WarmDirectoryByMtime(std::filesystem::path(writeRoot) / "cache" / "qtpfs", ".bin", 48ull * 1024ull * 1024ull, st.mapGen, myGen);

	const float ms = (spring_gettime() - t0).toMilliSecsf();
	LOG("[LobbyPreloader] Preloaded map \"%s\" (key=%s, smf=%d, tiles=%d) in %.1fms",
		mapName.c_str(), mapKey.c_str(), static_cast<int>(haveSmf), static_cast<int>(haveTiles), ms);
}

void RunWarmGlobalCaches(State& st, uint64_t myGen)
{
	const spring_time t0 = spring_gettime();
	const std::string writeRoot = SMFMapCache::GetWriteRoot();
	if (writeRoot.empty())
		return;

	// Pre-parse Lua bytecode bundle in background before user clicks Start
	LuaBytecodeCache::Init(writeRoot, SMFMapCache::IsEnabled());

	// Warm Vulkan pipeline cache & cached texture/icon atlases (ExplosFXAtlas, GroundFXAtlas, icons) into hot page cache
	WarmFilePageCache(std::filesystem::path(writeRoot) / "cache" / "vk_pipeline_cache.bin", st.mapGen, myGen);
	WarmDirectoryByMtime(std::filesystem::path(writeRoot) / "cache" / "atlases", ".ratlas", 320ull * 1024ull * 1024ull, st.mapGen, myGen);

	const float ms = (spring_gettime() - t0).toMilliSecsf();
	LOG("[LobbyPreloader] Warmed global caches (LuaBC + atlases + VkPipelineCache) in %.1fms", ms);
}

void WorkerLoop()
{
	State& st = GetState();
	for (;;) {
		std::string mapJob;
		std::string gameJob;
		bool warmGlobal = false;
		uint64_t myGen = 0;

		{
			std::unique_lock<std::mutex> lck(st.jobMtx);
			st.jobCv.wait(lck, [&]() {
				return st.stopRequested || !st.pendingMapName.empty() || !st.pendingGameName.empty() || st.pendingWarmGlobal;
			});
			if (st.stopRequested)
				return;

			mapJob = std::move(st.pendingMapName);
			st.pendingMapName.clear();
			gameJob = std::move(st.pendingGameName);
			st.pendingGameName.clear();
			warmGlobal = st.pendingWarmGlobal;
			st.pendingWarmGlobal = false;
			myGen = st.mapGen.load(std::memory_order_relaxed);
		}

		if (warmGlobal || !gameJob.empty()) {
			try {
				RunWarmGlobalCaches(st, myGen);
			} catch (const std::exception& e) {
				LOG_L(L_WARNING, "[LobbyPreloader] global cache warm-up failed: %s", e.what());
			} catch (...) {
				LOG_L(L_WARNING, "[LobbyPreloader] global cache warm-up failed with unknown exception");
			}
		}
		if (!mapJob.empty()) {
			try {
				RunPreloadMap(st, mapJob, myGen);
			} catch (const std::exception& e) {
				LOG_L(L_WARNING, "[LobbyPreloader] map preload \"%s\" failed: %s", mapJob.c_str(), e.what());
			} catch (...) {
				LOG_L(L_WARNING, "[LobbyPreloader] map preload \"%s\" failed with unknown exception", mapJob.c_str());
			}
		}
	}
}

void EnsureWorkerStarted(State& st)
{
	if (!st.started) {
		st.stopRequested = false;
		st.worker = std::thread(WorkerLoop);
		st.started = true;
	}
}

} // namespace

void RequestPreloadMap(const std::string& mapArchiveName)
{
	if (mapArchiveName.empty())
		return;
	SMFMapCache::RefreshConfigCache();
	State& st = GetState();
	std::lock_guard<std::mutex> lck(st.jobMtx);
	if (st.lastQueuedMap == mapArchiveName)
		return;
	st.lastQueuedMap = mapArchiveName;
	st.pendingMapName = mapArchiveName;
	st.mapGen.fetch_add(1u, std::memory_order_relaxed);
	EnsureWorkerStarted(st);
	st.jobCv.notify_one();
}

void RequestPreloadGame(const std::string& gameArchiveName)
{
	if (gameArchiveName.empty())
		return;
	SMFMapCache::RefreshConfigCache();
	State& st = GetState();
	std::lock_guard<std::mutex> lck(st.jobMtx);
	if (st.lastQueuedGame == gameArchiveName && st.globalWarmedOnce)
		return;
	st.lastQueuedGame = gameArchiveName;
	st.pendingGameName = gameArchiveName;
	st.globalWarmedOnce = true;
	EnsureWorkerStarted(st);
	st.jobCv.notify_one();
}

void WarmGlobalCaches()
{
	SMFMapCache::RefreshConfigCache();
	State& st = GetState();
	std::lock_guard<std::mutex> lck(st.jobMtx);
	if (st.globalWarmedOnce)
		return;
	st.globalWarmedOnce = true;
	st.pendingWarmGlobal = true;
	EnsureWorkerStarted(st);
	st.jobCv.notify_one();
}

void CancelPending()
{
	State& st = GetState();
	{
		std::lock_guard<std::mutex> lck(st.jobMtx);
		st.lastQueuedMap.clear();
		st.pendingMapName.clear();
		st.pendingGameName.clear();
		st.pendingWarmGlobal = false;
		st.mapGen.fetch_add(1u, std::memory_order_relaxed);
	}
	std::lock_guard<std::mutex> rlck(st.ramMtx);
	st.ramMapKey.clear();
	st.ramSmf.clear();
	st.ramSmf.shrink_to_fit();
	st.ramTiles.clear();
	st.ramTiles.shrink_to_fit();
	st.ramTileMap.clear();
	st.ramTileMap.shrink_to_fit();
	st.ramTilesSmtHash = 0;
	st.ramSmfReady = false;
	st.ramTilesReady = false;
}

void Shutdown()
{
	State& st = GetState();
	{
		std::lock_guard<std::mutex> lck(st.jobMtx);
		st.lastQueuedMap.clear();
		st.lastQueuedGame.clear();
		st.globalWarmedOnce = false;
		if (!st.started)
			return;
		st.stopRequested = true;
		st.pendingMapName.clear();
		st.pendingGameName.clear();
		st.pendingWarmGlobal = false;
		st.mapGen.fetch_add(1u, std::memory_order_relaxed);
	}
	st.jobCv.notify_all();
	if (st.worker.joinable())
		st.worker.join();
	st.started = false;

	std::lock_guard<std::mutex> rlck(st.ramMtx);
	st.ramMapKey.clear();
	st.ramSmf.clear();
	st.ramTiles.clear();
	st.ramTileMap.clear();
	st.ramSmfReady = false;
	st.ramTilesReady = false;
}

bool TakePreloadedSmf(const std::string& mapKey, std::vector<std::uint8_t>& outBuf)
{
	if (mapKey.empty())
		return false;
	State& st = GetState();
	std::lock_guard<std::mutex> lck(st.ramMtx);
	if (st.ramMapKey != mapKey || !st.ramSmfReady || st.ramSmf.empty())
		return false;
	outBuf = std::move(st.ramSmf);
	st.ramSmfReady = false;
	return true;
}

bool TakePreloadedTiles(
	const std::string& mapKey,
	size_t expectedTilesBytes,
	size_t expectedTileMapCount,
	uint64_t expectedSmtHash,
	std::vector<char>& outTiles,
	std::vector<int>& outTileMap
)
{
	if (mapKey.empty())
		return false;
	State& st = GetState();
	std::lock_guard<std::mutex> lck(st.ramMtx);
	if (st.ramMapKey != mapKey || !st.ramTilesReady || st.ramTilesSmtHash != expectedSmtHash)
		return false;
	if (st.ramTiles.size() != expectedTilesBytes || st.ramTileMap.size() != expectedTileMapCount)
		return false;
	outTiles = std::move(st.ramTiles);
	outTileMap = std::move(st.ramTileMap);
	st.ramTilesReady = false;
	return true;
}

} // namespace LobbyPreloader
