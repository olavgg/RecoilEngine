/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

/*-------------------------------------------------------------------------
 *
 * LuaBytecodeCache.h
 *	  Persistent on-disk cache of compiled Lua 5.1 bytecode chunks.
 *
 * Parsing and compiling hundreds of Lua widgets and gadgets on every match
 * load takes noticeable startup time. This cache hashes each Lua source
 * chunk together with its chunk name and stores the compiled bytecode in a
 * single binary bundle file ("RLBC") on disk.
 *
 * On subsequent launches, chunks matching the exact source hash, length,
 * and Lua VM header are loaded straight from bytecode. Any mismatch, file
 * truncation, or Lua version change cleanly falls back to normal parsing.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/Lua/LuaBytecodeCache.h
 *
 *-------------------------------------------------------------------------
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "Game/GameVersion.h"
#include "lib/lua/include/lua.h"
#include "lib/lua/include/lauxlib.h"
#include "lib/lua/include/lua_privileges.h"
#include "System/Sync/SHA512.hpp"
#include "System/Threading/SpringThreading.h"
#include "System/UnorderedMap.hpp"

namespace LuaBytecodeCache {

struct CacheKey {
	sha512::raw_digest digest;
	uint32_t srcLen;
	uint32_t nameLen;

	bool operator==(const CacheKey& o) const {
		return srcLen == o.srcLen && nameLen == o.nameLen && digest == o.digest;
	}
};

struct CacheKeyHash {
	size_t operator()(const CacheKey& k) const noexcept {
		uint64_t h1 = 0, h2 = 0;
		std::memcpy(&h1, k.digest.data(), sizeof(h1));
		std::memcpy(&h2, k.digest.data() + sizeof(h1), sizeof(h2));
		return static_cast<size_t>(h1 ^ (h2 * 0x9e3779b97f4a7c15ull) ^ (static_cast<uint64_t>(k.srcLen) << 32) ^ k.nameLen);
	}
};

struct BundleHeader {
	uint32_t magic;
	uint32_t version;
	uint8_t  luaHeader[12];
	uint32_t numEntries;
	uint32_t reserved;
	char     engineVersion[64];
	sha512::raw_digest payloadDigest;
};

static constexpr uint32_t BUNDLE_MAGIC = 0x43424c52u; // "RLBC"
static constexpr uint32_t BUNDLE_VERSION = 3u;
static constexpr size_t   MIN_SOURCE_BYTES = 256u;
static constexpr size_t   MAX_SINGLE_BYTECODE_BYTES = 4u * 1024u * 1024u;
static constexpr size_t   MAX_TOTAL_BYTECODE_BYTES = 64u * 1024u * 1024u;
static constexpr size_t   MAX_ENTRIES = 8192u;

struct State {
	spring::mutex mtx;
	spring::unordered_map<CacheKey, std::shared_ptr<const std::vector<char>>, CacheKeyHash> entries;
	size_t totalBytes = 0;
	uint8_t luaHeader[12] = {};
	bool hasLuaHeader = false;
	bool initialized = false;
	bool enabled = false;
	bool dirty = false;
	bool fileExistsOnDisk = false;
	uint32_t newEntriesSinceFlush = 0;
	std::string bundlePath;
	std::atomic<uint64_t> hits{ 0 };
	std::atomic<uint64_t> misses{ 0 };
};

inline State& GetState() {
	static State s;
	return s;
}

inline CacheKey ComputeKey(const char* src, size_t srcLen, const char* chunkname) {
	const size_t nameLen = (chunkname != nullptr) ? std::strlen(chunkname) : 0u;
	const uint64_t nameLen64 = static_cast<uint64_t>(nameLen);
	const uint64_t srcLen64 = static_cast<uint64_t>(srcLen);

	std::vector<uint8_t> msg;
	msg.resize(sizeof(nameLen64) + nameLen + sizeof(srcLen64) + srcLen);
	size_t off = 0;
	std::memcpy(msg.data() + off, &nameLen64, sizeof(nameLen64));
	off += sizeof(nameLen64);
	if (nameLen > 0) {
		std::memcpy(msg.data() + off, chunkname, nameLen);
		off += nameLen;
	}
	std::memcpy(msg.data() + off, &srcLen64, sizeof(srcLen64));
	off += sizeof(srcLen64);
	if (srcLen > 0)
		std::memcpy(msg.data() + off, src, srcLen);

	CacheKey key{};
	sha512::calc_digest(msg, key.digest);
	key.srcLen = static_cast<uint32_t>(srcLen);
	key.nameLen = static_cast<uint32_t>(nameLen);
	return key;
}

inline int DumpWriter(lua_State*, const void* p, size_t sz, void* ud) {
	auto* out = static_cast<std::vector<char>*>(ud);
	if (out->size() + sz > MAX_SINGLE_BYTECODE_BYTES)
		return 1;
	const char* cp = static_cast<const char*>(p);
	out->insert(out->end(), cp, cp + sz);
	return 0;
}

inline sha512::raw_digest HashPayloadSha512(const uint8_t* data, size_t len) {
	sha512::raw_digest digest{};
	sha512::calc_digest(data, len, digest.data());
	return digest;
}

inline std::string GetEngineVersionTag() {
	return SpringVersion::GetFull();
}

inline void Init(const std::string& writeDir, bool enableCache) {
	State& st = GetState();
	std::lock_guard<spring::mutex> lck(st.mtx);

	st.enabled = enableCache;
	if (!enableCache || writeDir.empty())
		return;

	std::string root = writeDir;
	if (!root.empty() && root.back() != '/' && root.back() != '\\')
		root.push_back('/');

	const std::string newBundlePath = root + "cache/luabc/bundle_v3.bin";
	if (st.initialized && st.bundlePath == newBundlePath)
		return;

	st.bundlePath = newBundlePath;
	st.initialized = true;
	st.entries.clear();
	st.totalBytes = 0;
	st.hasLuaHeader = false;
	st.dirty = false;
	st.fileExistsOnDisk = false;
	st.newEntriesSinceFlush = 0;

	std::ifstream ifs(st.bundlePath, std::ios::binary | std::ios::ate);
	if (!ifs.is_open())
		return;
	st.fileExistsOnDisk = true;

	const std::streamoff totalFileSize = ifs.tellg();
	if (totalFileSize < static_cast<std::streamoff>(sizeof(BundleHeader))
		|| static_cast<uint64_t>(totalFileSize) > MAX_TOTAL_BYTECODE_BYTES + sizeof(BundleHeader) + MAX_ENTRIES * (sizeof(CacheKey) + sizeof(uint32_t)))
		return;
	ifs.seekg(0, std::ios::beg);

	BundleHeader hdr{};
	ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
	if (!ifs || hdr.magic != BUNDLE_MAGIC || hdr.version != BUNDLE_VERSION || hdr.numEntries > MAX_ENTRIES)
		return;

	if (std::memcmp(hdr.luaHeader, LUA_SIGNATURE, 4) != 0)
		return;

	const std::string curVer = GetEngineVersionTag();
	char expectedVer[sizeof(hdr.engineVersion)] = {};
	std::strncpy(expectedVer, curVer.c_str(), sizeof(expectedVer) - 1);
	if (std::memcmp(hdr.engineVersion, expectedVer, sizeof(expectedVer)) != 0)
		return;

	const size_t payloadBytes = static_cast<size_t>(totalFileSize) - sizeof(BundleHeader);
	std::vector<uint8_t> payload(payloadBytes);
	if (payloadBytes > 0) {
		ifs.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payloadBytes));
		if (!ifs)
			return;
	}
	if (HashPayloadSha512(payload.data(), payload.size()) != hdr.payloadDigest)
		return;

	std::memcpy(st.luaHeader, hdr.luaHeader, sizeof(st.luaHeader));
	st.hasLuaHeader = true;
	st.entries.reserve(hdr.numEntries);

	size_t off = 0;
	for (uint32_t i = 0; i < hdr.numEntries; ++i) {
		if (off + sizeof(CacheKey) + sizeof(uint32_t) > payload.size())
			break;
		CacheKey key{};
		uint32_t bcSize = 0;
		std::memcpy(&key, payload.data() + off, sizeof(key));
		off += sizeof(key);
		std::memcpy(&bcSize, payload.data() + off, sizeof(bcSize));
		off += sizeof(bcSize);
		if (bcSize < 12 || bcSize > MAX_SINGLE_BYTECODE_BYTES || off + bcSize > payload.size())
			break;
		if (st.totalBytes + bcSize > MAX_TOTAL_BYTECODE_BYTES)
			break;

		auto bc = std::make_shared<std::vector<char>>(bcSize);
		std::memcpy(bc->data(), payload.data() + off, bcSize);
		off += bcSize;

		st.totalBytes += bcSize;
		st.entries.emplace(key, std::move(bc));
	}
}

inline void Flush() {
	State& st = GetState();
	std::lock_guard<spring::mutex> lck(st.mtx);

	if (!st.enabled || !st.dirty || !st.hasLuaHeader || st.bundlePath.empty() || st.entries.empty())
		return;
	// Avoid rewriting the entire bundle on warm loads when only 1-2 dynamic snippets were generated
	if (st.fileExistsOnDisk && st.newEntriesSinceFlush < 16)
		return;

	std::error_code ec;
	const std::filesystem::path p(st.bundlePath);
	std::filesystem::create_directories(p.parent_path(), ec);
	if (ec)
		return;

	static std::atomic<uint64_t> tmpSeq{ 0 };
#ifdef _WIN32
	const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
	const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
	const std::string tmpPath = st.bundlePath + ".tmp." + std::to_string(pid) + "." + std::to_string(tmpSeq.fetch_add(1, std::memory_order_relaxed));

	std::vector<uint8_t> payload;
	payload.reserve(st.totalBytes + st.entries.size() * (sizeof(CacheKey) + sizeof(uint32_t)));
	uint32_t validCount = 0;
	for (const auto& [key, bcPtr] : st.entries) {
		if (!bcPtr)
			continue;
		const uint32_t bcSize = static_cast<uint32_t>(bcPtr->size());
		const size_t pos = payload.size();
		payload.resize(pos + sizeof(key) + sizeof(bcSize) + bcSize);
		std::memcpy(payload.data() + pos, &key, sizeof(key));
		std::memcpy(payload.data() + pos + sizeof(key), &bcSize, sizeof(bcSize));
		std::memcpy(payload.data() + pos + sizeof(key) + sizeof(bcSize), bcPtr->data(), bcSize);
		++validCount;
	}

	std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
	if (!ofs.is_open())
		return;

	BundleHeader hdr{};
	hdr.magic = BUNDLE_MAGIC;
	hdr.version = BUNDLE_VERSION;
	std::memcpy(hdr.luaHeader, st.luaHeader, sizeof(hdr.luaHeader));
	hdr.numEntries = validCount;
	hdr.reserved = 0;
	const std::string curVer = GetEngineVersionTag();
	std::strncpy(hdr.engineVersion, curVer.c_str(), sizeof(hdr.engineVersion) - 1);
	hdr.payloadDigest = HashPayloadSha512(payload.data(), payload.size());

	ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
	if (!payload.empty())
		ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
	ofs.close();

	if (ofs.good()) {
		std::filesystem::rename(tmpPath, st.bundlePath, ec);
		if (!ec) {
			st.dirty = false;
			st.fileExistsOnDisk = true;
			st.newEntriesSinceFlush = 0;
		} else {
			std::filesystem::remove(tmpPath, ec);
		}
	} else {
		std::filesystem::remove(tmpPath, ec);
	}
}

inline int LoadBufferCached(
	lua_State* L,
	const char* buff,
	size_t size,
	const char* chunkname,
	int allowBinaryInput = 0
) {
	// Never intercept binary inputs or tiny snippets
	if (buff == nullptr || size < MIN_SOURCE_BYTES || buff[0] == LUA_SIGNATURE[0]) {
		return allowBinaryInput
			? luaL_loadbuffer_privileged(L, buff, size, chunkname, allowBinaryInput)
			: luaL_loadbuffer(L, buff, size, chunkname);
	}

	State& st = GetState();
	if (!st.enabled) {
		return allowBinaryInput
			? luaL_loadbuffer_privileged(L, buff, size, chunkname, allowBinaryInput)
			: luaL_loadbuffer(L, buff, size, chunkname);
	}

	const CacheKey key = ComputeKey(buff, size, chunkname);

	std::shared_ptr<const std::vector<char>> cachedPtr;
	{
		std::lock_guard<spring::mutex> lck(st.mtx);
		const auto it = st.entries.find(key);
		if (it != st.entries.end())
			cachedPtr = it->second;
	}

	if (cachedPtr && !cachedPtr->empty()) {
		if (luaL_loadbuffer_privileged(L, cachedPtr->data(), cachedPtr->size(), chunkname, 1) == 0) {
			st.hits.fetch_add(1, std::memory_order_relaxed);
			return 0;
		}
		// Corrupt or incompatible bytecode entry: pop error, evict, fall through to source parse
		lua_pop(L, 1);
		std::lock_guard<spring::mutex> lck(st.mtx);
		const auto it = st.entries.find(key);
		if (it != st.entries.end()) {
			const size_t sz = it->second ? it->second->size() : 0;
			st.totalBytes = (st.totalBytes > sz) ? (st.totalBytes - sz) : 0;
			st.entries.erase(it);
			st.dirty = true;
		}
	}

	const int err = allowBinaryInput
		? luaL_loadbuffer_privileged(L, buff, size, chunkname, allowBinaryInput)
		: luaL_loadbuffer(L, buff, size, chunkname);
	if (err != 0)
		return err;

	st.misses.fetch_add(1, std::memory_order_relaxed);

	auto dumped = std::make_shared<std::vector<char>>();
	dumped->reserve(size / 2 + 256);
	if ((lua_dump)(L, DumpWriter, dumped.get()) == 0 && dumped->size() >= 12 && std::memcmp(dumped->data(), LUA_SIGNATURE, 4) == 0) {
		std::lock_guard<spring::mutex> lck(st.mtx);
		if (!st.hasLuaHeader) {
			std::memcpy(st.luaHeader, dumped->data(), sizeof(st.luaHeader));
			st.hasLuaHeader = true;
		}
		if (std::memcmp(st.luaHeader, dumped->data(), sizeof(st.luaHeader)) == 0
			&& st.entries.size() < MAX_ENTRIES
			&& st.totalBytes + dumped->size() <= MAX_TOTAL_BYTECODE_BYTES
			&& st.entries.find(key) == st.entries.end())
		{
			st.totalBytes += dumped->size();
			st.entries.emplace(key, std::move(dumped));
			st.dirty = true;
			++st.newEntriesSinceFlush;
		}
	}

	return 0;
}

} // namespace LuaBytecodeCache
