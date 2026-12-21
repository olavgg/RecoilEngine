/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

/*-------------------------------------------------------------------------
 *
 * ShaderBinaryCache.h
 *	  On-disk cache for compiled OpenGL program binaries (RSBC).
 *
 * Used only when running the classic OpenGL backend with UseShaderCache
 * enabled. Each cached program binary is keyed by the GL driver's vendor,
 * renderer, version, and GLSL version strings so driver or GPU updates
 * automatically ignore stale binaries and trigger a clean recompile.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/Rendering/Shaders/ShaderBinaryCache.h
 *
 *-------------------------------------------------------------------------
 */

#ifndef SHADER_BINARY_CACHE_H
#define SHADER_BINARY_CACHE_H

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

#include "Rendering/GL/myGL.h"
#include "System/Config/ConfigHandler.h"
#include "System/FileSystem/DataDirLocater.h"
#include "System/FileSystem/FileSystem.h"
#include "System/Log/ILog.h"

namespace ShaderBinaryCache {

struct Key {
	uint64_t h1 = 0;
	uint64_t h2 = 0;
};

class Hasher {
public:
	Hasher() {
		// Seed with driver identity so driver/GPU upgrades automatically invalidate old binaries.
		const auto& fp = GetDriverFingerprint();
		UpdateBytes(fp.data(), fp.size());
	}

	void UpdateBytes(const void* data, size_t len) {
		const auto* p = static_cast<const uint8_t*>(data);
		for (size_t i = 0; i < len; ++i) {
			const uint64_t b = p[i];
			h1 ^= b;
			h1 *= 1099511628211ull;

			h2 = (h2 ^ (b + 0x9e3779b97f4a7c15ull)) * 0xbf58476d1ce4e5b9ull;
			h2 ^= (h2 >> 31);
		}
	}

	void UpdateU32(uint32_t v) {
		UpdateBytes(&v, sizeof(v));
	}

	void UpdateString(std::string_view s) {
		const uint64_t len = s.size();
		UpdateBytes(&len, sizeof(len));
		if (len > 0)
			UpdateBytes(s.data(), len);
	}

	Key Finalize() const {
		return Key{ h1, h2 };
	}

private:
	static const std::string& GetDriverFingerprint() {
		static const std::string fp = []() {
			std::string s = "RSBC_v1|";
#ifndef HEADLESS
			auto appendGLStr = [&s](GLenum e) {
				const auto* cs = reinterpret_cast<const char*>(glGetString(e));
				if (cs != nullptr)
					s.append(cs);
				s.push_back('|');
			};
			appendGLStr(GL_VENDOR);
			appendGLStr(GL_RENDERER);
			appendGLStr(GL_VERSION);
			appendGLStr(GL_SHADING_LANGUAGE_VERSION);
#endif
			return s;
		}();
		return fp;
	}

	uint64_t h1 = 14695981039346656037ull;
	uint64_t h2 = 0x517cc1b727220a95ull;
};

struct CacheFileHeader {
	uint32_t magic;
	uint32_t version;
	uint64_t key1;
	uint64_t key2;
	uint32_t binaryFormat;
	uint32_t binaryLength;
	uint64_t payloadHash;
};

static constexpr uint32_t CACHE_MAGIC = 0x43425352u; // "RSBC"
static constexpr uint32_t CACHE_VERSION = 3u;
static constexpr uint32_t MAX_BINARY_BYTES = 64u * 1024u * 1024u;
static constexpr uint64_t MAX_SHADER_CACHE_BYTES = 128ull * 1024ull * 1024ull;

inline uint64_t HashBytes64(const void* data, size_t len) {
	uint64_t h = 14695981039346656037ull;
	const auto* p = static_cast<const uint8_t*>(data);
	for (size_t i = 0; i < len; ++i) {
		h ^= p[i];
		h *= 1099511628211ull;
	}
	return h;
}

inline std::string UniqueTempPath(const std::string& finalPath) {
	static std::atomic<uint64_t> seq{ 0 };
#ifdef _WIN32
	const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
	const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
	return finalPath + ".tmp." + std::to_string(pid) + "." + std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
}

inline void EnforceBudget(const std::string& dir, const std::string& keepPath) {
	std::error_code ec;
	const std::filesystem::path root(dir);
	if (!std::filesystem::exists(root, ec))
		return;
	struct Entry {
		std::filesystem::path path;
		uint64_t bytes = 0;
		std::filesystem::file_time_type mtime{};
	};
	std::vector<Entry> entries;
	uint64_t totalBytes = 0;
	for (const auto& f : std::filesystem::directory_iterator(root, ec)) {
		if (!f.is_regular_file(ec))
			continue;
		if (f.path().extension() != ".bin")
			continue;
		const uint64_t sz = f.file_size(ec);
		if (ec)
			continue;
		auto mt = f.last_write_time(ec);
		if (ec)
			continue;
		totalBytes += sz;
		entries.push_back({ f.path(), sz, mt });
	}
	if (totalBytes <= MAX_SHADER_CACHE_BYTES)
		return;
	std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
		return a.mtime < b.mtime;
	});
	const std::filesystem::path keepFs(keepPath);
	for (const auto& e : entries) {
		if (totalBytes <= MAX_SHADER_CACHE_BYTES)
			break;
		if (e.path == keepFs)
			continue;
		std::error_code rmEc;
		if (std::filesystem::remove(e.path, rmEc) && !rmEc) {
			totalBytes = (totalBytes > e.bytes) ? (totalBytes - e.bytes) : 0;
		}
	}
}

inline bool IsSupported() {
#ifdef HEADLESS
	return false;
#else
	static const bool supported = []() {
		if (configHandler == nullptr || !configHandler->GetBool("UseShaderCache"))
			return false;
		if (!IS_GL_FUNCTION_AVAILABLE(glGetProgramBinary) || !IS_GL_FUNCTION_AVAILABLE(glProgramBinary))
			return false;
		GLint numFormats = 0;
		glGetIntegerv(GL_NUM_PROGRAM_BINARY_FORMATS, &numFormats);
		return numFormats > 0;
	}();
	return supported;
#endif
}

inline const std::string& GetCacheDir() {
	static const std::string dir = []() -> std::string {
		std::string writeDir = dataDirLocater.GetWriteDirPath();
		if (writeDir.empty())
			return {};
		if (writeDir.back() != '/' && writeDir.back() != '\\')
			writeDir.push_back('/');
		std::string cacheDir = writeDir + "cache/shaders/";
		if (!FileSystem::CreateDirectory(cacheDir))
			return {};
		return cacheDir;
	}();
	return dir;
}

inline std::string MakeCachePath(const char* prefix, const Key& key) {
	const std::string& dir = GetCacheDir();
	if (dir.empty())
		return {};
	char buf[64];
	std::snprintf(buf, sizeof(buf), "%s_%016llx%016llx.bin",
		prefix,
		static_cast<unsigned long long>(key.h1),
		static_cast<unsigned long long>(key.h2));
	return dir + buf;
}

inline void PrepareForBinaryRetrieval(GLuint prog) {
#ifndef HEADLESS
	if (IsSupported() && IS_GL_FUNCTION_AVAILABLE(glProgramParameteri)) {
		glProgramParameteri(prog, GL_PROGRAM_BINARY_RETRIEVABLE_HINT, GL_TRUE);
	}
#else
	(void)prog;
#endif
}

inline bool TryLoadBinary(GLuint prog, const char* prefix, const Key& key) {
#ifdef HEADLESS
	(void)prog;
	(void)prefix;
	(void)key;
	return false;
#else
	if (!IsSupported())
		return false;

	const std::string path = MakeCachePath(prefix, key);
	if (path.empty())
		return false;

	std::ifstream ifs(path, std::ios::binary);
	if (!ifs.is_open())
		return false;

	CacheFileHeader hdr{};
	ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
	if (!ifs || hdr.magic != CACHE_MAGIC || hdr.version != CACHE_VERSION
		|| hdr.key1 != key.h1 || hdr.key2 != key.h2
		|| hdr.binaryLength == 0 || hdr.binaryLength > MAX_BINARY_BYTES)
	{
		return false;
	}

	std::vector<uint8_t> binData(hdr.binaryLength);
	ifs.read(reinterpret_cast<char*>(binData.data()), hdr.binaryLength);
	if (!ifs || HashBytes64(binData.data(), binData.size()) != hdr.payloadHash)
		return false;

	// Clear any prior error before glProgramBinary
	while (glGetError() != GL_NO_ERROR) {}

	glProgramBinary(prog, static_cast<GLenum>(hdr.binaryFormat), binData.data(), static_cast<GLsizei>(hdr.binaryLength));
	const GLenum glErr = glGetError();
	if (glErr != GL_NO_ERROR)
		return false;

	GLint linkStatus = GL_FALSE;
	glGetProgramiv(prog, GL_LINK_STATUS, &linkStatus);
	return (linkStatus == GL_TRUE);
#endif
}

inline void SaveBinary(GLuint prog, const char* prefix, const Key& key) {
#ifdef HEADLESS
	(void)prog;
	(void)prefix;
	(void)key;
#else
	if (!IsSupported())
		return;

	GLint binLen = 0;
	glGetProgramiv(prog, GL_PROGRAM_BINARY_LENGTH, &binLen);
	if (binLen <= 0 || static_cast<uint32_t>(binLen) > MAX_BINARY_BYTES)
		return;

	std::vector<uint8_t> binData(static_cast<size_t>(binLen));
	GLsizei actualLen = 0;
	GLenum binFormat = 0;
	glGetProgramBinary(prog, binLen, &actualLen, &binFormat, binData.data());
	if (actualLen <= 0 || static_cast<uint32_t>(actualLen) > MAX_BINARY_BYTES)
		return;

	const std::string path = MakeCachePath(prefix, key);
	if (path.empty())
		return;

	const std::string tmpPath = UniqueTempPath(path);
	std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
	if (!ofs.is_open())
		return;

	CacheFileHeader hdr{};
	hdr.magic = CACHE_MAGIC;
	hdr.version = CACHE_VERSION;
	hdr.key1 = key.h1;
	hdr.key2 = key.h2;
	hdr.binaryFormat = static_cast<uint32_t>(binFormat);
	hdr.binaryLength = static_cast<uint32_t>(actualLen);
	hdr.payloadHash = HashBytes64(binData.data(), static_cast<size_t>(actualLen));

	ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
	ofs.write(reinterpret_cast<const char*>(binData.data()), actualLen);
	ofs.close();

	if (ofs.good()) {
		std::error_code ec;
		std::filesystem::rename(tmpPath, path, ec);
		if (!ec) {
			EnforceBudget(GetCacheDir(), path);
		} else {
			std::error_code rmEc;
			std::filesystem::remove(tmpPath, rmEc);
		}
	} else {
		std::error_code rmEc;
		std::filesystem::remove(tmpPath, rmEc);
	}
#endif
}

} // namespace ShaderBinaryCache

#endif // SHADER_BINARY_CACHE_H
