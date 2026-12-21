/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "PoolArchive.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sstream>
#include <string>
#include <cassert>
#include <cstring>
#include <iostream>
#include <format>

#include "System/FileSystem/DataDirsAccess.h"
#include "System/FileSystem/FileSystem.h"
#include "System/Threading/SpringThreading.h"
#include "System/Threading/ThreadPool.h"
#include "System/Misc/SpringTime.h"
#include "System/Exceptions.h"
#include "System/StringUtil.h"
#include "System/Log/ILog.h"

namespace {

std::atomic<bool> s_poolFastCacheEnabled{ false };

// Self-contained RFC 1321 MD5 used to verify pool_fast cache entries against the .sdp digest.
std::array<uint8_t, 16> ComputeMD5(const uint8_t* data, size_t len)
{
	static constexpr uint32_t k[64] = {
		0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
		0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu, 0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
		0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
		0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
		0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu, 0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
		0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
		0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
		0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u, 0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u
	};
	static constexpr uint32_t r[64] = {
		7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
		5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
		4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
		6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21
	};

	uint32_t h0 = 0x67452301u;
	uint32_t h1 = 0xefcdab89u;
	uint32_t h2 = 0x98badcfeu;
	uint32_t h3 = 0x10325476u;

	auto processBlock = [&](const uint8_t block[64]) {
		uint32_t w[16];
		for (int i = 0; i < 16; ++i) {
			w[i] = static_cast<uint32_t>(block[i * 4 + 0])
			     | (static_cast<uint32_t>(block[i * 4 + 1]) << 8)
			     | (static_cast<uint32_t>(block[i * 4 + 2]) << 16)
			     | (static_cast<uint32_t>(block[i * 4 + 3]) << 24);
		}
		uint32_t a = h0, b = h1, c = h2, d = h3;
		for (int i = 0; i < 64; ++i) {
			uint32_t f = 0;
			int g = 0;
			if (i < 16) {
				f = (b & c) | ((~b) & d);
				g = i;
			} else if (i < 32) {
				f = (d & b) | ((~d) & c);
				g = (5 * i + 1) & 15;
			} else if (i < 48) {
				f = b ^ c ^ d;
				g = (3 * i + 5) & 15;
			} else {
				f = c ^ (b | (~d));
				g = (7 * i) & 15;
			}
			const uint32_t tmp = d;
			d = c;
			c = b;
			const uint32_t x = a + f + k[i] + w[g];
			b = b + ((x << r[i]) | (x >> (32 - r[i])));
			a = tmp;
		}
		h0 += a;
		h1 += b;
		h2 += c;
		h3 += d;
	};

	size_t offset = 0;
	while (offset + 64u <= len) {
		processBlock(data + offset);
		offset += 64u;
	}

	uint8_t tail[128] = {};
	const size_t rem = len - offset;
	if (rem > 0)
		std::memcpy(tail, data + offset, rem);
	tail[rem] = 0x80u;
	const size_t paddedLen = (rem < 56u) ? 64u : 128u;
	const uint64_t bitLen = static_cast<uint64_t>(len) * 8ull;
	for (int i = 0; i < 8; ++i)
		tail[paddedLen - 8u + i] = static_cast<uint8_t>((bitLen >> (8 * i)) & 0xffu);
	processBlock(tail);
	if (paddedLen == 128u)
		processBlock(tail + 64);

	std::array<uint8_t, 16> out{};
	const uint32_t hs[4] = { h0, h1, h2, h3 };
	for (int i = 0; i < 4; ++i) {
		out[i * 4 + 0] = static_cast<uint8_t>((hs[i] >>  0) & 0xffu);
		out[i * 4 + 1] = static_cast<uint8_t>((hs[i] >>  8) & 0xffu);
		out[i * 4 + 2] = static_cast<uint8_t>((hs[i] >> 16) & 0xffu);
		out[i * 4 + 3] = static_cast<uint8_t>((hs[i] >> 24) & 0xffu);
	}
	return out;
}

} // namespace


CPoolArchiveFactory::CPoolArchiveFactory(): IArchiveFactory("sdp")
{
}

IArchive* CPoolArchiveFactory::DoCreateArchive(const std::string& filePath) const
{
	return new CPoolArchive(filePath);
}



static uint32_t parse_uint32(uint8_t c[4])
{
	uint32_t i = 0;
	i = c[0] << 24 | i;
	i = c[1] << 16 | i;
	i = c[2] <<  8 | i;
	i = c[3] <<  0 | i;
	return i;
}

static bool gz_really_read(gzFile file, voidp buf, uint32_t len)
{
	return (gzread(file, reinterpret_cast<char*>(buf), len) == len);
}

CPoolArchive::CPoolArchive(const std::string& name)
	: CBufferedArchive(name)
{
	{
		auto isOnSpinningDisk = FileSystem::IsPathOnSpinningDisk(CPoolArchive::GetPoolRootDirectory(archiveFile));
		// each file is one gzip instance, can MT
		parallelAccessNum = isOnSpinningDisk ? GetSpinningDiskParallelAccessNum() : ThreadPool::GetNumThreads();
	}

	char c_name[255];
	uint8_t c_md5sum[16];
	uint8_t c_crc32[4];
	uint8_t c_size[4];
	uint8_t length;

	gzFile in = gzopen(name.c_str(), "rb");

	if (in == nullptr)
		throw content_error("[" + std::string(__func__) + "] could not open " + name);

	files.reserve(1024);
	stats.reserve(1024);

	// get pool dir from .sdp absolute path
	poolRootDir = GetPoolRootDirectory(name);

	while (gz_really_read(in, &length, 1)) {
		if (!gz_really_read(in, &c_name, length)) break;
		if (!gz_really_read(in, &c_md5sum, 16)) break;
		if (!gz_really_read(in, &c_crc32, 4)) break;
		if (!gz_really_read(in, &c_size, 4)) break;

		FileData& f = files.emplace_back();
		FileStat& s = stats.emplace_back();

		f.name = std::string(c_name, length);

		std::memcpy(&f.md5sum, &c_md5sum, sizeof(f.md5sum));
		std::memset(&f.shasum, 0, sizeof(f.shasum));

		f.crc32 = parse_uint32(c_crc32);
		f.size = parse_uint32(c_size);
		f.modTime = 0; // it's expensive and wasteful to set it here, set in FileInfo() instead

		s.fileIndx = files.size() - 1;
		s.readTime = 0;

		lcNameIndex[f.name] = s.fileIndx;
	}

	isOpen = gzeof(in);
	gzclose(in);
}

CPoolArchive::~CPoolArchive()
{
	const std::string& archiveFile = GetArchiveFile();
	const std::pair<uint64_t, uint64_t>& sums = GetSums();

	const unsigned long numZipFiles = files.size();
	const unsigned long sumInflSize = sums.first / 1024;
	const unsigned long sumReadTime = sums.second / (1000 * 1000);

	LOG_L(L_INFO, "[%s] archiveFile=\"%s\" numZipFiles=%lu sumInflSize=%lukb sumReadTime=%lums", __func__, archiveFile.c_str(), numZipFiles, sumInflSize, sumReadTime);

	std::partial_sort(stats.begin(), stats.begin() + std::min(stats.size(), size_t(10)), stats.end());

	// show top-10 worst access times
	for (size_t n = 0; n < std::min(stats.size(), size_t(10)); n++) {
		const FileStat& s = stats[n];
		const FileData& f = files[s.fileIndx];

		const unsigned long indx = s.fileIndx;
		const unsigned long time = s.readTime / (1000 * 1000);

		LOG_L(L_INFO, "\tfile=\"%s\" indx=%lu inflSize=%ukb readTime=%lums", f.name.c_str(), indx, f.size / 1024, time);
	}
}

const std::string& CPoolArchive::FileName(uint32_t fid) const
{
	assert(IsFileId(fid));
	return files[fid].name;
}

int32_t CPoolArchive::FileSize(uint32_t fid) const
{
	assert(IsFileId(fid));
	return files[fid].size;
}

IArchive::SFileInfo CPoolArchive::FileInfo(uint32_t fid) const
{
	assert(IsFileId(fid));
	auto& file = files[fid];

	if (file.modTime == 0) {
		auto scopedSemAcq = AcquireSemaphoreScoped();
		file.modTime = FileSystem::GetFileModificationTime(GetPoolFilePath(poolRootDir, file.md5sum)); // file.modTime is mutable
	}

	return IArchive::SFileInfo{
		.fileName = file.name,
		.specialFileName = GetPoolFileName(file.md5sum),
		.size = static_cast<int32_t>(file.size),
		.modTime = file.modTime
	};
}

bool CPoolArchive::CalcHash(uint32_t fid, sha512::raw_digest& hash, std::vector<std::uint8_t>& fb)
{
	assert(IsFileId(fid));

	FileData& fd = files[fid];

	{
		std::lock_guard<spring::mutex> lck(hashMutex);
		if (fd.shasum != sha512::NULL_RAW_DIGEST) {
			hash = fd.shasum;
			return true;
		}
	}

	if (ReadFileInternal(fid, fb, false) != 1)
		return false;

	sha512::raw_digest computed{};
	sha512::calc_digest(fb.data(), fb.size(), computed.data());

	{
		std::lock_guard<spring::mutex> lck(hashMutex);
		fd.shasum = computed;
		hash = fd.shasum;
	}

	return (hash != sha512::NULL_RAW_DIGEST);
}

std::string CPoolArchive::GetMd5Hex(const std::array<uint8_t, 16>& md5Sum)
{
	static constexpr const char table[] = "0123456789abcdef";
	char c_hex[32];

	for (int i = 0; i < 16; ++i) {
		c_hex[2 * i    ] = table[(md5Sum[i] >> 4) & 0xF];
		c_hex[2 * i + 1] = table[(md5Sum[i]     ) & 0xF];
	}

	return std::string(c_hex, 32);
}

std::string CPoolArchive::GetPoolRootDirectory(const std::string& sdpName)
{
	// get pool dir from .sdp absolute path
	assert(FileSystem::IsAbsolutePath(sdpName));
	std::string poolRootDir = FileSystem::GetParent(FileSystem::GetDirectory(sdpName));
	assert(!poolRootDir.empty());

	return poolRootDir;
}

std::string CPoolArchive::GetPoolFileName(const std::array<uint8_t, 16>& md5Sum)
{
	const std::string hex = GetMd5Hex(md5Sum);
	return std::format("{}/{}.gz", hex.substr(0, 2), hex.substr(2, 30));
}

std::string CPoolArchive::GetPoolFilePath(const std::string& poolRootDir, const std::string& poolFile)
{
	return FileSystem::Concatenate({ poolRootDir.c_str(), "pool", poolFile.c_str() });
}

std::string CPoolArchive::GetPoolFilePath(const std::string& poolRootDir, const std::array<uint8_t, 16>& md5Sum)
{
	return GetPoolFilePath(poolRootDir, GetPoolFileName(md5Sum));
}

void CPoolArchive::SetFastCacheEnabled(bool enabled)
{
	s_poolFastCacheEnabled.store(enabled, std::memory_order_release);
}

bool CPoolArchive::IsFastCacheEnabled()
{
	return s_poolFastCacheEnabled.load(std::memory_order_acquire);
}

static void EnforcePoolFastCacheBudget(const std::filesystem::path& cacheDir, uint64_t maxBytes)
{
	std::error_code ec;
	if (!std::filesystem::exists(cacheDir, ec))
		return;

	struct Entry {
		std::filesystem::path path;
		uint64_t bytes = 0;
		std::filesystem::file_time_type mtime{};
	};

	std::vector<Entry> entries;
	uint64_t totalBytes = 0;

	const auto nowTime = std::filesystem::file_time_type::clock::now();
	for (const auto& f : std::filesystem::directory_iterator(cacheDir, ec)) {
		if (!f.is_regular_file(ec))
			continue;
		const std::string fname = f.path().filename().string();
		if (fname.find(".tmp.") != std::string::npos) {
			const auto mtime = f.last_write_time(ec);
			if (!ec && (nowTime - mtime) > std::chrono::hours(1))
				std::filesystem::remove(f.path(), ec);
			continue;
		}
		if (f.path().extension() != ".raw")
			continue;
		const uint64_t sz = f.file_size(ec);
		if (ec)
			continue;
		entries.push_back({ f.path(), sz, f.last_write_time(ec) });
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
		std::filesystem::remove(e.path, ec);
		if (!ec)
			totalBytes = (totalBytes > e.bytes) ? (totalBytes - e.bytes) : 0;
	}
}

int CPoolArchive::GetFileImpl(uint32_t fid, std::vector<std::uint8_t>& buffer)
{
	return ReadFileInternal(fid, buffer, true);
}

int CPoolArchive::ReadFileInternal(uint32_t fid, std::vector<std::uint8_t>& buffer, bool allowCache)
{
	assert(IsFileId(fid));

	auto& f = files[fid];
	auto& s = stats[fid];

	const spring_time startTime = spring_now();

	static constexpr uint32_t SMALL_CACHE_MAX_FILE_BYTES = 256u * 1024u;
	static constexpr size_t   SMALL_CACHE_MAX_TOTAL_BYTES = 32u * 1024u * 1024u;
	static constexpr uint32_t LARGE_DISK_CACHE_MIN_BYTES = 4u * 1024u * 1024u;
	static constexpr uint32_t LARGE_DISK_CACHE_MAX_FILE_BYTES = 256u * 1024u * 1024u;
	static constexpr uint64_t LARGE_DISK_CACHE_MAX_TOTAL_BYTES = 1024ull * 1024ull * 1024ull;

	uint32_t readCount = 0;
	if (allowCache && f.size <= SMALL_CACHE_MAX_FILE_BYTES) {
		std::lock_guard<spring::mutex> lck(smallCacheMutex);
		readCount = ++s.readCount;
		const auto it = smallFileCache.find(fid);
		if (it != smallFileCache.end()) {
			buffer = it->second;
			s.readTime = (spring_now() - startTime).toNanoSecsi();
			return 1;
		}
	}

	std::string fastCachePath;
	std::string fastCacheDir;
	const bool useLargeDiskCache = (allowCache && IsFastCacheEnabled() && f.size >= LARGE_DISK_CACHE_MIN_BYTES && f.size <= LARGE_DISK_CACHE_MAX_FILE_BYTES && !poolRootDir.empty());
	if (useLargeDiskCache) {
		fastCacheDir = FileSystem::Concatenate({ poolRootDir.c_str(), "cache", "pool_fast" });
		fastCachePath = FileSystem::Concatenate({ fastCacheDir.c_str(), (GetMd5Hex(f.md5sum) + ".raw").c_str() });

		std::error_code ec;
		if (std::filesystem::is_regular_file(fastCachePath, ec) && !ec) {
			const uint64_t cachedSize = std::filesystem::file_size(fastCachePath, ec);
			if (!ec && cachedSize == f.size) {
				std::ifstream ifs(fastCachePath, std::ios::binary);
				if (ifs.is_open()) {
					buffer.resize(f.size);
					if (f.size == 0 || ifs.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(f.size))) {
						const uint32_t gotCrc = (f.size == 0)
							? 0u
							: static_cast<uint32_t>(crc32(0L, buffer.data(), static_cast<uInt>(buffer.size())));
						if (gotCrc == f.crc32 && ComputeMD5(buffer.data(), buffer.size()) == f.md5sum) {
							s.readTime = (spring_now() - startTime).toNanoSecsi();
							return 1;
						}
						ifs.close();
						std::filesystem::remove(fastCachePath, ec);
					}
				}
			}
		}
	}

	const auto path = GetPoolFilePath(poolRootDir, f.md5sum);

	buffer.clear();
	buffer.resize(f.size);

	const auto GzRead = [&f, &path, &buffer](bool report) -> int {
		gzFile in = gzopen(path.c_str(), "rb");

		if (in == nullptr)
			return -1;

		const unsigned gzBufSize = std::clamp<unsigned>(f.size, 16u * 1024u, 256u * 1024u);
		gzbuffer(in, gzBufSize);

		const int bytesRead = (buffer.empty()) ? 0 : gzread(in, reinterpret_cast<char*>(buffer.data()), buffer.size());

		if (bytesRead < 0 && report) {
			int errnum;
			const char* errgz = gzerror(in, &errnum);
			const char* errsys = std::strerror(errnum);

			LOG_L(L_ERROR, "[PoolArchive::%s] could not read file GZIP reason: \"%s\", SYSTEM reason: \"%s\" (bytesRead=%d fileSize=%u)", __func__, errgz, errsys, bytesRead, f.size);
		}

		gzclose(in);

		return bytesRead;
	};

	int bytesRead = Z_ERRNO;
	static constexpr int readRetries = 1000;

	//Try to workaround occasional crashes
	// (bytesRead=-1 fileSize=XXXX)
	int readTry;
	for (readTry = 0; readTry < readRetries; ++readTry) {
		bytesRead = GzRead(readTry == 0);
		if (bytesRead == buffer.size())
			break;

		std::this_thread::yield();
		std::this_thread::sleep_for(std::chrono::microseconds(100));
	}

	s.readTime = (spring_now() - startTime).toNanoSecsi();

	if (bytesRead != buffer.size()) {
		LOG_L(L_ERROR, "[PoolArchive::%s] failed to read file \"%s\" after %d tries", __func__, path.c_str(), readRetries);
		buffer.clear();
		return 0;
	}
	if (readTry > 0) {
		LOG_L(L_WARNING, "[PoolArchive::%s] could read file \"%s\" only after %d tries", __func__, path.c_str(), readTry);
	}

	if (useLargeDiskCache) {
		std::error_code ec;
		if (std::filesystem::create_directories(fastCacheDir, ec) || !ec) {
			static std::atomic<uint64_t> tmpSeq{ 0 };
			const std::string tmpPath = fastCachePath + ".tmp." + std::to_string(tmpSeq.fetch_add(1, std::memory_order_relaxed));
			std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
			if (ofs.is_open()) {
				ofs.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
				ofs.close();
				if (ofs.good()) {
					std::filesystem::rename(tmpPath, fastCachePath, ec);
					if (ec)
						std::filesystem::remove(tmpPath, ec);
					else
						EnforcePoolFastCacheBudget(fastCacheDir, LARGE_DISK_CACHE_MAX_TOTAL_BYTES);
				} else {
					std::filesystem::remove(tmpPath, ec);
				}
			}
		}
	} else if (allowCache && f.size <= SMALL_CACHE_MAX_FILE_BYTES && readCount >= 2) {
		std::lock_guard<spring::mutex> lck(smallCacheMutex);
		if (smallCacheBytes + buffer.size() <= SMALL_CACHE_MAX_TOTAL_BYTES && smallFileCache.find(fid) == smallFileCache.end()) {
			smallCacheBytes += buffer.size();
			smallFileCache.emplace(fid, buffer);
		}
	}

	return 1;
}
