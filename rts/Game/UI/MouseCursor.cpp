/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */


#include <array>
#include <bit>
#include <cstring>

#include "CommandColors.h"
#include "Rendering/GlobalRendering.h"
#include "Rendering/GL/myGL.h"
#include "Rendering/GL/RenderBuffers.h"
#include "Rendering/Textures/AtlasCache.h"
#include "Rendering/Textures/Bitmap.h"
#include "MouseCursor.h"
#include "HwMouseCursor.h"
#include "System/Log/ILog.h"
#include "System/SpringMath.h"
#include "System/SafeUtil.h"
#include "System/StringUtil.h"
#include "System/UnorderedMap.hpp"
#include "System/FileSystem/FileHandler.h"
#include "System/FileSystem/FileSystem.h"
#include "System/FileSystem/SimpleParser.h"
#include "System/Threading/ThreadPool.h"

#include "System/Misc/TracyDefs.h"

void CMouseCursor::RecalcFrameTimingsAndExtents()
{
	animPeriod = 0.0f;
	animTime = 0.0f;
	currentFrame = 0;
	xmaxsize = 0;
	ymaxsize = 0;
	xofs = 0;
	yofs = 0;

	for (FrameData& frame : frames) {
		frame.startTime = animPeriod;
		frame.endTime = (animPeriod += frame.length);

		xmaxsize = std::max(images[frame.imageIdx].xOrigSize, xmaxsize);
		ymaxsize = std::max(images[frame.imageIdx].yOrigSize, ymaxsize);
	}

	if (hotSpot == Center) {
		xofs = xmaxsize / 2;
		yofs = ymaxsize / 2;
	}
}

CMouseCursor::CMouseCursor(const std::string& name_, HotSpot hs)
	: name(name_)
	, hotSpot(hs)
{
	frames.reserve(8);
	images.reserve(8);

	Build(name);
	RecalcFrameTimingsAndExtents();
}

CMouseCursor::~CMouseCursor()
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (hwCursor != nullptr) {
		hwCursor->Kill();
		IHardwareCursor::Free(hwCursor);
	}

	for (const auto& image: images) {
		if (image.texture != 0)
			glDeleteTextures(1, &image.texture);
	}
}


CMouseCursor& CMouseCursor::operator = (CMouseCursor&& mc) noexcept {
	name = std::move(mc.name);
	images = std::move(mc.images);
	frames = std::move(mc.frames);

	if (mc.hwCursor != nullptr) {
		memcpy(hwCursorMem, mc.hwCursorMem, sizeof(hwCursorMem));
		memset(mc.hwCursorMem, 0, sizeof(hwCursorMem));

		hwCursor = reinterpret_cast<IHardwareCursor*>(hwCursorMem);
		mc.hwCursor = nullptr;
	}

	hotSpot = mc.hotSpot;

	animTime = mc.animTime;
	animPeriod = mc.animPeriod;
	currentFrame = mc.currentFrame;

	xmaxsize = mc.xmaxsize;
	ymaxsize = mc.ymaxsize;

	xofs = mc.xofs;
	yofs = mc.yofs;

	hwValid = mc.hwValid;
	lazyCachePath = std::move(mc.lazyCachePath);
	lazyHwPending = mc.lazyHwPending;
	lazySwPending = mc.lazySwPending;
	mc.lazyHwPending = false;
	mc.lazySwPending = false;
	return *this;
}


namespace {

struct MouseCursorCacheHeader {
	uint32_t magic;
	uint32_t version;
	int32_t hotSpot;
	uint32_t numImages;
	uint32_t numFrames;
	uint32_t reserved;
};

struct CursorImageDim {
	int32_t w;
	int32_t h;
};

struct CursorCachedFrame {
	uint32_t imageIdx;
	float length;
};

static constexpr uint32_t CURSOR_CACHE_MAGIC = 0x52554352u; // "RCUR"
static constexpr uint32_t CURSOR_CACHE_VERSION = 2u;

static bool HasRawAnimsOverride() {
	return !CFileHandler::DirList("anims", "*", SPRING_VFS_RAW, true).empty();
}

} // namespace

bool CMouseCursor::TryLoadFromCache(const std::string& cursorName, std::string& outCacheKey)
{
	outCacheKey.clear();
#ifdef HEADLESS
	(void)cursorName;
	return false;
#else
	if (!AtlasCache::IsEnabled())
		return false;

	const std::string modKey = SMFMapCache::GetCurrentModKey();
	const std::string mapKey = SMFMapCache::GetCurrentMapKey();
	if (modKey.empty() || mapKey.empty())
		return false;
	if (HasRawAnimsOverride())
		return false;
	uint64_t h = SMFMapCache::HashString64(modKey);
	h = SMFMapCache::HashString64(mapKey, h);
	h = SMFMapCache::HashString64(cursorName, h);
	h = SMFMapCache::HashU64(static_cast<uint64_t>(hotSpot), h);

	outCacheKey = "cursor_" + SMFMapCache::FormatHash64(h);
	const std::string writeRoot = SMFMapCache::GetWriteRoot();
	if (writeRoot.empty())
		return false;

	const std::string path = writeRoot + "cache/cursors/" + outCacheKey + ".rcur";
	std::ifstream ifs(path, std::ios::binary | std::ios::ate);
	if (!ifs.is_open())
		return false;

	const std::streamoff fileSizeOff = ifs.tellg();
	if (fileSizeOff < static_cast<std::streamoff>(sizeof(MouseCursorCacheHeader)))
		return false;
	const size_t fileSize = static_cast<size_t>(fileSizeOff);
	ifs.seekg(0, std::ios::beg);

	MouseCursorCacheHeader hdr{};
	ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
	if (!ifs || hdr.magic != CURSOR_CACHE_MAGIC || hdr.version != CURSOR_CACHE_VERSION
		|| (hdr.hotSpot != TopLeft && hdr.hotSpot != Center)
		|| hdr.numImages == 0 || hdr.numImages > 1024
		|| hdr.numFrames == 0 || hdr.numFrames > 4096)
	{
		return false;
	}

	std::vector<CursorImageDim> dims(hdr.numImages);
	ifs.read(reinterpret_cast<char*>(dims.data()), static_cast<std::streamsize>(dims.size() * sizeof(CursorImageDim)));
	std::vector<CursorCachedFrame> cachedFrames(hdr.numFrames);
	ifs.read(reinterpret_cast<char*>(cachedFrames.data()), static_cast<std::streamsize>(cachedFrames.size() * sizeof(CursorCachedFrame)));
	if (!ifs)
		return false;

	uint64_t pixelBytes = 0;
	for (const auto& d : dims) {
		if (d.w <= 0 || d.h <= 0 || d.w > 1024 || d.h > 1024)
			return false;
		pixelBytes += static_cast<uint64_t>(d.w) * static_cast<uint64_t>(d.h) * 4ull;
	}
	const uint64_t metaBytes = sizeof(MouseCursorCacheHeader)
		+ static_cast<uint64_t>(hdr.numImages) * sizeof(CursorImageDim)
		+ static_cast<uint64_t>(hdr.numFrames) * sizeof(CursorCachedFrame);
	if (metaBytes + pixelBytes > fileSize)
		return false;

	for (const auto& cf : cachedFrames) {
		if (cf.imageIdx >= hdr.numImages)
			return false;
	}

	hwCursor->SetHotSpot(hotSpot = static_cast<HotSpot>(hdr.hotSpot));

	images.clear();
	images.reserve(hdr.numImages);
	for (const auto& d : dims) {
		ImageData img{};
		img.texture = 0;
		img.xOrigSize = d.w;
		img.yOrigSize = d.h;
		img.xAlignedSize = static_cast<int>(std::bit_ceil<uint32_t>(static_cast<uint32_t>(d.w)));
		img.yAlignedSize = static_cast<int>(std::bit_ceil<uint32_t>(static_cast<uint32_t>(d.h)));
		images.push_back(img);
	}

	frames.clear();
	frames.reserve(hdr.numFrames);
	for (const auto& cf : cachedFrames) {
		frames.emplace_back(cf.imageIdx, cf.length);
	}

	// Refresh mtime on cache hit so actively used cursors stay hot under LRU budget eviction.
	{
		std::error_code ec;
		std::filesystem::last_write_time(std::filesystem::path(path), std::filesystem::file_time_type::clock::now(), ec);
	}
	lazyCachePath = path;
	lazyHwPending = (hwCursor != nullptr && hwCursor->IsSupported());
	lazySwPending = true;
	hwValid = lazyHwPending;
	return IsValid();
#endif
}

void CMouseCursor::EnsureMaterialized(bool needHw, bool needSw) const
{
#ifdef HEADLESS
	(void)needHw;
	(void)needSw;
#else
	const bool doHw = needHw && lazyHwPending;
	const bool doSw = needSw && lazySwPending;
	if (!doHw && !doSw)
		return;
	if (lazyCachePath.empty()) {
		lazyHwPending = false;
		lazySwPending = false;
		return;
	}

	auto fallbackRebuildFromVfs = [this]() {
		auto* self = const_cast<CMouseCursor*>(this);
		lazyHwPending = false;
		lazySwPending = false;
		self->lazyCachePath.clear();
		for (auto& img : self->images) {
			if (img.texture != 0) {
				glDeleteTextures(1, &img.texture);
				img.texture = 0;
			}
		}
		self->images.clear();
		self->frames.clear();
		if (self->hwCursor != nullptr) {
			self->hwCursor->Kill();
			self->hwCursor->Init(self->hotSpot);
		}
		int lastFrame = 1000;
		if (!self->BuildFromSpecFile(self->name, lastFrame, nullptr))
			self->BuildFromFileNames(self->name, lastFrame, nullptr);
		self->RecalcFrameTimingsAndExtents();
		if (self->hwCursor != nullptr) {
			self->hwCursor->Finish();
			self->hwValid = self->hwCursor->IsValid();
		} else {
			self->hwValid = false;
		}
	};

	AtlasCache::MappedFile mapped;
	if (!mapped.Open(lazyCachePath) || mapped.Size() < sizeof(MouseCursorCacheHeader)) {
		fallbackRebuildFromVfs();
		return;
	}

	const uint8_t* base = mapped.Data();
	const size_t fileSize = mapped.Size();
	MouseCursorCacheHeader hdr{};
	std::memcpy(&hdr, base, sizeof(hdr));
	if (hdr.magic != CURSOR_CACHE_MAGIC || hdr.version != CURSOR_CACHE_VERSION
		|| hdr.numImages != images.size() || hdr.numFrames != frames.size())
	{
		fallbackRebuildFromVfs();
		return;
	}

	const size_t dimsOffset = sizeof(MouseCursorCacheHeader);
	const size_t framesOffset = dimsOffset + static_cast<size_t>(hdr.numImages) * sizeof(CursorImageDim);
	const size_t pixelsOffset = framesOffset + static_cast<size_t>(hdr.numFrames) * sizeof(CursorCachedFrame);
	if (pixelsOffset > fileSize) {
		fallbackRebuildFromVfs();
		return;
	}

	std::vector<CursorImageDim> dims(hdr.numImages);
	std::memcpy(dims.data(), base + dimsOffset, dims.size() * sizeof(CursorImageDim));

	std::vector<const uint8_t*> imgPtrs(hdr.numImages, nullptr);
	size_t cur = pixelsOffset;
	for (uint32_t i = 0; i < hdr.numImages; ++i) {
		const size_t imgBytes = static_cast<size_t>(dims[i].w) * static_cast<size_t>(dims[i].h) * 4u;
		if (cur + imgBytes > fileSize) {
			fallbackRebuildFromVfs();
			return;
		}
		imgPtrs[i] = base + cur;
		cur += imgBytes;
	}

	if (doHw && hwCursor != nullptr) {
		std::vector<int> pushedIdx(hdr.numImages, -1);
		int nextHwIdx = 0;
		for (const auto& fr : frames) {
			const uint32_t idx = fr.imageIdx;
			if (pushedIdx[idx] >= 0) {
				hwCursor->PushFrame(pushedIdx[idx], fr.length);
				continue;
			}
			const int w = dims[idx].w;
			const int h = dims[idx].h;
			if (hwCursor->NeedsYFlip()) {
				CBitmap b;
				b.Alloc(w, h, 4);
				std::memcpy(b.GetRawMem(), imgPtrs[idx], static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
				b.ReverseYAxis();
				hwCursor->PushImage(w, h, b.GetRawMem());
			} else {
				hwCursor->PushImage(w, h, imgPtrs[idx]);
			}
			hwCursor->SetDelay(fr.length);
			pushedIdx[idx] = nextHwIdx++;
		}
		hwCursor->Finish();
		hwValid = hwCursor->IsValid();
		lazyHwPending = false;
	}

	if (doSw) {
		for (uint32_t i = 0; i < hdr.numImages; ++i) {
			if (images[i].texture != 0)
				continue;
			const int w = dims[i].w;
			const int h = dims[i].h;
			CBitmap b;
			b.Alloc(w, h, 4);
			std::memcpy(b.GetRawMem(), imgPtrs[i], static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
			b.ReverseYAxis();

			const int nx = static_cast<int>(std::bit_ceil<uint32_t>(static_cast<uint32_t>(w)));
			const int ny = static_cast<int>(std::bit_ceil<uint32_t>(static_cast<uint32_t>(h)));
			if (w != nx || h != ny) {
				CBitmap bn;
				bn.Alloc(nx, ny);
				bn.CopySubImage(b, 0, ny - h);
				images[i].texture = bn.CreateTexture();
			} else {
				images[i].texture = b.CreateTexture();
			}
		}
		lazySwPending = false;
	}
#endif
}

void CMouseCursor::SaveToCache(const std::string& cacheKey, const std::vector<CachedImageRaw>& rawImages) const
{
#ifdef HEADLESS
	(void)cacheKey;
	(void)rawImages;
#else
	if (!AtlasCache::IsEnabled() || cacheKey.empty())
		return;
	if (rawImages.empty() || rawImages.size() != images.size() || frames.empty())
		return;

	const std::string dir = AtlasCache::EnsureCursorCacheDir();
	if (dir.empty())
		return;

	const std::string fileName = cacheKey + ".rcur";
	const std::string path = dir + fileName;
	const std::string tmpPath = SMFMapCache::UniqueTempPath(path);

	std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
	if (!ofs.is_open())
		return;

	MouseCursorCacheHeader hdr{};
	hdr.magic = CURSOR_CACHE_MAGIC;
	hdr.version = CURSOR_CACHE_VERSION;
	hdr.hotSpot = static_cast<int32_t>(hotSpot);
	hdr.numImages = static_cast<uint32_t>(rawImages.size());
	hdr.numFrames = static_cast<uint32_t>(frames.size());
	hdr.reserved = 0u;

	ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
	for (const auto& img : rawImages) {
		const CursorImageDim d{ img.xsize, img.ysize };
		ofs.write(reinterpret_cast<const char*>(&d), sizeof(d));
	}
	for (const auto& fr : frames) {
		const CursorCachedFrame cf{ fr.imageIdx, fr.length };
		ofs.write(reinterpret_cast<const char*>(&cf), sizeof(cf));
	}
	for (const auto& img : rawImages) {
		ofs.write(reinterpret_cast<const char*>(img.rgba.data()), static_cast<std::streamsize>(img.rgba.size()));
	}
	ofs.close();

	if (ofs.good() && SMFMapCache::AtomicReplaceFile(tmpPath, path)) {
		AtlasCache::EnforceCursorBudget(fileName);
	} else {
		std::error_code rmEc;
		std::filesystem::remove(tmpPath, rmEc);
	}
#endif
}

bool CMouseCursor::Build(const std::string& name)
{
	RECOIL_DETAILED_TRACY_ZONE;
	int lastFrame = 1000;

	hwCursor = IHardwareCursor::Alloc(hwCursorMem);
	hwCursor->Init(hotSpot);

	std::string cacheKey;
	if (TryLoadFromCache(name, cacheKey))
		return IsValid();

	std::vector<CachedImageRaw> rawImages;
	std::vector<CachedImageRaw>* savePtr = cacheKey.empty() ? nullptr : &rawImages;
	bool hadDecodeFailure = false;
	if (!BuildFromSpecFile(name, lastFrame, savePtr, &hadDecodeFailure)) {
		hadDecodeFailure = false;
		BuildFromFileNames(name, lastFrame, savePtr, &hadDecodeFailure);
	}

	if (savePtr != nullptr && !hadDecodeFailure && IsValid())
		SaveToCache(cacheKey, rawImages);

	hwCursor->Finish();

	return (hwValid = hwCursor->IsValid(), IsValid());
}

bool CMouseCursor::BuildFromSpecFile(const std::string& name, int& lastFrame, std::vector<CachedImageRaw>* saveOut, bool* hadDecodeFailure)
{
	RECOIL_DETAILED_TRACY_ZONE;
	const std::string specFileName = "anims/" + name + ".txt";

	if (!CFileHandler::FileExists(specFileName, SPRING_VFS_RAW_FIRST))
		return false;

	CFileHandler specFile(specFileName);
	CSimpleParser specParser(specFile);

	const std::array<std::pair<std::string, int>, 3> commandsMap = {{{"frame", 0}, {"hotspot", 1}, {"lastframe", 2}}};

	struct SpecFrameEntry {
		std::string imageName;
		float length;
	};
	std::vector<SpecFrameEntry> specFrames;
	spring::unsynced_map<std::string, size_t> uniqueNameToIdx;
	std::vector<std::string> uniqueNames;

	for (std::string line = specParser.GetCleanLine(); !line.empty(); line = specParser.GetCleanLine()) {
		const std::vector<std::string>& words = specParser.Tokenize(line, 2);
		const std::string& command = StringToLower(words[0]);

		const auto cmdPred = [&](const std::pair<std::string, int>& p) { return (p.first == command); };
		const auto cmdIter = std::find_if(commandsMap.cbegin(), commandsMap.cend(), cmdPred);

		if (cmdIter == commandsMap.end()) {
			LOG_L(L_ERROR, "[MouseCursor::%s] unknown command \"%s\" in file \"%s\"", __func__, command.c_str(), specFileName.c_str());
			continue;
		}

		if ((cmdIter->second == 0) && (words.size() >= 2)) {
			const std::string& imageName = words[1];
			float length = MIN_FRAME_LENGTH;

			if (words.size() >= 3)
				length = std::max(length, float(std::atof(words[2].c_str())));

			specFrames.push_back({ imageName, length });
			if (uniqueNameToIdx.find(imageName) == uniqueNameToIdx.end()) {
				uniqueNameToIdx.emplace(imageName, uniqueNames.size());
				uniqueNames.push_back(imageName);
			}

			continue;
		}

		if ((cmdIter->second == 1) && (!words.empty())) {
			if (words[1] == "topleft") {
				hwCursor->SetHotSpot(hotSpot = TopLeft);
				continue;
			}
			if (words[1] == "center") {
				hwCursor->SetHotSpot(hotSpot = Center);
				continue;
			}

			LOG_L(L_ERROR, "[MouseCursor::%s] unknown hotspot \"%s\" in file \"%s\"", __func__, words[1].c_str(), specFileName.c_str());
			continue;
		}

		if ((cmdIter->second == 2) && (!words.empty())) {
			lastFrame = atoi(words[1].c_str());
			continue;
		}
	}

	// Decode cursor frames in small pool-bounded chunks and retry any std::bad_alloc sequentially.
	constexpr size_t CURSOR_CHUNK = 8u;
	std::vector<uint8_t> fileExisted(uniqueNames.size(), 0);
	std::vector<uint8_t> decodedOk(uniqueNames.size(), 0);
	std::vector<ImageData> uniqueImages(uniqueNames.size());
	std::vector<CachedImageRaw> uniqueRaws(uniqueNames.size());
	for (size_t chunkBeg = 0; chunkBeg < uniqueNames.size(); chunkBeg += CURSOR_CHUNK) {
		const size_t chunkEnd = std::min(chunkBeg + CURSOR_CHUNK, uniqueNames.size());
		const size_t chunkLen = chunkEnd - chunkBeg;
		std::vector<CBitmap> chunkBMs(chunkLen);
		std::vector<uint8_t> chunkOom(chunkLen, 0);

		if (chunkLen > 1) {
			for_mt_chunk(0, chunkLen, [chunkBeg, &uniqueNames, &chunkBMs, &decodedOk, &fileExisted, &chunkOom](const int localIdx) {
				const size_t idx = chunkBeg + localIdx;
				if (CFileHandler::FileExists(uniqueNames[idx], SPRING_VFS_RAW_FIRST)) {
					fileExisted[idx] = 1;
					try {
						if (chunkBMs[localIdx].Load(uniqueNames[idx]))
							decodedOk[idx] = 1;
					} catch (const std::bad_alloc&) {
						chunkBMs[localIdx] = CBitmap();
						chunkOom[localIdx] = 1;
					}
				}
			}, 1, 2);
		} else {
			const size_t idx = chunkBeg;
			if (CFileHandler::FileExists(uniqueNames[idx], SPRING_VFS_RAW_FIRST)) {
				fileExisted[idx] = 1;
				try {
					if (chunkBMs[0].Load(uniqueNames[idx]))
						decodedOk[idx] = 1;
				} catch (const std::bad_alloc&) {
					chunkBMs[0] = CBitmap();
					chunkOom[0] = 1;
				}
			}
		}

		for (size_t localIdx = 0; localIdx < chunkLen; ++localIdx) {
			const size_t idx = chunkBeg + localIdx;
			if (chunkOom[localIdx] || !decodedOk[idx])
				continue;
			std::vector<CachedImageRaw> tmpRaw;
			if (UploadCursorBitmap(uniqueNames[idx], chunkBMs[localIdx], uniqueImages[idx], &tmpRaw, false) && !tmpRaw.empty()) {
				uniqueRaws[idx] = std::move(tmpRaw.front());
			} else {
				decodedOk[idx] = 0;
			}
			chunkBMs[localIdx] = CBitmap();
		}
		chunkBMs.clear();

		for (size_t localIdx = 0; localIdx < chunkLen; ++localIdx) {
			if (!chunkOom[localIdx])
				continue;
			const size_t idx = chunkBeg + localIdx;
			CBitmap bm;
			try {
				if (bm.Load(uniqueNames[idx])) {
					std::vector<CachedImageRaw> tmpRaw;
					if (UploadCursorBitmap(uniqueNames[idx], bm, uniqueImages[idx], &tmpRaw, false) && !tmpRaw.empty()) {
						uniqueRaws[idx] = std::move(tmpRaw.front());
						decodedOk[idx] = 1;
					}
				}
			} catch (const std::bad_alloc&) {
				decodedOk[idx] = 0;
			}
		}
	}

	spring::unsynced_map<std::string, int> imageIdxMap;
	for (const auto& entry : specFrames) {
		const auto imageIdxIt = imageIdxMap.find(entry.imageName);
		if (imageIdxIt != imageIdxMap.end()) {
			frames.emplace_back(imageIdxIt->second, entry.length);
			hwCursor->PushFrame(imageIdxIt->second, entry.length);
			continue;
		}

		const size_t uIdx = uniqueNameToIdx[entry.imageName];
		if (!fileExisted[uIdx])
			continue;
		if (!decodedOk[uIdx]) {
			if (hadDecodeFailure != nullptr)
				*hadDecodeFailure = true;
			LOG_L(L_ERROR, "[MouseCursor::%s] bad image file \"%s\"", __func__, entry.imageName.c_str());
			continue;
		}

		const CachedImageRaw& raw = uniqueRaws[uIdx];
		if (hwCursor->NeedsYFlip()) {
			CBitmap b;
			b.Alloc(raw.xsize, raw.ysize, 4);
			std::memcpy(b.GetRawMem(), raw.rgba.data(), raw.rgba.size());
			b.ReverseYAxis();
			hwCursor->PushImage(raw.xsize, raw.ysize, b.GetRawMem());
		} else {
			hwCursor->PushImage(raw.xsize, raw.ysize, raw.rgba.data());
		}
		hwCursor->SetDelay(entry.length);

		const int imgIdx = static_cast<int>(images.size());
		images.push_back(uniqueImages[uIdx]);
		if (saveOut != nullptr)
			saveOut->push_back(raw);
		imageIdxMap[entry.imageName] = imgIdx;
		frames.emplace_back(imgIdx, entry.length);
	}

	return (IsValid());
}


bool CMouseCursor::BuildFromFileNames(const std::string& name, int lastFrame, std::vector<CachedImageRaw>* saveOut, bool* hadDecodeFailure)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// find the image file type to use
	const char* ext = "";
	const char* exts[] = {"png", "tga", "bmp"};

	char animFrameStr[512];

	for (auto& e: exts) {
		memset(animFrameStr, 0, sizeof(animFrameStr));
		snprintf(animFrameStr, sizeof(animFrameStr) - 1, "anims/%s_%d.%s", name.c_str(), 0, ext = e);

		if (CFileHandler::FileExists(animFrameStr, SPRING_VFS_RAW_FIRST))
			break;
	}

	std::vector<std::string> frameFiles;
	frameFiles.reserve(static_cast<size_t>(std::clamp(lastFrame, 0, 32)));
	for (int f = 0; f < lastFrame; ++f) {
		memset(animFrameStr, 0, sizeof(animFrameStr));
		snprintf(animFrameStr, sizeof(animFrameStr) - 1, "anims/%s_%d.%s", name.c_str(), f, ext);
		if (!CFileHandler::FileExists(animFrameStr, SPRING_VFS_RAW_FIRST))
			break;
		frameFiles.emplace_back(animFrameStr);
	}

	if (frameFiles.empty())
		return false;

	constexpr size_t CURSOR_CHUNK = 8u;
	bool stopLoading = false;
	for (size_t chunkBeg = 0; chunkBeg < frameFiles.size() && !stopLoading; chunkBeg += CURSOR_CHUNK) {
		const size_t chunkEnd = std::min(chunkBeg + CURSOR_CHUNK, frameFiles.size());
		const size_t chunkLen = chunkEnd - chunkBeg;
		std::vector<CBitmap> chunkBMs(chunkLen);
		std::vector<uint8_t> chunkOk(chunkLen, 0);
		std::vector<uint8_t> chunkOom(chunkLen, 0);

		if (chunkLen > 1) {
			for_mt_chunk(0, chunkLen, [chunkBeg, &frameFiles, &chunkBMs, &chunkOk, &chunkOom](const int localIdx) {
				try {
					if (chunkBMs[localIdx].Load(frameFiles[chunkBeg + localIdx]))
						chunkOk[localIdx] = 1;
				} catch (const std::bad_alloc&) {
					chunkBMs[localIdx] = CBitmap();
					chunkOom[localIdx] = 1;
				}
			}, 1, 2);
		} else {
			try {
				if (chunkBMs[0].Load(frameFiles[chunkBeg]))
					chunkOk[0] = 1;
			} catch (const std::bad_alloc&) {
				chunkBMs[0] = CBitmap();
				chunkOom[0] = 1;
			}
		}

		for (size_t localIdx = 0; localIdx < chunkLen; ++localIdx) {
			const size_t i = chunkBeg + localIdx;
			if (chunkOom[localIdx]) {
				// Release remaining chunk bitmaps before sequential retry so the pool is free.
				for (size_t k = localIdx; k < chunkLen; ++k)
					chunkBMs[k] = CBitmap();
				CBitmap retryBM;
				bool ok = false;
				try {
					ok = retryBM.Load(frameFiles[i]);
				} catch (const std::bad_alloc&) {
					ok = false;
				}
				if (!ok) {
					if (hadDecodeFailure != nullptr)
						*hadDecodeFailure = true;
					LOG_L(L_ERROR, "[MouseCursor::%s] bad image file \"%s\"", __func__, frameFiles[i].c_str());
					stopLoading = true;
					break;
				}
				ImageData image;
				if (!UploadCursorBitmap(frameFiles[i], retryBM, image, saveOut)) {
					if (hadDecodeFailure != nullptr)
						*hadDecodeFailure = true;
					stopLoading = true;
					break;
				}
				images.push_back(image);
				frames.emplace_back(images.size() - 1, float(DEF_FRAME_LENGTH));
				for (size_t k = localIdx + 1; k < chunkLen; ++k)
					chunkOom[k] = 1;
				continue;
			}
			if (!chunkOk[localIdx]) {
				if (hadDecodeFailure != nullptr)
					*hadDecodeFailure = true;
				LOG_L(L_ERROR, "[MouseCursor::%s] bad image file \"%s\"", __func__, frameFiles[i].c_str());
				stopLoading = true;
				break;
			}
			ImageData image;
			if (!UploadCursorBitmap(frameFiles[i], chunkBMs[localIdx], image, saveOut)) {
				if (hadDecodeFailure != nullptr)
					*hadDecodeFailure = true;
				stopLoading = true;
				break;
			}
			chunkBMs[localIdx] = CBitmap();
			images.push_back(image);
			frames.emplace_back(images.size() - 1, float(DEF_FRAME_LENGTH));
		}
	}

	return (IsValid());
}

float4 CMouseCursor::CalcFrameMatrixParams(const float3& winCoors, const float2& winScale) const
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (winCoors.z > 1.0f || frames.empty())
		return { 0.0f, 0.0f, 0.0f, 0.0f };

	const FrameData& frame = frames[currentFrame];
	const ImageData& image = images[frame.imageIdx];

	const float qis = winScale.x;
	const float  xs = image.xAlignedSize * qis;
	const float  ys = image.yAlignedSize * qis;

	const float rxs = xs * globalRendering->pixelX;
	const float rys = ys * globalRendering->pixelY;

	// center on hotspot
	const float xp = (winCoors.x - (xofs * qis)) * globalRendering->pixelX;
	const float yp = (winCoors.y - winScale.y * (ys - (yofs * qis))) * globalRendering->pixelY;

	return { xp, yp, rxs, rys };
}

#if 0
}
bool CMouseCursor::LoadDummyImage()
{
	RECOIL_DETAILED_TRACY_ZONE;
	ImageData id;
	CBitmap bn;

	bn.Alloc(16, 16, 4);
	bn.Fill(SColor(255, 255 * 0, 255, 255));

	id.texture = bn.CreateTexture();
	id.xOrigSize = bn.xsize;
	id.yOrigSize = bn.ysize;
	id.xAlignedSize = bn.xsize;
	id.yAlignedSize = bn.ysize;

	images.emplace_back(id);
	frames.emplace_back(images.size() - 1, float(DEF_FRAME_LENGTH));

	hwCursor->PushImage(bn.xsize, bn.ysize, bn.GetRawMem());
}
#endif

bool CMouseCursor::LoadCursorImage(const std::string& name, ImageData& image)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (!CFileHandler::FileExists(name, SPRING_VFS_RAW_FIRST))
		return false;

	CBitmap b;
	if (!b.Load(name)) {
		LOG_L(L_ERROR, "[MouseCursor::%s] bad image file \"%s\"", __func__, name.c_str());
		return false;
	}

	return UploadCursorBitmap(name, b, image);
}

bool CMouseCursor::UploadCursorBitmap(const std::string& name, CBitmap& b, ImageData& image, std::vector<CachedImageRaw>* saveOut, bool pushHwCursor)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// hardcoded bmp transparency mask
	if (!name.empty() && FileSystem::GetExtensionLowerCase(name) == "bmp")
		b.SetTransparent(SColor(84, 84, 252));

	if (saveOut != nullptr) {
		const size_t expectedBytes = static_cast<size_t>(b.xsize) * static_cast<size_t>(b.ysize) * 4u;
		if (b.channels == 4 && !b.compressed && b.xsize > 0 && b.ysize > 0 && b.GetMemSize() == expectedBytes) {
			CachedImageRaw raw;
			raw.xsize = b.xsize;
			raw.ysize = b.ysize;
			raw.rgba.resize(expectedBytes);
			std::memcpy(raw.rgba.data(), b.GetRawMem(), expectedBytes);
			saveOut->push_back(std::move(raw));
		}
	}

	if (pushHwCursor) {
		if (hwCursor->NeedsYFlip()) {
			// WINDOWS
			b.ReverseYAxis();
			hwCursor->PushImage(b.xsize, b.ysize, b.GetRawMem());
		} else {
			// X11
			hwCursor->PushImage(b.xsize, b.ysize, b.GetRawMem());
			b.ReverseYAxis();
		}
	} else {
		b.ReverseYAxis();
	}


	const int nx = std::bit_ceil <uint32_t> (b.xsize);
	const int ny = std::bit_ceil <uint32_t> (b.ysize);

	if (b.xsize != nx || b.ysize != ny) {
		CBitmap bn;
		bn.Alloc(nx, ny);
		bn.CopySubImage(b, 0, ny - b.ysize);

		image.texture = bn.CreateTexture();
		image.xOrigSize = b.xsize;
		image.yOrigSize = b.ysize;
		image.xAlignedSize = bn.xsize;
		image.yAlignedSize = bn.ysize;
	} else {
		image.texture = b.CreateTexture();
		image.xOrigSize = b.xsize;
		image.yOrigSize = b.ysize;
		image.xAlignedSize = b.xsize;
		image.yAlignedSize = b.ysize;
	}

	return true;
}


void CMouseCursor::Draw(int x, int y, float scale) const
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (frames.empty())
		return;

	EnsureMaterialized(false, true);
	if (frames.empty())
		return;

	const FrameData& frame = frames[currentFrame];
	const ImageData& image = images[frame.imageIdx];

	auto& rb = RenderBuffer::GetTypedRenderBuffer<VA_TYPE_TC>();
	auto& sh = rb.GetShader();

	const float3 winCoors = { x * 1.0f, (globalRendering->viewSizeY - y) * 1.0f, 0.0f };
	const float2 winScale = { std::max(scale, -scale), 1.0f };
	const float4& matParams = CalcFrameMatrixParams(winCoors, winScale);

	CMatrix44f cursorMat;
	cursorMat.Translate(matParams.x, matParams.y, 0.0f);
	cursorMat.Scale({ matParams.z, matParams.w, 1.0f });

	rb.AddQuadTriangles(CURSOR_VERTS);

	glMatrixMode(GL_MODELVIEW);
	glPushMatrix();
	glLoadMatrixf(cursorMat);

	glMatrixMode(GL_PROJECTION);
	glPushMatrix();
	glLoadMatrixf(CMatrix44f::ClipOrthoProj01(globalRendering->supportClipSpaceControl * 1.0f));


	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

	glBindTexture(GL_TEXTURE_2D, image.texture);

	sh.Enable();
	sh.SetUniform("alphaCtrl", 0.01f, 1.0f, 0.0f, 0.0f); // test > 0.01

	rb.Submit(GL_TRIANGLES);

	sh.SetUniform("alphaCtrl", 0.0f, 0.0f, 0.0f, 1.0f); // no test
	sh.Disable();

	glPopMatrix();
	glMatrixMode(GL_MODELVIEW);
	glPopMatrix();

	glDisable(GL_BLEND);
}

void CMouseCursor::Update()
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (frames.empty())
		return;

	animTime = math::fmod(animTime + globalRendering->lastFrameTime * 0.001f, animPeriod);

	if (animTime < frames[currentFrame].startTime) {
		currentFrame = 0;
		return;
	}

	while (animTime > frames[currentFrame].endTime) {
		currentFrame += 1;
		currentFrame %= frames.size();
	}
}


void CMouseCursor::BindTexture() const
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (frames.empty())
		return;

	EnsureMaterialized(false, true);
	if (frames.empty())
		return;

	const FrameData& frame = frames[currentFrame];
	const ImageData& image = images[frame.imageIdx];

	glBindTexture(GL_TEXTURE_2D, image.texture);
}

void CMouseCursor::BindHwCursor() const
{
	RECOIL_DETAILED_TRACY_ZONE;
	assert(hwCursor != nullptr);
	EnsureMaterialized(true, false);
	hwCursor->Bind();
}

void CMouseCursor::UpdateHwCursor() const
{
	RECOIL_DETAILED_TRACY_ZONE;
	assert(hwCursor != nullptr);
	EnsureMaterialized(true, false);
	hwCursor->Update(animTime);
}
