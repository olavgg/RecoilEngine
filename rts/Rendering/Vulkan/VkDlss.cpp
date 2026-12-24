/*-------------------------------------------------------------------------
 *
 * VkDlss.cpp
 *	  NVIDIA NGX / DLSS initialization, feature lifecycle, and evaluation.
 *
 * Coordinate-space note for newcomers:
 *	  - Recoil's CMatrix44f stores matrices column-major, which matches the
 *		exact memory layout NVIDIA DLSS-RR expects (do not transpose).
 *	  - Our Vulkan projection flips Y for clip space, so sub-pixel jitter
 *		offsets passed to InJitterOffsetX/Y use the same sign as the motion
 *		vectors (+lastJitterPx) to avoid sub-pixel shimmer when paused.
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef HEADLESS

#include "VkDlss.h"
#include "System/Log/ILog.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <vector>

#ifndef _WIN32
#include <climits>
#include <unistd.h>
#endif

#ifdef RECOIL_HAS_NVSDK_NGX
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>
#endif

namespace RecoilVk {

namespace {

static constexpr const char* kRecoilNgxProjectId = "a4f3b6e2-9c1d-4d70-8a5e-2b7e8c9d0e1f";

float Halton(uint32_t index, uint32_t base)
{
	float f = 1.0f;
	float r = 0.0f;
	while (index > 0) {
		f /= static_cast<float>(base);
		r += f * static_cast<float>(index % base);
		index /= base;
	}
	return r;
}

#ifdef RECOIL_HAS_NVSDK_NGX
std::wstring ToWidePath(const std::string& s)
{
	std::wstring w;
	w.reserve(s.size());
	for (unsigned char c : s)
		w.push_back(static_cast<wchar_t>(c));
	return w;
}

NVSDK_NGX_PerfQuality_Value ToNgxQuality(DlssMode m)
{
	switch (m) {
		case DlssMode::DLAA:        return NVSDK_NGX_PerfQuality_Value_DLAA;
		case DlssMode::Quality:     return NVSDK_NGX_PerfQuality_Value_MaxQuality;
		case DlssMode::Balanced:    return NVSDK_NGX_PerfQuality_Value_Balanced;
		case DlssMode::Performance: return NVSDK_NGX_PerfQuality_Value_MaxPerf;
		case DlssMode::Off:
		default:                    return NVSDK_NGX_PerfQuality_Value_MaxQuality;
	}
}

std::mutex gNgxLogMtx;
std::vector<std::string> gNgxInitLogs;
bool gNgxCaptureInitLogs = false;

void NVSDK_CONV NgxLogCallback(const char* message, NVSDK_NGX_Logging_Level loggingLevel, NVSDK_NGX_Feature)
{
	if (message == nullptr || message[0] == '\0')
		return;
	std::lock_guard<std::mutex> lck(gNgxLogMtx);
	if (gNgxCaptureInitLogs) {
		if (std::strstr(message, "NGXReadConfigFile") == nullptr
		 && std::strstr(message, "NGXReadJSONConfigFile") == nullptr
		 && std::strstr(message, "dlinpainting") == nullptr
		 && std::strstr(message, "dlslowmo") == nullptr
		 && std::strstr(message, "dlcolorize") == nullptr
		 && gNgxInitLogs.size() < 256u) {
			gNgxInitLogs.emplace_back(message);
		}
	} else if (loggingLevel <= NVSDK_NGX_LOGGING_LEVEL_ON) {
		LOG_L(L_DEBUG, "[VkDlss/NGX] %s", message);
	}
}

void ApplyPresetKTransformer(NVSDK_NGX_Parameter* params)
{
	if (params == nullptr)
		return;
	const unsigned int kPreset = static_cast<unsigned int>(NVSDK_NGX_DLSS_Hint_Render_Preset_K);
	NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA, kPreset);
	NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality, kPreset);
	NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced, kPreset);
	NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance, kPreset);
	NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance, kPreset);
}

void ApplyRrPreset(NVSDK_NGX_Parameter* params, bool quality)
{
	if (params == nullptr)
		return;
	const unsigned int preset = static_cast<unsigned int>(quality ? NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F : NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E);
	NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA, preset);
	NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality, preset);
	NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced, preset);
	NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance, preset);
	NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance, preset);
	NVSDK_NGX_Parameter_SetUI(params, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraQuality, preset);
}
#endif

} // namespace

void VkDlss::Init(const VkContext& ctx, const std::string& appDataPath)
{
	if (initAttempted || ngxSdkInitialized)
		return;
	initAttempted = true;

	const bool isNvidia = (ctx.deviceProps.vendorID == 0x10DE);
	ngxFrameGenCapable = isNvidia && ctx.hasNvxDlssExts;

#ifdef RECOIL_HAS_NVSDK_NGX
	if (isNvidia && ctx.instance != VK_NULL_HANDLE && ctx.physicalDevice != VK_NULL_HANDLE && ctx.device != VK_NULL_HANDLE) {
		std::vector<std::wstring> searchDirs;
#ifndef _WIN32
		char exePath[PATH_MAX]{};
		const ssize_t exeLen = ::readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
		if (exeLen > 0) {
			exePath[exeLen] = '\0';
			const std::filesystem::path exeDir = std::filesystem::path(exePath).parent_path();
			searchDirs.push_back(ToWidePath((exeDir / "lib").string()));
			searchDirs.push_back(ToWidePath(exeDir.string()));
			// Also check source-tree SDK location during local development builds
			const std::filesystem::path devSdk = exeDir / ".." / ".." / "rts" / "lib" / "dlss" / "lib" / "Linux_x86_64" / "rel";
			std::error_code ec;
			if (std::filesystem::is_directory(devSdk, ec))
				searchDirs.push_back(ToWidePath(std::filesystem::weakly_canonical(devSdk, ec).string()));
		}
#endif
		std::vector<const wchar_t*> searchPtrs;
		searchPtrs.reserve(searchDirs.size());
		for (const auto& d : searchDirs)
			searchPtrs.push_back(d.c_str());

		const std::string dataDir = appDataPath.empty() ? std::string("/tmp/recoil_ngx") : (appDataPath + "/ngx");
		std::error_code ec;
		std::filesystem::create_directories(dataDir, ec);
		const std::wstring wideDataDir = ToWidePath(dataDir);

		NVSDK_NGX_FeatureCommonInfo commonInfo{};
		commonInfo.PathListInfo.Path = searchPtrs.empty() ? nullptr : searchPtrs.data();
		commonInfo.PathListInfo.Length = static_cast<unsigned int>(searchPtrs.size());
		commonInfo.LoggingInfo.LoggingCallback = &NgxLogCallback;
		commonInfo.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_ON;
		commonInfo.LoggingInfo.DisableOtherLoggingSinks = true;

		{
			std::lock_guard<std::mutex> lck(gNgxLogMtx);
			gNgxInitLogs.clear();
			gNgxCaptureInitLogs = true;
		}
		const NVSDK_NGX_Result initRes = NVSDK_NGX_VULKAN_Init_with_ProjectID(
			kRecoilNgxProjectId,
			NVSDK_NGX_ENGINE_TYPE_CUSTOM,
			"1.0",
			wideDataDir.c_str(),
			ctx.instance,
			ctx.physicalDevice,
			ctx.device,
			ctx.fn.vkGetInstanceProcAddr,
			ctx.fn.vkGetDeviceProcAddr,
			&commonInfo,
			NVSDK_NGX_Version_API
		);
		{
			std::lock_guard<std::mutex> lck(gNgxLogMtx);
			gNgxCaptureInitLogs = false;
		}

		if (NVSDK_NGX_SUCCEED(initRes)) {
			ngxRuntimeLoaded = true;
			ngxSdkInitialized = true;

			const NVSDK_NGX_Result capRes = NVSDK_NGX_VULKAN_GetCapabilityParameters(&ngxParams);
			if (NVSDK_NGX_SUCCEED(capRes) && ngxParams != nullptr) {
				int dlssAvail = 0;
				int needsDriverUpdate = 0;
				int featureInitRes = 0;
				NVSDK_NGX_Parameter_GetI(ngxParams, NVSDK_NGX_Parameter_SuperSampling_Available, &dlssAvail);
				NVSDK_NGX_Parameter_GetI(ngxParams, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &needsDriverUpdate);
				NVSDK_NGX_Parameter_GetI(ngxParams, NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult, &featureInitRes);
				ngxDlssBinaryFound = (dlssAvail != 0);
				ngxDlssSupported = (dlssAvail != 0);

				int rrAvail = 0;
				int rrNeedsDriverUpdate = 0;
				int rrInitRes = 0;
				NVSDK_NGX_Parameter_GetI(ngxParams, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &rrAvail);
				NVSDK_NGX_Parameter_GetI(ngxParams, NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver, &rrNeedsDriverUpdate);
				NVSDK_NGX_Parameter_GetI(ngxParams, NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult, &rrInitRes);
				ngxDlssRrSupported = (rrAvail != 0);
				LOG("[VkDlss] NVIDIA DLSS Ray Reconstruction capability: available=%d (initRes=0x%08X, needsDriverUpdate=%d)",
					rrAvail, static_cast<unsigned int>(rrInitRes), rrNeedsDriverUpdate);

				if (ngxDlssSupported || ngxDlssRrSupported) {
					if (ngxDlssSupported)
						ApplyPresetKTransformer(ngxParams);
					if (ngxDlssRrSupported)
						ApplyRrPreset(ngxParams, false);
					LOG("[VkDlss] Official NVIDIA DLSS 4 NGX initialized (SR=%d Preset K, RR=%d, VK_NVX_binary_import=%d)",
						static_cast<int>(ngxDlssSupported), static_cast<int>(ngxDlssRrSupported), static_cast<int>(ctx.hasNvxDlssExts));
					return;
				}
				LOG_L(L_WARNING, "[VkDlss] NGX initialized but DLSS SuperSampling unavailable (avail=%d, needsDriverUpdate=%d, initRes=0x%08X); using Halton TAAU fallback",
					dlssAvail, needsDriverUpdate, static_cast<unsigned int>(featureInitRes));
				std::lock_guard<std::mutex> lck(gNgxLogMtx);
				for (const auto& line : gNgxInitLogs)
					LOG_L(L_WARNING, "[VkDlss/NGX] %s", line.c_str());
			} else {
				LOG_L(L_WARNING, "[VkDlss] NVSDK_NGX_VULKAN_GetCapabilityParameters failed (0x%08X); using Halton TAAU fallback",
					static_cast<unsigned int>(capRes));
			}
		} else {
			LOG_L(L_WARNING, "[VkDlss] NVSDK_NGX_VULKAN_Init_with_ProjectID failed (0x%08X); using Halton TAAU fallback",
				static_cast<unsigned int>(initRes));
		}
	}
#endif

	LOG("[VkDlss] Fallback active: Vulkan 1.4 Halton TAAU + RCAS + Compute 2x FrameGen (NVIDIA=%d, VK_NVX_binary_import=%d)",
		static_cast<int>(isNvidia),
		static_cast<int>(ctx.hasNvxDlssExts));
}

void VkDlss::Destroy(const VkContext& ctx)
{
#ifdef RECOIL_HAS_NVSDK_NGX
	if (ctx.device != VK_NULL_HANDLE && ctx.fn.vkDeviceWaitIdle != nullptr && (dlssHandle != nullptr || dlssRrHandle != nullptr || ngxSdkInitialized)) {
		ctx.fn.vkDeviceWaitIdle(ctx.device);
	}
	if (dlssHandle != nullptr) {
		NVSDK_NGX_VULKAN_ReleaseFeature(dlssHandle);
		dlssHandle = nullptr;
	}
	if (dlssRrHandle != nullptr) {
		NVSDK_NGX_VULKAN_ReleaseFeature(dlssRrHandle);
		dlssRrHandle = nullptr;
	}
	if (ngxParams != nullptr) {
		NVSDK_NGX_VULKAN_DestroyParameters(ngxParams);
		ngxParams = nullptr;
	}
	if (ngxSdkInitialized && ctx.device != VK_NULL_HANDLE) {
		NVSDK_NGX_VULKAN_Shutdown1(ctx.device);
	}
#endif
	initAttempted = false;
	ngxSdkInitialized = false;
	ngxDlssSupported = false;
	ngxDlssRrSupported = false;
	ngxRuntimeLoaded = false;
	ngxDlssBinaryFound = false;
	rrActive = false;
	featureMode = DlssMode::Off;
	rrFeatureMode = DlssMode::Off;
	featureRenderExtent = { 0, 0 };
	featureDisplayExtent = { 0, 0 };
	rrFeatureRenderExtent = { 0, 0 };
	rrFeatureDisplayExtent = { 0, 0 };
	pendingReset = true;
}

bool VkDlss::EnsureFeature(
	const VkContext& ctx,
	VkCommandBuffer cmd,
	VkExtent2D renderExt,
	VkExtent2D displayExt,
	DlssMode m
)
{
#ifdef RECOIL_HAS_NVSDK_NGX
	if (!IsNgxActive() || m == DlssMode::Off || renderExt.width == 0 || renderExt.height == 0
	 || displayExt.width == 0 || displayExt.height == 0)
		return false;

	if (dlssRrHandle != nullptr) {
		if (ctx.fn.vkDeviceWaitIdle != nullptr)
			ctx.fn.vkDeviceWaitIdle(ctx.device);
		NVSDK_NGX_VULKAN_ReleaseFeature(dlssRrHandle);
		dlssRrHandle = nullptr;
		rrFeatureMode = DlssMode::Off;
		rrFeatureRenderExtent = { 0, 0 };
		rrFeatureDisplayExtent = { 0, 0 };
	}

	if (dlssHandle != nullptr
	 && featureMode == m
	 && featureRenderExtent.width == renderExt.width && featureRenderExtent.height == renderExt.height
	 && featureDisplayExtent.width == displayExt.width && featureDisplayExtent.height == displayExt.height)
	{
		return true;
	}

	if (dlssHandle != nullptr) {
		if (ctx.fn.vkDeviceWaitIdle != nullptr)
			ctx.fn.vkDeviceWaitIdle(ctx.device);
		NVSDK_NGX_VULKAN_ReleaseFeature(dlssHandle);
		dlssHandle = nullptr;
	}

	ApplyPresetKTransformer(ngxParams);

	NVSDK_NGX_DLSS_Create_Params createParams{};
	createParams.Feature.InWidth = renderExt.width;
	createParams.Feature.InHeight = renderExt.height;
	createParams.Feature.InTargetWidth = displayExt.width;
	createParams.Feature.InTargetHeight = displayExt.height;
	createParams.Feature.InPerfQualityValue = ToNgxQuality(m);
	createParams.InFeatureCreateFlags =
		NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
		NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
		NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
	createParams.InEnableOutputSubrects = false;

	const NVSDK_NGX_Result res = NGX_VULKAN_CREATE_DLSS_EXT1(
		ctx.device, cmd, 1u, 1u, &dlssHandle, ngxParams, &createParams
	);
	if (!NVSDK_NGX_SUCCEED(res) || dlssHandle == nullptr) {
		LOG_L(L_WARNING, "[VkDlss] NGX_VULKAN_CREATE_DLSS_EXT1 failed (0x%08X) for %ux%u -> %ux%u (%s); falling back to TAAU",
			static_cast<unsigned int>(res), renderExt.width, renderExt.height, displayExt.width, displayExt.height, ModeName(m));
		dlssHandle = nullptr;
		ngxDlssSupported = false;
		return false;
	}

	featureMode = m;
	featureRenderExtent = renderExt;
	featureDisplayExtent = displayExt;
	pendingReset = true;
	LOG("[VkDlss] Created NGX DLSS Preset K Transformer feature: %ux%u -> %ux%u (%s)",
		renderExt.width, renderExt.height, displayExt.width, displayExt.height, ModeName(m));
	return true;
#else
	(void)ctx; (void)cmd; (void)renderExt; (void)displayExt; (void)m;
	return false;
#endif
}

bool VkDlss::EnsureFeatureRR(
	const VkContext& ctx,
	VkCommandBuffer cmd,
	VkExtent2D renderExt,
	VkExtent2D displayExt,
	DlssMode m
)
{
#ifdef RECOIL_HAS_NVSDK_NGX
	if (!IsNgxRrActive() || m == DlssMode::Off || renderExt.width == 0 || renderExt.height == 0
	 || displayExt.width == 0 || displayExt.height == 0)
		return false;

	if (dlssHandle != nullptr) {
		if (ctx.fn.vkDeviceWaitIdle != nullptr)
			ctx.fn.vkDeviceWaitIdle(ctx.device);
		NVSDK_NGX_VULKAN_ReleaseFeature(dlssHandle);
		dlssHandle = nullptr;
		featureMode = DlssMode::Off;
		featureRenderExtent = { 0, 0 };
		featureDisplayExtent = { 0, 0 };
	}

	if (dlssRrHandle != nullptr
	 && rrFeatureMode == m && rrFeatureQuality == rrQuality
	 && rrFeatureRenderExtent.width == renderExt.width && rrFeatureRenderExtent.height == renderExt.height
	 && rrFeatureDisplayExtent.width == displayExt.width && rrFeatureDisplayExtent.height == displayExt.height)
	{
		return true;
	}

	if (dlssRrHandle != nullptr) {
		if (ctx.fn.vkDeviceWaitIdle != nullptr)
			ctx.fn.vkDeviceWaitIdle(ctx.device);
		NVSDK_NGX_VULKAN_ReleaseFeature(dlssRrHandle);
		dlssRrHandle = nullptr;
	}

	ApplyRrPreset(ngxParams, rrQuality);

	NVSDK_NGX_DLSSD_Create_Params createParams{};
	createParams.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
	createParams.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
	createParams.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_HW;
	createParams.InWidth = renderExt.width;
	createParams.InHeight = renderExt.height;
	createParams.InTargetWidth = displayExt.width;
	createParams.InTargetHeight = displayExt.height;
	createParams.InPerfQualityValue = ToNgxQuality(m);
	createParams.InFeatureCreateFlags =
		NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
		NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
	createParams.InEnableOutputSubrects = false;

	const NVSDK_NGX_Result res = NGX_VULKAN_CREATE_DLSSD_EXT1(
		ctx.device, cmd, 1u, 1u, &dlssRrHandle, ngxParams, &createParams
	);
	if (!NVSDK_NGX_SUCCEED(res) || dlssRrHandle == nullptr) {
		LOG_L(L_WARNING, "[VkDlss] NGX_VULKAN_CREATE_DLSSD_EXT1 failed (0x%08X) for %ux%u -> %ux%u (%s); falling back",
			static_cast<unsigned int>(res), renderExt.width, renderExt.height, displayExt.width, displayExt.height, ModeName(m));
		dlssRrHandle = nullptr;
		ngxDlssRrSupported = false;
		return false;
	}

	rrFeatureMode = m;
	rrFeatureQuality = rrQuality;
	rrFeatureRenderExtent = renderExt;
	rrFeatureDisplayExtent = displayExt;
	pendingReset = true;
	LOG("[VkDlss] Created NGX DLSS Ray Reconstruction (Preset %c Transformer) feature: %ux%u -> %ux%u (%s)",
		rrQuality ? 'F' : 'E', renderExt.width, renderExt.height, displayExt.width, displayExt.height, ModeName(m));
	return true;
#else
	(void)ctx; (void)cmd; (void)renderExt; (void)displayExt; (void)m;
	return false;
#endif
}

bool VkDlss::Evaluate(
	const VkContext& ctx,
	VkCommandBuffer cmd,
	VkImage colorImg, VkImageView colorView, VkFormat colorFmt,
	VkImage depthImg, VkImageView depthView, VkFormat depthFmt,
	VkImage motionImg, VkImageView motionView, VkFormat motionFmt,
	VkImage outImg, VkImageView outView, VkFormat outFmt,
	VkExtent2D renderExt,
	VkExtent2D displayExt,
	float frameDeltaMs
)
{
#ifdef RECOIL_HAS_NVSDK_NGX
	(void)ctx;
	if (!IsNgxActive() || dlssHandle == nullptr)
		return false;

	const VkImageSubresourceRange colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
	const VkImageSubresourceRange depthRange{ VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u };

	NVSDK_NGX_Resource_VK resColor = NVSDK_NGX_Create_ImageView_Resource_VK(
		colorView, colorImg, colorRange, colorFmt, renderExt.width, renderExt.height, false);
	NVSDK_NGX_Resource_VK resDepth = NVSDK_NGX_Create_ImageView_Resource_VK(
		depthView, depthImg, depthRange, depthFmt, renderExt.width, renderExt.height, false);
	NVSDK_NGX_Resource_VK resMotion = NVSDK_NGX_Create_ImageView_Resource_VK(
		motionView, motionImg, colorRange, motionFmt, renderExt.width, renderExt.height, false);
	NVSDK_NGX_Resource_VK resOutput = NVSDK_NGX_Create_ImageView_Resource_VK(
		outView, outImg, colorRange, outFmt, displayExt.width, displayExt.height, true);

	NVSDK_NGX_VK_DLSS_Eval_Params evalParams{};
	evalParams.Feature.pInColor = &resColor;
	evalParams.Feature.pInOutput = &resOutput;
	evalParams.Feature.InSharpness = 0.0f; // Deprecated in DLSS 3/4 Preset K Transformer
	evalParams.pInDepth = &resDepth;
	evalParams.pInMotionVectors = &resMotion;
	// BuildVulkanProjMatrix shifts geometry by (+lastJitterPxX, +lastJitterPxY) in Vulkan Y-down pixel space;
	// match DLSS motion-vector coordinate direction (+X right, +Y down) per DLSS Programming Guide §3.7.2-3.7.3.
	evalParams.InJitterOffsetX = lastJitterPxX;
	evalParams.InJitterOffsetY = lastJitterPxY;
	evalParams.InRenderSubrectDimensions = { renderExt.width, renderExt.height };
	evalParams.InReset = pendingReset ? 1 : 0;
	// Our gMotion stores (prevUV - currUV) in [0..1] UV space -> scale to render-pixel space for MVLowRes
	evalParams.InMVScaleX = static_cast<float>(renderExt.width);
	evalParams.InMVScaleY = static_cast<float>(renderExt.height);
	evalParams.InPreExposure = 1.0f;
	evalParams.InExposureScale = 1.0f;
	evalParams.InFrameTimeDeltaInMsec = std::clamp(frameDeltaMs, 0.5f, 250.0f);

	const NVSDK_NGX_Result res = NGX_VULKAN_EVALUATE_DLSS_EXT(cmd, dlssHandle, ngxParams, &evalParams);
	pendingReset = false;
	return NVSDK_NGX_SUCCEED(res);
#else
	(void)ctx; (void)cmd; (void)colorImg; (void)colorView; (void)colorFmt;
	(void)depthImg; (void)depthView; (void)depthFmt; (void)motionImg; (void)motionView; (void)motionFmt;
	(void)outImg; (void)outView; (void)outFmt; (void)renderExt; (void)displayExt; (void)frameDeltaMs;
	return false;
#endif
}

bool VkDlss::EvaluateRR(
	const VkContext& ctx,
	VkCommandBuffer cmd,
	VkImage colorImg, VkImageView colorView, VkFormat colorFmt,
	VkImage diffAlbedoImg, VkImageView diffAlbedoView, VkFormat diffAlbedoFmt,
	VkImage specAlbedoImg, VkImageView specAlbedoView, VkFormat specAlbedoFmt,
	VkImage normalRoughImg, VkImageView normalRoughView, VkFormat normalRoughFmt,
	VkImage depthImg, VkImageView depthView, VkFormat depthFmt,
	VkImage motionImg, VkImageView motionView, VkFormat motionFmt,
	VkImage specHitDistImg, VkImageView specHitDistView, VkFormat specHitDistFmt,
	VkImage preTransImg, VkImageView preTransView, VkFormat preTransFmt,
	const float worldToViewMat[16],
	const float viewToClipMat[16],
	VkImage outImg, VkImageView outView, VkFormat outFmt,
	VkExtent2D renderExt,
	VkExtent2D displayExt,
	float frameDeltaMs
)
{
#ifdef RECOIL_HAS_NVSDK_NGX
	(void)ctx;
	if (!IsNgxRrActive() || dlssRrHandle == nullptr)
		return false;

	const VkImageSubresourceRange colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
	const VkImageSubresourceRange depthRange{ VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u };

	NVSDK_NGX_Resource_VK resColor = NVSDK_NGX_Create_ImageView_Resource_VK(
		colorView, colorImg, colorRange, colorFmt, renderExt.width, renderExt.height, false);
	NVSDK_NGX_Resource_VK resDiffAlbedo = NVSDK_NGX_Create_ImageView_Resource_VK(
		diffAlbedoView, diffAlbedoImg, colorRange, diffAlbedoFmt, renderExt.width, renderExt.height, false);
	NVSDK_NGX_Resource_VK resSpecAlbedo = NVSDK_NGX_Create_ImageView_Resource_VK(
		specAlbedoView, specAlbedoImg, colorRange, specAlbedoFmt, renderExt.width, renderExt.height, false);
	NVSDK_NGX_Resource_VK resNormalRough = NVSDK_NGX_Create_ImageView_Resource_VK(
		normalRoughView, normalRoughImg, colorRange, normalRoughFmt, renderExt.width, renderExt.height, false);
	NVSDK_NGX_Resource_VK resDepth = NVSDK_NGX_Create_ImageView_Resource_VK(
		depthView, depthImg, depthRange, depthFmt, renderExt.width, renderExt.height, false);
	NVSDK_NGX_Resource_VK resMotion = NVSDK_NGX_Create_ImageView_Resource_VK(
		motionView, motionImg, colorRange, motionFmt, renderExt.width, renderExt.height, false);
	NVSDK_NGX_Resource_VK resSpecHitDist = NVSDK_NGX_Create_ImageView_Resource_VK(
		specHitDistView, specHitDistImg, colorRange, specHitDistFmt, renderExt.width, renderExt.height, false);
	NVSDK_NGX_Resource_VK resPreTrans{};
	if (preTransView != VK_NULL_HANDLE) {
		resPreTrans = NVSDK_NGX_Create_ImageView_Resource_VK(
			preTransView, preTransImg, colorRange, preTransFmt, renderExt.width, renderExt.height, false);
	}
	NVSDK_NGX_Resource_VK resOutput = NVSDK_NGX_Create_ImageView_Resource_VK(
		outView, outImg, colorRange, outFmt, displayExt.width, displayExt.height, true);

	float w2v[16]{};
	float v2c[16]{};
	std::memcpy(w2v, worldToViewMat, sizeof(w2v));
	std::memcpy(v2c, viewToClipMat, sizeof(v2c));

	NVSDK_NGX_VK_DLSSD_Eval_Params evalParams{};
	evalParams.pInColor = &resColor;
	evalParams.pInOutput = &resOutput;
	evalParams.pInDiffuseAlbedo = &resDiffAlbedo;
	evalParams.pInSpecularAlbedo = &resSpecAlbedo;
	evalParams.pInNormals = &resNormalRough;
	evalParams.pInRoughness = &resNormalRough;
	evalParams.pInDepth = &resDepth;
	evalParams.pInMotionVectors = &resMotion;
	evalParams.pInSpecularHitDistance = &resSpecHitDist;
	evalParams.pInColorBeforeTransparency = (preTransView != VK_NULL_HANDLE) ? &resPreTrans : nullptr;
	evalParams.pInWorldToViewMatrix = w2v;
	evalParams.pInViewToClipMatrix = v2c;
	evalParams.InJitterOffsetX = lastJitterPxX;
	evalParams.InJitterOffsetY = lastJitterPxY;
	evalParams.InRenderSubrectDimensions = { renderExt.width, renderExt.height };
	evalParams.InReset = pendingReset ? 1 : 0;
	evalParams.InMVScaleX = static_cast<float>(renderExt.width);
	evalParams.InMVScaleY = static_cast<float>(renderExt.height);
	evalParams.InPreExposure = 1.0f;
	evalParams.InExposureScale = 1.0f;
	evalParams.InToneMapperType = NVSDK_NGX_TONEMAPPER_STRING;
	evalParams.InFrameTimeDeltaInMsec = std::clamp(frameDeltaMs, 0.5f, 250.0f);

	const NVSDK_NGX_Result res = NGX_VULKAN_EVALUATE_DLSSD_EXT(cmd, dlssRrHandle, ngxParams, &evalParams);
	pendingReset = false;
	return NVSDK_NGX_SUCCEED(res);
#else
	(void)ctx; (void)cmd;
	(void)colorImg; (void)colorView; (void)colorFmt;
	(void)diffAlbedoImg; (void)diffAlbedoView; (void)diffAlbedoFmt;
	(void)specAlbedoImg; (void)specAlbedoView; (void)specAlbedoFmt;
	(void)normalRoughImg; (void)normalRoughView; (void)normalRoughFmt;
	(void)depthImg; (void)depthView; (void)depthFmt;
	(void)motionImg; (void)motionView; (void)motionFmt;
	(void)specHitDistImg; (void)specHitDistView; (void)specHitDistFmt;
	(void)preTransImg; (void)preTransView; (void)preTransFmt;
	(void)worldToViewMat; (void)viewToClipMat;
	(void)outImg; (void)outView; (void)outFmt;
	(void)renderExt; (void)displayExt; (void)frameDeltaMs;
	return false;
#endif
}

VkExtent2D VkDlss::CalcRenderExtent(VkExtent2D display, DlssMode m)
{
	float scale = 1.0f;
	switch (m) {
		case DlssMode::Quality:     scale = 0.6667f; break;
		case DlssMode::Balanced:    scale = 0.58f;   break;
		case DlssMode::Performance: scale = 0.50f;   break;
		case DlssMode::DLAA:
		case DlssMode::Off:
		default:                    scale = 1.0f;    break;
	}
	uint32_t rw = std::max(64u, static_cast<uint32_t>(display.width * scale) & ~1u);
	uint32_t rh = std::max(64u, static_cast<uint32_t>(display.height * scale) & ~1u);
	return { rw, rh };
}

const char* VkDlss::ModeName(DlssMode m)
{
	switch (m) {
		case DlssMode::Off:         return "Off";
		case DlssMode::DLAA:        return "DLAA";
		case DlssMode::Quality:     return "Quality";
		case DlssMode::Balanced:    return "Balanced";
		case DlssMode::Performance: return "Performance";
		default:                    return "Off";
	}
}

void VkDlss::Configure(VkExtent2D display, DlssMode m, bool enableRr, bool quality)
{
	if (display.width != displayExtent.width || display.height != displayExtent.height || m != mode || enableRr != rrActive || quality != rrQuality)
		pendingReset = true;
	displayExtent = display;
	mode = m;
	rrActive = enableRr;
	rrQuality = quality;
	renderExtent = CalcRenderExtent(display, m);
}

void VkDlss::AdvanceJitter(float& outJitterX, float& outJitterY)
{
	if (mode == DlssMode::Off || renderExtent.width == 0 || renderExtent.height == 0) {
		outJitterX = 0.0f;
		outJitterY = 0.0f;
		lastJitterPxX = 0.0f;
		lastJitterPxY = 0.0f;
		return;
	}

	// NVIDIA recommends 8 * scaleFactor^2 Halton phases, but many more for Ray Reconstruction
	const float scaleRatio = static_cast<float>(displayExtent.width) / static_cast<float>(std::max(1u, renderExtent.width));
	const uint32_t rawPhases = static_cast<uint32_t>(std::ceil(8.0f * scaleRatio * scaleRatio));
	const uint32_t phaseCount = rrActive
		? (rrQuality ? 128u : std::clamp(rawPhases, 32u, 64u))
		: std::clamp(rawPhases, 8u, 32u);
	const uint32_t phase = (jitterIndex % phaseCount) + 1u;
	++jitterIndex;

	// Sub-pixel jitter in [-0.5, +0.5] render pixel units -> converted to NDC [-1, 1]
	lastJitterPxX = Halton(phase, 2) - 0.5f;
	lastJitterPxY = Halton(phase, 3) - 0.5f;
	outJitterX = (lastJitterPxX * 2.0f) / static_cast<float>(renderExtent.width);
	outJitterY = (lastJitterPxY * 2.0f) / static_cast<float>(renderExtent.height);
}

} // namespace RecoilVk

#endif // HEADLESS
