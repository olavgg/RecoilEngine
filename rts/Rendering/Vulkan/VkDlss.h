/*-------------------------------------------------------------------------
 *
 * VkDlss.h
 *	  Optional NVIDIA DLSS 4 Super Resolution and Ray Reconstruction wrapper.
 *
 * Supports four quality presets (DLAA, Quality, Balanced, Performance) plus
 * AI denoising (Ray Reconstruction, Preset E, or F for quality) when RTX Path Tracing is active.
 * If the NGX SDK or NVIDIA driver libraries are not installed, all calls
 * become safe no-ops and CVkRenderer automatically falls back to its built-in
 * Halton temporal anti-aliasing / upscaler (vk_taau.comp).
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#pragma once

#include "VkContext.h"
#include <cstdint>
#include <string>

struct NVSDK_NGX_Parameter;
struct NVSDK_NGX_Handle;

namespace RecoilVk {

enum class DlssMode : int {
	Off         = 0,
	DLAA        = 1, // 100% native res AI AA (Preset K Transformer)
	Quality     = 2, // 67% internal res -> 100% display
	Balanced    = 3, // 58% internal res -> 100% display
	Performance = 4, // 50% internal res -> 100% display
};

struct VkDlss {
	bool ngxRuntimeLoaded = false;
	bool ngxDlssBinaryFound = false;
	bool initAttempted = false;
	bool ngxSdkInitialized = false;
	bool ngxDlssSupported = false;
	bool ngxDlssRrSupported = false;
	bool ngxFrameGenCapable = false;
	bool rrActive = false;
	bool rrQuality = false; // for path tracing in quality mode

	NVSDK_NGX_Parameter* ngxParams = nullptr;
	NVSDK_NGX_Handle* dlssHandle = nullptr;
	NVSDK_NGX_Handle* dlssRrHandle = nullptr;

	DlssMode mode = DlssMode::Off;
	DlssMode featureMode = DlssMode::Off;
	DlssMode rrFeatureMode = DlssMode::Off;
	bool rrFeatureQuality = false;
	VkExtent2D displayExtent{0, 0};
	VkExtent2D renderExtent{0, 0};
	VkExtent2D featureRenderExtent{0, 0};
	VkExtent2D featureDisplayExtent{0, 0};
	VkExtent2D rrFeatureRenderExtent{0, 0};
	VkExtent2D rrFeatureDisplayExtent{0, 0};
	uint32_t jitterIndex = 0;
	float lastJitterPxX = 0.0f;
	float lastJitterPxY = 0.0f;
	bool pendingReset = true;

	void Init(const VkContext& ctx, const std::string& appDataPath);
	void Destroy(const VkContext& ctx);

	bool IsNgxActive() const { return ngxSdkInitialized && ngxDlssSupported && ngxParams != nullptr; }
	bool IsNgxRrActive() const { return ngxSdkInitialized && ngxDlssRrSupported && ngxParams != nullptr; }
	void RequestReset() { pendingReset = true; }

	bool EnsureFeature(
		const VkContext& ctx,
		VkCommandBuffer cmd,
		VkExtent2D renderExt,
		VkExtent2D displayExt,
		DlssMode m
	);

	bool EnsureFeatureRR(
		const VkContext& ctx,
		VkCommandBuffer cmd,
		VkExtent2D renderExt,
		VkExtent2D displayExt,
		DlssMode m
	);

	bool Evaluate(
		const VkContext& ctx,
		VkCommandBuffer cmd,
		VkImage colorImg, VkImageView colorView, VkFormat colorFmt,
		VkImage depthImg, VkImageView depthView, VkFormat depthFmt,
		VkImage motionImg, VkImageView motionView, VkFormat motionFmt,
		VkImage outImg, VkImageView outView, VkFormat outFmt,
		VkExtent2D renderExt,
		VkExtent2D displayExt,
		float frameDeltaMs
	);

	bool EvaluateRR(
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
	);

	static VkExtent2D CalcRenderExtent(VkExtent2D display, DlssMode m);
	static const char* ModeName(DlssMode m);

	void Configure(VkExtent2D display, DlssMode m, bool enableRr = false, bool quality = false);
	void AdvanceJitter(float& outJitterX, float& outJitterY);
};

} // namespace RecoilVk
