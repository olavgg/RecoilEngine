/*-------------------------------------------------------------------------
 *
 * VkContext.cpp
 *	  Vulkan instance/device initialization, feature detection, and barriers.
 *
 * Overview for newcomers:
 *	  - Picks the best available GPU (preferring discrete GPUs with Vulkan 1.4
 *		and hardware ray tracing when present).
 *	  - Enables only the extensions the driver actually advertises (ray query,
 *		acceleration structures, mesh shaders, swapchain colorspace, HDR
 *		metadata, and optional NVIDIA NGX/DLSS extensions).
 *	  - Loads/saves VkPipelineCache to disk so repeat launches skip shader
 *		recompilation.
 *	  - Provides TransitionImage() and BeginOneShot()/EndOneShot() so other
 *		files can express layout changes without repeating barrier boilerplate.
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef HEADLESS

#include "VkContext.h"
#include "System/Log/ILog.h"

#ifdef RECOIL_HAS_NVSDK_NGX
#include <nvsdk_ngx_vk.h>
#endif

#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace RecoilVk {

static VKAPI_ATTR VkBool32 VKAPI_CALL VkDebugCallback(
	VkDebugUtilsMessageSeverityFlagBitsEXT severity,
	VkDebugUtilsMessageTypeFlagsEXT /*type*/,
	const VkDebugUtilsMessengerCallbackDataEXT* data,
	void* /*userData*/
) {
	if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
		LOG_L(L_ERROR, "[Vulkan] %s", data->pMessage);
	} else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
		LOG_L(L_WARNING, "[Vulkan] %s", data->pMessage);
	}
	return VK_FALSE;
}

static bool HasDeviceExtension(const VkFuncs& fn, VkPhysicalDevice dev, const char* name)
{
	uint32_t count = 0;
	fn.vkEnumerateDeviceExtensionProperties(dev, nullptr, &count, nullptr);
	if (count == 0)
		return false;
	std::vector<VkExtensionProperties> props(count);
	fn.vkEnumerateDeviceExtensionProperties(dev, nullptr, &count, props.data());
	for (const auto& p : props) {
		if (std::strcmp(p.extensionName, name) == 0)
			return true;
	}
	return false;
}

static bool HasInstanceExtension(const VkFuncs& fn, const char* name)
{
	if (fn.vkEnumerateInstanceExtensionProperties == nullptr)
		return false;
	uint32_t count = 0;
	fn.vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
	if (count == 0)
		return false;
	std::vector<VkExtensionProperties> props(count);
	fn.vkEnumerateInstanceExtensionProperties(nullptr, &count, props.data());
	for (const auto& p : props) {
		if (std::strcmp(p.extensionName, name) == 0)
			return true;
	}
	return false;
}

static bool HasValidationLayer(const VkFuncs& fn)
{
	if (fn.vkEnumerateInstanceLayerProperties == nullptr)
		return false;
	uint32_t count = 0;
	fn.vkEnumerateInstanceLayerProperties(&count, nullptr);
	if (count == 0)
		return false;
	std::vector<VkLayerProperties> layers(count);
	fn.vkEnumerateInstanceLayerProperties(&count, layers.data());
	for (const auto& l : layers) {
		if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0)
			return true;
	}
	return false;
}

bool VkContext::Init(bool enableValidation)
{
	if (initialized)
		return true;

	if (!fn.LoadLibrary()) {
		LOG_L(L_WARNING, "[Vulkan] libvulkan not found; staying on OpenGL");
		return false;
	}

	uint32_t loaderVersion = VK_API_VERSION_1_0;
	if (fn.vkEnumerateInstanceVersion != nullptr)
		fn.vkEnumerateInstanceVersion(&loaderVersion);

	if (loaderVersion < VK_API_VERSION_1_3) {
		LOG_L(L_WARNING, "[Vulkan] Loader version %u.%u.%u < 1.3 (required for SPIR-V 1.6); staying on OpenGL",
			VK_API_VERSION_MAJOR(loaderVersion),
			VK_API_VERSION_MINOR(loaderVersion),
			VK_API_VERSION_PATCH(loaderVersion));
		fn.UnloadLibrary();
		return false;
	}

	// Target Vulkan 1.4 when loader supports it, falling back to 1.3
	apiVersion = (loaderVersion >= VK_API_VERSION_1_4) ? VK_API_VERSION_1_4 : VK_API_VERSION_1_3;

	std::vector<const char*> instExts;
	std::vector<const char*> instLayers;

	if (HasInstanceExtension(fn, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME))
		instExts.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
	if (HasInstanceExtension(fn, VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME))
		instExts.push_back(VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME);
	if (HasInstanceExtension(fn, VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME))
		instExts.push_back(VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME);
#ifdef RECOIL_HAS_NVSDK_NGX
	{
		// Ask NVIDIA NGX which Vulkan instance extensions DLSS & DLSS-RR require
		const NVSDK_NGX_Feature kNgxFeatures[2] = {
			NVSDK_NGX_Feature_SuperSampling,
			NVSDK_NGX_Feature_RayReconstruction
		};
		for (NVSDK_NGX_Feature feat : kNgxFeatures) {
			NVSDK_NGX_FeatureDiscoveryInfo disc{};
			disc.SDKVersion = NVSDK_NGX_Version_API;
			disc.FeatureID = feat;
			disc.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
			disc.Identifier.v.ProjectDesc.ProjectId = "a4f3b6e2-9c1d-4d70-8a5e-2b7e8c9d0e1f";
			disc.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
			disc.Identifier.v.ProjectDesc.EngineVersion = "1.0";
			disc.ApplicationDataPath = L"/tmp";
			uint32_t ngxInstExtCount = 0;
			VkExtensionProperties* ngxInstExts = nullptr;
			if (NVSDK_NGX_SUCCEED(NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&disc, &ngxInstExtCount, &ngxInstExts)) && ngxInstExts != nullptr) {
				for (uint32_t i = 0; i < ngxInstExtCount; ++i) {
					const char* req = ngxInstExts[i].extensionName;
					bool already = false;
					for (const char* e : instExts) {
						if (std::strcmp(e, req) == 0) { already = true; break; }
					}
					if (!already && HasInstanceExtension(fn, req))
						instExts.push_back(req);
				}
			}
		}
	}
#endif
	if (HasInstanceExtension(fn, VK_KHR_SURFACE_EXTENSION_NAME)) {
		instExts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
		hasSurface = true;
		if (HasInstanceExtension(fn, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME)) {
			instExts.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
			hasSwapchainColorspace = true;
		}
		static const char* const kPlatformSurfaceExts[] = {
			"VK_KHR_xlib_surface",
			"VK_KHR_xcb_surface",
			"VK_KHR_wayland_surface",
			"VK_KHR_win32_surface",
		};
		for (const char* ext : kPlatformSurfaceExts) {
			if (HasInstanceExtension(fn, ext))
				instExts.push_back(ext);
		}
	}

	bool useValidation = enableValidation && HasValidationLayer(fn) && HasInstanceExtension(fn, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
	if (useValidation) {
		instLayers.push_back("VK_LAYER_KHRONOS_validation");
		instExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
	}

	VkApplicationInfo appInfo{};
	appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
	appInfo.pApplicationName = "Beyond All Reason";
	appInfo.applicationVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
	appInfo.pEngineName = "RecoilEngine";
	appInfo.engineVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
	appInfo.apiVersion = apiVersion;

	VkDebugUtilsMessengerCreateInfoEXT dbgCi{};
	dbgCi.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
	dbgCi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
	dbgCi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
	dbgCi.pfnUserCallback = VkDebugCallback;

	VkInstanceCreateInfo instCi{};
	instCi.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	instCi.pNext = useValidation ? &dbgCi : nullptr;
	instCi.pApplicationInfo = &appInfo;
	instCi.enabledLayerCount = static_cast<uint32_t>(instLayers.size());
	instCi.ppEnabledLayerNames = instLayers.data();
	instCi.enabledExtensionCount = static_cast<uint32_t>(instExts.size());
	instCi.ppEnabledExtensionNames = instExts.data();

	if (fn.vkCreateInstance(&instCi, nullptr, &instance) != VK_SUCCESS) {
		LOG_L(L_ERROR, "[Vulkan] vkCreateInstance failed");
		Destroy();
		return false;
	}

	if (!fn.LoadInstanceFuncs(instance)) {
		LOG_L(L_ERROR, "[Vulkan] Failed to load instance functions");
		Destroy();
		return false;
	}

	if (useValidation && fn.vkCreateDebugUtilsMessengerEXT != nullptr)
		fn.vkCreateDebugUtilsMessengerEXT(instance, &dbgCi, nullptr, &debugMessenger);

	// Select best discrete GPU supporting Vulkan 1.3+ and graphics+compute
	uint32_t devCount = 0;
	fn.vkEnumeratePhysicalDevices(instance, &devCount, nullptr);
	if (devCount == 0) {
		LOG_L(L_WARNING, "[Vulkan] No Vulkan physical devices found");
		Destroy();
		return false;
	}

	std::vector<VkPhysicalDevice> devices(devCount);
	fn.vkEnumeratePhysicalDevices(instance, &devCount, devices.data());

	int bestScore = -1;
	for (VkPhysicalDevice dev : devices) {
		VkPhysicalDeviceProperties props{};
		fn.vkGetPhysicalDeviceProperties(dev, &props);
		if (props.apiVersion < VK_API_VERSION_1_3)
			continue;

		uint32_t qCount = 0;
		fn.vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, nullptr);
		std::vector<VkQueueFamilyProperties> qProps(qCount);
		fn.vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, qProps.data());

		uint32_t gfxFam = UINT32_MAX;
		for (uint32_t qi = 0; qi < qCount; ++qi) {
			if ((qProps[qi].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
				gfxFam = qi;
				break;
			}
		}
		if (gfxFam == UINT32_MAX)
			continue;

		int score = 0;
		if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
			score += 10000;
		else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
			score += 1000;
		if (props.apiVersion >= VK_API_VERSION_1_4)
			score += 500;
		else if (props.apiVersion >= VK_API_VERSION_1_3)
			score += 200;
		if (HasDeviceExtension(fn, dev, VK_KHR_RAY_QUERY_EXTENSION_NAME))
			score += 300;
		if (HasDeviceExtension(fn, dev, VK_EXT_MESH_SHADER_EXTENSION_NAME))
			score += 100;

		if (score > bestScore) {
			bestScore = score;
			physicalDevice = dev;
			deviceProps = props;
			graphicsFamily = gfxFam;
		}
	}

	if (physicalDevice == VK_NULL_HANDLE) {
		LOG_L(L_WARNING, "[Vulkan] No Vulkan 1.2+ graphics/compute GPU with dynamicRendering & synchronization2 found");
		Destroy();
		return false;
	}

	const bool useCore13 = (deviceProps.apiVersion >= VK_API_VERSION_1_3);

	fn.vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProps);
	deviceName = deviceProps.deviceName;
	deviceLocalVramKB = 0;
	for (uint32_t h = 0; h < memProps.memoryHeapCount; ++h) {
		if ((memProps.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
			deviceLocalVramKB += memProps.memoryHeaps[h].size / 1024ull;
	}
	// Without resizable BAR only a window of 256 MB is host-visible, which the driver needs for itself
	hasHostVisibleVram = false;
	for (uint32_t t = 0; t < memProps.memoryTypeCount; ++t) {
		constexpr VkMemoryPropertyFlags wanted = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
		const VkDeviceSize heapSize = memProps.memoryHeaps[memProps.memoryTypes[t].heapIndex].size;
		if ((memProps.memoryTypes[t].propertyFlags & wanted) == wanted && heapSize >= (4ull << 30u))
			hasHostVisibleVram = true;
	}
	LOG("[Vulkan] CPU-writable video memory: %s", hasHostVisibleVram ? "yes" : "no");

	// Query supported features
	VkPhysicalDeviceFeatures2 supportedFeatures{};
	supportedFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

	VkPhysicalDeviceVulkan11Features supported11{};
	supported11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
	supportedFeatures.pNext = &supported11;

	VkPhysicalDeviceVulkan12Features supported12{};
	supported12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
	supported11.pNext = &supported12;

	VkPhysicalDeviceVulkan13Features supported13{};
	supported13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

	VkPhysicalDeviceDynamicRenderingFeaturesKHR supportedDynRendKHR{};
	supportedDynRendKHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR;
	VkPhysicalDeviceSynchronization2FeaturesKHR supportedSync2KHR{};
	supportedSync2KHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR;

	VkPhysicalDeviceAccelerationStructureFeaturesKHR supportedAS{};
	supportedAS.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
	VkPhysicalDeviceRayQueryFeaturesKHR supportedRQ{};
	supportedRQ.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
	VkPhysicalDeviceMeshShaderFeaturesEXT supportedMS{};
	supportedMS.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;

	const bool extAS = HasDeviceExtension(fn, physicalDevice, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)
		&& HasDeviceExtension(fn, physicalDevice, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
	const bool extRQ = HasDeviceExtension(fn, physicalDevice, VK_KHR_RAY_QUERY_EXTENSION_NAME);
	const bool extMS = HasDeviceExtension(fn, physicalDevice, VK_EXT_MESH_SHADER_EXTENSION_NAME);

	VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT unusedAttachments{};
	unusedAttachments.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT;
	const bool extUnusedAttachments = HasDeviceExtension(fn, physicalDevice, VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME);

	void** tail = &supported12.pNext;
	if (useCore13) {
		*tail = &supported13;
		tail = &supported13.pNext;
	} else {
		*tail = &supportedDynRendKHR;
		tail = &supportedDynRendKHR.pNext;
		*tail = &supportedSync2KHR;
		tail = &supportedSync2KHR.pNext;
	}
	if (extAS) { *tail = &supportedAS; tail = &supportedAS.pNext; }
	if (extRQ) { *tail = &supportedRQ; tail = &supportedRQ.pNext; }
	if (extMS) { *tail = &supportedMS; tail = &supportedMS.pNext; }
	if (extUnusedAttachments) { *tail = &unusedAttachments; tail = &unusedAttachments.pNext; }

	fn.vkGetPhysicalDeviceFeatures2(physicalDevice, &supportedFeatures);

	const bool hasDynRend = useCore13 ? (supported13.dynamicRendering == VK_TRUE) : (supportedDynRendKHR.dynamicRendering == VK_TRUE);
	const bool hasSync2   = useCore13 ? (supported13.synchronization2 == VK_TRUE) : (supportedSync2KHR.synchronization2 == VK_TRUE);
	if (!hasDynRend || !hasSync2) {
		LOG_L(L_WARNING, "[Vulkan] GPU lacks dynamicRendering or synchronization2");
		Destroy();
		return false;
	}

	// Build enabled extensions & feature chain
	std::vector<const char*> devExts;
	if (!useCore13) {
		devExts.push_back(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
		devExts.push_back(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
	}
#ifndef _WIN32
	if (HasDeviceExtension(fn, physicalDevice, VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME)
		&& HasDeviceExtension(fn, physicalDevice, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME))
	{
		devExts.push_back(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME);
		devExts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
		hasExternalMemoryFd = true;
	}
	if (HasDeviceExtension(fn, physicalDevice, VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME)
		&& HasDeviceExtension(fn, physicalDevice, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME))
	{
		devExts.push_back(VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME);
		devExts.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
		hasExternalSemaphoreFd = true;
	}
#endif

	hasBindless = supported12.descriptorIndexing
		&& supported12.shaderSampledImageArrayNonUniformIndexing
		&& supported12.descriptorBindingSampledImageUpdateAfterBind
		&& supported12.descriptorBindingPartiallyBound
		&& supported12.runtimeDescriptorArray;

	hasAccelStruct = extAS && supportedAS.accelerationStructure && supported12.bufferDeviceAddress;
	hasRayQuery = hasAccelStruct && extRQ && supportedRQ.rayQuery;
	hasMeshShader = extMS && supportedMS.taskShader && supportedMS.meshShader;
	hasTessellation = (supportedFeatures.features.tessellationShader == VK_TRUE);
	hasUnusedAttachments = extUnusedAttachments && unusedAttachments.dynamicRenderingUnusedAttachments;

	if (hasAccelStruct) {
		devExts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
		devExts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
	}
	if (hasRayQuery)
		devExts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
	if (hasMeshShader)
		devExts.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
	if (hasUnusedAttachments)
		devExts.push_back(VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME);

	if (hasSurface && HasDeviceExtension(fn, physicalDevice, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
		devExts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
		hasSwapchain = true;
		if (HasDeviceExtension(fn, physicalDevice, VK_EXT_HDR_METADATA_EXTENSION_NAME)) {
			devExts.push_back(VK_EXT_HDR_METADATA_EXTENSION_NAME);
			hasHdrMetadata = true;
		}
	}

	if (HasDeviceExtension(fn, physicalDevice, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME))
		devExts.push_back(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
	if (HasDeviceExtension(fn, physicalDevice, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME))
		devExts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
	if (HasDeviceExtension(fn, physicalDevice, VK_NVX_BINARY_IMPORT_EXTENSION_NAME)
		&& HasDeviceExtension(fn, physicalDevice, VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME))
	{
		devExts.push_back(VK_NVX_BINARY_IMPORT_EXTENSION_NAME);
		devExts.push_back(VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME);
		hasNvxDlssExts = true;
	}
#ifdef RECOIL_HAS_NVSDK_NGX
	if (deviceProps.vendorID == 0x10DE) {
		const NVSDK_NGX_Feature kNgxFeatures[2] = {
			NVSDK_NGX_Feature_SuperSampling,
			NVSDK_NGX_Feature_RayReconstruction
		};
		for (NVSDK_NGX_Feature feat : kNgxFeatures) {
			NVSDK_NGX_FeatureDiscoveryInfo disc{};
			disc.SDKVersion = NVSDK_NGX_Version_API;
			disc.FeatureID = feat;
			disc.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
			disc.Identifier.v.ProjectDesc.ProjectId = "a4f3b6e2-9c1d-4d70-8a5e-2b7e8c9d0e1f";
			disc.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
			disc.Identifier.v.ProjectDesc.EngineVersion = "1.0";
			disc.ApplicationDataPath = L"/tmp";
			uint32_t ngxDevExtCount = 0;
			VkExtensionProperties* ngxDevExts = nullptr;
			if (NVSDK_NGX_SUCCEED(NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(instance, physicalDevice, &disc, &ngxDevExtCount, &ngxDevExts)) && ngxDevExts != nullptr) {
				for (uint32_t i = 0; i < ngxDevExtCount; ++i) {
					const char* req = ngxDevExts[i].extensionName;
					bool already = false;
					for (const char* e : devExts) {
						if (std::strcmp(e, req) == 0) { already = true; break; }
					}
					if (!already && HasDeviceExtension(fn, physicalDevice, req))
						devExts.push_back(req);
				}
			}
		}
	}
#endif

	hasAnisotropy = (supportedFeatures.features.samplerAnisotropy == VK_TRUE);
	maxAnisotropy = hasAnisotropy ? std::min(16.0f, deviceProps.limits.maxSamplerAnisotropy) : 1.0f;
	hasMultiDrawIndirect = (supportedFeatures.features.multiDrawIndirect == VK_TRUE);
	hasGeometryShader = (supportedFeatures.features.geometryShader == VK_TRUE);
	hasWideLines = (supportedFeatures.features.wideLines == VK_TRUE);
	hasFillModeNonSolid = (supportedFeatures.features.fillModeNonSolid == VK_TRUE);
	hasLogicOp = (supportedFeatures.features.logicOp == VK_TRUE);
	hasShaderClipDistance = (supportedFeatures.features.shaderClipDistance == VK_TRUE);
	hasShaderDrawParameters = (supported11.shaderDrawParameters == VK_TRUE);

	VkPhysicalDeviceFeatures2 enabledFeatures{};
	enabledFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
	enabledFeatures.features.samplerAnisotropy = hasAnisotropy ? VK_TRUE : VK_FALSE;
	enabledFeatures.features.multiDrawIndirect = supportedFeatures.features.multiDrawIndirect;
	enabledFeatures.features.drawIndirectFirstInstance = supportedFeatures.features.drawIndirectFirstInstance;
	enabledFeatures.features.shaderInt64 = supportedFeatures.features.shaderInt64;
	enabledFeatures.features.depthClamp = supportedFeatures.features.depthClamp;
	enabledFeatures.features.tessellationShader = hasTessellation ? VK_TRUE : VK_FALSE;
	enabledFeatures.features.geometryShader = hasGeometryShader ? VK_TRUE : VK_FALSE;
	enabledFeatures.features.wideLines = hasWideLines ? VK_TRUE : VK_FALSE;
	enabledFeatures.features.fillModeNonSolid = hasFillModeNonSolid ? VK_TRUE : VK_FALSE;
	enabledFeatures.features.logicOp = hasLogicOp ? VK_TRUE : VK_FALSE;
	enabledFeatures.features.shaderClipDistance = hasShaderClipDistance ? VK_TRUE : VK_FALSE;
	enabledFeatures.features.independentBlend = supportedFeatures.features.independentBlend;
	enabledFeatures.features.dualSrcBlend = supportedFeatures.features.dualSrcBlend;
	enabledFeatures.features.largePoints = supportedFeatures.features.largePoints;
	enabledFeatures.features.vertexPipelineStoresAndAtomics = supportedFeatures.features.vertexPipelineStoresAndAtomics;
	enabledFeatures.features.fragmentStoresAndAtomics = supportedFeatures.features.fragmentStoresAndAtomics;

	VkPhysicalDeviceVulkan11Features enabled11{};
	enabled11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
	enabled11.shaderDrawParameters = hasShaderDrawParameters ? VK_TRUE : VK_FALSE;

	VkPhysicalDeviceVulkan12Features enabled12{};
	enabled12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
	enabled12.bufferDeviceAddress = supported12.bufferDeviceAddress;
	enabled12.separateDepthStencilLayouts = supported12.separateDepthStencilLayouts;
	hasSeparateDepthStencilLayouts = (supported12.separateDepthStencilLayouts == VK_TRUE);
	if (hasBindless) {
		enabled12.descriptorIndexing = VK_TRUE;
		enabled12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
		enabled12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
		enabled12.descriptorBindingPartiallyBound = VK_TRUE;
		enabled12.runtimeDescriptorArray = VK_TRUE;
	}
	enabledFeatures.pNext = &enabled11;
	enabled11.pNext = &enabled12;

	VkPhysicalDeviceVulkan13Features enabled13{};
	enabled13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
	enabled13.dynamicRendering = VK_TRUE;
	enabled13.synchronization2 = VK_TRUE;
	enabled13.shaderDemoteToHelperInvocation = supported13.shaderDemoteToHelperInvocation; // what discard compiles to
	enabled13.maintenance4 = supported13.maintenance4;

	VkPhysicalDeviceDynamicRenderingFeaturesKHR enabledDynRendKHR{};
	enabledDynRendKHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR;
	enabledDynRendKHR.dynamicRendering = VK_TRUE;
	VkPhysicalDeviceSynchronization2FeaturesKHR enabledSync2KHR{};
	enabledSync2KHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR;
	enabledSync2KHR.synchronization2 = VK_TRUE;

	VkPhysicalDeviceAccelerationStructureFeaturesKHR enabledAS{};
	enabledAS.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
	enabledAS.accelerationStructure = VK_TRUE;

	VkPhysicalDeviceRayQueryFeaturesKHR enabledRQ{};
	enabledRQ.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
	enabledRQ.rayQuery = VK_TRUE;

	VkPhysicalDeviceMeshShaderFeaturesEXT enabledMS{};
	enabledMS.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
	enabledMS.taskShader = VK_TRUE;
	enabledMS.meshShader = VK_TRUE;

	void** enTail = &enabled12.pNext;
	if (useCore13) {
		*enTail = &enabled13;
		enTail = &enabled13.pNext;
	} else {
		*enTail = &enabledDynRendKHR;
		enTail = &enabledDynRendKHR.pNext;
		*enTail = &enabledSync2KHR;
		enTail = &enabledSync2KHR.pNext;
	}
	if (hasAccelStruct) { *enTail = &enabledAS; enTail = &enabledAS.pNext; }
	if (hasRayQuery)    { *enTail = &enabledRQ; enTail = &enabledRQ.pNext; }
	if (hasMeshShader)  { *enTail = &enabledMS; enTail = &enabledMS.pNext; }
	unusedAttachments.pNext = nullptr;
	if (hasUnusedAttachments) { *enTail = &unusedAttachments; enTail = &unusedAttachments.pNext; }

	float qPrio = 1.0f;
	VkDeviceQueueCreateInfo qCi{};
	qCi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
	qCi.queueFamilyIndex = graphicsFamily;
	qCi.queueCount = 1;
	qCi.pQueuePriorities = &qPrio;

	VkDeviceCreateInfo devCi{};
	devCi.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
	devCi.pNext = &enabledFeatures;
	devCi.queueCreateInfoCount = 1;
	devCi.pQueueCreateInfos = &qCi;
	devCi.enabledExtensionCount = static_cast<uint32_t>(devExts.size());
	devCi.ppEnabledExtensionNames = devExts.data();

	if (fn.vkCreateDevice(physicalDevice, &devCi, nullptr, &device) != VK_SUCCESS) {
		LOG_L(L_ERROR, "[Vulkan] vkCreateDevice failed");
		Destroy();
		return false;
	}

	if (!fn.LoadDeviceFuncs(device)) {
		LOG_L(L_ERROR, "[Vulkan] Failed to load device functions");
		Destroy();
		return false;
	}

	fn.vkGetDeviceQueue(device, graphicsFamily, 0, &graphicsQueue);

	// Upload command pool + fence
	VkCommandPoolCreateInfo upPoolCi{};
	upPoolCi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	upPoolCi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	upPoolCi.queueFamilyIndex = graphicsFamily;
	if (fn.vkCreateCommandPool(device, &upPoolCi, nullptr, &uploadPool) != VK_SUCCESS) {
		Destroy();
		return false;
	}

	VkFenceCreateInfo fenceCi{};
	fenceCi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
	if (fn.vkCreateFence(device, &fenceCi, nullptr, &uploadFence) != VK_SUCCESS) {
		Destroy();
		return false;
	}

	// Per-frame command pools, command buffers, and fences
	fenceCi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		VkCommandPoolCreateInfo fpCi{};
		fpCi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		fpCi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
		fpCi.queueFamilyIndex = graphicsFamily;
		if (fn.vkCreateCommandPool(device, &fpCi, nullptr, &frames[i].cmdPool) != VK_SUCCESS) {
			Destroy();
			return false;
		}
		VkCommandBufferAllocateInfo allocCi{};
		allocCi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		allocCi.commandPool = frames[i].cmdPool;
		allocCi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocCi.commandBufferCount = VkFrameSlot::MAX_CMD_BUFS;
		if (fn.vkAllocateCommandBuffers(device, &allocCi, frames[i].cmdBufs) != VK_SUCCESS) {
			Destroy();
			return false;
		}
		frames[i].cmdBuf = frames[i].cmdBufs[0];
		if (fn.vkCreateFence(device, &fenceCi, nullptr, &frames[i].inFlight) != VK_SUCCESS) {
			Destroy();
			return false;
		}
	}

	initialized = true;
	LOG("[Vulkan] Initialized Vulkan %u.%u on %s (devAPI=%u.%u.%u, RT=%d, Mesh=%d, Tess=%d, Bindless=%d, ExtMemFD=%d, ExtSemFD=%d, NVX_DLSS=%d)",
		VK_API_VERSION_MAJOR(apiVersion), VK_API_VERSION_MINOR(apiVersion),
		deviceName.c_str(),
		VK_API_VERSION_MAJOR(deviceProps.apiVersion),
		VK_API_VERSION_MINOR(deviceProps.apiVersion),
		VK_API_VERSION_PATCH(deviceProps.apiVersion),
		int(hasRayQuery), int(hasMeshShader), int(hasTessellation), int(hasBindless),
		int(hasExternalMemoryFd), int(hasExternalSemaphoreFd), int(hasNvxDlssExts));
	return true;
}

namespace {

struct VkPipelineCacheFileHeader {
	uint32_t magic;
	uint32_t version;
	uint64_t dataSize;
	uint64_t fnvHash;
};

static constexpr uint32_t VK_PIPE_CACHE_MAGIC   = 0x43504B56u; // "VKPC"
static constexpr uint32_t VK_PIPE_CACHE_VERSION = 1u;
static constexpr uint64_t VK_PIPE_CACHE_MAX_BYTES = 64ull * 1024ull * 1024ull;

static uint64_t HashPipelineCacheBytes(const uint8_t* data, size_t len)
{
	uint64_t h = 14695981039346656037ull;
	for (size_t i = 0; i < len; ++i) {
		h ^= static_cast<uint64_t>(data[i]);
		h *= 1099511628211ull;
	}
	return h;
}

} // namespace

void VkContext::LoadPipelineCache(const std::string& cachePath)
{
	if (device == VK_NULL_HANDLE || fn.vkCreatePipelineCache == nullptr || pipelineCache != VK_NULL_HANDLE)
		return;
	pipelineCachePath = cachePath;

	std::vector<uint8_t> initData;
	if (!cachePath.empty()) {
		std::ifstream ifs(cachePath, std::ios::binary | std::ios::ate);
		if (ifs.is_open()) {
			const std::streamsize sz = ifs.tellg();
			if (sz > static_cast<std::streamsize>(sizeof(VkPipelineCacheFileHeader))
			 && static_cast<uint64_t>(sz) <= sizeof(VkPipelineCacheFileHeader) + VK_PIPE_CACHE_MAX_BYTES) {
				ifs.seekg(0, std::ios::beg);
				VkPipelineCacheFileHeader hdr{};
				if (ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))
				 && hdr.magic == VK_PIPE_CACHE_MAGIC
				 && hdr.version == VK_PIPE_CACHE_VERSION
				 && hdr.dataSize > 0ull
				 && hdr.dataSize <= VK_PIPE_CACHE_MAX_BYTES
				 && sizeof(VkPipelineCacheFileHeader) + hdr.dataSize == static_cast<uint64_t>(sz)) {
					initData.resize(static_cast<size_t>(hdr.dataSize));
					if (!ifs.read(reinterpret_cast<char*>(initData.data()), static_cast<std::streamsize>(hdr.dataSize))
					 || HashPipelineCacheBytes(initData.data(), initData.size()) != hdr.fnvHash) {
						initData.clear();
					}
				}
			}
		}
	}

	VkPipelineCacheCreateInfo ci{};
	ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
	ci.initialDataSize = initData.size();
	ci.pInitialData = initData.empty() ? nullptr : initData.data();
	if (fn.vkCreatePipelineCache(device, &ci, nullptr, &pipelineCache) != VK_SUCCESS) {
		// Retry empty cache if driver rejected stale/corrupt binary blob
		ci.initialDataSize = 0;
		ci.pInitialData = nullptr;
		fn.vkCreatePipelineCache(device, &ci, nullptr, &pipelineCache);
	} else if (!initData.empty()) {
		LOG("[Vulkan] Loaded VkPipelineCache (%zu KB) from %s", initData.size() / 1024u, cachePath.c_str());
	}
}

void VkContext::SavePipelineCache() const
{
	if (device == VK_NULL_HANDLE || pipelineCache == VK_NULL_HANDLE
	 || fn.vkGetPipelineCacheData == nullptr || pipelineCachePath.empty())
		return;
	size_t dataSize = 0;
	if (fn.vkGetPipelineCacheData(device, pipelineCache, &dataSize, nullptr) != VK_SUCCESS || dataSize == 0)
		return;
	std::error_code ec;
	if (dataSize > VK_PIPE_CACHE_MAX_BYTES) {
		// Full of pipelines from earlier engine versions; without the file the next launch starts a new cache
		std::filesystem::remove(pipelineCachePath, ec);
		return;
	}
	std::vector<uint8_t> blob(dataSize);
	if (fn.vkGetPipelineCacheData(device, pipelineCache, &dataSize, blob.data()) != VK_SUCCESS || dataSize == 0)
		return;

	VkPipelineCacheFileHeader hdr{};
	hdr.magic    = VK_PIPE_CACHE_MAGIC;
	hdr.version  = VK_PIPE_CACHE_VERSION;
	hdr.dataSize = static_cast<uint64_t>(dataSize);
	hdr.fnvHash  = HashPipelineCacheBytes(blob.data(), dataSize);

#ifdef _WIN32
	const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
	const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
	const std::string tmpPath = pipelineCachePath + ".tmp." + std::to_string(pid);
	bool wroteOk = false;
	{
		std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
		if (ofs.is_open()) {
			ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
			ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(dataSize));
			ofs.flush();
			wroteOk = ofs.good();
		}
	}
	if (wroteOk) {
#ifdef _WIN32
		std::filesystem::remove(pipelineCachePath, ec);
		ec.clear();
#endif
		std::filesystem::rename(tmpPath, pipelineCachePath, ec);
		if (ec) {
			std::error_code rmEc;
			std::filesystem::remove(tmpPath, rmEc);
		}
	} else {
		std::filesystem::remove(tmpPath, ec);
	}
}

void VkContext::Destroy()
{
	if (device != VK_NULL_HANDLE && fn.vkDeviceWaitIdle != nullptr)
		fn.vkDeviceWaitIdle(device);

	if (pipelineCache != VK_NULL_HANDLE) {
		SavePipelineCache();
		if (fn.vkDestroyPipelineCache != nullptr)
			fn.vkDestroyPipelineCache(device, pipelineCache, nullptr);
		pipelineCache = VK_NULL_HANDLE;
	}

	for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
		if (frames[i].inFlight != VK_NULL_HANDLE)
			fn.vkDestroyFence(device, frames[i].inFlight, nullptr);
		if (frames[i].cmdPool != VK_NULL_HANDLE)
			fn.vkDestroyCommandPool(device, frames[i].cmdPool, nullptr);
		frames[i] = {};
	}
	if (uploadFence != VK_NULL_HANDLE) {
		fn.vkDestroyFence(device, uploadFence, nullptr);
		uploadFence = VK_NULL_HANDLE;
	}
	if (uploadPool != VK_NULL_HANDLE) {
		fn.vkDestroyCommandPool(device, uploadPool, nullptr);
		uploadPool = VK_NULL_HANDLE;
	}
	if (device != VK_NULL_HANDLE) {
		fn.vkDestroyDevice(device, nullptr);
		device = VK_NULL_HANDLE;
	}
	if (debugMessenger != VK_NULL_HANDLE && fn.vkDestroyDebugUtilsMessengerEXT != nullptr) {
		fn.vkDestroyDebugUtilsMessengerEXT(instance, debugMessenger, nullptr);
		debugMessenger = VK_NULL_HANDLE;
	}
	if (instance != VK_NULL_HANDLE) {
		fn.vkDestroyInstance(instance, nullptr);
		instance = VK_NULL_HANDLE;
	}
	fn.UnloadLibrary();
	initialized = false;
}

bool VkContext::FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags props, uint32_t& outIndex) const
{
	for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
		if ((typeFilter & (1u << i)) != 0 && (memProps.memoryTypes[i].propertyFlags & props) == props) {
			outIndex = i;
			return true;
		}
	}
	return false;
}

VkCommandBuffer VkContext::BeginOneShot() const
{
	VkCommandBufferAllocateInfo allocCi{};
	allocCi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	allocCi.commandPool = uploadPool;
	allocCi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	allocCi.commandBufferCount = 1;

	VkCommandBuffer cmd = VK_NULL_HANDLE;
	if (fn.vkAllocateCommandBuffers(device, &allocCi, &cmd) != VK_SUCCESS)
		return VK_NULL_HANDLE;

	VkCommandBufferBeginInfo beginCi{};
	beginCi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	beginCi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	fn.vkBeginCommandBuffer(cmd, &beginCi);
	return cmd;
}

bool VkContext::EndOneShot(VkCommandBuffer cmd) const
{
	if (cmd == VK_NULL_HANDLE)
		return false;

	fn.vkEndCommandBuffer(cmd);
	fn.vkResetFences(device, 1, &uploadFence);

	VkCommandBufferSubmitInfo cmdInfo{};
	cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
	cmdInfo.commandBuffer = cmd;

	VkSubmitInfo2 submit{};
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
	submit.commandBufferInfoCount = 1;
	submit.pCommandBufferInfos = &cmdInfo;

	VkResult res = fn.vkQueueSubmit2(graphicsQueue, 1, &submit, uploadFence);
	if (res == VK_SUCCESS)
		res = fn.vkWaitForFences(device, 1, &uploadFence, VK_TRUE, UINT64_MAX);

	fn.vkFreeCommandBuffers(device, uploadPool, 1, &cmd);
	return (res == VK_SUCCESS);
}

void VkContext::TransitionImage(
	VkCommandBuffer cmd,
	VkImage image,
	VkImageAspectFlags aspect,
	VkImageLayout oldLayout,
	VkImageLayout newLayout,
	VkPipelineStageFlags2 srcStage,
	VkAccessFlags2 srcAccess,
	VkPipelineStageFlags2 dstStage,
	VkAccessFlags2 dstAccess,
	uint32_t mipLevels,
	uint32_t layerCount
) const {
	VkImageMemoryBarrier2 barrier{};
	barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
	barrier.srcStageMask = srcStage;
	barrier.srcAccessMask = srcAccess;
	barrier.dstStageMask = dstStage;
	barrier.dstAccessMask = dstAccess;
	barrier.oldLayout = oldLayout;
	barrier.newLayout = newLayout;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = image;
	barrier.subresourceRange.aspectMask = aspect;
	barrier.subresourceRange.baseMipLevel = 0;
	barrier.subresourceRange.levelCount = mipLevels;
	barrier.subresourceRange.baseArrayLayer = 0;
	barrier.subresourceRange.layerCount = layerCount;

	VkDependencyInfo dep{};
	dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &barrier;
	fn.vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace RecoilVk

#endif // HEADLESS
