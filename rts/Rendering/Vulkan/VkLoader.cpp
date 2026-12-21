/*-------------------------------------------------------------------------
 *
 * VkLoader.cpp
 *	  Implementation of dynamic Vulkan library loading and symbol lookup.
 *
 * Loading happens in three stages, matching Vulkan's dispatch hierarchy:
 *	  1. LoadLibrary() + LoadGlobal() opens the OS Vulkan loader and grabs
 *		 functions needed before a VkInstance exists.
 *	  2. LoadInstance() resolves physical-device, surface, and debug entry
 *		 points for a specific VkInstance.
 *	  3. LoadDevice() resolves fast per-device command functions directly
 *		 from the ICD driver (skipping loader trampoline overhead).
 *
 *-------------------------------------------------------------------------
 */
/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef HEADLESS

#include "VkLoader.h"
#include "System/Log/ILog.h"

#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _WIN32
	#include <windows.h>
	#undef LoadLibrary
#else
	#include <dlfcn.h>
	#include <limits.h>
	#include <unistd.h>
#endif

namespace RecoilVk {

bool VkFuncs::LoadLibrary()
{
	if (libraryHandle != nullptr)
		return true;

#ifdef _WIN32
	libraryHandle = static_cast<void*>(::LoadLibraryA("vulkan-1.dll"));
	if (libraryHandle == nullptr)
		return false;
	vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
		::GetProcAddress(static_cast<HMODULE>(libraryHandle), "vkGetInstanceProcAddr")
	);
#else
	// 1. Check bundled Vulkan 1.4 loader relative to the spring executable (no env vars needed!)
	char exePath[PATH_MAX]{};
	const ssize_t exeLen = ::readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
	if (exeLen > 0) {
		exePath[exeLen] = '\0';
		std::string exeDir(exePath);
		const size_t slash = exeDir.find_last_of('/');
		if (slash != std::string::npos) {
			exeDir.resize(slash);
			const std::string bundledLib = exeDir + "/lib/libvulkan.so.1";
			libraryHandle = ::dlopen(bundledLib.c_str(), RTLD_NOW | RTLD_LOCAL);
			if (libraryHandle != nullptr) {
				std::snprintf(loadedLibraryPath, sizeof(loadedLibraryPath), "%s", bundledLib.c_str());
			} else {
				const std::string bundledRoot = exeDir + "/libvulkan.so.1";
				libraryHandle = ::dlopen(bundledRoot.c_str(), RTLD_NOW | RTLD_LOCAL);
				if (libraryHandle != nullptr)
					std::snprintf(loadedLibraryPath, sizeof(loadedLibraryPath), "%s", bundledRoot.c_str());
			}
		}
	}
	// 2. Optional VULKAN_SDK override
	if (libraryHandle == nullptr) {
		const char* sdkEnv = std::getenv("VULKAN_SDK");
		if (sdkEnv != nullptr && sdkEnv[0] != '\0') {
			const std::string sdkLoader14 = std::string(sdkEnv) + "/lib/VulkanLoader/lib/libvulkan.so.1";
			libraryHandle = ::dlopen(sdkLoader14.c_str(), RTLD_NOW | RTLD_LOCAL);
			if (libraryHandle == nullptr) {
				const std::string sdkLoader = std::string(sdkEnv) + "/lib/libvulkan.so.1";
				libraryHandle = ::dlopen(sdkLoader.c_str(), RTLD_NOW | RTLD_LOCAL);
			}
		}
	}
	// 3. System Vulkan loader fallback
	if (libraryHandle == nullptr)
		libraryHandle = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
	if (libraryHandle == nullptr)
		libraryHandle = ::dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
	if (libraryHandle == nullptr)
		return false;

	vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
		::dlsym(libraryHandle, "vkGetInstanceProcAddr")
	);
#endif

	if (vkGetInstanceProcAddr == nullptr) {
		UnloadLibrary();
		return false;
	}

	auto loadGlobal = [this](const char* name) -> PFN_vkVoidFunction {
		return vkGetInstanceProcAddr(VK_NULL_HANDLE, name);
	};

	vkEnumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(loadGlobal("vkEnumerateInstanceVersion"));
	vkEnumerateInstanceLayerProperties = reinterpret_cast<PFN_vkEnumerateInstanceLayerProperties>(loadGlobal("vkEnumerateInstanceLayerProperties"));
	vkEnumerateInstanceExtensionProperties = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(loadGlobal("vkEnumerateInstanceExtensionProperties"));
	vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(loadGlobal("vkCreateInstance"));

	return (vkCreateInstance != nullptr);
}

void VkFuncs::UnloadLibrary()
{
	if (libraryHandle != nullptr) {
#ifdef _WIN32
		::FreeLibrary(static_cast<HMODULE>(libraryHandle));
#else
		::dlclose(libraryHandle);
#endif
		libraryHandle = nullptr;
	}
	*this = VkFuncs{};
}

bool VkFuncs::LoadInstanceFuncs(VkInstance instance)
{
	if (vkGetInstanceProcAddr == nullptr || instance == VK_NULL_HANDLE)
		return false;

	#define LOAD_INST(fn) fn = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr(instance, #fn))
	LOAD_INST(vkDestroyInstance);
	LOAD_INST(vkEnumeratePhysicalDevices);
	LOAD_INST(vkGetPhysicalDeviceProperties);
	LOAD_INST(vkGetPhysicalDeviceProperties2);
	LOAD_INST(vkGetPhysicalDeviceFeatures2);
	LOAD_INST(vkGetPhysicalDeviceQueueFamilyProperties);
	LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
	LOAD_INST(vkEnumerateDeviceExtensionProperties);
	LOAD_INST(vkCreateDevice);
	LOAD_INST(vkGetDeviceProcAddr);
	LOAD_INST(vkCreateDebugUtilsMessengerEXT);
	LOAD_INST(vkDestroyDebugUtilsMessengerEXT);
	LOAD_INST(vkDestroySurfaceKHR);
	LOAD_INST(vkGetPhysicalDeviceSurfaceSupportKHR);
	LOAD_INST(vkGetPhysicalDeviceSurfaceCapabilitiesKHR);
	LOAD_INST(vkGetPhysicalDeviceSurfaceFormatsKHR);
	LOAD_INST(vkGetPhysicalDeviceSurfacePresentModesKHR);
	#undef LOAD_INST

	return (vkDestroyInstance != nullptr
		&& vkEnumeratePhysicalDevices != nullptr
		&& vkGetPhysicalDeviceProperties2 != nullptr
		&& vkGetPhysicalDeviceFeatures2 != nullptr
		&& vkCreateDevice != nullptr
		&& vkGetDeviceProcAddr != nullptr);
}

bool VkFuncs::LoadDeviceFuncs(VkDevice device)
{
	if (vkGetDeviceProcAddr == nullptr || device == VK_NULL_HANDLE)
		return false;

	#define LOAD_DEV(fn) fn = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr(device, #fn))
	LOAD_DEV(vkDestroyDevice);
	LOAD_DEV(vkGetDeviceQueue);
	LOAD_DEV(vkDeviceWaitIdle);
	LOAD_DEV(vkQueueWaitIdle);
	LOAD_DEV(vkQueueSubmit2);
	if (vkQueueSubmit2 == nullptr)
		vkQueueSubmit2 = reinterpret_cast<PFN_vkQueueSubmit2>(vkGetDeviceProcAddr(device, "vkQueueSubmit2KHR"));

	LOAD_DEV(vkCreateCommandPool);
	LOAD_DEV(vkDestroyCommandPool);
	LOAD_DEV(vkResetCommandPool);
	LOAD_DEV(vkAllocateCommandBuffers);
	LOAD_DEV(vkFreeCommandBuffers);
	LOAD_DEV(vkBeginCommandBuffer);
	LOAD_DEV(vkEndCommandBuffer);

	LOAD_DEV(vkCreateFence);
	LOAD_DEV(vkDestroyFence);
	LOAD_DEV(vkWaitForFences);
	LOAD_DEV(vkResetFences);

	LOAD_DEV(vkCreateSemaphore);
	LOAD_DEV(vkDestroySemaphore);

	LOAD_DEV(vkCreateBuffer);
	LOAD_DEV(vkDestroyBuffer);
	LOAD_DEV(vkGetBufferMemoryRequirements);
	LOAD_DEV(vkBindBufferMemory);
	LOAD_DEV(vkGetBufferDeviceAddress);

	LOAD_DEV(vkCreateImage);
	LOAD_DEV(vkDestroyImage);
	LOAD_DEV(vkGetImageMemoryRequirements);
	LOAD_DEV(vkBindImageMemory);
	LOAD_DEV(vkCreateImageView);
	LOAD_DEV(vkDestroyImageView);
	LOAD_DEV(vkCreateSampler);
	LOAD_DEV(vkDestroySampler);

	LOAD_DEV(vkAllocateMemory);
	LOAD_DEV(vkFreeMemory);
	LOAD_DEV(vkMapMemory);
	LOAD_DEV(vkUnmapMemory);

	LOAD_DEV(vkCreateShaderModule);
	LOAD_DEV(vkDestroyShaderModule);
	LOAD_DEV(vkCreateDescriptorSetLayout);
	LOAD_DEV(vkDestroyDescriptorSetLayout);
	LOAD_DEV(vkCreateDescriptorPool);
	LOAD_DEV(vkDestroyDescriptorPool);
	LOAD_DEV(vkResetDescriptorPool);
	LOAD_DEV(vkAllocateDescriptorSets);
	LOAD_DEV(vkUpdateDescriptorSets);
	LOAD_DEV(vkCreatePipelineLayout);
	LOAD_DEV(vkDestroyPipelineLayout);
	LOAD_DEV(vkCreatePipelineCache);
	LOAD_DEV(vkDestroyPipelineCache);
	LOAD_DEV(vkGetPipelineCacheData);
	LOAD_DEV(vkCreateGraphicsPipelines);
	LOAD_DEV(vkCreateComputePipelines);
	LOAD_DEV(vkDestroyPipeline);

	LOAD_DEV(vkCmdPipelineBarrier2);
	if (vkCmdPipelineBarrier2 == nullptr)
		vkCmdPipelineBarrier2 = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(vkGetDeviceProcAddr(device, "vkCmdPipelineBarrier2KHR"));
	LOAD_DEV(vkCmdBeginRendering);
	if (vkCmdBeginRendering == nullptr)
		vkCmdBeginRendering = reinterpret_cast<PFN_vkCmdBeginRendering>(vkGetDeviceProcAddr(device, "vkCmdBeginRenderingKHR"));
	LOAD_DEV(vkCmdEndRendering);
	if (vkCmdEndRendering == nullptr)
		vkCmdEndRendering = reinterpret_cast<PFN_vkCmdEndRendering>(vkGetDeviceProcAddr(device, "vkCmdEndRenderingKHR"));
	LOAD_DEV(vkCmdSetViewport);
	LOAD_DEV(vkCmdSetScissor);
	LOAD_DEV(vkCmdSetLineWidth);
	LOAD_DEV(vkCmdSetDepthBias);
	LOAD_DEV(vkCmdSetStencilCompareMask);
	LOAD_DEV(vkCmdSetStencilWriteMask);
	LOAD_DEV(vkCmdSetStencilReference);
	LOAD_DEV(vkCmdBindPipeline);
	LOAD_DEV(vkCmdBindDescriptorSets);
	LOAD_DEV(vkCmdPushConstants);
	LOAD_DEV(vkCmdBindVertexBuffers);
	LOAD_DEV(vkCmdBindIndexBuffer);
	LOAD_DEV(vkCmdDraw);
	LOAD_DEV(vkCmdDrawIndexed);
	LOAD_DEV(vkCmdDrawIndexedIndirect);
	LOAD_DEV(vkCmdDispatch);
	LOAD_DEV(vkCmdCopyBuffer);
	LOAD_DEV(vkCmdCopyBufferToImage);
	LOAD_DEV(vkCmdCopyImageToBuffer);
	LOAD_DEV(vkCmdCopyImage);
	LOAD_DEV(vkCmdBlitImage);
	LOAD_DEV(vkCmdClearColorImage);
	LOAD_DEV(vkCmdClearAttachments);
	LOAD_DEV(vkCmdFillBuffer);

	// Optional extensions
	LOAD_DEV(vkGetMemoryFdKHR);
	LOAD_DEV(vkGetSemaphoreFdKHR);
	LOAD_DEV(vkCreateAccelerationStructureKHR);
	LOAD_DEV(vkDestroyAccelerationStructureKHR);
	LOAD_DEV(vkGetAccelerationStructureBuildSizesKHR);
	LOAD_DEV(vkGetAccelerationStructureDeviceAddressKHR);
	LOAD_DEV(vkCmdBuildAccelerationStructuresKHR);
	LOAD_DEV(vkCmdDrawMeshTasksEXT);
	LOAD_DEV(vkCreateSwapchainKHR);
	LOAD_DEV(vkDestroySwapchainKHR);
	LOAD_DEV(vkGetSwapchainImagesKHR);
	LOAD_DEV(vkAcquireNextImageKHR);
	LOAD_DEV(vkQueuePresentKHR);
	LOAD_DEV(vkSetHdrMetadataEXT);
	#undef LOAD_DEV

	return (vkDestroyDevice != nullptr
		&& vkQueueSubmit2 != nullptr
		&& vkCmdBeginRendering != nullptr
		&& vkCmdPipelineBarrier2 != nullptr
		&& vkCreateGraphicsPipelines != nullptr
		&& vkCreateComputePipelines != nullptr);
}

} // namespace RecoilVk

#endif // HEADLESS
