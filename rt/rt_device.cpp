// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The instance, the device with every feature the renderer will need, memory, the bindless
// set and the helpers for pipelines, barriers and one-shot command buffers.

#include "rt_vk.h"
#include "rt_diag.h"

#include <SDL3/SDL_vulkan.h>

#include <chrono>
#include <cstring>
#include <iterator>
#include <string>

namespace rt {

Context ctx;

const char *ResultName(VkResult r)
{
	switch (r)
	{
	case VK_SUCCESS:			return "VK_SUCCESS";
	case VK_NOT_READY:			return "VK_NOT_READY";
	case VK_TIMEOUT:			return "VK_TIMEOUT";
	case VK_SUBOPTIMAL_KHR:			return "VK_SUBOPTIMAL_KHR";
	case VK_ERROR_OUT_OF_HOST_MEMORY:	return "VK_ERROR_OUT_OF_HOST_MEMORY";
	case VK_ERROR_OUT_OF_DEVICE_MEMORY:	return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
	case VK_ERROR_INITIALIZATION_FAILED:	return "VK_ERROR_INITIALIZATION_FAILED";
	case VK_ERROR_DEVICE_LOST:		return "VK_ERROR_DEVICE_LOST";
	case VK_ERROR_LAYER_NOT_PRESENT:	return "VK_ERROR_LAYER_NOT_PRESENT";
	case VK_ERROR_EXTENSION_NOT_PRESENT:	return "VK_ERROR_EXTENSION_NOT_PRESENT";
	case VK_ERROR_FEATURE_NOT_PRESENT:	return "VK_ERROR_FEATURE_NOT_PRESENT";
	case VK_ERROR_INCOMPATIBLE_DRIVER:	return "VK_ERROR_INCOMPATIBLE_DRIVER";
	case VK_ERROR_SURFACE_LOST_KHR:		return "VK_ERROR_SURFACE_LOST_KHR";
	case VK_ERROR_NATIVE_WINDOW_IN_USE_KHR:	return "VK_ERROR_NATIVE_WINDOW_IN_USE_KHR";
	case VK_ERROR_OUT_OF_DATE_KHR:		return "VK_ERROR_OUT_OF_DATE_KHR";
	default:				return "VkResult";
	}
}

bool Check(VkResult r, const char *what)
{
	if (r == VK_SUCCESS)
		return true;
	printf("RT: %s failed: %s (%d)\n", what, ResultName(r), (int)r);
	fflush(stdout);
	if (r == VK_ERROR_DEVICE_LOST)
		DiagDeviceLost(what);
	return false;
}

// Every message is printed; only the validation layer's are counted. General ones come from
// the loader, such as a duplicate driver manifest, and say nothing about this code.
static VKAPI_ATTR VkBool32 VKAPI_CALL DebugMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
	VkDebugUtilsMessageTypeFlagsEXT type, const VkDebugUtilsMessengerCallbackDataEXT *data, void *)
{
	const bool validation = (type & (VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
		| VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT)) != 0;
	if (validation)
	{
		ctx.messages++;
		DiagMessage(data->pMessage);
	}
	printf("RT %s %s: %s\n", validation ? "validation" : "general",
		(severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "error" : "warning", data->pMessage);
	fflush(stdout);
	return VK_FALSE;
}

static bool HasLayer(const char *name)
{
	uint32_t n = 0;
	vkEnumerateInstanceLayerProperties(&n, nullptr);
	std::vector<VkLayerProperties> layers(n);
	vkEnumerateInstanceLayerProperties(&n, layers.data());
	for (const VkLayerProperties &l : layers)
		if (!strcmp(l.layerName, name))
			return true;
	return false;
}

static bool HasInstanceExtension(const char *layer, const char *name)
{
	uint32_t n = 0;
	if (vkEnumerateInstanceExtensionProperties(layer, &n, nullptr) != VK_SUCCESS)
		return false;
	std::vector<VkExtensionProperties> extensions(n);
	vkEnumerateInstanceExtensionProperties(layer, &n, extensions.data());
	for (const VkExtensionProperties &e : extensions)
		if (!strcmp(e.extensionName, name))
			return true;
	return false;
}

bool CreateInstance(bool debug)
{
	if (!LoadBackend())
		return false;
	if (volkGetInstanceVersion() < VK_API_VERSION_1_3)
	{
		printf("RT_Init: the Vulkan loader is older than 1.3\n");
		return false;
	}

	const char *validation = "VK_LAYER_KHRONOS_validation";
	std::vector<const char *> layers;
	// The window's surface extensions, as SDL names them for the platform.
	Uint32 surfaceExtensions = 0;
	const char *const *surface = SDL_Vulkan_GetInstanceExtensions(&surfaceExtensions);
	if (!surface)
	{
		printf("RT_Init: SDL_Vulkan_GetInstanceExtensions failed: %s\n", SDL_GetError());
		return false;
	}
	std::vector<const char *> extensions(surface, surface + surfaceExtensions);
	// A driver over another API (MoltenVK and KosmicKrisp on Metal) is listed only when asked for.
	const bool portability = HasInstanceExtension(nullptr, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
	if (portability)
		extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
	bool layerSettings = false;
	if (debug)
	{
		if (HasLayer(validation))
		{
			layers.push_back(validation);
			layerSettings = HasInstanceExtension(validation, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
			if (layerSettings)
				extensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
		}
		else
			printf("RT_Init: -rtdebug: no %s, install the Vulkan SDK\n", validation);
	}
	// Debug utils in every run: names and labels for crash reports, the driver's binding reports.
	ctx.debugUtils = HasInstanceExtension(nullptr, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)
		|| (!layers.empty() && HasInstanceExtension(validation, VK_EXT_DEBUG_UTILS_EXTENSION_NAME));
	if (ctx.debugUtils)
		extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
	debug = debug && ctx.debugUtils;
	ctx.debug = debug;

	VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
	app.pApplicationName = "DOOM";
	app.pEngineName = "doom-raymaster";
	app.apiVersion = VK_API_VERSION_1_3;

	VkInstanceCreateInfo ci = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	if (portability)
		ci.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
	ci.pApplicationInfo = &app;
	ci.enabledLayerCount = (uint32_t)layers.size();
	ci.ppEnabledLayerNames = layers.data();
	ci.enabledExtensionCount = (uint32_t)extensions.size();
	ci.ppEnabledExtensionNames = extensions.data();

	// Chained into the instance as well, to hear about its creation and destruction.
	VkDebugUtilsMessengerCreateInfoEXT messenger = { VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT };
	messenger.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
		| VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
	messenger.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT
		| VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
		| VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
	messenger.pfnUserCallback = DebugMessage;

	// Synchronization validation is off by default. It checks transfers, attachments and layout
	// transitions, but not what shaders read and write through set 0's arrays. GPU-AV checks
	// those and every buffer device address, alone: with the other checks it takes minutes to start.
	const VkBool32 on = VK_TRUE, off = VK_FALSE;
	const VkBool32 *others = ctx.options.gpuav ? &off : &on;
	std::vector<VkLayerSettingEXT> list = { { validation, "validate_sync", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, others } };
	if (ctx.options.gpuav)
	{
		list.push_back({ validation, "gpuav_enable", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &on });
		list.push_back({ validation, "gpuav_safe_mode", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &on });
		list.push_back({ validation, "validate_core", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &off });
	}
	if (ctx.options.printf)
		list.push_back({ validation, "printf_enable", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &on });
	VkLayerSettingsCreateInfoEXT settings = { VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT };
	settings.settingCount = (uint32_t)list.size();
	settings.pSettings = list.data();
	if (debug && !layerSettings && (ctx.options.gpuav || ctx.options.printf))
		printf("RT_Init: -rtdebug: the layer takes no settings, so no GPU-AV or printf\n");

	if (debug)
		ci.pNext = &messenger;
	if (layerSettings)
	{
		settings.pNext = ci.pNext;
		ci.pNext = &settings;
	}

	if (!Check(vkCreateInstance(&ci, nullptr, &ctx.instance), "vkCreateInstance"))
		return false;
	volkLoadInstanceOnly(ctx.instance);

	if (debug && !Check(vkCreateDebugUtilsMessengerEXT(ctx.instance, &messenger, nullptr, &ctx.messenger),
		"vkCreateDebugUtilsMessengerEXT"))
		return false;
	return true;
}

namespace {

const char *const kDeviceExtensions[] = {
	VK_KHR_SWAPCHAIN_EXTENSION_NAME,
};

// The 3D views need these; without them the device still presents the 2D screen.
const char *const kRayTracingExtensions[] = {
	VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
	VK_KHR_RAY_QUERY_EXTENSION_NAME,
	VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
};

struct Features
{
	VkPhysicalDeviceFeatures2 core = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
	VkPhysicalDeviceVulkan12Features v12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
	VkPhysicalDeviceVulkan13Features v13 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
	VkPhysicalDeviceAccelerationStructureFeaturesKHR as = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR };
	VkPhysicalDeviceRayQueryFeaturesKHR rq = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR };

	Features()
	{
		core.pNext = &v12;
		v12.pNext = &v13;
		v13.pNext = &as;
		as.pNext = &rq;
	}
	Features(const Features &) = delete;
};

#define RT_FEATURE(group, name) { #name, [](Features &f) -> VkBool32 & { return f.group.name; } }

// Enabled at once for this step and the ray-traced ones after it: the device is made once.
const struct
{
	const char *name;
	VkBool32 &(*get)(Features &);
} kFeatures[] = {
	RT_FEATURE(core.features, shaderInt64),
	RT_FEATURE(core.features, shaderStorageImageReadWithoutFormat),
	RT_FEATURE(core.features, shaderStorageImageWriteWithoutFormat),
	RT_FEATURE(v12, bufferDeviceAddress),
	RT_FEATURE(v12, descriptorIndexing),
	RT_FEATURE(v12, runtimeDescriptorArray),
	RT_FEATURE(v12, descriptorBindingPartiallyBound),
	RT_FEATURE(v12, descriptorBindingVariableDescriptorCount),
	RT_FEATURE(v12, descriptorBindingSampledImageUpdateAfterBind),
	RT_FEATURE(v12, descriptorBindingStorageImageUpdateAfterBind),
	RT_FEATURE(v12, descriptorBindingUpdateUnusedWhilePending),
	RT_FEATURE(v12, shaderSampledImageArrayNonUniformIndexing),
	RT_FEATURE(v12, shaderStorageImageArrayNonUniformIndexing),
	RT_FEATURE(v12, scalarBlockLayout),
	RT_FEATURE(v13, synchronization2),
	RT_FEATURE(v13, dynamicRendering),
};

const struct
{
	const char *name;
	VkBool32 &(*get)(Features &);
} kRayTracingFeatures[] = {
	RT_FEATURE(as, accelerationStructure),
	RT_FEATURE(rq, rayQuery),
};

#undef RT_FEATURE

// For finding crashes, taken when the device has them (rt_diag.h).
struct Optional
{
	VkPhysicalDeviceCoherentMemoryFeaturesAMD coherent = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD };
	VkPhysicalDeviceFaultFeaturesEXT fault = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT };
	VkPhysicalDeviceAddressBindingReportFeaturesEXT binding = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT };
	VkPhysicalDeviceRobustness2FeaturesEXT robust = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT };
	VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executable = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR };
	std::vector<const char *> extensions;
	void *chain = nullptr;

	void Add(const std::vector<VkExtensionProperties> &have, const char *name, void *features)
	{
		for (const VkExtensionProperties &e : have)
			if (!strcmp(e.extensionName, name))
			{
				extensions.push_back(name);
				if (features)
				{
					((VkBaseOutStructure *)features)->pNext = (VkBaseOutStructure *)chain;
					chain = features;
				}
				return;
			}
	}
	bool Has(const char *name) const
	{
		for (const char *e : extensions)
			if (!strcmp(e, name))
				return true;
		return false;
	}
};

bool HasExtension(const std::vector<VkExtensionProperties> &have, const char *name)
{
	for (const VkExtensionProperties &e : have)
		if (!strcmp(e.extensionName, name))
			return true;
	return false;
}

// Why the GPU can't trace the 3D views; empty when it can.
std::string NoRayTracing(VkPhysicalDevice gpu)
{
	uint32_t n = 0;
	vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, nullptr);
	std::vector<VkExtensionProperties> extensions(n);
	vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, extensions.data());
	for (const char *want : kRayTracingExtensions)
		if (!HasExtension(extensions, want))
			return std::string("no ") + want;
	Features supported;
	vkGetPhysicalDeviceFeatures2(gpu, &supported.core);
	for (const auto &feature : kRayTracingFeatures)
		if (!feature.get(supported))
			return std::string("no ") + feature.name;
	return {};
}

// Why the GPU can't run the renderer; empty when it can, with the queue family to use.
std::string Unsuitable(VkPhysicalDevice gpu, VkSurfaceKHR surface, uint32_t &family)
{
	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(gpu, &properties);
	if (properties.apiVersion < VK_API_VERSION_1_3)
		return "Vulkan older than 1.3";

	uint32_t n = 0;
	vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, nullptr);
	std::vector<VkExtensionProperties> extensions(n);
	vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, extensions.data());
	for (const char *want : kDeviceExtensions)
		if (!HasExtension(extensions, want))
			return std::string("no ") + want;

	// The ray tracing structures stay out of the chain: a driver without them may not know them.
	Features supported;
	supported.v13.pNext = nullptr;
	vkGetPhysicalDeviceFeatures2(gpu, &supported.core);
	for (const auto &feature : kFeatures)
		if (!feature.get(supported))
			return std::string("no ") + feature.name;

	vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, nullptr);
	std::vector<VkQueueFamilyProperties> queues(n);
	vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, queues.data());
	const VkQueueFlags wanted = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
	for (uint32_t i = 0; i < n; i++)
	{
		VkBool32 present = VK_FALSE;
		vkGetPhysicalDeviceSurfaceSupportKHR(gpu, i, surface, &present);
		if ((queues[i].queueFlags & wanted) == wanted && present)
		{
			family = i;
			return {};
		}
	}
	return "no queue that draws, computes and presents to the window";
}

}

bool CreateDevice(VkSurfaceKHR surface)
{
	uint32_t n = 0;
	vkEnumeratePhysicalDevices(ctx.instance, &n, nullptr);
	std::vector<VkPhysicalDevice> gpus(n);
	vkEnumeratePhysicalDevices(ctx.instance, &n, gpus.data());

	// A GPU that traces first, then a discrete one.
	std::string rejected, noTracing;
	int best = -1;
	for (VkPhysicalDevice gpu : gpus)
	{
		VkPhysicalDeviceProperties properties;
		vkGetPhysicalDeviceProperties(gpu, &properties);
		uint32_t family = 0;
		const std::string why = Unsuitable(gpu, surface, family);
		if (!why.empty())
		{
			rejected += std::string("; ") + properties.deviceName + ": " + why;
			continue;
		}
		const std::string whyNot = NoRayTracing(gpu);
		const int score = (whyNot.empty() ? 4 : 0) + (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2
			: properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1 : 0);
		if (score > best)
		{
			best = score;
			ctx.physical = gpu;
			ctx.queueFamily = family;
			ctx.rayTracing = whyNot.empty();
			noTracing = std::string(properties.deviceName) + ": " + whyNot;
		}
	}
	if (!ctx.physical)
	{
		printf("RT_Init: no GPU can run the renderer%s\n", rejected.c_str());
		return false;
	}
	if (!ctx.rayTracing)
		printf("RT_Init: no ray tracing (%s): Vulkan presents the screen, the software renderer draws the 3D view\n",
			noTracing.c_str());

	ctx.driver = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
	VkPhysicalDeviceProperties2 properties = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &ctx.driver };
	vkGetPhysicalDeviceProperties2(ctx.physical, &properties);
	ctx.properties = properties.properties;

	Features enabled;
	for (const auto &feature : kFeatures)
		feature.get(enabled) = VK_TRUE;
	if (ctx.rayTracing)
		for (const auto &feature : kRayTracingFeatures)
			feature.get(enabled) = VK_TRUE;

	vkEnumerateDeviceExtensionProperties(ctx.physical, nullptr, &n, nullptr);
	std::vector<VkExtensionProperties> have(n);
	vkEnumerateDeviceExtensionProperties(ctx.physical, nullptr, &n, have.data());
	Optional optional;
	optional.Add(have, VK_AMD_BUFFER_MARKER_EXTENSION_NAME, nullptr);
	optional.Add(have, VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME, &optional.coherent);
	optional.Add(have, VK_EXT_DEVICE_FAULT_EXTENSION_NAME, &optional.fault);
	if (ctx.debugUtils)
		optional.Add(have, VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME, &optional.binding);
	if (ctx.options.robust)
		optional.Add(have, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME, &optional.robust);
	if (ctx.options.shaderStats)
		optional.Add(have, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME, &optional.executable);
	// What each offers is asked through the same chain, then enabled as answered.
	VkPhysicalDeviceFeatures2 query = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, optional.chain };
	vkGetPhysicalDeviceFeatures2(ctx.physical, &query);
	optional.robust.nullDescriptor = VK_FALSE;
	ctx.bufferMarker = optional.Has(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
	ctx.coherentMemory = optional.coherent.deviceCoherentMemory;
	ctx.deviceFault = optional.fault.deviceFault;
	ctx.faultBinary = optional.fault.deviceFaultVendorBinary;
	ctx.bindingReport = optional.binding.reportAddressBinding;
	ctx.robust = optional.robust.robustBufferAccess2 && optional.robust.robustImageAccess2;
	ctx.pipelineStats = optional.executable.pipelineExecutableInfo;
	if (ctx.robust)
		enabled.core.features.robustBufferAccess = VK_TRUE;
	else if (ctx.options.robust)
		printf("RT_Init: -rtrobust: the GPU has no robustness2\n");
	if (ctx.rayTracing)
		enabled.rq.pNext = optional.chain;
	else
		enabled.v13.pNext = optional.chain;
	std::vector<const char *> extensions(std::begin(kDeviceExtensions), std::end(kDeviceExtensions));
	if (ctx.rayTracing)
		extensions.insert(extensions.end(), std::begin(kRayTracingExtensions), std::end(kRayTracingExtensions));
	extensions.insert(extensions.end(), optional.extensions.begin(), optional.extensions.end());
	// A driver over another API says what it lacks this way; the spec has it enabled when offered.
	if (HasExtension(have, "VK_KHR_portability_subset"))
		extensions.push_back("VK_KHR_portability_subset");

	const float priority = 1.0f;
	VkDeviceQueueCreateInfo queue = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
	queue.queueFamilyIndex = ctx.queueFamily;
	queue.queueCount = 1;
	queue.pQueuePriorities = &priority;

	VkDeviceCreateInfo ci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
	ci.pNext = &enabled.core;
	ci.queueCreateInfoCount = 1;
	ci.pQueueCreateInfos = &queue;
	ci.enabledExtensionCount = (uint32_t)extensions.size();
	ci.ppEnabledExtensionNames = extensions.data();
	if (!Check(vkCreateDevice(ctx.physical, &ci, nullptr, &ctx.device), "vkCreateDevice"))
		return false;
	volkLoadDevice(ctx.device);
	vkGetDeviceQueue(ctx.device, ctx.queueFamily, 0, &ctx.queue);

	VmaAllocatorCreateInfo allocator = {};
	allocator.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	// Only the breadcrumbs ask for device-coherent memory: VMA keeps every other allocation out of it.
	if (ctx.coherentMemory)
		allocator.flags |= VMA_ALLOCATOR_CREATE_AMD_DEVICE_COHERENT_MEMORY_BIT;
	allocator.physicalDevice = ctx.physical;
	allocator.device = ctx.device;
	allocator.instance = ctx.instance;
	allocator.vulkanApiVersion = VK_API_VERSION_1_3;
	VmaVulkanFunctions functions = {};
	if (!Check(vmaImportVulkanFunctionsFromVolk(&allocator, &functions), "vmaImportVulkanFunctionsFromVolk"))
		return false;
	allocator.pVulkanFunctions = &functions;
	if (!Check(vmaCreateAllocator(&allocator, &ctx.allocator), "vmaCreateAllocator"))
		return false;

	VkCommandPoolCreateInfo pool = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
	pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
	pool.queueFamilyIndex = ctx.queueFamily;
	return Check(vkCreateCommandPool(ctx.device, &pool, nullptr, &ctx.oneShotPool), "vkCreateCommandPool")
		&& DiagInit();
}

bool CreateBindless()
{
	const struct { VkFilter filter; VkSamplerAddressMode address; } kinds[RT_SAMPLER_COUNT] = {
		{ VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE },	// RT_SAMPLER_POINT_CLAMP
		{ VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE },	// RT_SAMPLER_LINEAR_CLAMP
		{ VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT },		// RT_SAMPLER_POINT_WRAP
		{ VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT },		// RT_SAMPLER_LINEAR_WRAP
	};
	for (uint32_t i = 0; i < RT_SAMPLER_COUNT; i++)
	{
		VkSamplerCreateInfo si = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
		si.magFilter = si.minFilter = kinds[i].filter;
		si.mipmapMode = kinds[i].filter == VK_FILTER_LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR
			: VK_SAMPLER_MIPMAP_MODE_NEAREST;
		si.addressModeU = si.addressModeV = si.addressModeW = kinds[i].address;
		si.maxLod = VK_LOD_CLAMP_NONE;
		if (!Check(vkCreateSampler(ctx.device, &si, nullptr, &ctx.samplers[i]), "vkCreateSampler"))
			return false;
	}

	const VkDescriptorSetLayoutBinding bindings[] = {
		{ RT_BINDING_SAMPLERS, VK_DESCRIPTOR_TYPE_SAMPLER, RT_SAMPLER_COUNT, VK_SHADER_STAGE_ALL, ctx.samplers },
		{ RT_BINDING_IMAGES, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxImages, VK_SHADER_STAGE_ALL, nullptr },
		{ RT_BINDING_TLAS, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_ALL, nullptr },
		{ RT_BINDING_TEXTURES, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxTextures, VK_SHADER_STAGE_ALL, nullptr },
	};
	// A slot can be written while frames in flight use the others; unwritten slots are never read.
	// The TLAS is written once, before the first frame (rt_world.cpp), so it needs no update-after-bind.
	const VkDescriptorBindingFlags updatable = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT
		| VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
	// With -rtsoft no TLAS is ever written, and no shader reaches for it.
	const VkDescriptorBindingFlags tlas = SoftTrace() ? VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT : 0;
	const VkDescriptorBindingFlags flags[] = {
		0, updatable, tlas, updatable | VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT };
	// Without ray tracing there is no TLAS binding: the variable count stays the last binding.
	std::vector<VkDescriptorSetLayoutBinding> used;
	std::vector<VkDescriptorBindingFlags> usedFlags;
	for (size_t i = 0; i < std::size(bindings); i++)
		if (ctx.rayTracing || bindings[i].binding != RT_BINDING_TLAS)
		{
			used.push_back(bindings[i]);
			usedFlags.push_back(flags[i]);
		}
	VkDescriptorSetLayoutBindingFlagsCreateInfo bindingFlags = {
		VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO };
	bindingFlags.bindingCount = (uint32_t)usedFlags.size();
	bindingFlags.pBindingFlags = usedFlags.data();
	VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &bindingFlags };
	li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
	li.bindingCount = (uint32_t)used.size();
	li.pBindings = used.data();
	if (!Check(vkCreateDescriptorSetLayout(ctx.device, &li, nullptr, &ctx.setLayout), "vkCreateDescriptorSetLayout"))
		return false;

	const VkDescriptorPoolSize sizes[] = {
		{ VK_DESCRIPTOR_TYPE_SAMPLER, RT_SAMPLER_COUNT },
		{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxImages },
		{ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1 },
		{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxTextures },
	};
	VkDescriptorPoolCreateInfo pi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pi.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
	pi.maxSets = 1;
	std::vector<VkDescriptorPoolSize> usedSizes;
	for (const VkDescriptorPoolSize &size : sizes)
		if (ctx.rayTracing || size.type != VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
			usedSizes.push_back(size);
	pi.poolSizeCount = (uint32_t)usedSizes.size();
	pi.pPoolSizes = usedSizes.data();
	if (!Check(vkCreateDescriptorPool(ctx.device, &pi, nullptr, &ctx.descriptorPool), "vkCreateDescriptorPool"))
		return false;

	const uint32_t textures = kMaxTextures;
	VkDescriptorSetVariableDescriptorCountAllocateInfo variable = {
		VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO };
	variable.descriptorSetCount = 1;
	variable.pDescriptorCounts = &textures;
	VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, &variable };
	ai.descriptorPool = ctx.descriptorPool;
	ai.descriptorSetCount = 1;
	ai.pSetLayouts = &ctx.setLayout;
	if (!Check(vkAllocateDescriptorSets(ctx.device, &ai, &ctx.set), "vkAllocateDescriptorSets"))
		return false;

	const VkPushConstantRange push = { VK_SHADER_STAGE_ALL, 0, kPushConstantBytes };
	VkPipelineLayoutCreateInfo pl = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	pl.setLayoutCount = 1;
	pl.pSetLayouts = &ctx.setLayout;
	pl.pushConstantRangeCount = 1;
	pl.pPushConstantRanges = &push;
	return Check(vkCreatePipelineLayout(ctx.device, &pl, nullptr, &ctx.pipelineLayout), "vkCreatePipelineLayout");
}

void DestroyDevice()
{
	if (!ctx.device)
		return;
	vkDeviceWaitIdle(ctx.device);
	if (ctx.pipelineLayout)
		vkDestroyPipelineLayout(ctx.device, ctx.pipelineLayout, nullptr);
	if (ctx.descriptorPool)
		vkDestroyDescriptorPool(ctx.device, ctx.descriptorPool, nullptr);
	if (ctx.setLayout)
		vkDestroyDescriptorSetLayout(ctx.device, ctx.setLayout, nullptr);
	for (VkSampler sampler : ctx.samplers)
		if (sampler)
			vkDestroySampler(ctx.device, sampler, nullptr);
	if (ctx.oneShotPool)
		vkDestroyCommandPool(ctx.device, ctx.oneShotPool, nullptr);
	DiagShutdown();
	if (ctx.allocator)
		vmaDestroyAllocator(ctx.allocator);
	vkDestroyDevice(ctx.device, nullptr);
}

void DestroyInstance()
{
	if (ctx.messenger)
		vkDestroyDebugUtilsMessengerEXT(ctx.instance, ctx.messenger, nullptr);
	if (ctx.instance)
		vkDestroyInstance(ctx.instance, nullptr);

	// The count outlives the instance: RT_Shutdown prints it after the last message.
	const uint32_t messages = ctx.messages;
	const DebugOptions options = ctx.options;
	ctx = Context();
	ctx.messages = messages;
	ctx.options = options;
}

bool CreateBuffer(Buffer &b, VkDeviceSize size, VkBufferUsageFlags usage, Memory memory, const char *name)
{
	VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bi.size = size;
	bi.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

	VmaAllocationCreateInfo ai = {};
	ai.usage = VMA_MEMORY_USAGE_AUTO;
	if (memory == Memory::Upload || memory == Memory::Staging)
		ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	else if (memory == Memory::Readback)
		ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

	// The driver may ask only 4-byte alignment, but AABBs and acceleration structure inputs need 8
	// and shaders read float4s: 16 for every buffer, else a small one shifts the next off.
	VmaAllocationInfo info = {};
	if (!Check(vmaCreateBufferWithAlignment(ctx.allocator, &bi, &ai, 16, &b.buffer, &b.allocation, &info),
			"vmaCreateBuffer"))
		return false;
	b.mapped = (uint8_t *)info.pMappedData;
	b.size = size;
	VkBufferDeviceAddressInfo address = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	address.buffer = b.buffer;
	b.address = vkGetBufferDeviceAddress(ctx.device, &address);
	RegisterBuffer(b, name);
	return true;
}

void DestroyBuffer(Buffer &b)
{
	if (b.buffer)
	{
		UnregisterBuffer(b);
		vmaDestroyBuffer(ctx.allocator, b.buffer, b.allocation);
	}
	b = Buffer();
}

bool CreateImage(Image &img, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, const char *name)
{
	VkImageCreateInfo ii = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ii.imageType = VK_IMAGE_TYPE_2D;
	ii.format = format;
	ii.extent = { extent.width, extent.height, 1 };
	ii.mipLevels = 1;
	ii.arrayLayers = 1;
	ii.samples = VK_SAMPLE_COUNT_1_BIT;
	ii.tiling = VK_IMAGE_TILING_OPTIMAL;
	ii.usage = usage;
	ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

	VmaAllocationCreateInfo ai = {};
	ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if (!Check(vmaCreateImage(ctx.allocator, &ii, &ai, &img.image, &img.allocation, nullptr), "vmaCreateImage"))
		return false;
	img.format = format;
	img.extent = extent;
	RegisterImage(img.image, name);

	VkImageViewCreateInfo vi = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vi.image = img.image;
	vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vi.format = format;
	vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	return Check(vkCreateImageView(ctx.device, &vi, nullptr, &img.view), "vkCreateImageView");
}

void DestroyImage(Image &img)
{
	if (img.view)
		vkDestroyImageView(ctx.device, img.view, nullptr);
	if (img.image)
	{
		UnregisterImage(img.image);
		vmaDestroyImage(ctx.allocator, img.image, img.allocation);
	}
	img = Image();
}

static void WriteSlot(uint32_t binding, VkDescriptorType type, uint32_t slot, VkImageView view, VkImageLayout layout)
{
	const VkDescriptorImageInfo info = { VK_NULL_HANDLE, view, layout };
	VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	write.dstSet = ctx.set;
	write.dstBinding = binding;
	write.dstArrayElement = slot;
	write.descriptorCount = 1;
	write.descriptorType = type;
	write.pImageInfo = &info;
	vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
}

bool BindImage(Image &img)
{
	if (ctx.nextImageSlot == kMaxImages)
	{
		printf("RT: all %u storage image slots are taken\n", kMaxImages);
		return false;
	}
	img.imageSlot = ctx.nextImageSlot++;
	WriteSlot(RT_BINDING_IMAGES, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, img.imageSlot, img.view, VK_IMAGE_LAYOUT_GENERAL);
	return true;
}

bool BindTexture(Image &img, VkImageLayout layout)
{
	if (ctx.nextTextureSlot == kMaxTextures)
	{
		printf("RT: all %u texture slots are taken\n", kMaxTextures);
		return false;
	}
	img.textureSlot = ctx.nextTextureSlot++;
	WriteSlot(RT_BINDING_TEXTURES, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, img.textureSlot, img.view, layout);
	return true;
}

// -rtstats: what the driver made of the pipeline, its wave size and the statistics it gives.
static void PrintPipelineStats(VkPipeline pipeline, const char *name)
{
	VkPipelineInfoKHR info = { VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR };
	info.pipeline = pipeline;
	uint32_t count = 0;
	if (vkGetPipelineExecutablePropertiesKHR(ctx.device, &info, &count, nullptr) != VK_SUCCESS || !count)
		return;
	std::vector<VkPipelineExecutablePropertiesKHR> executables(count, { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR });
	vkGetPipelineExecutablePropertiesKHR(ctx.device, &info, &count, executables.data());
	for (uint32_t i = 0; i < count; i++)
	{
		VkPipelineExecutableInfoKHR which = { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR };
		which.pipeline = pipeline;
		which.executableIndex = i;
		uint32_t n = 0;
		vkGetPipelineExecutableStatisticsKHR(ctx.device, &which, &n, nullptr);
		std::vector<VkPipelineExecutableStatisticKHR> stats(n, { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR });
		vkGetPipelineExecutableStatisticsKHR(ctx.device, &which, &n, stats.data());
		std::string line = std::string("RT shader: ") + name + ": wave" + std::to_string(executables[i].subgroupSize);
		for (const VkPipelineExecutableStatisticKHR &s : stats)
		{
			line += std::string(", ") + s.name + " ";
			if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR)
				line += std::to_string(s.value.u64);
			else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR)
				line += std::to_string(s.value.i64);
			else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR)
				line += std::to_string(s.value.f64);
			else
				line += s.value.b32 ? "yes" : "no";
		}
		printf("%s\n", line.c_str());
	}
}

static VkShaderModule CreateModule(const unsigned char *spirv, size_t size)
{
	// dxc -Fh gives bytes; the driver reads 32-bit words, so copy them to aligned memory.
	std::vector<uint32_t> words((size + 3) / 4);
	memcpy(words.data(), spirv, size);
	VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	ci.codeSize = size;
	ci.pCode = words.data();
	VkShaderModule module = VK_NULL_HANDLE;
	Check(vkCreateShaderModule(ctx.device, &ci, nullptr, &module), "vkCreateShaderModule");
	return module;
}

Pipeline CreateComputePipeline(const unsigned char *spirv, size_t size, const char *name)
{
	const VkShaderModule module = CreateModule(spirv, size);
	if (!module)
		return VK_NULL_HANDLE;
	VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
	ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	ci.stage.module = module;
	ci.stage.pName = "main";
	ci.stage.pSpecializationInfo = DiagSpecialization(name);
	ci.layout = ctx.pipelineLayout;
	if (ctx.pipelineStats)
		ci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
	VkPipeline pipeline = VK_NULL_HANDLE;
	const auto start = std::chrono::steady_clock::now();
	Check(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline), "vkCreateComputePipelines");
	if (pipeline && ctx.pipelineStats)
		PrintPipelineStats(pipeline, name);
	// GPU-AV instruments every shader as its pipeline is made: the big ones take a while.
	const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
	if (seconds > 1 || !pipeline)
	{
		printf("RT_Init: making pipeline %s %s %.1f s\n", name, pipeline ? "took" : "failed after", seconds);
		fflush(stdout);
	}
	vkDestroyShaderModule(ctx.device, module, nullptr);
	if (pipeline)
		SetName(VK_OBJECT_TYPE_PIPELINE, pipeline, name);
	return pipeline;
}

VkPipeline CreateGraphicsPipeline(const unsigned char *vs, size_t vsSize, const char *vsName,
	const unsigned char *ps, size_t psSize, const char *psName, VkFormat colorFormat)
{
	const VkShaderModule vertex = CreateModule(vs, vsSize);
	const VkShaderModule fragment = CreateModule(ps, psSize);
	VkPipeline pipeline = VK_NULL_HANDLE;
	if (vertex && fragment)
	{
		VkPipelineShaderStageCreateInfo stages[2] = {
			{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO },
			{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO },
		};
		stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
		stages[0].module = vertex;
		stages[0].pName = "main";
		stages[0].pSpecializationInfo = DiagSpecialization(vsName);
		stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
		stages[1].module = fragment;
		stages[1].pName = "main";
		stages[1].pSpecializationInfo = DiagSpecialization(psName);

		VkPipelineVertexInputStateCreateInfo vertexInput = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
		VkPipelineInputAssemblyStateCreateInfo assembly = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
		assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
		VkPipelineViewportStateCreateInfo viewport = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
		viewport.viewportCount = 1;
		viewport.scissorCount = 1;
		VkPipelineRasterizationStateCreateInfo raster = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
		raster.polygonMode = VK_POLYGON_MODE_FILL;
		raster.cullMode = VK_CULL_MODE_NONE;
		raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
		raster.lineWidth = 1.0f;
		VkPipelineMultisampleStateCreateInfo multisample = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
		multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
		VkPipelineColorBlendAttachmentState attachment = {};
		attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
			| VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
		VkPipelineColorBlendStateCreateInfo blend = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
		blend.attachmentCount = 1;
		blend.pAttachments = &attachment;
		const VkDynamicState dynamicStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dynamic = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
		dynamic.dynamicStateCount = (uint32_t)std::size(dynamicStates);
		dynamic.pDynamicStates = dynamicStates;
		VkPipelineRenderingCreateInfo rendering = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
		rendering.colorAttachmentCount = 1;
		rendering.pColorAttachmentFormats = &colorFormat;

		VkGraphicsPipelineCreateInfo ci = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering };
		ci.stageCount = 2;
		ci.pStages = stages;
		ci.pVertexInputState = &vertexInput;
		ci.pInputAssemblyState = &assembly;
		ci.pViewportState = &viewport;
		ci.pRasterizationState = &raster;
		ci.pMultisampleState = &multisample;
		ci.pColorBlendState = &blend;
		ci.pDynamicState = &dynamic;
		ci.layout = ctx.pipelineLayout;
		Check(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline),
			"vkCreateGraphicsPipelines");
		if (pipeline)
			SetName(VK_OBJECT_TYPE_PIPELINE, pipeline, psName);
	}
	if (vertex)
		vkDestroyShaderModule(ctx.device, vertex, nullptr);
	if (fragment)
		vkDestroyShaderModule(ctx.device, fragment, nullptr);
	return pipeline;
}

void BindGlobals(Cmd cmd)
{
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipelineLayout, 0, 1, &ctx.set, 0, nullptr);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ctx.pipelineLayout, 0, 1, &ctx.set, 0, nullptr);
}

void ImageBarrier(Cmd cmd, const Image &image,
	VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkImageLayout oldLayout,
	VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess, VkImageLayout newLayout)
{
	VkImageMemoryBarrier2 barrier = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	barrier.srcStageMask = srcStage;
	barrier.srcAccessMask = srcAccess;
	barrier.dstStageMask = dstStage;
	barrier.dstAccessMask = dstAccess;
	barrier.oldLayout = oldLayout;
	barrier.newLayout = newLayout;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = image.image;
	barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	VkDependencyInfo dependency = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dependency.imageMemoryBarrierCount = 1;
	dependency.pImageMemoryBarriers = &barrier;
	vkCmdPipelineBarrier2(cmd, &dependency);
}

void GlobalBarrier(Cmd cmd,
	VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
	VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
{
	VkMemoryBarrier2 barrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	barrier.srcStageMask = srcStage;
	barrier.srcAccessMask = srcAccess;
	barrier.dstStageMask = dstStage;
	barrier.dstAccessMask = dstAccess;
	VkDependencyInfo dependency = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers = &barrier;
	vkCmdPipelineBarrier2(cmd, &dependency);
}

VkCommandBuffer BeginOneShot()
{
	VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
	ai.commandPool = ctx.oneShotPool;
	ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	ai.commandBufferCount = 1;
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	if (!Check(vkAllocateCommandBuffers(ctx.device, &ai, &cmd), "vkAllocateCommandBuffers"))
		return VK_NULL_HANDLE;
	VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(cmd, &begin);
	DiagCommandsBegin(cmd, kOneShotSlot, nullptr);
	return cmd;
}

bool EndOneShot(VkCommandBuffer cmd)
{
	VkFence fence = VK_NULL_HANDLE;
	const VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	DiagCommandsEnd(cmd, nullptr, nullptr);
	bool ok = !ctx.lost && Check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer")
		&& Check(vkCreateFence(ctx.device, &fi, nullptr, &fence), "vkCreateFence");
	if (ok)
	{
		VkCommandBufferSubmitInfo buffer = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
		buffer.commandBuffer = cmd;
		VkSubmitInfo2 submit = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
		submit.commandBufferInfoCount = 1;
		submit.pCommandBufferInfos = &buffer;
		ok = Check(vkQueueSubmit2(ctx.queue, 1, &submit, fence), "vkQueueSubmit2");
		if (ok)
			DiagSubmitted(kOneShotSlot, fence);
		ok = ok && WaitFence(fence, kOneShotSlot, "a one-shot command buffer");
		DiagSubmitted(kOneShotSlot, VK_NULL_HANDLE);
	}
	if (fence)
		vkDestroyFence(ctx.device, fence, nullptr);
	vkFreeCommandBuffers(ctx.device, ctx.oneShotPool, 1, &cmd);
	return ok;
}

bool UploadRing::Create(VkDeviceSize bytesPerFrame)
{
	sliceSize = bytesPerFrame;
	return CreateBuffer(buffer, bytesPerFrame * kFramesInFlight, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::Upload,
		"upload ring");
}

void UploadRing::Destroy()
{
	DestroyBuffer(buffer);
}

void UploadRing::BeginFrame(uint32_t frame)
{
	begin = offset = frame * sliceSize;
}

VkDeviceAddress UploadRing::Push(const void *data, VkDeviceSize size, VkDeviceSize align)
{
	const VkDeviceSize at = (offset + align - 1) & ~(align - 1);
	if (at + size > begin + sliceSize)
	{
		printf("RT: the upload ring is full (%llu bytes a frame)\n", (unsigned long long)sliceSize);
		return 0;
	}
	memcpy(buffer.mapped + at, data, size);
	offset = at + size;
	return buffer.address + at;
}

void UploadRing::Flush()
{
	vmaFlushAllocation(ctx.allocator, buffer.allocation, begin, offset - begin);
}

}
