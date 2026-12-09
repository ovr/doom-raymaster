// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// NRD's ReLAX on Vulkan. NRD's SPIR-V binds registers shifted by LibraryDesc::spirvBindingOffsets,
// so its pipelines can't use the bindless layout; each has two sets of its own:
//
//   set resourcesSpaceIndex (0)                set constantBufferAndSamplersSpaceIndex (1)
//     textureOffset + t<i>: sampled images       samplerOffset + s<i>: NRD's samplers, immutable
//     storageOffset + u<i>: storage images       constantBufferOffset + b0: constants, dynamic UBO
//
// Set 0's layout follows the pipeline's ranges; its sets come from a pool per frame in flight,
// reset when the slot comes round, so the caller's views may change from frame to frame. Set 1
// is made once; the constants go to a host-visible ring, a slice per frame in flight.

#include "rt_nrd.h"
#include "rt_vk.h"
#include "rt_diag.h"
#include "rt_stats.h"

#include <NRD.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>

namespace rt {

namespace {

constexpr nrd::Identifier kDenoiser = 0;
constexpr VkAccessFlags2 kShaderAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
	| VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;

struct NrdPipeline
{
	VkDescriptorSetLayout resources = VK_NULL_HANDLE;
	VkPipelineLayout layout = VK_NULL_HANDLE;
	VkPipeline pipeline = VK_NULL_HANDLE;
};

struct State
{
	nrd::Instance *instance = nullptr;
	VkExtent2D size = {};		// resourceSize: the pools', the most the caller may ask for
	uint32_t resourceSet = 0, constantSet = 1;
	uint32_t textureBinding = 0, storageBinding = 0, samplerBinding = 0, constantBinding = 0;

	VkDescriptorSetLayout constantLayout = VK_NULL_HANDLE;
	VkDescriptorPool constantPool = VK_NULL_HANDLE;
	VkDescriptorSet constants = VK_NULL_HANDLE;
	Buffer ring;
	VkDeviceSize ringStride = 0;
	uint32_t ringSlots = 0;		// per frame in flight: NRD's most dispatches in a frame

	std::vector<NrdPipeline> pipelines;
	std::vector<Image> permanent, transient;
	VkDescriptorPool pools[kFramesInFlight] = {};
	VkDeviceSize bytes = 0;

	VkQueryPool queries = VK_NULL_HANDLE;
	uint64_t timestampMask = 0;
	bool timed[kFramesInFlight] = {};

	uint32_t frameIndex = 0;
	uint16_t rectPrev[2] = {};
	float smoothedMs = 0.0f;
	bool fresh = true;		// new textures: CLEAR_AND_RESTART
};

State n;
bool allowed = true;

VkFormat VulkanFormat(nrd::Format format)
{
	switch (format)
	{
	case nrd::Format::R8_UNORM:		return VK_FORMAT_R8_UNORM;
	case nrd::Format::R8_SNORM:		return VK_FORMAT_R8_SNORM;
	case nrd::Format::R8_UINT:		return VK_FORMAT_R8_UINT;
	case nrd::Format::R8_SINT:		return VK_FORMAT_R8_SINT;
	case nrd::Format::RG8_UNORM:		return VK_FORMAT_R8G8_UNORM;
	case nrd::Format::RG8_SNORM:		return VK_FORMAT_R8G8_SNORM;
	case nrd::Format::RG8_UINT:		return VK_FORMAT_R8G8_UINT;
	case nrd::Format::RG8_SINT:		return VK_FORMAT_R8G8_SINT;
	case nrd::Format::RGBA8_UNORM:		return VK_FORMAT_R8G8B8A8_UNORM;
	case nrd::Format::RGBA8_SNORM:		return VK_FORMAT_R8G8B8A8_SNORM;
	case nrd::Format::RGBA8_UINT:		return VK_FORMAT_R8G8B8A8_UINT;
	case nrd::Format::RGBA8_SINT:		return VK_FORMAT_R8G8B8A8_SINT;
	case nrd::Format::RGBA8_SRGB:		return VK_FORMAT_R8G8B8A8_SRGB;
	case nrd::Format::R16_UNORM:		return VK_FORMAT_R16_UNORM;
	case nrd::Format::R16_SNORM:		return VK_FORMAT_R16_SNORM;
	case nrd::Format::R16_UINT:		return VK_FORMAT_R16_UINT;
	case nrd::Format::R16_SINT:		return VK_FORMAT_R16_SINT;
	case nrd::Format::R16_SFLOAT:		return VK_FORMAT_R16_SFLOAT;
	case nrd::Format::RG16_UNORM:		return VK_FORMAT_R16G16_UNORM;
	case nrd::Format::RG16_SNORM:		return VK_FORMAT_R16G16_SNORM;
	case nrd::Format::RG16_UINT:		return VK_FORMAT_R16G16_UINT;
	case nrd::Format::RG16_SINT:		return VK_FORMAT_R16G16_SINT;
	case nrd::Format::RG16_SFLOAT:		return VK_FORMAT_R16G16_SFLOAT;
	case nrd::Format::RGBA16_UNORM:		return VK_FORMAT_R16G16B16A16_UNORM;
	case nrd::Format::RGBA16_SNORM:		return VK_FORMAT_R16G16B16A16_SNORM;
	case nrd::Format::RGBA16_UINT:		return VK_FORMAT_R16G16B16A16_UINT;
	case nrd::Format::RGBA16_SINT:		return VK_FORMAT_R16G16B16A16_SINT;
	case nrd::Format::RGBA16_SFLOAT:	return VK_FORMAT_R16G16B16A16_SFLOAT;
	case nrd::Format::R32_UINT:		return VK_FORMAT_R32_UINT;
	case nrd::Format::R32_SINT:		return VK_FORMAT_R32_SINT;
	case nrd::Format::R32_SFLOAT:		return VK_FORMAT_R32_SFLOAT;
	case nrd::Format::RG32_UINT:		return VK_FORMAT_R32G32_UINT;
	case nrd::Format::RG32_SINT:		return VK_FORMAT_R32G32_SINT;
	case nrd::Format::RG32_SFLOAT:		return VK_FORMAT_R32G32_SFLOAT;
	case nrd::Format::RGB32_UINT:		return VK_FORMAT_R32G32B32_UINT;
	case nrd::Format::RGB32_SINT:		return VK_FORMAT_R32G32B32_SINT;
	case nrd::Format::RGB32_SFLOAT:		return VK_FORMAT_R32G32B32_SFLOAT;
	case nrd::Format::RGBA32_UINT:		return VK_FORMAT_R32G32B32A32_UINT;
	case nrd::Format::RGBA32_SINT:		return VK_FORMAT_R32G32B32A32_SINT;
	case nrd::Format::RGBA32_SFLOAT:	return VK_FORMAT_R32G32B32A32_SFLOAT;
	case nrd::Format::R10_G10_B10_A2_UNORM:	return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
	case nrd::Format::R10_G10_B10_A2_UINT:	return VK_FORMAT_A2B10G10R10_UINT_PACK32;
	case nrd::Format::R11_G11_B10_UFLOAT:	return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
	case nrd::Format::R9_G9_B9_E5_UFLOAT:	return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
	default:				return VK_FORMAT_UNDEFINED;
	}
}

uint32_t DivideUp(uint32_t size, uint32_t factor)
{
	return (size + factor - 1) / factor;
}

bool CreatePoolImage(Image &img, const nrd::TextureDesc &desc)
{
	const VkFormat format = VulkanFormat(desc.format);
	VkFormatProperties properties = {};
	vkGetPhysicalDeviceFormatProperties(ctx.physical, format, &properties);
	const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
	if (format == VK_FORMAT_UNDEFINED || (properties.optimalTilingFeatures & need) != need)
	{
		printf("RT NRD: the GPU can't store NRD's format %u\n", (unsigned)desc.format);
		return false;
	}
	const uint32_t factor = std::max<uint32_t>(desc.downsampleFactor, 1);
	const VkExtent2D extent = { DivideUp(n.size.width, factor), DivideUp(n.size.height, factor) };
	if (!CreateImage(img, format, extent, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, "nrd.pool"))
		return false;
	VmaAllocationInfo info = {};
	vmaGetAllocationInfo(ctx.allocator, img.allocation, &info);
	n.bytes += info.size;
	return true;
}

bool CreateConstants(const nrd::InstanceDesc &desc)
{
	const VkDeviceSize align = std::max<VkDeviceSize>(ctx.properties.limits.minUniformBufferOffsetAlignment, 16);
	n.ringStride = (std::max<VkDeviceSize>(desc.constantBufferMaxDataSize, 1) + align - 1) / align * align;
	n.ringSlots = std::max<uint32_t>(desc.descriptorPoolDesc.setsMaxNum, 1);
	if (n.ringStride > ctx.properties.limits.maxUniformBufferRange)
	{
		printf("RT NRD: NRD's constants (%u bytes) are larger than a uniform buffer\n", desc.constantBufferMaxDataSize);
		return false;
	}
	if (!CreateBuffer(n.ring, n.ringStride * n.ringSlots * kFramesInFlight, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::Upload,
			"nrd.constants"))
		return false;

	VkSampler samplers[(size_t)nrd::Sampler::MAX_NUM] = {};
	std::vector<VkDescriptorSetLayoutBinding> bindings;
	bindings.push_back({ n.constantBinding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr });
	for (uint32_t i = 0; i < desc.samplersNum; i++)
	{
		samplers[i] = ctx.samplers[desc.samplers[i] == nrd::Sampler::NEAREST_CLAMP ? RT_SAMPLER_POINT_CLAMP : RT_SAMPLER_LINEAR_CLAMP];
		bindings.push_back({ n.samplerBinding + i, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &samplers[i] });
	}
	VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	li.bindingCount = (uint32_t)bindings.size();
	li.pBindings = bindings.data();
	if (!Check(vkCreateDescriptorSetLayout(ctx.device, &li, nullptr, &n.constantLayout), "vkCreateDescriptorSetLayout"))
		return false;

	const VkDescriptorPoolSize sizes[] = {
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1 },
		{ VK_DESCRIPTOR_TYPE_SAMPLER, std::max<uint32_t>(desc.samplersNum, 1) },
	};
	VkDescriptorPoolCreateInfo pi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pi.maxSets = 1;
	pi.poolSizeCount = (uint32_t)std::size(sizes);
	pi.pPoolSizes = sizes;
	if (!Check(vkCreateDescriptorPool(ctx.device, &pi, nullptr, &n.constantPool), "vkCreateDescriptorPool"))
		return false;
	VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ai.descriptorPool = n.constantPool;
	ai.descriptorSetCount = 1;
	ai.pSetLayouts = &n.constantLayout;
	if (!Check(vkAllocateDescriptorSets(ctx.device, &ai, &n.constants), "vkAllocateDescriptorSets"))
		return false;

	const VkDescriptorBufferInfo buffer = { n.ring.buffer, 0, n.ringStride };
	VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	write.dstSet = n.constants;
	write.dstBinding = n.constantBinding;
	write.descriptorCount = 1;
	write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	write.pBufferInfo = &buffer;
	vkUpdateDescriptorSets(ctx.device, 1, &write, 0, nullptr);
	return true;
}

bool CreatePipeline(NrdPipeline &p, const nrd::PipelineDesc &desc, const char *entry)
{
	std::vector<VkDescriptorSetLayoutBinding> bindings;
	for (uint32_t r = 0; r < desc.resourceRangesNum; r++)
	{
		const nrd::ResourceRangeDesc &range = desc.resourceRanges[r];
		const bool storage = range.descriptorType == nrd::DescriptorType::STORAGE_TEXTURE;
		for (uint32_t i = 0; i < range.descriptorsNum; i++)
			bindings.push_back({ (storage ? n.storageBinding : n.textureBinding) + i,
				storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
				1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr });
	}
	VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	li.bindingCount = (uint32_t)bindings.size();
	li.pBindings = bindings.data();
	if (!Check(vkCreateDescriptorSetLayout(ctx.device, &li, nullptr, &p.resources), "vkCreateDescriptorSetLayout"))
		return false;

	VkDescriptorSetLayout sets[2] = {};
	sets[n.resourceSet] = p.resources;
	sets[n.constantSet] = n.constantLayout;
	VkPipelineLayoutCreateInfo pl = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	pl.setLayoutCount = 2;
	pl.pSetLayouts = sets;
	if (!Check(vkCreatePipelineLayout(ctx.device, &pl, nullptr, &p.layout), "vkCreatePipelineLayout"))
		return false;

	const nrd::ComputeShaderDesc &spirv = desc.computeShaderSPIRV;
	if (!spirv.bytecode || !spirv.size)
	{
		printf("RT NRD: NRD was built without SPIR-V\n");
		return false;
	}
	// The embedded bytes need not be 4-byte aligned; the driver reads words.
	std::vector<uint32_t> words((size_t)(spirv.size + 3) / 4);
	memcpy(words.data(), spirv.bytecode, (size_t)spirv.size);
	VkShaderModuleCreateInfo mi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	mi.codeSize = (size_t)spirv.size;
	mi.pCode = words.data();
	VkShaderModule module = VK_NULL_HANDLE;
	if (!Check(vkCreateShaderModule(ctx.device, &mi, nullptr, &module), "vkCreateShaderModule"))
		return false;
	VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
	ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	ci.stage.module = module;
	ci.stage.pName = entry;
	ci.layout = p.layout;
	const bool ok = Check(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipeline),
		"vkCreateComputePipelines");
	vkDestroyShaderModule(ctx.device, module, nullptr);
	if (ok)
		SetName(VK_OBJECT_TYPE_PIPELINE, p.pipeline, (std::string("nrd.") + entry).c_str());
	return ok;
}

bool CreatePools(const nrd::InstanceDesc &desc)
{
	n.permanent.resize(desc.permanentPoolSize);
	n.transient.resize(desc.transientPoolSize);
	for (uint32_t i = 0; i < desc.permanentPoolSize; i++)
		if (!CreatePoolImage(n.permanent[i], desc.permanentPool[i]))
			return false;
	for (uint32_t i = 0; i < desc.transientPoolSize; i++)
		if (!CreatePoolImage(n.transient[i], desc.transientPool[i]))
			return false;

	VkCommandBuffer cmd = BeginOneShot();
	if (!cmd)
		return false;
	for (std::vector<Image> *pool : { &n.permanent, &n.transient })
		for (const Image &img : *pool)
			ImageBarrier(cmd, img, VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kShaderAccess, VK_IMAGE_LAYOUT_GENERAL);
	if (!EndOneShot(cmd))
		return false;

	const nrd::DescriptorPoolDesc &limits = desc.descriptorPoolDesc;
	const VkDescriptorPoolSize sizes[] = {
		{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, std::max<uint32_t>(n.ringSlots * limits.perSetTexturesMaxNum, 1) },
		{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, std::max<uint32_t>(n.ringSlots * limits.perSetStorageTexturesMaxNum, 1) },
	};
	VkDescriptorPoolCreateInfo pi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pi.maxSets = n.ringSlots;
	pi.poolSizeCount = (uint32_t)std::size(sizes);
	pi.pPoolSizes = sizes;
	for (VkDescriptorPool &pool : n.pools)
		if (!Check(vkCreateDescriptorPool(ctx.device, &pi, nullptr, &pool), "vkCreateDescriptorPool"))
			return false;
	return true;
}

bool CreateTimer()
{
	uint32_t count = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical, &count, nullptr);
	std::vector<VkQueueFamilyProperties> families(count);
	vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical, &count, families.data());
	const uint32_t bits = ctx.queueFamily < count ? families[ctx.queueFamily].timestampValidBits : 0;
	if (!bits)
		return true;	// no GPU times, nothing else lost
	n.timestampMask = bits >= 64 ? ~0ull : (1ull << bits) - 1;
	VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
	qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
	qi.queryCount = 2 * kFramesInFlight;
	return Check(vkCreateQueryPool(ctx.device, &qi, nullptr, &n.queries), "vkCreateQueryPool");
}

VkImageView View(const nrd::ResourceDesc &resource, const NrdInputs &in)
{
	switch (resource.type)
	{
	case nrd::ResourceType::IN_MV:				return in.motion->view;
	case nrd::ResourceType::IN_NORMAL_ROUGHNESS:		return in.normalRoughness->view;
	case nrd::ResourceType::IN_VIEWZ:			return in.viewZ->view;
	case nrd::ResourceType::IN_DIFF_RADIANCE_HITDIST:	return in.diffuse->view;
	case nrd::ResourceType::OUT_DIFF_RADIANCE_HITDIST:	return in.output->view;
	case nrd::ResourceType::PERMANENT_POOL:
		return resource.indexInPool < n.permanent.size() ? n.permanent[resource.indexInPool].view : VK_NULL_HANDLE;
	case nrd::ResourceType::TRANSIENT_POOL:
		return resource.indexInPool < n.transient.size() ? n.transient[resource.indexInPool].view : VK_NULL_HANDLE;
	default:						return VK_NULL_HANDLE;
	}
}

}

void NrdAllow(bool allow)
{
	allowed = allow;
}

bool NrdReady()
{
	return n.instance != nullptr;
}

VkDeviceSize NrdBytes()
{
	return n.bytes;
}

bool NrdInit(uint32_t maxWidth, uint32_t maxHeight)
{
	if (n.instance && n.size.width >= maxWidth && n.size.height >= maxHeight)
		return true;
	NrdShutdown();
	if (!allowed)
	{
		printf("RT NRD: off (-nonrd)\n");
		return false;
	}
	if (!maxWidth || !maxHeight || maxWidth > UINT16_MAX || maxHeight > UINT16_MAX)
	{
		printf("RT NRD: no size %ux%u\n", maxWidth, maxHeight);
		return false;
	}
	const auto start = std::chrono::steady_clock::now();

	const nrd::LibraryDesc &library = *nrd::GetLibraryDesc();
	if (library.normalEncoding != nrd::NormalEncoding::R10_G10_B10_A2_UNORM
		|| library.roughnessEncoding != nrd::RoughnessEncoding::LINEAR)
	{
		printf("RT NRD: NRD packs normals and roughness otherwise than rt_nrd.h says\n");
		return false;
	}
	const nrd::DenoiserDesc denoiser = { kDenoiser, nrd::Denoiser::RELAX_DIFFUSE };
	nrd::InstanceCreationDesc creation = {};
	creation.denoisers = &denoiser;
	creation.denoisersNum = 1;
	if (nrd::CreateInstance(creation, n.instance) != nrd::Result::SUCCESS || !n.instance)
	{
		printf("RT NRD: nrd::CreateInstance failed\n");
		n.instance = nullptr;
		return false;
	}
	n.size = { maxWidth, maxHeight };

	const nrd::InstanceDesc &desc = *nrd::GetInstanceDesc(*n.instance);
	if (desc.resourcesSpaceIndex > 1 || desc.constantBufferAndSamplersSpaceIndex > 1
		|| desc.resourcesSpaceIndex == desc.constantBufferAndSamplersSpaceIndex
		|| desc.samplersNum > (uint32_t)nrd::Sampler::MAX_NUM)
	{
		printf("RT NRD: NRD's register spaces are not the two sets this layer makes\n");
		NrdShutdown();
		return false;
	}
	const nrd::SPIRVBindingOffsets &offsets = library.spirvBindingOffsets;
	n.resourceSet = desc.resourcesSpaceIndex;
	n.constantSet = desc.constantBufferAndSamplersSpaceIndex;
	n.textureBinding = offsets.textureOffset + desc.resourcesBaseRegisterIndex;
	n.storageBinding = offsets.storageTextureAndBufferOffset + desc.resourcesBaseRegisterIndex;
	n.samplerBinding = offsets.samplerOffset + desc.samplersBaseRegisterIndex;
	n.constantBinding = offsets.constantBufferOffset + desc.constantBufferRegisterIndex;

	bool ok = CreateConstants(desc);
	n.pipelines.resize(desc.pipelinesNum);
	for (uint32_t i = 0; ok && i < desc.pipelinesNum; i++)
		ok = CreatePipeline(n.pipelines[i], desc.pipelines[i], desc.shaderEntryPoint);
	ok = ok && CreatePools(desc) && CreateTimer();
	if (!ok)
	{
		NrdShutdown();
		return false;
	}
	n.fresh = true;

	const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	printf("RT NRD: %s %u.%u.%u at most %ux%u: %u pipelines, %u + %u textures, %.0f MB, %.0f ms\n",
		nrd::GetDenoiserString(denoiser.denoiser), library.versionMajor, library.versionMinor, library.versionBuild,
		maxWidth, maxHeight, desc.pipelinesNum, desc.permanentPoolSize, desc.transientPoolSize,
		n.bytes / 1048576.0, ms);
	fflush(stdout);
	return true;
}

bool NrdDenoise(VkCommandBuffer cmd, uint32_t frame, const NrdInputs &in, const NrdSettings &settings)
{
	const uint32_t w = settings.width, h = settings.height;
	if (!n.instance || frame >= kFramesInFlight || !w || !h || w > n.size.width || h > n.size.height)
		return false;

	const bool restart = settings.restart || n.fresh;
	const float frameMs = settings.frameMs > 0.0f ? settings.frameMs : 1000.0f / 35.0f;
	// NRD's low pass of the frame time (NRDSettings.h): a stutter barely shortens the history.
	if (restart || n.smoothedMs <= 0.0f)
		n.smoothedMs = frameMs;
	else
		n.smoothedMs += (frameMs - n.smoothedMs) / (1.0f + 0.2f * 1000.0f / n.smoothedMs);

	nrd::CommonSettings common = {};
	memcpy(common.worldToViewMatrix, settings.worldToView, sizeof(common.worldToViewMatrix));
	memcpy(common.worldToViewMatrixPrev, settings.worldToViewPrev, sizeof(common.worldToViewMatrixPrev));
	memcpy(common.viewToClipMatrix, settings.viewToClip, sizeof(common.viewToClipMatrix));
	memcpy(common.viewToClipMatrixPrev, settings.viewToClipPrev, sizeof(common.viewToClipMatrixPrev));
	for (int i = 0; i < 3; i++)
		common.motionVectorScale[i] = settings.motionScale[i];
	for (int i = 0; i < 2; i++)
	{
		common.cameraJitter[i] = settings.jitter[i];
		common.cameraJitterPrev[i] = settings.jitterPrev[i];
	}
	common.resourceSize[0] = common.resourceSizePrev[0] = (uint16_t)n.size.width;
	common.resourceSize[1] = common.resourceSizePrev[1] = (uint16_t)n.size.height;
	common.rectSize[0] = (uint16_t)w;
	common.rectSize[1] = (uint16_t)h;
	common.rectSizePrev[0] = restart ? (uint16_t)w : n.rectPrev[0];
	common.rectSizePrev[1] = restart ? (uint16_t)h : n.rectPrev[1];
	// The caller's time, not NRD's timer: two runs of the same frames denoise alike.
	common.timeDeltaBetweenFrames = frameMs;
	common.denoisingRange = settings.denoisingRange;
	common.frameIndex = n.frameIndex++;
	common.accumulationMode = restart ? nrd::AccumulationMode::CLEAR_AND_RESTART : nrd::AccumulationMode::CONTINUE;
	if (nrd::SetCommonSettings(*n.instance, common) != nrd::Result::SUCCESS)
	{
		printf("RT NRD: nrd::SetCommonSettings refused the settings\n");
		return false;
	}
	n.rectPrev[0] = (uint16_t)w;
	n.rectPrev[1] = (uint16_t)h;
	n.fresh = false;

	// History in seconds, as NRD's defaults at 60 frames a second; the fast one a fifth of it.
	nrd::RelaxSettings relax;
	const float fps = 1000.0f / std::max(n.smoothedMs, 0.1f);
	const uint32_t frames = std::clamp(nrd::GetMaxAccumulatedFrameNum(nrd::RELAX_DEFAULT_ACCUMULATION_TIME, fps),
		1u, nrd::RELAX_MAX_HISTORY_FRAME_NUM);
	relax.diffuseMaxAccumulatedFrameNum = relax.specularMaxAccumulatedFrameNum = frames;
	relax.diffuseMaxFastAccumulatedFrameNum = relax.specularMaxFastAccumulatedFrameNum = std::max(frames / 5, 1u);
	relax.historyFixFrameNum = std::min(relax.historyFixFrameNum, relax.diffuseMaxFastAccumulatedFrameNum - 1);
	// NRD's radii are pixels tuned for 1080p: scaled, they cover as much of the screen at any height.
	const float scale = h / 1080.0f;
	relax.diffusePrepassBlurRadius *= scale;
	relax.specularPrepassBlurRadius *= scale;
	relax.historyFixBasePixelStride = relax.historyFixAlternatePixelStride
		= std::max(1u, (uint32_t)std::lround(relax.historyFixBasePixelStride * scale));
	// 3 a-trous passes, not 5: as close to the 256-sample reference at 1080p and 4K, no more
	// flicker, 0.4 ms less at 1440p.
	relax.atrousIterationNum = 3;
	if (settings.fast)
		relax.diffusePrepassBlurRadius = relax.specularPrepassBlurRadius = 0.0f;
	if (nrd::SetDenoiserSettings(*n.instance, kDenoiser, &relax) != nrd::Result::SUCCESS)
	{
		printf("RT NRD: nrd::SetDenoiserSettings refused the settings\n");
		return false;
	}

	const nrd::DispatchDesc *dispatches = nullptr;
	uint32_t count = 0;
	if (nrd::GetComputeDispatches(*n.instance, &kDenoiser, 1, dispatches, count) != nrd::Result::SUCCESS
		|| count > n.ringSlots)
	{
		printf("RT NRD: nrd::GetComputeDispatches gave %u dispatches for %u slots\n", count, n.ringSlots);
		return false;
	}
	vkResetDescriptorPool(ctx.device, n.pools[frame], 0);

	if (n.queries)
		vkCmdResetQueryPool(cmd, n.queries, frame * 2, 2);
	// Whatever wrote the inputs, and whatever read the output or the history before.
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kShaderAccess);
	if (n.queries)
		vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, n.queries, frame * 2);

	const nrd::InstanceDesc &desc = *nrd::GetInstanceDesc(*n.instance);
	const VkDeviceSize ringBase = frame * n.ringSlots * n.ringStride;
	uint32_t ringUsed = 0;
	uint32_t constants = (uint32_t)ringBase;
	std::vector<VkDescriptorImageInfo> images;
	std::vector<VkWriteDescriptorSet> writes;
	for (uint32_t d = 0; d < count; d++)
	{
		const nrd::DispatchDesc &dispatch = dispatches[d];
		const nrd::PipelineDesc &pipelineDesc = desc.pipelines[dispatch.pipelineIndex];
		const NrdPipeline &pipeline = n.pipelines[dispatch.pipelineIndex];

		VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
		ai.descriptorPool = n.pools[frame];
		ai.descriptorSetCount = 1;
		ai.pSetLayouts = &pipeline.resources;
		VkDescriptorSet set = VK_NULL_HANDLE;
		if (!Check(vkAllocateDescriptorSets(ctx.device, &ai, &set), "vkAllocateDescriptorSets"))
			return false;

		// dispatch.resources lists the pipeline's ranges one after the other.
		images.resize(dispatch.resourcesNum);
		writes.resize(dispatch.resourcesNum);
		uint32_t r = 0;
		for (uint32_t range = 0; range < pipelineDesc.resourceRangesNum; range++)
		{
			const nrd::ResourceRangeDesc &rangeDesc = pipelineDesc.resourceRanges[range];
			const bool storage = rangeDesc.descriptorType == nrd::DescriptorType::STORAGE_TEXTURE;
			for (uint32_t i = 0; i < rangeDesc.descriptorsNum && r < dispatch.resourcesNum; i++, r++)
			{
				const nrd::ResourceDesc &resource = dispatch.resources[r];
				const VkImageView view = View(resource, in);
				if (!view || resource.descriptorType != rangeDesc.descriptorType)
				{
					printf("RT NRD: %s needs %s, which it was not given\n", dispatch.name,
						nrd::GetResourceTypeString(resource.type));
					return false;
				}
				images[r] = { VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL };
				writes[r] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
				writes[r].dstSet = set;
				writes[r].dstBinding = (storage ? n.storageBinding : n.textureBinding) + i;
				writes[r].descriptorCount = 1;
				writes[r].descriptorType = storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
				writes[r].pImageInfo = &images[r];
			}
		}
		if (r != dispatch.resourcesNum)
		{
			printf("RT NRD: %s lists %u resources for %u descriptors\n", dispatch.name, dispatch.resourcesNum, r);
			return false;
		}
		vkUpdateDescriptorSets(ctx.device, r, writes.data(), 0, nullptr);

		// NRD rewrites its constants at the next call: they go to the ring now.
		if (dispatch.constantBufferDataSize && !dispatch.constantBufferDataMatchesPreviousDispatch)
		{
			constants = (uint32_t)(ringBase + ringUsed++ * n.ringStride);
			memcpy(n.ring.mapped + constants, dispatch.constantBufferData, dispatch.constantBufferDataSize);
		}

		if (d > 0)
			GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
				VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kShaderAccess);
		PassScope pass(cmd, (std::string("nrd.") + (dispatch.name ? dispatch.name : "?")).c_str());
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, n.resourceSet, 1, &set, 0, nullptr);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, n.constantSet, 1, &n.constants, 1, &constants);
		vkCmdDispatch(cmd, dispatch.gridWidth, dispatch.gridHeight, 1);
		if (StatsOn())	// -rtstats: each dispatch as a part of the denoiser's pass
			StatsPart(cmd, frame, "nrd " + std::to_string(d) + " " + (dispatch.name ? dispatch.name : "?"));
	}
	if (ringUsed)
		vmaFlushAllocation(ctx.allocator, n.ring.allocation, ringBase, ringUsed * n.ringStride);

	if (n.queries)
	{
		vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, n.queries, frame * 2 + 1);
		n.timed[frame] = true;
	}
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipelineLayout, 0, 1, &ctx.set, 0, nullptr);
	return true;
}

float NrdGpuMs(uint32_t frame)
{
	if (!n.queries || frame >= kFramesInFlight || !n.timed[frame])
		return -1.0f;
	uint64_t t[2] = {};
	if (vkGetQueryPoolResults(ctx.device, n.queries, frame * 2, 2, sizeof(t), t, sizeof(uint64_t),
		VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
		return -1.0f;
	return (float)((double)((t[1] - t[0]) & n.timestampMask) * ctx.properties.limits.timestampPeriod * 1e-6);
}

void NrdShutdown()
{
	if (ctx.device)
	{
		vkDeviceWaitIdle(ctx.device);
		for (NrdPipeline &p : n.pipelines)
		{
			if (p.pipeline)
				vkDestroyPipeline(ctx.device, p.pipeline, nullptr);
			if (p.layout)
				vkDestroyPipelineLayout(ctx.device, p.layout, nullptr);
			if (p.resources)
				vkDestroyDescriptorSetLayout(ctx.device, p.resources, nullptr);
		}
		for (VkDescriptorPool pool : n.pools)
			if (pool)
				vkDestroyDescriptorPool(ctx.device, pool, nullptr);
		if (n.constantPool)
			vkDestroyDescriptorPool(ctx.device, n.constantPool, nullptr);
		if (n.constantLayout)
			vkDestroyDescriptorSetLayout(ctx.device, n.constantLayout, nullptr);
		if (n.queries)
			vkDestroyQueryPool(ctx.device, n.queries, nullptr);
		for (std::vector<Image> *pool : { &n.permanent, &n.transient })
			for (Image &img : *pool)
				DestroyImage(img);
		DestroyBuffer(n.ring);
	}
	if (n.instance)
		nrd::DestroyInstance(*n.instance);
	n = State();
}

}
