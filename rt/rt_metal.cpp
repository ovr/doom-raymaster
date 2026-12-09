// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The GPU layer on Metal 4 (rt_mtl.h): the device, buffers, images, set 0, pipelines, commands,
// acceleration structures and timestamps.

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include "rt_mtl.h"
#include "rt_diag.h"

#include <objc/message.h>
#include <objc/runtime.h>

#include <algorithm>
#include <cstring>
#include <unordered_map>

namespace rt {

Metal mtl;

namespace {

constexpr VkDeviceSize kPushBytes = 1 << 20;	// a chunk of a command buffer's push constants and small writes
constexpr VkDeviceSize kScratchAlignment = 256;
constexpr MTL::Stages kComputeStages = MTL::StageDispatch | MTL::StageBlit | MTL::StageAccelerationStructure;
constexpr MTL::Stages kAllStages = kComputeStages | MTL::StageVertex | MTL::StageFragment;

struct FormatInfo
{
	VkFormat vk;
	MTL::PixelFormat mtl;
	uint32_t bytes;
	bool storable;		// a tier 2 read_write format
};

constexpr FormatInfo kFormats[] = {
	{ VK_FORMAT_R8_UNORM, MTL::PixelFormatR8Unorm, 1, true },
	{ VK_FORMAT_R8G8_UNORM, MTL::PixelFormatRG8Unorm, 2, false },
	{ VK_FORMAT_R8G8B8A8_UNORM, MTL::PixelFormatRGBA8Unorm, 4, true },
	{ VK_FORMAT_B8G8R8A8_UNORM, MTL::PixelFormatBGRA8Unorm, 4, false },
	{ VK_FORMAT_R16G16_SFLOAT, MTL::PixelFormatRG16Float, 4, false },
	{ VK_FORMAT_R16G16B16A16_SFLOAT, MTL::PixelFormatRGBA16Float, 8, true },
	{ VK_FORMAT_R32_SFLOAT, MTL::PixelFormatR32Float, 4, true },
	{ VK_FORMAT_R32G32B32A32_SFLOAT, MTL::PixelFormatRGBA32Float, 16, true },
	{ VK_FORMAT_A2B10G10R10_UNORM_PACK32, MTL::PixelFormatRGB10A2Unorm, 4, false },
};

const FormatInfo *Find(VkFormat format)
{
	for (const FormatInfo &f : kFormats)
		if (f.vk == format)
			return &f;
	return nullptr;
}

// The instance count WriteInstances left in a command buffer, by the instance buffer's address,
// for the TLAS build that follows (Metal has no inactive instance: only the active are written).
std::unordered_map<VkDeviceAddress, VkDeviceAddress> instanceCounts;

void Resident(MTL::Allocation *a)
{
	mtl.residency->addAllocation(a);
	mtl.residencyDirty = true;
}

void NotResident(MTL::Allocation *a)
{
	mtl.residency->removeAllocation(a);
	mtl.residencyDirty = true;
}

void WriteArgument(uint32_t id, uint64_t value)
{
	memcpy(mtl.arguments.mapped + (size_t)id * 8, &value, 8);
}

const char *ErrorText(NS::Error *error)
{
	return error && error->localizedDescription() ? error->localizedDescription()->utf8String() : "no reason given";
}

bool CreateCmd(MetalCmd &c, uint32_t slot, const char *name)
{
	AutoreleasePool pool;
	c.slot = slot;
	c.allocator = mtl.device->newCommandAllocator();
	c.cb = mtl.device->newCommandBuffer();
	MTL4::ArgumentTableDescriptor *td = MTL4::ArgumentTableDescriptor::alloc()->init();
	td->setMaxBufferBindCount(2);
	NS::Error *error = nullptr;
	c.table = mtl.device->newArgumentTable(td, &error);
	td->release();
	if (!c.allocator || !c.cb || !c.table)
	{
		printf("RT_Init: Metal command buffer '%s': %s\n", name, ErrorText(error));
		return false;
	}
	c.cb->setLabel(Str(name));
	c.pushes.emplace_back();
	return CreateBuffer(c.pushes.back(), kPushBytes, 0, Memory::Upload, name);
}

void DestroyCmd(MetalCmd &c)
{
	for (Buffer &b : c.pushes)
		DestroyBuffer(b);
	if (c.table)
		c.table->release();
	if (c.cb)
		c.cb->release();
	if (c.allocator)
		c.allocator->release();
	c = MetalCmd();
}

VkDeviceSize Remaining(const Buffer *b, VkDeviceAddress at)
{
	return b && at >= b->address && at < b->address + b->size ? b->size - (at - b->address) : 0;
}

// A geometry of a primitive acceleration structure, autoreleased. Its ranges are what the counts
// cover, not the rest of the buffer: Metal sizes the scratch by them (it has no maxVertex).
MTL4::AccelerationStructureGeometryDescriptor *DescribeGeometry(const AccelGeometry &g)
{
	if (g.kind == AccelKind::Triangles)
	{
		MTL4::AccelerationStructureTriangleGeometryDescriptor *t =
			MTL4::AccelerationStructureTriangleGeometryDescriptor::alloc()->init()->autorelease();
		t->setVertexBuffer(MTL4::BufferRange::Make(g.data, (VkDeviceSize)(g.maxVertex + 1) * g.vertexStride));
		t->setVertexFormat(g.halfVertices ? MTL::AttributeFormatHalf3 : MTL::AttributeFormatFloat3);
		t->setVertexStride(g.vertexStride);
		t->setIndexBuffer(MTL4::BufferRange::Make(g.indices, (VkDeviceSize)g.count * 12));
		t->setIndexType(MTL::IndexTypeUInt32);
		t->setTriangleCount(g.count);
		t->setOpaque(g.opaque);
		t->setAllowDuplicateIntersectionFunctionInvocation(false);
		return t;
	}
	MTL4::AccelerationStructureBoundingBoxGeometryDescriptor *b =
		MTL4::AccelerationStructureBoundingBoxGeometryDescriptor::alloc()->init()->autorelease();
	b->setBoundingBoxBuffer(MTL4::BufferRange::Make(g.data, (VkDeviceSize)g.count * sizeof(VkAabbPositionsKHR)));
	b->setBoundingBoxStride(sizeof(VkAabbPositionsKHR));
	b->setBoundingBoxCount(g.count);
	b->setOpaque(false);
	b->setAllowDuplicateIntersectionFunctionInvocation(false);
	return b;
}

// Called inside an AutoreleasePool; the caller releases the descriptor.
MTL4::AccelerationStructureDescriptor *Describe(const AccelGeometry *geometries, uint32_t count, uint32_t flags)
{
	const AccelGeometry &g = geometries[0];
	MTL4::AccelerationStructureDescriptor *desc = nullptr;
	switch (g.kind)
	{
	case AccelKind::Triangles:
	case AccelKind::Boxes:
	{
		std::vector<NS::Object *> list(count);
		for (uint32_t i = 0; i < count; i++)
			list[i] = DescribeGeometry(geometries[i]);
		MTL4::PrimitiveAccelerationStructureDescriptor *p = MTL4::PrimitiveAccelerationStructureDescriptor::alloc()->init();
		p->setGeometryDescriptors(NS::Array::array(list.data(), count));
		desc = p;
		break;
	}
	case AccelKind::Instances:
	{
		MTL4::IndirectInstanceAccelerationStructureDescriptor *i =
			MTL4::IndirectInstanceAccelerationStructureDescriptor::alloc()->init();
		i->setInstanceDescriptorBuffer(MTL4::BufferRange::Make(g.data,
			(VkDeviceSize)g.count * sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor)));
		i->setInstanceDescriptorStride(sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor));
		i->setInstanceDescriptorType(MTL::AccelerationStructureInstanceDescriptorTypeIndirect);
		i->setMaxInstanceCount(g.count);
		const auto count = instanceCounts.find(g.data);
		if (count != instanceCounts.end())
			i->setInstanceCountBuffer(MTL4::BufferRange::Make(count->second, 4));
		desc = i;
		break;
	}
	}
	MTL::AccelerationStructureUsage usage = MTL::AccelerationStructureUsageNone;
	if (flags & kAccelFastBuild)
		usage |= MTL::AccelerationStructureUsagePreferFastBuild;
	if (flags & kAccelAllowUpdate)
		usage |= MTL::AccelerationStructureUsageRefit;
	desc->setUsage(usage);
	return desc;
}

}

MTL::PixelFormat PixelFormatOf(VkFormat format)
{
	const FormatInfo *f = Find(format);
	return f ? f->mtl : MTL::PixelFormatInvalid;
}

uint32_t BytesPerPixel(VkFormat format)
{
	const FormatInfo *f = Find(format);
	return f ? f->bytes : 0;
}

bool LoadBackend()
{
	AutoreleasePool pool;
	MTL::Device *device = MTL::CreateSystemDefaultDevice();
	if (!device)
	{
		printf("RT: no Metal device\n");
		return false;
	}
	const bool metal4 = device->supportsFamily(MTL::GPUFamilyMetal4);
	if (!metal4)
		printf("RT: %s has no Metal 4 (an Apple GPU on macOS 26 has)\n", device->name()->utf8String());
	device->release();
	return metal4;
}

void UnloadBackend()
{
}

bool MetalInit()
{
	AutoreleasePool pool;
	mtl.device = MTL::CreateSystemDefaultDevice();
	if (!mtl.device)
		return false;
	mtl.rayTracing = mtl.device->supportsRaytracing();
	if (!mtl.rayTracing)
		printf("RT_Init: no ray tracing (%s): Metal presents the screen, the software renderer draws the 3D view\n",
			mtl.device->name()->utf8String());
	mtl.queue = mtl.device->newMTL4CommandQueue();
	mtl.event = mtl.device->newSharedEvent();
	MTL::ResidencySetDescriptor *rd = MTL::ResidencySetDescriptor::alloc()->init();
	rd->setLabel(Str("rt"));
	rd->setInitialCapacity(4096);
	NS::Error *error = nullptr;
	mtl.residency = mtl.device->newResidencySet(rd, &error);
	rd->release();
	if (!mtl.queue || !mtl.event || !mtl.residency)
	{
		printf("RT_Init: Metal queue, event or residency set: %s\n", ErrorText(error));
		return false;
	}
	mtl.queue->addResidencySet(mtl.residency);

	if (!CreateBuffer(mtl.arguments, (VkDeviceSize)RT_ARGUMENT_IDS * 8, 0, Memory::Upload, "set 0"))
		return false;
	memset(mtl.arguments.mapped, 0, mtl.arguments.size);
	const struct { MTL::SamplerMinMagFilter filter; MTL::SamplerAddressMode address; } kinds[RT_SAMPLER_COUNT] = {
		{ MTL::SamplerMinMagFilterNearest, MTL::SamplerAddressModeClampToEdge },	// RT_SAMPLER_POINT_CLAMP
		{ MTL::SamplerMinMagFilterLinear, MTL::SamplerAddressModeClampToEdge },		// RT_SAMPLER_LINEAR_CLAMP
		{ MTL::SamplerMinMagFilterNearest, MTL::SamplerAddressModeRepeat },		// RT_SAMPLER_POINT_WRAP
		{ MTL::SamplerMinMagFilterLinear, MTL::SamplerAddressModeRepeat },		// RT_SAMPLER_LINEAR_WRAP
	};
	for (uint32_t i = 0; i < RT_SAMPLER_COUNT; i++)
	{
		MTL::SamplerDescriptor *sd = MTL::SamplerDescriptor::alloc()->init();
		sd->setMinFilter(kinds[i].filter);
		sd->setMagFilter(kinds[i].filter);
		sd->setSAddressMode(kinds[i].address);
		sd->setTAddressMode(kinds[i].address);
		sd->setRAddressMode(kinds[i].address);
		sd->setSupportArgumentBuffers(true);
		mtl.samplers[i] = mtl.device->newSamplerState(sd);
		sd->release();
		if (!mtl.samplers[i])
			return false;
		WriteArgument(RT_BINDING_SAMPLERS + i, mtl.samplers[i]->gpuResourceID()._impl);
	}
	if (!DiagInit())
		return false;
	for (uint32_t i = 0; i < kFramesInFlight; i++)
		if (!CreateCmd(mtl.frames[i], i, "frame"))
			return false;
	return CreateCmd(mtl.oneShot, kOneShotSlot, "one-shot");
}

void MetalShutdown()
{
	if (!mtl.device)
		return;
	FreeTransient();
	for (MetalCmd &c : mtl.frames)
		DestroyCmd(c);
	DestroyCmd(mtl.oneShot);
	DiagShutdown();
	for (MTL::SamplerState *&s : mtl.samplers)
		if (s)
		{
			s->release();
			s = nullptr;
		}
	DestroyBuffer(mtl.arguments);
	if (mtl.residency)
	{
		mtl.queue->removeResidencySet(mtl.residency);
		mtl.residency->release();
	}
	if (mtl.event)
		mtl.event->release();
	if (mtl.queue)
		mtl.queue->release();
	mtl.device->release();
	const DebugOptions options = mtl.options;
	mtl = Metal();
	mtl.options = options;
}

bool DeviceReady()
{
	return mtl.device != nullptr;
}

bool DeviceLost()
{
	return mtl.lost;
}

bool RayTracing()
{
	return mtl.rayTracing;
}

int DeviceMessages()
{
	return -1;
}

const DebugOptions &DeviceOptions()
{
	return mtl.options;
}

uint32_t TextureSlotsUsed()
{
	return mtl.nextTextureSlot;
}

uint32_t ImageSlotsUsed()
{
	return mtl.nextImageSlot;
}

double TimestampPeriodMs()
{
	const uint64_t hz = mtl.device ? mtl.device->queryTimestampFrequency() : 0;
	return hz ? 1000.0 / (double)hz : 0.0;
}

bool FormatStorable(VkFormat format)
{
	const FormatInfo *f = Find(format);
	return f && f->storable;
}

bool CreateBuffer(Buffer &b, VkDeviceSize size, VkBufferUsageFlags, Memory memory, const char *name)
{
	AutoreleasePool pool;
	const MTL::ResourceOptions options = memory == Memory::Gpu ? MTL::ResourceStorageModePrivate
		: MTL::ResourceStorageModeShared;
	MTL::Buffer *buffer = mtl.device->newBuffer(std::max<VkDeviceSize>(size, 16), options);
	if (!buffer)
	{
		printf("RT: a Metal buffer of %llu bytes (%s) failed\n", (unsigned long long)size, name ? name : "?");
		return false;
	}
	if (name)
		buffer->setLabel(Str(name));
	b.handle = buffer;
	b.mapped = memory == Memory::Gpu ? nullptr : (uint8_t *)buffer->contents();
	b.address = buffer->gpuAddress();
	b.size = size;
	Resident(buffer);
	RegisterBuffer(b, name);
	return true;
}

void DestroyBuffer(Buffer &b)
{
	if (MTL::Buffer *buffer = MetalBuffer(b))
	{
		UnregisterBuffer(b);
		NotResident(buffer);
		buffer->release();
	}
	b = Buffer();
}

void FlushBuffer(const Buffer &)
{
}

void InvalidateBuffer(const Buffer &)
{
}

bool CreateImage(Image &img, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, const char *name)
{
	AutoreleasePool pool;
	const MTL::PixelFormat pixelFormat = PixelFormatOf(format);
	if (pixelFormat == MTL::PixelFormatInvalid)
	{
		printf("RT: no Metal format for %d (%s)\n", (int)format, name ? name : "?");
		return false;
	}
	MTL::TextureDescriptor *d = MTL::TextureDescriptor::alloc()->init();
	d->setTextureType(MTL::TextureType2D);
	d->setPixelFormat(pixelFormat);
	d->setWidth(extent.width);
	d->setHeight(extent.height);
	d->setStorageMode(MTL::StorageModePrivate);
	MTL::TextureUsage u = MTL::TextureUsageUnknown;
	if (usage & VK_IMAGE_USAGE_STORAGE_BIT)
		u |= MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite;
	if (usage & VK_IMAGE_USAGE_SAMPLED_BIT)
		u |= MTL::TextureUsageShaderRead;
	if (usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
		u |= MTL::TextureUsageRenderTarget;
	d->setUsage(u);
	MTL::Texture *texture = mtl.device->newTexture(d);
	d->release();
	if (!texture)
	{
		printf("RT: a Metal texture %ux%u (%s) failed\n", extent.width, extent.height, name ? name : "?");
		return false;
	}
	if (name)
		texture->setLabel(Str(name));
	img.handle = texture;
	img.format = format;
	img.extent = extent;
	Resident(texture);
	return true;
}

void DestroyImage(Image &img)
{
	if (MTL::Texture *texture = MetalTexture(img))
	{
		NotResident(texture);
		texture->release();
	}
	img = Image();
}

bool BindImage(Image &img)
{
	if (mtl.nextImageSlot == kMaxImages)
	{
		printf("RT: all %u storage image slots are taken\n", kMaxImages);
		return false;
	}
	img.imageSlot = mtl.nextImageSlot++;
	WriteArgument(RT_BINDING_IMAGES + img.imageSlot, MetalTexture(img)->gpuResourceID()._impl);
	return true;
}

bool BindTexture(Image &img, VkImageLayout)
{
	if (mtl.nextTextureSlot == kMaxTextures)
	{
		printf("RT: all %u texture slots are taken\n", kMaxTextures);
		return false;
	}
	img.textureSlot = mtl.nextTextureSlot++;
	WriteArgument(RT_BINDING_TEXTURES + img.textureSlot, MetalTexture(img)->gpuResourceID()._impl);
	return true;
}

MTL::Library *CompileLibrary(const unsigned char *msl, size_t, const char *name)
{
	AutoreleasePool pool;
	MTL::CompileOptions *options = MTL::CompileOptions::alloc()->init();
	options->setLanguageVersion(MTL::LanguageVersion3_1);
	// Fast math drops isnan and reorders the classic view's arithmetic.
	options->setMathMode(MTL::MathModeSafe);
	NS::Error *error = nullptr;
	MTL::Library *library = mtl.device->newLibrary(Str((const char *)msl), options, &error);
	options->release();
	if (!library)
		printf("RT: %s does not compile for Metal: %s\n", name, ErrorText(error));
	return library;
}

// check.hlsli's specialization constants, as function constants 0 to 3.
MTL::FunctionConstantValues *FunctionConstants(const char *name)
{
	const VkSpecializationInfo *spec = DiagSpecialization(name);
	uint32_t data[4] = {};
	memcpy(data, spec->pData, sizeof(data));
	MTL::FunctionConstantValues *values = MTL::FunctionConstantValues::alloc()->init();
	const bool checks = data[0] != 0;
	values->setConstantValue(&checks, MTL::DataTypeBool, NS::UInteger(0));
	for (NS::UInteger i = 1; i < 4; i++)
		values->setConstantValue(&data[i], MTL::DataTypeUInt, i);
	return values;
}

Pipeline CreateComputePipeline(const unsigned char *code, size_t size, const char *name)
{
	AutoreleasePool pool;
	unsigned x = 0, y = 0, z = 0;
	if (sscanf((const char *)code, "// threads %u %u %u", &x, &y, &z) != 3 || !x || !y || !z)
	{
		printf("RT: %s has no group size\n", name);
		return nullptr;
	}
	MTL::Library *library = CompileLibrary(code, size, name);
	if (!library)
		return nullptr;
	MTL::FunctionConstantValues *values = FunctionConstants(name);
	NS::Error *error = nullptr;
	MTL::Function *function = library->newFunction(Str("main0"), values, &error);
	values->release();
	library->release();
	MTL::ComputePipelineState *state = function ? mtl.device->newComputePipelineState(function, &error) : nullptr;
	if (function)
		function->release();
	if (!state)
	{
		printf("RT: the Metal pipeline %s failed: %s\n", name, ErrorText(error));
		return nullptr;
	}
	if (state->maxTotalThreadsPerThreadgroup() < (NS::UInteger)x * y * z)
	{
		printf("RT: %s needs %u threads a group, Metal gives it %lu\n", name, x * y * z,
			(unsigned long)state->maxTotalThreadsPerThreadgroup());
		state->release();
		return nullptr;
	}
	MetalPipeline *p = new MetalPipeline;
	p->state = state;
	p->threads = MTL::Size(x, y, z);
	return p;
}

void DestroyPipeline(Pipeline &pipeline)
{
	if (pipeline)
	{
		pipeline->state->release();
		delete pipeline;
	}
	pipeline = nullptr;
}

MTL4::ComputeCommandEncoder *ComputeEncoder(Cmd cmd)
{
	if (!cmd->compute)
	{
		// Retained, and its autorelease drained here: the game's thread has no pool of its own.
		AutoreleasePool pool;
		cmd->compute = cmd->cb->computeCommandEncoder()->retain();
		cmd->compute->barrierAfterQueueStages(kAllStages, kComputeStages, MTL4::VisibilityOptionDevice);
		cmd->compute->setArgumentTable(cmd->table);
		if (cmd->pipeline)
			cmd->compute->setComputePipelineState(cmd->pipeline->state);
	}
	return cmd->compute;
}

void EndEncoder(Cmd cmd)
{
	if (cmd->compute)
	{
		cmd->compute->endEncoding();
		cmd->compute->release();
		cmd->compute = nullptr;
	}
}

// A chunk is reused only once its command buffer is begun again, after the GPU finished it.
Pushed PushData(Cmd cmd, const void *data, size_t size, size_t align)
{
	VkDeviceSize at = (cmd->pushOffset + align - 1) & ~(VkDeviceSize)(align - 1);
	if (at + size > kPushBytes)
	{
		if (size > kPushBytes)
		{
			printf("RT: %zu bytes do not fit a Metal push chunk\n", size);
			return {};
		}
		if (++cmd->pushChunk == cmd->pushes.size())
		{
			cmd->pushes.emplace_back();
			if (!CreateBuffer(cmd->pushes.back(), kPushBytes, 0, Memory::Upload, "pushes"))
			{
				cmd->pushes.pop_back();
				cmd->pushChunk--;
				return {};
			}
		}
		at = 0;
	}
	const Buffer &b = cmd->pushes[cmd->pushChunk];
	memcpy(b.mapped + at, data, size);
	cmd->pushOffset = at + size;
	return { &b, at, b.address + at };
}

void BeginCmd(MetalCmd &c)
{
	c.allocator->reset();
	c.cb->beginCommandBuffer(c.allocator);
	c.compute = nullptr;
	c.pipeline = nullptr;
	c.pushChunk = 0;
	c.pushOffset = 0;
	c.recording = true;
	c.table->setAddress(mtl.arguments.address, 0);
}

bool CommitCmd(MetalCmd &c, MTL::Drawable *drawable, uint64_t &value)
{
	AutoreleasePool pool;
	EndEncoder(&c);
	c.cb->endCommandBuffer();
	c.recording = false;
	if (mtl.lost)
		return false;
	if (mtl.residencyDirty)
	{
		mtl.residency->commit();
		mtl.residencyDirty = false;
	}
	if (drawable)
		mtl.queue->wait(drawable);
	MTL4::CommitOptions *options = MTL4::CommitOptions::alloc()->init();
	const uint32_t slot = c.slot;
	options->addFeedbackHandler([slot](MTL4::CommitFeedback *feedback) {
		if (NS::Error *error = feedback->error())
			DiagCommandError(slot, ErrorText(error));
	});
	const MTL4::CommandBuffer *buffers[] = { c.cb };
	mtl.queue->commit(buffers, 1, options);
	options->release();
	value = ++mtl.submitted;
	mtl.queue->signalEvent(mtl.event, value);
	if (drawable)
		mtl.queue->signalDrawable(drawable);
	DiagCommitted(slot, value);
	return true;
}

void FreeTransient()
{
	for (Buffer &b : mtl.transient)
		DestroyBuffer(b);
	mtl.transient.clear();
}

void BindGlobals(Cmd cmd)
{
	cmd->table->setAddress(mtl.arguments.address, 0);
}

void PushBytes(Cmd cmd, const void *data, uint32_t size)
{
	if (const Pushed p = PushData(cmd, data, size); p.address)
		cmd->table->setAddress(p.address, 1);
}

void BindPipeline(Cmd cmd, Pipeline pipeline)
{
	cmd->pipeline = pipeline;
	ComputeEncoder(cmd)->setComputePipelineState(pipeline->state);
}

void Dispatch(Cmd cmd, uint32_t x, uint32_t y, uint32_t z)
{
	ComputeEncoder(cmd)->dispatchThreadgroups(MTL::Size(x, y, z), cmd->pipeline->threads);
}

// Every barrier waits for all that came before: an encoder that opens later waits on the queue.
void ImageBarrier(Cmd cmd, const Image &, VkPipelineStageFlags2, VkAccessFlags2, VkImageLayout,
	VkPipelineStageFlags2, VkAccessFlags2, VkImageLayout)
{
	if (cmd->compute)
		cmd->compute->barrierAfterEncoderStages(kComputeStages, kComputeStages, MTL4::VisibilityOptionDevice);
}

void GlobalBarrier(Cmd cmd, VkPipelineStageFlags2, VkAccessFlags2, VkPipelineStageFlags2, VkAccessFlags2)
{
	if (cmd->compute)
		cmd->compute->barrierAfterEncoderStages(kComputeStages, kComputeStages, MTL4::VisibilityOptionDevice);
}

void CopyBuffer(Cmd cmd, const Buffer &src, VkDeviceSize srcOffset, const Buffer &dst, VkDeviceSize dstOffset,
	VkDeviceSize size)
{
	ComputeEncoder(cmd)->copyFromBuffer(MetalBuffer(src), srcOffset, MetalBuffer(dst), dstOffset, size);
}

void FillBuffer(Cmd cmd, const Buffer &b, uint32_t value)
{
	if ((value & 0xff) * 0x01010101u != value)
		printf("RT: FillBuffer on Metal takes a byte; 0x%08x is not one\n", value);
	ComputeEncoder(cmd)->fillBuffer(MetalBuffer(b), NS::Range(0, b.size), (uint8_t)value);
}

void UploadImages(Cmd cmd, const Buffer &staging, Image *const *images, const VkDeviceSize *offsets, size_t count)
{
	MTL4::ComputeCommandEncoder *enc = ComputeEncoder(cmd);
	for (size_t i = 0; i < count; i++)
	{
		const Image &img = *images[i];
		const NS::UInteger row = (NS::UInteger)img.extent.width * BytesPerPixel(img.format);
		enc->copyFromBuffer(MetalBuffer(staging), offsets[i], row, row * img.extent.height,
			MTL::Size(img.extent.width, img.extent.height, 1), MetalTexture(img), 0, 0, MTL::Origin(0, 0, 0));
	}
	enc->barrierAfterEncoderStages(MTL::StageBlit, kComputeStages, MTL4::VisibilityOptionDevice);
}

void CopyImageToBuffer(Cmd cmd, const Image &image, VkOffset2D offset, VkExtent2D size, const Buffer &dst)
{
	const NS::UInteger row = (NS::UInteger)size.width * BytesPerPixel(image.format);
	ComputeEncoder(cmd)->copyFromTexture(MetalTexture(image), 0, 0, MTL::Origin(offset.x, offset.y, 0),
		MTL::Size(size.width, size.height, 1), MetalBuffer(dst), 0, row, row * size.height);
}

void CopyImage(Cmd cmd, const Image &src, const Image &dst, VkExtent2D size)
{
	ComputeEncoder(cmd)->copyFromTexture(MetalTexture(src), 0, 0, MTL::Origin(0, 0, 0),
		MTL::Size(size.width, size.height, 1), MetalTexture(dst), 0, 0, MTL::Origin(0, 0, 0));
}

// No clear in a compute encoder: black comes from a buffer, freed once the GPU is past it.
void ClearImage(Cmd cmd, const Image &image)
{
	const uint32_t bpp = BytesPerPixel(image.format);
	const VkDeviceSize bytes = (VkDeviceSize)image.extent.width * image.extent.height * bpp;
	Buffer black;
	if (!bpp || !CreateBuffer(black, bytes, 0, Memory::Upload, "clear"))
		return;
	memset(black.mapped, 0, bytes);
	if (bpp == 4 && image.format != VK_FORMAT_R32_SFLOAT)
		for (VkDeviceSize i = 3; i < bytes; i += 4)
			black.mapped[i] = 0xff;
	const NS::UInteger row = (NS::UInteger)image.extent.width * bpp;
	ComputeEncoder(cmd)->copyFromBuffer(MetalBuffer(black), 0, row, row * image.extent.height,
		MTL::Size(image.extent.width, image.extent.height, 1), MetalTexture(image), 0, 0, MTL::Origin(0, 0, 0));
	mtl.transient.push_back(black);
}

bool CreateTimestamps(TimestampPool &pool, uint32_t count)
{
	AutoreleasePool autorelease;
	MTL4::CounterHeapDescriptor *d = MTL4::CounterHeapDescriptor::alloc()->init();
	d->setType(MTL4::CounterHeapTypeTimestamp);
	d->setCount(count);
	NS::Error *error = nullptr;
	MTL4::CounterHeap *heap = mtl.device->newCounterHeap(d, &error);
	d->release();
	if (!heap)
	{
		printf("RT: a Metal timestamp heap failed: %s\n", ErrorText(error));
		return false;
	}
	pool = new MetalTimestamps;
	pool->heap = heap;
	pool->count = count;
	return true;
}

void DestroyTimestamps(TimestampPool &pool)
{
	if (pool)
	{
		pool->heap->release();
		delete pool;
	}
	pool = nullptr;
}

// Invalidating races the GPU's writes of the slot's first marks (they read 0): the callers
// read only the marks the frame wrote, so nothing is reset.
void ResetTimestamps(Cmd, TimestampPool, uint32_t, uint32_t)
{
}

void WriteTimestamp(Cmd cmd, TimestampPool pool, uint32_t index)
{
	// Between encoders: inside one, the first is not written and the others may come out of
	// order. The split costs -rtstats a queue barrier per mark.
	EndEncoder(cmd);
	cmd->cb->writeTimestampIntoHeap(pool->heap, index);
}

bool ReadTimestamps(TimestampPool pool, uint32_t first, uint32_t count, uint64_t *ticks)
{
	AutoreleasePool autorelease;
	NS::Data *data = pool->heap->resolveCounterRange(NS::Range(first, count));
	if (!data || data->length() < count * sizeof(MTL4::TimestampHeapEntry))
		return false;
	// An immutable NSData: -bytes, which metal-cpp does not wrap.
	const auto bytes = (const void *(*)(const void *, SEL))objc_msgSend;
	const MTL4::TimestampHeapEntry *entries = (const MTL4::TimestampHeapEntry *)bytes(data, sel_registerName("bytes"));
	for (uint32_t i = 0; i < count; i++)
	{
		ticks[i] = entries[i].timestamp;
		if (!ticks[i] || (i && ticks[i] < ticks[i - 1]))
			return false;
	}
	return true;
}

AccelSizes AccelBuildSizes(const AccelGeometry *geometries, uint32_t count, uint32_t flags)
{
	AutoreleasePool pool;
	MTL4::AccelerationStructureDescriptor *desc = Describe(geometries, count, flags);
	const MTL::AccelerationStructureSizes s = mtl.device->accelerationStructureSizes(desc);
	desc->release();
	return { s.accelerationStructureSize, s.buildScratchBufferSize, s.refitScratchBufferSize };
}

VkDeviceSize AccelScratchAlignment()
{
	return kScratchAlignment;
}

bool CreateAccel(Accel &as, AccelKind, VkDeviceSize size, const char *name)
{
	AutoreleasePool pool;
	MTL::AccelerationStructure *a = mtl.device->newAccelerationStructure(size);
	if (!a)
	{
		printf("RT: a Metal acceleration structure of %llu bytes (%s) failed\n", (unsigned long long)size,
			name ? name : "?");
		return false;
	}
	if (name)
		a->setLabel(Str(name));
	Resident(a);
	as.handle = a;
	as.address = a->gpuResourceID()._impl;
	return true;
}

void DestroyAccel(Accel &as)
{
	if (MTL::AccelerationStructure *a = (MTL::AccelerationStructure *)as.handle)
	{
		NotResident(a);
		a->release();
	}
	as = Accel();
}

void BuildAccel(Cmd cmd, Accel &as, const AccelGeometry *geometries, uint32_t count, uint32_t flags, bool update,
	const Buffer &scratch, VkDeviceSize scratchOffset)
{
	AutoreleasePool pool;
	MTL4::AccelerationStructureDescriptor *desc = Describe(geometries, count, flags);
	const VkDeviceAddress at = ((scratch.address + kScratchAlignment - 1) & ~(kScratchAlignment - 1)) + scratchOffset;
	const MTL4::BufferRange range = MTL4::BufferRange::Make(at, Remaining(&scratch, at));
	MTL::AccelerationStructure *a = (MTL::AccelerationStructure *)as.handle;
	if (update)
		ComputeEncoder(cmd)->refitAccelerationStructure(a, desc, a, range);
	else
		ComputeEncoder(cmd)->buildAccelerationStructure(a, desc, range);
	desc->release();
}

bool CreateAccelSizeQueries(AccelSizeQueries &queries, uint32_t count)
{
	queries = new Buffer();
	return CreateBuffer(*queries, (VkDeviceSize)count * 8, 0, Memory::Readback, "accel.sizes");
}

void DestroyAccelSizeQueries(AccelSizeQueries &queries)
{
	if (queries)
	{
		DestroyBuffer(*queries);
		delete queries;
	}
	queries = nullptr;
}

// 8 bytes a size, zeroed first: Metal may write only the low 4.
void WriteCompactedSizes(Cmd cmd, const Accel *const *as, uint32_t count, AccelSizeQueries queries)
{
	memset(queries->mapped, 0, (size_t)count * 8);
	for (uint32_t i = 0; i < count; i++)
		ComputeEncoder(cmd)->writeCompactedAccelerationStructureSize((MTL::AccelerationStructure *)as[i]->handle,
			MTL4::BufferRange::Make(queries->address + i * 8, 8));
}

bool ReadCompactedSizes(AccelSizeQueries queries, uint32_t count, uint64_t *sizes)
{
	memcpy(sizes, queries->mapped, (size_t)count * 8);
	return true;
}

void CopyAccelCompact(Cmd cmd, const Accel &src, const Accel &dst)
{
	ComputeEncoder(cmd)->copyAndCompactAccelerationStructure((MTL::AccelerationStructure *)src.handle,
		(MTL::AccelerationStructure *)dst.handle);
}

VkDeviceSize InstanceBytes()
{
	return sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor);
}

// Every instance keeps its place, as InstanceIndex() needs: an inactive one names any active
// BLAS with mask 0, as a null one can't be named.
void WriteInstances(Cmd cmd, const Buffer &instances, const AccelInstance *list, uint32_t count)
{
	const Accel *any = nullptr;
	for (uint32_t i = 0; i < count && !any; i++)
		any = list[i].blas;
	const uint32_t n = any ? count : 0;
	MTL::IndirectAccelerationStructureInstanceDescriptor *out =
		(MTL::IndirectAccelerationStructureInstanceDescriptor *)instances.mapped;
	for (uint32_t i = 0; i < n; i++)
	{
		const AccelInstance &in = list[i];
		MTL::IndirectAccelerationStructureInstanceDescriptor &d = out[i];
		memset(&d, 0, sizeof(d));
		float *m = (float *)&d.transformationMatrix;	// 4 columns of 3
		for (int c = 0; c < 4; c++)
			for (int r = 0; r < 3; r++)
				m[c * 3 + r] = in.transform[r][c];
		d.options = MTL::AccelerationStructureInstanceOptionDisableTriangleCulling
			| (in.noOpaque ? MTL::AccelerationStructureInstanceOptionNonOpaque : 0);
		d.mask = in.blas ? in.mask : 0;
		d.userID = in.customIndex;
		d.accelerationStructureID._impl = (in.blas ? in.blas : any)->address;
	}
	instanceCounts[instances.address] = PushData(cmd, &n, sizeof(n), 16).address;
}

void BindTlas(const Accel &tlas)
{
	WriteArgument(RT_BINDING_TLAS, tlas.address);
}

Cmd BeginOneShot()
{
	if (mtl.oneShot.recording)
	{
		printf("RT: a one-shot command buffer began inside another\n");
		return nullptr;
	}
	BeginCmd(mtl.oneShot);
	DiagCommandsBegin(&mtl.oneShot, kOneShotSlot, nullptr);
	return &mtl.oneShot;
}

bool EndOneShot(Cmd cmd)
{
	DiagCommandsEnd(cmd, nullptr, nullptr);
	uint64_t value = 0;
	const bool ok = CommitCmd(*cmd, nullptr, value) && WaitValue(value, kOneShotSlot, "a one-shot command buffer");
	if (ok)
		FreeTransient();
	return ok;
}

bool WaitIdle(const char *what)
{
	if (!mtl.event)
		return true;
	const bool ok = WaitValue(mtl.submitted, UINT32_MAX, what);
	if (ok)
		FreeTransient();
	return ok;
}

bool UploadRing::Create(VkDeviceSize bytesPerFrame)
{
	sliceSize = bytesPerFrame;
	return CreateBuffer(buffer, bytesPerFrame * kFramesInFlight, 0, Memory::Upload, "upload ring");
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
}

}
