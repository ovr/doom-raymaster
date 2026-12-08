// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// -rtnrdtest: ReLAX on synthetic inputs, drawn instead of the game. A frame of the test:
//
//   nrd_test_cs fill: a camera 128 units over a flat floor, looking 60 degrees down: viewZ, the
//                     normal up, roughness 1, no motion, and a smooth two-colour pattern times
//                     (1 + white noise of +-0.8), new each frame; the clean pattern beside it
//   NrdDenoise:       ReLAX diffuse into the output
//   nrd_test_cs show: the output letterboxed into a 4:3 display image, which present scales
//
// One NRD instance, made for 3840x2160, runs the phases in turn: 1920x1080 and 3840x2160 from a
// restart, then 1920x1080 again with the history kept. Frames 1, 8, 32 and 64 are read back and
// compared with the clean pattern, and the GPU time of NRD's dispatches is kept for every frame.

#include "rt_nrd.h"
#include "rt_diag.h"

#include "nrd_test_cs.h"
#include "shaders/nrd_test.h"

#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>

namespace rt {

namespace {

using nrdtest::NrdTestPush;

struct Phase
{
	uint32_t width, height, frames;
	bool restart;
};

const Phase kPhases[] = {
	{ 1920, 1080, 64, true },
	{ 3840, 2160, 64, true },
	{ 1920, 1080, 8, false },	// the size changes, the history stays
};
constexpr uint32_t kPhaseCount = (uint32_t)std::size(kPhases);
const uint32_t kReadFrames[] = { 1, 8, 32, 64 };
constexpr uint32_t kSteadyFrame = 9;	// the first ones clear NRD's textures and fix the history
constexpr float kFrameMs = 1000.0f / 35.0f;
constexpr double kMaxBias = 2.0;	// percent of the clean mean
constexpr double kMinNoiseDrop = 10.0;	// by frame 32 of a restart

struct Slot
{
	bool valid = false;
	uint32_t phase = 0, frame = 0;
};

struct Test
{
	bool on = false;
	int result = 0;
	bool passed = true;
	uint32_t phase = 0, frame = 0;	// the frame recorded last, 1-based within its phase
	uint32_t seed = 0;

	Image motion, normalRoughness, viewZ, diffuse, clean, output, display;
	VkPipeline pipeline = VK_NULL_HANDLE;
	Buffer readback;
	NrdTestPush push = {};
	NrdSettings settings;
	Slot slots[kFramesInFlight];
	std::vector<float> gpuMs[kPhaseCount];	// by frame - 1, < 0 unknown
};

Test t;

float HalfToFloat(uint16_t h)
{
	const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
	uint32_t exponent = (h >> 10) & 0x1fu, mantissa = h & 0x3ffu, bits = sign;
	if (exponent == 0x1f)
		bits |= 0x7f800000u | (mantissa << 13);
	else if (exponent)
		bits |= ((exponent + 112) << 23) | (mantissa << 13);
	else if (mantissa)
	{
		exponent = 113;
		while (!(mantissa & 0x400u))
		{
			mantissa <<= 1;
			exponent--;
		}
		bits |= (exponent << 23) | ((mantissa & 0x3ffu) << 13);
	}
	float f;
	memcpy(&f, &bits, sizeof(f));
	return f;
}

// The top-left w x h of an RGBA16F image as luminance; with png, also as that PNG, gamma 2.2.
bool Read(const Image &img, uint32_t w, uint32_t h, std::vector<float> &luma, const char *png)
{
	VkCommandBuffer cmd = BeginOneShot();
	if (!cmd)
		return false;
	PassScope pass(cmd, "nrdtest.readback");
	ImageBarrier(cmd, img.image,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
	VkBufferImageCopy region = {};
	region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	region.imageExtent = { w, h, 1 };
	vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_GENERAL, t.readback.buffer, 1, &region);
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
	pass.End();
	if (!EndOneShot(cmd))
		return false;
	vmaInvalidateAllocation(ctx.allocator, t.readback.allocation, 0, VK_WHOLE_SIZE);

	const uint16_t *half = (const uint16_t *)t.readback.mapped;
	const size_t pixels = (size_t)w * h;
	luma.resize(pixels);
	std::vector<uint8_t> rgb(png ? pixels * 3 : 0);
	for (size_t i = 0; i < pixels; i++)
	{
		float c[3];
		for (int k = 0; k < 3; k++)
			c[k] = HalfToFloat(half[i * 4 + k]);
		luma[i] = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
		if (png)
			for (int k = 0; k < 3; k++)
				rgb[i * 3 + k] = (uint8_t)(std::pow(std::clamp(c[k], 0.0f, 1.0f), 1.0f / 2.2f) * 255.0f + 0.5f);
	}
	if (png && !stbi_write_png(png, (int)w, (int)h, 3, rgb.data(), (int)w * 3))
		printf("RT NRD test: can't write %s\n", png);
	return true;
}

struct Error
{
	double bias;		// mean of (x - clean), percent of the clean mean
	double deviation;	// standard deviation of (x - clean)
};

Error Compare(const std::vector<float> &x, const std::vector<float> &clean)
{
	double sum = 0.0, squares = 0.0, reference = 0.0;
	for (size_t i = 0; i < x.size(); i++)
	{
		const double d = (double)x[i] - clean[i];
		sum += d;
		squares += d * d;
		reference += clean[i];
	}
	const double count = (double)std::max<size_t>(x.size(), 1);
	const double mean = sum / count;
	return { 100.0 * mean / std::max(reference / count, 1e-9), std::sqrt(std::max(squares / count - mean * mean, 0.0)) };
}

void Check(const Phase &phase)
{
	const uint32_t w = phase.width, h = phase.height;
	char name[96];
	auto png = [&](const char *what) -> const char * {
		snprintf(name, sizeof(name), "nrdtest-%u-%ux%u-f%02u-%s.png", t.phase + 1, w, h, t.frame, what);
		return name;
	};
	// Pictures: the first and last of the first phase, the last at 4K, the first after the resize.
	const bool last = t.frame == phase.frames;
	const bool picture = t.phase == 0 ? t.frame == 1 || last : t.phase == 1 ? last : t.frame == 1;
	std::vector<float> clean, noisy, denoised;
	if (!Read(t.clean, w, h, clean, nullptr)
		|| !Read(t.diffuse, w, h, noisy, t.phase == 0 && last ? png("noisy") : nullptr)
		|| !Read(t.output, w, h, denoised, picture ? png("denoised") : nullptr))
	{
		t.passed = false;
		return;
	}
	const Error in = Compare(noisy, clean), out = Compare(denoised, clean);
	const double drop = in.deviation / std::max(out.deviation, 1e-12);
	bool ok = std::fabs(out.bias) <= kMaxBias;
	if (t.frame >= 32 && phase.restart)
		ok = ok && drop >= kMinNoiseDrop;
	t.passed = t.passed && ok;
	printf("RT NRD test %ux%u frame %2u: noisy mean %+6.2f %% std %.4f | denoised mean %+6.2f %% std %.4f | noise %5.1fx lower%s\n",
		w, h, t.frame, in.bias, in.deviation, out.bias, out.deviation, drop, ok ? "" : "  FAIL");
	fflush(stdout);
}

// The slot's fence has passed: the NRD time of the frame it held last is in.
void Collect(uint32_t slot)
{
	Slot &s = t.slots[slot];
	if (!s.valid)
		return;
	s.valid = false;
	std::vector<float> &times = t.gpuMs[s.phase];
	if (times.size() < s.frame)
		times.resize(s.frame, -1.0f);
	times[s.frame - 1] = NrdGpuMs(slot);
}

void Report()
{
	printf("RT NRD test: GPU time of NRD's dispatches, %s\n", ctx.properties.deviceName);
	for (uint32_t p = 0; p < kPhaseCount; p++)
	{
		const Phase &phase = kPhases[p];
		const std::vector<float> &times = t.gpuMs[p];
		const uint32_t first = phase.restart ? kSteadyFrame : 1;
		std::vector<float> steady;
		for (uint32_t f = first; f <= phase.frames && f <= times.size(); f++)
			if (times[f - 1] >= 0.0f)
				steady.push_back(times[f - 1]);
		if (steady.empty())
		{
			printf("  %ux%u: no times\n", phase.width, phase.height);
			continue;
		}
		// The median: a GPU idling between frames at 35 a second changes its clocks under us.
		std::sort(steady.begin(), steady.end());
		printf("  %ux%u%s: frames %u-%u median %.3f ms (%.3f - %.3f)", phase.width, phase.height,
			phase.restart ? "" : " after the resize, history kept", first, phase.frames,
			steady[steady.size() / 2], steady.front(), steady.back());
		if (phase.restart && !times.empty() && times[0] >= 0.0f)
			printf(", frame 1 with the clears %.3f ms", times[0]);
		printf("\n");
	}
	printf("RT NRD test: %s\n", t.passed ? "PASS" : "FAIL");
	fflush(stdout);
}

bool CreateTestImage(Image &img, VkFormat format, VkExtent2D extent)
{
	VkFormatProperties properties = {};
	vkGetPhysicalDeviceFormatProperties(ctx.physical, format, &properties);
	if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
	{
		printf("RT NRD test: the GPU can't store format %d\n", (int)format);
		return false;
	}
	return CreateImage(img, format, extent, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
		| VK_IMAGE_USAGE_TRANSFER_SRC_BIT, "nrdtest.image") && BindImage(img);
}

// LH view space (+x right, +y up, +z ahead) and D3D's projection with z in [0, 1].
void SetCamera()
{
	const float pitch = 60.0f * 3.14159265f / 180.0f;
	const float tanX = 1.0f, tanY = 9.0f / 16.0f;	// 90 degrees across a 16:9 picture
	const nrdtest::float3 o = { 0.0f, 0.0f, 128.0f };
	const nrdtest::float3 f = { std::cos(pitch), 0.0f, -std::sin(pitch) };
	const nrdtest::float3 r = { 0.0f, -1.0f, 0.0f };
	const nrdtest::float3 u = { std::sin(pitch), 0.0f, std::cos(pitch) };
	t.push.origin = o;
	t.push.forward = f;
	t.push.right = { r.x * tanX, r.y * tanX, r.z * tanX };
	t.push.up = { u.x * tanY, u.y * tanY, u.z * tanY };

	// Column-major: element (row, column) at [column * 4 + row].
	float *view = t.settings.worldToView;
	const nrdtest::float3 rows[3] = { r, u, f };
	for (int row = 0; row < 3; row++)
	{
		const nrdtest::float3 &a = rows[row];
		view[0 * 4 + row] = a.x;
		view[1 * 4 + row] = a.y;
		view[2 * 4 + row] = a.z;
		view[3 * 4 + row] = -(a.x * o.x + a.y * o.y + a.z * o.z);
	}
	view[15] = 1.0f;
	const float zNear = 1.0f, zFar = 10000.0f;
	float *clip = t.settings.viewToClip;
	clip[0] = 1.0f / tanX;
	clip[5] = 1.0f / tanY;
	clip[10] = zFar / (zFar - zNear);
	clip[14] = -zNear * zFar / (zFar - zNear);
	clip[11] = 1.0f;
	memcpy(t.settings.worldToViewPrev, t.settings.worldToView, sizeof(t.settings.worldToView));
	memcpy(t.settings.viewToClipPrev, t.settings.viewToClip, sizeof(t.settings.viewToClip));
	t.settings.frameMs = kFrameMs;
}

}

bool NrdTestInit()
{
	if (!NrdInit(NRD_TEST_MAX_WIDTH, NRD_TEST_MAX_HEIGHT))
	{
		printf("RT NRD test: no NRD\n");
		return false;
	}
	const VkExtent2D max = { NRD_TEST_MAX_WIDTH, NRD_TEST_MAX_HEIGHT };
	bool ok = CreateTestImage(t.motion, VK_FORMAT_R16G16_SFLOAT, max)
		&& CreateTestImage(t.normalRoughness, VK_FORMAT_A2B10G10R10_UNORM_PACK32, max)
		&& CreateTestImage(t.viewZ, VK_FORMAT_R32_SFLOAT, max)
		&& CreateTestImage(t.diffuse, VK_FORMAT_R16G16B16A16_SFLOAT, max)
		&& CreateTestImage(t.clean, VK_FORMAT_R16G16B16A16_SFLOAT, max)
		&& CreateTestImage(t.output, VK_FORMAT_R16G16B16A16_SFLOAT, max)
		&& BindTexture(t.output, VK_IMAGE_LAYOUT_GENERAL)
		&& CreateTestImage(t.display, VK_FORMAT_R8G8B8A8_UNORM, { NRD_TEST_MAX_WIDTH, NRD_TEST_DISPLAY_HEIGHT })
		&& BindTexture(t.display, VK_IMAGE_LAYOUT_GENERAL)
		&& CreateBuffer(t.readback, (VkDeviceSize)NRD_TEST_MAX_WIDTH * NRD_TEST_MAX_HEIGHT * 8,
			VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback, "nrdtest.readback");
	VkCommandBuffer cmd = ok ? BeginOneShot() : VK_NULL_HANDLE;
	if (cmd)
	{
		for (const Image *img : { &t.motion, &t.normalRoughness, &t.viewZ, &t.diffuse, &t.clean, &t.output, &t.display })
			ImageBarrier(cmd, img->image, VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
				VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
				VK_IMAGE_LAYOUT_GENERAL);
		ok = EndOneShot(cmd);
	}
	if (ok)
		t.pipeline = CreateComputePipeline(RT_SPIRV(nrd_test_cs));
	if (!ok || !t.pipeline)
	{
		printf("RT NRD test: setting up failed\n");
		NrdTestShutdown();
		return false;
	}

	SetCamera();
	t.push.motion = t.motion.imageSlot;
	t.push.normalRoughness = t.normalRoughness.imageSlot;
	t.push.viewZ = t.viewZ.imageSlot;
	t.push.diffuse = t.diffuse.imageSlot;
	t.push.clean = t.clean.imageSlot;
	t.push.display = t.display.imageSlot;
	t.push.output = t.output.textureSlot;
	t.on = true;
	VkDeviceSize bytes = 0;
	for (const Image *img : { &t.motion, &t.normalRoughness, &t.viewZ, &t.diffuse, &t.clean, &t.output, &t.display })
	{
		VmaAllocationInfo info = {};
		vmaGetAllocationInfo(ctx.allocator, img->allocation, &info);
		bytes += info.size;
	}
	printf("RT NRD test: %u phases; NRD's textures %.0f MB, the test's images %.0f MB\n", kPhaseCount,
		NrdBytes() / 1048576.0, bytes / 1048576.0);
	fflush(stdout);
	return true;
}

bool NrdTestRecord(VkCommandBuffer cmd, uint32_t frame, const Image *&shown)
{
	if (!t.on || t.result)
		return false;
	Collect(frame);
	const Phase &phase = kPhases[t.phase];
	t.frame++;
	t.slots[frame] = { true, t.phase, t.frame };

	// The last frame's NRD, show pass, present and readbacks are done with these images.
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	NrdTestPush push = t.push;
	push.mode = NRD_TEST_FILL;
	push.width = phase.width;
	push.height = phase.height;
	push.seed = t.seed++;
	{
		PassScope pass(cmd, "nrdtest.fill");
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, t.pipeline);
		Push(cmd, push);
		vkCmdDispatch(cmd, (phase.width + 7) / 8, (phase.height + 7) / 8, 1);
	}

	NrdInputs in;
	in.motion = t.motion.view;
	in.normalRoughness = t.normalRoughness.view;
	in.viewZ = t.viewZ.view;
	in.diffuse = t.diffuse.view;
	in.output = t.output.view;
	NrdSettings settings = t.settings;
	settings.width = phase.width;
	settings.height = phase.height;
	settings.restart = t.frame == 1 && phase.restart;
	bool denoised;
	{
		PassScope pass(cmd, "nrd");
		denoised = NrdDenoise(cmd, frame, in, settings);
	}
	if (!denoised)
	{
		printf("RT NRD test: NrdDenoise failed\n");
		t.passed = false;
		t.result = -1;
		return false;
	}

	push.mode = NRD_TEST_SHOW;
	PassScope pass(cmd, "nrdtest.show");
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, t.pipeline);
	Push(cmd, push);
	vkCmdDispatch(cmd, NRD_TEST_MAX_WIDTH / 8, NRD_TEST_DISPLAY_HEIGHT / 8, 1);
	ImageBarrier(cmd, t.display.image,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
	shown = &t.display;
	return true;
}

void NrdTestAfterFrame()
{
	if (!t.on || t.result)
		return;
	const Phase &phase = kPhases[t.phase];
	if (std::find(std::begin(kReadFrames), std::end(kReadFrames), t.frame) != std::end(kReadFrames)
		&& t.frame <= phase.frames)
		Check(phase);
	if (t.frame < phase.frames)
		return;
	t.frame = 0;
	if (++t.phase < kPhaseCount)
		return;
	if (!WaitIdle("the NRD test"))
		return;
	for (uint32_t slot = 0; slot < kFramesInFlight; slot++)
		Collect(slot);
	Report();
	t.result = t.passed ? 1 : -1;
}

int NrdTestResult()
{
	return t.result;
}

void NrdTestShutdown()
{
	if (ctx.device)
	{
		vkDeviceWaitIdle(ctx.device);
		if (t.pipeline)
			vkDestroyPipeline(ctx.device, t.pipeline, nullptr);
		for (Image *img : { &t.motion, &t.normalRoughness, &t.viewZ, &t.diffuse, &t.clean, &t.output, &t.display })
			DestroyImage(*img);
		DestroyBuffer(t.readback);
	}
	const int result = t.result;
	t = Test();
	t.result = result;
}

}
