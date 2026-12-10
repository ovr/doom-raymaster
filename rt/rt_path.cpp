// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// The path tracer's passes (rt_path.h).

#include "rt_path.h"
#include "rt_light.h"
#include "rt_nrd.h"
#include "rt_stats.h"
#include "rt_diag.h"
#include "rt_voxel.h"

#include "pt_gbuffer_cs.h"
#include "pt_light_cs.h"
#include "pt_accum_cs.h"
#include "pt_filter_cs.h"
#include "pt_resolve_cs.h"
#include "pt_ao_cs.h"
#ifdef DOOM_NRD
#include "pt_nrd_cs.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace rt {

static_assert(sizeof(GpuLight) == PT_LIGHT_BYTES && offsetof(GpuLight, prob) == PT_LIGHT_PROB);
static_assert(sizeof(GpuLightEntry) == 36);
static_assert(sizeof(GpuGridLight) == PT_GRID_LIGHT_BYTES);

namespace {

// The user's choice from a sheet of 0.75/0.4/0.2/0.05: lamps, shadows and the bounce show,
// rooms without lamps stay readable. 0.75 was the closest to classic (-rtcalib).
constexpr float kDefaultFill = 0.4f;
constexpr float kDefaultEmitSeen = 1.15f;	// a seen lamp: albedo x this x its sector's level
constexpr float kExposure = 1.0f;
// One candidate where the bounce lands: as close to the reference as 4 (-rtref 256, 1080p and 4K).
constexpr uint32_t kCandidates = 8, kBounceCandidates = 1;
constexpr uint32_t kMaxHistory = 16;
// The filter over the accumulation (pt_filter_cs): its passes, the frames averaged under it, the
// luminance a tap may be off and the change of light that cuts the history, both in sigmas.
constexpr uint32_t kFilterPasses = 3, kFilterHistory = 32;
constexpr float kFilterLuma = 4.0f, kAntilag = 3.0f;
constexpr float kCut = 128.0f;		// a camera jump this far restarts the history
constexpr float kNear = 1.0f, kFar = 65536.0f;
// The fill's occlusion: rays a pixel a frame and the frames averaged.
constexpr uint32_t kAoRays = 1, kAoHistory = 32;
// The light grid: the share of candidates from the whole level's table instead of the cell's;
// with 8 candidates, always the first.
constexpr float kGridShare = 1.0f / kCandidates;

static_assert(PT_SHOW_FINAL == RT_SHOW_FINAL && PT_SHOW_RAW == RT_SHOW_RAW && PT_SHOW_PATH == RT_SHOW_PATH
	&& PT_SHOW_FILL == RT_SHOW_FILL && PT_SHOW_DIRECT == RT_SHOW_DIRECT && PT_SHOW_BOUNCE == RT_SHOW_BOUNCE
	&& PT_SHOW_ALBEDO == RT_SHOW_ALBEDO && PT_SHOW_NORMALS == RT_SHOW_NORMALS && PT_SHOW_SHADOW == RT_SHOW_SHADOW
	&& PT_SHOW_PICKS == RT_SHOW_PICKS && PT_SHOW_AO == RT_SHOW_AO && RT_SHOW_COUNT == 11);

struct Path
{
	rt_path_options_t options = { RT_LIGHT_PATH, 0, nullptr, 0, 0, 0, 1, RT_DENOISE_FULL };
	rt_showcase_t show = { RT_LIGHT_PATH, 0, 0.5f, RT_SHOW_FINAL, 0.6f, 96.0f, 0, 1 };
	bool created = false, nrd = false;
	PathCalibration calibration = PathCalibration::Off;
	VkExtent2D maxSize = {};
	Pipeline gbuffer = nullptr, light = nullptr, accum = nullptr, filter = nullptr;
	Pipeline resolve = nullptr, nrdPack = nullptr, ao = nullptr;
	Image lightImage, viewZ, motion, normal, denoised, history[2], ref, aoImages[2], halfViewZ, halfMotion;
	Image moments[2];		// the filter's: the history's luminance moments
	Buffer gbuffers[2], overlay;
	uint32_t current = 0;
	uint64_t lastSerial = ~0ull;
	bool restart = true;
	bool voxels = true;		// what the history was made with: voxel things or cards
	bool filtered = true;		// and for the filter or without it
	ViewCamera last = {};
	uint32_t frameIndex = 0;
	uint32_t signal = PT_SIGNAL_LIGHT;	// what the denoiser's history holds
	uint32_t aoCurrent = 0;
	bool aoValid = false;			// aoImages[aoCurrent] holds the frame before's

	int32_t numpalettes = 0;
	float tint[32][6] = {};		// per PLAYPAL palette: scale rgb, offset rgb
	float linear0[256 * 3] = {};	// palette 0 without the gamma, when the game gave none

	uint64_t frames = 0, refFrames = 0, restarts = 0;
};

Path p;

// Metal reads and writes no two-channel image in one texture (tier 2's read_write formats).
#ifdef RT_METAL
constexpr VkFormat kMotionFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
#else
constexpr VkFormat kMotionFormat = VK_FORMAT_R16G16_SFLOAT;
#endif

bool CreateStorage(Image &img, VkFormat format, VkExtent2D size, const char *name)
{
	if (!FormatStorable(format))
	{
		printf("RT path: the GPU can't store format %d\n", (int)format);
		return false;
	}
	return CreateImage(img, format, size, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
		| VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, name) && BindImage(img);
}

float Dot(float3 a, float3 b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

// LH view space (+x right, +y up, +z ahead), column-major.
void ViewMatrix(const ViewCamera &c, float m[16])
{
	memset(m, 0, 16 * sizeof(float));
	const float3 rows[3] = { c.right, c.up, c.forward };
	for (int row = 0; row < 3; row++)
	{
		m[0 * 4 + row] = rows[row].x;
		m[1 * 4 + row] = rows[row].y;
		m[2 * 4 + row] = rows[row].z;
		m[3 * 4 + row] = -Dot(rows[row], c.origin);
	}
	m[15] = 1.0f;
}

// D3D's projection for the camera's off-centre pinhole, z in [0, 1].
void ClipMatrix(const ViewCamera &c, VkExtent2D size, float m[16])
{
	memset(m, 0, 16 * sizeof(float));
	const float w = (float)size.width, h = (float)size.height;
	m[0] = 2.0f * c.focal.x / w;
	m[5] = 2.0f * c.focal.y / h;
	m[8] = 2.0f * c.center.x / w - 1.0f;
	m[9] = 1.0f - 2.0f * c.center.y / h;
	m[10] = kFar / (kFar - kNear);
	m[11] = 1.0f;
	m[14] = -kNear * kFar / (kFar - kNear);
}

void Run(Cmd cmd, const char *name, Pipeline pipeline, VkDeviceAddress data, uint32_t w,
	uint32_t h, uint32_t pass = 0, uint32_t image = 0)
{
	PassScope scope(cmd, name);
	BindPipeline(cmd, pipeline);
	Push(cmd, PathPush{ Addr(data), pass, image });
	Dispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1);
}

void ComputeBarrier(Cmd cmd)
{
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

}

void PathSetOptions(const rt_path_options_t &options)
{
	p.options = options;
	p.show.lighting = options.lighting;
}

void PathSetShowcase(const rt_showcase_t &show)
{
	p.show = show;
}

bool PathReady()
{
	return p.created;
}

bool PathOn()
{
	if (!p.created || p.calibration == PathCalibration::Classic)
		return false;
	return p.calibration == PathCalibration::Path || p.show.lighting == RT_LIGHT_PATH || p.show.split;
}

bool PathSplit()
{
	return p.created && p.calibration == PathCalibration::Off && p.show.split;
}

// Without NRD: light 8, viewZ 4, motion 4, the two occlusion images at half size 4, overlay 4, and
// the G-buffer 16; then -rtref's sum 16, or the accumulation's two histories and second G-buffer
// and the filter's two images of 4.
uint32_t PathBytesPerPixel()
{
	return 40 + (p.options.refsamples > 0 ? 16 : 40);
}

// Made in the modern view whatever the lighting at start, so the showcase can switch to it.
bool PathCreate(VkExtent2D maxSize)
{
	LightScales scales;
	scales.emit = p.options.emit;
	scales.sky = p.options.sky;
	if (!LightsCreate(p.options.lightsfile, scales))
		return false;
	p.maxSize = maxSize;
	const bool ref = p.options.refsamples > 0;
	p.nrd = !ref && NrdInit(maxSize.width, maxSize.height);

	const VkDeviceSize pixels = (VkDeviceSize)maxSize.width * maxSize.height;
	const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	const VkExtent2D halfSize = { (maxSize.width + 1) / 2, (maxSize.height + 1) / 2 };
	bool ok = CreateStorage(p.lightImage, VK_FORMAT_R16G16B16A16_SFLOAT, maxSize, "path.light")
		&& CreateStorage(p.viewZ, VK_FORMAT_R32_SFLOAT, maxSize, "path.viewZ")
		&& CreateStorage(p.motion, kMotionFormat, maxSize, "path.motion")
		&& CreateStorage(p.aoImages[0], VK_FORMAT_R16G16B16A16_SFLOAT, halfSize, "path.ao0")
		&& CreateStorage(p.aoImages[1], VK_FORMAT_R16G16B16A16_SFLOAT, halfSize, "path.ao1")
		&& CreateBuffer(p.gbuffers[0], pixels * 16, usage, Memory::Gpu, "path.gbuffer0")
		&& CreateBuffer(p.overlay, pixels * 4, usage, Memory::Gpu, "path.overlay");
	if (ok && p.nrd)
		ok = CreateStorage(p.denoised, VK_FORMAT_R16G16B16A16_SFLOAT, maxSize, "path.denoised")
			&& CreateStorage(p.normal, VK_FORMAT_A2B10G10R10_UNORM_PACK32, maxSize, "path.normal");
	if (ok && p.nrd && p.options.denoise == RT_DENOISE_HALF)
		ok = CreateStorage(p.halfViewZ, VK_FORMAT_R32_SFLOAT, halfSize, "path.halfViewZ")
			&& CreateStorage(p.halfMotion, VK_FORMAT_R16G16_SFLOAT, halfSize, "path.halfMotion");
	if (ok && !p.nrd && !ref)
		ok = CreateStorage(p.history[0], VK_FORMAT_R16G16B16A16_SFLOAT, maxSize, "path.history0")
			&& CreateStorage(p.history[1], VK_FORMAT_R16G16B16A16_SFLOAT, maxSize, "path.history1")
			&& CreateBuffer(p.gbuffers[1], pixels * 16, usage, Memory::Gpu, "path.gbuffer1")
			&& CreateStorage(p.moments[0], kMotionFormat, maxSize, "path.moments0")
			&& CreateStorage(p.moments[1], kMotionFormat, maxSize, "path.moments1");
	if (ok && ref)
		ok = CreateStorage(p.ref, VK_FORMAT_R32G32B32A32_SFLOAT, maxSize, "path.ref");

	Cmd cmd = ok ? BeginOneShot() : nullptr;
	if (cmd)
	{
		PassScope pass(cmd, "path.layouts");
		for (Image *img : { &p.lightImage, &p.viewZ, &p.motion, &p.denoised, &p.normal, &p.history[0], &p.history[1], &p.ref,
			&p.aoImages[0], &p.aoImages[1], &p.halfViewZ, &p.halfMotion, &p.moments[0], &p.moments[1] })
			if (*img)
				ImageBarrier(cmd, *img, VK_PIPELINE_STAGE_2_NONE, 0, VK_IMAGE_LAYOUT_UNDEFINED,
					VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
					VK_IMAGE_LAYOUT_GENERAL);
		pass.End();
		ok = EndOneShot(cmd);
	}
	if (ok)
	{
		p.gbuffer = CreateComputePipeline(RT_SPIRV(pt_gbuffer_cs));
		p.light = CreateComputePipeline(RT_SPIRV(pt_light_cs));
		p.accum = CreateComputePipeline(RT_SPIRV(pt_accum_cs));
		p.filter = CreateComputePipeline(RT_SPIRV(pt_filter_cs));
		p.resolve = CreateComputePipeline(RT_SPIRV(pt_resolve_cs));
		p.ao = CreateComputePipeline(RT_SPIRV(pt_ao_cs));
#ifdef DOOM_NRD
		if (p.nrd)
			p.nrdPack = CreateComputePipeline(RT_SPIRV(pt_nrd_cs));
#endif
		ok = p.gbuffer && p.light && p.accum && p.filter && p.resolve && p.ao && (!p.nrd || p.nrdPack);
	}
	if (!ok)
	{
		printf("RT path: setting up failed; the modern view keeps id's lighting\n");
		PathDestroy();
		return false;
	}
	p.created = true;
	printf("RT path: %s, %ux%u at most\n", p.nrd ? "NRD ReLAX" : ref ? "no denoiser (-rtref)"
		: p.options.denoise == RT_DENOISE_HALF ? "own accumulation and filter at half size"
		: "own accumulation and filter", maxSize.width, maxSize.height);
	fflush(stdout);
	return true;
}

void PathDestroy()
{
	if (DeviceReady())
	{
		for (Pipeline *pipeline : { &p.gbuffer, &p.light, &p.accum, &p.filter, &p.resolve, &p.nrdPack, &p.ao })
			DestroyPipeline(*pipeline);
		for (Image *img : { &p.lightImage, &p.viewZ, &p.motion, &p.normal, &p.denoised, &p.history[0], &p.history[1], &p.ref,
			&p.aoImages[0], &p.aoImages[1], &p.halfViewZ, &p.halfMotion, &p.moments[0], &p.moments[1] })
			DestroyImage(*img);
		for (Buffer *b : { &p.gbuffers[0], &p.gbuffers[1], &p.overlay })
			DestroyBuffer(*b);
	}
	LightsDestroy();
	const rt_path_options_t options = p.options;
	const rt_showcase_t show = p.show;
	p = Path();
	p.options = options;
	p.show = show;
}

void PathLoadResources(const rt_resources_t &r)
{
	if (!p.created || !r.playpal)
		return;
	LightsLoadResources(r);
	for (int i = 0; i < 768; i++)
		p.linear0[i] = std::pow(r.playpal[i] / 255.0f, 2.2f);
	// A flash palette is palette 0 blended toward a colour: per channel, k = a x p0 + b.
	p.numpalettes = std::min(r.numpalettes, 32);
	for (int k = 0; k < p.numpalettes; k++)
		for (int c = 0; c < 3; c++)
		{
			double sx = 0, sy = 0, sxx = 0, sxy = 0;
			for (int i = 0; i < 256; i++)
			{
				const double x = r.playpal[i * 3 + c] / 255.0, y = r.playpal[k * 768 + i * 3 + c] / 255.0;
				sx += x;
				sy += y;
				sxx += x * x;
				sxy += x * y;
			}
			const double a = (256 * sxy - sx * sy) / std::max(256 * sxx - sx * sx, 1e-9);
			p.tint[k][c] = (float)a;
			p.tint[k][3 + c] = (float)((sy - a * sx) / 256);
		}
}

void PathLoadSprites(const rt_sprites_t &sprites)
{
	if (p.created)
		LightsLoadSprites(sprites);
}

void PathLevelLoaded()
{
	p.restart = true;
	p.aoValid = false;
}

bool PathRecord(Cmd cmd, UploadRing &upload, const PathFrame &f)
{
	if (!p.created || !f.view || !f.world || !f.screen || !f.things || !f.dst)
		return false;
	const ViewData &vd = *f.view;
	const rt_screen_t &screen = *f.screen;
	const uint32_t w = std::min(f.size.width, p.maxSize.width), h = std::min(f.size.height, p.maxSize.height);

	LightsFrame lf;
	lf.view = f.world->view;
	lf.sectors = f.world->sectorState;
	lf.sides = f.world->sideState;
	lf.translation = f.world->translationState;
	lf.things = f.things->list;
	lf.numthings = f.things->numthings + f.things->numvoxels;
	lf.grid = p.options.lightgrid != 0;
	LightsOutput lights;
	const auto start = std::chrono::steady_clock::now();
	if (!LightsUpload(upload, lf, lights))
		return false;
	StatsCpu("cpu lights", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());

	float linear[256 * 3];
	if (screen.basepalette)
		for (int i = 0; i < 256; i++)
			for (int c = 0; c < 3; c++)
				linear[i * 3 + c] = std::pow(((screen.basepalette[i] >> (16 - 8 * c)) & 0xff) / 255.0f, 2.2f);
	else
		memcpy(linear, p.linear0, sizeof(linear));
	const VkDeviceAddress linearAddress = upload.Push(linear, sizeof(linear));

	// The views of one part of the light give the denoiser another signal: its history restarts.
	const uint32_t show = p.calibration == PathCalibration::Off ? (uint32_t)p.show.show : PT_SHOW_FINAL;
	const uint32_t signal = show == PT_SHOW_DIRECT ? PT_SIGNAL_DIRECT : show == PT_SHOW_BOUNCE ? PT_SIGNAL_BOUNCE
		: show == PT_SHOW_SHADOW ? PT_SIGNAL_SHADOW : show == PT_SHOW_PICKS ? PT_SIGNAL_PICKS : PT_SIGNAL_LIGHT;
	const float dx = vd.camera.origin.x - p.last.origin.x, dy = vd.camera.origin.y - p.last.origin.y,
		dz = vd.camera.origin.z - p.last.origin.z;
	const bool voxels = VoxelShown();
	const bool refRun = p.options.refsamples > 0;
	const bool accumulate = !refRun && !p.nrd;
	const bool filter = accumulate && p.show.filter != 0;
	const bool restart = p.restart || f.serial != p.lastSerial + 1 || dx * dx + dy * dy + dz * dz > kCut * kCut
		|| signal != p.signal || voxels != p.voxels || filter != p.filtered;
	p.restart = false;
	p.voxels = voxels;
	p.filtered = filter;
	p.lastSerial = f.serial;
	p.last = vd.camera;
	p.restarts += restart;
	p.signal = signal;

	const bool ref = refRun && (screen.capture || p.calibration == PathCalibration::Path);
	// -rtdenoise half: the light and its denoiser at half size; -rtref stays at the render size.
	const bool half = !refRun && (p.nrd ? bool(p.halfViewZ) : p.options.denoise == RT_DENOISE_HALF);
	const uint32_t lw = half ? (w + 1) / 2 : w, lh = half ? (h + 1) / 2 : h;
	if (accumulate)
		p.current ^= 1;
	const uint32_t cur = p.current, prev = cur ^ 1;
	// The filter's passes go from the accumulation to the light image, then to the history the
	// accumulation has read and back; the raw view keeps the light image as traced.
	const uint32_t passes = !filter || show == PT_SHOW_RAW ? 0 : kFilterPasses;

	// The fill's occlusion keeps a history of its own, in two images by turns.
	const float ao = p.calibration == PathCalibration::Classic ? 0.0f : p.show.ao;
	const bool aoRun = ao > 0.0f || show == PT_SHOW_AO;
	const uint32_t aoCur = p.aoCurrent ^ 1;
	const bool aoHistory = aoRun && p.aoValid && !restart && !ref;
	p.aoValid = aoRun;
	p.aoCurrent = aoCur;

	PathData pd = {};
	pd.view = Addr(f.viewData);
	pd.prevSectors = Addr(f.world->prevSectors);
	pd.thingMotion = Addr(f.things->motion);
	pd.gbuffer = Addr(p.gbuffers[accumulate ? cur : 0].address);
	pd.prevGbuffer = Addr(accumulate ? p.gbuffers[prev].address : 0);
	pd.overlay = Addr(p.overlay.address);
	pd.lights = Addr(lights.lights);
	pd.entries = Addr(lights.entries);
	pd.materialEntry = Addr(lights.materialEntry);
	pd.frameEntry = Addr(lights.frameEntry);
	pd.linearPalette = Addr(linearAddress);
	const int palette = screen.palette > 0 && screen.palette < p.numpalettes ? screen.palette : 0;
	pd.tintScale = { 1, 1, 1 };
	pd.tintOffset = { 0, 0, 0 };
	if (palette)
	{
		pd.tintScale = { p.tint[palette][0], p.tint[palette][1], p.tint[palette][2] };
		pd.tintOffset = { p.tint[palette][3], p.tint[palette][4], p.tint[palette][5] };
	}
	pd.numlights = lights.lights ? lights.count : 0;
	pd.pitch = p.maxSize.width;
	pd.width = w;
	pd.height = h;
	pd.lightImage = p.lightImage.imageSlot;
	pd.viewZImage = p.viewZ.imageSlot;
	pd.motionImage = p.motion.imageSlot;
	pd.denoisedImage = !accumulate ? p.denoised.imageSlot
		: (passes == 0 ? p.history[cur] : passes & 1 ? p.lightImage : p.history[prev]).imageSlot;
	pd.historyImage = accumulate ? p.history[prev].imageSlot : ~0u;
	pd.accumImage = accumulate ? p.history[cur].imageSlot : ~0u;
	pd.momentsImage = filter ? p.moments[cur].imageSlot : ~0u;
	pd.prevMoments = filter ? p.moments[prev].imageSlot : ~0u;
	pd.filterLuma = kFilterLuma;
	pd.antilag = kAntilag;
	pd.refImage = p.ref ? p.ref.imageSlot : ~0u;
	pd.dstImage = f.dst->imageSlot;
	pd.frameIndex = p.frameIndex++;
	pd.samples = ref ? (uint32_t)p.options.refsamples : 1;
	pd.candidates = kCandidates;
	pd.bounceCandidates = kBounceCandidates;
	pd.maxHistory = filter ? kFilterHistory : kMaxHistory;
	pd.fill = p.options.fill > 0 ? p.options.fill : kDefaultFill;
	pd.emitSeen = kDefaultEmitSeen;
	pd.emitLight = LightsEmitScale();
	pd.sky = p.options.sky > 0 ? p.options.sky : 2.0f;
	pd.exposure = kExposure;
	pd.denoisingRange = 100000.0f;
	pd.flags = (!restart && accumulate ? PT_F_HISTORY : 0u)
		| (f.world->view && f.world->view->fixedcolormap == 32 ? PT_F_INVERSE : 0u)
		| (ref ? PT_F_REF : 0u) | (refRun && !ref ? PT_F_RAW : 0u) | (half ? PT_F_HALF : 0u)
		| (filter ? PT_F_FILTER : 0u);
	pd.show = show;
	pd.signal = signal;
	pd.splitX = INT32_MIN;
	if (PathSplit())
	{
		const int width = vd.rect.z - vd.rect.x;
		pd.splitX = vd.rect.x + (int)std::lround(std::clamp(p.show.divider, 0.0f, 1.0f) * width);
		pd.dividerWidth = std::max(2, (int)std::lround(h / 540.0));
	}
	pd.ao = aoRun ? ao : 0.0f;
	pd.aoRange = std::clamp(p.show.aorange, 8.0f, 1024.0f);
	// A reference frame has no history: its rays all at once.
	pd.aoRays = ref ? std::min<uint32_t>((uint32_t)p.options.refsamples, 32) * kAoRays : kAoRays;
	pd.aoMaxHistory = kAoHistory;
	pd.aoImage = p.aoImages[aoCur].imageSlot;
	pd.aoHistory = aoHistory ? p.aoImages[aoCur ^ 1].imageSlot : ~0u;
	pd.gridCells = Addr(lights.gridCells);
	pd.gridEntries = Addr(lights.gridEntries);
	pd.gridLights = Addr(lights.gridLights);
	pd.gridEntryCount = lights.gridEntryCount;
	pd.flatTexels = Addr(lights.flatTexels);
	pd.gridOrigin = { lights.gridX0, lights.gridY0 };
	pd.gridWidth = lights.gridWidth;
	pd.gridHeight = lights.gridHeight;
	pd.gridShare = kGridShare;
	pd.halfViewZImage = half ? p.halfViewZ.imageSlot : ~0u;
	pd.halfMotionImage = half ? p.halfMotion.imageSlot : ~0u;
	const VkDeviceAddress data = upload.Push(&pd, sizeof(pd));
	if (!data)
		return false;

	Run(cmd, "pt.gbuffer", p.gbuffer, data, w, h);
	ComputeBarrier(cmd);
	StatsMark(cmd, f.frame, "pt gbuffer");
	if (aoRun)
	{
		Run(cmd, "pt.ao", p.ao, data, (w + 1) / 2, (h + 1) / 2);
		ComputeBarrier(cmd);
		StatsMark(cmd, f.frame, "pt ao");
	}
	if (ref)
	{
		// A dispatch a sample: each one short, so the GPU can be preempted between them.
		for (int32_t i = 0; i < p.options.refsamples; i++)
		{
			Run(cmd, "pt.light", p.light, data, w, h, (uint32_t)i);
			ComputeBarrier(cmd);
		}
		p.refFrames++;
	}
	else
	{
		Run(cmd, "pt.light", p.light, data, lw, lh);
		ComputeBarrier(cmd);
	}
	StatsMark(cmd, f.frame, "pt light");

	if (accumulate)
	{
		Run(cmd, "pt.accum", p.accum, data, lw, lh);
		ComputeBarrier(cmd);
		if (filter)
			StatsPart(cmd, f.frame, "pt accum");
		for (uint32_t i = 0; i < passes; i++)
		{
			Run(cmd, "pt.filter", p.filter, data, lw, lh, i);
			ComputeBarrier(cmd);
		}
		StatsMark(cmd, f.frame, "pt denoise");
	}
	else if (p.nrd && !refRun)
	{
		Run(cmd, "pt.nrdpack", p.nrdPack, data, lw, lh, 0, p.normal.imageSlot);
		ComputeBarrier(cmd);
		StatsPart(cmd, f.frame, "pt nrdpack");
		NrdInputs in;
		in.motion = half ? &p.halfMotion : &p.motion;
		in.normalRoughness = &p.normal;
		in.viewZ = half ? &p.halfViewZ : &p.viewZ;
		in.diffuse = &p.lightImage;
		in.output = &p.denoised;
		NrdSettings settings;
		ViewMatrix(vd.camera, settings.worldToView);
		ViewMatrix(vd.previous, settings.worldToViewPrev);
		ClipMatrix(vd.camera, { w, h }, settings.viewToClip);
		ClipMatrix(vd.previous, { w, h }, settings.viewToClipPrev);
		settings.width = lw;
		settings.height = lh;
		// A half size texel's centre is its pixel's, half a pixel up and left of the 2x2's.
		if (half)
			settings.jitter[0] = settings.jitter[1] = settings.jitterPrev[0] = settings.jitterPrev[1] = -0.25f;
		settings.frameMs = screen.frametics > 0 ? screen.frametics / 65536.0f * 1000.0f / 35.0f : 1000.0f / 35.0f;
		settings.denoisingRange = pd.denoisingRange;
		settings.restart = restart;
		settings.fast = p.options.denoise == RT_DENOISE_FAST;
		const auto nrdStart = std::chrono::steady_clock::now();
		if (!NrdDenoise(cmd, f.frame, in, settings))
			return false;
		StatsCpu("cpu nrd", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - nrdStart).count());
		StatsMark(cmd, f.frame, "pt denoise");
	}

	// The frame before's composite may still read dst; in the split view, view_cs wrote it.
	ImageBarrier(cmd, *f.dst,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL);
	Run(cmd, "pt.resolve", p.resolve, data, (uint32_t)(vd.rect.z - vd.rect.x), (uint32_t)(vd.rect.w - vd.rect.y));
	ImageBarrier(cmd, *f.dst,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_IMAGE_LAYOUT_GENERAL);
	StatsMark(cmd, f.frame, "pt resolve");
	p.frames++;
	return true;
}

void PathCalibrating(PathCalibration mode)
{
	p.calibration = mode;
}

void PathReport()
{
	if (!p.frames)
		return;
	printf("RT path: %llu frames, %llu history restarts, %llu -rtref frames\n", (unsigned long long)p.frames,
		(unsigned long long)p.restarts, (unsigned long long)p.refFrames);
	LightsReport();
}

}

using namespace rt;

void RT_SetPathOptions(const rt_path_options_t *options)
{
	if (options)
		PathSetOptions(*options);
}

void RT_SetShowcase(const rt_showcase_t *showcase)
{
	if (!showcase)
		return;
	PathSetShowcase(*showcase);
	VoxelSetShown(showcase->voxels != 0);
}

int RT_VoxelsReady(void)
{
	return VoxelModelCount() > 0;
}

int RT_PathReady(void)
{
	return PathReady();
}

int RT_PathFilters(void)
{
	return p.created && !p.nrd && p.options.refsamples <= 0;
}
