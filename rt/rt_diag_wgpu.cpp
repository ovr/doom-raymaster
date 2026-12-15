// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// GPU crash diagnostics on WebGPU (rt_diag.h): its uncaptured errors (each printed and counted,
// as validation messages are), a lost device and hangs, with the passes each command buffer
// recorded, and the shader checks (-rtchecks, -rtfault check). WebGPU has no breadcrumbs and no
// fault addresses.
//
// The checks: each checked shader has a second WGSL with them (check.hlsli, rt_shader), which
// CreateComputePipeline makes instead. At the end of a frame's commands the queue writes the
// check buffer's header (count 0, the frame's serial, its GpuLimits in the upload ring, with the
// heap's live ranges) and the commands copy the buffer out; once the frame is done
// DiagCollectChecks maps that copy. One-shot command buffers run with no header of their own:
// their failures are dropped, as on Vulkan.

#include "rt_diag.h"
#include "rt_wgpu.h"

#include "fault_cs.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstring>
#include <ctime>
#include <deque>
#include <iterator>
#include <map>
#include <mutex>
#include <string>

using namespace rt;

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kSlots = kFramesInFlight + 1;
constexpr uint32_t kMaxPasses = 128;
constexpr double kHangSeconds = 1.5;
constexpr double kGiveUpSeconds = 15.0;
constexpr double kWarmUpSeconds = 120.0;	// a page's waits before it is warm
constexpr size_t kMaxFinished = 4;
constexpr size_t kMaxErrors = 16;	// kept for the report; all are printed and counted
constexpr size_t kMaxFreed = 512;
constexpr uint32_t kSitePrints = 3;	// a check site is printed in this many frames, then only counted

struct Slot
{
	Cmd cmd = nullptr;	// while recording
	uint32_t serial = 0;
	uint32_t depth = 0;
	std::vector<std::string> passes;
	std::string info;
	bool pending = false;
	Clock::time_point submitted;
	bool checksCopied = false;
	uint32_t upload = 0;	// the registry's upload its checks held addresses against
};

// A buffer of the heap. made and freed: dg.uploads when it was registered and unregistered, so
// that a failure is named by the buffers its frame's ranges held.
struct Named
{
	VkDeviceAddress base = 0;
	VkDeviceSize size = 0;
	std::string name;
	uint32_t made = 0, freed = UINT32_MAX;
};

struct Site
{
	std::string text;	// its first failure, named when its frame was done
	uint64_t frames = 0;
	uint32_t printed = 0;
};

struct Diag
{
	Slot slots[kSlots];
	uint32_t serial = 0;
	std::map<VkDeviceAddress, Named> buffers;	// by heap offset
	std::deque<Named> freed;
	uint32_t uploads = 0;
	std::deque<std::string> finished;
	bool lost = false, hang = false, checkStop = false;
	bool warm = false;	// a frame submitted after the pipelines were made has finished
	std::string reportPath, stamp;

	Buffer checkOut[kFramesInFlight];
	Buffer unchecked;	// GpuLimits that pass every check, then a range over the whole heap
	bool ringFull = false;
	std::vector<std::string> shaders = { "?" };
	std::map<uint64_t, Site> sites;
	uint64_t checkFailures = 0;

	int faultMode = RT_FAULT_NONE;
	int faultTic = 100;
	bool faultDone = false;
	uint32_t faultSerial = 0;
	Pipeline faultPipeline = nullptr;
	Buffer faultData, faultResult;
};

Diag dg;
// WebGPU's callbacks may come on another thread (Dawn) or between two waits (a page).
std::mutex errorLock;
std::deque<std::string> errors;
int errorCount;
bool errorNew, deviceLost;

const char *const kFiles[RT_FILE_COUNT] = { "?", "view_cs.hlsl", "heights_cs.hlsl", "fault_cs.hlsl", "world.hlsli",
	"things.hlsli", "view_trace.hlsli", "path.hlsli", "pt_gbuffer_cs.hlsl", "pt_light_cs.hlsl", "pt_accum_cs.hlsl",
	"pt_resolve_cs.hlsl", "pt_nrd_cs.hlsl", "pt_ao_cs.hlsl", "trace.hlsli", "pt_filter_cs.hlsl" };
const char *const kCodes[RT_ERR_CODES] = { "?", "address", "past end", "sector", "side", "seg", "surface",
	"triangle", "masked triangle", "texture", "flat", "texture slot", "image slot", "thing", "sprite lump",
	"sprite frame", "vertex", "loop", "fault", "light", "grid cell", "grid entry", "material" };
const char *const kFaultModes[] = { "", "oob", "addr", "hang", "check" };

double Seconds(Clock::time_point since)
{
	return std::chrono::duration<double>(Clock::now() - since).count();
}

std::string Format(const char *fmt, ...)
{
	char text[1024];
	va_list args;
	va_start(args, fmt);
	vsnprintf(text, sizeof(text), fmt, args);
	va_end(args);
	return text;
}

std::string Bytes(uint64_t n)
{
	if (n < 1024)
		return Format("%llu B", (unsigned long long)n);
	if (n < (1ull << 20))
		return Format("%.1f KB", n / 1024.0);
	if (n < (1ull << 30))
		return Format("%.1f MB", n / 1048576.0);
	return Format("%.2f GB", n / 1073741824.0);
}

int SlotOf(Cmd cmd)
{
	for (uint32_t i = 0; i < kSlots; i++)
		if (dg.slots[i].cmd == cmd && cmd)
			return (int)i;
	return -1;
}

bool InUpload(const Named &n, uint32_t upload)
{
	return n.made < upload && upload <= n.freed;
}

// The buffer at base that the upload's ranges held: live, or freed since.
const Named *NamedAt(uint32_t base, uint32_t upload)
{
	const auto it = dg.buffers.find(base);
	if (it != dg.buffers.end() && InUpload(it->second, upload))
		return &it->second;
	for (auto f = dg.freed.rbegin(); f != dg.freed.rend(); ++f)
		if (f->base == base && InUpload(*f, upload))
			return &*f;
	return nullptr;
}

// Where an address the upload's ranges did not hold lies.
std::string Where(uint32_t a, uint32_t upload)
{
	if (a < RT_HEAP_HEAD)
		return Format("in the heap's slot table, %s from its start: no buffer's (an address never set?)",
			Bytes(a).c_str());
	for (auto f = dg.freed.rbegin(); f != dg.freed.rend(); ++f)
		if (a >= f->base && a - f->base < f->size && f->freed < upload)
			return Format("inside '%s' at offset %s, freed before this frame (use after free?)", f->name.c_str(),
				Bytes(a - f->base).c_str());
	for (const auto &[base, n] : dg.buffers)
		if (a >= base && a - base < n.size && n.made >= upload)
			return Format("inside '%s' at offset %s, made after this frame's commands", n.name.c_str(),
				Bytes(a - base).c_str());
	return "in no buffer of the heap";
}

// On WebGPU an address failure keeps the address in a and, past a buffer's end, its base in b.
std::string CheckText(const GpuCheck &c, uint32_t upload)
{
	const char *shader = c.shader < dg.shaders.size() ? dg.shaders[c.shader].c_str() : "?";
	const char *file = c.fileId < RT_FILE_COUNT ? kFiles[c.fileId] : "?";
	const char *code = c.code < RT_ERR_CODES ? kCodes[c.code] : "?";
	std::string what;
	if (c.code == RT_ERR_ADDRESS)
		what = Format("an access to 0x%08x: %s", c.a, Where(c.a, upload).c_str());
	else if (c.code == RT_ERR_PAST_END)
	{
		const Named *n = NamedAt(c.b, upload);
		const uint32_t offset = c.a - c.b;
		if (!n)
			what = Format("an access at 0x%08x, offset %u of a buffer at 0x%08x", c.a, offset, c.b);
		else if (offset < n->size)
			what = Format("an access at offset %s of '%s' (size %s) that runs past its end", Bytes(offset).c_str(),
				n->name.c_str(), Bytes(n->size).c_str());
		else
			what = Format("an access at 0x%08x, %s past the end of '%s' (size %s); there: %s", c.a,
				Bytes(offset - n->size).c_str(), n->name.c_str(), Bytes(n->size).c_str(), Where(c.a, upload).c_str());
	}
	// RT_LOOP only counts on WebGPU: these come from trace.hlsli's software walk.
	else if (c.code == RT_ERR_LOOP)
		what = Format("the software walk reached a limit (%u, %u: its steps or stack depth and the cap, "
			"or a voxel grid's step cap and its size)", c.a, c.b);
	else
		what = Format("%s %u of %u", code, c.a, c.b);
	return Format("%s:%u (%s) %s a=%u b=%u at (%u,%u): %s", file, c.lineNo, shader, code, c.a, c.b, c.x, c.y, what.c_str());
}

std::string ChecksText()
{
	if (!wg.options.checks)
		return "Shader checks: off (-rtchecks)\n";
	std::string out = Format("Shader checks: %llu failures at %zu sites\n", (unsigned long long)dg.checkFailures,
		dg.sites.size());
	for (const auto &[key, site] : dg.sites)
		out += Format("  in %llu frames: %s\n", (unsigned long long)site.frames, site.text.c_str());
	return out;
}

std::string Now(const char *fmt)
{
	const time_t t = time(nullptr);
	struct tm local;
#ifdef _WIN32
	localtime_s(&local, &t);
#else
	localtime_r(&t, &local);
#endif
	char text[64];
	strftime(text, sizeof(text), fmt, &local);
	return text;
}

std::string PassList(const Slot &s)
{
	std::string out;
	for (const std::string &p : s.passes)
		out += (out.empty() ? "" : ", ") + p;
	return out.empty() ? "no passes" : out;
}

std::string InFlight()
{
	std::string out;
	for (uint32_t i = 0; i < kSlots; i++)
	{
		const Slot &s = dg.slots[i];
		if (!s.pending)
			continue;
		out += Format("  %s %u, serial %u: %s\n    passes: %s\n", i == kOneShotSlot ? "one-shot" : "frame slot", i,
			s.serial, s.info.c_str(), PassList(s).c_str());
	}
	return out.empty() ? "  nothing\n" : out;
}

std::string ErrorList()
{
	std::lock_guard<std::mutex> lock(errorLock);
	std::string out;
	for (const std::string &e : errors)
		out += "  " + e + "\n";
	return out;
}

void WriteReport(const char *what)
{
	if (dg.stamp.empty())
		dg.stamp = Now("%Y%m%d-%H%M%S");
	if (dg.reportPath.empty())
		dg.reportPath = "rtcrash-" + dg.stamp + ".txt";
	std::string text = "DOOM RT crash report\n";
	text += "Time: " + Now("%Y-%m-%d %H:%M:%S") + "\n";
	text += Format("What: %s\n", what);
	std::string args;
	for (int i = 0; i < g_argc; i++)
		args += (i ? " " : "") + std::string(g_argv[i]);
	text += Format("Command line: %s\n", args.c_str());
	text += Format("GPU: %s, WebGPU (%s)\n", wg.adapterName.c_str(), wg.backendName.c_str());
	text += Format("Options: %u frames in flight; a heap of %s; shader checks %s; no breadcrumbs or fault "
		"addresses on WebGPU\n", kFramesInFlight, Bytes(wg.heapBytes).c_str(), wg.options.checks ? "on" : "off");
	if (dg.faultMode)
		text += Format("-rtfault %s from tic %d\n", kFaultModes[dg.faultMode], dg.faultTic);
	const std::string list = ErrorList();
	if (!list.empty())
		text += Format("\nWebGPU's errors (%d, the last %zu):\n", errorCount, errors.size()) + list;
	text += "\nIn flight:\n" + InFlight();
	for (const std::string &f : dg.finished)
		text += "  finished before: " + f + "\n";
	text += "\n" + ChecksText();
	text += Format("\nBuffers in the heap (%zu live), by offset:\n", dg.buffers.size());
	for (const auto &[base, n] : dg.buffers)
		text += Format("  0x%08llx..0x%08llx %10s '%s'\n", (unsigned long long)base,
			(unsigned long long)(base + n.size), Bytes(n.size).c_str(), n.name.c_str());
	if (FILE *f = fopen(dg.reportPath.c_str(), "w"))
	{
		fputs(text.c_str(), f);
		fclose(f);
	}
	else
		printf("RT crash: can't write %s\n", dg.reportPath.c_str());
}

void Lost(const char *what)
{
	wg.lost = true;
	if (dg.lost)
		return;
	dg.lost = true;
	WriteReport(what);
	printf("RT crash: %s\n", what);
	printf("RT crash: report %s\n", dg.reportPath.c_str());
	fflush(stdout);
}

// An error since the last look: the renderer stops on any, as a validation error means a
// command buffer that did not run.
bool ErrorPending()
{
	std::lock_guard<std::mutex> lock(errorLock);
	return errorNew;
}

// The upload ring had no room for the frame's limits or ranges: what it lacks passes unchecked.
void Unchecked(const char *what)
{
	if (dg.ringFull)
		return;
	dg.ringFull = true;
	printf("RT: no room in the upload ring for the shader checks' %s: such a frame's go unchecked\n", what);
}

}

namespace rt {

PassScope::PassScope(Cmd cmd, const char *name) : cmd(cmd), slot(-1), index(0)
{
	const int found = SlotOf(cmd);
	if (found < 0)
		return;
	Slot &s = dg.slots[found];
	if (s.passes.size() == kMaxPasses)
		return;
	slot = found;
	index = (uint32_t)s.passes.size();
	s.passes.push_back(std::string(s.depth, '>') + name);
	s.depth++;
}

void PassScope::End()
{
	if (!cmd)
		return;
	if (slot >= 0)
	{
		if (dg.slots[slot].cmd != cmd)
			printf("RT: pass '%s' ended after its commands did\n", dg.slots[slot].passes[index].c_str());
		else
			dg.slots[slot].depth--;
	}
	cmd = nullptr;
}

// DeviceInit's, once the options and the heap are there (the backend's load made the device).
bool DiagInit()
{
	if (!wg.options.checks || dg.unchecked.handle)
		return true;
	for (Buffer &b : dg.checkOut)
		if (!CreateBuffer(b, RT_CHECK_BYTES, 0, Memory::Readback, "diag.checks readback"))
			return false;
	if (!CreateBuffer(dg.unchecked, sizeof(GpuLimits) + sizeof(GpuRange), 0, Memory::Upload, "diag.unchecked"))
		return false;
	GpuLimits all;
	memset(&all, 0xff, sizeof(all));
	all.ranges = (rt_addr)(dg.unchecked.address + sizeof(GpuLimits));
	all.numranges = 1;
	const GpuRange heap = { 0, (rt_addr)wg.heapBytes };
	memcpy(dg.unchecked.mapped, &all, sizeof(all));
	memcpy(dg.unchecked.mapped + sizeof(all), &heap, sizeof(heap));
	FlushBuffer(dg.unchecked);
	return true;
}

void DiagShutdown()
{
	FaultDestroy();
	for (Buffer &b : dg.checkOut)
		DestroyBuffer(b);
	DestroyBuffer(dg.unchecked);
	const std::string path = dg.lost || dg.checkStop ? dg.reportPath : std::string();
	const int mode = dg.faultMode, tic = dg.faultTic;
	dg = Diag();
	dg.reportPath = path;
	dg.lost = !path.empty();
	dg.faultMode = mode;
	dg.faultTic = tic;
}

void SetName(VkObjectType, uint64_t, const char *)
{
}

void RegisterBuffer(const Buffer &b, const char *name)
{
	if (!b.address)
		return;
	Named n;
	n.base = b.address;
	n.size = b.size;
	n.name = name ? name : "?";
	n.made = dg.uploads;
	dg.buffers[b.address] = n;
}

void UnregisterBuffer(const Buffer &b)
{
	auto it = dg.buffers.find(b.address);
	if (it == dg.buffers.end())
		return;
	// Only the checks' texts name freed buffers.
	if (wg.options.checks)
	{
		if (dg.freed.size() == kMaxFreed)
			dg.freed.pop_front();
		it->second.freed = dg.uploads;
		dg.freed.push_back(it->second);
	}
	dg.buffers.erase(it);
}

void RegisterImage(VkImage, const char *)
{
}

void UnregisterImage(VkImage)
{
}

uint32_t DiagShaderId(const char *name)
{
	uint32_t id = 0;
	while (id < dg.shaders.size() && dg.shaders[id] != name)
		id++;
	if (id == dg.shaders.size())
		dg.shaders.push_back(name);
	return id;
}

void DiagCommandsBegin(Cmd cmd, uint32_t slot, UploadRing *)
{
	if (slot >= kSlots)
		return;
	Slot &s = dg.slots[slot];
	s.cmd = cmd;
	s.serial = ++dg.serial;
	s.depth = 0;
	s.passes.clear();
	s.info = slot == kOneShotSlot ? "a one-shot command buffer" : "a frame";
	s.checksCopied = false;
}

void DiagCommandsEnd(Cmd cmd, UploadRing *upload, const GpuLimits *limits)
{
	const int slot = SlotOf(cmd);
	if (slot < 0)
		return;
	Slot &s = dg.slots[slot];
	s.cmd = nullptr;
	if (s.depth)
		printf("RT: %u pass scopes still open at the end of the commands\n", s.depth);
	if (slot == (int)kOneShotSlot || !upload || !limits || !dg.unchecked.handle)
		return;
	std::vector<GpuRange> ranges;
	ranges.reserve(dg.buffers.size());
	for (const auto &[base, n] : dg.buffers)
		ranges.push_back({ (rt_addr)base, (rt_addr)n.size });
	s.upload = ++dg.uploads;
	GpuLimits l = *limits;
	l.ranges = (rt_addr)upload->Push(ranges.data(), ranges.size() * sizeof(GpuRange));
	l.numranges = (uint32_t)ranges.size();
	if (!l.ranges)
	{
		Unchecked("ranges");
		l.ranges = (rt_addr)(dg.unchecked.address + sizeof(GpuLimits));
		l.numranges = 1;
	}
	GpuCheckHeader header = { 0, s.serial, upload->Push(&l, sizeof(l)) };
	if (!header.limits)
	{
		Unchecked("limits");
		header.limits = dg.unchecked.address;
	}
	// The queue's write lands after the frames submitted before and before this one, as the ring's.
	wgpuQueueWriteBuffer(wg.queue, wg.checks, 0, &header, sizeof(header));
	EndPass(cmd);
	wgpuCommandEncoderCopyBufferToBuffer(cmd->encoder, wg.checks, 0, WgpuOf(dg.checkOut[slot])->readback, 0,
		RT_CHECK_BYTES);
	s.checksCopied = true;
}

void DiagFrameInfo(uint32_t slot, const char *text)
{
	if (slot >= kSlots)
		return;
	Slot &s = dg.slots[slot];
	s.info = text;
	if (dg.faultSerial && dg.faultSerial == s.serial)
		s.info += Format(", with the pass fault.%s", kFaultModes[dg.faultMode]);
}

void DiagSubmittedWork(uint32_t slot)
{
	if (slot >= kSlots)
		return;
	dg.slots[slot].pending = true;
	dg.slots[slot].submitted = Clock::now();
}

bool DiagFaultFrame(uint32_t slot)
{
	return slot < kFramesInFlight && dg.faultSerial && dg.faultSerial == dg.slots[slot].serial;
}

void DiagGpuError(const char *kind, const std::string &text, bool lost)
{
	{
		std::lock_guard<std::mutex> lock(errorLock);
		errorCount++;
		errorNew = true;
		deviceLost = deviceLost || lost;
		if (errors.size() == kMaxErrors)
			errors.pop_front();
		errors.push_back(std::string(kind) + ": " + text);
	}
	printf("RT WebGPU %s: %s\n", kind, text.c_str());
	fflush(stdout);
}

int DiagGpuErrors()
{
	std::lock_guard<std::mutex> lock(errorLock);
	return errorCount;
}

bool WaitFuture(WGPUFuture future, uint32_t slot, const char *what)
{
	if (wg.lost)
		return false;
	wg.waits++;
	Slot *s = slot < kSlots && dg.slots[slot].pending ? &dg.slots[slot] : nullptr;
	const Clock::time_point start = s ? s->submitted : Clock::now();
	bool hung = false;
	for (;;)
	{
		WGPUFutureWaitInfo info = { future, false };
		const WGPUWaitStatus status = wgpuInstanceWaitAny(wg.instance, 1, &info, 50 * 1000000ull);
		if ((status == WGPUWaitStatus_Success && info.completed) || ErrorPending())
			break;
		if (status == WGPUWaitStatus_Error)
		{
			Lost(Format("WebGPU could not wait for %s", what).c_str());
			return false;
		}
		// A compiler's time is not the GPU's: a browser's takes seconds over a traced shader, FXC
		// minutes, while the window must still answer.
		if (slot == kWaitCompile)
		{
			PumpWindow();
			continue;
		}
		const double waited = Seconds(start);
#ifdef __EMSCRIPTEN__
		// Firefox's first frame takes 6.3 s, whether the pipelines were ready in 3.6 s or 10 (its
		// one-shots before it are quick): no hang until a frame after them has finished.
		if (!dg.warm && waited < kWarmUpSeconds)
			continue;
#endif
		if (!hung && waited >= kHangSeconds)
		{
			hung = dg.hang = true;
			WriteReport(Format("GPU hang: %s not done %.1f s after its submit", what, waited).c_str());
			printf("RT crash: GPU hang: %s not done after %.1f s; report %s\n", what, waited, dg.reportPath.c_str());
			fflush(stdout);
		}
		if (waited >= kGiveUpSeconds)
		{
			Lost(Format("GPU hang: %s not done after %.0f s", what, waited).c_str());
			return false;
		}
	}
	if (ErrorPending())
	{
		Lost(Format(deviceLost ? "the WebGPU device was lost (seen waiting for %s)"
			: "a WebGPU error (seen waiting for %s)", what).c_str());
		return false;
	}
	if (s)
	{
#ifdef __EMSCRIPTEN__
		Clock::time_point made;
		dg.warm = dg.warm || (slot != kOneShotSlot && WgpuPipelinesMade(&made) && s->submitted >= made);
#endif
		s->pending = false;
		dg.finished.push_front(s->info);
		if (dg.finished.size() > kMaxFinished)
			dg.finished.pop_back();
	}
	if (hung)
	{
		printf("RT: the GPU finished %s after %.1f s; the hang report %s stays\n", what, Seconds(start),
			dg.reportPath.c_str());
		fflush(stdout);
	}
	return true;
}

bool DiagChecks()
{
	return wg.options.checks && dg.unchecked.handle;
}

void DiagCollectChecks(uint32_t slot)
{
	// The frame's wait is over: an error that came since stops the renderer here.
	if (!dg.lost && ErrorPending())
		Lost(deviceLost ? "the WebGPU device was lost" : "a WebGPU error");
	if (dg.lost || slot >= kFramesInFlight || !dg.slots[slot].checksCopied)
		return;
	Slot &s = dg.slots[slot];
	s.checksCopied = false;
	const Buffer &out = dg.checkOut[slot];
	InvalidateBuffer(out);
	GpuCheckHeader header;
	memcpy(&header, out.mapped, sizeof(header));
	if (dg.lost || header.frame != s.serial || !header.count)
		return;
	dg.checkFailures += header.count;
	const uint32_t kept = std::min<uint32_t>(header.count, RT_CHECK_MAX);
	std::vector<uint64_t> seen;
	const Site *stop = nullptr;
	GpuCheck c;
	for (uint32_t i = 0; i < kept; i++)
	{
		memcpy(&c, out.mapped + RT_CHECK_HEADER_BYTES + i * sizeof(GpuCheck), sizeof(c));
		const uint64_t key = (uint64_t)c.shader << 48 | (uint64_t)c.fileId << 40 | (uint64_t)c.lineNo << 8 | c.code;
		if (std::find(seen.begin(), seen.end(), key) != seen.end())
			continue;
		seen.push_back(key);
		Site &site = dg.sites[key];
		const std::string text = CheckText(c, s.upload);
		if (!site.frames++)
			site.text = text;
		if (site.printed < kSitePrints)
		{
			site.printed++;
			printf("RT check: %s; %s, %u failures in this frame%s\n", text.c_str(), s.info.c_str(), header.count,
				site.printed == kSitePrints ? " (this site is only counted from now on)" : "");
		}
		if (c.code == RT_ERR_FAULT && dg.faultMode == RT_FAULT_CHECK && !dg.checkStop)
			stop = &site;
	}
	if (stop)
	{
		dg.checkStop = true;
		WriteReport(Format("a shader check failed (-rtfault check) in %s; the read it guarded was skipped",
			s.info.c_str()).c_str());
		printf("RT crash: -rtfault check: %s; report %s\n", stop->text.c_str(), dg.reportPath.c_str());
	}
	fflush(stdout);
}

void DiagDeviceLost(const char *what)
{
	Lost(what);
}

void DiagMessage(const char *)
{
}

const char *DiagReportPath()
{
	return (dg.lost || dg.checkStop) && !dg.reportPath.empty() ? dg.reportPath.c_str() : nullptr;
}

// Only the check is staged: WebGPU bounds every access itself, and a hang is a browser's to end.
bool FaultSet(const char *mode, int tic)
{
	for (int i = 1; i < (int)std::size(kFaultModes); i++)
		if (!strcmp(mode, kFaultModes[i]))
		{
			if (i != RT_FAULT_CHECK)
			{
				printf("RT: -rtfault %s is not on WebGPU, which bounds every access itself: only check is\n", mode);
				return true;
			}
			dg.faultMode = i;
			dg.faultTic = tic;
			wg.options.checks = true;
			return true;
		}
	return false;
}

bool FaultCreate()
{
	if (!dg.faultMode)
		return true;
	dg.faultPipeline = CreateComputePipeline(RT_SPIRV(fault_cs));
	return dg.faultPipeline && CreateBuffer(dg.faultData, 64 << 10, 0, Memory::Gpu, "fault.data")
		&& CreateBuffer(dg.faultResult, 4 << 10, 0, Memory::Gpu, "fault.result");
}

void FaultDestroy()
{
	DestroyPipeline(dg.faultPipeline);
	DestroyBuffer(dg.faultData);
	DestroyBuffer(dg.faultResult);
}

void FaultRecord(Cmd cmd, int32_t gametic)
{
	if (!dg.faultMode || dg.faultDone || !dg.faultPipeline || gametic < dg.faultTic)
		return;
	dg.faultDone = true;
	FaultPush push = {};
	push.mode = (uint32_t)dg.faultMode;
	push.address = (rt_addr)dg.faultData.address;
	push.result = (rt_addr)dg.faultResult.address;
	push.index = 1000;
	push.count = 16;
	printf("RT fault: -rtfault check at tic %d: an RT_CHECK of fault_cs fails, its read of 'fault.data' skipped\n",
		gametic);
	fflush(stdout);
	const int slot = SlotOf(cmd);
	dg.faultSerial = slot >= 0 ? dg.slots[slot].serial : 0;
	PassScope pass(cmd, "fault.check");
	FillBuffer(cmd, dg.faultResult, 0);
	BindPipeline(cmd, dg.faultPipeline);
	Push(cmd, push);
	Dispatch(cmd, 1, 1, 1);
}

void DiagReport()
{
	if (!wg.options.checks)
		return;
	if (!dg.lost && WaitIdle("RT_Shutdown"))
		for (uint32_t slot = 0; slot < kFramesInFlight; slot++)
			DiagCollectChecks(slot);
	printf("RT checks: %llu shader check failures at %zu sites\n", (unsigned long long)dg.checkFailures, dg.sites.size());
	fflush(stdout);
}

}
