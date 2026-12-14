// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// GPU crash diagnostics on WebGPU (rt_diag.h): its uncaptured errors (each printed and counted,
// as validation messages are), a lost device and hangs, with the passes each command buffer
// recorded. WebGPU has no breadcrumbs and no fault addresses; the shader checks are not there yet.

#include "rt_diag.h"
#include "rt_wgpu.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstring>
#include <ctime>
#include <deque>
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

struct Slot
{
	Cmd cmd = nullptr;	// while recording
	uint32_t serial = 0;
	uint32_t depth = 0;
	std::vector<std::string> passes;
	std::string info;
	bool pending = false;
	Clock::time_point submitted;
};

struct Named
{
	VkDeviceSize size = 0;
	std::string name;
};

struct Diag
{
	Slot slots[kSlots];
	uint32_t serial = 0;
	std::map<VkDeviceAddress, Named> buffers;	// by heap offset
	std::deque<std::string> finished;
	bool lost = false, hang = false;
	bool warm = false;	// a frame submitted after the pipelines were made has finished
	std::string reportPath, stamp;
};

Diag dg;
// WebGPU's callbacks may come on another thread (Dawn) or between two waits (a page).
std::mutex errorLock;
std::deque<std::string> errors;
int errorCount;
bool errorNew, deviceLost;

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
	text += Format("Options: %u frames in flight; a heap of %s; no breadcrumbs, fault addresses or shader checks "
		"on WebGPU\n", kFramesInFlight, Bytes(wg.heapBytes).c_str());
	const std::string list = ErrorList();
	if (!list.empty())
		text += Format("\nWebGPU's errors (%d, the last %zu):\n", errorCount, errors.size()) + list;
	text += "\nIn flight:\n" + InFlight();
	for (const std::string &f : dg.finished)
		text += "  finished before: " + f + "\n";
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

bool DiagInit()
{
	return true;
}

void DiagShutdown()
{
	const std::string path = dg.lost ? dg.reportPath : std::string();
	dg = Diag();
	dg.reportPath = path;
	dg.lost = !path.empty();
}

void SetName(VkObjectType, uint64_t, const char *)
{
}

void RegisterBuffer(const Buffer &b, const char *name)
{
	if (b.address)
		dg.buffers[b.address] = { b.size, name ? name : "?" };
}

void UnregisterBuffer(const Buffer &b)
{
	dg.buffers.erase(b.address);
}

void RegisterImage(VkImage, const char *)
{
}

void UnregisterImage(VkImage)
{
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
}

void DiagCommandsEnd(Cmd cmd, UploadRing *, const GpuLimits *)
{
	const int slot = SlotOf(cmd);
	if (slot < 0)
		return;
	Slot &s = dg.slots[slot];
	s.cmd = nullptr;
	if (s.depth)
		printf("RT: %u pass scopes still open at the end of the commands\n", s.depth);
}

void DiagFrameInfo(uint32_t slot, const char *text)
{
	if (slot < kSlots)
		dg.slots[slot].info = text;
}

void DiagSubmittedWork(uint32_t slot)
{
	if (slot >= kSlots)
		return;
	dg.slots[slot].pending = true;
	dg.slots[slot].submitted = Clock::now();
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
	return false;
}

void DiagCollectChecks(uint32_t)
{
	// The frame's wait is over: an error that came since stops the renderer here.
	if (!dg.lost && ErrorPending())
		Lost(deviceLost ? "the WebGPU device was lost" : "a WebGPU error");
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
	return dg.lost && !dg.reportPath.empty() ? dg.reportPath.c_str() : nullptr;
}

// -rtfault's faults (bad addresses, a hang) are not staged on WebGPU.
bool FaultSet(const char *mode, int)
{
	printf("RT: -rtfault %s does nothing on WebGPU yet\n", mode);
	return true;
}

bool FaultCreate()
{
	return true;
}

void FaultDestroy()
{
}

void FaultRecord(Cmd, int32_t)
{
}

void DiagReport()
{
}

}
