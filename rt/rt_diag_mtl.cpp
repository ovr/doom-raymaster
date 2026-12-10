// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// GPU crash diagnostics on Metal (rt_diag.h): the shader checks, hangs and the command buffers'
// errors, with the passes each command buffer recorded. Metal has no breadcrumbs and no fault
// addresses: a failed command buffer's error names what Metal knows (a page fault, a timeout).

#include "rt_diag.h"
#include "rt_mtl.h"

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
constexpr size_t kMaxFreed = 512;
constexpr uint32_t kSitePrints = 3;	// a check site is printed in this many frames, then only counted
constexpr size_t kMaxFinished = 4;

struct Slot
{
	Cmd cmd = nullptr;	// while recording
	uint32_t serial = 0;
	uint32_t depth = 0;
	std::vector<std::string> passes;
	std::string info;
	uint64_t value = 0;	// the event's value its submit signals
	bool pending = false;
	Clock::time_point submitted;
	VkDeviceAddress limits = 0;
	bool checksCopied = false;
};

struct Named
{
	VkDeviceAddress base = 0;
	VkDeviceSize size = 0;
	std::string name;
};

struct Site
{
	GpuCheck first = {};
	uint64_t frames = 0;
	uint32_t printed = 0;
};

struct Spec
{
	uint32_t data[4] = {};
	VkSpecializationInfo info = {};
};

struct Diag
{
	Buffer checks;
	Buffer checkOut[kFramesInFlight];
	Slot slots[kSlots];
	uint32_t serial = 0;
	std::map<VkDeviceAddress, Named> buffers;
	std::deque<Named> freed;
	std::vector<std::string> shaders = { "?" };
	std::deque<Spec> specs;
	std::map<uint64_t, Site> sites;
	uint64_t checkFailures = 0;
	std::deque<std::string> finished;

	bool lost = false, hang = false, checkStop = false;
	std::string reportPath, stamp;

	int faultMode = RT_FAULT_NONE;
	int faultTic = 100;
	bool faultDone = false;
	uint32_t faultSerial = 0;
	Pipeline faultPipeline = nullptr;
	Buffer faultOob, faultResult;
};

Diag dg;
std::mutex errorLock;	// Metal's feedback thread writes the errors
std::string errors;

const char *const kFiles[RT_FILE_COUNT] = { "?", "view_cs.hlsl", "things_cs.hlsl", "trace_cs.hlsl", "shade_cs.hlsl",
	"heights_cs.hlsl", "fault_cs.hlsl", "world.hlsli", "things.hlsli", "classic.hlsli", "view_trace.hlsli",
	"path.hlsli", "pt_gbuffer_cs.hlsl", "pt_light_cs.hlsl", "pt_accum_cs.hlsl", "pt_resolve_cs.hlsl", "pt_nrd_cs.hlsl",
	"pt_ao_cs.hlsl", "trace.hlsli", "pt_filter_cs.hlsl" };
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

std::string MapAddress(uint64_t a)
{
	for (const auto &[base, n] : dg.buffers)
		if (a >= base && a - base < n.size)
			return Format("inside '%s' at offset %s (size %s)", n.name.c_str(), Bytes(a - base).c_str(), Bytes(n.size).c_str());
	if (a < 0x10000)
		return Format("a null address plus 0x%llx: a load through an address of 0", (unsigned long long)a);
	for (auto it = dg.freed.rbegin(); it != dg.freed.rend(); ++it)
		if (a >= it->base && a - it->base < it->size)
			return Format("inside '%s' at offset %s, destroyed since (use after free?)", it->name.c_str(),
				Bytes(a - it->base).c_str());
	const Named *below = nullptr;
	for (const auto &[base, n] : dg.buffers)
		if (base + n.size <= a && (!below || base > below->base))
			below = &n;
	if (below)
		return Format("%s past the end of '%s' (size %s)", Bytes(a - (below->base + below->size)).c_str(),
			below->name.c_str(), Bytes(below->size).c_str());
	return "in no buffer this program knows of";
}

std::string CheckText(const GpuCheck &c)
{
	const char *shader = c.shader < dg.shaders.size() ? dg.shaders[c.shader].c_str() : "?";
	const char *file = c.fileId < RT_FILE_COUNT ? kFiles[c.fileId] : "?";
	const char *code = c.code < RT_ERR_CODES ? kCodes[c.code] : "?";
	std::string what;
	if (c.code == RT_ERR_ADDRESS)
	{
		const uint64_t a = (uint64_t)c.b << 32 | c.a;
		what = Format("a load from 0x%llx: %s", (unsigned long long)a, MapAddress(a).c_str());
	}
	else if (c.code == RT_ERR_PAST_END)
		what = Format("a load at offset %u of a buffer of %u bytes", c.a, c.b);
	else if (c.code == RT_ERR_LOOP)
		what = Format("a ray query visited more than %u candidates", c.b);
	else
		what = Format("%s %u of %u", code, c.a, c.b);
	return Format("%s:%u (%s) %s a=%u b=%u at (%u,%u): %s", file, c.lineNo, shader, code, c.a, c.b, c.x, c.y, what.c_str());
}

std::string ChecksText()
{
	if (!mtl.options.checks)
		return "Shader checks: off (-rtchecks)\n";
	std::string out = Format("Shader checks: %llu failures at %zu sites\n", (unsigned long long)dg.checkFailures,
		dg.sites.size());
	for (const auto &[key, site] : dg.sites)
		out += Format("  in %llu frames: %s\n", (unsigned long long)site.frames, CheckText(site.first).c_str());
	return out;
}

std::string Now(const char *fmt)
{
	const time_t t = time(nullptr);
	struct tm local;
	localtime_r(&t, &local);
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
	text += Format("GPU: %s, Metal 4\n", mtl.device ? mtl.device->name()->utf8String() : "?");
	text += Format("Options: %u frames in flight; shader checks %s; no breadcrumbs or fault addresses on Metal\n",
		kFramesInFlight, mtl.options.checks ? "on" : "off");
	if (dg.faultMode)
		text += Format("-rtfault %s from tic %d\n", kFaultModes[dg.faultMode], dg.faultTic);
	{
		std::lock_guard<std::mutex> lock(errorLock);
		if (!errors.empty())
			text += "\nMetal's errors:\n" + errors;
	}
	text += "\nIn flight:\n" + InFlight();
	for (const std::string &f : dg.finished)
		text += "  finished before: " + f + "\n";
	text += "\n" + ChecksText() + "\n";
	text += Format("Buffers (%zu live):\n", dg.buffers.size());
	for (const auto &[base, n] : dg.buffers)
		text += Format("  0x%016llx..0x%016llx %10s '%s'\n", (unsigned long long)base,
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
	mtl.lost = true;
	if (dg.lost)
		return;
	dg.lost = true;
	WriteReport(what);
	printf("RT crash: %s\n", what);
	{
		std::lock_guard<std::mutex> lock(errorLock);
		printf("%s", errors.c_str());
	}
	printf("RT crash: report %s\n", dg.reportPath.c_str());
	fflush(stdout);
}

bool ErrorPending()
{
	std::lock_guard<std::mutex> lock(errorLock);
	return !errors.empty();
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
	if (mtl.options.checks)
	{
		if (!CreateBuffer(dg.checks, RT_CHECK_BYTES, 0, Memory::Gpu, "diag.checks"))
			return false;
		for (uint32_t i = 0; i < kFramesInFlight; i++)
			if (!CreateBuffer(dg.checkOut[i], RT_CHECK_BYTES, 0, Memory::Readback, "diag.checks readback"))
				return false;
	}
	return true;
}

void DiagShutdown()
{
	FaultDestroy();
	for (Buffer &b : dg.checkOut)
		DestroyBuffer(b);
	DestroyBuffer(dg.checks);
	const std::string path = dg.lost || dg.checkStop ? dg.reportPath : std::string();
	const int mode = dg.faultMode, tic = dg.faultTic;
	dg.buffers.clear();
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
	dg.buffers[b.address] = n;
}

void UnregisterBuffer(const Buffer &b)
{
	auto it = dg.buffers.find(b.address);
	if (it == dg.buffers.end())
		return;
	if (dg.freed.size() == kMaxFreed)
		dg.freed.pop_front();
	dg.freed.push_back(it->second);
	dg.buffers.erase(it);
}

void RegisterImage(VkImage, const char *)
{
}

void UnregisterImage(VkImage)
{
}

// Function constants 0 to 3 (FunctionConstants): Metal's compiler crashes on checks through
// an address of 0, so they stay off without the check buffer.
const VkSpecializationInfo *DiagSpecialization(const char *name)
{
	uint32_t id = 0;
	while (id < dg.shaders.size() && dg.shaders[id] != name)
		id++;
	if (id == dg.shaders.size())
		dg.shaders.push_back(name);
	Spec &s = dg.specs.emplace_back();
	s.data[0] = mtl.options.checks && dg.checks.address ? 1 : 0;
	s.data[1] = (uint32_t)dg.checks.address;
	s.data[2] = (uint32_t)(dg.checks.address >> 32);
	s.data[3] = id;
	s.info.dataSize = sizeof(s.data);
	s.info.pData = s.data;
	return &s.info;
}

void DiagCommandsBegin(Cmd cmd, uint32_t slot, UploadRing *upload)
{
	if (slot >= kSlots)
		return;
	Slot &s = dg.slots[slot];
	s.cmd = cmd;
	s.serial = ++dg.serial;
	s.depth = 0;
	s.passes.clear();
	s.info = slot == kOneShotSlot ? "a one-shot command buffer" : "a frame";
	s.limits = 0;
	s.checksCopied = false;
	if (slot == kOneShotSlot || !mtl.options.checks || !upload || !dg.checks)
		return;
	const GpuLimits none = {};
	s.limits = upload->Push(&none, sizeof(none));
	const GpuCheckHeader header = { 0, s.serial, s.limits };
	if (const Pushed p = PushData(cmd, &header, sizeof(header), 16); p.address)
	{
		GlobalBarrier(cmd, 0, 0, 0, 0);
		CopyBuffer(cmd, *p.buffer, p.offset, dg.checks, 0, sizeof(header));
		GlobalBarrier(cmd, 0, 0, 0, 0);
	}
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
	if (!s.limits || !upload || !limits)
		return;
	std::vector<GpuRange> ranges;
	ranges.reserve(dg.buffers.size());
	for (const auto &[base, n] : dg.buffers)
		ranges.push_back({ base, n.size });
	GpuLimits l = *limits;
	l.ranges = upload->Push(ranges.data(), ranges.size() * sizeof(GpuRange));
	l.numranges = l.ranges ? (uint32_t)ranges.size() : 0;
	memcpy(upload->Mapped(s.limits), &l, sizeof(l));
	GlobalBarrier(cmd, 0, 0, 0, 0);
	CopyBuffer(cmd, dg.checks, 0, dg.checkOut[slot], 0, RT_CHECK_BYTES);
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

void DiagCommitted(uint32_t slot, uint64_t value)
{
	if (slot >= kSlots)
		return;
	Slot &s = dg.slots[slot];
	s.value = value;
	s.pending = true;
	s.submitted = Clock::now();
}

void DiagCommandError(uint32_t slot, const std::string &text)
{
	std::lock_guard<std::mutex> lock(errorLock);
	errors += Format("  %s %u: %s\n", slot == kOneShotSlot ? "one-shot" : "frame slot", slot, text.c_str());
}

bool WaitValue(uint64_t value, uint32_t slot, const char *what)
{
	if (mtl.lost)
		return false;
	Slot *s = slot < kSlots && dg.slots[slot].pending && dg.slots[slot].value == value ? &dg.slots[slot] : nullptr;
	const Clock::time_point start = s ? s->submitted : Clock::now();
	bool hung = false;
	while (!mtl.event->waitUntilSignaledValue(value, 50))
	{
		if (ErrorPending())
			break;
		const double waited = Seconds(start);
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
	// Metal's feedback comes after the event may have been signalled: a failed command buffer
	// still signals it.
	if (ErrorPending())
	{
		Lost(Format("a command buffer failed (seen waiting for %s)", what).c_str());
		return false;
	}
	for (uint32_t i = 0; i < kSlots; i++)
	{
		Slot &done = dg.slots[i];
		if (done.pending && done.value <= value)
		{
			done.pending = false;
			dg.finished.push_front(done.info);
			if (dg.finished.size() > kMaxFinished)
				dg.finished.pop_back();
		}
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
	return mtl.options.checks && dg.checks;
}

void DiagCollectChecks(uint32_t slot)
{
	if (slot >= kFramesInFlight || !dg.slots[slot].checksCopied)
		return;
	Slot &s = dg.slots[slot];
	s.checksCopied = false;
	const Buffer &out = dg.checkOut[slot];
	GpuCheckHeader header;
	memcpy(&header, out.mapped, sizeof(header));
	if (header.frame != s.serial || !header.count)
		return;
	dg.checkFailures += header.count;
	const uint32_t kept = std::min<uint32_t>(header.count, RT_CHECK_MAX);
	std::vector<uint64_t> seen;
	const GpuCheck *stop = nullptr;
	GpuCheck c;
	for (uint32_t i = 0; i < kept; i++)
	{
		memcpy(&c, out.mapped + RT_CHECK_HEADER_BYTES + i * sizeof(GpuCheck), sizeof(c));
		const uint64_t key = (uint64_t)c.shader << 48 | (uint64_t)c.fileId << 40 | (uint64_t)c.lineNo << 8 | c.code;
		if (std::find(seen.begin(), seen.end(), key) != seen.end())
			continue;
		seen.push_back(key);
		Site &site = dg.sites[key];
		if (!site.frames++)
			site.first = c;
		if (site.printed < kSitePrints)
		{
			site.printed++;
			printf("RT check: %s; %s, %u failures in this frame%s\n", CheckText(c).c_str(), s.info.c_str(),
				header.count, site.printed == kSitePrints ? " (this site is only counted from now on)" : "");
		}
		if (c.code == RT_ERR_FAULT && dg.faultMode == RT_FAULT_CHECK && !dg.checkStop)
			stop = &dg.sites[key].first;
	}
	if (stop)
	{
		dg.checkStop = true;
		WriteReport(Format("a shader check failed (-rtfault check) in %s; the read it guarded was skipped",
			s.info.c_str()).c_str());
		printf("RT crash: -rtfault check: %s; report %s\n", CheckText(*stop).c_str(), dg.reportPath.c_str());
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

bool FaultSet(const char *mode, int tic)
{
	for (int i = 1; i < (int)std::size(kFaultModes); i++)
		if (!strcmp(mode, kFaultModes[i]))
		{
			dg.faultMode = i;
			dg.faultTic = tic;
			if (i == RT_FAULT_CHECK)
				mtl.options.checks = true;
			return true;
		}
	return false;
}

bool FaultCreate()
{
	if (!dg.faultMode)
		return true;
	dg.faultPipeline = CreateComputePipeline(RT_SPIRV(fault_cs));
	return dg.faultPipeline && CreateBuffer(dg.faultOob, 64 << 10, 0, Memory::Gpu, "fault.oob")
		&& CreateBuffer(dg.faultResult, 4 << 10, 0, Memory::Gpu, "fault.result");
}

void FaultDestroy()
{
	DestroyPipeline(dg.faultPipeline);
	DestroyBuffer(dg.faultOob);
	DestroyBuffer(dg.faultResult);
}

void FaultRecord(Cmd cmd, int32_t gametic)
{
	if (!dg.faultMode || dg.faultDone || !dg.faultPipeline || gametic < dg.faultTic)
		return;
	dg.faultDone = true;
	FaultPush push = {};
	push.mode = (uint32_t)dg.faultMode;
	push.result = dg.faultResult.address;
	push.address = dg.faultOob.address;
	if (dg.faultMode == RT_FAULT_OOB)
		push.address = dg.faultOob.address + dg.faultOob.size + (1 << 20);
	else if (dg.faultMode == RT_FAULT_ADDR)
		push.address = dg.faultOob.address & 0xffffffffull;
	push.index = 1000;
	push.count = dg.faultMode == RT_FAULT_CHECK ? 16 : (uint32_t)(dg.faultOob.size / 4);
	printf("RT fault: -rtfault %s at tic %d: reads from 0x%llx, %s\n", kFaultModes[dg.faultMode], gametic,
		(unsigned long long)push.address, MapAddress(push.address).c_str());
	fflush(stdout);
	const std::string name = std::string("fault.") + kFaultModes[dg.faultMode];
	const int slot = SlotOf(cmd);
	dg.faultSerial = slot >= 0 ? dg.slots[slot].serial : 0;
	PassScope pass(cmd, name.c_str());
	GlobalBarrier(cmd, 0, 0, 0, 0);
	FillBuffer(cmd, dg.faultResult, 0);
	GlobalBarrier(cmd, 0, 0, 0, 0);
	BindPipeline(cmd, dg.faultPipeline);
	Push(cmd, push);
	Dispatch(cmd, 1, 1, 1);
	GlobalBarrier(cmd, 0, 0, 0, 0);
}

void DiagReport()
{
	if (!mtl.options.checks)
		return;
	if (WaitIdle("RT_Shutdown"))
		for (uint32_t slot = 0; slot < kFramesInFlight; slot++)
			DiagCollectChecks(slot);
	printf("RT checks: %llu shader check failures at %zu sites\n", (unsigned long long)dg.checkFailures, dg.sites.size());
	fflush(stdout);
}

}
