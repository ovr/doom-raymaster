// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// GPU crash diagnostics (rt_diag.h). A breadcrumb is a pass's two words in the marker buffer: the
// command buffer's serial when the GPU reaches the pass (TOP_OF_PIPE) and when all before its end is
// done (ALL_COMMANDS). After a crash, a pass with the first word set and not the second is where it was.

#include "rt_diag.h"
#include "rt_vk.h"

#include "fault_cs.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstring>
#include <ctime>
#include <deque>
#include <iterator>
#include <map>
#include <string>
#include <unordered_map>

using namespace rt;

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kSlots = kFramesInFlight + 1;
constexpr uint32_t kMaxPasses = 128;
constexpr uint32_t kNameBytes = 48;
constexpr double kHangSeconds = 1.5;	// Windows resets a GPU stuck for 2 s (TDR)
constexpr double kGiveUpSeconds = 15.0;
constexpr size_t kMaxBindings = 16384;
constexpr size_t kMaxFreed = 512;
constexpr size_t kMaxMessages = 16;
constexpr uint32_t kSitePrints = 3;	// a check site is printed in this many frames, then only counted
constexpr size_t kMaxFinished = 4;

struct Slot
{
	VkCommandBuffer cmd = VK_NULL_HANDLE;	// while recording
	uint32_t serial = 0;
	uint32_t count = 0, depth = 0;
	char names[kMaxPasses][kNameBytes] = {};
	uint8_t depths[kMaxPasses] = {};
	std::string info;
	VkFence fence = VK_NULL_HANDLE;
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

struct Binding
{
	uint64_t base = 0, size = 0;
	VkObjectType type = VK_OBJECT_TYPE_UNKNOWN;
	uint64_t handle = 0;
	bool bound = true, internal = false;
};

struct Site
{
	GpuCheck first = {};
	uint64_t frames = 0;	// the frames it failed in
	uint32_t printed = 0;
};

struct Spec
{
	uint32_t data[5] = {};
	VkSpecializationMapEntry entries[5] = {};
	VkSpecializationInfo info = {};
};

struct Diag
{
	bool ready = false;
	Buffer markers;		// device-coherent, host-visible: survives the crash
	uint32_t *marks = nullptr;
	bool coherent = false;
	Buffer checks;		// the live check buffer, device-local
	Buffer checkOut[kFramesInFlight];
	Slot slots[kSlots];
	uint32_t serial = 0;

	std::map<VkDeviceAddress, Named> buffers;	// live, by base
	std::unordered_map<uint64_t, Named> byHandle;	// buffers and images, for the binding reports
	std::deque<Named> freed;
	std::deque<Binding> bindings;
	uint64_t bindingEvents = 0;
	VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;

	std::vector<std::string> shaders = { "?" };
	std::deque<Spec> specs;
	std::deque<std::string> messages;

	std::map<uint64_t, Site> sites;
	uint64_t checkFailures = 0;
	std::deque<std::string> finished;	// the frames the GPU finished last, newest first

	// The crash: what, when, the report.
	bool lost = false, hang = false, checkStop = false;
	std::string lostWhat, hangWhat, hangCrumbs, reportPath, stamp;
	double hangSeconds = 0;
	std::string faultText;

	// -rtfault
	int faultMode = RT_FAULT_NONE;
	int faultTic = 100;
	bool faultDone = false;
	uint32_t faultSerial = 0;	// the commands that hold the fault pass
	VkPipeline faultPipeline = VK_NULL_HANDLE;
	Buffer faultOob, faultGuard, faultResult;
};

Diag dg;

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
	char buffer[1024];
	va_list args;
	va_start(args, fmt);
	vsnprintf(buffer, sizeof(buffer), fmt, args);
	va_end(args);
	return buffer;
}

std::string Bytes(uint64_t n)
{
	if (n < 4096)
		return Format("%llu bytes", (unsigned long long)n);
	if (n < (4ull << 20))
		return Format("%.1f KB", n / 1024.0);
	if (n < (4ull << 30))
		return Format("%.1f MB", n / 1048576.0);
	return Format("%.1f GB", n / 1073741824.0);
}

int SlotOf(VkCommandBuffer cmd)
{
	for (uint32_t i = 0; i < kSlots; i++)
		if (dg.slots[i].cmd == cmd && cmd)
			return (int)i;
	return -1;
}

VkDeviceSize MarkOffset(uint32_t slot, uint32_t index, uint32_t end)
{
	return ((VkDeviceSize)slot * kMaxPasses + index) * 8 + end * 4;
}

// The synchronization2 form needs VK_KHR_synchronization2 enabled by name on some drivers.
void WriteMark(VkCommandBuffer cmd, uint32_t slot, uint32_t index, uint32_t end, uint32_t value)
{
	const VkDeviceSize offset = MarkOffset(slot, index, end);
	if (vkCmdWriteBufferMarker2AMD)
		vkCmdWriteBufferMarker2AMD(cmd, end ? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
			dg.markers.buffer, offset, value);
	else
		vkCmdWriteBufferMarkerAMD(cmd, end ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
			dg.markers.buffer, offset, value);
}

const char *ObjectName(VkObjectType type)
{
	switch (type)
	{
	case VK_OBJECT_TYPE_BUFFER:			return "buffer";
	case VK_OBJECT_TYPE_IMAGE:			return "image";
	case VK_OBJECT_TYPE_DEVICE_MEMORY:		return "memory";
	case VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR:	return "acceleration structure";
	case VK_OBJECT_TYPE_COMMAND_BUFFER:		return "command buffer";
	case VK_OBJECT_TYPE_PIPELINE:			return "pipeline";
	case VK_OBJECT_TYPE_DESCRIPTOR_POOL:		return "descriptor pool";
	case VK_OBJECT_TYPE_QUERY_POOL:			return "query pool";
	default:					return "object";
	}
}

std::string BindingName(const Binding &b)
{
	auto it = dg.byHandle.find(b.handle);
	std::string name = it != dg.byHandle.end() ? "'" + it->second.name + "'" : Format("0x%llx", (unsigned long long)b.handle);
	return Format("%s%s %s", b.internal ? "the driver's " : "", ObjectName(b.type), name.c_str());
}

// What lies at a GPU address: a buffer made here, else what the driver reported bound there,
// else the nearest of either, and whether it looks like a real address cut to 32 bits.
std::string MapAddress(uint64_t a)
{
	std::string out;
	for (const auto &[base, n] : dg.buffers)
		if (a >= base && a - base < n.size)
			return Format("inside '%s' at offset %s (size %s)", n.name.c_str(), Bytes(a - base).c_str(), Bytes(n.size).c_str());
	if (a < 0x10000)
		out = Format("a null address plus 0x%llx: a load through an address of 0", (unsigned long long)a);

	// Bound now: the last event for a range decides.
	std::map<uint64_t, Binding> bound;
	for (const Binding &b : dg.bindings)
	{
		if (b.bound)
			bound[b.base] = b;
		else
			bound.erase(b.base);
	}
	for (const auto &[base, b] : bound)
		if (a >= base && a - base < b.size)
			return Format("inside %s at offset %s (size %s, from the binding reports)", BindingName(b).c_str(),
				Bytes(a - base).c_str(), Bytes(b.size).c_str());
	for (auto it = dg.freed.rbegin(); it != dg.freed.rend(); ++it)
		if (a >= it->base && a - it->base < it->size)
		{
			if (!out.empty())
				out += "; ";
			out += Format("inside '%s' at offset %s, destroyed since (use after free?)", it->name.c_str(),
				Bytes(a - it->base).c_str());
			break;
		}

	// The nearest below and above, among what is live.
	const Named *below = nullptr, *above = nullptr;
	for (const auto &[base, n] : dg.buffers)
	{
		if (base + n.size <= a && (!below || base > below->base))
			below = &n;
		if (base > a && (!above || base < above->base))
			above = &n;
	}
	if (a >= 0x10000 && below)
	{
		if (!out.empty())
			out += "; ";
		out += Format("%s past the end of '%s' (size %s)", Bytes(a - (below->base + below->size)).c_str(),
			below->name.c_str(), Bytes(below->size).c_str());
	}
	if (a >= 0x10000 && above)
		out += Format("%s%s before '%s'", out.empty() ? "" : ", ", Bytes(above->base - a).c_str(), above->name.c_str());
	if (a < (1ull << 32))
		for (const auto &[base, n] : dg.buffers)
		{
			const uint64_t low = base & 0xffffffffull;
			if (base >= (1ull << 32) && a >= low && a - low < n.size)
			{
				out += Format("%slooks like an address in '%s' (offset %s) cut to 32 bits", out.empty() ? "" : "; ",
					n.name.c_str(), Bytes(a - low).c_str());
				break;
			}
		}
	return out.empty() ? "in no buffer this program knows of" : out;
}

const char *AddressTypeName(VkDeviceFaultAddressTypeEXT type)
{
	switch (type)
	{
	case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT:			return "none";
	case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT:		return "invalid read";
	case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT:		return "invalid write";
	case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT:		return "invalid execute";
	case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT:	return "instruction pointer (unknown)";
	case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT:	return "instruction pointer (invalid)";
	case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT:	return "instruction pointer (fault)";
	default:							return "?";
	}
}

// The full path of a pass: its enclosing scopes first.
std::string PassPath(const Slot &s, uint32_t index)
{
	std::string path = s.names[index];
	uint32_t depth = s.depths[index];
	for (uint32_t i = index; i-- > 0 && depth > 0;)
		if (s.depths[i] < depth)
		{
			path = std::string(s.names[i]) + " > " + path;
			depth = s.depths[i];
		}
	return path;
}

enum class PassState { NotBegun, Running, Done };

PassState StateOf(uint32_t slot, uint32_t index)
{
	const Slot &s = dg.slots[slot];
	if (!dg.marks || !s.serial)
		return PassState::NotBegun;
	const uint32_t begin = dg.marks[MarkOffset(slot, index, 0) / 4], end = dg.marks[MarkOffset(slot, index, 1) / 4];
	return begin != s.serial ? PassState::NotBegun : end != s.serial ? PassState::Running : PassState::Done;
}

// The innermost pass of the first chain of passes begun and not ended; -1 if none.
int StoppedIn(uint32_t slot)
{
	const Slot &s = dg.slots[slot];
	int found = -1;
	for (uint32_t i = 0; i < s.count; i++)
	{
		if (StateOf(slot, i) != PassState::Running)
			continue;
		if (found >= 0 && s.depths[i] <= s.depths[found])
			break;
		found = (int)i;
	}
	return found;
}

// Slots that held commands, oldest first.
std::vector<uint32_t> SlotsBySerial()
{
	std::vector<uint32_t> order;
	for (uint32_t i = 0; i < kSlots; i++)
		if (dg.slots[i].serial)
			order.push_back(i);
	std::sort(order.begin(), order.end(), [](uint32_t a, uint32_t b) { return dg.slots[a].serial < dg.slots[b].serial; });
	return order;
}

// The pass the GPU stopped in, in the oldest unfinished commands: "'view' (frame 3, tic 35, MAP01)".
std::string Culprit()
{
	if (!ctx.options.breadcrumbs || !ctx.bufferMarker)
		return {};
	for (uint32_t slot : SlotsBySerial())
	{
		const int pass = StoppedIn(slot);
		if (pass >= 0)
			return Format("'%s' (%s)", PassPath(dg.slots[slot], (uint32_t)pass).c_str(), dg.slots[slot].info.c_str());
	}
	return {};
}

std::string Breadcrumbs()
{
	if (!ctx.options.breadcrumbs)
		return "Breadcrumbs: off (-nobreadcrumbs)\n";
	if (!ctx.bufferMarker)
		return "Breadcrumbs: none, the device has no VK_AMD_buffer_marker\n";
	std::string out = Format("Breadcrumbs (VK_AMD_buffer_marker, %s memory), oldest commands first:\n",
		dg.coherent ? "device-coherent" : "host-coherent");
	for (uint32_t slot : SlotsBySerial())
	{
		const Slot &s = dg.slots[slot];
		out += Format("  %s %u, commands #%u%s: %s\n", slot == kOneShotSlot ? "one-shot slot" : "frame slot", slot,
			s.serial, s.pending ? ", submitted, not finished" : "", s.info.c_str());
		std::string done, running, waiting;
		for (uint32_t i = 0; i < s.count; i++)
		{
			std::string &list = StateOf(slot, i) == PassState::Done ? done
				: StateOf(slot, i) == PassState::Running ? running : waiting;
			list += (list.empty() ? "" : ", ") + std::string(s.names[i]);
		}
		const int stopped = StoppedIn(slot);
		if (stopped >= 0)
			out += Format("    STOPPED IN: %s\n", PassPath(s, (uint32_t)stopped).c_str());
		out += Format("    begun, not ended: %s\n", running.empty() ? "-" : running.c_str());
		out += Format("    done: %s\n", done.empty() ? "-" : done.c_str());
		out += Format("    not begun: %s\n", waiting.empty() ? "-" : waiting.c_str());
	}
	return out;
}

std::string GatherFault()
{
	if (!ctx.deviceFault)
		return "Device fault: none, the device has no VK_EXT_device_fault\n";
	VkDeviceFaultCountsEXT counts = { VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT };
	VkResult r = vkGetDeviceFaultInfoEXT(ctx.device, &counts, nullptr);
	if (r != VK_SUCCESS)
		return Format("Device fault: vkGetDeviceFaultInfoEXT failed: %s\n", ResultName(r));
	std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
	std::vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
	std::vector<uint8_t> binary(ctx.faultBinary ? (size_t)counts.vendorBinarySize : 0);
	if (!ctx.faultBinary)
		counts.vendorBinarySize = 0;
	VkDeviceFaultInfoEXT info = { VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT };
	info.pAddressInfos = addresses.data();
	info.pVendorInfos = vendors.data();
	info.pVendorBinaryData = binary.empty() ? nullptr : binary.data();
	r = vkGetDeviceFaultInfoEXT(ctx.device, &counts, &info);
	if (r != VK_SUCCESS && r != VK_INCOMPLETE)
		return Format("Device fault: vkGetDeviceFaultInfoEXT failed: %s\n", ResultName(r));

	std::string out = Format("Device fault (VK_EXT_device_fault): \"%s\", %u addresses, %u vendor infos\n",
		info.description, counts.addressInfoCount, counts.vendorInfoCount);
	for (uint32_t i = 0; i < counts.addressInfoCount; i++)
	{
		const VkDeviceFaultAddressInfoEXT &a = addresses[i];
		const uint64_t precision = std::max<uint64_t>(a.addressPrecision, 1);
		const uint64_t lo = a.reportedAddress & ~(precision - 1);
		out += Format("  %s at 0x%016llx (within 0x%llx..0x%llx)\n    -> %s\n", AddressTypeName(a.addressType),
			(unsigned long long)a.reportedAddress, (unsigned long long)lo, (unsigned long long)(lo + precision - 1),
			MapAddress(a.reportedAddress).c_str());
	}
	for (uint32_t i = 0; i < counts.vendorInfoCount; i++)
		out += Format("  vendor: \"%s\", code 0x%llx, data 0x%llx\n", vendors[i].description,
			(unsigned long long)vendors[i].vendorFaultCode, (unsigned long long)vendors[i].vendorFaultData);
	if (!binary.empty())
	{
		const std::string path = "rtcrash-" + dg.stamp + "-vendor.bin";
		if (FILE *f = fopen(path.c_str(), "wb"))
		{
			fwrite(binary.data(), 1, binary.size(), f);
			fclose(f);
			out += Format("  vendor binary: %s in %s\n", Bytes(binary.size()).c_str(), path.c_str());
		}
	}
	return out;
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
	if (!ctx.options.checks)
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
#ifdef _WIN32
	localtime_s(&local, &t);
#else
	localtime_r(&t, &local);
#endif
	char text[64];
	strftime(text, sizeof(text), fmt, &local);
	return text;
}

void WriteReport(const char *what)
{
	if (dg.stamp.empty())
		dg.stamp = Now("%Y%m%d-%H%M%S");
	if (dg.reportPath.empty())
		dg.reportPath = "rtcrash-" + dg.stamp + ".txt";
	const uint32_t api = ctx.properties.apiVersion;
	std::string text = "DOOM RT crash report\n";
	text += "Time: " + Now("%Y-%m-%d %H:%M:%S") + "\n";
	text += Format("What: %s\n", what);
	const std::string culprit = dg.lost || dg.hang ? Culprit() : std::string();
	if (!culprit.empty())
		text += "The GPU stopped in: " + culprit + "\n";
	else if (dg.lost && ctx.options.breadcrumbs && ctx.bufferMarker)
		text += "The GPU stopped in: no pass. A page fault does not stop the commands that make it: the driver "
			"loses the device later, so the fault may lie in a frame finished before (below).\n";
	std::string args;
	for (int i = 0; i < g_argc; i++)
		args += (i ? " " : "") + std::string(g_argv[i]);
	text += Format("Command line: %s\n", args.c_str());
	text += Format("GPU: %s, %s %s, Vulkan %u.%u.%u\n", ctx.properties.deviceName, ctx.driver.driverName,
		ctx.driver.driverInfo, VK_API_VERSION_MAJOR(api), VK_API_VERSION_MINOR(api), VK_API_VERSION_PATCH(api));
	text += Format("Options: %u frames in flight; validation %s%s%s; shader checks %s; robustness2 %s; "
		"device fault %s; binding reports %s (%llu events)\n", kFramesInFlight, ctx.debug ? "on" : "off",
		ctx.options.gpuav ? " with GPU-AV" : "", ctx.options.printf ? " with printf" : "",
		ctx.options.checks ? "on" : "off", ctx.robust ? "on" : "off", ctx.deviceFault ? "on" : "off",
		ctx.bindingReport ? "on" : "off", (unsigned long long)dg.bindingEvents);
	if (dg.faultMode)
		text += Format("-rtfault %s from tic %d\n", kFaultModes[dg.faultMode], dg.faultTic);
	text += "\n";
	if (dg.hang)
		text += Format("At the hang, %s waited %.1f s:\n%s\n", dg.hangWhat.c_str(), dg.hangSeconds, dg.hangCrumbs.c_str());
	text += (dg.hang ? "Now:\n" : "") + Breadcrumbs();
	for (const std::string &f : dg.finished)
		text += "  finished before: " + f + "\n";
	text += "\n";
	if (!dg.faultText.empty())
		text += dg.faultText + "\n";
	text += ChecksText() + "\n";
	if (ctx.debug)
	{
		text += Format("Validation: %u messages; the last %zu:\n", ctx.messages, dg.messages.size());
		for (const std::string &m : dg.messages)
			text += "  " + m + "\n";
		text += "\n";
	}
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

void PrintSlots()
{
	if (!ctx.options.breadcrumbs || !ctx.bufferMarker)
		return;
	for (uint32_t slot : SlotsBySerial())
	{
		const Slot &s = dg.slots[slot];
		const int stopped = StoppedIn(slot);
		int last = -1;
		for (uint32_t i = 0; i < s.count; i++)
			if (StateOf(slot, i) != PassState::NotBegun)
				last = (int)i;
		printf("RT crash: %s %u (%s): %s%s\n", slot == kOneShotSlot ? "one-shot" : "frame slot", slot, s.info.c_str(),
			stopped >= 0 ? "stopped in " : last >= 0 ? "last begun " : "no pass begun",
			stopped >= 0 ? PassPath(s, (uint32_t)stopped).c_str() : last >= 0 ? PassPath(s, (uint32_t)last).c_str() : "");
	}
}

VKAPI_ATTR VkBool32 VKAPI_CALL BindingMessage(VkDebugUtilsMessageSeverityFlagBitsEXT,
	VkDebugUtilsMessageTypeFlagsEXT type, const VkDebugUtilsMessengerCallbackDataEXT *data, void *)
{
	if (!(type & VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT))
		return VK_FALSE;
	for (const VkBaseInStructure *p = (const VkBaseInStructure *)data->pNext; p; p = p->pNext)
	{
		if (p->sType != VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT)
			continue;
		const VkDeviceAddressBindingCallbackDataEXT *b = (const VkDeviceAddressBindingCallbackDataEXT *)p;
		Binding e;
		e.base = b->baseAddress;
		e.size = b->size;
		e.bound = b->bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT;
		e.internal = (b->flags & VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT) != 0;
		if (data->objectCount)
		{
			e.type = data->pObjects[0].objectType;
			e.handle = data->pObjects[0].objectHandle;
		}
		if (dg.bindings.size() == kMaxBindings)
			dg.bindings.pop_front();
		dg.bindings.push_back(e);
		dg.bindingEvents++;
	}
	return VK_FALSE;
}

bool CreateMarkers()
{
	VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bi.size = (VkDeviceSize)kSlots * kMaxPasses * 8;
	bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	VmaAllocationCreateInfo ai = {};
	ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
	ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	// Device-coherent and uncached: the GPU's writes reach memory before a crash can lose them.
	if (ctx.coherentMemory)
	{
		ai.requiredFlags |= VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD;
		ai.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
	}
	VmaAllocationInfo info = {};
	if (vmaCreateBuffer(ctx.allocator, &bi, &ai, &dg.markers.buffer, &dg.markers.allocation, &info) != VK_SUCCESS)
	{
		// Without device-coherent memory the markers still help, if less surely.
		ai.requiredFlags &= ~VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD;
		ai.preferredFlags = 0;
		if (!Check(vmaCreateBuffer(ctx.allocator, &bi, &ai, &dg.markers.buffer, &dg.markers.allocation, &info),
				"vmaCreateBuffer (breadcrumbs)"))
			return false;
	}
	VkMemoryPropertyFlags flags = 0;
	vmaGetMemoryTypeProperties(ctx.allocator, info.memoryType, &flags);
	dg.coherent = (flags & VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD) != 0;
	dg.markers.size = bi.size;
	dg.marks = (uint32_t *)info.pMappedData;
	memset(dg.marks, 0, (size_t)bi.size);
	SetName(VK_OBJECT_TYPE_BUFFER, dg.markers.buffer, "diag.breadcrumbs");
	return true;
}

}

namespace rt {

PassScope::PassScope(VkCommandBuffer cmd, const char *name) : cmd(cmd), slot(-1), index(0)
{
	if (ctx.debugUtils && vkCmdBeginDebugUtilsLabelEXT)
	{
		VkDebugUtilsLabelEXT info = { VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT };
		info.pLabelName = name;
		vkCmdBeginDebugUtilsLabelEXT(cmd, &info);
		label = true;
	}
	const int found = SlotOf(cmd);
	if (found < 0)
		return;
	Slot &s = dg.slots[found];
	if (s.count == kMaxPasses)
		return;
	slot = found;
	index = s.count++;
	snprintf(s.names[index], kNameBytes, "%s", name);
	s.depths[index] = (uint8_t)std::min<uint32_t>(s.depth++, 255);
	if (dg.marks && ctx.options.breadcrumbs && ctx.bufferMarker)
		WriteMark(cmd, (uint32_t)slot, index, 0, s.serial);
}

void PassScope::End()
{
	if (!cmd)
		return;
	// After EndOneShot the command buffer is freed: writing into it would crash the driver.
	if (slot >= 0 && dg.slots[slot].cmd != cmd)
	{
		printf("RT: pass '%s' ended after its commands did\n", dg.slots[slot].names[index]);
		cmd = VK_NULL_HANDLE;
		return;
	}
	if (slot >= 0)
	{
		Slot &s = dg.slots[slot];
		s.depth--;
		if (dg.marks && ctx.options.breadcrumbs && ctx.bufferMarker)
			WriteMark(cmd, (uint32_t)slot, index, 1, s.serial);
	}
	if (label && vkCmdEndDebugUtilsLabelEXT)
		vkCmdEndDebugUtilsLabelEXT(cmd);
	cmd = VK_NULL_HANDLE;
}

bool DiagInit()
{
	if (!vkCmdWriteBufferMarker2AMD && !vkCmdWriteBufferMarkerAMD)
		ctx.bufferMarker = false;
	if (ctx.bindingReport)
	{
		VkDebugUtilsMessengerCreateInfoEXT mi = { VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT };
		mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT
			| VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
		mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT;
		mi.pfnUserCallback = BindingMessage;
		if (vkCreateDebugUtilsMessengerEXT(ctx.instance, &mi, nullptr, &dg.messenger) != VK_SUCCESS)
			ctx.bindingReport = false;
	}
	if (ctx.options.breadcrumbs && ctx.bufferMarker && !CreateMarkers())
		return false;
	if (ctx.options.checks)
	{
		if (!CreateBuffer(dg.checks, RT_CHECK_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
				| VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Gpu, "diag.checks"))
			return false;
		for (uint32_t i = 0; i < kFramesInFlight; i++)
			if (!CreateBuffer(dg.checkOut[i], RT_CHECK_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::Readback,
					"diag.checks readback"))
				return false;
	}
	dg.ready = true;
	return true;
}

void DiagShutdown()
{
	FaultDestroy();
	for (Buffer &b : dg.checkOut)
		DestroyBuffer(b);
	DestroyBuffer(dg.checks);
	if (dg.markers.buffer)
		vmaDestroyBuffer(ctx.allocator, dg.markers.buffer, dg.markers.allocation);
	if (dg.messenger)
		vkDestroyDebugUtilsMessengerEXT(ctx.instance, dg.messenger, nullptr);
	// The crash report's path outlives the device: the game asks for it afterwards.
	const std::string path = dg.lost || dg.checkStop ? dg.reportPath : std::string();
	const int mode = dg.faultMode, tic = dg.faultTic;
	dg = Diag();
	dg.reportPath = path;
	dg.lost = !path.empty();
	dg.faultMode = mode;
	dg.faultTic = tic;
}

void SetName(VkObjectType type, uint64_t handle, const char *name)
{
	if (!ctx.debugUtils || !vkSetDebugUtilsObjectNameEXT || !handle || !name)
		return;
	VkDebugUtilsObjectNameInfoEXT info = { VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT };
	info.objectType = type;
	info.objectHandle = handle;
	info.pObjectName = name;
	vkSetDebugUtilsObjectNameEXT(ctx.device, &info);
}

void RegisterBuffer(const Buffer &b, const char *name)
{
	SetName(VK_OBJECT_TYPE_BUFFER, b.buffer, name);
	Named n;
	n.base = b.address;
	n.size = b.size;
	n.name = name ? name : "?";
	dg.byHandle[(uint64_t)b.buffer] = n;
	if (b.address)
		dg.buffers[b.address] = n;
}

void UnregisterBuffer(const Buffer &b)
{
	auto it = dg.buffers.find(b.address);
	if (it != dg.buffers.end())
	{
		if (dg.freed.size() == kMaxFreed)
			dg.freed.pop_front();
		dg.freed.push_back(it->second);
		dg.buffers.erase(it);
	}
	dg.byHandle.erase((uint64_t)b.buffer);
}

void RegisterImage(VkImage image, const char *name)
{
	SetName(VK_OBJECT_TYPE_IMAGE, image, name);
	Named n;
	n.name = name ? name : "?";
	dg.byHandle[(uint64_t)image] = n;
}

void UnregisterImage(VkImage image)
{
	dg.byHandle.erase((uint64_t)image);
}

const VkSpecializationInfo *DiagSpecialization(const char *name)
{
	uint32_t id = 0;
	while (id < dg.shaders.size() && dg.shaders[id] != name)
		id++;
	if (id == dg.shaders.size())
		dg.shaders.push_back(name);
	Spec &s = dg.specs.emplace_back();
	s.data[0] = ctx.options.checks && dg.checks.address ? 1 : 0;
	s.data[1] = (uint32_t)dg.checks.address;
	s.data[2] = (uint32_t)(dg.checks.address >> 32);
	s.data[3] = id;
	s.data[RT_SPEC_SOFT] = SoftTrace() ? 1 : 0;
	for (uint32_t i = 0; i < 5; i++)
		s.entries[i] = { i, i * 4, 4 };
	s.info.mapEntryCount = 5;
	s.info.pMapEntries = s.entries;
	s.info.dataSize = sizeof(s.data);
	s.info.pData = s.data;
	return &s.info;
}

void DiagCommandsBegin(VkCommandBuffer cmd, uint32_t slot, UploadRing *upload)
{
	if (slot >= kSlots)
		return;
	Slot &s = dg.slots[slot];
	s.cmd = cmd;
	s.serial = ++dg.serial;
	s.count = s.depth = 0;
	s.info = slot == kOneShotSlot ? "a one-shot command buffer" : "a frame";
	s.limits = 0;
	s.checksCopied = false;
	if (slot == kOneShotSlot || !ctx.options.checks || !upload || !dg.checks.buffer)
		return;
	const GpuLimits none = {};
	s.limits = upload->Push(&none, sizeof(none));
	const GpuCheckHeader header = { 0, s.serial, s.limits };
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
	vkCmdUpdateBuffer(cmd, dg.checks.buffer, 0, sizeof(header), &header);
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

void DiagCommandsEnd(VkCommandBuffer cmd, UploadRing *upload, const GpuLimits *limits)
{
	const int slot = SlotOf(cmd);
	if (slot < 0)
		return;
	Slot &s = dg.slots[slot];
	s.cmd = VK_NULL_HANDLE;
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

	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
	const VkBufferCopy copy = { 0, 0, RT_CHECK_BYTES };
	vkCmdCopyBuffer(cmd, dg.checks.buffer, dg.checkOut[slot].buffer, 1, &copy);
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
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

void DiagSubmitted(uint32_t slot, VkFence fence)
{
	if (slot >= kSlots)
		return;
	Slot &s = dg.slots[slot];
	s.fence = fence;
	s.pending = fence != VK_NULL_HANDLE;
	s.submitted = Clock::now();
}

bool WaitFence(VkFence fence, uint32_t slot, const char *what)
{
	if (ctx.lost)
		return false;
	Slot *s = slot < kSlots && dg.slots[slot].pending && dg.slots[slot].fence == fence ? &dg.slots[slot] : nullptr;
	const Clock::time_point start = s ? s->submitted : Clock::now();
	bool hung = false;
	for (;;)
	{
		const double waited = Seconds(start);
		const double limit = hung ? kGiveUpSeconds : kHangSeconds;
		const uint64_t timeout = waited >= limit ? 0 : (uint64_t)((limit - waited) * 1e9);
		const VkResult r = vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, timeout);
		if (r == VK_SUCCESS)
		{
			if (s)
			{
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
		if (r != VK_TIMEOUT)
			return Check(r, "vkWaitForFences");
		if (!hung)
		{
			// The breadcrumbs as the GPU sits there, before the driver resets it.
			hung = true;
			dg.hang = true;
			dg.hangWhat = what;
			dg.hangSeconds = Seconds(start);
			dg.hangCrumbs = Breadcrumbs();
			const std::string culprit = Culprit();
			WriteReport(Format("GPU hang: %s not done %.1f s after its submit", what, dg.hangSeconds).c_str());
			printf("RT crash: GPU hang: %s not done after %.1f s%s%s; report %s\n", what, dg.hangSeconds,
				culprit.empty() ? "" : ", stuck in ", culprit.c_str(), dg.reportPath.c_str());
			PrintSlots();
			fflush(stdout);
			continue;
		}
		// The driver never reset the GPU: give up on it.
		ctx.lost = true;
		dg.lost = true;
		WriteReport(Format("GPU hang: %s not done after %.0f s, and the device was never reset", what,
			Seconds(start)).c_str());
		printf("RT crash: the GPU did not come back; report %s\n", dg.reportPath.c_str());
		fflush(stdout);
		return false;
	}
}

bool WaitIdle(const char *what)
{
	for (uint32_t i = 0; i < kSlots; i++)
		if (dg.slots[i].pending && !WaitFence(dg.slots[i].fence, i, what))
			return false;
	return !ctx.lost && Check(vkDeviceWaitIdle(ctx.device), what);
}

bool DiagChecks()
{
	return ctx.options.checks && dg.checks.buffer;
}

void DiagCollectChecks(uint32_t slot)
{
	if (slot >= kFramesInFlight || !dg.slots[slot].checksCopied)
		return;
	Slot &s = dg.slots[slot];
	s.checksCopied = false;
	Buffer &out = dg.checkOut[slot];
	vmaInvalidateAllocation(ctx.allocator, out.allocation, 0, VK_WHOLE_SIZE);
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
	ctx.lost = true;
	if (dg.lost)
		return;
	dg.lost = true;
	dg.lostWhat = what;
	if (dg.stamp.empty())
		dg.stamp = Now("%Y%m%d-%H%M%S");
	dg.faultText = GatherFault();
	const std::string culprit = Culprit();
	WriteReport(Format("%sthe device was lost (%s returned VK_ERROR_DEVICE_LOST)", dg.hang ? "after a hang, " : "",
		what).c_str());
	printf("RT crash: the device was lost in %s%s%s\n", what, culprit.empty() ? "" : "; the GPU stopped in ",
		culprit.c_str());
	PrintSlots();
	if (culprit.empty() && !dg.finished.empty())
		printf("RT crash: no pass was running; the GPU finished last %s: a page fault shows only after the commands "
			"that made it\n", dg.finished.front().c_str());
	printf("%s", dg.faultText.c_str());
	printf("RT crash: report %s\n", dg.reportPath.c_str());
	fflush(stdout);
}

void DiagMessage(const char *text)
{
	if (dg.messages.size() == kMaxMessages)
		dg.messages.pop_front();
	std::string m = text ? text : "";
	if (m.size() > 1000)
		m = m.substr(0, 1000) + "...";
	dg.messages.push_back(m);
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
				ctx.options.checks = true;
			return true;
		}
	return false;
}

bool CreateDedicated(Buffer &b, VkDeviceSize size, const char *name)
{
	VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bi.size = size;
	bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	VmaAllocationCreateInfo ai = {};
	ai.usage = VMA_MEMORY_USAGE_AUTO;
	ai.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	if (!Check(vmaCreateBuffer(ctx.allocator, &bi, &ai, &b.buffer, &b.allocation, nullptr), "vmaCreateBuffer"))
		return false;
	VkBufferDeviceAddressInfo address = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	address.buffer = b.buffer;
	b.address = vkGetBufferDeviceAddress(ctx.device, &address);
	b.size = size;
	if (name)
		RegisterBuffer(b, name);
	return true;
}

bool FaultCreate()
{
	if (!dg.faultMode)
		return true;
	dg.faultPipeline = CreateComputePipeline(RT_SPIRV(fault_cs));
	// Memory of their own: the guard lands after fault.oob, and once it is freed a read there
	// reaches no memory. Not in the registry: the report names fault.oob.
	return dg.faultPipeline && CreateDedicated(dg.faultOob, 64 << 10, "fault.oob")
		&& CreateDedicated(dg.faultGuard, 1 << 20, nullptr)
		&& CreateBuffer(dg.faultResult, 4 << 10, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			Memory::Gpu, "fault.result");
}

void FaultDestroy()
{
	if (dg.faultPipeline)
		vkDestroyPipeline(ctx.device, dg.faultPipeline, nullptr);
	dg.faultPipeline = VK_NULL_HANDLE;
	DestroyBuffer(dg.faultOob);
	DestroyBuffer(dg.faultGuard);
	DestroyBuffer(dg.faultResult);
}

void FaultRecord(VkCommandBuffer cmd, int32_t gametic)
{
	if (!dg.faultMode || dg.faultDone || !dg.faultPipeline || gametic < dg.faultTic)
		return;
	dg.faultDone = true;
	FaultPush push = {};
	push.mode = (uint32_t)dg.faultMode;
	push.result = dg.faultResult.address;
	push.address = dg.faultOob.address;
	if (dg.faultMode == RT_FAULT_OOB)
	{
		push.address = dg.faultGuard.address > dg.faultOob.address ? dg.faultGuard.address
			: dg.faultOob.address + dg.faultOob.size;
		DestroyBuffer(dg.faultGuard);
	}
	else if (dg.faultMode == RT_FAULT_ADDR)
		push.address = dg.faultOob.address & 0xffffffffull;
	push.index = 1000;
	push.count = (uint32_t)(dg.faultOob.size / 4);
	if (dg.faultMode == RT_FAULT_CHECK)
		push.count = 16;
	printf("RT fault: -rtfault %s at tic %d: reads from 0x%llx, %s\n", kFaultModes[dg.faultMode], gametic,
		(unsigned long long)push.address, MapAddress(push.address).c_str());
	fflush(stdout);

	const std::string name = std::string("fault.") + kFaultModes[dg.faultMode];
	const int slot = SlotOf(cmd);
	dg.faultSerial = slot >= 0 ? dg.slots[slot].serial : 0;
	PassScope pass(cmd, name.c_str());
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
	vkCmdFillBuffer(cmd, dg.faultResult.buffer, 0, VK_WHOLE_SIZE, 0);
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dg.faultPipeline);
	Push(cmd, push);
	vkCmdDispatch(cmd, 1, 1, 1);
	GlobalBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

void DiagReport()
{
	if (!ctx.options.checks)
		return;
	// The last frames' failures: a demo that quits right after the bad frame still reports it.
	if (WaitIdle("RT_Shutdown"))
		for (uint32_t slot : SlotsBySerial())
			DiagCollectChecks(slot);
	printf("RT checks: %llu shader check failures at %zu sites\n", (unsigned long long)dg.checkFailures, dg.sites.size());
	fflush(stdout);
}

}
