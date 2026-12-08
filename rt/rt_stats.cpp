// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

#include "rt_stats.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace rt {

namespace {

constexpr uint32_t kMaxMarks = 16;

struct Series
{
	std::string name;
	std::vector<double> ms;
};

struct Stats
{
	bool enabled = false;
	VkQueryPool queries = VK_NULL_HANDLE;
	const char *labels[kFramesInFlight][kMaxMarks] = {};
	uint32_t marks[kFramesInFlight] = {};
	std::vector<Series> series;	// in the order passes first appear
};

Stats st;

std::vector<double> &SeriesOf(const char *name)
{
	for (Series &s : st.series)
		if (s.name == name)
			return s.ms;
	st.series.push_back({ name, {} });
	return st.series.back().ms;
}

void Collect(uint32_t frame)
{
	const uint32_t n = st.marks[frame];
	st.marks[frame] = 0;
	if (n < 2)
		return;
	uint64_t t[kMaxMarks];
	if (vkGetQueryPoolResults(ctx.device, st.queries, frame * kMaxMarks, n, sizeof(t), t, sizeof(uint64_t),
			VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
		return;
	const double period = ctx.properties.limits.timestampPeriod / 1e6;
	for (uint32_t i = 1; i < n; i++)
		SeriesOf(st.labels[frame][i]).push_back((t[i] - t[i - 1]) * period);
	SeriesOf("gpu frame").push_back((t[n - 1] - t[0]) * period);
}

}

bool StatsCreate(bool enabled)
{
	st.enabled = enabled;
	if (!enabled)
		return true;
	VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
	qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
	qi.queryCount = kMaxMarks * kFramesInFlight;
	return Check(vkCreateQueryPool(ctx.device, &qi, nullptr, &st.queries), "vkCreateQueryPool");
}

void StatsDestroy()
{
	if (st.queries)
		vkDestroyQueryPool(ctx.device, st.queries, nullptr);
	st = Stats();
}

void StatsBeginFrame(VkCommandBuffer cmd, uint32_t frame)
{
	if (!st.enabled)
		return;
	Collect(frame);
	vkCmdResetQueryPool(cmd, st.queries, frame * kMaxMarks, kMaxMarks);
	StatsMark(cmd, frame, "start");
}

void StatsMark(VkCommandBuffer cmd, uint32_t frame, const char *pass)
{
	if (!st.enabled || st.marks[frame] == kMaxMarks)
		return;
	const uint32_t i = st.marks[frame]++;
	st.labels[frame][i] = pass;
	vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, st.queries, frame * kMaxMarks + i);
}

void StatsCpu(const char *what, double ms)
{
	if (st.enabled)
		SeriesOf(what).push_back(ms);
}

void StatsReport()
{
	if (!st.enabled || !ctx.device)
		return;
	vkDeviceWaitIdle(ctx.device);
	for (uint32_t f = 0; f < kFramesInFlight; f++)
		Collect(f);
	printf("RT stats: %-18s %7s %9s %9s %9s %9s\n", "pass", "frames", "median", "p95", "mean", "max");
	for (Series &s : st.series)
	{
		if (s.ms.empty())
			continue;
		std::vector<double> v = s.ms;
		std::sort(v.begin(), v.end());
		double sum = 0;
		for (double x : v)
			sum += x;
		const size_t p95 = std::min(v.size() - 1, (size_t)(v.size() * 0.95));
		printf("RT stats: %-18s %7zu %6.3f ms %6.3f ms %6.3f ms %6.3f ms\n", s.name.c_str(), v.size(),
			v[v.size() / 2], v[p95], sum / v.size(), v.back());
	}
	fflush(stdout);
}

}
