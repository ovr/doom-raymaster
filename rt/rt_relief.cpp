// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Relief (rt_relief.h): DOOM has no height maps, so the heights are a filter of the texture's grey
// fitted to what a neural network (DeepBump) reads into these textures. relief.txt scales the depth.

#include "rt_relief.h"

#include "relief_txt.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace rt {

namespace {

// The filter (tools/wad/relief.py fit prints it): least squares per texel against DeepBump's heights
// of DOOM's and DOOM II's 886 textures and flats with relief. Per sigma, the weights of the grey's
// blur and of its slopes along x and y (y down: the artists lit from above, bright rims stand).
constexpr double kSigmas[] = { 0.5, 1, 2, 4, 8 };
constexpr double kWeights[][3] = {
	{ 0.592906, 0.054651, -0.243797 },
	{ 4.635081, -0.452255, 1.323734 },
	{ 2.205158, -0.198738, -3.972928 },
	{ 3.552141, -1.661845, 3.553941 },
	{ -9.449984, -2.501761, -28.544738 },
};
constexpr int kBands = sizeof(kSigmas) / sizeof(kSigmas[0]);
// Waves wider than this were the network's normals integrated, not shape: rolling ground.
constexpr double kHighpass = 8;
constexpr float kLow = 0.02f, kHigh = 0.98f;	// the percentiles that span the depth
// Spans under this, a quarter of them, are not stretched: plain textures stay shallow.
constexpr float kMinSpan = 0.8f;

struct Rule
{
	bool flat = false;
	std::string name;	// without the *
	bool prefix = false;
	float scale = 1.0f;
};

const char *reliefFile = nullptr;
const char *reliefDir = nullptr;

std::string Upper(std::string s)
{
	for (char &c : s)
		c = (char)toupper((unsigned char)c);
	return s;
}

std::vector<Rule> Parse(const std::string &text, const char *source)
{
	std::vector<Rule> rules;
	size_t pos = 0;
	int line = 0;
	while (pos < text.size())
	{
		size_t next = text.find('\n', pos);
		if (next == std::string::npos)
			next = text.size();
		std::string s = text.substr(pos, next - pos);
		pos = next + 1;
		line++;
		const size_t hash = s.find('#');
		if (hash != std::string::npos)
			s.resize(hash);
		char kind[16], name[16];
		float scale = 0;
		char extra = 0;
		const int n = sscanf(s.c_str(), "%15s %15s %f %c", kind, name, &scale, &extra);
		if (n <= 0)
			continue;
		const std::string k = Upper(kind);
		if (n != 3 || (k != "WALL" && k != "FLAT") || scale < 0)
		{
			printf("RT relief: %s:%d: not 'wall|flat <name>[*] <scale>': %s\n", source, line, s.c_str());
			continue;
		}
		Rule r;
		r.flat = k == "FLAT";
		r.name = Upper(name);
		if (!r.name.empty() && r.name.back() == '*')
		{
			r.prefix = true;
			r.name.pop_back();
		}
		r.scale = scale;
		rules.push_back(r);
	}
	return rules;
}

// An exact name before a prefix, a longer prefix first; 1 when nothing rules the name.
float ScaleOf(const std::vector<Rule> &rules, bool flat, const char *lump)
{
	const std::string name = Upper(std::string(lump, strnlen(lump, 8)));
	int best = -1;
	size_t bestScore = 0;
	for (size_t i = 0; i < rules.size(); i++)
	{
		const Rule &r = rules[i];
		if (r.flat != flat || (r.prefix ? name.compare(0, r.name.size(), r.name) != 0 : name != r.name))
			continue;
		const size_t score = (r.prefix ? 0 : 1000) + r.name.size() + 1;
		if (score > bestScore)
		{
			bestScore = score;
			best = (int)i;
		}
	}
	return best >= 0 ? rules[best].scale : 1.0f;
}

using Complex = std::complex<double>;

// In-place radix-2 FFT of n values (a power of two) spaced `stride` apart; numpy's sign convention.
void Fft(Complex *a, uint32_t n, uint32_t stride, bool inverse)
{
	for (uint32_t i = 1, j = 0; i < n; i++)
	{
		uint32_t bit = n >> 1;
		for (; j & bit; bit >>= 1)
			j ^= bit;
		j ^= bit;
		if (i < j)
			std::swap(a[i * stride], a[j * stride]);
	}
	for (uint32_t len = 2; len <= n; len <<= 1)
	{
		const double angle = 2.0 * 3.14159265358979323846 / len * (inverse ? 1 : -1);
		const Complex step(cos(angle), sin(angle));
		for (uint32_t i = 0; i < n; i += len)
		{
			Complex w(1, 0);
			for (uint32_t k = 0; k < len / 2; k++, w *= step)
			{
				Complex &x = a[(i + k) * stride], &y = a[(i + k + len / 2) * stride];
				const Complex t = y * w;
				y = x - t;
				x += t;
			}
		}
	}
	if (inverse)
		for (uint32_t i = 0; i < n; i++)
			a[i * stride] /= (double)n;
}

void Fft2(std::vector<Complex> &a, uint32_t w, uint32_t h, bool inverse)
{
	for (uint32_t y = 0; y < h; y++)
		Fft(a.data() + (size_t)y * w, w, 1, inverse);
	for (uint32_t x = 0; x < w; x++)
		Fft(a.data() + x, h, w, inverse);
}

// numpy's fftfreq: cycles per texel of bin k of n.
double Freq(uint32_t k, uint32_t n)
{
	return (k < (n + 1) / 2 ? (double)k : (double)k - n) / n;
}

// The filter in frequency, for one size: sizes repeat, so it is made once per size.
struct Filter
{
	uint32_t w = 0, h = 0;
	std::vector<Complex> f;
};

Filter MakeFilter(uint32_t w, uint32_t h)
{
	// A Gaussian of the frequency is one along u times one along v; the last band is the high-pass.
	constexpr double kPi = 3.14159265358979323846;
	std::vector<double> gu((size_t)(kBands + 1) * w), gv((size_t)(kBands + 1) * h);
	for (int k = 0; k <= kBands; k++)
	{
		const double s = k < kBands ? kSigmas[k] : kHighpass, c = -2.0 * kPi * kPi * s * s;
		for (uint32_t x = 0; x < w; x++)
			gu[(size_t)k * w + x] = exp(c * Freq(x, w) * Freq(x, w));
		for (uint32_t y = 0; y < h; y++)
			gv[(size_t)k * h + y] = exp(c * Freq(y, h) * Freq(y, h));
	}
	Filter out{ w, h, std::vector<Complex>((size_t)w * h) };
	for (uint32_t y = 0; y < h; y++)
		for (uint32_t x = 0; x < w; x++)
		{
			const double u = Freq(x, w), v = Freq(y, h);
			Complex f(0, 0);
			for (int k = 0; k < kBands; k++)
				f += gu[(size_t)k * w + x] * gv[(size_t)k * h + y]
					* Complex(kWeights[k][0], 2.0 * kPi * (kWeights[k][1] * u + kWeights[k][2] * v));
			out.f[(size_t)y * w + x] = f * (1.0 - gu[(size_t)kBands * w + x] * gv[(size_t)kBands * h + y]);
		}
	return out;
}

// The filter of the grey, wrapping as the texture tiles (both sides are powers of two). Then the
// span between the percentiles stretched over the depth from the top down.
void Heights(const uint8_t *indices, const Filter &filter, const float grey[256], ReliefImage &out)
{
	const uint32_t w = filter.w, h = filter.h;
	const size_t n = (size_t)w * h;
	std::vector<Complex> a(n);
	double mean = 0;
	for (size_t i = 0; i < n; i++)
		mean += grey[indices[i]];
	mean /= (double)n;
	for (size_t i = 0; i < n; i++)
		a[i] = grey[indices[i]] - mean;
	Fft2(a, w, h, false);
	for (size_t i = 0; i < n; i++)
		a[i] *= filter.f[i];
	Fft2(a, w, h, true);
	std::vector<float> z(n);
	for (size_t i = 0; i < n; i++)
		z[i] = (float)a[i].real();
	std::vector<float> order = z;
	const size_t iLo = (size_t)(kLow * (n - 1)), iHi = (size_t)(kHigh * (n - 1));
	std::nth_element(order.begin(), order.begin() + iHi, order.end());
	const float hi = order[iHi];
	std::nth_element(order.begin(), order.begin() + iLo, order.begin() + iHi);
	const float lo = order[iLo];
	const float span = std::max(hi - lo, kMinSpan);
	out.width = w;
	out.height = h;
	out.heights.resize(n);
	for (size_t i = 0; i < n; i++)
		out.heights[i] = (uint8_t)std::lround(std::clamp(1.0f - (hi - z[i]) / span, 0.0f, 1.0f) * 255.0f);
}

// The median height: cavities darken below it, so a relief that sinks half the surface does not
// darken the whole wall.
float Rest(const ReliefImage &image)
{
	std::vector<uint8_t> h = image.heights;
	if (h.empty())
		return 1.0f;
	std::nth_element(h.begin(), h.begin() + h.size() / 2, h.end());
	return h[h.size() / 2] / 255.0f;
}

// <reliefDir>/<kind>_<NAME>.pgm (binary P5, 8-bit) over the built image when its size matches.
bool ReadOverride(const char *kind, const char *lump, ReliefImage &image)
{
	const std::string name = Upper(std::string(lump, strnlen(lump, 8)));
	const std::string path = std::string(reliefDir) + "/" + kind + "_" + name + ".pgm";
	FILE *f = fopen(path.c_str(), "rb");
	if (!f)
		return false;
	unsigned w = 0, h = 0, maxval = 0;
	const bool header = fscanf(f, "P5 %u %u %u", &w, &h, &maxval) == 3 && fgetc(f) != EOF;
	std::vector<uint8_t> pixels((size_t)w * h);
	const bool ok = header && w == image.width && h == image.height && maxval == 255 &&
		fread(pixels.data(), 1, pixels.size(), f) == pixels.size();
	fclose(f);
	if (!ok)
	{
		printf("RT relief: %s is not a %ux%u 8-bit PGM\n", path.c_str(), image.width, image.height);
		return false;
	}
	image.heights.swap(pixels);
	return true;
}

}

void ReliefSetFile(const char *file)
{
	reliefFile = file;
}

void ReliefSetDir(const char *dir)
{
	reliefDir = dir;
}

void ReliefBuild(const rt_resources_t &r, std::vector<ReliefImage> &images, std::vector<float> &scales)
{
	std::string text;
	const char *source = "relief.txt";
	if (reliefFile)
	{
		FILE *f = fopen(reliefFile, "rb");
		if (f)
		{
			char buf[4096];
			size_t n;
			while ((n = fread(buf, 1, sizeof(buf), f)) > 0)
				text.append(buf, n);
			fclose(f);
			source = reliefFile;
		}
		else
			printf("RT relief: can't read %s; the built-in table instead\n", reliefFile);
	}
	if (text.empty())
		text = g_relief_txt;
	const std::vector<Rule> rules = Parse(text, source);

	// The grey DeepBump reads: the mean of the colour's channels.
	float grey[256] = {};
	for (int i = 0; r.playpal && i < 256; i++)
		grey[i] = (r.playpal[i * 3] + r.playpal[i * 3 + 1] + r.playpal[i * 3 + 2]) / (3.0f * 255.0f);

	const auto start = std::chrono::steady_clock::now();
	const size_t count = (size_t)r.numtextures + r.numflats;
	images.assign(count, ReliefImage());
	scales.assign(count, 0.0f);
	struct Job { const uint8_t *indices; const Filter *filter; };
	std::vector<Job> jobs(count, Job{ nullptr, nullptr });
	std::vector<Filter> filters;
	auto filterFor = [&](uint32_t w, uint32_t h) {
		for (const Filter &f : filters)
			if (f.w == w && f.h == h)
				return &f - filters.data();
		filters.push_back(MakeFilter(w, h));
		return (ptrdiff_t)filters.size() - 1;
	};
	std::vector<ptrdiff_t> which(count, -1);
	uint32_t flat = 0, read = 0;
	for (size_t m = 0; m < count; m++)
	{
		const bool isFlat = m >= (size_t)r.numtextures;
		const char *name = isFlat ? (r.flatnames ? r.flatnames[m - r.numtextures] : nullptr)
			: (r.texturenames ? r.texturenames[m] : nullptr);
		scales[m] = name ? ScaleOf(rules, isFlat, name) : 1.0f;
		flat += scales[m] == 0;
		const rt_texture_t *t = isFlat ? nullptr : &r.textures[m];
		images[m].width = isFlat ? 64 : (uint32_t)t->widthmask + 1;
		images[m].height = isFlat ? 64 : 128;
		if (reliefDir && name && ReadOverride(isFlat ? "flat" : "wall", name, images[m]))
		{
			read++;
			continue;
		}
		jobs[m].indices = isFlat ? r.flats + (m - r.numtextures) * 4096 : t->columns;
		which[m] = filterFor(images[m].width, images[m].height);
	}
	for (size_t m = 0; m < count; m++)
		jobs[m].filter = which[m] >= 0 ? &filters[which[m]] : nullptr;
	// About a second of FFTs on one core for DOOM II: spread over the cores.
	std::atomic<size_t> next{ 0 };
	std::vector<std::thread> threads(std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
	for (std::thread &thread : threads)
		thread = std::thread([&] {
			for (size_t m; (m = next++) < count;)
				if (jobs[m].filter)
					Heights(jobs[m].indices, *jobs[m].filter, grey, images[m]);
		});
	for (std::thread &thread : threads)
		thread.join();
	for (ReliefImage &image : images)
		image.rest = Rest(image);
	const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	printf("RT relief: %zu rules, %u of %zu textures and flats stay flat, built in %.0f ms\n", rules.size(), flat,
		images.size(), ms);
	if (reliefDir)
		printf("RT relief: %u height maps read from %s\n", read, reliefDir);
	fflush(stdout);
}

}
