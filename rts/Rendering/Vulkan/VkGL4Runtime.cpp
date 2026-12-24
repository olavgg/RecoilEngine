/*-------------------------------------------------------------------------
 *
 * VkGL4Runtime.cpp
 *    GLSL 4.x / compatibility-shader rewriter, SPIR-V compiler, and
 *    Vulkan 1.4 draw executor for Lua widgets and gadgets.
 *
 * File layout (top to bottom):
 *    1. Minimal pure-C libshaderc ABI declarations (loaded via dlopen)
 *    2. Small text, integer-expression, and GLSL type helpers
 *    3. RewritePreprocessedStage: turns OpenGL GLSL into Vulkan GLSL
 *    4. GL-to-Vulkan enum translation helpers (topology, blend, depth,
 *       stencil, vertex attribute formats)
 *    5. Init / Destroy / BeginFrame / NotifyBufferDeleted
 *    6. PreprocessGLSL / CompileGLSLToSpv (with disk cache) / LinkProgram
 *    7. Uniform reflection & updates (GetActiveUniform*, SetUniform*,
 *       SetCompatState)
 *    8. Per-frame ring buffer & persistent static buffer management
 *    9. QueueDraw (state snapshot), GetOrCreatePipeline, and RecordDraw
 *
 * Coordinate-space note:
 *    Screen-space draws use a negative-height Vulkan viewport so OpenGL's
 *    Y-up NDC and triangle winding work unchanged, and a 4-byte fragment
 *    push constant (_vk_fragCoordFlipH) flips gl_FragCoord.y to match
 *    OpenGL's bottom-left origin.  Offscreen FBO draws use a positive-
 *    height viewport, flip culling frontFace, and set flip height to 0.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 *-------------------------------------------------------------------------
 */

#ifndef HEADLESS

#include "VkGL4Runtime.h"
#include "Rendering/GlobalRendering.h"
#include <atomic>
#include <cstdio>
#include "System/Log/ILog.h"
#include "System/Matrix44f.h"
#include "System/FileSystem/DataDirsAccess.h"
#include "System/FileSystem/FileQueryFlags.h"
#include "System/FileSystem/FileSystem.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifndef _WIN32
#include <dlfcn.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

namespace RecoilVk {

namespace {

// Minimal pure-C shaderc ABI declarations (loaded dynamically via dlopen; zero build-time link dep!)
using shaderc_compiler_t = void*;
using shaderc_compile_options_t = void*;
using shaderc_compilation_result_t = void*;

constexpr int SHADERC_KIND_VERTEX   = 0;
constexpr int SHADERC_KIND_FRAGMENT = 1;
constexpr int SHADERC_KIND_COMPUTE  = 2;
constexpr int SHADERC_KIND_GEOMETRY = 3;

constexpr int SHADERC_TARGET_VULKAN = 0;
constexpr uint32_t SHADERC_ENV_VULKAN_1_3 = (1u << 22) | (3u << 12);
constexpr int SHADERC_OPT_PERFORMANCE = 2;
constexpr int SHADERC_STATUS_SUCCESS = 0;

struct ShadercFuncs {
	shaderc_compiler_t (*compiler_initialize)() = nullptr;
	void (*compiler_release)(shaderc_compiler_t) = nullptr;
	shaderc_compile_options_t (*compile_options_initialize)() = nullptr;
	void (*compile_options_release)(shaderc_compile_options_t) = nullptr;
	void (*compile_options_set_optimization_level)(shaderc_compile_options_t, int) = nullptr;
	void (*compile_options_set_target_env)(shaderc_compile_options_t, int, uint32_t) = nullptr;
	void (*compile_options_set_auto_map_locations)(shaderc_compile_options_t, bool) = nullptr;
	void (*compile_options_set_vulkan_rules_relaxed)(shaderc_compile_options_t, bool) = nullptr;
	shaderc_compilation_result_t (*compile_into_spv)(
		shaderc_compiler_t, const char*, size_t, int, const char*, const char*, shaderc_compile_options_t) = nullptr;
	shaderc_compilation_result_t (*compile_into_preprocessed_text)(
		shaderc_compiler_t, const char*, size_t, int, const char*, const char*, shaderc_compile_options_t) = nullptr;
	void (*result_release)(shaderc_compilation_result_t) = nullptr;
	size_t (*result_get_length)(shaderc_compilation_result_t) = nullptr;
	int (*result_get_compilation_status)(shaderc_compilation_result_t) = nullptr;
	const char* (*result_get_bytes)(shaderc_compilation_result_t) = nullptr;
	const char* (*result_get_error_message)(shaderc_compilation_result_t) = nullptr;
};

ShadercFuncs gSc;

static uint64_t Fnv1a64(const void* data, size_t len, uint64_t seed = 14695981039346656037ull)
{
	const auto* p = static_cast<const uint8_t*>(data);
	uint64_t h = seed;
	for (size_t i = 0; i < len; ++i) {
		h ^= p[i];
		h *= 1099511628211ull;
	}
	return h;
}

static std::string Hex64(uint64_t v)
{
	static constexpr char kHex[] = "0123456789abcdef";
	std::string s(16, '0');
	for (int i = 15; i >= 0; --i) {
		s[static_cast<size_t>(i)] = kHex[v & 0xFu];
		v >>= 4u;
	}
	return s;
}

static bool IsIdentStart(char c) { return std::isalpha(static_cast<unsigned char>(c)) || c == '_'; }
static bool IsIdentChar(char c)  { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

static std::string Trim(const std::string& s)
{
	size_t a = 0;
	while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
	size_t b = s.size();
	while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
	return s.substr(a, b - a);
}

// Simple recursive-descent integer expression evaluator for GLSL array bounds (e.g. "24 * 3", "(16 + 4) / 2")
struct IntExprParser {
	const std::string& s;
	size_t p = 0;
	void SkipWs() { while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p; }
	int64_t ParseExpr() {
		int64_t v = ParseTerm();
		while (true) {
			SkipWs();
			if (p < s.size() && s[p] == '+') { ++p; v += ParseTerm(); }
			else if (p < s.size() && s[p] == '-') { ++p; v -= ParseTerm(); }
			else break;
		}
		return v;
	}
	int64_t ParseTerm() {
		int64_t v = ParseFactor();
		while (true) {
			SkipWs();
			if (p < s.size() && s[p] == '*') { ++p; v *= ParseFactor(); }
			else if (p < s.size() && s[p] == '/') { ++p; int64_t d = ParseFactor(); v = (d != 0) ? (v / d) : 0; }
			else break;
		}
		return v;
	}
	int64_t ParseFactor() {
		SkipWs();
		if (p < s.size() && s[p] == '-') { ++p; return -ParseFactor(); }
		if (p < s.size() && s[p] == '+') { ++p; return ParseFactor(); }
		if (p < s.size() && s[p] == '(') {
			++p;
			int64_t v = ParseExpr();
			SkipWs();
			if (p < s.size() && s[p] == ')') ++p;
			return v;
		}
		int64_t v = 0;
		bool any = false;
		if (p + 1 < s.size() && s[p] == '0' && (s[p + 1] == 'x' || s[p + 1] == 'X')) {
			p += 2;
			while (p < s.size() && std::isxdigit(static_cast<unsigned char>(s[p]))) {
				char c = s[p++];
				int d = (c >= '0' && c <= '9') ? (c - '0') : ((c >= 'a' && c <= 'f') ? (10 + c - 'a') : (10 + c - 'A'));
				v = (v << 4) | d;
				any = true;
			}
		} else {
			while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
				v = v * 10 + (s[p++] - '0');
				any = true;
			}
		}
		// Skip integer suffix u/U
		while (p < s.size() && (s[p] == 'u' || s[p] == 'U')) ++p;
		return any ? v : 0;
	}
};

static int64_t EvalIntExpr(const std::string& expr)
{
	IntExprParser ep{ expr, 0 };
	return ep.ParseExpr();
}

struct GlslTypeInfo {
	bool valid = false;
	uint8_t baseType = 0; // 0=float, 1=int, 2=uint, 3=bool
	uint8_t rows = 1;
	uint8_t cols = 1;
	uint32_t align = 4;
	uint32_t size = 4;
	uint32_t arrayStride = 16;
	uint32_t locationSlots = 1;
};

static GlslTypeInfo ClassifyGlslType(const std::string& t)
{
	if (t == "float") return { true, 0, 1, 1,  4,  4, 16, 1 };
	if (t == "int")   return { true, 1, 1, 1,  4,  4, 16, 1 };
	if (t == "uint")  return { true, 2, 1, 1,  4,  4, 16, 1 };
	if (t == "bool")  return { true, 3, 1, 1,  4,  4, 16, 1 };
	if (t == "vec2")  return { true, 0, 2, 1,  8,  8, 16, 1 };
	if (t == "ivec2") return { true, 1, 2, 1,  8,  8, 16, 1 };
	if (t == "uvec2") return { true, 2, 2, 1,  8,  8, 16, 1 };
	if (t == "bvec2") return { true, 3, 2, 1,  8,  8, 16, 1 };
	if (t == "vec3")  return { true, 0, 3, 1, 16, 12, 16, 1 };
	if (t == "ivec3") return { true, 1, 3, 1, 16, 12, 16, 1 };
	if (t == "uvec3") return { true, 2, 3, 1, 16, 12, 16, 1 };
	if (t == "bvec3") return { true, 3, 3, 1, 16, 12, 16, 1 };
	if (t == "vec4")  return { true, 0, 4, 1, 16, 16, 16, 1 };
	if (t == "ivec4") return { true, 1, 4, 1, 16, 16, 16, 1 };
	if (t == "uvec4") return { true, 2, 4, 1, 16, 16, 16, 1 };
	if (t == "bvec4") return { true, 3, 4, 1, 16, 16, 16, 1 };
	if (t == "mat2")  return { true, 0, 2, 2, 16, 32, 32, 2 };
	if (t == "mat3")  return { true, 0, 3, 3, 16, 48, 48, 3 };
	if (t == "mat4")  return { true, 0, 4, 4, 16, 64, 64, 4 };
	if (t == "mat2x2") return { true, 0, 2, 2, 16, 32, 32, 2 };
	if (t == "mat3x3") return { true, 0, 3, 3, 16, 48, 48, 3 };
	if (t == "mat4x4") return { true, 0, 4, 4, 16, 64, 64, 4 };
	if (t == "mat2x3") return { true, 0, 3, 2, 16, 32, 32, 2 };
	if (t == "mat2x4") return { true, 0, 4, 2, 16, 32, 32, 2 };
	if (t == "mat3x2") return { true, 0, 2, 3, 16, 48, 48, 3 };
	if (t == "mat3x4") return { true, 0, 4, 3, 16, 48, 48, 3 };
	if (t == "mat4x2") return { true, 0, 2, 4, 16, 64, 64, 4 };
	if (t == "mat4x3") return { true, 0, 3, 4, 16, 64, 64, 4 };
	return {};
}

static bool IsOpaqueSamplerOrImageType(const std::string& t)
{
	return (t.find("sampler") != std::string::npos) || (t.find("image") != std::string::npos);
}

static bool IsQualifierToken(const std::string& tok)
{
	static const char* const kQuals[] = {
		"lowp", "mediump", "highp", "precision",
		"flat", "smooth", "noperspective", "centroid", "sample", "patch",
		"readonly", "writeonly", "coherent", "volatile", "restrict", "invariant", "precise"
	};
	for (const char* q : kQuals) {
		if (tok == q) return true;
	}
	return false;
}

static std::string NormalizeVersionAndExtensionsForPreprocess(const std::string& src)
{
	std::istringstream iss(src);
	std::ostringstream oss;
	std::string line;
	bool sawVersion = false;
	while (std::getline(iss, line)) {
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		std::string tr = Trim(line);
		if (tr.rfind("#version", 0) == 0) {
			sawVersion = true;
			oss << "#version 460 core\n";
			continue;
		}
		if (tr.rfind("#extension", 0) == 0) {
			if (tr.find("GL_ARB_uniform_buffer_object") != std::string::npos
			 || tr.find("GL_ARB_shader_storage_buffer_object") != std::string::npos
			 || tr.find("GL_ARB_shading_language_420pack") != std::string::npos
			 || tr.find("GL_ARB_explicit_attrib_location") != std::string::npos
			 || tr.find("GL_ARB_conservative_depth") != std::string::npos
			 || tr.find("GL_ARB_gpu_shader5") != std::string::npos
			 || tr.find("GL_EXT_gpu_shader4") != std::string::npos
			 || tr.find("GL_ARB_texture_query_lod") != std::string::npos
			 || tr.find("GL_ARB_draw_instanced") != std::string::npos
			 || tr.find("GL_ARB_shader_bit_encoding") != std::string::npos) {
				oss << "// stripped ext\n";
				continue;
			}
		}
		oss << line << '\n';
	}
	if (!sawVersion) {
		return "#version 460 core\n" + oss.str();
	}
	return oss.str();
}

// Parse simple numeric initializer ("1.0", "-0.5", "vec4(1.0, 0.5, 0.0, 1.0)") into std140 bytes
static void ParseDefaultUniformInit(const VkGL4UniformVar& var, const std::string& initExpr, std::vector<uint8_t>& buf)
{
	if (initExpr.empty() || var.offset + var.size > buf.size())
		return;
	std::vector<double> nums;
	size_t i = 0;
	while (i < initExpr.size()) {
		char c = initExpr[i];
		// Skip identifiers as whole tokens so constructor names like "vec4" do not contribute digits.
		if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
			++i;
			while (i < initExpr.size() && (std::isalnum(static_cast<unsigned char>(initExpr[i])) || initExpr[i] == '_'))
				++i;
			continue;
		}
		if ((c >= '0' && c <= '9') || c == '.' || ((c == '-' || c == '+') && i + 1 < initExpr.size() && (std::isdigit(static_cast<unsigned char>(initExpr[i + 1])) || initExpr[i + 1] == '.'))) {
			char* endPtr = nullptr;
			double val = std::strtod(initExpr.c_str() + i, &endPtr);
			if (endPtr > initExpr.c_str() + i) {
				nums.push_back(val);
				i = static_cast<size_t>(endPtr - initExpr.c_str());
				if (i < initExpr.size() && (initExpr[i] == 'f' || initExpr[i] == 'F' || initExpr[i] == 'u' || initExpr[i] == 'U'))
					++i;
				continue;
			}
		}
		++i;
	}
	if (nums.empty()) {
		if (initExpr.find("true") != std::string::npos) nums.push_back(1.0);
		else if (initExpr.find("false") != std::string::npos) nums.push_back(0.0);
		else return;
	}
	const uint32_t comps = static_cast<uint32_t>(var.rows) * static_cast<uint32_t>(var.cols);
	if (var.cols == 1) {
		for (uint32_t c = 0; c < comps; ++c) {
			const double v = (c < nums.size()) ? nums[c] : nums.back();
			uint8_t* dst = buf.data() + var.offset + c * 4u;
			if (var.baseType == 0) {
				float fv = static_cast<float>(v);
				std::memcpy(dst, &fv, 4u);
			} else if (var.baseType == 1) {
				int32_t iv = static_cast<int32_t>(v);
				std::memcpy(dst, &iv, 4u);
			} else {
				uint32_t uv = static_cast<uint32_t>(v);
				std::memcpy(dst, &uv, 4u);
			}
		}
	}
}

struct LooseUniformDecl {
	std::string type;
	std::string name;
	uint32_t arrayCount = 1;
	std::string initExpr;
};

// Compatibility-profile varyings shared by the vertex and fragment stage of one program
struct CompatVaryings {
	uint32_t numTexCoords = 0; // size of gl_TexCoord[], 0 = unused
	bool frontColor = false;   // gl_FrontColor -> gl_Color
};

static constexpr uint32_t COMPAT_TEXCOORD_LOC = 16u; // above anything the shaders declare themselves
static constexpr uint32_t COMPAT_COLOR_LOC = COMPAT_TEXCOORD_LOC + VkGL4Runtime::MAX_COMPAT_TEXCOORDS;

struct StageRewriteCtx {
	std::vector<LooseUniformDecl>& looseUniforms;
	std::unordered_map<std::string, size_t>& looseUniformIndex;
	std::vector<VkGL4SamplerBinding>& samplers;
	std::unordered_map<std::string, size_t>& samplerIndex;
	uint32_t& uboMask;
	uint32_t& ssboMask;
	uint32_t& samplerMask;
	std::unordered_map<std::string, uint32_t>& inLocMap;
	uint32_t& inNextLoc;
	std::unordered_map<std::string, uint32_t>& outLocMap;
	uint32_t& outNextLoc;
	std::string& unsupportedSamplerType;
	std::unordered_map<std::string, int32_t>& attribLocs; // in: glBindAttribLocation, out: every vertex input
	const CompatVaryings& compat;
	uint32_t& compatInputs;
	int glslVersion;
};

static bool ExtractLayoutAndBinding(const std::string& stmt, size_t& outLayoutStart, size_t& outLayoutEnd, std::string& outInside)
{
	outLayoutStart = std::string::npos;
	outLayoutEnd = std::string::npos;
	size_t pos = stmt.find("layout");
	while (pos != std::string::npos) {
		const bool leftOk = (pos == 0 || !IsIdentChar(stmt[pos - 1]));
		const bool rightOk = (pos + 6 >= stmt.size() || !IsIdentChar(stmt[pos + 6]));
		if (leftOk && rightOk) {
			size_t p = pos + 6;
			while (p < stmt.size() && std::isspace(static_cast<unsigned char>(stmt[p]))) ++p;
			if (p < stmt.size() && stmt[p] == '(') {
				int depth = 0;
				size_t start = p;
				while (p < stmt.size()) {
					if (stmt[p] == '(') ++depth;
					else if (stmt[p] == ')') {
						--depth;
						if (depth == 0) {
							outLayoutStart = pos;
							outLayoutEnd = p + 1;
							outInside = stmt.substr(start + 1, p - start - 1);
							return true;
						}
					}
					++p;
				}
			}
		}
		pos = stmt.find("layout", pos + 6);
	}
	return false;
}

static bool ExtractNamedIntFromLayout(const std::string& layoutInside, const char* key, int64_t& outVal)
{
	const size_t klen = std::strlen(key);
	size_t pos = layoutInside.find(key);
	while (pos != std::string::npos) {
		const bool leftOk = (pos == 0 || !IsIdentChar(layoutInside[pos - 1]));
		const bool rightOk = (pos + klen >= layoutInside.size() || !IsIdentChar(layoutInside[pos + klen]));
		if (leftOk && rightOk) {
			size_t p = pos + klen;
			while (p < layoutInside.size() && std::isspace(static_cast<unsigned char>(layoutInside[p]))) ++p;
			if (p < layoutInside.size() && layoutInside[p] == '=') {
				++p;
				size_t end = p;
				int depth = 0;
				while (end < layoutInside.size()) {
					if (layoutInside[end] == '(') ++depth;
					else if (layoutInside[end] == ')') --depth;
					else if (layoutInside[end] == ',' && depth == 0) break;
					++end;
				}
				outVal = EvalIntExpr(layoutInside.substr(p, end - p));
				return true;
			}
		}
		pos = layoutInside.find(key, pos + klen);
	}
	return false;
}

static std::string RewriteLayoutSetBinding(const std::string& layoutInside, uint32_t setIdx, uint32_t bindIdx, const char* defaultPacking)
{
	// Split comma-separated layout qualifiers, stripping any existing set/binding
	std::vector<std::string> kept;
	bool hasPacking = false;
	size_t start = 0;
	int depth = 0;
	for (size_t i = 0; i <= layoutInside.size(); ++i) {
		if (i < layoutInside.size()) {
			if (layoutInside[i] == '(') ++depth;
			else if (layoutInside[i] == ')') --depth;
		}
		if (i == layoutInside.size() || (layoutInside[i] == ',' && depth == 0)) {
			std::string part = Trim(layoutInside.substr(start, i - start));
			start = i + 1;
			if (part.empty()) continue;
			if (part.rfind("set", 0) == 0 && (part.size() == 3 || !IsIdentChar(part[3]))) continue;
			if (part.rfind("binding", 0) == 0 && (part.size() == 7 || !IsIdentChar(part[7]))) continue;
			if (part == "std140" || part == "std430" || part == "packed" || part == "shared") hasPacking = true;
			kept.push_back(part);
		}
	}
	std::ostringstream oss;
	oss << "layout(";
	if (defaultPacking != nullptr && !hasPacking) {
		oss << defaultPacking << ", ";
	}
	for (const auto& k : kept) {
		oss << k << ", ";
	}
	oss << "set = " << setIdx << ", binding = " << bindIdx << ")";
	return oss.str();
}

// Count approximate location slots used by members of an interface block `{ ... }`
static uint32_t CountBlockMemberSlots(const std::string& blockBody)
{
	uint32_t total = 0;
	size_t pos = 0;
	while (pos < blockBody.size()) {
		size_t semi = blockBody.find(';', pos);
		if (semi == std::string::npos) break;
		std::string member = Trim(blockBody.substr(pos, semi - pos));
		pos = semi + 1;
		if (member.empty() || member[0] == '#') continue;
		// Strip optional layout(...) on member
		size_t ls, le;
		std::string li;
		if (ExtractLayoutAndBinding(member, ls, le, li)) {
			member = Trim(member.substr(0, ls) + " " + member.substr(le));
		}
		// Tokenize type and declarator(s)
		std::istringstream iss(member);
		std::string tok;
		std::string typeTok;
		while (iss >> tok) {
			if (IsQualifierToken(tok)) continue;
			typeTok = tok;
			break;
		}
		GlslTypeInfo ti = ClassifyGlslType(typeTok);
		uint32_t perDecl = ti.valid ? ti.locationSlots : 1u;
		std::string rest;
		std::getline(iss, rest);
		// Count comma-separated vars and array brackets
		size_t s = 0;
		for (size_t k = 0; k <= rest.size(); ++k) {
			if (k == rest.size() || rest[k] == ',') {
				std::string d = Trim(rest.substr(s, k - s));
				s = k + 1;
				if (d.empty()) continue;
				uint32_t arr = 1u;
				size_t lb = d.find('[');
				size_t rb = d.find(']', lb == std::string::npos ? 0 : lb);
				if (lb != std::string::npos && rb != std::string::npos && rb > lb + 1) {
					int64_t n = EvalIntExpr(d.substr(lb + 1, rb - lb - 1));
					if (n > 1 && n < 256) arr = static_cast<uint32_t>(n);
				}
				total += perDecl * arr;
			}
		}
	}
	return std::max(1u, total);
}

static bool HasIdentToken(const std::string& code, const char* ident)
{
	const size_t len = std::strlen(ident);
	size_t pos = code.find(ident);
	while (pos != std::string::npos) {
		const bool lOk = (pos == 0 || !IsIdentChar(code[pos - 1]));
		const bool rOk = (pos + len >= code.size() || !IsIdentChar(code[pos + len]));
		if (lOk && rOk)
			return true;
		pos = code.find(ident, pos + len);
	}
	return false;
}

// func(sampler, coord) -> newFunc(sampler, coord); calls with a bias argument stay as they are
static void ReplaceShadowLookups(std::string& code, const std::string& func, const std::string& sampler, const std::string& newFunc)
{
	size_t pos = 0;
	while ((pos = code.find(func, pos)) != std::string::npos) {
		const size_t start = pos;
		pos += func.size();
		if (start > 0 && IsIdentChar(code[start - 1]))
			continue;
		size_t p = code.find_first_not_of(" \t\r\n", pos);
		if (p == std::string::npos || code[p] != '(')
			continue;
		p = code.find_first_not_of(" \t\r\n", p + 1u);
		if (p == std::string::npos || code.compare(p, sampler.size(), sampler) != 0)
			continue;
		size_t end = p + sampler.size();
		if (end >= code.size() || IsIdentChar(code[end]))
			continue;
		int depth = 0;
		int numCommas = 0;
		for (; end < code.size() && depth >= 0; ++end) {
			const char c = code[end];
			depth += (c == '(' || c == '[') - (c == ')' || c == ']');
			numCommas += (c == ',' && depth == 0);
		}
		if (numCommas != 1)
			continue;
		code.replace(start, func.size(), newFunc);
		pos = start + newFunc.size();
	}
}

// Highest literal index used on a built-in array + 1, or fallback when it is indexed by an expression
static uint32_t MaxLiteralIndex(const std::string& code, const char* ident, uint32_t fallback)
{
	const size_t len = std::strlen(ident);
	uint32_t count = 0;
	for (size_t pos = code.find(ident); pos != std::string::npos; pos = code.find(ident, pos + len)) {
		if ((pos != 0 && IsIdentChar(code[pos - 1])) || (pos + len < code.size() && IsIdentChar(code[pos + len])))
			continue;
		size_t p = pos + len;
		while (p < code.size() && std::isspace(static_cast<unsigned char>(code[p]))) ++p;
		if (p >= code.size() || code[p] != '[')
			return fallback;
		const size_t close = code.find(']', p);
		const std::string idx = (close != std::string::npos) ? Trim(code.substr(p + 1, close - p - 1)) : "";
		if (idx.empty() || !std::all_of(idx.begin(), idx.end(), [](unsigned char c) { return std::isdigit(c) != 0; }))
			return fallback;
		count = std::max(count, static_cast<uint32_t>(std::atoi(idx.c_str())) + 1u);
	}
	return count;
}

// Inserts code at the top of main()
static void InsertMainPrologue(std::string& code, const std::string& prologue)
{
	if (prologue.empty())
		return;
	for (size_t mp = code.find("main"); mp != std::string::npos; mp = code.find("main", mp + 4)) {
		if ((mp != 0 && IsIdentChar(code[mp - 1])) || (mp + 4 < code.size() && IsIdentChar(code[mp + 4])))
			continue;
		size_t p = mp + 4;
		while (p < code.size() && std::isspace(static_cast<unsigned char>(code[p]))) ++p;
		if (p >= code.size() || code[p] != '(')
			continue;
		p = code.find(')', p);
		if (p == std::string::npos)
			return;
		++p;
		while (p < code.size() && std::isspace(static_cast<unsigned char>(code[p]))) ++p;
		if (p < code.size() && code[p] == '{') {
			code.insert(p + 1, prologue);
			return;
		}
	}
}

static int ParseGlslVersion(const std::string& src)
{
	const size_t pos = src.find("#version");
	return (pos != std::string::npos) ? std::atoi(src.c_str() + pos + 8) : 110;
}

static bool RewriteFragCoordRefs(std::string& code)
{
	bool replaced = false;
	size_t pos = code.find("gl_FragCoord");
	while (pos != std::string::npos) {
		const bool lOk = (pos == 0 || !IsIdentChar(code[pos - 1]));
		const bool rOk = (pos + 12u >= code.size() || !IsIdentChar(code[pos + 12u]));
		if (lOk && rOk) {
			static constexpr char kRep[] = "_vk_gl_FragCoord()";
			code.replace(pos, 12u, kRep);
			pos = code.find("gl_FragCoord", pos + sizeof(kRep) - 1u);
			replaced = true;
			continue;
		}
		pos = code.find("gl_FragCoord", pos + 12u);
	}
	return replaced;
}

/*
 * RewritePreprocessedStage
 *    Converts one already-preprocessed OpenGL GLSL shader stage into valid
 *    Vulkan GLSL using our fixed descriptor-set layout:
 *      set 0, bindings 0..15  : UBO blocks
 *      set 0, binding  16     : synthetic _VkDefaultUniforms (loose uniforms)
 *      set 1, bindings 0..15  : SSBO blocks
 *      set 2, bindings 0..15  : combined image samplers
 *    Also assigns matching layout(location = N) numbers to unnumbered
 *    varyings, translates compatibility-profile GLSL (varying, gl_Vertex,
 *    gl_TexCoord, gl_FragColor, gl_ModelViewMatrix, texture2D, ...),
 *    flips gl_FragCoord.y when needed, and
 *    saves/restores all geometry shader outputs around EmitVertex()
 *    because SPIR-V leaves outputs undefined after emitting a vertex.
 */
static std::string RewritePreprocessedStage(
	const std::string& preSrc,
	int stageKind, // SHADERC_KIND_VERTEX / GEOMETRY / FRAGMENT
	bool isFinalPreRastStage,
	bool hasDrawParams,
	StageRewriteCtx& rctx,
	bool& outUsesDefaultUniforms
)
{
	// Split preprocessed GLSL into top-level chunks (preprocessor lines, declarations, functions)
	struct Chunk {
		std::string text;
		bool isDirective = false;
	};
	std::vector<Chunk> chunks;
	{
		std::string cur;
		int braceDepth = 0;
		bool curIsFuncDef = false;
		bool atLineStart = true;
		for (size_t i = 0; i < preSrc.size(); ) {
			if (atLineStart && braceDepth == 0) {
				size_t ws = i;
				while (ws < preSrc.size() && (preSrc[ws] == ' ' || preSrc[ws] == '\t')) ++ws;
				if (ws < preSrc.size() && preSrc[ws] == '#') {
					if (!Trim(cur).empty()) {
						chunks.push_back({ cur, false });
						cur.clear();
					}
					size_t nl = preSrc.find('\n', ws);
					if (nl == std::string::npos) nl = preSrc.size();
					else ++nl;
					chunks.push_back({ preSrc.substr(i, nl - i), true });
					i = nl;
					atLineStart = true;
					continue;
				}
			}
			char c = preSrc[i++];
			if (c == '{' && braceDepth == 0) {
				// Function definitions have ')' immediately before '{'; interface/UBO/SSBO/struct blocks do not!
				size_t back = cur.size();
				while (back > 0 && std::isspace(static_cast<unsigned char>(cur[back - 1]))) --back;
				curIsFuncDef = (back > 0 && cur[back - 1] == ')');
			}
			cur.push_back(c);
			if (c == '{') {
				++braceDepth;
			} else if (c == '}') {
				--braceDepth;
				if (braceDepth == 0) {
					if (curIsFuncDef) {
						chunks.push_back({ cur, false });
						cur.clear();
						curIsFuncDef = false;
					} else {
						// Interface/UBO/SSBO/struct block: keep reading optional instance name until ';'
						size_t peek = i;
						while (peek < preSrc.size() && std::isspace(static_cast<unsigned char>(preSrc[peek]))) ++peek;
						if (peek >= preSrc.size() || (preSrc[peek] != ';' && !IsIdentStart(preSrc[peek]))) {
							chunks.push_back({ cur, false });
							cur.clear();
						}
					}
				}
			} else if (c == ';' && braceDepth == 0) {
				chunks.push_back({ cur, false });
				cur.clear();
				curIsFuncDef = false;
			}
			atLineStart = (c == '\n');
		}
		if (!Trim(cur).empty()) {
			chunks.push_back({ cur, false });
		}
	}

	uint32_t fsOutLoc = 0;
	uint32_t vsUsedLocs = 0; // vertex input locations already taken
	bool usesFragCoord = false;
	std::string fsColorOutput; // the vec4 at location 0
	struct GsOutVar {
		std::string type;
		std::string expr;
	};
	std::vector<GsOutVar> gsOutVars;
	std::ostringstream bodyOss;
	std::string versionLine = "#version 460 core\n";
	bool emittedVersion = false;

	// Pre-scan explicit `layout(location = N) out/in` declarations so auto-assigned locations never collide with them!
	for (const auto& ch : chunks) {
		if (ch.isDirective) continue;
		std::string tr = Trim(ch.text);
		if (tr.empty() || tr.back() == '}') continue;
		size_t ls, le;
		std::string li;
		if (!ExtractLayoutAndBinding(tr, ls, le, li)) continue;
		int64_t expLoc = -1;
		if (!ExtractNamedIntFromLayout(li, "location", expLoc) || expLoc < 0) continue;
		std::string after = Trim(tr.substr(le));
		const bool isOut = (after.find("out ") == 0 || after.find(" out ") != std::string::npos);
		const bool isIn  = (after.find("in ")  == 0 || after.find(" in ")  != std::string::npos);
		if (isOut && stageKind != SHADERC_KIND_FRAGMENT)
			rctx.outNextLoc = std::max(rctx.outNextLoc, static_cast<uint32_t>(expLoc) + 4u);
		if (isIn && stageKind != SHADERC_KIND_VERTEX)
			rctx.inNextLoc = std::max(rctx.inNextLoc, static_cast<uint32_t>(expLoc) + 4u);
		if (isOut && stageKind == SHADERC_KIND_FRAGMENT)
			fsOutLoc = std::max(fsOutLoc, static_cast<uint32_t>(expLoc) + 1u);
		if (isIn && stageKind == SHADERC_KIND_VERTEX)
			vsUsedLocs |= (expLoc < 16) ? (1u << expLoc) : 0u;
	}
	if (stageKind == SHADERC_KIND_VERTEX) {
		for (const auto& [name, loc] : rctx.attribLocs) {
			if (loc >= 0 && loc < 16 && HasIdentToken(preSrc, name.c_str()))
				vsUsedLocs |= 1u << loc;
		}
		if (HasIdentToken(preSrc, "gl_Vertex"))
			vsUsedLocs |= 1u << VkGL4Runtime::COMPAT_LOC_VERTEX;
	}

	auto processDecl = [&](std::string stmt) -> std::string {
		std::string tr = Trim(stmt);
		if (tr.empty()) return stmt;

		// Function definition? (has '(' before '{' and ends with '}')
		if (tr.back() == '}') {
			if (stageKind == SHADERC_KIND_FRAGMENT && RewriteFragCoordRefs(stmt)) {
				usesFragCoord = true;
			}
			if ((isFinalPreRastStage && stageKind == SHADERC_KIND_VERTEX) || stageKind == SHADERC_KIND_FRAGMENT) {
				// Rename `void main(...)` to `void _vk_gl4_main()`
				size_t mp = stmt.find("main");
				while (mp != std::string::npos) {
					const bool lOk = (mp == 0 || !IsIdentChar(stmt[mp - 1]));
					const bool rOk = (mp + 4 >= stmt.size() || !IsIdentChar(stmt[mp + 4]));
					if (lOk && rOk) {
						size_t after = mp + 4;
						while (after < stmt.size() && std::isspace(static_cast<unsigned char>(stmt[after]))) ++after;
						if (after < stmt.size() && stmt[after] == '(') {
							size_t closeP = stmt.find(')', after);
							size_t brace = (closeP != std::string::npos) ? stmt.find('{', closeP) : std::string::npos;
							if (brace != std::string::npos) {
								stmt.replace(mp, 4, "_vk_gl4_main");
								break;
							}
						}
					}
					mp = stmt.find("main", mp + 4);
				}
			}
			return stmt;
		}

		// Parse optional leading layout(...)
		size_t layStart = std::string::npos, layEnd = std::string::npos;
		std::string layInside;
		const bool hasLayout = ExtractLayoutAndBinding(tr, layStart, layEnd, layInside);
		std::string afterLayout = hasLayout ? Trim(tr.substr(layEnd)) : tr;

		// Tokenize prefix before '{' or ';'
		size_t bracePos = afterLayout.find('{');
		std::string head = (bracePos != std::string::npos) ? afterLayout.substr(0, bracePos) : afterLayout;
		std::vector<std::string> toks;
		{
			size_t p = 0;
			while (p < head.size()) {
				while (p < head.size() && std::isspace(static_cast<unsigned char>(head[p]))) ++p;
				if (p >= head.size()) break;
				if (IsIdentStart(head[p])) {
					size_t s = p;
					while (p < head.size() && IsIdentChar(head[p])) ++p;
					toks.push_back(head.substr(s, p - s));
				} else {
					toks.push_back(std::string(1, head[p++]));
				}
			}
		}
		if (toks.empty()) return stmt;

		// Skip struct/const/function prototypes
		if (toks[0] == "struct" || toks[0] == "const" || toks[0] == "precision")
			return stmt;

		// Find storage qualifier among prefix tokens
		int storageIdx = -1;
		std::string storage;
		const char* legacyQualifier = nullptr; // varying/attribute, to be replaced by in/out
		for (size_t i = 0; i < toks.size(); ++i) {
			// A '(' before any storage qualifier (layout(...) was already stripped) is a function prototype.
			if (toks[i] == "(")
				break;
			if (toks[i] == "uniform" || toks[i] == "buffer" || toks[i] == "in" || toks[i] == "out") {
				storageIdx = static_cast<int>(i);
				storage = toks[i];
				break;
			}
			if (toks[i] == "varying" && (stageKind == SHADERC_KIND_VERTEX || stageKind == SHADERC_KIND_FRAGMENT)) {
				storageIdx = static_cast<int>(i);
				storage = (stageKind == SHADERC_KIND_VERTEX) ? "out" : "in";
				legacyQualifier = "varying";
				break;
			}
			if (toks[i] == "attribute" && stageKind == SHADERC_KIND_VERTEX) {
				storageIdx = static_cast<int>(i);
				storage = "in";
				legacyQualifier = "attribute";
				break;
			}
		}
		if (storageIdx < 0) return stmt;

		if (stageKind == SHADERC_KIND_FRAGMENT && storage == "out" && bracePos == std::string::npos) {
			int64_t loc = fsOutLoc;
			if (hasLayout) ExtractNamedIntFromLayout(layInside, "location", loc);
			size_t typeIdx = static_cast<size_t>(storageIdx) + 1u;
			while (typeIdx < toks.size() && IsQualifierToken(toks[typeIdx])) ++typeIdx;
			if (loc == 0 && typeIdx + 1u < toks.size() && toks[typeIdx] == "vec4") {
				const bool isArray = (typeIdx + 2u < toks.size() && toks[typeIdx + 2u] == "[");
				fsColorOutput = toks[typeIdx + 1u] + (isArray ? "[0]" : "");
			}
		}

		// 1. UBO block: `layout(...) uniform BlockName { ... } [inst];`
		if (storage == "uniform" && bracePos != std::string::npos) {
			int64_t bindIdx = 0;
			if (hasLayout) ExtractNamedIntFromLayout(layInside, "binding", bindIdx);
			bindIdx = std::clamp<int64_t>(bindIdx, 0, 15);
			rctx.uboMask |= (1u << static_cast<uint32_t>(bindIdx));
			std::string newLay = RewriteLayoutSetBinding(hasLayout ? layInside : "", 0u, static_cast<uint32_t>(bindIdx), "std140");
			return "\n" + newLay + " " + afterLayout + "\n";
		}

		// 2. SSBO block: `layout(...) [readonly] buffer BlockName { ... } [inst];`
		if (storage == "buffer" && bracePos != std::string::npos) {
			int64_t bindIdx = 0;
			if (hasLayout) ExtractNamedIntFromLayout(layInside, "binding", bindIdx);
			bindIdx = std::clamp<int64_t>(bindIdx, 0, 15);
			rctx.ssboMask |= (1u << static_cast<uint32_t>(bindIdx));
			std::string newLay = RewriteLayoutSetBinding(hasLayout ? layInside : "", 1u, static_cast<uint32_t>(bindIdx), "std430");
			return "\n" + newLay + " " + afterLayout + "\n";
		}

		// 3. Loose uniform (sampler OR non-opaque scalar/vec/mat)
		if (storage == "uniform" && bracePos == std::string::npos) {
			size_t typeIdx = static_cast<size_t>(storageIdx) + 1u;
			while (typeIdx < toks.size() && IsQualifierToken(toks[typeIdx])) ++typeIdx;
			if (typeIdx >= toks.size()) return stmt;
			const std::string& typeStr = toks[typeIdx];

			if (IsOpaqueSamplerOrImageType(typeStr)) {
				if (typeStr != "sampler2D"
				 && typeStr != "sampler2DShadow"
				 && typeStr != "sampler3D"
				 && typeStr != "isampler2D"
				 && typeStr != "usampler2D")
				{
					if (rctx.unsupportedSamplerType.empty())
						rctx.unsupportedSamplerType = typeStr;
				}
				// Sampler uniform -> set=2, binding=S
				if (typeIdx + 1u >= toks.size()) return stmt;
				const std::string& sampName = toks[typeIdx + 1u];
				int64_t defUnit = 0;
				if (hasLayout) ExtractNamedIntFromLayout(layInside, "binding", defUnit);
				uint32_t slot = 0;
				auto sit = rctx.samplerIndex.find(sampName);
				if (sit != rctx.samplerIndex.end()) {
					slot = rctx.samplers[sit->second].binding;
				} else {
					slot = static_cast<uint32_t>(rctx.samplers.size());
					if (slot < VkGL4Runtime::MAX_SAMPLERS) {
						VkGL4SamplerBinding sb{};
						sb.name = sampName;
						sb.binding = slot;
						sb.texUnit = static_cast<uint32_t>(std::clamp<int64_t>(defUnit, 0, 15));
						if (typeStr.find("Array") != std::string::npos) sb.dim = 1;
						else if (typeStr.find("Cube") != std::string::npos) sb.dim = 2;
						else if (typeStr.find("3D") != std::string::npos) sb.dim = 3;
						else sb.dim = 0;
						sb.isShadow = (typeStr.find("Shadow") != std::string::npos);
						rctx.samplerIndex[sampName] = rctx.samplers.size();
						rctx.samplers.push_back(std::move(sb));
					} else {
						slot = VkGL4Runtime::MAX_SAMPLERS - 1u;
					}
				}
				rctx.samplerMask |= (1u << slot);
				// Preserve exact declaration after "uniform" (minus layout)
				size_t uPos = afterLayout.find("uniform");
				return "\nlayout(set = 2, binding = " + std::to_string(slot) + ") " + afterLayout.substr(uPos) + "\n";
			}

			// Non-opaque loose uniform -> move into _VkDefaultUniforms (set=0, binding=16)
			GlslTypeInfo ti = ClassifyGlslType(typeStr);
			if (!ti.valid) return stmt;
			outUsesDefaultUniforms = true;
			rctx.uboMask |= (1u << 16u);

			// Find position right after typeStr in afterLayout
			size_t tPos = afterLayout.find(typeStr);
			size_t declStart = tPos + typeStr.size();
			size_t semiPos = afterLayout.rfind(';');
			std::string declList = (semiPos != std::string::npos && semiPos > declStart)
				? afterLayout.substr(declStart, semiPos - declStart)
				: "";

			// Split comma-separated declarators at paren/bracket depth 0
			size_t dStart = 0;
			int pDepth = 0, bDepth = 0;
			for (size_t k = 0; k <= declList.size(); ++k) {
				if (k < declList.size()) {
					if (declList[k] == '(') ++pDepth;
					else if (declList[k] == ')') --pDepth;
					else if (declList[k] == '[') ++bDepth;
					else if (declList[k] == ']') --bDepth;
				}
				if (k == declList.size() || (declList[k] == ',' && pDepth == 0 && bDepth == 0)) {
					std::string one = Trim(declList.substr(dStart, k - dStart));
					dStart = k + 1;
					if (one.empty()) continue;

					std::string initExpr;
					size_t eqPos = one.find('=');
					if (eqPos != std::string::npos) {
						initExpr = Trim(one.substr(eqPos + 1));
						one = Trim(one.substr(0, eqPos));
					}
					uint32_t arrCount = 1;
					size_t lb = one.find('[');
					size_t rb = one.rfind(']');
					if (lb != std::string::npos && rb != std::string::npos && rb > lb + 1) {
						int64_t n = EvalIntExpr(one.substr(lb + 1, rb - lb - 1));
						if (n >= 1 && n <= 4096) arrCount = static_cast<uint32_t>(n);
						one = Trim(one.substr(0, lb));
					}
					if (!one.empty() && rctx.looseUniformIndex.find(one) == rctx.looseUniformIndex.end()) {
						rctx.looseUniformIndex[one] = rctx.looseUniforms.size();
						rctx.looseUniforms.push_back({ typeStr, one, arrCount, initExpr });
					}
				}
			}
			return "\n";
		}

		// 4. Stage Interface Block or Standalone Varying (`in` / `out`)
		if (storage == "in" || storage == "out") {
			// Skip layout-only qualifier declarations (`layout(triangles) in;`, `layout(early_fragment_tests) in;`)
			if (bracePos == std::string::npos && static_cast<size_t>(storageIdx) + 1u >= toks.size())
				return stmt;
			if (bracePos == std::string::npos && toks[storageIdx + 1u] == ";")
				return stmt;

			// Skip if already has explicit `location =`
			if (hasLayout && layInside.find("location") != std::string::npos)
				return stmt;

			// Skip built-in gl_PerVertex or gl_FragDepth / gl_ClipDistance redeclarations
			if (afterLayout.find("gl_PerVertex") != std::string::npos
			 || afterLayout.find("gl_FragDepth") != std::string::npos
			 || afterLayout.find("gl_ClipDistance") != std::string::npos)
				return stmt;

			// Record geometry-shader outputs so every EmitVertex() preserves them across SPIR-V invalidation
			if (stageKind == SHADERC_KIND_GEOMETRY && storage == "out") {
				auto collectDecls = [&](const std::string& typeTok, const std::string& declList, const std::string& instPrefix) {
					if (typeTok.empty()) return;
					size_t ds = 0;
					for (size_t k = 0; k <= declList.size(); ++k) {
						if (k == declList.size() || declList[k] == ',') {
							std::string d = Trim(declList.substr(ds, k - ds));
							ds = k + 1;
							if (d.empty()) continue;
							size_t semi = d.find(';');
							if (semi != std::string::npos) d = Trim(d.substr(0, semi));
							size_t eq = d.find('=');
							if (eq != std::string::npos) d = Trim(d.substr(0, eq));
							std::string fullType = typeTok;
							size_t lb = d.find('[');
							size_t rb = d.rfind(']');
							if (lb != std::string::npos && rb != std::string::npos && rb > lb) {
								fullType += d.substr(lb, rb - lb + 1u);
								d = Trim(d.substr(0, lb));
							}
							if (!d.empty() && IsIdentStart(d[0])) {
								gsOutVars.push_back({ fullType, instPrefix + d });
							}
						}
					}
				};
				if (bracePos != std::string::npos) {
					size_t closeBrace = afterLayout.rfind('}');
					std::string body = (closeBrace != std::string::npos && closeBrace > bracePos)
						? afterLayout.substr(bracePos + 1, closeBrace - bracePos - 1)
						: "";
					std::string instPrefix;
					if (closeBrace != std::string::npos) {
						std::string tail = Trim(afterLayout.substr(closeBrace + 1));
						size_t semi = tail.find(';');
						if (semi != std::string::npos) tail = Trim(tail.substr(0, semi));
						if (!tail.empty() && IsIdentStart(tail[0])) {
							size_t idEnd = 0;
							while (idEnd < tail.size() && IsIdentChar(tail[idEnd])) ++idEnd;
							instPrefix = tail.substr(0, idEnd) + ".";
						}
					}
					size_t mp = 0;
					while (mp < body.size()) {
						size_t semi = body.find(';', mp);
						if (semi == std::string::npos) break;
						std::string member = Trim(body.substr(mp, semi - mp));
						mp = semi + 1;
						if (member.empty() || member[0] == '#') continue;
						size_t ls, le;
						std::string li;
						if (ExtractLayoutAndBinding(member, ls, le, li)) {
							member = Trim(member.substr(0, ls) + " " + member.substr(le));
						}
						std::istringstream miss(member);
						std::string tok, typeTok;
						while (miss >> tok) {
							if (IsQualifierToken(tok)) continue;
							typeTok = tok;
							break;
						}
						std::string rest;
						std::getline(miss, rest);
						collectDecls(typeTok, rest, instPrefix);
					}
				} else {
					size_t typeIdx = static_cast<size_t>(storageIdx) + 1u;
					while (typeIdx < toks.size() && IsQualifierToken(toks[typeIdx])) ++typeIdx;
					if (typeIdx + 1u < toks.size()) {
						const std::string& typeStr = toks[typeIdx];
						size_t tPos = afterLayout.find(typeStr);
						if (tPos != std::string::npos) {
							size_t semi = afterLayout.rfind(';');
							size_t dStart = tPos + typeStr.size();
							std::string rest = (semi != std::string::npos && semi > dStart)
								? afterLayout.substr(dStart, semi - dStart)
								: afterLayout.substr(dStart);
							collectDecls(typeStr, rest, "");
						}
					}
				}
			}

			auto addLocation = [&](uint32_t loc) -> std::string {
				std::string emitAfter = afterLayout;
				if (legacyQualifier != nullptr) {
					const size_t qLen = std::strlen(legacyQualifier);
					size_t vp = emitAfter.find(legacyQualifier);
					while (vp != std::string::npos) {
						const bool lOk = (vp == 0 || !IsIdentChar(emitAfter[vp - 1]));
						const bool rOk = (vp + qLen >= emitAfter.size() || !IsIdentChar(emitAfter[vp + qLen]));
						if (lOk && rOk) {
							emitAfter.replace(vp, qLen, storage);
							break;
						}
						vp = emitAfter.find(legacyQualifier, vp + qLen);
					}
				}
				if (hasLayout) {
					return "\nlayout(location = " + std::to_string(loc) + ", " + layInside + ") " + emitAfter + "\n";
				}
				return "\nlayout(location = " + std::to_string(loc) + ") " + emitAfter + "\n";
			};

			// FS output (`out vec4 fragColor;`) -> location 0, 1, ...
			if (stageKind == SHADERC_KIND_FRAGMENT && storage == "out") {
				const uint32_t loc = fsOutLoc++;
				return addLocation(loc);
			}

			// VS input (`in vec4 pos;`) without location -> glBindAttribLocation, else the next free one
			if (stageKind == SHADERC_KIND_VERTEX && storage == "in") {
				size_t typeIdx = static_cast<size_t>(storageIdx) + 1u;
				while (typeIdx < toks.size() && IsQualifierToken(toks[typeIdx])) ++typeIdx;
				if (typeIdx + 1u >= toks.size()) return stmt;
				const GlslTypeInfo ti = ClassifyGlslType(toks[typeIdx]);
				const uint32_t slots = ti.valid ? std::max(1u, ti.locationSlots) : 1u;
				const std::string& varName = toks[typeIdx + 1u];
				const auto bit = rctx.attribLocs.find(varName);
				uint32_t loc = 0u;
				if (bit != rctx.attribLocs.end() && bit->second >= 0) {
					loc = static_cast<uint32_t>(bit->second);
				} else {
					const uint32_t need = (1u << slots) - 1u;
					while (loc + slots < 16u && (vsUsedLocs & (need << loc)) != 0u) ++loc;
				}
				vsUsedLocs |= ((1u << slots) - 1u) << loc;
				rctx.attribLocs[varName] = static_cast<int32_t>(loc);
				return addLocation(loc);
			}

			// Interface block (`in/out BlockName { ... } [inst];`)
			if (bracePos != std::string::npos) {
				if (static_cast<size_t>(storageIdx) + 1u >= toks.size()) return stmt;
				const std::string& blockName = toks[storageIdx + 1u];
				size_t closeBrace = afterLayout.rfind('}');
				std::string body = (closeBrace != std::string::npos && closeBrace > bracePos)
					? afterLayout.substr(bracePos + 1, closeBrace - bracePos - 1)
					: "";
				const uint32_t slots = CountBlockMemberSlots(body);

				auto& locMap  = (storage == "in") ? rctx.inLocMap  : rctx.outLocMap;
				auto& nextLoc = (storage == "in") ? rctx.inNextLoc : rctx.outNextLoc;
				auto it = locMap.find(blockName);
				uint32_t loc = 0;
				if (it != locMap.end()) {
					loc = it->second;
				} else {
					loc = nextLoc;
					locMap[blockName] = loc;
					nextLoc += slots;
				}
				return addLocation(loc);
			}

			// Standalone varying (`in/out [qual] type name[N];`)
			size_t typeIdx = static_cast<size_t>(storageIdx) + 1u;
			while (typeIdx < toks.size() && IsQualifierToken(toks[typeIdx])) ++typeIdx;
			if (typeIdx + 1u >= toks.size()) return stmt;
			const std::string& typeStr = toks[typeIdx];
			const std::string& varName = toks[typeIdx + 1u];
			GlslTypeInfo ti = ClassifyGlslType(typeStr);
			uint32_t slots = ti.valid ? ti.locationSlots : 1u;
			if (typeIdx + 2u < toks.size() && toks[typeIdx + 2u] == "[") {
				size_t lb = afterLayout.find('[');
				size_t rb = afterLayout.find(']', lb == std::string::npos ? 0 : lb);
				if (lb != std::string::npos && rb != std::string::npos && rb > lb + 1) {
					int64_t n = EvalIntExpr(afterLayout.substr(lb + 1, rb - lb - 1));
					if (n > 1 && n < 64) slots *= static_cast<uint32_t>(n);
				}
			}

			auto& locMap  = (storage == "in") ? rctx.inLocMap  : rctx.outLocMap;
			auto& nextLoc = (storage == "in") ? rctx.inNextLoc : rctx.outNextLoc;
			auto it = locMap.find(varName);
			uint32_t loc = 0;
			if (it != locMap.end()) {
				loc = it->second;
			} else {
				loc = nextLoc;
				locMap[varName] = loc;
				nextLoc += slots;
			}
			return addLocation(loc);
		}

		return stmt;
	};

	for (const auto& ch : chunks) {
		if (ch.isDirective) {
			std::string tr = Trim(ch.text);
			if (tr.rfind("#version", 0) == 0) {
				if (!emittedVersion) {
					emittedVersion = true;
				}
				continue;
			}
			// Drop #line directives so shaderc errors report accurate rewritten lines if debugging
			if (tr.rfind("#line", 0) == 0) continue;
			bodyOss << ch.text;
		} else {
			bodyOss << processDecl(ch.text);
		}
	}

	std::string bodyStr = bodyOss.str();
	if (stageKind == SHADERC_KIND_GEOMETRY && (isFinalPreRastStage || !gsOutVars.empty())) {
		// SPIR-V OpEmitVertex invalidates all outputs; preserve GS outputs across EmitVertex()
		std::ostringstream pre, post;
		for (size_t gi = 0; gi < gsOutVars.size(); ++gi) {
			const std::string tmp = "_vk_gs" + std::to_string(gi);
			pre << gsOutVars[gi].type << " " << tmp << " = " << gsOutVars[gi].expr << "; ";
			post << " " << gsOutVars[gi].expr << " = " << tmp << ";";
		}
		if (isFinalPreRastStage) {
			pre << "gl_Position.z = (gl_Position.z + gl_Position.w) * 0.5; ";
		}
		const std::string rep = "{ " + pre.str() + "EmitVertex();" + post.str() + " }";
		size_t ep = bodyStr.find("EmitVertex");
		while (ep != std::string::npos) {
			const bool lOk = (ep == 0 || !IsIdentChar(bodyStr[ep - 1]));
			const bool rOk = (ep + 10 >= bodyStr.size() || !IsIdentChar(bodyStr[ep + 10]));
			if (lOk && rOk) {
				size_t semi = bodyStr.find(';', ep + 10);
				if (semi != std::string::npos) {
					bodyStr.replace(ep, (semi - ep) + 1u, rep);
					ep = bodyStr.find("EmitVertex", ep + rep.size());
					continue;
				}
			}
			ep = bodyStr.find("EmitVertex", ep + 10);
		}
	}
	// Compatibility-profile built-ins become ordinary inputs, varyings and uniforms
	std::ostringstream compatOss;
	std::string mainPrologue;
	const bool isVS = (stageKind == SHADERC_KIND_VERTEX);
	const bool isFS = (stageKind == SHADERC_KIND_FRAGMENT);
	if (isVS) {
		struct CompatInput { const char* name; const char* repl; uint32_t loc; };
		static constexpr CompatInput kInputs[] = {
			{ "gl_Vertex",         "_vk_gl_Vertex",         VkGL4Runtime::COMPAT_LOC_VERTEX },
			{ "gl_Color",          "_vk_gl_VertColor",      VkGL4Runtime::COMPAT_LOC_COLOR },
			{ "gl_MultiTexCoord0", "_vk_gl_MultiTexCoord0", VkGL4Runtime::COMPAT_LOC_TEXCOORD0 },
			{ "gl_MultiTexCoord1", "_vk_gl_MultiTexCoord1", VkGL4Runtime::COMPAT_LOC_TEXCOORD1 },
		};
		if (HasIdentToken(bodyStr, "ftransform"))
			compatOss << "#define ftransform() (gl_ModelViewProjectionMatrix * gl_Vertex)\n";
		for (const auto& ci : kInputs) {
			if (!HasIdentToken(bodyStr, ci.name) && !(ci.loc == VkGL4Runtime::COMPAT_LOC_VERTEX && HasIdentToken(bodyStr, "ftransform")))
				continue;
			compatOss << "layout(location = " << ci.loc << ") in vec4 " << ci.repl << ";\n#define " << ci.name << " " << ci.repl << "\n";
			rctx.compatInputs |= 1u << ci.loc;
		}
		if (HasIdentToken(bodyStr, "gl_ClipVertex"))
			compatOss << "vec4 _vk_gl_ClipVertex;\n#define gl_ClipVertex _vk_gl_ClipVertex\n";
	}
	if (rctx.compat.numTexCoords > 0u && (isVS || isFS)) {
		const uint32_t n = rctx.compat.numTexCoords;
		compatOss << "layout(location = " << COMPAT_TEXCOORD_LOC << ") " << (isVS ? "out" : "in") << " vec4 _vk_v_TexCoord[" << n << "];\n";
		if (isVS) {
			compatOss << "#define gl_TexCoord _vk_v_TexCoord\n";
			for (uint32_t i = 0; i < n; ++i)
				mainPrologue += " _vk_v_TexCoord[" + std::to_string(i) + "] = vec4(0.0, 0.0, 0.0, 1.0);";
		} else {
			// Copied, because GL_COORD_REPLACE overrides them for point sprites
			compatOss << "vec4 _vk_gl_TexCoord[" << n << "];\n#define gl_TexCoord _vk_gl_TexCoord\n";
			mainPrologue += " _vk_gl_TexCoord = _vk_v_TexCoord;"
				" if (_vk_gl_PointSprite > 0.5) _vk_gl_TexCoord[0] = vec4(gl_PointCoord, 0.0, 1.0);";
		}
	}
	if (rctx.compat.frontColor && isVS) {
		compatOss << "layout(location = " << COMPAT_COLOR_LOC << ") out vec4 _vk_v_Color;\n#define gl_FrontColor _vk_v_Color\n";
		mainPrologue += " _vk_v_Color = vec4(1.0);";
	} else if (rctx.compat.frontColor && isFS) {
		compatOss << "layout(location = " << COMPAT_COLOR_LOC << ") in vec4 _vk_v_Color;\n#define gl_Color _vk_v_Color\n";
	}
	if (isVS && rctx.compatInputs != 0u && !HasIdentToken(bodyStr, "gl_PointSize"))
		mainPrologue += " gl_PointSize = 1.0;";

	const auto addLooseUniform = [&](const char* type, const char* name) {
		outUsesDefaultUniforms = true;
		rctx.uboMask |= (1u << 16u);
		if (rctx.looseUniformIndex.find(name) == rctx.looseUniformIndex.end()) {
			rctx.looseUniformIndex[name] = rctx.looseUniforms.size();
			rctx.looseUniforms.push_back({ type, name, 1u, "" });
		}
	};
	if (isFS && rctx.compat.numTexCoords > 0u)
		addLooseUniform("float", VkGL4Runtime::COMPAT_POINT_SPRITE);
	for (const auto& cm : VkGL4Runtime::COMPAT_MATRICES) {
		const bool viaFtransform = isVS && std::strcmp(cm.glName, "gl_ModelViewProjectionMatrix") == 0 && HasIdentToken(bodyStr, "ftransform");
		if (!HasIdentToken(bodyStr, cm.glName) && !viaFtransform)
			continue;
		addLooseUniform("mat4", cm.uniform);
		compatOss << "#define " << cm.glName << " " << cm.uniform << "\n";
	}
	if (HasIdentToken(bodyStr, "gl_TextureMatrix")) {
		addLooseUniform("mat4", VkGL4Runtime::COMPAT_TEXTURE_MATRIX);
		compatOss << "mat4 _vk_texMat(int i) { return (i == 0) ? " << VkGL4Runtime::COMPAT_TEXTURE_MATRIX << " : mat4(1.0); }\n";
		for (size_t pos = bodyStr.find("gl_TextureMatrix"); pos != std::string::npos; pos = bodyStr.find("gl_TextureMatrix", pos)) {
			const size_t lb = bodyStr.find('[', pos);
			const size_t rb = (lb != std::string::npos) ? bodyStr.find(']', lb) : std::string::npos;
			if (rb == std::string::npos) break;
			bodyStr.replace(pos, rb - pos + 1u, "_vk_texMat(" + bodyStr.substr(lb + 1u, rb - lb - 1u) + ")");
		}
	}

	// Sampling functions that GLSL 4.60 core renamed
	static constexpr const char* kRenamedFuncs[][2] = {
		{ "texture2D", "texture" }, { "texture2DLod", "textureLod" }, { "texture2DProj", "textureProj" },
		{ "texture2DGrad", "textureGrad" }, { "texture2DGradARB", "textureGrad" }, { "texture2DLodEXT", "textureLod" },
		{ "textureQueryLOD", "textureQueryLod" },
	};
	for (const auto& rf : kRenamedFuncs) {
		if (HasIdentToken(bodyStr, rf[0]))
			compatOss << "#define " << rf[0] << " " << rf[1] << "\n";
	}
	// GL clamps the reference value of lookups in its fixed-point shadow map, so whatever lies beyond the map's depth
	// range is lit. Vulkan's map is floating-point, which is compared without clamping.
	if (std::any_of(rctx.samplers.begin(), rctx.samplers.end(), [](const VkGL4SamplerBinding& sb) { return sb.isShadow; })) {
		compatOss << "float _vk_shadowTex(sampler2DShadow s, vec3 c) { return texture(s, vec3(c.xy, clamp(c.z, 0.0, 1.0))); }\n"
		          << "float _vk_shadowProj(sampler2DShadow s, vec4 c) { return _vk_shadowTex(s, c.xyz / c.w); }\n";
		for (const VkGL4SamplerBinding& sb : rctx.samplers) {
			if (!sb.isShadow)
				continue;
			ReplaceShadowLookups(bodyStr, "texture", sb.name, "_vk_shadowTex");
			ReplaceShadowLookups(bodyStr, "textureProj", sb.name, "_vk_shadowProj");
		}
		compatOss << "#define shadow2D(s, c) vec4(_vk_shadowTex(s, c))\n"
		          << "#define shadow2DProj(s, c) vec4(_vk_shadowProj(s, c))\n";
	}
	if (rctx.glslVersion < 400 && HasIdentToken(bodyStr, "sample"))
		compatOss << "#define sample _vk_id_sample\n"; // a keyword since GLSL 4.00
	if (!isFS)
		InsertMainPrologue(bodyStr, mainPrologue);

	std::ostringstream finalOss;
	finalOss << versionLine;
	if (stageKind == SHADERC_KIND_VERTEX) {
		finalOss << "#define gl_VertexID gl_VertexIndex\n";
		if (hasDrawParams)
			finalOss << "#define gl_InstanceID (gl_InstanceIndex - gl_BaseInstance)\n";
		else
			finalOss << "#define gl_InstanceID gl_InstanceIndex\n";
	}
	if (stageKind == SHADERC_KIND_FRAGMENT && usesFragCoord) {
		finalOss << "layout(push_constant) uniform _VkGL4FragPC { float _vk_fragCoordFlipH; };\n"
		         << "vec4 _vk_gl_FragCoord() { return vec4(gl_FragCoord.x, (_vk_fragCoordFlipH > 0.0 ? (_vk_fragCoordFlipH - gl_FragCoord.y) : gl_FragCoord.y), gl_FragCoord.z, gl_FragCoord.w); }\n";
	}
	if (stageKind == SHADERC_KIND_FRAGMENT && bodyStr.find("gl_FragColor") != std::string::npos) {
		finalOss << "layout(location = 0) out vec4 _vk_gl_FragColor;\n#define gl_FragColor _vk_gl_FragColor\n";
		fsColorOutput = "_vk_gl_FragColor";
	} else if (stageKind == SHADERC_KIND_FRAGMENT && HasIdentToken(bodyStr, "gl_FragData")) {
		const uint32_t n = std::max(1u, MaxLiteralIndex(bodyStr, "gl_FragData", 1u));
		finalOss << "layout(location = 0) out vec4 _vk_gl_FragData[" << n << "];\n#define gl_FragData _vk_gl_FragData\n";
		fsColorOutput = "_vk_gl_FragData[0]";
	}
	finalOss << "//__VK_DEFAULT_UNIFORMS_BLOCK__\n";
	finalOss << compatOss.str();
	finalOss << bodyStr;
	if (isFinalPreRastStage && stageKind == SHADERC_KIND_VERTEX) {
		finalOss << "\nvoid main() {\n"
		         << "\t_vk_gl4_main();\n"
		         << "\tgl_Position.z = (gl_Position.z + gl_Position.w) * 0.5;\n"
		         << "}\n";
	}
	if (isFS) {
		finalOss << "\nlayout(constant_id = 0) const bool _vk_clampOutput = false;\n"
		         << "void main() {" << mainPrologue << "\n"
		         << "\t_vk_gl4_main();\n";
		if (!fsColorOutput.empty())
			finalOss << "\tif (_vk_clampOutput) " << fsColorOutput << " = clamp(" << fsColorOutput << ", 0.0, 1.0);\n";
		finalOss << "}\n";
	}
	return finalOss.str();
}

static VkPrimitiveTopology MapGLTopology(GLenum mode)
{
	switch (mode) {
		case GL_POINTS:                   return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
		case GL_LINES:                    return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
		case GL_LINE_STRIP:               return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
		case GL_LINE_LOOP:                return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
		case GL_TRIANGLES:                return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
		case GL_TRIANGLE_STRIP:           return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
		case GL_TRIANGLE_FAN:             return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
		case GL_LINES_ADJACENCY:          return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
		case GL_LINE_STRIP_ADJACENCY:     return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
		case GL_TRIANGLES_ADJACENCY:      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
		case GL_TRIANGLE_STRIP_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
		default:                          return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	}
}

static bool IsStripOrFanTopology(VkPrimitiveTopology topo)
{
	return topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP
		|| topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
		|| topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN
		|| topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
		|| topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
}

static VkBlendFactor MapGLBlendFactor(GLenum f)
{
	switch (f) {
		case GL_ZERO:                     return VK_BLEND_FACTOR_ZERO;
		case GL_ONE:                      return VK_BLEND_FACTOR_ONE;
		case GL_SRC_COLOR:                return VK_BLEND_FACTOR_SRC_COLOR;
		case GL_ONE_MINUS_SRC_COLOR:      return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
		case GL_DST_COLOR:                return VK_BLEND_FACTOR_DST_COLOR;
		case GL_ONE_MINUS_DST_COLOR:      return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
		case GL_SRC_ALPHA:                return VK_BLEND_FACTOR_SRC_ALPHA;
		case GL_ONE_MINUS_SRC_ALPHA:      return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
		case GL_DST_ALPHA:                return VK_BLEND_FACTOR_DST_ALPHA;
		case GL_ONE_MINUS_DST_ALPHA:      return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
		case GL_SRC_ALPHA_SATURATE:       return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
		case GL_SRC1_COLOR:               return VK_BLEND_FACTOR_SRC1_COLOR;
		case GL_ONE_MINUS_SRC1_COLOR:     return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
		case GL_SRC1_ALPHA:               return VK_BLEND_FACTOR_SRC1_ALPHA;
		case GL_ONE_MINUS_SRC1_ALPHA:     return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
		default:                          return VK_BLEND_FACTOR_ONE;
	}
}

static VkBlendOp MapGLBlendOp(GLenum op)
{
	switch (op) {
		case GL_FUNC_ADD:              return VK_BLEND_OP_ADD;
		case GL_FUNC_SUBTRACT:         return VK_BLEND_OP_SUBTRACT;
		case GL_FUNC_REVERSE_SUBTRACT: return VK_BLEND_OP_REVERSE_SUBTRACT;
		case GL_MIN:                   return VK_BLEND_OP_MIN;
		case GL_MAX:                   return VK_BLEND_OP_MAX;
		default:                       return VK_BLEND_OP_ADD;
	}
}

static VkCompareOp MapGLCompareOp(GLenum fn)
{
	switch (fn) {
		case GL_NEVER:    return VK_COMPARE_OP_NEVER;
		case GL_LESS:     return VK_COMPARE_OP_LESS;
		case GL_EQUAL:    return VK_COMPARE_OP_EQUAL;
		case GL_LEQUAL:   return VK_COMPARE_OP_LESS_OR_EQUAL;
		case GL_GREATER:  return VK_COMPARE_OP_GREATER;
		case GL_NOTEQUAL: return VK_COMPARE_OP_NOT_EQUAL;
		case GL_GEQUAL:   return VK_COMPARE_OP_GREATER_OR_EQUAL;
		case GL_ALWAYS:   return VK_COMPARE_OP_ALWAYS;
		default:          return VK_COMPARE_OP_LESS_OR_EQUAL;
	}
}

static VkStencilOp MapGLStencilOp(GLenum op)
{
	switch (op) {
		case GL_KEEP:      return VK_STENCIL_OP_KEEP;
		case GL_ZERO:      return VK_STENCIL_OP_ZERO;
		case GL_REPLACE:   return VK_STENCIL_OP_REPLACE;
		case GL_INCR:      return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
		case GL_DECR:      return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
		case GL_INVERT:    return VK_STENCIL_OP_INVERT;
		case GL_INCR_WRAP: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
		case GL_DECR_WRAP: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
		default:           return VK_STENCIL_OP_KEEP;
	}
}

static VkFormat DecodeVertexFormat(uint8_t idx)
{
	static constexpr VkFormat kFmts[] = {
		VK_FORMAT_R32_SFLOAT,           // 0
		VK_FORMAT_R32G32_SFLOAT,        // 1
		VK_FORMAT_R32G32B32_SFLOAT,     // 2
		VK_FORMAT_R32G32B32A32_SFLOAT,  // 3
		VK_FORMAT_R32_SINT,             // 4
		VK_FORMAT_R32G32_SINT,          // 5
		VK_FORMAT_R32G32B32_SINT,       // 6
		VK_FORMAT_R32G32B32A32_SINT,    // 7
		VK_FORMAT_R32_UINT,             // 8
		VK_FORMAT_R32G32_UINT,          // 9
		VK_FORMAT_R32G32B32_UINT,       // 10
		VK_FORMAT_R32G32B32A32_UINT,    // 11
		VK_FORMAT_R16_SFLOAT,           // 12
		VK_FORMAT_R16G16_SFLOAT,        // 13
		VK_FORMAT_R16G16B16A16_SFLOAT,  // 14
		VK_FORMAT_R8_UNORM,             // 15
		VK_FORMAT_R8G8_UNORM,           // 16
		VK_FORMAT_R8G8B8A8_UNORM,       // 17
		VK_FORMAT_R8_UINT,              // 18
		VK_FORMAT_R8G8_UINT,            // 19
		VK_FORMAT_R8G8B8A8_UINT,        // 20
		VK_FORMAT_R8_SNORM,             // 21
		VK_FORMAT_R8G8_SNORM,           // 22
		VK_FORMAT_R8G8B8A8_SNORM,       // 23
		VK_FORMAT_R8_SINT,              // 24
		VK_FORMAT_R8G8_SINT,            // 25
		VK_FORMAT_R8G8B8A8_SINT,        // 26
		VK_FORMAT_R16_UNORM,            // 27
		VK_FORMAT_R16G16_UNORM,         // 28
		VK_FORMAT_R16G16B16A16_UNORM,   // 29
		VK_FORMAT_R16_UINT,             // 30
		VK_FORMAT_R16G16_UINT,          // 31
		VK_FORMAT_R16G16B16A16_UINT,    // 32
		VK_FORMAT_R16_SNORM,            // 33
		VK_FORMAT_R16G16_SNORM,         // 34
		VK_FORMAT_R16G16B16A16_SNORM,   // 35
		VK_FORMAT_R16_SINT,             // 36
		VK_FORMAT_R16G16_SINT,          // 37
		VK_FORMAT_R16G16B16A16_SINT,    // 38
	};
	if (idx < (sizeof(kFmts) / sizeof(kFmts[0])))
		return kFmts[idx];
	return VK_FORMAT_R32G32B32A32_SFLOAT;
}

} // anonymous namespace

bool VkGL4Runtime::LoadShaderc()
{
	if (shadercAvailable)
		return true;

	std::vector<std::string> candidates;
#ifndef _WIN32
	char exePath[1024]{};
	const ssize_t n = ::readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
	if (n > 0) {
		exePath[n] = '\0';
		std::string exeDir(exePath);
		const size_t sl = exeDir.rfind('/');
		if (sl != std::string::npos) {
			exeDir.resize(sl);
			candidates.push_back(exeDir + "/libshaderc_shared.so.1");
			candidates.push_back(exeDir + "/libshaderc_shared.so");
			candidates.push_back(exeDir + "/../lib/libshaderc_shared.so.1");
		}
	}
	if (const char* sdk = std::getenv("VULKAN_SDK"); sdk && sdk[0]) {
		candidates.push_back(std::string(sdk) + "/lib/libshaderc_shared.so.1");
		candidates.push_back(std::string(sdk) + "/lib/libshaderc_shared.so");
	}
	if (const char* home = std::getenv("HOME"); home && home[0]) {
		std::error_code ec;
		std::filesystem::path sdkRoot = std::filesystem::path(home) / "vulkan-sdk";
		if (std::filesystem::exists(sdkRoot, ec)) {
			for (const auto& entry : std::filesystem::directory_iterator(sdkRoot, ec)) {
				auto p = entry.path() / "x86_64" / "lib" / "libshaderc_shared.so.1";
				if (std::filesystem::exists(p, ec))
					candidates.push_back(p.string());
			}
		}
	}
	candidates.push_back("libshaderc_shared.so.1");
	candidates.push_back("libshaderc_shared.so");
	candidates.push_back("libshaderc.so.1"); // Debian and Ubuntu
	candidates.push_back("/usr/lib/x86_64-linux-gnu/libshaderc_shared.so.1");
	candidates.push_back("/usr/lib/libshaderc_shared.so.1");

	std::string loadedPath;
	for (const auto& path : candidates) {
		shadercLib = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (shadercLib != nullptr) {
			loadedPath = path;
			break;
		}
	}
	if (!shadercLib) {
		LOG_L(L_WARNING, "[VkGL4Runtime] libshaderc_shared.so.1 not found; GL4 LuaShader compilation disabled");
		return false;
	}
	auto loadSym = [&](auto& fn, const char* name) -> bool {
		fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(::dlsym(shadercLib, name));
		return fn != nullptr;
	};
#else
	shadercLib = ::LoadLibraryA("shaderc_shared.dll");
	if (!shadercLib) return false;
	std::string loadedPath = "shaderc_shared.dll";
	auto loadSym = [&](auto& fn, const char* name) -> bool {
		fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(::GetProcAddress(static_cast<HMODULE>(shadercLib), name));
		return fn != nullptr;
	};
#endif

	bool ok = true;
	ok &= loadSym(gSc.compiler_initialize, "shaderc_compiler_initialize");
	ok &= loadSym(gSc.compiler_release, "shaderc_compiler_release");
	ok &= loadSym(gSc.compile_options_initialize, "shaderc_compile_options_initialize");
	ok &= loadSym(gSc.compile_options_release, "shaderc_compile_options_release");
	ok &= loadSym(gSc.compile_options_set_optimization_level, "shaderc_compile_options_set_optimization_level");
	ok &= loadSym(gSc.compile_options_set_target_env, "shaderc_compile_options_set_target_env");
	ok &= loadSym(gSc.compile_options_set_auto_map_locations, "shaderc_compile_options_set_auto_map_locations");
	ok &= loadSym(gSc.compile_options_set_vulkan_rules_relaxed, "shaderc_compile_options_set_vulkan_rules_relaxed");
	ok &= loadSym(gSc.compile_into_spv, "shaderc_compile_into_spv");
	ok &= loadSym(gSc.compile_into_preprocessed_text, "shaderc_compile_into_preprocessed_text");
	ok &= loadSym(gSc.result_release, "shaderc_result_release");
	ok &= loadSym(gSc.result_get_length, "shaderc_result_get_length");
	ok &= loadSym(gSc.result_get_compilation_status, "shaderc_result_get_compilation_status");
	ok &= loadSym(gSc.result_get_bytes, "shaderc_result_get_bytes");
	ok &= loadSym(gSc.result_get_error_message, "shaderc_result_get_error_message");

	if (!ok) {
		LOG_L(L_WARNING, "[VkGL4Runtime] Loaded %s but missing required shaderc symbols", loadedPath.c_str());
		UnloadShaderc();
		return false;
	}

	shadercCompiler = gSc.compiler_initialize();
	if (!shadercCompiler) {
		UnloadShaderc();
		return false;
	}
	shadercAvailable = true;
	LOG("[VkGL4Runtime] Loaded shaderc compiler (%s) — Native Vulkan 1.4 GL4 LuaShader enabled!", loadedPath.c_str());
	return true;
}

void VkGL4Runtime::UnloadShaderc()
{
	if (shadercCompiler && gSc.compiler_release) {
		gSc.compiler_release(shadercCompiler);
		shadercCompiler = nullptr;
	}
	if (shadercLib) {
#ifndef _WIN32
		::dlclose(shadercLib);
#else
		::FreeLibrary(static_cast<HMODULE>(shadercLib));
#endif
		shadercLib = nullptr;
	}
	shadercAvailable = false;
}

/*
 * Init
 *    Dynamically loads libshaderc, prepares the persistent SPIR-V cache
 *    directory, builds descriptor set layouts and the shared pipeline
 *    layout (3 sets + 4-byte fragment push constant), creates fallback
 *    buffers/shadow depth textures, and allocates per-frame ring buffers
 *    and descriptor pools.
 */
bool VkGL4Runtime::Init(const VkContext& ctx)
{
	if (initialized)
		return true;
	if (!ctx.initialized)
		return false;

	LoadShaderc();

	// Prepare persistent on-disk SPIR-V cache directory
	try {
		std::string cacheBase = dataDirsAccess.LocateDir("cache", FileQueryFlags::WRITE | FileQueryFlags::CREATE_DIRS);
		if (!cacheBase.empty()) {
			spvCacheDir = cacheBase + "/vk_gl4_spv";
			std::error_code ec;
			std::filesystem::create_directories(spvCacheDir, ec);
		}
	} catch (...) {
		spvCacheDir.clear();
	}

	minUboAlign  = std::max<VkDeviceSize>(256u, ctx.deviceProps.limits.minUniformBufferOffsetAlignment);
	minSsboAlign = std::max<VkDeviceSize>(256u, ctx.deviceProps.limits.minStorageBufferOffsetAlignment);

	const VkShaderStageFlags allStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT
		| (ctx.hasGeometryShader ? VK_SHADER_STAGE_GEOMETRY_BIT : 0u);
	partialBindEnabled = ctx.hasBindless;

	// Set 0: 17 UBOs (0..15 GL UBOs + 16 _VkDefaultUniforms)
	{
		VkDescriptorSetLayoutBinding binds[MAX_UBOS]{};
		VkDescriptorBindingFlags bFlags[MAX_UBOS]{};
		for (uint32_t i = 0; i < MAX_UBOS; ++i) {
			binds[i].binding = i;
			binds[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			binds[i].descriptorCount = 1;
			binds[i].stageFlags = allStages;
			bFlags[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
		}
		VkDescriptorSetLayoutBindingFlagsCreateInfo bfCi{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO };
		bfCi.bindingCount = MAX_UBOS;
		bfCi.pBindingFlags = bFlags;
		VkDescriptorSetLayoutCreateInfo ci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
		ci.pNext = partialBindEnabled ? &bfCi : nullptr;
		ci.bindingCount = MAX_UBOS;
		ci.pBindings = binds;
		if (ctx.fn.vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, &uboSetLayout) != VK_SUCCESS) {
			Destroy(ctx);
			return false;
		}
	}

	// Set 1: 16 SSBOs (0..15 GL SSBOs)
	{
		VkDescriptorSetLayoutBinding binds[MAX_SSBOS]{};
		VkDescriptorBindingFlags bFlags[MAX_SSBOS]{};
		for (uint32_t i = 0; i < MAX_SSBOS; ++i) {
			binds[i].binding = i;
			binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			binds[i].descriptorCount = 1;
			binds[i].stageFlags = allStages;
			bFlags[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
		}
		VkDescriptorSetLayoutBindingFlagsCreateInfo bfCi{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO };
		bfCi.bindingCount = MAX_SSBOS;
		bfCi.pBindingFlags = bFlags;
		VkDescriptorSetLayoutCreateInfo ci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
		ci.pNext = partialBindEnabled ? &bfCi : nullptr;
		ci.bindingCount = MAX_SSBOS;
		ci.pBindings = binds;
		if (ctx.fn.vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, &ssboSetLayout) != VK_SUCCESS) {
			Destroy(ctx);
			return false;
		}
	}

	// Set 2: 16 Combined Image Samplers (0..15 shader samplers)
	{
		VkDescriptorSetLayoutBinding binds[MAX_SAMPLERS]{};
		VkDescriptorBindingFlags bFlags[MAX_SAMPLERS]{};
		for (uint32_t i = 0; i < MAX_SAMPLERS; ++i) {
			binds[i].binding = i;
			binds[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			binds[i].descriptorCount = 1;
			binds[i].stageFlags = allStages;
			bFlags[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
		}
		VkDescriptorSetLayoutBindingFlagsCreateInfo bfCi{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO };
		bfCi.bindingCount = MAX_SAMPLERS;
		bfCi.pBindingFlags = bFlags;
		VkDescriptorSetLayoutCreateInfo ci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
		ci.pNext = partialBindEnabled ? &bfCi : nullptr;
		ci.bindingCount = MAX_SAMPLERS;
		ci.pBindings = binds;
		if (ctx.fn.vkCreateDescriptorSetLayout(ctx.device, &ci, nullptr, &samplerSetLayout) != VK_SUCCESS) {
			Destroy(ctx);
			return false;
		}
	}

	VkDescriptorSetLayout layouts[3] = { uboSetLayout, ssboSetLayout, samplerSetLayout };
	VkPushConstantRange fragPcRange{};
	fragPcRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	fragPcRange.offset = 0;
	fragPcRange.size = sizeof(float);
	VkPipelineLayoutCreateInfo plCi{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	plCi.setLayoutCount = 3;
	plCi.pSetLayouts = layouts;
	plCi.pushConstantRangeCount = 1;
	plCi.pPushConstantRanges = &fragPcRange;
	if (ctx.fn.vkCreatePipelineLayout(ctx.device, &plCi, nullptr, &pipeLayout) != VK_SUCCESS) {
		Destroy(ctx);
		return false;
	}

	VkPipelineCacheCreateInfo pcCi{ VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
	ctx.fn.vkCreatePipelineCache(ctx.device, &pcCi, nullptr, &pipeCache);

	// 4 KB zeroed dummy buffer for unbound UBO/SSBO slots
	const VkBufferUsageFlags ringUsage =
		VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
		| VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	const VkMemoryPropertyFlags hostMem =
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

	if (!CreateBuffer(ctx, 4096u, ringUsage, hostMem, true, dummyBuf)) {
		Destroy(ctx);
		return false;
	}
	std::memset(dummyBuf.mapped, 0, 4096u);

	if (ctx.fn.vkGetDeviceProcAddr) {
		cmdSetStencilCompareMask = reinterpret_cast<PFN_vkCmdSetStencilCompareMask>(
			ctx.fn.vkGetDeviceProcAddr(ctx.device, "vkCmdSetStencilCompareMask"));
		cmdSetStencilWriteMask = reinterpret_cast<PFN_vkCmdSetStencilWriteMask>(
			ctx.fn.vkGetDeviceProcAddr(ctx.device, "vkCmdSetStencilWriteMask"));
		cmdSetStencilReference = reinterpret_cast<PFN_vkCmdSetStencilReference>(
			ctx.fn.vkGetDeviceProcAddr(ctx.device, "vkCmdSetStencilReference"));
	}

	// 1x1 D32_SFLOAT depth=1.0 + comparison sampler so sampler2DShadow bindings stay valid without sampling screen depth
	if (CreateImage2D(ctx, { 1u, 1u }, VK_FORMAT_D32_SFLOAT,
		VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
		VK_IMAGE_ASPECT_DEPTH_BIT, dummyDepthOneImg))
	{
		auto cmdClearDepthStencil = ctx.fn.vkGetDeviceProcAddr
			? reinterpret_cast<PFN_vkCmdClearDepthStencilImage>(
				ctx.fn.vkGetDeviceProcAddr(ctx.device, "vkCmdClearDepthStencilImage"))
			: nullptr;
		if (cmdClearDepthStencil) {
			VkCommandBuffer cmd = ctx.BeginOneShot();
			if (cmd != VK_NULL_HANDLE) {
				ctx.TransitionImage(
					cmd, dummyDepthOneImg.image, VK_IMAGE_ASPECT_DEPTH_BIT,
					VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
				);
				VkClearDepthStencilValue clearVal{ 1.0f, 0u };
				VkImageSubresourceRange range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
				cmdClearDepthStencil(cmd, dummyDepthOneImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearVal, 1, &range);
				ctx.TransitionImage(
					cmd, dummyDepthOneImg.image, VK_IMAGE_ASPECT_DEPTH_BIT,
					VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
					VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
					VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
				);
				ctx.EndOneShot(cmd);
			}
		}
	}
	if (ctx.fn.vkCreateSampler) {
		VkSamplerCreateInfo sci{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
		sci.magFilter = VK_FILTER_LINEAR;
		sci.minFilter = VK_FILTER_LINEAR;
		sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
		// Outside the shadow map everything is lit, as in ShadowHandler.cpp
		sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
		sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
		sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
		sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
		sci.compareEnable = VK_TRUE;
		sci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
		sci.maxLod = 1.0f;
		if (ctx.fn.vkCreateSampler(ctx.device, &sci, nullptr, &shadowFallbackSampler) != VK_SUCCESS)
			shadowFallbackSampler = VK_NULL_HANDLE;
	}

	for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
		if (!CreateBuffer(ctx, RING_BYTES, ringUsage, hostMem, true, ringBufs[f])) {
			Destroy(ctx);
			return false;
		}
		VkDescriptorPoolSize sizes[3]{};
		sizes[0] = { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, MAX_DESC_SETS_PER_FRAME * MAX_UBOS };
		sizes[1] = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAX_DESC_SETS_PER_FRAME * MAX_SSBOS };
		sizes[2] = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MAX_DESC_SETS_PER_FRAME * MAX_SAMPLERS };
		VkDescriptorPoolCreateInfo dpCi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
		dpCi.maxSets = MAX_DESC_SETS_PER_FRAME * 3u;
		dpCi.poolSizeCount = 3;
		dpCi.pPoolSizes = sizes;
		if (ctx.fn.vkCreateDescriptorPool(ctx.device, &dpCi, nullptr, &frameDescPools[f]) != VK_SUCCESS) {
			Destroy(ctx);
			return false;
		}
	}

	if (partialBindEnabled) {
		VkDescriptorPoolSize emptySizes[3] = {
			{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, MAX_UBOS },
			{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAX_SSBOS },
			{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MAX_SAMPLERS },
		};
		VkDescriptorPoolCreateInfo epCi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
		epCi.maxSets = 3u;
		epCi.poolSizeCount = 3u;
		epCi.pPoolSizes = emptySizes;
		if (ctx.fn.vkCreateDescriptorPool(ctx.device, &epCi, nullptr, &emptyDescPool) == VK_SUCCESS) {
			VkDescriptorSet emptySets[3]{};
			VkDescriptorSetAllocateInfo ea{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
			ea.descriptorPool = emptyDescPool;
			ea.descriptorSetCount = 3u;
			ea.pSetLayouts = layouts;
			if (ctx.fn.vkAllocateDescriptorSets(ctx.device, &ea, emptySets) == VK_SUCCESS) {
				emptyUboSet = emptySets[0];
				emptySsboSet = emptySets[1];
				emptySamplerSet = emptySets[2];
			}
		}
	}

	initialized = true;
	return true;
}

void VkGL4Runtime::Destroy(const VkContext& ctx)
{
	if (ctx.device != VK_NULL_HANDLE) {
		if (ctx.fn.vkDeviceWaitIdle)
			ctx.fn.vkDeviceWaitIdle(ctx.device);

		for (auto& kv : programs) {
			for (auto& pk : kv.second.pipelines) {
				if (pk.second != VK_NULL_HANDLE)
					ctx.fn.vkDestroyPipeline(ctx.device, pk.second, nullptr);
			}
			if (kv.second.vertMod != VK_NULL_HANDLE) ctx.fn.vkDestroyShaderModule(ctx.device, kv.second.vertMod, nullptr);
			if (kv.second.geomMod != VK_NULL_HANDLE) ctx.fn.vkDestroyShaderModule(ctx.device, kv.second.geomMod, nullptr);
			if (kv.second.fragMod != VK_NULL_HANDLE) ctx.fn.vkDestroyShaderModule(ctx.device, kv.second.fragMod, nullptr);
		}
		programs.clear();
		retiredPrograms.clear();

		for (auto& sb : staticBufs) {
			DestroyBuffer(ctx, sb.second.buf);
		}
		staticBufs.clear();

		for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
			for (VkPipeline p : deferredPipelines[f])
				if (p != VK_NULL_HANDLE) ctx.fn.vkDestroyPipeline(ctx.device, p, nullptr);
			deferredPipelines[f].clear();
			for (VkShaderModule m : deferredModules[f])
				if (m != VK_NULL_HANDLE) ctx.fn.vkDestroyShaderModule(ctx.device, m, nullptr);
			deferredModules[f].clear();
			for (auto& b : deferredBuffers[f])
				DestroyBuffer(ctx, b.buf);
			deferredBuffers[f].clear();

			if (frameDescPools[f] != VK_NULL_HANDLE) {
				ctx.fn.vkDestroyDescriptorPool(ctx.device, frameDescPools[f], nullptr);
				frameDescPools[f] = VK_NULL_HANDLE;
			}
			DestroyBuffer(ctx, ringBufs[f]);
		}
		if (emptyDescPool != VK_NULL_HANDLE) {
			ctx.fn.vkDestroyDescriptorPool(ctx.device, emptyDescPool, nullptr);
			emptyDescPool = VK_NULL_HANDLE;
		}
		emptyUboSet = VK_NULL_HANDLE;
		emptySsboSet = VK_NULL_HANDLE;
		emptySamplerSet = VK_NULL_HANDLE;
		partialBindEnabled = false;
		for (auto& b : freeLargeBufs)
			DestroyBuffer(ctx, b.buf);
		freeLargeBufs.clear();
		DestroyBuffer(ctx, dummyBuf);
		if (shadowFallbackSampler != VK_NULL_HANDLE) {
			ctx.fn.vkDestroySampler(ctx.device, shadowFallbackSampler, nullptr);
			shadowFallbackSampler = VK_NULL_HANDLE;
		}
		DestroyImage(ctx, dummyDepthOneImg);
		cmdSetStencilCompareMask = nullptr;
		cmdSetStencilWriteMask = nullptr;
		cmdSetStencilReference = nullptr;

		if (pipeCache != VK_NULL_HANDLE) { ctx.fn.vkDestroyPipelineCache(ctx.device, pipeCache, nullptr); pipeCache = VK_NULL_HANDLE; }
		if (pipeLayout != VK_NULL_HANDLE) { ctx.fn.vkDestroyPipelineLayout(ctx.device, pipeLayout, nullptr); pipeLayout = VK_NULL_HANDLE; }
		if (uboSetLayout != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorSetLayout(ctx.device, uboSetLayout, nullptr); uboSetLayout = VK_NULL_HANDLE; }
		if (ssboSetLayout != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorSetLayout(ctx.device, ssboSetLayout, nullptr); ssboSetLayout = VK_NULL_HANDLE; }
		if (samplerSetLayout != VK_NULL_HANDLE) { ctx.fn.vkDestroyDescriptorSetLayout(ctx.device, samplerSetLayout, nullptr); samplerSetLayout = VK_NULL_HANDLE; }
	}
	queuedDraws.clear();
	frameBufCache.clear();
	UnloadShaderc();
	initialized = false;
}

/*
 * BeginFrame
 *    Advances to the next frame slot after the caller has waited on its
 *    GPU fence.  Resets the ring cursor, descriptor pool, and per-frame
 *    buffer cache, and destroys pipelines/modules/buffers that were
 *    retired MAX_FRAMES_IN_FLIGHT frames ago.
 */
void VkGL4Runtime::BeginFrame(const VkContext& ctx, uint32_t frameIdx)
{
	if (!initialized) return;
	activeFrame = frameIdx % MAX_FRAMES_IN_FLIGHT;
	ringCursor = 0;
	queuedDraws.clear();
	frameBufCache.clear();

	if (frameDescPools[activeFrame] != VK_NULL_HANDLE && ctx.fn.vkResetDescriptorPool != nullptr) {
		ctx.fn.vkResetDescriptorPool(ctx.device, frameDescPools[activeFrame], 0);
	}
	++frameNumber;
	// Retire deleted program objects from MAX_FRAMES_IN_FLIGHT frames ago
	for (VkPipeline p : deferredPipelines[activeFrame]) {
		if (p != VK_NULL_HANDLE) ctx.fn.vkDestroyPipeline(ctx.device, p, nullptr);
	}
	deferredPipelines[activeFrame].clear();
	for (VkShaderModule m : deferredModules[activeFrame]) {
		if (m != VK_NULL_HANDLE) ctx.fn.vkDestroyShaderModule(ctx.device, m, nullptr);
	}
	deferredModules[activeFrame].clear();
	for (auto& b : deferredBuffers[activeFrame]) {
		if (b.buf.buffer != VK_NULL_HANDLE && b.buf.size >= VkGL4BufferRef::LARGE_SIZE && freeLargeBufs.size() < 8u) {
			freeLargeBufs.push_back(b);
		} else {
			DestroyBuffer(ctx, b.buf);
		}
	}
	deferredBuffers[activeFrame].clear();
	for (uint32_t retiredId : retiredPrograms)
		DeleteProgram(ctx, retiredId);
	retiredPrograms.clear();
}

void VkGL4Runtime::NotifyBufferDeleted(uint32_t glBufId)
{
	bufferVersions.erase(glBufId);
	auto it = staticBufs.find(glBufId);
	if (it != staticBufs.end()) {
		if (it->second.buf.buffer != VK_NULL_HANDLE)
			deferredBuffers[activeFrame].push_back(it->second);
		staticBufs.erase(it);
	}
}

bool VkGL4Runtime::PreprocessGLSL(const std::string& src, int shadercKind, std::string& outPreprocessed, std::string& outErr)
{
	if (!shadercAvailable || !shadercCompiler) {
		outErr = "shaderc not loaded";
		return false;
	}
	const std::string norm = NormalizeVersionAndExtensionsForPreprocess(src);
	shaderc_compile_options_t opts = gSc.compile_options_initialize();
	gSc.compile_options_set_target_env(opts, SHADERC_TARGET_VULKAN, SHADERC_ENV_VULKAN_1_3);
	gSc.compile_options_set_vulkan_rules_relaxed(opts, true);

	shaderc_compilation_result_t res = gSc.compile_into_preprocessed_text(
		shadercCompiler, norm.c_str(), norm.size(), shadercKind, "lua_gl4.glsl", "main", opts
	);
	gSc.compile_options_release(opts);
	if (!res) {
		outErr = "shaderc preprocess returned null";
		return false;
	}
	const int status = gSc.result_get_compilation_status(res);
	if (status != SHADERC_STATUS_SUCCESS) {
		const char* err = gSc.result_get_error_message(res);
		outErr = err ? err : "preprocess failed";
		gSc.result_release(res);
		return false;
	}
	outPreprocessed.assign(gSc.result_get_bytes(res), gSc.result_get_length(res));
	gSc.result_release(res);
	return true;
}

bool VkGL4Runtime::CompileGLSLToSpv(const std::string& glsl, int shadercKind, const char* tag, std::vector<uint32_t>& outSpv, std::string& outErr)
{
	// Check on-disk SPIR-V cache first (keyed by compiler ABI version + stage + rewritten GLSL hash)
	static constexpr uint64_t kCacheSalt = 0x564B474C34563033ull; // "VKGL4V03"
	struct SpvCacheHeader {
		uint32_t magic;
		uint32_t wordCount;
		uint64_t payloadHash;
	};
	static constexpr uint32_t kSpvCacheMagic = 0x56505352u; // "RSPV"
	const uint64_t h = Fnv1a64(glsl.data(), glsl.size(), kCacheSalt ^ static_cast<uint64_t>(shadercKind * 1315423911u));
	std::string cacheFile;
	if (!spvCacheDir.empty()) {
		cacheFile = spvCacheDir + "/" + Hex64(h) + ".rspv";
		std::ifstream ifs(cacheFile, std::ios::binary | std::ios::ate);
		if (ifs.is_open()) {
			const auto sz = ifs.tellg();
			if (sz >= static_cast<std::streamoff>(sizeof(SpvCacheHeader) + 20u)) {
				ifs.seekg(0);
				SpvCacheHeader hdr{};
				ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
				const size_t payloadBytes = static_cast<size_t>(hdr.wordCount) * 4u;
				if (ifs.good() && hdr.magic == kSpvCacheMagic && hdr.wordCount >= 5u
					&& sizeof(SpvCacheHeader) + payloadBytes == static_cast<size_t>(sz))
				{
					outSpv.resize(hdr.wordCount);
					ifs.read(reinterpret_cast<char*>(outSpv.data()), static_cast<std::streamsize>(payloadBytes));
					if (ifs.good() && outSpv[0] == 0x07230203u
						&& Fnv1a64(outSpv.data(), payloadBytes, kCacheSalt) == hdr.payloadHash)
						return true;
				}
			}
		}
	}

	shaderc_compile_options_t opts = gSc.compile_options_initialize();
	gSc.compile_options_set_target_env(opts, SHADERC_TARGET_VULKAN, SHADERC_ENV_VULKAN_1_3);
	gSc.compile_options_set_optimization_level(opts, SHADERC_OPT_PERFORMANCE);
	gSc.compile_options_set_auto_map_locations(opts, true);
	gSc.compile_options_set_vulkan_rules_relaxed(opts, true);

	shaderc_compilation_result_t res = gSc.compile_into_spv(
		shadercCompiler, glsl.c_str(), glsl.size(), shadercKind, tag, "main", opts
	);
	gSc.compile_options_release(opts);
	if (!res) {
		outErr = "shaderc compile returned null";
		return false;
	}
	const int status = gSc.result_get_compilation_status(res);
	if (status != SHADERC_STATUS_SUCCESS) {
		const char* err = gSc.result_get_error_message(res);
		outErr = err ? err : "shaderc compilation failed";
		gSc.result_release(res);
		return false;
	}
	const size_t bytes = gSc.result_get_length(res);
	if (bytes < 20 || (bytes % 4) != 0) {
		outErr = "invalid SPIR-V size";
		gSc.result_release(res);
		return false;
	}
	outSpv.resize(bytes / 4u);
	std::memcpy(outSpv.data(), gSc.result_get_bytes(res), bytes);
	gSc.result_release(res);

	if (!cacheFile.empty()) {
		static std::atomic<uint64_t> tmpSeq{ 0 };
		const std::string tmpFile = cacheFile + ".tmp." + std::to_string(tmpSeq.fetch_add(1, std::memory_order_relaxed));
		SpvCacheHeader hdr{};
		hdr.magic = kSpvCacheMagic;
		hdr.wordCount = static_cast<uint32_t>(outSpv.size());
		hdr.payloadHash = Fnv1a64(outSpv.data(), bytes, kCacheSalt);
		std::ofstream ofs(tmpFile, std::ios::binary | std::ios::trunc);
		if (ofs.is_open()) {
			ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
			ofs.write(reinterpret_cast<const char*>(outSpv.data()), static_cast<std::streamsize>(bytes));
			ofs.close();
			if (ofs.good()) {
				if (std::rename(tmpFile.c_str(), cacheFile.c_str()) != 0)
					std::remove(tmpFile.c_str());
			} else {
				std::remove(tmpFile.c_str());
			}
		}
	}
	return true;
}

/*
 * LinkProgram
 *    Preprocesses vertex, optional geometry, and fragment stages, rewrites
 *    them for Vulkan, builds the shared _VkDefaultUniforms std140 block,
 *    compiles each stage to SPIR-V (using the on-disk cache), and creates
 *    the Vulkan shader modules for the program.
 */
bool VkGL4Runtime::LinkProgram(
	const VkContext& ctx,
	uint32_t progId,
	const std::string& origVertSrc,
	const std::string& geomSrc,
	const std::string& fragSrc,
	std::unordered_map<std::string, int32_t>& attribLocs,
	std::string& outLog
)
{
	DeleteProgram(ctx, progId);
	if (!initialized || !shadercAvailable) {
		outLog = "VkGL4Runtime shaderc unavailable";
		return false;
	}
	if (fragSrc.empty()) {
		outLog = "Missing fragment stage";
		return false;
	}
	// What OpenGL's fixed-function vertex stage does for programs without a vertex shader
	static const std::string kFixedFuncVert =
		"#version 150 compatibility\n"
		"void main() {\n"
		"	gl_TexCoord[0] = gl_TextureMatrix[0] * gl_MultiTexCoord0;\n"
		"	gl_TexCoord[1] = gl_MultiTexCoord1;\n"
		"	gl_FrontColor = gl_Color;\n"
		"	gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;\n"
		"}\n";
	const std::string& vertSrc = origVertSrc.empty() ? kFixedFuncVert : origVertSrc;
	const bool hasGeom = !geomSrc.empty();
	if (hasGeom && !ctx.hasGeometryShader) {
		outLog = "GPU lacks Vulkan geometryShader feature";
		return false;
	}

	// Step 1: Preprocess all stages with shaderc so all #defines/#ifdefs/comments are 100% resolved
	std::string preVert, preGeom, preFrag;
	if (!PreprocessGLSL(vertSrc, SHADERC_KIND_VERTEX, preVert, outLog)) {
		outLog = "[VS preprocess] " + outLog;
		return false;
	}
	if (hasGeom && !PreprocessGLSL(geomSrc, SHADERC_KIND_GEOMETRY, preGeom, outLog)) {
		outLog = "[GS preprocess] " + outLog;
		return false;
	}
	if (!PreprocessGLSL(fragSrc, SHADERC_KIND_FRAGMENT, preFrag, outLog)) {
		outLog = "[FS preprocess] " + outLog;
		return false;
	}

	// Step 2: Rewrite OpenGL 4.x GLSL -> Vulkan 1.3 GLSL with shared UBO/SSBO/Sampler/Varying layouts
	Program prog{};
	prog.id = progId;
	prog.hasGeom = hasGeom;

	std::vector<LooseUniformDecl> looseUniforms;
	std::unordered_map<std::string, size_t> looseUniformIndex;
	std::unordered_map<std::string, size_t> samplerIndex;

	std::unordered_map<std::string, uint32_t> emptyMap;
	uint32_t dummyLoc = 0;
	std::unordered_map<std::string, uint32_t> vsOutMap;
	uint32_t vsOutNext = 0;
	std::unordered_map<std::string, uint32_t> gsOutMap;
	uint32_t gsOutNext = 0;

	const bool needZRemap = (globalRendering != nullptr && !globalRendering->supportClipSpaceControl);
	bool vsUsesDef = false, gsUsesDef = false, fsUsesDef = false;
	std::string unsupportedSamplerType;
	CompatVaryings compat;
	compat.numTexCoords = std::max(
		MaxLiteralIndex(preVert, "gl_TexCoord", MAX_COMPAT_TEXCOORDS),
		MaxLiteralIndex(preFrag, "gl_TexCoord", MAX_COMPAT_TEXCOORDS));
	compat.frontColor = HasIdentToken(preVert, "gl_FrontColor") || HasIdentToken(preFrag, "gl_Color");
	if (compat.numTexCoords > MAX_COMPAT_TEXCOORDS || (hasGeom && (compat.numTexCoords > 0u || compat.frontColor))) {
		outLog = "Unsupported use of compatibility-profile varyings";
		return false;
	}
	StageRewriteCtx vsCtx{
		looseUniforms, looseUniformIndex, prog.samplers, samplerIndex,
		prog.uboMask, prog.ssboMask, prog.samplerMask,
		emptyMap, dummyLoc, vsOutMap, vsOutNext, unsupportedSamplerType,
		attribLocs, compat, prog.compatInputs, ParseGlslVersion(vertSrc)
	};
	std::string vkVert = RewritePreprocessedStage(preVert, SHADERC_KIND_VERTEX, needZRemap && !hasGeom, ctx.hasShaderDrawParameters, vsCtx, vsUsesDef);

	std::string vkGeom;
	if (hasGeom) {
		StageRewriteCtx gsCtx{
			looseUniforms, looseUniformIndex, prog.samplers, samplerIndex,
			prog.uboMask, prog.ssboMask, prog.samplerMask,
			vsOutMap, vsOutNext, gsOutMap, gsOutNext, unsupportedSamplerType,
			attribLocs, compat, prog.compatInputs, ParseGlslVersion(geomSrc)
		};
		vkGeom = RewritePreprocessedStage(preGeom, SHADERC_KIND_GEOMETRY, needZRemap, ctx.hasShaderDrawParameters, gsCtx, gsUsesDef);
	}

	StageRewriteCtx fsCtx{
		looseUniforms, looseUniformIndex, prog.samplers, samplerIndex,
		prog.uboMask, prog.ssboMask, prog.samplerMask,
		hasGeom ? gsOutMap : vsOutMap, hasGeom ? gsOutNext : vsOutNext,
		emptyMap, dummyLoc, unsupportedSamplerType,
		attribLocs, compat, prog.compatInputs, ParseGlslVersion(fragSrc)
	};
	std::string vkFrag = RewritePreprocessedStage(preFrag, SHADERC_KIND_FRAGMENT, false, ctx.hasShaderDrawParameters, fsCtx, fsUsesDef);

	if (!unsupportedSamplerType.empty()) {
		outLog = "Unsupported non-2D sampler/image type in Zero-GL Vulkan: " + unsupportedSamplerType;
		return false;
	}
	// Step 3: Build shared _VkDefaultUniforms std140 block (set=0, binding=16) and inject into all stages
	std::string defBlockStr;
	if (!looseUniforms.empty()) {
		std::ostringstream uboOss;
		uboOss << "layout(std140, set = 0, binding = 16) uniform _VkDefaultUniforms {\n";
		uint32_t curOff = 0;
		for (const auto& lu : looseUniforms) {
			GlslTypeInfo ti = ClassifyGlslType(lu.type);
			const uint32_t align = (lu.arrayCount > 1) ? std::max(16u, ti.align) : ti.align;
			curOff = (curOff + align - 1u) & ~(align - 1u);

			VkGL4UniformVar uv{};
			uv.name = lu.name;
			uv.offset = curOff;
			uv.arrayCount = lu.arrayCount;
			uv.elemStride = (lu.arrayCount > 1) ? ti.arrayStride : ti.size;
			uv.size = (lu.arrayCount > 1) ? (lu.arrayCount * ti.arrayStride) : ti.size;
			uv.baseType = ti.baseType;
			uv.rows = ti.rows;
			uv.cols = ti.cols;

			prog.uniformLocMap[uv.name] = static_cast<int32_t>(prog.uniforms.size());
			prog.uniforms.push_back(uv);
			curOff += uv.size;

			uboOss << "\t" << lu.type << " " << lu.name;
			if (lu.arrayCount > 1) uboOss << "[" << lu.arrayCount << "]";
			uboOss << ";\n";
		}
		uboOss << "};\n";
		defBlockStr = uboOss.str();
		prog.uniformBlockSize = std::max(16u, (curOff + 15u) & ~15u);
		prog.uniformBytes.assign(prog.uniformBlockSize, 0u);
		for (size_t i = 0; i < looseUniforms.size(); ++i) {
			if (!looseUniforms[i].initExpr.empty())
				ParseDefaultUniformInit(prog.uniforms[i], looseUniforms[i].initExpr, prog.uniformBytes);
		}
	}

	auto injectDefBlock = [&](std::string& code) {
		const std::string marker = "//__VK_DEFAULT_UNIFORMS_BLOCK__\n";
		const size_t pos = code.find(marker);
		if (pos != std::string::npos)
			code.replace(pos, marker.size(), defBlockStr);
	};
	if (!defBlockStr.empty()) {
		injectDefBlock(vkVert);
		if (hasGeom) injectDefBlock(vkGeom);
		injectDefBlock(vkFrag);
	}

	for (size_t i = 0; i < prog.samplers.size(); ++i) {
		prog.samplerLocMap[prog.samplers[i].name] = SAMPLER_LOC_BASE + static_cast<int32_t>(i);
	}

	// Step 4: Compile each stage to SPIR-V (cached on disk!)
	std::vector<uint32_t> spvVert, spvGeom, spvFrag;
	if (!CompileGLSLToSpv(vkVert, SHADERC_KIND_VERTEX, "gl4.vert", spvVert, outLog)) {
		outLog = "[VS compile] " + outLog;
		return false;
	}
	if (hasGeom && !CompileGLSLToSpv(vkGeom, SHADERC_KIND_GEOMETRY, "gl4.geom", spvGeom, outLog)) {
		outLog = "[GS compile] " + outLog;
		return false;
	}
	if (!CompileGLSLToSpv(vkFrag, SHADERC_KIND_FRAGMENT, "gl4.frag", spvFrag, outLog)) {
		outLog = "[FS compile] " + outLog;
		return false;
	}

	auto makeMod = [&](const std::vector<uint32_t>& spv, VkShaderModule& outMod) -> bool {
		VkShaderModuleCreateInfo ci{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
		ci.codeSize = spv.size() * sizeof(uint32_t);
		ci.pCode = spv.data();
		return ctx.fn.vkCreateShaderModule(ctx.device, &ci, nullptr, &outMod) == VK_SUCCESS;
	};

	if (!makeMod(spvVert, prog.vertMod)
	 || (hasGeom && !makeMod(spvGeom, prog.geomMod))
	 || !makeMod(spvFrag, prog.fragMod))
	{
		if (prog.vertMod) ctx.fn.vkDestroyShaderModule(ctx.device, prog.vertMod, nullptr);
		if (prog.geomMod) ctx.fn.vkDestroyShaderModule(ctx.device, prog.geomMod, nullptr);
		if (prog.fragMod) ctx.fn.vkDestroyShaderModule(ctx.device, prog.fragMod, nullptr);
		outLog = "vkCreateShaderModule failed";
		return false;
	}

	const auto findUniform = [&](const char* name) -> int32_t {
		const auto uit = prog.uniformLocMap.find(name);
		return (uit != prog.uniformLocMap.end()) ? uit->second : -1;
	};
	for (size_t i = 0; i < std::size(COMPAT_MATRICES); ++i)
		prog.compatMatrixLocs[i] = findUniform(COMPAT_MATRICES[i].uniform);
	prog.compatTexMatrixLoc = findUniform(COMPAT_TEXTURE_MATRIX);
	prog.compatPointSpriteLoc = findUniform(COMPAT_POINT_SPRITE);

	prog.valid = true;
	programs[progId] = std::move(prog);
	return true;
}

void VkGL4Runtime::DeleteProgram(const VkContext& ctx, uint32_t progId)
{
	auto it = programs.find(progId);
	if (it == programs.end()) return;

	// Draws queued with the program still need it, so it lives on under another id until they are recorded
	uint32_t retiredId = 0u;
	for (QueuedDraw& qd : queuedDraws) {
		if (qd.progId != progId)
			continue;
		if (retiredId == 0u)
			retiredId = 0x80000000u | static_cast<uint32_t>(retiredPrograms.size());
		qd.progId = retiredId;
	}
	if (retiredId != 0u) {
		Program prog = std::move(it->second);
		programs.erase(it);
		programs.emplace(retiredId, std::move(prog));
		retiredPrograms.push_back(retiredId);
		return;
	}

	for (auto& pk : it->second.pipelines) {
		if (pk.second != VK_NULL_HANDLE)
			deferredPipelines[activeFrame].push_back(pk.second);
	}
	if (it->second.vertMod != VK_NULL_HANDLE) deferredModules[activeFrame].push_back(it->second.vertMod);
	if (it->second.geomMod != VK_NULL_HANDLE) deferredModules[activeFrame].push_back(it->second.geomMod);
	if (it->second.fragMod != VK_NULL_HANDLE) deferredModules[activeFrame].push_back(it->second.fragMod);
	programs.erase(it);
}

bool VkGL4Runtime::HasValidProgram(uint32_t progId) const
{
	auto it = programs.find(progId);
	return (it != programs.end() && it->second.valid);
}

static GLenum UniformVarToGLType(const VkGL4UniformVar& uv)
{
	if (uv.cols > 1) {
		switch ((static_cast<uint32_t>(uv.cols) << 4u) | uv.rows) {
			case 0x22: return GL_FLOAT_MAT2;
			case 0x23: return GL_FLOAT_MAT2x3;
			case 0x24: return GL_FLOAT_MAT2x4;
			case 0x32: return GL_FLOAT_MAT3x2;
			case 0x33: return GL_FLOAT_MAT3;
			case 0x34: return GL_FLOAT_MAT3x4;
			case 0x42: return GL_FLOAT_MAT4x2;
			case 0x43: return GL_FLOAT_MAT4x3;
			case 0x44: return GL_FLOAT_MAT4;
			default:   return GL_FLOAT_MAT4;
		}
	}
	const uint32_t r = std::clamp<uint32_t>(uv.rows, 1u, 4u) - 1u;
	switch (uv.baseType) {
		case 0: {
			static constexpr GLenum kFloatTypes[4] = { GL_FLOAT, GL_FLOAT_VEC2, GL_FLOAT_VEC3, GL_FLOAT_VEC4 };
			return kFloatTypes[r];
		}
		case 1: {
			static constexpr GLenum kIntTypes[4] = { GL_INT, GL_INT_VEC2, GL_INT_VEC3, GL_INT_VEC4 };
			return kIntTypes[r];
		}
		case 2: {
			static constexpr GLenum kUIntTypes[4] = { GL_UNSIGNED_INT, GL_UNSIGNED_INT_VEC2, GL_UNSIGNED_INT_VEC3, GL_UNSIGNED_INT_VEC4 };
			return kUIntTypes[r];
		}
		case 3: {
			static constexpr GLenum kBoolTypes[4] = { GL_BOOL, GL_BOOL_VEC2, GL_BOOL_VEC3, GL_BOOL_VEC4 };
			return kBoolTypes[r];
		}
		default:
			return GL_FLOAT;
	}
}

static GLenum SamplerDimToGLType(uint8_t dim, bool isShadow)
{
	if (isShadow) {
		switch (dim) {
			case 1:  return GL_SAMPLER_2D_ARRAY_SHADOW;
			case 2:  return GL_SAMPLER_CUBE_SHADOW;
			default: return GL_SAMPLER_2D_SHADOW;
		}
	}
	switch (dim) {
		case 1:  return GL_SAMPLER_2D_ARRAY;
		case 2:  return GL_SAMPLER_CUBE;
		case 3:  return GL_SAMPLER_3D;
		default: return GL_SAMPLER_2D;
	}
}

int32_t VkGL4Runtime::GetUniformLocation(uint32_t progId, const char* name) const
{
	if (!name || !name[0]) return -1;
	auto it = programs.find(progId);
	if (it == programs.end() || !it->second.valid) return -1;
	std::string key(name);
	// Strip trailing "[0]" array element notation if present
	size_t lb = key.find('[');
	uint32_t elemIdx = 0;
	if (lb != std::string::npos) {
		size_t rb = key.find(']', lb);
		if (rb != std::string::npos && rb > lb + 1)
			elemIdx = static_cast<uint32_t>(std::max<int64_t>(0, EvalIntExpr(key.substr(lb + 1, rb - lb - 1))));
		key.resize(lb);
	}
	auto sit = it->second.samplerLocMap.find(key);
	if (sit != it->second.samplerLocMap.end())
		return sit->second;
	auto uit = it->second.uniformLocMap.find(key);
	if (uit != it->second.uniformLocMap.end()) {
		if (elemIdx == 0) return uit->second;
		// Encode array element offset in upper 16 bits for non-zero index lookups
		return static_cast<int32_t>((elemIdx << 16u) | (static_cast<uint32_t>(uit->second) & 0xFFFFu));
	}
	return -1;
}

uint32_t VkGL4Runtime::GetSampledUnits(uint32_t progId) const
{
	const auto it = programs.find(progId);
	uint32_t units = 0u;
	if (it != programs.end()) {
		for (const VkGL4SamplerBinding& sb : it->second.samplers)
			units |= 1u << std::min(sb.texUnit, 15u);
	}
	return units;
}

uint32_t VkGL4Runtime::GetActiveUniformCount(uint32_t progId) const
{
	auto it = programs.find(progId);
	if (it == programs.end() || !it->second.valid) return 0u;
	return static_cast<uint32_t>(it->second.samplers.size() + it->second.uniforms.size());
}

uint32_t VkGL4Runtime::GetActiveUniformMaxLength(uint32_t progId) const
{
	auto it = programs.find(progId);
	if (it == programs.end() || !it->second.valid) return 0u;
	size_t maxLen = 0;
	for (const auto& sb : it->second.samplers) {
		maxLen = std::max(maxLen, sb.name.size());
	}
	for (const auto& uv : it->second.uniforms) {
		maxLen = std::max(maxLen, uv.name.size() + (uv.arrayCount > 1u ? 3u : 0u));
	}
	if (it->second.samplers.empty() && it->second.uniforms.empty())
		return 0u;
	return static_cast<uint32_t>(maxLen + 1u);
}

bool VkGL4Runtime::GetActiveUniform(
	uint32_t progId,
	uint32_t index,
	int32_t bufSize,
	int32_t* outLen,
	int32_t* outSize,
	uint32_t* outType,
	char* outName
) const
{
	auto it = programs.find(progId);
	if (it == programs.end() || !it->second.valid) return false;
	const Program& prog = it->second;

	std::string name;
	int32_t size = 1;
	GLenum type = GL_FLOAT;

	if (index < prog.samplers.size()) {
		const VkGL4SamplerBinding& sb = prog.samplers[index];
		name = sb.name;
		size = 1;
		type = SamplerDimToGLType(sb.dim, sb.isShadow);
	} else {
		const uint32_t uIdx = index - static_cast<uint32_t>(prog.samplers.size());
		if (uIdx >= prog.uniforms.size()) return false;
		const VkGL4UniformVar& uv = prog.uniforms[uIdx];
		name = uv.name;
		if (uv.arrayCount > 1u)
			name += "[0]";
		size = static_cast<int32_t>(uv.arrayCount);
		type = UniformVarToGLType(uv);
	}

	if (outSize != nullptr) *outSize = size;
	if (outType != nullptr) *outType = static_cast<uint32_t>(type);
	if (outName != nullptr && bufSize > 0) {
		const size_t copyLen = std::min<size_t>(name.size(), static_cast<size_t>(bufSize - 1));
		if (copyLen > 0)
			std::memcpy(outName, name.data(), copyLen);
		outName[copyLen] = '\0';
		if (outLen != nullptr)
			*outLen = static_cast<int32_t>(copyLen);
	} else if (outLen != nullptr) {
		*outLen = 0;
	}
	return true;
}

void VkGL4Runtime::SetUniformFloat(uint32_t progId, int32_t loc, int comps, int count, const float* vals)
{
	if (loc < 0 || !vals || count <= 0) return;
	auto it = programs.find(progId);
	if (it == programs.end() || !it->second.valid) return;
	if (loc >= SAMPLER_LOC_BASE && loc < SAMPLER_LOC_BASE + 1000) return;
	const uint32_t baseIdx = static_cast<uint32_t>(loc) & 0xFFFFu;
	const uint32_t elemOff = static_cast<uint32_t>(loc) >> 16u;
	if (baseIdx >= it->second.uniforms.size()) return;
	const VkGL4UniformVar& uv = it->second.uniforms[baseIdx];
	auto& bytes = it->second.uniformBytes;
	const uint32_t writeCount = std::min<uint32_t>(static_cast<uint32_t>(count), (elemOff < uv.arrayCount) ? (uv.arrayCount - elemOff) : 0u);
	const uint32_t copyComps = std::min<uint32_t>(static_cast<uint32_t>(comps), uv.rows);
	for (uint32_t i = 0; i < writeCount; ++i) {
		const uint32_t off = uv.offset + (elemOff + i) * uv.elemStride;
		if (off + copyComps * 4u > bytes.size()) break;
		if (uv.baseType == 0) {
			std::memcpy(bytes.data() + off, vals + i * comps, copyComps * 4u);
		} else {
			for (uint32_t c = 0; c < copyComps; ++c) {
				const int32_t iv = static_cast<int32_t>(vals[i * comps + c]);
				std::memcpy(bytes.data() + off + c * 4u, &iv, 4u);
			}
		}
	}
}

void VkGL4Runtime::SetUniformInt(uint32_t progId, int32_t loc, int comps, int count, const int32_t* vals)
{
	if (loc < 0 || !vals || count <= 0) return;
	auto it = programs.find(progId);
	if (it == programs.end() || !it->second.valid) return;
	if (loc >= SAMPLER_LOC_BASE && loc < SAMPLER_LOC_BASE + 1000) {
		const size_t sIdx = static_cast<size_t>(loc - SAMPLER_LOC_BASE);
		if (sIdx < it->second.samplers.size()) {
			it->second.samplers[sIdx].texUnit = static_cast<uint32_t>(std::clamp(vals[0], 0, 15));
		}
		return;
	}
	const uint32_t baseIdx = static_cast<uint32_t>(loc) & 0xFFFFu;
	const uint32_t elemOff = static_cast<uint32_t>(loc) >> 16u;
	if (baseIdx >= it->second.uniforms.size()) return;
	const VkGL4UniformVar& uv = it->second.uniforms[baseIdx];
	auto& bytes = it->second.uniformBytes;
	const uint32_t writeCount = std::min<uint32_t>(static_cast<uint32_t>(count), (elemOff < uv.arrayCount) ? (uv.arrayCount - elemOff) : 0u);
	const uint32_t copyComps = std::min<uint32_t>(static_cast<uint32_t>(comps), uv.rows);
	for (uint32_t i = 0; i < writeCount; ++i) {
		const uint32_t off = uv.offset + (elemOff + i) * uv.elemStride;
		if (off + copyComps * 4u > bytes.size()) break;
		if (uv.baseType == 0) {
			for (uint32_t c = 0; c < copyComps; ++c) {
				const float fv = static_cast<float>(vals[i * comps + c]);
				std::memcpy(bytes.data() + off + c * 4u, &fv, 4u);
			}
		} else {
			std::memcpy(bytes.data() + off, vals + i * comps, copyComps * 4u);
		}
	}
}

void VkGL4Runtime::SetUniformUInt(uint32_t progId, int32_t loc, int comps, int count, const uint32_t* vals)
{
	SetUniformInt(progId, loc, comps, count, reinterpret_cast<const int32_t*>(vals));
}

void VkGL4Runtime::SetUniformMatrix(uint32_t progId, int32_t loc, int dim, int count, bool transpose, const float* vals)
{
	if (loc < 0 || !vals || count <= 0 || dim < 2 || dim > 4) return;
	auto it = programs.find(progId);
	if (it == programs.end() || !it->second.valid) return;
	if (loc >= SAMPLER_LOC_BASE && loc < SAMPLER_LOC_BASE + 1000) return;
	const uint32_t baseIdx = static_cast<uint32_t>(loc) & 0xFFFFu;
	const uint32_t elemOff = static_cast<uint32_t>(loc) >> 16u;
	if (baseIdx >= it->second.uniforms.size()) return;
	const VkGL4UniformVar& uv = it->second.uniforms[baseIdx];
	auto& bytes = it->second.uniformBytes;
	const uint32_t writeCount = std::min<uint32_t>(static_cast<uint32_t>(count), (elemOff < uv.arrayCount) ? (uv.arrayCount - elemOff) : 0u);
	for (uint32_t m = 0; m < writeCount; ++m) {
		const float* src = vals + m * dim * dim;
		const uint32_t baseOff = uv.offset + (elemOff + m) * uv.elemStride;
		// std140 stores each matrix column aligned to 16 bytes (vec4)
		for (int c = 0; c < dim; ++c) {
			const uint32_t colOff = baseOff + static_cast<uint32_t>(c) * 16u;
			if (colOff + static_cast<uint32_t>(dim) * 4u > bytes.size()) break;
			float col[4]{};
			for (int r = 0; r < dim; ++r) {
				col[r] = transpose ? src[r * dim + c] : src[c * dim + r];
			}
			std::memcpy(bytes.data() + colOff, col, static_cast<size_t>(dim) * 4u);
		}
	}
}

uint32_t VkGL4Runtime::GetCompatInputs(uint32_t progId) const
{
	const auto it = programs.find(progId);
	return (it != programs.end() && it->second.valid) ? it->second.compatInputs : 0u;
}

/*
 * SetCompatState
 *    Updates the synthetic uniforms behind gl_ModelViewMatrix & co. for
 *    compatibility-profile shaders from OpenGL's matrix stacks.
 */
void VkGL4Runtime::SetCompatState(uint32_t progId, const float* modelView, const float* projection, const float* texture, bool pointSprite)
{
	const auto it = programs.find(progId);
	if (it == programs.end() || !it->second.valid) return;
	const Program& prog = it->second;
	const auto toMatrix = [](const float* src) {
		CMatrix44f m;
		std::memcpy(m.m, src, sizeof(m.m));
		return m;
	};
	for (size_t i = 0; i < std::size(COMPAT_MATRICES); ++i) {
		if (prog.compatMatrixLocs[i] < 0) continue;
		const CompatMatrix& cm = COMPAT_MATRICES[i];
		CMatrix44f m;
		if (cm.projection) m = toMatrix(projection);
		if (cm.modelView) m = m * toMatrix(modelView);
		if (cm.inverse) m = m.Invert();
		SetUniformMatrix(progId, prog.compatMatrixLocs[i], 4, 1, false, m.m);
	}
	if (prog.compatTexMatrixLoc >= 0)
		SetUniformMatrix(progId, prog.compatTexMatrixLoc, 4, 1, false, texture);
	if (prog.compatPointSpriteLoc >= 0) {
		const float on = pointSprite ? 1.0f : 0.0f;
		SetUniformFloat(progId, prog.compatPointSpriteLoc, 1, 1, &on);
	}
}

VkDeviceSize VkGL4Runtime::AllocRing(VkDeviceSize size, VkDeviceSize align)
{
	if (size == 0) size = 16;
	align = std::max<VkDeviceSize>(16u, align);
	const VkDeviceSize off = (ringCursor + align - 1u) & ~(align - 1u);
	if (off + size > RING_BYTES) {
		if (!ringExhaustedWarned) {
			LOG_L(L_WARNING, "[VkGL4Runtime] Per-frame 64 MB ring buffer exhausted; tail GL4 draws skipped");
			ringExhaustedWarned = true;
		}
		return UINT64_MAX;
	}
	ringCursor = off + size;
	return off;
}

bool VkGL4Runtime::IsUnchangedForLong(const VkGL4BufferRef& ref)
{
	constexpr uint32_t MIN_SIZE = 4096u;
	constexpr uint64_t MIN_FRAMES = 16u;
	if (ref.cpuSize < MIN_SIZE)
		return false;
	auto& [version, firstFrame] = bufferVersions[ref.glBufId];
	if (version != ref.version) {
		version = ref.version;
		firstFrame = frameNumber;
	}
	return (frameNumber - firstFrame) >= MIN_FRAMES;
}

/*
 * UploadOrReuseBuffer
 *    Returns a GPU-visible VkBuffer slice holding ref's bytes.  Large
 *    static buffers (>= 512 KB, e.g. S3DModelVAO) and those that have not
 *    changed for a while get persistent buffers re-copied only when
 *    ref.version changes; other or mapped buffers are copied once per
 *    (glBufId, version) into this frame's ring buffer.
 */
VkGL4Runtime::RingSlice VkGL4Runtime::UploadOrReuseBuffer(const VkContext& ctx, const VkGL4BufferRef& ref, VkDeviceSize align)
{
	if (ref.cpuData == nullptr || ref.cpuSize == 0)
		return { VK_NULL_HANDLE, UINT64_MAX, 0 };

	// Large buffers (>= 512 KB, e.g. S3DModelVAO 153 MB + transforms SSBO 2 MB) and those that rarely change get dedicated VkBufferObjs.
	// On any version change, retire the old buffer via deferredBuffers[activeFrame] and rotate to an idle
	// recycled or newly allocated VkBuffer so earlier in-flight frames never observe torn in-place writes.
	if (ref.glBufId != 0 && (ref.cpuSize >= VkGL4BufferRef::LARGE_SIZE || IsUnchangedForLong(ref))) {
		auto& ent = staticBufs[ref.glBufId];
		if (ent.buf.buffer == VK_NULL_HANDLE || ent.size < ref.cpuSize || ent.version != ref.version) {
			if (ent.buf.buffer != VK_NULL_HANDLE)
				deferredBuffers[activeFrame].push_back(ent);
			ent = {};
			// Best is a buffer with an older version of the same contents, where only the chunks that changed since are copied
			auto reusable = freeLargeBufs.end();
			for (auto it = freeLargeBufs.begin(); it != freeLargeBufs.end(); ++it) {
				if (it->buf.size < ref.cpuSize || it->buf.size > static_cast<VkDeviceSize>(ref.cpuSize) * 2u)
					continue;
				if (it->glBufId == ref.glBufId) {
					reusable = it;
					break;
				}
				if (reusable == freeLargeBufs.end())
					reusable = it;
			}
			if (reusable != freeLargeBufs.end()) {
				ent = *reusable;
				*reusable = freeLargeBufs.back();
				freeLargeBufs.pop_back();
			} else {
				const VkBufferUsageFlags usage =
					VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
					| VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
				const VkMemoryPropertyFlags hostMem =
					VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
				if (!CreateBuffer(ctx, ref.cpuSize, usage, hostMem, true, ent.buf))
					return { VK_NULL_HANDLE, UINT64_MAX, 0 };
			}
			const uint64_t heldVersion = (ent.glBufId == ref.glBufId && ref.chunkVersions != nullptr) ? ent.version : 0u;
			if (heldVersion == 0u) {
				std::memcpy(ent.buf.mapped, ref.cpuData, ref.cpuSize);
			} else {
				constexpr size_t CHUNK = VkGL4BufferRef::CHUNK_SIZE;
				const size_t numChunks = (ref.cpuSize + CHUNK - 1u) / CHUNK;
				for (size_t c = 0; c < numChunks; ++c) {
					if (ref.chunkVersions[c] <= heldVersion)
						continue;
					const size_t first = c;
					while (c + 1u < numChunks && ref.chunkVersions[c + 1u] > heldVersion)
						++c;
					const size_t begin = first * CHUNK;
					const size_t end = std::min<size_t>((c + 1u) * CHUNK, ref.cpuSize);
					std::memcpy(static_cast<uint8_t*>(ent.buf.mapped) + begin, static_cast<const uint8_t*>(ref.cpuData) + begin, end - begin);
				}
			}
			ent.glBufId = ref.glBufId;
			ent.size = static_cast<uint32_t>(ent.buf.size);
			ent.version = ref.version;
		}
		return { ent.buf.buffer, 0u, ref.cpuSize };
	}

	const uint64_t key = (static_cast<uint64_t>(ref.glBufId) << 32u) | (ref.version & 0xFFFFFFFFull);
	if (ref.glBufId != 0) {
		auto it = frameBufCache.find(key);
		if (it != frameBufCache.end() && it->second.size >= ref.cpuSize) {
			if ((it->second.offset & (align - 1u)) == 0)
				return it->second;
		}
	}

	const VkDeviceSize off = AllocRing(ref.cpuSize, align);
	if (off == UINT64_MAX)
		return { VK_NULL_HANDLE, UINT64_MAX, 0 };

	std::memcpy(static_cast<uint8_t*>(ringBufs[activeFrame].mapped) + off, ref.cpuData, ref.cpuSize);
	RingSlice sl{ ringBufs[activeFrame].buffer, off, ref.cpuSize };
	if (ref.glBufId != 0)
		frameBufCache[key] = sl;
	return sl;
}

/*
 * QueueDraw
 *    Snapshots all CPU-side buffers, loose uniform values, descriptors,
 *    and OpenGL render state into queuedDraws so the draw can be recorded
 *    later inside an active Vulkan dynamic rendering pass.
 *    Returns the queued draw index (>= 0), or -1 if skipped/failed.
 */
int32_t VkGL4Runtime::QueueDraw(
	const VkContext& ctx,
	const VkTextureCache& texCache,
	const VkGL4DrawInput& in
)
{
	if (!initialized || in.count == 0 || in.instanceCount == 0)
		return -1;
	auto pit = programs.find(in.progId);
	if (pit == programs.end() || !pit->second.valid)
		return -1;
	Program& prog = pit->second;

	QueuedDraw qd{};
	qd.progId = in.progId;
	qd.indexed = in.indexed;
	qd.vkIndexType = (in.indexType == GL_UNSIGNED_SHORT) ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
	qd.count = in.count;
	qd.firstVertexOrIndex = in.firstVertexOrIndex;
	qd.vertexOffset = in.vertexOffset;
	qd.instanceCount = in.instanceCount;
	qd.firstInstance = in.firstInstance;
	qd.numVertBindings = std::min<uint8_t>(in.numVertBindings, 4u);

	// 1. Upload vertex/instance buffers (persistent for >=512KB static VBOs, deduplicated ring for dynamic VBOs!)
	for (uint8_t b = 0; b < qd.numVertBindings; ++b) {
		RingSlice sl = UploadOrReuseBuffer(ctx, in.vertBufs[b], 16u);
		if (sl.offset == UINT64_MAX || sl.buffer == VK_NULL_HANDLE)
			return -1;
		qd.vertVkBufs[b] = sl.buffer;
		qd.vertOffsets[b] = sl.offset;
	}
	const VkPrimitiveTopology mappedTopo = MapGLTopology(in.glMode);
	const bool wantRestart = in.indexed && in.primitiveRestartEnable && IsStripOrFanTopology(mappedTopo);

	if (in.glMode == GL_LINE_LOOP && in.count >= 2u) {
		// Synthesize a closed LINE_STRIP index slice appending the first vertex/index at the end.
		const VkDeviceSize loopBytes = static_cast<VkDeviceSize>(in.count + 1u) * sizeof(uint32_t);
		const VkDeviceSize off = AllocRing(loopBytes, 16u);
		if (off == UINT64_MAX)
			return -1;
		auto* dstIdx = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ringBufs[activeFrame].mapped) + off);
		if (in.indexed) {
			if (in.indexBuf.cpuData == nullptr)
				return -1;
			const size_t elemSz = (in.indexType == GL_UNSIGNED_BYTE) ? 1u
				: ((in.indexType == GL_UNSIGNED_SHORT) ? sizeof(uint16_t) : sizeof(uint32_t));
			const size_t byteOff = static_cast<size_t>(in.firstVertexOrIndex);
			if (byteOff + static_cast<size_t>(in.count) * elemSz > in.indexBuf.cpuSize)
				return -1;
			const uint8_t* src = static_cast<const uint8_t*>(in.indexBuf.cpuData) + byteOff;
			if (in.indexType == GL_UNSIGNED_BYTE) {
				for (uint32_t k = 0; k < in.count; ++k) {
					const uint32_t v = static_cast<uint32_t>(src[k]);
					dstIdx[k] = (wantRestart && v == in.primitiveRestartIndex) ? 0xFFFFFFFFu : v;
				}
			} else if (in.indexType == GL_UNSIGNED_SHORT) {
				const auto* s16 = reinterpret_cast<const uint16_t*>(src);
				for (uint32_t k = 0; k < in.count; ++k) {
					const uint32_t v = static_cast<uint32_t>(s16[k]);
					dstIdx[k] = (wantRestart && v == in.primitiveRestartIndex) ? 0xFFFFFFFFu : v;
				}
			} else {
				const auto* s32 = reinterpret_cast<const uint32_t*>(src);
				if (wantRestart && in.primitiveRestartIndex != 0xFFFFFFFFu) {
					for (uint32_t k = 0; k < in.count; ++k)
						dstIdx[k] = (s32[k] == in.primitiveRestartIndex) ? 0xFFFFFFFFu : s32[k];
				} else {
					std::memcpy(dstIdx, s32, static_cast<size_t>(in.count) * sizeof(uint32_t));
				}
			}
			const uint32_t firstIdx = (elemSz == 1u) ? src[0]
				: ((elemSz == 2u) ? reinterpret_cast<const uint16_t*>(src)[0] : reinterpret_cast<const uint32_t*>(src)[0]);
			dstIdx[in.count] = (wantRestart && firstIdx == in.primitiveRestartIndex) ? 0xFFFFFFFFu : firstIdx;
		} else {
			for (uint32_t k = 0; k < in.count; ++k)
				dstIdx[k] = in.firstVertexOrIndex + k;
			dstIdx[in.count] = in.firstVertexOrIndex;
			qd.vertexOffset = 0;
		}
		qd.indexed = true;
		qd.vkIndexType = VK_INDEX_TYPE_UINT32;
		qd.indexVkBuf = ringBufs[activeFrame].buffer;
		qd.indexOffset = off;
		qd.count = in.count + 1u;
		qd.firstVertexOrIndex = 0;
	} else if (qd.indexed) {
		const bool isUByte = (in.indexType == GL_UNSIGNED_BYTE);
		const uint32_t nativeSentinel = (in.indexType == GL_UNSIGNED_SHORT) ? 0xFFFFu : 0xFFFFFFFFu;
		const bool needRestartRewrite = wantRestart && (in.primitiveRestartIndex != nativeSentinel);
		if (isUByte || needRestartRewrite) {
			if (in.indexBuf.cpuData == nullptr)
				return -1;
			const size_t srcElemSz = isUByte ? 1u
				: ((in.indexType == GL_UNSIGNED_SHORT) ? sizeof(uint16_t) : sizeof(uint32_t));
			const size_t byteOff = static_cast<size_t>(in.firstVertexOrIndex);
			if (byteOff + static_cast<size_t>(in.count) * srcElemSz > in.indexBuf.cpuSize)
				return -1;
			const uint8_t* src = static_cast<const uint8_t*>(in.indexBuf.cpuData) + byteOff;
			if (isUByte || in.indexType == GL_UNSIGNED_SHORT) {
				const VkDeviceSize dstBytes = static_cast<VkDeviceSize>(in.count) * sizeof(uint16_t);
				const VkDeviceSize off = AllocRing(dstBytes, 16u);
				if (off == UINT64_MAX)
					return -1;
				auto* dst16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ringBufs[activeFrame].mapped) + off);
				if (isUByte) {
					for (uint32_t k = 0; k < in.count; ++k) {
						const uint32_t v = static_cast<uint32_t>(src[k]);
						dst16[k] = (wantRestart && v == in.primitiveRestartIndex) ? 0xFFFFu : static_cast<uint16_t>(v);
					}
				} else {
					const auto* s16 = reinterpret_cast<const uint16_t*>(src);
					for (uint32_t k = 0; k < in.count; ++k)
						dst16[k] = (s16[k] == in.primitiveRestartIndex) ? 0xFFFFu : s16[k];
				}
				qd.vkIndexType = VK_INDEX_TYPE_UINT16;
				qd.indexVkBuf = ringBufs[activeFrame].buffer;
				qd.indexOffset = off;
			} else {
				const VkDeviceSize dstBytes = static_cast<VkDeviceSize>(in.count) * sizeof(uint32_t);
				const VkDeviceSize off = AllocRing(dstBytes, 16u);
				if (off == UINT64_MAX)
					return -1;
				auto* dst32 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(ringBufs[activeFrame].mapped) + off);
				const auto* s32 = reinterpret_cast<const uint32_t*>(src);
				for (uint32_t k = 0; k < in.count; ++k)
					dst32[k] = (s32[k] == in.primitiveRestartIndex) ? 0xFFFFFFFFu : s32[k];
				qd.vkIndexType = VK_INDEX_TYPE_UINT32;
				qd.indexVkBuf = ringBufs[activeFrame].buffer;
				qd.indexOffset = off;
			}
			qd.firstVertexOrIndex = 0;
		} else {
			RingSlice sl = UploadOrReuseBuffer(ctx, in.indexBuf, 16u);
			if (sl.offset == UINT64_MAX || sl.buffer == VK_NULL_HANDLE)
				return -1;
			qd.indexVkBuf = sl.buffer;
			qd.indexOffset = sl.offset + in.firstVertexOrIndex;
			// Convert byte offset to index count offset = 0 since we already added it to indexOffset!
			qd.firstVertexOrIndex = 0;
		}
	}

	// 2. Allocate only needed descriptor sets (partially-bound sets skip unused bindings & empty sets!)
	const bool usePartial = partialBindEnabled && emptyUboSet != VK_NULL_HANDLE
		&& emptySsboSet != VK_NULL_HANDLE && emptySamplerSet != VK_NULL_HANDLE;
	const bool needUboSet = !usePartial || (prog.uboMask != 0u) || !prog.uniformBytes.empty();
	const bool needSsboSet = !usePartial || (prog.ssboMask != 0u);
	const bool needSamplerSet = !usePartial || !prog.samplers.empty();

	VkDescriptorSetLayout allocLayouts[3]{};
	uint32_t allocCount = 0u;
	if (needUboSet)     allocLayouts[allocCount++] = uboSetLayout;
	if (needSsboSet)    allocLayouts[allocCount++] = ssboSetLayout;
	if (needSamplerSet) allocLayouts[allocCount++] = samplerSetLayout;

	VkDescriptorSet allocSets[3]{};
	if (allocCount > 0u) {
		VkDescriptorSetAllocateInfo dsAi{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
		dsAi.descriptorPool = frameDescPools[activeFrame];
		dsAi.descriptorSetCount = allocCount;
		dsAi.pSetLayouts = allocLayouts;
		if (ctx.fn.vkAllocateDescriptorSets(ctx.device, &dsAi, allocSets) != VK_SUCCESS) {
			if (!descPoolExhaustedWarned) {
				LOG_L(L_WARNING, "[VkGL4Runtime] Per-frame descriptor pool exhausted; tail GL4 draws skipped");
				descPoolExhaustedWarned = true;
			}
			return -1;
		}
	}
	uint32_t setCursor = 0u;
	qd.uboSet     = needUboSet     ? allocSets[setCursor++] : emptyUboSet;
	qd.ssboSet    = needSsboSet    ? allocSets[setCursor++] : emptySsboSet;
	qd.samplerSet = needSamplerSet ? allocSets[setCursor++] : emptySamplerSet;

	const VkBuffer ringVkBuf = ringBufs[activeFrame].buffer;

	VkDescriptorBufferInfo uboInfos[MAX_UBOS]{};
	VkWriteDescriptorSet writes[MAX_UBOS + MAX_SSBOS + MAX_SAMPLERS]{};
	uint32_t wCount = 0;

	// UBOs 0..15 + 16 (_VkDefaultUniforms)
	if (needUboSet) {
		for (uint32_t i = 0; i < 16u; ++i) {
			const bool active = ((prog.uboMask & (1u << i)) != 0u);
			if (usePartial && !active)
				continue;
			uboInfos[i] = { dummyBuf.buffer, 0, 4096u };
			if (active && in.ubos[i].cpuData != nullptr && in.ubos[i].cpuSize > 0) {
				RingSlice sl = UploadOrReuseBuffer(ctx, in.ubos[i], minUboAlign);
				if (sl.offset != UINT64_MAX && sl.buffer != VK_NULL_HANDLE) {
					const VkDeviceSize rOff = std::min<VkDeviceSize>(in.ubos[i].rangeOffset, sl.size);
					const VkDeviceSize maxSz = sl.size - rOff;
					const VkDeviceSize rSz = (in.ubos[i].rangeSize > 0) ? std::min<VkDeviceSize>(in.ubos[i].rangeSize, maxSz) : maxSz;
					if (rSz > 0 && ((sl.offset + rOff) & (minUboAlign - 1u)) == 0) {
						uboInfos[i] = { sl.buffer, sl.offset + rOff, rSz };
					} else if (rSz > 0) {
						const VkDeviceSize aOff = AllocRing(rSz, minUboAlign);
						if (aOff != UINT64_MAX) {
							std::memcpy(static_cast<uint8_t*>(ringBufs[activeFrame].mapped) + aOff,
								static_cast<const uint8_t*>(in.ubos[i].cpuData) + rOff, rSz);
							uboInfos[i] = { ringVkBuf, aOff, rSz };
						}
					}
				}
			}
			writes[wCount++] = {
				VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, qd.uboSet, i, 0, 1,
				VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfos[i], nullptr
			};
		}

		if (!usePartial || !prog.uniformBytes.empty()) {
			uboInfos[16] = { dummyBuf.buffer, 0, 4096u };
			if (!prog.uniformBytes.empty()) {
				const VkDeviceSize uOff = AllocRing(prog.uniformBytes.size(), minUboAlign);
				if (uOff != UINT64_MAX) {
					std::memcpy(static_cast<uint8_t*>(ringBufs[activeFrame].mapped) + uOff,
						prog.uniformBytes.data(), prog.uniformBytes.size());
					uboInfos[16] = { ringVkBuf, uOff, prog.uniformBytes.size() };
				}
			}
			writes[wCount++] = {
				VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, qd.uboSet, 16u, 0, 1,
				VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfos[16], nullptr
			};
		}
	}

	// SSBOs 0..15
	VkDescriptorBufferInfo ssboInfos[MAX_SSBOS]{};
	if (needSsboSet) {
		for (uint32_t i = 0; i < MAX_SSBOS; ++i) {
			const bool active = ((prog.ssboMask & (1u << i)) != 0u);
			if (usePartial && !active)
				continue;
			ssboInfos[i] = { dummyBuf.buffer, 0, 4096u };
			if (active && in.ssbos[i].cpuData != nullptr && in.ssbos[i].cpuSize > 0) {
				RingSlice sl = UploadOrReuseBuffer(ctx, in.ssbos[i], minSsboAlign);
				if (sl.offset != UINT64_MAX && sl.buffer != VK_NULL_HANDLE) {
					const VkDeviceSize rOff = std::min<VkDeviceSize>(in.ssbos[i].rangeOffset, sl.size);
					const VkDeviceSize maxSz = sl.size - rOff;
					const VkDeviceSize rSz = (in.ssbos[i].rangeSize > 0) ? std::min<VkDeviceSize>(in.ssbos[i].rangeSize, maxSz) : maxSz;
					if (rSz > 0 && ((sl.offset + rOff) & (minSsboAlign - 1u)) == 0) {
						ssboInfos[i] = { sl.buffer, sl.offset + rOff, rSz };
					} else if (rSz > 0) {
						const VkDeviceSize aOff = AllocRing(rSz, minSsboAlign);
						if (aOff != UINT64_MAX) {
							std::memcpy(static_cast<uint8_t*>(ringBufs[activeFrame].mapped) + aOff,
								static_cast<const uint8_t*>(in.ssbos[i].cpuData) + rOff, rSz);
							ssboInfos[i] = { ringVkBuf, aOff, rSz };
						}
					}
				}
			}
			writes[wCount++] = {
				VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, qd.ssboSet, i, 0, 1,
				VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ssboInfos[i], nullptr
			};
		}
	}

	// Samplers 0..15
	VkDescriptorImageInfo imgInfos[MAX_SAMPLERS]{};
	if (needSamplerSet) {
		const VkImageView fallbackView = (texCache.slots.size() > VkTextureCache::FALLBACK_WHITE)
			? texCache.slots[VkTextureCache::FALLBACK_WHITE].image.view
			: VK_NULL_HANDLE;
		const VkSampler fallbackSamp = texCache.linearClampNoMipSampler ? texCache.linearClampNoMipSampler : texCache.linearClampSampler;
		const uint32_t sampLimit = usePartial ? std::min<uint32_t>(static_cast<uint32_t>(prog.samplers.size()), MAX_SAMPLERS) : MAX_SAMPLERS;
		for (uint32_t i = 0; i < sampLimit; ++i) {
			imgInfos[i] = { fallbackSamp, fallbackView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
			if (i < prog.samplers.size()) {
				const uint32_t unit = std::min<uint32_t>(prog.samplers[i].texUnit, 15u);
				if (prog.samplers[i].isShadow && shadowFallbackSampler != VK_NULL_HANDLE) {
					if (in.shadowMapView != VK_NULL_HANDLE) {
						imgInfos[i] = { shadowFallbackSampler, in.shadowMapView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
					} else if (dummyDepthOneImg.view != VK_NULL_HANDLE) {
						imgInfos[i] = { shadowFallbackSampler, dummyDepthOneImg.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
					}
				} else if ((in.depthUnitMask & (1u << unit)) != 0u && in.depthCopyView != VK_NULL_HANDLE) {
					VkSampler depthSamp = texCache.nearestClampSampler ? texCache.nearestClampSampler : fallbackSamp;
					imgInfos[i] = { depthSamp, in.depthCopyView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
				} else if ((in.mapDepthUnitMask & (1u << unit)) != 0u && in.mapDepthView != VK_NULL_HANDLE) {
					VkSampler depthSamp = texCache.nearestClampSampler ? texCache.nearestClampSampler : fallbackSamp;
					imgInfos[i] = { depthSamp, in.mapDepthView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
				} else if ((in.modelDepthUnitMask & (1u << unit)) != 0u && in.modelDepthView != VK_NULL_HANDLE) {
					VkSampler depthSamp = texCache.nearestClampSampler ? texCache.nearestClampSampler : fallbackSamp;
					imgInfos[i] = { depthSamp, in.modelDepthView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
				} else {
					const bool volume = (prog.samplers[i].dim == 3u);
					const uint32_t slot = volume ? in.texUnitVolumeSlots[unit] : in.texUnitSlots[unit];
					const VkImageView view = (slot >= texCache.slots.size()) ? VK_NULL_HANDLE
						: (texCache.slots[slot].image.view != VK_NULL_HANDLE) ? texCache.slots[slot].image.view : texCache.slots[slot].externalView;
					if (view != VK_NULL_HANDLE && texCache.slots[slot].inUse
					 && (texCache.slots[slot].image.layerCount == 6u) == (prog.samplers[i].dim == 2u)
					 && (texCache.slots[slot].image.depth > 1u) == volume) {
						const auto& ent = texCache.slots[slot];
						const VkSampler samp = texCache.SamplerForGLDraw(ent);
						imgInfos[i] = { samp ? samp : fallbackSamp, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
					}
				}
			}
			writes[wCount++] = {
				VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, qd.samplerSet, i, 0, 1,
				VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imgInfos[i], nullptr, nullptr
			};
		}
	}

	if (wCount > 0u)
		ctx.fn.vkUpdateDescriptorSets(ctx.device, wCount, writes, 0, nullptr);

	// 3. Populate Pipeline Key (colorFormat & depthFormat filled at RecordDraw time!)
	VkGL4PipelineKey& pk = qd.pipeKey;
	pk.progId = in.progId;
	pk.topology = static_cast<uint8_t>(MapGLTopology(in.glMode));
	if (!in.cullEnable) pk.cullMode = static_cast<uint8_t>(VK_CULL_MODE_NONE);
	else if (in.cullFace == GL_FRONT) pk.cullMode = static_cast<uint8_t>(VK_CULL_MODE_FRONT_BIT);
	else if (in.cullFace == GL_FRONT_AND_BACK) pk.cullMode = static_cast<uint8_t>(VK_CULL_MODE_FRONT_AND_BACK);
	else pk.cullMode = static_cast<uint8_t>(VK_CULL_MODE_BACK_BIT);
	pk.frontFace = static_cast<uint8_t>(in.frontFace == GL_CW ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
	pk.polygonMode = static_cast<uint8_t>((in.polygonMode == GL_LINE && ctx.hasFillModeNonSolid) ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL);
	pk.blendEnable = in.blendEnable ? 1u : 0u;
	pk.srcColorBlend = static_cast<uint8_t>(MapGLBlendFactor(in.blendSrcC));
	pk.dstColorBlend = static_cast<uint8_t>(MapGLBlendFactor(in.blendDstC));
	pk.srcAlphaBlend = static_cast<uint8_t>(MapGLBlendFactor(in.blendSrcA));
	pk.dstAlphaBlend = static_cast<uint8_t>(MapGLBlendFactor(in.blendDstA));
	pk.blendOpColor  = static_cast<uint8_t>(MapGLBlendOp(in.blendEqC));
	pk.blendOpAlpha  = static_cast<uint8_t>(MapGLBlendOp(in.blendEqA));
	pk.colorWriteMask = in.colorWriteMask & 0xFu;
	pk.depthTestEnable = in.depthTest ? 1u : 0u;
	pk.depthWriteEnable = in.depthWrite ? 1u : 0u;
	pk.depthCompareOp = static_cast<uint8_t>(MapGLCompareOp(in.depthFunc));
	pk.depthBiasEnable = in.polygonOffsetEnable ? 1u : 0u;
	pk.stencilTestEnable = in.stencilTest ? 1u : 0u;
	pk.stencilCompareOpFront = static_cast<uint8_t>(MapGLCompareOp(in.stencilFuncFront));
	pk.stencilFailOpFront = static_cast<uint8_t>(MapGLStencilOp(in.stencilFailFront));
	pk.stencilDepthFailOpFront = static_cast<uint8_t>(MapGLStencilOp(in.stencilZFailFront));
	pk.stencilPassOpFront = static_cast<uint8_t>(MapGLStencilOp(in.stencilZPassFront));
	pk.stencilCompareOpBack = static_cast<uint8_t>(MapGLCompareOp(in.stencilFuncBack));
	pk.stencilFailOpBack = static_cast<uint8_t>(MapGLStencilOp(in.stencilFailBack));
	pk.stencilDepthFailOpBack = static_cast<uint8_t>(MapGLStencilOp(in.stencilZFailBack));
	pk.stencilPassOpBack = static_cast<uint8_t>(MapGLStencilOp(in.stencilZPassBack));
	pk.numBindings = qd.numVertBindings;
	pk.numAttribs = std::min<uint8_t>(in.numVertAttribs, 16u);
	// Vulkan only allows primitive restart on strip/fan topologies; non-sentinel GL restart indices were rewritten above.
	pk.primitiveRestartEnable = wantRestart ? 1u : 0u;
	for (uint8_t b = 0; b < pk.numBindings; ++b) {
		pk.bindingStride[b] = in.vertStride[b];
		pk.bindingRate[b] = in.vertRate[b];
	}
	for (uint8_t a = 0; a < pk.numAttribs; ++a) {
		pk.attribs[a] = in.vertAttribs[a];
	}

	std::memcpy(qd.viewport, in.viewport, sizeof(qd.viewport));
	qd.hasViewport = in.hasViewport;
	qd.scissorEnable = in.scissorEnable;
	std::memcpy(qd.scissor, in.scissor, sizeof(qd.scissor));
	qd.polygonOffsetEnable = in.polygonOffsetEnable;
	qd.polygonOffsetFactor = in.polygonOffsetFactor;
	qd.polygonOffsetUnits  = in.polygonOffsetUnits;
	qd.lineWidth = ctx.hasWideLines ? std::clamp(in.lineWidth, 1.0f, ctx.deviceProps.limits.lineWidthRange[1]) : 1.0f;
	qd.stencilReadMaskFront = in.stencilReadMaskFront & 0xFFu;
	qd.stencilWriteMaskFront = in.stencilWriteMaskFront & 0xFFu;
	qd.stencilRefFront = static_cast<uint32_t>(std::clamp(in.stencilRefFront, 0, 255));
	qd.stencilReadMaskBack = in.stencilReadMaskBack & 0xFFu;
	qd.stencilWriteMaskBack = in.stencilWriteMaskBack & 0xFFu;
	qd.stencilRefBack = static_cast<uint32_t>(std::clamp(in.stencilRefBack, 0, 255));

	const int32_t idx = static_cast<int32_t>(queuedDraws.size());
	queuedDraws.push_back(qd);
	return idx;
}

/*
 * GetOrCreatePipeline
 *    Looks up (or compiles and caches) a Vulkan graphics pipeline matching
 *    the exact combination of shader program, vertex layout, blend/depth/
 *    stencil state, raster state, and target attachment formats.
 */
VkPipeline VkGL4Runtime::GetOrCreatePipeline(const VkContext& ctx, Program& prog, const VkGL4PipelineKey& key)
{
	auto it = prog.pipelines.find(key);
	if (it != prog.pipelines.end())
		return it->second;

	VkPipelineShaderStageCreateInfo stages[3]{};
	uint32_t stageCount = 0;
	stages[stageCount].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[stageCount].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[stageCount].module = prog.vertMod;
	stages[stageCount].pName = "main";
	++stageCount;

	if (prog.hasGeom && prog.geomMod != VK_NULL_HANDLE) {
		stages[stageCount].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stages[stageCount].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
		stages[stageCount].module = prog.geomMod;
		stages[stageCount].pName = "main";
		++stageCount;
	}

	stages[stageCount].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[stageCount].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[stageCount].module = prog.fragMod;
	stages[stageCount].pName = "main";
	const VkBool32 clampOutput = (key.clampOutput != 0u) ? VK_TRUE : VK_FALSE;
	const VkSpecializationMapEntry clampEntry{ 0u, 0u, sizeof(clampOutput) };
	const VkSpecializationInfo clampSpec{ 1u, &clampEntry, sizeof(clampOutput), &clampOutput };
	stages[stageCount].pSpecializationInfo = &clampSpec;
	++stageCount;

	VkVertexInputBindingDescription vBinds[4]{};
	for (uint8_t b = 0; b < key.numBindings; ++b) {
		vBinds[b].binding = b;
		vBinds[b].stride = key.bindingStride[b];
		vBinds[b].inputRate = (key.bindingRate[b] != 0) ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
	}
	VkVertexInputAttributeDescription vAttrs[16]{};
	for (uint8_t a = 0; a < key.numAttribs; ++a) {
		vAttrs[a].location = key.attribs[a].location;
		vAttrs[a].binding  = key.attribs[a].binding;
		vAttrs[a].format   = DecodeVertexFormat(key.attribs[a].vkFormatIdx);
		vAttrs[a].offset   = key.attribs[a].offset;
	}

	VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
	vi.vertexBindingDescriptionCount = key.numBindings;
	vi.pVertexBindingDescriptions = vBinds;
	vi.vertexAttributeDescriptionCount = key.numAttribs;
	vi.pVertexAttributeDescriptions = vAttrs;

	VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
	ia.topology = static_cast<VkPrimitiveTopology>(key.topology);
	ia.primitiveRestartEnable = key.primitiveRestartEnable ? VK_TRUE : VK_FALSE;

	VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
	vp.viewportCount = 1;
	vp.scissorCount = 1;

	VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
	rs.polygonMode = static_cast<VkPolygonMode>(key.polygonMode);
	rs.cullMode = static_cast<VkCullModeFlags>(key.cullMode);
	rs.frontFace = static_cast<VkFrontFace>(key.frontFace);
	rs.depthBiasEnable = key.depthBiasEnable ? VK_TRUE : VK_FALSE;
	rs.lineWidth = 1.0f;

	VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
	ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

	const bool hasDepth = (key.depthFormat != static_cast<uint32_t>(VK_FORMAT_UNDEFINED));
	const bool hasStencil = (
		key.depthFormat == static_cast<uint32_t>(VK_FORMAT_D32_SFLOAT_S8_UINT)
		|| key.depthFormat == static_cast<uint32_t>(VK_FORMAT_D24_UNORM_S8_UINT)
	);
	VkPipelineDepthStencilStateCreateInfo ds{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
	ds.depthTestEnable = (hasDepth && key.depthTestEnable) ? VK_TRUE : VK_FALSE;
	ds.depthWriteEnable = (hasDepth && key.depthWriteEnable) ? VK_TRUE : VK_FALSE;
	ds.depthCompareOp = static_cast<VkCompareOp>(key.depthCompareOp);
	ds.stencilTestEnable = (hasStencil && key.stencilTestEnable) ? VK_TRUE : VK_FALSE;
	ds.front.failOp = static_cast<VkStencilOp>(key.stencilFailOpFront);
	ds.front.passOp = static_cast<VkStencilOp>(key.stencilPassOpFront);
	ds.front.depthFailOp = static_cast<VkStencilOp>(key.stencilDepthFailOpFront);
	ds.front.compareOp = static_cast<VkCompareOp>(key.stencilCompareOpFront);
	ds.front.compareMask = 0xFFu;
	ds.front.writeMask = 0xFFu;
	ds.front.reference = 0u;
	ds.back.failOp = static_cast<VkStencilOp>(key.stencilFailOpBack);
	ds.back.passOp = static_cast<VkStencilOp>(key.stencilPassOpBack);
	ds.back.depthFailOp = static_cast<VkStencilOp>(key.stencilDepthFailOpBack);
	ds.back.compareOp = static_cast<VkCompareOp>(key.stencilCompareOpBack);
	ds.back.compareMask = 0xFFu;
	ds.back.writeMask = 0xFFu;
	ds.back.reference = 0u;

	VkPipelineColorBlendAttachmentState cbAtt{};
	cbAtt.blendEnable = key.blendEnable ? VK_TRUE : VK_FALSE;
	cbAtt.srcColorBlendFactor = static_cast<VkBlendFactor>(key.srcColorBlend);
	cbAtt.dstColorBlendFactor = static_cast<VkBlendFactor>(key.dstColorBlend);
	cbAtt.colorBlendOp        = static_cast<VkBlendOp>(key.blendOpColor);
	cbAtt.srcAlphaBlendFactor = static_cast<VkBlendFactor>(key.srcAlphaBlend);
	cbAtt.dstAlphaBlendFactor = static_cast<VkBlendFactor>(key.dstAlphaBlend);
	cbAtt.alphaBlendOp        = static_cast<VkBlendOp>(key.blendOpAlpha);
	cbAtt.colorWriteMask      = static_cast<VkColorComponentFlags>(key.colorWriteMask);
	if (key.screenTarget != 0u)
		TrackUiCoverage(cbAtt);

	VkPipelineColorBlendStateCreateInfo cb{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
	cb.attachmentCount = 1;
	cb.pAttachments = &cbAtt;

	VkDynamicState dynStates[7] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
		VK_DYNAMIC_STATE_LINE_WIDTH,
		VK_DYNAMIC_STATE_DEPTH_BIAS,
		VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
		VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
		VK_DYNAMIC_STATE_STENCIL_REFERENCE
	};
	VkPipelineDynamicStateCreateInfo dyn{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
	dyn.dynamicStateCount = (hasStencil && key.stencilTestEnable) ? 7u : 4u;
	dyn.pDynamicStates = dynStates;

	VkFormat colFmt = static_cast<VkFormat>(key.colorFormat);
	VkPipelineRenderingCreateInfo rendCi{ VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
	rendCi.colorAttachmentCount = 1;
	rendCi.pColorAttachmentFormats = &colFmt;
	rendCi.depthAttachmentFormat = static_cast<VkFormat>(key.depthFormat);
	rendCi.stencilAttachmentFormat = hasStencil ? static_cast<VkFormat>(key.depthFormat) : VK_FORMAT_UNDEFINED;

	VkGraphicsPipelineCreateInfo gpCi{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
	gpCi.pNext = &rendCi;
	gpCi.stageCount = stageCount;
	gpCi.pStages = stages;
	gpCi.pVertexInputState = &vi;
	gpCi.pInputAssemblyState = &ia;
	gpCi.pViewportState = &vp;
	gpCi.pRasterizationState = &rs;
	gpCi.pMultisampleState = &ms;
	gpCi.pDepthStencilState = &ds;
	gpCi.pColorBlendState = &cb;
	gpCi.pDynamicState = &dyn;
	gpCi.layout = pipeLayout;

	VkPipeline pipe = VK_NULL_HANDLE;
	if (ctx.fn.vkCreateGraphicsPipelines(ctx.device, pipeCache, 1, &gpCi, nullptr, &pipe) != VK_SUCCESS) {
		pipe = VK_NULL_HANDLE;
	}
	prog.pipelines.emplace(key, pipe);
	return pipe;
}

bool VkGL4Runtime::CanGlow(int32_t drawIdx) const
{
	if (drawIdx < 0 || static_cast<size_t>(drawIdx) >= queuedDraws.size())
		return false;
	const VkGL4PipelineKey& key = queuedDraws[static_cast<size_t>(drawIdx)].pipeKey;
	return key.blendEnable != 0u && key.blendOpColor == static_cast<uint8_t>(VK_BLEND_OP_ADD)
		&& key.srcColorBlend == static_cast<uint8_t>(VK_BLEND_FACTOR_ONE)
		&& (key.dstColorBlend == static_cast<uint8_t>(VK_BLEND_FACTOR_ONE)
			|| key.dstColorBlend == static_cast<uint8_t>(VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA))
		&& key.depthTestEnable != 0u && key.depthWriteEnable == 0u && key.stencilTestEnable == 0u;
}

/*
 * RecordDraw
 *    Emits the Vulkan commands for a previously queued draw inside an
 *    active vkCmdBeginRendering pass (screen or offscreen FBO).  Updates
 *    push constants, dynamic viewport/scissor/line-width/depth-bias/
 *    stencil state, descriptor sets, vertex/index buffers, and draw call.
 */
void VkGL4Runtime::RecordDraw(
	const VkContext& ctx,
	VkCommandBuffer cmd,
	int32_t drawIdx,
	VkFormat colorFormat,
	VkFormat depthFormat,
	VkExtent2D targetExtent,
	bool isOffscreenFbo,
	bool clampOutput,
	bool forGlow,
	const VkViewport* sceneViewport
)
{
	if (!initialized || drawIdx < 0 || static_cast<size_t>(drawIdx) >= queuedDraws.size())
		return;
	const QueuedDraw& qd = queuedDraws[static_cast<size_t>(drawIdx)];
	auto pit = programs.find(qd.progId);
	if (pit == programs.end() || !pit->second.valid)
		return;

	VkGL4PipelineKey key = qd.pipeKey;
	key.colorFormat = static_cast<uint32_t>(colorFormat);
	key.depthFormat = static_cast<uint32_t>(depthFormat);
	key.clampOutput = clampOutput ? 1u : 0u;
	if (forGlow && key.dstColorBlend == static_cast<uint8_t>(VK_BLEND_FACTOR_ONE))
		key.colorWriteMask &= static_cast<uint8_t>(~VK_COLOR_COMPONENT_A_BIT);
	if (sceneViewport != nullptr) {
		key.stencilTestEnable = 1u;
		key.stencilCompareOpFront = key.stencilCompareOpBack = static_cast<uint8_t>(VK_COMPARE_OP_ALWAYS);
		key.stencilFailOpFront = key.stencilFailOpBack = static_cast<uint8_t>(VK_STENCIL_OP_KEEP);
		key.stencilDepthFailOpFront = key.stencilDepthFailOpBack = static_cast<uint8_t>(VK_STENCIL_OP_KEEP);
		key.stencilPassOpFront = key.stencilPassOpBack = static_cast<uint8_t>(VK_STENCIL_OP_REPLACE);
	}
	if (isOffscreenFbo) {
		// Positive-height Vulkan offscreen FBO viewport inverts winding vs OpenGL
		if (key.cullMode != static_cast<uint8_t>(VK_CULL_MODE_NONE)) {
			key.frontFace = static_cast<uint8_t>(
				key.frontFace == static_cast<uint8_t>(VK_FRONT_FACE_CLOCKWISE)
					? VK_FRONT_FACE_COUNTER_CLOCKWISE
					: VK_FRONT_FACE_CLOCKWISE
			);
		}
	} else {
		// Screen pass uses negative-height Vulkan viewport (VK_KHR_maintenance1), which preserves GL winding!
		key.screenTarget = 1u;
	}

	VkPipeline pipe = GetOrCreatePipeline(ctx, pit->second, key);
	if (pipe == VK_NULL_HANDLE)
		return;

	ctx.fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
	const float fragCoordFlipH = isOffscreenFbo ? 0.0f : static_cast<float>(targetExtent.height);
	if (ctx.fn.vkCmdPushConstants) {
		ctx.fn.vkCmdPushConstants(cmd, pipeLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(float), &fragCoordFlipH);
	}

	// Set viewport (negative height for main screen so OpenGL Y-up NDC maps 1:1 to Vulkan top-down FB!)
	VkViewport vp{};
	if (isOffscreenFbo) {
		if (qd.hasViewport) {
			vp.x = static_cast<float>(qd.viewport[0]);
			vp.y = static_cast<float>(qd.viewport[1]);
			vp.width  = static_cast<float>(std::max(1, qd.viewport[2]));
			vp.height = static_cast<float>(std::max(1, qd.viewport[3]));
		} else {
			vp.x = 0.0f;
			vp.y = 0.0f;
			vp.width  = static_cast<float>(targetExtent.width);
			vp.height = static_cast<float>(targetExtent.height);
		}
	} else {
		const float vx = qd.hasViewport ? static_cast<float>(qd.viewport[0]) : 0.0f;
		const float vy = qd.hasViewport ? static_cast<float>(qd.viewport[1]) : 0.0f;
		const float vw = qd.hasViewport ? static_cast<float>(std::max(1, qd.viewport[2])) : static_cast<float>(targetExtent.width);
		const float vh = qd.hasViewport ? static_cast<float>(std::max(1, qd.viewport[3])) : static_cast<float>(targetExtent.height);
		vp.x = vx;
		vp.y = static_cast<float>(targetExtent.height) - vy;
		vp.width = vw;
		vp.height = -vh;
	}
	vp.minDepth = 0.0f;
	vp.maxDepth = 1.0f;
	ctx.fn.vkCmdSetViewport(cmd, 0, 1, (sceneViewport != nullptr) ? sceneViewport : &vp);

	VkRect2D sc{ { 0, 0 }, targetExtent };
	if (qd.scissorEnable && sceneViewport == nullptr) {
		int32_t sx = qd.scissor[0];
		int32_t sy = isOffscreenFbo ? qd.scissor[1] : (static_cast<int32_t>(targetExtent.height) - (qd.scissor[1] + qd.scissor[3]));
		int32_t sw = std::max(0, qd.scissor[2]);
		int32_t sh = std::max(0, qd.scissor[3]);
		if (sx < 0) { sw += sx; sx = 0; }
		if (sy < 0) { sh += sy; sy = 0; }
		sw = std::min<int32_t>(sw, std::max<int32_t>(0, static_cast<int32_t>(targetExtent.width) - sx));
		sh = std::min<int32_t>(sh, std::max<int32_t>(0, static_cast<int32_t>(targetExtent.height) - sy));
		sc = { { sx, sy }, { static_cast<uint32_t>(std::max(0, sw)), static_cast<uint32_t>(std::max(0, sh)) } };
	}
	ctx.fn.vkCmdSetScissor(cmd, 0, 1, &sc);

	if (ctx.fn.vkCmdSetLineWidth)
		ctx.fn.vkCmdSetLineWidth(cmd, qd.lineWidth);
	if (ctx.fn.vkCmdSetDepthBias) {
		if (qd.polygonOffsetEnable)
			ctx.fn.vkCmdSetDepthBias(cmd, qd.polygonOffsetUnits, 0.0f, qd.polygonOffsetFactor);
		else
			ctx.fn.vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
	}
	const bool hasStencil = (key.depthFormat == VK_FORMAT_D32_SFLOAT_S8_UINT
		|| key.depthFormat == VK_FORMAT_D24_UNORM_S8_UINT);
	if (hasStencil && sceneViewport != nullptr) {
		cmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
		cmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
		cmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 1u);
	} else if (hasStencil && key.stencilTestEnable) {
		if (cmdSetStencilCompareMask) {
			cmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_BIT, qd.stencilReadMaskFront);
			cmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_BACK_BIT, qd.stencilReadMaskBack);
		}
		if (cmdSetStencilWriteMask) {
			cmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_BIT, qd.stencilWriteMaskFront);
			cmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_BACK_BIT, qd.stencilWriteMaskBack);
		}
		if (cmdSetStencilReference) {
			cmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_BIT, qd.stencilRefFront);
			cmdSetStencilReference(cmd, VK_STENCIL_FACE_BACK_BIT, qd.stencilRefBack);
		}
	}

	VkDescriptorSet sets[3] = { qd.uboSet, qd.ssboSet, qd.samplerSet };
	ctx.fn.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 3, sets, 0, nullptr);

	if (qd.numVertBindings > 0) {
		ctx.fn.vkCmdBindVertexBuffers(cmd, 0, qd.numVertBindings, qd.vertVkBufs, qd.vertOffsets);
	}

	if (qd.indexed) {
		ctx.fn.vkCmdBindIndexBuffer(cmd, qd.indexVkBuf, qd.indexOffset, qd.vkIndexType);
		ctx.fn.vkCmdDrawIndexed(cmd, qd.count, qd.instanceCount, qd.firstVertexOrIndex, qd.vertexOffset, qd.firstInstance);
	} else {
		ctx.fn.vkCmdDraw(cmd, qd.count, qd.instanceCount, qd.firstVertexOrIndex, qd.firstInstance);
	}
}

} // namespace RecoilVk

#endif // HEADLESS
