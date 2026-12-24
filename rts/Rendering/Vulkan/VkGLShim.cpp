/*-------------------------------------------------------------------------
 *
 * VkGLShim.cpp
 *	  Full Zero-OpenGL implementation of the GLAD OpenGL entry points.
 *
 * This file acts as a lightweight virtual OpenGL driver backed entirely by
 * Vulkan. All state lives in a single file-local ShimState struct (gS):
 *
 *   - Textures: virtual GLuint IDs backed by VkTextureCache bindless slots
 *     (plus layerSlots for GL_TEXTURE_2D_ARRAY, cached sub-views per
 *     mip/layer, software swizzle on upload, and depth-texture tracking).
 *   - Buffers & VAOs: CPU-side mirrors (ShimBuffer) with monotonic version
 *     counters so VkGL4Runtime only re-uploads modified GPU buffers.
 *   - Matrix stacks & render state: MODELVIEW, PROJECTION, TEXTURE stacks,
 *     mask-aware glPushAttrib/glPopAttrib (covering 32 texture units),
 *     blend/depth/stencil/cull/polygonMode/scissor/viewport, and
 *     GL_PRIMITIVE_RESTART.
 *   - Display lists: recorded into compact DListOp vectors and replayed
 *     recursively (GL_LIST_INDEX / GL_LIST_MODE accurately reported so
 *     texture loaders defer uploads during compilation).
 *   - Shaders & programs: built-in engine shaders (fonts, atlases,
 *     minimap LOS, unit icons) map directly onto VkOverlayRenderer fast
 *     paths. GLSL 4.x shaders and gl_Vertex + gl_ModelViewProjectionMatrix
 *     compatibility shaders compile via shaderc in VkGL4Runtime.
 *   - Wireframe polygon mode: glPolygonMode(GL_LINE) converts non-GL4
 *     quads, triangles, strips, fans, and polygons into perimeter line
 *     segments so selection boxes and build squares render cleanly.
 *
 * Note on execution order:
 *   MakeNoopStub() first fills every GLAD pointer so unimplemented legacy
 *   GL calls safely do nothing instead of dereferencing null. Install()
 *   then overwrites the active entry points with the shim_* functions.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/Rendering/Vulkan/VkGLShim.cpp
 *
 *-------------------------------------------------------------------------
 */

#ifndef HEADLESS

#include "VkGLShim.h"
#include "VkGL4Runtime.h"
#include "VkOverlayRenderer.h"
#include "VkRenderer.h"
#include "VkTextureCache.h"
#include "Map/BaseGroundDrawer.h"
#include "Map/ReadMap.h"
#include "Rendering/Common/ModelDrawer.h"
#include "Rendering/GL/GeometryBuffer.h"
#include "Rendering/GlobalRendering.h"
#include "Rendering/ShadowHandler.h"
#include "System/Log/ILog.h"
#include "System/Simd/SimdDispatch.h"
#include "lib/squish/squish.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <regex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace RecoilVk {
namespace VkGLShim {

namespace {

template<typename R, typename... Args>
auto MakeNoopStubHelper(R(APIENTRY*)(Args...)) {
	static auto fn = [](Args...) APIENTRY -> R {
		if constexpr (std::is_void_v<R>) {
			return;
		} else {
			return R{};
		}
	};
	return fn;
}

template<typename Func>
auto MakeNoopStub(Func&& f) {
	return MakeNoopStubHelper(f);
}

struct Mat4 {
	float m[16];

	static Mat4 Identity() {
		Mat4 r{};
		r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
		return r;
	}

	bool IsIdentity() const {
		static const Mat4 id = Identity();
		return std::memcmp(m, id.m, sizeof(m)) == 0;
	}

	static Mat4 Mul(const Mat4& a, const Mat4& b) {
		Mat4 r{};
		for (int col = 0; col < 4; ++col) {
			for (int row = 0; row < 4; ++row) {
				r.m[col * 4 + row] =
					a.m[0 * 4 + row] * b.m[col * 4 + 0] +
					a.m[1 * 4 + row] * b.m[col * 4 + 1] +
					a.m[2 * 4 + row] * b.m[col * 4 + 2] +
					a.m[3 * 4 + row] * b.m[col * 4 + 3];
			}
		}
		return r;
	}
};

struct ShimTexture {
	GLenum target = GL_TEXTURE_2D;
	uint32_t width = 0;
	uint32_t height = 0;
	uint32_t layers = 1;
	uint32_t mipLevels = 1;
	GLint glInternalFmt = GL_RGBA8;
	VkFormat vkFmt = VK_FORMAT_R8G8B8A8_UNORM;
	uint32_t bindlessSlot = VkTextureCache::FALLBACK_WHITE;
	std::vector<uint32_t> layerSlots; // for GL_TEXTURE_2D_ARRAY
	bool clampEdge = false; // GL_TEXTURE_WRAP_S == WRAP_CLAMP
	VkTextureCache::WrapMode wrapS = VkTextureCache::WRAP_REPEAT;
	VkTextureCache::WrapMode wrapT = VkTextureCache::WRAP_REPEAT;
	float anisotropy = 1.0f;
	bool nearest = false;
	bool wantMipFilter = true;
	bool hasMipmaps = false;
	int32_t maxLevel = -1;
	bool isAlphaOnly = false;
	bool isCompressed = false;
	bool renderTargetCapable = false;
	bool isScreenCopyTarget = false;
	bool isDepthBufferTex = false;
	int32_t gbufferOutput = -1; // CVkRenderer::WidgetGbufferOutput that bindlessSlot belongs to
	GLenum swizzle[4] = { GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA };
	bool hasCustomSwizzle = false;
	// Cached single-mip VkImageViews for offscreen FBO rendering (key = (layer<<16)|mip)
	std::unordered_map<uint32_t, VkImageView> subViews;
};

struct ShimBuffer {
	GLenum target = GL_ARRAY_BUFFER;
	std::vector<uint8_t> data;
	uint64_t version = 1;
	std::vector<uint64_t> chunkVersions; // of a large buffer: the version that last wrote to each VkGL4BufferRef::CHUNK_SIZE bytes
	size_t mappedOffset = 0;
	size_t mappedSize = 0;
	bool mapped = false;
};

struct AttribDesc {
	bool enabled = false;
	GLint size = 4;
	GLenum type = GL_FLOAT;
	GLboolean normalized = GL_FALSE;
	GLsizei stride = 0;
	uintptr_t offset = 0;
	GLuint vboId = 0;
	bool isInteger = false;
	GLuint divisor = 0;
};

struct ShimVAO {
	std::array<AttribDesc, 16> attribs{};
	GLuint eboId = 0;
};

struct ShimFBO {
	GLuint colorTexId = 0;
	GLint colorMip = 0;
	GLint colorLayer = 0;
	GLuint depthTexId = 0;
	GLuint depthRboId = 0;
};

enum class ShimShaderKind : uint8_t {
	FixedFunc = 0,
	FontAlpha = 1,
	FontColor = 2,
	TextureRenderAtlas = 3,
	RenderBufferSolid = 4,
	RenderBufferColor = 5,
	RenderBufferTex = 6,
	RenderBufferTexColor = 7,
	SimplePassthrough = 8,
	UnsupportedGL4 = 9,
	NativeVkGL4 = 10,
	NoopEnginePass = 11,
	PipLos = 12,
	IconsAtlas = 13,
	WidgetLights = 14, // BAR's gfx_deferred_rendering_GL4.lua, see CVkRenderer::QueueWidgetLights
};

struct ShimShaderObj {
	GLenum type = GL_VERTEX_SHADER;
	std::string source;
	bool compiled = false;
	bool deletePending = false;
};

struct ShimProgramObj {
	std::vector<GLuint> attachedShaders;
	ShimShaderKind kind = ShimShaderKind::SimplePassthrough;
	bool linked = false;
	bool valid = false;
	std::string errorLog;
	float ucolor[4]{ 1.0f, 1.0f, 1.0f, 1.0f };
	float srcClamp[4]{ 0.0f, 0.0f, 1.0f, 1.0f };
	float alphaCtrl[4]{ 0.0f, 0.0f, 0.0f, 1.0f };
	float pipLosScale = 0.6f;
	float pipShowRadar = 1.0f;
	int texUnit = 0;
	std::array<float, 4> widgetLightUniforms{ 0.0f, 0.0f, 1.0f, 1.0f }; // see WIDGET_LIGHT_UNIFORMS
	bool isSharpenFilter = false; // BAR's gfx_cas.lua, replaces the sharpening of vk_post.comp
	bool isGrass = false; // BAR's map_grass_gl4.lua
	bool isMapExtension = false; // BAR's map_edge_extension2.lua
	float fireType = -1.0f; // what gfx_fire_gl4.lua and gfx_fire_smoke_gl4.lua call the particles that burn
	uint32_t fireDrawFrame = 0u;
	std::unordered_map<std::string, GLint> attribLocs;
	std::unordered_map<std::string, GLint> uniformLocs;
};

struct SavedAttribState {
	GLbitfield mask = 0;
	bool blend = false;
	bool logicOpEnabled = false;
	bool depthTest = false;
	bool depthMask = true;
	GLenum depthFunc = GL_LEQUAL;
	bool alphaTest = false;
	bool scissorTest = false;
	bool stencilTest = false;
	GLenum stencilFuncFront = GL_ALWAYS;
	GLint stencilRefFront = 0;
	GLuint stencilReadMaskFront = 0xFFu;
	GLuint stencilWriteMaskFront = 0xFFu;
	GLenum stencilFailFront = GL_KEEP;
	GLenum stencilZFailFront = GL_KEEP;
	GLenum stencilZPassFront = GL_KEEP;
	GLenum stencilFuncBack = GL_ALWAYS;
	GLint stencilRefBack = 0;
	GLuint stencilReadMaskBack = 0xFFu;
	GLuint stencilWriteMaskBack = 0xFFu;
	GLenum stencilFailBack = GL_KEEP;
	GLenum stencilZFailBack = GL_KEEP;
	GLenum stencilZPassBack = GL_KEEP;
	GLint stencilClearVal = 0;
	bool cullFaceEnabled = false;
	GLenum cullFace = GL_BACK;
	GLenum frontFace = GL_CCW;
	GLenum polygonMode = GL_FILL;
	bool polygonOffsetEnabled = false;
	float polygonOffsetFactor = 0.0f;
	float polygonOffsetUnits = 0.0f;
	float lineWidth = 1.0f;
	uint32_t activeTexUnit = 0;
	std::array<bool, 32> enabledTex2D{};
	std::array<GLuint, 32> boundTex2D{};
	bool colorMask[4]{ true, true, true, true };
	GLenum blendSrcRgb = GL_SRC_ALPHA;
	GLenum blendDstRgb = GL_ONE_MINUS_SRC_ALPHA;
	GLenum blendSrcA = GL_ONE;
	GLenum blendDstA = GL_ONE_MINUS_SRC_ALPHA;
	GLenum blendEqRgb = GL_FUNC_ADD;
	GLenum blendEqA = GL_FUNC_ADD;
	GLenum logicOp = GL_COPY;
	GLenum alphaFunc = GL_ALWAYS;
	float alphaRef = 0.0f;
	float clearColor[4]{ 0.0f, 0.0f, 0.0f, 1.0f };
	float clearDepth = 1.0f;
	float color[4]{ 1.0f, 1.0f, 1.0f, 1.0f };
	int viewport[4]{ 0, 0, 1920, 1080 };
	int scissor[4]{ 0, 0, 1920, 1080 };
};

// Display list recorded operations
enum class DListOpType : uint8_t {
	MatrixMode,
	LoadIdentity,
	LoadMatrix,
	MultMatrix,
	PushMatrix,
	PopMatrix,
	Color,
	ActiveTexture,
	BindTexture,
	Enable,
	Disable,
	BlendFunc,
	BlendFuncSeparate,
	BlendEquation,
	LogicOp,
	DepthMask,
	DepthFunc,
	CullFace,
	FrontFace,
	ColorMask,
	PolygonMode,
	PolygonOffset,
	LineWidth,
	AlphaFunc,
	ClearColor,
	ClearDepth,
	Clear,
	StencilFuncSeparate,
	StencilOpSeparate,
	StencilMaskSeparate,
	ClearStencil,
	PointCoordReplace,
	PushAttrib,
	PopAttrib,
	Scissor,
	Viewport,
	UseProgram,
	UniformInt,
	UniformUInt,
	UniformFloat,
	UniformMatrix,
	DrawPrimitives,
};

// Per-vertex data only compatibility-profile shaders and two-texture draws need
struct VertexExtra {
	float w = 1.0f;
	float s1 = 0.0f, t1 = 0.0f;
};

// Vertex handed to VkGL4Runtime for immediate-mode, display-list and client-array draws
struct CompatVertex {
	float pos[4];
	float color[4];
	float texCoord0[4];
	float texCoord1[4];
};

// Vertices of a display list draw as VkGL4Runtime takes them, under a buffer id of their own so that it keeps them on the GPU
struct DListMesh {
	DListMesh() = default;
	DListMesh(const DListMesh&) = delete;
	~DListMesh();

	std::vector<CompatVertex> verts;
	GLenum glMode = GL_TRIANGLES;
	uint32_t bufId = 0;
	std::array<float, 4> liveColor{};
};

struct DListOp {
	DListOpType type = DListOpType::LoadIdentity;
	GLenum enumA = 0;
	GLenum enumB = 0;
	GLuint uintA = 0;
	bool useLiveColor = false;
	int ints[4]{};
	float floats[16]{};
	std::vector<VkUiVertex> verts;
	std::vector<VertexExtra> vertExtras; // empty or one per vertex
	mutable std::shared_ptr<DListMesh> mesh;
	mutable uint32_t numDrawsWithoutMesh = 0;
	std::vector<GLint> intPayload;
	std::vector<GLuint> uintPayload;
	std::vector<GLfloat> floatPayload;
};

static constexpr uint32_t MAX_ARRAY_TEXTURE_LAYERS = 16u;

struct ShimDisplayList {
	std::vector<DListOp> ops;
};

// Direct-indexed O(1) handle table replacing std::unordered_map<GLuint, T> for sequential GL IDs
template<typename T>
struct FlatHandleMap {
	static constexpr uint32_t MAX_FLAT_ID = 262144u;

	struct Slot {
		GLuint first = 0;
		T second{};
		bool alive = false;
	};

	std::vector<Slot> slots;
	std::unordered_map<GLuint, Slot> overflow;

	struct Iter {
		std::vector<Slot>* vec = nullptr;
		std::unordered_map<GLuint, Slot>* ov = nullptr;
		size_t idx = 0;
		typename std::unordered_map<GLuint, Slot>::iterator ovIt{};
		bool inOv = false;

		void AdvanceToAlive() {
			if (!inOv && vec != nullptr) {
				while (idx < vec->size() && !(*vec)[idx].alive)
					++idx;
				if (idx >= vec->size()) {
					inOv = true;
					if (ov != nullptr)
						ovIt = ov->begin();
				}
			}
		}
		Slot& operator*() const { return inOv ? ovIt->second : (*vec)[idx]; }
		Slot* operator->() const { return inOv ? &ovIt->second : &(*vec)[idx]; }
		Iter& operator++() {
			if (inOv) {
				++ovIt;
			} else {
				++idx;
				AdvanceToAlive();
			}
			return *this;
		}
		bool operator==(const Iter& o) const {
			if (inOv != o.inOv) return false;
			return inOv ? (ovIt == o.ovIt) : (idx == o.idx && vec == o.vec);
		}
		bool operator!=(const Iter& o) const { return !(*this == o); }
	};

	struct ConstIter {
		const std::vector<Slot>* vec = nullptr;
		const std::unordered_map<GLuint, Slot>* ov = nullptr;
		size_t idx = 0;
		typename std::unordered_map<GLuint, Slot>::const_iterator ovIt{};
		bool inOv = false;

		void AdvanceToAlive() {
			if (!inOv && vec != nullptr) {
				while (idx < vec->size() && !(*vec)[idx].alive)
					++idx;
				if (idx >= vec->size()) {
					inOv = true;
					if (ov != nullptr)
						ovIt = ov->begin();
				}
			}
		}
		const Slot& operator*() const { return inOv ? ovIt->second : (*vec)[idx]; }
		const Slot* operator->() const { return inOv ? &ovIt->second : &(*vec)[idx]; }
		ConstIter& operator++() {
			if (inOv) {
				++ovIt;
			} else {
				++idx;
				AdvanceToAlive();
			}
			return *this;
		}
		bool operator==(const ConstIter& o) const {
			if (inOv != o.inOv) return false;
			return inOv ? (ovIt == o.ovIt) : (idx == o.idx && vec == o.vec);
		}
		bool operator!=(const ConstIter& o) const { return !(*this == o); }
	};

	Iter begin() { Iter it{ &slots, &overflow, 0, overflow.end(), false }; it.AdvanceToAlive(); return it; }
	Iter end() { return Iter{ &slots, &overflow, slots.size(), overflow.end(), true }; }
	ConstIter begin() const { ConstIter it{ &slots, &overflow, 0, overflow.end(), false }; it.AdvanceToAlive(); return it; }
	ConstIter end() const { return ConstIter{ &slots, &overflow, slots.size(), overflow.end(), true }; }

	Iter find(GLuint id) {
		if (id < MAX_FLAT_ID) {
			if (id < slots.size() && slots[id].alive)
				return Iter{ &slots, &overflow, id, overflow.end(), false };
			return end();
		}
		auto it = overflow.find(id);
		if (it != overflow.end())
			return Iter{ &slots, &overflow, slots.size(), it, true };
		return end();
	}
	ConstIter find(GLuint id) const {
		if (id < MAX_FLAT_ID) {
			if (id < slots.size() && slots[id].alive)
				return ConstIter{ &slots, &overflow, id, overflow.end(), false };
			return end();
		}
		auto it = overflow.find(id);
		if (it != overflow.end())
			return ConstIter{ &slots, &overflow, slots.size(), it, true };
		return end();
	}
	T& operator[](GLuint id) {
		if (id >= MAX_FLAT_ID) {
			Slot& s = overflow[id];
			if (!s.alive) {
				s.first = id;
				s.second = T{};
				s.alive = true;
			}
			return s.second;
		}
		if (id >= slots.size())
			slots.resize(static_cast<size_t>(id) + 1u);
		Slot& s = slots[id];
		if (!s.alive) {
			s.first = id;
			s.second = T{};
			s.alive = true;
		}
		return s.second;
	}
	template<typename U>
	std::pair<Iter, bool> emplace(GLuint id, U&& val) {
		if (id >= MAX_FLAT_ID) {
			auto [it, inserted] = overflow.emplace(id, Slot{ id, std::forward<U>(val), true });
			return { Iter{ &slots, &overflow, slots.size(), it, true }, inserted };
		}
		if (id >= slots.size())
			slots.resize(static_cast<size_t>(id) + 1u);
		Slot& s = slots[id];
		if (s.alive)
			return { Iter{ &slots, &overflow, id, overflow.end(), false }, false };
		s.first = id;
		s.second = std::forward<U>(val);
		s.alive = true;
		return { Iter{ &slots, &overflow, id, overflow.end(), false }, true };
	}
	void erase(GLuint id) {
		if (id >= MAX_FLAT_ID) {
			overflow.erase(id);
			return;
		}
		if (id < slots.size() && slots[id].alive) {
			slots[id].alive = false;
			slots[id].second = T{};
		}
	}
	void erase(Iter it) {
		if (it.inOv) {
			if (it.ov == &overflow && it.ovIt != overflow.end())
				overflow.erase(it.ovIt);
			return;
		}
		if (it.vec == &slots && it.idx < slots.size() && slots[it.idx].alive) {
			slots[it.idx].alive = false;
			slots[it.idx].second = T{};
		}
	}
	void clear() { slots.clear(); overflow.clear(); }
};

struct ShimState {
	CVkRenderer* renderer = nullptr;
	bool active = false;

	std::string vendorStr = "Vulkan";
	std::string rendererStr = "Vulkan 1.4 (Recoil Zero-GL)";
	std::string versionStr = "3.3.0 Recoil-Vulkan";
	std::string glslVersionStr = "3.30 Recoil-Vulkan";
	std::vector<std::string> extensions;

	// Texture units
	uint32_t activeTexUnit = 0;
	std::array<GLuint, 32> boundTex2D{};
	std::array<GLuint, 32> boundTexArray{};
	std::array<GLuint, 32> boundTexCube{};
	std::array<GLuint, 32> boundTex3D{};
	std::array<bool, 32> enabledTex2D{};
	GLint unpackRowLength = 0;
	GLint unpackAlignment = 4;
	GLint packAlignment = 4;
	GLenum lastError = GL_NO_ERROR;

	// Object maps (O(1) direct-indexed handle tables with free-list ID recycling)
	GLuint nextTexId = 1;
	std::vector<GLuint> freeTexIds;
	FlatHandleMap<ShimTexture> textures;
	// Direct-indexed O(1) cache: packed (slot & 0x7FFFFFFFu) | (alphaOnly ? 0x80000000u : 0u), 0 = invalid
	std::vector<uint32_t> texFastInfo;

	void SetTexFastInfo(GLuint id, uint32_t slot, bool alphaOnly) {
		if (id >= texFastInfo.size()) texFastInfo.resize(static_cast<size_t>(id) + 256u, 0u);
		texFastInfo[id] = (slot & 0x7FFFFFFFu) | (alphaOnly ? 0x80000000u : 0u);
	}
	void ClearTexFastInfo(GLuint id) {
		if (id < texFastInfo.size()) texFastInfo[id] = 0u;
	}

	GLuint nextBufId = 1;
	std::vector<GLuint> freeBufIds;
	FlatHandleMap<ShimBuffer> buffers;
	GLuint boundArrayBuf = 0;
	GLuint boundElemBuf = 0;
	GLuint boundPixelPackBuf = 0;
	GLuint boundPixelUnpackBuf = 0;
	GLuint boundUniformBuf = 0;
	GLuint boundShaderStorageBuf = 0;
	GLuint boundCopyReadBuf = 0;
	GLuint boundCopyWriteBuf = 0;
	GLuint boundDrawIndirectBuf = 0;

	struct BoundBufRange {
		GLuint bufId = 0;
		GLintptr offset = 0;
		GLsizeiptr size = 0;
	};
	std::array<BoundBufRange, 16> uboBindings{};
	std::array<BoundBufRange, 16> ssboBindings{};

	GLuint nextVaoId = 1;
	std::vector<GLuint> freeVaoIds;
	FlatHandleMap<ShimVAO> vaos;
	GLuint boundVao = 0;
	ShimVAO defaultVao{};

	// Legacy client vertex arrays (CVertexArray)
	bool clientVertEnabled = false;
	bool clientTexEnabled = false;
	bool clientColEnabled = false;
	AttribDesc clientVert{};
	AttribDesc clientTex{};
	AttribDesc clientCol{};

	GLuint nextFboId = 1;
	FlatHandleMap<ShimFBO> fbos;
	GLuint boundDrawFbo = 0;
	GLuint boundReadFbo = 0;

	GLuint nextRboId = 1;
	GLuint nextQueryId = 1;

	GLuint nextShaderId = 1;
	FlatHandleMap<ShimShaderObj> shaders;
	GLuint nextProgramId = 1;
	FlatHandleMap<ShimProgramObj> programs;
	GLuint boundProgram = 0;

	// Display lists
	GLuint nextListId = 1;
	std::vector<GLuint> freeListIds;
	FlatHandleMap<ShimDisplayList> lists;
	GLuint recordingListId = 0;
	bool recordingExecute = false;
	GLuint listBase = 0;

	// Matrix stacks (0=MODELVIEW, 1=PROJECTION, 2=TEXTURE)
	int matrixMode = 0;
	std::vector<Mat4> matStack[3];

	// Fixed-function / raster state
	bool blendEnabled = false;
	bool logicOpEnabled = false;
	bool depthTestEnabled = false;
	bool depthMask = true;
	bool alphaTestEnabled = false;
	bool scissorEnabled = false;
	bool stencilEnabled = false;
	bool cullFaceEnabled = false;
	bool polygonOffsetEnabled = false;
	bool primitiveRestartEnabled = false;
	GLuint primitiveRestartIndex = 0xFFFFFFFFu;
	bool colorMask[4]{ true, true, true, true };
	GLenum blendSrcRgb = GL_SRC_ALPHA;
	GLenum blendDstRgb = GL_ONE_MINUS_SRC_ALPHA;
	GLenum blendSrcA = GL_ONE;
	GLenum blendDstA = GL_ONE_MINUS_SRC_ALPHA;
	GLenum blendEqRgb = GL_FUNC_ADD;
	GLenum blendEqA = GL_FUNC_ADD;
	GLenum logicOp = GL_COPY;
	GLenum depthFunc = GL_LEQUAL;
	GLenum alphaFunc = GL_ALWAYS;
	GLenum cullFace = GL_BACK;
	GLenum frontFace = GL_CCW;
	GLenum polygonMode = GL_FILL;
	float polygonOffsetFactor = 0.0f;
	float polygonOffsetUnits = 0.0f;
	float lineWidth = 1.0f;
	float alphaRef = 0.0f;
	float clearColor[4]{ 0.0f, 0.0f, 0.0f, 1.0f };
	float clearDepth = 1.0f;
	int viewport[4]{ 0, 0, 1920, 1080 };
	int scissor[4]{ 0, 0, 1920, 1080 };
	GLenum stencilFuncFront = GL_ALWAYS;
	GLint stencilRefFront = 0;
	GLuint stencilReadMaskFront = 0xFFu;
	GLuint stencilWriteMaskFront = 0xFFu;
	GLenum stencilFailFront = GL_KEEP;
	GLenum stencilZFailFront = GL_KEEP;
	GLenum stencilZPassFront = GL_KEEP;
	GLenum stencilFuncBack = GL_ALWAYS;
	GLint stencilRefBack = 0;
	GLuint stencilReadMaskBack = 0xFFu;
	GLuint stencilWriteMaskBack = 0xFFu;
	GLenum stencilFailBack = GL_KEEP;
	GLenum stencilZFailBack = GL_KEEP;
	GLenum stencilZPassBack = GL_KEEP;
	GLint stencilClearVal = 0;

	std::vector<SavedAttribState> attribStack;

	// Immediate mode state
	bool inBegin = false;
	bool immHadExplicitColor = false;
	GLenum beginMode = GL_TRIANGLES;
	float curColor[4]{ 1.0f, 1.0f, 1.0f, 1.0f };
	float curTexCoord[2]{ 0.0f, 0.0f };
	float curTexCoord1[2]{ 0.0f, 0.0f };
	bool pointSpriteEnabled = false;
	bool pointCoordReplace = false;
	std::vector<VkUiVertex> immVerts;
	std::vector<VertexExtra> immExtras;
	bool immHasExtras = false;

	// Scratch buffers to avoid per-draw allocations
	std::vector<VkUiVertex> scratchVerts;
	std::vector<uint32_t> scratchIndcs;
	std::vector<uint32_t> decodeIndcs;
	std::vector<VkUiVertex> decodeVerts;
	std::vector<float> decodeTexPages;
	std::vector<CompatVertex> compatVerts;
	int twoTexProgState = 0; // 0 = not compiled yet, 1 = ready, -1 = failed
	std::vector<uint8_t> uploadConvBuf;
	// Level 0 of the last block-compressed upload, which glGenerateMipmap needs because the GPU cannot blit such formats
	GLuint compressedBaseId = 0;
	std::vector<uint8_t> compressedBase;

	void Reset() {
		*this = ShimState{};
		matStack[0].push_back(Mat4::Identity());
		matStack[1].push_back(Mat4::Identity());
		matStack[2].push_back(Mat4::Identity());
		extensions = {
			"GL_ARB_multitexture",
			"GL_ARB_texture_env_combine",
			"GL_ARB_texture_compression",
			"GL_ARB_texture_float",
			"GL_ARB_texture_non_power_of_two",
			"GL_ARB_framebuffer_object",
			"GL_EXT_framebuffer_object",
			"GL_EXT_texture_edge_clamp",
			"GL_EXT_texture_compression_s3tc",
			"GL_EXT_texture_compression_dxt1",
			"GL_EXT_texture_filter_anisotropic",
			"GL_EXT_texture_array",
			"GL_ARB_vertex_shader",
			"GL_ARB_fragment_shader",
			"GL_ARB_vertex_buffer_object",
			"GL_ARB_vertex_array_object",
			"GL_ARB_texture_storage",
			"GL_ARB_explicit_attrib_location",
			"GL_ARB_clip_control",
			"GL_EXT_blend_func_separate",
			"GL_EXT_blend_equation_separate",
			"GL_ARB_map_buffer_range",
			"GL_ARB_sync",
		};
	}

	Mat4& CurMat() { return matStack[matrixMode].back(); }

	ShimVAO& ActiveVao() {
		if (boundVao != 0) {
			auto it = vaos.find(boundVao);
			if (it != vaos.end())
				return it->second;
		}
		return defaultVao;
	}
};

static ShimState gS;

static uint8_t GlBlendFactorToVk(GLenum f)
{
	switch (f) {
		case GL_ZERO:                     return static_cast<uint8_t>(VK_BLEND_FACTOR_ZERO);
		case GL_ONE:                      return static_cast<uint8_t>(VK_BLEND_FACTOR_ONE);
		case GL_SRC_COLOR:                return static_cast<uint8_t>(VK_BLEND_FACTOR_SRC_COLOR);
		case GL_ONE_MINUS_SRC_COLOR:      return static_cast<uint8_t>(VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR);
		case GL_DST_COLOR:                return static_cast<uint8_t>(VK_BLEND_FACTOR_DST_COLOR);
		case GL_ONE_MINUS_DST_COLOR:      return static_cast<uint8_t>(VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR);
		case GL_SRC_ALPHA:                return static_cast<uint8_t>(VK_BLEND_FACTOR_SRC_ALPHA);
		case GL_ONE_MINUS_SRC_ALPHA:      return static_cast<uint8_t>(VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
		case GL_DST_ALPHA:                return static_cast<uint8_t>(VK_BLEND_FACTOR_DST_ALPHA);
		case GL_ONE_MINUS_DST_ALPHA:      return static_cast<uint8_t>(VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA);
		case GL_CONSTANT_COLOR:           return static_cast<uint8_t>(VK_BLEND_FACTOR_CONSTANT_COLOR);
		case GL_ONE_MINUS_CONSTANT_COLOR: return static_cast<uint8_t>(VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR);
		case GL_CONSTANT_ALPHA:           return static_cast<uint8_t>(VK_BLEND_FACTOR_CONSTANT_ALPHA);
		case GL_ONE_MINUS_CONSTANT_ALPHA: return static_cast<uint8_t>(VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA);
		case GL_SRC_ALPHA_SATURATE:       return static_cast<uint8_t>(VK_BLEND_FACTOR_SRC_ALPHA_SATURATE);
		// these draws only have one color output, which OpenGL then also uses as the second source
		case GL_SRC1_COLOR:               return static_cast<uint8_t>(VK_BLEND_FACTOR_SRC_COLOR);
		case GL_ONE_MINUS_SRC1_COLOR:     return static_cast<uint8_t>(VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR);
		case GL_SRC1_ALPHA:               return static_cast<uint8_t>(VK_BLEND_FACTOR_SRC_ALPHA);
		case GL_ONE_MINUS_SRC1_ALPHA:     return static_cast<uint8_t>(VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
		default:                          return static_cast<uint8_t>(VK_BLEND_FACTOR_ONE);
	}
}

static uint8_t GlBlendOpToVk(GLenum op)
{
	switch (op) {
		case GL_FUNC_SUBTRACT:         return static_cast<uint8_t>(VK_BLEND_OP_SUBTRACT);
		case GL_FUNC_REVERSE_SUBTRACT: return static_cast<uint8_t>(VK_BLEND_OP_REVERSE_SUBTRACT);
		case GL_MIN:                   return static_cast<uint8_t>(VK_BLEND_OP_MIN);
		case GL_MAX:                   return static_cast<uint8_t>(VK_BLEND_OP_MAX);
		case GL_FUNC_ADD:
		default:                       return static_cast<uint8_t>(VK_BLEND_OP_ADD);
	}
}

static uint8_t GlCompareToVk(GLenum fn)
{
	switch (fn) {
		case GL_NEVER:    return static_cast<uint8_t>(VK_COMPARE_OP_NEVER);
		case GL_LESS:     return static_cast<uint8_t>(VK_COMPARE_OP_LESS);
		case GL_EQUAL:    return static_cast<uint8_t>(VK_COMPARE_OP_EQUAL);
		case GL_LEQUAL:   return static_cast<uint8_t>(VK_COMPARE_OP_LESS_OR_EQUAL);
		case GL_GREATER:  return static_cast<uint8_t>(VK_COMPARE_OP_GREATER);
		case GL_NOTEQUAL: return static_cast<uint8_t>(VK_COMPARE_OP_NOT_EQUAL);
		case GL_GEQUAL:   return static_cast<uint8_t>(VK_COMPARE_OP_GREATER_OR_EQUAL);
		case GL_ALWAYS:
		default:          return static_cast<uint8_t>(VK_COMPARE_OP_ALWAYS);
	}
}

static uint8_t GlStencilOpToVk(GLenum op)
{
	switch (op) {
		case GL_ZERO:      return static_cast<uint8_t>(VK_STENCIL_OP_ZERO);
		case GL_REPLACE:   return static_cast<uint8_t>(VK_STENCIL_OP_REPLACE);
		case GL_INCR:      return static_cast<uint8_t>(VK_STENCIL_OP_INCREMENT_AND_CLAMP);
		case GL_DECR:      return static_cast<uint8_t>(VK_STENCIL_OP_DECREMENT_AND_CLAMP);
		case GL_INVERT:    return static_cast<uint8_t>(VK_STENCIL_OP_INVERT);
		case GL_INCR_WRAP: return static_cast<uint8_t>(VK_STENCIL_OP_INCREMENT_AND_WRAP);
		case GL_DECR_WRAP: return static_cast<uint8_t>(VK_STENCIL_OP_DECREMENT_AND_WRAP);
		case GL_KEEP:
		default:           return static_cast<uint8_t>(VK_STENCIL_OP_KEEP);
	}
}

static uint8_t GlLogicOpToVk(GLenum op)
{
	switch (op) {
		case GL_CLEAR:         return static_cast<uint8_t>(VK_LOGIC_OP_CLEAR);
		case GL_AND:           return static_cast<uint8_t>(VK_LOGIC_OP_AND);
		case GL_AND_REVERSE:   return static_cast<uint8_t>(VK_LOGIC_OP_AND_REVERSE);
		case GL_COPY:          return static_cast<uint8_t>(VK_LOGIC_OP_COPY);
		case GL_AND_INVERTED:  return static_cast<uint8_t>(VK_LOGIC_OP_AND_INVERTED);
		case GL_NOOP:          return static_cast<uint8_t>(VK_LOGIC_OP_NO_OP);
		case GL_XOR:           return static_cast<uint8_t>(VK_LOGIC_OP_XOR);
		case GL_OR:            return static_cast<uint8_t>(VK_LOGIC_OP_OR);
		case GL_NOR:           return static_cast<uint8_t>(VK_LOGIC_OP_NOR);
		case GL_EQUIV:         return static_cast<uint8_t>(VK_LOGIC_OP_EQUIVALENT);
		case GL_INVERT:        return static_cast<uint8_t>(VK_LOGIC_OP_INVERT);
		case GL_OR_REVERSE:    return static_cast<uint8_t>(VK_LOGIC_OP_OR_REVERSE);
		case GL_COPY_INVERTED: return static_cast<uint8_t>(VK_LOGIC_OP_COPY_INVERTED);
		case GL_OR_INVERTED:   return static_cast<uint8_t>(VK_LOGIC_OP_OR_INVERTED);
		case GL_NAND:          return static_cast<uint8_t>(VK_LOGIC_OP_NAND);
		case GL_SET:           return static_cast<uint8_t>(VK_LOGIC_OP_SET);
		default:               return static_cast<uint8_t>(VK_LOGIC_OP_COPY);
	}
}

static uint32_t GlAlphaFuncToCode(GLenum fn)
{
	switch (fn) {
		case GL_GREATER:  return 0u;
		case GL_LESS:     return 1u;
		case GL_LEQUAL:   return 2u;
		case GL_EQUAL:    return 3u;
		case GL_GEQUAL:   return 4u;
		case GL_NOTEQUAL: return 5u;
		case GL_NEVER:    return 6u;
		case GL_ALWAYS:
		default:          return 7u;
	}
}

static bool ResolveBlendModeExact(VkUiBlend& outFast)
{
	if (!gS.blendEnabled) {
		outFast = VkUiBlend::None;
		return true;
	}
	if (gS.blendEqRgb == GL_FUNC_REVERSE_SUBTRACT && gS.blendEqA == GL_FUNC_ADD
	 && gS.blendSrcRgb == GL_ONE && gS.blendDstRgb == GL_ONE
	 && gS.blendSrcA == GL_ZERO && gS.blendDstA == GL_ONE) {
		outFast = VkUiBlend::RevSubtract;
		return true;
	}
	if (gS.blendEqRgb != GL_FUNC_ADD || gS.blendEqA != GL_FUNC_ADD) {
		outFast = VkUiBlend::Alpha;
		return false;
	}
	if (gS.blendSrcRgb == GL_ONE && gS.blendDstRgb == GL_ZERO
	 && gS.blendSrcA == GL_ONE && gS.blendDstA == GL_ZERO) {
		outFast = VkUiBlend::None;
		return true;
	}
	if (gS.blendSrcRgb == GL_SRC_ALPHA && gS.blendDstRgb == GL_ONE_MINUS_SRC_ALPHA
	 && gS.blendDstA == GL_ONE_MINUS_SRC_ALPHA
	 && (gS.blendSrcA == GL_ONE || (gS.boundDrawFbo == 0 && gS.blendSrcA == GL_SRC_ALPHA))) {
		outFast = VkUiBlend::Alpha;
		return true;
	}
	if (gS.blendSrcRgb == GL_ONE && gS.blendDstRgb == GL_ONE_MINUS_SRC_ALPHA
	 && gS.blendSrcA == GL_ONE && gS.blendDstA == GL_ONE_MINUS_SRC_ALPHA) {
		outFast = VkUiBlend::PremulAlpha;
		return true;
	}
	if (gS.blendSrcRgb == GL_SRC_ALPHA && gS.blendDstRgb == GL_ONE
	 && gS.blendDstA == GL_ONE
	 && (gS.blendSrcA == GL_ONE || (gS.boundDrawFbo == 0 && gS.blendSrcA == GL_SRC_ALPHA))) {
		outFast = VkUiBlend::Additive;
		return true;
	}
	if (gS.blendSrcRgb == GL_ONE && gS.blendDstRgb == GL_ONE
	 && gS.blendSrcA == GL_ONE && gS.blendDstA == GL_ONE) {
		outFast = VkUiBlend::AdditiveOne;
		return true;
	}
	if (gS.blendSrcRgb == GL_DST_COLOR && gS.blendDstRgb == GL_ZERO
	 && gS.blendSrcA == GL_ZERO && gS.blendDstA == GL_ONE) {
		outFast = VkUiBlend::Multiply;
		return true;
	}
	if (gS.blendSrcRgb == GL_SRC_ALPHA && gS.blendDstRgb == GL_ONE_MINUS_SRC_ALPHA
	 && gS.blendSrcA == GL_ONE_MINUS_DST_ALPHA && gS.blendDstA == GL_ONE) {
		outFast = VkUiBlend::R2tPremul;
		return true;
	}
	outFast = VkUiBlend::Alpha;
	return false;
}

static VkUiDepth ResolveDepthMode()
{
	if (!gS.depthTestEnabled)
		return VkUiDepth::Off;
	return gS.depthMask ? VkUiDepth::TestWrite : VkUiDepth::TestRead;
}

static void DestroyTextureSubViews(ShimTexture& t)
{
	if (!gS.renderer)
		return;
	auto& tc = gS.renderer->GetTextureCache();
	for (auto& kv : t.subViews) {
		if (kv.second != VK_NULL_HANDLE)
			tc.DeferDestroyImageView(kv.second);
	}
	t.subViews.clear();
}

static bool IsRenderableColorFormat(VkFormat fmt);

static VkImageView GetOrCreateTextureSubView(ShimTexture& t, uint32_t mip, uint32_t layer)
{
	const uint32_t key = (layer << 16u) | (mip & 0xFFFFu);
	auto it = t.subViews.find(key);
	if (it != t.subViews.end())
		return it->second;

	if (!gS.renderer)
		return VK_NULL_HANDLE;
	const VkContext& ctx = gS.renderer->GetContext();
	auto& tc = gS.renderer->GetTextureCache();

	uint32_t slot = t.bindlessSlot;
	if (t.target == GL_TEXTURE_2D_ARRAY) {
		if (layer >= t.layerSlots.size())
			return VK_NULL_HANDLE;
		slot = t.layerSlots[layer];
	}
	if (slot >= tc.slots.size() || tc.slots[slot].image.image == VK_NULL_HANDLE)
		return VK_NULL_HANDLE;

	const VkImageObj& img = tc.slots[slot].image;
	if (mip >= img.mipLevels)
		return VK_NULL_HANDLE;

	VkImageViewCreateInfo vi{};
	vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	vi.image = img.image;
	vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vi.format = img.format;
	vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 1u, 0u, 1u };
	VkImageView view = VK_NULL_HANDLE;
	if (ctx.fn.vkCreateImageView(ctx.device, &vi, nullptr, &view) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	t.subViews[key] = view;
	return view;
}

static bool DispatchGL4Draw(VkGL4DrawInput& in);
static bool IsGL4RuntimeAvailable();

// Quads and fans become triangle lists, returns the resulting primitive mode
static GLenum BuildCompatVerts(std::vector<CompatVertex>& out, GLenum primMode, const VkUiVertex* verts, uint32_t vertCount, bool applyLiveColor, const VertexExtra* extras)
{
	out.clear();
	const auto push = [&](uint32_t i) {
		const VkUiVertex& v = verts[i];
		const VertexExtra ex = (extras != nullptr) ? extras[i] : VertexExtra{};
		const float mulW = (std::fabs(ex.w) > 1e-6f) ? ex.w : 1.0f; // undo the division of shim_glVertex4f
		CompatVertex& c = out.emplace_back();
		c = { { v.x * mulW, v.y * mulW, v.z * mulW, ex.w }, {}, { v.u, v.v, 0.0f, 1.0f }, { ex.s1, ex.t1, 0.0f, 1.0f } };
		for (int k = 0; k < 4; ++k) {
			c.color[k] = static_cast<float>((v.rgba >> (8 * k)) & 0xFFu) * (1.0f / 255.0f);
			if (applyLiveColor) c.color[k] *= gS.curColor[k];
		}
	};
	GLenum glDrawMode = primMode;
	switch (primMode) {
		case GL_QUADS:
			glDrawMode = GL_TRIANGLES;
			out.reserve(static_cast<size_t>(vertCount / 4u) * 6u);
			for (uint32_t b = 0; b + 3u < vertCount; b += 4u) {
				push(b + 0u); push(b + 1u); push(b + 2u);
				push(b + 0u); push(b + 2u); push(b + 3u);
			}
			break;
		case GL_TRIANGLE_FAN:
		case GL_POLYGON:
			glDrawMode = GL_TRIANGLES;
			for (uint32_t i = 1u; i + 1u < vertCount; ++i) {
				push(0u); push(i); push(i + 1u);
			}
			break;
		case GL_QUAD_STRIP:
			glDrawMode = GL_TRIANGLES;
			for (uint32_t i = 0; i + 3u < vertCount; i += 2u) {
				push(i + 0u); push(i + 1u); push(i + 3u);
				push(i + 0u); push(i + 3u); push(i + 2u);
			}
			break;
		default:
			out.reserve(static_cast<size_t>(vertCount) + 1u);
			for (uint32_t i = 0; i < vertCount; ++i) push(i);
			if (primMode == GL_LINE_LOOP) push(0u);
			break;
	}
	return glDrawMode;
}

DListMesh::~DListMesh()
{
	if (gS.active && gS.renderer != nullptr)
		gS.renderer->GetGL4Runtime().NotifyBufferDeleted(bufId);
}

// The mesh of a display list draw that has been repeated, else null
static const DListMesh* GetDisplayListMesh(const DListOp& op)
{
	static constexpr uint32_t MIN_DRAWS = 3u;
	static constexpr uint32_t FIRST_BUF_ID = 0x80000000u; // above those of OpenGL buffers
	static uint32_t numMeshes = 0;

	const std::array<float, 4> liveColor = { gS.curColor[0], gS.curColor[1], gS.curColor[2], gS.curColor[3] };
	if (op.mesh != nullptr) {
		if (!op.useLiveColor || op.mesh->liveColor == liveColor)
			return op.mesh.get();
		op.mesh.reset();
		op.numDrawsWithoutMesh = 0;
	}
	if (++op.numDrawsWithoutMesh < MIN_DRAWS)
		return nullptr;

	op.mesh = std::make_shared<DListMesh>();
	op.mesh->glMode = BuildCompatVerts(op.mesh->verts, op.enumA, op.verts.data(), static_cast<uint32_t>(op.verts.size()), op.useLiveColor, op.vertExtras.empty() ? nullptr : op.vertExtras.data());
	op.mesh->bufId = FIRST_BUF_ID + (numMeshes++ & (FIRST_BUF_ID - 1u));
	op.mesh->liveColor = liveColor;
	return op.mesh.get();
}

/*
 * SubmitNativePrimitives
 *	  Feeds an immediate-mode, display-list or client-array draw to a
 *	  shader compiled by VkGL4Runtime.  Only the inputs its vertex stage
 *	  reads are passed on.
 */
static void SubmitNativePrimitives(GLuint progId, GLenum primMode, const VkUiVertex* verts, uint32_t vertCount, bool applyLiveColor, const VertexExtra* extras, const DListOp* listOp)
{
	const DListMesh* mesh = (listOp != nullptr) ? GetDisplayListMesh(*listOp) : nullptr;
	const GLenum glDrawMode = (mesh != nullptr) ? mesh->glMode : BuildCompatVerts(gS.compatVerts, primMode, verts, vertCount, applyLiveColor, extras);
	const std::vector<CompatVertex>& out = (mesh != nullptr) ? mesh->verts : gS.compatVerts;
	if (out.empty())
		return;

	VkGL4DrawInput in{};
	in.progId = progId;
	in.glMode = glDrawMode;
	in.count = static_cast<uint32_t>(out.size());
	in.numVertBindings = 1u;
	if (mesh != nullptr) {
		in.vertBufs[0].glBufId = mesh->bufId;
		in.vertBufs[0].version = 1u;
	}
	in.vertBufs[0].cpuData = out.data();
	in.vertBufs[0].cpuSize = in.count * sizeof(CompatVertex);
	in.vertStride[0] = sizeof(CompatVertex);
	const auto addAttrib = [&](uint32_t loc, size_t offset) {
		VkGL4VertexAttrKey& ak = in.vertAttribs[in.numVertAttribs++];
		ak.location = static_cast<uint8_t>(loc);
		ak.vkFormatIdx = 3u; // VK_FORMAT_R32G32B32A32_SFLOAT
		ak.offset = static_cast<uint32_t>(offset);
	};
	const uint32_t inputs = gS.renderer->GetGL4Runtime().GetCompatInputs(progId);
	addAttrib(VkGL4Runtime::COMPAT_LOC_VERTEX, offsetof(CompatVertex, pos));
	if ((inputs & (1u << VkGL4Runtime::COMPAT_LOC_COLOR)) != 0u) addAttrib(VkGL4Runtime::COMPAT_LOC_COLOR, offsetof(CompatVertex, color));
	if ((inputs & (1u << VkGL4Runtime::COMPAT_LOC_TEXCOORD0)) != 0u) addAttrib(VkGL4Runtime::COMPAT_LOC_TEXCOORD0, offsetof(CompatVertex, texCoord0));
	if ((inputs & (1u << VkGL4Runtime::COMPAT_LOC_TEXCOORD1)) != 0u) addAttrib(VkGL4Runtime::COMPAT_LOC_TEXCOORD1, offsetof(CompatVertex, texCoord1));
	DispatchGL4Draw(in);
}

// Built-in program for fixed-function draws that multiply two textures, which VkOverlayRenderer can't do
static GLuint GetTwoTextureProgram()
{
	static constexpr GLuint PROG_ID = 0xFFFFFF00u; // above anything shim_glCreateProgram hands out
	auto& rt = gS.renderer->GetGL4Runtime();
	if (gS.twoTexProgState == 0) {
		static const std::string frag =
			"#version 150 compatibility\n"
			"uniform sampler2D tex0;\n"
			"uniform sampler2D tex1;\n"
			"uniform float alphaRef;\n"
			"void main() {\n"
			"	gl_FragColor = gl_Color * texture2D(tex0, gl_TexCoord[0].st) * texture2D(tex1, gl_TexCoord[1].st);\n"
			"	if (gl_FragColor.a <= alphaRef) discard;\n"
			"}\n";
		std::unordered_map<std::string, GLint> attribLocs;
		std::string log;
		const bool ok = rt.LinkProgram(gS.renderer->GetContext(), PROG_ID, "", "", frag, attribLocs, log);
		gS.twoTexProgState = ok ? 1 : -1;
		if (ok) {
			const int unit1 = 1;
			rt.SetUniformInt(PROG_ID, rt.GetUniformLocation(PROG_ID, "tex1"), 1, 1, &unit1);
		} else {
			LOG_L(L_WARNING, "[VkGLShim] two-texture program: %s", log.c_str());
		}
	}
	if (gS.twoTexProgState < 0)
		return 0u;
	const float alphaRef = (gS.alphaTestEnabled && gS.alphaFunc == GL_GREATER) ? gS.alphaRef : -1.0f;
	rt.SetUniformFloat(PROG_ID, rt.GetUniformLocation(PROG_ID, "alphaRef"), 1, 1, &alphaRef);
	return PROG_ID;
}

/*
 * SubmitPrimitives
 *	  Core submission funnel for all non-indexed/decoded immediate-mode,
 *	  client-array, display-list, and built-in shader draws.
 *	    1. Compatibility NativeVkGL4 draws (gl_Vertex + gl_ModelViewProj)
 *	       are triangulated into vec4 positions and forwarded to
 *	       DispatchGL4Draw().
 *	    2. When polygonMode is GL_LINE, filled primitives are converted to
 *	       perimeter line segments (no interior diagonals).
 *	    3. IconsAtlas draws split contiguous triangle runs between texture
 *	       unit 0 (mainTex) and unit 1 (custTex) while preserving painter's
 *	       order and alpha testing.
 *	    4. Offscreen FBO targets queue into VkOverlayRenderer with GL's
 *	       bottom-left origin; screen draws convert viewport/scissor to
 *	       Vulkan's top-left origin.
 */
static void SubmitPrimitives(GLenum primMode, const VkUiVertex* verts, uint32_t vertCount, bool applyLiveColor = false, const VertexExtra* extras = nullptr, const DListOp* listOp = nullptr)
{
	if (!gS.active || !gS.renderer || verts == nullptr || vertCount == 0)
		return;
	const uint8_t colorWriteMask =
		(gS.colorMask[0] ? 1u : 0u) | (gS.colorMask[1] ? 2u : 0u) |
		(gS.colorMask[2] ? 4u : 0u) | (gS.colorMask[3] ? 8u : 0u);
	const bool hasDepthWrite = (gS.boundDrawFbo == 0) && gS.depthTestEnabled && gS.depthMask;
	const bool hasStencilWrite = (gS.boundDrawFbo == 0) && gS.stencilEnabled
		&& ((gS.stencilWriteMaskFront | gS.stencilWriteMaskBack) != 0u);
	if (colorWriteMask == 0u && !hasDepthWrite && !hasStencilWrite)
		return;

	// If active shader is an unsupported GL4 world shader, skip cleanly!
	ShimProgramObj* activeProg = nullptr;
	if (gS.boundProgram != 0) {
		auto pit = gS.programs.find(gS.boundProgram);
		if (pit != gS.programs.end()) {
			activeProg = &pit->second;
			if (activeProg->kind == ShimShaderKind::UnsupportedGL4 || activeProg->kind == ShimShaderKind::NoopEnginePass)
				return;
			if (activeProg->kind == ShimShaderKind::NativeVkGL4) {
				SubmitNativePrimitives(gS.boundProgram, primMode, verts, vertCount, applyLiveColor, extras, listOp);
				return;
			}
		}
	} else if (extras != nullptr && gS.enabledTex2D[0] && gS.enabledTex2D[1] && gS.boundTex2D[0] != 0 && gS.boundTex2D[1] != 0 && IsGL4RuntimeAvailable()) {
		if (const GLuint progId = GetTwoTextureProgram(); progId != 0u) {
			SubmitNativePrimitives(progId, primMode, verts, vertCount, applyLiveColor, extras, listOp);
			return;
		}
	}

	// Build triangle or line index list (fast-path GL_TRIANGLES / GL_LINES / GL_QUADS directly on screen)
	VkUiTopology topo = VkUiTopology::Triangles;
	uint32_t directArrayVertCount = 0;
	uint32_t directQuadVertCount = 0;
	const bool wireframe = (gS.polygonMode == GL_LINE);
	const bool isIconsAtlas = (activeProg != nullptr && activeProg->kind == ShimShaderKind::IconsAtlas);
	const bool allowDirectArrays = (gS.boundDrawFbo == 0) && !wireframe && !isIconsAtlas;

	if (allowDirectArrays && primMode == GL_TRIANGLES) {
		directArrayVertCount = (vertCount / 3u) * 3u;
		if (directArrayVertCount == 0u) return;
	} else if (allowDirectArrays && primMode == GL_LINES) {
		topo = VkUiTopology::Lines;
		directArrayVertCount = (vertCount / 2u) * 2u;
		if (directArrayVertCount == 0u) return;
	} else if (allowDirectArrays && primMode == GL_QUADS) {
		directQuadVertCount = (vertCount / 4u) * 4u;
		if (directQuadVertCount == 0u) return;
	} else {
		gS.scratchIndcs.clear();
		switch (primMode) {
			case GL_TRIANGLES: {
				const uint32_t triCount = vertCount / 3u;
				if (triCount == 0u) return;
				if (wireframe) {
					topo = VkUiTopology::Lines;
					gS.scratchIndcs.resize(triCount * 6u);
					uint32_t* out = gS.scratchIndcs.data();
					for (uint32_t t = 0; t < triCount; ++t) {
						const uint32_t b = t * 3u;
						out[0] = b + 0u; out[1] = b + 1u;
						out[2] = b + 1u; out[3] = b + 2u;
						out[4] = b + 2u; out[5] = b + 0u;
						out += 6;
					}
				} else {
					const uint32_t n = triCount * 3u;
					gS.scratchIndcs.resize(n);
					for (uint32_t i = 0; i < n; ++i) gS.scratchIndcs[i] = i;
				}
			} break;
			case GL_TRIANGLE_STRIP: {
				if (vertCount < 3u) return;
				if (wireframe) {
					topo = VkUiTopology::Lines;
					gS.scratchIndcs.reserve((vertCount - 2u) * 6u);
					for (uint32_t i = 0; i + 2u < vertCount; ++i) {
						gS.scratchIndcs.push_back(i);      gS.scratchIndcs.push_back(i + 1u);
						gS.scratchIndcs.push_back(i + 1u); gS.scratchIndcs.push_back(i + 2u);
						gS.scratchIndcs.push_back(i + 2u); gS.scratchIndcs.push_back(i);
					}
				} else {
					gS.scratchIndcs.reserve((vertCount - 2u) * 3u);
					for (uint32_t i = 0; i + 2u < vertCount; ++i) {
						if ((i & 1u) == 0u) {
							gS.scratchIndcs.push_back(i);
							gS.scratchIndcs.push_back(i + 1u);
							gS.scratchIndcs.push_back(i + 2u);
						} else {
							gS.scratchIndcs.push_back(i + 1u);
							gS.scratchIndcs.push_back(i);
							gS.scratchIndcs.push_back(i + 2u);
						}
					}
				}
			} break;
			case GL_TRIANGLE_FAN:
			case GL_POLYGON: {
				if (vertCount < 3u) return;
				if (wireframe) {
					topo = VkUiTopology::Lines;
					gS.scratchIndcs.reserve(vertCount * 2u);
					for (uint32_t i = 0; i + 1u < vertCount; ++i) {
						gS.scratchIndcs.push_back(i);
						gS.scratchIndcs.push_back(i + 1u);
					}
					gS.scratchIndcs.push_back(vertCount - 1u);
					gS.scratchIndcs.push_back(0u);
				} else {
					gS.scratchIndcs.reserve((vertCount - 2u) * 3u);
					for (uint32_t i = 1u; i + 1u < vertCount; ++i) {
						gS.scratchIndcs.push_back(0u);
						gS.scratchIndcs.push_back(i);
						gS.scratchIndcs.push_back(i + 1u);
					}
				}
			} break;
			case GL_QUADS: {
				const uint32_t qCount = vertCount / 4u;
				if (qCount == 0u) return;
				if (wireframe) {
					topo = VkUiTopology::Lines;
					gS.scratchIndcs.resize(qCount * 8u);
					uint32_t* out = gS.scratchIndcs.data();
					for (uint32_t q = 0; q < qCount; ++q) {
						const uint32_t b = q * 4u;
						out[0] = b + 0u; out[1] = b + 1u;
						out[2] = b + 1u; out[3] = b + 2u;
						out[4] = b + 2u; out[5] = b + 3u;
						out[6] = b + 3u; out[7] = b + 0u;
						out += 8;
					}
				} else {
					gS.scratchIndcs.resize(qCount * 6u);
					uint32_t* out = gS.scratchIndcs.data();
					for (uint32_t q = 0; q < qCount; ++q) {
						const uint32_t b = q * 4u;
						out[0] = b + 0u; out[1] = b + 1u; out[2] = b + 2u;
						out[3] = b + 0u; out[4] = b + 2u; out[5] = b + 3u;
						out += 6;
					}
				}
			} break;
			case GL_QUAD_STRIP: {
				if (vertCount < 4u) return;
				if (wireframe) {
					topo = VkUiTopology::Lines;
					for (uint32_t i = 0; i + 3u < vertCount; i += 2u) {
						gS.scratchIndcs.push_back(i + 0u); gS.scratchIndcs.push_back(i + 1u);
						gS.scratchIndcs.push_back(i + 1u); gS.scratchIndcs.push_back(i + 3u);
						gS.scratchIndcs.push_back(i + 3u); gS.scratchIndcs.push_back(i + 2u);
						gS.scratchIndcs.push_back(i + 2u); gS.scratchIndcs.push_back(i + 0u);
					}
				} else {
					for (uint32_t i = 0; i + 3u < vertCount; i += 2u) {
						gS.scratchIndcs.push_back(i + 0u);
						gS.scratchIndcs.push_back(i + 1u);
						gS.scratchIndcs.push_back(i + 3u);
						gS.scratchIndcs.push_back(i + 0u);
						gS.scratchIndcs.push_back(i + 3u);
						gS.scratchIndcs.push_back(i + 2u);
					}
				}
			} break;
			case GL_LINES: {
				topo = VkUiTopology::Lines;
				const uint32_t n = (vertCount / 2u) * 2u;
				gS.scratchIndcs.resize(n);
				for (uint32_t i = 0; i < n; ++i) gS.scratchIndcs[i] = i;
			} break;
			case GL_LINE_STRIP: {
				topo = VkUiTopology::Lines;
				if (vertCount < 2u) return;
				gS.scratchIndcs.reserve((vertCount - 1u) * 2u);
				for (uint32_t i = 0; i + 1u < vertCount; ++i) {
					gS.scratchIndcs.push_back(i);
					gS.scratchIndcs.push_back(i + 1u);
				}
			} break;
			case GL_LINE_LOOP: {
				topo = VkUiTopology::Lines;
				if (vertCount < 2u) return;
				gS.scratchIndcs.reserve(vertCount * 2u);
				for (uint32_t i = 0; i + 1u < vertCount; ++i) {
					gS.scratchIndcs.push_back(i);
					gS.scratchIndcs.push_back(i + 1u);
				}
				gS.scratchIndcs.push_back(vertCount - 1u);
				gS.scratchIndcs.push_back(0u);
			} break;
			default:
				return;
		}
		if (gS.scratchIndcs.empty())
			return;
	}

	// Compute MVP = Projection * ModelView
	const Mat4 mvp = Mat4::Mul(gS.matStack[1].back(), gS.matStack[0].back());

	// Apply texture matrix if non-identity
	const VkUiVertex* finalVerts = verts;
	if (!gS.matStack[2].back().IsIdentity()) {
		const Mat4& tm = gS.matStack[2].back();
		gS.scratchVerts.assign(verts, verts + vertCount);
		for (auto& v : gS.scratchVerts) {
			const float u = v.u, w = v.v;
			v.u = tm.m[0] * u + tm.m[4] * w + tm.m[12];
			v.v = tm.m[1] * u + tm.m[5] * w + tm.m[13];
		}
		finalVerts = gS.scratchVerts.data();
	}

	VkOverlayDrawDesc desc{};
	std::memcpy(desc.mvp, mvp.m, sizeof(desc.mvp));
	desc.topology = topo;
	desc.lineWidth = gS.lineWidth;
	bool blendIsFast = ResolveBlendModeExact(desc.blend);
	desc.depth = ResolveDepthMode();
	desc.flags = VK_UI_FLAG_GL_NDC_YFLIP;
	if (gS.alphaTestEnabled) {
		desc.flags |= VK_UI_FLAG_ALPHA_TEST | (GlAlphaFuncToCode(gS.alphaFunc) << 2u);
		desc.alphaRef = gS.alphaRef;
	}

	// Determine texture slot & shading mode via O(1) direct-indexed cache (zero hash lookup!)
	const uint32_t texUnit = activeProg ? static_cast<uint32_t>(std::clamp(activeProg->texUnit, 0, 31)) : 0u;
	const GLuint boundTexId = gS.boundTex2D[texUnit];
	uint32_t slot = VkTextureCache::FALLBACK_WHITE;
	bool texAlphaOnly = false;
	if (boundTexId != 0 && boundTexId < gS.texFastInfo.size()) {
		const uint32_t packed = gS.texFastInfo[boundTexId];
		if (packed != 0u) {
			slot = packed & 0x7FFFFFFFu;
			texAlphaOnly = (packed & 0x80000000u) != 0u;
		}
	}

	if (activeProg != nullptr) {
		std::memcpy(desc.colorMod, activeProg->ucolor, sizeof(desc.colorMod));
		std::memcpy(desc.srcClamp, activeProg->srcClamp, sizeof(desc.srcClamp));
		if (applyLiveColor) {
			for (int c = 0; c < 4; ++c) desc.colorMod[c] *= gS.curColor[c];
		}
		switch (activeProg->kind) {
			case ShimShaderKind::FontAlpha:
				desc.texSlot = slot;
				desc.mode = VkUiMode::FontAlphaTexel;
				break;
			case ShimShaderKind::FontColor:
				desc.texSlot = slot;
				desc.mode = VkUiMode::FontColorTexel;
				break;
			case ShimShaderKind::TextureRenderAtlas:
				// TextureRenderAtlas already provides clip-space [-1, 1] coords directly (no GL MVP)!
				std::memcpy(desc.mvp, Mat4::Identity().m, sizeof(desc.mvp));
				desc.flags = 0u; // preserve exact mip-pixel orientation inside atlas!
				desc.texSlot = slot;
				desc.mode = VkUiMode::TexClampedLod0;
				desc.blend = VkUiBlend::None;
				desc.depth = VkUiDepth::Off;
				blendIsFast = true;
				break;
			case ShimShaderKind::RenderBufferSolid:
			case ShimShaderKind::RenderBufferColor:
				desc.texSlot = VkTextureCache::FALLBACK_WHITE;
				desc.mode = VkUiMode::Solid;
				break;
			case ShimShaderKind::RenderBufferTex:
			case ShimShaderKind::RenderBufferTexColor:
				desc.texSlot = slot;
				desc.mode = texAlphaOnly ? VkUiMode::TexR8Alpha : VkUiMode::TexRGBA;
				break;
			case ShimShaderKind::PipLos: {
				std::memcpy(desc.mvp, Mat4::Identity().m, sizeof(desc.mvp));
				desc.texSlot = slot;
				uint32_t radSlot = VkTextureCache::FALLBACK_WHITE;
				const GLuint radTexId = gS.boundTex2D[1];
				if (radTexId != 0 && radTexId < gS.texFastInfo.size()) {
					const uint32_t packed = gS.texFastInfo[radTexId];
					if (packed != 0u)
						radSlot = packed & 0x7FFFFFFFu;
				}
				desc.srcClamp[0] = activeProg->pipLosScale;
				desc.srcClamp[1] = activeProg->pipShowRadar;
				desc.srcClamp[2] = static_cast<float>(radSlot);
				desc.srcClamp[3] = 0.0f;
				desc.mode = VkUiMode::PipLosDarken;
				desc.blend = VkUiBlend::None;
				desc.depth = VkUiDepth::Off;
				blendIsFast = true;
				break;
			}
			case ShimShaderKind::IconsAtlas: {
				desc.texSlot = slot;
				desc.mode = VkUiMode::TexRGBA;
				if (activeProg->alphaCtrl[1] > 0.5f) {
					desc.flags |= VK_UI_FLAG_ALPHA_TEST;
					desc.alphaRef = activeProg->alphaCtrl[0];
				}
				break;
			}
			default:
				if (boundTexId != 0 && (gS.enabledTex2D[texUnit] || activeProg->kind == ShimShaderKind::SimplePassthrough)) {
					desc.texSlot = slot;
					desc.mode = texAlphaOnly ? VkUiMode::TexR8Alpha : VkUiMode::TexRGBA;
				} else {
					desc.texSlot = VkTextureCache::FALLBACK_WHITE;
					desc.mode = VkUiMode::Solid;
				}
				break;
		}
	} else {
		// Fixed-function pipeline
		if (applyLiveColor) {
			std::memcpy(desc.colorMod, gS.curColor, sizeof(desc.colorMod));
		}
		if (gS.enabledTex2D[0] && boundTexId != 0) {
			desc.texSlot = slot;
			desc.mode = texAlphaOnly ? VkUiMode::TexR8Alpha : VkUiMode::TexRGBA;
		} else {
			desc.texSlot = VkTextureCache::FALLBACK_WHITE;
			desc.mode = VkUiMode::Solid;
		}
	}

	// Populate custom raster/blend/stencil/logic-op state when diverging from the fast-path pipeline presets.
	const bool isEngineInternal = (activeProg != nullptr)
		&& (activeProg->kind == ShimShaderKind::TextureRenderAtlas || activeProg->kind == ShimShaderKind::PipLos);
	const bool wantCustomMask = (colorWriteMask != 0xFu);
	const bool wantCull = !isEngineInternal && gS.cullFaceEnabled;
	const bool wantDepthFunc = (gS.boundDrawFbo == 0) && (desc.depth != VkUiDepth::Off) && (gS.depthFunc != GL_LEQUAL);
	const bool wantStencil = !isEngineInternal && (gS.boundDrawFbo == 0) && gS.stencilEnabled;
	const bool wantPolyOffset = !isEngineInternal && gS.polygonOffsetEnabled;
	const bool wantLogicOp = !isEngineInternal && gS.logicOpEnabled && (gS.logicOp != GL_COPY);
	const bool wantCustomBlend = !isEngineInternal && !blendIsFast && !wantLogicOp;
	if (wantCustomMask || wantCull || wantDepthFunc || wantStencil || wantPolyOffset || wantLogicOp || wantCustomBlend) {
		desc.hasCustomState = true;
		VkOverlayCustomState& cs = desc.customState;
		cs.colorWriteMask = colorWriteMask;
		if (wantPolyOffset) {
			cs.polygonOffsetEnable = 1u;
			cs.polygonOffsetFactor = gS.polygonOffsetFactor;
			cs.polygonOffsetUnits  = gS.polygonOffsetUnits;
		}
		if (wantCull) {
			if (gS.cullFace == GL_FRONT) cs.cullMode = 1u;
			else if (gS.cullFace == GL_FRONT_AND_BACK) cs.cullMode = 3u;
			else cs.cullMode = 2u;
			const bool yFlipped = (gS.boundDrawFbo == 0) && ((desc.flags & VK_UI_FLAG_GL_NDC_YFLIP) != 0u);
			const bool isCw = (gS.frontFace == GL_CW);
			cs.frontFace = (yFlipped ? isCw : !isCw) ? 1u : 0u;
		}
		cs.depthFunc = wantDepthFunc ? GlCompareToVk(gS.depthFunc) : static_cast<uint8_t>(VK_COMPARE_OP_LESS_OR_EQUAL);
		if (wantCustomBlend) {
			cs.useCustomBlend = 1u;
			cs.blendEnable = gS.blendEnabled ? 1u : 0u;
			cs.srcColor = GlBlendFactorToVk(gS.blendSrcRgb);
			cs.dstColor = GlBlendFactorToVk(gS.blendDstRgb);
			cs.colorOp  = GlBlendOpToVk(gS.blendEqRgb);
			cs.srcAlpha = GlBlendFactorToVk(gS.blendSrcA);
			cs.dstAlpha = GlBlendFactorToVk(gS.blendDstA);
			cs.alphaOp  = GlBlendOpToVk(gS.blendEqA);
		}
		if (wantLogicOp) {
			cs.logicOpEnable = 1u;
			cs.logicOp = GlLogicOpToVk(gS.logicOp);
			if (!gS.renderer->GetContext().hasLogicOp && gS.logicOp == GL_INVERT) {
				desc.mode = VkUiMode::Solid;
				desc.colorMod[0] = 1.0f; desc.colorMod[1] = 1.0f;
				desc.colorMod[2] = 1.0f; desc.colorMod[3] = 1.0f;
			}
		}
		if (wantStencil) {
			cs.stencilEnable = 1u;
			cs.stencilCompareFront = GlCompareToVk(gS.stencilFuncFront);
			cs.stencilFailFront    = GlStencilOpToVk(gS.stencilFailFront);
			cs.stencilZFailFront   = GlStencilOpToVk(gS.stencilZFailFront);
			cs.stencilZPassFront   = GlStencilOpToVk(gS.stencilZPassFront);
			cs.stencilCompareBack  = GlCompareToVk(gS.stencilFuncBack);
			cs.stencilFailBack     = GlStencilOpToVk(gS.stencilFailBack);
			cs.stencilZFailBack    = GlStencilOpToVk(gS.stencilZFailBack);
			cs.stencilZPassBack    = GlStencilOpToVk(gS.stencilZPassBack);
			cs.stencilCompareMaskFront = gS.stencilReadMaskFront & 0xFFu;
			cs.stencilWriteMaskFront   = gS.stencilWriteMaskFront & 0xFFu;
			cs.stencilRefFront         = static_cast<uint32_t>(std::max(0, gS.stencilRefFront)) & 0xFFu;
			cs.stencilCompareMaskBack  = gS.stencilReadMaskBack & 0xFFu;
			cs.stencilWriteMaskBack    = gS.stencilWriteMaskBack & 0xFFu;
			cs.stencilRefBack          = static_cast<uint32_t>(std::max(0, gS.stencilRefBack)) & 0xFFu;
		}
	}

	auto emitIconsRuns = [&](auto&& emitFn) {
		if (!isIconsAtlas || topo != VkUiTopology::Triangles || gS.decodeTexPages.size() != vertCount || (gS.scratchIndcs.size() % 3u) != 0u) {
			emitFn(desc.texSlot, gS.scratchIndcs.data(), static_cast<uint32_t>(gS.scratchIndcs.size()));
			return;
		}
		auto lookupTexSlot = [](GLuint texId) -> uint32_t {
			if (texId != 0 && texId < gS.texFastInfo.size()) {
				const uint32_t packed = gS.texFastInfo[texId];
				if (packed != 0u) return packed & 0x7FFFFFFFu;
			}
			return VkTextureCache::FALLBACK_WHITE;
		};
		const uint32_t slot0 = lookupTexSlot(gS.boundTex2D[0]);
		const uint32_t slot1 = lookupTexSlot(gS.boundTex2D[1]);
		const uint32_t* indcs = gS.scratchIndcs.data();
		const size_t total = gS.scratchIndcs.size();
		size_t runStart = 0;
		bool runPage1 = (indcs[0] < vertCount) && (gS.decodeTexPages[indcs[0]] != 0.0f);
		for (size_t i = 3; i < total; i += 3) {
			const bool page1 = (indcs[i] < vertCount) && (gS.decodeTexPages[indcs[i]] != 0.0f);
			if (page1 != runPage1) {
				emitFn(runPage1 ? slot1 : slot0, indcs + runStart, static_cast<uint32_t>(i - runStart));
				runStart = i;
				runPage1 = page1;
			}
		}
		if (runStart < total)
			emitFn(runPage1 ? slot1 : slot0, indcs + runStart, static_cast<uint32_t>(total - runStart));
	};

	// Offscreen FBO target? Queue into the main frame command buffer (batched per target, zero GPU stall!)
	if (gS.boundDrawFbo != 0) {
		auto fit = gS.fbos.find(gS.boundDrawFbo);
		if (fit != gS.fbos.end() && fit->second.colorTexId != 0) {
			auto tit = gS.textures.find(fit->second.colorTexId);
			if (tit != gS.textures.end()) {
				ShimTexture& dstT = tit->second;
				dstT.isScreenCopyTarget = false;
				const uint32_t mip = static_cast<uint32_t>(std::max(0, fit->second.colorMip));
				const uint32_t lay = static_cast<uint32_t>(std::max(0, fit->second.colorLayer));
				uint32_t dstSlot = dstT.bindlessSlot;
				bool validLayer = true;
				if (dstT.target == GL_TEXTURE_2D_ARRAY) {
					if (lay < dstT.layerSlots.size())
						dstSlot = dstT.layerSlots[lay];
					else
						validLayer = false;
				}
				auto& tc = gS.renderer->GetTextureCache();
				if (validLayer && dstSlot < tc.slots.size() && tc.slots[dstSlot].image.image != VK_NULL_HANDLE) {
					VkImageView subView = GetOrCreateTextureSubView(dstT, mip, lay);
					const VkImageObj& dstImg = tc.slots[dstSlot].image;
					const VkExtent2D mipExt{
						std::max(1u, dstImg.extent.width >> mip),
						std::max(1u, dstImg.extent.height >> mip)
					};
					if (subView != VK_NULL_HANDLE) {
						// In OpenGL FBOs, NDC y=-1 maps to row 0 (v=0) and NDC y=+1 to row H-1 (v=1).
						// Clearing GL_NDC_YFLIP gives Vulkan the exact same row-0 = bottom orientation!
						desc.flags &= ~VK_UI_FLAG_GL_NDC_YFLIP;
						desc.depth = VkUiDepth::Off;
						if (gS.viewport[0] != 0 || gS.viewport[1] != 0
						 || gS.viewport[2] != static_cast<int>(mipExt.width)
						 || gS.viewport[3] != static_cast<int>(mipExt.height)) {
							desc.hasViewport = true;
							desc.viewport = {
								static_cast<float>(gS.viewport[0]),
								static_cast<float>(gS.viewport[1]),
								static_cast<float>(std::max(1, gS.viewport[2])),
								static_cast<float>(std::max(1, gS.viewport[3])),
								0.0f, 1.0f
							};
						} else {
							desc.hasViewport = false;
						}
						if (gS.scissorEnabled) {
							desc.hasScissor = true;
							desc.scissor = {
								{ gS.scissor[0], gS.scissor[1] },
								{ static_cast<uint32_t>(std::max(0, gS.scissor[2])),
								  static_cast<uint32_t>(std::max(0, gS.scissor[3])) }
							};
						} else {
							desc.hasScissor = false;
						}
						if (IsRenderableColorFormat(dstImg.format)) {
							emitIconsRuns([&](uint32_t texSlot, const uint32_t* idxPtr, uint32_t idxCount) {
								desc.texSlot = texSlot;
								gS.renderer->GetOverlayRenderer().QueueOffscreenIndexed(
									dstImg.image, subView, dstImg.format, mipExt,
									mip, 0u, desc, finalVerts, vertCount,
									idxPtr, idxCount
								);
							});
						}
					}
				}
			}
		}
		return;
	}

	// Main screen target: convert OpenGL bottom-left viewport/scissor to Vulkan top-left
	const uint32_t dispW = std::max(1u, static_cast<uint32_t>(globalRendering ? globalRendering->winSizeX : 1920));
	const uint32_t dispH = std::max(1u, static_cast<uint32_t>(globalRendering ? globalRendering->winSizeY : 1080));

	if (gS.viewport[0] != 0 || gS.viewport[1] != 0
	 || gS.viewport[2] != static_cast<int>(dispW) || gS.viewport[3] != static_cast<int>(dispH)) {
		desc.hasViewport = true;
		desc.viewport.x = static_cast<float>(gS.viewport[0]);
		desc.viewport.y = static_cast<float>(static_cast<int>(dispH) - (gS.viewport[1] + gS.viewport[3]));
		desc.viewport.width = static_cast<float>(std::max(1, gS.viewport[2]));
		desc.viewport.height = static_cast<float>(std::max(1, gS.viewport[3]));
		desc.viewport.minDepth = 0.0f;
		desc.viewport.maxDepth = 1.0f;
	}

	if (gS.scissorEnabled) {
		desc.hasScissor = true;
		desc.scissor.offset.x = gS.scissor[0];
		desc.scissor.offset.y = static_cast<int32_t>(dispH) - (gS.scissor[1] + gS.scissor[3]);
		desc.scissor.extent.width  = static_cast<uint32_t>(std::max(0, gS.scissor[2]));
		desc.scissor.extent.height = static_cast<uint32_t>(std::max(0, gS.scissor[3]));
	}

	if (directQuadVertCount > 0u) {
		gS.renderer->GetOverlayRenderer().SubmitQuads(desc, finalVerts, directQuadVertCount);
	} else if (directArrayVertCount > 0u) {
		gS.renderer->GetOverlayRenderer().SubmitArrays(desc, finalVerts, directArrayVertCount);
	} else {
		emitIconsRuns([&](uint32_t texSlot, const uint32_t* idxPtr, uint32_t idxCount) {
			desc.texSlot = texSlot;
			gS.renderer->GetOverlayRenderer().SubmitIndexed(desc, finalVerts, vertCount, idxPtr, idxCount);
		});
	}
}

// Pre-resolved vertex attribute descriptor (eliminates per-vertex unordered_map lookups!)
struct ResolvedAttrib {
	const uint8_t* base = nullptr;
	size_t maxBytes = 0;
	uint32_t stride = 0;
	uint32_t elemBytes = 0;
	int count = 0;
	GLenum type = GL_FLOAT;
	bool normalized = false;
	bool valid = false;
};

static ResolvedAttrib ResolveAttrib(const AttribDesc& ad)
{
	ResolvedAttrib r{};
	if (ad.vboId != 0) {
		auto it = gS.buffers.find(ad.vboId);
		if (it == gS.buffers.end() || it->second.data.empty() || ad.offset >= it->second.data.size())
			return r;
		r.base = it->second.data.data() + ad.offset;
		r.maxBytes = it->second.data.size() - ad.offset;
	} else {
		r.base = reinterpret_cast<const uint8_t*>(ad.offset);
		if (r.base == nullptr)
			return r;
		r.maxBytes = size_t(-1);
	}
	uint32_t compSize = 4;
	switch (ad.type) {
		case GL_BYTE:
		case GL_UNSIGNED_BYTE:  compSize = 1; break;
		case GL_SHORT:
		case GL_UNSIGNED_SHORT: compSize = 2; break;
		case GL_DOUBLE:         compSize = 8; break;
		default:                compSize = 4; break;
	}
	r.count = std::clamp<int>(ad.size, 1, 4);
	r.elemBytes = static_cast<uint32_t>(ad.size) * compSize;
	r.stride = (ad.stride > 0) ? static_cast<uint32_t>(ad.stride) : r.elemBytes;
	r.type = ad.type;
	r.normalized = (ad.normalized != GL_FALSE);
	r.valid = true;
	return r;
}

static inline void ReadResolvedFloats(const ResolvedAttrib& r, uint32_t vertIdx, float out[4])
{
	if (!r.valid)
		return;
	const size_t byteOff = static_cast<size_t>(vertIdx) * r.stride;
	if (byteOff + r.elemBytes > r.maxBytes)
		return;
	const uint8_t* ptr = r.base + byteOff;
	if (r.type == GL_FLOAT) {
		std::memcpy(out, ptr, static_cast<size_t>(r.count) * 4u);
		return;
	}
	for (int c = 0; c < r.count; ++c) {
		switch (r.type) {
			case GL_DOUBLE: {
				double d = 0.0;
				std::memcpy(&d, ptr + c * 8, 8);
				out[c] = static_cast<float>(d);
			} break;
			case GL_UNSIGNED_BYTE: {
				const uint8_t u = ptr[c];
				out[c] = r.normalized ? (static_cast<float>(u) / 255.0f) : static_cast<float>(u);
			} break;
			case GL_BYTE: {
				const int8_t s = static_cast<int8_t>(ptr[c]);
				out[c] = r.normalized ? std::max(-1.0f, static_cast<float>(s) / 127.0f) : static_cast<float>(s);
			} break;
			case GL_SHORT: {
				int16_t s = 0;
				std::memcpy(&s, ptr + c * 2, 2);
				out[c] = r.normalized ? std::max(-1.0f, static_cast<float>(s) / 32767.0f) : static_cast<float>(s);
			} break;
			case GL_UNSIGNED_SHORT: {
				uint16_t u = 0;
				std::memcpy(&u, ptr + c * 2, 2);
				out[c] = r.normalized ? (static_cast<float>(u) / 65535.0f) : static_cast<float>(u);
			} break;
			case GL_INT: {
				int32_t s = 0;
				std::memcpy(&s, ptr + c * 4, 4);
				out[c] = static_cast<float>(s);
			} break;
			default: break;
		}
	}
}

/*
 * DecodeVertexArray
 *	  Reads vertex positions, UVs (including 3-component uvw icon atlas
 *	  coordinates into gS.decodeTexPages), and colors from either the
 *	  active VAO's generic attributes or legacy client arrays into a flat
 *	  VkUiVertex array. Prefers size-2 UVs over size-3 so normals in
 *	  VA_TYPE_TN layouts are never mistaken for texture coordinates.
 */
static bool IsNativeProgram(GLuint progId)
{
	const auto it = gS.programs.find(progId);
	return it != gS.programs.end() && it->second.kind == ShimShaderKind::NativeVkGL4;
}

static void DecodeVertexArray(const uint32_t* indexList, uint32_t count, uint32_t firstVertex, int32_t baseVertex, std::vector<VkUiVertex>& outVerts)
{
	outVerts.clear();
	gS.decodeTexPages.clear();

	const ShimVAO& vao = gS.ActiveVao();
	const bool useGeneric = vao.attribs[0].enabled;
	if (!useGeneric && !gS.clientVertEnabled)
		return;

	ResolvedAttrib rPos{};
	ResolvedAttrib rUv{};
	ResolvedAttrib rCol{};

	if (useGeneric) {
		int uvLoc = -1;
		int colLoc = -1;
		for (int i = 1; i < 6; ++i) {
			if (!vao.attribs[i].enabled)
				continue;
			if (vao.attribs[i].type == GL_UNSIGNED_BYTE && vao.attribs[i].size >= 3) {
				colLoc = i;
			} else if (vao.attribs[i].size == 2 && uvLoc < 0) {
				uvLoc = i;
			} else if (vao.attribs[i].size == 4 && colLoc < 0) {
				colLoc = i;
			}
		}
		if (vao.attribs[1].enabled && vao.attribs[1].size == 2 && vao.attribs[1].type == GL_FLOAT)
			uvLoc = 1;
		else if (uvLoc < 0 && vao.attribs[1].enabled && vao.attribs[1].size == 3 && vao.attribs[1].type == GL_FLOAT)
			uvLoc = 1;
		if (vao.attribs[2].enabled && (vao.attribs[2].size == 4 || vao.attribs[2].type == GL_UNSIGNED_BYTE))
			colLoc = 2;
		if (vao.attribs[1].enabled && vao.attribs[1].type == GL_UNSIGNED_BYTE) {
			colLoc = 1;
			if (uvLoc == 1) uvLoc = -1;
		}
		rPos = ResolveAttrib(vao.attribs[0]);
		if (uvLoc >= 0)  rUv  = ResolveAttrib(vao.attribs[uvLoc]);
		if (colLoc >= 0) rCol = ResolveAttrib(vao.attribs[colLoc]);
	} else {
		rPos = ResolveAttrib(gS.clientVert);
		if (gS.clientTexEnabled) rUv  = ResolveAttrib(gS.clientTex);
		if (gS.clientColEnabled) rCol = ResolveAttrib(gS.clientCol);
	}

	if (!rPos.valid)
		return;

	const uint32_t defaultCol = (gS.boundProgram != 0 && !IsNativeProgram(gS.boundProgram))
		? 0xFFFFFFFFu
		: VkOverlayRenderer::PackRGBA8(gS.curColor[0], gS.curColor[1], gS.curColor[2], gS.curColor[3]);

	outVerts.resize(count);
	VkUiVertex* dst = outVerts.data();

	// Fast path for the 3 hottest Recoil layouts (VA_TYPE_TC, VA_TYPE_2DT/T, VA_TYPE_2DC/C):
	// float2/3 pos + optional float2 uv + optional packed ubyte4 RGBA color (direct 4B load, zero PackRGBA8!)
	const bool fastPos = (rPos.type == GL_FLOAT && (rPos.count == 2 || rPos.count == 3));
	const bool fastUv  = (!rUv.valid || (rUv.type == GL_FLOAT && (rUv.count == 2 || rUv.count == 3)));
	const bool fastCol = (!rCol.valid || (rCol.type == GL_UNSIGNED_BYTE && rCol.count == 4 && rCol.normalized));

	if (fastPos && fastUv && fastCol) {
		const bool pos3 = (rPos.count == 3);
		const bool hasUv = rUv.valid;
		const bool hasUvPage = (hasUv && rUv.count == 3);
		const bool hasCol = rCol.valid;
		if (hasUvPage) gS.decodeTexPages.resize(count, 0.0f);
		for (uint32_t i = 0; i < count; ++i) {
			const uint32_t vIdx = indexList
				? static_cast<uint32_t>(static_cast<int64_t>(indexList[i]) + baseVertex)
				: (firstVertex + i);
			VkUiVertex& v = dst[i];
			const size_t pOff = static_cast<size_t>(vIdx) * rPos.stride;
			if (pOff + rPos.elemBytes <= rPos.maxBytes) {
				const uint8_t* pp = rPos.base + pOff;
				std::memcpy(&v.x, pp, pos3 ? 12u : 8u);
				if (!pos3) v.z = 0.0f;
			} else {
				v.x = v.y = v.z = 0.0f;
			}
			if (hasUv) {
				const size_t uOff = static_cast<size_t>(vIdx) * rUv.stride;
				if (uOff + 8u <= rUv.maxBytes) {
					std::memcpy(&v.u, rUv.base + uOff, 8u);
					if (hasUvPage && uOff + 12u <= rUv.maxBytes) {
						std::memcpy(&gS.decodeTexPages[i], rUv.base + uOff + 8u, 4u);
					}
				} else {
					v.u = v.v = 0.0f;
				}
			} else {
				v.u = v.v = 0.0f;
			}
			if (hasCol) {
				const size_t cOff = static_cast<size_t>(vIdx) * rCol.stride;
				if (cOff + 4u <= rCol.maxBytes) {
					std::memcpy(&v.rgba, rCol.base + cOff, 4u);
				} else {
					v.rgba = defaultCol;
				}
			} else {
				v.rgba = defaultCol;
			}
		}
		return;
	}

	// General fallback path for all other vertex attribute types
	if (rUv.valid && rUv.count == 3) gS.decodeTexPages.resize(count, 0.0f);
	for (uint32_t i = 0; i < count; ++i) {
		const uint32_t vIdx = indexList
			? static_cast<uint32_t>(static_cast<int64_t>(indexList[i]) + baseVertex)
			: (firstVertex + i);

		VkUiVertex& v = dst[i];
		v.u = 0.0f;
		v.v = 0.0f;
		v.rgba = defaultCol;

		float pos[4]{ 0.0f, 0.0f, 0.0f, 1.0f };
		ReadResolvedFloats(rPos, vIdx, pos);
		v.x = pos[0]; v.y = pos[1]; v.z = pos[2];

		if (rUv.valid) {
			float uv[4]{ 0.0f, 0.0f, 0.0f, 0.0f };
			ReadResolvedFloats(rUv, vIdx, uv);
			v.u = uv[0]; v.v = uv[1];
			if (rUv.count == 3) gS.decodeTexPages[i] = uv[2];
		}
		if (rCol.valid) {
			float col[4]{ 1.0f, 1.0f, 1.0f, 1.0f };
			ReadResolvedFloats(rCol, vIdx, col);
			v.rgba = VkOverlayRenderer::PackRGBA8(col[0], col[1], col[2], col[3]);
		}
	}
}

// Replay a compiled display list
static void ExecuteDisplayList(GLuint id, int depth = 0);

// === Query Functions ===
static const GLubyte* APIENTRY shim_glGetString(GLenum name)
{
	switch (name) {
		case GL_VENDOR:                   return reinterpret_cast<const GLubyte*>(gS.vendorStr.c_str());
		case GL_RENDERER:                 return reinterpret_cast<const GLubyte*>(gS.rendererStr.c_str());
		case GL_VERSION:                  return reinterpret_cast<const GLubyte*>(gS.versionStr.c_str());
		case GL_SHADING_LANGUAGE_VERSION: return reinterpret_cast<const GLubyte*>(gS.glslVersionStr.c_str());
		case GL_EXTENSIONS:               return reinterpret_cast<const GLubyte*>("");
		default:                          return reinterpret_cast<const GLubyte*>("");
	}
}

static const GLubyte* APIENTRY shim_glGetStringi(GLenum name, GLuint index)
{
	if (name == GL_EXTENSIONS && index < gS.extensions.size())
		return reinterpret_cast<const GLubyte*>(gS.extensions[index].c_str());
	return reinterpret_cast<const GLubyte*>("");
}

static GLenum APIENTRY shim_glGetError()
{
	const GLenum err = gS.lastError;
	gS.lastError = GL_NO_ERROR;
	return err;
}

static GLboolean APIENTRY shim_glIsEnabled(GLenum cap)
{
	switch (cap) {
		case GL_BLEND:               return gS.blendEnabled ? GL_TRUE : GL_FALSE;
		case GL_COLOR_LOGIC_OP:      return gS.logicOpEnabled ? GL_TRUE : GL_FALSE;
		case GL_DEPTH_TEST:          return gS.depthTestEnabled ? GL_TRUE : GL_FALSE;
		case GL_ALPHA_TEST:          return gS.alphaTestEnabled ? GL_TRUE : GL_FALSE;
		case GL_SCISSOR_TEST:        return gS.scissorEnabled ? GL_TRUE : GL_FALSE;
		case GL_STENCIL_TEST:        return gS.stencilEnabled ? GL_TRUE : GL_FALSE;
		case GL_CULL_FACE:           return gS.cullFaceEnabled ? GL_TRUE : GL_FALSE;
		case GL_POLYGON_OFFSET_FILL: return gS.polygonOffsetEnabled ? GL_TRUE : GL_FALSE;
		case GL_PRIMITIVE_RESTART:   return gS.primitiveRestartEnabled ? GL_TRUE : GL_FALSE;
		case GL_TEXTURE_2D:          return gS.enabledTex2D[gS.activeTexUnit] ? GL_TRUE : GL_FALSE;
		default:              return GL_FALSE;
	}
}

static void APIENTRY shim_glGetIntegerv(GLenum pname, GLint* params)
{
	if (!params) return;
	static const GLint kCompFormats[] = {
		GL_COMPRESSED_RGB_S3TC_DXT1_EXT,
		GL_COMPRESSED_RGBA_S3TC_DXT1_EXT,
		GL_COMPRESSED_RGBA_S3TC_DXT3_EXT,
		GL_COMPRESSED_RGBA_S3TC_DXT5_EXT,
		GL_COMPRESSED_RED_RGTC1,
		GL_COMPRESSED_RG_RGTC2,
		GL_COMPRESSED_RGBA_BPTC_UNORM,
	};
	switch (pname) {
		case GL_MAJOR_VERSION:                   *params = GLAD_GL_VERSION_4_3 ? 4 : 3; break;
		case GL_MINOR_VERSION:                   *params = 3; break;
		case GL_NUM_EXTENSIONS:                  *params = static_cast<GLint>(gS.extensions.size()); break;
		case GL_MAX_TEXTURE_SIZE: {
			uint32_t lim = 16384u;
			if (gS.renderer && gS.renderer->GetContext().initialized)
				lim = std::min<uint32_t>(16384u, gS.renderer->GetContext().deviceProps.limits.maxImageDimension2D);
			*params = static_cast<GLint>(lim);
		} break;
		case GL_MAX_TEXTURE_COORDS:              *params = 8; break;
		case GL_MAX_TEXTURE_IMAGE_UNITS:         *params = 32; break;
		case GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS:*params = 64; break;
		case GL_MAX_VARYING_FLOATS:              *params = 64; break;
		case GL_MAX_VERTEX_ATTRIBS:              *params = 16; break;
		case GL_MAX_DRAW_BUFFERS:                *params = 8; break;
		case GL_MAX_COLOR_ATTACHMENTS:           *params = 8; break;
		case GL_MAX_ELEMENTS_INDICES:            *params = 65536; break;
		case GL_MAX_ELEMENTS_VERTICES:           *params = 65536; break;
		case GL_MAX_SAMPLES:                     *params = 1; break;
		case GL_MAX_ARRAY_TEXTURE_LAYERS:        *params = static_cast<GLint>(MAX_ARRAY_TEXTURE_LAYERS); break;
		case GL_NUM_COMPRESSED_TEXTURE_FORMATS:  *params = static_cast<GLint>(std::size(kCompFormats)); break;
		case GL_COMPRESSED_TEXTURE_FORMATS:      std::memcpy(params, kCompFormats, sizeof(kCompFormats)); break;
		case GL_VIEWPORT:                        std::memcpy(params, gS.viewport, sizeof(gS.viewport)); break;
		case GL_SCISSOR_BOX:                     std::memcpy(params, gS.scissor, sizeof(gS.scissor)); break;
		case GL_CURRENT_PROGRAM:                 *params = static_cast<GLint>(gS.boundProgram); break;
		case GL_DRAW_FRAMEBUFFER_BINDING:        *params = static_cast<GLint>(gS.boundDrawFbo); break;
		case GL_READ_FRAMEBUFFER_BINDING:        *params = static_cast<GLint>(gS.boundReadFbo); break;
		case GL_ARRAY_BUFFER_BINDING:            *params = static_cast<GLint>(gS.boundArrayBuf); break;
		case GL_ELEMENT_ARRAY_BUFFER_BINDING:    *params = static_cast<GLint>(gS.ActiveVao().eboId); break;
		case GL_PIXEL_PACK_BUFFER_BINDING:       *params = static_cast<GLint>(gS.boundPixelPackBuf); break;
		case GL_PIXEL_UNPACK_BUFFER_BINDING:     *params = static_cast<GLint>(gS.boundPixelUnpackBuf); break;
		case GL_TEXTURE_BINDING_2D:              *params = static_cast<GLint>(gS.boundTex2D[gS.activeTexUnit]); break;
		case GL_TEXTURE_BINDING_2D_ARRAY:        *params = static_cast<GLint>(gS.boundTexArray[gS.activeTexUnit]); break;
		case GL_TEXTURE_BINDING_CUBE_MAP:        *params = static_cast<GLint>(gS.boundTexCube[gS.activeTexUnit]); break;
		case GL_ACTIVE_TEXTURE:                  *params = static_cast<GLint>(GL_TEXTURE0 + gS.activeTexUnit); break;
		case GL_LIST_INDEX:                      *params = static_cast<GLint>(gS.recordingListId); break;
		case GL_LIST_MODE:
			*params = (gS.recordingListId != 0) ? (gS.recordingExecute ? GL_COMPILE_AND_EXECUTE : GL_COMPILE) : 0;
			break;
		case GL_PACK_ALIGNMENT:                  *params = gS.packAlignment; break;
		case GL_UNPACK_ALIGNMENT:                *params = gS.unpackAlignment; break;
		case GL_UNPACK_ROW_LENGTH:               *params = gS.unpackRowLength; break;
		case GL_STENCIL_REF:                     *params = gS.stencilRefFront; break;
		case GL_STENCIL_BACK_REF:                *params = gS.stencilRefBack; break;
		case GL_STENCIL_WRITEMASK:               *params = static_cast<GLint>(gS.stencilWriteMaskFront); break;
		case GL_STENCIL_BACK_WRITEMASK:          *params = static_cast<GLint>(gS.stencilWriteMaskBack); break;
		case GL_STENCIL_VALUE_MASK:              *params = static_cast<GLint>(gS.stencilReadMaskFront); break;
		case GL_STENCIL_BACK_VALUE_MASK:         *params = static_cast<GLint>(gS.stencilReadMaskBack); break;
		case GL_STENCIL_FUNC:                    *params = static_cast<GLint>(gS.stencilFuncFront); break;
		case GL_STENCIL_BACK_FUNC:               *params = static_cast<GLint>(gS.stencilFuncBack); break;
		case GL_STENCIL_FAIL:                    *params = static_cast<GLint>(gS.stencilFailFront); break;
		case GL_STENCIL_PASS_DEPTH_FAIL:         *params = static_cast<GLint>(gS.stencilZFailFront); break;
		case GL_STENCIL_PASS_DEPTH_PASS:         *params = static_cast<GLint>(gS.stencilZPassFront); break;
		case GL_STENCIL_BACK_FAIL:               *params = static_cast<GLint>(gS.stencilFailBack); break;
		case GL_STENCIL_BACK_PASS_DEPTH_FAIL:    *params = static_cast<GLint>(gS.stencilZFailBack); break;
		case GL_STENCIL_BACK_PASS_DEPTH_PASS:    *params = static_cast<GLint>(gS.stencilZPassBack); break;
		case GL_STENCIL_BITS:                    *params = 8; break;
		case GL_STENCIL_CLEAR_VALUE:             *params = gS.stencilClearVal; break;
		case GL_BLEND_SRC_RGB:                   *params = static_cast<GLint>(gS.blendSrcRgb); break;
		case GL_BLEND_DST_RGB:                   *params = static_cast<GLint>(gS.blendDstRgb); break;
		case GL_BLEND_SRC_ALPHA:                 *params = static_cast<GLint>(gS.blendSrcA); break;
		case GL_BLEND_DST_ALPHA:                 *params = static_cast<GLint>(gS.blendDstA); break;
		case GL_BLEND_EQUATION_RGB:              *params = static_cast<GLint>(gS.blendEqRgb); break;
		case GL_BLEND_EQUATION_ALPHA:            *params = static_cast<GLint>(gS.blendEqA); break;
		case GL_DEPTH_FUNC:                      *params = static_cast<GLint>(gS.depthFunc); break;
		case GL_CULL_FACE_MODE:                  *params = static_cast<GLint>(gS.cullFace); break;
		case GL_FRONT_FACE:                      *params = static_cast<GLint>(gS.frontFace); break;
		case GL_POLYGON_MODE:                    *params = static_cast<GLint>(gS.polygonMode); break;
		case GL_ALPHA_TEST_FUNC:                 *params = static_cast<GLint>(gS.alphaFunc); break;
		case GL_LOGIC_OP_MODE:                   *params = static_cast<GLint>(gS.logicOp); break;
		case GL_SHADE_MODEL:                     *params = GL_SMOOTH; break;
		case GL_PRIMITIVE_RESTART_INDEX:         *params = static_cast<GLint>(gS.primitiveRestartIndex); break;
		case GL_MATRIX_MODE:
			*params = (gS.matrixMode == 0) ? GL_MODELVIEW : ((gS.matrixMode == 1) ? GL_PROJECTION : GL_TEXTURE);
			break;
		case GL_GPU_MEMORY_INFO_TOTAL_AVAILABLE_MEMORY_NVX:
		case GL_GPU_MEMORY_INFO_CURRENT_AVAILABLE_VIDMEM_NVX: {
			uint64_t vramKb = (gS.renderer && gS.renderer->GetContext().deviceLocalVramKB > 0)
				? gS.renderer->GetContext().deviceLocalVramKB
				: (8ull * 1024ull * 1024ull);
			*params = static_cast<GLint>(std::min<uint64_t>(vramKb, static_cast<uint64_t>(INT32_MAX)));
			break;
		}
		case GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT:
			*params = (gS.renderer && gS.renderer->GetContext().initialized)
				? static_cast<GLint>(std::max<VkDeviceSize>(256u, gS.renderer->GetContext().deviceProps.limits.minUniformBufferOffsetAlignment))
				: 256;
			break;
		case GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT:
			*params = (gS.renderer && gS.renderer->GetContext().initialized)
				? static_cast<GLint>(std::max<VkDeviceSize>(256u, gS.renderer->GetContext().deviceProps.limits.minStorageBufferOffsetAlignment))
				: 256;
			break;
		case GL_MAX_UNIFORM_BUFFER_BINDINGS:         *params = 16; break;
		case GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS:  *params = 16; break;
		case GL_MAX_UNIFORM_BLOCK_SIZE:              *params = 65536; break;
		case GL_MAX_SHADER_STORAGE_BLOCK_SIZE:       *params = 128 * 1024 * 1024; break;
		case GL_MAX_GEOMETRY_OUTPUT_VERTICES:        *params = 256; break;
		case GL_MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS:*params = 1024; break;
		default:
			*params = 0;
			break;
	}
}

static void APIENTRY shim_glGetFloatv(GLenum pname, GLfloat* params)
{
	if (!params) return;
	switch (pname) {
		case GL_MODELVIEW_MATRIX:  std::memcpy(params, gS.matStack[0].back().m, 16 * sizeof(float)); break;
		case GL_PROJECTION_MATRIX: std::memcpy(params, gS.matStack[1].back().m, 16 * sizeof(float)); break;
		case GL_TEXTURE_MATRIX:    std::memcpy(params, gS.matStack[2].back().m, 16 * sizeof(float)); break;
		case GL_CURRENT_COLOR:     std::memcpy(params, gS.curColor, 4 * sizeof(float)); break;
		case GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT:
			*params = (gS.renderer && gS.renderer->GetContext().initialized)
				? gS.renderer->GetContext().maxAnisotropy : 16.0f;
			break;
		case GL_VIEWPORT:
			for (int i = 0; i < 4; ++i) params[i] = static_cast<float>(gS.viewport[i]);
			break;
		case GL_LINE_WIDTH:            *params = gS.lineWidth; break;
		case GL_POINT_SIZE:            *params = 1.0f; break;
		case GL_POLYGON_OFFSET_FACTOR: *params = gS.polygonOffsetFactor; break;
		case GL_POLYGON_OFFSET_UNITS:  *params = gS.polygonOffsetUnits; break;
		case GL_ALPHA_TEST_REF:        *params = gS.alphaRef; break;
		case GL_COLOR_CLEAR_VALUE:     std::memcpy(params, gS.clearColor, 4 * sizeof(float)); break;
		case GL_DEPTH_CLEAR_VALUE:     *params = gS.clearDepth; break;
		default:
			*params = 0.0f;
			break;
	}
}

static void APIENTRY shim_glGetBooleanv(GLenum pname, GLboolean* params)
{
	if (!params) return;
	switch (pname) {
		case GL_DEPTH_WRITEMASK: *params = gS.depthMask ? GL_TRUE : GL_FALSE; break;
		case GL_LIST_INDEX:      *params = (gS.recordingListId != 0) ? GL_TRUE : GL_FALSE; break;
		case GL_COLOR_WRITEMASK:
			for (int i = 0; i < 4; ++i) params[i] = gS.colorMask[i] ? GL_TRUE : GL_FALSE;
			break;
		default:
			*params = shim_glIsEnabled(pname);
			break;
	}
}

// === State Management ===
static void APIENTRY shim_glViewport(GLint x, GLint y, GLsizei w, GLsizei h)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::Viewport };
		op.ints[0] = x; op.ints[1] = y; op.ints[2] = w; op.ints[3] = h;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.viewport[0] = x; gS.viewport[1] = y; gS.viewport[2] = w; gS.viewport[3] = h;
}

static void APIENTRY shim_glScissor(GLint x, GLint y, GLsizei w, GLsizei h)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::Scissor };
		op.ints[0] = x; op.ints[1] = y; op.ints[2] = w; op.ints[3] = h;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.scissor[0] = x; gS.scissor[1] = y; gS.scissor[2] = w; gS.scissor[3] = h;
}

static void APIENTRY shim_glEnable(GLenum cap)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::Enable, cap };
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	switch (cap) {
		case GL_BLEND:               gS.blendEnabled = true; break;
		case GL_COLOR_LOGIC_OP:      gS.logicOpEnabled = true; break;
		case GL_DEPTH_TEST:          gS.depthTestEnabled = true; break;
		case GL_ALPHA_TEST:   gS.alphaTestEnabled = true; break;
		case GL_SCISSOR_TEST: gS.scissorEnabled = true; break;
		case GL_STENCIL_TEST: gS.stencilEnabled = true; break;
		case GL_CULL_FACE:           gS.cullFaceEnabled = true; break;
		case GL_POLYGON_OFFSET_FILL: gS.polygonOffsetEnabled = true; break;
		case GL_PRIMITIVE_RESTART:   gS.primitiveRestartEnabled = true; break;
		case GL_TEXTURE_2D:          gS.enabledTex2D[gS.activeTexUnit] = true; break;
		case GL_POINT_SPRITE:        gS.pointSpriteEnabled = true; break;
		default: break;
	}
}

static void APIENTRY shim_glDisable(GLenum cap)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::Disable, cap };
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	switch (cap) {
		case GL_BLEND:               gS.blendEnabled = false; break;
		case GL_COLOR_LOGIC_OP:      gS.logicOpEnabled = false; break;
		case GL_DEPTH_TEST:          gS.depthTestEnabled = false; break;
		case GL_ALPHA_TEST:   gS.alphaTestEnabled = false; break;
		case GL_SCISSOR_TEST: gS.scissorEnabled = false; break;
		case GL_STENCIL_TEST: gS.stencilEnabled = false; break;
		case GL_CULL_FACE:           gS.cullFaceEnabled = false; break;
		case GL_POLYGON_OFFSET_FILL: gS.polygonOffsetEnabled = false; break;
		case GL_PRIMITIVE_RESTART:   gS.primitiveRestartEnabled = false; break;
		case GL_TEXTURE_2D:          gS.enabledTex2D[gS.activeTexUnit] = false; break;
		case GL_POINT_SPRITE:        gS.pointSpriteEnabled = false; break;
		default: break;
	}
}

static void APIENTRY shim_glBlendFunc(GLenum sfactor, GLenum dfactor)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::BlendFunc, sfactor, dfactor };
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.blendSrcRgb = gS.blendSrcA = sfactor;
	gS.blendDstRgb = gS.blendDstA = dfactor;
}

static void APIENTRY shim_glBlendFuncSeparate(GLenum sRgb, GLenum dRgb, GLenum sA, GLenum dA)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::BlendFuncSeparate, sRgb, dRgb };
		op.ints[0] = static_cast<int>(sA);
		op.ints[1] = static_cast<int>(dA);
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.blendSrcRgb = sRgb; gS.blendDstRgb = dRgb;
	gS.blendSrcA = sA;     gS.blendDstA = dA;
}

static void APIENTRY shim_glDepthMask(GLboolean flag)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::DepthMask };
		op.uintA = (flag != GL_FALSE) ? 1u : 0u;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.depthMask = (flag != GL_FALSE);
}
static void APIENTRY shim_glDepthFunc(GLenum func)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::DepthFunc, func };
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.depthFunc = func;
}
static void APIENTRY shim_glCullFace(GLenum mode)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::CullFace, mode };
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.cullFace = mode;
}
static void APIENTRY shim_glFrontFace(GLenum mode)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::FrontFace, mode };
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.frontFace = mode;
}
static void APIENTRY shim_glPolygonMode(GLenum face, GLenum mode)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::PolygonMode, face, mode };
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.polygonMode = mode;
}
static void APIENTRY shim_glPolygonOffset(GLfloat factor, GLfloat units)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::PolygonOffset };
		op.floats[0] = factor;
		op.floats[1] = units;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.polygonOffsetFactor = factor;
	gS.polygonOffsetUnits = units;
}
static void APIENTRY shim_glLineWidth(GLfloat width)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::LineWidth };
		op.floats[0] = width;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.lineWidth = width;
}
static void APIENTRY shim_glPrimitiveRestartIndex(GLuint index) { gS.primitiveRestartIndex = index; }
static void APIENTRY shim_glBlendEquationSeparate(GLenum modeRgb, GLenum modeA)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::BlendEquation, modeRgb, modeA };
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.blendEqRgb = modeRgb;
	gS.blendEqA = modeA;
}
static void APIENTRY shim_glBlendEquation(GLenum mode)
{
	shim_glBlendEquationSeparate(mode, mode);
}
static void APIENTRY shim_glLogicOp(GLenum opcode)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::LogicOp, opcode };
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.logicOp = opcode;
}
static void APIENTRY shim_glAlphaFunc(GLenum func, GLclampf ref)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::AlphaFunc, func };
		op.floats[0] = ref;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.alphaFunc = func;
	gS.alphaRef = ref;
}
static void APIENTRY shim_glStencilFuncSeparate(GLenum face, GLenum func, GLint ref, GLuint mask)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::StencilFuncSeparate, face, func };
		op.ints[0] = ref;
		op.uintA = mask;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	if (face == GL_FRONT || face == GL_FRONT_AND_BACK) {
		gS.stencilFuncFront = func;
		gS.stencilRefFront = ref;
		gS.stencilReadMaskFront = mask & 0xFFu;
	}
	if (face == GL_BACK || face == GL_FRONT_AND_BACK) {
		gS.stencilFuncBack = func;
		gS.stencilRefBack = ref;
		gS.stencilReadMaskBack = mask & 0xFFu;
	}
}

static void APIENTRY shim_glStencilFunc(GLenum func, GLint ref, GLuint mask)
{
	shim_glStencilFuncSeparate(GL_FRONT_AND_BACK, func, ref, mask);
}

static void APIENTRY shim_glStencilOpSeparate(GLenum face, GLenum sfail, GLenum dpfail, GLenum dppass)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::StencilOpSeparate, face, sfail };
		op.ints[0] = static_cast<int>(dpfail);
		op.ints[1] = static_cast<int>(dppass);
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	if (face == GL_FRONT || face == GL_FRONT_AND_BACK) {
		gS.stencilFailFront = sfail;
		gS.stencilZFailFront = dpfail;
		gS.stencilZPassFront = dppass;
	}
	if (face == GL_BACK || face == GL_FRONT_AND_BACK) {
		gS.stencilFailBack = sfail;
		gS.stencilZFailBack = dpfail;
		gS.stencilZPassBack = dppass;
	}
}

static void APIENTRY shim_glStencilOp(GLenum sfail, GLenum dpfail, GLenum dppass)
{
	shim_glStencilOpSeparate(GL_FRONT_AND_BACK, sfail, dpfail, dppass);
}

static void APIENTRY shim_glStencilMaskSeparate(GLenum face, GLuint mask)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::StencilMaskSeparate, face };
		op.uintA = mask;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	if (face == GL_FRONT || face == GL_FRONT_AND_BACK)
		gS.stencilWriteMaskFront = mask & 0xFFu;
	if (face == GL_BACK || face == GL_FRONT_AND_BACK)
		gS.stencilWriteMaskBack = mask & 0xFFu;
}

static void APIENTRY shim_glStencilMask(GLuint mask)
{
	shim_glStencilMaskSeparate(GL_FRONT_AND_BACK, mask);
}

static void APIENTRY shim_glClearStencil(GLint s)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::ClearStencil };
		op.ints[0] = s;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.stencilClearVal = s;
}
static void APIENTRY shim_glColorMask(GLboolean r, GLboolean g, GLboolean b, GLboolean a)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::ColorMask };
		op.ints[0] = (r != GL_FALSE) ? 1 : 0;
		op.ints[1] = (g != GL_FALSE) ? 1 : 0;
		op.ints[2] = (b != GL_FALSE) ? 1 : 0;
		op.ints[3] = (a != GL_FALSE) ? 1 : 0;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.colorMask[0] = (r != GL_FALSE);
	gS.colorMask[1] = (g != GL_FALSE);
	gS.colorMask[2] = (b != GL_FALSE);
	gS.colorMask[3] = (a != GL_FALSE);
}

static void APIENTRY shim_glClearColor(GLclampf r, GLclampf g, GLclampf b, GLclampf a)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::ClearColor };
		op.floats[0] = r; op.floats[1] = g; op.floats[2] = b; op.floats[3] = a;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.clearColor[0] = r; gS.clearColor[1] = g; gS.clearColor[2] = b; gS.clearColor[3] = a;
}

static void APIENTRY shim_glClearDepth(GLclampd depth)
{
	const float clamped = std::clamp(static_cast<float>(depth), 0.0f, 1.0f);
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::ClearDepth };
		op.floats[0] = clamped;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.clearDepth = clamped;
}

static void APIENTRY shim_glClear(GLbitfield mask)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::Clear };
		op.uintA = static_cast<GLuint>(mask);
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	const uint8_t colorWriteMask =
		(gS.colorMask[0] ? 1u : 0u) | (gS.colorMask[1] ? 2u : 0u) |
		(gS.colorMask[2] ? 4u : 0u) | (gS.colorMask[3] ? 8u : 0u);
	const bool wantColor = ((mask & GL_COLOR_BUFFER_BIT) != 0) && (colorWriteMask != 0u);
	const bool partialColorMask = wantColor && (colorWriteMask != 0xFu);
	const bool wantDepth = ((mask & GL_DEPTH_BUFFER_BIT) != 0) && gS.depthMask;
	const bool wantStencil = ((mask & GL_STENCIL_BUFFER_BIT) != 0) && ((gS.stencilWriteMaskFront | gS.stencilWriteMaskBack) != 0u);
	if ((!wantColor && !wantDepth && !wantStencil) || !gS.renderer)
		return;
	if (gS.boundDrawFbo == 0) {
		auto& ov = gS.renderer->GetOverlayRenderer();
		if (wantColor && !partialColorMask && !gS.scissorEnabled && ov.queuedCmds.empty() && gS.clearDepth == 1.0f) {
			ov.RequestClear(
				gS.clearColor[0], gS.clearColor[1], gS.clearColor[2], gS.clearColor[3],
				static_cast<uint32_t>(gS.stencilClearVal & 0xFF)
			);
			return;
		}
		VkRect2D scRect{};
		if (gS.scissorEnabled) {
			const uint32_t dispH = std::max(1u, static_cast<uint32_t>(globalRendering ? globalRendering->winSizeY : 1080));
			scRect.offset.x = gS.scissor[0];
			scRect.offset.y = static_cast<int32_t>(dispH) - (gS.scissor[1] + gS.scissor[3]);
			scRect.extent.width  = static_cast<uint32_t>(std::max(0, gS.scissor[2]));
			scRect.extent.height = static_cast<uint32_t>(std::max(0, gS.scissor[3]));
		}
		if (partialColorMask) {
			// Emulate masked color clear with a fullscreen quad using the exact colorWriteMask.
			const VkUiVertex quad[4] = {
				{ -1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0xFFFFFFFFu },
				{  1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 0xFFFFFFFFu },
				{  1.0f,  1.0f, 0.0f, 1.0f, 1.0f, 0xFFFFFFFFu },
				{ -1.0f,  1.0f, 0.0f, 0.0f, 1.0f, 0xFFFFFFFFu },
			};
			VkOverlayDrawDesc cdesc{};
			std::memcpy(cdesc.mvp, Mat4::Identity().m, sizeof(cdesc.mvp));
			std::memcpy(cdesc.colorMod, gS.clearColor, sizeof(cdesc.colorMod));
			cdesc.texSlot = VkTextureCache::FALLBACK_WHITE;
			cdesc.mode = VkUiMode::Solid;
			cdesc.blend = VkUiBlend::None;
			cdesc.depth = VkUiDepth::Off;
			cdesc.topology = VkUiTopology::Triangles;
			cdesc.hasScissor = gS.scissorEnabled;
			cdesc.scissor = scRect;
			cdesc.hasCustomState = true;
			cdesc.customState.colorWriteMask = colorWriteMask;
			ov.SubmitQuads(cdesc, quad, 4u);
			if (wantDepth || wantStencil) {
				ov.QueueScreenClear(
					false, gS.clearColor,
					wantDepth, gS.clearDepth,
					wantStencil, static_cast<uint32_t>(gS.stencilClearVal & 0xFF),
					gS.scissorEnabled, scRect
				);
			}
			return;
		}
		ov.QueueScreenClear(
			wantColor, gS.clearColor,
			wantDepth, gS.clearDepth,
			wantStencil, static_cast<uint32_t>(gS.stencilClearVal & 0xFF),
			gS.scissorEnabled, scRect
		);
	} else {
		auto fit = gS.fbos.find(gS.boundDrawFbo);
		if (fit != gS.fbos.end() && fit->second.colorTexId != 0) {
			auto tit = gS.textures.find(fit->second.colorTexId);
			if (tit != gS.textures.end()) {
				const uint32_t mip = static_cast<uint32_t>(std::max(0, fit->second.colorMip));
				const uint32_t lay = static_cast<uint32_t>(std::max(0, fit->second.colorLayer));
				uint32_t dstSlot = tit->second.bindlessSlot;
				bool validLayer = true;
				if (tit->second.target == GL_TEXTURE_2D_ARRAY) {
					if (lay < tit->second.layerSlots.size())
						dstSlot = tit->second.layerSlots[lay];
					else
						validLayer = false;
				}
				auto& tc = gS.renderer->GetTextureCache();
				if (validLayer && dstSlot < tc.slots.size() && tc.slots[dstSlot].image.image != VK_NULL_HANDLE) {
					VkImageView subView = GetOrCreateTextureSubView(tit->second, mip, lay);
					const VkImageObj& dstImg = tc.slots[dstSlot].image;
					const VkExtent2D mipExt{
						std::max(1u, dstImg.extent.width >> mip),
						std::max(1u, dstImg.extent.height >> mip)
					};
					VkRect2D clearRect{
						{ gS.scissor[0], gS.scissor[1] },
						{ static_cast<uint32_t>(std::max(0, gS.scissor[2])),
						  static_cast<uint32_t>(std::max(0, gS.scissor[3])) }
					};
					const bool hasDepth = (fit->second.depthTexId != 0 || fit->second.depthRboId != 0);
					const bool doColor = wantColor && IsRenderableColorFormat(dstImg.format);
					const bool doDepth = wantDepth && hasDepth;
					if (doColor && partialColorMask) {
						if (doDepth) {
							gS.renderer->GetOverlayRenderer().QueueOffscreenClear(
								dstImg.image, subView, dstImg.format, mipExt,
								mip, 0u, nullptr, gS.scissorEnabled, clearRect,
								hasDepth, true, gS.clearDepth
							);
						}
						const VkUiVertex quad[4] = {
							{ -1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0xFFFFFFFFu },
							{  1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 0xFFFFFFFFu },
							{  1.0f,  1.0f, 0.0f, 1.0f, 1.0f, 0xFFFFFFFFu },
							{ -1.0f,  1.0f, 0.0f, 0.0f, 1.0f, 0xFFFFFFFFu },
						};
						static constexpr uint32_t kQuadIdx[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
						VkOverlayDrawDesc cdesc{};
						std::memcpy(cdesc.mvp, Mat4::Identity().m, sizeof(cdesc.mvp));
						std::memcpy(cdesc.colorMod, gS.clearColor, sizeof(cdesc.colorMod));
						cdesc.texSlot = VkTextureCache::FALLBACK_WHITE;
						cdesc.mode = VkUiMode::Solid;
						cdesc.blend = VkUiBlend::None;
						cdesc.depth = VkUiDepth::Off;
						cdesc.topology = VkUiTopology::Triangles;
						cdesc.hasScissor = gS.scissorEnabled;
						cdesc.scissor = clearRect;
						cdesc.hasCustomState = true;
						cdesc.customState.colorWriteMask = colorWriteMask;
						gS.renderer->GetOverlayRenderer().QueueOffscreenIndexed(
							dstImg.image, subView, dstImg.format, mipExt,
							mip, 0u, cdesc, quad, 4u, kQuadIdx, 6u
						);
					} else if (doColor || doDepth) {
						gS.renderer->GetOverlayRenderer().QueueOffscreenClear(
							dstImg.image, subView, dstImg.format, mipExt,
							mip, 0u, doColor ? gS.clearColor : nullptr, gS.scissorEnabled, clearRect,
							hasDepth, doDepth, gS.clearDepth
						);
					}
				}
			}
		}
	}
}

static void APIENTRY shim_glPushAttrib(GLbitfield mask)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::PushAttrib };
		op.uintA = static_cast<GLuint>(mask);
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	SavedAttribState st{};
	st.mask = mask;
	st.blend = gS.blendEnabled;
	st.logicOpEnabled = gS.logicOpEnabled;
	st.depthTest = gS.depthTestEnabled;
	st.depthMask = gS.depthMask;
	st.depthFunc = gS.depthFunc;
	st.alphaTest = gS.alphaTestEnabled;
	st.scissorTest = gS.scissorEnabled;
	st.stencilTest = gS.stencilEnabled;
	st.stencilFuncFront = gS.stencilFuncFront;
	st.stencilRefFront = gS.stencilRefFront;
	st.stencilReadMaskFront = gS.stencilReadMaskFront;
	st.stencilWriteMaskFront = gS.stencilWriteMaskFront;
	st.stencilFailFront = gS.stencilFailFront;
	st.stencilZFailFront = gS.stencilZFailFront;
	st.stencilZPassFront = gS.stencilZPassFront;
	st.stencilFuncBack = gS.stencilFuncBack;
	st.stencilRefBack = gS.stencilRefBack;
	st.stencilReadMaskBack = gS.stencilReadMaskBack;
	st.stencilWriteMaskBack = gS.stencilWriteMaskBack;
	st.stencilFailBack = gS.stencilFailBack;
	st.stencilZFailBack = gS.stencilZFailBack;
	st.stencilZPassBack = gS.stencilZPassBack;
	st.stencilClearVal = gS.stencilClearVal;
	st.cullFaceEnabled = gS.cullFaceEnabled;
	st.cullFace = gS.cullFace;
	st.frontFace = gS.frontFace;
	st.polygonMode = gS.polygonMode;
	st.polygonOffsetEnabled = gS.polygonOffsetEnabled;
	st.polygonOffsetFactor = gS.polygonOffsetFactor;
	st.polygonOffsetUnits = gS.polygonOffsetUnits;
	st.lineWidth = gS.lineWidth;
	st.activeTexUnit = gS.activeTexUnit;
	for (size_t u = 0; u < 32u; ++u) {
		st.enabledTex2D[u] = gS.enabledTex2D[u];
		st.boundTex2D[u] = gS.boundTex2D[u];
	}
	std::memcpy(st.colorMask, gS.colorMask, sizeof(st.colorMask));
	st.blendSrcRgb = gS.blendSrcRgb;
	st.blendDstRgb = gS.blendDstRgb;
	st.blendSrcA = gS.blendSrcA;
	st.blendDstA = gS.blendDstA;
	st.blendEqRgb = gS.blendEqRgb;
	st.blendEqA = gS.blendEqA;
	st.logicOp = gS.logicOp;
	st.alphaFunc = gS.alphaFunc;
	st.alphaRef = gS.alphaRef;
	std::memcpy(st.clearColor, gS.clearColor, sizeof(st.clearColor));
	st.clearDepth = gS.clearDepth;
	std::memcpy(st.color, gS.curColor, sizeof(st.color));
	std::memcpy(st.viewport, gS.viewport, sizeof(st.viewport));
	std::memcpy(st.scissor, gS.scissor, sizeof(st.scissor));
	gS.attribStack.push_back(st);
}

static void APIENTRY shim_glPopAttrib()
{
	if (gS.recordingListId != 0) {
		gS.lists[gS.recordingListId].ops.push_back(DListOp{ DListOpType::PopAttrib });
		if (!gS.recordingExecute) return;
	}
	if (gS.attribStack.empty())
		return;
	const SavedAttribState st = gS.attribStack.back();
	gS.attribStack.pop_back();
	const GLbitfield m = (st.mask == 0) ? GL_ALL_ATTRIB_BITS : st.mask;
	if ((m & GL_COLOR_BUFFER_BIT) != 0) {
		gS.blendEnabled = st.blend;
		gS.logicOpEnabled = st.logicOpEnabled;
		gS.alphaTestEnabled = st.alphaTest;
		std::memcpy(gS.colorMask, st.colorMask, sizeof(gS.colorMask));
		gS.blendSrcRgb = st.blendSrcRgb;
		gS.blendDstRgb = st.blendDstRgb;
		gS.blendSrcA = st.blendSrcA;
		gS.blendDstA = st.blendDstA;
		gS.blendEqRgb = st.blendEqRgb;
		gS.blendEqA = st.blendEqA;
		gS.logicOp = st.logicOp;
		gS.alphaFunc = st.alphaFunc;
		gS.alphaRef = st.alphaRef;
		std::memcpy(gS.clearColor, st.clearColor, sizeof(gS.clearColor));
	}
	if ((m & GL_DEPTH_BUFFER_BIT) != 0) {
		gS.depthTestEnabled = st.depthTest;
		gS.depthMask = st.depthMask;
		gS.depthFunc = st.depthFunc;
		gS.clearDepth = st.clearDepth;
	}
	if ((m & GL_STENCIL_BUFFER_BIT) != 0) {
		gS.stencilEnabled = st.stencilTest;
		gS.stencilFuncFront = st.stencilFuncFront;
		gS.stencilRefFront = st.stencilRefFront;
		gS.stencilReadMaskFront = st.stencilReadMaskFront;
		gS.stencilWriteMaskFront = st.stencilWriteMaskFront;
		gS.stencilFailFront = st.stencilFailFront;
		gS.stencilZFailFront = st.stencilZFailFront;
		gS.stencilZPassFront = st.stencilZPassFront;
		gS.stencilFuncBack = st.stencilFuncBack;
		gS.stencilRefBack = st.stencilRefBack;
		gS.stencilReadMaskBack = st.stencilReadMaskBack;
		gS.stencilWriteMaskBack = st.stencilWriteMaskBack;
		gS.stencilFailBack = st.stencilFailBack;
		gS.stencilZFailBack = st.stencilZFailBack;
		gS.stencilZPassBack = st.stencilZPassBack;
		gS.stencilClearVal = st.stencilClearVal;
	}
	if ((m & GL_ENABLE_BIT) != 0) {
		gS.blendEnabled = st.blend;
		gS.logicOpEnabled = st.logicOpEnabled;
		gS.depthTestEnabled = st.depthTest;
		gS.alphaTestEnabled = st.alphaTest;
		gS.scissorEnabled = st.scissorTest;
		gS.stencilEnabled = st.stencilTest;
		gS.cullFaceEnabled = st.cullFaceEnabled;
		gS.polygonOffsetEnabled = st.polygonOffsetEnabled;
		for (size_t u = 0; u < 32u; ++u)
			gS.enabledTex2D[u] = st.enabledTex2D[u];
	}
	if ((m & GL_SCISSOR_BIT) != 0) {
		gS.scissorEnabled = st.scissorTest;
		std::memcpy(gS.scissor, st.scissor, sizeof(gS.scissor));
	}
	if ((m & GL_VIEWPORT_BIT) != 0) {
		std::memcpy(gS.viewport, st.viewport, sizeof(gS.viewport));
	}
	if ((m & GL_TEXTURE_BIT) != 0) {
		gS.activeTexUnit = st.activeTexUnit;
		for (size_t u = 0; u < 32u; ++u) {
			gS.enabledTex2D[u] = st.enabledTex2D[u];
			gS.boundTex2D[u] = st.boundTex2D[u];
		}
	}
	if ((m & GL_POLYGON_BIT) != 0) {
		gS.cullFaceEnabled = st.cullFaceEnabled;
		gS.cullFace = st.cullFace;
		gS.frontFace = st.frontFace;
		gS.polygonMode = st.polygonMode;
		gS.polygonOffsetEnabled = st.polygonOffsetEnabled;
		gS.polygonOffsetFactor = st.polygonOffsetFactor;
		gS.polygonOffsetUnits = st.polygonOffsetUnits;
	}
	if ((m & GL_LINE_BIT) != 0) {
		gS.lineWidth = st.lineWidth;
	}
	if ((m & GL_CURRENT_BIT) != 0) {
		std::memcpy(gS.curColor, st.color, sizeof(gS.curColor));
	}
}

// === Matrix Stack ===
static void APIENTRY shim_glMatrixMode(GLenum mode)
{
	if (gS.recordingListId != 0) {
		gS.lists[gS.recordingListId].ops.push_back(DListOp{ DListOpType::MatrixMode, mode });
		if (!gS.recordingExecute) return;
	}
	if (mode == GL_PROJECTION) gS.matrixMode = 1;
	else if (mode == GL_TEXTURE) gS.matrixMode = 2;
	else gS.matrixMode = 0;
}

static void APIENTRY shim_glLoadIdentity()
{
	if (gS.recordingListId != 0) {
		gS.lists[gS.recordingListId].ops.push_back(DListOp{ DListOpType::LoadIdentity });
		if (!gS.recordingExecute) return;
	}
	gS.CurMat() = Mat4::Identity();
}

static void APIENTRY shim_glLoadMatrixf(const GLfloat* m)
{
	if (!m) return;
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::LoadMatrix };
		std::memcpy(op.floats, m, 16 * sizeof(float));
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	std::memcpy(gS.CurMat().m, m, 16 * sizeof(float));
}

static void APIENTRY shim_glLoadMatrixd(const GLdouble* m)
{
	if (!m) return;
	float mf[16];
	for (int i = 0; i < 16; ++i) mf[i] = static_cast<float>(m[i]);
	shim_glLoadMatrixf(mf);
}

static void APIENTRY shim_glMultMatrixf(const GLfloat* m)
{
	if (!m) return;
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::MultMatrix };
		std::memcpy(op.floats, m, 16 * sizeof(float));
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	Mat4 rhs{};
	std::memcpy(rhs.m, m, 16 * sizeof(float));
	gS.CurMat() = Mat4::Mul(gS.CurMat(), rhs);
}

static void APIENTRY shim_glMultMatrixd(const GLdouble* m)
{
	if (!m) return;
	float mf[16];
	for (int i = 0; i < 16; ++i) mf[i] = static_cast<float>(m[i]);
	shim_glMultMatrixf(mf);
}

static void APIENTRY shim_glPushMatrix()
{
	if (gS.recordingListId != 0) {
		gS.lists[gS.recordingListId].ops.push_back(DListOp{ DListOpType::PushMatrix });
		if (!gS.recordingExecute) return;
	}
	auto& st = gS.matStack[gS.matrixMode];
	if (st.size() < 64u)
		st.push_back(st.back());
}

static void APIENTRY shim_glPopMatrix()
{
	if (gS.recordingListId != 0) {
		gS.lists[gS.recordingListId].ops.push_back(DListOp{ DListOpType::PopMatrix });
		if (!gS.recordingExecute) return;
	}
	auto& st = gS.matStack[gS.matrixMode];
	if (st.size() > 1u)
		st.pop_back();
}

static void APIENTRY shim_glTranslatef(GLfloat x, GLfloat y, GLfloat z)
{
	Mat4 t = Mat4::Identity();
	t.m[12] = x; t.m[13] = y; t.m[14] = z;
	shim_glMultMatrixf(t.m);
}

static void APIENTRY shim_glScalef(GLfloat x, GLfloat y, GLfloat z)
{
	Mat4 s = Mat4::Identity();
	s.m[0] = x; s.m[5] = y; s.m[10] = z;
	shim_glMultMatrixf(s.m);
}

static void APIENTRY shim_glRotatef(GLfloat angleDeg, GLfloat x, GLfloat y, GLfloat z)
{
	const float len = std::sqrt(x * x + y * y + z * z);
	if (len < 1e-6f) return;
	x /= len; y /= len; z /= len;
	const float rad = angleDeg * (3.14159265358979323846f / 180.0f);
	const float c = std::cos(rad);
	const float s = std::sin(rad);
	const float ic = 1.0f - c;

	Mat4 r = Mat4::Identity();
	r.m[0]  = x * x * ic + c;     r.m[4] = x * y * ic - z * s; r.m[8]  = x * z * ic + y * s;
	r.m[1]  = y * x * ic + z * s; r.m[5] = y * y * ic + c;     r.m[9]  = y * z * ic - x * s;
	r.m[2]  = z * x * ic - y * s; r.m[6] = z * y * ic + x * s; r.m[10] = z * z * ic + c;
	shim_glMultMatrixf(r.m);
}

static void APIENTRY shim_glOrtho(GLdouble l, GLdouble r, GLdouble b, GLdouble t, GLdouble n, GLdouble f)
{
	Mat4 o{};
	const double rl = (r - l != 0.0) ? (r - l) : 1.0;
	const double tb = (t - b != 0.0) ? (t - b) : 1.0;
	const double fn = (f - n != 0.0) ? (f - n) : 1.0;
	o.m[0]  = static_cast<float>(2.0 / rl);
	o.m[5]  = static_cast<float>(2.0 / tb);
	o.m[10] = static_cast<float>(-2.0 / fn);
	o.m[12] = static_cast<float>(-(r + l) / rl);
	o.m[13] = static_cast<float>(-(t + b) / tb);
	o.m[14] = static_cast<float>(-(f + n) / fn);
	o.m[15] = 1.0f;
	shim_glMultMatrixf(o.m);
}

static void APIENTRY shim_glFrustum(GLdouble l, GLdouble r, GLdouble b, GLdouble t, GLdouble n, GLdouble f)
{
	Mat4 fr{};
	const double rl = (r - l != 0.0) ? (r - l) : 1.0;
	const double tb = (t - b != 0.0) ? (t - b) : 1.0;
	const double fn = (f - n != 0.0) ? (f - n) : 1.0;
	fr.m[0]  = static_cast<float>((2.0 * n) / rl);
	fr.m[5]  = static_cast<float>((2.0 * n) / tb);
	fr.m[8]  = static_cast<float>((r + l) / rl);
	fr.m[9]  = static_cast<float>((t + b) / tb);
	fr.m[10] = static_cast<float>(-(f + n) / fn);
	fr.m[11] = -1.0f;
	fr.m[14] = static_cast<float>((-2.0 * f * n) / fn);
	shim_glMultMatrixf(fr.m);
}

// === Immediate Mode ===
static void SetColor4f(float r, float g, float b, float a)
{
	if (gS.inBegin) {
		gS.immHadExplicitColor = true;
	} else if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::Color };
		op.floats[0] = r; op.floats[1] = g; op.floats[2] = b; op.floats[3] = a;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.curColor[0] = r; gS.curColor[1] = g; gS.curColor[2] = b; gS.curColor[3] = a;
}

static void APIENTRY shim_glColor3f(GLfloat r, GLfloat g, GLfloat b) { SetColor4f(r, g, b, 1.0f); }
static void APIENTRY shim_glColor3fv(const GLfloat* v) { if (v) SetColor4f(v[0], v[1], v[2], 1.0f); }
static void APIENTRY shim_glColor4f(GLfloat r, GLfloat g, GLfloat b, GLfloat a) { SetColor4f(r, g, b, a); }
static void APIENTRY shim_glColor4fv(const GLfloat* v) { if (v) SetColor4f(v[0], v[1], v[2], v[3]); }
static void APIENTRY shim_glColor3ub(GLubyte r, GLubyte g, GLubyte b) { SetColor4f(r / 255.f, g / 255.f, b / 255.f, 1.0f); }
static void APIENTRY shim_glColor3ubv(const GLubyte* v) { if (v) SetColor4f(v[0] / 255.f, v[1] / 255.f, v[2] / 255.f, 1.0f); }
static void APIENTRY shim_glColor4ub(GLubyte r, GLubyte g, GLubyte b, GLubyte a) { SetColor4f(r / 255.f, g / 255.f, b / 255.f, a / 255.f); }
static void APIENTRY shim_glColor4ubv(const GLubyte* v) { if (v) SetColor4f(v[0] / 255.f, v[1] / 255.f, v[2] / 255.f, v[3] / 255.f); }

static void APIENTRY shim_glTexCoord1f(GLfloat s) { gS.curTexCoord[0] = s; gS.curTexCoord[1] = 0.0f; }
static void APIENTRY shim_glTexCoord2f(GLfloat s, GLfloat t) { gS.curTexCoord[0] = s; gS.curTexCoord[1] = t; }
static void APIENTRY shim_glTexCoord2fv(const GLfloat* v) { if (v) { gS.curTexCoord[0] = v[0]; gS.curTexCoord[1] = v[1]; } }
static void APIENTRY shim_glTexCoord2i(GLint s, GLint t) { gS.curTexCoord[0] = static_cast<float>(s); gS.curTexCoord[1] = static_cast<float>(t); }
static void APIENTRY shim_glTexCoord3f(GLfloat s, GLfloat t, GLfloat) { gS.curTexCoord[0] = s; gS.curTexCoord[1] = t; }
static void APIENTRY shim_glTexCoord4f(GLfloat s, GLfloat t, GLfloat, GLfloat) { gS.curTexCoord[0] = s; gS.curTexCoord[1] = t; }
static void APIENTRY shim_glTexCoord4fv(const GLfloat* v) { if (v) { gS.curTexCoord[0] = v[0]; gS.curTexCoord[1] = v[1]; } }
static void SetTexCoord1(float s, float t);
static void APIENTRY shim_glMultiTexCoord2f(GLenum unit, GLfloat s, GLfloat t) {
	if (unit == GL_TEXTURE0) { gS.curTexCoord[0] = s; gS.curTexCoord[1] = t; }
	else if (unit == GL_TEXTURE1) SetTexCoord1(s, t);
}

static void SetTexCoord1(float s, float t) { gS.curTexCoord1[0] = s; gS.curTexCoord1[1] = t; gS.immHasExtras |= gS.inBegin; }
static void APIENTRY shim_glMultiTexCoord1f(GLenum unit, GLfloat s) {
	if (unit == GL_TEXTURE1) SetTexCoord1(s, 0.0f); else shim_glMultiTexCoord2f(unit, s, 0.0f);
}
static void APIENTRY shim_glMultiTexCoord3f(GLenum unit, GLfloat s, GLfloat t, GLfloat) { shim_glMultiTexCoord2f(unit, s, t); }
static void APIENTRY shim_glMultiTexCoord4f(GLenum unit, GLfloat s, GLfloat t, GLfloat, GLfloat) { shim_glMultiTexCoord2f(unit, s, t); }

static void APIENTRY shim_glTexEnvi(GLenum target, GLenum pname, GLint param)
{
	if (target != GL_POINT_SPRITE || pname != GL_COORD_REPLACE) return;
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::PointCoordReplace };
		op.uintA = (param != 0) ? 1u : 0u;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.pointCoordReplace = (param != 0);
}

static void APIENTRY shim_glBegin(GLenum mode)
{
	gS.inBegin = true;
	gS.immHadExplicitColor = false;
	gS.immHasExtras = false;
	gS.beginMode = mode;
	gS.immVerts.clear();
	gS.immExtras.clear();
}

static void EmitVertex3f(float x, float y, float z, float w = 1.0f)
{
	if (!gS.inBegin) return;
	VkUiVertex v{};
	v.x = x; v.y = y; v.z = z;
	v.u = gS.curTexCoord[0];
	v.v = gS.curTexCoord[1];
	v.rgba = VkOverlayRenderer::PackRGBA8(gS.curColor[0], gS.curColor[1], gS.curColor[2], gS.curColor[3]);
	gS.immVerts.push_back(v);
	gS.immExtras.push_back({ w, gS.curTexCoord1[0], gS.curTexCoord1[1] });
	gS.immHasExtras |= (w != 1.0f);
}

static void APIENTRY shim_glVertex2f(GLfloat x, GLfloat y) { EmitVertex3f(x, y, 0.0f); }
static void APIENTRY shim_glVertex3f(GLfloat x, GLfloat y, GLfloat z) { EmitVertex3f(x, y, z); }
static void APIENTRY shim_glVertex3fv(const GLfloat* v) { if (v) EmitVertex3f(v[0], v[1], v[2]); }
static void APIENTRY shim_glVertex4f(GLfloat x, GLfloat y, GLfloat z, GLfloat w) {
	if (std::fabs(w) > 1e-6f && w != 1.0f) EmitVertex3f(x / w, y / w, z / w, w);
	else EmitVertex3f(x, y, z, w);
}

static void APIENTRY shim_glEnd()
{
	if (!gS.inBegin) return;
	gS.inBegin = false;
	if (gS.immVerts.empty()) return;

	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::DrawPrimitives, gS.beginMode };
		op.verts = gS.immVerts;
		if (gS.immHasExtras) op.vertExtras = gS.immExtras;
		if (!gS.immHadExplicitColor) {
			op.useLiveColor = true;
			for (auto& v : op.verts) v.rgba = 0xFFFFFFFFu;
		}
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) {
			gS.immVerts.clear();
			return;
		}
	}
	SubmitPrimitives(gS.beginMode, gS.immVerts.data(), static_cast<uint32_t>(gS.immVerts.size()), false, gS.immHasExtras ? gS.immExtras.data() : nullptr);
	gS.immVerts.clear();
}

static void APIENTRY shim_glRectf(GLfloat x1, GLfloat y1, GLfloat x2, GLfloat y2)
{
	VkUiVertex quadWhite[4] = {
		{ x1, y1, 0.0f, 0.0f, 0.0f, 0xFFFFFFFFu },
		{ x2, y1, 0.0f, 1.0f, 0.0f, 0xFFFFFFFFu },
		{ x2, y2, 0.0f, 1.0f, 1.0f, 0xFFFFFFFFu },
		{ x1, y2, 0.0f, 0.0f, 1.0f, 0xFFFFFFFFu },
	};
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::DrawPrimitives, GL_QUADS };
		op.useLiveColor = true;
		op.verts.assign(quadWhite, quadWhite + 4);
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	SubmitPrimitives(GL_QUADS, quadWhite, 4u, true);
}

// === Textures ===
static void APIENTRY shim_glPixelStorei(GLenum pname, GLint param)
{
	if (pname == GL_UNPACK_ROW_LENGTH) gS.unpackRowLength = param;
	else if (pname == GL_UNPACK_ALIGNMENT) gS.unpackAlignment = std::max(1, param);
	else if (pname == GL_PACK_ALIGNMENT) gS.packAlignment = std::max(1, param);
}

static void APIENTRY shim_glActiveTexture(GLenum texture)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::ActiveTexture, texture };
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	if (texture >= GL_TEXTURE0 && texture < GL_TEXTURE0 + 32) {
		gS.activeTexUnit = static_cast<uint32_t>(texture - GL_TEXTURE0);
	}
}

static void APIENTRY shim_glGenTextures(GLsizei n, GLuint* textures)
{
	if (!textures || n <= 0) return;
	for (GLsizei i = 0; i < n; ++i) {
		GLuint id = 0;
		if (!gS.freeTexIds.empty()) {
			id = gS.freeTexIds.back();
			gS.freeTexIds.pop_back();
		} else {
			id = gS.nextTexId++;
		}
		gS.textures.emplace(id, ShimTexture{});
		textures[i] = id;
	}
}

static void APIENTRY shim_glDeleteTextures(GLsizei n, const GLuint* textures)
{
	if (!textures || n <= 0) return;
	for (GLsizei i = 0; i < n; ++i) {
		const GLuint id = textures[i];
		if (id == 0) continue;
		auto it = gS.textures.find(id);
		if (it != gS.textures.end()) {
			DestroyTextureSubViews(it->second);
			if (gS.renderer) {
				auto& ctx = gS.renderer->GetContext();
				auto& tc = gS.renderer->GetTextureCache();
				if (it->second.gbufferOutput < 0 && it->second.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT) {
					tc.ReleaseSlot(ctx, it->second.bindlessSlot);
				}
				for (uint32_t ls : it->second.layerSlots) {
					if (ls >= VkTextureCache::FIRST_DYNAMIC_SLOT)
						tc.ReleaseSlot(ctx, ls);
				}
			}
			gS.textures.erase(it);
			gS.ClearTexFastInfo(id);
			gS.freeTexIds.push_back(id);
		}
		for (auto& fboKv : gS.fbos) {
			if (fboKv.second.colorTexId == id) fboKv.second.colorTexId = 0;
			if (fboKv.second.depthTexId == id) fboKv.second.depthTexId = 0;
		}
		for (uint32_t u = 0; u < 32u; ++u) {
			if (gS.boundTex2D[u] == id) gS.boundTex2D[u] = 0;
			if (gS.boundTexArray[u] == id) gS.boundTexArray[u] = 0;
			if (gS.boundTexCube[u] == id) gS.boundTexCube[u] = 0;
			if (gS.boundTex3D[u] == id) gS.boundTex3D[u] = 0;
		}
	}
}

static GLboolean APIENTRY shim_glIsTexture(GLuint id)
{
	return (id != 0 && gS.textures.find(id) != gS.textures.end()) ? GL_TRUE : GL_FALSE;
}

static void APIENTRY shim_glBindTexture(GLenum target, GLuint texture)
{
	if (gS.recordingListId != 0
	 && (target == GL_TEXTURE_2D || target == GL_TEXTURE_RECTANGLE
	  || target == GL_TEXTURE_2D_ARRAY || target == GL_TEXTURE_CUBE_MAP || target == GL_TEXTURE_3D)) {
		DListOp op{ DListOpType::BindTexture, target };
		op.uintA = texture;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	if (texture != 0) {
		const auto it = gS.textures.find(texture);
		if (it == gS.textures.end()) {
			ShimTexture st{};
			st.target = target;
			gS.textures.emplace(texture, std::move(st));
		} else if (it->second.gbufferOutput >= 0) {
			gS.renderer->NotifyWidgetGbufferUse(static_cast<uint32_t>(it->second.gbufferOutput));
		}
	}
	if (target == GL_TEXTURE_2D || target == GL_TEXTURE_RECTANGLE)
		gS.boundTex2D[gS.activeTexUnit] = texture;
	else if (target == GL_TEXTURE_2D_ARRAY)
		gS.boundTexArray[gS.activeTexUnit] = texture;
	else if (target == GL_TEXTURE_CUBE_MAP)
		gS.boundTexCube[gS.activeTexUnit] = texture;
	else if (target == GL_TEXTURE_3D)
		gS.boundTex3D[gS.activeTexUnit] = texture;
}

static bool IsCubeFaceTarget(GLenum target)
{
	return target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z;
}

static GLuint GetBoundTexForTarget(GLenum target)
{
	if (target == GL_TEXTURE_2D || target == GL_TEXTURE_RECTANGLE)
		return gS.boundTex2D[gS.activeTexUnit];
	if (target == GL_TEXTURE_2D_ARRAY)
		return gS.boundTexArray[gS.activeTexUnit];
	if (target == GL_TEXTURE_CUBE_MAP || IsCubeFaceTarget(target))
		return gS.boundTexCube[gS.activeTexUnit];
	if (target == GL_TEXTURE_3D)
		return gS.boundTex3D[gS.activeTexUnit];
	return 0;
}

static bool IsRenderableColorFormat(VkFormat fmt)
{
	switch (fmt) {
		case VK_FORMAT_R8_UNORM:
		case VK_FORMAT_R8G8_UNORM:
		case VK_FORMAT_R8G8B8A8_UNORM:
		case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
		case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
		case VK_FORMAT_R16G16B16A16_SFLOAT:
		case VK_FORMAT_R32G32B32A32_SFLOAT:
		case VK_FORMAT_R16G16_SFLOAT:
		case VK_FORMAT_R32G32_SFLOAT:
		case VK_FORMAT_R16_SFLOAT:
		case VK_FORMAT_R32_SFLOAT:
			return true;
		default:
			return false;
	}
}

static bool IsDepthInternalFormat(GLint fmt)
{
	switch (fmt) {
		case GL_DEPTH_COMPONENT:
		case GL_DEPTH_COMPONENT16:
		case GL_DEPTH_COMPONENT24:
		case GL_DEPTH_COMPONENT32:
		case GL_DEPTH_COMPONENT32F:
		case GL_DEPTH24_STENCIL8:
		case GL_DEPTH32F_STENCIL8:
			return true;
		default:
			return false;
	}
}

static VkFormat TranslateGLInternalFormat(GLint internalFmt, bool& outAlphaOnly, bool& outCompressed)
{
	outAlphaOnly = false;
	outCompressed = false;
	switch (internalFmt) {
		case GL_ALPHA:
		case GL_ALPHA8:
		case GL_RED:
		case GL_R8:
		case GL_LUMINANCE:
		case GL_LUMINANCE8:
			outAlphaOnly = true;
			return VK_FORMAT_R8_UNORM;
		case GL_R16:
			return VK_FORMAT_R16_UNORM;
		case GL_RG8:
			return VK_FORMAT_R8G8_UNORM;
		case GL_R16F:
			return VK_FORMAT_R16_SFLOAT;
		case GL_R32F:
			outAlphaOnly = true;
			return VK_FORMAT_R32_SFLOAT;
		case GL_RG16F:
			return VK_FORMAT_R16G16B16A16_SFLOAT;
		case GL_RG32F:
			return VK_FORMAT_R32G32_SFLOAT;
		case GL_RGBA16F:
		case GL_RGB16F:
			return VK_FORMAT_R16G16B16A16_SFLOAT;
		case GL_RGBA32F:
		case GL_RGB32F:
			return VK_FORMAT_R32G32B32A32_SFLOAT;
		case GL_RGB10_A2:
			return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
		case GL_R11F_G11F_B10F:
			return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
		case GL_COMPRESSED_RGB_S3TC_DXT1_EXT:
			outCompressed = true;
			return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
		case GL_COMPRESSED_RGBA_S3TC_DXT1_EXT:
			outCompressed = true;
			return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
		case GL_COMPRESSED_RGBA_S3TC_DXT3_EXT:
			outCompressed = true;
			return VK_FORMAT_BC2_UNORM_BLOCK;
		case GL_COMPRESSED_RGBA_S3TC_DXT5_EXT:
			outCompressed = true;
			return VK_FORMAT_BC3_UNORM_BLOCK;
		case GL_COMPRESSED_RED_RGTC1:
			outCompressed = true;
			return VK_FORMAT_BC4_UNORM_BLOCK;
		case GL_COMPRESSED_RG_RGTC2:
			outCompressed = true;
			return VK_FORMAT_BC5_UNORM_BLOCK;
		case GL_COMPRESSED_RGBA_BPTC_UNORM:
			outCompressed = true;
			return VK_FORMAT_BC7_UNORM_BLOCK;
		default:
			return VK_FORMAT_R8G8B8A8_UNORM;
	}
}

// Unpack arbitrary GL pixel upload data into tightly packed target format bytes
#if RECOIL_HAS_X86_AVX2_DISPATCH
RECOIL_TARGET_AVX2_FMA
static void ConvertBgraRowAvx2(uint8_t* dst, const uint8_t* src, uint32_t w)
{
	const __m256i shuf = _mm256_setr_epi8(
		2, 1, 0, 3,  6, 5, 4, 7,  10, 9, 8, 11,  14, 13, 12, 15,
		2, 1, 0, 3,  6, 5, 4, 7,  10, 9, 8, 11,  14, 13, 12, 15
	);
	uint32_t x = 0;
	for (; x + 8u <= w; x += 8u) {
		const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + x * 4u));
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x * 4u), _mm256_shuffle_epi8(v, shuf));
	}
	for (; x < w; ++x) {
		const uint8_t* p = src + x * 4u;
		uint8_t* o = dst + x * 4u;
		o[0] = p[2]; o[1] = p[1]; o[2] = p[0]; o[3] = p[3];
	}
}
#endif

static inline void UpdateCustomSwizzleFlag(ShimTexture& t)
{
	t.hasCustomSwizzle = (t.swizzle[0] != GL_RED || t.swizzle[1] != GL_GREEN
		|| t.swizzle[2] != GL_BLUE || t.swizzle[3] != GL_ALPHA);
}

template<typename T>
static inline void ApplySwizzle4(T* o, const GLenum swizzle[4], T zeroVal, T oneVal)
{
	const T src[4] = { o[0], o[1], o[2], o[3] };
	for (int c = 0; c < 4; ++c) {
		switch (swizzle[c]) {
			case GL_RED:   o[c] = src[0]; break;
			case GL_GREEN: o[c] = src[1]; break;
			case GL_BLUE:  o[c] = src[2]; break;
			case GL_ALPHA: o[c] = src[3]; break;
			case GL_ZERO:  o[c] = zeroVal; break;
			case GL_ONE:   o[c] = oneVal; break;
			default:       break;
		}
	}
}

static const void* ConvertPixelsForUpload(
	const void* srcRaw,
	uint32_t w,
	uint32_t h,
	GLenum glFormat,
	GLenum glType,
	VkFormat dstVkFmt,
	std::vector<uint8_t>& outBytes,
	uint32_t& outBpp,
	const GLenum* swizzle = nullptr
)
{
	const uint32_t rowStridePx = (gS.unpackRowLength > 0) ? static_cast<uint32_t>(gS.unpackRowLength) : w;
	const uint32_t align = static_cast<uint32_t>(std::max(1, gS.unpackAlignment));

	if (dstVkFmt == VK_FORMAT_R8_UNORM) {
		outBpp = 1u;
		const uint32_t srcCh = (glFormat == GL_RGBA || glFormat == GL_BGRA) ? 4u
			: ((glFormat == GL_RGB || glFormat == GL_BGR) ? 3u
			: ((glFormat == GL_RG || glFormat == GL_LUMINANCE_ALPHA) ? 2u : 1u));
		const size_t rowBytes = ((static_cast<size_t>(rowStridePx) * srcCh + align - 1u) / align) * align;
		if (srcCh == 1u && rowBytes == static_cast<size_t>(w))
			return srcRaw;
		outBytes.resize(static_cast<size_t>(w) * h);
		const auto* src = static_cast<const uint8_t*>(srcRaw);
		for (uint32_t y = 0; y < h; ++y) {
			const uint8_t* row = src + static_cast<size_t>(y) * rowBytes;
			uint8_t* dst = outBytes.data() + static_cast<size_t>(y) * w;
			if (srcCh == 1u) {
				std::memcpy(dst, row, w);
			} else {
				const uint32_t chIdx = (glFormat == GL_RGBA || glFormat == GL_BGRA) ? 3u : 0u;
				for (uint32_t x = 0; x < w; ++x) dst[x] = row[x * srcCh + chIdx];
			}
		}
		return outBytes.data();
	}

	if (dstVkFmt == VK_FORMAT_R8G8_UNORM) {
		outBpp = 2u;
		const uint32_t srcCh = (glFormat == GL_RGBA || glFormat == GL_BGRA) ? 4u
			: ((glFormat == GL_RGB || glFormat == GL_BGR) ? 3u
			: ((glFormat == GL_RG || glFormat == GL_LUMINANCE_ALPHA) ? 2u : 1u));
		const size_t rowBytes = ((static_cast<size_t>(rowStridePx) * srcCh + align - 1u) / align) * align;
		if (glFormat == GL_RG && glType == GL_UNSIGNED_BYTE && rowBytes == static_cast<size_t>(w) * 2u)
			return srcRaw;
		outBytes.resize(static_cast<size_t>(w) * h * 2u);
		const auto* src = static_cast<const uint8_t*>(srcRaw);
		for (uint32_t y = 0; y < h; ++y) {
			const uint8_t* row = src + static_cast<size_t>(y) * rowBytes;
			uint8_t* dst = outBytes.data() + static_cast<size_t>(y) * w * 2u;
			if (glFormat == GL_RG && glType == GL_UNSIGNED_BYTE) {
				std::memcpy(dst, row, static_cast<size_t>(w) * 2u);
			} else {
				for (uint32_t x = 0; x < w; ++x) {
					dst[x * 2u + 0u] = row[x * srcCh + 0u];
					dst[x * 2u + 1u] = (srcCh >= 2u) ? row[x * srcCh + 1u] : 0u;
				}
			}
		}
		return outBytes.data();
	}

	if (dstVkFmt == VK_FORMAT_R16_UNORM && glType == GL_UNSIGNED_SHORT) {
		outBpp = 2u;
		const size_t rowBytes = ((static_cast<size_t>(rowStridePx) * 2u + align - 1u) / align) * align;
		if (rowBytes == static_cast<size_t>(w) * 2u)
			return srcRaw;
		outBytes.resize(static_cast<size_t>(w) * h * 2u);
		const auto* src = static_cast<const uint8_t*>(srcRaw);
		for (uint32_t y = 0; y < h; ++y)
			std::memcpy(outBytes.data() + static_cast<size_t>(y) * w * 2u, src + static_cast<size_t>(y) * rowBytes, static_cast<size_t>(w) * 2u);
		return outBytes.data();
	}

	auto floatToHalf = [](float f) -> uint16_t {
		uint32_t bits = 0;
		std::memcpy(&bits, &f, sizeof(bits));
		const uint32_t sign = (bits >> 16u) & 0x8000u;
		const uint32_t exp  = (bits >> 23u) & 0xFFu;
		const uint32_t frac = bits & 0x007FFFFFu;
		if (exp == 255u) {
			return static_cast<uint16_t>(sign | 0x7C00u | (frac != 0u ? (0x0200u | (frac >> 13u)) : 0u));
		}
		const int32_t newExp = static_cast<int32_t>(exp) - 127 + 15;
		if (newExp >= 31) {
			return static_cast<uint16_t>(sign | 0x7C00u);
		}
		if (newExp <= 0) {
			if (newExp < -10)
				return static_cast<uint16_t>(sign);
			const uint32_t mant = (frac | 0x00800000u) >> static_cast<uint32_t>(13 - newExp);
			return static_cast<uint16_t>(sign | ((mant + 1u) >> 1u));
		}
		return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(newExp) << 10u) + ((frac + 0x00001000u) >> 13u)));
	};

	if (dstVkFmt == VK_FORMAT_R16_SFLOAT && (glType == GL_HALF_FLOAT || glType == GL_FLOAT)) {
		outBpp = 2u;
		const uint32_t srcCh = (glFormat == GL_RGBA || glFormat == GL_BGRA) ? 4u
			: ((glFormat == GL_RGB || glFormat == GL_BGR) ? 3u
			: ((glFormat == GL_RG || glFormat == GL_LUMINANCE_ALPHA) ? 2u : 1u));
		if (glType == GL_HALF_FLOAT) {
			const size_t rowBytes = ((static_cast<size_t>(rowStridePx) * srcCh * 2u + align - 1u) / align) * align;
			if (srcCh == 1u && rowBytes == static_cast<size_t>(w) * 2u)
				return srcRaw;
			outBytes.resize(static_cast<size_t>(w) * h * 2u);
			const auto* srcBytes = static_cast<const uint8_t*>(srcRaw);
			auto* dst = reinterpret_cast<uint16_t*>(outBytes.data());
			for (uint32_t y = 0; y < h; ++y) {
				const auto* row = reinterpret_cast<const uint16_t*>(srcBytes + static_cast<size_t>(y) * rowBytes);
				uint16_t* oRow = dst + static_cast<size_t>(y) * w;
				if (srcCh == 1u) {
					std::memcpy(oRow, row, static_cast<size_t>(w) * 2u);
				} else {
					for (uint32_t x = 0; x < w; ++x) oRow[x] = row[x * srcCh];
				}
			}
			return outBytes.data();
		}
		outBytes.resize(static_cast<size_t>(w) * h * 2u);
		const auto* src = static_cast<const float*>(srcRaw);
		auto* dst = reinterpret_cast<uint16_t*>(outBytes.data());
		for (uint32_t y = 0; y < h; ++y) {
			const float* row = src + static_cast<size_t>(y) * rowStridePx * srcCh;
			uint16_t* oRow = dst + static_cast<size_t>(y) * w;
			for (uint32_t x = 0; x < w; ++x) oRow[x] = floatToHalf(row[x * srcCh]);
		}
		return outBytes.data();
	}

	if (dstVkFmt == VK_FORMAT_R16G16B16A16_SFLOAT && glType == GL_FLOAT) {
		outBpp = 8u;
		const uint32_t srcCh = (glFormat == GL_RGBA || glFormat == GL_BGRA) ? 4u
			: ((glFormat == GL_RGB || glFormat == GL_BGR) ? 3u
			: ((glFormat == GL_RG || glFormat == GL_LUMINANCE_ALPHA) ? 2u : 1u));
		outBytes.resize(static_cast<size_t>(w) * h * 8u);
		const auto* src = static_cast<const float*>(srcRaw);
		auto* dst = reinterpret_cast<uint16_t*>(outBytes.data());
		for (uint32_t y = 0; y < h; ++y) {
			const float* row = src + static_cast<size_t>(y) * rowStridePx * srcCh;
			uint16_t* oRow = dst + static_cast<size_t>(y) * w * 4u;
			for (uint32_t x = 0; x < w; ++x) {
				const float* p = row + x * srcCh;
				uint16_t* o = oRow + x * 4u;
				if (srcCh == 4u) {
					if (glFormat == GL_BGRA) {
						o[0] = floatToHalf(p[2]); o[1] = floatToHalf(p[1]); o[2] = floatToHalf(p[0]); o[3] = floatToHalf(p[3]);
					} else {
						o[0] = floatToHalf(p[0]); o[1] = floatToHalf(p[1]); o[2] = floatToHalf(p[2]); o[3] = floatToHalf(p[3]);
					}
				} else if (srcCh == 3u) {
					if (glFormat == GL_BGR) {
						o[0] = floatToHalf(p[2]); o[1] = floatToHalf(p[1]); o[2] = floatToHalf(p[0]); o[3] = 0x3C00u;
					} else {
						o[0] = floatToHalf(p[0]); o[1] = floatToHalf(p[1]); o[2] = floatToHalf(p[2]); o[3] = 0x3C00u;
					}
				} else if (srcCh == 2u) {
					o[0] = floatToHalf(p[0]); o[1] = floatToHalf(p[1]); o[2] = 0u; o[3] = 0x3C00u;
				} else {
					o[0] = floatToHalf(p[0]); o[1] = 0u; o[2] = 0u; o[3] = 0x3C00u;
				}
				if (swizzle != nullptr)
					ApplySwizzle4<uint16_t>(o, swizzle, 0u, 0x3C00u);
			}
		}
		return outBytes.data();
	}

	if (dstVkFmt == VK_FORMAT_R16G16B16A16_SFLOAT && glType == GL_HALF_FLOAT) {
		outBpp = 8u;
		const uint32_t srcCh = (glFormat == GL_RGBA || glFormat == GL_BGRA) ? 4u
			: ((glFormat == GL_RGB || glFormat == GL_BGR) ? 3u
			: ((glFormat == GL_RG || glFormat == GL_LUMINANCE_ALPHA) ? 2u : 1u));
		const size_t rowBytes = ((static_cast<size_t>(rowStridePx) * srcCh * 2u + align - 1u) / align) * align;
		if (glFormat == GL_RGBA && swizzle == nullptr && rowBytes == static_cast<size_t>(w) * 8u)
			return srcRaw;
		outBytes.resize(static_cast<size_t>(w) * h * 8u);
		const auto* srcBytes = static_cast<const uint8_t*>(srcRaw);
		auto* dst = reinterpret_cast<uint16_t*>(outBytes.data());
		for (uint32_t y = 0; y < h; ++y) {
			const auto* row = reinterpret_cast<const uint16_t*>(srcBytes + static_cast<size_t>(y) * rowBytes);
			uint16_t* oRow = dst + static_cast<size_t>(y) * w * 4u;
			if (glFormat == GL_RGBA && swizzle == nullptr) {
				std::memcpy(oRow, row, static_cast<size_t>(w) * 8u);
			} else {
				for (uint32_t x = 0; x < w; ++x) {
					const uint16_t* p = row + x * srcCh;
					uint16_t* o = oRow + x * 4u;
					if (glFormat == GL_RGBA && srcCh == 4u) {
						o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = p[3];
					} else if (glFormat == GL_BGRA && srcCh == 4u) {
						o[0] = p[2]; o[1] = p[1]; o[2] = p[0]; o[3] = p[3];
					} else if (glFormat == GL_BGR && srcCh == 3u) {
						o[0] = p[2]; o[1] = p[1]; o[2] = p[0]; o[3] = 0x3C00u;
					} else {
						o[0] = p[0];
						o[1] = (srcCh >= 2u) ? p[1] : 0u;
						o[2] = (srcCh >= 3u) ? p[2] : 0u;
						o[3] = (srcCh >= 4u) ? p[3] : 0x3C00u;
					}
					if (swizzle != nullptr)
						ApplySwizzle4<uint16_t>(o, swizzle, 0u, 0x3C00u);
				}
			}
		}
		return outBytes.data();
	}

	if (dstVkFmt == VK_FORMAT_R32_SFLOAT && glType == GL_FLOAT) {
		outBpp = 4u;
		if (rowStridePx == w)
			return srcRaw;
		outBytes.resize(static_cast<size_t>(w) * h * 4u);
		const auto* src = static_cast<const uint8_t*>(srcRaw);
		for (uint32_t y = 0; y < h; ++y)
			std::memcpy(outBytes.data() + static_cast<size_t>(y) * w * 4u, src + static_cast<size_t>(y) * rowStridePx * 4u, static_cast<size_t>(w) * 4u);
		return outBytes.data();
	}

	if (dstVkFmt == VK_FORMAT_R32G32_SFLOAT && glType == GL_FLOAT) {
		outBpp = 8u;
		const uint32_t srcCh = (glFormat == GL_RGBA || glFormat == GL_BGRA) ? 4u
			: ((glFormat == GL_RGB || glFormat == GL_BGR) ? 3u
			: ((glFormat == GL_RG || glFormat == GL_LUMINANCE_ALPHA) ? 2u : 1u));
		if (srcCh == 2u && rowStridePx == w)
			return srcRaw;
		outBytes.resize(static_cast<size_t>(w) * h * 8u);
		const auto* src = static_cast<const float*>(srcRaw);
		auto* dst = reinterpret_cast<float*>(outBytes.data());
		for (uint32_t y = 0; y < h; ++y) {
			const float* row = src + static_cast<size_t>(y) * rowStridePx * srcCh;
			float* oRow = dst + static_cast<size_t>(y) * w * 2u;
			if (srcCh == 2u) {
				std::memcpy(oRow, row, static_cast<size_t>(w) * 8u);
			} else {
				for (uint32_t x = 0; x < w; ++x) {
					const float* p = row + x * srcCh;
					float* o = oRow + x * 2u;
					if (glFormat == GL_BGRA || glFormat == GL_BGR) {
						o[0] = (srcCh >= 3u) ? p[2] : p[0];
						o[1] = (srcCh >= 2u) ? p[1] : 0.0f;
					} else {
						o[0] = p[0];
						o[1] = (srcCh >= 2u) ? p[1] : 0.0f;
					}
				}
			}
		}
		return outBytes.data();
	}

	if (dstVkFmt == VK_FORMAT_R32G32B32A32_SFLOAT && glType == GL_FLOAT) {
		outBpp = 16u;
		const uint32_t srcCh = (glFormat == GL_RGBA || glFormat == GL_BGRA) ? 4u
			: ((glFormat == GL_RGB || glFormat == GL_BGR) ? 3u
			: ((glFormat == GL_RG || glFormat == GL_LUMINANCE_ALPHA) ? 2u : 1u));
		if (srcCh == 4u && glFormat != GL_BGRA && swizzle == nullptr && rowStridePx == w)
			return srcRaw;
		outBytes.resize(static_cast<size_t>(w) * h * 16u);
		const auto* src = static_cast<const float*>(srcRaw);
		auto* dst = reinterpret_cast<float*>(outBytes.data());
		for (uint32_t y = 0; y < h; ++y) {
			const float* row = src + static_cast<size_t>(y) * rowStridePx * srcCh;
			float* oRow = dst + static_cast<size_t>(y) * w * 4u;
			if (srcCh == 4u && glFormat != GL_BGRA && swizzle == nullptr) {
				std::memcpy(oRow, row, static_cast<size_t>(w) * 16u);
			} else {
				for (uint32_t x = 0; x < w; ++x) {
					const float* p = row + x * srcCh;
					float* o = oRow + x * 4u;
					if (srcCh == 4u) {
						if (glFormat == GL_BGRA) { o[0] = p[2]; o[1] = p[1]; o[2] = p[0]; o[3] = p[3]; }
						else                     { o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = p[3]; }
					} else if (srcCh == 3u) {
						if (glFormat == GL_BGR) { o[0] = p[2]; o[1] = p[1]; o[2] = p[0]; o[3] = 1.0f; }
						else                    { o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = 1.0f; }
					} else if (srcCh == 2u) {
						o[0] = p[0]; o[1] = p[1]; o[2] = 0.0f; o[3] = 1.0f;
					} else {
						o[0] = p[0]; o[1] = 0.0f; o[2] = 0.0f; o[3] = 1.0f;
					}
					if (swizzle != nullptr)
						ApplySwizzle4<float>(o, swizzle, 0.0f, 1.0f);
				}
			}
		}
		return outBytes.data();
	}

	if (dstVkFmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 && glType == GL_UNSIGNED_INT_2_10_10_10_REV) {
		outBpp = 4u;
		if (rowStridePx == w)
			return srcRaw;
		outBytes.resize(static_cast<size_t>(w) * h * 4u);
		const auto* src = static_cast<const uint8_t*>(srcRaw);
		for (uint32_t y = 0; y < h; ++y)
			std::memcpy(outBytes.data() + static_cast<size_t>(y) * w * 4u, src + static_cast<size_t>(y) * rowStridePx * 4u, static_cast<size_t>(w) * 4u);
		return outBytes.data();
	}

	if (dstVkFmt != VK_FORMAT_R8G8B8A8_UNORM) {
		static bool warnedMismatch = false;
		if (!warnedMismatch) {
			warnedMismatch = true;
			LOG_L(L_WARNING, "[VkGLShim] Unsupported pixel upload conversion: vkFmt=%d glFormat=0x%x glType=0x%x",
				static_cast<int>(dstVkFmt), static_cast<unsigned>(glFormat), static_cast<unsigned>(glType));
		}
		outBpp = 0u;
		return nullptr;
	}

	// Default RGBA8 conversion — zero-copy fast path for tightly packed GL_RGBA + GL_UNSIGNED_BYTE
	outBpp = 4u;
	if (glType != GL_FLOAT && glFormat == GL_RGBA && swizzle == nullptr) {
		const size_t rowBytes = ((static_cast<size_t>(rowStridePx) * 4u + align - 1u) / align) * align;
		if (rowBytes == static_cast<size_t>(w) * 4u)
			return srcRaw;
	}

	outBytes.resize(static_cast<size_t>(w) * h * 4u);

	if (glType == GL_FLOAT) {
		const uint32_t srcCh = (glFormat == GL_RGBA || glFormat == GL_BGRA) ? 4u
			: ((glFormat == GL_RGB || glFormat == GL_BGR) ? 3u
			: ((glFormat == GL_RG || glFormat == GL_LUMINANCE_ALPHA) ? 2u : 1u));
		const auto* src = static_cast<const float*>(srcRaw);
		auto* dst = outBytes.data();
		for (uint32_t y = 0; y < h; ++y) {
			const float* row = src + static_cast<size_t>(y) * rowStridePx * srcCh;
			for (uint32_t x = 0; x < w; ++x) {
				const float* p = row + x * srcCh;
				uint8_t* o = dst + (static_cast<size_t>(y) * w + x) * 4u;
				auto f2u = [](float v) { return static_cast<uint8_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); };
				if (srcCh == 4u) {
					if (glFormat == GL_BGRA) { o[0] = f2u(p[2]); o[1] = f2u(p[1]); o[2] = f2u(p[0]); o[3] = f2u(p[3]); }
					else                     { o[0] = f2u(p[0]); o[1] = f2u(p[1]); o[2] = f2u(p[2]); o[3] = f2u(p[3]); }
				} else if (srcCh == 3u) {
					if (glFormat == GL_BGR)  { o[0] = f2u(p[2]); o[1] = f2u(p[1]); o[2] = f2u(p[0]); o[3] = 255u; }
					else                     { o[0] = f2u(p[0]); o[1] = f2u(p[1]); o[2] = f2u(p[2]); o[3] = 255u; }
				} else if (srcCh == 2u) {
					o[0] = f2u(p[0]); o[1] = f2u(p[1]); o[2] = 0u; o[3] = 255u;
				} else {
					const uint8_t v = f2u(p[0]);
					o[0] = v; o[1] = v; o[2] = v; o[3] = 255u;
				}
				if (swizzle != nullptr)
					ApplySwizzle4<uint8_t>(o, swizzle, 0u, 255u);
			}
		}
		return outBytes.data();
	}

	const uint32_t srcCh = (glFormat == GL_RGBA || glFormat == GL_BGRA) ? 4u
		: ((glFormat == GL_RGB || glFormat == GL_BGR) ? 3u
		: ((glFormat == GL_RG || glFormat == GL_LUMINANCE_ALPHA) ? 2u : 1u));
	const size_t rowBytes = ((static_cast<size_t>(rowStridePx) * srcCh + align - 1u) / align) * align;
	const auto* src = static_cast<const uint8_t*>(srcRaw);
	auto* dst = outBytes.data();

	for (uint32_t y = 0; y < h; ++y) {
		const uint8_t* row = src + static_cast<size_t>(y) * rowBytes;
		uint8_t* oRow = dst + static_cast<size_t>(y) * w * 4u;
#if RECOIL_HAS_X86_AVX2_DISPATCH
		if (glFormat == GL_BGRA && swizzle == nullptr && w >= 8u && RecoilSimd::HasAvx2Fma()) {
			ConvertBgraRowAvx2(oRow, row, w);
			continue;
		}
#endif
		for (uint32_t x = 0; x < w; ++x) {
			const uint8_t* p = row + x * srcCh;
			uint8_t* o = oRow + x * 4u;
			switch (glFormat) {
				case GL_RGBA:            o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = p[3]; break;
				case GL_BGRA:            o[0] = p[2]; o[1] = p[1]; o[2] = p[0]; o[3] = p[3]; break;
				case GL_RGB:             o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = 255u; break;
				case GL_BGR:             o[0] = p[2]; o[1] = p[1]; o[2] = p[0]; o[3] = 255u; break;
				case GL_LUMINANCE_ALPHA: o[0] = p[0]; o[1] = p[0]; o[2] = p[0]; o[3] = p[1]; break;
				case GL_RG:              o[0] = p[0]; o[1] = p[1]; o[2] = 0u;   o[3] = 255u; break;
				case GL_ALPHA:           o[0] = 255u; o[1] = 255u; o[2] = 255u; o[3] = p[0]; break;
				default:                 o[0] = p[0]; o[1] = p[0]; o[2] = p[0]; o[3] = 255u; break;
			}
			if (swizzle != nullptr)
				ApplySwizzle4<uint8_t>(o, swizzle, 0u, 255u);
		}
	}
	return outBytes.data();
}

static const void* ResolvePixelSourcePtr(const void* data)
{
	if (gS.boundPixelUnpackBuf != 0) {
		auto it = gS.buffers.find(gS.boundPixelUnpackBuf);
		if (it != gS.buffers.end()) {
			const uintptr_t off = reinterpret_cast<uintptr_t>(data);
			if (off < it->second.data.size())
				return it->second.data.data() + off;
		}
		return nullptr;
	}
	return data;
}

static void ApplyTextureSampling(const ShimTexture& t)
{
	auto& tc = gS.renderer->GetTextureCache();
	tc.SetSlotWrap(gS.renderer->GetContext(), t.bindlessSlot, t.wrapS, t.wrapT);
	tc.SetSlotAnisotropy(t.bindlessSlot, t.anisotropy);
	for (const uint32_t layerSlot : t.layerSlots) {
		if (layerSlot != t.bindlessSlot) {
			tc.SetSlotWrap(gS.renderer->GetContext(), layerSlot, t.wrapS, t.wrapT);
			tc.SetSlotAnisotropy(layerSlot, t.anisotropy);
		}
	}
}

static void APIENTRY shim_glTexStorage2D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height)
{
	if (!gS.renderer || width <= 0 || height <= 0) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	ShimTexture& t = gS.textures[id];
	DestroyTextureSubViews(t);

	if (IsDepthInternalFormat(static_cast<GLint>(internalformat))) {
		if (t.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT) {
			gS.renderer->GetTextureCache().ReleaseSlot(gS.renderer->GetContext(), t.bindlessSlot);
			t.bindlessSlot = VkTextureCache::FALLBACK_WHITE;
			gS.ClearTexFastInfo(id);
		}
		t.target = target;
		t.width = static_cast<uint32_t>(width);
		t.height = static_cast<uint32_t>(height);
		t.layers = 1u;
		t.mipLevels = static_cast<uint32_t>(std::max(1, levels));
		t.hasMipmaps = false;
		t.glInternalFmt = static_cast<GLint>(internalformat);
		t.isDepthBufferTex = true;
		t.renderTargetCapable = false;
		return;
	}

	bool alphaOnly = false, compressed = false;
	const VkFormat vkFmt = TranslateGLInternalFormat(static_cast<GLint>(internalformat), alphaOnly, compressed);
	const bool canRT = !compressed && IsRenderableColorFormat(vkFmt);

	t.target = target;
	t.width = static_cast<uint32_t>(width);
	t.height = static_cast<uint32_t>(height);
	t.layers = 1u;
	t.mipLevels = static_cast<uint32_t>(std::max(1, levels));
	t.hasMipmaps = false;
	t.glInternalFmt = static_cast<GLint>(internalformat);
	t.vkFmt = vkFmt;
	t.isAlphaOnly = alphaOnly;
	t.isCompressed = compressed;
	t.isDepthBufferTex = false;
	t.renderTargetCapable = canRT;

	const uint32_t reuseSlot = (t.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT) ? t.bindlessSlot : UINT32_MAX;
	t.bindlessSlot = gS.renderer->GetTextureCache().AllocateEmptyTexture(
		gS.renderer->GetContext(), t.width, t.height, vkFmt, t.mipLevels,
		t.clampEdge, t.nearest, canRT, reuseSlot, true, false
	);
	ApplyTextureSampling(t);
	gS.SetTexFastInfo(id, t.bindlessSlot, t.isAlphaOnly);
}

static void APIENTRY shim_glTexStorage3D(GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth)
{
	if (!gS.renderer || target != GL_TEXTURE_2D_ARRAY || width <= 0 || height <= 0 || depth <= 0) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	ShimTexture& t = gS.textures[id];
	DestroyTextureSubViews(t);

	auto& ctx = gS.renderer->GetContext();
	auto& tc = gS.renderer->GetTextureCache();
	for (uint32_t ls : t.layerSlots) {
		if (ls >= VkTextureCache::FIRST_DYNAMIC_SLOT) tc.ReleaseSlot(ctx, ls);
	}
	t.layerSlots.clear();

	bool alphaOnly = false, compressed = false;
	const VkFormat vkFmt = TranslateGLInternalFormat(static_cast<GLint>(internalformat), alphaOnly, compressed);
	const bool canRT = !compressed && IsRenderableColorFormat(vkFmt);

	t.target = target;
	t.width = static_cast<uint32_t>(width);
	t.height = static_cast<uint32_t>(height);
	t.layers = static_cast<uint32_t>(std::min<GLsizei>(depth, static_cast<GLsizei>(MAX_ARRAY_TEXTURE_LAYERS)));
	t.mipLevels = static_cast<uint32_t>(std::max(1, levels));
	t.hasMipmaps = false;
	t.glInternalFmt = static_cast<GLint>(internalformat);
	t.vkFmt = vkFmt;
	t.isAlphaOnly = alphaOnly;
	t.isCompressed = compressed;
	t.isDepthBufferTex = false;
	t.renderTargetCapable = canRT;

	t.layerSlots.reserve(t.layers);
	for (uint32_t l = 0; l < t.layers; ++l) {
		t.layerSlots.push_back(tc.AllocateEmptyTexture(
			ctx, t.width, t.height, vkFmt, t.mipLevels,
			t.clampEdge, t.nearest, canRT, UINT32_MAX, true, false
		));
	}
	t.bindlessSlot = t.layerSlots.empty() ? VkTextureCache::FALLBACK_WHITE : t.layerSlots[0];
	ApplyTextureSampling(t);
	gS.SetTexFastInfo(id, t.bindlessSlot, t.isAlphaOnly);
}

static void APIENTRY shim_glTexImage2D(
	GLenum target, GLint level, GLint internalformat,
	GLsizei width, GLsizei height, GLint /*border*/,
	GLenum format, GLenum type, const void* data
)
{
	if (!gS.renderer || width <= 0 || height <= 0) return;
	const bool cube = IsCubeFaceTarget(target);
	const uint32_t face = cube ? (target - GL_TEXTURE_CUBE_MAP_POSITIVE_X) : 0u;
	if (target != GL_TEXTURE_2D && target != GL_TEXTURE_RECTANGLE && !cube) return;

	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	ShimTexture& t = gS.textures[id];

	const uint32_t uw = static_cast<uint32_t>(width);
	const uint32_t uh = static_cast<uint32_t>(height);

	if (IsDepthInternalFormat(internalformat)) {
		if (cube) return;
		if (level == 0) {
			DestroyTextureSubViews(t);
			if (t.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT) {
				gS.renderer->GetTextureCache().ReleaseSlot(gS.renderer->GetContext(), t.bindlessSlot);
				t.bindlessSlot = VkTextureCache::FALLBACK_WHITE;
				gS.ClearTexFastInfo(id);
			}
			t.target = target;
			t.width = uw;
			t.height = uh;
			t.layers = 1u;
			t.mipLevels = 1u;
			t.hasMipmaps = false;
			t.glInternalFmt = internalformat;
			t.isDepthBufferTex = true;
			t.renderTargetCapable = false;
		}
		return;
	}

	bool alphaOnly = false, compressed = false;
	VkFormat vkFmt = TranslateGLInternalFormat(internalformat, alphaOnly, compressed);
	// GL drivers compress uncompressed glTexImage2D data on the fly; Vulkan cannot, so keep it RGBA8
	if (compressed) {
		vkFmt = VK_FORMAT_R8G8B8A8_UNORM;
		compressed = false;
		alphaOnly = false;
	}
	const bool canRT = !compressed && !cube && IsRenderableColorFormat(vkFmt);

	if (level == 0) {
		const bool needAlloc = (t.bindlessSlot < VkTextureCache::FIRST_DYNAMIC_SLOT)
			|| t.width != uw || t.height != uh || t.vkFmt != vkFmt || t.isDepthBufferTex || (t.target == GL_TEXTURE_CUBE_MAP) != cube;
		if (needAlloc) {
			DestroyTextureSubViews(t);
			t.target = cube ? GL_TEXTURE_CUBE_MAP : target;
			t.width = uw;
			t.height = uh;
			t.layers = 1u;
			t.glInternalFmt = internalformat;
			t.vkFmt = vkFmt;
			t.isAlphaOnly = alphaOnly;
			t.isCompressed = compressed;
			t.isDepthBufferTex = false;
			t.renderTargetCapable = canRT;
			// Allocate mip chain capacity respecting GL_TEXTURE_MAX_LEVEL, but bind no-mip sampler until mips exist!
			const bool allowMips = (vkFmt == VK_FORMAT_R8G8B8A8_UNORM || vkFmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
			uint32_t maxPossibleMips = allowMips
				? (static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(uw, uh))))) + 1u)
				: 1u;
			if (t.maxLevel >= 0)
				maxPossibleMips = std::min(maxPossibleMips, static_cast<uint32_t>(t.maxLevel) + 1u);
			t.mipLevels = std::max(1u, maxPossibleMips);
			t.hasMipmaps = false;
			const uint32_t reuseSlot = (t.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT) ? t.bindlessSlot : UINT32_MAX;
			t.bindlessSlot = gS.renderer->GetTextureCache().AllocateEmptyTexture(
				gS.renderer->GetContext(), uw, uh, vkFmt, t.mipLevels,
				t.clampEdge, t.nearest, canRT, reuseSlot, true, false, cube
			);
			ApplyTextureSampling(t);
			gS.SetTexFastInfo(id, t.bindlessSlot, t.isAlphaOnly);
		}
	}

	const void* srcPtr = ResolvePixelSourcePtr(data);
	if (srcPtr != nullptr && t.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT && level >= 0 && static_cast<uint32_t>(level) < t.mipLevels) {
		t.isScreenCopyTarget = false;
		uint32_t bpp = 0u;
		const void* uploadPtr = ConvertPixelsForUpload(srcPtr, uw, uh, format, type, t.vkFmt, gS.uploadConvBuf, bpp, t.hasCustomSwizzle ? t.swizzle : nullptr);
		if (uploadPtr == nullptr || bpp == 0u) return;
		auto& tc = gS.renderer->GetTextureCache();
		if (cube || !tc.QueueSubImageUpload(gS.renderer->GetContext(), t.bindlessSlot, 0u, 0u, uw, uh, static_cast<uint32_t>(level), uploadPtr, bpp)) {
			tc.UploadSubImage2D(
				gS.renderer->GetContext(), t.bindlessSlot, 0u, 0u, uw, uh, static_cast<uint32_t>(level), uploadPtr, bpp, face
			);
		}
		if (level > 0 && !t.hasMipmaps) {
			t.hasMipmaps = true;
			tc.UpdateSamplerForSlot(gS.renderer->GetContext(), t.bindlessSlot, t.clampEdge, t.nearest, t.wantMipFilter);
		}
	}
}

static void APIENTRY shim_glTexSubImage2D(
	GLenum target, GLint level, GLint xoffset, GLint yoffset,
	GLsizei width, GLsizei height, GLenum format, GLenum type, const void* data
)
{
	if (!gS.renderer || width <= 0 || height <= 0) return;
	const void* srcPtr = ResolvePixelSourcePtr(data);
	if (srcPtr == nullptr) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	auto it = gS.textures.find(id);
	if (it == gS.textures.end() || it->second.bindlessSlot < VkTextureCache::FIRST_DYNAMIC_SLOT) return;
	it->second.isScreenCopyTarget = false;

	uint32_t bpp = 0u;
	const void* uploadPtr = ConvertPixelsForUpload(srcPtr, static_cast<uint32_t>(width), static_cast<uint32_t>(height), format, type, it->second.vkFmt, gS.uploadConvBuf, bpp, it->second.hasCustomSwizzle ? it->second.swizzle : nullptr);
	if (uploadPtr == nullptr || bpp == 0u) return;
	auto& tc = gS.renderer->GetTextureCache();
	if (!tc.QueueSubImageUpload(
		gS.renderer->GetContext(), it->second.bindlessSlot,
		static_cast<uint32_t>(std::max(0, xoffset)), static_cast<uint32_t>(std::max(0, yoffset)),
		static_cast<uint32_t>(width), static_cast<uint32_t>(height),
		static_cast<uint32_t>(std::max(0, level)), uploadPtr, bpp))
	{
		tc.UploadSubImage2D(
			gS.renderer->GetContext(), it->second.bindlessSlot,
			static_cast<uint32_t>(std::max(0, xoffset)), static_cast<uint32_t>(std::max(0, yoffset)),
			static_cast<uint32_t>(width), static_cast<uint32_t>(height),
			static_cast<uint32_t>(std::max(0, level)), uploadPtr, bpp
		);
	}
	if (level > 0 && !it->second.hasMipmaps) {
		it->second.hasMipmaps = true;
		tc.UpdateSamplerForSlot(gS.renderer->GetContext(), it->second.bindlessSlot, it->second.clampEdge, it->second.nearest, it->second.wantMipFilter);
	}
}

static void APIENTRY shim_glCompressedTexImage2D(
	GLenum target, GLint level, GLenum internalformat,
	GLsizei width, GLsizei height, GLint /*border*/,
	GLsizei imageSize, const void* data
)
{
	if (!gS.renderer || width <= 0 || height <= 0 || imageSize <= 0) return;
	const bool cube = IsCubeFaceTarget(target);
	const uint32_t face = cube ? (target - GL_TEXTURE_CUBE_MAP_POSITIVE_X) : 0u;
	if (target != GL_TEXTURE_2D && !cube) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	ShimTexture& t = gS.textures[id];

	bool alphaOnly = false, compressed = false;
	const VkFormat vkFmt = TranslateGLInternalFormat(static_cast<GLint>(internalformat), alphaOnly, compressed);
	if (!compressed) return;

	const uint32_t uw = static_cast<uint32_t>(width);
	const uint32_t uh = static_cast<uint32_t>(height);

	if (level == 0) {
		const bool needAlloc = (t.bindlessSlot < VkTextureCache::FIRST_DYNAMIC_SLOT)
			|| t.width != uw || t.height != uh || t.vkFmt != vkFmt || (t.target == GL_TEXTURE_CUBE_MAP) != cube;
		if (needAlloc) {
			DestroyTextureSubViews(t);
			t.target = cube ? GL_TEXTURE_CUBE_MAP : target;
			t.width = uw;
			t.height = uh;
			t.layers = 1u;
			t.glInternalFmt = static_cast<GLint>(internalformat);
			t.vkFmt = vkFmt;
			t.isAlphaOnly = false;
			t.isCompressed = true;
			t.renderTargetCapable = false;
			uint32_t maxPossibleMips = static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(uw, uh))))) + 1u;
			if (t.maxLevel >= 0)
				maxPossibleMips = std::min(maxPossibleMips, static_cast<uint32_t>(t.maxLevel) + 1u);
			t.mipLevels = std::max(1u, maxPossibleMips);
			t.hasMipmaps = false;
			const uint32_t reuseSlot = (t.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT) ? t.bindlessSlot : UINT32_MAX;
			t.bindlessSlot = gS.renderer->GetTextureCache().AllocateEmptyTexture(
				gS.renderer->GetContext(), uw, uh, vkFmt, t.mipLevels,
				t.clampEdge, t.nearest, false, reuseSlot, true, false, cube
			);
			ApplyTextureSampling(t);
			gS.SetTexFastInfo(id, t.bindlessSlot, false);
		}
	}

	const void* srcPtr = ResolvePixelSourcePtr(data);
	if (srcPtr != nullptr && t.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT && level >= 0 && static_cast<uint32_t>(level) < t.mipLevels) {
		t.isScreenCopyTarget = false;
		auto& tc = gS.renderer->GetTextureCache();
		if (cube || !tc.QueueCompressedMipUpload(
			gS.renderer->GetContext(), t.bindlessSlot,
			static_cast<uint32_t>(level), uw, uh, srcPtr, static_cast<uint32_t>(imageSize)))
		{
			tc.UploadCompressedMip(
				gS.renderer->GetContext(), t.bindlessSlot,
				static_cast<uint32_t>(level), uw, uh, srcPtr, static_cast<uint32_t>(imageSize), face
			);
		}
		constexpr GLsizei maxKeptBytes = 16 * 1024 * 1024; // 4096x4096 with one byte per texel
		if (level > 0 || cube || imageSize > maxKeptBytes) {
			gS.compressedBaseId = 0;
			gS.compressedBase = {};
		} else {
			gS.compressedBaseId = id;
			gS.compressedBase.assign(static_cast<const uint8_t*>(srcPtr), static_cast<const uint8_t*>(srcPtr) + imageSize);
		}
		if (level > 0 && !t.hasMipmaps) {
			t.hasMipmaps = true;
			tc.UpdateSamplerForSlot(gS.renderer->GetContext(), t.bindlessSlot, t.clampEdge, t.nearest, t.wantMipFilter);
		}
	}
}

static void APIENTRY shim_glTexSubImage3D(
	GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,
	GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, const void* pixels
)
{
	if (!gS.renderer || target != GL_TEXTURE_2D_ARRAY || width <= 0 || height <= 0 || depth <= 0) return;
	const void* srcPtr = ResolvePixelSourcePtr(pixels);
	if (srcPtr == nullptr) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	auto it = gS.textures.find(id);
	if (it == gS.textures.end() || it->second.layerSlots.empty()) return;
	ShimTexture& t = it->second;
	t.isScreenCopyTarget = false;

	const uint32_t uw = static_cast<uint32_t>(width);
	const uint32_t uh = static_cast<uint32_t>(height);
	const uint32_t srcCh = (format == GL_RGBA || format == GL_BGRA) ? 4u
		: ((format == GL_RGB || format == GL_BGR) ? 3u
		: ((format == GL_RG || format == GL_LUMINANCE_ALPHA) ? 2u : 1u));
	const size_t elemBytes = (type == GL_HALF_FLOAT || type == GL_UNSIGNED_SHORT || type == GL_SHORT) ? 2u
		: ((type == GL_UNSIGNED_BYTE || type == GL_BYTE) ? 1u : 4u);
	const size_t pxBytes = (type == GL_UNSIGNED_INT_2_10_10_10_REV) ? 4u : (static_cast<size_t>(srcCh) * elemBytes);
	const uint32_t rowPx = (gS.unpackRowLength > 0) ? static_cast<uint32_t>(gS.unpackRowLength) : uw;
	const uint32_t align = static_cast<uint32_t>(std::max(1, gS.unpackAlignment));
	const size_t rowBytes = ((static_cast<size_t>(rowPx) * pxBytes + align - 1u) / align) * align;
	const size_t sliceBytes = static_cast<size_t>(uh) * rowBytes;

	auto& ctx = gS.renderer->GetContext();
	auto& tc = gS.renderer->GetTextureCache();
	for (GLsizei d = 0; d < depth; ++d) {
		const size_t layer = static_cast<size_t>(std::max(0, zoffset)) + static_cast<size_t>(d);
		if (layer >= t.layerSlots.size()) break;
		const uint32_t slot = t.layerSlots[layer];
		if (slot < VkTextureCache::FIRST_DYNAMIC_SLOT) continue;
		const uint8_t* slicePtr = static_cast<const uint8_t*>(srcPtr) + static_cast<size_t>(d) * sliceBytes;
		uint32_t bpp = 0u;
		const void* uploadPtr = ConvertPixelsForUpload(slicePtr, uw, uh, format, type, t.vkFmt, gS.uploadConvBuf, bpp, t.hasCustomSwizzle ? t.swizzle : nullptr);
		if (uploadPtr == nullptr || bpp == 0u) continue;
		if (!tc.QueueSubImageUpload(
			ctx, slot,
			static_cast<uint32_t>(std::max(0, xoffset)), static_cast<uint32_t>(std::max(0, yoffset)),
			uw, uh, static_cast<uint32_t>(std::max(0, level)), uploadPtr, bpp))
		{
			tc.UploadSubImage2D(
				ctx, slot,
				static_cast<uint32_t>(std::max(0, xoffset)), static_cast<uint32_t>(std::max(0, yoffset)),
				uw, uh, static_cast<uint32_t>(std::max(0, level)), uploadPtr, bpp
			);
		}
	}
	if (level > 0 && !t.hasMipmaps) {
		t.hasMipmaps = true;
		for (uint32_t ls : t.layerSlots) {
			if (ls >= VkTextureCache::FIRST_DYNAMIC_SLOT)
				tc.UpdateSamplerForSlot(ctx, ls, t.clampEdge, t.nearest, t.wantMipFilter);
		}
	}
}

// 3D textures are read-only lookup volumes in BAR (noise), so only their top mip is kept
static void CreateVolumeTexture(
	GLint level, GLint internalformat, GLsizei width, GLsizei height, GLsizei depth,
	GLenum format, GLenum type, const void* pixels
)
{
	const GLuint id = GetBoundTexForTarget(GL_TEXTURE_3D);
	const auto* src = static_cast<const uint8_t*>(ResolvePixelSourcePtr(pixels));
	if (id == 0 || level != 0 || src == nullptr || width <= 0 || height <= 0 || depth <= 1 || type != GL_UNSIGNED_BYTE)
		return;
	const uint32_t srcCh = (format == GL_RGBA || format == GL_BGRA) ? 4u
		: ((format == GL_RGB || format == GL_BGR) ? 3u : ((format == GL_RG || format == GL_LUMINANCE_ALPHA) ? 2u : 1u));
	const uint32_t align = static_cast<uint32_t>(std::max(1, gS.unpackAlignment));
	const size_t sliceBytes = ((static_cast<size_t>(width) * srcCh + align - 1u) / align) * align * height;

	std::vector<uint8_t> texels;
	uint32_t bpp = 0u;
	for (GLsizei d = 0; d < depth; ++d) {
		const auto* slice = static_cast<const uint8_t*>(ConvertPixelsForUpload(src + d * sliceBytes,
			static_cast<uint32_t>(width), static_cast<uint32_t>(height), format, type, VK_FORMAT_R8G8B8A8_UNORM, gS.uploadConvBuf, bpp, nullptr));
		if (slice == nullptr || bpp != 4u)
			return;
		texels.insert(texels.end(), slice, slice + static_cast<size_t>(width) * height * bpp);
	}

	auto& ctx = gS.renderer->GetContext();
	auto& tc = gS.renderer->GetTextureCache();
	ShimTexture& t = gS.textures[id];
	if (t.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT)
		tc.ReleaseSlot(ctx, t.bindlessSlot);
	t.target = GL_TEXTURE_3D;
	t.width = static_cast<uint32_t>(width);
	t.height = static_cast<uint32_t>(height);
	t.glInternalFmt = internalformat;
	t.vkFmt = VK_FORMAT_R8G8B8A8_UNORM;
	t.bindlessSlot = tc.CreateVolumeTexture(ctx, t.width, t.height, static_cast<uint32_t>(depth), t.vkFmt,
		texels.data(), bpp, t.clampEdge, t.nearest);
	gS.SetTexFastInfo(id, t.bindlessSlot, false);
}

static void APIENTRY shim_glTexImage3D(
	GLenum target, GLint level, GLint internalformat,
	GLsizei width, GLsizei height, GLsizei depth, GLint /*border*/,
	GLenum format, GLenum type, const void* pixels
)
{
	if (gS.renderer && target == GL_TEXTURE_3D) {
		CreateVolumeTexture(level, internalformat, width, height, depth, format, type, pixels);
		return;
	}
	if (!gS.renderer || target != GL_TEXTURE_2D_ARRAY || width <= 0 || height <= 0 || depth <= 0) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	ShimTexture& t = gS.textures[id];

	const uint32_t uw = static_cast<uint32_t>(width);
	const uint32_t uh = static_cast<uint32_t>(height);
	const uint32_t uLayers = static_cast<uint32_t>(std::min<GLsizei>(depth, static_cast<GLsizei>(MAX_ARRAY_TEXTURE_LAYERS)));
	auto& ctx = gS.renderer->GetContext();
	auto& tc = gS.renderer->GetTextureCache();

	if (IsDepthInternalFormat(internalformat)) {
		if (level == 0) {
			DestroyTextureSubViews(t);
			for (uint32_t ls : t.layerSlots) {
				if (ls >= VkTextureCache::FIRST_DYNAMIC_SLOT) tc.ReleaseSlot(ctx, ls);
			}
			t.layerSlots.clear();
			if (t.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT) {
				tc.ReleaseSlot(ctx, t.bindlessSlot);
			}
			t.bindlessSlot = VkTextureCache::FALLBACK_WHITE;
			gS.ClearTexFastInfo(id);
			t.target = target;
			t.width = uw;
			t.height = uh;
			t.layers = uLayers;
			t.mipLevels = 1u;
			t.hasMipmaps = false;
			t.glInternalFmt = internalformat;
			t.isDepthBufferTex = true;
			t.renderTargetCapable = false;
		}
		return;
	}

	bool alphaOnly = false, compressed = false;
	VkFormat vkFmt = TranslateGLInternalFormat(internalformat, alphaOnly, compressed);
	// GL drivers compress uncompressed glTexImage3D data on the fly; Vulkan cannot, so keep it RGBA8
	if (compressed) {
		vkFmt = VK_FORMAT_R8G8B8A8_UNORM;
		compressed = false;
		alphaOnly = false;
	}
	const bool canRT = !compressed && IsRenderableColorFormat(vkFmt);

	if (level == 0) {
		const bool needAlloc = t.layerSlots.empty()
			|| t.width != uw || t.height != uh || t.vkFmt != vkFmt || t.layers != uLayers || t.isDepthBufferTex;
		if (needAlloc) {
			DestroyTextureSubViews(t);
			for (uint32_t ls : t.layerSlots) {
				if (ls >= VkTextureCache::FIRST_DYNAMIC_SLOT) tc.ReleaseSlot(ctx, ls);
			}
			t.layerSlots.clear();
			t.target = target;
			t.width = uw;
			t.height = uh;
			t.layers = uLayers;
			t.glInternalFmt = internalformat;
			t.vkFmt = vkFmt;
			t.isAlphaOnly = alphaOnly;
			t.isCompressed = compressed;
			t.isDepthBufferTex = false;
			t.renderTargetCapable = canRT;
			const bool allowMips = (vkFmt == VK_FORMAT_R8G8B8A8_UNORM || vkFmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
			uint32_t maxPossibleMips = allowMips
				? (static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(uw, uh))))) + 1u)
				: 1u;
			if (t.maxLevel >= 0)
				maxPossibleMips = std::min(maxPossibleMips, static_cast<uint32_t>(t.maxLevel) + 1u);
			t.mipLevels = std::max(1u, maxPossibleMips);
			t.hasMipmaps = false;
			t.layerSlots.reserve(t.layers);
			for (uint32_t l = 0; l < t.layers; ++l) {
				t.layerSlots.push_back(tc.AllocateEmptyTexture(
					ctx, t.width, t.height, vkFmt, t.mipLevels,
					t.clampEdge, t.nearest, canRT, UINT32_MAX, true, false
				));
			}
			t.bindlessSlot = t.layerSlots.empty() ? VkTextureCache::FALLBACK_WHITE : t.layerSlots[0];
			ApplyTextureSampling(t);
			gS.SetTexFastInfo(id, t.bindlessSlot, t.isAlphaOnly);
		}
	}

	if (ResolvePixelSourcePtr(pixels) != nullptr && !t.layerSlots.empty()
		&& level >= 0 && static_cast<uint32_t>(level) < t.mipLevels)
	{
		shim_glTexSubImage3D(target, level, 0, 0, 0, width, height, depth, format, type, pixels);
	}
}

static void APIENTRY shim_glTexImage3DEXT(
	GLenum target, GLint level, GLenum internalformat,
	GLsizei width, GLsizei height, GLsizei depth, GLint border,
	GLenum format, GLenum type, const void* pixels
)
{
	shim_glTexImage3D(target, level, static_cast<GLint>(internalformat), width, height, depth, border, format, type, pixels);
}

static void APIENTRY shim_glCompressedTexSubImage2D(
	GLenum target, GLint level, GLint xoffset, GLint yoffset,
	GLsizei width, GLsizei height, GLenum /*format*/, GLsizei imageSize, const void* data
)
{
	if (!gS.renderer || target != GL_TEXTURE_2D || width <= 0 || height <= 0 || imageSize <= 0) return;
	// VkTextureCache compressed upload API only writes origin-aligned full mip regions
	if (xoffset != 0 || yoffset != 0) return;
	const void* srcPtr = ResolvePixelSourcePtr(data);
	if (srcPtr == nullptr) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	auto it = gS.textures.find(id);
	if (it == gS.textures.end()) return;
	ShimTexture& t = it->second;
	if (!t.isCompressed || t.bindlessSlot < VkTextureCache::FIRST_DYNAMIC_SLOT
		|| level < 0 || static_cast<uint32_t>(level) >= t.mipLevels)
		return;

	t.isScreenCopyTarget = false;
	auto& ctx = gS.renderer->GetContext();
	auto& tc = gS.renderer->GetTextureCache();
	if (!tc.QueueCompressedMipUpload(
		ctx, t.bindlessSlot, static_cast<uint32_t>(level),
		static_cast<uint32_t>(width), static_cast<uint32_t>(height),
		srcPtr, static_cast<uint32_t>(imageSize)))
	{
		tc.UploadCompressedMip(
			ctx, t.bindlessSlot, static_cast<uint32_t>(level),
			static_cast<uint32_t>(width), static_cast<uint32_t>(height),
			srcPtr, static_cast<uint32_t>(imageSize)
		);
	}
	if (level > 0 && !t.hasMipmaps) {
		t.hasMipmaps = true;
		tc.UpdateSamplerForSlot(ctx, t.bindlessSlot, t.clampEdge, t.nearest, t.wantMipFilter);
	}
}

static void APIENTRY shim_glCompressedTexSubImage3D(
	GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,
	GLsizei width, GLsizei height, GLsizei depth, GLenum /*format*/, GLsizei imageSize, const void* data
)
{
	if (!gS.renderer || target != GL_TEXTURE_2D_ARRAY || width <= 0 || height <= 0 || depth <= 0 || imageSize <= 0) return;
	// VkTextureCache compressed upload API only writes origin-aligned full mip regions
	if (xoffset != 0 || yoffset != 0) return;
	const void* srcPtr = ResolvePixelSourcePtr(data);
	if (srcPtr == nullptr) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	auto it = gS.textures.find(id);
	if (it == gS.textures.end()) return;
	ShimTexture& t = it->second;
	if (!t.isCompressed || t.layerSlots.empty()
		|| level < 0 || static_cast<uint32_t>(level) >= t.mipLevels)
		return;

	t.isScreenCopyTarget = false;
	const uint32_t uw = static_cast<uint32_t>(width);
	const uint32_t uh = static_cast<uint32_t>(height);
	const size_t sliceSize = static_cast<size_t>(imageSize) / static_cast<size_t>(depth);
	auto& ctx = gS.renderer->GetContext();
	auto& tc = gS.renderer->GetTextureCache();
	for (GLsizei d = 0; d < depth; ++d) {
		const size_t layer = static_cast<size_t>(std::max(0, zoffset)) + static_cast<size_t>(d);
		if (layer >= t.layerSlots.size()) break;
		const uint32_t slot = t.layerSlots[layer];
		if (slot < VkTextureCache::FIRST_DYNAMIC_SLOT) continue;
		const uint8_t* slicePtr = static_cast<const uint8_t*>(srcPtr) + static_cast<size_t>(d) * sliceSize;
		if (!tc.QueueCompressedMipUpload(ctx, slot, static_cast<uint32_t>(level), uw, uh, slicePtr, static_cast<uint32_t>(sliceSize))) {
			tc.UploadCompressedMip(ctx, slot, static_cast<uint32_t>(level), uw, uh, slicePtr, static_cast<uint32_t>(sliceSize));
		}
	}
	if (level > 0 && !t.hasMipmaps) {
		t.hasMipmaps = true;
		for (uint32_t ls : t.layerSlots) {
			if (ls >= VkTextureCache::FIRST_DYNAMIC_SLOT)
				tc.UpdateSamplerForSlot(ctx, ls, t.clampEdge, t.nearest, t.wantMipFilter);
		}
	}
}

static void APIENTRY shim_glCompressedTexImage3D(
	GLenum target, GLint level, GLenum internalformat,
	GLsizei width, GLsizei height, GLsizei depth, GLint /*border*/,
	GLsizei imageSize, const void* data
)
{
	if (!gS.renderer || target != GL_TEXTURE_2D_ARRAY || width <= 0 || height <= 0 || depth <= 0 || imageSize <= 0) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	ShimTexture& t = gS.textures[id];

	bool alphaOnly = false, compressed = false;
	const VkFormat vkFmt = TranslateGLInternalFormat(static_cast<GLint>(internalformat), alphaOnly, compressed);
	if (!compressed) return;

	const uint32_t uw = static_cast<uint32_t>(width);
	const uint32_t uh = static_cast<uint32_t>(height);
	const uint32_t uLayers = static_cast<uint32_t>(std::min<GLsizei>(depth, static_cast<GLsizei>(MAX_ARRAY_TEXTURE_LAYERS)));
	auto& ctx = gS.renderer->GetContext();
	auto& tc = gS.renderer->GetTextureCache();

	if (level == 0) {
		const bool needAlloc = t.layerSlots.empty() || t.width != uw || t.height != uh || t.vkFmt != vkFmt || t.layers != uLayers;
		if (needAlloc) {
			DestroyTextureSubViews(t);
			for (uint32_t ls : t.layerSlots) {
				if (ls >= VkTextureCache::FIRST_DYNAMIC_SLOT) tc.ReleaseSlot(ctx, ls);
			}
			t.layerSlots.clear();
			t.target = target;
			t.width = uw;
			t.height = uh;
			t.layers = uLayers;
			t.glInternalFmt = static_cast<GLint>(internalformat);
			t.vkFmt = vkFmt;
			t.isAlphaOnly = false;
			t.isCompressed = true;
			t.isDepthBufferTex = false;
			t.renderTargetCapable = false;
			uint32_t maxPossibleMips = static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(uw, uh))))) + 1u;
			if (t.maxLevel >= 0)
				maxPossibleMips = std::min(maxPossibleMips, static_cast<uint32_t>(t.maxLevel) + 1u);
			t.mipLevels = std::max(1u, maxPossibleMips);
			t.hasMipmaps = false;
			t.layerSlots.reserve(t.layers);
			for (uint32_t l = 0; l < t.layers; ++l) {
				t.layerSlots.push_back(tc.AllocateEmptyTexture(
					ctx, t.width, t.height, vkFmt, t.mipLevels,
					t.clampEdge, t.nearest, false, UINT32_MAX, true, false
				));
			}
			t.bindlessSlot = t.layerSlots.empty() ? VkTextureCache::FALLBACK_WHITE : t.layerSlots[0];
			ApplyTextureSampling(t);
			gS.SetTexFastInfo(id, t.bindlessSlot, false);
		}
	}

	const void* srcPtr = ResolvePixelSourcePtr(data);
	if (srcPtr != nullptr && !t.layerSlots.empty() && level >= 0 && static_cast<uint32_t>(level) < t.mipLevels) {
		t.isScreenCopyTarget = false;
		const size_t sliceSize = static_cast<size_t>(imageSize) / static_cast<size_t>(depth);
		const uint32_t layersToUpload = static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(depth), t.layerSlots.size()));
		for (uint32_t l = 0; l < layersToUpload; ++l) {
			const uint32_t slot = t.layerSlots[l];
			if (slot < VkTextureCache::FIRST_DYNAMIC_SLOT) continue;
			const uint8_t* slicePtr = static_cast<const uint8_t*>(srcPtr) + static_cast<size_t>(l) * sliceSize;
			if (!tc.QueueCompressedMipUpload(ctx, slot, static_cast<uint32_t>(level), uw, uh, slicePtr, static_cast<uint32_t>(sliceSize))) {
				tc.UploadCompressedMip(ctx, slot, static_cast<uint32_t>(level), uw, uh, slicePtr, static_cast<uint32_t>(sliceSize));
			}
		}
		if (level > 0 && !t.hasMipmaps) {
			t.hasMipmaps = true;
			for (uint32_t ls : t.layerSlots) {
				if (ls >= VkTextureCache::FIRST_DYNAMIC_SLOT)
					tc.UpdateSamplerForSlot(ctx, ls, t.clampEdge, t.nearest, t.wantMipFilter);
			}
		}
	}
}

// The HDR screen holds values above 1.0, which post-processing (sharpening, distortion) reads back and redraws
static void WidenForHdrScreenCopy(GLuint id, ShimTexture& t, uint32_t copyWidth, uint32_t copyHeight)
{
	if (!gS.renderer->IsPresentTargetHdr() || t.target != GL_TEXTURE_2D || t.vkFmt != VK_FORMAT_R8G8B8A8_UNORM)
		return;
	if (copyWidth < t.width || copyHeight < t.height)
		return;
	DestroyTextureSubViews(t);
	t.vkFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
	t.mipLevels = 1u;
	t.hasMipmaps = false;
	t.renderTargetCapable = true;
	t.bindlessSlot = gS.renderer->GetTextureCache().AllocateEmptyTexture(
		gS.renderer->GetContext(), t.width, t.height, t.vkFmt, t.mipLevels,
		t.clampEdge, t.nearest, true, t.bindlessSlot, true, false
	);
	ApplyTextureSampling(t);
	gS.SetTexFastInfo(id, t.bindlessSlot, t.isAlphaOnly);
}

static void APIENTRY shim_glCopyTexSubImage2D(
	GLenum target, GLint level, GLint xoffset, GLint yoffset,
	GLint x, GLint y, GLsizei width, GLsizei height
)
{
	if (!gS.renderer || width <= 0 || height <= 0 || level < 0) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	auto it = gS.textures.find(id);
	if (it == gS.textures.end()) return;
	ShimTexture& dstT = it->second;
	auto& tc = gS.renderer->GetTextureCache();
	auto& ov = gS.renderer->GetOverlayRenderer();
	if (dstT.bindlessSlot < VkTextureCache::FIRST_DYNAMIC_SLOT || dstT.bindlessSlot >= tc.slots.size())
		return;
	if (gS.boundReadFbo == 0 && level == 0 && xoffset == 0 && yoffset == 0)
		WidenForHdrScreenCopy(id, dstT, static_cast<uint32_t>(width), static_cast<uint32_t>(height));
	const VkImageObj& dstImg = tc.slots[dstT.bindlessSlot].image;
	const uint32_t dstMip = static_cast<uint32_t>(level);
	if (dstImg.image == VK_NULL_HANDLE || dstMip >= dstImg.mipLevels)
		return;
	const VkExtent2D dstMipExt{
		std::max(1u, dstImg.extent.width >> dstMip),
		std::max(1u, dstImg.extent.height >> dstMip)
	};
	dstT.isScreenCopyTarget = false;

	if (gS.boundReadFbo == 0) {
		ov.QueueScreenImageCopy(
			dstImg.image, dstT.renderTargetCapable ? GetOrCreateTextureSubView(dstT, dstMip, 0u) : VK_NULL_HANDLE,
			dstImg.format, dstMipExt, dstMip,
			xoffset, yoffset, x, y,
			static_cast<uint32_t>(width), static_cast<uint32_t>(height)
		);
		return;
	}

	auto fit = gS.fbos.find(gS.boundReadFbo);
	if (fit == gS.fbos.end() || fit->second.colorTexId == 0)
		return;
	auto sit = gS.textures.find(fit->second.colorTexId);
	if (sit == gS.textures.end())
		return;
	const uint32_t srcMip = static_cast<uint32_t>(std::max(0, fit->second.colorMip));
	const uint32_t srcLay = static_cast<uint32_t>(std::max(0, fit->second.colorLayer));
	uint32_t srcSlot = sit->second.bindlessSlot;
	if (sit->second.target == GL_TEXTURE_2D_ARRAY) {
		if (srcLay >= sit->second.layerSlots.size()) return;
		srcSlot = sit->second.layerSlots[srcLay];
	}
	if (srcSlot < VkTextureCache::FIRST_DYNAMIC_SLOT || srcSlot >= tc.slots.size())
		return;
	const VkImageObj& srcImg = tc.slots[srcSlot].image;
	if (srcImg.image == VK_NULL_HANDLE || srcMip >= srcImg.mipLevels)
		return;
	const VkExtent2D srcMipExt{
		std::max(1u, srcImg.extent.width >> srcMip),
		std::max(1u, srcImg.extent.height >> srcMip)
	};
	ov.QueueOffscreenImageCopy(
		srcImg.image, srcMipExt, srcMip,
		dstImg.image, dstMipExt, dstMip,
		xoffset, yoffset, x, y,
		static_cast<uint32_t>(width), static_cast<uint32_t>(height)
	);
}

static void APIENTRY shim_glCopyTexImage2D(
	GLenum target, GLint level, GLenum internalformat,
	GLint x, GLint y, GLsizei width, GLsizei height, GLint border
)
{
	if (!gS.renderer || width <= 0 || height <= 0 || level < 0) return;
	if (level == 0)
		shim_glTexImage2D(target, level, static_cast<GLint>(internalformat), width, height, border, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
	shim_glCopyTexSubImage2D(target, level, 0, 0, x, y, width, height);
}

static void GenerateCompressedMipmaps(GLuint id, ShimTexture& t)
{
	int flags = 0;
	switch (t.vkFmt) {
		case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
		case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: flags = squish::kDxt1; break;
		case VK_FORMAT_BC2_UNORM_BLOCK:      flags = squish::kDxt3; break;
		case VK_FORMAT_BC3_UNORM_BLOCK:      flags = squish::kDxt5; break;
		default: return;
	}
	if (t.hasMipmaps || t.mipLevels <= 1u || gS.compressedBaseId != id)
		return;
	uint32_t w = t.width;
	uint32_t h = t.height;
	if (gS.compressedBase.size() < static_cast<size_t>(squish::GetStorageRequirements(w, h, flags)))
		return;

	auto& ctx = gS.renderer->GetContext();
	auto& tc = gS.renderer->GetTextureCache();
	std::vector<uint8_t> src(static_cast<size_t>(w) * h * 4u);
	std::vector<uint8_t> dst;
	std::vector<uint8_t> blocks;
	squish::DecompressImage(src.data(), w, h, gS.compressedBase.data(), flags);
	for (uint32_t level = 1; level < t.mipLevels; ++level) {
		const uint32_t dw = std::max(1u, w >> 1u);
		const uint32_t dh = std::max(1u, h >> 1u);
		dst.resize(static_cast<size_t>(dw) * dh * 4u);
		for (uint32_t y = 0; y < dh; ++y) {
			const uint8_t* rowA = &src[static_cast<size_t>(std::min(y * 2u, h - 1u)) * w * 4u];
			const uint8_t* rowB = &src[static_cast<size_t>(std::min(y * 2u + 1u, h - 1u)) * w * 4u];
			for (uint32_t x = 0; x < dw; ++x) {
				const size_t xa = std::min(x * 2u, w - 1u) * 4u;
				const size_t xb = std::min(x * 2u + 1u, w - 1u) * 4u;
				for (uint32_t c = 0; c < 4u; ++c)
					dst[(static_cast<size_t>(y) * dw + x) * 4u + c] = static_cast<uint8_t>((rowA[xa + c] + rowA[xb + c] + rowB[xa + c] + rowB[xb + c] + 2) / 4);
			}
		}
		blocks.resize(squish::GetStorageRequirements(dw, dh, flags));
		squish::CompressImage(dst.data(), dw, dh, blocks.data(), flags | squish::kColourRangeFit);
		if (!tc.QueueCompressedMipUpload(ctx, t.bindlessSlot, level, dw, dh, blocks.data(), static_cast<uint32_t>(blocks.size())))
			tc.UploadCompressedMip(ctx, t.bindlessSlot, level, dw, dh, blocks.data(), static_cast<uint32_t>(blocks.size()));
		src.swap(dst);
		w = dw;
		h = dh;
	}
	gS.compressedBaseId = 0;
	gS.compressedBase = {};
	t.hasMipmaps = true;
	tc.UpdateSamplerForSlot(ctx, t.bindlessSlot, t.clampEdge, t.nearest, t.wantMipFilter);
}

static void APIENTRY shim_glGenerateMipmap(GLenum target)
{
	if (!gS.renderer) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	auto it = gS.textures.find(id);
	if (it == gS.textures.end()) return;
	if (it->second.isCompressed) {
		if (target == GL_TEXTURE_2D && it->second.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT)
			GenerateCompressedMipmaps(id, it->second);
		return;
	}
	auto& ctx = gS.renderer->GetContext();
	auto& tc = gS.renderer->GetTextureCache();
	auto& ov = gS.renderer->GetOverlayRenderer();
	auto queueSlotMips = [&](uint32_t slot) {
		if (slot >= tc.slots.size() || !tc.slots[slot].inUse || tc.slots[slot].image.image == VK_NULL_HANDLE)
			return;
		const VkImageObj& img = tc.slots[slot].image;
		if (img.mipLevels <= 1u)
			return;
		if (img.format != VK_FORMAT_R8G8B8A8_UNORM && img.format != VK_FORMAT_B8G8R8A8_UNORM
		 && img.format != VK_FORMAT_R8_UNORM && img.format != VK_FORMAT_R8G8_UNORM
		 && img.format != VK_FORMAT_A2B10G10R10_UNORM_PACK32)
			return;
		if (ov.HasOffscreenWorkForImage(img.image)) {
			ov.QueueMipGen(img.image, img.extent, img.mipLevels);
		} else {
			tc.QueueMipGen(slot);
		}
		it->second.hasMipmaps = true;
		// Enable mipmapped sampler (glGenerateMipmap guarantees full mip chain exists)
		tc.UpdateSamplerForSlot(ctx, slot, it->second.clampEdge, it->second.nearest, true);
	};
	if (target == GL_TEXTURE_2D_ARRAY) {
		for (uint32_t ls : it->second.layerSlots)
			queueSlotMips(ls);
	} else {
		queueSlotMips(it->second.bindlessSlot);
	}
}

static void APIENTRY shim_glTexParameteri(GLenum target, GLenum pname, GLint param)
{
	if (!gS.renderer) return;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	auto it = gS.textures.find(id);
	if (it == gS.textures.end()) return;

	bool changed = false;
	if (pname == GL_TEXTURE_WRAP_S || pname == GL_TEXTURE_WRAP_T) {
		const VkTextureCache::WrapMode wrap = (param == GL_REPEAT) ? VkTextureCache::WRAP_REPEAT
			: ((param == GL_MIRRORED_REPEAT) ? VkTextureCache::WRAP_MIRROR : VkTextureCache::WRAP_CLAMP);
		(pname == GL_TEXTURE_WRAP_S ? it->second.wrapS : it->second.wrapT) = wrap;
		it->second.clampEdge = (it->second.wrapS == VkTextureCache::WRAP_CLAMP);
		ApplyTextureSampling(it->second);
	} else if (pname == GL_TEXTURE_MAX_ANISOTROPY_EXT) {
		it->second.anisotropy = static_cast<float>(param);
		ApplyTextureSampling(it->second);
	} else if (pname == GL_TEXTURE_MAG_FILTER) {
		const bool near = (param == GL_NEAREST);
		if (it->second.nearest != near) { it->second.nearest = near; changed = true; }
	} else if (pname == GL_TEXTURE_MIN_FILTER) {
		// Samplers carry a single filter, which follows GL_TEXTURE_MAG_FILTER: $normals and $heightmap ask for
		// MAG=LINEAR with MIN=NEAREST, and look blocky up close if the MIN filter overrides that
		const bool mip = (param == GL_LINEAR_MIPMAP_LINEAR || param == GL_LINEAR_MIPMAP_NEAREST
			|| param == GL_NEAREST_MIPMAP_LINEAR || param == GL_NEAREST_MIPMAP_NEAREST);
		if (it->second.wantMipFilter != mip) { it->second.wantMipFilter = mip; changed = true; }
	} else if (pname == GL_TEXTURE_MAX_LEVEL) {
		it->second.maxLevel = std::max<int32_t>(0, param);
		if (param == 0 && it->second.wantMipFilter) {
			it->second.wantMipFilter = false;
			changed = true;
		}
	} else if (pname == GL_TEXTURE_SWIZZLE_R || pname == GL_TEXTURE_SWIZZLE_G
		|| pname == GL_TEXTURE_SWIZZLE_B || pname == GL_TEXTURE_SWIZZLE_A) {
		const int idx = static_cast<int>(pname - GL_TEXTURE_SWIZZLE_R);
		it->second.swizzle[idx] = static_cast<GLenum>(param);
		UpdateCustomSwizzleFlag(it->second);
	}
	if (changed) {
		const bool useMips = it->second.hasMipmaps && it->second.wantMipFilter;
		if (it->second.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT) {
			gS.renderer->GetTextureCache().UpdateSamplerForSlot(
				gS.renderer->GetContext(), it->second.bindlessSlot, it->second.clampEdge, it->second.nearest, useMips
			);
		}
		for (uint32_t layerSlot : it->second.layerSlots) {
			if (layerSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT && layerSlot != it->second.bindlessSlot) {
				gS.renderer->GetTextureCache().UpdateSamplerForSlot(
					gS.renderer->GetContext(), layerSlot, it->second.clampEdge, it->second.nearest, useMips
				);
			}
		}
	}
}

static void APIENTRY shim_glTexParameterf(GLenum target, GLenum pname, GLfloat param)
{
	shim_glTexParameteri(target, pname, static_cast<GLint>(param));
}

static void APIENTRY shim_glTexParameteriv(GLenum target, GLenum pname, const GLint* params)
{
	if (!gS.renderer || !params) return;
	if (pname == GL_TEXTURE_SWIZZLE_RGBA) {
		const GLuint id = GetBoundTexForTarget(target);
		if (id == 0) return;
		auto it = gS.textures.find(id);
		if (it == gS.textures.end()) return;
		for (int c = 0; c < 4; ++c)
			it->second.swizzle[c] = static_cast<GLenum>(params[c]);
		UpdateCustomSwizzleFlag(it->second);
		return;
	}
	shim_glTexParameteri(target, pname, params[0]);
}

static void APIENTRY shim_glGetTexLevelParameteriv(GLenum target, GLint level, GLenum pname, GLint* params)
{
	if (!params) return;
	*params = 0;
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) return;
	auto it = gS.textures.find(id);
	if (it == gS.textures.end()) return;
	if (level < 0 || static_cast<uint32_t>(level) >= it->second.mipLevels) return;
	switch (pname) {
		case GL_TEXTURE_WIDTH:           *params = static_cast<GLint>(std::max(1u, it->second.width >> level)); break;
		case GL_TEXTURE_HEIGHT:          *params = static_cast<GLint>(std::max(1u, it->second.height >> level)); break;
		case GL_TEXTURE_DEPTH:           *params = static_cast<GLint>(it->second.layers); break;
		case GL_TEXTURE_INTERNAL_FORMAT: *params = it->second.glInternalFmt; break;
		case GL_TEXTURE_COMPRESSED:      *params = it->second.isCompressed ? GL_TRUE : GL_FALSE; break;
		default: break;
	}
}

// === Buffers & VAOs ===
static GLuint& GetBoundBufferSlot(GLenum target)
{
	switch (target) {
		case GL_ELEMENT_ARRAY_BUFFER: return gS.ActiveVao().eboId;
		case GL_PIXEL_PACK_BUFFER:    return gS.boundPixelPackBuf;
		case GL_PIXEL_UNPACK_BUFFER:  return gS.boundPixelUnpackBuf;
		case GL_UNIFORM_BUFFER:       return gS.boundUniformBuf;
		case GL_SHADER_STORAGE_BUFFER:return gS.boundShaderStorageBuf;
		case GL_COPY_READ_BUFFER:     return gS.boundCopyReadBuf;
		case GL_COPY_WRITE_BUFFER:    return gS.boundCopyWriteBuf;
		case GL_DRAW_INDIRECT_BUFFER: return gS.boundDrawIndirectBuf;
		case GL_ARRAY_BUFFER:
		default:                      return gS.boundArrayBuf;
	}
}

static void APIENTRY shim_glGenBuffers(GLsizei n, GLuint* buffers)
{
	if (!buffers || n <= 0) return;
	for (GLsizei i = 0; i < n; ++i) {
		GLuint id = 0;
		if (!gS.freeBufIds.empty()) {
			id = gS.freeBufIds.back();
			gS.freeBufIds.pop_back();
		} else {
			id = gS.nextBufId++;
		}
		gS.buffers.emplace(id, ShimBuffer{});
		buffers[i] = id;
	}
}

static void APIENTRY shim_glDeleteBuffers(GLsizei n, const GLuint* buffers)
{
	if (!buffers || n <= 0) return;
	for (GLsizei i = 0; i < n; ++i) {
		const GLuint id = buffers[i];
		if (id == 0) continue;
		if (gS.renderer) gS.renderer->GetGL4Runtime().NotifyBufferDeleted(id);
		const bool existed = (gS.buffers.find(id) != gS.buffers.end());
		gS.buffers.erase(id);
		if (existed) gS.freeBufIds.push_back(id);
		if (gS.boundArrayBuf == id) gS.boundArrayBuf = 0;
		if (gS.defaultVao.eboId == id) gS.defaultVao.eboId = 0;
		if (gS.boundPixelPackBuf == id) gS.boundPixelPackBuf = 0;
		if (gS.boundPixelUnpackBuf == id) gS.boundPixelUnpackBuf = 0;
		if (gS.boundUniformBuf == id) gS.boundUniformBuf = 0;
		if (gS.boundShaderStorageBuf == id) gS.boundShaderStorageBuf = 0;
		if (gS.boundCopyReadBuf == id) gS.boundCopyReadBuf = 0;
		if (gS.boundCopyWriteBuf == id) gS.boundCopyWriteBuf = 0;
		if (gS.boundDrawIndirectBuf == id) gS.boundDrawIndirectBuf = 0;
		for (auto& ub : gS.uboBindings) if (ub.bufId == id) ub = {};
		for (auto& sb : gS.ssboBindings) if (sb.bufId == id) sb = {};
	}
}

static GLboolean APIENTRY shim_glIsBuffer(GLuint id)
{
	return (id != 0 && gS.buffers.find(id) != gS.buffers.end()) ? GL_TRUE : GL_FALSE;
}

static void APIENTRY shim_glBindBuffer(GLenum target, GLuint buffer)
{
	if (buffer != 0 && gS.buffers.find(buffer) == gS.buffers.end()) {
		ShimBuffer b{};
		b.target = target;
		gS.buffers.emplace(buffer, std::move(b));
	}
	GetBoundBufferSlot(target) = buffer;
}

static void APIENTRY shim_glBindBufferRange(GLenum target, GLuint index, GLuint buffer, GLintptr offset, GLsizeiptr size)
{
	shim_glBindBuffer(target, buffer);
	if (target == GL_UNIFORM_BUFFER && index < gS.uboBindings.size()) {
		gS.uboBindings[index] = { buffer, offset, size };
	} else if (target == GL_SHADER_STORAGE_BUFFER && index < gS.ssboBindings.size()) {
		gS.ssboBindings[index] = { buffer, offset, size };
	}
}

static void APIENTRY shim_glBindBufferBase(GLenum target, GLuint index, GLuint buffer)
{
	shim_glBindBufferRange(target, index, buffer, 0, 0);
}

// Versions count up across all buffers, so an id that is used again never repeats one
static void MarkBufferWritten(ShimBuffer& b, size_t offset, size_t size)
{
	static uint64_t lastVersion = 1;
	b.version = ++lastVersion;
	if (b.data.size() < VkGL4BufferRef::LARGE_SIZE) {
		b.chunkVersions.clear();
		return;
	}
	constexpr size_t CHUNK = VkGL4BufferRef::CHUNK_SIZE;
	b.chunkVersions.resize((b.data.size() + CHUNK - 1u) / CHUNK, b.version);
	const size_t end = std::min((offset + size + CHUNK - 1u) / CHUNK, b.chunkVersions.size());
	for (size_t c = offset / CHUNK; c < end; ++c)
		b.chunkVersions[c] = b.version;
}

static void GrowBuffer(ShimBuffer& b, size_t size)
{
	const size_t oldSize = b.data.size();
	if (size <= oldSize)
		return;
	b.data.resize(size);
	MarkBufferWritten(b, oldSize, size - oldSize);
}

static void APIENTRY shim_glBufferData(GLenum target, GLsizeiptr size, const void* data, GLenum /*usage*/)
{
	const GLuint id = GetBoundBufferSlot(target);
	if (id == 0 || size < 0) return;
	ShimBuffer& b = gS.buffers[id];
	b.target = target;
	b.data.resize(static_cast<size_t>(size));
	if (data != nullptr && size > 0) {
		std::memcpy(b.data.data(), data, static_cast<size_t>(size));
	}
	MarkBufferWritten(b, 0u, b.data.size());
}

static void APIENTRY shim_glBufferStorage(GLenum target, GLsizeiptr size, const void* data, GLbitfield /*flags*/)
{
	shim_glBufferData(target, size, data, GL_DYNAMIC_DRAW);
}

static void APIENTRY shim_glBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, const void* data)
{
	const GLuint id = GetBoundBufferSlot(target);
	if (id == 0 || data == nullptr || offset < 0 || size <= 0) return;
	auto it = gS.buffers.find(id);
	if (it == gS.buffers.end()) return;
	ShimBuffer& b = it->second;
	const size_t end = static_cast<size_t>(offset + size);
	GrowBuffer(b, end);
	if (b.chunkVersions.empty()) {
		std::memcpy(b.data.data() + offset, data, static_cast<size_t>(size));
		MarkBufferWritten(b, static_cast<size_t>(offset), static_cast<size_t>(size));
		return;
	}
	// The engine rewrites the data of all units and features every frame, most of it with the same values
	for (size_t begin = static_cast<size_t>(offset); begin < end; ) {
		const size_t len = std::min(end, (begin / VkGL4BufferRef::CHUNK_SIZE + 1u) * VkGL4BufferRef::CHUNK_SIZE) - begin;
		const uint8_t* src = static_cast<const uint8_t*>(data) + (begin - static_cast<size_t>(offset));
		if (std::memcmp(b.data.data() + begin, src, len) != 0) {
			std::memcpy(b.data.data() + begin, src, len);
			MarkBufferWritten(b, begin, len);
		}
		begin += len;
	}
}

static void APIENTRY shim_glClearBufferData(
	GLenum target, GLenum /*internalformat*/, GLenum format, GLenum type, const void* data
)
{
	const GLuint id = GetBoundBufferSlot(target);
	if (id == 0) return;
	auto it = gS.buffers.find(id);
	if (it == gS.buffers.end()) return;
	auto& buf = it->second.data;
	if (buf.empty()) {
		MarkBufferWritten(it->second, 0u, buf.size());
		return;
	}
	if (data == nullptr) {
		std::memset(buf.data(), 0, buf.size());
		MarkBufferWritten(it->second, 0u, buf.size());
		return;
	}
	size_t comps = 1u;
	switch (format) {
		case GL_RGBA: case GL_RGBA_INTEGER: case GL_BGRA: case GL_BGRA_INTEGER: comps = 4u; break;
		case GL_RGB:  case GL_RGB_INTEGER:  case GL_BGR:  case GL_BGR_INTEGER:  comps = 3u; break;
		case GL_RG:   case GL_RG_INTEGER:                                       comps = 2u; break;
		default:                                                                comps = 1u; break;
	}
	size_t elemSize = 4u;
	switch (type) {
		case GL_BYTE: case GL_UNSIGNED_BYTE:                         elemSize = 1u; break;
		case GL_SHORT: case GL_UNSIGNED_SHORT: case GL_HALF_FLOAT:   elemSize = 2u; break;
		case GL_DOUBLE:                                              elemSize = 8u; break;
		default:                                                     elemSize = 4u; break;
	}
	const size_t stride = comps * elemSize;
	if (stride == 1u) {
		std::memset(buf.data(), *static_cast<const uint8_t*>(data), buf.size());
	} else {
		for (size_t off = 0; off < buf.size(); off += stride) {
			const size_t n = std::min(stride, buf.size() - off);
			std::memcpy(buf.data() + off, data, n);
		}
	}
	MarkBufferWritten(it->second, 0u, buf.size());
}

static void APIENTRY shim_glCopyBufferSubData(GLenum readTarget, GLenum writeTarget, GLintptr readOffset, GLintptr writeOffset, GLsizeiptr size)
{
	if (readOffset < 0 || writeOffset < 0 || size <= 0) return;
	const GLuint srcId = GetBoundBufferSlot(readTarget);
	const GLuint dstId = GetBoundBufferSlot(writeTarget);
	if (srcId == 0 || dstId == 0) return;
	auto sit = gS.buffers.find(srcId);
	auto dit = gS.buffers.find(dstId);
	if (sit == gS.buffers.end() || dit == gS.buffers.end()) return;
	if (static_cast<size_t>(readOffset) >= sit->second.data.size()) return;
	const size_t avail = std::min<size_t>(static_cast<size_t>(size), sit->second.data.size() - static_cast<size_t>(readOffset));
	GrowBuffer(dit->second, static_cast<size_t>(writeOffset) + avail);
	std::memmove(dit->second.data.data() + writeOffset, sit->second.data.data() + readOffset, avail);
	MarkBufferWritten(dit->second, static_cast<size_t>(writeOffset), avail);
}

static void APIENTRY shim_glGetBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, void* data)
{
	const GLuint id = GetBoundBufferSlot(target);
	if (id == 0 || data == nullptr || offset < 0 || size <= 0) return;
	auto it = gS.buffers.find(id);
	if (it == gS.buffers.end()) return;
	if (static_cast<size_t>(offset) >= it->second.data.size()) return;
	const size_t avail = std::min<size_t>(static_cast<size_t>(size), it->second.data.size() - static_cast<size_t>(offset));
	std::memcpy(data, it->second.data.data() + offset, avail);
}

static void* APIENTRY shim_glMapBufferRange(GLenum target, GLintptr offset, GLsizeiptr length, GLbitfield /*access*/)
{
	const GLuint id = GetBoundBufferSlot(target);
	if (id == 0 || offset < 0 || length < 0) return nullptr;
	auto it = gS.buffers.find(id);
	if (it == gS.buffers.end()) return nullptr;
	GrowBuffer(it->second, static_cast<size_t>(offset + length));
	it->second.mapped = true;
	it->second.mappedOffset = static_cast<size_t>(offset);
	it->second.mappedSize = static_cast<size_t>(length);
	MarkBufferWritten(it->second, it->second.mappedOffset, it->second.mappedSize);
	return it->second.data.empty() ? nullptr : (it->second.data.data() + offset);
}

static void* APIENTRY shim_glMapBuffer(GLenum target, GLenum /*access*/)
{
	const GLuint id = GetBoundBufferSlot(target);
	if (id == 0) return nullptr;
	auto it = gS.buffers.find(id);
	if (it == gS.buffers.end()) return nullptr;
	it->second.mapped = true;
	it->second.mappedOffset = 0u;
	it->second.mappedSize = it->second.data.size();
	MarkBufferWritten(it->second, 0u, it->second.mappedSize);
	return it->second.data.empty() ? nullptr : it->second.data.data();
}

static void APIENTRY shim_glFlushMappedBufferRange(GLenum target, GLintptr /*offset*/, GLsizeiptr /*length*/)
{
	const GLuint id = GetBoundBufferSlot(target);
	if (id != 0) {
		auto it = gS.buffers.find(id);
		if (it != gS.buffers.end()) MarkBufferWritten(it->second, it->second.mappedOffset, it->second.mappedSize);
	}
}

static GLboolean APIENTRY shim_glUnmapBuffer(GLenum target)
{
	const GLuint id = GetBoundBufferSlot(target);
	if (id != 0) {
		auto it = gS.buffers.find(id);
		if (it != gS.buffers.end()) {
			it->second.mapped = false;
			MarkBufferWritten(it->second, it->second.mappedOffset, it->second.mappedSize);
		}
	}
	return GL_TRUE;
}

static void APIENTRY shim_glGetBufferParameteriv(GLenum target, GLenum pname, GLint* params)
{
	if (!params) return;
	*params = 0;
	const GLuint id = GetBoundBufferSlot(target);
	if (id == 0) return;
	auto it = gS.buffers.find(id);
	if (it == gS.buffers.end()) return;
	if (pname == GL_BUFFER_SIZE) *params = static_cast<GLint>(it->second.data.size());
	else if (pname == GL_BUFFER_MAPPED) *params = it->second.mapped ? GL_TRUE : GL_FALSE;
}

static void APIENTRY shim_glGenVertexArrays(GLsizei n, GLuint* arrays)
{
	if (!arrays || n <= 0) return;
	for (GLsizei i = 0; i < n; ++i) {
		GLuint id = 0;
		if (!gS.freeVaoIds.empty()) {
			id = gS.freeVaoIds.back();
			gS.freeVaoIds.pop_back();
		} else {
			id = gS.nextVaoId++;
		}
		gS.vaos.emplace(id, ShimVAO{});
		arrays[i] = id;
	}
}

static void APIENTRY shim_glDeleteVertexArrays(GLsizei n, const GLuint* arrays)
{
	if (!arrays || n <= 0) return;
	for (GLsizei i = 0; i < n; ++i) {
		if (arrays[i] == 0) continue;
		const bool existed = (gS.vaos.find(arrays[i]) != gS.vaos.end());
		gS.vaos.erase(arrays[i]);
		if (existed) gS.freeVaoIds.push_back(arrays[i]);
		if (gS.boundVao == arrays[i]) gS.boundVao = 0;
	}
}

static void APIENTRY shim_glBindVertexArray(GLuint array)
{
	if (array != 0 && gS.vaos.find(array) == gS.vaos.end())
		gS.vaos.emplace(array, ShimVAO{});
	gS.boundVao = array;
}

static void APIENTRY shim_glEnableVertexAttribArray(GLuint index)
{
	if (index < 16u) gS.ActiveVao().attribs[index].enabled = true;
}

static void APIENTRY shim_glDisableVertexAttribArray(GLuint index)
{
	if (index < 16u) gS.ActiveVao().attribs[index].enabled = false;
}

static void APIENTRY shim_glVertexAttribPointer(GLuint index, GLint size, GLenum type, GLboolean normalized, GLsizei stride, const void* pointer)
{
	if (index >= 16u) return;
	AttribDesc& ad = gS.ActiveVao().attribs[index];
	ad.size = size;
	ad.type = type;
	ad.normalized = normalized;
	ad.stride = stride;
	ad.offset = reinterpret_cast<uintptr_t>(pointer);
	ad.vboId = gS.boundArrayBuf;
	ad.isInteger = false;
}

static void APIENTRY shim_glVertexAttribIPointer(GLuint index, GLint size, GLenum type, GLsizei stride, const void* pointer)
{
	if (index >= 16u) return;
	AttribDesc& ad = gS.ActiveVao().attribs[index];
	ad.size = size;
	ad.type = type;
	ad.normalized = GL_FALSE;
	ad.stride = stride;
	ad.offset = reinterpret_cast<uintptr_t>(pointer);
	ad.vboId = gS.boundArrayBuf;
	ad.isInteger = true;
}

static void APIENTRY shim_glVertexAttribDivisor(GLuint index, GLuint divisor)
{
	if (index >= 16u) return;
	gS.ActiveVao().attribs[index].divisor = divisor;
}

static void APIENTRY shim_glEnableClientState(GLenum array)
{
	if (array == GL_VERTEX_ARRAY) gS.clientVertEnabled = true;
	else if (array == GL_TEXTURE_COORD_ARRAY) gS.clientTexEnabled = true;
	else if (array == GL_COLOR_ARRAY) gS.clientColEnabled = true;
}

static void APIENTRY shim_glDisableClientState(GLenum array)
{
	if (array == GL_VERTEX_ARRAY) gS.clientVertEnabled = false;
	else if (array == GL_TEXTURE_COORD_ARRAY) gS.clientTexEnabled = false;
	else if (array == GL_COLOR_ARRAY) gS.clientColEnabled = false;
}

static void APIENTRY shim_glVertexPointer(GLint size, GLenum type, GLsizei stride, const void* pointer)
{
	gS.clientVert = { true, size, type, GL_FALSE, stride, reinterpret_cast<uintptr_t>(pointer), gS.boundArrayBuf };
}

static void APIENTRY shim_glTexCoordPointer(GLint size, GLenum type, GLsizei stride, const void* pointer)
{
	gS.clientTex = { true, size, type, GL_FALSE, stride, reinterpret_cast<uintptr_t>(pointer), gS.boundArrayBuf };
}

static void APIENTRY shim_glColorPointer(GLint size, GLenum type, GLsizei stride, const void* pointer)
{
	gS.clientCol = { true, size, type, static_cast<GLboolean>((type == GL_UNSIGNED_BYTE) ? GL_TRUE : GL_FALSE), stride, reinterpret_cast<uintptr_t>(pointer), gS.boundArrayBuf };
}

// === Native Vulkan GL4 Draw Dispatch Helper ===
static uint8_t EncodeGLVertexFormat(GLint size, GLenum type, GLboolean normalized, bool isInteger)
{
	const int s = std::clamp(size, 1, 4);
	switch (type) {
		case GL_FLOAT:
			return static_cast<uint8_t>(s - 1); // 0..3
		case GL_INT:
			return static_cast<uint8_t>(4 + (s - 1)); // 4..7
		case GL_UNSIGNED_INT:
			return static_cast<uint8_t>(8 + (s - 1)); // 8..11
		case GL_HALF_FLOAT:
			if (s == 1) return 12;
			if (s == 2) return 13;
			return 14;
		case GL_UNSIGNED_BYTE:
			if (isInteger || !normalized) return (s == 1) ? 18 : ((s == 2) ? 19 : 20);
			return (s == 1) ? 15 : ((s == 2) ? 16 : 17);
		case GL_BYTE:
			if (isInteger || !normalized) return (s == 1) ? 24 : ((s == 2) ? 25 : 26);
			return (s == 1) ? 21 : ((s == 2) ? 22 : 23);
		case GL_UNSIGNED_SHORT:
			if (isInteger || !normalized) return (s == 1) ? 30 : ((s == 2) ? 31 : 32);
			return (s == 1) ? 27 : ((s == 2) ? 28 : 29);
		case GL_SHORT:
			if (isInteger || !normalized) return (s == 1) ? 36 : ((s == 2) ? 37 : 38);
			return (s == 1) ? 33 : ((s == 2) ? 34 : 35);
		default:
			return 3; // R32G32B32A32_SFLOAT
	}
}

static uint32_t GLTypeByteSize(GLenum type)
{
	switch (type) {
		case GL_BYTE:
		case GL_UNSIGNED_BYTE:  return 1u;
		case GL_SHORT:
		case GL_UNSIGNED_SHORT:
		case GL_HALF_FLOAT:     return 2u;
		default:                return 4u;
	}
}

static VkGL4BufferRef MakeGL4BufRef(GLuint glBufId, GLintptr rangeOff = 0, GLsizeiptr rangeSz = 0)
{
	VkGL4BufferRef ref{};
	if (glBufId == 0) return ref;
	auto it = gS.buffers.find(glBufId);
	if (it == gS.buffers.end() || it->second.data.empty()) return ref;
	// Bypass frame-dedup cache if buffer is persistently/currently mapped so live CPU writes are always captured
	ref.glBufId = it->second.mapped ? 0u : glBufId;
	ref.version = it->second.version;
	ref.chunkVersions = it->second.chunkVersions.empty() ? nullptr : it->second.chunkVersions.data();
	ref.cpuData = it->second.data.data();
	ref.cpuSize = static_cast<uint32_t>(it->second.data.size());
	ref.rangeOffset = static_cast<uint32_t>(std::max<GLintptr>(0, rangeOff));
	ref.rangeSize = static_cast<uint32_t>(std::max<GLsizeiptr>(0, rangeSz));
	return ref;
}

static constexpr GLint WIDGET_LIGHT_UNIFORM_LOC = 40;
static constexpr std::array<std::string_view, 4> WIDGET_LIGHT_UNIFORMS = { "pointbeamcone", "attachedtounitID", "radiusMultiplier", "intensityMultiplier" };

static void QueueWidgetLights(const ShimProgramObj& prog, uint32_t count, uint32_t first)
{
	const AttribDesc& ad = gS.ActiveVao().attribs[3]; // worldposrad, the first of the instance buffer
	const auto it = gS.buffers.find(ad.vboId);
	if (!ad.enabled || it == gS.buffers.end() || ad.stride != sizeof(CVkRenderer::WidgetLight))
		return;
	const std::vector<uint8_t>& data = it->second.data;
	const size_t begin = ad.offset + first * sizeof(CVkRenderer::WidgetLight);
	if (begin >= data.size())
		return;

	CVkRenderer::WidgetLightGroup group;
	group.shape = static_cast<CVkRenderer::WidgetLightShape>(std::clamp(static_cast<int>(prog.widgetLightUniforms[0] + 0.5f), 0, 2));
	group.onUnits = prog.widgetLightUniforms[1] > 0.5f;
	group.radiusScale = prog.widgetLightUniforms[2];
	group.intensityScale = prog.widgetLightUniforms[3];
	group.count = std::min(count, static_cast<uint32_t>((data.size() - begin) / sizeof(CVkRenderer::WidgetLight)));
	if (group.count > 0u)
		gS.renderer->QueueWidgetLights(group, reinterpret_cast<const CVkRenderer::WidgetLight*>(data.data() + begin));
}

static void QueueFire(ShimProgramObj& prog, uint32_t count, uint32_t first)
{
	if (prog.fireDrawFrame == globalRendering->drawFrame || !gS.renderer->WillPathTraceQuality())
		return;
	const AttribDesc& ad = gS.ActiveVao().attribs[1]; // worldPos, the first of the instance buffer
	const auto it = gS.buffers.find(ad.vboId);
	if (!ad.enabled || it == gS.buffers.end() || ad.stride != sizeof(CVkRenderer::FireParticle))
		return;
	const std::vector<uint8_t>& data = it->second.data;
	const size_t begin = ad.offset + first * sizeof(CVkRenderer::FireParticle);
	if (begin >= data.size())
		return;
	prog.fireDrawFrame = globalRendering->drawFrame; // one of them draws its particles twice
	const uint32_t numParticles = std::min(count, static_cast<uint32_t>((data.size() - begin) / sizeof(CVkRenderer::FireParticle)));
	gS.renderer->QueueFire(prog.fireType, reinterpret_cast<const CVkRenderer::FireParticle*>(data.data() + begin), numParticles);
}

static bool TryEmitGL4Draw(
	GLenum mode,
	bool indexed,
	GLenum indexType,
	uint32_t count,
	uint32_t firstVertexOrByteOffset,
	int32_t baseVertex,
	uint32_t instanceCount,
	uint32_t baseInstance
)
{
	if (!gS.renderer || gS.boundProgram == 0 || count == 0 || instanceCount == 0)
		return false;
	auto pit = gS.programs.find(gS.boundProgram);
	if (pit != gS.programs.end() && pit->second.kind == ShimShaderKind::WidgetLights) {
		QueueWidgetLights(pit->second, instanceCount, baseInstance);
		return true;
	}
	if (pit == gS.programs.end() || pit->second.kind != ShimShaderKind::NativeVkGL4 || !pit->second.linked)
		return false;
	if (pit->second.fireType >= 0.0f)
		QueueFire(pit->second, instanceCount, baseInstance);

	VkGL4DrawInput in{};
	in.progId = gS.boundProgram;
	in.glMode = mode;
	in.indexed = indexed;
	in.indexType = indexType;
	in.count = count;
	in.firstVertexOrIndex = firstVertexOrByteOffset;
	in.vertexOffset = baseVertex;
	in.instanceCount = instanceCount;
	in.firstInstance = baseInstance;

	// Pack active VAO vertex/instance bindings (up to 4 unique (vboId, stride, rate) groups)
	const ShimVAO& vao = gS.ActiveVao();
	GLuint bindVboIds[4]{};
	for (uint32_t loc = 0; loc < 16u; ++loc) {
		const AttribDesc& ad = vao.attribs[loc];
		if (!ad.enabled || ad.vboId == 0) continue;
		const uint16_t effStride = (ad.stride > 0)
			? static_cast<uint16_t>(ad.stride)
			: static_cast<uint16_t>(std::max(1, ad.size) * static_cast<int>(GLTypeByteSize(ad.type)));
		const uint8_t rate = (ad.divisor != 0) ? 1u : 0u;

		int8_t bIdx = -1;
		for (uint8_t b = 0; b < in.numVertBindings; ++b) {
			if (bindVboIds[b] == ad.vboId && in.vertStride[b] == effStride && in.vertRate[b] == rate) {
				bIdx = static_cast<int8_t>(b);
				break;
			}
		}
		if (bIdx < 0) {
			if (in.numVertBindings >= 4u) continue;
			bIdx = static_cast<int8_t>(in.numVertBindings++);
			bindVboIds[bIdx] = ad.vboId;
			in.vertBufs[bIdx] = MakeGL4BufRef(ad.vboId);
			in.vertStride[bIdx] = effStride;
			in.vertRate[bIdx] = rate;
		}
		if (in.numVertAttribs < 16u) {
			VkGL4VertexAttrKey& ak = in.vertAttribs[in.numVertAttribs++];
			ak.location = static_cast<uint8_t>(loc);
			ak.binding = static_cast<uint8_t>(bIdx);
			ak.vkFormatIdx = EncodeGLVertexFormat(ad.size, ad.type, ad.normalized, ad.isInteger);
			ak.offset = static_cast<uint32_t>(ad.offset);
		}
	}

	// Compatibility inputs without a buffer: client arrays take the decoding path, others read OpenGL's current value
	float currentAttribs[12];
	const uint32_t compatInputs = gS.renderer->GetGL4Runtime().GetCompatInputs(gS.boundProgram);
	if (compatInputs != 0u) {
		if (in.numVertAttribs == 0u && gS.clientVertEnabled)
			return false;
		const float values[3][4] = {
			{ gS.curColor[0], gS.curColor[1], gS.curColor[2], gS.curColor[3] },
			{ gS.curTexCoord[0], gS.curTexCoord[1], 0.0f, 1.0f },
			{ gS.curTexCoord1[0], gS.curTexCoord1[1], 0.0f, 1.0f },
		};
		static constexpr uint32_t locs[3] = { VkGL4Runtime::COMPAT_LOC_COLOR, VkGL4Runtime::COMPAT_LOC_TEXCOORD0, VkGL4Runtime::COMPAT_LOC_TEXCOORD1 };
		std::memcpy(currentAttribs, values, sizeof(currentAttribs));
		int8_t constBinding = -1;
		for (uint32_t i = 0; i < 3u; ++i) {
			if ((compatInputs & (1u << locs[i])) == 0u || (vao.attribs[locs[i]].enabled && vao.attribs[locs[i]].vboId != 0))
				continue;
			if (constBinding < 0) {
				if (in.numVertBindings >= 4u) break;
				constBinding = static_cast<int8_t>(in.numVertBindings++);
				in.vertBufs[constBinding].cpuData = currentAttribs;
				in.vertBufs[constBinding].cpuSize = sizeof(currentAttribs);
				in.vertStride[constBinding] = 0u; // every vertex reads the same data
			}
			if (in.numVertAttribs >= 16u) break;
			VkGL4VertexAttrKey& ak = in.vertAttribs[in.numVertAttribs++];
			ak.location = static_cast<uint8_t>(locs[i]);
			ak.binding = static_cast<uint8_t>(constBinding);
			ak.vkFormatIdx = 3u; // VK_FORMAT_R32G32B32A32_SFLOAT
			ak.offset = i * 16u;
		}
	}

	if (indexed) {
		if (vao.eboId == 0) return true;
		in.indexBuf = MakeGL4BufRef(vao.eboId);
		if (in.indexBuf.cpuData == nullptr) return true;
	}

	return DispatchGL4Draw(in);
}

// GL texture behind $map_gbuffer_zvaltex, 0 without a map
static GLuint GetMapGBufferDepthTexId()
{
	CBaseGroundDrawer* groundDrawer = (readMap != nullptr) ? readMap->GetGroundDrawer() : nullptr;
	const GL::GeometryBuffer* geomBuffer = (groundDrawer != nullptr) ? groundDrawer->GetGeometryBuffer() : nullptr;
	return (geomBuffer != nullptr) ? geomBuffer->GetBufferTexture(GL::GeometryBuffer::ATTACHMENT_ZVALTEX) : 0u;
}

// Same for $model_gbuffer_zvaltex
static GLuint GetModelGBufferDepthTexId()
{
	const GL::GeometryBuffer* geomBuffer = CModelDrawerConcept::GetGeometryBuffer();
	return (geomBuffer != nullptr) ? geomBuffer->GetBufferTexture(GL::GeometryBuffer::ATTACHMENT_ZVALTEX) : 0u;
}

// Points the textures behind $map_gbuffer_* and $model_gbuffer_* at the images the renderer fills instead
static void AliasGBufferTextures()
{
	CBaseGroundDrawer* groundDrawer = (readMap != nullptr) ? readMap->GetGroundDrawer() : nullptr;
	const GL::GeometryBuffer* geomBuffers[2] = {
		(groundDrawer != nullptr) ? groundDrawer->GetGeometryBuffer() : nullptr,
		CModelDrawerConcept::GetGeometryBuffer(),
	};
	static constexpr std::pair<uint32_t, uint32_t> outputs[] = {
		{ GL::GeometryBuffer::ATTACHMENT_NORMTEX, CVkRenderer::WIDGET_GBUFFER_NORM },
		{ GL::GeometryBuffer::ATTACHMENT_DIFFTEX, CVkRenderer::WIDGET_GBUFFER_DIFF },
		{ GL::GeometryBuffer::ATTACHMENT_EMITTEX, CVkRenderer::WIDGET_GBUFFER_EMIT },
		{ GL::GeometryBuffer::ATTACHMENT_MISCTEX, CVkRenderer::WIDGET_GBUFFER_MISC },
	};
	for (const GL::GeometryBuffer* geomBuffer : geomBuffers) {
		for (const auto& [attachment, output] : outputs) {
			const GLuint id = (geomBuffer != nullptr) ? geomBuffer->GetBufferTexture(attachment) : 0u;
			const uint32_t slot = gS.renderer->GetWidgetGbufferSlot(output);
			const auto it = (id != 0u && slot != 0u) ? gS.textures.find(id) : gS.textures.end();
			if (it == gS.textures.end() || (it->second.gbufferOutput >= 0 && it->second.bindlessSlot == slot))
				continue;
			ShimTexture& tex = it->second;
			if (tex.gbufferOutput < 0) {
				DestroyTextureSubViews(tex);
				if (tex.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT)
					gS.renderer->GetTextureCache().ReleaseSlot(gS.renderer->GetContext(), tex.bindlessSlot);
			}
			tex.bindlessSlot = slot;
			tex.gbufferOutput = static_cast<int32_t>(output);
			gS.SetTexFastInfo(id, slot, false);
		}
	}
}

/*
 * DispatchGL4Draw
 *	  Shared tail for both TryEmitGL4Draw (VAO/VBO/EBO draws) and compat
 *	  NativeVkGL4 draws from SubmitPrimitives. Binds UBOs, SSBOs, texture
 *	  slots, depth/shadow snapshot masks, and fixed-function raster state,
 *	  then routes the queued draw to either the active offscreen FBO or
 *	  the main screen pass.
 */
static bool DispatchGL4Draw(VkGL4DrawInput& in)
{
	gS.renderer->GetGL4Runtime().SetCompatState(in.progId,
		gS.matStack[0].back().m, gS.matStack[1].back().m, gS.matStack[2].back().m,
		in.glMode == GL_POINTS && gS.pointSpriteEnabled && gS.pointCoordReplace);
	const auto pit = gS.programs.find(in.progId);
	if (gS.boundDrawFbo == 0 && pit != gS.programs.end() && pit->second.isSharpenFilter)
		gS.renderer->NotifyWidgetSharpening();

	for (uint32_t i = 0; i < 16u; ++i) {
		if (gS.uboBindings[i].bufId != 0)
			in.ubos[i] = MakeGL4BufRef(gS.uboBindings[i].bufId, gS.uboBindings[i].offset, gS.uboBindings[i].size);
		if (gS.ssboBindings[i].bufId != 0)
			in.ssbos[i] = MakeGL4BufRef(gS.ssboBindings[i].bufId, gS.ssboBindings[i].offset, gS.ssboBindings[i].size);
	}

	in.depthCopyView = gS.renderer->GetGL4DepthCopyView();
	in.mapDepthView = gS.renderer->GetGL4MapDepthView();
	in.modelDepthView = gS.renderer->GetGL4ModelDepthView();
	in.shadowMapView = gS.renderer->GetShadowMapView();
	const GLuint mapDepthTexId = GetMapGBufferDepthTexId();
	const GLuint modelDepthTexId = GetModelGBufferDepthTexId();
	const GLuint shadowTexId = shadowHandler.GetShadowTextureID();
	const uint32_t sampledUnits = gS.renderer->GetGL4Runtime().GetSampledUnits(in.progId);
	bool readsGBufferColors = false;
	for (uint32_t u = 0; u < 16u; ++u) {
		if ((sampledUnits & (1u << u)) == 0u) {
			in.texUnitSlots[u] = in.texUnitVolumeSlots[u] = VkTextureCache::FALLBACK_WHITE;
			continue;
		}
		GLuint tid = gS.boundTex2D[u];
		if (tid == 0) tid = gS.boundTexArray[u];
		if (tid == 0) tid = gS.boundTexCube[u];
		uint32_t slot = VkTextureCache::FALLBACK_WHITE;
		if (tid != 0) {
			if (shadowTexId != 0u && tid == shadowTexId) {
				in.shadowUnitMask |= static_cast<uint16_t>(1u << u);
			} else {
				auto tit = gS.textures.find(tid);
				if (tit != gS.textures.end()) {
					if (tit->second.isDepthBufferTex) {
						uint16_t& unitMask = (tid == mapDepthTexId) ? in.mapDepthUnitMask : (tid == modelDepthTexId) ? in.modelDepthUnitMask : in.depthUnitMask;
						unitMask |= static_cast<uint16_t>(1u << u);
					} else {
						slot = tit->second.bindlessSlot;
						readsGBufferColors |= (tit->second.gbufferOutput >= 0);
					}
				}
			}
		}
		in.texUnitSlots[u] = slot;
		in.texUnitVolumeSlots[u] = VkTextureCache::FALLBACK_WHITE;
		if (gS.boundTex3D[u] != 0) {
			const auto vit = gS.textures.find(gS.boundTex3D[u]);
			if (vit != gS.textures.end())
				in.texUnitVolumeSlots[u] = vit->second.bindlessSlot;
		}
	}

	if (readsGBufferColors && gS.boundDrawFbo == 0 && !gS.renderer->HasWidgetGbuffer())
		return true;
	if (in.mapDepthUnitMask != 0u)
		gS.renderer->NotifyMapDepthUse();
	if (in.modelDepthUnitMask != 0u)
		gS.renderer->NotifyModelDepthUse();
	if (in.depthUnitMask != 0u)
		gS.renderer->NotifySceneDepthUse();

	in.blendEnable = gS.blendEnabled;
	in.blendSrcC = gS.blendSrcRgb;
	in.blendDstC = gS.blendDstRgb;
	in.blendSrcA = gS.blendSrcA;
	in.blendDstA = gS.blendDstA;
	in.blendEqC = gS.blendEqRgb;
	in.blendEqA = gS.blendEqA;
	in.colorWriteMask =
		(gS.colorMask[0] ? 1u : 0u) |
		(gS.colorMask[1] ? 2u : 0u) |
		(gS.colorMask[2] ? 4u : 0u) |
		(gS.colorMask[3] ? 8u : 0u);
	in.depthTest = gS.depthTestEnabled;
	in.depthWrite = gS.depthMask;
	in.depthFunc = gS.depthFunc;
	in.stencilTest = gS.stencilEnabled;
	in.stencilFuncFront = gS.stencilFuncFront;
	in.stencilRefFront = gS.stencilRefFront;
	in.stencilReadMaskFront = gS.stencilReadMaskFront;
	in.stencilWriteMaskFront = gS.stencilWriteMaskFront;
	in.stencilFailFront = gS.stencilFailFront;
	in.stencilZFailFront = gS.stencilZFailFront;
	in.stencilZPassFront = gS.stencilZPassFront;
	in.stencilFuncBack = gS.stencilFuncBack;
	in.stencilRefBack = gS.stencilRefBack;
	in.stencilReadMaskBack = gS.stencilReadMaskBack;
	in.stencilWriteMaskBack = gS.stencilWriteMaskBack;
	in.stencilFailBack = gS.stencilFailBack;
	in.stencilZFailBack = gS.stencilZFailBack;
	in.stencilZPassBack = gS.stencilZPassBack;
	in.cullEnable = gS.cullFaceEnabled;
	in.cullFace = gS.cullFace;
	in.frontFace = gS.frontFace;
	in.polygonMode = gS.polygonMode;
	in.polygonOffsetEnable = gS.polygonOffsetEnabled;
	in.polygonOffsetFactor = gS.polygonOffsetFactor;
	in.polygonOffsetUnits = gS.polygonOffsetUnits;
	in.lineWidth = gS.lineWidth;
	in.primitiveRestartEnable = gS.primitiveRestartEnabled;
	in.primitiveRestartIndex = gS.primitiveRestartIndex;

	const uint32_t dispW = std::max(1u, static_cast<uint32_t>(globalRendering ? globalRendering->winSizeX : 1920));
	const uint32_t dispH = std::max(1u, static_cast<uint32_t>(globalRendering ? globalRendering->winSizeY : 1080));
	std::memcpy(in.viewport, gS.viewport, sizeof(in.viewport));
	in.hasViewport = (gS.viewport[0] != 0 || gS.viewport[1] != 0
		|| gS.viewport[2] != static_cast<int>(dispW) || gS.viewport[3] != static_cast<int>(dispH));
	in.scissorEnable = gS.scissorEnabled;
	std::memcpy(in.scissor, gS.scissor, sizeof(in.scissor));

	const int32_t drawIdx = gS.renderer->GetGL4Runtime().QueueDraw(
		gS.renderer->GetContext(), gS.renderer->GetTextureCache(), in
	);
	if (drawIdx < 0)
		return true;

	if (gS.boundDrawFbo != 0) {
		auto fit = gS.fbos.find(gS.boundDrawFbo);
		if (fit != gS.fbos.end() && fit->second.colorTexId != 0) {
			auto tit = gS.textures.find(fit->second.colorTexId);
			if (tit != gS.textures.end()) {
				ShimTexture& dstT = tit->second;
				dstT.isScreenCopyTarget = false;
				const uint32_t mip = static_cast<uint32_t>(std::max(0, fit->second.colorMip));
				const uint32_t lay = static_cast<uint32_t>(std::max(0, fit->second.colorLayer));
				uint32_t dstSlot = dstT.bindlessSlot;
				bool validLayer = true;
				if (dstT.target == GL_TEXTURE_2D_ARRAY) {
					if (lay < dstT.layerSlots.size())
						dstSlot = dstT.layerSlots[lay];
					else
						validLayer = false;
				}
				auto& tc = gS.renderer->GetTextureCache();
				if (validLayer && dstSlot < tc.slots.size() && tc.slots[dstSlot].image.image != VK_NULL_HANDLE) {
					VkImageView subView = GetOrCreateTextureSubView(dstT, mip, lay);
					const VkImageObj& dstImg = tc.slots[dstSlot].image;
					const VkExtent2D mipExt{
						std::max(1u, dstImg.extent.width >> mip),
						std::max(1u, dstImg.extent.height >> mip)
					};
					if (subView != VK_NULL_HANDLE) {
						const bool hasDepth = (fit->second.depthTexId != 0 || fit->second.depthRboId != 0);
						gS.renderer->GetOverlayRenderer().QueueOffscreenGL4Draw(
							dstImg.image, subView, dstImg.format, mipExt, mip, 0u, drawIdx, hasDepth
						);
					}
				}
			}
		}
		return true;
	}

	const bool knownProgram = (pit != gS.programs.end());
	gS.renderer->GetOverlayRenderer().SubmitGL4Draw(drawIdx, knownProgram && pit->second.isGrass, knownProgram && pit->second.isMapExtension);
	return true;
}

// === Draw Calls ===
static void APIENTRY shim_glDrawArrays(GLenum mode, GLint first, GLsizei count)
{
	if (count <= 0) return;
	if (gS.recordingListId == 0 && TryEmitGL4Draw(mode, false, GL_UNSIGNED_INT, static_cast<uint32_t>(count), static_cast<uint32_t>(std::max(0, first)), 0, 1u, 0u))
		return;
	DecodeVertexArray(nullptr, static_cast<uint32_t>(count), static_cast<uint32_t>(std::max(0, first)), 0, gS.decodeVerts);
	if (gS.decodeVerts.empty()) return;
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::DrawPrimitives, mode };
		op.verts = gS.decodeVerts;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	SubmitPrimitives(mode, gS.decodeVerts.data(), static_cast<uint32_t>(gS.decodeVerts.size()));
}

static void APIENTRY shim_glDrawArraysInstancedBaseInstance(GLenum mode, GLint first, GLsizei count, GLsizei instancecount, GLuint baseinstance)
{
	if (count <= 0 || instancecount <= 0) return;
	if (TryEmitGL4Draw(mode, false, GL_UNSIGNED_INT, static_cast<uint32_t>(count), static_cast<uint32_t>(std::max(0, first)), 0, static_cast<uint32_t>(instancecount), baseinstance))
		return;
	shim_glDrawArrays(mode, first, count);
}

static void APIENTRY shim_glDrawArraysInstanced(GLenum mode, GLint first, GLsizei count, GLsizei instancecount)
{
	shim_glDrawArraysInstancedBaseInstance(mode, first, count, instancecount, 0u);
}

static void APIENTRY shim_glDrawElementsBaseVertex(GLenum mode, GLsizei count, GLenum type, const void* indices, GLint basevertex)
{
	if (count <= 0) return;
	if (gS.recordingListId == 0 && gS.ActiveVao().eboId != 0
	 && TryEmitGL4Draw(mode, true, type, static_cast<uint32_t>(count), static_cast<uint32_t>(reinterpret_cast<uintptr_t>(indices)), basevertex, 1u, 0u))
		return;
	const uint8_t* idxBase = nullptr;
	size_t maxIdxBytes = 0;
	const GLuint ebo = gS.ActiveVao().eboId;
	if (ebo != 0) {
		auto it = gS.buffers.find(ebo);
		if (it == gS.buffers.end()) return;
		const uintptr_t off = reinterpret_cast<uintptr_t>(indices);
		if (off >= it->second.data.size()) return;
		idxBase = it->second.data.data() + off;
		maxIdxBytes = it->second.data.size() - off;
	} else {
		idxBase = static_cast<const uint8_t*>(indices);
		if (idxBase == nullptr) return;
		maxIdxBytes = size_t(-1);
	}

	const uint32_t elemSz = (type == GL_UNSIGNED_BYTE) ? 1u : ((type == GL_UNSIGNED_SHORT) ? 2u : 4u);
	const uint32_t safeCount = static_cast<uint32_t>(std::min<size_t>(static_cast<size_t>(count), maxIdxBytes / elemSz));
	if (safeCount == 0) return;

	const uint32_t* idxPtr = nullptr;
	if (type == GL_UNSIGNED_INT && (reinterpret_cast<uintptr_t>(idxBase) & 3u) == 0u) {
		idxPtr = reinterpret_cast<const uint32_t*>(idxBase);
	} else {
		gS.decodeIndcs.resize(safeCount);
		uint32_t* dstI = gS.decodeIndcs.data();
		if (type == GL_UNSIGNED_BYTE) {
			for (uint32_t i = 0; i < safeCount; ++i) dstI[i] = idxBase[i];
		} else if (type == GL_UNSIGNED_SHORT) {
			const auto* s16 = reinterpret_cast<const uint16_t*>(idxBase);
			for (uint32_t i = 0; i < safeCount; ++i) dstI[i] = s16[i];
		} else {
			std::memcpy(dstI, idxBase, static_cast<size_t>(safeCount) * 4u);
		}
		idxPtr = dstI;
	}

	DecodeVertexArray(idxPtr, safeCount, 0u, basevertex, gS.decodeVerts);
	if (gS.decodeVerts.empty()) return;
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::DrawPrimitives, mode };
		op.verts = gS.decodeVerts;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	SubmitPrimitives(mode, gS.decodeVerts.data(), static_cast<uint32_t>(gS.decodeVerts.size()));
}

static void APIENTRY shim_glDrawElementsInstancedBaseVertexBaseInstance(
	GLenum mode, GLsizei count, GLenum type, const void* indices,
	GLsizei instancecount, GLint basevertex, GLuint baseinstance
)
{
	if (count <= 0 || instancecount <= 0) return;
	if (gS.ActiveVao().eboId != 0
	 && TryEmitGL4Draw(mode, true, type, static_cast<uint32_t>(count), static_cast<uint32_t>(reinterpret_cast<uintptr_t>(indices)), basevertex, static_cast<uint32_t>(instancecount), baseinstance))
		return;
	shim_glDrawElementsBaseVertex(mode, count, type, indices, basevertex);
}

static void APIENTRY shim_glDrawElementsInstancedBaseVertex(
	GLenum mode, GLsizei count, GLenum type, const void* indices, GLsizei instancecount, GLint basevertex
)
{
	shim_glDrawElementsInstancedBaseVertexBaseInstance(mode, count, type, indices, instancecount, basevertex, 0u);
}

static void APIENTRY shim_glDrawElementsInstanced(
	GLenum mode, GLsizei count, GLenum type, const void* indices, GLsizei instancecount
)
{
	shim_glDrawElementsInstancedBaseVertexBaseInstance(mode, count, type, indices, instancecount, 0, 0u);
}

static void APIENTRY shim_glMultiDrawElementsIndirect(GLenum mode, GLenum type, const void* indirect, GLsizei drawcount, GLsizei stride)
{
	if (drawcount <= 0) return;
	struct IndirectCmd {
		uint32_t count;
		uint32_t instanceCount;
		uint32_t firstIndex;
		int32_t  baseVertex;
		uint32_t baseInstance;
	};
	const uint32_t step = (stride > 0) ? static_cast<uint32_t>(stride) : static_cast<uint32_t>(sizeof(IndirectCmd));
	const uint32_t elemSz = (type == GL_UNSIGNED_BYTE) ? 1u : ((type == GL_UNSIGNED_SHORT) ? 2u : 4u);
	const uint8_t* base = nullptr;
	size_t maxBytes = 0;
	if (gS.boundDrawIndirectBuf != 0) {
		auto it = gS.buffers.find(gS.boundDrawIndirectBuf);
		if (it == gS.buffers.end()) return;
		const uintptr_t off = reinterpret_cast<uintptr_t>(indirect);
		if (off >= it->second.data.size()) return;
		base = it->second.data.data() + off;
		maxBytes = it->second.data.size() - off;
	} else {
		if (!indirect) return;
		base = static_cast<const uint8_t*>(indirect);
		maxBytes = size_t(-1);
	}
	for (GLsizei i = 0; i < drawcount; ++i) {
		const size_t cmdOff = static_cast<size_t>(i) * step;
		if (cmdOff + sizeof(IndirectCmd) > maxBytes) break;
		IndirectCmd cmd{};
		std::memcpy(&cmd, base + cmdOff, sizeof(IndirectCmd));
		if (cmd.count == 0 || cmd.instanceCount == 0) continue;
		TryEmitGL4Draw(mode, true, type, cmd.count, cmd.firstIndex * elemSz, cmd.baseVertex, cmd.instanceCount, cmd.baseInstance);
	}
}

static void APIENTRY shim_glDrawElementsIndirect(GLenum mode, GLenum type, const void* indirect)
{
	shim_glMultiDrawElementsIndirect(mode, type, indirect, 1, 0);
}

static void APIENTRY shim_glDrawElements(GLenum mode, GLsizei count, GLenum type, const void* indices)
{
	shim_glDrawElementsBaseVertex(mode, count, type, indices, 0);
}

static void APIENTRY shim_glDrawRangeElements(GLenum mode, GLuint /*start*/, GLuint /*end*/, GLsizei count, GLenum type, const void* indices)
{
	shim_glDrawElementsBaseVertex(mode, count, type, indices, 0);
}

// === Display Lists ===
static GLuint APIENTRY shim_glGenLists(GLsizei range)
{
	if (range <= 0) return 0;
	if (range == 1 && !gS.freeListIds.empty()) {
		const GLuint id = gS.freeListIds.back();
		gS.freeListIds.pop_back();
		gS.lists.emplace(id, ShimDisplayList{});
		return id;
	}
	const GLuint base = gS.nextListId;
	for (GLsizei i = 0; i < range; ++i) {
		gS.lists.emplace(gS.nextListId++, ShimDisplayList{});
	}
	return base;
}

static void APIENTRY shim_glDeleteLists(GLuint list, GLsizei range)
{
	if (range <= 0) return;
	for (GLsizei i = 0; i < range; ++i) {
		const GLuint id = list + static_cast<GLuint>(i);
		const bool existed = (gS.lists.find(id) != gS.lists.end());
		gS.lists.erase(id);
		if (existed) gS.freeListIds.push_back(id);
	}
}

static void APIENTRY shim_glNewList(GLuint list, GLenum mode)
{
	gS.lists[list].ops.clear();
	gS.recordingListId = list;
	gS.recordingExecute = (mode == GL_COMPILE_AND_EXECUTE);
}

static void APIENTRY shim_glEndList()
{
	gS.recordingListId = 0;
	gS.recordingExecute = false;
}

static void ReplayUniformOp(const DListOp& op);

static void ExecuteDisplayList(GLuint id, int depth)
{
	if (depth > 8) return;
	auto it = gS.lists.find(id);
	if (it == gS.lists.end()) return;
	// Recording is suspended during replay, so iterating ops by const-ref avoids deep-copying vertex vectors!
	const std::vector<DListOp>& ops = it->second.ops;
	const GLuint savedRec = gS.recordingListId;
	gS.recordingListId = 0;
	for (const DListOp& op : ops) {
		switch (op.type) {
			case DListOpType::MatrixMode:    shim_glMatrixMode(op.enumA); break;
			case DListOpType::LoadIdentity:  shim_glLoadIdentity(); break;
			case DListOpType::LoadMatrix:    shim_glLoadMatrixf(op.floats); break;
			case DListOpType::MultMatrix:    shim_glMultMatrixf(op.floats); break;
			case DListOpType::PushMatrix:    shim_glPushMatrix(); break;
			case DListOpType::PopMatrix:     shim_glPopMatrix(); break;
			case DListOpType::Color:         SetColor4f(op.floats[0], op.floats[1], op.floats[2], op.floats[3]); break;
			case DListOpType::ActiveTexture: shim_glActiveTexture(op.enumA); break;
			case DListOpType::BindTexture:   shim_glBindTexture(op.enumA, op.uintA); break;
			case DListOpType::Enable:        shim_glEnable(op.enumA); break;
			case DListOpType::Disable:       shim_glDisable(op.enumA); break;
			case DListOpType::BlendFunc:     shim_glBlendFunc(op.enumA, op.enumB); break;
			case DListOpType::BlendFuncSeparate:
				shim_glBlendFuncSeparate(op.enumA, op.enumB, static_cast<GLenum>(op.ints[0]), static_cast<GLenum>(op.ints[1]));
				break;
			case DListOpType::BlendEquation:
				shim_glBlendEquationSeparate(op.enumA, op.enumB);
				break;
			case DListOpType::LogicOp:       shim_glLogicOp(op.enumA); break;
			case DListOpType::DepthMask:     shim_glDepthMask(op.uintA != 0u ? GL_TRUE : GL_FALSE); break;
			case DListOpType::DepthFunc:     shim_glDepthFunc(op.enumA); break;
			case DListOpType::CullFace:      shim_glCullFace(op.enumA); break;
			case DListOpType::FrontFace:     shim_glFrontFace(op.enumA); break;
			case DListOpType::ColorMask:
				shim_glColorMask(op.ints[0] ? GL_TRUE : GL_FALSE, op.ints[1] ? GL_TRUE : GL_FALSE,
					op.ints[2] ? GL_TRUE : GL_FALSE, op.ints[3] ? GL_TRUE : GL_FALSE);
				break;
			case DListOpType::PolygonMode:   shim_glPolygonMode(op.enumA, op.enumB); break;
			case DListOpType::PolygonOffset: shim_glPolygonOffset(op.floats[0], op.floats[1]); break;
			case DListOpType::LineWidth:     shim_glLineWidth(op.floats[0]); break;
			case DListOpType::AlphaFunc:     shim_glAlphaFunc(op.enumA, op.floats[0]); break;
			case DListOpType::ClearColor:    shim_glClearColor(op.floats[0], op.floats[1], op.floats[2], op.floats[3]); break;
			case DListOpType::ClearDepth:    shim_glClearDepth(op.floats[0]); break;
			case DListOpType::Clear:         shim_glClear(static_cast<GLbitfield>(op.uintA)); break;
			case DListOpType::StencilFuncSeparate:
				shim_glStencilFuncSeparate(op.enumA, op.enumB, op.ints[0], op.uintA);
				break;
			case DListOpType::StencilOpSeparate:
				shim_glStencilOpSeparate(op.enumA, op.enumB, static_cast<GLenum>(op.ints[0]), static_cast<GLenum>(op.ints[1]));
				break;
			case DListOpType::StencilMaskSeparate:
				shim_glStencilMaskSeparate(op.enumA, op.uintA);
				break;
			case DListOpType::ClearStencil:  shim_glClearStencil(op.ints[0]); break;
			case DListOpType::PointCoordReplace: gS.pointCoordReplace = (op.uintA != 0u); break;
			case DListOpType::PushAttrib:    shim_glPushAttrib(static_cast<GLbitfield>(op.uintA)); break;
			case DListOpType::PopAttrib:     shim_glPopAttrib(); break;
			case DListOpType::Scissor:       shim_glScissor(op.ints[0], op.ints[1], op.ints[2], op.ints[3]); break;
			case DListOpType::Viewport:      shim_glViewport(op.ints[0], op.ints[1], op.ints[2], op.ints[3]); break;
			case DListOpType::UseProgram:    gS.boundProgram = op.uintA; break;
			case DListOpType::UniformInt:
			case DListOpType::UniformUInt:
			case DListOpType::UniformFloat:
			case DListOpType::UniformMatrix:
				ReplayUniformOp(op);
				break;
			case DListOpType::DrawPrimitives:
				SubmitPrimitives(op.enumA, op.verts.data(), static_cast<uint32_t>(op.verts.size()), op.useLiveColor, op.vertExtras.empty() ? nullptr : op.vertExtras.data(), &op);
				break;
		}
	}
	gS.recordingListId = savedRec;
}

static void APIENTRY shim_glCallList(GLuint list)
{
	if (gS.recordingListId != 0) {
		auto it = gS.lists.find(list);
		if (it != gS.lists.end()) {
			auto& dst = gS.lists[gS.recordingListId].ops;
			dst.insert(dst.end(), it->second.ops.begin(), it->second.ops.end());
		}
		if (!gS.recordingExecute) return;
	}
	ExecuteDisplayList(list, 0);
}

// === FBOs ===
static void APIENTRY shim_glGenFramebuffers(GLsizei n, GLuint* ids)
{
	if (!ids || n <= 0) return;
	for (GLsizei i = 0; i < n; ++i) {
		const GLuint id = gS.nextFboId++;
		gS.fbos.emplace(id, ShimFBO{});
		ids[i] = id;
	}
}

static void APIENTRY shim_glDeleteFramebuffers(GLsizei n, const GLuint* ids)
{
	if (!ids || n <= 0) return;
	for (GLsizei i = 0; i < n; ++i) {
		if (ids[i] == 0) continue;
		gS.fbos.erase(ids[i]);
		if (gS.boundDrawFbo == ids[i]) gS.boundDrawFbo = 0;
		if (gS.boundReadFbo == ids[i]) gS.boundReadFbo = 0;
	}
}

static void APIENTRY shim_glBindFramebuffer(GLenum target, GLuint fbo)
{
	if (fbo != 0 && gS.fbos.find(fbo) == gS.fbos.end())
		gS.fbos.emplace(fbo, ShimFBO{});
	if (target == GL_READ_FRAMEBUFFER) gS.boundReadFbo = fbo;
	else if (target == GL_DRAW_FRAMEBUFFER) gS.boundDrawFbo = fbo;
	else { gS.boundDrawFbo = fbo; gS.boundReadFbo = fbo; }
}

static void APIENTRY shim_glFramebufferTexture2D(GLenum target, GLenum attachment, GLenum /*textarget*/, GLuint texture, GLint level)
{
	const GLuint fbo = (target == GL_READ_FRAMEBUFFER) ? gS.boundReadFbo : gS.boundDrawFbo;
	if (fbo == 0) return;
	ShimFBO& f = gS.fbos[fbo];
	if (attachment == GL_COLOR_ATTACHMENT0) {
		f.colorTexId = texture;
		f.colorMip = level;
		f.colorLayer = 0;
	} else if (attachment == GL_DEPTH_ATTACHMENT || attachment == GL_DEPTH_STENCIL_ATTACHMENT) {
		f.depthTexId = texture;
	}
}

static void APIENTRY shim_glFramebufferTextureLayer(GLenum target, GLenum attachment, GLuint texture, GLint level, GLint layer)
{
	const GLuint fbo = (target == GL_READ_FRAMEBUFFER) ? gS.boundReadFbo : gS.boundDrawFbo;
	if (fbo == 0) return;
	ShimFBO& f = gS.fbos[fbo];
	if (attachment == GL_COLOR_ATTACHMENT0) {
		f.colorTexId = texture;
		f.colorMip = level;
		f.colorLayer = layer;
	}
}

static void APIENTRY shim_glFramebufferTexture(GLenum target, GLenum attachment, GLuint texture, GLint level)
{
	shim_glFramebufferTexture2D(target, attachment, GL_TEXTURE_2D, texture, level);
}

static void APIENTRY shim_glFramebufferRenderbuffer(GLenum target, GLenum attachment, GLenum /*renderbuffertarget*/, GLuint renderbuffer)
{
	const GLuint fbo = (target == GL_READ_FRAMEBUFFER) ? gS.boundReadFbo : gS.boundDrawFbo;
	if (fbo == 0) return;
	ShimFBO& f = gS.fbos[fbo];
	if (attachment == GL_DEPTH_ATTACHMENT || attachment == GL_DEPTH_STENCIL_ATTACHMENT)
		f.depthRboId = renderbuffer;
}

static GLenum APIENTRY shim_glCheckFramebufferStatus(GLenum target)
{
	const GLuint fbo = (target == GL_READ_FRAMEBUFFER) ? gS.boundReadFbo : gS.boundDrawFbo;
	if (fbo == 0)
		return GL_FRAMEBUFFER_COMPLETE;
	auto it = gS.fbos.find(fbo);
	if (it == gS.fbos.end() || (it->second.colorTexId == 0 && it->second.depthTexId == 0))
		return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
	return GL_FRAMEBUFFER_COMPLETE;
}
static GLboolean APIENTRY shim_glIsFramebuffer(GLuint fbo) { return (fbo != 0 && gS.fbos.find(fbo) != gS.fbos.end()) ? GL_TRUE : GL_FALSE; }

// === Renderbuffers & Queries & Syncs ===
static void APIENTRY shim_glGenRenderbuffers(GLsizei n, GLuint* ids)
{
	if (!ids || n <= 0) return;
	for (GLsizei i = 0; i < n; ++i) ids[i] = gS.nextRboId++;
}

static void APIENTRY shim_glGenQueries(GLsizei n, GLuint* ids)
{
	if (!ids || n <= 0) return;
	for (GLsizei i = 0; i < n; ++i) ids[i] = gS.nextQueryId++;
}

// Queries aren't recorded: samples count as passed, or widgets skip what they think is hidden
static constexpr GLint QUERY_RESULT_VISIBLE = 1;

static void APIENTRY shim_glGetQueryObjectiv(GLuint /*id*/, GLenum pname, GLint* params)
{
	if (!params) return;
	*params = (pname == GL_QUERY_RESULT_AVAILABLE) ? GL_TRUE : QUERY_RESULT_VISIBLE;
}
static void APIENTRY shim_glGetQueryObjectuiv(GLuint /*id*/, GLenum /*pname*/, GLuint* params)
{
	if (params) *params = QUERY_RESULT_VISIBLE;
}
static void APIENTRY shim_glGetQueryObjectui64v(GLuint /*id*/, GLenum /*pname*/, GLuint64* params)
{
	if (params) *params = QUERY_RESULT_VISIBLE;
}

static GLsync APIENTRY shim_glFenceSync(GLenum, GLbitfield)
{
	static int dummySync = 1;
	return reinterpret_cast<GLsync>(&dummySync);
}
static GLenum APIENTRY shim_glClientWaitSync(GLsync, GLbitfield, GLuint64) { return GL_ALREADY_SIGNALED; }
static GLboolean APIENTRY shim_glIsSync(GLsync s) { return (s != nullptr) ? GL_TRUE : GL_FALSE; }

// === Shaders & Programs ===
static GLuint APIENTRY shim_glCreateShader(GLenum shaderType)
{
	const GLuint id = gS.nextShaderId++;
	ShimShaderObj sh{};
	sh.type = shaderType;
	gS.shaders.emplace(id, std::move(sh));
	return id;
}

static bool IsShaderAttachedAnywhere(GLuint shader)
{
	for (const auto& kv : gS.programs) {
		const auto& v = kv.second.attachedShaders;
		if (std::find(v.begin(), v.end(), shader) != v.end())
			return true;
	}
	return false;
}

// GL semantics: a deleted shader stays alive while attached to any program
static void APIENTRY shim_glDeleteShader(GLuint shader)
{
	auto it = gS.shaders.find(shader);
	if (it == gS.shaders.end()) return;
	if (IsShaderAttachedAnywhere(shader)) {
		it->second.deletePending = true;
		return;
	}
	gS.shaders.erase(it);
}
static GLboolean APIENTRY shim_glIsShader(GLuint shader)
{
	auto it = gS.shaders.find(shader);
	return (it != gS.shaders.end() && !it->second.deletePending) ? GL_TRUE : GL_FALSE;
}

static void APIENTRY shim_glShaderSource(GLuint shader, GLsizei count, const GLchar* const* string, const GLint* length)
{
	auto it = gS.shaders.find(shader);
	if (it == gS.shaders.end() || !string || count <= 0) return;
	it->second.source.clear();
	for (GLsizei i = 0; i < count; ++i) {
		if (!string[i]) continue;
		if (length && length[i] >= 0) it->second.source.append(string[i], static_cast<size_t>(length[i]));
		else it->second.source.append(string[i]);
	}
}

static bool IsGL4RuntimeAvailable()
{
	return gS.renderer != nullptr && gS.renderer->GetGL4Runtime().IsCompilerAvailable();
}

static bool IsDeferredOrEngineWorldShader(const std::string& src)
{
	// Engine GL4 SMF/Decal shaders are already rendered natively by CVkRenderer
	if (src.find("SMF_WATER_ABSORPTION") != std::string::npos && src.find("SMF_INTENSITY_MULT") != std::string::npos)
		return true;
	return false;
}

// Post-process effects reading G-buffer colours the renderer doesn't provide at the moment. Depth always is.
static bool NeedsGBufferColors(const std::string& fragSrc)
{
	if (gS.renderer->WillHaveWidgetGbuffer())
		return false;
	static const std::regex samplerRe(R"((?:^|\n)[ \t]*(?:layout\s*\([^)\n]*\)\s*)?uniform\s+sampler2D\s+(modelNormals|modelNormalTex|modelExtra|modelDiffuse|modelDiffuseTex|modelEmitTex|modelMisc|(map|model)_gbuffer_(norm|diff|spec|emit|misc)tex)\b)");
	return std::regex_search(fragSrc, samplerRe);
}

// BAR's gui_ground_ao_plates_gl4.lua and its counterpart for features. Path tracing makes real shadows around buildings.
static bool IsOcclusionPlate(const std::string& fragSrc)
{
	return (fragSrc.find("texcolor.rgb* (1.0 + g_uv.w)") != std::string::npos || fragSrc.find("pow(texcolor.a,0.85) * g_uv.z") != std::string::npos)
		&& fragSrc.find("#define BILLBOARD 0\n") != std::string::npos // unlike gui_rank_icons_gl4.lua
		&& gS.renderer->WillPathTraceQuality();
}

// Shaders whose draws CVkRenderer does itself
static bool IsReplacedByRenderer(const std::string& vertSrc, const std::string& fragSrc)
{
	return vertSrc.find("particleStartPos") != std::string::npos // nano spray
		|| vertSrc.find("SHADOWGEN_PROGRAM") != std::string::npos
		|| IsOcclusionPlate(fragSrc)
		|| NeedsGBufferColors(fragSrc);
}

static bool IsUnsupportedGL4Source(const std::string& src)
{
	if (IsDeferredOrEngineWorldShader(src))
		return true;
	if (IsGL4RuntimeAvailable()) {
		// Reject only compute shaders or tessellation shaders in graphics GL4 path
		return false;
	}
	if (src.find("#version 4") != std::string::npos) return true;
	if (src.find("std430") != std::string::npos) return true;
	if (src.find("gl_DrawID") != std::string::npos) return true;
	return false;
}

static void APIENTRY shim_glCompileShader(GLuint shader)
{
	auto it = gS.shaders.find(shader);
	if (it == gS.shaders.end()) return;
	if (it->second.type == GL_COMPUTE_SHADER || it->second.type == GL_TESS_CONTROL_SHADER || it->second.type == GL_TESS_EVALUATION_SHADER) {
		it->second.compiled = false;
		return;
	}
	if (it->second.type == GL_GEOMETRY_SHADER && (!IsGL4RuntimeAvailable() || !gS.renderer->GetContext().hasGeometryShader)) {
		it->second.compiled = false;
		return;
	}
	it->second.compiled = !IsUnsupportedGL4Source(it->second.source);
}

static void APIENTRY shim_glGetShaderiv(GLuint shader, GLenum pname, GLint* params)
{
	if (!params) return;
	auto it = gS.shaders.find(shader);
	if (it == gS.shaders.end()) { *params = 0; return; }
	if (pname == GL_COMPILE_STATUS) *params = it->second.compiled ? GL_TRUE : GL_FALSE;
	else if (pname == GL_INFO_LOG_LENGTH) *params = it->second.compiled ? 0 : 48;
	else if (pname == GL_SHADER_TYPE) *params = static_cast<GLint>(it->second.type);
	else *params = 0;
}

static void APIENTRY shim_glGetShaderInfoLog(GLuint shader, GLsizei maxLength, GLsizei* length, GLchar* infoLog)
{
	auto it = gS.shaders.find(shader);
	const char* msg = (it != gS.shaders.end() && !it->second.compiled)
		? "GL4 shader skipped in Zero-GL Vulkan mode" : "";
	const size_t n = std::min<size_t>(std::strlen(msg), static_cast<size_t>(std::max(0, maxLength - 1)));
	if (infoLog && maxLength > 0) {
		std::memcpy(infoLog, msg, n);
		infoLog[n] = '\0';
	}
	if (length) *length = static_cast<GLsizei>(n);
}

static GLuint APIENTRY shim_glCreateProgram()
{
	const GLuint id = gS.nextProgramId++;
	gS.programs.emplace(id, ShimProgramObj{});
	return id;
}

static void UpdateWidgetLightsActive()
{
	bool active = false;
	for (const auto& kv : gS.programs)
		active |= (kv.second.kind == ShimShaderKind::WidgetLights);
	gS.renderer->SetWidgetLightsActive(active);
}

static void APIENTRY shim_glDeleteProgram(GLuint program)
{
	const auto it = gS.programs.find(program);
	const bool hadLights = it != gS.programs.end() && it->second.kind == ShimShaderKind::WidgetLights;
	if (gS.renderer) {
		gS.renderer->GetGL4Runtime().DeleteProgram(gS.renderer->GetContext(), program);
	}
	gS.programs.erase(program);
	if (hadLights && gS.renderer)
		UpdateWidgetLightsActive();
	if (gS.boundProgram == program) gS.boundProgram = 0;
}

static GLboolean APIENTRY shim_glIsProgram(GLuint program)
{
	return (gS.programs.find(program) != gS.programs.end()) ? GL_TRUE : GL_FALSE;
}

static void APIENTRY shim_glAttachShader(GLuint program, GLuint shader)
{
	auto it = gS.programs.find(program);
	if (it != gS.programs.end())
		it->second.attachedShaders.push_back(shader);
}

static void APIENTRY shim_glDetachShader(GLuint program, GLuint shader)
{
	auto it = gS.programs.find(program);
	if (it == gS.programs.end()) return;
	auto& v = it->second.attachedShaders;
	v.erase(std::remove(v.begin(), v.end(), shader), v.end());
	auto sit = gS.shaders.find(shader);
	if (sit != gS.shaders.end() && sit->second.deletePending && !IsShaderAttachedAnywhere(shader))
		gS.shaders.erase(sit);
}

static void APIENTRY shim_glBindAttribLocation(GLuint program, GLuint index, const GLchar* name)
{
	auto it = gS.programs.find(program);
	if (it != gS.programs.end() && name)
		it->second.attribLocs[name] = static_cast<GLint>(index);
}

static GLint APIENTRY shim_glGetAttribLocation(GLuint program, const GLchar* name)
{
	auto it = gS.programs.find(program);
	if (it == gS.programs.end() || !name) return -1;
	auto ait = it->second.attribLocs.find(name);
	if (ait != it->second.attribLocs.end()) return ait->second;
	const std::string s(name);
	if (s == "pos" || s == "apos") return 0;
	if (s == "uv" || s == "atex" || s == "auv") return 1;
	if (s == "col" || s == "acol" || s == "acolor") return 2;
	return -1;
}

static void APIENTRY shim_glLinkProgram(GLuint program)
{
	auto it = gS.programs.find(program);
	if (it == gS.programs.end()) return;
	ShimProgramObj& p = it->second;
	p.errorLog.clear();

	std::string allVs, allGs, allFs;
	bool anyFailed = false;
	for (GLuint sid : p.attachedShaders) {
		auto sit = gS.shaders.find(sid);
		if (sit == gS.shaders.end()) continue;
		if (!sit->second.compiled) anyFailed = true;
		if (sit->second.type == GL_VERTEX_SHADER) allVs += sit->second.source;
		else if (sit->second.type == GL_GEOMETRY_SHADER) allGs += sit->second.source;
		else if (sit->second.type == GL_FRAGMENT_SHADER) allFs += sit->second.source;
	}

	if (anyFailed) {
		p.kind = ShimShaderKind::UnsupportedGL4;
		p.linked = false;
		p.valid = false;
		p.errorLog = "GL4 shader skipped in Zero-GL Vulkan mode";
		return;
	}

	// Classify built-in RecoilEngine shaders cleanly onto the fast VkOverlayRenderer path!
	if (allFs.find("vUV / texSize") != std::string::npos) {
		p.kind = (allFs.find(".x;") != std::string::npos) ? ShimShaderKind::FontAlpha : ShimShaderKind::FontColor;
	} else if (allFs.find("srcClamp") != std::string::npos && allFs.find("textureLod") != std::string::npos) {
		p.kind = ShimShaderKind::TextureRenderAtlas;
	} else if (allVs.find("apos") != std::string::npos && (allFs.find("ucolor") != std::string::npos || allFs.find("outColor") != std::string::npos)) {
		const bool hasTex = (allFs.find("texture(") != std::string::npos || allVs.find("vtex") != std::string::npos || allVs.find("as") != std::string::npos);
		const bool hasCol = (allVs.find("vc") != std::string::npos || allVs.find("vcol") != std::string::npos);
		if (hasTex && hasCol)      p.kind = ShimShaderKind::RenderBufferTexColor;
		else if (hasTex)           p.kind = ShimShaderKind::RenderBufferTex;
		else if (hasCol)           p.kind = ShimShaderKind::RenderBufferColor;
		else                       p.kind = ShimShaderKind::RenderBufferSolid;
	} else if (allFs.find("losScale") != std::string::npos && allFs.find("radarTex") != std::string::npos) {
		p.kind = ShimShaderKind::PipLos;
		p.uniformLocs["losTex"] = 1;
		p.uniformLocs["radarTex"] = 12;
		p.uniformLocs["losScale"] = 10;
		p.uniformLocs["showRadar"] = 11;
		p.linked = true;
		p.valid = true;
		return;
	} else if ((allFs.find("normalXZ") != std::string::npos && allFs.find("shadingVal") != std::string::npos)
	        || allFs.find("fragData = float(f > 0.0)") != std::string::npos
	        || (allFs.find("texRadar") != std::string::npos && allFs.find("texJammer") != std::string::npos)) {
		// Results CVkRenderer uploads from the CPU: $shading, $normals, $info:los, $info:airlos and $info:radar
		p.kind = ShimShaderKind::NoopEnginePass;
		p.linked = true;
		p.valid = true;
		return;
	} else if (allFs.find("mainTex") != std::string::npos
	        && allFs.find("custTex") != std::string::npos
	        && allFs.find("alphaCtrl") != std::string::npos) {
		p.kind = ShimShaderKind::IconsAtlas;
		p.uniformLocs["mainTex"] = 6;
		p.uniformLocs["custTex"] = 7;
		p.uniformLocs["ucolor"] = 2;
		p.uniformLocs["alphaCtrl"] = 5;
		p.linked = true;
		p.valid = true;
		return;
	} else if (allVs.find("modelfactor_specular_scattering_lensflare") != std::string::npos && gS.renderer->WillPathTraceQuality()) {
		p.kind = ShimShaderKind::WidgetLights;
		p.linked = true;
		p.valid = true;
		UpdateWidgetLightsActive();
		return;
	} else {
		// Everything else is compiled as written.  Shaders the renderer replaces, or that need inputs
		// it doesn't have, are the exception.
		const bool isModern = !allVs.empty() && !allFs.empty()
			&& (allVs.find("#version 4") != std::string::npos
			 || allFs.find("#version 4") != std::string::npos
			 || !allGs.empty()
			 || allVs.find("UniformMatricesBuffer") != std::string::npos
			 || allVs.find("std430") != std::string::npos
			 || allVs.find("MatrixBuffer") != std::string::npos);
		if (IsGL4RuntimeAvailable() && !allFs.empty() && !IsReplacedByRenderer(allVs, allFs)
				&& !IsDeferredOrEngineWorldShader(allVs) && !IsDeferredOrEngineWorldShader(allFs)) {
			if (gS.renderer->GetGL4Runtime().LinkProgram(gS.renderer->GetContext(), program, allVs, allGs, allFs, p.attribLocs, p.errorLog)) {
				p.kind = ShimShaderKind::NativeVkGL4;
				p.isSharpenFilter = (allFs.find("screenCopyTex") != std::string::npos && allFs.find("lobe") != std::string::npos);
				p.isGrass = (allFs.find("uniform vec4 grassuniforms;") != std::string::npos);
				p.isMapExtension = (allVs.find("aMirrorParams") != std::string::npos);
				if (allVs.find("FIRE_BUOY") != std::string::npos)
					p.fireType = 0.0f;
				else if (allVs.find("isFireParticle") != std::string::npos)
					p.fireType = 1.0f;
				p.linked = true;
				p.valid = true;
				return;
			}
			if (!isModern)
				LOG_L(L_WARNING, "[VkGLShim] program %u drawn without its shader: %s", program, p.errorLog.c_str());
		}
		if (isModern || NeedsGBufferColors(allFs)) {
			p.kind = ShimShaderKind::UnsupportedGL4;
			p.linked = false;
			p.valid = false;
			return;
		}
		p.kind = ShimShaderKind::SimplePassthrough;
	}

	p.uniformLocs["tex"] = 1;
	p.uniformLocs["minimapTex"] = 1;
	p.uniformLocs["ucolor"] = 2;
	p.uniformLocs["srcClamp"] = 3;
	p.uniformLocs["lod"] = 4;
	p.linked = true;
	p.valid = true;
}

static void APIENTRY shim_glValidateProgram(GLuint program)
{
	auto it = gS.programs.find(program);
	if (it != gS.programs.end()) it->second.valid = it->second.linked;
}

static void APIENTRY shim_glGetProgramiv(GLuint program, GLenum pname, GLint* params)
{
	if (!params) return;
	auto it = gS.programs.find(program);
	if (it == gS.programs.end()) { *params = 0; return; }
	switch (pname) {
		case GL_LINK_STATUS:      *params = it->second.linked ? GL_TRUE : GL_FALSE; break;
		case GL_VALIDATE_STATUS:  *params = it->second.valid  ? GL_TRUE : GL_FALSE; break;
		case GL_INFO_LOG_LENGTH:  *params = it->second.errorLog.empty() ? 0 : static_cast<GLint>(it->second.errorLog.size() + 1u); break;
		case GL_ATTACHED_SHADERS: *params = static_cast<GLint>(it->second.attachedShaders.size()); break;
		case GL_ACTIVE_UNIFORMS:
			if (it->second.kind == ShimShaderKind::NativeVkGL4 && gS.renderer)
				*params = static_cast<GLint>(gS.renderer->GetGL4Runtime().GetActiveUniformCount(program));
			else if (it->second.kind == ShimShaderKind::PipLos)
				*params = 4;
			else
				*params = 0;
			break;
		case GL_ACTIVE_UNIFORM_MAX_LENGTH:
			if (it->second.kind == ShimShaderKind::NativeVkGL4 && gS.renderer)
				*params = static_cast<GLint>(gS.renderer->GetGL4Runtime().GetActiveUniformMaxLength(program));
			else if (it->second.kind == ShimShaderKind::PipLos)
				*params = 16;
			else
				*params = 0;
			break;
		default:                  *params = 0; break;
	}
}

static void APIENTRY shim_glGetActiveUniform(
	GLuint program, GLuint index, GLsizei bufSize,
	GLsizei* length, GLint* size, GLenum* type, GLchar* name
)
{
	if (length) *length = 0;
	if (size) *size = 0;
	if (type) *type = 0;
	if (name && bufSize > 0) name[0] = '\0';
	auto it = gS.programs.find(program);
	if (it == gS.programs.end())
		return;
	if (it->second.kind == ShimShaderKind::PipLos) {
		struct UniformInfo { const char* name; GLenum type; };
		static const UniformInfo kPipLosUniforms[4] = {
			{ "losTex",    GL_SAMPLER_2D },
			{ "radarTex",  GL_SAMPLER_2D },
			{ "losScale",  GL_FLOAT },
			{ "showRadar", GL_FLOAT },
		};
		if (index >= 4u)
			return;
		const UniformInfo& u = kPipLosUniforms[index];
		const size_t n = std::min<size_t>(std::strlen(u.name), (bufSize > 0) ? static_cast<size_t>(bufSize - 1) : 0u);
		if (name && bufSize > 0) {
			std::memcpy(name, u.name, n);
			name[n] = '\0';
		}
		if (length) *length = static_cast<GLsizei>(n);
		if (size) *size = 1;
		if (type) *type = u.type;
		return;
	}
	if (it->second.kind != ShimShaderKind::NativeVkGL4 || !gS.renderer)
		return;
	int32_t outLen = 0;
	int32_t outSize = 0;
	uint32_t outType = 0;
	if (gS.renderer->GetGL4Runtime().GetActiveUniform(
		program, index, static_cast<int32_t>(bufSize),
		&outLen, &outSize, &outType, name
	)) {
		if (length) *length = static_cast<GLsizei>(outLen);
		if (size) *size = static_cast<GLint>(outSize);
		if (type) *type = static_cast<GLenum>(outType);
	}
}

static void APIENTRY shim_glGetProgramInfoLog(GLuint program, GLsizei maxLength, GLsizei* length, GLchar* infoLog)
{
	auto it = gS.programs.find(program);
	const char* msg = (it != gS.programs.end() && !it->second.errorLog.empty())
		? it->second.errorLog.c_str()
		: ((it != gS.programs.end() && !it->second.linked) ? "GL4 program skipped in Zero-GL Vulkan mode" : "");
	const size_t n = std::min<size_t>(std::strlen(msg), static_cast<size_t>(std::max(0, maxLength - 1)));
	if (infoLog && maxLength > 0) {
		std::memcpy(infoLog, msg, n);
		infoLog[n] = '\0';
	}
	if (length) *length = static_cast<GLsizei>(n);
}

static void APIENTRY shim_glUseProgram(GLuint program)
{
	if (gS.recordingListId != 0) {
		DListOp op{ DListOpType::UseProgram };
		op.uintA = program;
		gS.lists[gS.recordingListId].ops.push_back(std::move(op));
		if (!gS.recordingExecute) return;
	}
	gS.boundProgram = program;
}

static GLint APIENTRY shim_glGetUniformLocation(GLuint program, const GLchar* name)
{
	if (!name) return -1;
	auto it = gS.programs.find(program);
	if (it == gS.programs.end()) return -1;
	if (it->second.kind == ShimShaderKind::NativeVkGL4 && gS.renderer) {
		return gS.renderer->GetGL4Runtime().GetUniformLocation(program, name);
	}
	if (it->second.kind == ShimShaderKind::WidgetLights) {
		// Past the end for those that only matter to the drawing
		const auto uniform = std::find(WIDGET_LIGHT_UNIFORMS.begin(), WIDGET_LIGHT_UNIFORMS.end(), name);
		return WIDGET_LIGHT_UNIFORM_LOC + static_cast<GLint>(uniform - WIDGET_LIGHT_UNIFORMS.begin());
	}
	auto uit = it->second.uniformLocs.find(name);
	if (uit != it->second.uniformLocs.end()) return uit->second;
	return -1;
}

static bool RecordUniformIntOp(GLint loc, uint32_t comps, GLsizei count, const GLint* v)
{
	if (gS.recordingListId == 0)
		return false;
	DListOp op{ DListOpType::UniformInt };
	op.ints[0] = loc;
	op.uintA = comps;
	op.intPayload.assign(v, v + static_cast<size_t>(count) * comps);
	gS.lists[gS.recordingListId].ops.push_back(std::move(op));
	return !gS.recordingExecute;
}

static bool RecordUniformUIntOp(GLint loc, uint32_t comps, GLsizei count, const GLuint* v)
{
	if (gS.recordingListId == 0)
		return false;
	DListOp op{ DListOpType::UniformUInt };
	op.ints[0] = loc;
	op.uintA = comps;
	op.uintPayload.assign(v, v + static_cast<size_t>(count) * comps);
	gS.lists[gS.recordingListId].ops.push_back(std::move(op));
	return !gS.recordingExecute;
}

static bool RecordUniformFloatOp(GLint loc, uint32_t comps, GLsizei count, const GLfloat* v)
{
	if (gS.recordingListId == 0)
		return false;
	DListOp op{ DListOpType::UniformFloat };
	op.ints[0] = loc;
	op.uintA = comps;
	op.floatPayload.assign(v, v + static_cast<size_t>(count) * comps);
	gS.lists[gS.recordingListId].ops.push_back(std::move(op));
	return !gS.recordingExecute;
}

static bool RecordUniformMatrixOp(GLint loc, uint32_t dim, GLsizei count, GLboolean transpose, const GLfloat* v)
{
	if (gS.recordingListId == 0)
		return false;
	DListOp op{ DListOpType::UniformMatrix };
	op.ints[0] = loc;
	op.ints[1] = (transpose != GL_FALSE) ? 1 : 0;
	op.uintA = dim;
	op.floatPayload.assign(v, v + static_cast<size_t>(count) * dim * dim);
	gS.lists[gS.recordingListId].ops.push_back(std::move(op));
	return !gS.recordingExecute;
}

static void ApplyUniformInt(GLint loc, uint32_t comps, GLsizei count, const GLint* v)
{
	auto it = gS.programs.find(gS.boundProgram);
	if (it == gS.programs.end()) return;
	if (it->second.kind == ShimShaderKind::NativeVkGL4 && gS.renderer) {
		gS.renderer->GetGL4Runtime().SetUniformInt(gS.boundProgram, loc, static_cast<int>(comps), count, v);
		return;
	}
	if (comps == 1u && loc == 1) it->second.texUnit = v[0];
}

static void ApplyUniformUInt(GLint loc, uint32_t comps, GLsizei count, const GLuint* v)
{
	auto it = gS.programs.find(gS.boundProgram);
	if (it != gS.programs.end() && it->second.kind == ShimShaderKind::NativeVkGL4 && gS.renderer)
		gS.renderer->GetGL4Runtime().SetUniformUInt(gS.boundProgram, loc, static_cast<int>(comps), count, v);
}

static void ApplyUniformFloat(GLint loc, uint32_t comps, GLsizei count, const GLfloat* v)
{
	auto it = gS.programs.find(gS.boundProgram);
	if (it == gS.programs.end()) return;
	if (it->second.kind == ShimShaderKind::NativeVkGL4 && gS.renderer) {
		gS.renderer->GetGL4Runtime().SetUniformFloat(gS.boundProgram, loc, static_cast<int>(comps), count, v);
		return;
	}
	if (it->second.kind == ShimShaderKind::WidgetLights) {
		if (comps == 1u && loc >= WIDGET_LIGHT_UNIFORM_LOC && loc < WIDGET_LIGHT_UNIFORM_LOC + static_cast<GLint>(WIDGET_LIGHT_UNIFORMS.size()))
			it->second.widgetLightUniforms[loc - WIDGET_LIGHT_UNIFORM_LOC] = v[0];
		return;
	}
	if (comps == 1u) {
		if (loc == 10) it->second.pipLosScale = v[0];
		else if (loc == 11) it->second.pipShowRadar = v[0];
	} else if (comps == 4u) {
		if (loc == 2) {
			it->second.ucolor[0] = v[0]; it->second.ucolor[1] = v[1]; it->second.ucolor[2] = v[2]; it->second.ucolor[3] = v[3];
		} else if (loc == 3) {
			it->second.srcClamp[0] = v[0]; it->second.srcClamp[1] = v[1]; it->second.srcClamp[2] = v[2]; it->second.srcClamp[3] = v[3];
		} else if (loc == 5) {
			it->second.alphaCtrl[0] = v[0]; it->second.alphaCtrl[1] = v[1]; it->second.alphaCtrl[2] = v[2]; it->second.alphaCtrl[3] = v[3];
		}
	}
}

static void ApplyUniformMatrix(GLint loc, uint32_t dim, GLsizei count, GLboolean transpose, const GLfloat* v)
{
	auto it = gS.programs.find(gS.boundProgram);
	if (it != gS.programs.end() && it->second.kind == ShimShaderKind::NativeVkGL4 && gS.renderer)
		gS.renderer->GetGL4Runtime().SetUniformMatrix(gS.boundProgram, loc, static_cast<int>(dim), count, transpose != GL_FALSE, v);
}

static void ReplayUniformOp(const DListOp& op)
{
	if (op.type == DListOpType::UniformInt && op.uintA >= 1u && op.uintA <= 4u && !op.intPayload.empty()) {
		const GLsizei count = static_cast<GLsizei>(op.intPayload.size() / op.uintA);
		if (count > 0) ApplyUniformInt(op.ints[0], op.uintA, count, op.intPayload.data());
	} else if (op.type == DListOpType::UniformUInt && op.uintA >= 1u && op.uintA <= 4u && !op.uintPayload.empty()) {
		const GLsizei count = static_cast<GLsizei>(op.uintPayload.size() / op.uintA);
		if (count > 0) ApplyUniformUInt(op.ints[0], op.uintA, count, op.uintPayload.data());
	} else if (op.type == DListOpType::UniformFloat && op.uintA >= 1u && op.uintA <= 4u && !op.floatPayload.empty()) {
		const GLsizei count = static_cast<GLsizei>(op.floatPayload.size() / op.uintA);
		if (count > 0) ApplyUniformFloat(op.ints[0], op.uintA, count, op.floatPayload.data());
	} else if (op.type == DListOpType::UniformMatrix && op.uintA >= 2u && op.uintA <= 4u && !op.floatPayload.empty()) {
		const GLsizei count = static_cast<GLsizei>(op.floatPayload.size() / (op.uintA * op.uintA));
		if (count > 0) ApplyUniformMatrix(op.ints[0], op.uintA, count, op.ints[1] ? GL_TRUE : GL_FALSE, op.floatPayload.data());
	}
}

static void APIENTRY shim_glUniform1i(GLint loc, GLint v0)
{
	if (RecordUniformIntOp(loc, 1u, 1, &v0)) return;
	ApplyUniformInt(loc, 1u, 1, &v0);
}
static void APIENTRY shim_glUniform2i(GLint loc, GLint v0, GLint v1)
{
	const GLint v[2] = { v0, v1 };
	if (RecordUniformIntOp(loc, 2u, 1, v)) return;
	ApplyUniformInt(loc, 2u, 1, v);
}
static void APIENTRY shim_glUniform3i(GLint loc, GLint v0, GLint v1, GLint v2)
{
	const GLint v[3] = { v0, v1, v2 };
	if (RecordUniformIntOp(loc, 3u, 1, v)) return;
	ApplyUniformInt(loc, 3u, 1, v);
}
static void APIENTRY shim_glUniform4i(GLint loc, GLint v0, GLint v1, GLint v2, GLint v3)
{
	const GLint v[4] = { v0, v1, v2, v3 };
	if (RecordUniformIntOp(loc, 4u, 1, v)) return;
	ApplyUniformInt(loc, 4u, 1, v);
}
static void APIENTRY shim_glUniform1iv(GLint loc, GLsizei count, const GLint* v)
{
	if (!v || count <= 0) return;
	if (RecordUniformIntOp(loc, 1u, count, v)) return;
	ApplyUniformInt(loc, 1u, count, v);
}
static void APIENTRY shim_glUniform2iv(GLint loc, GLsizei count, const GLint* v)
{
	if (!v || count <= 0) return;
	if (RecordUniformIntOp(loc, 2u, count, v)) return;
	ApplyUniformInt(loc, 2u, count, v);
}
static void APIENTRY shim_glUniform3iv(GLint loc, GLsizei count, const GLint* v)
{
	if (!v || count <= 0) return;
	if (RecordUniformIntOp(loc, 3u, count, v)) return;
	ApplyUniformInt(loc, 3u, count, v);
}
static void APIENTRY shim_glUniform4iv(GLint loc, GLsizei count, const GLint* v)
{
	if (!v || count <= 0) return;
	if (RecordUniformIntOp(loc, 4u, count, v)) return;
	ApplyUniformInt(loc, 4u, count, v);
}

static void APIENTRY shim_glUniform1ui(GLint loc, GLuint v0)
{
	if (RecordUniformUIntOp(loc, 1u, 1, &v0)) return;
	ApplyUniformUInt(loc, 1u, 1, &v0);
}
static void APIENTRY shim_glUniform2ui(GLint loc, GLuint v0, GLuint v1)
{
	const GLuint v[2] = { v0, v1 };
	if (RecordUniformUIntOp(loc, 2u, 1, v)) return;
	ApplyUniformUInt(loc, 2u, 1, v);
}
static void APIENTRY shim_glUniform3ui(GLint loc, GLuint v0, GLuint v1, GLuint v2)
{
	const GLuint v[3] = { v0, v1, v2 };
	if (RecordUniformUIntOp(loc, 3u, 1, v)) return;
	ApplyUniformUInt(loc, 3u, 1, v);
}
static void APIENTRY shim_glUniform4ui(GLint loc, GLuint v0, GLuint v1, GLuint v2, GLuint v3)
{
	const GLuint v[4] = { v0, v1, v2, v3 };
	if (RecordUniformUIntOp(loc, 4u, 1, v)) return;
	ApplyUniformUInt(loc, 4u, 1, v);
}
static void APIENTRY shim_glUniform1uiv(GLint loc, GLsizei count, const GLuint* v)
{
	if (!v || count <= 0) return;
	if (RecordUniformUIntOp(loc, 1u, count, v)) return;
	ApplyUniformUInt(loc, 1u, count, v);
}

static void APIENTRY shim_glUniform1f(GLint loc, GLfloat v0)
{
	if (RecordUniformFloatOp(loc, 1u, 1, &v0)) return;
	ApplyUniformFloat(loc, 1u, 1, &v0);
}
static void APIENTRY shim_glUniform2f(GLint loc, GLfloat v0, GLfloat v1)
{
	const GLfloat v[2] = { v0, v1 };
	if (RecordUniformFloatOp(loc, 2u, 1, v)) return;
	ApplyUniformFloat(loc, 2u, 1, v);
}
static void APIENTRY shim_glUniform3f(GLint loc, GLfloat v0, GLfloat v1, GLfloat v2)
{
	const GLfloat v[3] = { v0, v1, v2 };
	if (RecordUniformFloatOp(loc, 3u, 1, v)) return;
	ApplyUniformFloat(loc, 3u, 1, v);
}
static void APIENTRY shim_glUniform4f(GLint loc, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3)
{
	const GLfloat v[4] = { v0, v1, v2, v3 };
	if (RecordUniformFloatOp(loc, 4u, 1, v)) return;
	ApplyUniformFloat(loc, 4u, 1, v);
}
static void APIENTRY shim_glUniform1fv(GLint loc, GLsizei count, const GLfloat* value)
{
	if (!value || count <= 0) return;
	if (RecordUniformFloatOp(loc, 1u, count, value)) return;
	ApplyUniformFloat(loc, 1u, count, value);
}
static void APIENTRY shim_glUniform2fv(GLint loc, GLsizei count, const GLfloat* value)
{
	if (!value || count <= 0) return;
	if (RecordUniformFloatOp(loc, 2u, count, value)) return;
	ApplyUniformFloat(loc, 2u, count, value);
}
static void APIENTRY shim_glUniform3fv(GLint loc, GLsizei count, const GLfloat* value)
{
	if (!value || count <= 0) return;
	if (RecordUniformFloatOp(loc, 3u, count, value)) return;
	ApplyUniformFloat(loc, 3u, count, value);
}
static void APIENTRY shim_glUniform4fv(GLint loc, GLsizei count, const GLfloat* value)
{
	if (!value || count <= 0) return;
	if (RecordUniformFloatOp(loc, 4u, count, value)) return;
	ApplyUniformFloat(loc, 4u, count, value);
}
static void APIENTRY shim_glUniformMatrix2fv(GLint loc, GLsizei count, GLboolean transpose, const GLfloat* value)
{
	if (!value || count <= 0) return;
	if (RecordUniformMatrixOp(loc, 2u, count, transpose, value)) return;
	ApplyUniformMatrix(loc, 2u, count, transpose, value);
}
static void APIENTRY shim_glUniformMatrix3fv(GLint loc, GLsizei count, GLboolean transpose, const GLfloat* value)
{
	if (!value || count <= 0) return;
	if (RecordUniformMatrixOp(loc, 3u, count, transpose, value)) return;
	ApplyUniformMatrix(loc, 3u, count, transpose, value);
}
static void APIENTRY shim_glUniformMatrix4fv(GLint loc, GLsizei count, GLboolean transpose, const GLfloat* value)
{
	if (!value || count <= 0) return;
	if (RecordUniformMatrixOp(loc, 4u, count, transpose, value)) return;
	ApplyUniformMatrix(loc, 4u, count, transpose, value);
}

static void APIENTRY shim_glGetTexImage(GLenum target, GLint level, GLenum format, GLenum type, void* pixels)
{
	if (!gS.renderer || pixels == nullptr || level < 0) {
		gS.lastError = GL_INVALID_VALUE;
		return;
	}
	const GLuint id = GetBoundTexForTarget(target);
	if (id == 0) {
		gS.lastError = GL_INVALID_OPERATION;
		return;
	}
	auto it = gS.textures.find(id);
	if (it == gS.textures.end()) {
		gS.lastError = GL_INVALID_OPERATION;
		return;
	}
	auto& tc = gS.renderer->GetTextureCache();
	const uint32_t slot = it->second.bindlessSlot;
	if (slot < VkTextureCache::FIRST_DYNAMIC_SLOT || slot >= tc.slots.size()) {
		gS.lastError = GL_INVALID_OPERATION;
		return;
	}
	const VkImageObj& img = tc.slots[slot].image;
	const uint32_t uLevel = static_cast<uint32_t>(level);
	if (img.image == VK_NULL_HANDLE || uLevel >= img.mipLevels) {
		gS.lastError = GL_INVALID_OPERATION;
		return;
	}
	uint32_t comps = 0u;
	bool swapRB = false;
	bool singleAlpha = false;
	switch (format) {
		case GL_RGBA:  comps = 4u; break;
		case GL_BGRA:  comps = 4u; swapRB = true; break;
		case GL_RGB:   comps = 3u; break;
		case GL_BGR:   comps = 3u; swapRB = true; break;
		case GL_RED:   comps = 1u; break;
		case GL_ALPHA: comps = 1u; singleAlpha = true; break;
		default:
			gS.lastError = GL_INVALID_ENUM;
			return;
	}
	if (type != GL_UNSIGNED_BYTE && type != GL_FLOAT) {
		gS.lastError = GL_INVALID_ENUM;
		return;
	}
	const uint32_t mipW = std::max(1u, img.extent.width >> uLevel);
	const uint32_t mipH = std::max(1u, img.extent.height >> uLevel);
	std::vector<float> rgbaFloat;
	if (!gS.renderer->ReadbackImagePixels(img.image, img.format, img.extent, uLevel,
			0, 0, mipW, mipH, false, true, rgbaFloat)) {
		gS.lastError = GL_INVALID_OPERATION;
		return;
	}
	const uint32_t packAlign = static_cast<uint32_t>(std::max(1, gS.packAlignment));
	const size_t elemSize = (type == GL_FLOAT) ? sizeof(float) : sizeof(uint8_t);
	const size_t rowBytes = ((static_cast<size_t>(mipW) * comps * elemSize + packAlign - 1u) / packAlign) * packAlign;
	auto* dstBytes = static_cast<uint8_t*>(pixels);
	const uint32_t chIdx[4] = {
		singleAlpha ? (it->second.isAlphaOnly ? 0u : 3u) : (swapRB ? 2u : 0u),
		1u,
		swapRB ? 0u : 2u,
		3u
	};
	for (uint32_t r = 0; r < mipH; ++r) {
		const float* srcRow = rgbaFloat.data() + static_cast<size_t>(r) * mipW * 4u;
		if (type == GL_FLOAT) {
			auto* dstRow = reinterpret_cast<float*>(dstBytes + static_cast<size_t>(r) * rowBytes);
			for (uint32_t col = 0; col < mipW; ++col) {
				for (uint32_t c = 0; c < comps; ++c)
					dstRow[static_cast<size_t>(col) * comps + c] = srcRow[static_cast<size_t>(col) * 4u + chIdx[c]];
			}
		} else {
			uint8_t* dstRow = dstBytes + static_cast<size_t>(r) * rowBytes;
			for (uint32_t col = 0; col < mipW; ++col) {
				for (uint32_t c = 0; c < comps; ++c) {
					const float v = std::clamp(srcRow[static_cast<size_t>(col) * 4u + chIdx[c]], 0.0f, 1.0f);
					dstRow[static_cast<size_t>(col) * comps + c] = static_cast<uint8_t>(v * 255.0f + 0.5f);
				}
			}
		}
	}
}

// === ReadPixels (for screenshots, FBO readback, and Lua gl.ReadPixels) ===
static void APIENTRY shim_glReadPixels(GLint x, GLint y, GLsizei width, GLsizei height, GLenum format, GLenum type, void* data)
{
	if (!gS.renderer || !data || width <= 0 || height <= 0) {
		gS.lastError = GL_INVALID_VALUE;
		return;
	}
	const uint32_t w = static_cast<uint32_t>(width);
	const uint32_t h = static_cast<uint32_t>(height);
	const uint32_t packAlign = static_cast<uint32_t>(std::max(1, gS.packAlignment));

	if (format == GL_DEPTH_COMPONENT) {
		if (type != GL_FLOAT && type != GL_UNSIGNED_BYTE) {
			gS.lastError = GL_INVALID_ENUM;
			return;
		}
		if (gS.boundReadFbo != 0) {
			gS.lastError = GL_INVALID_OPERATION;
			return;
		}
		std::vector<float> depthBuf(static_cast<size_t>(w) * static_cast<size_t>(h), 1.0f);
		if (!gS.renderer->ReadbackScreenDepth(x, y, w, h, depthBuf.data())) {
			gS.lastError = GL_INVALID_OPERATION;
			return;
		}
		if (type == GL_FLOAT) {
			const size_t rowBytes = ((static_cast<size_t>(w) * sizeof(float) + packAlign - 1u) / packAlign) * packAlign;
			auto* dstBytes = static_cast<uint8_t*>(data);
			for (uint32_t r = 0; r < h; ++r) {
				std::memcpy(dstBytes + static_cast<size_t>(r) * rowBytes,
					depthBuf.data() + static_cast<size_t>(r) * w,
					static_cast<size_t>(w) * sizeof(float));
			}
		} else {
			const size_t rowBytes = ((static_cast<size_t>(w) + packAlign - 1u) / packAlign) * packAlign;
			auto* dstBytes = static_cast<uint8_t*>(data);
			for (uint32_t r = 0; r < h; ++r) {
				uint8_t* dstRow = dstBytes + static_cast<size_t>(r) * rowBytes;
				const float* srcRow = depthBuf.data() + static_cast<size_t>(r) * w;
				for (uint32_t c = 0; c < w; ++c)
					dstRow[c] = static_cast<uint8_t>(std::clamp(srcRow[c], 0.0f, 1.0f) * 255.0f + 0.5f);
			}
		}
		return;
	}

	uint32_t comps = 0u;
	bool swapRB = false;
	switch (format) {
		case GL_RGBA: comps = 4u; break;
		case GL_BGRA: comps = 4u; swapRB = true; break;
		case GL_RGB:  comps = 3u; break;
		case GL_BGR:  comps = 3u; swapRB = true; break;
		case GL_RED:  comps = 1u; break;
		default:
			gS.lastError = GL_INVALID_ENUM;
			return;
	}
	if (type != GL_UNSIGNED_BYTE && type != GL_FLOAT) {
		gS.lastError = GL_INVALID_ENUM;
		return;
	}

	// Fast path: packed screen RGBA8 readback (screenshots)
	if (gS.boundReadFbo == 0 && format == GL_RGBA && type == GL_UNSIGNED_BYTE && (w * 4u) % packAlign == 0u) {
		if (!gS.renderer->ReadbackScreenPixels(x, y, w, h, data))
			gS.lastError = GL_INVALID_OPERATION;
		return;
	}

	std::vector<float> rgbaFloat;
	if (gS.boundReadFbo != 0) {
		auto fit = gS.fbos.find(gS.boundReadFbo);
		if (fit == gS.fbos.end() || fit->second.colorTexId == 0) {
			gS.lastError = GL_INVALID_OPERATION;
			return;
		}
		auto tit = gS.textures.find(fit->second.colorTexId);
		if (tit == gS.textures.end()) {
			gS.lastError = GL_INVALID_OPERATION;
			return;
		}
		const uint32_t srcMip = static_cast<uint32_t>(std::max(0, fit->second.colorMip));
		const uint32_t srcLay = static_cast<uint32_t>(std::max(0, fit->second.colorLayer));
		uint32_t srcSlot = tit->second.bindlessSlot;
		if (tit->second.target == GL_TEXTURE_2D_ARRAY) {
			if (srcLay >= tit->second.layerSlots.size()) {
				gS.lastError = GL_INVALID_OPERATION;
				return;
			}
			srcSlot = tit->second.layerSlots[srcLay];
		}
		auto& tc = gS.renderer->GetTextureCache();
		if (srcSlot < VkTextureCache::FIRST_DYNAMIC_SLOT || srcSlot >= tc.slots.size()) {
			gS.lastError = GL_INVALID_OPERATION;
			return;
		}
		const VkImageObj& srcImg = tc.slots[srcSlot].image;
		if (!gS.renderer->ReadbackImagePixels(srcImg.image, srcImg.format, srcImg.extent, srcMip,
				x, y, w, h, false, true, rgbaFloat)) {
			gS.lastError = GL_INVALID_OPERATION;
			return;
		}
	} else {
		std::vector<uint8_t> tmp(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 0u);
		if (!gS.renderer->ReadbackScreenPixels(x, y, w, h, tmp.data())) {
			gS.lastError = GL_INVALID_OPERATION;
			return;
		}
		const size_t pxCount = static_cast<size_t>(w) * static_cast<size_t>(h);
		rgbaFloat.resize(pxCount * 4u);
		constexpr float inv255 = 1.0f / 255.0f;
		for (size_t i = 0; i < pxCount * 4u; ++i)
			rgbaFloat[i] = static_cast<float>(tmp[i]) * inv255;
	}

	const size_t elemSize = (type == GL_FLOAT) ? sizeof(float) : sizeof(uint8_t);
	const size_t rowBytes = ((static_cast<size_t>(w) * comps * elemSize + packAlign - 1u) / packAlign) * packAlign;
	auto* dstBytes = static_cast<uint8_t*>(data);
	const uint32_t chIdx[4] = { swapRB ? 2u : 0u, 1u, swapRB ? 0u : 2u, 3u };
	for (uint32_t r = 0; r < h; ++r) {
		const float* srcRow = rgbaFloat.data() + static_cast<size_t>(r) * w * 4u;
		if (type == GL_FLOAT) {
			auto* dstRow = reinterpret_cast<float*>(dstBytes + static_cast<size_t>(r) * rowBytes);
			for (uint32_t col = 0; col < w; ++col) {
				for (uint32_t c = 0; c < comps; ++c)
					dstRow[static_cast<size_t>(col) * comps + c] = srcRow[static_cast<size_t>(col) * 4u + chIdx[c]];
			}
		} else {
			uint8_t* dstRow = dstBytes + static_cast<size_t>(r) * rowBytes;
			for (uint32_t col = 0; col < w; ++col) {
				for (uint32_t c = 0; c < comps; ++c) {
					const float v = std::clamp(srcRow[static_cast<size_t>(col) * 4u + chIdx[c]], 0.0f, 1.0f);
					dstRow[static_cast<size_t>(col) * comps + c] = static_cast<uint8_t>(v * 255.0f + 0.5f);
				}
			}
		}
	}
}

static void InstallAllNoopStubs()
{
	// Initialize EVERY GLAD function pointer to a safe no-op first so zero null derefs can ever happen!
	glad_glActiveTexture = MakeNoopStub(glad_glActiveTexture);
	glad_glAlphaFunc = MakeNoopStub(glad_glAlphaFunc);
	glad_glAttachShader = MakeNoopStub(glad_glAttachShader);
	glad_glBegin = MakeNoopStub(glad_glBegin);
	glad_glBeginConditionalRender = MakeNoopStub(glad_glBeginConditionalRender);
	glad_glBeginQuery = MakeNoopStub(glad_glBeginQuery);
	glad_glBindAttribLocation = MakeNoopStub(glad_glBindAttribLocation);
	glad_glBindFragDataLocation = MakeNoopStub(glad_glBindFragDataLocation);
	glad_glBindBuffer = MakeNoopStub(glad_glBindBuffer);
	glad_glBindBufferBase = MakeNoopStub(glad_glBindBufferBase);
	glad_glBindBufferRange = MakeNoopStub(glad_glBindBufferRange);
	glad_glBindFramebuffer = MakeNoopStub(glad_glBindFramebuffer);
	glad_glBindImageTexture = MakeNoopStub(glad_glBindImageTexture);
	glad_glBindRenderbuffer = MakeNoopStub(glad_glBindRenderbuffer);
	glad_glBindTexture = MakeNoopStub(glad_glBindTexture);
	glad_glBindVertexArray = MakeNoopStub(glad_glBindVertexArray);
	glad_glBlendColor = MakeNoopStub(glad_glBlendColor);
	glad_glBlendEquation = MakeNoopStub(glad_glBlendEquation);
	glad_glBlendEquationSeparate = MakeNoopStub(glad_glBlendEquationSeparate);
	glad_glBlendFunc = MakeNoopStub(glad_glBlendFunc);
	glad_glBlendFuncSeparate = MakeNoopStub(glad_glBlendFuncSeparate);
	glad_glBlendFuncSeparatei = MakeNoopStub(glad_glBlendFuncSeparatei);
	glad_glBlitFramebuffer = MakeNoopStub(glad_glBlitFramebuffer);
	glad_glBufferData = MakeNoopStub(glad_glBufferData);
	glad_glBufferStorage = MakeNoopStub(glad_glBufferStorage);
	glad_glBufferSubData = MakeNoopStub(glad_glBufferSubData);
	glad_glCallList = MakeNoopStub(glad_glCallList);
	glad_glCheckFramebufferStatus = MakeNoopStub(glad_glCheckFramebufferStatus);
	glad_glClear = MakeNoopStub(glad_glClear);
	glad_glClearAccum = MakeNoopStub(glad_glClearAccum);
	glad_glClearBufferData = MakeNoopStub(glad_glClearBufferData);
	glad_glClearBufferuiv = MakeNoopStub(glad_glClearBufferuiv);
	glad_glClearBufferiv = MakeNoopStub(glad_glClearBufferiv);
	glad_glClearBufferfv = MakeNoopStub(glad_glClearBufferfv);
	glad_glClearColor = MakeNoopStub(glad_glClearColor);
	glad_glClearDepth = MakeNoopStub(glad_glClearDepth);
	glad_glClearStencil = MakeNoopStub(glad_glClearStencil);
	glad_glClientActiveTexture = MakeNoopStub(glad_glClientActiveTexture);
	glad_glClientWaitSync = MakeNoopStub(glad_glClientWaitSync);
	glad_glClipControl = MakeNoopStub(glad_glClipControl);
	glad_glClipPlane = MakeNoopStub(glad_glClipPlane);
	glad_glColor3f = MakeNoopStub(glad_glColor3f);
	glad_glColor3fv = MakeNoopStub(glad_glColor3fv);
	glad_glColor3ub = MakeNoopStub(glad_glColor3ub);
	glad_glColor3ubv = MakeNoopStub(glad_glColor3ubv);
	glad_glColor4f = MakeNoopStub(glad_glColor4f);
	glad_glColor4fv = MakeNoopStub(glad_glColor4fv);
	glad_glColor4ub = MakeNoopStub(glad_glColor4ub);
	glad_glColor4ubv = MakeNoopStub(glad_glColor4ubv);
	glad_glColorMask = MakeNoopStub(glad_glColorMask);
	glad_glColorMaski = MakeNoopStub(glad_glColorMaski);
	glad_glColorPointer = MakeNoopStub(glad_glColorPointer);
	glad_glCompileShader = MakeNoopStub(glad_glCompileShader);
	glad_glCompressedTexImage2D = MakeNoopStub(glad_glCompressedTexImage2D);
	glad_glCompressedTexImage3D = MakeNoopStub(glad_glCompressedTexImage3D);
	glad_glCompressedTexSubImage1D = MakeNoopStub(glad_glCompressedTexSubImage1D);
	glad_glCompressedTexSubImage2D = MakeNoopStub(glad_glCompressedTexSubImage2D);
	glad_glCompressedTexSubImage3D = MakeNoopStub(glad_glCompressedTexSubImage3D);
	glad_glCopyBufferSubData = MakeNoopStub(glad_glCopyBufferSubData);
	glad_glCopyImageSubData = MakeNoopStub(glad_glCopyImageSubData);
	glad_glCopyTexImage2D = MakeNoopStub(glad_glCopyTexImage2D);
	glad_glCopyTexSubImage2D = MakeNoopStub(glad_glCopyTexSubImage2D);
	glad_glCopyTexSubImage3D = MakeNoopStub(glad_glCopyTexSubImage3D);
	glad_glCreateProgram = MakeNoopStub(glad_glCreateProgram);
	glad_glCreateShader = MakeNoopStub(glad_glCreateShader);
	glad_glCullFace = MakeNoopStub(glad_glCullFace);
	glad_glDebugMessageCallback = MakeNoopStub(glad_glDebugMessageCallback);
	glad_glDebugMessageControl = MakeNoopStub(glad_glDebugMessageControl);
	glad_glDeleteBuffers = MakeNoopStub(glad_glDeleteBuffers);
	glad_glDeleteFramebuffers = MakeNoopStub(glad_glDeleteFramebuffers);
	glad_glDeleteLists = MakeNoopStub(glad_glDeleteLists);
	glad_glDeleteProgram = MakeNoopStub(glad_glDeleteProgram);
	glad_glDeleteQueries = MakeNoopStub(glad_glDeleteQueries);
	glad_glDeleteRenderbuffers = MakeNoopStub(glad_glDeleteRenderbuffers);
	glad_glDeleteShader = MakeNoopStub(glad_glDeleteShader);
	glad_glDeleteSync = MakeNoopStub(glad_glDeleteSync);
	glad_glDeleteTextures = MakeNoopStub(glad_glDeleteTextures);
	glad_glDeleteVertexArrays = MakeNoopStub(glad_glDeleteVertexArrays);
	glad_glDepthFunc = MakeNoopStub(glad_glDepthFunc);
	glad_glDepthMask = MakeNoopStub(glad_glDepthMask);
	glad_glDepthRange = MakeNoopStub(glad_glDepthRange);
	glad_glDepthRangef = MakeNoopStub(glad_glDepthRangef);
	glad_glDetachShader = MakeNoopStub(glad_glDetachShader);
	glad_glDisable = MakeNoopStub(glad_glDisable);
	glad_glDisableClientState = MakeNoopStub(glad_glDisableClientState);
	glad_glDisableVertexAttribArray = MakeNoopStub(glad_glDisableVertexAttribArray);
	glad_glDispatchCompute = MakeNoopStub(glad_glDispatchCompute);
	glad_glDrawArrays = MakeNoopStub(glad_glDrawArrays);
	glad_glDrawArraysInstanced = MakeNoopStub(glad_glDrawArraysInstanced);
	glad_glDrawArraysInstancedBaseInstance = MakeNoopStub(glad_glDrawArraysInstancedBaseInstance);
	glad_glDrawBuffer = MakeNoopStub(glad_glDrawBuffer);
	glad_glDrawBuffers = MakeNoopStub(glad_glDrawBuffers);
	glad_glDrawElements = MakeNoopStub(glad_glDrawElements);
	glad_glDrawElementsBaseVertex = MakeNoopStub(glad_glDrawElementsBaseVertex);
	glad_glDrawElementsIndirect = MakeNoopStub(glad_glDrawElementsIndirect);
	glad_glDrawElementsInstanced = MakeNoopStub(glad_glDrawElementsInstanced);
	glad_glDrawElementsInstancedBaseInstance = MakeNoopStub(glad_glDrawElementsInstancedBaseInstance);
	glad_glDrawElementsInstancedBaseVertex = MakeNoopStub(glad_glDrawElementsInstancedBaseVertex);
	glad_glDrawElementsInstancedBaseVertexBaseInstance = MakeNoopStub(glad_glDrawElementsInstancedBaseVertexBaseInstance);
	glad_glDrawRangeElements = MakeNoopStub(glad_glDrawRangeElements);
	glad_glEdgeFlag = MakeNoopStub(glad_glEdgeFlag);
	glad_glEnable = MakeNoopStub(glad_glEnable);
	glad_glEnableClientState = MakeNoopStub(glad_glEnableClientState);
	glad_glEnableVertexAttribArray = MakeNoopStub(glad_glEnableVertexAttribArray);
	glad_glEnd = MakeNoopStub(glad_glEnd);
	glad_glEndConditionalRender = MakeNoopStub(glad_glEndConditionalRender);
	glad_glEndList = MakeNoopStub(glad_glEndList);
	glad_glEndQuery = MakeNoopStub(glad_glEndQuery);
	glad_glEvalCoord1f = MakeNoopStub(glad_glEvalCoord1f);
	glad_glEvalCoord2f = MakeNoopStub(glad_glEvalCoord2f);
	glad_glEvalMesh1 = MakeNoopStub(glad_glEvalMesh1);
	glad_glEvalMesh2 = MakeNoopStub(glad_glEvalMesh2);
	glad_glEvalPoint1 = MakeNoopStub(glad_glEvalPoint1);
	glad_glEvalPoint2 = MakeNoopStub(glad_glEvalPoint2);
	glad_glFenceSync = MakeNoopStub(glad_glFenceSync);
	glad_glFinish = MakeNoopStub(glad_glFinish);
	glad_glFlush = MakeNoopStub(glad_glFlush);
	glad_glFlushMappedBufferRange = MakeNoopStub(glad_glFlushMappedBufferRange);
	glad_glFogCoordf = MakeNoopStub(glad_glFogCoordf);
	glad_glFogf = MakeNoopStub(glad_glFogf);
	glad_glFogfv = MakeNoopStub(glad_glFogfv);
	glad_glFogi = MakeNoopStub(glad_glFogi);
	glad_glFramebufferRenderbuffer = MakeNoopStub(glad_glFramebufferRenderbuffer);
	glad_glFramebufferTexture = MakeNoopStub(glad_glFramebufferTexture);
	glad_glFramebufferTexture1D = MakeNoopStub(glad_glFramebufferTexture1D);
	glad_glFramebufferTexture2D = MakeNoopStub(glad_glFramebufferTexture2D);
	glad_glFramebufferTexture3D = MakeNoopStub(glad_glFramebufferTexture3D);
	glad_glFramebufferTextureLayer = MakeNoopStub(glad_glFramebufferTextureLayer);
	glad_glFrontFace = MakeNoopStub(glad_glFrontFace);
	glad_glFrustum = MakeNoopStub(glad_glFrustum);
	glad_glGenBuffers = MakeNoopStub(glad_glGenBuffers);
	glad_glGenFramebuffers = MakeNoopStub(glad_glGenFramebuffers);
	glad_glGenLists = MakeNoopStub(glad_glGenLists);
	glad_glGenQueries = MakeNoopStub(glad_glGenQueries);
	glad_glGenRenderbuffers = MakeNoopStub(glad_glGenRenderbuffers);
	glad_glGenTextures = MakeNoopStub(glad_glGenTextures);
	glad_glGenVertexArrays = MakeNoopStub(glad_glGenVertexArrays);
	glad_glGenerateMipmap = MakeNoopStub(glad_glGenerateMipmap);
	glad_glGetActiveAttrib = MakeNoopStub(glad_glGetActiveAttrib);
	glad_glGetActiveUniform = MakeNoopStub(glad_glGetActiveUniform);
	glad_glGetActiveUniformsiv = MakeNoopStub(glad_glGetActiveUniformsiv);
	glad_glGetAttribLocation = MakeNoopStub(glad_glGetAttribLocation);
	glad_glGetBooleanv = MakeNoopStub(glad_glGetBooleanv);
	glad_glGetBufferParameteriv = MakeNoopStub(glad_glGetBufferParameteriv);
	glad_glGetBufferSubData = MakeNoopStub(glad_glGetBufferSubData);
	glad_glGetCompressedTexImage = MakeNoopStub(glad_glGetCompressedTexImage);
	glad_glGetError = MakeNoopStub(glad_glGetError);
	glad_glGetFloatv = MakeNoopStub(glad_glGetFloatv);
	glad_glGetFramebufferAttachmentParameteriv = MakeNoopStub(glad_glGetFramebufferAttachmentParameteriv);
	glad_glGetFramebufferParameteriv = MakeNoopStub(glad_glGetFramebufferParameteriv);
	glad_glGetInteger64v = MakeNoopStub(glad_glGetInteger64v);
	glad_glGetIntegeri_v = MakeNoopStub(glad_glGetIntegeri_v);
	glad_glGetIntegerv = MakeNoopStub(glad_glGetIntegerv);
	glad_glGetProgramInfoLog = MakeNoopStub(glad_glGetProgramInfoLog);
	glad_glGetProgramiv = MakeNoopStub(glad_glGetProgramiv);
	glad_glGetQueryObjectiv = MakeNoopStub(glad_glGetQueryObjectiv);
	glad_glGetQueryObjectui64v = MakeNoopStub(glad_glGetQueryObjectui64v);
	glad_glGetQueryObjectuiv = MakeNoopStub(glad_glGetQueryObjectuiv);
	glad_glGetQueryiv = MakeNoopStub(glad_glGetQueryiv);
	glad_glGetRenderbufferParameteriv = MakeNoopStub(glad_glGetRenderbufferParameteriv);
	glad_glGetShaderInfoLog = MakeNoopStub(glad_glGetShaderInfoLog);
	glad_glGetShaderSource = MakeNoopStub(glad_glGetShaderSource);
	glad_glGetShaderiv = MakeNoopStub(glad_glGetShaderiv);
	glad_glGetString = MakeNoopStub(glad_glGetString);
	glad_glGetStringi = MakeNoopStub(glad_glGetStringi);
	glad_glGetSubroutineIndex = MakeNoopStub(glad_glGetSubroutineIndex);
	glad_glGetTexImage = MakeNoopStub(glad_glGetTexImage);
	glad_glGetTexLevelParameteriv = MakeNoopStub(glad_glGetTexLevelParameteriv);
	glad_glGetTextureSubImage = MakeNoopStub(glad_glGetTextureSubImage);
	glad_glGetUniformLocation = MakeNoopStub(glad_glGetUniformLocation);
	glad_glGetUniformfv = MakeNoopStub(glad_glGetUniformfv);
	glad_glGetUniformiv = MakeNoopStub(glad_glGetUniformiv);
	glad_glGetUniformuiv = MakeNoopStub(glad_glGetUniformuiv);
	glad_glHint = MakeNoopStub(glad_glHint);
	glad_glInitNames = MakeNoopStub(glad_glInitNames);
	glad_glInvalidateBufferData = MakeNoopStub(glad_glInvalidateBufferData);
	glad_glIsBuffer = MakeNoopStub(glad_glIsBuffer);
	glad_glIsEnabled = MakeNoopStub(glad_glIsEnabled);
	glad_glIsFramebuffer = MakeNoopStub(glad_glIsFramebuffer);
	glad_glIsProgram = MakeNoopStub(glad_glIsProgram);
	glad_glIsRenderbuffer = MakeNoopStub(glad_glIsRenderbuffer);
	glad_glIsShader = MakeNoopStub(glad_glIsShader);
	glad_glIsSync = MakeNoopStub(glad_glIsSync);
	glad_glIsTexture = MakeNoopStub(glad_glIsTexture);
	glad_glLightModelfv = MakeNoopStub(glad_glLightModelfv);
	glad_glLightModeli = MakeNoopStub(glad_glLightModeli);
	glad_glLightf = MakeNoopStub(glad_glLightf);
	glad_glLightfv = MakeNoopStub(glad_glLightfv);
	glad_glLineStipple = MakeNoopStub(glad_glLineStipple);
	glad_glLineWidth = MakeNoopStub(glad_glLineWidth);
	glad_glLinkProgram = MakeNoopStub(glad_glLinkProgram);
	glad_glLoadIdentity = MakeNoopStub(glad_glLoadIdentity);
	glad_glLoadMatrixd = MakeNoopStub(glad_glLoadMatrixd);
	glad_glLoadMatrixf = MakeNoopStub(glad_glLoadMatrixf);
	glad_glLoadName = MakeNoopStub(glad_glLoadName);
	glad_glLogicOp = MakeNoopStub(glad_glLogicOp);
	glad_glMap1f = MakeNoopStub(glad_glMap1f);
	glad_glMap2f = MakeNoopStub(glad_glMap2f);
	glad_glMapBuffer = MakeNoopStub(glad_glMapBuffer);
	glad_glMapBufferRange = MakeNoopStub(glad_glMapBufferRange);
	glad_glMapGrid1f = MakeNoopStub(glad_glMapGrid1f);
	glad_glMapGrid2f = MakeNoopStub(glad_glMapGrid2f);
	glad_glMaterialf = MakeNoopStub(glad_glMaterialf);
	glad_glMaterialfv = MakeNoopStub(glad_glMaterialfv);
	glad_glMatrixMode = MakeNoopStub(glad_glMatrixMode);
	glad_glMemoryBarrier = MakeNoopStub(glad_glMemoryBarrier);
	glad_glMinSampleShading = MakeNoopStub(glad_glMinSampleShading);
	glad_glMultMatrixd = MakeNoopStub(glad_glMultMatrixd);
	glad_glMultMatrixf = MakeNoopStub(glad_glMultMatrixf);
	glad_glMultiDrawElementsIndirect = MakeNoopStub(glad_glMultiDrawElementsIndirect);
	glad_glMultiTexCoord1f = MakeNoopStub(glad_glMultiTexCoord1f);
	glad_glMultiTexCoord2f = MakeNoopStub(glad_glMultiTexCoord2f);
	glad_glMultiTexCoord2i = MakeNoopStub(glad_glMultiTexCoord2i);
	glad_glMultiTexCoord2iv = MakeNoopStub(glad_glMultiTexCoord2iv);
	glad_glMultiTexCoord3f = MakeNoopStub(glad_glMultiTexCoord3f);
	glad_glMultiTexCoord4f = MakeNoopStub(glad_glMultiTexCoord4f);
	glad_glNewList = MakeNoopStub(glad_glNewList);
	glad_glNormal3f = MakeNoopStub(glad_glNormal3f);
	glad_glNormal3fv = MakeNoopStub(glad_glNormal3fv);
	glad_glNormalPointer = MakeNoopStub(glad_glNormalPointer);
	glad_glObjectLabel = MakeNoopStub(glad_glObjectLabel);
	glad_glOrtho = MakeNoopStub(glad_glOrtho);
	glad_glPatchParameterfv = MakeNoopStub(glad_glPatchParameterfv);
	glad_glPatchParameteri = MakeNoopStub(glad_glPatchParameteri);
	glad_glPixelStorei = MakeNoopStub(glad_glPixelStorei);
	glad_glPointParameterf = MakeNoopStub(glad_glPointParameterf);
	glad_glPointParameterfv = MakeNoopStub(glad_glPointParameterfv);
	glad_glPointSize = MakeNoopStub(glad_glPointSize);
	glad_glPolygonMode = MakeNoopStub(glad_glPolygonMode);
	glad_glPolygonOffset = MakeNoopStub(glad_glPolygonOffset);
	glad_glPopAttrib = MakeNoopStub(glad_glPopAttrib);
	glad_glPopDebugGroup = MakeNoopStub(glad_glPopDebugGroup);
	glad_glPopMatrix = MakeNoopStub(glad_glPopMatrix);
	glad_glPopName = MakeNoopStub(glad_glPopName);
	glad_glPrimitiveRestartIndex = MakeNoopStub(glad_glPrimitiveRestartIndex);
	glad_glProgramParameteri = MakeNoopStub(glad_glProgramParameteri);
	glad_glPushAttrib = MakeNoopStub(glad_glPushAttrib);
	glad_glPushDebugGroup = MakeNoopStub(glad_glPushDebugGroup);
	glad_glPushMatrix = MakeNoopStub(glad_glPushMatrix);
	glad_glPushName = MakeNoopStub(glad_glPushName);
	glad_glQueryCounter = MakeNoopStub(glad_glQueryCounter);
	glad_glReadBuffer = MakeNoopStub(glad_glReadBuffer);
	glad_glReadPixels = MakeNoopStub(glad_glReadPixels);
	glad_glRectf = MakeNoopStub(glad_glRectf);
	glad_glRenderMode = MakeNoopStub(glad_glRenderMode);
	glad_glRenderbufferStorage = MakeNoopStub(glad_glRenderbufferStorage);
	glad_glRenderbufferStorageMultisample = MakeNoopStub(glad_glRenderbufferStorageMultisample);
	glad_glRotatef = MakeNoopStub(glad_glRotatef);
	glad_glScalef = MakeNoopStub(glad_glScalef);
	glad_glScissor = MakeNoopStub(glad_glScissor);
	glad_glSecondaryColor3f = MakeNoopStub(glad_glSecondaryColor3f);
	glad_glSelectBuffer = MakeNoopStub(glad_glSelectBuffer);
	glad_glShadeModel = MakeNoopStub(glad_glShadeModel);
	glad_glShaderSource = MakeNoopStub(glad_glShaderSource);
	glad_glStencilFunc = MakeNoopStub(glad_glStencilFunc);
	glad_glStencilFuncSeparate = MakeNoopStub(glad_glStencilFuncSeparate);
	glad_glStencilMask = MakeNoopStub(glad_glStencilMask);
	glad_glStencilMaskSeparate = MakeNoopStub(glad_glStencilMaskSeparate);
	glad_glStencilOp = MakeNoopStub(glad_glStencilOp);
	glad_glStencilOpSeparate = MakeNoopStub(glad_glStencilOpSeparate);
	glad_glTexCoord1f = MakeNoopStub(glad_glTexCoord1f);
	glad_glTexCoord2f = MakeNoopStub(glad_glTexCoord2f);
	glad_glTexCoord2fv = MakeNoopStub(glad_glTexCoord2fv);
	glad_glTexCoord2i = MakeNoopStub(glad_glTexCoord2i);
	glad_glTexCoord3f = MakeNoopStub(glad_glTexCoord3f);
	glad_glTexCoord4f = MakeNoopStub(glad_glTexCoord4f);
	glad_glTexCoord4fv = MakeNoopStub(glad_glTexCoord4fv);
	glad_glTexCoordPointer = MakeNoopStub(glad_glTexCoordPointer);
	glad_glTexEnvf = MakeNoopStub(glad_glTexEnvf);
	glad_glTexEnvfv = MakeNoopStub(glad_glTexEnvfv);
	glad_glTexEnvi = MakeNoopStub(glad_glTexEnvi);
	glad_glTexGenf = MakeNoopStub(glad_glTexGenf);
	glad_glTexGenfv = MakeNoopStub(glad_glTexGenfv);
	glad_glTexGeni = MakeNoopStub(glad_glTexGeni);
	glad_glTexImage1D = MakeNoopStub(glad_glTexImage1D);
	glad_glTexImage2D = MakeNoopStub(glad_glTexImage2D);
	glad_glTexImage2DMultisample = MakeNoopStub(glad_glTexImage2DMultisample);
	glad_glTexImage3D = MakeNoopStub(glad_glTexImage3D);
	glad_glTexParameterf = MakeNoopStub(glad_glTexParameterf);
	glad_glTexParameterfv = MakeNoopStub(glad_glTexParameterfv);
	glad_glTexParameteri = MakeNoopStub(glad_glTexParameteri);
	glad_glTexParameteriv = MakeNoopStub(glad_glTexParameteriv);
	glad_glTexStorage2D = MakeNoopStub(glad_glTexStorage2D);
	glad_glTexStorage3D = MakeNoopStub(glad_glTexStorage3D);
	glad_glTexSubImage2D = MakeNoopStub(glad_glTexSubImage2D);
	glad_glTexSubImage3D = MakeNoopStub(glad_glTexSubImage3D);
	glad_glTexSubImage3DEXT = MakeNoopStub(glad_glTexSubImage3DEXT);
	glad_glTranslatef = MakeNoopStub(glad_glTranslatef);
	glad_glUniform1f = MakeNoopStub(glad_glUniform1f);
	glad_glUniform1fv = MakeNoopStub(glad_glUniform1fv);
	glad_glUniform1i = MakeNoopStub(glad_glUniform1i);
	glad_glUniform1iv = MakeNoopStub(glad_glUniform1iv);
	glad_glUniform1uiv = MakeNoopStub(glad_glUniform1uiv);
	glad_glUniform2f = MakeNoopStub(glad_glUniform2f);
	glad_glUniform2fv = MakeNoopStub(glad_glUniform2fv);
	glad_glUniform2i = MakeNoopStub(glad_glUniform2i);
	glad_glUniform2iv = MakeNoopStub(glad_glUniform2iv);
	glad_glUniform2uiv = MakeNoopStub(glad_glUniform2uiv);
	glad_glUniform3f = MakeNoopStub(glad_glUniform3f);
	glad_glUniform3fv = MakeNoopStub(glad_glUniform3fv);
	glad_glUniform3i = MakeNoopStub(glad_glUniform3i);
	glad_glUniform3iv = MakeNoopStub(glad_glUniform3iv);
	glad_glUniform3uiv = MakeNoopStub(glad_glUniform3uiv);
	glad_glUniform4f = MakeNoopStub(glad_glUniform4f);
	glad_glUniform4fv = MakeNoopStub(glad_glUniform4fv);
	glad_glUniform4i = MakeNoopStub(glad_glUniform4i);
	glad_glUniform4iv = MakeNoopStub(glad_glUniform4iv);
	glad_glUniform4uiv = MakeNoopStub(glad_glUniform4uiv);
	glad_glUniformMatrix2fv = MakeNoopStub(glad_glUniformMatrix2fv);
	glad_glUniformMatrix3fv = MakeNoopStub(glad_glUniformMatrix3fv);
	glad_glUniformMatrix4fv = MakeNoopStub(glad_glUniformMatrix4fv);
	glad_glUniformSubroutinesuiv = MakeNoopStub(glad_glUniformSubroutinesuiv);
	glad_glUnmapBuffer = MakeNoopStub(glad_glUnmapBuffer);
	glad_glUseProgram = MakeNoopStub(glad_glUseProgram);
	glad_glValidateProgram = MakeNoopStub(glad_glValidateProgram);
	glad_glVertex2f = MakeNoopStub(glad_glVertex2f);
	glad_glVertex3f = MakeNoopStub(glad_glVertex3f);
	glad_glVertex3fv = MakeNoopStub(glad_glVertex3fv);
	glad_glVertex4f = MakeNoopStub(glad_glVertex4f);
	glad_glVertexAttribDivisor = MakeNoopStub(glad_glVertexAttribDivisor);
	glad_glVertexAttribIPointer = MakeNoopStub(glad_glVertexAttribIPointer);
	glad_glVertexAttribPointer = MakeNoopStub(glad_glVertexAttribPointer);
	glad_glVertexPointer = MakeNoopStub(glad_glVertexPointer);
	glad_glViewport = MakeNoopStub(glad_glViewport);

	// EXT / ARB aliases
	glad_glActiveTextureARB = MakeNoopStub(glad_glActiveTextureARB);
	glad_glClientActiveTextureARB = MakeNoopStub(glad_glClientActiveTextureARB);
	glad_glMultiTexCoord2fARB = MakeNoopStub(glad_glMultiTexCoord2fARB);
	glad_glMultiTexCoord2iARB = MakeNoopStub(glad_glMultiTexCoord2iARB);
	glad_glMultiTexCoord2ivARB = MakeNoopStub(glad_glMultiTexCoord2ivARB);
	glad_glCompressedTexImage2DARB = MakeNoopStub(glad_glCompressedTexImage2DARB);
	glad_glCompressedTexImage3DARB = MakeNoopStub(glad_glCompressedTexImage3DARB);
	glad_glCompressedTexSubImage2DARB = MakeNoopStub(glad_glCompressedTexSubImage2DARB);
	glad_glCompressedTexSubImage3DARB = MakeNoopStub(glad_glCompressedTexSubImage3DARB);
	glad_glTexImage3DEXT = MakeNoopStub(glad_glTexImage3DEXT);
	glad_glBindBufferARB = MakeNoopStub(glad_glBindBufferARB);
	glad_glDeleteBuffersARB = MakeNoopStub(glad_glDeleteBuffersARB);
	glad_glGenBuffersARB = MakeNoopStub(glad_glGenBuffersARB);
	glad_glBufferDataARB = MakeNoopStub(glad_glBufferDataARB);
	glad_glVertexAttribPointerARB = MakeNoopStub(glad_glVertexAttribPointerARB);
	glad_glEnableVertexAttribArrayARB = MakeNoopStub(glad_glEnableVertexAttribArrayARB);
	glad_glDisableVertexAttribArrayARB = MakeNoopStub(glad_glDisableVertexAttribArrayARB);
	glad_glBindAttribLocationARB = MakeNoopStub(glad_glBindAttribLocationARB);
	glad_glGetAttribLocationARB = MakeNoopStub(glad_glGetAttribLocationARB);
	glad_glBlitFramebufferEXT = MakeNoopStub(glad_glBlitFramebufferEXT);
	glad_glRenderbufferStorageMultisampleEXT = MakeNoopStub(glad_glRenderbufferStorageMultisampleEXT);
	glad_glIsRenderbufferEXT = MakeNoopStub(glad_glIsRenderbufferEXT);
	glad_glBindRenderbufferEXT = MakeNoopStub(glad_glBindRenderbufferEXT);
	glad_glDeleteRenderbuffersEXT = MakeNoopStub(glad_glDeleteRenderbuffersEXT);
	glad_glGenRenderbuffersEXT = MakeNoopStub(glad_glGenRenderbuffersEXT);
	glad_glRenderbufferStorageEXT = MakeNoopStub(glad_glRenderbufferStorageEXT);
	glad_glGetRenderbufferParameterivEXT = MakeNoopStub(glad_glGetRenderbufferParameterivEXT);
	glad_glIsFramebufferEXT = MakeNoopStub(glad_glIsFramebufferEXT);
	glad_glBindFramebufferEXT = MakeNoopStub(glad_glBindFramebufferEXT);
	glad_glDeleteFramebuffersEXT = MakeNoopStub(glad_glDeleteFramebuffersEXT);
	glad_glGenFramebuffersEXT = MakeNoopStub(glad_glGenFramebuffersEXT);
	glad_glFramebufferTexture1DEXT = MakeNoopStub(glad_glFramebufferTexture1DEXT);
	glad_glFramebufferTexture2DEXT = MakeNoopStub(glad_glFramebufferTexture2DEXT);
	glad_glFramebufferTexture3DEXT = MakeNoopStub(glad_glFramebufferTexture3DEXT);
	glad_glFramebufferTextureEXT = MakeNoopStub(glad_glFramebufferTextureEXT);
	glad_glFramebufferTextureLayerEXT = MakeNoopStub(glad_glFramebufferTextureLayerEXT);
	glad_glFramebufferRenderbufferEXT = MakeNoopStub(glad_glFramebufferRenderbufferEXT);
	glad_glGetFramebufferAttachmentParameterivEXT = MakeNoopStub(glad_glGetFramebufferAttachmentParameterivEXT);
	glad_glCheckFramebufferStatusEXT = MakeNoopStub(glad_glCheckFramebufferStatusEXT);
	glad_glGenerateMipmapEXT = MakeNoopStub(glad_glGenerateMipmapEXT);
	glad_glDrawBuffersARB = MakeNoopStub(glad_glDrawBuffersARB);
}

} // anonymous namespace

void Install(CVkRenderer* renderer)
{
	gS.Reset();
	gS.renderer = renderer;
	gS.active = true;

	if (renderer && renderer->GetContext().initialized) {
		const auto& props = renderer->GetContext().deviceProps;
		switch (props.vendorID) {
			case 0x10DE: gS.vendorStr = "NVIDIA Corporation"; break;
			case 0x1002: gS.vendorStr = "AMD"; break;
			case 0x8086: gS.vendorStr = "Intel"; break;
			default:     gS.vendorStr = "Vulkan"; break;
		}
		gS.rendererStr = std::string("Vulkan 1.4 (") + props.deviceName + ")";
	}

	// 1. Set GLAD capability flags cleanly (Zero-GL Vulkan 3.3 feature set; GL4 off!)
	GLAD_GL_VERSION_1_0 = 1;
	GLAD_GL_VERSION_1_1 = 1;
	GLAD_GL_VERSION_1_2 = 1;
	GLAD_GL_VERSION_1_3 = 1;
	GLAD_GL_VERSION_1_4 = 1;
	GLAD_GL_VERSION_1_5 = 1;
	GLAD_GL_VERSION_2_0 = 1;
	GLAD_GL_VERSION_2_1 = 1;
	GLAD_GL_VERSION_3_0 = 1;
	GLAD_GL_VERSION_3_1 = 1;
	GLAD_GL_VERSION_3_2 = 1;
	GLAD_GL_VERSION_3_3 = 1;
	GLAD_GL_VERSION_4_0 = 0;
	GLAD_GL_VERSION_4_1 = 0;
	GLAD_GL_VERSION_4_2 = 0;
	GLAD_GL_VERSION_4_3 = 0;
	GLAD_GL_VERSION_4_4 = 0;
	GLAD_GL_VERSION_4_5 = 0;
	GLAD_GL_VERSION_4_6 = 0;

	GLAD_GL_ARB_multitexture = 1;
	GLAD_GL_ARB_texture_env_combine = 1;
	GLAD_GL_ARB_texture_compression = 1;
	GLAD_GL_ARB_texture_float = 1;
	GLAD_GL_ARB_texture_non_power_of_two = 1;
	GLAD_GL_ARB_framebuffer_object = 1;
	GLAD_GL_EXT_framebuffer_object = 1;
	GLAD_GL_EXT_framebuffer_blit = 0;
	GLAD_GL_EXT_texture_array = 1;
	GLAD_GL_EXT_texture_filter_anisotropic = 1;
	GLAD_GL_ARB_vertex_shader = 1;
	GLAD_GL_ARB_fragment_shader = 1;
	GLAD_GL_ARB_vertex_buffer_object = 1;
	GLAD_GL_ARB_vertex_array_object = 1;
	GLAD_GL_ARB_texture_storage = 1;
	GLAD_GL_ARB_explicit_attrib_location = 1;
	GLAD_GL_ARB_clip_control = 1;
	GLAD_GL_EXT_blend_func_separate = 1;
	GLAD_GL_EXT_blend_equation_separate = 1;
	GLAD_GL_ARB_map_buffer_range = 1;
	GLAD_GL_ARB_sync = 1;
	GLAD_GL_ARB_uniform_buffer_object = 1;
	GLAD_GL_NVX_gpu_memory_info = 1;

	const bool hasVkGL4 = IsGL4RuntimeAvailable();
	if (hasVkGL4) {
		gS.versionStr = "4.3.0 Recoil-Vulkan";
		gS.glslVersionStr = "4.30 Recoil-Vulkan";
		GLAD_GL_VERSION_4_0 = 1;
		GLAD_GL_VERSION_4_1 = 1;
		GLAD_GL_VERSION_4_2 = 1;
		GLAD_GL_VERSION_4_3 = 1;
		GLAD_GL_ARB_shading_language_420pack = 1;
		GLAD_GL_ARB_shader_storage_buffer_object = 1;
		GLAD_GL_ARB_instanced_arrays = 1;
		GLAD_GL_ARB_draw_elements_base_vertex = 1;
		GLAD_GL_ARB_multi_draw_indirect = 1;
		GLAD_GL_ARB_base_instance = 1;
		GLAD_GL_ARB_copy_buffer = 1;
		gS.extensions.push_back("GL_ARB_uniform_buffer_object");
		gS.extensions.push_back("GL_ARB_shader_storage_buffer_object");
		gS.extensions.push_back("GL_ARB_shading_language_420pack");
		gS.extensions.push_back("GL_ARB_instanced_arrays");
		gS.extensions.push_back("GL_ARB_draw_elements_base_vertex");
		gS.extensions.push_back("GL_ARB_multi_draw_indirect");
		gS.extensions.push_back("GL_ARB_base_instance");
		gS.extensions.push_back("GL_ARB_copy_buffer");
	} else {
		GLAD_GL_ARB_multi_draw_indirect = 0;
		GLAD_GL_ARB_shader_storage_buffer_object = 0;
	}
	GLAD_GL_ARB_buffer_storage = 0;
	GLAD_GL_EXT_framebuffer_multisample = 0;
	GLAD_GL_ARB_timer_query = 0;
	GLAD_GL_KHR_debug = 0;

	// 2. Populate every GLAD pointer with safe no-ops first
	InstallAllNoopStubs();

	// 3. Install real native-Vulkan implementations!
	glad_glGetString = shim_glGetString;
	glad_glGetStringi = shim_glGetStringi;
	glad_glGetError = shim_glGetError;
	glad_glIsEnabled = shim_glIsEnabled;
	glad_glGetIntegerv = shim_glGetIntegerv;
	glad_glGetFloatv = shim_glGetFloatv;
	glad_glGetBooleanv = shim_glGetBooleanv;

	glad_glViewport = shim_glViewport;
	glad_glScissor = shim_glScissor;
	glad_glEnable = shim_glEnable;
	glad_glDisable = shim_glDisable;
	glad_glBlendFunc = shim_glBlendFunc;
	glad_glBlendFuncSeparate = shim_glBlendFuncSeparate;
	glad_glBlendFuncSeparateEXT = shim_glBlendFuncSeparate;
	glad_glBlendEquation = shim_glBlendEquation;
	glad_glBlendEquationSeparate = shim_glBlendEquationSeparate;
	glad_glBlendEquationSeparateEXT = shim_glBlendEquationSeparate;
	glad_glLogicOp = shim_glLogicOp;
	glad_glDepthMask = shim_glDepthMask;
	glad_glDepthFunc = shim_glDepthFunc;
	glad_glCullFace = shim_glCullFace;
	glad_glFrontFace = shim_glFrontFace;
	glad_glPolygonMode = shim_glPolygonMode;
	glad_glPolygonOffset = shim_glPolygonOffset;
	glad_glLineWidth = shim_glLineWidth;
	glad_glAlphaFunc = shim_glAlphaFunc;
	glad_glStencilFunc = shim_glStencilFunc;
	glad_glStencilFuncSeparate = shim_glStencilFuncSeparate;
	glad_glStencilOp = shim_glStencilOp;
	glad_glStencilOpSeparate = shim_glStencilOpSeparate;
	glad_glStencilMask = shim_glStencilMask;
	glad_glStencilMaskSeparate = shim_glStencilMaskSeparate;
	glad_glClearStencil = shim_glClearStencil;
	glad_glColorMask = shim_glColorMask;
	glad_glClearColor = shim_glClearColor;
	glad_glClearDepth = shim_glClearDepth;
	glad_glClear = shim_glClear;
	glad_glPushAttrib = shim_glPushAttrib;
	glad_glPopAttrib = shim_glPopAttrib;

	glad_glMatrixMode = shim_glMatrixMode;
	glad_glLoadIdentity = shim_glLoadIdentity;
	glad_glLoadMatrixf = shim_glLoadMatrixf;
	glad_glLoadMatrixd = shim_glLoadMatrixd;
	glad_glMultMatrixf = shim_glMultMatrixf;
	glad_glMultMatrixd = shim_glMultMatrixd;
	glad_glPushMatrix = shim_glPushMatrix;
	glad_glPopMatrix = shim_glPopMatrix;
	glad_glTranslatef = shim_glTranslatef;
	glad_glScalef = shim_glScalef;
	glad_glRotatef = shim_glRotatef;
	glad_glOrtho = shim_glOrtho;
	glad_glFrustum = shim_glFrustum;

	glad_glColor3f = shim_glColor3f;
	glad_glColor3fv = shim_glColor3fv;
	glad_glColor4f = shim_glColor4f;
	glad_glColor4fv = shim_glColor4fv;
	glad_glColor3ub = shim_glColor3ub;
	glad_glColor3ubv = shim_glColor3ubv;
	glad_glColor4ub = shim_glColor4ub;
	glad_glColor4ubv = shim_glColor4ubv;
	glad_glTexCoord1f = shim_glTexCoord1f;
	glad_glTexCoord2f = shim_glTexCoord2f;
	glad_glTexCoord2fv = shim_glTexCoord2fv;
	glad_glTexCoord2i = shim_glTexCoord2i;
	glad_glTexCoord3f = shim_glTexCoord3f;
	glad_glTexCoord4f = shim_glTexCoord4f;
	glad_glTexCoord4fv = shim_glTexCoord4fv;
	glad_glMultiTexCoord1f = shim_glMultiTexCoord1f;
	glad_glMultiTexCoord2f = shim_glMultiTexCoord2f;
	glad_glMultiTexCoord3f = shim_glMultiTexCoord3f;
	glad_glMultiTexCoord4f = shim_glMultiTexCoord4f;
	glad_glTexEnvi = shim_glTexEnvi;
	glad_glMultiTexCoord2fARB = shim_glMultiTexCoord2f;
	glad_glBegin = shim_glBegin;
	glad_glEnd = shim_glEnd;
	glad_glVertex2f = shim_glVertex2f;
	glad_glVertex3f = shim_glVertex3f;
	glad_glVertex3fv = shim_glVertex3fv;
	glad_glVertex4f = shim_glVertex4f;
	glad_glRectf = shim_glRectf;

	glad_glPixelStorei = shim_glPixelStorei;
	glad_glActiveTexture = shim_glActiveTexture;
	glad_glActiveTextureARB = shim_glActiveTexture;
	glad_glGenTextures = shim_glGenTextures;
	glad_glDeleteTextures = shim_glDeleteTextures;
	glad_glIsTexture = shim_glIsTexture;
	glad_glBindTexture = shim_glBindTexture;
	glad_glTexStorage2D = shim_glTexStorage2D;
	glad_glTexStorage3D = shim_glTexStorage3D;
	glad_glTexImage2D = shim_glTexImage2D;
	glad_glTexImage3D = shim_glTexImage3D;
	glad_glTexImage3DEXT = shim_glTexImage3DEXT;
	glad_glTexSubImage2D = shim_glTexSubImage2D;
	glad_glTexSubImage3D = shim_glTexSubImage3D;
	glad_glTexSubImage3DEXT = shim_glTexSubImage3D;
	glad_glCopyTexImage2D = shim_glCopyTexImage2D;
	glad_glCopyTexSubImage2D = shim_glCopyTexSubImage2D;
	glad_glCompressedTexImage2D = shim_glCompressedTexImage2D;
	glad_glCompressedTexImage2DARB = shim_glCompressedTexImage2D;
	glad_glCompressedTexImage3D = shim_glCompressedTexImage3D;
	glad_glCompressedTexImage3DARB = shim_glCompressedTexImage3D;
	glad_glCompressedTexSubImage2D = shim_glCompressedTexSubImage2D;
	glad_glCompressedTexSubImage2DARB = shim_glCompressedTexSubImage2D;
	glad_glCompressedTexSubImage3D = shim_glCompressedTexSubImage3D;
	glad_glCompressedTexSubImage3DARB = shim_glCompressedTexSubImage3D;
	glad_glGenerateMipmap = shim_glGenerateMipmap;
	glad_glGenerateMipmapEXT = shim_glGenerateMipmap;
	glad_glTexParameteri = shim_glTexParameteri;
	glad_glTexParameterf = shim_glTexParameterf;
	glad_glTexParameteriv = shim_glTexParameteriv;
	glad_glGetTexLevelParameteriv = shim_glGetTexLevelParameteriv;
	glad_glGetTexImage = shim_glGetTexImage;

	glad_glGenBuffers = shim_glGenBuffers;
	glad_glGenBuffersARB = shim_glGenBuffers;
	glad_glDeleteBuffers = shim_glDeleteBuffers;
	glad_glDeleteBuffersARB = shim_glDeleteBuffers;
	glad_glIsBuffer = shim_glIsBuffer;
	glad_glBindBuffer = shim_glBindBuffer;
	glad_glBindBufferARB = shim_glBindBuffer;
	glad_glBindBufferBase = shim_glBindBufferBase;
	glad_glBindBufferRange = shim_glBindBufferRange;
	glad_glBufferData = shim_glBufferData;
	glad_glBufferDataARB = shim_glBufferData;
	glad_glBufferStorage = shim_glBufferStorage;
	glad_glBufferSubData = shim_glBufferSubData;
	glad_glClearBufferData = shim_glClearBufferData;
	glad_glCopyBufferSubData = shim_glCopyBufferSubData;
	glad_glGetBufferSubData = shim_glGetBufferSubData;
	glad_glMapBuffer = shim_glMapBuffer;
	glad_glMapBufferRange = shim_glMapBufferRange;
	glad_glFlushMappedBufferRange = shim_glFlushMappedBufferRange;
	glad_glUnmapBuffer = shim_glUnmapBuffer;
	glad_glGetBufferParameteriv = shim_glGetBufferParameteriv;

	glad_glGenVertexArrays = shim_glGenVertexArrays;
	glad_glDeleteVertexArrays = shim_glDeleteVertexArrays;
	glad_glBindVertexArray = shim_glBindVertexArray;
	glad_glEnableVertexAttribArray = shim_glEnableVertexAttribArray;
	glad_glEnableVertexAttribArrayARB = shim_glEnableVertexAttribArray;
	glad_glDisableVertexAttribArray = shim_glDisableVertexAttribArray;
	glad_glDisableVertexAttribArrayARB = shim_glDisableVertexAttribArray;
	glad_glVertexAttribPointer = shim_glVertexAttribPointer;
	glad_glVertexAttribPointerARB = shim_glVertexAttribPointer;
	glad_glVertexAttribIPointer = shim_glVertexAttribIPointer;
	glad_glVertexAttribDivisor = shim_glVertexAttribDivisor;
	glad_glVertexAttribDivisorARB = shim_glVertexAttribDivisor;
	glad_glEnableClientState = shim_glEnableClientState;
	glad_glDisableClientState = shim_glDisableClientState;
	glad_glVertexPointer = shim_glVertexPointer;
	glad_glTexCoordPointer = shim_glTexCoordPointer;
	glad_glColorPointer = shim_glColorPointer;

	glad_glDrawArrays = shim_glDrawArrays;
	glad_glDrawArraysInstanced = shim_glDrawArraysInstanced;
	glad_glDrawArraysInstancedARB = shim_glDrawArraysInstanced;
	glad_glDrawArraysInstancedBaseInstance = shim_glDrawArraysInstancedBaseInstance;
	glad_glDrawElements = shim_glDrawElements;
	glad_glDrawElementsBaseVertex = shim_glDrawElementsBaseVertex;
	glad_glDrawElementsInstanced = shim_glDrawElementsInstanced;
	glad_glDrawElementsInstancedARB = shim_glDrawElementsInstanced;
	glad_glDrawElementsInstancedBaseVertex = shim_glDrawElementsInstancedBaseVertex;
	glad_glDrawElementsInstancedBaseVertexBaseInstance = shim_glDrawElementsInstancedBaseVertexBaseInstance;
	glad_glDrawElementsIndirect = shim_glDrawElementsIndirect;
	glad_glMultiDrawElementsIndirect = shim_glMultiDrawElementsIndirect;
	glad_glDrawRangeElements = shim_glDrawRangeElements;
	glad_glPrimitiveRestartIndex = shim_glPrimitiveRestartIndex;

	glad_glGenLists = shim_glGenLists;
	glad_glDeleteLists = shim_glDeleteLists;
	glad_glNewList = shim_glNewList;
	glad_glEndList = shim_glEndList;
	glad_glCallList = shim_glCallList;

	glad_glGenFramebuffers = shim_glGenFramebuffers;
	glad_glGenFramebuffersEXT = shim_glGenFramebuffers;
	glad_glDeleteFramebuffers = shim_glDeleteFramebuffers;
	glad_glDeleteFramebuffersEXT = shim_glDeleteFramebuffers;
	glad_glBindFramebuffer = shim_glBindFramebuffer;
	glad_glBindFramebufferEXT = shim_glBindFramebuffer;
	glad_glFramebufferTexture = shim_glFramebufferTexture;
	glad_glFramebufferTextureEXT = shim_glFramebufferTexture;
	glad_glFramebufferTexture2D = shim_glFramebufferTexture2D;
	glad_glFramebufferTexture2DEXT = shim_glFramebufferTexture2D;
	glad_glFramebufferTextureLayer = shim_glFramebufferTextureLayer;
	glad_glFramebufferTextureLayerEXT = shim_glFramebufferTextureLayer;
	glad_glFramebufferRenderbuffer = shim_glFramebufferRenderbuffer;
	glad_glFramebufferRenderbufferEXT = shim_glFramebufferRenderbuffer;
	glad_glCheckFramebufferStatus = shim_glCheckFramebufferStatus;
	glad_glCheckFramebufferStatusEXT = shim_glCheckFramebufferStatus;
	glad_glIsFramebuffer = shim_glIsFramebuffer;
	glad_glIsFramebufferEXT = shim_glIsFramebuffer;

	glad_glGenRenderbuffers = shim_glGenRenderbuffers;
	glad_glGenRenderbuffersEXT = shim_glGenRenderbuffers;
	glad_glGenQueries = shim_glGenQueries;
	glad_glGetQueryObjectiv = shim_glGetQueryObjectiv;
	glad_glGetQueryObjectuiv = shim_glGetQueryObjectuiv;
	glad_glGetQueryObjectui64v = shim_glGetQueryObjectui64v;
	glad_glFenceSync = shim_glFenceSync;
	glad_glClientWaitSync = shim_glClientWaitSync;
	glad_glIsSync = shim_glIsSync;

	glad_glCreateShader = shim_glCreateShader;
	glad_glDeleteShader = shim_glDeleteShader;
	glad_glIsShader = shim_glIsShader;
	glad_glShaderSource = shim_glShaderSource;
	glad_glCompileShader = shim_glCompileShader;
	glad_glGetShaderiv = shim_glGetShaderiv;
	glad_glGetShaderInfoLog = shim_glGetShaderInfoLog;

	glad_glCreateProgram = shim_glCreateProgram;
	glad_glDeleteProgram = shim_glDeleteProgram;
	glad_glIsProgram = shim_glIsProgram;
	glad_glAttachShader = shim_glAttachShader;
	glad_glDetachShader = shim_glDetachShader;
	glad_glBindAttribLocation = shim_glBindAttribLocation;
	glad_glBindAttribLocationARB = shim_glBindAttribLocation;
	glad_glGetAttribLocation = shim_glGetAttribLocation;
	glad_glGetAttribLocationARB = shim_glGetAttribLocation;
	glad_glLinkProgram = shim_glLinkProgram;
	glad_glValidateProgram = shim_glValidateProgram;
	glad_glGetProgramiv = shim_glGetProgramiv;
	glad_glGetActiveUniform = shim_glGetActiveUniform;
	glad_glGetProgramInfoLog = shim_glGetProgramInfoLog;
	glad_glUseProgram = shim_glUseProgram;
	glad_glGetUniformLocation = shim_glGetUniformLocation;
	glad_glUniform1i = shim_glUniform1i;
	glad_glUniform2i = shim_glUniform2i;
	glad_glUniform3i = shim_glUniform3i;
	glad_glUniform4i = shim_glUniform4i;
	glad_glUniform1iv = shim_glUniform1iv;
	glad_glUniform2iv = shim_glUniform2iv;
	glad_glUniform3iv = shim_glUniform3iv;
	glad_glUniform4iv = shim_glUniform4iv;
	glad_glUniform1ui = shim_glUniform1ui;
	glad_glUniform2ui = shim_glUniform2ui;
	glad_glUniform3ui = shim_glUniform3ui;
	glad_glUniform4ui = shim_glUniform4ui;
	glad_glUniform1uiv = shim_glUniform1uiv;
	glad_glUniform1f = shim_glUniform1f;
	glad_glUniform2f = shim_glUniform2f;
	glad_glUniform3f = shim_glUniform3f;
	glad_glUniform4f = shim_glUniform4f;
	glad_glUniform1fv = shim_glUniform1fv;
	glad_glUniform2fv = shim_glUniform2fv;
	glad_glUniform3fv = shim_glUniform3fv;
	glad_glUniform4fv = shim_glUniform4fv;
	glad_glUniformMatrix2fv = shim_glUniformMatrix2fv;
	glad_glUniformMatrix3fv = shim_glUniformMatrix3fv;
	glad_glUniformMatrix4fv = shim_glUniformMatrix4fv;

	glad_glReadPixels = shim_glReadPixels;

	LOG("[VkGLShim] Installed 100%% Zero-OpenGL Vulkan backend into GLAD (%s)", gS.rendererStr.c_str());
}

void Uninstall()
{
	if (!gS.active) return;
	for (auto& kv : gS.textures) {
		DestroyTextureSubViews(kv.second);
	}
	gS.Reset();
}

bool IsActive() { return gS.active; }

uint32_t GetBindlessSlot(GLuint glTexId, uint32_t fallbackSlot)
{
	if (glTexId == 0 || glTexId >= gS.texFastInfo.size()) return fallbackSlot;
	const uint32_t slot = gS.texFastInfo[glTexId] & 0x7FFFFFFFu;
	return (slot >= VkTextureCache::FIRST_DYNAMIC_SLOT) ? slot : fallbackSlot;
}

bool GetLayerBindlessSlots(GLuint glTexId, std::vector<uint32_t>& outSlots)
{
	outSlots.clear();
	if (glTexId == 0) return false;
	auto it = gS.textures.find(glTexId);
	if (it == gS.textures.end()) return false;
	if (!it->second.layerSlots.empty()) {
		outSlots = it->second.layerSlots;
		return true;
	}
	if (it->second.bindlessSlot >= VkTextureCache::FIRST_DYNAMIC_SLOT) {
		outSlots.push_back(it->second.bindlessSlot);
		return true;
	}
	return false;
}

bool GetTextureDims(GLuint glTexId, uint32_t& outW, uint32_t& outH)
{
	auto it = gS.textures.find(glTexId);
	if (it == gS.textures.end()) return false;
	outW = it->second.width;
	outH = it->second.height;
	return true;
}

bool IsTextureAlphaOnly(GLuint glTexId)
{
	auto it = gS.textures.find(glTexId);
	return (it != gS.textures.end()) && it->second.isAlphaOnly;
}

const std::vector<uint8_t>* GetBufferCpuData(GLuint glBufId)
{
	auto it = gS.buffers.find(glBufId);
	if (it == gS.buffers.end())
		return nullptr;
	return &it->second.data;
}

void NotifyFramePresented()
{
	if (gS.active && gS.renderer != nullptr)
		AliasGBufferTextures();
}

bool SubmitTexRectFast(float x1, float y1, float x2, float y2, float s1, float t1, float s2, float t2)
{
	if (!gS.active || !gS.renderer || gS.recordingListId != 0 || gS.inBegin)
		return false;
	const uint32_t rgba = VkOverlayRenderer::PackRGBA8(gS.curColor[0], gS.curColor[1], gS.curColor[2], gS.curColor[3]);
	const VkUiVertex quad[4] = {
		{ x1, y1, 0.0f, s1, t1, rgba },
		{ x2, y1, 0.0f, s2, t1, rgba },
		{ x2, y2, 0.0f, s2, t2, rgba },
		{ x1, y2, 0.0f, s1, t2, rgba },
	};
	SubmitPrimitives(GL_QUADS, quad, 4u, false);
	return true;
}

bool SubmitRectFast(float x1, float y1, float x2, float y2)
{
	if (!gS.active || !gS.renderer || gS.recordingListId != 0 || gS.inBegin)
		return false;
	const uint32_t rgba = VkOverlayRenderer::PackRGBA8(gS.curColor[0], gS.curColor[1], gS.curColor[2], gS.curColor[3]);
	const VkUiVertex quad[4] = {
		{ x1, y1, 0.0f, 0.0f, 0.0f, rgba },
		{ x2, y1, 0.0f, 1.0f, 0.0f, rgba },
		{ x2, y2, 0.0f, 1.0f, 1.0f, rgba },
		{ x1, y2, 0.0f, 0.0f, 1.0f, rgba },
	};
	SubmitPrimitives(GL_QUADS, quad, 4u, false);
	return true;
}

} // namespace VkGLShim
} // namespace RecoilVk

#endif // HEADLESS
