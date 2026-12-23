/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#pragma once

#include <array>
#include <memory>

#include "Sim/Projectiles/Projectile.h"
#include "Rendering/GL/myGL.h"
#include "Rendering/GL/RenderBuffers.h"
#include "Rendering/GL/FBO.h"
#include "Rendering/Shaders/ShaderHandler.h"
#include "Rendering/Shaders/Shader.h"
#include "Rendering/Models/ModelRenderContainer.h"
#include "Rendering/DepthBufferCopy.h"
#include "System/AABB.hpp"
#include "System/EventClient.h"
#include "System/UnorderedSet.hpp"

class CSolidObject;
class CTextureAtlas;
struct AtlasedTexture;
class CGroundFlash;
struct FlyingPiece;
class LuaTable;
class ITaskGroup;


class CProjectileDrawer: public CEventClient {
public:
	CProjectileDrawer(): CEventClient("[CProjectileDrawer]", 123456, false), perlinFB(true) {}

	static void InitStatic();
	static void KillStatic(bool reload);

	void Init();
	void Kill();

	void UpdateDrawFlags();

	void DrawOpaque(bool drawReflection, bool drawRefraction = false);
	void DrawAlpha(bool drawAboveWater, bool drawBelowWater, bool drawReflection, bool drawRefraction);
	const std::array<ModelRenderContainer<CProjectile>, MODELTYPE_CNT>& GetModelRenderers() const { return modelRenderers; }

	// Alpha particle geometry for the Vulkan renderer, in these steps: collect the visible particles (slices may run
	// on any thread), sort and split them into chunks (any thread), reserve the buffers (main thread, their
	// registration is not thread-safe), generate the chunks (onWorker ones on any thread), then generate the
	// remaining ones and start copying all of them to the destination buffers (main thread).
	// The destination buffers and the chunks are in use until WaitForAlphaCopy returns. The indices of the particles
	// that cast shadows are repeated after all the others
	uint32_t BeginAlphaSlices();
	void CollectAlphaSlice(uint32_t slice, uint32_t numSlices);
	int PrepareAlphaChunks(uint32_t numSlices, size_t maxQuads);
	void ReserveFillBuffers();
	void FillAlphaChunk(int ci, bool onWorker);
	void CopyAlphaChunks(VA_TYPE_PROJ* dstVerts, size_t maxVerts, size_t& outVertCount, uint32_t* dstIndcs, size_t maxIndcs, size_t& outIndxCount, size_t& outShadowIndxCount, AABB& outBounds);
	void WaitForAlphaCopy();

	int GetWantSoften() const { return wantSoften; }
	static float GetSoftenThreshold() { return softenThreshold[0]; }
	static float GetSoftenExponent() { return softenExponent[0]; }

	void DrawProjectilesMiniMap();

	void DrawGroundFlashes();

	void DrawShadowOpaque();
	void DrawShadowTransparent();

	void LoadWeaponTextures();
	void UpdateTextures();


	bool WantsEvent(const std::string& eventName) {
		return
			(eventName == "RenderProjectileCreated") ||
			(eventName == "RenderProjectileDestroyed");
	}
	bool GetFullRead() const { return true; }
	int GetReadAllyTeam() const { return AllAccessTeam; }

	void RenderProjectileCreated(const CProjectile* projectile);
	void RenderProjectileDestroyed(const CProjectile* projectile);

	unsigned int NumSmokeTextures() const { return (smokeTextures.size()); }

	void IncPerlinTexObjectCount() { perlinTexObjects++; }
	void DecPerlinTexObjectCount() { perlinTexObjects--; }

	bool EnableSorting(bool b) { return (drawSorted =           b); }
	bool ToggleSorting(      ) { return (drawSorted = !drawSorted); }

	static bool CheckSoftenExt();
	bool CanDrawSoften() {
		return
			CheckSoftenExt() &&
			fxShader && fxShader->IsValid() &&
			depthBufferCopy->IsValid(false);
	};

	int EnableSoften(int b) { return CanDrawSoften() ? (wantSoften = std::clamp(b, 0, WANT_SOFTEN_COUNT - 1)) : 0; }
	int ToggleSoften() { return EnableSoften((wantSoften + 1) % WANT_SOFTEN_COUNT); }

	int EnableDrawOrder(int b) { return wantDrawOrder = b; }
	int ToggleDrawOrder() { return EnableDrawOrder((wantDrawOrder + 1) % 2); }

	const AtlasedTexture* GetSmokeTexture(unsigned int i) const { return smokeTextures[i]; }

	CTextureAtlas* textureAtlas = nullptr;  ///< texture atlas for projectiles
	CTextureAtlas* groundFXAtlas = nullptr; ///< texture atlas for ground fx

	// texture-coordinates for projectiles
	AtlasedTexture* flaretex = nullptr;
	AtlasedTexture* dguntex = nullptr;            ///< dgun texture
	AtlasedTexture* flareprojectiletex = nullptr; ///< texture used by flares that trick missiles
	AtlasedTexture* sbtrailtex = nullptr;         ///< default first section of starburst missile trail texture
	AtlasedTexture* missiletrailtex = nullptr;    ///< default first section of missile trail texture
	AtlasedTexture* muzzleflametex = nullptr;     ///< default muzzle flame texture
	AtlasedTexture* repulsetex = nullptr;         ///< texture of impact on repulsor
	AtlasedTexture* sbflaretex = nullptr;         ///< default starburst  missile flare texture
	AtlasedTexture* missileflaretex = nullptr;    ///< default missile flare texture
	AtlasedTexture* beamlaserflaretex = nullptr;  ///< default beam laser flare texture
	AtlasedTexture* explotex = nullptr;
	AtlasedTexture* explofadetex = nullptr;
	AtlasedTexture* heatcloudtex = nullptr;
	AtlasedTexture* circularthingytex = nullptr;
	AtlasedTexture* bubbletex = nullptr;          ///< torpedo trail texture
	AtlasedTexture* geosquaretex = nullptr;       ///< unknown use
	AtlasedTexture* gfxtex = nullptr;             ///< nanospray texture
	AtlasedTexture* projectiletex = nullptr;      ///< appears to be unused
	AtlasedTexture* repulsegfxtex = nullptr;      ///< used by repulsor
	AtlasedTexture* sphereparttex = nullptr;      ///< sphere explosion texture
	AtlasedTexture* torpedotex = nullptr;         ///< appears in-game as a 1 texel texture
	AtlasedTexture* wrecktex = nullptr;           ///< smoking explosion part texture
	AtlasedTexture* plasmatex = nullptr;          ///< default plasma texture
	AtlasedTexture* laserendtex = nullptr;
	AtlasedTexture* laserfallofftex = nullptr;
	AtlasedTexture* randdotstex = nullptr;
	AtlasedTexture* smoketrailtex = nullptr;
	AtlasedTexture* waketex = nullptr;
	AtlasedTexture* perlintex = nullptr;
	AtlasedTexture* flametex = nullptr;

	AtlasedTexture* groundflashtex = nullptr;
	AtlasedTexture* groundringtex = nullptr;

	AtlasedTexture* seismictex = nullptr;
public:
	static bool CanDrawProjectile(const CProjectile* pro, int allyTeam);
	static bool ShouldDrawProjectile(const CProjectile* pro, uint8_t thisPassMask);

	static TypedRenderBuffer<VA_TYPE_C>& GetMiniMapLinesRB();
	static TypedRenderBuffer<VA_TYPE_C>& GetMiniMapPointsRB();
private:
	static void ParseAtlasTextures(const bool, const LuaTable&, spring::unordered_set<std::string>&, CTextureAtlas*);

	void DrawProjectiles(int modelType, bool drawReflection, bool drawRefraction);
	void DrawProjectilesShadow(int modelType);
	void DrawFlyingPieces(int modelType) const;

	static void DrawProjectileModel(const CProjectile* projectile);

	void UpdatePerlin();
	static void GenerateNoiseTex(unsigned int tex);

private:
	static constexpr int perlinBlendTexSize = 16;
	static constexpr int perlinTexSize = 128;

	// start edge fading of regular CEGs if height difference is less than [0]
	// fade out groundflashes to 0 as height difference reaches [1]
	static constexpr float softenThreshold[2] = { 8.0f, 350.0f };
	static constexpr float softenExponent[2]  = { 0.6f, 8.0f };

	GLuint perlinBlendTex[8];
	float perlinBlend[4];

	int perlinTexObjects = 0;
	bool drawPerlinTex = false;

	FBO perlinFB;

	std::vector<const AtlasedTexture*> smokeTextures;

	/// projectiles container
	std::vector<CProjectile*> renderProjectiles;

	/// projectiles with a model, binned by model type and textures
	std::array<ModelRenderContainer<CProjectile>, MODELTYPE_CNT> modelRenderers;

public:
	struct SortableParticle {
		// drawOrder and view distance packed into one integer so that an
		// ascending sort yields the draw order (drawOrder asc, distance desc)
		uint64_t sortKey;
		CProjectile* proj;
	};

private:
	/// alpha particles drawn back-to-front; sort keys are snapshotted at fill
	/// time so sorting works on a contiguous 16-byte array instead of chasing
	/// projectile pointers
	std::vector<SortableParticle> sortedParticles;
	/// ping-pong buffer for the radix sort passes
	std::vector<SortableParticle> sortScratch;
	/// alpha particles that opt out of sorting, drawn after the sorted ones
	std::vector<CProjectile*> unsortedParticles;

	/// per-chunk scratch buffers for the multithreaded alpha-pass geometry
	/// fill; only their CPU-side arrays are ever used (no GL objects). Grown
	/// on the main thread only, since (de)registration in the RenderBuffer
	/// registry is not thread-safe.
	std::vector<TypedRenderBuffer<VA_TYPE_PROJ>> mtFillBuffers;
	std::vector<std::vector<uint32_t>> mtShadowIndcs; // of the particles in mtFillBuffers that cast shadows

	struct AlphaChunk {
		size_t begin;
		size_t end;
		bool onWorker; // false for particles that make GL calls or run Lua
		AABB bounds;
		size_t vertPos = 0;
		size_t indxPos = 0;
		size_t shadowIndxPos = 0;
	};
	struct AlphaSlice {
		std::vector<SortableParticle> sorted;
		std::vector<CProjectile*> unsorted;
	};
	static constexpr size_t MAX_ALPHA_SLICES = 8;
	std::array<AlphaSlice, MAX_ALPHA_SLICES> alphaSlices;
	std::vector<AlphaChunk> alphaChunks;
	bool threadedAlphaFill = false;
	std::shared_ptr<ITaskGroup> alphaCopyTask;

	CProjectile* GetAlphaParticle(size_t i) const {
		return (i < sortedParticles.size()) ? sortedParticles[i].proj : unsortedParticles[i - sortedParticles.size()];
	}

	/// geometry range submitted by the below-water alpha pass, re-drawn by the
	/// above-water pass of the same frame instead of refilling the buffer
	size_t alphaRangeStart = 0;
	size_t alphaRangeCount = 0;
	unsigned int alphaRangeDrawFrame = 0;

	bool drawSorted = true;

	Shader::IProgramObject* fxShader = nullptr;
	Shader::IProgramObject* fxShadowShader = nullptr;

	constexpr static int WANT_SOFTEN_COUNT = 2;
	int wantSoften = 0;

	bool wantDrawOrder = true;

	std::unique_ptr<ScopedDepthBufferCopy> sdbc;

	// Instance members to ensure proper cleanup during Kill() before OpenGL context is destroyed
	TypedRenderBuffer<VA_TYPE_C> minimapLinesRB{ 1 << 12, 0 };
	TypedRenderBuffer<VA_TYPE_C> minimapPointsRB{ 1 << 14, 0 };
};

extern CProjectileDrawer* projectileDrawer;