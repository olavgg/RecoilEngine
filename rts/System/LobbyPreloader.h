/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

/*-------------------------------------------------------------------------
 *
 * LobbyPreloader.h
 *	  Public interface for background lobby/PreGame asset preloading.
 *
 * While the player sits in the lobby or PreGame screen, a single low-
 * priority worker thread warms disk caches and reads the selected map's
 * .smf (and, on warm cache hits, previously cached .smt tiles) into RAM.
 * When CGame::LoadMap begins, SMFMapCache calls TakePreloadedSmf() /
 * TakePreloadedTiles() to grab those buffers instantly instead of stalling
 * the loading screen on archive I/O.
 *
 * Switching maps bumps a generation counter so obsolete work stops early
 * without blocking the main thread.
 *
 * This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
 *
 * IDENTIFICATION
 *	  rts/System/LobbyPreloader.h
 *
 *-------------------------------------------------------------------------
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace LobbyPreloader {

// Schedules background preloading of a map archive (SMF heightmap, SMT BC1 tiles,
// cached map textures, and QTPFS cache) while the user is in the lobby or PreGame.
// Safe to call repeatedly from the main thread; switching maps cancels prior work.
void RequestPreloadMap(const std::string& mapArchiveName);

// Schedules background warming of game-level caches (Lua bytecode bundle, texture
// atlases, and Vulkan pipeline cache) while in the lobby or PreGame.
void RequestPreloadGame(const std::string& gameArchiveName);

// Warms global disk caches (LuaBytecodeCache, atlases, Vulkan pipeline cache) on
// a low-priority background thread as soon as the lobby opens.
void WarmGlobalCaches();

// Cancels any in-flight background preload without blocking.
void CancelPending();

// Stops and joins the background worker thread cleanly at engine shutdown.
void Shutdown();

// O(1) RAM hand-over consumed by SMFMapCache during CGame::LoadMap.
bool TakePreloadedSmf(const std::string& mapKey, std::vector<std::uint8_t>& outBuf);
bool TakePreloadedTiles(
	const std::string& mapKey,
	size_t expectedTilesBytes,
	size_t expectedTileMapCount,
	uint64_t expectedSmtHash,
	std::vector<char>& outTiles,
	std::vector<int>& outTileMap
);

} // namespace LobbyPreloader
