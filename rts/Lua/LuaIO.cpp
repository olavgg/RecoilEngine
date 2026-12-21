/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */


#include <cerrno>

#ifndef _MSC_VER	// this header file does not exist for the microsoft compiler
 #include <unistd.h>
#endif

#include <string>
#include <array>
#include <filesystem>
#include <nowide/cstdio.hpp>

#include "LuaIO.h"

#if !defined UNITSYNC && !defined DEDICATED && !defined BUILDING_AI
#include "LuaHandle.h"
#endif // !defined UNITSYNC && !defined DEDICATED && !defined BUILDING_AI
#include "LuaInclude.h"
#include "System/FileSystem/DataDirsAccess.h"
#include "System/FileSystem/FileSystem.h"
#include "System/StringUtil.h"

#include "System/Misc/TracyDefs.h"


/******************************************************************************/
/******************************************************************************/

static bool IsProtectedEngineCachePath(const std::string& path)
{
	std::string norm = StringToLower(path);
	for (char& c : norm) {
		if (c == '\\')
			c = '/';
	}
	// Inspect path segments and protect engine-owned cache subdirectories under <writeDir>/cache/.
	static constexpr const char* kProtectedCacheSubdirs[] = {
		"luabc", "maps", "atlases", "cursors", "shaders", "qtpfs", "defs", "pool_fast"
	};
	auto isProtectedSubdir = [](const std::string& name) {
		for (const char* sub : kProtectedCacheSubdirs) {
			if (name == sub)
				return true;
		}
		return false;
	};
	std::vector<std::string> segs;
	size_t i = 0;
	while (i < norm.size()) {
		while (i < norm.size() && norm[i] == '/')
			++i;
		if (i >= norm.size())
			break;
		size_t j = norm.find('/', i);
		if (j == std::string::npos)
			j = norm.size();
		std::string seg = norm.substr(i, j - i);
		i = j;
		if (seg == ".")
			continue;
#ifdef _WIN32
		if (seg.find(':') != std::string::npos)
			return true;
#endif
		while (!seg.empty() && (seg.back() == '.' || seg.back() == ' '))
			seg.pop_back();
		if (!seg.empty())
			segs.push_back(std::move(seg));
	}
	if (segs.size() >= 2 && segs[0] == "cache" && isProtectedSubdir(segs[1]))
		return true;

	// Also verify canonical resolved path does not enter <writeDir>/cache/<engineSubdir> (catches symlinks/aliases).
	std::error_code ec;
	const std::string writeDir = dataDirsAccess.InWriteDir(".") ? FileSystem::EnsurePathSepAtEnd(FileSystem::GetCwd()) : std::string{};
	if (!writeDir.empty()) {
		const std::filesystem::path cacheRoot = std::filesystem::weakly_canonical(std::filesystem::path(writeDir) / "cache", ec);
		if (!ec) {
			const std::filesystem::path resolved = std::filesystem::weakly_canonical(std::filesystem::path(path), ec);
			if (!ec) {
				auto itRoot = cacheRoot.begin();
				auto itPath = resolved.begin();
				bool underCache = true;
				for (; itRoot != cacheRoot.end(); ++itRoot, ++itPath) {
					if (itPath == resolved.end() || StringToLower(itRoot->string()) != StringToLower(itPath->string())) {
						underCache = false;
						break;
					}
				}
				if (underCache && itPath != resolved.end()) {
					std::string sub = StringToLower(itPath->string());
					while (!sub.empty() && (sub.back() == '.' || sub.back() == ' '))
						sub.pop_back();
					if (isProtectedSubdir(sub))
						return true;
				}
			}
		}
	}
	return false;
}

static bool IsSafePath(const std::string& path)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// keep searches within the Spring directory
	if ((path[0] == '/') || (path[0] == '\\') ||
	    ((path.size() >= 2) && (path[1] == ':'))) {
		return false;
	}
	if ((path.find("..") != std::string::npos) ||
		(path.find("springsettings.cfg") != std::string::npos) || //don't allow to change config file
		(path.find(".springrc") != std::string::npos) ||
		(path.find("springrc") != std::string::npos)
	) {
		return false;
	}
	if (IsProtectedEngineCachePath(path))
		return false;

	return true;
}


/******************************************************************************/
/******************************************************************************/

bool LuaIO::IsSimplePath(const std::string& path)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// keep searches within the Spring directory
	if ((path[0] == '/') || (path[0] == '\\') || ((path.size() >= 2) && (path[1] == ':')))
		return false;

	return (path.find("..") == std::string::npos);
}


bool LuaIO::SafeExecPath(const std::string& path)
{
	RECOIL_DETAILED_TRACY_ZONE;
	return false; // don't allow execution of external programs, yet
}


bool LuaIO::SafeReadPath(const std::string& path)
{
	RECOIL_DETAILED_TRACY_ZONE;
	return dataDirsAccess.InReadDir(path);
}


bool LuaIO::SafeWritePath(const std::string& path)
{
	RECOIL_DETAILED_TRACY_ZONE;
	const std::array<std::string, 5> exeFiles = {"exe", "dll", "so", "bat", "com"};
	const std::string ext = FileSystem::GetExtensionLowerCase(path);

	if (std::find(std::begin(exeFiles), std::end(exeFiles), ext) != exeFiles.end())
		return false;
	if (IsProtectedEngineCachePath(path))
		return false;

	return dataDirsAccess.InWriteDir(path);
}


/******************************************************************************/
/******************************************************************************/

FILE* LuaIO::fopen(lua_State* L, const char* path, const char* mode)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// check the mode string
	const std::string modeStr = StringToLower(mode);
	if (modeStr.find_first_not_of("rwabt+") != std::string::npos) {
		errno = EINVAL;
		return nullptr;
	}
	if (!IsSafePath(path)) {
		errno = EPERM; //EACCESS?
		return nullptr;
	}
	return nowide::fopen(path, mode);
}


FILE* LuaIO::popen(lua_State* L, const char* command, const char* type)
{
	RECOIL_DETAILED_TRACY_ZONE;
	// check the type string
	const std::string typeStr = StringToLower(type);
	if (typeStr.find_first_not_of("rw") != std::string::npos) {
		errno = EINVAL;
		return nullptr;
	}
	errno = EINVAL;
	return nullptr;
}


int LuaIO::pclose(lua_State* L, FILE* stream)
{
	RECOIL_DETAILED_TRACY_ZONE;
	errno = ECHILD;
	return -1;
}


int LuaIO::system(lua_State* L, const char* command)
{
	RECOIL_DETAILED_TRACY_ZONE;
	luaL_error(L, "the system() call is not available");
	return -1; //
}


int LuaIO::remove(lua_State* L, const char* pathname)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (!SafeWritePath(pathname)
		|| !IsSafePath(pathname)) {
		errno = EPERM; //EACCESS?
		return -1;
	}
	return nowide::remove(pathname);
}


int LuaIO::rename(lua_State* L, const char* oldpath, const char* newpath)
{
	RECOIL_DETAILED_TRACY_ZONE;
	if (!SafeWritePath(oldpath) || !SafeWritePath(newpath)
		|| !IsSafePath(oldpath) || !IsSafePath(newpath)) {
		errno = EPERM; //EACCESS?
		return -1;
	}
	return nowide::rename(oldpath, newpath);
}


/******************************************************************************/
/******************************************************************************/
