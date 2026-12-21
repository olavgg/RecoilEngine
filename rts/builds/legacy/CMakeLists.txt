# Place executables and shared libs under "build-dir/",
# instead of under "build-dir/rts/"
# This way, we have the build-dir structure more like the install-dir one,
# which makes testing spring in the builddir easier, eg. like this:
# cd build-dir
# SPRING_DATADIR=$(pwd) ./spring
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")

recoil_add_variant_library(Game GameCommon)
target_link_libraries(Game PRIVATE
	 SDL2::SDL2
	 ${sound-impl}
)

### Assemble libraries
find_package(SDL2 MODULE REQUIRED)





set(engineLibraries SDL2::SDL2)

set(OpenGL_GL_PREFERENCE LEGACY)
find_package_static(OpenGL 3.0 REQUIRED)
list(APPEND engineLibraries OpenGL::GL)

find_fontconfig_hack()
find_package_static(Fontconfig 2.11 REQUIRED)
list(APPEND engineLibraries Fontconfig::Fontconfig)
add_definitions(-DUSE_FONTCONFIG)

if (NOT WIN32)
	find_package_static(EXPAT 2.2.5 REQUIRED)
	list(APPEND engineLibraries EXPAT::EXPAT)
endif()

# !!! If you change freetype resolution here, change it also in rts/lib
find_freetype_hack() # hack to find different named freetype.dll
find_package_static(Freetype 2.8.1 REQUIRED)
list(APPEND engineLibraries Freetype::Freetype)

if    (UNIX AND NOT APPLE)
	find_package(X11 REQUIRED)
	target_link_libraries(Game PRIVATE X11::Xcursor)
	list(APPEND engineLibraries ${X11_Xcursor_LIB} ${X11_X11_LIB})
endif (UNIX)

if (APPLE)
	find_library(COREFOUNDATION_LIBRARY Foundation)
	list(APPEND engineLibraries ${COREFOUNDATION_LIBRARY})
endif (APPLE)

list(APPEND engineLibraries squish rgetc1)
list(APPEND engineLibraries ${sound-impl})
list(APPEND engineLibraries engineSystemNet)
list(APPEND engineLibraries ${engineCommonLibraries})
#list(APPEND engineLibraries engineaGui)
list(APPEND engineLibraries ${SPRING_SIM_LIBRARIES})
list(APPEND engineLibraries engineSim)
list(APPEND engineLibraries pr-downloader)
list(APPEND engineLibraries RmlUi::Core)
list(APPEND engineLibraries RmlUi::Debugger)
list(APPEND engineLibraries lunasvg)
list(APPEND engineLibraries glad)

### Assemble external include dirs
list(APPEND engineIncludes ${ENGINE_SRC_ROOT_DIR}/lib/asio/include)
list(APPEND engineIncludes ${ENGINE_SRC_ROOT_DIR}/lib/slimsig/include)
list(APPEND engineIncludes ${ENGINE_SRC_ROOT_DIR}/lib/cereal/include)

include_directories(${engineIncludes})

### Build the executable
add_executable(engine-legacy ${EXE_FLAGS} ${engineSources} ${ENGINE_ICON} ${engineHeaders})
target_link_libraries(engine-legacy ${engineLibraries} Game)

# Official NVIDIA DLSS 4 / NGX SDK (Linux x86_64): static NGX loader + bundled DLSS 310.x SR (Preset K) & RR (Preset E)
option(RECOIL_DOWNLOAD_DLSS "Automatically download NVIDIA DLSS 4 / NGX Linux x86_64 SDK files when not present locally" ON)
if (UNIX AND NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64|AMD64")
	set(NVSDK_NGX_DIR "${CMAKE_SOURCE_DIR}/rts/lib/dlss")
	if (NOT (EXISTS "${NVSDK_NGX_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a" AND EXISTS "${NVSDK_NGX_DIR}/include/nvsdk_ngx_vk.h"))
		set(NVSDK_NGX_DIR "${CMAKE_BINARY_DIR}/_deps/nvsdk_dlss")
		if (RECOIL_DOWNLOAD_DLSS AND NOT EXISTS "${NVSDK_NGX_DIR}/.dlss_sdk_complete")
			set(_dlss_rev "9981c6350dc58c0ce21f024fd65e31e851c31689")
			set(_dlss_base "https://raw.githubusercontent.com/NVIDIA/DLSS/${_dlss_rev}")
			set(_dlss_files
				"include/nvsdk_ngx.h|dc38e7467cf415379c9d12ae1b6e4a494c453ed92720fb53e92aecb523e7b848"
				"include/nvsdk_ngx_defs.h|ea23f33497cd274860d1c25a97644fce807dcb0037c594547203343103fad03e"
				"include/nvsdk_ngx_defs_vk.h|0a24d0861ace7d6b9362a67b7f08bea1b33ea123c5ce730b19133de8a891d031"
				"include/nvsdk_ngx_defs_dlssd.h|2e97fe1595b1334f71b51724f2cb67496e8c296a7a2eec5606da53055882e716"
				"include/nvsdk_ngx_params.h|943bc8cc5cdae03b6303016fbad3183636f2335ae27a2d18776798c3b4efabbc"
				"include/nvsdk_ngx_params_dlssd.h|d41e3ba8f1d72583b55273092c99bf426dc4a0d46de827229e25d5b1325a370e"
				"include/nvsdk_ngx_helpers_vk.h|c192bff72138f12f770db48e12c1d8f712dfc81ea0e8e055ebb27d8dd1b31623"
				"include/nvsdk_ngx_helpers_dlssd_vk.h|11df8fbda532a97fe867c8ef2b40058b49b7898183710f3468e55b1eedb8f40b"
				"include/nvsdk_ngx_loader.h|abdf5f66a692620538357d29fdf78e3e2a677ee8140b7a638962ecb766585e75"
				"include/nvsdk_ngx_vk.h|2d364ce7132881eb669e9498fd570d74cba563b1fbebc82c235f8e1ad2dd8b6d"
				"lib/Linux_x86_64/libnvsdk_ngx.a|d3c50bb0d9624fc35e502a8e929b8fc1e2b505017ebdb84c0d5b627e11a235df"
				"lib/Linux_x86_64/rel/libnvidia-ngx-dlss.so.310.9.16|30982c937afed85c96b8d313323de9a650a2eec6de1bb0f714b21750f4ce98f6"
				"lib/Linux_x86_64/rel/libnvidia-ngx-dlssd.so.310.9.16|a5d59de18841f15779039dda567a15dd723ba737915f489271fdb5f109fbfb96"
			)
			message(STATUS "Downloading NVIDIA DLSS 4 / NGX Linux x86_64 SDK files into ${NVSDK_NGX_DIR}...")
			set(_dlss_ok TRUE)
			foreach(_entry IN LISTS _dlss_files)
				string(REPLACE "|" ";" _pair "${_entry}")
				list(GET _pair 0 _rel)
				list(GET _pair 1 _sha)
				set(_dst "${NVSDK_NGX_DIR}/${_rel}")
				if (NOT EXISTS "${_dst}")
					get_filename_component(_dst_dir "${_dst}" DIRECTORY)
					file(MAKE_DIRECTORY "${_dst_dir}")
					set(_tmp "${_dst}.tmp")
					file(DOWNLOAD "${_dlss_base}/${_rel}" "${_tmp}"
						TLS_VERIFY ON
						STATUS _dl_status
					)
					list(GET _dl_status 0 _dl_code)
					if (NOT _dl_code EQUAL 0)
						list(GET _dl_status 1 _dl_msg)
						file(REMOVE "${_tmp}")
						message(WARNING "Failed to download NVIDIA DLSS file ${_rel} (${_dl_msg}); falling back to built-in TAAU")
						set(_dlss_ok FALSE)
						break()
					endif()
					file(SHA256 "${_tmp}" _got_sha)
					if (NOT "${_got_sha}" STREQUAL "${_sha}")
						file(REMOVE "${_tmp}")
						message(WARNING "SHA256 mismatch for NVIDIA DLSS file ${_rel} (expected ${_sha}, got ${_got_sha}); falling back to built-in TAAU")
						set(_dlss_ok FALSE)
						break()
					endif()
					file(RENAME "${_tmp}" "${_dst}")
				endif()
			endforeach()
			if (_dlss_ok)
				file(WRITE "${NVSDK_NGX_DIR}/.dlss_sdk_complete" "${_dlss_rev}\n")
			else()
				file(REMOVE_RECURSE "${NVSDK_NGX_DIR}")
			endif()
		endif()
	endif()
	set(NVSDK_NGX_STATIC_LIB "${NVSDK_NGX_DIR}/lib/Linux_x86_64/libnvsdk_ngx.a")
	set(NVSDK_NGX_DLSS_SO "${NVSDK_NGX_DIR}/lib/Linux_x86_64/rel/libnvidia-ngx-dlss.so.310.9.16")
	set(NVSDK_NGX_DLSSD_SO "${NVSDK_NGX_DIR}/lib/Linux_x86_64/rel/libnvidia-ngx-dlssd.so.310.9.16")
	if (EXISTS "${NVSDK_NGX_STATIC_LIB}" AND EXISTS "${NVSDK_NGX_DIR}/include/nvsdk_ngx_vk.h")
		target_include_directories(engine-legacy PRIVATE "${NVSDK_NGX_DIR}/include")
		target_compile_definitions(engine-legacy PRIVATE RECOIL_HAS_NVSDK_NGX=1)
		target_link_libraries(engine-legacy "${NVSDK_NGX_STATIC_LIB}" ${CMAKE_DL_LIBS})
		if (EXISTS "${NVSDK_NGX_DLSS_SO}")
			install(PROGRAMS "${NVSDK_NGX_DLSS_SO}" DESTINATION "${BINDIR}/lib")
		endif()
		if (EXISTS "${NVSDK_NGX_DLSSD_SO}")
			install(PROGRAMS "${NVSDK_NGX_DLSSD_SO}" DESTINATION "${BINDIR}/lib")
		endif()
	endif()
endif()

# Export symbols for plugin access (replaces CMP0065 OLD behavior)
set_target_properties(engine-legacy PROPERTIES ENABLE_EXPORTS TRUE)

if(MSVC)
    target_link_libraries(engine-legacy engine-natvis)
endif()


### Install the executable
install(TARGETS engine-legacy DESTINATION ${BINDIR})

create_engine_build_and_install_target(legacy)
