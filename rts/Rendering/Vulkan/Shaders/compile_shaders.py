#!/usr/bin/env python3
# This file is part of the Spring engine (GPL v2 or later), see LICENSE.html
import os
import shutil
import struct
import subprocess
import sys

SHADER_DIR = os.path.dirname(os.path.abspath(__file__))


def _find_glslc():
    if os.environ.get("GLSLC"):
        return os.environ["GLSLC"]
    sdk = os.environ.get("VULKAN_SDK")
    if sdk:
        cand = os.path.join(sdk, "bin", "glslc")
        if os.path.isfile(cand):
            return cand
    found = shutil.which("glslc")
    return found or "glslc"


GLSLC = _find_glslc()

SHADERS = [
    ("kVkShadowVertSpv",        "vk_shadow.vert"),
    ("kVkTerrainShadowVertSpv", "vk_terrain_shadow.vert"),
    ("kVkShadowFragSpv",        "vk_shadow.frag"),
    ("kVkSkyVertSpv",         "vk_sky.vert"),
    ("kVkSkyFragSpv",         "vk_sky.frag"),
    ("kVkTerrainVertSpv",       "vk_terrain.vert"),
    ("kVkTerrainTaskSpv",       "vk_terrain.task"),
    ("kVkTerrainMeshSpv",       "vk_terrain.mesh"),
    ("kVkTerrainTessVertSpv",   "vk_terrain_tess.vert"),
    ("kVkTerrainFragSpv",       "vk_terrain.frag"),
    ("kVkModelVertSpv",       "vk_model.vert"),
    ("kVkModelFragSpv",       "vk_model.frag"),
    ("kVkWaterVertSpv",       "vk_water.vert"),
    ("kVkWaterFragSpv",       "vk_water.frag"),
    ("kVkParticleVertSpv",    "vk_particle.vert"),
    ("kVkParticleFragSpv",    "vk_particle.frag"),
    ("kVkNanoVertSpv",        "vk_nanoparticle.vert"),
    ("kVkNanoFragSpv",        "vk_nanoparticle.frag"),
    ("kVkRtxShadowsCompSpv",       "vk_rtx_shadows.comp"),
    ("kVkRtxGiCompSpv",            "vk_rtx_gi.comp"),
    ("kVkRtxRecoilLightsCullCompSpv","vk_rtx_recoillights_cull.comp"),
    ("kVkRtxPathCompSpv",          "vk_rtx_pathtrace.comp"),
    ("kVkRtxPathQualityCompSpv",   "vk_rtx_pathtrace_quality.comp"),
    ("kVkRtxSvgfAtrousCompSpv",    "vk_rtx_svgf_atrous.comp"),
    ("kVkRtxSvgfCompositeCompSpv", "vk_rtx_svgf_composite.comp"),
    ("kVkRtxDenoiseCompSpv",       "vk_rtx_denoise.comp"),
    ("kVkTaauCompSpv",        "vk_taau.comp"),
    ("kVkPostCompSpv",        "vk_post.comp"),
    ("kVkFrameGenCompSpv",    "vk_framegen.comp"),
    ("kVkUiVertSpv",          "vk_ui.vert"),
    ("kVkUiFragSpv",          "vk_ui.frag"),
    ("kVkDecalVertSpv",       "vk_decal.vert"),
    ("kVkDecalFragSpv",       "vk_decal.frag"),
    ("kVkDepthResolveFragSpv","vk_depth_resolve.frag"),
    ("kVkHdrPresentFragSpv",  "vk_hdr_present.frag"),
]

out_lines = [
    "/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */",
    "/* Auto-generated SPIR-V 1.6 shader bytecode for RecoilEngine Vulkan renderer. */",
    "#pragma once",
    "#include <cstddef>",
    "#include <cstdint>",
    "",
    "namespace RecoilVk {",
    "",
]

for sym, filename in SHADERS:
    src = os.path.join(SHADER_DIR, filename)
    spv = src + ".spv"
    cmd = [GLSLC, "--target-env=vulkan1.4", "-O", "-I", SHADER_DIR, src, "-o", spv]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR compiling {filename}:\n{res.stderr}", file=sys.stderr)
        sys.exit(1)

    with open(spv, "rb") as f:
        data = f.read()
    os.remove(spv)
    assert len(data) % 4 == 0
    words = struct.unpack(f"<{len(data)//4}I", data)

    out_lines.append(f"static constexpr uint32_t {sym}[] = {{")
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i+8])
        out_lines.append(f"\t{chunk},")
    out_lines.append("};")
    out_lines.append(f"static constexpr size_t {sym}Words = {len(words)}u;")
    out_lines.append("")
    print(f"Compiled {filename:22s} -> {len(words):5d} words ({len(data):6d} bytes)")

out_lines.append("} // namespace RecoilVk")
out_lines.append("")

out_path = os.path.join(SHADER_DIR, "VkEmbeddedShaders.h")
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))
print(f"Generated {out_path}")
