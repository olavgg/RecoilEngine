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
    ("kVkShadowCutoutFragSpv",  "vk_shadow_cutout.frag"),
    ("kVkModelDepthFragSpv",    "vk_model_depth.frag"),
    ("kVkSkyVertSpv",         "vk_sky.vert"),
    ("kVkSkyFragSpv",         "vk_sky.frag"),
    ("kVkTerrainVertSpv",       "vk_terrain.vert"),
    ("kVkTerrainTaskSpv",       "vk_terrain.task"),
    ("kVkTerrainMeshSpv",       "vk_terrain.mesh"),
    ("kVkTerrainTessVertSpv",   "vk_terrain_tess.vert"),
    ("kVkTerrainFragSpv",       "vk_terrain.frag", "MOTION_VECTORS"),
    ("kVkTerrainPlainFragSpv",  "vk_terrain.frag", "PLAIN_SURFACE"),
    ("kVkMapBorderVertSpv",     "vk_map_border.vert"),
    ("kVkMapBorderFragSpv",     "vk_map_border.frag"),
    ("kVkModelVertSpv",       "vk_model.vert", "MOTION_VECTORS"),
    ("kVkModelFragSpv",       "vk_model.frag", "MOTION_VECTORS"),
    ("kVkModelPlainVertSpv",  "vk_model.vert"),
    ("kVkModelPlainFragSpv",  "vk_model.frag", "PLAIN_SURFACE"),
    ("kVkWaterVertSpv",       "vk_water.vert"),
    ("kVkWaterFragSpv",       "vk_water.frag"),
    ("kVkParticleVertSpv",    "vk_particle.vert"),
    ("kVkParticleFragSpv",    "vk_particle.frag"),
    ("kVkGroundFlashFragSpv", "vk_ground_flash.frag"),
    ("kVkLateGroundFlashFragSpv", "vk_ground_flash.frag", "AFTER_UNITS"),
    ("kVkFlashLayerFragSpv",  "vk_flash_layer.frag"),
    ("kVkSmokeShadowVertSpv", "vk_particle.vert", "SHADOW_PASS"),
    ("kVkSmokeShadowFragSpv", "vk_particle.frag", "SHADOW_PASS"),
    ("kVkNanoVertSpv",        "vk_nanoparticle.vert"),
    ("kVkNanoFragSpv",        "vk_nanoparticle.frag"),
    ("kVkRtxShadowsCompSpv",       "vk_rtx_shadows.comp"),
    ("kVkRtxGiCompSpv",            "vk_rtx_gi.comp"),
    ("kVkRtxRecoilLightsCullCompSpv","vk_rtx_recoillights_cull.comp"),
    ("kVkRtxPathCompSpv",          "vk_rtx_pathtrace.comp"),
    ("kVkRtxPathQualityCompSpv",   "vk_rtx_pathtrace_quality.comp"),
    ("kVkRtxSvgfAtrousCompSpv",    "vk_rtx_svgf_atrous.comp"),
    ("kVkRtxSvgfCompositeCompSpv", "vk_rtx_svgf_composite.comp"),
    ("kVkRtxQualityCompositeCompSpv", "vk_rtx_quality_composite.comp"),
    ("kVkBloomCompSpv",       "vk_bloom.comp"),
    ("kVkEffectGlowCompSpv",  "vk_effect_glow.comp"),
    ("kVkLightGlowCompSpv",   "vk_light_glow.comp"),
    ("kVkRtxDenoiseCompSpv",       "vk_rtx_denoise.comp"),
    ("kVkTaauCompSpv",        "vk_taau.comp"),
    ("kVkPostCompSpv",        "vk_post.comp"),
    ("kVkFrameGenCompSpv",    "vk_framegen.comp"),
    ("kVkUiVertSpv",          "vk_ui.vert"),
    ("kVkUiFragSpv",          "vk_ui.frag"),
    ("kVkDecalVertSpv",       "vk_decal.vert"),
    ("kVkDecalFragSpv",       "vk_decal.frag"),
    ("kVkDepthResolveFragSpv","vk_depth_resolve.frag"),
    ("kVkDepthCopyFragSpv",   "vk_depth_copy.frag"),
    ("kVkCoveredOverlayFragSpv","vk_covered_overlay.frag"),
    ("kVkMapExtensionFragSpv","vk_map_extension.frag"),
    ("kVkParticleLayerFragSpv","vk_particle_layer.frag"),
    ("kVkWidgetGbufferFragSpv","vk_widget_gbuffer.frag"),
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

for sym, filename, *defines in SHADERS:
    src = os.path.join(SHADER_DIR, filename)
    spv = src + ".spv"
    cmd = [GLSLC, "--target-env=vulkan1.4", "-O", "-I", SHADER_DIR, *("-D" + d for d in defines), src, "-o", spv]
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
