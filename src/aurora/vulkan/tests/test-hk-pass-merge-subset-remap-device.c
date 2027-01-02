/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * Verify under the no-op DRM shim across chip families:
 *  1. Part A: remapped superset -> subset -> superset (8RT+Z+S -> 2RT {rt0,rt2}+Z
 *     -> 8RT+Z+S) merges into 1 VDM stream with CmdClearAttachments remap.
 *  2. Part B: remapped subset -> superset with stencil add (2RT {rt0,rt2}+Z:L-
 *     -> 8RT+Z:L-+S:L-) upgrades into 1 VDM stream, updates M5 stage-1
 *     imageblock_bytes, upgrades head_pass, and packs cross-CB after a prior
 *     8RT+Z:LS+S:LS CB (zs_store_keep).
 *  3. Negative controls: >8 draws refused, sampled-image hazard on added RT
 *     refused, non-addable DONT_CARE/NONE color slot refused, and prior-pass
 *     attachment sync hazard across a color-attachment barrier refused.
 *  4. Attachment-barrier (color_att_src) superset upgrade + cross-CB packing,
 *     plus descriptor-buffer lazy-twin FS + read-only Z/S superset upgrade and
 *     submit-time lazy-twin patching.
 */
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_render_pack.h"
#include "hk_shader.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VkDevice device;
static PFN_vkGetDeviceProcAddr gdpa;

static PFN_vkVoidFunction
proc(const char *name)
{
   PFN_vkVoidFunction p = gdpa(device, name);
   CHECK(p);
   return p;
}
#define PROC(name) ((PFN_vk##name)proc("vk" #name))

static const uint32_t vert_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x0000002a, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000000,
   0x00000004, 0x6e69616d, 0x00000000, 0x00000018, 0x0000001c, 0x00030003,
   0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000,
   0x00030005, 0x0000000c, 0x00000070, 0x00060005, 0x00000016, 0x505f6c67,
   0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x00000016, 0x00000000,
   0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x00000016, 0x00000001,
   0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x00000016,
   0x00000002, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006,
   0x00000016, 0x00000003, 0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e,
   0x00030005, 0x00000018, 0x00000000, 0x00060005, 0x0000001c, 0x565f6c67,
   0x65747265, 0x646e4978, 0x00007865, 0x00030047, 0x00000016, 0x00000002,
   0x00050048, 0x00000016, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
   0x00000016, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000016,
   0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x00000016, 0x00000003,
   0x0000000b, 0x00000004, 0x00040047, 0x0000001c, 0x0000000b, 0x0000002a,
   0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
   0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002,
   0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008,
   0x00000009, 0x00000003, 0x0004001c, 0x0000000a, 0x00000007, 0x00000009,
   0x00040020, 0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006,
   0x0000000d, 0xbf800000, 0x0005002c, 0x00000007, 0x0000000e, 0x0000000d,
   0x0000000d, 0x0004002b, 0x00000006, 0x0000000f, 0x40400000, 0x0005002c,
   0x00000007, 0x00000010, 0x0000000f, 0x0000000d, 0x0005002c, 0x00000007,
   0x00000011, 0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012,
   0x0000000e, 0x00000010, 0x00000011, 0x00040017, 0x00000013, 0x00000006,
   0x00000004, 0x0004002b, 0x00000008, 0x00000014, 0x00000001, 0x0004001c,
   0x00000015, 0x00000006, 0x00000014, 0x0006001e, 0x00000016, 0x00000013,
   0x00000006, 0x00000015, 0x00000015, 0x00040020, 0x00000017, 0x00000003,
   0x00000016, 0x0004003b, 0x00000017, 0x00000018, 0x00000003, 0x00040015,
   0x00000019, 0x00000020, 0x00000001, 0x0004002b, 0x00000019, 0x0000001a,
   0x00000000, 0x00040020, 0x0000001b, 0x00000001, 0x00000019, 0x0004003b,
   0x0000001b, 0x0000001c, 0x00000001, 0x0004002b, 0x00000019, 0x0000001e,
   0x00000003, 0x00040020, 0x00000020, 0x00000007, 0x00000007, 0x0004002b,
   0x00000006, 0x00000023, 0x3f000000, 0x0004002b, 0x00000006, 0x00000024,
   0x3f800000, 0x00040020, 0x00000028, 0x00000003, 0x00000013, 0x00050036,
   0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
   0x0004003b, 0x0000000b, 0x0000000c, 0x00000007, 0x0003003e, 0x0000000c,
   0x00000012, 0x0004003d, 0x00000019, 0x0000001d, 0x0000001c, 0x0005008b,
   0x00000019, 0x0000001f, 0x0000001d, 0x0000001e, 0x00050041, 0x00000020,
   0x00000021, 0x0000000c, 0x0000001f, 0x0004003d, 0x00000007, 0x00000022,
   0x00000021, 0x00050051, 0x00000006, 0x00000025, 0x00000022, 0x00000000,
   0x00050051, 0x00000006, 0x00000026, 0x00000022, 0x00000001, 0x00070050,
   0x00000013, 0x00000027, 0x00000025, 0x00000026, 0x00000023, 0x00000024,
   0x00050041, 0x00000028, 0x00000029, 0x00000018, 0x0000001a, 0x0003003e,
   0x00000029, 0x00000027, 0x000100fd, 0x00010038,
};

static const uint32_t frag_2rt_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x00000011, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004,
   0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000e, 0x00030010,
   0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005,
   0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000009, 0x0000306f,
   0x00030005, 0x0000000e, 0x0000316f, 0x00040047, 0x00000009, 0x0000001e,
   0x00000000, 0x00040047, 0x0000000e, 0x0000001e, 0x00000001, 0x00020013,
   0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006,
   0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020,
   0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009,
   0x00000003, 0x0004002b, 0x00000006, 0x0000000a, 0x3f800000, 0x0004002b,
   0x00000006, 0x0000000b, 0x3e800000, 0x0004002b, 0x00000006, 0x0000000c,
   0x00000000, 0x0007002c, 0x00000007, 0x0000000d, 0x0000000a, 0x0000000b,
   0x0000000c, 0x0000000a, 0x0004003b, 0x00000008, 0x0000000e, 0x00000003,
   0x0004002b, 0x00000006, 0x0000000f, 0x3f000000, 0x0007002c, 0x00000007,
   0x00000010, 0x0000000c, 0x0000000f, 0x0000000a, 0x0000000a, 0x00050036,
   0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
   0x0003003e, 0x00000009, 0x0000000d, 0x0003003e, 0x0000000e, 0x00000010,
   0x000100fd, 0x00010038,
};

static const uint32_t frag_8rt_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x00000021, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x000d000f, 0x00000004,
   0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x0000000f,
   0x00000012, 0x00000015, 0x00000018, 0x0000001b, 0x0000001e, 0x00030010,
   0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005,
   0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000009, 0x0000306f,
   0x00030005, 0x0000000c, 0x0000316f, 0x00030005, 0x0000000f, 0x0000326f,
   0x00030005, 0x00000012, 0x0000336f, 0x00030005, 0x00000015, 0x0000346f,
   0x00030005, 0x00000018, 0x0000356f, 0x00030005, 0x0000001b, 0x0000366f,
   0x00030005, 0x0000001e, 0x0000376f, 0x00040047, 0x00000009, 0x0000001e,
   0x00000000, 0x00040047, 0x0000000c, 0x0000001e, 0x00000001, 0x00040047,
   0x0000000f, 0x0000001e, 0x00000002, 0x00040047, 0x00000012, 0x0000001e,
   0x00000003, 0x00040047, 0x00000015, 0x0000001e, 0x00000004, 0x00040047,
   0x00000018, 0x0000001e, 0x00000005, 0x00040047, 0x0000001b, 0x0000001e,
   0x00000006, 0x00040047, 0x0000001e, 0x0000001e, 0x00000007, 0x00020013,
   0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006,
   0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020,
   0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009,
   0x00000003, 0x0004002b, 0x00000006, 0x0000000a, 0x3dcccccd, 0x0007002c,
   0x00000007, 0x0000000b, 0x0000000a, 0x0000000a, 0x0000000a, 0x0000000a,
   0x0004003b, 0x00000008, 0x0000000c, 0x00000003, 0x0004002b, 0x00000006,
   0x0000000d, 0x3e4ccccd, 0x0007002c, 0x00000007, 0x0000000e, 0x0000000d,
   0x0000000d, 0x0000000d, 0x0000000d, 0x0004003b, 0x00000008, 0x0000000f,
   0x00000003, 0x0004002b, 0x00000006, 0x00000010, 0x3e99999a, 0x0007002c,
   0x00000007, 0x00000011, 0x00000010, 0x00000010, 0x00000010, 0x00000010,
   0x0004003b, 0x00000008, 0x00000012, 0x00000003, 0x0004002b, 0x00000006,
   0x00000013, 0x3ecccccd, 0x0007002c, 0x00000007, 0x00000014, 0x00000013,
   0x00000013, 0x00000013, 0x00000013, 0x0004003b, 0x00000008, 0x00000015,
   0x00000003, 0x0004002b, 0x00000006, 0x00000016, 0x3f000000, 0x0007002c,
   0x00000007, 0x00000017, 0x00000016, 0x00000016, 0x00000016, 0x00000016,
   0x0004003b, 0x00000008, 0x00000018, 0x00000003, 0x0004002b, 0x00000006,
   0x00000019, 0x3f19999a, 0x0007002c, 0x00000007, 0x0000001a, 0x00000019,
   0x00000019, 0x00000019, 0x00000019, 0x0004003b, 0x00000008, 0x0000001b,
   0x00000003, 0x0004002b, 0x00000006, 0x0000001c, 0x3f333333, 0x0007002c,
   0x00000007, 0x0000001d, 0x0000001c, 0x0000001c, 0x0000001c, 0x0000001c,
   0x0004003b, 0x00000008, 0x0000001e, 0x00000003, 0x0004002b, 0x00000006,
   0x0000001f, 0x3f4ccccd, 0x0007002c, 0x00000007, 0x00000020, 0x0000001f,
   0x0000001f, 0x0000001f, 0x0000001f, 0x00050036, 0x00000002, 0x00000004,
   0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0003003e, 0x00000009,
   0x0000000b, 0x0003003e, 0x0000000c, 0x0000000e, 0x0003003e, 0x0000000f,
   0x00000011, 0x0003003e, 0x00000012, 0x00000014, 0x0003003e, 0x00000015,
   0x00000017, 0x0003003e, 0x00000018, 0x0000001a, 0x0003003e, 0x0000001b,
   0x0000001d, 0x0003003e, 0x0000001e, 0x00000020, 0x000100fd, 0x00010038,
};

static const uint32_t frag_sample_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x0000001d, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000004,
   0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000016, 0x00000018,
   0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001c2,
   0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000009,
   0x00000063, 0x00030005, 0x0000000d, 0x00786574, 0x00030005, 0x00000016,
   0x0000306f, 0x00030005, 0x00000018, 0x0000316f, 0x00040047, 0x0000000d,
   0x00000021, 0x00000000, 0x00040047, 0x0000000d, 0x00000022, 0x00000000,
   0x00040047, 0x00000016, 0x0000001e, 0x00000000, 0x00040047, 0x00000018,
   0x0000001e, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
   0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
   0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000007, 0x00000007,
   0x00090019, 0x0000000a, 0x00000006, 0x00000001, 0x00000000, 0x00000000,
   0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x0000000b, 0x0000000a,
   0x00040020, 0x0000000c, 0x00000000, 0x0000000b, 0x0004003b, 0x0000000c,
   0x0000000d, 0x00000000, 0x00040015, 0x0000000f, 0x00000020, 0x00000001,
   0x00040017, 0x00000010, 0x0000000f, 0x00000002, 0x0004002b, 0x0000000f,
   0x00000011, 0x00000000, 0x0005002c, 0x00000010, 0x00000012, 0x00000011,
   0x00000011, 0x00040020, 0x00000015, 0x00000003, 0x00000007, 0x0004003b,
   0x00000015, 0x00000016, 0x00000003, 0x0004003b, 0x00000015, 0x00000018,
   0x00000003, 0x0004002b, 0x00000006, 0x00000019, 0x3f800000, 0x0007002c,
   0x00000007, 0x0000001a, 0x00000019, 0x00000019, 0x00000019, 0x00000019,
   0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
   0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003d,
   0x0000000b, 0x0000000e, 0x0000000d, 0x00040064, 0x0000000a, 0x00000013,
   0x0000000e, 0x0007005f, 0x00000007, 0x00000014, 0x00000013, 0x00000012,
   0x00000002, 0x00000011, 0x0003003e, 0x00000009, 0x00000014, 0x0004003d,
   0x00000007, 0x00000017, 0x00000009, 0x0003003e, 0x00000016, 0x00000017,
   0x0004003d, 0x00000007, 0x0000001b, 0x00000009, 0x00050083, 0x00000007,
   0x0000001c, 0x0000001a, 0x0000001b, 0x0003003e, 0x00000018, 0x0000001c,
   0x000100fd, 0x00010038,
};

/* Fragment shader sampling a combined image sampler with textureLod (triggers
 * border/minLod emulation and therefore late_desc_lazy_twin under
 * VK_EXT_descriptor_buffer) and writing locations 0 and 1. */
static const uint32_t frag_sample_lod_code[] = {
   0x07230203, 0x00010600, 0x0008000b, 0x00000020, 0x00000000, 0x00020011,
   0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
   0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0009000f, 0x00000004,
   0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000010, 0x00000019,
   0x0000001b, 0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002,
   0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005,
   0x00000009, 0x00000063, 0x00030005, 0x0000000d, 0x00786574, 0x00060005,
   0x00000010, 0x465f6c67, 0x43676172, 0x64726f6f, 0x00000000, 0x00030005,
   0x00000019, 0x0000306f, 0x00030005, 0x0000001b, 0x0000316f, 0x00040047,
   0x0000000d, 0x00000021, 0x00000000, 0x00040047, 0x0000000d, 0x00000022,
   0x00000000, 0x00040047, 0x00000010, 0x0000000b, 0x0000000f, 0x00040047,
   0x00000019, 0x0000001e, 0x00000000, 0x00040047, 0x0000001b, 0x0000001e,
   0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
   0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
   0x00000004, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00090019,
   0x0000000a, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000,
   0x00000001, 0x00000000, 0x0003001b, 0x0000000b, 0x0000000a, 0x00040020,
   0x0000000c, 0x00000000, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d,
   0x00000000, 0x00040020, 0x0000000f, 0x00000001, 0x00000007, 0x0004003b,
   0x0000000f, 0x00000010, 0x00000001, 0x00040017, 0x00000011, 0x00000006,
   0x00000002, 0x0004002b, 0x00000006, 0x00000014, 0x3c800000, 0x0004002b,
   0x00000006, 0x00000016, 0x00000000, 0x00040020, 0x00000018, 0x00000003,
   0x00000007, 0x0004003b, 0x00000018, 0x00000019, 0x00000003, 0x0004003b,
   0x00000018, 0x0000001b, 0x00000003, 0x0004002b, 0x00000006, 0x0000001c,
   0x3f800000, 0x0007002c, 0x00000007, 0x0000001d, 0x0000001c, 0x0000001c,
   0x0000001c, 0x0000001c, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
   0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000008, 0x00000009,
   0x00000007, 0x0004003d, 0x0000000b, 0x0000000e, 0x0000000d, 0x0004003d,
   0x00000007, 0x00000012, 0x00000010, 0x0007004f, 0x00000011, 0x00000013,
   0x00000012, 0x00000012, 0x00000000, 0x00000001, 0x0005008e, 0x00000011,
   0x00000015, 0x00000013, 0x00000014, 0x00070058, 0x00000007, 0x00000017,
   0x0000000e, 0x00000015, 0x00000002, 0x00000016, 0x0003003e, 0x00000009,
   0x00000017, 0x0004003d, 0x00000007, 0x0000001a, 0x00000009, 0x0003003e,
   0x00000019, 0x0000001a, 0x0004003d, 0x00000007, 0x0000001e, 0x00000009,
   0x00050083, 0x00000007, 0x0000001f, 0x0000001d, 0x0000001e, 0x0003003e,
   0x0000001b, 0x0000001f, 0x000100fd, 0x00010038,
};

static VkImage
make_image(VkFormat fmt, VkImageUsageFlags usage, VkDeviceMemory *mem_out)
{
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = fmt,
      .extent = {64, 64, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage img = VK_NULL_HANDLE;
   CHECK(PROC(CreateImage)(device, &ci, NULL, &img) == VK_SUCCESS);

   VkMemoryRequirements req;
   PROC(GetImageMemoryRequirements)(device, img, &req);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = ffs(req.memoryTypeBits) - 1,
   };
   CHECK(PROC(AllocateMemory)(device, &mai, NULL, mem_out) == VK_SUCCESS);
   CHECK(PROC(BindImageMemory)(device, img, *mem_out, 0) == VK_SUCCESS);
   return img;
}

static VkImageView
make_view(VkImage img, VkFormat fmt, VkImageAspectFlags aspect)
{
   VkImageViewCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = fmt,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   VkImageView iv = VK_NULL_HANDLE;
   CHECK(PROC(CreateImageView)(device, &ci, NULL, &iv) == VK_SUCCESS);
   return iv;
}

static VkPipeline
make_dyn_pipeline_ex(VkPipelineLayout layout, VkShaderModule vs_mod,
                     VkShaderModule fs_mod, uint32_t color_count,
                     bool has_stencil, VkPipelineCreateFlags flags,
                     bool atlas)
{
   VkFormat fmts[8];
   VkPipelineColorBlendAttachmentState blends[8] = {0};
   for (uint32_t i = 0; i < color_count; ++i) {
      fmts[i] = VK_FORMAT_R8G8B8A8_UNORM;
      blends[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                                 VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT |
                                 VK_COLOR_COMPONENT_A_BIT;
   }

   VkPipelineRenderingCreateInfo rend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = color_count,
      .pColorAttachmentFormats = fmts,
      .depthAttachmentFormat = atlas ? VK_FORMAT_UNDEFINED
                                     : VK_FORMAT_D32_SFLOAT_S8_UINT,
      .stencilAttachmentFormat =
         has_stencil ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_UNDEFINED,
   };
   VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .module = vs_mod,
         .pName = "main",
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fs_mod,
         .pName = "main",
      },
   };
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkViewport vp = {0, 0, 64, 64, 0, 1};
   VkRect2D sc = {{0, 0}, {64, 64}};
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &vp,
      .scissorCount = 1,
      .pScissors = &sc,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = !atlas,
      .depthWriteEnable = VK_FALSE,
      .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
      .stencilTestEnable = has_stencil ? VK_TRUE : VK_FALSE,
      .front = {
         .failOp = VK_STENCIL_OP_KEEP,
         .passOp = VK_STENCIL_OP_KEEP,
         .depthFailOp = VK_STENCIL_OP_KEEP,
         .compareOp = VK_COMPARE_OP_EQUAL,
         .compareMask = 0xff,
         .writeMask = 0x0,
         .reference = 1,
      },
      .back = {
         .failOp = VK_STENCIL_OP_KEEP,
         .passOp = VK_STENCIL_OP_KEEP,
         .depthFailOp = VK_STENCIL_OP_KEEP,
         .compareOp = VK_COMPARE_OP_EQUAL,
         .compareMask = 0xff,
         .writeMask = 0x0,
         .reference = 1,
      },
   };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = color_count,
      .pAttachments = blends,
   };
   const VkDynamicState scissor = VK_DYNAMIC_STATE_SCISSOR;
   const VkPipelineDynamicStateCreateInfo dynamic = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &scissor,
   };
   VkGraphicsPipelineCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rend,
      .flags = flags,
      .stageCount = 2,
      .pStages = stages,
      .pVertexInputState = &vi,
      .pInputAssemblyState = &ia,
      .pViewportState = &vps,
      .pDynamicState = atlas ? &dynamic : NULL,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pDepthStencilState = &ds,
      .pColorBlendState = &cb,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   CHECK(PROC(CreateGraphicsPipelines)(device, VK_NULL_HANDLE, 1, &pci, NULL,
                                       &pipe) == VK_SUCCESS);
   return pipe;
}

static VkPipeline
make_dyn_pipeline(VkPipelineLayout layout, VkShaderModule vs_mod,
                  VkShaderModule fs_mod, uint32_t color_count, bool has_stencil)
{
   return make_dyn_pipeline_ex(layout, vs_mod, fs_mod, color_count, has_stencil,
                               0, false);
}

static void
emit_att_barrier(VkCommandBuffer vk_cmd)
{
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   PROC(CmdPipelineBarrier2)(vk_cmd, &dep);
}

static void
begin_atlas_pass(VkCommandBuffer cb, VkPipeline atlas, VkImageView view,
                 VkRect2D area)
{
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = area,
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
   };
   PROC(CmdBeginRendering)(cb, &ri);
   PROC(CmdBindPipeline)(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, atlas);
   PROC(CmdSetScissor)(cb, 0, 1, &area);
}

static unsigned
count_vdm_streams(const struct hk_cmd_buffer *cmd, struct hk_cs **first_out)
{
   unsigned n = 0;
   if (first_out)
      *first_out = NULL;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type == HK_CS_VDM) {
         if (n == 0 && first_out)
            *first_out = cs;
         n++;
      }
   }
   return n;
}

static VkCommandBuffer
alloc_and_begin(VkCommandPool pool)
{
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer vk_cmd = VK_NULL_HANDLE;
   CHECK(PROC(AllocateCommandBuffers)(device, &cbai, &vk_cmd) == VK_SUCCESS);
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   CHECK(PROC(BeginCommandBuffer)(vk_cmd, &bi) == VK_SUCCESS);
   return vk_cmd;
}

static void
fill_8rt_info(VkRenderingInfo *ri, VkRenderingAttachmentInfo colors[8],
              VkRenderingAttachmentInfo *depth,
              VkRenderingAttachmentInfo *stencil, VkImageView iv_c[8],
              VkImageView iv_ds, VkAttachmentLoadOp color_load,
              VkAttachmentStoreOp zs_store, bool with_stencil)
{
   memset(colors, 0, 8 * sizeof(colors[0]));
   for (uint32_t i = 0; i < 8; ++i) {
      colors[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = iv_c[i],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = color_load,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   *depth = (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = iv_ds,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = zs_store,
   };
   *stencil = *depth;
   *ri = (VkRenderingInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {64, 64}},
      .layerCount = 1,
      .colorAttachmentCount = 8,
      .pColorAttachments = colors,
      .pDepthAttachment = depth,
      .pStencilAttachment = with_stencil ? stencil : NULL,
   };
}

int
main(void)
{
   PFN_vkCreateInstance create_instance =
      (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance");
   CHECK(create_instance);

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance = VK_NULL_HANDLE;
   CHECK(create_instance(&ici, NULL, &instance) == VK_SUCCESS);

   PFN_vkEnumeratePhysicalDevices enum_phys =
      (PFN_vkEnumeratePhysicalDevices)vk_icdGetInstanceProcAddr(
         instance, "vkEnumeratePhysicalDevices");
   PFN_vkEnumerateDeviceExtensionProperties enum_exts =
      (PFN_vkEnumerateDeviceExtensionProperties)vk_icdGetInstanceProcAddr(
         instance, "vkEnumerateDeviceExtensionProperties");
   PFN_vkCreateDevice create_device =
      (PFN_vkCreateDevice)vk_icdGetInstanceProcAddr(instance, "vkCreateDevice");
   gdpa = (PFN_vkGetDeviceProcAddr)vk_icdGetInstanceProcAddr(
      instance, "vkGetDeviceProcAddr");
   PFN_vkDestroyInstance destroy_instance =
      (PFN_vkDestroyInstance)vk_icdGetInstanceProcAddr(instance,
                                                       "vkDestroyInstance");
   CHECK(enum_phys && enum_exts && create_device && gdpa && destroy_instance);

   uint32_t count = 1;
   VkPhysicalDevice phys = VK_NULL_HANDLE;
   CHECK(enum_phys(instance, &count, &phys) == VK_SUCCESS && count == 1);

   uint32_t ext_count = 0;
   CHECK(enum_exts(phys, NULL, &ext_count, NULL) == VK_SUCCESS);
   VkExtensionProperties *exts =
      ext_count ? calloc(ext_count, sizeof(*exts)) : NULL;
   if (ext_count) {
      CHECK(exts != NULL);
      CHECK(enum_exts(phys, NULL, &ext_count, exts) == VK_SUCCESS);
   }
   bool has_desc_buf = false;
   bool has_custom_border = false;
   for (uint32_t i = 0; i < ext_count; ++i) {
      if (!strcmp(exts[i].extensionName,
                  VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME))
         has_desc_buf = true;
      else if (!strcmp(exts[i].extensionName,
                       VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME))
         has_custom_border = true;
   }
   free(exts);

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceCustomBorderColorFeaturesEXT feat_cb = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
      .customBorderColors = VK_TRUE,
      .customBorderColorWithoutFormat = VK_TRUE,
   };
   VkPhysicalDeviceDescriptorBufferFeaturesEXT feat_db = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
      .descriptorBuffer = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features feat13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .synchronization2 = VK_TRUE,
      .dynamicRendering = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features feat12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &feat13,
      .bufferDeviceAddress = VK_TRUE,
   };
   const char *enabled_exts[2];
   uint32_t enabled_ext_count = 0;
   void **tail_pnext = &feat13.pNext;
   if (has_desc_buf) {
      enabled_exts[enabled_ext_count++] =
         VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME;
      *tail_pnext = &feat_db;
      tail_pnext = &feat_db.pNext;
   }
   if (has_custom_border) {
      enabled_exts[enabled_ext_count++] =
         VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME;
      *tail_pnext = &feat_cb;
   }
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &feat12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = enabled_ext_count,
      .ppEnabledExtensionNames = enabled_ext_count ? enabled_exts : NULL,
   };
   CHECK(create_device(phys, &dci, NULL, &device) == VK_SUCCESS);

   VK_FROM_HANDLE(hk_device, hk_dev, device);
   const bool merge_ok = hk_pass_merge_supported(hk_dev->dev.chip);

   VkDeviceMemory mem_c[8], mem_ds;
   VkImage img_c[8], img_ds;
   VkImageView iv_c[8], iv_ds;
   for (uint32_t i = 0; i < 8; ++i) {
      img_c[i] = make_image(
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         &mem_c[i]);
      iv_c[i] = make_view(img_c[i], VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_ASPECT_COLOR_BIT);
   }
   img_ds = make_image(VK_FORMAT_D32_SFLOAT_S8_UINT,
                       VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &mem_ds);
   iv_ds = make_view(img_ds, VK_FORMAT_D32_SFLOAT_S8_UINT,
                     VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);

   VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
   };
   VkSampler sampler = VK_NULL_HANDLE;
   CHECK(PROC(CreateSampler)(device, &sci, NULL, &sampler) == VK_SUCCESS);

   VkDescriptorSetLayoutBinding dslb = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   VkDescriptorSetLayoutCreateInfo dsl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &dslb,
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   CHECK(PROC(CreateDescriptorSetLayout)(device, &dsl_ci, NULL, &dsl) ==
         VK_SUCCESS);

   VkPipelineLayoutCreateInfo pl_empty_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   };
   VkPipelineLayout layout_empty = VK_NULL_HANDLE;
   CHECK(PROC(CreatePipelineLayout)(device, &pl_empty_ci, NULL,
                                    &layout_empty) == VK_SUCCESS);

   VkPipelineLayoutCreateInfo pl_samp_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
   };
   VkPipelineLayout layout_samp = VK_NULL_HANDLE;
   CHECK(PROC(CreatePipelineLayout)(device, &pl_samp_ci, NULL, &layout_samp) ==
         VK_SUCCESS);

   VkDescriptorPoolSize dps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2};
   VkDescriptorPoolCreateInfo dp_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 2,
      .poolSizeCount = 1,
      .pPoolSizes = &dps,
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   CHECK(PROC(CreateDescriptorPool)(device, &dp_ci, NULL, &dpool) ==
         VK_SUCCESS);
   VkDescriptorSetAllocateInfo ds_ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   VkDescriptorSet dset = VK_NULL_HANDLE;
   CHECK(PROC(AllocateDescriptorSets)(device, &ds_ai, &dset) == VK_SUCCESS);
   VkDescriptorSet dset_other = VK_NULL_HANDLE;
   CHECK(PROC(AllocateDescriptorSets)(device, &ds_ai, &dset_other) ==
         VK_SUCCESS);
   VkDescriptorImageInfo dii = {
      .sampler = sampler,
      .imageView = iv_c[3],
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   VkDescriptorImageInfo dii_other = {
      .sampler = sampler,
      .imageView = iv_c[7],
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   VkWriteDescriptorSet wds[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &dii,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset_other,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &dii_other,
      },
   };
   PROC(UpdateDescriptorSets)(device, 2, wds, 0, NULL);

   VkShaderModuleCreateInfo vs_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(vert_code),
      .pCode = vert_code,
   };
   VkShaderModuleCreateInfo fs2_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(frag_2rt_code),
      .pCode = frag_2rt_code,
   };
   VkShaderModuleCreateInfo fs8_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(frag_8rt_code),
      .pCode = frag_8rt_code,
   };
   VkShaderModuleCreateInfo fss_ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(frag_sample_code),
      .pCode = frag_sample_code,
   };
   VkShaderModule vs_mod, fs2_mod, fs8_mod, fss_mod;
   CHECK(PROC(CreateShaderModule)(device, &vs_ci, NULL, &vs_mod) == VK_SUCCESS);
   CHECK(PROC(CreateShaderModule)(device, &fs2_ci, NULL, &fs2_mod) ==
         VK_SUCCESS);
   CHECK(PROC(CreateShaderModule)(device, &fs8_ci, NULL, &fs8_mod) ==
         VK_SUCCESS);
   CHECK(PROC(CreateShaderModule)(device, &fss_ci, NULL, &fss_mod) ==
         VK_SUCCESS);

   VkPipeline pipe_8rt =
      make_dyn_pipeline(layout_empty, vs_mod, fs8_mod, 8, true);
   VkPipeline pipe_4rt =
      make_dyn_pipeline(layout_empty, vs_mod, fs8_mod, 4, true);
   VkPipeline pipe_2rt =
      make_dyn_pipeline(layout_empty, vs_mod, fs2_mod, 2, false);
   VkPipeline pipe_samp =
      make_dyn_pipeline(layout_samp, vs_mod, fss_mod, 2, false);

   VkCommandPoolCreateInfo cp_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VkCommandPool pool = VK_NULL_HANDLE;
   CHECK(PROC(CreateCommandPool)(device, &cp_ci, NULL, &pool) == VK_SUCCESS);

   VkPipeline atlas =
      make_dyn_pipeline_ex(layout_empty, vs_mod, fs2_mod, 1, false, 0, true);
   /* A retained full clear can supply the untouched pixels after the draw.
    * An offset draw or another image must still start a new stream. */
   for (unsigned which = 0; agx_chip_native_agx3(hk_dev->dev.chip) && which < 7;
        ++which) {
      const bool partial = which >= 4;
      const bool combine = which == 0 || which == 3 || which == 4 || which == 5;
      const bool split = which == 3 || which == 5;
      const unsigned size = partial ? 43 : 64;
      VkCommandBuffer cb = alloc_and_begin(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const VkRenderingAttachmentInfo color = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = iv_c[0],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .clearValue.color.float32 = {0.5f, 0.25f, 0.75f, 1.0f},
      };
      const VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {size, size}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &color,
      };
      PROC(CmdBeginRendering)(cb, &ri);
      PROC(CmdEndRendering)(cb);
      emit_att_barrier(cb);
      const VkRect2D box = {{which == 1, 0}, {19, which == 6 ? 44 : 27}};
      begin_atlas_pass(cb, atlas, iv_c[which == 2], box);
      struct hk_cs *first = cmd->current_cs.gfx;
      if (combine) {
         CHECK(first && first->multiple_render_areas);
         CHECK(first->cr.process_empty_tiles == !partial && !first->cr.whole_attachments);
         CHECK(first->area_x1 == size && first->area_y1 == size);
         CHECK(!memcmp(&cmd->state.gfx.render.area, &box, sizeof(box)));
         CHECK(!cmd->state.deferred_clear_count);
      } else {
         CHECK(first && !first->multiple_render_areas);
      }
      PROC(CmdDraw)(cb, 3, 1, 0, 0);
      if (split) {
         CHECK(util_dynarray_resize_bytes_zero(&first->scissor, UINT16_MAX,
                                               AGX_SCISSOR_LENGTH));
         PROC(CmdSetScissor)(cb, 0, 1, &(VkRect2D){{1, 1}, {15, 16}});
         PROC(CmdDraw)(cb, 3, 1, 0, 0);
         CHECK(cmd->current_cs.gfx != first);
         CHECK(cmd->current_cs.gfx->area_x1 == 19);
         CHECK(cmd->current_cs.gfx->area_y1 == 27);
         CHECK(!cmd->current_cs.gfx->cr.process_empty_tiles);
      }
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      if (combine) {
         CHECK(count_vdm_streams(cmd, NULL) == (split ? 2 : 1));
         CHECK(first->cr.process_empty_tiles == !partial);
         CHECK(!cmd->render_pack.head && !cmd->render_pack.tail);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* One atlas, five LOAD/STORE scopes. Keep the first area's far edge
    * and the next area's bottom edge when reopening the stream. */
   for (unsigned hazard = 0; agx_chip_native_agx3(hk_dev->dev.chip) && hazard < 2;
        ++hazard) {
      VkCommandBuffer cb = alloc_and_begin(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const VkRect2D chain[] = {
         {{41, 4}, {16, 12}}, {{6, 39}, {13, 15}},
         {{6, 39}, {13, 15}}, {{9, 45}, {16, 13}}, {{5, 8}, {12, 12}},
      };
      /* The origin scope ends its stream. The second rectangle doesn't
       * depend on it. A third, disjoint rectangle shares the first tile
       * and must not join the second stream without the first tile wait. */
      const VkRect2D separate[] = {
         {{0, 0}, {8, 8}}, {{41, 4}, {16, 12}}, {{18, 19}, {8, 8}},
      };
      const VkRect2D *boxes = hazard ? separate : chain;
      const unsigned num = hazard ? ARRAY_SIZE(separate) : ARRAY_SIZE(chain);
      for (unsigned i = 0; i < num; ++i) {
         begin_atlas_pass(cb, atlas, iv_c[0], boxes[i]);
         for (unsigned draw = 0; draw < (hazard ? 6 : 1); ++draw)
            PROC(CmdDraw)(cb, 3, 1, 0, 0);
         PROC(CmdEndRendering)(cb);
         if (!hazard && i + 1 < num)
            emit_att_barrier(cb);
      }
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      struct hk_cs *first;
      CHECK(count_vdm_streams(cmd, &first) == (hazard ? 3 : 1));
      if (hazard) {
         const struct hk_cs *last = list_last_entry(&cmd->control_streams,
                                                    struct hk_cs, node);
         CHECK(last->sync.dep_ta[HK_SYNC_VDM].cut == first);
      } else {
         CHECK(first->multiple_render_areas && first->stats.cmds == num);
         CHECK(first->area_x1 == 57 && first->area_y1 == 58);
         CHECK(!first->cr.whole_attachments && !first->cr.process_empty_tiles);
         CHECK(!first->intra_pack_valid);
         CHECK(!cmd->render_pack.head && !cmd->render_pack.tail);
         /* The repeated rectangle still has the same writer. */
         CHECK(util_dynarray_num_elements(&cmd->sync_pass_records,
                                          struct hk_sync_pass_record) == num - 1);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }

   /* A -> B -> B reopens the same stream twice. Exhaust its scissor
    * indices during the repeated B so the last draw needs a new stream. */
   if (agx_chip_native_agx3(hk_dev->dev.chip)) {
      VkCommandBuffer cb = alloc_and_begin(pool);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, cb);
      const VkRect2D a = {{41, 4}, {16, 12}}, b = {{12, 12}, {16, 16}};
      for (unsigned i = 0; i < 2; ++i) {
         begin_atlas_pass(cb, atlas, iv_c[0], i ? b : a);
         PROC(CmdDraw)(cb, 3, 1, 0, 0);
         PROC(CmdEndRendering)(cb);
         emit_att_barrier(cb);
      }
      begin_atlas_pass(cb, atlas, iv_c[0], b);
      PROC(CmdDraw)(cb, 3, 1, 0, 0);
      struct hk_cs *first = cmd->current_cs.gfx;
      CHECK(first && first->multiple_render_areas && first->stats.cmds == 3);
      CHECK(util_dynarray_resize_bytes_zero(&first->scissor, UINT16_MAX,
                                            AGX_SCISSOR_LENGTH));
      const VkRect2D inset = {{13, 13}, {14, 14}};
      PROC(CmdSetScissor)(cb, 0, 1, &inset);
      PROC(CmdDraw)(cb, 3, 1, 0, 0);
      struct hk_cs *writer = cmd->current_cs.gfx;
      CHECK(writer && writer != first && writer->stats.cmds == 1);
      PROC(CmdEndRendering)(cb);

      /* A disjoint origin rectangle shares B's tile. No API barrier
       * supplies this wait, so it must come from the tile footprint. */
      begin_atlas_pass(cb, atlas, iv_c[0], (VkRect2D){{0, 0}, {8, 8}});
      /* Keep the consumer on the graphics queue. */
      for (unsigned draw = 0; draw <= HK_FS2CS_MAX_DRAWS; ++draw)
         PROC(CmdDraw)(cb, 3, 1, 0, 0);
      PROC(CmdEndRendering)(cb);
      CHECK(PROC(EndCommandBuffer)(cb) == VK_SUCCESS);
      CHECK(count_vdm_streams(cmd, NULL) == 3);
      const struct hk_cs *last =
         list_last_entry(&cmd->control_streams, struct hk_cs, node);
      CHECK(last->sync.dep_ta[HK_SYNC_VDM].cut == writer);
      PROC(FreeCommandBuffers)(device, pool, 1, &cb);
   }
   PROC(DestroyPipeline)(device, atlas, NULL);

   /* Case 1 (Part A): 8RT+Z+S -> 2RT {rt0, rt2}+Z -> 8RT+Z+S in 1 CB, plus
    * CmdClearAttachments on remapped API color slot 1 (-> tile slot 2). */
   {
      VkCommandBuffer vk_cmd = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri8;
      fill_8rt_info(&ri8, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                    true);

      PROC(CmdBeginRendering)(vk_cmd, &ri8);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_8rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);

      VkRenderingAttachmentInfo c2[2] = {c8[0], c8[2]};
      c2[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      c2[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      VkRenderingAttachmentInfo d2 = d8;
      d2.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c2,
         .pDepthAttachment = &d2,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri2);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      VkClearAttachment ca = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = 1,
         .clearValue.color.float32 = {0.25f, 0.5f, 0.75f, 1.0f},
      };
      VkClearRect cr = {.rect = {{0, 0}, {32, 32}}, .layerCount = 1};
      PROC(CmdClearAttachments)(vk_cmd, 1, &ca, 1, &cr);
      PROC(CmdEndRendering)(vk_cmd);

      for (uint32_t i = 0; i < 8; ++i)
         c8[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      PROC(CmdBeginRendering)(vk_cmd, &ri8);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_8rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);

      CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);
      VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
      struct hk_cs *first = NULL;
      const unsigned n_vdm = count_vdm_streams(cmd, &first);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      if (merge_ok) {
         CHECK(n_vdm == 1);
         CHECK(first && first->tib.sample_size_B == 32);
         CHECK(first->stats.cmds >= 3);
      } else {
         CHECK(n_vdm == 3);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
   }

   /* Case 2a (Part B across all tilebuffer capacities): 2RT {rt0, rt2}+Z:L-
    * (2 draws) -> 4RT+Z:L-+S:L- in 1 CB (8B -> 16B preserves tile_size on
    * both 16 KiB AGX2 and 32 KiB+ AGX3 chips), PLUS cross-CB Z/S STORE->NONE
    * packing after CB1 (4RT+Z:LS+S:LS). */
   uint16_t tile_size_4rt = 0;
   {
      VkCommandBuffer vk_cb1 = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri4_ls;
      fill_8rt_info(&ri4_ls, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                    true);
      ri4_ls.colorAttachmentCount = 4;
      PROC(CmdBeginRendering)(vk_cb1, &ri4_ls);
      PROC(CmdBindPipeline)(vk_cb1, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_4rt);
      PROC(CmdDraw)(vk_cb1, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cb1);
      CHECK(PROC(EndCommandBuffer)(vk_cb1) == VK_SUCCESS);

      VkCommandBuffer vk_cb2 = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c2[2] = {c8[0], c8[2]};
      c2[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      c2[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      VkRenderingAttachmentInfo d2 = d8;
      d2.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c2,
         .pDepthAttachment = &d2,
      };
      PROC(CmdBeginRendering)(vk_cb2, &ri2);
      PROC(CmdBindPipeline)(vk_cb2, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2rt);
      PROC(CmdDraw)(vk_cb2, 3, 1, 0, 0);
      PROC(CmdDraw)(vk_cb2, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cb2);

      VkRenderingInfo ri4_ro;
      fill_8rt_info(&ri4_ro, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                    true);
      ri4_ro.colorAttachmentCount = 4;
      PROC(CmdBeginRendering)(vk_cb2, &ri4_ro);
      PROC(CmdBindPipeline)(vk_cb2, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_4rt);
      PROC(CmdDraw)(vk_cb2, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cb2);
      CHECK(PROC(EndCommandBuffer)(vk_cb2) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cb1, vk_cb1);
      VK_FROM_HANDLE(hk_cmd_buffer, cb2, vk_cb2);
      struct hk_cs *cs1 = NULL, *cs2 = NULL;
      const unsigned n1 = count_vdm_streams(cb1, &cs1);
      const unsigned n2 = count_vdm_streams(cb2, &cs2);
      CHECK(!vk_command_buffer_has_error(&cb1->vk));
      CHECK(!vk_command_buffer_has_error(&cb2->vk));
      CHECK(n1 == 1 && cs1);
      tile_size_4rt = cs1->tib.tile_size;
      if (merge_ok) {
         CHECK(n2 == 1);
         CHECK(cs2 && cs2->tib.sample_size_B == 16);
         CHECK(cs2->stats.cmds == 3);
         agx_unpack(NULL, &cs2->cr.zls_control, ZLS_CONTROL, zc);
         CHECK(zc.z_load && zc.s_load);
         CHECK(cb2->render_pack.head);
         CHECK(cb2->render_pack.head_pass.color_count == 4);
         CHECK(cb2->render_pack.head_pass.att[HK_RENDER_PACK_STENCIL].iview !=
               NULL);
         struct hk_render_pack_run_state run;
         hk_render_pack_run_start(&run, cb1, cs1);
         const char *bwhy = hk_render_pack_boundary(&run, cb1, cb2, cs2, cs1);
         if (bwhy) {
            fprintf(stderr, "unexpected 4RT cross-CB boundary refusal: %s\n",
                    bwhy);
            exit(1);
         }
      } else {
         CHECK(n2 == 2);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cb2);
   }

   /* Case 2b (Part B 8RT): 2RT {rt0, rt2}+Z:L- (2 draws) -> 8RT+Z:L-+S:L- in
    * 1 CB, PLUS cross-CB packing after CB1 (8RT+Z:LS+S:LS). Upgrades whenever
    * 8RT preserves the 2RT tile_size (32 KiB+ tilebuffers); refuses cleanly
    * when 8RT shrinks tile_size (16 KiB tilebuffers). */
   bool upgrade_8rt_ok = false;
   {
      VkCommandBuffer vk_cb1 = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri8_ls;
      fill_8rt_info(&ri8_ls, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                    true);
      PROC(CmdBeginRendering)(vk_cb1, &ri8_ls);
      PROC(CmdBindPipeline)(vk_cb1, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_8rt);
      PROC(CmdDraw)(vk_cb1, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cb1);
      CHECK(PROC(EndCommandBuffer)(vk_cb1) == VK_SUCCESS);

      VkCommandBuffer vk_cb2 = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c2[2] = {c8[0], c8[2]};
      c2[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      c2[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      VkRenderingAttachmentInfo d2 = d8;
      d2.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c2,
         .pDepthAttachment = &d2,
      };
      PROC(CmdBeginRendering)(vk_cb2, &ri2);
      PROC(CmdBindPipeline)(vk_cb2, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2rt);
      PROC(CmdDraw)(vk_cb2, 3, 1, 0, 0);
      PROC(CmdDraw)(vk_cb2, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cb2);

      VkRenderingInfo ri8_ro;
      fill_8rt_info(&ri8_ro, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                    true);
      PROC(CmdBeginRendering)(vk_cb2, &ri8_ro);
      PROC(CmdBindPipeline)(vk_cb2, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_8rt);
      PROC(CmdDraw)(vk_cb2, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cb2);
      CHECK(PROC(EndCommandBuffer)(vk_cb2) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cb1, vk_cb1);
      VK_FROM_HANDLE(hk_cmd_buffer, cb2, vk_cb2);
      struct hk_cs *cs1 = NULL, *cs2 = NULL;
      const unsigned n1 = count_vdm_streams(cb1, &cs1);
      const unsigned n2 = count_vdm_streams(cb2, &cs2);
      CHECK(!vk_command_buffer_has_error(&cb1->vk));
      CHECK(!vk_command_buffer_has_error(&cb2->vk));
      CHECK(n1 == 1 && cs1);
      upgrade_8rt_ok = merge_ok && (cs1->tib.tile_size == tile_size_4rt);
      if (upgrade_8rt_ok) {
         CHECK(n2 == 1);
         CHECK(cs2 && cs2->tib.sample_size_B == 32);
         CHECK(cs2->stats.cmds == 3);
         agx_unpack(NULL, &cs2->cr.zls_control, ZLS_CONTROL, zc);
         CHECK(zc.z_load && zc.s_load);
         CHECK(cb2->render_pack.head);
         CHECK(cb2->render_pack.head_pass.color_count == 8);
         CHECK(cb2->render_pack.head_pass.att[HK_RENDER_PACK_STENCIL].iview !=
               NULL);
         if (agx_chip_g17_m5(hk_dev->dev.chip) &&
             cs2->render_resources.size > 0) {
            CHECK(cs2->tile_resources.imageblock_bytes ==
                  cs2->tib.tile_size * 32u);
            const size_t stride =
               (hk_dev->dev.params.features &
                DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2) != 0
                  ? sizeof(struct drm_asahi_render_program_v2)
                  : sizeof(struct drm_asahi_render_program);
            bool saw_stage1 = false;
            for (size_t off = 0; off + stride <= cs2->render_resources.size;
                 off += stride) {
               const struct drm_asahi_render_program *rp =
                  (const struct drm_asahi_render_program *)((const uint8_t *)
                                                               cs2->render_resources
                                                                  .data +
                                                            off);
               if (rp->stage == 1) {
                  saw_stage1 = true;
                  CHECK(rp->imageblock_bytes ==
                        cs2->tile_resources.imageblock_bytes);
               }
            }
            CHECK(saw_stage1);
         }
         struct hk_render_pack_run_state run;
         hk_render_pack_run_start(&run, cb1, cs1);
         const char *bwhy = hk_render_pack_boundary(&run, cb1, cb2, cs2, cs1);
         if (bwhy) {
            fprintf(stderr, "unexpected cross-CB boundary refusal: %s\n", bwhy);
            exit(1);
         }
      } else {
         CHECK(n2 == 2);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cb2);
   }

   /* Case 3a (Boundary): exactly HK_M5_SUPERSET_MAX_DRAWS (8) draws in Pass 1
    * still upgrades cleanly into Pass 2 (4RT so all tilebuffer sizes test it). */
   {
      VkCommandBuffer vk_cmd = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri4;
      fill_8rt_info(&ri4, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                    true);
      ri4.colorAttachmentCount = 4;
      VkRenderingAttachmentInfo c2[2] = {c8[0], c8[2]};
      VkRenderingAttachmentInfo d2 = d8;
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c2,
         .pDepthAttachment = &d2,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri2);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2rt);
      for (unsigned d = 0; d < HK_M5_SUPERSET_MAX_DRAWS; ++d)
         PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);

      PROC(CmdBeginRendering)(vk_cmd, &ri4);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_4rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);
      CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(count_vdm_streams(cmd, NULL) == (merge_ok ? 1u : 2u));
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
   }

   /* Case 3b (Negative): >8 draws (9) in Pass 1 refuses superset upgrade. */
   {
      VkCommandBuffer vk_cmd = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri4;
      fill_8rt_info(&ri4, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                    true);
      ri4.colorAttachmentCount = 4;
      VkRenderingAttachmentInfo c2[2] = {c8[0], c8[2]};
      VkRenderingAttachmentInfo d2 = d8;
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c2,
         .pDepthAttachment = &d2,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri2);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2rt);
      for (unsigned d = 0; d < HK_M5_SUPERSET_MAX_DRAWS + 1; ++d)
         PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);

      PROC(CmdBeginRendering)(vk_cmd, &ri4);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_4rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);
      CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(count_vdm_streams(cmd, NULL) == 2);
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
   }

   /* Case 4 (Negative): Pass 1 samples added image rt3 via descriptor in
    * GENERAL layout -> superset upgrade (2RT -> 4RT) must be refused on every
    * chip including 16 KiB AGX2. */
   {
      VkCommandBuffer vk_cmd = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri4;
      fill_8rt_info(&ri4, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                    true);
      ri4.colorAttachmentCount = 4;
      c8[3].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
      VkRenderingAttachmentInfo c2[2] = {c8[0], c8[2]};
      VkRenderingAttachmentInfo d2 = d8;
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c2,
         .pDepthAttachment = &d2,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri2);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_samp);
      PROC(CmdBindDescriptorSets)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  layout_samp, 0, 1, &dset, 0, NULL);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);

      PROC(CmdBeginRendering)(vk_cmd, &ri4);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_4rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);
      CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(count_vdm_streams(cmd, NULL) == 2);
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
   }

   /* Case 5 (Negative): Added color attachment with DONT_CARE/NONE refused
    * (2RT -> 4RT so 16 KiB AGX2 also exercises policy refusal). */
   {
      VkCommandBuffer vk_cmd = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri4;
      fill_8rt_info(&ri4, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                    true);
      ri4.colorAttachmentCount = 4;
      VkRenderingAttachmentInfo c2[2] = {c8[0], c8[2]};
      VkRenderingAttachmentInfo d2 = d8;
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c2,
         .pDepthAttachment = &d2,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri2);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);

      c8[3].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      c8[3].storeOp = VK_ATTACHMENT_STORE_OP_NONE;
      PROC(CmdBeginRendering)(vk_cmd, &ri4);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_4rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);
      CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(count_vdm_streams(cmd, NULL) == 2);
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
   }

   /* Case 6 (color_att_src attachment barrier): 2RT {rt0, rt2}+Z:L- ->
    * attachment-only memory barrier (EARLY|LATE|COLOR_ATT_OUT -> same) ->
    * 4RT/8RT+Z:L-+S:L- upgrades into 1 VDM stream and still packs cross-CB
    * after CB1 (4RT/8RT+Z:LS+S:LS). */
   for (unsigned pass = 0; pass < 2; ++pass) {
      const uint32_t rt_count = pass == 0 ? 4u : 8u;
      VkPipeline pipe_wide = pass == 0 ? pipe_4rt : pipe_8rt;
      const bool expect_merge = pass == 0 ? merge_ok : upgrade_8rt_ok;

      VkCommandBuffer vk_cb1 = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri_ls;
      fill_8rt_info(&ri_ls, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                    true);
      ri_ls.colorAttachmentCount = rt_count;
      PROC(CmdBeginRendering)(vk_cb1, &ri_ls);
      PROC(CmdBindPipeline)(vk_cb1, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_wide);
      PROC(CmdDraw)(vk_cb1, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cb1);
      CHECK(PROC(EndCommandBuffer)(vk_cb1) == VK_SUCCESS);

      VkCommandBuffer vk_cb2 = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c2[2] = {c8[0], c8[2]};
      c2[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      c2[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      VkRenderingAttachmentInfo d2 = d8;
      d2.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c2,
         .pDepthAttachment = &d2,
      };
      PROC(CmdBeginRendering)(vk_cb2, &ri2);
      PROC(CmdBindPipeline)(vk_cb2, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2rt);
      PROC(CmdDraw)(vk_cb2, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cb2);

      emit_att_barrier(vk_cb2);

      VkRenderingInfo ri_ro;
      fill_8rt_info(&ri_ro, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                    true);
      ri_ro.colorAttachmentCount = rt_count;
      PROC(CmdBeginRendering)(vk_cb2, &ri_ro);
      PROC(CmdBindPipeline)(vk_cb2, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_wide);
      PROC(CmdDraw)(vk_cb2, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cb2);
      CHECK(PROC(EndCommandBuffer)(vk_cb2) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cb1, vk_cb1);
      VK_FROM_HANDLE(hk_cmd_buffer, cb2, vk_cb2);
      struct hk_cs *cs1 = NULL, *cs2 = NULL;
      const unsigned n1 = count_vdm_streams(cb1, &cs1);
      const unsigned n2 = count_vdm_streams(cb2, &cs2);
      CHECK(!vk_command_buffer_has_error(&cb1->vk));
      CHECK(!vk_command_buffer_has_error(&cb2->vk));
      CHECK(n1 == 1 && cs1);
      if (expect_merge) {
         CHECK(n2 == 1);
         CHECK(cs2 && cs2->tib.sample_size_B == rt_count * 4u);
         CHECK(cs2->stats.cmds == 2);
         CHECK(cb2->render_pack.head);
         CHECK(cb2->render_pack.head_pass.color_count == rt_count);
         struct hk_render_pack_run_state run;
         hk_render_pack_run_start(&run, cb1, cs1);
         const char *bwhy = hk_render_pack_boundary(&run, cb1, cb2, cs2, cs1);
         if (bwhy) {
            fprintf(stderr, "unexpected Case 6 (%uRT) boundary refusal: %s\n",
                    rt_count, bwhy);
            exit(1);
         }
      } else {
         CHECK(n2 == 2);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cb1);
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cb2);
   }

   /* Case 7a (Negative): earlier VDM stream in the same CB wrote added color
    * attachments {rt1, rt3} without ordering Pass 1 ({rt0, rt2}) after Pass 0;
    * Pass 2 (4RT {rt0..rt3}) must NOT merge into Pass 1 because Pass 1 has no
    * wait covering Pass 0's writes to {rt1, rt3}. */
   {
      VkCommandBuffer vk_cmd = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri4;
      fill_8rt_info(&ri4, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                    true);
      ri4.colorAttachmentCount = 4;

      VkRenderingAttachmentInfo c_odd[2] = {c8[1], c8[3]};
      c_odd[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      c_odd[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      VkRenderingAttachmentInfo d_ro = d8;
      d_ro.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
      VkRenderingInfo ri_p0 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c_odd,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri_p0);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2rt);
      /* Keep Pass 0 above the FS2CS triangle cap so it stays a VDM stream on
       * every chip without sharing a depth attachment with Pass 1. */
      PROC(CmdDraw)(vk_cmd, 30, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);

      VkRenderingAttachmentInfo c_even[2] = {c8[0], c8[2]};
      c_even[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      c_even[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      VkRenderingInfo ri_p1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c_even,
         .pDepthAttachment = &d_ro,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri_p1);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);

      emit_att_barrier(vk_cmd);

      PROC(CmdBeginRendering)(vk_cmd, &ri4);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_4rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);
      CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(count_vdm_streams(cmd, NULL) == 3);
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
   }

   /* Case 7b (Positive): when Pass 1 ALREADY waits on Pass 0 via a TA+3D
    * prefix wait (e.g. a barrier targeting VERTEX_SHADER), Pass 2 can safely
    * superset-upgrade Pass 1 on all chips while restoring USC invalidate. */
   {
      VkCommandBuffer vk_cmd = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri4;
      fill_8rt_info(&ri4, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                    true);
      ri4.colorAttachmentCount = 4;

      VkRenderingAttachmentInfo c_odd[2] = {c8[1], c8[3]};
      c_odd[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      c_odd[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      VkRenderingAttachmentInfo d_ro = d8;
      d_ro.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
      VkRenderingInfo ri_p0 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c_odd,
         .pDepthAttachment = &d_ro,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri_p0);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);

      VkMemoryBarrier2 vtx_mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
      };
      VkDependencyInfo vtx_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &vtx_mb,
      };
      PROC(CmdPipelineBarrier2)(vk_cmd, &vtx_dep);

      VkRenderingAttachmentInfo c_even[2] = {c8[0], c8[2]};
      c_even[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      c_even[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      VkRenderingInfo ri_p1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c_even,
         .pDepthAttachment = &d_ro,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri_p1);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_2rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);

      emit_att_barrier(vk_cmd);

      PROC(CmdBeginRendering)(vk_cmd, &ri4);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_4rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);
      CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      struct hk_cs *first = NULL;
      const unsigned n_vdm = count_vdm_streams(cmd, &first);
      if (merge_ok) {
         CHECK(n_vdm == 2);
         struct hk_cs *second = NULL;
         list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
            if (cs->type == HK_CS_VDM && cs != first)
               second = cs;
         }
         CHECK(second && second->sync.dep_ta[HK_SYNC_VDM].cut == first);
         CHECK(!second->sync.usc_inval_elided);
         CHECK(second->stats.cmds == 2);
      } else {
         CHECK(n_vdm == 3);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
   }

   /* Case 7c (Fragment-only wait soundness): a pure FRAGMENT_SHADER dst
    * barrier sets dep[VDM] without dep_ta[VDM]. For a partial-tile Pass 0,
    * EVERY chip must refuse merging Pass 2 into Pass 1; for a whole-tile
    * Pass 0, only queues with load_hazard_frag (ordered partial renders) may
    * merge. Exercise both load_hazard_frag=false and load_hazard_frag=true. */
   const bool saved_load_hazard_frag = hk_dev->load_hazard_frag;
   for (unsigned lhf = 0; lhf < 2; ++lhf) {
      hk_dev->load_hazard_frag = lhf != 0;
      for (unsigned partial = 0; partial < 2; ++partial) {
         VkCommandBuffer vk_cmd = alloc_and_begin(pool);
         VkRenderingAttachmentInfo c8[8], d8, s8;
         VkRenderingInfo ri4;
         fill_8rt_info(&ri4, c8, &d8, &s8, iv_c, iv_ds,
                       VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                       true);
         ri4.colorAttachmentCount = 4;

         VkRenderingAttachmentInfo c_odd[2] = {c8[1], c8[3]};
         c_odd[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
         c_odd[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
         VkRenderingAttachmentInfo d_ro = d8;
         d_ro.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
         VkRenderingInfo ri_p0 = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {partial ? 17 : 64, partial ? 17 : 64}},
            .layerCount = 1,
            .colorAttachmentCount = 2,
            .pColorAttachments = c_odd,
         };
         PROC(CmdBeginRendering)(vk_cmd, &ri_p0);
         PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               pipe_2rt);
         PROC(CmdDraw)(vk_cmd, 30, 1, 0, 0);
         PROC(CmdEndRendering)(vk_cmd);

         VkMemoryBarrier2 frag_mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         };
         VkDependencyInfo frag_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &frag_mb,
         };
         PROC(CmdPipelineBarrier2)(vk_cmd, &frag_dep);

         VkRenderingAttachmentInfo c_even[2] = {c8[0], c8[2]};
         c_even[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
         c_even[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
         VkRenderingInfo ri_p1 = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = {{0, 0}, {64, 64}},
            .layerCount = 1,
            .colorAttachmentCount = 2,
            .pColorAttachments = c_even,
            .pDepthAttachment = &d_ro,
         };
         PROC(CmdBeginRendering)(vk_cmd, &ri_p1);
         PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               pipe_2rt);
         PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
         PROC(CmdEndRendering)(vk_cmd);

         emit_att_barrier(vk_cmd);

         PROC(CmdBeginRendering)(vk_cmd, &ri4);
         PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                               pipe_4rt);
         PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
         PROC(CmdEndRendering)(vk_cmd);
         CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);

         VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
         CHECK(!vk_command_buffer_has_error(&cmd->vk));
         const bool expect_merge =
            merge_ok && !partial && hk_sync_load_hazard_frag(hk_dev);
         struct hk_cs *first = NULL;
         CHECK(count_vdm_streams(cmd, &first) == (expect_merge ? 2u : 3u));
         if (expect_merge) {
            struct hk_cs *second = NULL;
            list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
               if (cs->type == HK_CS_VDM && cs != first)
                  second = cs;
            }
            CHECK(second && second->sync.dep[HK_SYNC_VDM].cut == first);
            CHECK(!second->sync.usc_inval_elided);
            CHECK(second->stats.cmds == 2);
         }
         PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
      }
   }
   hk_dev->load_hazard_frag = saved_load_hazard_frag;

   /* Case 8 (Descriptor buffer + lazy-twin FS + read-only Z/S + attachment
    * barrier): reproduces the full vkd3d-proton stack. Pass 1 uses
    * VK_EXT_descriptor_buffer with a sampling FS (creating a lazy-twin FS site
    * on AGX2/AGX3), Pass 2 adds rt1/rt3 (COLOR_ATTACHMENT_OPTIMAL) and
    * read-only stencil in DEPTH_STENCIL_READ_ONLY_OPTIMAL after an attachment
    * barrier. Verify the upgrade merges into 1 VDM stream, migrates the
    * lazy-twin FS site's tilebuffer/link_key/pass_type, and patches cleanly
    * under force_full=true. */
   if (has_desc_buf) {
      VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 4096,
         .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                  VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      };
      VkBuffer db_buf = VK_NULL_HANDLE;
      CHECK(PROC(CreateBuffer)(device, &bci, NULL, &db_buf) == VK_SUCCESS);
      VkMemoryRequirements db_req;
      PROC(GetBufferMemoryRequirements)(device, db_buf, &db_req);
      VkMemoryAllocateFlagsInfo mafi = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      };
      VkMemoryAllocateInfo db_mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = &mafi,
         .allocationSize = db_req.size,
         .memoryTypeIndex = ffs(db_req.memoryTypeBits) - 1,
      };
      VkDeviceMemory db_mem = VK_NULL_HANDLE;
      CHECK(PROC(AllocateMemory)(device, &db_mai, NULL, &db_mem) == VK_SUCCESS);
      CHECK(PROC(BindBufferMemory)(device, db_buf, db_mem, 0) == VK_SUCCESS);
      VkBufferDeviceAddressInfo bdai = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
         .buffer = db_buf,
      };
      VkDeviceAddress db_addr = PROC(GetBufferDeviceAddress)(device, &bdai);

      VkDescriptorSetLayoutCreateInfo dsl_db_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
         .bindingCount = 1,
         .pBindings = &dslb,
      };
      VkDescriptorSetLayout dsl_db = VK_NULL_HANDLE;
      CHECK(PROC(CreateDescriptorSetLayout)(device, &dsl_db_ci, NULL,
                                            &dsl_db) == VK_SUCCESS);
      VkPipelineLayoutCreateInfo pl_db_ci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl_db,
      };
      VkPipelineLayout layout_db = VK_NULL_HANDLE;
      CHECK(PROC(CreatePipelineLayout)(device, &pl_db_ci, NULL, &layout_db) ==
            VK_SUCCESS);
      VkShaderModuleCreateInfo fsl_ci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(frag_sample_lod_code),
         .pCode = frag_sample_lod_code,
      };
      VkShaderModule fsl_mod = VK_NULL_HANDLE;
      CHECK(PROC(CreateShaderModule)(device, &fsl_ci, NULL, &fsl_mod) ==
            VK_SUCCESS);
      VkPipeline pipe_db_samp = make_dyn_pipeline_ex(
         layout_db, vs_mod, fsl_mod, 2, false,
         VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, false);

      VkCommandBuffer vk_cmd = alloc_and_begin(pool);
      VkDescriptorBufferBindingInfoEXT dbbi = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
         .address = db_addr,
         .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                  VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT,
      };
      uint32_t db_idx = 0;
      VkDeviceSize db_off = 0;
      PROC(CmdBindDescriptorBuffersEXT)(vk_cmd, 1, &dbbi);
      PROC(CmdSetDescriptorBufferOffsetsEXT)(
         vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_db, 0, 1, &db_idx,
         &db_off);

      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri4;
      fill_8rt_info(&ri4, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                    true);
      ri4.colorAttachmentCount = 4;
      d8.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
      s8.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

      VkRenderingAttachmentInfo c2[2] = {c8[0], c8[2]};
      VkRenderingAttachmentInfo d2 = d8;
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c2,
         .pDepthAttachment = &d2,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri2);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipe_db_samp);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);

      emit_att_barrier(vk_cmd);

      PROC(CmdBeginRendering)(vk_cmd, &ri4);
      PROC(CmdBindPipeline)(vk_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_4rt);
      PROC(CmdDraw)(vk_cmd, 3, 1, 0, 0);
      PROC(CmdEndRendering)(vk_cmd);
      CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
      struct hk_cs *first = NULL;
      const unsigned n_vdm = count_vdm_streams(cmd, &first);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      if (merge_ok) {
         CHECK(n_vdm == 1);
         CHECK(first && first->tib.sample_size_B == 16);
         CHECK(first->stats.cmds == 2);
         agx_unpack(NULL, &first->cr.zls_control, ZLS_CONTROL, zc);
         CHECK(zc.z_load && zc.s_load);
         if (has_custom_border &&
             hk_late_desc_lazy_twins_enabled(hk_dev, MESA_SHADER_FRAGMENT, 0)) {
            unsigned fs_lt_count = 0;
            hk_lazy_twin_sites_foreach(&cmd->lazy_twin_sites, lt) {
               if (lt->cs != first ||
                   (lt->kind != HK_LAZY_TWIN_SITE_HAL200_PPP_FS &&
                    lt->kind != HK_LAZY_TWIN_SITE_HAL300_PPP_FS &&
                    lt->kind != HK_LAZY_TWIN_SITE_LEGACY_PPP_FS))
                  continue;
               fs_lt_count++;
               CHECK(lt->fs.tilebuffer.sample_size_B == 16);
               CHECK(lt->fs.link_key.epilog.rt_formats[3] != PIPE_FORMAT_NONE);
               CHECK(lt->fs.link_key.epilog.remap[0] == 0);
               CHECK(lt->fs.link_key.epilog.remap[1] == -1);
               CHECK(lt->fs.link_key.epilog.remap[2] == 1);
               CHECK(lt->fs.link_key.epilog.remap[3] == -1);
               CHECK(lt->fs.pass_type == AGX_PASS_TYPE_TRANSLUCENT);
            }
            CHECK(fs_lt_count >= 1);
            CHECK(hk_cmd_buffer_patch_lazy_twin_sites(cmd, true) == VK_SUCCESS);
            CHECK(p_atomic_read(&cmd->lazy_twin_patched_border) != 0);
         }
      } else {
         CHECK(n_vdm == 2);
      }

      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
      PROC(DestroyPipeline)(device, pipe_db_samp, NULL);
      PROC(DestroyShaderModule)(device, fsl_mod, NULL);
      PROC(DestroyPipelineLayout)(device, layout_db, NULL);
      PROC(DestroyDescriptorSetLayout)(device, dsl_db, NULL);
      PROC(DestroyBuffer)(device, db_buf, NULL);
      PROC(FreeMemory)(device, db_mem, NULL);
   }

   /* Case 9a (Positive): secondary-CB superset upgrade ({rt0, rt2} ->
    * {rt0..rt3}+Z+S) followed by a secondary-CB remapped subset ({rt0, rt2})
    * merges all three passes into 1 VDM stream. */
   {
      VkCommandBufferAllocateInfo sec_ai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
         .commandBufferCount = 3,
      };
      VkCommandBuffer secs[3];
      CHECK(PROC(AllocateCommandBuffers)(device, &sec_ai, secs) == VK_SUCCESS);

      VkFormat fmts2[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
      VkFormat fmts4[4] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_UNORM,
      };
      for (unsigned s = 0; s < 3; ++s) {
         VkCommandBufferInheritanceRenderingInfo inh_r = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
            .colorAttachmentCount = (s == 1) ? 4 : 2,
            .pColorAttachmentFormats = (s == 1) ? fmts4 : fmts2,
            .depthAttachmentFormat =
               (s == 1) ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_UNDEFINED,
            .stencilAttachmentFormat =
               (s == 1) ? VK_FORMAT_D32_SFLOAT_S8_UINT : VK_FORMAT_UNDEFINED,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
         };
         VkCommandBufferInheritanceInfo inh = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
            .pNext = &inh_r,
         };
         VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
            .pInheritanceInfo = &inh,
         };
         CHECK(PROC(BeginCommandBuffer)(secs[s], &bi) == VK_SUCCESS);
         PROC(CmdBindPipeline)(secs[s], VK_PIPELINE_BIND_POINT_GRAPHICS,
                               (s == 1) ? pipe_4rt : pipe_2rt);
         PROC(CmdDraw)(secs[s], 30, 1, 0, 0);
         CHECK(PROC(EndCommandBuffer)(secs[s]) == VK_SUCCESS);
      }

      VkCommandBuffer vk_cmd = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri4;
      fill_8rt_info(&ri4, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE,
                    true);
      ri4.colorAttachmentCount = 4;
      ri4.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;

      VkRenderingAttachmentInfo c2[2] = {c8[0], c8[2]};
      c2[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      c2[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c2,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri2);
      PROC(CmdExecuteCommands)(vk_cmd, 1, &secs[0]);
      PROC(CmdEndRendering)(vk_cmd);

      emit_att_barrier(vk_cmd);

      PROC(CmdBeginRendering)(vk_cmd, &ri4);
      PROC(CmdExecuteCommands)(vk_cmd, 1, &secs[1]);
      PROC(CmdEndRendering)(vk_cmd);

      emit_att_barrier(vk_cmd);

      c2[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      c2[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      PROC(CmdBeginRendering)(vk_cmd, &ri2);
      PROC(CmdExecuteCommands)(vk_cmd, 1, &secs[2]);
      PROC(CmdEndRendering)(vk_cmd);
      CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
      struct hk_cs *first = NULL;
      const unsigned n_vdm = count_vdm_streams(cmd, &first);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      if (merge_ok) {
         CHECK(n_vdm == 1);
         CHECK(first && first->tib.sample_size_B == 16);
         CHECK(first->stats.cmds == 3);
         agx_unpack(NULL, &first->cr.zls_control, ZLS_CONTROL, zc);
         CHECK(zc.z_load && zc.s_load);
      } else {
         CHECK(n_vdm == 3);
      }
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
      PROC(FreeCommandBuffers)(device, pool, 3, secs);
   }

   /* Case 9b (Negative): two vkCmdExecuteCommands() calls in Pass 1 bind 1
    * descriptor set each (sec_a reads rt7, sec_b reads rt3). Because
    * hk_cmd_invalidate_graphics_state() resets non_dynbuf_generation to 0
    * between the two calls, stale m5_read_img_view_desc_gen must be cleared
    * so sec_b's read of rt3 is scanned and blocks Pass 2 from adding rt3 in
    * GENERAL layout. */
   {
      VkCommandBufferAllocateInfo sec_ai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
         .commandBufferCount = 3,
      };
      VkCommandBuffer secs[3];
      CHECK(PROC(AllocateCommandBuffers)(device, &sec_ai, secs) == VK_SUCCESS);

      VkFormat fmts2[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
      VkFormat fmts4[4] = {
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_UNORM,
         VK_FORMAT_R8G8B8A8_UNORM,
      };
      for (unsigned s = 0; s < 3; ++s) {
         VkCommandBufferInheritanceRenderingInfo inh_r = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
            .colorAttachmentCount = (s == 2) ? 4 : 2,
            .pColorAttachmentFormats = (s == 2) ? fmts4 : fmts2,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
         };
         VkCommandBufferInheritanceInfo inh = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
            .pNext = &inh_r,
         };
         VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
            .pInheritanceInfo = &inh,
         };
         CHECK(PROC(BeginCommandBuffer)(secs[s], &bi) == VK_SUCCESS);
         if (s < 2) {
            PROC(CmdBindPipeline)(secs[s], VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pipe_samp);
            PROC(CmdBindDescriptorSets)(secs[s],
                                        VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        layout_samp, 0, 1,
                                        (s == 0) ? &dset_other : &dset, 0,
                                        NULL);
         } else {
            PROC(CmdBindPipeline)(secs[s], VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  pipe_4rt);
         }
         PROC(CmdDraw)(secs[s], 30, 1, 0, 0);
         CHECK(PROC(EndCommandBuffer)(secs[s]) == VK_SUCCESS);
      }

      VkCommandBuffer vk_cmd = alloc_and_begin(pool);
      VkRenderingAttachmentInfo c8[8], d8, s8;
      VkRenderingInfo ri4;
      fill_8rt_info(&ri4, c8, &d8, &s8, iv_c, iv_ds,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                    false);
      ri4.colorAttachmentCount = 4;
      ri4.pDepthAttachment = NULL;
      ri4.pStencilAttachment = NULL;
      ri4.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
      c8[3].imageLayout = VK_IMAGE_LAYOUT_GENERAL;

      VkRenderingAttachmentInfo c2[2] = {c8[0], c8[2]};
      c2[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      c2[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
      VkRenderingInfo ri2 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 2,
         .pColorAttachments = c2,
      };
      PROC(CmdBeginRendering)(vk_cmd, &ri2);
      PROC(CmdExecuteCommands)(vk_cmd, 1, &secs[0]);
      PROC(CmdExecuteCommands)(vk_cmd, 1, &secs[1]);
      PROC(CmdEndRendering)(vk_cmd);

      PROC(CmdBeginRendering)(vk_cmd, &ri4);
      PROC(CmdExecuteCommands)(vk_cmd, 1, &secs[2]);
      PROC(CmdEndRendering)(vk_cmd);
      CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);

      VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
      CHECK(!vk_command_buffer_has_error(&cmd->vk));
      CHECK(count_vdm_streams(cmd, NULL) == 2);
      PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
      PROC(FreeCommandBuffers)(device, pool, 3, secs);
   }

   /* Case 9e (Positive + Materialize): secondary-CB speculative deferred-color
    * subset continuation (Pass 1 writes color0 + D/S, Pass 2 binds color1 +
    * D/S with VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT).
    * - When Pass 2's secondary CB does not write color1, both passes stay in 1
    *   VDM stream (deferred_color_mask == 0x1).
    * - When Pass 2's secondary CB draws to color1, deferred color materializes
    *   cleanly into a fresh 2nd VDM stream with zero errors. */
   {
      VkFormat fmts1[1] = {VK_FORMAT_R8G8B8A8_UNORM};
      VkPipeline pipe_1rt =
         make_dyn_pipeline(layout_empty, vs_mod, fs2_mod, 1, true);

      VkCommandBufferAllocateInfo sec_ai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
         .commandBufferCount = 3,
      };
      VkCommandBuffer secs[3];
      CHECK(PROC(AllocateCommandBuffers)(device, &sec_ai, secs) == VK_SUCCESS);

      VkCommandBufferInheritanceRenderingInfo inh_r = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
         .colorAttachmentCount = 1,
         .pColorAttachmentFormats = fmts1,
         .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .stencilAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      VkCommandBufferInheritanceInfo inh = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
         .pNext = &inh_r,
      };
      VkCommandBufferBeginInfo sbi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
         .pInheritanceInfo = &inh,
      };

      /* sec[0]: Pass 1 draws color0 + depth. */
      CHECK(PROC(BeginCommandBuffer)(secs[0], &sbi) == VK_SUCCESS);
      PROC(CmdBindPipeline)(secs[0], VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_1rt);
      PROC(CmdDraw)(secs[0], 30, 1, 0, 0);
      CHECK(PROC(EndCommandBuffer)(secs[0]) == VK_SUCCESS);

      /* sec[1]: Pass 2 empty / non-color-writing secondary (keeps merge). */
      CHECK(PROC(BeginCommandBuffer)(secs[1], &sbi) == VK_SUCCESS);
      CHECK(PROC(EndCommandBuffer)(secs[1]) == VK_SUCCESS);

      /* sec[2]: Pass 2 writes color1 (materializes deferred color). */
      CHECK(PROC(BeginCommandBuffer)(secs[2], &sbi) == VK_SUCCESS);
      PROC(CmdBindPipeline)(secs[2], VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_1rt);
      PROC(CmdDraw)(secs[2], 30, 1, 0, 0);
      CHECK(PROC(EndCommandBuffer)(secs[2]) == VK_SUCCESS);

      VkRenderingAttachmentInfo c0 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = iv_c[0],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingAttachmentInfo c1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = iv_c[1],
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingAttachmentInfo d_att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = iv_ds,
         .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      VkRenderingAttachmentInfo d_load = d_att;
      d_load.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;

      VkRenderingInfo ri_p1 = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
         .renderArea = {{0, 0}, {64, 64}},
         .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &c0,
         .pDepthAttachment = &d_att,
         .pStencilAttachment = &d_att,
      };
      VkRenderingInfo ri_p2 = ri_p1;
      ri_p2.pColorAttachments = &c1;
      ri_p2.pDepthAttachment = &d_load;
      ri_p2.pStencilAttachment = &d_load;

      for (unsigned mode = 0; mode < 2; ++mode) {
         VkCommandBuffer vk_cmd = alloc_and_begin(pool);
         PROC(CmdBeginRendering)(vk_cmd, &ri_p1);
         PROC(CmdExecuteCommands)(vk_cmd, 1, &secs[0]);
         PROC(CmdEndRendering)(vk_cmd);

         PROC(CmdBeginRendering)(vk_cmd, &ri_p2);
         VK_FROM_HANDLE(hk_cmd_buffer, cmd, vk_cmd);
         const bool merged_deferred = cmd->state.gfx.render.deferred_color_mask == 0x1;
         PROC(CmdExecuteCommands)(vk_cmd, 1, &secs[mode == 0 ? 1 : 2]);
         PROC(CmdEndRendering)(vk_cmd);
         CHECK(PROC(EndCommandBuffer)(vk_cmd) == VK_SUCCESS);

         CHECK(!vk_command_buffer_has_error(&cmd->vk));
         if (hk_pass_merge_subset_supported(hk_dev->dev.chip)) {
            CHECK(merged_deferred);
            CHECK(count_vdm_streams(cmd, NULL) == (mode == 0 ? 1u : 2u));
         }
         PROC(FreeCommandBuffers)(device, pool, 1, &vk_cmd);
      }

      PROC(FreeCommandBuffers)(device, pool, 3, secs);
      PROC(DestroyPipeline)(device, pipe_1rt, NULL);
   }

   PROC(DestroyCommandPool)(device, pool, NULL);
   PROC(DestroyPipeline)(device, pipe_samp, NULL);
   PROC(DestroyPipeline)(device, pipe_2rt, NULL);
   PROC(DestroyPipeline)(device, pipe_4rt, NULL);
   PROC(DestroyPipeline)(device, pipe_8rt, NULL);
   PROC(DestroyShaderModule)(device, fss_mod, NULL);
   PROC(DestroyShaderModule)(device, fs8_mod, NULL);
   PROC(DestroyShaderModule)(device, fs2_mod, NULL);
   PROC(DestroyShaderModule)(device, vs_mod, NULL);
   PROC(DestroyDescriptorPool)(device, dpool, NULL);
   PROC(DestroyPipelineLayout)(device, layout_samp, NULL);
   PROC(DestroyPipelineLayout)(device, layout_empty, NULL);
   PROC(DestroyDescriptorSetLayout)(device, dsl, NULL);
   PROC(DestroySampler)(device, sampler, NULL);
   PROC(DestroyImageView)(device, iv_ds, NULL);
   PROC(DestroyImage)(device, img_ds, NULL);
   PROC(FreeMemory)(device, mem_ds, NULL);
   for (uint32_t i = 0; i < 8; ++i) {
      PROC(DestroyImageView)(device, iv_c[i], NULL);
      PROC(DestroyImage)(device, img_c[i], NULL);
      PROC(FreeMemory)(device, mem_c[i], NULL);
   }
   PROC(DestroyDevice)(device, NULL);
   destroy_instance(instance, NULL);
   return 0;
}
