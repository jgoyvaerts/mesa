/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_formats.h"
#include "vulkan/vulkan_core.h"

/*
 * Colour images that a clear left at one value.
 *
 * A clear that no pass of its command buffer absorbs runs either as a compute
 * fill or as a clear-only render pass (hk_flush_deferred_clears()). When a
 * later pass (in the same or a later command buffer of the submission) loads
 * the whole image, every tile would otherwise read the value back from memory.
 * While nothing has written the image in between, the tiles can start from the
 * value instead. Only the background program differs: the clear still runs,
 * the pass waits for it as recorded, and memory holds the same at every point.
 *
 * Which command buffer comes before the pass is known at submission, but
 * programs are built while recording. So the image remembers the value of its
 * last such clear, and a pass that loads the image builds an alternate
 * background program that starts from that value. A submission uses the
 * alternate program if an earlier clear in the same command buffer or in a
 * command buffer ahead of the pass in the same submission left the image
 * filled with just that value; otherwise the pass loads.
 *
 * What the command buffers in between wrote is tracked together with
 * struct hk_zclear_state: address ranges, unknown writes, and application
 * shader dispatches invalidate or taint tracked colour layers directly.
 */
struct hk_bg_eot;
struct hk_cmd_buffer;
struct hk_cs;
struct hk_device;
struct hk_device_memory;
struct hk_image;
struct vk_command_buffer;

#define HK_CCLEAR_LAYERS 16
/* Attachments of one pass that can start from a value. */
#define HK_CCLEAR_ATTACHMENTS 8
/* Passes that build programs for one fill of an image. An image that is filled
 * once and then only rendered to doesn't cost programs forever. */
#define HK_CCLEAR_PASSES 16
/* Per-CB barrier exposure ranges tracked for cross-CB layout_hidden and
 * submit-time dead clear VDM stripping. Strictly < 255 because uint8_t
 * indices iterate up to HK_CCLEAR_EXPOSE_RANGES. Keep a small inline buffer
 * in hk_cclear_state and overflow lazily past HK_CCLEAR_EXPOSE_INLINE so
 * normal command buffers avoid multi-kilobyte struct bloat. */
#define HK_CCLEAR_EXPOSE_RANGES          240
#define HK_CCLEAR_EXPOSE_INLINE          16
#define HK_CCLEAR_ATT_ONLY_EXPOSE_RANGES HK_CCLEAR_EXPOSE_RANGES
/* Per-CB compact execution/memory barrier events for VK_IMAGE_LAYOUT_GENERAL
 * dead-clear VDM stripping across command buffers. */
#define HK_CCLEAR_SYNC_EVENTS            128
/* Maximum (attachment, layer) planes stored by one standalone/coalesced empty
 * clear VDM. Fits in uint64_t bitmasks (e.g. multi-layer shadow-map depth
 * arrays, cubemaps, or MRT + D/S passes). */
#define HK_DEAD_CLEAR_MAX_PLANES 64
#define HK_DEAD_CLEAR_SINGLE_LAYER_PLANES (HK_MAX_RTS + 2)

/* 8-stage execution dependency model (Vulkan 1.3 §7.2.1):
 * Graphics pipeline order: PRE_FRAG < EARLY_Z < FRAG < LATE_Z < COLOR.
 * Compute pipeline order:  PRE_FRAG (DRAW_INDIRECT) < COMPUTE.
 * Transfer pipeline:       TRANSFER.
 * Bottom-of-pipe sentinel: BOTTOM (enables exact chaining via dst=BOTTOM ->
 * src=BOTTOM without marking shader stages reachable). */
enum hk_csync_stage_bit {
   HK_CSYNC_PRE_FRAG = 1u << 0,
   HK_CSYNC_EARLY_Z  = 1u << 1,
   HK_CSYNC_FRAG     = 1u << 2,
   HK_CSYNC_LATE_Z   = 1u << 3,
   HK_CSYNC_COLOR    = 1u << 4,
   HK_CSYNC_COMPUTE  = 1u << 5,
   HK_CSYNC_TRANSFER = 1u << 6,
   HK_CSYNC_BOTTOM   = 1u << 7,
};

#define HK_CSYNC_ALL_GFX 0x1fu
#define HK_CSYNC_ALL     0xffu
#define HK_CSYNC_SHADERS (HK_CSYNC_PRE_FRAG | HK_CSYNC_FRAG | HK_CSYNC_COMPUTE)

enum hk_csync_event_flags {
   HK_CSYNC_EV_COLOR_AVAIL = 1u << 0,
   HK_CSYNC_EV_DS_AVAIL    = 1u << 1,
   HK_CSYNC_EV_MEM_NON_ATT = 1u << 2,
   HK_CSYNC_EV_ALL_EXPOSED = 1u << 3,
};

struct hk_cclear_sync_event {
   uint8_t src_stages;
   uint8_t dst_stages;
   uint8_t flags;
};

/* Expand a Vulkan srcStageMask into all 8-bit stages in its first
 * synchronization scope (the named stage plus all logically earlier stages). */
static inline uint8_t
hk_csync_src_stages(VkPipelineStageFlags2 mask)
{
   if (!mask)
      return 0;

   const VkPipelineStageFlags2 pre_frag_bits =
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
      VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
      VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT |
      VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;
   const VkPipelineStageFlags2 xfer_bits =
      VK_PIPELINE_STAGE_2_TRANSFER_BIT |
      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
      VK_PIPELINE_STAGE_2_COPY_BIT |
      VK_PIPELINE_STAGE_2_RESOLVE_BIT |
      VK_PIPELINE_STAGE_2_BLIT_BIT |
      VK_PIPELINE_STAGE_2_CLEAR_BIT;
   const VkPipelineStageFlags2 known_bits =
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      pre_frag_bits | xfer_bits;

   if (mask & ~known_bits)
      return HK_CSYNC_ALL;

   uint8_t out = 0;
   if (mask & (VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
               VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT))
      out |= HK_CSYNC_ALL_GFX;
   if (mask & VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
      out |= HK_CSYNC_PRE_FRAG | HK_CSYNC_EARLY_Z | HK_CSYNC_FRAG |
             HK_CSYNC_LATE_Z;
   if (mask & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT)
      out |= HK_CSYNC_PRE_FRAG | HK_CSYNC_EARLY_Z | HK_CSYNC_FRAG;
   if (mask & VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT)
      out |= HK_CSYNC_PRE_FRAG | HK_CSYNC_EARLY_Z;
   if (mask & pre_frag_bits)
      out |= HK_CSYNC_PRE_FRAG;
   if (mask & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
      out |= HK_CSYNC_PRE_FRAG | HK_CSYNC_COMPUTE;
   if (mask & xfer_bits)
      out |= HK_CSYNC_TRANSFER;
   return out;
}

/* Expand a Vulkan dstStageMask into all 8-bit stages in its second
 * synchronization scope (the named stage plus all logically later stages). */
static inline uint8_t
hk_csync_dst_stages(VkPipelineStageFlags2 mask)
{
   if (!mask)
      return 0;

   const VkPipelineStageFlags2 pre_frag_gfx_bits =
      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
      VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
      VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT |
      VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;
   const VkPipelineStageFlags2 xfer_bits =
      VK_PIPELINE_STAGE_2_TRANSFER_BIT |
      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
      VK_PIPELINE_STAGE_2_COPY_BIT |
      VK_PIPELINE_STAGE_2_RESOLVE_BIT |
      VK_PIPELINE_STAGE_2_BLIT_BIT |
      VK_PIPELINE_STAGE_2_CLEAR_BIT;
   const VkPipelineStageFlags2 known_bits =
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      pre_frag_gfx_bits | xfer_bits;

   if (mask & ~known_bits)
      return HK_CSYNC_ALL;

   uint8_t out = 0;
   if (mask & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT)
      out |= HK_CSYNC_ALL_GFX | HK_CSYNC_COMPUTE;
   if (mask & (VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | pre_frag_gfx_bits))
      out |= HK_CSYNC_ALL_GFX;
   if (mask & VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT)
      out |= HK_CSYNC_EARLY_Z | HK_CSYNC_FRAG | HK_CSYNC_LATE_Z |
             HK_CSYNC_COLOR;
   if (mask & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT)
      out |= HK_CSYNC_FRAG | HK_CSYNC_LATE_Z | HK_CSYNC_COLOR;
   if (mask & VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
      out |= HK_CSYNC_LATE_Z | HK_CSYNC_COLOR;
   if (mask & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)
      out |= HK_CSYNC_COLOR;
   if (mask & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
      out |= HK_CSYNC_COMPUTE;
   if (mask & xfer_bits)
      out |= HK_CSYNC_TRANSFER;
   if (mask & VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)
      out |= HK_CSYNC_BOTTOM;
   return out;
}

/* Attachment-only access mask (no sampled/storage/transfer/host reads). */
#define HK_CCLEAR_LOCAL_ATT_ACCESS_MASK                                        \
   (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |                                    \
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |                                   \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |                            \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |                           \
    VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT)

/* True when no storage image descriptor can legally write an image in
 * `layout` (VUID-VkWriteDescriptorSet-descriptorType-04152). */
static inline bool
hk_clear_layout_hides_storage(VkImageLayout layout)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      return true;
   default:
      return false;
   }
}

/* True when no storage image descriptor can legally write an image with
 * `usage` in `layout`: either `layout` itself forbids storage writes
 * (VUID-VkWriteDescriptorSet-descriptorType-04152), or the image was created
 * without VK_IMAGE_USAGE_STORAGE_BIT (VUID-VkImageViewCreateInfo-image-04441).
 * A zero usage mask (synthetic unit-test fixtures) falls back to the layout
 * check alone. */
static inline bool
hk_clear_usage_layout_hides_storage(VkImageUsageFlags usage,
                                    VkImageLayout layout)
{
   if (hk_clear_layout_hides_storage(layout))
      return true;
   return usage != 0 && !(usage & VK_IMAGE_USAGE_STORAGE_BIT);
}

/* True when an image in `layout` for `aspects` can only be accessed as a
 * render-pass attachment (no sampled/storage descriptor or transfer read). */
static inline bool
hk_clear_layout_att_only(VkImageLayout layout, VkImageAspectFlags aspects)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
      return true;
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      return aspects == VK_IMAGE_ASPECT_COLOR_BIT;
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
      return (aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0;
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
      return aspects == VK_IMAGE_ASPECT_DEPTH_BIT;
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
      return aspects == VK_IMAGE_ASPECT_STENCIL_BIT;
   default:
      return false;
   }
}

/* Layouts where an image may only be used as an attachment or storage-hiding
 * read-only sampled/input image (never storage, transfer, present, or
 * undefined). Used to distinguish soft read-only transitions that a
 * uab_layout_hidden dead-clear plane can survive (with submit-time compute
 * and graphics shader disjointness checks) from hard exposures. */
static inline bool
hk_clear_layout_att_or_shader_ro(VkImageLayout layout,
                                 VkImageAspectFlags aspects)
{
   if (hk_clear_layout_att_only(layout, aspects))
      return true;
   switch (layout) {
   case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
      return true;
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
      return (aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0;
   default:
      return false;
   }
}

/* Bitmask flags stored in hk_cclear_state::att_only_expose_flags[]. */
#define HK_ATT_EXPOSE_UAB_HIDDEN (1u << 0)

struct hk_cclear_range {
   uint64_t lo, hi;
};

struct hk_cclear_layer {
   uint64_t lo, hi;
   uint64_t meta_lo, meta_hi;
   /* What a texel holds, as a clear value: loading the image gives this. */
   VkClearColorValue value;
   enum pipe_format format;
   uint32_t width, height;
   uint32_t layer;
   struct hk_device_memory *mem;
   /* Whether the image plane is losslessly compressed. */
   bool compressed;
   /* Filled earlier in the same command buffer (needs no prior-CB live entry). */
   bool local;
   /* A shader whose bindings are not known ran since the fill, or for a pass,
    * since its command buffer began. */
   bool exposed;
   /* The image was cleared in a non-aliased layout that hides it from storage
    * descriptors (hk_clear_layout_hides_storage()) and no barrier in this
    * command buffer has exposed it since. On a pass entry (`!local`), true
    * when the attachment layout itself hides storage and no barrier earlier
    * in the pass's CB exposed it. */
   bool layout_hidden;
   /* A compute/graphics shader ran while layout_hidden or sync_hidden was true. */
   bool hidden_shader;
   /* Image was cleared or consumed in VK_IMAGE_LAYOUT_GENERAL while storage-
    * capable: tracked via the 8-stage execution dependency automaton
    * (sync_reach / sync_shader_hit / sync_reaches_shader) + alias_gen. */
   bool sync_hidden;
   uint8_t sync_reach;
   uint8_t sync_shader_hit;
   uint8_t sync_reaches_shader;
   /* Snapshot of dev->image_va_alias_gen when layout_hidden or sync_hidden
    * was established. */
   bool alias_gen_valid;
   uint64_t alias_gen;
};

enum hk_dead_clear_kind {
   HK_DEAD_CLEAR_COLOR = 0,
   HK_DEAD_CLEAR_DEPTH,
   HK_DEAD_CLEAR_STENCIL,
};

struct hk_dead_clear_plane {
   /* Identity for a live binding lookup if the device alias epoch changes. */
   const struct hk_image *image;
   uint8_t kind; /* enum hk_dead_clear_kind */
   uint32_t layer;
   uint32_t width, height;
   enum pipe_format format;
   uint64_t lo, hi;
   uint64_t meta_lo, meta_hi;
   uint64_t att_bloom;
   uint64_t plane_vas[3];
   uint8_t plane_va_count;
   struct hk_device_memory *mem;
   bool compressed;
   /* Cleared in VK_IMAGE_LAYOUT_GENERAL rather than an attachment-only layout.
    * Tracked across intervening barriers/streams via sync_events[]. */
   bool general_layout;
   /* Retained across an intervening compute UPDATE_AFTER_BIND dispatch while
    * in a storage-hiding read-only layout (e.g. SHADER_READ_ONLY_OPTIMAL).
    * Submit-time selection cancels on any hard exposure (storage/transfer/
    * present/UNDEFINED/QFOT/host) and requires every intervening CDM and VDM
    * to be provably disjoint from att_bloom via resolved UAB blooms. */
   bool uab_layout_hidden;
   /* True if the image may legally be bound to a storage image descriptor. */
   bool storage_capable;
   bool alias_gen_valid;
   uint64_t alias_gen;
   union {
      VkClearColorValue color;
      uint32_t zs_word;
   } value;
};

struct hk_dead_clear_info {
   struct hk_dead_clear_info *next;
   uint8_t plane_count;
   /* Recording-time snapshots at the point this clear VDM was finalized. */
   uint8_t att_only_expose_mark;
   uint8_t sync_event_mark;
   uint32_t att_only_expose_gen;
   uint32_t sync_event_overflow_gen;
   uint32_t zclear_unknown_gen;
   struct hk_dead_clear_plane planes[];
};

/* On the first stream of a pass (hk_cs::cclear), owned by the command
 * buffer. */
struct hk_cclear_pass {
   struct hk_cclear_pass *next;
   /* The background program that the ones below replace. */
   uint64_t base_usc;
   uint8_t count;
   uint8_t rt[HK_CCLEAR_ATTACHMENTS];
   struct hk_cclear_layer layers[HK_CCLEAR_ATTACHMENTS];
   /* Program i starts attachment rt[i] from its value and loads the others.
    * With more than one attachment, program `count` starts them all. */
   struct hk_bg_eot *programs;
   /* The decision for the submission being built: NULL to load. */
   const struct hk_bg_eot *chosen;
   uint8_t chosen_rts;
   /* True when every chosen attachment is proven layout-hidden from storage
    * descriptors with matching image_va_alias_gen, allowing bypass of
    * cs->m5_shader_writes_memory when !cs->cclear_hidden_blocked. */
   bool chosen_hidden;
   /* Why some attachment loads (frame anatomy). */
   const char *miss;
};

struct hk_cclear_state {
   /* Colour images that hold a known clear value at this point of recording. */
   uint8_t layer_count;
   struct hk_cclear_layer layers[HK_CCLEAR_LAYERS];

   /* For the pass being begun. */
   uint8_t pending_count;
   uint8_t pending_rt[HK_CCLEAR_ATTACHMENTS];
   struct hk_cclear_layer pending[HK_CCLEAR_ATTACHMENTS];

   /* VA ranges exposed to storage descriptors by barriers / initial
    * transitions in this command buffer (even when layer_count == 0, for
    * cross-CB layout_hidden validation). */
   bool expose_all;
   uint8_t expose_range_count;
   struct hk_cclear_range expose_inline[HK_CCLEAR_EXPOSE_INLINE];
   struct hk_cclear_range *expose_overflow;

   /* VA ranges exposed outside attachment-only layouts (or used by transfers)
    * in this command buffer, for submit-time dead clear VDM stripping. */
   uint32_t att_only_expose_all_gen;
   uint8_t att_only_expose_count;
   uint8_t att_only_expose_watermark;
   struct hk_cclear_range att_only_expose_ranges[HK_CCLEAR_ATT_ONLY_EXPOSE_RANGES];
   uint8_t att_only_expose_flags[HK_CCLEAR_ATT_ONLY_EXPOSE_RANGES];

   /* Per-CB 8-stage execution dependency map (exec_map[s] = stages reachable
    * from stage s via barriers in this CB), cached shader_reach_mask (stages
    * whose reachable set includes HK_CSYNC_SHADERS), and shader_hit_from
    * (starting stages whose reachable set contained HK_CSYNC_SHADERS when a
    * shader executed). */
   bool exec_map_inited;
   uint8_t shader_reach_mask;
   uint8_t shader_hit_from;
   uint8_t exec_map[8];

   /* Per-CB barrier event log for VK_IMAGE_LAYOUT_GENERAL dead-clear stripping. */
   uint32_t sync_event_overflow_gen;
   uint8_t sync_event_count;
   uint8_t sync_event_watermark;
   struct hk_cclear_sync_event sync_events[HK_CCLEAR_SYNC_EVENTS];

   struct hk_cclear_pass *passes;
   struct hk_dead_clear_info *dead_clears;
   /* Seen in the submission being built. */
   bool resolved;
};

static inline const struct hk_cclear_range *
hk_cclear_expose_ranges_ro(const struct hk_cclear_state *c)
{
   return c->expose_overflow ? c->expose_overflow : c->expose_inline;
}

static inline void
hk_csync_ensure_init(struct hk_cclear_state *c)
{
   if (!c->exec_map_inited) {
      for (unsigned s = 0; s < 8; ++s)
         c->exec_map[s] = (uint8_t)(1u << s);
      c->shader_reach_mask = HK_CSYNC_SHADERS;
      c->exec_map_inited = true;
   }
}

static inline uint8_t
hk_csync_apply(const struct hk_cclear_state *c, uint8_t reach)
{
   if (!c->exec_map_inited)
      return reach;
   uint8_t out = 0;
   for (unsigned s = 0; s < 8; ++s) {
      if (reach & (1u << s))
         out |= c->exec_map[s];
   }
   return out;
}

static inline uint8_t
hk_csync_stages_reaching_shaders(const struct hk_cclear_state *c)
{
   if (!c->exec_map_inited)
      return HK_CSYNC_SHADERS;
   return c->shader_reach_mask;
}

static inline void
hk_cclear_advance_watermarks(struct hk_cclear_state *c)
{
   if (c->att_only_expose_count > c->att_only_expose_watermark)
      c->att_only_expose_watermark = c->att_only_expose_count;
   if (c->sync_event_count > c->sync_event_watermark)
      c->sync_event_watermark = c->sync_event_count;
}

/* The texel that a clear leaves in an image of this format, as a clear value.
 * False if a background program might not put exactly that texel in the tile. */
bool hk_cclear_texel_value(enum pipe_format format,
                           const VkClearColorValue *clear,
                           VkClearColorValue *texel);

/* True if [lo, hi) or [meta_lo, meta_hi) overlaps any entry in ranges[]. */
static inline bool
hk_cclear_ranges_overlap(const struct hk_cclear_range *ranges, unsigned count,
                         uint64_t lo, uint64_t hi, uint64_t meta_lo,
                         uint64_t meta_hi)
{
   for (unsigned i = 0; i < count; ++i) {
      if ((lo < hi && lo < ranges[i].hi && ranges[i].lo < hi) ||
          (meta_lo < meta_hi && meta_lo < ranges[i].hi &&
           ranges[i].lo < meta_hi))
         return true;
   }
   return false;
}

/* True when `image` is a single-plane (or split D/S) optimal non-external,
 * non-sparse, VA-bind-tracked image with no known VA alias. */
bool hk_cclear_image_is_non_aliased(const struct hk_image *image);

/* Fast path avoiding hk_cclear_image_is_non_aliased() (__ATOMIC_SEQ_CST) when
 * `layout` already forbids storage writes or `usage` permits them/is zero. */
static inline bool
hk_cclear_image_layout_hides_storage(const struct hk_image *image,
                                     VkImageUsageFlags usage,
                                     VkImageLayout layout)
{
   if (hk_clear_layout_hides_storage(layout))
      return true;
   if (!usage || (usage & VK_IMAGE_USAGE_STORAGE_BIT))
      return false;
   return hk_cclear_image_is_non_aliased(image);
}

/* Describe mip-0 of one layer of a plain 2D color image for cclear or
 * dead-clear tracking. */
bool hk_cclear_describe_layer(const struct hk_image *image, unsigned layer,
                              struct hk_cclear_layer *out);

/* Invalidate tracked colour layers overlapping GPU VA range [lo, hi). */
void hk_cclear_write(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi);

/* Around the fills of deferred clears, and for each cleared image. */
void hk_cclear_fills_begin(struct hk_cmd_buffer *cmd);
void hk_cclear_note_clear_layer_sync(struct hk_cmd_buffer *cmd,
                                     struct hk_image *image, unsigned layer,
                                     enum pipe_format format,
                                     const VkClearColorValue *value,
                                     bool exposed, bool layout_hidden,
                                     uint8_t sync_reach, bool hidden_shader,
                                     uint64_t alias_gen, bool alias_gen_valid);
void hk_cclear_note_clear_layer_ex(struct hk_cmd_buffer *cmd,
                                   struct hk_image *image, unsigned layer,
                                   enum pipe_format format,
                                   const VkClearColorValue *value,
                                   bool exposed, bool layout_hidden,
                                   bool hidden_shader, uint64_t alias_gen,
                                   bool alias_gen_valid);
void hk_cclear_note_clear_ex(struct hk_cmd_buffer *cmd, struct hk_image *image,
                             enum pipe_format format,
                             const VkClearColorValue *value, bool exposed,
                             bool layout_hidden, bool hidden_shader,
                             uint64_t alias_gen, bool alias_gen_valid);
void hk_cclear_note_clear(struct hk_cmd_buffer *cmd, struct hk_image *image,
                          enum pipe_format format,
                          const VkClearColorValue *value, bool exposed);
void hk_cclear_note_fill(struct hk_cmd_buffer *cmd, struct hk_image *image,
                         enum pipe_format format,
                         const VkClearColorValue *value);
void hk_cclear_fills_end(struct hk_cmd_buffer *cmd);
void hk_cclear_note_barrier(struct hk_cmd_buffer *cmd,
                            const VkDependencyInfo *info);
void hk_cclear_note_image_exposed(struct hk_cmd_buffer *cmd,
                                  const struct hk_image *image);
void hk_cclear_note_image_non_att_use(struct hk_cmd_buffer *cmd,
                                      const struct hk_image *image);
void hk_cclear_note_va_non_att_use(struct hk_cmd_buffer *cmd,
                                   struct hk_cs *cs, uint64_t lo, uint64_t hi);
struct hk_dead_clear_info *hk_dead_clear_alloc(struct hk_cmd_buffer *cmd,
                                               unsigned plane_count);
struct hk_dead_clear_info *hk_dead_clear_add(struct hk_cmd_buffer *cmd,
                                             unsigned plane_count);
bool hk_dead_clear_plane_init_color(const struct hk_device *dev,
                                    const struct hk_image *image,
                                    unsigned layer, enum pipe_format format,
                                    const VkClearColorValue *clear_value,
                                    uint64_t alias_gen, bool alias_gen_valid,
                                    struct hk_dead_clear_plane *out);
bool hk_dead_clear_plane_init_zs(const struct hk_device *dev,
                                 const struct hk_image *image,
                                 VkImageAspectFlags aspect, unsigned layer,
                                 const VkClearDepthStencilValue *clear_value,
                                 uint64_t alias_gen, bool alias_gen_valid,
                                 struct hk_dead_clear_plane *out);

void hk_cclear_begin_rendering(struct hk_cmd_buffer *cmd,
                               const VkRenderingInfo *info);
struct hk_cclear_pass *hk_cclear_add_pass(struct hk_cmd_buffer *cmd,
                                          unsigned programs);
void hk_cclear_end_cmd(struct hk_cmd_buffer *cmd);
void hk_cclear_reset(struct hk_cmd_buffer *cmd);

void hk_cclear_resolve(struct vk_command_buffer *const *cmds, unsigned count,
                       bool bindings_ready);

/* The main background program of a render stream in the submission that
 * hk_cclear_resolve() last ran for. */
const struct hk_bg_eot *hk_cclear_background(const struct hk_cs *cs);
