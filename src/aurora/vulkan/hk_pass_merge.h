/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "aurora/lib/agx_chip.h"
#include "vulkan/vulkan_core.h"
#include "hk_sync.h"
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* Whether intra-command-buffer render-pass continuation and pass merging are
 * enabled on this chip. Shared across AGX2 (G13/G14), native AGX3B
 * (G15/G16/G17P), M5 AGX3C (G17G/G17S/G17C), and G18G (M6). */
static inline bool
hk_pass_merge_supported(enum agx_chip chip)
{
   return agx_chip_agx3_path(chip) || agx_chip_is_agx2(chip);
}

/* Whether consecutive 2x/4x MSAA render-pass instances may continue in one
 * render stream.
 *
 * HAL200 (G16G, G17P), HAL300/M5 (G17G, G17S, G17C), and G18G (M6) share the
 * partial-render per-sample store/reload programs required by render-pass
 * continuation. On chips whose hardware multisample background reload drops
 * sample bytes above AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE on
 * uncovered tiles (agx_chip_uncovered_tile_ms_reload_defect), wide
 * multisample tilebuffers stay unmerged so a continuation split or partial
 * render never reloads wide samples through bg.partial.
 */
static inline bool
hk_msaa_pass_merge_supported(enum agx_chip chip, uint32_t chip_id,
                             unsigned samples, unsigned sample_size_B)
{
   if (samples != 2 && samples != 4)
      return false;
   if (!agx_chip_agx3_path(chip))
      return false;
   if (sample_size_B > AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE &&
       agx_chip_uncovered_tile_ms_reload_defect(chip, chip_id, samples))
      return false;
   return true;
}

/* Whether render-pass continuation may elide non-attachment layout transitions
 * and prove attachment-only layouts exclude descriptor reads. Shared across
 * native AGX3B, M5, and G18G. */
static inline bool
hk_pass_merge_layout_proof_supported(enum agx_chip chip)
{
   return hk_pass_merge_supported(chip);
}

/* How one barrier of a dependency recorded between two render pass instances
 * relates to continuing the first instance's tile pass with the second, in
 * one command buffer (hk_m5_pass_merge_begin()) or across the command
 * buffers of one submission (hk_render_pack.h). Ordered from weakest. */
enum hk_m5_merge_dep {
   /* It does not order the second instance's graphics work after the first
    * instance's, or only for attachment operations, which the tile pass
    * orders. */
   HK_M5_MERGE_DEP_LOCAL,
   /* It orders the second instance's work after the first instance's beyond
    * attachment operations (up to ALL_COMMANDS -> ALL_COMMANDS with every
    * memory access). One tile pass runs the second instance's vertex work
    * before the first instance's fragment work and stores the attachments
    * only at its end, so this holds only for a merge that is
    * memory-equivalent by construction, see hk_m5_ordered_refusal(). */
   HK_M5_MERGE_DEP_ORDERED,
   /* A layout transition or queue family ownership transfer between two
    * graphics scopes: never continued across. */
   HK_M5_MERGE_DEP_END,
};

static inline enum hk_m5_merge_dep
hk_m5_pass_merge_dependency(VkPipelineStageFlags2 src_stages,
                            VkPipelineStageFlags2 dst_stages,
                            VkAccessFlags2 dst_access, bool buffer,
                            bool transition)
{
   const VkPipelineStageFlags2 local_stages =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkAccessFlags2 local_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT;

   const bool from_gfx = hk_sync_kinds_src(src_stages) & HK_SYNC_GFX;
   const bool to_gfx =
      hk_sync_kinds_dst(dst_stages) & (HK_SYNC_GFX | HK_SYNC_GFX_FRAG);
   if (!from_gfx || !to_gfx)
      return HK_M5_MERGE_DEP_LOCAL;

   if (!buffer && !(dst_stages & ~local_stages) &&
       !(dst_access & ~local_access))
      return HK_M5_MERGE_DEP_LOCAL;

   return transition ? HK_M5_MERGE_DEP_END : HK_M5_MERGE_DEP_ORDERED;
}

/* Whether a barrier's first scope covers graphics work outside the
 * framebuffer-local attachment stages. */
static inline bool
hk_pass_merge_from_non_local_gfx(VkPipelineStageFlags2 src_stages)
{
   const VkPipelineStageFlags2 local_stages =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   return hk_sync_kinds_src(src_stages & ~local_stages) & HK_SYNC_GFX;
}

/* Whether a barrier's first scope covers graphics work outside the
 * framebuffer-local attachment stages while its second scope reaches graphics
 * work. Such a barrier still classifies as HK_M5_MERGE_DEP_LOCAL when its
 * second scope is attachment-only (e.g. FRAGMENT_SHADER ->
 * COLOR_ATTACHMENT_OUTPUT), which is safe while continuing the same
 * attachments but would break a WAR/WAW barrier before a final-pass resolve
 * writing a separate image. */
static inline bool
hk_m5_pass_merge_non_local_src(VkPipelineStageFlags2 src_stages,
                               VkPipelineStageFlags2 dst_stages)
{
   const bool to_gfx =
      hk_sync_kinds_dst(dst_stages) & (HK_SYNC_GFX | HK_SYNC_GFX_FRAG);
   return hk_pass_merge_from_non_local_gfx(src_stages) && to_gfx;
}
/* Whether a vkCmdPipelineBarrier2 dependency's first synchronization scope
 * covers fragment-shader image reads (either directly or through a logically
 * later graphics or global stage). Folding a trailing vkCmdResolveImage2 into
 * the preceding render pass's EOT when its fragment shaders read images would
 * otherwise allow finished tiles to write the resolve destination while other
 * tiles still sample it. */
static inline bool
hk_resolve_fold_barrier_orders_fs(const VkDependencyInfo *info)
{
   const VkPipelineStageFlags2 fs_stages =
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      if (info->pMemoryBarriers[i].srcStageMask & fs_stages)
         return true;
   }
   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      if (info->pBufferMemoryBarriers[i].srcStageMask & fs_stages)
         return true;
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      if (info->pImageMemoryBarriers[i].srcStageMask & fs_stages)
         return true;
   }
   return false;
}

static inline bool
hk_resolve_fold_fs_hazard(bool fs_reads_images, bool fs_barrier_seen)
{
   return fs_reads_images && fs_barrier_seen;
}

/* Resulting rendering flags when hk_agx3_resume_suspended_pass() reopens a
 * suspended render pass instance in place in the same command buffer. */
static inline VkRenderingFlagBits
hk_agx3_resumed_render_flags(VkRenderingFlagBits prev_flags,
                             VkRenderingFlags resume_flags)
{
   return (prev_flags & ~VK_RENDERING_SUSPENDING_BIT) |
          (resume_flags &
           (VK_RENDERING_SUSPENDING_BIT |
            VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT));
}

/* Whether a render pass instance must stay off G17P direct colour resolve. A
 * pass that is suspending or resuming cannot direct-resolve. One that was
 * reopened after it began suspended (resumed_in_cb) isn't set up for it. */
static inline bool
hk_render_forbids_direct_resolve(VkRenderingFlags flags, bool resumed_in_cb)
{
   return resumed_in_cb ||
          (flags & (VK_RENDERING_SUSPENDING_BIT |
                    VK_RENDERING_RESUMING_BIT)) != 0;
}

/* Whether a pipeline barrier can make render pass attachment writes from an
 * earlier instance available to later shaders. A barrier whose source scope
 * excludes attachment-output stages or attachment/memory writes cannot make
 * attachment writes visible, so a later instance still cannot read the first
 * instance's attachments through descriptors or aliases without racing. */
static inline bool
hk_m5_barrier_makes_att_visible(VkPipelineStageFlags2 src_stages,
                                VkAccessFlags2 src_access)
{
   const VkPipelineStageFlags2 att_stages =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkAccessFlags2 att_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   return (src_stages & att_stages) != 0 && (src_access & att_access) != 0;
}

/* Whether a single VkImageMemoryBarrier2 (without queue-family ownership
 * transfer) can make an open render pass's attachment writes available. Under
 * Vulkan's memory dependency model, an image memory barrier's availability
 * scope is restricted to the named image subresource range: when the image is
 * proven neither an attachment of the open pass nor aliasing any attachment
 * (including non-external local VA), it orders execution without making the
 * open pass's attachment writes available. Global memory barriers, buffer
 * barriers, and ownership transfers pass unrelated_local_image = false. */
static inline bool
hk_pass_merge_image_barrier_makes_att_available(VkPipelineStageFlags2 src_stages,
                                                VkAccessFlags2 src_access,
                                                bool unrelated_local_image,
                                                bool unified_ext_enabled)
{
   if (!hk_m5_barrier_makes_att_visible(src_stages, src_access))
      return false;
   return !(unrelated_local_image && unified_ext_enabled);
}

/* Whether a barrier's second scope is strictly attachment-local (no buffer
 * scope, no layout transition or queue-family ownership transfer, non-empty
 * dstStageMask subset of {EARLY_Z, LATE_Z, COLOR_OUT}, and dstAccessMask
 * subset of attachment read/write accesses). Such a barrier makes attachment
 * writes visible only to attachment operations in those stages, never directly
 * to descriptors, buffers, or aliased resources. */
static inline bool
hk_pass_merge_barrier_is_att_local_only(VkPipelineStageFlags2 dst_stages,
                                        VkAccessFlags2 dst_access, bool buffer,
                                        bool transition)
{
   const VkPipelineStageFlags2 local_stages =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkAccessFlags2 local_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT;

   return !buffer && !transition && dst_stages != 0 &&
          !(dst_stages & ~local_stages) && !(dst_access & ~local_access);
}

/* Bitmask of srcStageMask bits whose first synchronization scope chains from a
 * prior barrier's second synchronization scope `dst` (Vulkan 1.3 execution
 * dependency chaining). */
static inline VkPipelineStageFlags2
hk_pass_merge_stage_after_mask(VkPipelineStageFlags2 dst)
{
   if (!dst)
      return 0;
   if (dst & (VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
      return ~(VkPipelineStageFlags2)0;

   const VkPipelineStageFlags2 pre_rast_stages =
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
      VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;
   const VkPipelineStageFlags2 frag_post_early =
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   const VkPipelineStageFlags2 all_gfx_stages =
      pre_rast_stages | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      frag_post_early |
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
      VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;

   VkPipelineStageFlags2 reach =
      dst | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

   if (dst & (VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | pre_rast_stages |
              VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
              VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT)) {
      reach |= all_gfx_stages;
   } else {
      if (dst & VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT)
         reach |= frag_post_early | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
      if (dst & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT)
         reach |= VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                  VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
      if (dst & VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
         reach |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                  VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
      if (dst & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)
         reach |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
   }

   const VkPipelineStageFlags2 xfer_sub =
      VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT |
      VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
   if (dst & VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)
      reach |= xfer_sub;
   if (dst & xfer_sub)
      reach |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;

   return reach;
}

/* What the barriers since a render pass instance order after its graphics
 * work: FRAGMENT -> COMPUTE and a later COMPUTE -> FRAGMENT order the next
 * instance after this one, though neither does alone. Each member is the
 * source stages that continue such chains (hk_pass_merge_stage_after_mask()).
 */
struct hk_pass_merge_order {
   /* Chains from any graphics stage. */
   VkPipelineStageFlags2 gfx;
   /* Chains from a graphics stage other than the attachment ones
    * (hk_m5_pass_merge_non_local_src()). */
   VkPipelineStageFlags2 non_local;
   /* Chains from graphics work that may have written memory other than its
    * attachments. */
   VkPipelineStageFlags2 writes;
   /* The next instance comes after such work. */
   bool after_write;
};

/* Classify one barrier as hk_m5_pass_merge_dependency() and
 * hk_m5_pass_merge_non_local_src() do, together with the barriers recorded
 * before its command (`before`), and add what it orders to `after`. The
 * barriers of one command do not chain with each other, so they all take the
 * same `before`. `wrote_memory` is whether the graphics work recorded before
 * the barrier may have written memory other than its attachments: work recorded
 * later is not in the barrier's first scope, nor in a chain from it. */
static inline enum hk_m5_merge_dep
hk_pass_merge_order_barrier(const struct hk_pass_merge_order *before,
                            struct hk_pass_merge_order *after,
                            VkPipelineStageFlags2 src_stages,
                            VkPipelineStageFlags2 dst_stages,
                            VkAccessFlags2 dst_access, bool buffer,
                            bool transition, bool wrote_memory,
                            bool *non_local_src)
{
   /* A first scope that continues a chain covers what the chain began at. */
   const VkPipelineStageFlags2 all_gfx = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
   const VkPipelineStageFlags2 from =
      src_stages & before->gfx ? src_stages | all_gfx : src_stages;
   const VkPipelineStageFlags2 from_non_local =
      src_stages & before->non_local ? src_stages | all_gfx : src_stages;

   const bool after_write =
      (src_stages & before->writes) ||
      (wrote_memory && (hk_sync_kinds_src(src_stages) & HK_SYNC_GFX));

   /* hk_sync orders no GPU work after HOST, so a separate render would not wait
    * for a chain through it either. */
   const VkPipelineStageFlags2 reach =
      hk_pass_merge_stage_after_mask(dst_stages) &
      ~VK_PIPELINE_STAGE_2_HOST_BIT;
   if (hk_sync_kinds_src(from) & HK_SYNC_GFX)
      after->gfx |= reach;
   if (after_write)
      after->writes |= reach;
   if (hk_pass_merge_from_non_local_gfx(from_non_local))
      after->non_local |= reach;

   *non_local_src |= hk_m5_pass_merge_non_local_src(from_non_local, dst_stages);
   const enum hk_m5_merge_dep dep = hk_m5_pass_merge_dependency(
      from, dst_stages, dst_access, buffer, transition);
   if (dep == HK_M5_MERGE_DEP_ORDERED)
      after->after_write |= after_write;
   return dep;
}

#define HK_PASS_MERGE_CHAIN_MAX 8u

struct hk_pass_merge_chain_edge {
   VkPipelineStageFlags2 src;
   VkPipelineStageFlags2 dst_reach;
};

/* Bounded ordered list of execution-chaining and visibility-promoting barrier
 * edges recorded in a resolved barrier segment (intra-CB pass-merge or CB
 * tail). Replaying against an upstream attachment-local availability stage
 * mask applies Vulkan 1.3 synchronization chaining in recorded order and fails
 * closed on overflow whenever the incoming mask is non-zero. */
struct hk_pass_merge_chain {
   struct hk_pass_merge_chain_edge edges[HK_PASS_MERGE_CHAIN_MAX];
   uint8_t count;
   uint8_t promote_mask;
   bool overflow;
   bool overflow_promotes;
};

static inline void
hk_pass_merge_chain_reset(struct hk_pass_merge_chain *c)
{
   if (!c)
      return;
   c->count = 0;
   c->promote_mask = 0;
   c->overflow = false;
   c->overflow_promotes = false;
}

static inline void
hk_pass_merge_chain_add_edge(struct hk_pass_merge_chain *c,
                             VkPipelineStageFlags2 src,
                             VkPipelineStageFlags2 dst_reach, bool promotes)
{
   if (!c || !src)
      return;
   if (!promotes && !dst_reach)
      return;

   if (c->overflow) {
      if (promotes)
         c->overflow_promotes = true;
      return;
   }

   if (c->count > 0) {
      const uint8_t last = c->count - 1;
      const bool last_prom = (c->promote_mask & (1u << last)) != 0;
      if (promotes && last_prom) {
         c->edges[last].src |= src;
         return;
      }
      if (!promotes && !last_prom && c->edges[last].src == src &&
          c->edges[last].dst_reach == dst_reach)
         return;
   }

   if (c->count < HK_PASS_MERGE_CHAIN_MAX) {
      const uint8_t idx = c->count++;
      c->edges[idx] = (struct hk_pass_merge_chain_edge){
         .src = src,
         .dst_reach = promotes ? 0 : dst_reach,
      };
      if (promotes)
         c->promote_mask |= (uint8_t)(1u << idx);
   } else {
      c->overflow = true;
      if (promotes)
         c->overflow_promotes = true;
   }
}

static inline void
hk_pass_merge_chain_add(struct hk_pass_merge_chain *c,
                        VkPipelineStageFlags2 src, VkPipelineStageFlags2 dst,
                        bool promotes)
{
   hk_pass_merge_chain_add_edge(
      c, src, promotes ? 0 : hk_pass_merge_stage_after_mask(dst), promotes);
}

static inline void
hk_pass_merge_chain_append(struct hk_pass_merge_chain *dst,
                           const struct hk_pass_merge_chain *src)
{
   if (!dst || !src)
      return;
   for (uint8_t i = 0; i < src->count; ++i) {
      const bool prom = (src->promote_mask & (1u << i)) != 0;
      hk_pass_merge_chain_add_edge(dst, src->edges[i].src,
                                   src->edges[i].dst_reach, prom);
   }
   if (src->overflow) {
      dst->overflow = true;
      dst->overflow_promotes |= src->overflow_promotes;
   }
}

static inline void
hk_pass_merge_chain_replay(const struct hk_pass_merge_chain *c,
                           bool *att_available, VkPipelineStageFlags2 *stages)
{
   if (!c || !stages || !*stages)
      return;
   for (uint8_t i = 0; i < c->count; ++i) {
      if ((*stages & c->edges[i].src) == 0)
         continue;
      if (c->promote_mask & (1u << i)) {
         if (att_available)
            *att_available = true;
      } else {
         *stages |= c->edges[i].dst_reach;
      }
   }
   if (c->overflow && *stages) {
      *stages = ~(VkPipelineStageFlags2)0;
      if (c->overflow_promotes && att_available)
         *att_available = true;
   }
}

/* Track attachment write availability across barriers while separating
 * attachment-local availability (dst in {EARLY_Z, LATE_Z, COLOR_OUT} with
 * attachment-only accesses) from non-local visibility to descriptors/aliases.
 *
 * Vulkan chaining invariant: if a subsequent non-local barrier (other than an
 * unrelated local image barrier whose memory scope excludes the attachments)
 * has a srcStageMask that chains from an earlier attachment-local availability
 * barrier's reachable stages, immediately promote att_local_avail_stages into
 * *att_available = true. An unrelated local image barrier that chains only
 * extends the execution chain in *att_local_avail_stages so a later global or
 * related visibility barrier still promotes. When `chain` is non-NULL, record
 * the barrier's chaining edge so cross-CB render packing can replay it against
 * an earlier command buffer's attachment-local availability stages. */
static inline void
hk_pass_merge_note_att_avail_chain(
   bool *att_available, VkPipelineStageFlags2 *att_local_avail_stages,
   struct hk_pass_merge_chain *chain, VkPipelineStageFlags2 src_stages,
   VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stages,
   VkAccessFlags2 dst_access, bool buffer, bool transition,
   bool unrelated_local_image, bool external_image, bool unified_ext_enabled,
   bool local_att_enabled)
{
   const bool unrelated_eff = unrelated_local_image && unified_ext_enabled;
   const bool local_only =
      local_att_enabled && !external_image &&
      hk_pass_merge_barrier_is_att_local_only(dst_stages, dst_access, buffer,
                                              transition);
   const bool promotes = !local_only && !unrelated_eff;

   if (chain)
      hk_pass_merge_chain_add(chain, src_stages, dst_stages, promotes);

   if (*att_local_avail_stages && (*att_local_avail_stages & src_stages) != 0) {
      if (promotes) {
         *att_available = true;
      } else {
         *att_local_avail_stages |= hk_pass_merge_stage_after_mask(dst_stages);
      }
   }

   if (hk_pass_merge_image_barrier_makes_att_available(
          src_stages, src_access, unrelated_local_image, unified_ext_enabled)) {
      if (local_only) {
         *att_local_avail_stages |= hk_pass_merge_stage_after_mask(dst_stages);
      } else {
         *att_available = true;
      }
   }
}

static inline void
hk_pass_merge_note_att_avail(bool *att_available,
                             VkPipelineStageFlags2 *att_local_avail_stages,
                             VkPipelineStageFlags2 src_stages,
                             VkAccessFlags2 src_access,
                             VkPipelineStageFlags2 dst_stages,
                             VkAccessFlags2 dst_access, bool buffer,
                             bool transition, bool unrelated_local_image,
                             bool external_image, bool unified_ext_enabled,
                             bool local_att_enabled)
{
   hk_pass_merge_note_att_avail_chain(
      att_available, att_local_avail_stages, NULL, src_stages, src_access,
      dst_stages, dst_access, buffer, transition, unrelated_local_image,
      external_image, unified_ext_enabled, local_att_enabled);
}

/* Whether intra-CB render-pass continuation may merge a pass whose active
 * attachments are a strict subset of the preceding pass's tile-resident
 * attachments (keeping inactive resident attachments untouched in tile memory
 * until EOT/ZLS store). Shared across G15 (M3), G16 (M4), G17P (Neo),
 * G17 (M5), and G18G (M6). */
static inline bool
hk_pass_merge_subset_supported(enum agx_chip chip)
{
   return hk_pass_merge_supported(chip);
}

/* An image subresource accessed through a descriptor must be in the layout
 * the descriptor was written with, and no sampled-image, combined, storage or
 * input-attachment descriptor may name an attachment-only layout
 * (VkDescriptorImageInfo::imageLayout valid usage). */
static inline bool
hk_pass_merge_layout_excludes_descriptors(VkImageLayout layout)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
      return true;
   default:
      return false;
   }
}

/* A later LOAD cannot prove that the producer dropped its store. Only
 * accept the attachment-only aspect of a split depth/stencil layout.
 */
static inline bool
hk_pass_merge_depth_excludes_descriptors(VkImageLayout layout)
{
   return hk_pass_merge_layout_excludes_descriptors(layout) ||
          layout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL;
}

static inline bool
hk_pass_merge_stencil_excludes_descriptors(VkImageLayout layout)
{
   return hk_pass_merge_layout_excludes_descriptors(layout) ||
          layout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
}

#define HK_PASS_MERGE_MAX_COLOR 8u

struct hk_pass_merge_att_desc {
   const void *iview;
   VkImageLayout layout;
   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkResolveModeFlagBits resolve_mode;
   const void *resolve_iview;
   uint32_t resolve_width, resolve_height;
   VkRenderingAttachmentFlagsKHR flags;
   uint8_t samples;
   bool feedback_loop;
   bool aliasable;
};

struct hk_pass_merge_pass_desc {
   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;
   VkRenderingFlags flags;
   uint32_t color_count;
   uint8_t samples;
   bool whole_attachments;
   bool zls_precise;
   /* A barrier between the previous pass and this one moved a resident
    * attachment (or an aliasing image) to a layout that descriptors may name. */
   bool descriptor_reachable;
   uint32_t width, height;
   bool multiple_areas;
   bool owned_full_clear;
   struct hk_pass_merge_att_desc color[HK_PASS_MERGE_MAX_COLOR];
   struct hk_pass_merge_att_desc depth;
   struct hk_pass_merge_att_desc stencil;
};

struct hk_pass_merge_subset_result {
   uint8_t active_color_mask;
   uint8_t deferred_color_mask;
   /* For each tile slot `t`, the API colour attachment index of `next` mapped
    * onto tile slot `t` (or -1 if tile slot `t` is inactive in `next`). */
   int8_t color_tile_to_api[HK_PASS_MERGE_MAX_COLOR];
   /* When `color_upgraded` is set, maps each bound colour slot `p` of `prev`
    * to its new tile slot in `next`'s superset tilebuffer (or -1 if unbound). */
   int8_t prev_to_next_color[HK_PASS_MERGE_MAX_COLOR];
   /* Newly added colour tile slots in `next` when `color_upgraded` is set. */
   uint8_t added_color_mask;
   bool active_depth;
   bool active_stencil;
   bool is_subset;
   bool color_remapped;
   bool color_added;
   bool color_upgraded;
   bool depth_added;
   bool stencil_added;
   bool color_eot_changed;
   bool zls_changed;
   bool any_resolve;
   const char *slot;
};

static inline const char *
hk_pass_merge_slot_continues(const struct hk_pass_merge_att_desc *next,
                             const struct hk_pass_merge_att_desc *prev,
                             unsigned expected_samples, bool is_color,
                             bool allow_store_drop, bool prev_whole,
                             uint32_t prev_width, uint32_t prev_height,
                             bool allow_subset, bool *active_out,
                             bool *is_subset_out, bool *eot_changed,
                             bool *resolving)
{
   const bool next_present = next && next->iview != NULL;
   const bool prev_present = prev && prev->iview != NULL;
   if (!next_present) {
      *active_out = false;
      if (!prev_present)
         return NULL;
      if (!allow_subset)
         return "presence";
      *is_subset_out = true;
      return NULL;
   }
   if (!prev_present)
      return "presence";

   *active_out = true;
   if (next->iview != prev->iview)
      return "view";
   if (expected_samples > 1) {
      if (next->samples != expected_samples)
         return "sample count";
      if (next->layout != prev->layout)
         return "layout";
   }
   if (next->load_op != VK_ATTACHMENT_LOAD_OP_LOAD &&
       next->load_op != VK_ATTACHMENT_LOAD_OP_DONT_CARE)
      return "load op";

   const bool store_keep =
      prev->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
      next->store_op == VK_ATTACHMENT_STORE_OP_NONE &&
      next->resolve_mode == VK_RESOLVE_MODE_NONE;
   const bool store_drop =
      allow_store_drop &&
      prev->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
      next->store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE;
   if (next->store_op != prev->store_op && !store_drop && !store_keep)
      return "store op";

   const bool has_resolve = next->resolve_mode != VK_RESOLVE_MODE_NONE;
   if (has_resolve) {
      if (!is_color || !prev_whole || !next->resolve_iview)
         return "resolve";
      if (next->resolve_width != prev_width ||
          next->resolve_height != prev_height)
         return "resolve extent";
   }

   VkRenderingAttachmentFlagsKHR flags = next->flags;
   if (has_resolve)
      flags &= ~VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR;
   if (flags != prev->flags)
      return "flags";

   if (store_drop || has_resolve)
      *eot_changed = true;
   if (has_resolve)
      *resolving = true;
   return NULL;
}

/* Whether a VkRenderingAttachmentInfo::pNext chain contains only no-op
 * structures whose omission leaves hk_begin_rendering() behavior identical.
 * Mesa's vk_common_CmdBeginRenderPass() always chains a stack-allocated
 * VkRenderingAttachmentFlagsInfoKHR (typically with flags == 0) onto each
 * attachment; allowing no-op chains lets deferred-color continuations snapshot
 * the attachment with pNext = NULL instead of holding stack pointers or
 * rejecting every vkCmdBeginRenderPass() caller. */
static inline bool
hk_pass_merge_att_pnext_is_noop(const void *pNext)
{
   const void *cur = pNext;
   while (cur != NULL) {
      VkBaseInStructure hdr;
      memcpy(&hdr, cur, sizeof(hdr));
      switch (hdr.sType) {
      case VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR: {
         VkRenderingAttachmentFlagsInfoKHR f;
         memcpy(&f, cur, sizeof(f));
         if (f.flags != 0)
            return false;
         break;
      }
      case VK_STRUCTURE_TYPE_ATTACHMENT_FEEDBACK_LOOP_INFO_EXT: {
         VkAttachmentFeedbackLoopInfoEXT loop;
         memcpy(&loop, cur, sizeof(loop));
         if (loop.feedbackLoopEnable)
            return false;
         break;
      }
      default:
         return false;
      }
      cur = hdr.pNext;
   }
   return true;
}

/* Whether an attachment absent from `prev` may be added as a single-sample
 * load-only/stored depth or stencil plane when continuing into `next`. */
static inline bool
hk_pass_merge_zs_slot_addable(const struct hk_pass_merge_att_desc *next)
{
   return next && next->iview != NULL && next->samples == 1 &&
          next->load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
          (next->store_op == VK_ATTACHMENT_STORE_OP_STORE ||
           next->store_op == VK_ATTACHMENT_STORE_OP_NONE) &&
          next->resolve_mode == VK_RESOLVE_MODE_NONE && next->flags == 0 &&
          !next->feedback_loop &&
          next->layout != VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
}

/* Whether a colour attachment absent from `prev` may be added when upgrading
 * `prev`'s tilebuffer layout to a single-sample superset in `next`. */
static inline bool
hk_pass_merge_color_slot_addable(const struct hk_pass_merge_att_desc *next)
{
   if (!next || !next->iview || next->samples != 1)
      return false;
   if (next->load_op != VK_ATTACHMENT_LOAD_OP_LOAD &&
       next->load_op != VK_ATTACHMENT_LOAD_OP_CLEAR &&
       next->load_op != VK_ATTACHMENT_LOAD_OP_DONT_CARE)
      return false;
   /* DONT_CARE + STORE_OP_NONE triggers the background-load workaround
    * (no_store_wa), which reads prior memory contents. */
   if (next->load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
       next->store_op == VK_ATTACHMENT_STORE_OP_NONE)
      return false;
   if (next->resolve_mode != VK_RESOLVE_MODE_NONE || next->flags != 0 ||
       next->feedback_loop ||
       next->layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)
      return false;
   return true;
}

/* Whether a colour attachment with LOAD_OP_NONE and STORE_OP_NONE can be
 * treated as unbound (VK_NULL_HANDLE) when continuing a render pass, given
 * that intra-pass local read of colour attachments is impossible in this pass.
 *
 * Per Vulkan (VK_KHR_load_store_op_none / Vulkan 1.4), LOAD_OP_NONE and
 * STORE_OP_NONE leave memory untouched if the attachment is not written, and
 * behave like DONT_CARE/DONT_CARE if written. When nothing can read back what
 * draws write to this colour slot during or after the pass (no resolve, no
 * feedback loop, no local read, no suspend/resume, no chained work), dropping
 * every write and keeping memory untouched is always a valid Vulkan result.
 *
 * Depth and stencil attachments are never eligible: draws can clear or write
 * depth/stencil and test against it within the same pass without any barrier
 * or extension. */
static inline bool
hk_pass_merge_color_att_unaccessed(const VkRenderingAttachmentInfo *att)
{
   return att && att->imageView != VK_NULL_HANDLE &&
          att->loadOp == VK_ATTACHMENT_LOAD_OP_NONE &&
          att->storeOp == VK_ATTACHMENT_STORE_OP_NONE &&
          att->resolveMode == VK_RESOLVE_MODE_NONE &&
          att->imageLayout !=
             VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT &&
          att->imageLayout != VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ &&
          hk_pass_merge_att_pnext_is_noop(att->pNext);
}

struct hk_pass_merge_accessed {
   VkRenderingInfo info;
   VkRenderingAttachmentInfo color[HK_PASS_MERGE_MAX_COLOR];
};

/* Return `info` with unaccessed NONE/NONE colour attachments unbound
 * (`VK_NULL_HANDLE`) when `allow_color_unbind` holds, or `info` itself if
 * nothing changes. An application can leave a render target bound for draws
 * that don't write it; DXVK gives such a target LOAD_OP_NONE/STORE_OP_NONE on
 * tilers.
 *
 * Depth and stencil attachments are always preserved because intra-pass
 * write-then-test on NONE/NONE depth/stencil is valid Vulkan. Colour unbinding
 * must be disabled whenever intra-pass local read is possible, and for
 * suspending or resuming instances. */
static inline const VkRenderingInfo *
hk_pass_merge_accessed_info(const VkRenderingInfo *info,
                            bool allow_color_unbind,
                            struct hk_pass_merge_accessed *out)
{
   if (!allow_color_unbind ||
       info->colorAttachmentCount > HK_PASS_MERGE_MAX_COLOR ||
       (info->flags & (VK_RENDERING_SUSPENDING_BIT |
                       VK_RENDERING_RESUMING_BIT)))
      return info;

   uint32_t color = 0;
   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
      if (hk_pass_merge_color_att_unaccessed(&info->pColorAttachments[i]))
         color |= 1u << i;
   }
   if (!color)
      return info;

   out->info = *info;
   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
      out->color[i] = info->pColorAttachments[i];
      if (color & (1u << i))
         out->color[i].imageView = VK_NULL_HANDLE;
   }
   out->info.pColorAttachments = out->color;
   return &out->info;
}

/* A series of subrectangles can keep a single tilebuffer if every instance
 * preserves it. In particular a later DONT_CARE store, even on the last
 * rectangle again, cannot discard writes to a different rectangle.
 *
 * Changing areas relies on native AGX3 republishing the indexed scissor
 * through its bind tail and splitting before the 16-bit index wraps.
 * AGX2 emits legacy PPP state and HAL300 uses absolute scissor pointers.
 * Their continuation paths need separate handling of that state. */
static __attribute__((noinline)) bool
hk_pass_merge_preserves_areas(enum agx_chip chip,
                              const struct hk_pass_merge_pass_desc *prev,
                              const struct hk_pass_merge_pass_desc *next)
{
   const struct hk_pass_merge_att_desc *a = &prev->color[0];
   const struct hk_pass_merge_att_desc *b = &next->color[0];
   /* A full clear must still own its background. A partial clear has
    * already drawn its rectangle over loaded tiles. In either case allow
    * only one contained continuation and preserve the first extent. */
   if (a->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      if (prev->multiple_areas ||
          prev->owned_full_clear != prev->whole_attachments ||
          prev->area.offset.x || prev->area.offset.y ||
          next->area.offset.x || next->area.offset.y ||
          !next->area.extent.width || !next->area.extent.height ||
          next->area.extent.width > prev->area.extent.width ||
          next->area.extent.height > prev->area.extent.height)
         return false;
   } else if (prev->owned_full_clear || prev->whole_attachments ||
              a->load_op != VK_ATTACHMENT_LOAD_OP_LOAD ||
              (!prev->area.offset.x && !prev->area.offset.y) ||
              (!next->area.offset.x && !next->area.offset.y)) {
      return false;
   }

   return agx_chip_native_agx3(chip) &&
          prev->samples == 1 && prev->layer_count == 1 &&
          prev->color_count == 1 && next->color_count == 1 &&
          !prev->depth.iview && !prev->stencil.iview &&
          !next->depth.iview && !next->stencil.iview &&
          a->iview && a->iview == b->iview && a->layout == b->layout &&
          hk_pass_merge_layout_excludes_descriptors(a->layout) &&
          !a->aliasable && !b->aliasable && !a->flags && !b->flags &&
          !a->feedback_loop && !b->feedback_loop &&
          b->load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
          a->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
          b->store_op == VK_ATTACHMENT_STORE_OP_STORE &&
          !a->resolve_mode && !b->resolve_mode;
}

/* Evaluate whether `next` may continue `prev` in the same tile pass, allowing
 * `next` to bind any non-empty subset (including remapped attachment indices)
 * or a single-sample superset of `prev`'s tile-resident attachments on chips
 * where hk_pass_merge_subset_supported() holds. Returns NULL if compatible
 * (populating `out`), or a refusal reason string. */
static inline const char *
hk_pass_merge_eval_subset_ex(enum agx_chip chip,
                             const struct hk_pass_merge_pass_desc *prev,
                             const struct hk_pass_merge_pass_desc *next,
                             bool allow_upgrade_in,
                             struct hk_pass_merge_subset_result *out)
{
   *out = (struct hk_pass_merge_subset_result){0};
   for (unsigned i = 0; i < HK_PASS_MERGE_MAX_COLOR; ++i) {
      out->color_tile_to_api[i] = -1;
      out->prev_to_next_color[i] = -1;
   }

   if (next->flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT))
      return "flags";
   if ((prev->multiple_areas ||
        memcmp(&prev->area, &next->area, sizeof(prev->area))) &&
       !hk_pass_merge_preserves_areas(chip, prev, next))
      return "geometry";
   if (next->layer_count != prev->layer_count ||
       next->view_mask != prev->view_mask || prev->view_mask != 0)
      return "geometry";

   const bool allow_subset = hk_pass_merge_subset_supported(chip);
   if (!allow_subset && next->color_count != prev->color_count)
      return "geometry";
   if (prev->color_count > HK_PASS_MERGE_MAX_COLOR ||
       next->color_count > HK_PASS_MERGE_MAX_COLOR)
      return "geometry";

   const bool allow_upgrade =
      allow_upgrade_in && allow_subset && prev->samples == 1 &&
      prev->layer_count == 1 && prev->whole_attachments;

   const char *why = hk_pass_merge_slot_continues(
      &next->depth, &prev->depth, prev->samples, false, prev->zls_precise,
      prev->whole_attachments, prev->width, prev->height, allow_subset,
      &out->active_depth, &out->is_subset, &out->zls_changed,
      &out->any_resolve);
   if (why) {
      if (allow_upgrade && !prev->depth.iview &&
          hk_pass_merge_zs_slot_addable(&next->depth)) {
         out->depth_added = true;
         out->active_depth = true;
         out->zls_changed = true;
      } else {
         out->slot = "depth";
         return why;
      }
   }

   why = hk_pass_merge_slot_continues(
      &next->stencil, &prev->stencil, prev->samples, false, prev->zls_precise,
      prev->whole_attachments, prev->width, prev->height, allow_subset,
      &out->active_stencil, &out->is_subset, &out->zls_changed,
      &out->any_resolve);
   if (why) {
      if (allow_upgrade && !prev->stencil.iview &&
          hk_pass_merge_zs_slot_addable(&next->stencil)) {
         out->stencil_added = true;
         out->active_stencil = true;
         out->zls_changed = true;
      } else {
         out->slot = "stencil";
         return why;
      }
   }

   /* Depth/stencil-only Pass 1 -> Color(CLEAR/DONT_CARE) + Depth/Stencil Pass 2:
    * Pass 1 had zero colour attachments (0B colour tilebuffer, no colour
    * writeouts), so upgrading the tilebuffer to hold Pass 2's newly added
    * single-sample cleared/discarded colour attachment(s) keeps Pass 1's draws
    * untouched while eliminating the depth/stencil DRAM store+reload round trip.
    */
   if (allow_subset && prev->color_count == 0 && next->color_count > 0 &&
       (out->active_depth || out->active_stencil) &&
       !out->depth_added && !out->stencil_added &&
       prev->samples == 1 && prev->layer_count == 1 &&
       prev->whole_attachments) {
      for (uint32_t i = 0; i < next->color_count; ++i) {
         const struct hk_pass_merge_att_desc *n = &next->color[i];
         if (!n->iview)
            continue;
         if (n->samples != 1) {
            out->slot = "color";
            return "sample count";
         }
         if (n->load_op != VK_ATTACHMENT_LOAD_OP_CLEAR &&
             n->load_op != VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
            out->slot = "color";
            return "load op";
         }
         /* DONT_CARE + STORE_OP_NONE triggers the background-load workaround
          * (no_store_wa), which reads prior memory contents. */
         if (n->load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
             n->store_op == VK_ATTACHMENT_STORE_OP_NONE) {
            out->slot = "color";
            return "store op";
         }
         if (n->resolve_mode != VK_RESOLVE_MODE_NONE) {
            out->slot = "color";
            return "resolve";
         }
         if (n->flags != 0) {
            out->slot = "color";
            return "flags";
         }
         if (n->feedback_loop ||
             n->layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT) {
            out->slot = "color";
            return "feedback loop";
         }
         out->active_color_mask |= (uint8_t)(1u << i);
         out->color_tile_to_api[i] = (int8_t)i;
      }
      if (out->active_color_mask) {
         out->color_added = true;
         out->color_eot_changed = true;
      }
   } else {
      const uint32_t max_color =
         prev->color_count > next->color_count ? prev->color_count
                                               : next->color_count;
      static const struct hk_pass_merge_att_desc empty_att = {0};
      uint8_t id_active_mask = 0;
      uint8_t id_deferred_mask = 0;
      bool id_is_subset = out->is_subset;
      bool id_eot_changed = out->color_eot_changed;
      bool id_any_resolve = out->any_resolve;
      const char *id_why = NULL;

      for (uint32_t i = 0; i < max_color; ++i) {
         const struct hk_pass_merge_att_desc *p =
            i < prev->color_count ? &prev->color[i] : &empty_att;
         const struct hk_pass_merge_att_desc *n =
            i < next->color_count ? &next->color[i] : &empty_att;
         bool active = false;
         why = hk_pass_merge_slot_continues(
            n, p, prev->samples, true, true, prev->whole_attachments,
            prev->width, prev->height, allow_subset, &active, &id_is_subset,
            &id_eot_changed, &id_any_resolve);
         if (why) {
            /* Speculative unwritten-color continuation: if Pass 2 binds a
             * different colour attachment with LOAD/NONE loadOp and STORE/NONE
             * storeOp (no resolve, no feedback, non-aliasable), leave it
             * inactive in the continued stream and materialize Pass 2 lazily
             * only if a draw or clear actually writes that slot. */
            if (allow_subset && n->iview &&
                (!strcmp(why, "view") || !strcmp(why, "presence")) &&
                (n->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                 n->load_op == VK_ATTACHMENT_LOAD_OP_NONE) &&
                (n->store_op == VK_ATTACHMENT_STORE_OP_STORE ||
                 n->store_op == VK_ATTACHMENT_STORE_OP_NONE) &&
                n->resolve_mode == VK_RESOLVE_MODE_NONE && n->flags == 0 &&
                !n->feedback_loop && !n->aliasable &&
                n->layout != VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT &&
                n->samples == prev->samples) {
               id_deferred_mask |= (uint8_t)(1u << i);
               id_is_subset = true;
               continue;
            }
            id_why = why;
            break;
         }
         if (active)
            id_active_mask |= (uint8_t)(1u << i);
      }

      if (!id_why && !id_deferred_mask) {
         out->active_color_mask = id_active_mask;
         out->is_subset = id_is_subset;
         out->color_eot_changed = id_eot_changed;
         out->any_resolve = id_any_resolve;
         for (uint32_t i = 0; i < prev->color_count; ++i) {
            if (id_active_mask & (1u << i))
               out->color_tile_to_api[i] = (int8_t)i;
         }
      } else {
         bool matched = false;

         /* Remapped superset -> subset: every bound colour attachment of
          * `next` matches a unique resident tile slot of `prev`, even when
          * `next` compacts or reorders attachment indices (e.g. an 8-RT
          * G-buffer pass followed by a 2-RT pass binding {RT0, RT2} at API
          * slots {0, 1}). Tile slot 0 must stay inactive or map to API slot 0
          * so epilog alpha-to-coverage always observes location 0 alpha. */
         if (allow_subset && prev->color_count > 0 && next->color_count > 0) {
            int8_t rm_tile_to_api[HK_PASS_MERGE_MAX_COLOR];
            for (unsigned i = 0; i < HK_PASS_MERGE_MAX_COLOR; ++i)
               rm_tile_to_api[i] = -1;
            uint8_t rm_active_mask = 0;
            bool rm_eot_changed = out->color_eot_changed;
            bool rm_any_resolve = out->any_resolve;
            bool rm_ok = true;

            for (uint32_t a = 0; a < next->color_count; ++a) {
               const struct hk_pass_merge_att_desc *n = &next->color[a];
               if (!n->iview)
                  continue;
               int match_t = -1;
               for (uint32_t t = 0; t < prev->color_count; ++t) {
                  if (prev->color[t].iview == n->iview) {
                     if (match_t >= 0) {
                        /* Ambiguous duplicate view in prev. */
                        rm_ok = false;
                        break;
                     }
                     match_t = (int)t;
                  }
               }
               if (!rm_ok || match_t < 0 ||
                   (rm_active_mask & (1u << (unsigned)match_t))) {
                  rm_ok = false;
                  break;
               }
               bool active = false, dummy_sub = false;
               if (hk_pass_merge_slot_continues(
                      n, &prev->color[match_t], prev->samples, true, true,
                      prev->whole_attachments, prev->width, prev->height, true,
                      &active, &dummy_sub, &rm_eot_changed,
                      &rm_any_resolve) != NULL ||
                   !active) {
                  rm_ok = false;
                  break;
               }
               rm_active_mask |= (uint8_t)(1u << (unsigned)match_t);
               rm_tile_to_api[match_t] = (int8_t)a;
            }

            if (rm_ok && rm_active_mask != 0 && rm_tile_to_api[0] <= 0) {
               out->active_color_mask = rm_active_mask;
               out->is_subset = true;
               out->color_remapped = true;
               out->color_eot_changed = rm_eot_changed;
               out->any_resolve = rm_any_resolve;
               memcpy(out->color_tile_to_api, rm_tile_to_api,
                      sizeof(rm_tile_to_api));
               matched = true;
            }
         }

         /* Remapped subset -> superset: every bound colour attachment of
          * `prev` matches a unique bound colour slot of `next`, and any
          * additional colour slots in `next` are single-sample, non-resolving
          * attachments that can be promoted into `prev`'s tilebuffer layout
          * while re-linking `prev`'s small draw set. */
         if (!matched && allow_upgrade && prev->color_count > 0 &&
             next->color_count > 0) {
            int8_t up_prev_to_next[HK_PASS_MERGE_MAX_COLOR];
            for (unsigned i = 0; i < HK_PASS_MERGE_MAX_COLOR; ++i)
               up_prev_to_next[i] = -1;
            uint8_t up_prev_bound_mask = 0;
            uint8_t up_matched_next_mask = 0;
            uint8_t up_added_mask = 0;
            bool up_permuted = false;
            bool up_eot_changed = out->color_eot_changed;
            bool up_any_resolve = out->any_resolve;
            bool up_ok = true;

            for (uint32_t p = 0; p < prev->color_count; ++p) {
               const struct hk_pass_merge_att_desc *pa = &prev->color[p];
               if (!pa->iview)
                  continue;
               up_prev_bound_mask |= (uint8_t)(1u << p);
               int match_t = -1;
               for (uint32_t t = 0; t < next->color_count; ++t) {
                  if (next->color[t].iview == pa->iview) {
                     if (match_t >= 0) {
                        up_ok = false;
                        break;
                     }
                     match_t = (int)t;
                  }
               }
               if (!up_ok || match_t < 0 ||
                   (up_matched_next_mask & (1u << (unsigned)match_t))) {
                  up_ok = false;
                  break;
               }
               bool active = false, dummy_sub = false;
               if (hk_pass_merge_slot_continues(
                      &next->color[match_t], pa, 1, true, true,
                      prev->whole_attachments, prev->width, prev->height, false,
                      &active, &dummy_sub, &up_eot_changed,
                      &up_any_resolve) != NULL ||
                   !active) {
                  up_ok = false;
                  break;
               }
               up_prev_to_next[p] = (int8_t)match_t;
               up_matched_next_mask |= (uint8_t)(1u << (unsigned)match_t);
               if ((uint32_t)match_t != p)
                  up_permuted = true;
            }

            if (up_ok && !up_any_resolve && up_prev_bound_mask != 0) {
               for (uint32_t j = 0; j < next->color_count; ++j) {
                  if (!next->color[j].iview ||
                      (up_matched_next_mask & (1u << j)))
                     continue;
                  if (!hk_pass_merge_color_slot_addable(&next->color[j])) {
                     up_ok = false;
                     break;
                  }
                  up_added_mask |= (uint8_t)(1u << j);
               }
            } else {
               up_ok = false;
            }

            if (up_ok &&
                (up_added_mask != 0 || up_permuted ||
                 next->color_count != prev->color_count)) {
               out->color_upgraded = true;
               out->added_color_mask = up_added_mask;
               out->active_color_mask = up_matched_next_mask | up_added_mask;
               out->color_eot_changed = true;
               out->any_resolve = false;
               memcpy(out->prev_to_next_color, up_prev_to_next,
                      sizeof(up_prev_to_next));
               for (uint32_t j = 0; j < next->color_count; ++j) {
                  if (out->active_color_mask & (1u << j))
                     out->color_tile_to_api[j] = (int8_t)j;
               }
               matched = true;
            }
         }

         if (!matched) {
            if (!id_why && id_deferred_mask &&
                !out->depth_added && !out->stencil_added) {
               out->active_color_mask = id_active_mask;
               out->deferred_color_mask = id_deferred_mask;
               out->is_subset = id_is_subset;
               out->color_eot_changed = id_eot_changed;
               out->any_resolve = id_any_resolve;
               for (uint32_t i = 0; i < prev->color_count; ++i) {
                  if (id_active_mask & (1u << i))
                     out->color_tile_to_api[i] = (int8_t)i;
               }
            } else {
               out->slot = "color";
               return id_why ? id_why : "view";
            }
         }
      }
   }

   if (!out->active_color_mask && !out->active_depth && !out->active_stencil)
      return "no active attachments";

   if (out->deferred_color_mask &&
       (out->active_color_mask != 0 ||
        (out->active_depth &&
         prev->depth.store_op != VK_ATTACHMENT_STORE_OP_STORE) ||
        (out->active_stencil &&
         prev->stencil.store_op != VK_ATTACHMENT_STORE_OP_STORE) ||
        out->color_added || out->color_upgraded || out->color_remapped ||
        out->depth_added || out->stencil_added || out->color_eot_changed ||
        out->zls_changed || out->any_resolve)) {
      out->slot = "color";
      return "view";
   }

   return NULL;
}

static inline const char *
hk_pass_merge_eval_subset(enum agx_chip chip,
                          const struct hk_pass_merge_pass_desc *prev,
                          const struct hk_pass_merge_pass_desc *next,
                          struct hk_pass_merge_subset_result *out)
{
   return hk_pass_merge_eval_subset_ex(chip, prev, next, false, out);
}

/* Check per-attachment ordered-continuation safety over ALL tile-resident
 * attachments of `prev` (including slots inactive in `next`) and compute
 * whether attachment-only layouts exclude all descriptor reads. */
static inline const char *
hk_pass_merge_ordered_slot_refusal(const struct hk_pass_merge_att_desc *prev,
                                   const struct hk_pass_merge_att_desc *next,
                                   bool att_available)
{
   if (!prev || !prev->iview)
      return NULL;
   if (next && next->iview) {
      if (next->layout != prev->layout)
         return "layout";
      if (next->layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)
         return "feedback loop layout";
      if (next->feedback_loop)
         return "feedback loop";
   }
   if (prev->layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)
      return "feedback loop layout";
   if (prev->flags & VK_RENDERING_ATTACHMENT_INPUT_ATTACHMENT_FEEDBACK_BIT_KHR)
      return "input attachment feedback";
   if (att_available && prev->aliasable)
      return "aliasable image";
   return NULL;
}

static inline const char *
hk_pass_merge_ordered_added_slot_refusal(
   const struct hk_pass_merge_att_desc *next, bool att_available,
   bool (*excludes_descriptors)(VkImageLayout), bool *layout_proof)
{
   if (!next || !next->iview)
      return NULL;
   if (next->layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)
      return "feedback loop layout";
   if (next->feedback_loop)
      return "feedback loop";
   if (att_available && next->aliasable)
      return "aliasable image";
   if (!excludes_descriptors(next->layout))
      *layout_proof = false;
   return NULL;
}

static inline bool
hk_pass_merge_resident_excludes_descriptors(
   enum agx_chip chip, const struct hk_pass_merge_pass_desc *prev)
{
   if (!hk_pass_merge_layout_proof_supported(chip) ||
       prev->descriptor_reachable)
      return false;
   if (prev->depth.iview &&
       !hk_pass_merge_depth_excludes_descriptors(prev->depth.layout))
      return false;
   if (prev->stencil.iview &&
       !hk_pass_merge_stencil_excludes_descriptors(prev->stencil.layout))
      return false;
   for (uint32_t i = 0; i < prev->color_count; ++i) {
      if (prev->color[i].iview &&
          !hk_pass_merge_layout_excludes_descriptors(prev->color[i].layout))
         return false;
   }
   return true;
}

static inline const char *
hk_pass_merge_ordered_subset_refusal_ex(
   enum agx_chip chip, const struct hk_pass_merge_pass_desc *prev,
   const struct hk_pass_merge_pass_desc *next,
   const struct hk_pass_merge_subset_result *subset, bool att_available,
   bool descriptor_set_bound, bool descriptor_buffer_bound,
   bool *layout_proof_out)
{
   const char *why = hk_pass_merge_ordered_slot_refusal(
      &prev->depth, &next->depth, att_available);
   if (!why)
      why = hk_pass_merge_ordered_slot_refusal(&prev->stencil, &next->stencil,
                                               att_available);
   static const struct hk_pass_merge_att_desc empty_att = {0};
   for (uint32_t i = 0; !why && i < prev->color_count; ++i) {
      const struct hk_pass_merge_att_desc *n = &empty_att;
      if (subset && subset->color_upgraded) {
         const int nt = subset->prev_to_next_color[i];
         if (nt >= 0 && (uint32_t)nt < next->color_count)
            n = &next->color[nt];
      } else if (subset && subset->color_remapped) {
         const int api = subset->color_tile_to_api[i];
         if (api >= 0 && (uint32_t)api < next->color_count)
            n = &next->color[api];
      } else if (i < next->color_count) {
         n = &next->color[i];
      }
      why = hk_pass_merge_ordered_slot_refusal(&prev->color[i], n,
                                               att_available);
   }
   if (why)
      return why;

   bool layout_proof =
      hk_pass_merge_resident_excludes_descriptors(chip, prev);
   if (subset && subset->depth_added) {
      why = hk_pass_merge_ordered_added_slot_refusal(
         &next->depth, att_available, hk_pass_merge_depth_excludes_descriptors,
         &layout_proof);
      if (why)
         return why;
   }
   if (subset && subset->stencil_added) {
      why = hk_pass_merge_ordered_added_slot_refusal(
         &next->stencil, att_available,
         hk_pass_merge_stencil_excludes_descriptors, &layout_proof);
      if (why)
         return why;
   }
   if (prev->color_count == 0 && next->color_count > 0) {
      for (uint32_t i = 0; i < next->color_count; ++i) {
         why = hk_pass_merge_ordered_added_slot_refusal(
            &next->color[i], att_available,
            hk_pass_merge_layout_excludes_descriptors, &layout_proof);
         if (why)
            return why;
      }
   } else if (subset && subset->color_upgraded && subset->added_color_mask) {
      for (uint32_t i = 0; i < next->color_count; ++i) {
         if (!(subset->added_color_mask & (1u << i)))
            continue;
         why = hk_pass_merge_ordered_added_slot_refusal(
            &next->color[i], att_available,
            hk_pass_merge_layout_excludes_descriptors, &layout_proof);
         if (why)
            return why;
      }
   }
   if (layout_proof_out)
      *layout_proof_out = layout_proof;
   if (att_available && !layout_proof) {
      if (descriptor_buffer_bound)
         return "descriptor buffer bound";
      if (descriptor_set_bound)
         return "descriptor set bound";
   }
   return NULL;
}

static inline const char *
hk_pass_merge_ordered_subset_refusal(
   enum agx_chip chip, const struct hk_pass_merge_pass_desc *prev,
   const struct hk_pass_merge_pass_desc *next, bool att_available,
   bool descriptor_set_bound, bool descriptor_buffer_bound,
   bool *layout_proof_out)
{
   return hk_pass_merge_ordered_subset_refusal_ex(
      chip, prev, next, NULL, att_available, descriptor_set_bound,
      descriptor_buffer_bound, layout_proof_out);
}

/* When Pass 1 had depth/stencil-only draws that kept tag writes enabled with
 * OPAQUE or PUNCH_THROUGH pass types, the ISP may skip the tile background
 * shader on covered pixels. Adding LOAD_OP_CLEAR colour attachments therefore
 * requires either emitting an ordered translucent fullscreen clear draw at the
 * Pass 1 -> Pass 2 boundary (on AGX3 when conditional rendering is inactive)
 * or refusing the colour-adding merge. */
static inline const char *
hk_pass_merge_color_add_boundary_clear(enum agx_chip chip,
                                       bool no_color_hsr_skips_bg,
                                       uint8_t added_color_clear_mask,
                                       bool conditional_active,
                                       bool *need_boundary_clear_out)
{
   *need_boundary_clear_out = false;
   if (!no_color_hsr_skips_bg || !added_color_clear_mask)
      return NULL;
   /* Only native AGX3 command streams (HAL200/HAL300) consume
    * gfx->effective_fragment_pass_type to force cmd->in_clear_attachments to
    * AGX_PASS_TYPE_TRANSLUCENT (flushing Pass 1 HSR tags before clearing). */
   if (!agx_chip_agx3_path(chip) || conditional_active)
      return "hsr bg clear skip";
   *need_boundary_clear_out = true;
   return NULL;
}

/* Effective epilog colour remap for tile slot `rt` in a (possibly subset)
 * render pass. Inactive resident slots map to -1 (unwritten, preserving tile
 * memory), except RT0 when epilog alpha-to-coverage needs location 0 alpha
 * (caller then sets colormask = 0 so tile memory is still preserved). */
static inline int
hk_pass_merge_effective_color_remap(int api_remap, bool active,
                                    bool epilog_a2c_needs_rt0, unsigned rt)
{
   if (active)
      return api_remap;
   if (rt == 0 && epilog_a2c_needs_rt0)
      return 0;
   return -1;
}
