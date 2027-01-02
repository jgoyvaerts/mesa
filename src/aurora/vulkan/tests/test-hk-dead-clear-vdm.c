/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * CPU-only unit tests for submit-time dead zero-draw clear VDM stripping:
 *  1. hk_sync_strip_dead_clear_vdms():
 *     - Leading VDM strip (vdm_map[1].index == 0) + pre_vdm unretired clamp
 *     - Middle & multi-VDM strip + transitive prior VDM/CDM dep propagation
 *     - ta_split / TA prefix collapse, m5_vertex_tps, recent_vdm_att zeroing
 *     - hk_sync_queue_undo_rollback() exact restore
 *     - Composition after hk_sync_strip_fused_copy_vdms() (sync->index == 0 skip)
 *  2. hk_queue_select_dead_clear_vdms():
 *     - Positive: single-RT color, multi-RT split across 2 consumers (FH6
 *       shape), cubemap face color + depth + stencil, post-consumer barrier in
 *       consumer CB, SPLIT_EMPTY_TILES fallback when prim_bound <= NO_OVERFLOW
 *     - Negative: pre-consumer barrier, STORE_OP_DONT_CARE, partial renderArea
 *       / area_x1 shrink, MSAA, intervening attachment touch, conditional
 *       render, timestamps/OQ/uts_cs/heap_slot, duplicate CB, uses_events,
 *       qcopy_had_untracked_host_xfer, wrote_unknown_gen, alias_gen bump,
 *       cover_draw, !clear_bindings_ready, non-att transfer use, intervening
 *       CDM compute_attachments overlap, missing SPLIT_EMPTY_TILES with high
 *       prim_bound, missing fragment_attachments, partially unconsumed multi-RT
 */
#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "aurora/genxml/agx_pack.h"
#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_device_aurora.h"
#include "hk_buffer.h"
#include "hk_cclear.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_drm_render_core.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_queue.h"
#include "hk_sync.h"
#include "util/u_math.h"

#define W 1920u
#define H 1080u

static void
init_dev(struct hk_device *dev, enum agx_chip chip, uint64_t features)
{
   memset(dev, 0, sizeof(*dev));
   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->dev.chip = chip;
   dev->dev.params.features = features;
   dev->dev.params.max_attachments = 16;
   dev->image_va_alias_gen = 5;
}

static void
init_mem(struct hk_device_memory *mem, struct agx_bo *bo, struct agx_va *va,
         uint64_t addr, uint64_t size)
{
   memset(mem, 0, sizeof(*mem));
   memset(bo, 0, sizeof(*bo));
   memset(va, 0, sizeof(*va));
   va->addr = addr;
   va->size_B = size;
   bo->va = va;
   bo->size = size;
   mem->vk.base.type = VK_OBJECT_TYPE_DEVICE_MEMORY;
   mem->bo = bo;
   simple_mtx_init(&mem->shader_reach.lock, mtx_plain);
}

static void
init_color_image(struct hk_image *img, struct hk_image_view *view,
                 struct hk_device_memory *mem, uint64_t bo_off, uint32_t w,
                 uint32_t h, uint32_t layers, uint32_t mips, bool compressed)
{
   memset(img, 0, sizeof(*img));
   memset(view, 0, sizeof(*view));
   const uint64_t layer_stride = UINT64_C(0x1000000);
   const uint64_t mip1_off = mips > 1 ? UINT64_C(0xc00000) : 0;
   const uint64_t meta_off = compressed ? layers * layer_stride : 0;
   const uint64_t meta_stride = compressed ? UINT64_C(0x40000) : 0;
   const uint64_t meta_mip1 = (compressed && mips > 1) ? UINT64_C(0x30000) : 0;

   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = VK_FORMAT_R32_UINT;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.extent = (VkExtent3D){w, h, 1};
   img->vk.mip_levels = mips;
   img->vk.array_layers = layers;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   img->plane_count = 1;
   img->va_bind_tracked = true;
   img->has_va_alias = 0;
   img->planes[0].mem = mem;
   img->planes[0].addr = mem->bo->va->addr + bo_off;
   img->planes[0].bo_offset_B = bo_off;
   img->planes[0].layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = layers,
      .levels = mips,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_R32_UINT,
      .tiling = AIL_TILING_TWIDDLED,
      .compressed = compressed,
      .layer_stride_B = layer_stride,
      .metadata_offset_B = meta_off,
      .compression_layer_stride_B = meta_stride,
      .level_offsets_B = {0, mips > 1 ? mip1_off : layer_stride, layer_stride},
      .level_offsets_compressed_B = {0, mips > 1 ? meta_mip1 : meta_stride,
                                     meta_stride},
      .size_B = compressed ? meta_off + layers * meta_stride
                           : layers * layer_stride,
   };

   view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view->vk.image = &img->vk;
   view->vk.format = VK_FORMAT_R32_UINT;
   view->vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   view->vk.extent = (VkExtent3D){w, h, 1};
   view->vk.base_mip_level = 0;
   view->vk.level_count = 1;
   view->vk.base_array_layer = 0;
   view->vk.layer_count = 1;
}

static void
init_ds_image(struct hk_image *img, struct hk_image_view *view,
              struct hk_device_memory *mem, uint64_t bo_off, uint32_t w,
              uint32_t h, uint32_t layers, uint32_t mips, bool compressed)
{
   memset(img, 0, sizeof(*img));
   memset(view, 0, sizeof(*view));
   const uint64_t z_stride = UINT64_C(0x1000000);
   const uint64_t z_meta_off = compressed ? layers * z_stride : 0;
   const uint64_t z_meta_stride = compressed ? UINT64_C(0x40000) : 0;
   const uint64_t z_size =
      compressed ? z_meta_off + layers * z_meta_stride : layers * z_stride;

   const uint64_t s_off = bo_off + z_size;
   const uint64_t s_stride = UINT64_C(0x400000);
   const uint64_t s_meta_off = compressed ? layers * s_stride : 0;
   const uint64_t s_meta_stride = compressed ? UINT64_C(0x10000) : 0;
   const uint64_t s_size =
      compressed ? s_meta_off + layers * s_meta_stride : layers * s_stride;

   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.extent = (VkExtent3D){w, h, 1};
   img->vk.mip_levels = mips;
   img->vk.array_layers = layers;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   img->plane_count = 2;
   img->va_bind_tracked = true;
   img->has_va_alias = 0;

   img->planes[0].mem = mem;
   img->planes[0].addr = mem->bo->va->addr + bo_off;
   img->planes[0].bo_offset_B = bo_off;
   img->planes[0].layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = layers,
      .levels = mips,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_Z32_FLOAT,
      .tiling = AIL_TILING_TWIDDLED,
      .compressed = compressed,
      .layer_stride_B = z_stride,
      .metadata_offset_B = z_meta_off,
      .compression_layer_stride_B = z_meta_stride,
      .level_offsets_B = {0, mips > 1 ? UINT64_C(0xc00000) : z_stride,
                          z_stride},
      .level_offsets_compressed_B = {0,
                                     (compressed && mips > 1)
                                        ? UINT64_C(0x30000)
                                        : z_meta_stride,
                                     z_meta_stride},
      .size_B = z_size,
   };

   img->planes[1].mem = mem;
   img->planes[1].addr = mem->bo->va->addr + s_off;
   img->planes[1].bo_offset_B = s_off;
   img->planes[1].layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = layers,
      .levels = mips,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_S8_UINT,
      .tiling = AIL_TILING_TWIDDLED,
      .compressed = compressed,
      .layer_stride_B = s_stride,
      .metadata_offset_B = s_meta_off,
      .compression_layer_stride_B = s_meta_stride,
      .level_offsets_B = {0, mips > 1 ? UINT64_C(0x300000) : s_stride,
                          s_stride},
      .level_offsets_compressed_B = {0,
                                     (compressed && mips > 1)
                                        ? UINT64_C(0xc000)
                                        : s_meta_stride,
                                     s_meta_stride},
      .size_B = s_size,
   };

   view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view->vk.image = &img->vk;
   view->vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   view->vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   view->vk.extent = (VkExtent3D){w, h, 1};
   view->vk.base_mip_level = 0;
   view->vk.level_count = 1;
   view->vk.base_array_layer = 0;
   view->vk.layer_count = 1;
}

static void
init_cmd(struct hk_cmd_buffer *cmd, struct hk_device *dev)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd->control_streams);
   hk_sync_reset(cmd);
   cmd->zclear.enabled = true;
}

static void
add_vdm_att(struct hk_cs *cs, uint64_t lo, uint64_t hi)
{
   if (hi <= lo)
      return;
   assert(cs->fragment_attachments.count < HK_DRM_MAX_FRAGMENT_ATTACHMENTS);
   cs->fragment_attachments.list[cs->fragment_attachments.count++] =
      (struct drm_asahi_attachment){
         .pointer = lo,
         .size = hi - lo,
         .flags = 0,
      };
}

static void
init_vdm_cs(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint32_t seq,
            uint16_t kind, uint32_t w, uint32_t h)
{
   memset(cs, 0, sizeof(*cs));
   cs->cmd = cmd;
   cs->type = HK_CS_VDM;
   cs->sync.seq = seq;
   cs->sync.kind = kind;
   cs->g17p_pass_begins = true;
   cs->g17p_pass_ends = true;
   cs->area_origin_zero = true;
   cs->area_x1 = w;
   cs->area_y1 = h;
   cs->cr.width = w;
   cs->cr.height = h;
   cs->cr.zls_width = w;
   cs->cr.zls_height = h;
   cs->cr.layers = 1;
   cs->cr.whole_attachments = true;
   cs->tib.nr_samples = 1;
   cs->fragment_attachments.complete = true;
   cs->att_only_expose_mark = cmd->cclear.att_only_expose_count;
   cs->att_only_expose_gen = cmd->cclear.att_only_expose_all_gen;
   cs->zclear_unknown_gen = cmd->zclear.wrote_unknown_gen;
   list_addtail(&cs->node, &cmd->control_streams);
   u_foreach_bit(k, kind)
      cmd->sync.last[k][HK_SYNC_VDM] = cs;
   cmd->sync.last_any[HK_SYNC_VDM] = cs;
}

static void
init_cdm_cs(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint32_t seq,
            uint16_t kind)
{
   memset(cs, 0, sizeof(*cs));
   cs->cmd = cmd;
   cs->type = HK_CS_CDM;
   cs->sync.seq = seq;
   cs->sync.kind = kind;
   cs->compute_attachments.complete = true;
   cs->att_only_expose_mark = cmd->cclear.att_only_expose_count;
   cs->att_only_expose_gen = cmd->cclear.att_only_expose_all_gen;
   cs->zclear_unknown_gen = cmd->zclear.wrote_unknown_gen;
   list_addtail(&cs->node, &cmd->control_streams);
   u_foreach_bit(k, kind)
      cmd->sync.last[k][HK_SYNC_CDM] = cs;
   cmd->sync.last_any[HK_SYNC_CDM] = cs;
}

static void
init_queue(struct hk_queue *queue, struct hk_device *dev)
{
   memset(queue, 0, sizeof(*queue));
   queue->vk.base.device = &dev->vk;
   queue->sync.exact_prior = true;
   queue->sync.stage_overlap = true;
}

static void
test_sync_strip_leading_and_pre_vdm_clamp(void)
{
   struct hk_device dev;
   init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);

   struct hk_queue queue;
   init_queue(&queue, &dev);
   struct hk_sync_queue *q = &queue.sync;

   /* Submit 1: 1 VDM with HK_SYNC_GFX | HK_SYNC_GFX_MEM (ordinal 1), NOT yet
    * retired (completed=0 -> retired_ord[VDM]=0). */
   struct hk_cmd_buffer cb_pre;
   struct hk_cs cs_pre;
   init_cmd(&cb_pre, &dev);
   init_vdm_cs(&cb_pre, &cs_pre, 1, HK_SYNC_GFX | HK_SYNC_GFX_MEM, W, H);
   cs_pre.stats.cmds = 1;
   struct hk_cmd_buffer *sub1[1] = {&cb_pre};
   struct hk_sync_resolved res1[1] = {0};
   assert(
      hk_sync_resolve_submit_ex(&queue, sub1, 1, false, false, 0, res1, NULL));
   assert(q->submitted[HK_SYNC_VDM] == 1);
   const unsigned gfx_k = util_logbase2(HK_SYNC_GFX);
   const unsigned mem_k = util_logbase2(HK_SYNC_GFX_MEM);
   assert(q->last_absolute[gfx_k][HK_SYNC_VDM] == 1);
   assert(q->last_absolute[mem_k][HK_SYNC_VDM] == 1);

   /* Submit 2: VDM 0 (dead clear, HK_SYNC_GFX | HK_SYNC_GFX_MEM, depends on
    * prior VDM 1) + VDM 1 (consumer, HK_SYNC_GFX only, depends on VDM 0).
    * Stripping VDM 0 must:
    *  - propagate prior VDM 1 to VDM 1 (consumer)
    *  - clamp q->last_absolute[GFX_MEM][VDM] back to pre_vdm (ordinal 1, NOT 0!)
    *  - allow exact rollback via hk_sync_queue_undo_rollback(). */
   struct hk_cmd_buffer cb;
   struct hk_cs vdm0, vdm1;
   init_cmd(&cb, &dev);
   init_vdm_cs(&cb, &vdm0, 1, HK_SYNC_GFX | HK_SYNC_GFX_MEM, W, H);
   vdm0.sync.dep[HK_SYNC_VDM].prior = HK_SYNC_GFX;
   vdm0.sync.dep_ta[HK_SYNC_VDM].prior = HK_SYNC_GFX;
   init_vdm_cs(&cb, &vdm1, 2, HK_SYNC_GFX, W, H);
   vdm1.stats.cmds = 2;
   vdm1.sync.dep[HK_SYNC_VDM].cut = &vdm0;
   vdm1.sync.dep_ta[HK_SYNC_VDM].cut = &vdm0;

   struct hk_sync_queue q_snapshot = *q;
   struct hk_sync_queue_undo undo = {0};
   hk_sync_queue_undo_begin(q, &undo);

   struct hk_sync_vdm_pre_state pre_vdm;
   hk_sync_capture_vdm_pre_state(q, &pre_vdm);
   const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
      q->submitted[HK_SYNC_VDM],
      q->submitted[HK_SYNC_CDM],
   };

   struct hk_cmd_buffer *sub2[1] = {&cb};
   struct hk_sync_resolved res2[2] = {0};
   assert(
      hk_sync_resolve_submit_ex(&queue, sub2, 1, false, false, 0, res2, NULL));
   assert(res2[0].index == 1 && res2[1].index == 2);
   assert(res2[0].prior[HK_SYNC_VDM] == 1 &&
          res2[0].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
   assert(res2[1].barrier[HK_SYNC_VDM] == 1 && res2[1].prior[HK_SYNC_VDM] == 0);

   uint32_t sq_vdm = 2;
   const bool strip[2] = {true, false};
   struct hk_sync_vdm_remap vdm_map[3];
   const unsigned removed = hk_sync_strip_dead_clear_vdms(
      q, sub2, 1, prior_base, &sq_vdm, res2, 2, strip, vdm_map, &pre_vdm);
   assert(removed == 1);
   assert(sq_vdm == 1);
   assert(q->submitted[HK_SYNC_VDM] == 2);
   assert(res2[0].index == 0);
   assert(res2[1].index == 1);
   /* Consumer inherits VDM 0's prior-submit VDM ordinal 1! */
   assert(res2[1].prior[HK_SYNC_VDM] == 1);
   assert(res2[1].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
   /* GFX updated to surviving VDM 1 (ordinal 2), GFX_MEM clamped to pre_vdm
    * ordinal 1 (NOT dropped to 0!). */
   assert(q->last_absolute[gfx_k][HK_SYNC_VDM] == 2);
   assert(q->last_absolute[mem_k][HK_SYNC_VDM] == 1);

   /* Rollback must restore q identically to before Submit 2. */
   hk_sync_queue_undo_rollback(q, &undo);
   assert(memcmp(q, &q_snapshot, sizeof(*q)) == 0);
}

static void
test_sync_strip_preserves_prior_submit_wait_across_cdm_and_tails(void)
{
   /* Regression test for stripping an independent leading dead-clear VDM when
    * an intervening CDM dispatch or in-submission barrier collapsed a wait on
    * an unretired prior-submit VDM (ordinal N = base_vdm) onto the dead clear.
    * Verify across M3 (G15S), M4 (G16G), A18 Pro (G17P), and M5 (G17S), plus
    * both unretired and retired prior submissions. */
   const enum agx_chip chips[] = {
      AGX_CHIP_G15S,
      AGX_CHIP_G16G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
   };
   const unsigned compute_k = util_logbase2(HK_SYNC_COMPUTE);
   const unsigned vtx_mem_k = util_logbase2(HK_SYNC_GFX_VTX_MEM);

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      for (unsigned retired = 0; retired < 2; ++retired) {
         struct hk_device dev;
         init_dev(&dev, chips[ci], DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);

         struct hk_queue queue;
         init_queue(&queue, &dev);
         struct hk_sync_queue *q = &queue.sync;
         q->compute_ta_barriers = true;

         /* Submission 1: render pass drawing texture T (VDM ordinal N = 1),
          * with NO barriers yet so all pre_vdm tails start at 0. */
         struct hk_cmd_buffer cb_pre;
         struct hk_cs cs_pre;
         init_cmd(&cb_pre, &dev);
         init_vdm_cs(&cb_pre, &cs_pre, 1, HK_SYNC_GFX | HK_SYNC_GFX_MEM, W, H);
         cs_pre.stats.cmds = 1;

         struct hk_cmd_buffer *sub1[1] = {&cb_pre};
         struct hk_sync_resolved res1[1] = {0};
         assert(hk_sync_resolve_submit_ex(&queue, sub1, 1, false, false, 0,
                                          res1, NULL));
         assert(q->submitted[HK_SYNC_VDM] == 1);
         assert(q->tail[compute_k][HK_SYNC_VDM] == 0);
         assert(q->tail_vtx_indirect[HK_SYNC_VDM] == 0);
         assert(q->tail_buf_mem_linear_img[HK_SYNC_VDM] == 0);
         assert(q->tail_cdm_vdm_ta == 0);

         if (retired)
            q->retired_ord[HK_SYNC_VDM] = 1;

         /* Submission 2:
          *  cb0:
          *   0: vdm_clear (dead clear on X, waits on NOTHING)
          *   1: cdm_indep (no VDM dep at all -> must stay barrier=NONE, prior=0)
          *   2: cdm_mid   (reads T from Sub 1 after barrier in Sub 2, collapsed
          *                 onto vdm_clear -> barrier[VDM]=1, prior[VDM]=0)
          *   3: cdm_ta    (TA-only VDM wait collapsed onto vdm_clear)
          *   + end-of-cb0 barriers populating in-submission tail[COMPUTE],
          *     tail_vtx_indirect, tail_buf_mem_linear_img, and tail_cdm_vdm_ta.
          *  cb1:
          *   4: vdm_cons  (consumer of X, waits on vdm_clear) */
         struct hk_cmd_buffer cb0, cb1;
         struct hk_cs vdm_clear, cdm_indep, cdm_mid, cdm_ta, vdm_cons;
         init_cmd(&cb0, &dev);
         init_vdm_cs(&cb0, &vdm_clear, 1, HK_SYNC_GFX, W, H);

         init_cdm_cs(&cb0, &cdm_indep, 2, HK_SYNC_COMPUTE);
         cdm_indep.stats.cmds = 1;

         init_cdm_cs(&cb0, &cdm_mid, 3, HK_SYNC_COMPUTE);
         cdm_mid.stats.cmds = 1;
         cdm_mid.sync.dep[HK_SYNC_VDM].cut = &vdm_clear;
         cdm_mid.sync.dep[HK_SYNC_VDM].prior = HK_SYNC_GFX;
         cdm_mid.sync.cdm_write_img_dims = HK_IMG_DIM_2D;

         init_cdm_cs(&cb0, &cdm_ta, 4, HK_SYNC_COMPUTE);
         cdm_ta.stats.cmds = 1;
         cdm_ta.sync.dep_cdm_vdm_ta.cut = &vdm_clear;
         cdm_ta.sync.dep_cdm_vdm_ta.prior = HK_SYNC_GFX;

         cb0.sync.req[compute_k][HK_SYNC_VDM].cut = &vdm_clear;
         cb0.sync.req[compute_k][HK_SYNC_VDM].prior = HK_SYNC_GFX;
         cb0.sync.req[vtx_mem_k][HK_SYNC_VDM].cut = &vdm_clear;
         cb0.sync.req[vtx_mem_k][HK_SYNC_VDM].prior = HK_SYNC_GFX;
         cb0.sync.buf_barrier_skipped_gfx_img = true;
         cb0.sync.req_vtx_indirect[HK_SYNC_VDM].cut = &vdm_clear;
         cb0.sync.req_vtx_indirect[HK_SYNC_VDM].prior = HK_SYNC_GFX;
         cb0.sync.req_cdm_vdm_ta.cut = &vdm_clear;
         cb0.sync.req_cdm_vdm_ta.prior = HK_SYNC_GFX;

         init_cmd(&cb1, &dev);
         init_vdm_cs(&cb1, &vdm_cons, 1, HK_SYNC_GFX, W, H);
         vdm_cons.stats.cmds = 2;
         vdm_cons.sync.dep[HK_SYNC_VDM].prior = HK_SYNC_GFX;
         vdm_cons.sync.dep_ta[HK_SYNC_VDM].prior = HK_SYNC_GFX;

         struct hk_sync_queue q_snapshot = *q;
         struct hk_sync_queue_undo undo = {0};
         hk_sync_queue_undo_begin(q, &undo);

         struct hk_sync_vdm_pre_state pre_vdm;
         hk_sync_capture_vdm_pre_state(q, &pre_vdm);
         const uint64_t prior_base[HK_SYNC_NUM_SQ] = {
            q->submitted[HK_SYNC_VDM],
            q->submitted[HK_SYNC_CDM],
         };

         struct hk_cmd_buffer *sub2[2] = {&cb0, &cb1};
         struct hk_sync_resolved res2[5] = {0};
         assert(hk_sync_resolve_submit_ex(&queue, sub2, 2, false, false, 0,
                                          res2, NULL));
         /* Before stripping: vdm_clear waits on nothing, cdm_mid and cdm_ta
          * collapsed onto vdm_clear (barrier=1), and all 4 tails hold 2. */
         assert(res2[0].index == 1 &&
                res2[0].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
                res2[0].prior[HK_SYNC_VDM] == 0);
         assert(res2[1].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
                res2[1].prior[HK_SYNC_VDM] == 0);
         assert(res2[2].barrier[HK_SYNC_VDM] == 1 &&
                res2[2].prior[HK_SYNC_VDM] == 0);
         assert(res2[3].ta_split &&
                res2[3].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
                res2[3].prior[HK_SYNC_VDM] == 0 &&
                res2[3].barrier_ta[HK_SYNC_VDM] == 1 &&
                res2[3].prior_ta[HK_SYNC_VDM] == 0);
         assert(q->tail[compute_k][HK_SYNC_VDM] == 2);
         assert(q->tail_vtx_indirect[HK_SYNC_VDM] == 2);
         assert(q->tail_buf_mem_linear_img[HK_SYNC_VDM] == 2);
         assert(q->tail_cdm_vdm_ta == 2);

         uint32_t sq_vdm = 2;
         const bool strip[5] = {true, false, false, false, false};
         struct hk_sync_vdm_remap vdm_map[3];
         const unsigned removed = hk_sync_strip_dead_clear_vdms(
            q, sub2, 2, prior_base, &sq_vdm, res2, 5, strip, vdm_map, &pre_vdm);
         assert(removed == 1 && sq_vdm == 1);
         assert(q->submitted[HK_SYNC_VDM] == 2);
         assert(res2[0].index == 0);
         assert(res2[4].index == 1);

         const uint64_t expect_older = retired ? 0 : 1;

         /* Independent CDM must stay unblocked (never raised to older). */
         assert(res2[1].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
                res2[1].prior[HK_SYNC_VDM] == 0);

         /* Intervening CDM must retain wait on prior-submit VDM N (1) when
          * unretired, and drop to 0 when N is already retired. */
         assert(res2[2].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
                res2[2].prior[HK_SYNC_VDM] == expect_older);

         /* TA-split CDM must retain TA-only wait on N while keeping FS wait 0. */
         assert(res2[3].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
                res2[3].prior[HK_SYNC_VDM] == 0);
         assert(res2[3].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE &&
                res2[3].prior_ta[HK_SYNC_VDM] == expect_older);
         assert(res2[3].ta_split == (expect_older > 0));

         /* In-submission queue tails must clamp to older (N when unretired). */
         assert(q->tail[compute_k][HK_SYNC_VDM] == expect_older);
         assert(q->tail_vtx_indirect[HK_SYNC_VDM] == expect_older);
         assert(q->tail_buf_mem_linear_img[HK_SYNC_VDM] == expect_older);
         assert(q->tail_cdm_vdm_ta == expect_older);

         /* Recent CDM records for cdm_mid and cdm_ta must remap vdm_wait to
          * older (never stale base_vdm + 1 and never 0 when unretired). */
         bool saw_cdm_mid = false, saw_cdm_ta = false;
         for (uint32_t k = 0; k < q->recent_cdm_count; ++k) {
            const struct hk_sync_cdm_rec *e = &q->recent_cdm[k];
            if (e->ordinal == res2[2].index) {
               assert(e->vdm_wait == expect_older);
               saw_cdm_mid = true;
            } else if (e->ordinal == res2[3].index) {
               assert(e->vdm_wait == expect_older);
               saw_cdm_ta = true;
            }
         }
         assert(saw_cdm_mid && saw_cdm_ta);

         /* Rollback must restore q byte-for-byte (including recent_cdm). */
         hk_sync_queue_undo_rollback(q, &undo);
         assert(memcmp(q, &q_snapshot, sizeof(*q)) == 0);
      }
   }
}

static void
test_sync_strip_transitive_cdm_ta_split_and_fused_compose(void)
{
   struct hk_device dev;
   init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);

   struct hk_queue queue;
   init_queue(&queue, &dev);
   struct hk_sync_queue *q = &queue.sync;

   /* Submit:
    *  0: VDM 0 (unrelated render, index=1)
    *  1: CDM 0 (compute shader, index=1)
    *  2: VDM 1 (dead clear, index=2, depends on VDM 0 + CDM 0)
    *  3: VDM 2 (fused producer, index=3)
    *  4: VDM 3 (fused copy, index=4, depends on VDM 2) -> stripped first!
    *  5: VDM 4 (consumer of dead clear, index=5, ta_split waiting on VDM 1,
    *            NO direct CDM dep!)
    *  6: CDM 1 (compute after consumer, index=2, depends on VDM 1 directly) */
   struct hk_cmd_buffer cb;
   struct hk_cs v0, c0, v1, v2, v3, v4, c1;
   init_cmd(&cb, &dev);
   init_vdm_cs(&cb, &v0, 1, HK_SYNC_GFX, W, H);
   v0.stats.cmds = 1;

   init_cdm_cs(&cb, &c0, 2, HK_SYNC_COMPUTE);
   c0.stats.cmds = 1;

   init_vdm_cs(&cb, &v1, 3, HK_SYNC_GFX, W, H);
   v1.sync.dep[HK_SYNC_VDM].cut = &v0;
   v1.sync.dep[HK_SYNC_CDM].cut = &c0;
   v1.sync.dep_ta[HK_SYNC_VDM].cut = &v0;
   v1.sync.dep_ta[HK_SYNC_CDM].cut = &c0;

   init_vdm_cs(&cb, &v2, 4, HK_SYNC_GFX, W, H);
   v2.stats.cmds = 1;

   init_vdm_cs(&cb, &v3, 5, HK_SYNC_GFX, W, H);
   v3.stats.cmds = 1;
   v3.sync.dep[HK_SYNC_VDM].cut = &v2;
   v3.sync.dep_ta[HK_SYNC_VDM].cut = &v2;

   init_vdm_cs(&cb, &v4, 6, HK_SYNC_GFX, W, H);
   v4.stats.cmds = 3;
   v4.sync.dep[HK_SYNC_VDM].cut = &v1;
   v4.sync.dep_ta[HK_SYNC_VDM].cut = &v0;

   init_cdm_cs(&cb, &c1, 7, HK_SYNC_COMPUTE);
   c1.stats.cmds = 1;
   c1.sync.dep[HK_SYNC_VDM].cut = &v1;

   /* Seed recent_vdm_att to verify stripped VDM 1 (ordinal 2) gets zeroed. */
   q->recent_vdm_att_next = 1;
   q->recent_vdm_att_count = 1;
   q->recent_vdm_att[0] = (struct hk_sync_vdm_att){
      .ordinal = 2,
      .att_bloom = 0xdeadbeefULL,
   };

   struct hk_sync_vdm_pre_state pre_vdm;
   hk_sync_capture_vdm_pre_state(q, &pre_vdm);
   const uint64_t prior_base[HK_SYNC_NUM_SQ] = {0, 0};

   struct hk_cmd_buffer *sub[1] = {&cb};
   struct hk_sync_resolved res[7] = {0};
   assert(
      hk_sync_resolve_submit_ex(&queue, sub, 1, false, false, 0, res, NULL));
   assert(res[0].index == 1 && res[2].index == 2 && res[3].index == 3 &&
          res[4].index == 4 && res[5].index == 5);
   assert(res[5].ta_split);
   assert(res[5].barrier[HK_SYNC_VDM] == 2 && res[5].prior[HK_SYNC_VDM] == 0);
   assert(res[5].barrier_ta[HK_SYNC_VDM] == 1 &&
          res[5].prior_ta[HK_SYNC_VDM] == 0);
   assert(res[5].barrier[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
          res[5].prior[HK_SYNC_CDM] == 0);

   /* First strip fused copy VDM 3 (stream index 4). */
   uint32_t sq_vdm = 5;
   const bool fused_strip[7] = {false, false, false, false, true, false, false};
   uint32_t fused_map[6] = {0};
   const unsigned rm_fused = hk_sync_strip_fused_copy_vdms(
      q, sub, 1, prior_base, &sq_vdm, res, 7, fused_strip, fused_map);
   assert(rm_fused == 1 && sq_vdm == 4);
   assert(res[4].index == 0);
   assert(res[5].index == 4);

   /* Now strip dead clear VDM 1 (stream index 2) composing cleanly after
    * fused_copy (which left res[4].index == 0). */
   const bool dc_strip[7] = {false, false, true, false, false, false, false};
   struct hk_sync_vdm_remap dc_map[5];
   const unsigned rm_dc = hk_sync_strip_dead_clear_vdms(
      q, sub, 1, prior_base, &sq_vdm, res, 7, dc_strip, dc_map, &pre_vdm);
   assert(rm_dc == 1 && sq_vdm == 3);
   assert(q->submitted[HK_SYNC_VDM] == 3);
   assert(res[0].index == 1);
   assert(res[2].index == 0);
   assert(res[3].index == 2);
   assert(res[4].index == 0);
   assert(res[5].index == 3);

   /* Consumer v4's fragment half inherited transitive CDM 0 dep from stripped
    * v1 and remapped its VDM barrier from v1(2) -> v0(1), while its TA half
    * only waited on v0(1) and does NOT inherit v1's CDM 0 dep (ta_split stays
    * true on the CDM axis so TA still overlaps c0!). */
   assert(res[5].barrier[HK_SYNC_VDM] == 1 && res[5].prior[HK_SYNC_VDM] == 0);
   assert(res[5].barrier[HK_SYNC_CDM] == 1 && res[5].prior[HK_SYNC_CDM] == 0);
   assert(res[5].barrier_ta[HK_SYNC_VDM] == 1 &&
          res[5].prior_ta[HK_SYNC_VDM] == 0);
   assert(res[5].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE &&
          res[5].prior_ta[HK_SYNC_CDM] == 0);
   assert(res[5].ta_split);

   /* CDM c1 depended on stripped v1 -> remapped to v0 (1) + inherited c0 (1). */
   assert(res[6].barrier[HK_SYNC_VDM] == 1 && res[6].prior[HK_SYNC_VDM] == 0);
   assert(res[6].barrier[HK_SYNC_CDM] == 1 && res[6].prior[HK_SYNC_CDM] == 0);

   /* recent_vdm_att entry for stripped VDM ordinal 2 was zeroed! */
   assert(q->recent_vdm_att[0].ordinal == 0 &&
          q->recent_vdm_att[0].att_bloom == 0);
}

union test_dead_clear_storage {
   struct hk_dead_clear_info dc;
   uint8_t raw[offsetof(struct hk_dead_clear_info, planes) +
               HK_DEAD_CLEAR_MAX_PLANES * sizeof(struct hk_dead_clear_plane)];
};

static struct hk_dead_clear_info *
make_dead_clear_info(union test_dead_clear_storage *storage,
                     const struct hk_cmd_buffer *cmd,
                     const struct hk_cs *cs,
                     const struct hk_dead_clear_plane *planes,
                     unsigned count)
{
   assert(count <= HK_DEAD_CLEAR_MAX_PLANES);
   memset(&storage->dc, 0, sizeof(storage->dc));
   storage->dc.plane_count = count;
   storage->dc.att_only_expose_mark = cs->att_only_expose_mark;
   storage->dc.att_only_expose_gen = cs->att_only_expose_gen;
   storage->dc.zclear_unknown_gen = cs->zclear_unknown_gen;
   memcpy(storage->dc.planes, planes, count * sizeof(planes[0]));
   (void)cmd;
   return &storage->dc;
}

static void
setup_consumer_cclear(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                      struct hk_cclear_pass *pass,
                      struct hk_bg_eot *programs, unsigned count,
                      struct hk_image_view *const *views,
                      const uint8_t *rts, uint32_t w, uint32_t h)
{
   VkRenderingAttachmentInfo atts[HK_MAX_RTS] = {0};
   uint8_t max_rt = 0;
   for (unsigned i = 0; i < count; ++i) {
      max_rt = MAX2(max_rt, rts[i] + 1);
      atts[rts[i]] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(views[i]),
         .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {w, h}},
      .layerCount = 1,
      .colorAttachmentCount = max_rt,
      .pColorAttachments = atts,
   };
   hk_cclear_begin_rendering(cmd, &ri);
   assert(cmd->cclear.pending_count == count);

   memset(pass, 0, sizeof(*pass));
   pass->base_usc = 0x1000;
   pass->count = count;
   for (unsigned i = 0; i < count; ++i) {
      pass->rt[i] = cmd->cclear.pending_rt[i];
      pass->layers[i] = cmd->cclear.pending[i];
      programs[i].usc = 0x2000 + i * 0x100;
   }
   if (count > 1)
      programs[count].usc = 0x3000;
   pass->programs = programs;
   pass->next = cmd->cclear.passes;
   cmd->cclear.passes = pass;
   cmd->cclear.pending_count = 0;

   cs->cr.bg.main.usc = 0x1000;
   cs->cclear = pass;
}

static void
test_select_multi_rt_split_consumers_and_post_barrier(void)
{
   /* Exact FH6 i=95 -> i=96 + i=100 shape:
    * CB0: coalesced clear VDM clearing RT0 + RT1 (both compressed).
    * CB1: consumer A renders RT0 (with post-consumer SHADER_READ_ONLY barrier
    *      on RT0 AFTER consumer A!) + unrelated compute dispatch.
    * CB2: consumer B renders RT1 (with post-consumer SHADER_READ_ONLY barrier
    *      on RT1 AFTER consumer B!). */
   struct hk_device dev;
   struct hk_device_memory mem;
   struct agx_bo bo;
   struct agx_va va;

   /* Verify both legacy drm/asahi (!has_frag_atts, att_bloom fallback) and
    * drm/aurora (has_frag_atts, fragment_attachments spans) on M5 Pro G17S. */
   for (unsigned use_v2 = 0; use_v2 < 2; ++use_v2) {
      init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
      struct agx_aurora_v2_state aurora_v2 = {
         .info.feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS,
      };
      if (use_v2)
         dev.dev.aurora_v2 = &aurora_v2;
      init_mem(&mem, &bo, &va, UINT64_C(0x100000000), UINT64_C(0x10000000));

      struct hk_image img0, img1;
      struct hk_image_view view0, view1;
      init_color_image(&img0, &view0, &mem, 0, W, H, 1, 1, true);
      init_color_image(&img1, &view1, &mem, UINT64_C(0x2000000), W, H, 1, 1,
                       true);

      const VkClearColorValue c0 = {.uint32 = {1, 2, 3, 4}};
      const VkClearColorValue c1 = {.uint32 = {5, 6, 7, 8}};

      struct hk_cmd_buffer cb0, cb1, cb2;
      struct hk_cs prod_cs, consA_cs, comp_cs, consB_cs;
      union test_dead_clear_storage dc_storage;
      struct hk_cclear_pass passA, passB;
      struct hk_bg_eot progsA[2], progsB[2];

      init_cmd(&cb0, &dev);
      init_vdm_cs(&cb0, &prod_cs, 1, HK_SYNC_GFX, W, H);
      prod_cs.sync.att_bloom =
         hk_image_att_bloom(&img0.vk) | hk_image_att_bloom(&img1.vk);
      struct hk_dead_clear_plane planes[2];
      assert(hk_dead_clear_plane_init_color(&dev, &img0, 0,
                                            PIPE_FORMAT_R32_UINT, &c0,
                                            dev.image_va_alias_gen, true,
                                            &planes[0]));
      assert(hk_dead_clear_plane_init_color(&dev, &img1, 0,
                                            PIPE_FORMAT_R32_UINT, &c1,
                                            dev.image_va_alias_gen, true,
                                            &planes[1]));
      add_vdm_att(&prod_cs, planes[0].lo, planes[0].hi);
      add_vdm_att(&prod_cs, planes[0].meta_lo, planes[0].meta_hi);
      add_vdm_att(&prod_cs, planes[1].lo, planes[1].hi);
      add_vdm_att(&prod_cs, planes[1].meta_lo, planes[1].meta_hi);
      prod_cs.dead_clear =
         make_dead_clear_info(&dc_storage, &cb0, &prod_cs, planes, 2);
      cb0.cclear.dead_clears = prod_cs.dead_clear;

      hk_cclear_fills_begin(&cb0);
      hk_cclear_note_clear_layer_ex(&cb0, &img0, 0, PIPE_FORMAT_R32_UINT, &c0,
                                    false, true, false, dev.image_va_alias_gen,
                                    true);
      hk_cclear_note_clear_layer_ex(&cb0, &img1, 0, PIPE_FORMAT_R32_UINT, &c1,
                                    false, true, false, dev.image_va_alias_gen,
                                    true);
      hk_cclear_fills_end(&cb0);

      /* CB1: consumer A overwrites RT0, then transitions RT0 to SHADER_READ_ONLY
       * and runs an unrelated compute dispatch. */
      init_cmd(&cb1, &dev);
      init_vdm_cs(&cb1, &consA_cs, 1, HK_SYNC_GFX, W, H);
      consA_cs.stats.cmds = 10;
      consA_cs.eot_stored_mask = 1;
      consA_cs.eot_full_stored_mask = 1;
      consA_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
      add_vdm_att(&consA_cs, planes[0].lo, planes[0].hi);
      add_vdm_att(&consA_cs, planes[0].meta_lo, planes[0].meta_hi);
      {
         struct hk_image_view *vs[1] = {&view0};
         const uint8_t rts[1] = {0};
         setup_consumer_cclear(&cb1, &consA_cs, &passA, progsA, 1, vs, rts, W,
                               H);
      }
      {
         VkImageMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image = hk_image_to_handle(&img0),
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .levelCount = 1,
               .layerCount = 1,
            },
         };
         VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb1, &dep);
      }
      hk_zclear_write_shader(&cb1);
      init_cdm_cs(&cb1, &comp_cs, 2, HK_SYNC_COMPUTE);
      comp_cs.stats.cmds = 1;

      /* CB2: consumer B overwrites RT1, then transitions RT1 to SHADER_READ_ONLY. */
      init_cmd(&cb2, &dev);
      init_vdm_cs(&cb2, &consB_cs, 1, HK_SYNC_GFX, W, H);
      consB_cs.stats.cmds = 12;
      consB_cs.eot_stored_mask = 1;
      consB_cs.eot_full_stored_mask = 1;
      consB_cs.sync.att_bloom = hk_image_att_bloom(&img1.vk);
      add_vdm_att(&consB_cs, planes[1].lo, planes[1].hi);
      add_vdm_att(&consB_cs, planes[1].meta_lo, planes[1].meta_hi);
      {
         struct hk_image_view *vs[1] = {&view1};
         const uint8_t rts[1] = {0};
         setup_consumer_cclear(&cb2, &consB_cs, &passB, progsB, 1, vs, rts, W,
                               H);
      }
      {
         VkImageMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image = hk_image_to_handle(&img1),
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .levelCount = 1,
               .layerCount = 1,
            },
         };
         VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb2, &dep);
      }

      struct vk_command_buffer *vk_cbs[3] = {&cb0.vk, &cb1.vk, &cb2.vk};
      hk_cclear_resolve(vk_cbs, 3, true);
      assert(passA.chosen != NULL && passB.chosen != NULL);

      struct vk_queue_submit sub = {
         .command_buffer_count = 3,
         .command_buffers = vk_cbs,
      };
      bool strip[4] = {0}, pet[4] = {0};
      unsigned n = hk_queue_select_dead_clear_vdms(
         &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 4, strip, pet);
      assert(n == 1);
      assert(strip[0] && !strip[1] && !strip[2] && !strip[3]);
      assert(!pet[0] && pet[1] && !pet[2] && pet[3]);

      /* Negative (n17): If CB2 is omitted (RT1 never consumed), neither producer
       * nor consumer A gets marked! */
      struct vk_queue_submit sub_partial = {
         .command_buffer_count = 2,
         .command_buffers = vk_cbs,
      };
      n = hk_queue_select_dead_clear_vdms(&dev, &sub_partial, NULL, true, 0,
                                          NULL, 0, NULL, NULL, 3, strip, pet);
      assert(n == 0);
      assert(!strip[0] && !pet[1]);
   }
}

static void
test_select_cubemap_color_depth_stencil(void)
{
   /* Cubemap face 2 (array_layers=6, mip_levels=2) clearing color + depth +
    * stencil in one VDM; consumer loads color via cclear, loads depth via
    * zclear, and directly clears stencil (s_load=0, s_store=1). */
   struct hk_device dev;
   init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
   struct hk_device_memory mem;
   struct agx_bo bo;
   struct agx_va va;
   init_mem(&mem, &bo, &va, UINT64_C(0x200000000), UINT64_C(0x20000000));

   struct hk_image cimg, dsimg;
   struct hk_image_view cview, dsview;
   init_color_image(&cimg, &cview, &mem, 0, 512, 512, 6, 2, true);
   init_ds_image(&dsimg, &dsview, &mem, UINT64_C(0x8000000), 512, 512, 6, 2,
                 true);
   cview.vk.base_array_layer = 2;
   dsview.vk.base_array_layer = 2;

   const VkClearColorValue cv = {.uint32 = {42, 0, 0, 1}};
   const VkClearDepthStencilValue dsv = {.depth = 1.0f, .stencil = 0x7f};

   struct hk_cmd_buffer cb0, cb1;
   struct hk_cs prod_cs, cons_cs;
   union test_dead_clear_storage dc_storage;
   struct hk_cclear_pass pass;
   struct hk_bg_eot progs[2];

   init_cmd(&cb0, &dev);
   init_vdm_cs(&cb0, &prod_cs, 1, HK_SYNC_GFX, 512, 512);
   prod_cs.sync.att_bloom =
      hk_image_att_bloom(&cimg.vk) | hk_image_att_bloom(&dsimg.vk);
   struct hk_dead_clear_plane planes[3];
   assert(hk_dead_clear_plane_init_color(&dev, &cimg, 2, PIPE_FORMAT_R32_UINT,
                                         &cv, dev.image_va_alias_gen, true,
                                         &planes[0]));
   assert(hk_dead_clear_plane_init_zs(&dev, &dsimg, VK_IMAGE_ASPECT_DEPTH_BIT,
                                      2, &dsv, dev.image_va_alias_gen, true,
                                      &planes[1]));
   assert(hk_dead_clear_plane_init_zs(&dev, &dsimg, VK_IMAGE_ASPECT_STENCIL_BIT,
                                      2, &dsv, dev.image_va_alias_gen, true,
                                      &planes[2]));
   for (unsigned p = 0; p < 3; ++p) {
      add_vdm_att(&prod_cs, planes[p].lo, planes[p].hi);
      add_vdm_att(&prod_cs, planes[p].meta_lo, planes[p].meta_hi);
   }
   prod_cs.dead_clear =
      make_dead_clear_info(&dc_storage, &cb0, &prod_cs, planes, 3);
   cb0.cclear.dead_clears = prod_cs.dead_clear;

   hk_cclear_fills_begin(&cb0);
   hk_cclear_note_clear_layer_ex(&cb0, &cimg, 2, PIPE_FORMAT_R32_UINT, &cv,
                                 false, true, false, dev.image_va_alias_gen,
                                 true);
   hk_zclear_note_clear_aspect_ex(&cb0, &dsimg,
                                  VK_IMAGE_ASPECT_DEPTH_BIT |
                                     VK_IMAGE_ASPECT_STENCIL_BIT,
                                  2, 1, &dsv, false, true, false,
                                  dev.image_va_alias_gen, true);
   hk_cclear_fills_end(&cb0);

   init_cmd(&cb1, &dev);
   init_vdm_cs(&cb1, &cons_cs, 1, HK_SYNC_GFX, 512, 512);
   cons_cs.stats.cmds = 5;
   cons_cs.eot_stored_mask = 1;
   cons_cs.eot_full_stored_mask = 1;
   cons_cs.sync.att_bloom =
      hk_image_att_bloom(&cimg.vk) | hk_image_att_bloom(&dsimg.vk);
   for (unsigned p = 0; p < 3; ++p) {
      add_vdm_att(&cons_cs, planes[p].lo, planes[p].hi);
      add_vdm_att(&cons_cs, planes[p].meta_lo, planes[p].meta_hi);
   }
   {
      struct hk_image_view *vs[1] = {&cview};
      const uint8_t rts[1] = {0};
      setup_consumer_cclear(&cb1, &cons_cs, &pass, progs, 1, vs, rts, 512, 512);
   }
   VkRenderingAttachmentInfo d_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&dsview),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingAttachmentInfo s_att = d_att;
   s_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
   VkRenderingInfo ds_ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {512, 512}},
      .layerCount = 1,
      .pDepthAttachment = &d_att,
      .pStencilAttachment = &s_att,
   };
   hk_zclear_begin_rendering(&cb1, &ds_ri);
   cons_cs.zclear = cb1.zclear.pending;
   cb1.zclear.has_passes = true;
   cb1.zclear.pending = (struct hk_zclear_pass){0};
   cb1.zclear.pass_depth--;

   cons_cs.cr.depth.buffer = planes[1].lo;
   cons_cs.cr.depth.meta = planes[1].meta_lo;
   cons_cs.cr.stencil.buffer = planes[2].lo;
   cons_cs.cr.stencil.meta = planes[2].meta_lo;
   agx_pack(&cons_cs.cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_load = true;
      cfg.z_store = true;
      cfg.s_load = false;
      cfg.s_store = true;
   }

   struct vk_command_buffer *vk_cbs[2] = {&cb0.vk, &cb1.vk};
   hk_cclear_resolve(vk_cbs, 2, true);
   hk_zclear_resolve(&dev, vk_cbs, 2, true);
   assert(pass.chosen != NULL);
   assert(hk_zclear_stream_starts_depth(&cons_cs));

   struct vk_queue_submit sub = {
      .command_buffer_count = 2,
      .command_buffers = vk_cbs,
   };
   bool strip[2] = {0}, pet[2] = {0};
   unsigned n = hk_queue_select_dead_clear_vdms(
      &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 2, strip, pet);
   assert(n == 1 && strip[0] && !strip[1] && !pet[0] && pet[1]);

   /* Without SPLIT_EMPTY_TILES: succeeds iff g17p_primitive_bound <=
    * HK_G17P_NO_OVERFLOW_PRIMITIVES. */
   dev.dev.params.features = 0;
   cons_cs.g17p_primitive_bound = HK_G17P_NO_OVERFLOW_PRIMITIVES;
   n = hk_queue_select_dead_clear_vdms(&dev, &sub, NULL, true, 0, NULL, 0, NULL,
                                       NULL, 2, strip, pet);
   assert(n == 1 && strip[0] && pet[1]);

   cons_cs.g17p_primitive_bound = HK_G17P_NO_OVERFLOW_PRIMITIVES + 1;
   n = hk_queue_select_dead_clear_vdms(&dev, &sub, NULL, true, 0, NULL, 0, NULL,
                                       NULL, 2, strip, pet);
   assert(n == 0);
}

static void
test_select_negative_hazards(void)
{
   struct hk_device dev;
   struct hk_device_memory mem;
   struct agx_bo bo;
   struct agx_va va;
   struct hk_image img0;
   struct hk_image_view view0;
   const VkClearColorValue cv = {.uint32 = {11, 22, 33, 44}};

   for (unsigned mode = 0; mode < 24; ++mode) {
      init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
      struct agx_aurora_v2_state aurora_v2 = {
         .info.feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS,
      };
      if (mode != 16 && mode != 22 && mode != 23)
         dev.dev.aurora_v2 = &aurora_v2;
      init_mem(&mem, &bo, &va, UINT64_C(0x300000000), UINT64_C(0x10000000));
      init_color_image(&img0, &view0, &mem, 0, W, H, 1, 1, true);
      const bool track = mode >= 19 && mode <= 22;
      if (track) {
         simple_mtx_init(&dev.image_va_binds_lock, mtx_plain);
         rb_tree_init(&mem.image_va_binds);
         rb_tree_init(&mem.buffer_va_binds);
         hk_sync_note_image_bind(&dev, &img0, &mem);
      }

      struct hk_cmd_buffer cb0, cb_mid, cb1;
      struct hk_cs prod_cs, mid_cs, cons_cs;
      union test_dead_clear_storage dc_storage;
      struct hk_cclear_pass pass;
      struct hk_bg_eot progs[2];

      init_cmd(&cb0, &dev);
      init_vdm_cs(&cb0, &prod_cs, 1, HK_SYNC_GFX, W, H);
      prod_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
      struct hk_dead_clear_plane plane;
      assert(hk_dead_clear_plane_init_color(&dev, &img0, 0,
                                            PIPE_FORMAT_R32_UINT, &cv,
                                            dev.image_va_alias_gen, true,
                                            &plane));
      add_vdm_att(&prod_cs, plane.lo, plane.hi);
      add_vdm_att(&prod_cs, plane.meta_lo, plane.meta_hi);
      prod_cs.dead_clear =
         make_dead_clear_info(&dc_storage, &cb0, &prod_cs, &plane, 1);
      cb0.cclear.dead_clears = prod_cs.dead_clear;

      hk_cclear_fills_begin(&cb0);
      hk_cclear_note_clear_layer_ex(&cb0, &img0, 0, PIPE_FORMAT_R32_UINT, &cv,
                                    false, true, false, dev.image_va_alias_gen,
                                    true);
      hk_cclear_fills_end(&cb0);

      bool use_mid = false;
      init_cmd(&cb_mid, &dev);

      init_cmd(&cb1, &dev);
      if (mode == 1) {
         /* Pre-consumer SHADER_READ_ONLY barrier on RT0 before consumer. */
         VkImageMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image = hk_image_to_handle(&img0),
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .levelCount = 1,
               .layerCount = 1,
            },
         };
         VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb1, &dep);
      } else if (mode == 14) {
         /* Non-attachment transfer use (copy/blit/resolve) before consumer. */
         hk_cclear_note_image_non_att_use(&cb1, &img0);
      }

      init_vdm_cs(&cb1, &cons_cs, 1, HK_SYNC_GFX, W, H);
      cons_cs.stats.cmds = 5;
      cons_cs.eot_stored_mask = 1;
      cons_cs.eot_full_stored_mask = 1;
      cons_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
      add_vdm_att(&cons_cs, plane.lo, plane.hi);
      add_vdm_att(&cons_cs, plane.meta_lo, plane.meta_hi);
      {
         struct hk_image_view *vs[1] = {&view0};
         const uint8_t rts[1] = {0};
         setup_consumer_cclear(&cb1, &cons_cs, &pass, progs, 1, vs, rts, W, H);
      }

      const struct hk_cs *uts_cs = NULL;
      bool bindings_ready = true;
      bool duplicate_cb = false;

      switch (mode) {
      case 0:
         /* Control: valid baseline MUST strip! */
         break;
      case 1:
         /* Pre-consumer barrier (already applied above). */
         break;
      case 2:
         /* Consumer has STORE_OP_DONT_CARE. */
         cons_cs.eot_full_stored_mask = 0;
         break;
      case 3:
         /* Consumer has partial renderArea via area_origin_zero = false. */
         cons_cs.area_origin_zero = false;
         break;
      case 4:
         /* Consumer has partial renderArea via area_x1 shrink. */
         cons_cs.area_x1 = W / 2;
         break;
      case 5:
         /* Consumer is MSAA. */
         cons_cs.tib.nr_samples = 4;
         break;
      case 6:
         /* Intervening VDM touches RT0 (e.g. read-only attachment load). */
         use_mid = true;
         init_vdm_cs(&cb_mid, &mid_cs, 1, HK_SYNC_GFX, W, H);
         mid_cs.stats.cmds = 1;
         mid_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
         add_vdm_att(&mid_cs, plane.lo, plane.hi);
         break;
      case 7:
         /* Consumer has conditional rendering. */
         cons_cs.has_conditional_render = true;
         break;
      case 8:
         /* Producer has end timestamp (ineligible). */
         prod_cs.timestamp.end.handle = 1;
         break;
      case 9:
         /* Producer is uts_cs. */
         uts_cs = &prod_cs;
         break;
      case 10:
         /* Unknown write recorded before consumer (zclear_unknown_gen bump
          * directly exercises selector cancellation even with pass.chosen). */
         cons_cs.zclear_unknown_gen = 1;
         break;
      case 11:
         /* image_va_alias_gen bumped before submit. */
         p_atomic_inc(&dev.image_va_alias_gen);
         break;
      case 12:
         /* Consumer has cover_draw override. */
         cons_cs.cover_draw.bg.usc = 0x9000;
         break;
      case 13:
         /* clear_bindings_ready == false. */
         bindings_ready = false;
         break;
      case 14:
         /* Non-att transfer use (already applied above). */
         break;
      case 15:
         /* Intervening CDM overlaps RT0 in compute_attachments. */
         use_mid = true;
         init_cdm_cs(&cb_mid, &mid_cs, 1, HK_SYNC_COMPUTE);
         mid_cs.compute_attachments.list[0] = (struct drm_asahi_attachment){
            .pointer = plane.lo,
            .size = plane.hi - plane.lo,
         };
         mid_cs.compute_attachments.count = 1;
         break;
      case 16:
         /* Legacy drm/asahi (!has_frag_atts) with unknown att_bloom (UINT64_MAX). */
         cons_cs.sync.att_bloom = UINT64_MAX;
         break;
      case 17:
         /* Duplicate CB pointer in submit. */
         duplicate_cb = true;
         break;
      case 18:
         /* drm/aurora (has_frag_atts) with incomplete fragment_attachments. */
         cons_cs.fragment_attachments.complete = false;
         break;
      case 19:
      case 20:
      case 21:
      case 22: {
         /* Destroying another binding advances image_va_alias_gen. An
          * unrelated destroy recovers via hk_dead_clear_binding_intact(),
          * while an overlap or buffer alias still rejects. On mode 22, exact
          * consumption ignores a stale alias att_bloom. */
         struct hk_image other;
         struct hk_image_view view;
         init_color_image(&other, &view, &mem, mode == 20 ? 0 : 0x4000000,
                          W, H, 1, 1, true);
         hk_sync_note_image_bind(&dev, &other, &mem);
         hk_sync_note_image_destroy(&dev, &other);
         assert(dev.image_va_alias_gen != plane.alias_gen);
         if (mode == 21)
            img0.has_buf_va_alias = 1;
         if (mode == 22) {
            cb1.sync.used_alias_att_bloom = true;
            cb1.sync.alias_att_bloom_gen = plane.alias_gen;
         }
         break;
      }
      case 23:
         /* No exact match in an intervening render with a stale bloom. */
         use_mid = true;
         init_vdm_cs(&cb_mid, &mid_cs, 1, HK_SYNC_GFX, W, H);
         cb_mid.sync.used_alias_att_bloom = true;
         cb_mid.sync.alias_att_bloom_gen = plane.alias_gen - 1;
         break;
      }

      struct vk_command_buffer *vk_cbs[3];
      unsigned cb_count = 0;
      unsigned stream_count = 0;
      vk_cbs[cb_count++] = &cb0.vk;
      stream_count++;
      if (use_mid) {
         vk_cbs[cb_count++] = &cb_mid.vk;
         stream_count++;
      }
      vk_cbs[cb_count++] = &cb1.vk;
      stream_count++;
      if (duplicate_cb) {
         vk_cbs[cb_count++] = &cb1.vk;
         stream_count++;
      }

      hk_cclear_resolve(vk_cbs, cb_count, bindings_ready);
      struct vk_queue_submit sub = {
         .command_buffer_count = cb_count,
         .command_buffers = vk_cbs,
      };
      bool strip[4] = {0}, pet[4] = {0};
      const unsigned n = hk_queue_select_dead_clear_vdms(
         &dev, &sub, uts_cs, bindings_ready, 0, NULL, 0, NULL, NULL,
         stream_count, strip, pet);
      if (mode == 0 || mode == 19 || mode == 22) {
         assert(n == 1 && strip[0] && pet[1]);
      } else {
         assert(n == 0);
         for (unsigned s = 0; s < stream_count; ++s)
            assert(!strip[s] && !pet[s]);
      }
      if (track) {
         hk_sync_note_image_destroy(&dev, &img0);
         simple_mtx_destroy(&dev.image_va_binds_lock);
      }
   }

   /* Also verify uses_events and qcopy_had_untracked_host_xfer cancel active
    * candidates across CBs. */
   for (unsigned flag = 0; flag < 2; ++flag) {
      init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
      init_mem(&mem, &bo, &va, UINT64_C(0x300000000), UINT64_C(0x10000000));
      init_color_image(&img0, &view0, &mem, 0, W, H, 1, 1, true);

      struct hk_cmd_buffer cb0, cb_ev, cb1;
      struct hk_cs prod_cs, cons_cs;
      union test_dead_clear_storage dc_storage;
      struct hk_cclear_pass pass;
      struct hk_bg_eot progs[2];

      init_cmd(&cb0, &dev);
      init_vdm_cs(&cb0, &prod_cs, 1, HK_SYNC_GFX, W, H);
      prod_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
      struct hk_dead_clear_plane plane;
      assert(hk_dead_clear_plane_init_color(&dev, &img0, 0,
                                            PIPE_FORMAT_R32_UINT, &cv,
                                            dev.image_va_alias_gen, true,
                                            &plane));
      add_vdm_att(&prod_cs, plane.lo, plane.hi);
      add_vdm_att(&prod_cs, plane.meta_lo, plane.meta_hi);
      prod_cs.dead_clear =
         make_dead_clear_info(&dc_storage, &cb0, &prod_cs, &plane, 1);
      cb0.cclear.dead_clears = prod_cs.dead_clear;

      hk_cclear_fills_begin(&cb0);
      hk_cclear_note_clear_layer_ex(&cb0, &img0, 0, PIPE_FORMAT_R32_UINT, &cv,
                                    false, true, false, dev.image_va_alias_gen,
                                    true);
      hk_cclear_fills_end(&cb0);

      init_cmd(&cb_ev, &dev);
      if (flag == 0)
         cb_ev.state.uses_events = true;
      else
         cb_ev.qcopy_had_untracked_host_xfer = true;

      init_cmd(&cb1, &dev);
      init_vdm_cs(&cb1, &cons_cs, 1, HK_SYNC_GFX, W, H);
      cons_cs.stats.cmds = 5;
      cons_cs.eot_stored_mask = 1;
      cons_cs.eot_full_stored_mask = 1;
      cons_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
      add_vdm_att(&cons_cs, plane.lo, plane.hi);
      add_vdm_att(&cons_cs, plane.meta_lo, plane.meta_hi);
      {
         struct hk_image_view *vs[1] = {&view0};
         const uint8_t rts[1] = {0};
         setup_consumer_cclear(&cb1, &cons_cs, &pass, progs, 1, vs, rts, W, H);
      }

      struct vk_command_buffer *vk_cbs[3] = {&cb0.vk, &cb_ev.vk, &cb1.vk};
      hk_cclear_resolve(vk_cbs, 3, true);
      struct vk_queue_submit sub = {
         .command_buffer_count = 3,
         .command_buffers = vk_cbs,
      };
      bool strip[2] = {0}, pet[2] = {0};
      const unsigned n = hk_queue_select_dead_clear_vdms(
         &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 2, strip, pet);
      assert(n == 0 && !strip[0] && !pet[1]);
   }
}

static void
test_select_z16_rounding_and_subrect_z_elided(void)
{
   /* 1. Z16_UNORM dead-clear plane uses hk_pack_z16_unorm() (0.3f -> 0x4ccd,
    * matching hk_zclear_note_clear_aspect_ex() and hardware rasterization) so
    * zclear consumer matches and strips cleanly.
    * 2. A sub-rect depth-cover consumer whose z_load was elided relying on
    * !PROCESS_EMPTY_TILES (cs->subrect_z_elided) must NOT match as a full
    * overwrite, must NOT strip the earlier dead clear VDM, and must NOT get
    * PROCESS_EMPTY_TILES forced on it. */
   struct hk_device dev;
   init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
   struct hk_device_memory mem;
   struct agx_bo bo;
   struct agx_va va;
   init_mem(&mem, &bo, &va, UINT64_C(0x400000000), UINT64_C(0x10000000));

   const uint32_t w = 512, h = 512;
   struct hk_image zimg = {0};
   struct hk_image_view zview = {0};
   zimg.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   zimg.vk.image_type = VK_IMAGE_TYPE_2D;
   zimg.vk.format = VK_FORMAT_D16_UNORM;
   zimg.vk.extent = (VkExtent3D){w, h, 1};
   zimg.vk.mip_levels = 1;
   zimg.vk.array_layers = 1;
   zimg.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   zimg.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
   zimg.plane_count = 1;
   zimg.va_bind_tracked = true;
   zimg.has_va_alias = 0;
   zimg.planes[0].mem = &mem;
   zimg.planes[0].addr = mem.bo->va->addr;
   zimg.planes[0].layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_Z16_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .compressed = true,
      .layer_stride_B = UINT64_C(0x100000),
      .metadata_offset_B = UINT64_C(0x100000),
      .compression_layer_stride_B = UINT64_C(0x10000),
      .size_B = UINT64_C(0x110000),
   };
   zview.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   zview.vk.image = &zimg.vk;
   zview.vk.format = VK_FORMAT_D16_UNORM;
   zview.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   zview.vk.extent = (VkExtent3D){w, h, 1};
   zview.vk.base_mip_level = 0;
   zview.vk.level_count = 1;
   zview.vk.base_array_layer = 0;
   zview.vk.layer_count = 1;

   const VkClearDepthStencilValue dsv = {.depth = 0.3f, .stencil = 0};
   struct hk_dead_clear_plane plane;
   assert(hk_dead_clear_plane_init_zs(&dev, &zimg, VK_IMAGE_ASPECT_DEPTH_BIT, 0,
                                      &dsv, dev.image_va_alias_gen, true,
                                      &plane));
   assert(plane.value.zs_word == 0x4ccdu);

   struct hk_cmd_buffer cb0, cb1;
   struct hk_cs prod_cs, cons_cs;
   union test_dead_clear_storage dc_storage;

   init_cmd(&cb0, &dev);
   init_vdm_cs(&cb0, &prod_cs, 1, HK_SYNC_GFX, w, h);
   prod_cs.sync.att_bloom = hk_image_att_bloom(&zimg.vk);
   add_vdm_att(&prod_cs, plane.lo, plane.hi);
   add_vdm_att(&prod_cs, plane.meta_lo, plane.meta_hi);
   prod_cs.dead_clear =
      make_dead_clear_info(&dc_storage, &cb0, &prod_cs, &plane, 1);
   cb0.cclear.dead_clears = prod_cs.dead_clear;

   hk_cclear_fills_begin(&cb0);
   hk_zclear_note_clear_aspect_ex(&cb0, &zimg, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
                                  &dsv, false, true, false,
                                  dev.image_va_alias_gen, true);
   hk_cclear_fills_end(&cb0);

   init_cmd(&cb1, &dev);
   init_vdm_cs(&cb1, &cons_cs, 1, HK_SYNC_GFX, w, h);
   cons_cs.stats.cmds = 1;
   cons_cs.sync.att_bloom = hk_image_att_bloom(&zimg.vk);
   add_vdm_att(&cons_cs, plane.lo, plane.hi);
   add_vdm_att(&cons_cs, plane.meta_lo, plane.meta_hi);
   VkRenderingAttachmentInfo d_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(&zview),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   VkRenderingInfo ds_ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {w, h}},
      .layerCount = 1,
      .pDepthAttachment = &d_att,
   };
   hk_zclear_begin_rendering(&cb1, &ds_ri);
   cons_cs.zclear = cb1.zclear.pending;
   cb1.zclear.has_passes = true;
   cb1.zclear.pending = (struct hk_zclear_pass){0};
   cb1.zclear.pass_depth--;

   cons_cs.cr.depth.buffer = plane.lo;
   cons_cs.cr.depth.meta =
      zimg.planes[0].addr + zimg.planes[0].layout.metadata_offset_B;
   agx_pack(&cons_cs.cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_load = true;
      cfg.z_store = true;
   }

   struct vk_command_buffer *vk_cbs[2] = {&cb0.vk, &cb1.vk};
   hk_zclear_resolve(&dev, vk_cbs, 2, true);
   assert(hk_zclear_stream_starts_depth(&cons_cs));
   assert(cons_cs.zclear.depth.value == 0x4ccdu);

   struct vk_queue_submit sub = {
      .command_buffer_count = 2,
      .command_buffers = vk_cbs,
   };
   bool strip[2] = {0}, pet[2] = {0};
   unsigned n = hk_queue_select_dead_clear_vdms(
      &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 2, strip, pet);
   assert(n == 1 && strip[0] && !strip[1] && !pet[0] && pet[1]);

   /* Now simulate sub-rect depth cover elision (z_load=false, z_store=true,
    * zclear.depth.use=NONE, subrect_z_elided=true): must NOT strip or set PET. */
   cons_cs.zclear.depth.use = HK_ZCLEAR_USE_NONE;
   cons_cs.subrect_z_elided = true;
   agx_pack(&cons_cs.cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_load = false;
      cfg.z_store = true;
   }
   n = hk_queue_select_dead_clear_vdms(&dev, &sub, NULL, true, 0, NULL, 0, NULL,
                                       NULL, 2, strip, pet);
   assert(n == 0 && !strip[0] && !pet[1]);

   /* Without subrect_z_elided, z_load=false + z_store=true is a full overwrite
    * and strips cleanly. */
   cons_cs.subrect_z_elided = false;
   n = hk_queue_select_dead_clear_vdms(&dev, &sub, NULL, true, 0, NULL, 0, NULL,
                                       NULL, 2, strip, pet);
   assert(n == 1 && strip[0] && !strip[1] && !pet[0] && pet[1]);
}

static void
test_select_normal_cdm_incomplete_and_exposure_filters(void)
{
   /* Verify normal CDM dead-clear VDM preservation, exposure filters, and
    * soundness guards across both M5 (has_comp_atts=true) and AGX2
    * (has_comp_atts=false):
    *  (a) Normal CDM stream with compute_attachments.complete == false (as set
    *      by hk_cs_create_at()) preserves dead-clear stripping.
    *  (b) Intervening CDM with complete == false AND an overlapping
    *      compute_attachments span STILL cancels.
    *  (c) Intervening sparse-image barrier, sparse non-att transfer, >64 real
    *      va_bind_checked / BDA / sparse buffer barriers, and non-attachment
    *      texture barriers do NOT spuriously cancel dead-clear stripping.
    *  (d) Intervening fs2cs-style hk_cclear_note_image_non_att_use() cancels
    *      only for matching images (not disjoint ones) on both M5 and AGX2.
    *  (e) Open pre_gfx hk_cclear_note_va_non_att_use() ahead of an open
    *      consumer VDM cancels on overlap and preserves on disjoint VA.
    *  (f) Open pre_gfx hk_zclear_write_all() ahead of an open consumer VDM
    *      cancels even when the consumer uses LOAD_OP_CLEAR overwrite. */
   const enum agx_chip chips[2] = {AGX_CHIP_G17S, AGX_CHIP_G14X};
   const VkClearColorValue cv = {.uint32 = {1, 2, 3, 4}};

   for (unsigned ci = 0; ci < 2; ++ci) {
      struct hk_device dev;
      init_dev(&dev, chips[ci], DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
      simple_mtx_init(&dev.image_va_binds_lock, mtx_plain);
      struct agx_aurora_v2_state aurora_v2 = {
         .info.feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS,
      };
      dev.dev.aurora_v2 = &aurora_v2;

      struct hk_device_memory mem;
      struct agx_bo bo;
      struct agx_va va;
      init_mem(&mem, &bo, &va, UINT64_C(0x500000000), UINT64_C(0x20000000));
      rb_tree_init(&mem.image_va_binds);
      rb_tree_init(&mem.buffer_va_binds);

      struct hk_image img0, img_other, img_tex, img_sparse;
      struct hk_image_view view0, view_other, view_tex, view_sparse;
      init_color_image(&img0, &view0, &mem, 0, W, H, 1, 1, true);
      img0.vk.usage =
         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
      hk_sync_note_image_bind(&dev, &img0, &mem);

      init_color_image(&img_other, &view_other, &mem, UINT64_C(0x4000000), W, H,
                       1, 1, true);
      img_other.vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      hk_sync_note_image_bind(&dev, &img_other, &mem);

      init_color_image(&img_tex, &view_tex, &mem, UINT64_C(0x8000000), W, H, 1,
                       1, false);
      img_tex.vk.usage =
         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      hk_sync_note_image_bind(&dev, &img_tex, &mem);

      init_color_image(&img_sparse, &view_sparse, &mem, UINT64_C(0xc000000), W,
                       H, 1, 1, false);
      img_sparse.vk.create_flags =
         VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
         VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
      img_sparse.planes[0].addr = 0;

      /* (a)-(d): 0=normal incomplete CDM (strip), 1=overlapping incomplete CDM
       * (cancel), 2=sparse/buffer/non-att barriers + incomplete CDM (strip),
       * 3=disjoint fs2cs non-att use (strip), 4=matching fs2cs non-att use
       * (cancel). */
      for (unsigned mode = 0; mode < 5; ++mode) {
         struct hk_cmd_buffer cb0, cb_mid, cb1;
         struct hk_cs prod_cs, mid_cs, cons_cs;
         union test_dead_clear_storage dc_storage;
         struct hk_cclear_pass pass;
         struct hk_bg_eot progs[2];

         init_cmd(&cb0, &dev);
         init_vdm_cs(&cb0, &prod_cs, 1, HK_SYNC_GFX, W, H);
         prod_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
         struct hk_dead_clear_plane plane;
         assert(hk_dead_clear_plane_init_color(&dev, &img0, 0,
                                               PIPE_FORMAT_R32_UINT, &cv,
                                               dev.image_va_alias_gen, true,
                                               &plane));
         add_vdm_att(&prod_cs, plane.lo, plane.hi);
         add_vdm_att(&prod_cs, plane.meta_lo, plane.meta_hi);
         prod_cs.dead_clear =
            make_dead_clear_info(&dc_storage, &cb0, &prod_cs, &plane, 1);
         cb0.cclear.dead_clears = prod_cs.dead_clear;

         hk_cclear_fills_begin(&cb0);
         hk_cclear_note_clear_layer_ex(&cb0, &img0, 0, PIPE_FORMAT_R32_UINT,
                                       &cv, false, true, false,
                                       dev.image_va_alias_gen, true);
         hk_cclear_fills_end(&cb0);

         init_cmd(&cb_mid, &dev);
         if (mode == 2) {
            /* Sparse image barrier + sparse non-att transfer. */
            const VkImageMemoryBarrier2 sp_bar = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               .image = hk_image_to_handle(&img_sparse),
               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            const VkImageMemoryBarrier2 tex_bar = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
               .image = hk_image_to_handle(&img_tex),
               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            const VkImageMemoryBarrier2 img_bars[2] = {sp_bar, tex_bar};
            const VkDependencyInfo img_dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 2,
               .pImageMemoryBarriers = img_bars,
            };
            hk_cclear_note_barrier(&cb_mid, &img_dep);
            hk_cclear_note_image_non_att_use(&cb_mid, &img_sparse);
            hk_cclear_note_image_non_att_use(&cb_mid, &img_tex);

            /* Sparse buffer + 80 va_bind_checked disjoint buffers (would
             * previously overflow HK_CCLEAR_EXPOSE_RANGES or trip buf->va). */
            struct hk_buffer sp_buf = {
               .vk = {
                  .base.type = VK_OBJECT_TYPE_BUFFER,
                  .create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
                  .size = 4096,
               },
            };
            struct hk_buffer checked_buf = {
               .vk = {
                  .base.type = VK_OBJECT_TYPE_BUFFER,
                  .device_address = va.addr + UINT64_C(0x10000000),
                  .size = 4096,
               },
               .va_bind_checked = true,
            };
            const VkBufferMemoryBarrier2 sp_bbar = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
               .buffer = hk_buffer_to_handle(&sp_buf),
               .offset = 0,
               .size = VK_WHOLE_SIZE,
            };
            const VkBufferMemoryBarrier2 chk_bbar = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
               .buffer = hk_buffer_to_handle(&checked_buf),
               .offset = 0,
               .size = VK_WHOLE_SIZE,
            };
            const VkDependencyInfo sp_bdep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .bufferMemoryBarrierCount = 1,
               .pBufferMemoryBarriers = &sp_bbar,
            };
            const VkDependencyInfo chk_bdep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .bufferMemoryBarrierCount = 1,
               .pBufferMemoryBarriers = &chk_bbar,
            };
            hk_cclear_note_barrier(&cb_mid, &sp_bdep);
            for (unsigned k = 0; k < 80; ++k)
               hk_cclear_note_barrier(&cb_mid, &chk_bdep);
            assert(cb_mid.cclear.att_only_expose_all_gen == 0);
            assert(cb_mid.cclear.att_only_expose_count == 0);
            assert(!cb_mid.cclear.expose_all);
         } else if (mode == 3) {
            hk_cclear_note_image_non_att_use(&cb_mid, &img_other);
         } else if (mode == 4) {
            hk_cclear_note_image_non_att_use(&cb_mid, &img0);
         }

         init_cdm_cs(&cb_mid, &mid_cs, 1, HK_SYNC_COMPUTE);
         /* Match real hk_cs_create_at() state: complete == false! */
         mid_cs.compute_attachments.complete = false;
         mid_cs.stats.cmds = 2;
         hk_zclear_write_shader(&cb_mid);
         if (mode == 1) {
            mid_cs.compute_attachments.list[0] = (struct drm_asahi_attachment){
               .pointer = plane.lo,
               .size = plane.hi - plane.lo,
            };
            mid_cs.compute_attachments.count = 1;
         }

         init_cmd(&cb1, &dev);
         init_vdm_cs(&cb1, &cons_cs, 1, HK_SYNC_GFX, W, H);
         cons_cs.stats.cmds = 5;
         cons_cs.eot_stored_mask = 1;
         cons_cs.eot_full_stored_mask = 1;
         cons_cs.sync.att_bloom = hk_image_att_bloom(&img0.vk);
         add_vdm_att(&cons_cs, plane.lo, plane.hi);
         add_vdm_att(&cons_cs, plane.meta_lo, plane.meta_hi);
         {
            struct hk_image_view *vs[1] = {&view0};
            const uint8_t rts[1] = {0};
            setup_consumer_cclear(&cb1, &cons_cs, &pass, progs, 1, vs, rts, W,
                                  H);
         }

         struct vk_command_buffer *vk_cbs[3] = {&cb0.vk, &cb_mid.vk, &cb1.vk};
         hk_cclear_resolve(vk_cbs, 3, true);
         struct vk_queue_submit sub = {
            .command_buffer_count = 3,
            .command_buffers = vk_cbs,
         };
         bool strip[3] = {0}, pet[3] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 3, strip, pet);
         const bool expect_strip = (mode == 0 || mode == 2 || mode == 3);
         if (expect_strip) {
            assert(n == 1 && strip[0] && !strip[1] && !strip[2] && pet[2]);
         } else {
            assert(n == 0 && !strip[0] && !pet[2]);
         }
      }

      /* (e) & (f): Open pre_gfx placed directly before an already-open
       * depth-overwrite (LOAD_OP_CLEAR: !z_load && z_store) consumer VDM in
       * the same CB:
       *  - mode 0: hk_cclear_note_va_non_att_use() on disjoint VA -> strip
       *  - mode 1: hk_cclear_note_va_non_att_use() on depth VA -> cancel
       *  - mode 2: hk_zclear_write_all(PRE_GFX) after pre_gfx/cons_cs were
       *            created -> cancel (even with full-overwrite LOAD_OP_CLEAR) */
      struct hk_image dsimg;
      struct hk_image_view dsview;
      init_ds_image(&dsimg, &dsview, &mem, UINT64_C(0x14000000), W, H, 1, 1,
                    true);
      dsimg.vk.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
      hk_sync_note_image_bind(&dev, &dsimg, &mem);
      const VkClearDepthStencilValue dsv = {.depth = 1.0f, .stencil = 0};

      for (unsigned mode = 0; mode < 3; ++mode) {
         struct hk_cmd_buffer cb;
         struct hk_cs prod_cs, pre_cs, cons_cs;
         union test_dead_clear_storage dc_storage;

         init_cmd(&cb, &dev);
         init_vdm_cs(&cb, &prod_cs, 1, HK_SYNC_GFX, W, H);
         prod_cs.sync.att_bloom = hk_image_att_bloom(&dsimg.vk);
         struct hk_dead_clear_plane plane;
         assert(hk_dead_clear_plane_init_zs(&dev, &dsimg,
                                            VK_IMAGE_ASPECT_DEPTH_BIT, 0, &dsv,
                                            dev.image_va_alias_gen, true,
                                            &plane));
         add_vdm_att(&prod_cs, plane.lo, plane.hi);
         add_vdm_att(&prod_cs, plane.meta_lo, plane.meta_hi);
         prod_cs.dead_clear =
            make_dead_clear_info(&dc_storage, &cb, &prod_cs, &plane, 1);
         cb.cclear.dead_clears = prod_cs.dead_clear;

         /* Consumer VDM opens first (full-overwrite LOAD_OP_CLEAR: !z_load). */
         init_vdm_cs(&cb, &cons_cs, 2, HK_SYNC_GFX, W, H);
         cons_cs.stats.cmds = 3;
         cons_cs.sync.att_bloom = hk_image_att_bloom(&dsimg.vk);
         add_vdm_att(&cons_cs, plane.lo, plane.hi);
         add_vdm_att(&cons_cs, plane.meta_lo, plane.meta_hi);
         cons_cs.cr.depth.buffer = plane.lo;
         cons_cs.cr.depth.meta =
            dsimg.planes[0].addr + dsimg.planes[0].layout.metadata_offset_B;
         agx_pack(&cons_cs.cr.zls_control, ZLS_CONTROL, cfg) {
            cfg.z_load = false;
            cfg.z_store = true;
         }
         cb.current_cs.gfx = &cons_cs;

         /* pre_gfx is inserted right ahead of cons_cs before the touch runs. */
         memset(&pre_cs, 0, sizeof(pre_cs));
         pre_cs.cmd = &cb;
         pre_cs.type = HK_CS_CDM;
         pre_cs.sync.seq = 3;
         pre_cs.sync.kind = HK_SYNC_COMPUTE;
         pre_cs.compute_attachments.complete = false;
         pre_cs.att_only_expose_mark = cb.cclear.att_only_expose_count;
         pre_cs.att_only_expose_gen = cb.cclear.att_only_expose_all_gen;
         pre_cs.zclear_unknown_gen = cb.zclear.wrote_unknown_gen;
         list_addtail(&pre_cs.node, &cons_cs.node);
         cb.current_cs.pre_gfx = &pre_cs;

         if (mode == 0) {
            hk_cclear_note_va_non_att_use(&cb, &pre_cs,
                                          img_other.planes[0].addr,
                                          img_other.planes[0].addr +
                                             img_other.planes[0].layout.size_B);
         } else if (mode == 1) {
            hk_cclear_note_va_non_att_use(&cb, &pre_cs, plane.lo, plane.hi);
         } else {
            hk_zclear_write_all(&cb, HK_ZCLEAR_STAT_ALL_PRE_GFX);
         }

         cb.current_cs.pre_gfx = NULL;
         cb.current_cs.gfx = NULL;

         struct vk_command_buffer *vk_cbs[1] = {&cb.vk};
         struct vk_queue_submit sub = {
            .command_buffer_count = 1,
            .command_buffers = vk_cbs,
         };
         bool strip[3] = {0}, pet[3] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 3, strip, pet);
         if (mode == 0) {
            assert(n == 1 && strip[0] && !strip[1] && !strip[2] && pet[2]);
         } else {
            assert(n == 0 && !strip[0] && !pet[2]);
         }
      }
   }
}


static void
setup_consumer_cclear_layout(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             struct hk_cclear_pass *pass,
                             struct hk_bg_eot *programs, unsigned count,
                             struct hk_image_view *const *views,
                             const uint8_t *rts, VkImageLayout layout,
                             uint32_t w, uint32_t h)
{
   VkRenderingAttachmentInfo atts[HK_MAX_RTS] = {0};
   uint8_t max_rt = 0;
   for (unsigned i = 0; i < count; ++i) {
      max_rt = MAX2(max_rt, rts[i] + 1);
      atts[rts[i]] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = hk_image_view_to_handle(views[i]),
         .imageLayout = layout,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
   }
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {w, h}},
      .layerCount = 1,
      .colorAttachmentCount = max_rt,
      .pColorAttachments = atts,
   };
   hk_cclear_begin_rendering(cmd, &ri);
   assert(cmd->cclear.pending_count == count);

   memset(pass, 0, sizeof(*pass));
   pass->base_usc = 0x1000;
   pass->count = count;
   for (unsigned i = 0; i < count; ++i) {
      pass->rt[i] = cmd->cclear.pending_rt[i];
      pass->layers[i] = cmd->cclear.pending[i];
      programs[i].usc = 0x2000 + i * 0x100;
   }
   if (count > 1)
      programs[count].usc = 0x3000;
   pass->programs = programs;
   pass->next = cmd->cclear.passes;
   cmd->cclear.passes = pass;
   cmd->cclear.pending_count = 0;

   cs->cr.bg.main.usc = 0x1000;
   cs->cclear = pass;
}

static void
test_general_cdm_unknown_and_waw_hazards(void)
{
   /* Multi-pass split-consumer shape with intervening incomplete CDM
    * in VK_IMAGE_LAYOUT_GENERAL, plus negative checks for:
    *  - dead_clear_cdm_unknown (FS2CS)
    *  - compute_attachments.overflowed (> HK_DRM_MAX_FRAGMENT_ATTACHMENTS)
    *  - GENERAL + COMP WAW on storage-capable image vs non-storage exec-only
    *  - GENERAL RAW via VkMemoryBarrier2 (direct & split avail+vis)
    *  - GENERAL graphics shader WAW (m5_shader_writes_memory)
    *  - >64 disjoint expose ranges (< 240) + dedup + sparse-barrier isolation.
    */
   enum {
      MODE_POS_GENERAL = 0,
      MODE_NEG_CDM_UNKNOWN,
      MODE_NEG_CDM_OVERFLOW,
      MODE_NEG_GENERAL_COMP_WAW_STORAGE,
      MODE_POS_GENERAL_COMP_EXEC_NONSTORAGE,
      MODE_NEG_GENERAL_RAW_DIRECT,
      MODE_NEG_GENERAL_RAW_SPLIT,
      MODE_NEG_GENERAL_GFX_SHADER_WAW,
      MODE_POS_MANY_BARRIERS_AND_SPARSE,
      MODE_COUNT,
   };

   const VkImageUsageFlags storage_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
      VK_IMAGE_USAGE_STORAGE_BIT;
   const VkImageUsageFlags non_storage_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   const VkClearColorValue c0 = {.uint32 = {1, 2, 3, 4}};
   const VkClearColorValue c1 = {.uint32 = {5, 6, 7, 8}};

   for (unsigned mode = 0; mode < MODE_COUNT; ++mode) {
      struct hk_device dev;
      struct hk_device_memory mem;
      struct agx_bo bo;
      struct agx_va va;
      init_dev(&dev, AGX_CHIP_G17S, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
      struct agx_aurora_v2_state aurora_v2 = {
         .info.feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS,
      };
      dev.dev.aurora_v2 = &aurora_v2;
      init_mem(&mem, &bo, &va, UINT64_C(0x500000000), UINT64_C(0x20000000));

      struct hk_image img0, img1, img_other;
      struct hk_image_view view0, view1, view_other;
      init_color_image(&img0, &view0, &mem, 0, W, H, 1, 1, true);
      init_color_image(&img1, &view1, &mem, UINT64_C(0x2000000), W, H, 1, 1,
                       true);
      init_color_image(&img_other, &view_other, &mem, UINT64_C(0x4000000), W, H,
                       1, 1, true);

      const bool rt1_non_storage =
         mode == MODE_POS_GENERAL_COMP_EXEC_NONSTORAGE ||
         mode == MODE_NEG_GENERAL_RAW_DIRECT ||
         mode == MODE_NEG_GENERAL_RAW_SPLIT;
      img0.vk.usage = storage_usage;
      img1.vk.usage = rt1_non_storage ? non_storage_usage : storage_usage;
      img_other.vk.usage = storage_usage;

      /* Register shader-reachable binding across img0+img1 to ensure
       * layout_hidden / sync_hidden are actually exercised. */
      hk_device_memory_note_binding(&mem, 0, UINT64_C(0x4000000), false);

      struct hk_cmd_buffer cb95, cb96, cb_mid, cb100;
      struct hk_cs cs95, cs96, cs_cdm, cs99, cs_i3, cs100;
      union test_dead_clear_storage dc_storage;
      struct hk_cclear_pass pass96, pass100;
      struct hk_bg_eot progs96[2], progs100[2];

      /* Stream 0: i=95 coalesced clear VDM for RT0 + RT1 in GENERAL. */
      init_cmd(&cb95, &dev);
      init_vdm_cs(&cb95, &cs95, 1, HK_SYNC_GFX, W, H);
      cs95.sync.att_bloom =
         hk_image_att_bloom(&img0.vk) | hk_image_att_bloom(&img1.vk);
      struct hk_dead_clear_plane planes[2];
      assert(hk_dead_clear_plane_init_color(&dev, &img0, 0,
                                            PIPE_FORMAT_R32_UINT, &c0,
                                            dev.image_va_alias_gen, true,
                                            &planes[0]));
      assert(hk_dead_clear_plane_init_color(&dev, &img1, 0,
                                            PIPE_FORMAT_R32_UINT, &c1,
                                            dev.image_va_alias_gen, true,
                                            &planes[1]));
      planes[0].general_layout = true;
      planes[0].storage_capable = true;
      planes[1].general_layout = true;
      planes[1].storage_capable = !rt1_non_storage;
      add_vdm_att(&cs95, planes[0].lo, planes[0].hi);
      add_vdm_att(&cs95, planes[0].meta_lo, planes[0].meta_hi);
      add_vdm_att(&cs95, planes[1].lo, planes[1].hi);
      add_vdm_att(&cs95, planes[1].meta_lo, planes[1].meta_hi);
      cs95.dead_clear =
         make_dead_clear_info(&dc_storage, &cb95, &cs95, planes, 2);
      cs95.dead_clear->sync_event_mark = cb95.cclear.sync_event_count;
      cs95.dead_clear->sync_event_overflow_gen =
         cb95.cclear.sync_event_overflow_gen;
      cb95.cclear.dead_clears = cs95.dead_clear;

      hk_cclear_fills_begin(&cb95);
      hk_cclear_note_clear_layer_sync(&cb95, &img0, 0, PIPE_FORMAT_R32_UINT,
                                      &c0, false, false, HK_CSYNC_COLOR, false,
                                      0, false);
      hk_cclear_note_clear_layer_sync(
         &cb95, &img1, 0, PIPE_FORMAT_R32_UINT, &c1, false, rt1_non_storage,
         rt1_non_storage ? 0 : HK_CSYNC_COLOR, false, 0, false);
      hk_cclear_fills_end(&cb95);

      /* Stream 1: i=96 consumer A overwrites RT0 in GENERAL. */
      init_cmd(&cb96, &dev);
      init_vdm_cs(&cb96, &cs96, 1, HK_SYNC_GFX, W, H);
      cs96.stats.cmds = 10;
      cs96.eot_stored_mask = 1;
      cs96.eot_full_stored_mask = 1;
      cs96.sync.att_bloom = hk_image_att_bloom(&img0.vk);
      add_vdm_att(&cs96, planes[0].lo, planes[0].hi);
      add_vdm_att(&cs96, planes[0].meta_lo, planes[0].meta_hi);
      {
         struct hk_image_view *vs[1] = {&view0};
         const uint8_t rts[1] = {0};
         setup_consumer_cclear_layout(&cb96, &cs96, &pass96, progs96, 1, vs,
                                      rts, VK_IMAGE_LAYOUT_GENERAL, W, H);
      }

      /* Streams 2, 3, 4: C(complete=false) -> i=99 -> i3 in cb_mid. */
      init_cmd(&cb_mid, &dev);
      if (mode == MODE_NEG_GENERAL_COMP_WAW_STORAGE ||
          mode == MODE_POS_GENERAL_COMP_EXEC_NONSTORAGE) {
         /* Execution-only COLOR -> COMPUTE barrier (no COLOR_WRITE avail). */
         const VkMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb_mid, &dep);
      } else if (mode == MODE_NEG_GENERAL_RAW_DIRECT) {
         const VkMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb_mid, &dep);
      } else if (mode == MODE_NEG_GENERAL_RAW_SPLIT) {
         /* Split avail+vis: COLOR/COLOR_WRITE -> BOTTOM/0, then
          * BOTTOM/0 -> COMPUTE/SHADER_READ. */
         const VkMemoryBarrier2 b1 = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
         };
         const VkDependencyInfo d1 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &b1,
         };
         hk_cclear_note_barrier(&cb_mid, &d1);

         const VkMemoryBarrier2 b2 = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         };
         const VkDependencyInfo d2 = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &b2,
         };
         hk_cclear_note_barrier(&cb_mid, &d2);
      } else if (mode == MODE_NEG_GENERAL_GFX_SHADER_WAW) {
         const VkMemoryBarrier2 bar = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         };
         const VkDependencyInfo dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &bar,
         };
         hk_cclear_note_barrier(&cb_mid, &dep);
      } else if (mode == MODE_POS_MANY_BARRIERS_AND_SPARSE) {
         struct hk_image dummy = img_other;
         dummy.planes[0].layout.size_B = 4096;
         for (unsigned k = 0; k < 120; ++k) {
            dummy.planes[0].addr =
               va.addr + UINT64_C(0x10000000) + (uint64_t)k * 4096;
            const VkImageMemoryBarrier2 bar = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
               .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
               .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .image = hk_image_to_handle(&dummy),
               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            const VkDependencyInfo dep = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .imageMemoryBarrierCount = 1,
               .pImageMemoryBarriers = &bar,
            };
            hk_cclear_note_barrier(&cb_mid, &dep);
            hk_cclear_note_barrier(&cb_mid, &dep);
         }
         struct hk_buffer sbuf = {
            .vk = {
               .base.type = VK_OBJECT_TYPE_BUFFER,
               .create_flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
               .size = 4096,
            },
         };
         struct hk_image simg = img_other;
         simg.vk.create_flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
         simg.planes[0].addr = 0;
         const VkBufferMemoryBarrier2 sb = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .buffer = hk_buffer_to_handle(&sbuf),
            .size = VK_WHOLE_SIZE,
         };
         const VkImageMemoryBarrier2 si = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&simg),
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         };
         const VkDependencyInfo sdep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .bufferMemoryBarrierCount = 1,
            .pBufferMemoryBarriers = &sb,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &si,
         };
         hk_cclear_note_barrier(&cb_mid, &sdep);
      }

      /* Stream 2: app CDM C with compute_attachments.complete = false. */
      hk_zclear_write_shader(&cb_mid);
      init_cdm_cs(&cb_mid, &cs_cdm, 1, HK_SYNC_COMPUTE);
      cs_cdm.stats.cmds = 2;
      cs_cdm.sync_event_mark = cb_mid.cclear.sync_event_count;
      cs_cdm.sync_event_overflow_gen = cb_mid.cclear.sync_event_overflow_gen;
      hk_drm_attachment_set_init(&cs_cdm.compute_attachments);
      cs_cdm.compute_attachments.complete = false;
      if (mode == MODE_NEG_CDM_UNKNOWN) {
         cs_cdm.dead_clear_cdm_unknown = true;
      } else if (mode == MODE_NEG_CDM_OVERFLOW) {
         for (unsigned k = 0; k < HK_DRM_MAX_FRAGMENT_ATTACHMENTS; ++k) {
            assert(hk_drm_attachment_set_add(
               &cs_cdm.compute_attachments,
               va.addr + UINT64_C(0x8000000) + (uint64_t)k * 0x10000, 4096));
         }
         assert(!hk_drm_attachment_set_add(
            &cs_cdm.compute_attachments, va.addr + UINT64_C(0x9000000), 4096));
         assert(cs_cdm.compute_attachments.overflowed);
      }

      /* Stream 3: i=99 disjoint VDM. */
      init_vdm_cs(&cb_mid, &cs99, 2, HK_SYNC_GFX, W, H);
      cs99.stats.cmds = 4;
      cs99.sync_event_mark = cb_mid.cclear.sync_event_count;
      cs99.sync_event_overflow_gen = cb_mid.cclear.sync_event_overflow_gen;
      cs99.sync.att_bloom = hk_image_att_bloom(&img_other.vk);
      add_vdm_att(&cs99, img_other.planes[0].addr,
                  img_other.planes[0].addr + img_other.planes[0].layout.size_B);
      if (mode == MODE_NEG_GENERAL_GFX_SHADER_WAW)
         cs99.m5_shader_writes_memory = true;

      /* Stream 4: i3 disjoint VDM. */
      init_vdm_cs(&cb_mid, &cs_i3, 3, HK_SYNC_GFX, W, H);
      cs_i3.stats.cmds = 3;
      cs_i3.sync_event_mark = cb_mid.cclear.sync_event_count;
      cs_i3.sync_event_overflow_gen = cb_mid.cclear.sync_event_overflow_gen;
      cs_i3.sync.att_bloom = hk_image_att_bloom(&img_other.vk);
      add_vdm_att(&cs_i3, img_other.planes[0].addr,
                  img_other.planes[0].addr + img_other.planes[0].layout.size_B);

      /* Stream 5: i=100 consumer B overwrites RT1 in GENERAL. */
      init_cmd(&cb100, &dev);
      init_vdm_cs(&cb100, &cs100, 1, HK_SYNC_GFX, W, H);
      cs100.stats.cmds = 12;
      cs100.eot_stored_mask = 1;
      cs100.eot_full_stored_mask = 1;
      cs100.sync_event_mark = cb100.cclear.sync_event_count;
      cs100.sync_event_overflow_gen = cb100.cclear.sync_event_overflow_gen;
      cs100.sync.att_bloom = hk_image_att_bloom(&img1.vk);
      add_vdm_att(&cs100, planes[1].lo, planes[1].hi);
      add_vdm_att(&cs100, planes[1].meta_lo, planes[1].meta_hi);
      {
         struct hk_image_view *vs[1] = {&view1};
         const uint8_t rts[1] = {0};
         setup_consumer_cclear_layout(&cb100, &cs100, &pass100, progs100, 1, vs,
                                      rts, VK_IMAGE_LAYOUT_GENERAL, W, H);
      }

      struct vk_command_buffer *vk_cbs[4] = {
         &cb95.vk, &cb96.vk, &cb_mid.vk, &cb100.vk,
      };
      hk_cclear_resolve(vk_cbs, 4, true);

      struct vk_queue_submit sub = {
         .command_buffer_count = 4,
         .command_buffers = vk_cbs,
      };
      bool strip[6] = {0}, pet[6] = {0};
      const unsigned n = hk_queue_select_dead_clear_vdms(
         &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 6, strip, pet);

      const bool expect_strip =
         mode == MODE_POS_GENERAL ||
         mode == MODE_POS_GENERAL_COMP_EXEC_NONSTORAGE ||
         mode == MODE_POS_MANY_BARRIERS_AND_SPARSE;
      if (expect_strip) {
         assert(n == 1);
         assert(strip[0] && !strip[1] && !strip[2] && !strip[3] && !strip[4] &&
                !strip[5]);
         assert(!pet[0] && pet[1] && !pet[2] && !pet[3] && !pet[4] && pet[5]);
      } else {
         assert(n == 0);
         for (unsigned s = 0; s < 6; ++s)
            assert(!strip[s] && !pet[s]);
      }
   }
}

static void
test_select_uab_layout_hidden_dead_clear(void)
{
   /* Exact M4 BeamNG CB16 pre=52 shape:
    *   prod_cs (empty clear VDM on rt0 g17p_storage_decomp uncompressed +
    *            rt1 normal compressed color attachment)
    *   -> SHADER_READ_ONLY_OPTIMAL barrier (soft att_only_expose_flags == 0)
    *   -> comp_cs (HK_CS_CDM binding compute UAB set updated AFTER record /
    *               BEFORE submit)
    *   -> [optional intervening VDM]
    *   -> cons_cs (R i=35 overwriting both rt0 & rt1 via cclear cstart=3)
    */
   enum uab_dc_mode {
      MODE_POS_DISJOINT_UAB = 0,
      MODE_POS_INTERVENING_VDM_DISJOINT,
      MODE_POS_MERGED_CDM_NON_UAB_AND_UAB,
      MODE_NEG_UAB_HIT_RT0,
      MODE_NEG_UAB_UNSAFE,
      MODE_NEG_UAB_UPDATE_UNUSED,
      MODE_NEG_UAB_ACTIVE_WRITER,
      MODE_NEG_UAB_ALLOC_ID_MISMATCH,
      MODE_NEG_UAB_ALIAS_FD,
      MODE_NEG_UAB_POISONED,
      MODE_NEG_CDM_UNTRACKED_CMDS,
      MODE_NEG_BARRIER_GENERAL,
      MODE_NEG_BARRIER_UNDEFINED,
      MODE_NEG_BARRIER_QFOT,
      MODE_NEG_BARRIER_TRANSFER_SRC,
      MODE_NEG_INTERVENING_VDM_SAMPLES_RT0,
      MODE_NEG_INTERVENING_VDM_UAB_READ_UNKNOWN,
      MODE_NEG_CONSUMER_VS_READS_RT0,
      MODE_NEG_CONSUMER_VS_UNSAFE,
      MODE_NEG_MERGED_CDM_UAB_HIT_RT0,
      MODE_COUNT,
   };

   for (unsigned mode = 0; mode < MODE_COUNT; ++mode) {
      struct hk_device dev;
      struct hk_device_memory mem;
      struct agx_bo bo;
      struct agx_va va;

      init_dev(&dev, AGX_CHIP_G16G, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
      struct agx_aurora_v2_state aurora_v2 = {
         .info.feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS,
      };
      dev.dev.aurora_v2 = &aurora_v2;
      init_mem(&mem, &bo, &va, UINT64_C(0x100000000), UINT64_C(0x20000000));

      struct hk_image img0, img1, img_ao, img_other;
      struct hk_image_view view0, view1, view_ao, view_other;
      /* rt0: g17p_storage_decomp adaptively-demoted (uncompressed). */
      init_color_image(&img0, &view0, &mem, 0, W, H, 1, 1, false);
      img0.g17p_storage_decomp = true;
      img0.vk.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
      /* rt1: normal compressed color attachment. */
      init_color_image(&img1, &view1, &mem, UINT64_C(0x2000000), W, H, 1, 1,
                       true);
      img1.g17p_storage_decomp = true;
      img1.vk.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
      /* Disjoint compute image & disjoint intervening VDM attachment. */
      init_color_image(&img_ao, &view_ao, &mem, UINT64_C(0x4000000), W, H, 1, 1,
                       false);
      init_color_image(&img_other, &view_other, &mem, UINT64_C(0x6000000), W, H,
                       1, 1, false);

      const uint64_t bloom0 = hk_image_att_bloom(&img0.vk);
      const uint64_t bloom1 = hk_image_att_bloom(&img1.vk);
      const uint64_t bloom_ao = hk_image_att_bloom(&img_ao.vk);
      const uint64_t bloom_other = hk_image_att_bloom(&img_other.vk);
      assert(bloom0 && bloom1 && bloom_ao && bloom_other);
      assert(((bloom0 | bloom1) & (bloom_ao | bloom_other)) == 0);

      const VkClearColorValue c0 = {.uint32 = {1, 2, 3, 4}};
      const VkClearColorValue c1 = {.uint32 = {5, 6, 7, 8}};

      struct hk_descriptor_set_layout uab_layout = {
         .has_update_after_bind = true,
         .has_uab_cs_images = true,
         .has_uab_cs_img_update_unused = (mode == MODE_NEG_UAB_UPDATE_UNUSED),
      };
      struct hk_descriptor_set uab_set = {
         .layout = &uab_layout,
         .alloc_id = 77,
         .uab_cs_img_bloom = 0, /* Updated AFTER record, BEFORE submit below! */
         .uab_cs_img_gen = 10,
         .uab_cs_img_writers = 0,
         .uab_cs_img_unsafe = false,
         .has_alias_fd = false,
      };

      struct hk_cmd_buffer cb;
      struct hk_cs prod_cs, comp_cs, comp_extra_cs, mid_vdm_cs, cons_cs;
      union test_dead_clear_storage dc_storage;
      struct hk_cclear_pass pass_cons;
      struct hk_bg_eot progs_cons[3];

      init_cmd(&cb, &dev);

      /* Stream 0: empty clear-only VDM clearing rt0 + rt1. */
      init_vdm_cs(&cb, &prod_cs, 1, HK_SYNC_GFX, W, H);
      prod_cs.sync.att_bloom = bloom0 | bloom1;
      struct hk_dead_clear_plane planes[2];
      assert(hk_dead_clear_plane_init_color(&dev, &img0, 0,
                                            PIPE_FORMAT_R32_UINT, &c0,
                                            dev.image_va_alias_gen, true,
                                            &planes[0]));
      assert(hk_dead_clear_plane_init_color(&dev, &img1, 0,
                                            PIPE_FORMAT_R32_UINT, &c1,
                                            dev.image_va_alias_gen, true,
                                            &planes[1]));
      planes[0].uab_layout_hidden = true;
      planes[1].uab_layout_hidden = true;
      add_vdm_att(&prod_cs, planes[0].lo, planes[0].hi);
      add_vdm_att(&prod_cs, planes[1].lo, planes[1].hi);
      add_vdm_att(&prod_cs, planes[1].meta_lo, planes[1].meta_hi);
      prod_cs.dead_clear =
         make_dead_clear_info(&dc_storage, &cb, &prod_cs, planes, 2);
      cb.cclear.dead_clears = prod_cs.dead_clear;

      hk_cclear_fills_begin(&cb);
      hk_cclear_note_clear_layer_sync(&cb, &img0, 0, PIPE_FORMAT_R32_UINT, &c0,
                                      false, true, 0, false,
                                      dev.image_va_alias_gen, true);
      hk_cclear_note_clear_layer_sync(&cb, &img1, 0, PIPE_FORMAT_R32_UINT, &c1,
                                      false, true, 0, false,
                                      dev.image_va_alias_gen, true);
      hk_cclear_fills_end(&cb);

      /* Transition rt0 & rt1 from COLOR_ATTACHMENT_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL
       * (soft exposure: att_only_expose_flags == 0). */
      VkImageMemoryBarrier2 ro_bars[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&img0),
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = hk_image_to_handle(&img1),
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
         },
      };
      VkDependencyInfo ro_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 2,
         .pImageMemoryBarriers = ro_bars,
      };
      hk_cclear_note_barrier(&cb, &ro_dep);
      assert(cb.cclear.att_only_expose_count == 2);
      assert(cb.cclear.att_only_expose_flags[0] == 0);
      assert(cb.cclear.att_only_expose_flags[1] == 0);

      /* Optional hard-exposure barrier tests. */
      if (mode == MODE_NEG_BARRIER_GENERAL ||
          mode == MODE_NEG_BARRIER_UNDEFINED || mode == MODE_NEG_BARRIER_QFOT ||
          mode == MODE_NEG_BARRIER_TRANSFER_SRC) {
         VkImageMemoryBarrier2 bad_bar = ro_bars[0];
         if (mode == MODE_NEG_BARRIER_GENERAL) {
            bad_bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bad_bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bad_bar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
         } else if (mode == MODE_NEG_BARRIER_UNDEFINED) {
            bad_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bad_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
         } else if (mode == MODE_NEG_BARRIER_QFOT) {
            bad_bar.srcQueueFamilyIndex = 0;
            bad_bar.dstQueueFamilyIndex = 1;
         } else if (mode == MODE_NEG_BARRIER_TRANSFER_SRC) {
            bad_bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bad_bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            bad_bar.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            bad_bar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
         }
         VkDependencyInfo bad_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &bad_bar,
         };
         hk_cclear_note_barrier(&cb, &bad_dep);
         assert(cb.cclear.att_only_expose_count == 3);
         assert(cb.cclear.att_only_expose_flags[2] & HK_ATT_EXPOSE_UAB_HIDDEN);
      }

      /* Stream 1: intervening CDM dispatch with compute UAB set. */
      init_cdm_cs(&cb, &comp_cs, 2, HK_SYNC_COMPUTE);
      comp_cs.stats.cmds = 1;
      comp_cs.sync.cdm_img_access_cmds =
         (mode == MODE_NEG_CDM_UNTRACKED_CMDS) ? 0 : 1;
      if (mode == MODE_POS_MERGED_CDM_NON_UAB_AND_UAB ||
          mode == MODE_NEG_MERGED_CDM_UAB_HIT_RT0) {
         /* Merge a non-UAB CDM stream (bloom_ao) with a UAB CDM stream and
          * verify cdm_img_access_cmds stays exact (not zeroed) while UAB
          * base bloom + set list preserve exact submit-time resolution. */
         comp_cs.sync.cdm_img_access_bloom = bloom_ao;
         comp_cs.sync.cdm_access_uab_base_bloom = bloom_ao;

         init_cdm_cs(&cb, &comp_extra_cs, 3, HK_SYNC_COMPUTE);
         comp_extra_cs.stats.cmds = 1;
         comp_extra_cs.sync.cdm_img_access_cmds = 1;
         comp_extra_cs.sync.cdm_img_access_bloom = UINT64_MAX;
         comp_extra_cs.sync.cdm_access_uab_base_bloom = 0;
         assert(hk_sync_uab_set_list_add(
            &comp_extra_cs.sync.cdm_access_uab_img_sets, &uab_set,
            uab_set.alloc_id));
         hk_sync_merge(&cb, &comp_cs, &comp_extra_cs);
         comp_cs.stats.cmds += comp_extra_cs.stats.cmds;
         list_del(&comp_extra_cs.node);
         assert(comp_cs.sync.cdm_img_access_cmds == 2);
         assert(comp_cs.sync.cdm_img_access_bloom == UINT64_MAX);
         assert(comp_cs.sync.cdm_access_uab_base_bloom == bloom_ao);
         assert(comp_cs.sync.cdm_access_uab_img_sets.count == 1);
         assert(!comp_cs.sync.cdm_access_uab_poisoned);
      } else {
         comp_cs.sync.cdm_img_access_bloom = UINT64_MAX;
         comp_cs.sync.cdm_access_uab_base_bloom = 0;
         assert(hk_sync_uab_set_list_add(&comp_cs.sync.cdm_access_uab_img_sets,
                                         &uab_set, uab_set.alloc_id));
         if (mode == MODE_NEG_UAB_POISONED)
            comp_cs.sync.cdm_access_uab_poisoned = true;
      }

      unsigned stream_count = 3;
      const bool has_mid_vdm =
         mode == MODE_POS_INTERVENING_VDM_DISJOINT ||
         mode == MODE_NEG_INTERVENING_VDM_SAMPLES_RT0 ||
         mode == MODE_NEG_INTERVENING_VDM_UAB_READ_UNKNOWN;
      if (has_mid_vdm) {
         init_vdm_cs(&cb, &mid_vdm_cs, 4, HK_SYNC_GFX, W, H);
         mid_vdm_cs.stats.cmds = 2;
         mid_vdm_cs.sync.att_bloom = bloom_other;
         add_vdm_att(&mid_vdm_cs, img_other.planes[0].addr,
                     img_other.planes[0].addr +
                        img_other.planes[0].layout.size_B);
         if (mode == MODE_POS_INTERVENING_VDM_DISJOINT) {
            mid_vdm_cs.m5_read_img_view_bloom = bloom_ao;
            mid_vdm_cs.sync.read_img_bloom = bloom_ao;
         } else if (mode == MODE_NEG_INTERVENING_VDM_SAMPLES_RT0) {
            mid_vdm_cs.m5_read_img_view_bloom = bloom0;
            mid_vdm_cs.sync.read_img_bloom = bloom0;
         } else {
            mid_vdm_cs.m5_read_img_view_bloom = UINT64_MAX;
            mid_vdm_cs.sync.read_img_bloom = UINT64_MAX;
         }
         stream_count = 4;
      }

      /* Final stream: consumer VDM (R i=35) overwriting rt0 + rt1 via cclear
       * cstart=3. Simulate FS reading GBuffer through a UAB graphics set
       * (m5_read_img_view_bloom == UINT64_MAX) while VS reads no images. */
      init_vdm_cs(&cb, &cons_cs, 5, HK_SYNC_GFX, W, H);
      cons_cs.stats.cmds = 2;
      cons_cs.g17p_primitive_bound = 4;
      cons_cs.eot_stored_mask = 0x3;
      cons_cs.eot_full_stored_mask = 0x3;
      cons_cs.sync.att_bloom = bloom0 | bloom1;
      cons_cs.m5_read_img_view_bloom = UINT64_MAX;
      cons_cs.sync.read_img_bloom = UINT64_MAX;
      if (mode == MODE_NEG_CONSUMER_VS_READS_RT0) {
         cons_cs.sync.vtx_images = true;
         cons_cs.sync.vtx_img_bloom = bloom0;
      } else if (mode == MODE_NEG_CONSUMER_VS_UNSAFE) {
         cons_cs.sync.vtx_images = true;
         cons_cs.sync.vtx_img_unsafe = true;
      }
      add_vdm_att(&cons_cs, planes[0].lo, planes[0].hi);
      add_vdm_att(&cons_cs, planes[1].lo, planes[1].hi);
      add_vdm_att(&cons_cs, planes[1].meta_lo, planes[1].meta_hi);
      {
         struct hk_image_view *vs[2] = {&view0, &view1};
         const uint8_t rts[2] = {0, 1};
         setup_consumer_cclear(&cb, &cons_cs, &pass_cons, progs_cons, 2, vs,
                               rts, W, H);
      }

      /* Simulate host UPDATE_AFTER_BIND update AFTER record, BEFORE submit! */
      if (mode == MODE_NEG_UAB_HIT_RT0 ||
          mode == MODE_NEG_MERGED_CDM_UAB_HIT_RT0) {
         __atomic_store_n(&uab_set.uab_cs_img_bloom, bloom_ao | bloom0,
                          __ATOMIC_SEQ_CST);
      } else {
         __atomic_store_n(&uab_set.uab_cs_img_bloom, bloom_ao,
                          __ATOMIC_SEQ_CST);
      }
      __atomic_fetch_add(&uab_set.uab_cs_img_gen, 2, __ATOMIC_SEQ_CST);

      if (mode == MODE_NEG_UAB_UNSAFE)
         __atomic_store_n(&uab_set.uab_cs_img_unsafe, true, __ATOMIC_SEQ_CST);
      if (mode == MODE_NEG_UAB_ACTIVE_WRITER)
         __atomic_store_n(&uab_set.uab_cs_img_writers, 1, __ATOMIC_SEQ_CST);
      if (mode == MODE_NEG_UAB_ALLOC_ID_MISMATCH)
         __atomic_store_n(&uab_set.alloc_id, 78, __ATOMIC_SEQ_CST);
      if (mode == MODE_NEG_UAB_ALIAS_FD)
         __atomic_store_n(&uab_set.has_alias_fd, true, __ATOMIC_SEQ_CST);

      struct vk_command_buffer *vk_cbs[1] = {&cb.vk};
      hk_cclear_resolve(vk_cbs, 1, true);
      assert(pass_cons.chosen != NULL && pass_cons.chosen_rts == 0x3);

      struct vk_queue_submit sub = {
         .command_buffer_count = 1,
         .command_buffers = vk_cbs,
      };
      bool strip[4] = {0}, pet[4] = {0};
      const unsigned n = hk_queue_select_dead_clear_vdms(
         &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, stream_count, strip,
         pet);

      const bool expect_strip =
         mode == MODE_POS_DISJOINT_UAB ||
         mode == MODE_POS_INTERVENING_VDM_DISJOINT ||
         mode == MODE_POS_MERGED_CDM_NON_UAB_AND_UAB;
      if (expect_strip) {
         assert(n == 1);
         assert(strip[0]);
         assert(!strip[1]);
         assert(pet[stream_count - 1]);
      } else {
         assert(n == 0);
         for (unsigned s = 0; s < stream_count; ++s)
            assert(!strip[s] && !pet[s]);
      }
   }
}

static void
init_z16_array_image(struct hk_image *img, struct hk_device_memory *mem,
                     uint64_t bo_off, uint32_t w, uint32_t h, uint32_t layers,
                     bool compressed)
{
   memset(img, 0, sizeof(*img));
   const uint64_t z_stride = UINT64_C(0x2000000);
   const uint64_t z_meta_off = compressed ? (uint64_t)layers * z_stride : 0;
   const uint64_t z_meta_stride = compressed ? UINT64_C(0x40000) : 0;
   const uint64_t z_size = compressed
                              ? z_meta_off + (uint64_t)layers * z_meta_stride
                              : (uint64_t)layers * z_stride;

   img->vk.base.type = VK_OBJECT_TYPE_IMAGE;
   img->vk.image_type = VK_IMAGE_TYPE_2D;
   img->vk.format = VK_FORMAT_D16_UNORM;
   img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img->vk.extent = (VkExtent3D){w, h, 1};
   img->vk.mip_levels = 1;
   img->vk.array_layers = layers;
   img->vk.samples = VK_SAMPLE_COUNT_1_BIT;
   img->vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
   img->vk.usage =
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   img->plane_count = 1;
   img->va_bind_tracked = true;
   img->has_va_alias = 0;

   img->planes[0].mem = mem;
   img->planes[0].addr = mem->bo->va->addr + bo_off;
   img->planes[0].bo_offset_B = bo_off;
   img->planes[0].layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = layers,
      .levels = 1,
      .sample_count_sa = 1,
      .format = PIPE_FORMAT_Z16_UNORM,
      .tiling = AIL_TILING_TWIDDLED,
      .compressed = compressed,
      .layer_stride_B = z_stride,
      .metadata_offset_B = z_meta_off,
      .compression_layer_stride_B = z_meta_stride,
      .level_offsets_B = {0, z_stride},
      .level_offsets_compressed_B = {0, z_meta_stride},
      .size_B = z_size,
   };
}

static void
init_z16_layer_view(struct hk_image_view *view, struct hk_image *img,
                    uint32_t base_layer, uint32_t layer_count)
{
   memset(view, 0, sizeof(*view));
   view->vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   view->vk.image = &img->vk;
   view->vk.format = VK_FORMAT_D16_UNORM;
   view->vk.view_type =
      layer_count > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
   view->vk.extent = img->vk.extent;
   view->vk.base_mip_level = 0;
   view->vk.level_count = 1;
   view->vk.base_array_layer = base_layer;
   view->vk.layer_count = layer_count;
}

static void
setup_z16_cascade_consumer(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                           struct hk_image *zimg, struct hk_image_view *view,
                           uint32_t layer, uint32_t w, uint32_t h,
                           bool load_op_load, bool store_op_store,
                           uint32_t seq)
{
   init_z16_layer_view(view, zimg, layer, 1);
   VkRenderingAttachmentInfo datt = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = hk_image_view_to_handle(view),
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp =
         load_op_load ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = store_op_store ? VK_ATTACHMENT_STORE_OP_STORE
                                : VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .clearValue.depthStencil = {.depth = 1.0f, .stencil = 0},
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {w, h}},
      .layerCount = 1,
      .pDepthAttachment = &datt,
   };
   hk_zclear_begin_rendering(cmd, &ri);

   init_vdm_cs(cmd, cs, seq, HK_SYNC_GFX, w, h);
   cs->stats.cmds = 67 + layer * 20;
   cs->g17p_primitive_bound = 1024;
   cs->zclear = cmd->zclear.pending;
   if (hk_zclear_pass_has_use(&cs->zclear))
      cmd->zclear.has_passes = true;

   struct hk_zclear_layer zl;
   assert(hk_zclear_describe_layer(zimg, 0, layer, &zl));
   cs->cr.depth.buffer = zl.data.lo;
   cs->cr.depth.meta = zl.meta.lo;
   add_vdm_att(cs, zl.data.lo, zl.data.hi);
   add_vdm_att(cs, zl.meta.lo, zl.meta.hi);
   agx_pack(&cs->cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_load = load_op_load;
      cfg.z_store = store_op_store;
   }
   cmd->zclear.pass_depth--;
}

static void
test_select_multilayer_z16_shadow_cascades(void)
{
   /* Test across M5 Max (G17S) and multi-die M5 Ultra (G17D):
    * 4096x4096x4 compressed Z16 shadow-map clear VDM followed by four
    * single-layer 4096x4096x1 LOAD_OP_LOAD cascades (both cross-CB with
    * intervening pre-gfx CDM / empty CBs and intra-CB), plus partial
    * consumption, intervening hazards, per-layer post-consume transitions,
    * non-zero base_array_layer, and 64-plane uint64_t bitmask bounds. */
   /* The command buffers below are static because together they need more
    * than the usual 8 MiB of stack. init_cmd() clears them before each use. */
   const enum agx_chip chips[] = {AGX_CHIP_G17S, AGX_CHIP_G17D};
   const uint32_t SW = 4096u, SH = 4096u;
   const VkClearDepthStencilValue ds_one = {.depth = 1.0f, .stencil = 0};

   for (unsigned ci = 0; ci < ARRAY_SIZE(chips); ++ci) {
      struct hk_device dev;
      init_dev(&dev, chips[ci], DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
      struct hk_device_memory mem;
      struct agx_bo bo;
      struct agx_va va;
      init_mem(&mem, &bo, &va, UINT64_C(0x100000000), UINT64_C(0x100000000));

      struct hk_image zimg;
      init_z16_array_image(&zimg, &mem, 0, SW, SH, 4, true);

      struct hk_dead_clear_plane planes[4];
      for (unsigned l = 0; l < 4; ++l) {
         assert(hk_dead_clear_plane_init_zs(
            &dev, &zimg, VK_IMAGE_ASPECT_DEPTH_BIT, l, &ds_one, 0, false,
            &planes[l]));
         assert(planes[l].layer == l);
         assert(planes[l].value.zs_word == 0xffffu);
      }

      /* 1. Cross-CB Cyberpunk shape:
       *    cb0: 4096x4096x4 Z16 draws=0 clear VDM
       *    cb1: empty barrier-only CB (attachment-only)
       *    cb2..cb5: 4 cascades (with intervening pre_gfx CDM in cb2, cb3) +
       *              post-cascade SHADER_READ_ONLY_OPTIMAL barrier at end of cb5. */
      {
         static struct hk_cmd_buffer cbs[6];
         for (unsigned i = 0; i < 6; ++i)
            init_cmd(&cbs[i], &dev);

         struct hk_cs cs_clear, cs_pre0, cs_pre1, cs_casc[4];
         struct hk_image_view views[4];
         union test_dead_clear_storage dc_storage;

         init_vdm_cs(&cbs[0], &cs_clear, 1, HK_SYNC_GFX, SW, SH);
         cs_clear.cr.layers = 4;
         cs_clear.cr.process_empty_tiles = true;
         cs_clear.cr.depth.buffer = planes[0].lo;
         cs_clear.cr.depth.meta = planes[0].meta_lo;
         agx_pack(&cs_clear.cr.zls_control, ZLS_CONTROL, cfg) {
            cfg.z_store = true;
         }
         for (unsigned l = 0; l < 4; ++l) {
            add_vdm_att(&cs_clear, planes[l].lo, planes[l].hi);
            add_vdm_att(&cs_clear, planes[l].meta_lo, planes[l].meta_hi);
         }
         assert(hk_dead_clear_cs_eligible_ex(&cs_clear, true));
         assert(!hk_dead_clear_cs_eligible(&cs_clear));
         cs_clear.dead_clear =
            make_dead_clear_info(&dc_storage, &cbs[0], &cs_clear, planes, 4);
         cbs[0].cclear.dead_clears = cs_clear.dead_clear;
         hk_zclear_note_clear_aspect_sync(
            &cbs[0], &zimg, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 4, &ds_one, false,
            true, 0, false, 0, false);

         /* cb1: attachment-only barrier between clear and cascades. */
         VkImageMemoryBarrier2 att_bar = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
            .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                             VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .image = hk_image_to_handle(&zimg),
            .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 4},
         };
         VkDependencyInfo att_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &att_bar,
         };
         hk_cclear_note_barrier(&cbs[1], &att_dep);

         /* cb2..cb5: cascades 0..3; cb2 and cb3 also have a pre-gfx CDM. */
         init_cdm_cs(&cbs[2], &cs_pre0, 1, HK_SYNC_COMPUTE);
         cs_pre0.stats.cmds = 1;
         setup_z16_cascade_consumer(&cbs[2], &cs_casc[0], &zimg, &views[0], 0,
                                    SW, SH, true, true, 2);

         init_cdm_cs(&cbs[3], &cs_pre1, 1, HK_SYNC_COMPUTE);
         cs_pre1.stats.cmds = 1;
         setup_z16_cascade_consumer(&cbs[3], &cs_casc[1], &zimg, &views[1], 1,
                                    SW, SH, true, true, 2);

         setup_z16_cascade_consumer(&cbs[4], &cs_casc[2], &zimg, &views[2], 2,
                                    SW, SH, true, true, 1);
         setup_z16_cascade_consumer(&cbs[5], &cs_casc[3], &zimg, &views[3], 3,
                                    SW, SH, true, true, 1);

         /* Post-cascade barrier to SHADER_READ_ONLY_OPTIMAL at end of cb5. */
         VkImageMemoryBarrier2 post_bar = att_bar;
         post_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
         post_bar.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
         post_bar.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
         VkDependencyInfo post_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &post_bar,
         };
         hk_cclear_note_barrier(&cbs[5], &post_dep);

         struct vk_command_buffer *vk_cbs[6];
         for (unsigned i = 0; i < 6; ++i)
            vk_cbs[i] = &cbs[i].vk;
         hk_zclear_resolve(&dev, vk_cbs, 6, true);
         for (unsigned l = 0; l < 4; ++l) {
            assert(hk_zclear_stream_starts_depth(&cs_casc[l]));
            assert(cs_casc[l].zclear.depth.value == 0xffffu);
         }

         struct vk_queue_submit sub = {
            .command_buffer_count = 6,
            .command_buffers = vk_cbs,
         };
         /* Streams: [0]=clear, [1]=pre0, [2]=casc0, [3]=pre1, [4]=casc1,
          *          [5]=casc2, [6]=casc3. */
         bool strip[7] = {0}, pet[7] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 7, strip, pet);
         assert(n == 1);
         assert(strip[0] && !strip[1] && !strip[2] && !strip[3] && !strip[4] &&
                !strip[5] && !strip[6]);
         assert(!pet[0] && !pet[1] && pet[2] && !pet[3] && pet[4] && pet[5] &&
                pet[6]);
      }

      /* 2. Intra-CB: 4-layer clear + 4 cascades in ONE command buffer. */
      {
         static struct hk_cmd_buffer cb;
         init_cmd(&cb, &dev);
         struct hk_cs cs_clear, cs_casc[4];
         struct hk_image_view views[4];
         union test_dead_clear_storage dc_storage;

         init_vdm_cs(&cb, &cs_clear, 1, HK_SYNC_GFX, SW, SH);
         cs_clear.cr.layers = 4;
         cs_clear.cr.process_empty_tiles = true;
         cs_clear.cr.depth.buffer = planes[0].lo;
         cs_clear.cr.depth.meta = planes[0].meta_lo;
         agx_pack(&cs_clear.cr.zls_control, ZLS_CONTROL, cfg) {
            cfg.z_store = true;
         }
         for (unsigned l = 0; l < 4; ++l) {
            add_vdm_att(&cs_clear, planes[l].lo, planes[l].hi);
            add_vdm_att(&cs_clear, planes[l].meta_lo, planes[l].meta_hi);
         }
         cs_clear.dead_clear =
            make_dead_clear_info(&dc_storage, &cb, &cs_clear, planes, 4);
         cb.cclear.dead_clears = cs_clear.dead_clear;
         hk_zclear_note_clear_aspect_sync(
            &cb, &zimg, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 4, &ds_one, false, true,
            0, false, 0, false);

         for (unsigned l = 0; l < 4; ++l) {
            setup_z16_cascade_consumer(&cb, &cs_casc[l], &zimg, &views[l], l,
                                       SW, SH, true, true, 2 + l);
         }

         struct vk_command_buffer *vk_cbs[1] = {&cb.vk};
         hk_zclear_resolve(&dev, vk_cbs, 1, true);
         for (unsigned l = 0; l < 4; ++l) {
            assert(hk_zclear_stream_starts_depth(&cs_casc[l]));
            assert(cs_casc[l].zclear.depth.value == 0xffffu);
         }

         struct vk_queue_submit sub = {
            .command_buffer_count = 1,
            .command_buffers = vk_cbs,
         };
         bool strip[5] = {0}, pet[5] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 5, strip, pet);
         assert(n == 1);
         assert(strip[0] && !pet[0]);
         for (unsigned l = 0; l < 4; ++l)
            assert(!strip[1 + l] && pet[1 + l]);
      }

      /* 3. Negative hazards: partial consumption (3 of 4 layers), intervening
       *    shader-read barrier on unconsumed layer 2, intervening transfer/copy,
       *    mismatched clear value, partial renderArea, STORE_OP_DONT_CARE. */
      enum neg_case {
         NEG_PARTIAL_3_OF_4,
         NEG_SHADER_READ_BARRIER_L2,
         NEG_TRANSFER_COPY,
         NEG_VALUE_MISMATCH_L2,
         NEG_PARTIAL_AREA_L1,
         NEG_DONT_CARE_L1,
         NEG_COUNT,
      };
      for (unsigned nc = 0; nc < NEG_COUNT; ++nc) {
         static struct hk_cmd_buffer cbs[5];
         for (unsigned i = 0; i < 5; ++i)
            init_cmd(&cbs[i], &dev);

         struct hk_cs cs_clear, cs_casc[4];
         struct hk_image_view views[4];
         union test_dead_clear_storage dc_storage;

         init_vdm_cs(&cbs[0], &cs_clear, 1, HK_SYNC_GFX, SW, SH);
         cs_clear.cr.layers = 4;
         cs_clear.cr.process_empty_tiles = true;
         cs_clear.cr.depth.buffer = planes[0].lo;
         cs_clear.cr.depth.meta = planes[0].meta_lo;
         agx_pack(&cs_clear.cr.zls_control, ZLS_CONTROL, cfg) {
            cfg.z_store = true;
         }
         for (unsigned l = 0; l < 4; ++l) {
            add_vdm_att(&cs_clear, planes[l].lo, planes[l].hi);
            add_vdm_att(&cs_clear, planes[l].meta_lo, planes[l].meta_hi);
         }
         cs_clear.dead_clear =
            make_dead_clear_info(&dc_storage, &cbs[0], &cs_clear, planes, 4);
         cbs[0].cclear.dead_clears = cs_clear.dead_clear;
         hk_zclear_note_clear_aspect_sync(
            &cbs[0], &zimg, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 4, &ds_one, false,
            true, 0, false, 0, false);

         const unsigned n_casc = (nc == NEG_PARTIAL_3_OF_4) ? 3u : 4u;
         for (unsigned l = 0; l < n_casc; ++l) {
            if (nc == NEG_SHADER_READ_BARRIER_L2 && l == 2) {
               VkImageMemoryBarrier2 ro_bar = {
                  .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                  .srcAccessMask =
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                  .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                  .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                  .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  .image = hk_image_to_handle(&zimg),
                  .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 2, 1},
               };
               VkDependencyInfo dep = {
                  .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                  .imageMemoryBarrierCount = 1,
                  .pImageMemoryBarriers = &ro_bar,
               };
               hk_cclear_note_barrier(&cbs[1 + l], &dep);
            }
            if (nc == NEG_TRANSFER_COPY && l == 2)
               hk_cclear_note_image_non_att_use(&cbs[1 + l], &zimg);

            const bool store = !(nc == NEG_DONT_CARE_L1 && l == 1);
            setup_z16_cascade_consumer(&cbs[1 + l], &cs_casc[l], &zimg,
                                       &views[l], l, SW, SH, true, store, 1);
            if (nc == NEG_PARTIAL_AREA_L1 && l == 1)
               cs_casc[l].area_x1 = SW / 2;
         }

         struct vk_command_buffer *vk_cbs[5];
         for (unsigned i = 0; i < 1 + n_casc; ++i)
            vk_cbs[i] = &cbs[i].vk;
         hk_zclear_resolve(&dev, vk_cbs, 1 + n_casc, true);
         if (nc == NEG_VALUE_MISMATCH_L2)
            cs_casc[2].zclear.depth.value = 0u;

         struct vk_queue_submit sub = {
            .command_buffer_count = 1 + n_casc,
            .command_buffers = vk_cbs,
         };
         bool strip[5] = {0}, pet[5] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 1 + n_casc, strip,
            pet);
         assert(n == 0);
         for (unsigned s = 0; s < 1 + n_casc; ++s)
            assert(!strip[s] && !pet[s]);
      }

      /* 4. Non-zero base_array_layer ([2..6) of a 6-layer array) with
       *    per-layer ATT->READ barrier on layer 2 AFTER layer 2 is consumed
       *    (layers 3..5 remain untouched -> still strips!). */
      {
         struct hk_image z6;
         init_z16_array_image(&z6, &mem, 0, 1024, 1024, 6, true);
         struct hk_dead_clear_plane p4[4];
         for (unsigned i = 0; i < 4; ++i) {
            assert(hk_dead_clear_plane_init_zs(
               &dev, &z6, VK_IMAGE_ASPECT_DEPTH_BIT, 2 + i, &ds_one, 0, false,
               &p4[i]));
         }

         static struct hk_cmd_buffer cbs[5];
         for (unsigned i = 0; i < 5; ++i)
            init_cmd(&cbs[i], &dev);
         struct hk_cs cs_clear, cs_casc[4];
         struct hk_image_view views[4];
         union test_dead_clear_storage dc_storage;

         init_vdm_cs(&cbs[0], &cs_clear, 1, HK_SYNC_GFX, 1024, 1024);
         cs_clear.cr.layers = 4;
         cs_clear.cr.process_empty_tiles = true;
         cs_clear.cr.depth.buffer = p4[0].lo;
         cs_clear.cr.depth.meta = p4[0].meta_lo;
         agx_pack(&cs_clear.cr.zls_control, ZLS_CONTROL, cfg) {
            cfg.z_store = true;
         }
         for (unsigned i = 0; i < 4; ++i) {
            add_vdm_att(&cs_clear, p4[i].lo, p4[i].hi);
            add_vdm_att(&cs_clear, p4[i].meta_lo, p4[i].meta_hi);
         }
         cs_clear.dead_clear =
            make_dead_clear_info(&dc_storage, &cbs[0], &cs_clear, p4, 4);
         cbs[0].cclear.dead_clears = cs_clear.dead_clear;
         hk_zclear_note_clear_aspect_sync(
            &cbs[0], &z6, VK_IMAGE_ASPECT_DEPTH_BIT, 2, 4, &ds_one, false, true,
            0, false, 0, false);

         setup_z16_cascade_consumer(&cbs[1], &cs_casc[0], &z6, &views[0], 2,
                                    1024, 1024, true, true, 1);
         /* Transition ONLY layer 2 to SHADER_READ_ONLY_OPTIMAL AFTER cb1
          * consumed it: layers 3..5 are disjoint so candidate stays alive. */
         VkImageMemoryBarrier2 l2_ro = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image = hk_image_to_handle(&z6),
            .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 2, 1},
         };
         VkDependencyInfo l2_dep = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &l2_ro,
         };
         hk_cclear_note_barrier(&cbs[1], &l2_dep);

         for (unsigned i = 1; i < 4; ++i) {
            setup_z16_cascade_consumer(&cbs[1 + i], &cs_casc[i], &z6, &views[i],
                                       2 + i, 1024, 1024, true, true, 1);
         }

         struct vk_command_buffer *vk_cbs[5];
         for (unsigned i = 0; i < 5; ++i)
            vk_cbs[i] = &cbs[i].vk;
         hk_zclear_resolve(&dev, vk_cbs, 5, true);
         struct vk_queue_submit sub = {
            .command_buffer_count = 5,
            .command_buffers = vk_cbs,
         };
         bool strip[5] = {0}, pet[5] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 5, strip, pet);
         assert(n == 1 && strip[0] && pet[1] && pet[2] && pet[3] && pet[4]);
      }

      /* 5. 64-plane uint64_t bitmask boundary (bit 63) + 65-layer refusal. */
      {
         struct hk_device_memory mem64;
         struct agx_bo bo64;
         struct agx_va va64;
         init_mem(&mem64, &bo64, &va64, UINT64_C(0x200000000),
                  UINT64_C(0x100000000));
         struct hk_image z64;
         init_z16_array_image(&z64, &mem64, 0, 256, 256, 64, false);
         z64.planes[0].layout.layer_stride_B = UINT64_C(0x100000);
         z64.planes[0].layout.size_B = 64 * UINT64_C(0x100000);
         z64.planes[0].layout.level_offsets_B[1] = UINT64_C(0x100000);

         struct hk_dead_clear_plane p64[64];
         for (unsigned l = 0; l < 64; ++l) {
            assert(hk_dead_clear_plane_init_zs(
               &dev, &z64, VK_IMAGE_ASPECT_DEPTH_BIT, l, &ds_one, 0, false,
               &p64[l]));
         }

         static struct hk_cmd_buffer cb;
         init_cmd(&cb, &dev);
         static struct hk_cs cs_clear, cs_cons[64];
         struct hk_image_view views[64];
         union test_dead_clear_storage dc_storage;

         init_vdm_cs(&cb, &cs_clear, 1, HK_SYNC_GFX, 256, 256);
         cs_clear.cr.layers = 65;
         assert(!hk_dead_clear_cs_eligible_ex(&cs_clear, true));
         cs_clear.cr.layers = 64;
         assert(hk_dead_clear_cs_eligible_ex(&cs_clear, true));
         cs_clear.cr.process_empty_tiles = true;
         cs_clear.cr.depth.buffer = p64[0].lo;
         agx_pack(&cs_clear.cr.zls_control, ZLS_CONTROL, cfg) {
            cfg.z_store = true;
         }
         cs_clear.dead_clear =
            make_dead_clear_info(&dc_storage, &cb, &cs_clear, p64, 64);
         cb.cclear.dead_clears = cs_clear.dead_clear;

         for (unsigned l = 0; l < 64; ++l) {
            setup_z16_cascade_consumer(&cb, &cs_cons[l], &z64, &views[l], l,
                                       256, 256, false, true, 2 + l);
         }

         struct vk_command_buffer *vk_cbs[1] = {&cb.vk};
         struct vk_queue_submit sub = {
            .command_buffer_count = 1,
            .command_buffers = vk_cbs,
         };
         bool strip[65] = {0}, pet[65] = {0};
         const unsigned n = hk_queue_select_dead_clear_vdms(
            &dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 65, strip, pet);
         assert(n == 1 && strip[0]);
         for (unsigned l = 0; l < 64; ++l)
            assert(!strip[1 + l] && pet[1 + l]);
      }
   }
}

/* Verify dead-clear plane-VA disambiguation when a UAB compute image collides
 * on the exact same hk_sync_image_bloom() bucket as a cleared attachment:
 *   - Positive: distinct plane VAs allow dead-clear stripping despite Bloom
 *     bucket collision.
 *   - Negative: true VA match, incomplete VA list, non-UAB base Bloom hit, or
 *     in-flight writer / mismatched alloc_id all fail closed. */
static void
test_select_uab_dead_clear_plane_va_disambiguation(void)
{
   enum {
      MODE_POS_COLLIDE_VA_DISJOINT = 0,
      MODE_NEG_VA_MATCH,
      MODE_NEG_VA_INCOMPLETE,
      MODE_NEG_BASE_BLOOM_HIT,
      MODE_NEG_ACTIVE_WRITER,
      MODE_NEG_ALLOC_MISMATCH,
      MODE_COUNT,
   };

   struct test_va_disambig_fixture {
      struct hk_device dev;
      struct hk_device_memory mem;
      struct agx_bo bo;
      struct agx_va va;
      struct agx_aurora_v2_state aurora_v2;
      struct hk_image img_clear, img_uab, img_zs;
      struct hk_image_view view_clear, view_uab;
      struct hk_descriptor_set_layout uab_layout;
      struct hk_descriptor_set uab_set;
      struct hk_cmd_buffer cb;
      struct hk_cs prod_cs, comp_cs, cons_cs;
      union test_dead_clear_storage dc_storage;
      struct hk_cclear_pass pass_cons;
      struct hk_bg_eot progs_cons[3];
   };

   const uint32_t w = 512, h = 512;
   const uint64_t base_va = UINT64_C(0x100000000);
   const uint64_t hit_bloom = hk_sync_image_bloom(base_va);
   uint64_t collide_off = 0;
   for (uint64_t off = UINT64_C(0x2000000); off < UINT64_C(0x18000000);
        off += UINT64_C(0x10000)) {
      if (hk_sync_image_bloom(base_va + off) == hit_bloom) {
         collide_off = off;
         break;
      }
   }
   assert(collide_off != 0);

   struct test_va_disambig_fixture *fx = calloc(1, sizeof(*fx));
   assert(fx != NULL);

   for (unsigned mode = 0; mode < MODE_COUNT; ++mode) {
      memset(fx, 0, sizeof(*fx));
      init_dev(&fx->dev, AGX_CHIP_G16G, DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES);
      fx->aurora_v2.info.feat_compat = DRM_AURORA_FEAT_RENDER_ATTACHMENTS;
      fx->dev.dev.aurora_v2 = &fx->aurora_v2;
      init_mem(&fx->mem, &fx->bo, &fx->va, base_va, UINT64_C(0x20000000));

      init_color_image(&fx->img_clear, &fx->view_clear, &fx->mem, 0, w, h, 1,
                       1, false);
      init_color_image(&fx->img_uab, &fx->view_uab, &fx->mem, collide_off, w,
                       h, 1, 1, false);
      assert(fx->img_clear.planes[0].addr != fx->img_uab.planes[0].addr);
      assert(hk_image_att_bloom(&fx->img_clear.vk) == hit_bloom);
      assert(hk_image_att_bloom(&fx->img_uab.vk) == hit_bloom);

      /* Also verify ZS init populates plane_vas cleanly. */
      init_z16_array_image(&fx->img_zs, &fx->mem, UINT64_C(0x18000000), w, h,
                           1, false);
      struct hk_dead_clear_plane zs_plane;
      const VkClearDepthStencilValue ds_val = {.depth = 1.0f, .stencil = 0};
      assert(hk_dead_clear_plane_init_zs(&fx->dev, &fx->img_zs,
                                         VK_IMAGE_ASPECT_DEPTH_BIT, 0, &ds_val,
                                         fx->dev.image_va_alias_gen, false,
                                         &zs_plane));
      assert(zs_plane.plane_va_count == 1 &&
             zs_plane.plane_vas[0] == fx->img_zs.planes[0].addr);

      const VkClearColorValue c0 = {.uint32 = {1, 2, 3, 4}};
      fx->uab_layout.has_update_after_bind = true;
      fx->uab_layout.has_uab_cs_images = true;
      fx->uab_set.layout = &fx->uab_layout;
      fx->uab_set.alloc_id = 91;
      fx->uab_set.uab_cs_img_gen = 4;

      init_cmd(&fx->cb, &fx->dev);
      init_vdm_cs(&fx->cb, &fx->prod_cs, 1, HK_SYNC_GFX, w, h);
      fx->prod_cs.sync.att_bloom = hit_bloom;
      struct hk_dead_clear_plane plane;
      assert(hk_dead_clear_plane_init_color(&fx->dev, &fx->img_clear, 0,
                                            PIPE_FORMAT_R32_UINT, &c0,
                                            fx->dev.image_va_alias_gen, true,
                                            &plane));
      assert(plane.plane_va_count == 1 &&
             plane.plane_vas[0] == fx->img_clear.planes[0].addr);
      plane.uab_layout_hidden = true;
      add_vdm_att(&fx->prod_cs, plane.lo, plane.hi);
      fx->prod_cs.dead_clear =
         make_dead_clear_info(&fx->dc_storage, &fx->cb, &fx->prod_cs, &plane,
                              1);
      fx->cb.cclear.dead_clears = fx->prod_cs.dead_clear;

      hk_cclear_fills_begin(&fx->cb);
      hk_cclear_note_clear_layer_sync(&fx->cb, &fx->img_clear, 0,
                                      PIPE_FORMAT_R32_UINT, &c0, false, true,
                                      0, false, fx->dev.image_va_alias_gen,
                                      true);
      hk_cclear_fills_end(&fx->cb);

      VkImageMemoryBarrier2 ro_bar = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
         .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = hk_image_to_handle(&fx->img_clear),
         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
      };
      VkDependencyInfo ro_dep = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .imageMemoryBarrierCount = 1,
         .pImageMemoryBarriers = &ro_bar,
      };
      hk_cclear_note_barrier(&fx->cb, &ro_dep);

      init_cdm_cs(&fx->cb, &fx->comp_cs, 2, HK_SYNC_COMPUTE);
      fx->comp_cs.stats.cmds = 1;
      fx->comp_cs.sync.cdm_img_access_cmds = 1;
      fx->comp_cs.sync.cdm_img_access_bloom = UINT64_MAX;
      fx->comp_cs.sync.cdm_access_uab_base_bloom =
         (mode == MODE_NEG_BASE_BLOOM_HIT) ? hit_bloom : 0;
      assert(hk_sync_uab_set_list_add(
         &fx->comp_cs.sync.cdm_access_uab_img_sets, &fx->uab_set,
         fx->uab_set.alloc_id));

      init_vdm_cs(&fx->cb, &fx->cons_cs, 3, HK_SYNC_GFX, w, h);
      fx->cons_cs.stats.cmds = 2;
      fx->cons_cs.g17p_primitive_bound = 4;
      fx->cons_cs.eot_stored_mask = 0x1;
      fx->cons_cs.eot_full_stored_mask = 0x1;
      fx->cons_cs.sync.att_bloom = hit_bloom;
      fx->cons_cs.m5_read_img_view_bloom = UINT64_MAX;
      fx->cons_cs.sync.read_img_bloom = UINT64_MAX;
      add_vdm_att(&fx->cons_cs, plane.lo, plane.hi);
      struct hk_image_view *vs[1] = {&fx->view_clear};
      const uint8_t rts[1] = {0};
      setup_consumer_cclear(&fx->cb, &fx->cons_cs, &fx->pass_cons,
                            fx->progs_cons, 1, vs, rts, w, h);

      /* Populate UAB compute image bloom + exact plane VA after record. */
      __atomic_store_n(&fx->uab_set.uab_cs_img_bloom, hit_bloom,
                       __ATOMIC_SEQ_CST);
      fx->uab_set.uab_cs_img_vas.va[0] =
         (mode == MODE_NEG_VA_MATCH) ? fx->img_clear.planes[0].addr
                                     : fx->img_uab.planes[0].addr;
      fx->uab_set.uab_cs_img_vas.incomplete = (mode == MODE_NEG_VA_INCOMPLETE);
      if (mode == MODE_NEG_ACTIVE_WRITER)
         fx->uab_set.uab_cs_img_writers = 1;
      if (mode == MODE_NEG_ALLOC_MISMATCH)
         fx->uab_set.alloc_id = 92;

      const bool va_disjoint = hk_sync_cdm_uab_access_disjoint_from_plane_vas(
         &fx->comp_cs, plane.plane_vas, plane.plane_va_count, plane.att_bloom,
         hit_bloom);
      assert(va_disjoint == (mode == MODE_POS_COLLIDE_VA_DISJOINT));

      struct vk_command_buffer *vk_cbs[1] = {&fx->cb.vk};
      hk_cclear_resolve(vk_cbs, 1, true);
      assert(fx->pass_cons.chosen != NULL && fx->pass_cons.chosen_rts == 0x1);

      struct vk_queue_submit sub = {
         .command_buffer_count = 1,
         .command_buffers = vk_cbs,
      };
      bool strip[3] = {0}, pet[3] = {0};
      const unsigned n = hk_queue_select_dead_clear_vdms(
         &fx->dev, &sub, NULL, true, 0, NULL, 0, NULL, NULL, 3, strip, pet);
      if (mode == MODE_POS_COLLIDE_VA_DISJOINT) {
         assert(n == 1 && strip[0] && !strip[1] && pet[2]);
      } else {
         assert(n == 0 && !strip[0] && !strip[1] && !strip[2]);
      }
   }
   free(fx);
}

int
main(void)
{
   test_sync_strip_leading_and_pre_vdm_clamp();
   test_sync_strip_preserves_prior_submit_wait_across_cdm_and_tails();
   test_sync_strip_transitive_cdm_ta_split_and_fused_compose();
   test_select_multi_rt_split_consumers_and_post_barrier();
   test_select_cubemap_color_depth_stencil();
   test_select_negative_hazards();
   test_select_z16_rounding_and_subrect_z_elided();
   test_select_normal_cdm_incomplete_and_exposure_filters();
   test_general_cdm_unknown_and_waw_hazards();
   test_select_uab_layout_hidden_dead_clear();
   test_select_multilayer_z16_shadow_cascades();
   test_select_uab_dead_clear_plane_va_disambiguation();
   printf("test-hk-dead-clear-vdm: PASS\n");
   return 0;
}
