/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Recorded-dependency tracking for Honeykrisp control streams. The design is
 * described in hk_sync.h.
 */
#include "hk_sync.h"
#include "hk_sync_dag.h"
#include "util/cache_ops.h"
#include "util/u_atomic.h"

#include <stdio.h>
#include <inttypes.h>
#include <string.h>
#include <strings.h>

#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_pass_merge.h"
#include "hk_query_oq.h"
#include "hk_queue.h"
#include "vk_format.h"

#include "agx_chip.h"
#include "agx_vdm_barrier_core.h"
#include "libagx_dgc.h"

#include "drm-uapi/asahi_drm.h"
#include "util/bitscan.h"
#include "util/list.h"
#include "util/u_debug.h"
#include "util/log.h"

static inline void
dep_max(struct hk_sync_dep *a, const struct hk_sync_dep *b)
{
   if (!b->cut && !b->prior)
      return;
   if (b->cut)
      a->cut = hk_sync_later(a->cut, b->cut);
   if (b->prior)
      hk_sync_dep_merge_prior(a, b->prior, b->rpack_vdm_img_bloom);
}

static inline uint16_t
full_kinds(uint16_t kinds)
{
   return hk_sync_full_kinds(kinds);
}

/* The classes a stream's own dependency on the kinds in prior chains with. A
 * layout transition also waits for earlier transfer work that is in no
 * barrier's first scope (brl_sync_transition_prepare()), so its brl_carry
 * names its chains instead. */
static inline uint16_t
stream_chain(const struct hk_cs *cs, uint16_t prior)
{
   return cs->sync.brl_transition ? 0 : hk_sync_chain_kinds(prior);
}

/* The destination classes whose carried requirements a submission adds to a
 * stream's requirement (hk_sync_stream::brl_carry). */
static inline uint16_t
stream_carry(const struct hk_cs *cs)
{
   return hk_sync_stream_carry(&cs->sync, cs->sync.kind);
}

/* The same with the chains of the stream's own dependencies, as a layout
 * transition's brl_carry names them. */
static inline uint16_t
stream_carry_chains(const struct hk_cs *cs)
{
   uint16_t carry = stream_carry(cs);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      carry |= stream_chain(cs, cs->sync.dep[sq].prior);
   return carry;
}

static inline uint16_t
sync_last_mask(const struct hk_sync_state *st, unsigned sq)
{
   return st->masks_tracked ? st->last_mask[sq]
                            : BITFIELD_MASK(HK_SYNC_NUM_KINDS);
}

static inline uint16_t
sync_req_mask(const struct hk_sync_state *st, unsigned sq)
{
   return st->masks_tracked ? st->req_mask[sq]
                            : BITFIELD_MASK(HK_SYNC_NUM_KINDS);
}

static inline void
sync_req_dep_max(struct hk_sync_state *st, unsigned k, unsigned sq,
                 const struct hk_sync_dep *src)
{
   if (src->cut || src->prior) {
      dep_max(&st->req[k][sq], src);
      st->req_mask[sq] |= BITFIELD_BIT(k);
   }
}

static inline void
req_collect_mask(const struct hk_cmd_buffer *cmd, uint16_t mask,
                 struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   struct hk_sync_dep d0 = {0};
   struct hk_sync_dep d1 = {0};
   const struct hk_sync_dep (*req)[HK_SYNC_NUM_SQ] = cmd->sync.req;

   const uint16_t m0 = mask & sync_req_mask(&cmd->sync, HK_SYNC_VDM);
   u_foreach_bit(k, m0) {
      const struct hk_sync_dep *d = &req[k][HK_SYNC_VDM];
      if (d->cut || d->prior)
         dep_max(&d0, d);
   }
   const uint16_t m1 = mask & sync_req_mask(&cmd->sync, HK_SYNC_CDM);
   u_foreach_bit(k, m1) {
      const struct hk_sync_dep *d = &req[k][HK_SYNC_CDM];
      if (d->cut || d->prior)
         dep_max(&d1, d);
   }

   const uint16_t pass_mask =
      cmd->sync.in_pass ? (mask & cmd->sync.pass_req_mask) : 0;
   if (unlikely(pass_mask)) {
      const struct hk_sync_dep (*pass_req)[HK_SYNC_NUM_SQ] = cmd->sync.pass_req;
      u_foreach_bit(k, pass_mask) {
         const struct hk_sync_dep *row = pass_req[k];
         if (row[HK_SYNC_VDM].cut || row[HK_SYNC_VDM].prior)
            dep_max(&d0, &row[HK_SYNC_VDM]);
         if (row[HK_SYNC_CDM].cut || row[HK_SYNC_CDM].prior)
            dep_max(&d1, &row[HK_SYNC_CDM]);
      }
   }

   dep[HK_SYNC_VDM] = d0;
   dep[HK_SYNC_CDM] = d1;
}

/* The graphics requirements that are deferred until the work that needs them
 * is known (att_barrier_vdm, barrier_skip, explicit COMPUTE -> graphics
 * read-only image barriers), whole: for work that may write any memory or
 * record timestamps/queries. */
static void
dep_add_deferred(const struct hk_cmd_buffer *cmd,
                 struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   const struct hk_sync_state *st = &cmd->sync;
   dep[HK_SYNC_VDM].cut =
      hk_sync_later(dep[HK_SYNC_VDM].cut, st->att_barrier_vdm);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      dep[sq].cut = hk_sync_later(dep[sq].cut, st->barrier_skip[sq]);
   if (st->cdm_ro_img_barrier_exec_count) {
      dep[HK_SYNC_CDM].cut =
         hk_sync_later(dep[HK_SYNC_CDM].cut,
                       st->cdm_ro_img_barrier_exec_max_cdm);
      dep[HK_SYNC_CDM].prior |= st->cdm_ro_img_barrier_exec_prior;
   }
}

/* The requirement on the next stream of the given kinds: the union over the
 * kinds, since a stream that does several kinds of work waits for all of
 * them. */
static void
req_for_kinds(const struct hk_cmd_buffer *cmd, uint16_t kinds,
              struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   req_collect_mask(cmd, full_kinds(kinds), dep);
   if (kinds & (HK_SYNC_STAMP | HK_SYNC_QRESET))
      dep_add_deferred(cmd, dep);
   if ((kinds & (HK_SYNC_STAMP | HK_SYNC_QRESET)) ||
       (kinds & HK_SYNC_ALL) == HK_SYNC_ALL)
      dep_max(&dep[HK_SYNC_VDM], &cmd->sync.req_cdm_vdm_ta);
}

/* The requirement on the next stream of exactly the given destination
 * classes. */
static void
req_for_mask(const struct hk_cmd_buffer *cmd, uint16_t mask,
             struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   req_collect_mask(cmd, mask, dep);
}

/* The part of req_for_kinds() a render's vertex (tiling) half needs: not the
 * fragment-only requirements. */
static void
req_for_kinds_ta(const struct hk_cmd_buffer *cmd, uint16_t kinds,
                 struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   req_collect_mask(cmd, kinds, dep);
}

void
hk_sync_reset(struct hk_cmd_buffer *cmd)
{
   static_assert(offsetof(struct hk_sync_state, stamp_copy_count) <
                    offsetof(struct hk_sync_state, stamp_copies) &&
                 offsetof(struct hk_sync_state, pass_fp_count) <
                    offsetof(struct hk_sync_state, stamp_copies) &&
                 offsetof(struct hk_sync_state, xfer_write_count) <
                    offsetof(struct hk_sync_state, stamp_copies) &&
                 offsetof(struct hk_sync_state, frag_img_barrier_count) <
                    offsetof(struct hk_sync_state, stamp_copies) &&
                 offsetof(struct hk_sync_state, cdm_ro_img_barrier_count) <
                    offsetof(struct hk_sync_state, stamp_copies) &&
                 offsetof(struct hk_sync_state, def_buf_barrier_count) <
                    offsetof(struct hk_sync_state, stamp_copies),
                 "count guards must sit in the zeroed hk_sync_state prefix");
   static_assert(offsetof(struct hk_sync_state, pass_fp) >
                    offsetof(struct hk_sync_state, stamp_copies) &&
                 offsetof(struct hk_sync_state, xfer_writes) >
                    offsetof(struct hk_sync_state, pass_fp) &&
                 offsetof(struct hk_sync_state, frag_img_barriers) >
                    offsetof(struct hk_sync_state, xfer_writes) &&
                 offsetof(struct hk_sync_state, cdm_ro_img_barriers) >
                    offsetof(struct hk_sync_state, frag_img_barriers) &&
                 offsetof(struct hk_sync_state, def_buf_barriers) >
                    offsetof(struct hk_sync_state, cdm_ro_img_barriers),
                 "count-guarded arrays must stay at the tail of hk_sync_state");
   memset(&cmd->sync, 0, offsetof(struct hk_sync_state, stamp_copies));
   cmd->sync.masks_tracked = true;
   util_dynarray_clear(&cmd->sync_pass_records);
   cmd->sync_pass_records_monotonic = true;
   cmd->sync_pass_has_cdm = false;
}

#define TILE_BUCKETS 256
#define TILE_INDEX_NONE UINT32_MAX
#define HK_SYNC_RECENT_LIVE_SMALL 8u

/* Buckets only narrow candidates. The full predicate still checks image,
 * level, layers, preservation and tile overlap after hash collisions. */
static unsigned
tile_bucket(const struct hk_sync_footprint *fp)
{
   const uintptr_t image = (uintptr_t)fp->image;
   return ((image >> 4) ^ (image >> 12) ^ (fp->level * 0x9e3779b9u)) &
          (TILE_BUCKETS - 1);
}

/* 2-bit bloom signature derived purely from tile_bucket(fp) (i.e. image +
 * mip level). Since footprints_share_tile() requires identical image and
 * level, any conflicting live entry guarantees (bloom & mask) == mask. */
static inline uint64_t
tile_bloom_mask(const struct hk_sync_footprint *fp)
{
   const unsigned b = tile_bucket(fp);
   return (UINT64_C(1) << (b & 63u)) |
          (UINT64_C(1) << (((b >> 2) ^ (b << 3)) & 63u));
}

struct recent_tile_index {
   uint16_t head[TILE_BUCKETS];
   uint16_t next[HK_SYNC_RECENT_FOOTPRINTS];
};

static inline bool
va_ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1)
{
   return a0 < a1 && b0 < b1 && a0 < b1 && b0 < a1;
}

/* Tile hazards: see hk_sync.h. Split depth/stencil images share one VkImage
 * pointer across distinct plane GPU VA spans; when both footprints have exact
 * complete-plane VA spans that are disjoint, they touch separate planes and
 * cannot share a tile. */
static bool
footprints_share_tile(const struct hk_sync_footprint *a,
                      const struct hk_sync_footprint *b)
{
   if (a->image != b->image || !(a->preserve || b->preserve) ||
       a->level != b->level ||
       a->layer0 >= b->layer1 || b->layer0 >= a->layer1 ||
       a->cx0 > b->cx1 || b->cx0 > a->cx1 ||
       a->cy0 > b->cy1 || b->cy0 > a->cy1)
      return false;

   if (a->va_exact && b->va_exact &&
       !va_ranges_overlap(a->va_start, a->va_end, b->va_start, b->va_end))
      return false;

   return true;
}

/* Whether two footprints that share a tile share it only through a load:
 * both cover whole tiles of every layer they name, so neither pass writes
 * back a tile it does not own whole, and the later one reads what the
 * earlier one stored. */
static bool
footprints_whole_tiles(const struct hk_sync_footprint *a,
                       const struct hk_sync_footprint *b)
{
   return !a->partial && !b->partial;
}

/* Exact attachment overlap for pure COLOR_ATTACHMENT_OUTPUT ->
 * COLOR_ATTACHMENT_OUTPUT memory barriers: covers RAW, WAR, and WAW
 * regardless of preserve/load state. Two footprints on the same image plane
 * use exact subresource byte spans (data + compression metadata from
 * hk_attachment_plane_spans()) when present—so uncompressed mip tails of a
 * compressed image conservatively overlap compressed mips of the same layer—
 * fail closed if only one side has spans, and otherwise fall back to level +
 * layer overlap; footprints on different images or planes overlap iff their
 * complete plane GPU VA spans intersect. */
static bool
footprints_overlap_att(const struct hk_sync_footprint *a,
                       const struct hk_sync_footprint *b)
{
   if (!a->va_exact || !b->va_exact)
      return true;
   if (a->image == b->image && a->va_start == b->va_start &&
       a->va_end == b->va_end) {
      const bool a_has_sub = a->sub_va_end > a->sub_va_start;
      const bool b_has_sub = b->sub_va_end > b->sub_va_start;
      if (a_has_sub && b_has_sub) {
         return va_ranges_overlap(a->sub_va_start, a->sub_va_end,
                                  b->sub_va_start, b->sub_va_end) ||
                va_ranges_overlap(a->sub_va_start, a->sub_va_end,
                                  b->meta_va_start, b->meta_va_end) ||
                va_ranges_overlap(a->meta_va_start, a->meta_va_end,
                                  b->sub_va_start, b->sub_va_end) ||
                va_ranges_overlap(a->meta_va_start, a->meta_va_end,
                                  b->meta_va_start, b->meta_va_end);
      }
      if (a_has_sub != b_has_sub)
         return true;
      return a->level == b->level && a->layer0 < b->layer1 &&
             b->layer0 < a->layer1;
   }
   return a->va_start < b->va_end && b->va_start < a->va_end;
}

void
hk_sync_pass_footprint_va_spans_aspect(
   struct hk_cmd_buffer *cmd, const void *image, uint32_t level,
   uint32_t layer0, uint32_t layer1, uint32_t level_width,
   uint32_t level_height, VkRect2D area, bool preserve_layers,
   bool preserve_load, bool va_exact, bool war_eligible,
   bool shader_read_layout, bool is_zs, bool is_stencil, uint64_t va_start,
   uint64_t va_end, uint64_t sub_va_start, uint64_t sub_va_end,
   uint64_t meta_va_start, uint64_t meta_va_end)
{
   struct hk_sync_state *st = &cmd->sync;
   const int64_t w = level_width, h = level_height;
   const int64_t x0 = MAX2((int64_t)area.offset.x, 0);
   const int64_t y0 = MAX2((int64_t)area.offset.y, 0);
   const int64_t x1 = MIN2((int64_t)area.offset.x + area.extent.width, w);
   const int64_t y1 = MIN2((int64_t)area.offset.y + area.extent.height, h);
   const int64_t cell = 1 << HK_SYNC_TILE_CELL_LOG2;

   if (!va_exact || va_end <= va_start)
      st->pass_fp_exact = false;

   if (!image || layer1 <= layer0 || x1 <= x0 || y1 <= y0) {
      if (image)
         st->pass_fp_exact = false;
      return;
   }

   /* Retain complete writes too: a later sparse multiview pass may reload
    * and store these layers even though its API writes are disjoint. */
   const bool partial = preserve_layers || x0 % cell || y0 % cell ||
                        (x1 % cell && x1 != w) ||
                        (y1 % cell && y1 != h);

   assert(st->pass_fp_count < HK_SYNC_MAX_PASS_FOOTPRINTS);
   if (st->pass_fp_count >= HK_SYNC_MAX_PASS_FOOTPRINTS) {
      st->pass_fp_exact = false;
      return;
   }

   const bool exact = va_exact && va_end > va_start;
   const bool has_sub = exact && sub_va_end > sub_va_start;
   const bool has_meta = has_sub && meta_va_end > meta_va_start;

   st->pass_fp[st->pass_fp_count++] = (struct hk_sync_footprint){
      .preserve = partial || preserve_load,
      .partial = partial,
      .va_exact = exact,
      .war_eligible = war_eligible,
      .shader_read_layout = shader_read_layout,
      .is_zs = is_zs,
      .is_stencil = is_zs && is_stencil,
      .image = image,
      .level = level,
      .layer0 = layer0,
      .layer1 = layer1,
      .cx0 = (int32_t)(x0 >> HK_SYNC_TILE_CELL_LOG2),
      .cx1 = (int32_t)((x1 - 1) >> HK_SYNC_TILE_CELL_LOG2),
      .cy0 = (int32_t)(y0 >> HK_SYNC_TILE_CELL_LOG2),
      .cy1 = (int32_t)((y1 - 1) >> HK_SYNC_TILE_CELL_LOG2),
      .va_start = exact ? va_start : 0,
      .va_end = exact ? va_end : 0,
      .sub_va_start = has_sub ? sub_va_start : 0,
      .sub_va_end = has_sub ? sub_va_end : 0,
      .meta_va_start = has_meta ? meta_va_start : 0,
      .meta_va_end = has_meta ? meta_va_end : 0,
   };
}

void
hk_sync_pass_footprint_va_spans_ex(
   struct hk_cmd_buffer *cmd, const void *image, uint32_t level,
   uint32_t layer0, uint32_t layer1, uint32_t level_width,
   uint32_t level_height, VkRect2D area, bool preserve_layers,
   bool preserve_load, bool va_exact, bool war_eligible,
   bool shader_read_layout, bool is_zs, uint64_t va_start, uint64_t va_end,
   uint64_t sub_va_start, uint64_t sub_va_end, uint64_t meta_va_start,
   uint64_t meta_va_end)
{
   hk_sync_pass_footprint_va_spans_aspect(
      cmd, image, level, layer0, layer1, level_width, level_height, area,
      preserve_layers, preserve_load, va_exact, war_eligible,
      shader_read_layout, is_zs, false, va_start, va_end, sub_va_start,
      sub_va_end, meta_va_start, meta_va_end);
}

void
hk_sync_pass_footprint_va_spans(struct hk_cmd_buffer *cmd, const void *image,
                                uint32_t level, uint32_t layer0,
                                uint32_t layer1, uint32_t level_width,
                                uint32_t level_height, VkRect2D area,
                                bool preserve_layers, bool preserve_load,
                                bool va_exact, bool war_eligible,
                                bool shader_read_layout, uint64_t va_start,
                                uint64_t va_end, uint64_t sub_va_start,
                                uint64_t sub_va_end, uint64_t meta_va_start,
                                uint64_t meta_va_end)
{
   hk_sync_pass_footprint_va_spans_ex(
      cmd, image, level, layer0, layer1, level_width, level_height, area,
      preserve_layers, preserve_load, va_exact, war_eligible,
      shader_read_layout, false, va_start, va_end, sub_va_start, sub_va_end,
      meta_va_start, meta_va_end);
}

void
hk_sync_pass_footprint_va_layout(struct hk_cmd_buffer *cmd, const void *image,
                                 uint32_t level, uint32_t layer0,
                                 uint32_t layer1, uint32_t level_width,
                                 uint32_t level_height, VkRect2D area,
                                 bool preserve_layers, bool preserve_load,
                                 bool va_exact, bool war_eligible,
                                 bool shader_read_layout, uint64_t va_start,
                                 uint64_t va_end)
{
   hk_sync_pass_footprint_va_spans(cmd, image, level, layer0, layer1,
                                   level_width, level_height, area,
                                   preserve_layers, preserve_load, va_exact,
                                   war_eligible, shader_read_layout, va_start,
                                   va_end, 0, 0, 0, 0);
}

void
hk_sync_pass_footprint_va(struct hk_cmd_buffer *cmd, const void *image,
                          uint32_t level, uint32_t layer0, uint32_t layer1,
                          uint32_t level_width, uint32_t level_height,
                          VkRect2D area, bool preserve_layers,
                          bool preserve_load, bool va_exact, uint64_t va_start,
                          uint64_t va_end)
{
   hk_sync_pass_footprint_va_layout(cmd, image, level, layer0, layer1,
                                    level_width, level_height, area,
                                    preserve_layers, preserve_load, va_exact,
                                    true, true, va_start, va_end);
}

void
hk_sync_pass_footprint(struct hk_cmd_buffer *cmd, const void *image,
                       uint32_t level, uint32_t layer0, uint32_t layer1,
                       uint32_t level_width, uint32_t level_height,
                       VkRect2D area, bool preserve_layers, bool preserve_load)
{
   hk_sync_pass_footprint_va(cmd, image, level, layer0, layer1, level_width,
                             level_height, area, preserve_layers, preserve_load,
                             false, 0, 0);
}

void
hk_sync_pass_footprint_inexact(struct hk_cmd_buffer *cmd)
{
   cmd->sync.pass_fp_exact = false;
}

/* Two renders that each write a tile whole need no wait between them: the
 * kernel runs the fragment work of this queue's renders in order, so the
 * later store lands last. A fill that stands in for an empty render's clear
 * is a compute job, and nothing orders a compute job against a render but a
 * wait. Without one, the fill can land on tiles a later pass already stored,
 * or an earlier pass can store over the fill. The footprints that name a
 * layer it writes therefore count as preserving: every pass that shares a
 * tile with them is ordered against the fill, in this command buffer, in
 * this submission and in later ones. A footprint of other layers of the
 * same level, bound through another view, is not written by the fill and
 * keeps the rule for renders. */
void
hk_sync_pass_fill(struct hk_cmd_buffer *cmd, const void *image, uint32_t level,
                  uint32_t layer0, uint32_t layer1)
{
   struct hk_sync_state *st = &cmd->sync;
   for (unsigned i = 0; i < st->pass_fp_count; ++i) {
      struct hk_sync_footprint *fp = &st->pass_fp[i];
      if (fp->image == image && fp->level == level && fp->layer0 < layer1 &&
          layer0 < fp->layer1)
         fp->preserve = true;
   }
}

void
hk_sync_pass_prune_zs_footprints_ex(struct hk_cmd_buffer *cmd,
                                    bool keep_stencil)
{
   struct hk_sync_state *st = &cmd->sync;
   unsigned kept = 0;
   for (unsigned i = 0; i < st->pass_fp_count; ++i) {
      if (!st->pass_fp[i].is_zs) {
         st->pass_fp[kept++] = st->pass_fp[i];
      } else if (keep_stencil && st->pass_fp[i].is_stencil) {
         struct hk_sync_footprint fp = st->pass_fp[i];
         fp.preserve = true;
         st->pass_fp[kept++] = fp;
      }
   }
   st->pass_fp_count = kept;
}

void
hk_sync_pass_prune_zs_footprints(struct hk_cmd_buffer *cmd)
{
   hk_sync_pass_prune_zs_footprints_ex(cmd, false);
}

bool
hk_sync_load_hazard_frag(const struct hk_device *dev)
{
   return dev && dev->load_hazard_frag;
}

bool
hk_sync_load_hazard_frag_cdm(const struct hk_device *dev)
{
   return dev && dev->load_hazard_frag_cdm;
}

static void
sync_pass_record_append(struct hk_cmd_buffer *cmd,
                        const struct hk_sync_footprint *fp,
                        struct hk_cs *first, struct hk_cs *last)
{
   if (cmd->sync_pass_records.size == 0) {
      cmd->sync_pass_records_monotonic = true;
      cmd->sync_pass_has_cdm = false;
   } else if (cmd->sync_pass_records_monotonic && last) {
      util_dynarray_foreach_reverse(&cmd->sync_pass_records,
                                    struct hk_sync_pass_record, prev) {
         if (!prev->last)
            continue;
         if (hk_sync_before(last, prev->last))
            cmd->sync_pass_records_monotonic = false;
         break;
      }
   }
   if (last && last->type == HK_CS_CDM)
      cmd->sync_pass_has_cdm = true;
   const struct hk_sync_pass_record rec = {
      .fp = *fp,
      .first = first,
      .last = last,
      .tile_bloom = tile_bloom_mask(fp),
   };
   util_dynarray_append(&cmd->sync_pass_records, rec);
}

void
hk_sync_pass_footprints_done(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   struct hk_cs *att_wait = NULL;
   if (st->att_barrier_vdm &&
       (!st->pass_fp_exact || !st->pass_fp_count || cmd->state.uses_events)) {
      att_wait = st->att_barrier_vdm;
   }
   if (!cmd->sync_pass_records.size || !st->pass_fp_count) {
      memset(st->pass_tile_wait, 0, sizeof(st->pass_tile_wait));
      memset(st->pass_tile_wait_frag, 0, sizeof(st->pass_tile_wait_frag));
      st->pass_att_wait = att_wait;
      return;
   }
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool frag_ok[HK_SYNC_NUM_SQ] = {
      [HK_SYNC_VDM] = hk_sync_load_hazard_frag(dev),
      [HK_SYNC_CDM] = hk_sync_load_hazard_frag_cdm(dev),
   };
   struct hk_cs *wait[HK_SYNC_NUM_SQ] = {0};
   struct hk_cs *frag[HK_SYNC_NUM_SQ] = {0};
   const bool check_att = st->att_barrier_vdm && !att_wait;
   uint64_t pass_sr_bloom = 0;
   uint64_t pass_tr_bloom = 0;
   uint64_t pass_tile_bloom = 0;
   bool pass_any_preserve = false;
   bool pass_any_partial = false;
   uint64_t pass_va_min = UINT64_MAX;
   uint64_t pass_va_max = 0;
   bool pass_all_va_exact = true;
   for (unsigned i = 0; i < st->pass_fp_count; ++i) {
      const struct hk_sync_footprint *fp = &st->pass_fp[i];
      pass_tile_bloom |= tile_bloom_mask(fp);
      pass_any_preserve |= fp->preserve;
      pass_any_partial |= fp->partial;
      if (check_att) {
         if (fp->va_exact) {
            pass_va_min = MIN2(pass_va_min, fp->va_start);
            pass_va_max = MAX2(pass_va_max, fp->va_end);
            if (fp->war_eligible) {
               const uint64_t fp_bloom = hk_sync_image_bloom(fp->va_start);
               if (fp->shader_read_layout)
                  pass_sr_bloom |= fp_bloom;
               if (st->att_transition_vdm &&
                   (st->att_transition_bloom & fp_bloom))
                  pass_tr_bloom |= fp_bloom;
            }
         } else {
            pass_all_va_exact = false;
         }
      }
   }
   const bool monotonic = cmd->sync_pass_records_monotonic;
   const bool has_cdm = cmd->sync_pass_has_cdm;
   util_dynarray_foreach_reverse(&cmd->sync_pass_records,
                                 struct hk_sync_pass_record, rec) {
      if (monotonic && wait[HK_SYNC_VDM] &&
          (!has_cdm || wait[HK_SYNC_CDM]) &&
          (!check_att || att_wait))
         break;
      if (!rec->last)
         continue;
      const unsigned sq = hk_sync_sq(rec->last);
      const bool need_tile =
         !wait[sq] || hk_sync_before(wait[sq], rec->last);
      const bool need_att =
         check_att && rec->last->type == HK_CS_VDM &&
         rec->last->sync.seq <= st->att_barrier_vdm->sync.seq &&
         (!att_wait || hk_sync_before(att_wait, rec->last));
      if (!need_tile && !need_att)
         continue;
      if (need_att) {
         uint64_t war_bloom = pass_sr_bloom;
         if (pass_tr_bloom &&
             rec->last->sync.seq <= st->att_transition_vdm->sync.seq)
            war_bloom |= pass_tr_bloom;
         if (rec->last->sync.read_img_bloom & war_bloom) {
            att_wait = hk_sync_later(att_wait, rec->last);
         } else if (!rec->fp.va_exact || !pass_all_va_exact ||
                    (rec->fp.va_start < pass_va_max &&
                     pass_va_min < rec->fp.va_end)) {
            for (unsigned i = 0; i < st->pass_fp_count; ++i) {
               if (footprints_overlap_att(&rec->fp, &st->pass_fp[i])) {
                  att_wait = hk_sync_later(att_wait, rec->last);
                  break;
               }
            }
         }
      }
      if (!need_tile)
         continue;
      if (!pass_any_preserve && !rec->fp.preserve)
         continue;
      if (rec->tile_bloom &&
          (pass_tile_bloom & rec->tile_bloom) != rec->tile_bloom)
         continue;
      if (frag_ok[sq] && frag[sq] && !hk_sync_before(frag[sq], rec->last) &&
          !rec->fp.partial && !pass_any_partial)
         continue;
      /* An earlier render or compute fill that shares only whole tiles with
       * the instance needs only the fragment half ordered
       * (hk_sync_stream_created()). */
      bool shares = false, whole = true;
      for (unsigned i = 0; i < st->pass_fp_count; ++i) {
         if (footprints_share_tile(&rec->fp, &st->pass_fp[i])) {
            shares = true;
            whole &= footprints_whole_tiles(&rec->fp, &st->pass_fp[i]);
         }
      }
      if (!shares)
         continue;
      if (frag_ok[sq] && whole)
         frag[sq] = hk_sync_later(frag[sq], rec->last);
      else
         wait[sq] = hk_sync_later(wait[sq], rec->last);
   }
   memcpy(st->pass_tile_wait, wait, sizeof(wait));
   /* A wait of both halves on a later stream of the same subqueue covers it. */
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      st->pass_tile_wait_frag[sq] =
         frag[sq] && (!wait[sq] || hk_sync_before(wait[sq], frag[sq]))
            ? frag[sq]
            : NULL;
   }
   st->pass_att_wait = att_wait;
}

/* Record the footprints of the pass instance that ends, with its streams. */
static void
pass_footprints_commit(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   struct hk_cs *first = st->pass_tile_first;
   struct hk_cs *last = st->pass_tile_last;

   if (st->pass_fp_count && first && last) {
      for (unsigned i = 0; i < st->pass_fp_count; ++i)
         sync_pass_record_append(cmd, &st->pass_fp[i], first, last);
   }

   st->pass_fp_count = 0;
   st->pass_fp_exact = false;
   memset(st->pass_tile_wait, 0, sizeof(st->pass_tile_wait));
   memset(st->pass_tile_wait_frag, 0, sizeof(st->pass_tile_wait_frag));
   st->pass_att_wait = NULL;
   st->pass_pre_gfx_wait = NULL;
   st->pass_tile_first = st->pass_tile_last = NULL;
}

static void
records_replace_stream(struct hk_cmd_buffer *cmd, struct hk_cs *from,
                       struct hk_cs *to, bool drop_singleton)
{
   bool replaced_last = false;
   util_dynarray_foreach(&cmd->sync_pass_records, struct hk_sync_pass_record,
                         rec) {
      if (drop_singleton && rec->first == from && rec->last == from) {
         rec->first = rec->last = NULL;
         continue;
      }
      if (rec->first == from)
         rec->first = to;
      if (rec->last == from) {
         rec->last = to;
         replaced_last = true;
      }
   }
   if (replaced_last) {
      if (to && to->type == HK_CS_CDM)
         cmd->sync_pass_has_cdm = true;
      if (!to || to->sync.seq != from->sync.seq ||
          to->sync.pre_seq != from->sync.pre_seq)
         cmd->sync_pass_records_monotonic = false;
   }
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (cmd->sync.pass_tile_wait[sq] == from)
         cmd->sync.pass_tile_wait[sq] = to;
   }
   if (cmd->sync.pass_pre_gfx_wait == from)
      cmd->sync.pass_pre_gfx_wait = to;
   if (cmd->sync.suspended_pre_gfx_wait == from)
      cmd->sync.suspended_pre_gfx_wait = to;
   /* A stream replaced during recording may no longer have the same whole-tile
    * guarantee: fail closed and wait on its replacement whole. */
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (cmd->sync.pass_tile_wait_frag[sq] == from) {
         cmd->sync.pass_tile_wait_frag[sq] = NULL;
         if (to) {
            const unsigned to_sq = hk_sync_sq(to);
            cmd->sync.pass_tile_wait[to_sq] =
               hk_sync_later(cmd->sync.pass_tile_wait[to_sq], to);
         }
      }
   }
   if (cmd->sync.pass_att_wait == from) {
      cmd->sync.pass_att_wait = NULL;
      if (to) {
         if (to->type == HK_CS_VDM) {
            cmd->sync.pass_att_wait = to;
         } else {
            const unsigned sq = hk_sync_sq(to);
            cmd->sync.pass_tile_wait[sq] =
               hk_sync_later(cmd->sync.pass_tile_wait[sq], to);
         }
      }
   }
   if (cmd->sync.pass_tile_first == from)
      cmd->sync.pass_tile_first = to;
   if (cmd->sync.pass_tile_last == from)
      cmd->sync.pass_tile_last = to;
   if (cmd->sync.suspended_last == from)
      cmd->sync.suspended_last = to;
}

/*
 * Stage classes. Graphics stages are the whole render pipeline; the driver
 * also runs geometry, tessellation and query bookkeeping for a render as
 * compute streams, and those are graphics work too (kind GFX on the compute
 * subqueue). Indirect parameter and conditional-rendering reads happen for
 * both draws and dispatches. Unknown bits are treated as every class.
 */
#define HK_SYNC_GFX_STAGES                                                     \
   (VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |                                     \
    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |                                    \
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |                      \
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |                   \
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |                             \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |                              \
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |                          \
    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |                                     \
    VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |                           \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |             \
    VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT |                     \
    VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |                                  \
    VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |                                  \
    VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |                                      \
    VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |                           \
    VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |                        \
    VK_PIPELINE_STAGE_2_SUBPASS_SHADER_BIT_HUAWEI |                            \
    VK_PIPELINE_STAGE_2_INVOCATION_MASK_BIT_HUAWEI |                           \
    VK_PIPELINE_STAGE_2_CLUSTER_CULLING_SHADER_BIT_HUAWEI)

#define HK_SYNC_COMPUTE_STAGES                                                 \
   (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |                                   \
    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |                           \
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |                 \
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |                  \
    VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT)

#define HK_SYNC_BOTH_STAGES                                                    \
   (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |                                    \
    VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT)

#define HK_SYNC_XFER_STAGES                                                    \
   (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |      \
    VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT |           \
    VK_PIPELINE_STAGE_2_CLEAR_BIT)

/* Host work is not GPU work. */
#define HK_SYNC_NO_STAGES (VK_PIPELINE_STAGE_2_HOST_BIT)

/* Graphics stages that only fragment work and attachment accesses execute
 * in: a destination scope restricted to them orders a render's fragment
 * half alone. */
#define HK_SYNC_FRAG_STAGES                                                    \
   (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |                             \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |                              \
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)

/* The other graphics stages by their place in the pipeline
 * (enum hk_sync_gfx_stage): vertex and index fetch, the shaders in front of
 * rasterization, and what follows it. */
#define HK_SYNC_VTX_INPUT_STAGES                                               \
   (VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |                                     \
    VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |                                      \
    VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT)

#define HK_SYNC_PRE_RASTER_STAGES                                              \
   (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |                                    \
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |                      \
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |                   \
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |                           \
    VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |                                  \
    VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |                                  \
    VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT)

#define HK_SYNC_RASTER_STAGES                                                  \
   (HK_SYNC_FRAG_STAGES |                                                      \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |             \
    VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT)

/* Graphics stages whose VDM work finishes at the TA (vertex/tiling) stamp,
 * before fragment shading runs. A barrier whose first scope names only these
 * graphics stages (with optional compute, transfer or host stages) and no
 * fragment/attachment access bits can order a compute consumer against
 * VDM.ta_stamp instead of VDM.frag_stamp. */
#define HK_SYNC_TA_ONLY_SRC_STAGES                                             \
   (HK_SYNC_BOTH_STAGES | HK_SYNC_VTX_INPUT_STAGES | HK_SYNC_PRE_RASTER_STAGES)

static inline bool
stage_src_is_vdm_ta_only(VkPipelineStageFlags2 src,
                         VkAccessFlags2 src_access)
{
   if (!(src & HK_SYNC_TA_ONLY_SRC_STAGES))
      return false;
   const VkPipelineStageFlags2 allowed =
      HK_SYNC_TA_ONLY_SRC_STAGES | HK_SYNC_COMPUTE_STAGES | HK_SYNC_XFER_STAGES |
      HK_SYNC_NO_STAGES | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   if (src & ~allowed)
      return false;
   const VkAccessFlags2 fs_only_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR |
      VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT;
   return (src_access & fs_only_access) == 0;
}

/* Every stage that is not graphics work or has a place in its pipeline. The
 * rest may stand anywhere in it: ALL_GRAPHICS, ALL_COMMANDS, unknown bits. */
#define HK_SYNC_PLACED_STAGES                                                  \
   (HK_SYNC_BOTH_STAGES | HK_SYNC_VTX_INPUT_STAGES |                           \
    HK_SYNC_PRE_RASTER_STAGES | HK_SYNC_RASTER_STAGES |                        \
    HK_SYNC_COMPUTE_STAGES | HK_SYNC_XFER_STAGES | HK_SYNC_NO_STAGES)

static uint16_t
stage_kinds(VkPipelineStageFlags2 stages, bool dst)
{
   uint16_t kinds = 0;

   if (stages & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
      return HK_SYNC_ALL;
   if (dst && (stages & HK_SYNC_GFX_STAGES) &&
       !(stages & HK_SYNC_GFX_STAGES & ~HK_SYNC_FRAG_STAGES))
      kinds |= HK_SYNC_GFX_FRAG;
   else if (stages & HK_SYNC_GFX_STAGES)
      kinds |= HK_SYNC_GFX;
   if (stages & HK_SYNC_COMPUTE_STAGES)
      kinds |= HK_SYNC_COMPUTE;
   if (stages & HK_SYNC_BOTH_STAGES)
      kinds |= HK_SYNC_GFX | HK_SYNC_COMPUTE;
   if (stages & HK_SYNC_XFER_STAGES)
      kinds |= HK_SYNC_XFER;

   const VkPipelineStageFlags2 known =
      HK_SYNC_GFX_STAGES | HK_SYNC_COMPUTE_STAGES | HK_SYNC_BOTH_STAGES |
      HK_SYNC_XFER_STAGES | HK_SYNC_NO_STAGES |
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   if (stages & ~known)
      kinds = HK_SYNC_ALL;
   if (kinds & HK_SYNC_GFX)
      kinds &= ~HK_SYNC_GFX_FRAG;
   if (dst && (stages & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT) &&
       !(kinds & HK_SYNC_COMPUTE))
      kinds |= HK_SYNC_GFX_INDIRECT;

   return kinds;
}

uint16_t
hk_sync_kinds_src(VkPipelineStageFlags2 stages)
{
   /* Vulkan 1.3, 7.1.2: in the first scope BOTTOM_OF_PIPE is ALL_COMMANDS
    * and TOP_OF_PIPE is NONE. */
   if (stages & VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)
      return HK_SYNC_ALL;
   return stage_kinds(stages & ~VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, false);
}

uint16_t
hk_sync_kinds_dst(VkPipelineStageFlags2 stages)
{
   /* And in the second scope TOP_OF_PIPE is ALL_COMMANDS, BOTTOM_OF_PIPE is
    * NONE. */
   if (stages & VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)
      return HK_SYNC_ALL;
   return stage_kinds(stages & ~VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, true);
}

bool
hk_sync_src_after_indirect(VkPipelineStageFlags2 stages)
{
   /* A first scope includes the logically earlier stages. Builds and copies of
    * acceleration structures and builds of micromaps are HK_SYNC_COMPUTE too,
    * but each is a pipeline of one stage: nothing comes before it. */
   const VkPipelineStageFlags2 single_stage =
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |
      VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT;
   return hk_sync_kinds_src(stages & ~single_stage) & HK_SYNC_COMPUTE;
}

/* The graphics stages in the groups that dependency chains tell apart, in the
 * order they run (HK_SYNC_CHAIN_GFX). A stage in none of them counts as all. */
#define HK_SYNC_CHAIN_INPUT_STAGES                                             \
   (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | HK_SYNC_VTX_INPUT_STAGES)

#define HK_SYNC_CHAIN_GEOM_STAGES                                              \
   (HK_SYNC_PRE_RASTER_STAGES & ~VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT)

#define HK_SYNC_CHAIN_FRAG_STAGES                                              \
   (HK_SYNC_FRAG_STAGES |                                                      \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR)

uint16_t
hk_sync_chain_src(VkPipelineStageFlags2 stages)
{
   const VkPipelineStageFlags2 input = HK_SYNC_CHAIN_INPUT_STAGES;
   const VkPipelineStageFlags2 geom = HK_SYNC_CHAIN_GEOM_STAGES;

   /* Draw indirect is the first stage of a dispatch too. It does not wait for
    * the compute shader, so as a first scope it stands for graphics alone. */
   const uint16_t other = hk_sync_kinds_src(
      stages & ~VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT);
   uint16_t src = other & HK_SYNC_XFER;
   if (other & HK_SYNC_COMPUTE)
      src |= HK_SYNC_CHAIN_COMPUTE;
   if (hk_sync_kinds_src(stages) & HK_SYNC_GFX)
      src |= HK_SYNC_CHAIN_INPUT;
   if (hk_sync_kinds_src(stages & ~input) & HK_SYNC_GFX)
      src |= HK_SYNC_CHAIN_GEOM;
   if (hk_sync_kinds_src(stages & ~(input | geom)) & HK_SYNC_GFX)
      src |= HK_SYNC_GFX_FRAG;
   return src;
}

uint16_t
hk_sync_chain_dst(VkPipelineStageFlags2 stages)
{
   const VkPipelineStageFlags2 geom = HK_SYNC_CHAIN_GEOM_STAGES;
   const VkPipelineStageFlags2 frag = HK_SYNC_CHAIN_FRAG_STAGES;
   const uint16_t gfx = HK_SYNC_GFX | HK_SYNC_GFX_FRAG;

   /* As a second scope draw indirect takes in the compute shader, and
    * ALL_GRAPHICS holds it. */
   if (stages & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT)
      stages |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
   const uint16_t kinds = hk_sync_kinds_dst(stages);
   uint16_t dst = kinds & HK_SYNC_XFER;
   if (kinds & HK_SYNC_COMPUTE)
      dst |= HK_SYNC_CHAIN_COMPUTE;
   if (kinds & gfx)
      dst |= HK_SYNC_GFX_FRAG;
   if (hk_sync_kinds_dst(stages & ~frag) & gfx)
      dst |= HK_SYNC_CHAIN_GEOM;
   if (hk_sync_kinds_dst(stages & ~(geom | frag)) & gfx)
      dst |= HK_SYNC_CHAIN_INPUT;
   return dst;
}

uint16_t
hk_sync_chain_classes(VkPipelineStageFlags2 stages)
{
   const uint16_t dst = hk_sync_chain_dst(stages) & HK_SYNC_CHAIN_CLASSES;
   return hk_sync_kinds_dst(stages) & HK_SYNC_COMPUTE
             ? dst & ~HK_SYNC_CHAIN_COMPUTE
             : dst;
}

uint16_t
hk_sync_wait_dst_kinds(VkPipelineStageFlags2 stages)
{
   /* An unspecified stage mask (0) fails closed to all GPU destination and
    * chain classes, matching queue submission's conservative fallback. Keep
    * HK_SYNC_GFX unexpanded so HK_SYNC_GFX_IMG and tail_cdm_img_bloom stay
    * untouched for unrelated narrower image barriers (every render and
    * pre-graphics stream reads HK_SYNC_GFX in both halves). */
   if (!stages)
      return HK_SYNC_ALL | HK_SYNC_GFX_INDIRECT | HK_SYNC_CHAIN_CLASSES;

   const uint16_t kinds = hk_sync_kinds_dst(stages);
   uint16_t dst = kinds | hk_sync_chain_classes(stages);
   if ((kinds & HK_SYNC_ALL) == HK_SYNC_ALL)
      dst |= HK_SYNC_GFX_INDIRECT | HK_SYNC_CHAIN_COMPUTE;
   return dst;
}

/* The first scope of a barrier: its kinds, and the stages that its chains
 * continue from (hk_sync_first_scope()). */
static uint16_t
stage_first_scope(VkPipelineStageFlags2 stages)
{
   const uint16_t scope = hk_sync_kinds_src(stages) | hk_sync_chain_src(stages);
   return hk_sync_src_after_indirect(stages) ? scope
                                             : hk_sync_build_scope(scope);
}

void
hk_sync_dependency_chains(const VkDependencyInfo *info, uint16_t *src,
                          uint16_t *dst)
{
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      *src |= stage_first_scope(info->pMemoryBarriers[i].srcStageMask);
      *dst |= hk_sync_chain_classes(info->pMemoryBarriers[i].dstStageMask);
   }
   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      *src |= stage_first_scope(b->srcStageMask);
      *dst |= hk_sync_chain_classes(b->dstStageMask);
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      *src |= stage_first_scope(b->srcStageMask);
      *dst |= hk_sync_chain_classes(b->dstStageMask);
   }
}

void
brl_sync_image_barrier_kinds(const VkImageMemoryBarrier2 *barrier,
                             bool image_class, uint16_t *src, uint16_t *dst)
{
   *src |= hk_sync_kinds_src(barrier->srcStageMask);
   /* Graphics work accesses an image in the fragment and attachment
    * stages or through a shader that reads it (HK_SYNC_GFX_IMG). */
   uint16_t d = hk_sync_kinds_dst(barrier->dstStageMask);
   if (image_class && (d & HK_SYNC_GFX))
      d = (d & ~HK_SYNC_GFX) | HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG;
   *dst |= d;
}

static inline bool
hk_sync_no_linear_image_alias(const struct hk_device *dev)
{
   return dev && hk_cmd_no_linear_image_alias(dev);
}

/* At submit time every descriptor-set resource that a submitted command buffer
 * can legally access already exists, so enabled UAB features do not imply a
 * linear image alias while no linear shader image has ever been created (or,
 * under host_alias.dynamic, while no live buffer overlap exists). Without
 * dynamic host-alias patching, keep VK_EXT_descriptor_buffer conservative
 * because a host-signaled VkEvent or wait-before-signal timeline semaphore can
 * publish a vkGetDescriptorEXT() linear image after submit. */
static inline bool
hk_sync_submit_no_linear_image_alias(const struct hk_device *dev)
{
   if (!dev)
      return false;
   if (dev->host_alias.dynamic)
      return p_atomic_read(&dev->live_linear_image_buffer_aliases) == 0;
   return p_atomic_read(&dev->had_linear_shader_image) == 0 &&
          !dev->vk.enabled_extensions.EXT_descriptor_buffer;
}

static inline bool
hk_sync_no_cross_type_image_alias(const struct hk_device *dev)
{
   if (!dev)
      return false;
   return __atomic_load_n(&dev->had_cross_type_image_alias, __ATOMIC_ACQUIRE) ==
             0 &&
          p_atomic_read(&dev->live_untracked_non2d_images) == 0;
}

static inline uint8_t
hk_sync_vdm_eff_att_dims(uint8_t dims, bool writes_memory)
{
   return (writes_memory || !dims) ? HK_IMG_DIM_ALL : dims;
}

static bool
hk_sync_buffer_barrier_va_range(const struct hk_device *dev,
                                const VkBufferMemoryBarrier2 *b,
                                uint64_t *lo_out, uint64_t *hi_out)
{
   if (!dev || !b || b->pNext != NULL || !b->dstAccessMask ||
       b->buffer == VK_NULL_HANDLE || hk_cdm_alias_scope(dev))
      return false;

   VK_FROM_HANDLE(hk_buffer, buf, b->buffer);
   if (!buf || buf->va || buf->alias_fd || buf->raw_addr_wrapper ||
       (buf->vk.create_flags &
        (VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
         VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
         VK_BUFFER_CREATE_SPARSE_ALIASED_BIT)) ||
       !buf->vk.device_address || !buf->vk.size)
      return false;

   if (b->offset >= buf->vk.size)
      return false;
   uint64_t size = b->size;
   if (size == VK_WHOLE_SIZE)
      size = buf->vk.size - b->offset;
   else if (size == 0 || size > buf->vk.size - b->offset)
      return false;

   const uint64_t base = buf->vk.device_address;
   if (b->offset > UINT64_MAX - base)
      return false;
   const uint64_t lo = base + b->offset;
   if (size > UINT64_MAX - lo)
      return false;

   *lo_out = lo;
   *hi_out = lo + size;
   return true;
}

/* Narrow a memory or buffer barrier's graphics destination scope to
 * HK_SYNC_GFX_FRAG plus only the specific pre-rasterization classes its
 * destination accesses can synchronize:
 *  - SHADER_READ / SHADER_SAMPLED_READ / SHADER_STORAGE_READ /
 *    SHADER_WRITE / SHADER_STORAGE_WRITE -> HK_SYNC_GFX_VTX_MEM (plus
 *    HK_SYNC_GFX_IMG unless buffer_barrier_no_img proves no linear-image
 *    alias exists for this VkBufferMemoryBarrier2)
 *  - ACCELERATION_STRUCTURE_READ -> HK_SYNC_GFX_VTX_MEM (buffers only, never
 *    images; pre-raster ray-query shaders set reads_external_memory)
 *  - UNIFORM_READ -> HK_SYNC_GFX_VTX_UBO
 *  - VERTEX_ATTRIBUTE_READ / INDEX_READ -> HK_SYNC_GFX_VTX_VB
 *  - INDIRECT_COMMAND_READ / CONDITIONAL_RENDERING_READ -> *out_vtx_indirect
 *    (when out_vtx_indirect is non-NULL; hk_sync_dependency_kinds() passes
 *    NULL to keep coarse HK_SYNC_GFX)
 *
 * Execution-only barriers (dst_access == 0), generic MEMORY_READ / MEMORY_WRITE
 * / DESCRIPTOR_BUFFER_READ barriers, explicit transform-feedback accesses,
 * unknown stages/accesses, indirect/preprocess barriers when out_vtx_indirect
 * is NULL, and queue-family transfers keep unconditional HK_SYNC_GFX.
 * Otherwise, per Vulkan 1.3 §7.1.3, each typed access bit narrows only the
 * pre-rasterization stage classes present in dst_stages that support it. */
static uint16_t
brl_sync_mem_barrier_dst_kinds(VkPipelineStageFlags2 dst_stages,
                               VkAccessFlags2 dst_access,
                               bool same_qf, bool image_class,
                               bool buffer_barrier_no_img,
                               bool *out_vtx_indirect,
                               bool *out_skipped_gfx_img)
{
   if (out_vtx_indirect)
      *out_vtx_indirect = false;
   if (out_skipped_gfx_img)
      *out_skipped_gfx_img = false;

   uint16_t d = hk_sync_kinds_dst(dst_stages);
   if (!image_class || !(d & HK_SYNC_GFX) || !same_qf || !dst_access)
      return d;

   const VkPipelineStageFlags2 vtx_input_stages =
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
   const VkPipelineStageFlags2 pre_raster_shader_stages =
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
      VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT;
   const VkPipelineStageFlags2 vtx_indirect_stages =
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
      VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT;
   const VkPipelineStageFlags2 non_vtx_gfx_stages =
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR |
      VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT;
   /* Transform feedback commands (Begin/EndTransformFeedback and XFB draws)
    * always join HK_SYNC_GFX_FRAG on both their pre-graphics and render
    * streams, while explicit transform-feedback accesses still fail closed to
    * HK_SYNC_GFX below via pre_raster_access | non_pre_raster_access. */
   const VkPipelineStageFlags2 allowed_dst_stages =
      vtx_input_stages |
      pre_raster_shader_stages |
      vtx_indirect_stages |
      non_vtx_gfx_stages |
      VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
      HK_SYNC_FRAG_STAGES |
      HK_SYNC_COMPUTE_STAGES |
      HK_SYNC_XFER_STAGES |
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_HOST_BIT;
   if (dst_stages & ~allowed_dst_stages)
      return d;

   const VkAccessFlags2 pre_raster_shader_mem_access =
      VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   const VkAccessFlags2 pre_raster_as_read_access =
      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
   const VkAccessFlags2 pre_raster_ubo_access =
      VK_ACCESS_2_UNIFORM_READ_BIT;
   const VkAccessFlags2 pre_raster_vb_access =
      VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
      VK_ACCESS_2_INDEX_READ_BIT;
   const VkAccessFlags2 cmd_preprocess_access =
      VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT |
      VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT;
   const VkAccessFlags2 vtx_indirect_access =
      VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
      VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
      cmd_preprocess_access;
   const VkAccessFlags2 pre_raster_access =
      pre_raster_shader_mem_access | pre_raster_as_read_access |
      pre_raster_ubo_access | pre_raster_vb_access |
      vtx_indirect_access;
   const VkAccessFlags2 non_pre_raster_access =
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR |
      VK_ACCESS_2_FRAGMENT_DENSITY_MAP_READ_BIT_EXT |
      VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR |
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
      VK_ACCESS_2_MICROMAP_READ_BIT_EXT |
      VK_ACCESS_2_MICROMAP_WRITE_BIT_EXT |
      VK_ACCESS_2_TRANSFER_READ_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_HOST_READ_BIT |
      VK_ACCESS_2_HOST_WRITE_BIT;
   if (dst_access & ~(pre_raster_access | non_pre_raster_access))
      return d;

   /* Per Vulkan 1.3 §7.1.3, each typed dstAccessMask bit applies only to the
    * pipeline stages in dstStageMask that support that access type. Read-only
    * pre-rasterization stages have no WAR/WAW hazards; any pre-rasterization
    * shader or fixed-function stage that writes memory (SSBO/image/XFB/SW
    * geometry/tess/mesh) joins HK_SYNC_GFX_FRAG via hk_sync_vertex_exec(),
    * and execution-dependency chains are tracked separately via
    * collect_barrier_chain(). */
   const bool has_all =
      (dst_stages & (VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)) != 0;
   const bool has_vtx_input = has_all || (dst_stages & vtx_input_stages) != 0;
   const bool has_pre_raster_shader =
      has_all || (dst_stages & pre_raster_shader_stages) != 0;

   const bool need_vtx_indirect = (dst_access & vtx_indirect_access) != 0;
   if (need_vtx_indirect && !out_vtx_indirect)
      return d;

   uint16_t narrowed = (d & ~HK_SYNC_GFX) | HK_SYNC_GFX_FRAG;
   if (has_pre_raster_shader) {
      if (dst_access & pre_raster_shader_mem_access) {
         narrowed |= HK_SYNC_GFX_VTX_MEM;
         if (buffer_barrier_no_img) {
            if (out_skipped_gfx_img)
               *out_skipped_gfx_img = true;
         } else {
            narrowed |= HK_SYNC_GFX_IMG;
         }
      } else if (dst_access & pre_raster_as_read_access) {
         /* Acceleration structures live in buffers, never images; pre-raster
          * shaders using ray queries set reads_external_memory and wait via
          * hk_sync_vertex_mem(). */
         narrowed |= HK_SYNC_GFX_VTX_MEM;
      }
      /* Vulkan defines SHADER_READ_BIT as including uniform buffers, whereas
       * SHADER_SAMPLED_READ_BIT and SHADER_STORAGE_READ_BIT exclude UBOs. */
      if (dst_access & (pre_raster_ubo_access | VK_ACCESS_2_SHADER_READ_BIT))
         narrowed |= HK_SYNC_GFX_VTX_UBO;
   }
   if (has_vtx_input && (dst_access & pre_raster_vb_access))
      narrowed |= HK_SYNC_GFX_VTX_VB;
   if (need_vtx_indirect)
      *out_vtx_indirect = true;
   return narrowed;
}

void
hk_sync_dependency_kinds(const VkDependencyInfo *info, bool image_class,
                         uint16_t *src, uint16_t *dst)
{
   *src = 0;
   *dst = 0;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      *src |= hk_sync_kinds_src(b->srcStageMask);
      *dst |= brl_sync_mem_barrier_dst_kinds(b->dstStageMask, b->dstAccessMask,
                                             true, image_class, false, NULL,
                                             NULL);
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      const bool same_qf =
         b->srcQueueFamilyIndex == b->dstQueueFamilyIndex &&
         b->srcQueueFamilyIndex != VK_QUEUE_FAMILY_EXTERNAL &&
         b->srcQueueFamilyIndex != VK_QUEUE_FAMILY_FOREIGN_EXT;
      *src |= hk_sync_kinds_src(b->srcStageMask);
      *dst |= brl_sync_mem_barrier_dst_kinds(b->dstStageMask, b->dstAccessMask,
                                             same_qf, image_class, false, NULL,
                                             NULL);
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i)
      brl_sync_image_barrier_kinds(&info->pImageMemoryBarriers[i], image_class,
                                   src, dst);
}

bool
hk_sync_dependency_has_host_access(const VkDependencyInfo *info)
{
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      if (hk_sync_barrier_has_host_access(b->dstStageMask, b->dstAccessMask))
         return true;
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (hk_sync_barrier_has_host_access(b->dstStageMask, b->dstAccessMask))
         return true;
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (hk_sync_barrier_has_host_access(b->dstStageMask, b->dstAccessMask))
         return true;
   }

   return false;
}

/* The earliest graphics stage in a second scope, which includes every
 * logically later stage as well. */
static enum hk_sync_gfx_stage
earliest_gfx_stage(VkPipelineStageFlags2 dst_stages)
{
   /* In the second scope BOTTOM_OF_PIPE is NONE. */
   dst_stages &= ~VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   if (dst_stages & (HK_SYNC_BOTH_STAGES | ~HK_SYNC_PLACED_STAGES))
      return HK_SYNC_GFX_STAGE_INDIRECT;
   if (dst_stages & HK_SYNC_VTX_INPUT_STAGES)
      return HK_SYNC_GFX_STAGE_VERTEX_INPUT;
   if (dst_stages & HK_SYNC_PRE_RASTER_STAGES)
      return HK_SYNC_GFX_STAGE_PRE_RASTER;
   if (dst_stages & HK_SYNC_RASTER_STAGES)
      return HK_SYNC_GFX_STAGE_FRAGMENT;
   return HK_SYNC_GFX_STAGE_NONE;
}

/* The latest graphics stage in a first scope, which includes every logically
 * earlier stage as well. */
static enum hk_sync_gfx_stage
latest_gfx_stage(VkPipelineStageFlags2 src_stages)
{
   /* In the first scope TOP_OF_PIPE is NONE. */
   src_stages &= ~VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   if (src_stages & (HK_SYNC_RASTER_STAGES | ~HK_SYNC_PLACED_STAGES))
      return HK_SYNC_GFX_STAGE_FRAGMENT;
   if (src_stages & HK_SYNC_PRE_RASTER_STAGES)
      return HK_SYNC_GFX_STAGE_PRE_RASTER;
   if (src_stages & HK_SYNC_VTX_INPUT_STAGES)
      return HK_SYNC_GFX_STAGE_VERTEX_INPUT;
   if (src_stages & HK_SYNC_BOTH_STAGES)
      return HK_SYNC_GFX_STAGE_INDIRECT;
   return HK_SYNC_GFX_STAGE_NONE;
}

/* Whether a barrier continues a chain that has reached the given graphics
 * stage: the first scope of the one and the second scope of the other share a
 * stage. */
static bool
barrier_continues_gfx_chain(enum hk_sync_gfx_stage chain,
                            VkPipelineStageFlags2 src_stages)
{
   return chain != HK_SYNC_GFX_STAGE_NONE &&
          latest_gfx_stage(src_stages) >= chain;
}

/* Lower *earliest to the first graphics stage that a barrier makes wait for
 * the stream: one that starts at compute or transfer work (or graphics work
 * when an FS2CS render pass deferred its image visibility flush in the open
 * CDM stream), or that continues the chain. */
static void
barrier_note_gfx_chain(enum hk_sync_gfx_stage chain,
                       VkPipelineStageFlags2 src_stages,
                       VkPipelineStageFlags2 dst_stages,
                       bool include_gfx_src,
                       enum hk_sync_gfx_stage *earliest)
{
   const enum hk_sync_gfx_stage reached = earliest_gfx_stage(dst_stages);
   if (reached == HK_SYNC_GFX_STAGE_NONE ||
       (*earliest != HK_SYNC_GFX_STAGE_NONE && *earliest <= reached))
      return;

   const uint16_t src_mask =
      HK_SYNC_COMPUTE | HK_SYNC_XFER | (include_gfx_src ? HK_SYNC_GFX : 0);
   if ((hk_sync_kinds_src(src_stages) & src_mask) ||
       barrier_continues_gfx_chain(chain, src_stages))
      *earliest = reached;
}

void
hk_sync_note_gfx_chain(struct hk_cs *cs, const VkDependencyInfo *info)
{
   if (!cs ||
       !(cs->pending_xfer_visibility_flush || cs->pending_ssbo_image_flush ||
         cs->pending_gfx_visibility_flush))
      return;

   /* The barriers of one dependency do not continue each other. Image barriers
    * count: as links of a chain they order all work of their stages. */
   const enum hk_sync_gfx_stage chain = cs->pending_gfx_chain;
   const bool include_gfx_src = cs->pending_gfx_vis_images_only;
   enum hk_sync_gfx_stage *earliest = &cs->pending_gfx_chain;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      barrier_note_gfx_chain(chain, b->srcStageMask, b->dstStageMask,
                             include_gfx_src, earliest);
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      barrier_note_gfx_chain(chain, b->srcStageMask, b->dstStageMask,
                             include_gfx_src, earliest);
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      barrier_note_gfx_chain(chain, b->srcStageMask, b->dstStageMask,
                             include_gfx_src, earliest);
   }
}

/* Whether the second scope of a barrier has compute work that may read memory
 * other than through shader loads: a descriptor buffer, command preprocess,
 * ray-tracing shader binding table, or anything (MEMORY_READ). */
static bool
barrier_has_cdm_fetch(VkPipelineStageFlags2 dst_stages,
                      VkAccessFlags2 dst_access)
{
   const VkAccessFlags2 fetch_access =
      VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT |
      VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT |
      VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR |
      VK_ACCESS_2_MEMORY_READ_BIT;
   return (dst_access & fetch_access) &&
          (hk_sync_kinds_dst(dst_stages) & HK_SYNC_COMPUTE);
}

/* Image barriers do not count: they make only the image visible. */
bool
hk_sync_dependency_has_cdm_fetch(const VkDependencyInfo *info)
{
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      if (barrier_has_cdm_fetch(b->dstStageMask, b->dstAccessMask))
         return true;
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (barrier_has_cdm_fetch(b->dstStageMask, b->dstAccessMask))
         return true;
   }

   return false;
}

/* Whether a barrier continues the chain to such work. An earlier barrier of
 * the chain made the writes available, so this one need not name them or the
 * stages that wrote them. */
static bool
barrier_chains_cdm_fetch(enum hk_sync_gfx_stage chain,
                         VkPipelineStageFlags2 src_stages,
                         VkPipelineStageFlags2 dst_stages,
                         VkAccessFlags2 dst_access)
{
   return barrier_has_cdm_fetch(dst_stages, dst_access) &&
          barrier_continues_gfx_chain(chain, src_stages);
}

/* Image barriers do not count: they make only the image visible. */
bool
hk_sync_dependency_chains_cdm_fetch(const struct hk_cs *cs,
                                    const VkDependencyInfo *info)
{
   if (!cs || cs->pending_gfx_chain == HK_SYNC_GFX_STAGE_NONE)
      return false;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      if (barrier_chains_cdm_fetch(cs->pending_gfx_chain, b->srcStageMask,
                                   b->dstStageMask, b->dstAccessMask))
         return true;
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (barrier_chains_cdm_fetch(cs->pending_gfx_chain, b->srcStageMask,
                                   b->dstStageMask, b->dstAccessMask))
         return true;
   }

   return false;
}

static bool
barrier_chains_cdm(enum hk_sync_gfx_stage chain,
                   VkPipelineStageFlags2 src_stages,
                   VkPipelineStageFlags2 dst_stages,
                   VkAccessFlags2 dst_access, bool *chains_host)
{
   if (!barrier_continues_gfx_chain(chain, src_stages))
      return false;

   const bool host = (dst_stages & VK_PIPELINE_STAGE_2_HOST_BIT) != 0 ||
                     hk_sync_barrier_has_host_access(dst_stages, dst_access);
   const bool cdm = (hk_sync_kinds_dst(dst_stages) &
                     (HK_SYNC_COMPUTE | HK_SYNC_XFER | HK_SYNC_GFX_INDIRECT)) !=
                    0;
   if (host && chains_host)
      *chains_host = true;
   return cdm || host;
}

bool
hk_sync_dependency_chains_cdm(const struct hk_cs *cs,
                              const VkDependencyInfo *info, bool *chains_host)
{
   if (chains_host)
      *chains_host = false;
   if (!cs || !cs->pending_gfx_visibility_flush ||
       cs->pending_gfx_chain == HK_SYNC_GFX_STAGE_NONE)
      return false;

   bool chained = false;
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      chained |= barrier_chains_cdm(cs->pending_gfx_chain, b->srcStageMask,
                                    b->dstStageMask, b->dstAccessMask,
                                    chains_host);
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      chained |= barrier_chains_cdm(cs->pending_gfx_chain, b->srcStageMask,
                                    b->dstStageMask, b->dstAccessMask,
                                    chains_host);
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      chained |= barrier_chains_cdm(cs->pending_gfx_chain, b->srcStageMask,
                                    b->dstStageMask, b->dstAccessMask,
                                    chains_host);
   }

   return chained;
}

/* Vulkan 1.4, 7.1 "Execution and Memory Dependencies": a destination access
 * scope with a host access adds a memory domain operation that makes the
 * memory available in the device domain available to the host domain. That
 * is any write an earlier availability operation in an execution dependency
 * chain reaching this one made available, not only the writes of this
 * barrier's source access scope, so a barrier with read-only or empty source
 * access still flushes. A domain operation happens after the first
 * synchronization scope, and only one with device work in it can follow
 * device writes: an empty or host-only first scope needs no flush. */
uint16_t
hk_sync_host_flush_kinds(const VkDependencyInfo *info)
{
   uint16_t kinds = 0;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      if (hk_sync_barrier_has_host_access(b->dstStageMask, b->dstAccessMask))
         kinds |= hk_sync_kinds_src(b->srcStageMask);
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (hk_sync_barrier_has_host_access(b->dstStageMask, b->dstAccessMask))
         kinds |= hk_sync_kinds_src(b->srcStageMask);
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (hk_sync_barrier_has_host_access(b->dstStageMask, b->dstAccessMask))
         kinds |= hk_sync_kinds_src(b->srcStageMask);
   }

   return kinds;
}

/* The host observes memory only through a fence, semaphore or queue wait at
 * the end of a submission, or through an event status written before then
 * (hk_sync_take_host_flush()), so the flush can wait until the submission's
 * end. One flush there serves every such dependency of the submission, and
 * no stream is created between the work around them. */
void
hk_sync_defer_host_flush(struct hk_cmd_buffer *cmd,
                         const VkDependencyInfo *info)
{
   cmd->sync.host_flush_kinds |= hk_sync_host_flush_kinds(info);
}

uint16_t
hk_sync_take_host_flush(struct hk_cmd_buffer *cmd)
{
   const uint16_t kinds = cmd->sync.host_flush_kinds;
   cmd->sync.host_flush_kinds = 0;
   return kinds;
}

bool
brl_sync_transition_kinds(const VkDependencyInfo *info,
                          const VkImageMemoryBarrier2 *barrier,
                          bool image_class, bool acquire, bool render_pass,
                          uint16_t *src, uint16_t *dst)
{
   VkImageMemoryBarrier2 b = *barrier;
   if (acquire &&
       !(info->dependencyFlags &
         VK_DEPENDENCY_QUEUE_FAMILY_OWNERSHIP_TRANSFER_USE_ALL_STAGES_BIT_KHR))
      b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
   brl_sync_image_barrier_kinds(&b, image_class, src, dst);
   *dst |= hk_sync_chain_classes(b.dstStageMask);
   bool after_indirect = hk_sync_src_after_indirect(b.srcStageMask);

   /* Vulkan 1.4, 8.1 "Render Pass": an automatic layout transition happens
    * after the availability operations of the dependencies into the subpass
    * and before their visibility operations. The common runtime passes only
    * those dependencies, so their union is at most slightly wider than the
    * ones naming the attachment. */
   if (render_pass) {
      for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
         *src |= hk_sync_kinds_src(info->pMemoryBarriers[i].srcStageMask);
         *dst |= hk_sync_kinds_dst(info->pMemoryBarriers[i].dstStageMask) |
                 hk_sync_chain_classes(info->pMemoryBarriers[i].dstStageMask);
         after_indirect |=
            hk_sync_src_after_indirect(info->pMemoryBarriers[i].srcStageMask);
      }
   }
   return after_indirect;
}

static struct hk_cs *previous_on_sq(struct hk_cmd_buffer *cmd,
                                    struct hk_cs *cs);
static struct hk_cs *previous_on_sq_kinds(struct hk_cmd_buffer *cmd,
                                          struct hk_cs *cs, uint16_t kinds);

void
hk_sync_src_dep(struct hk_cmd_buffer *cmd, uint16_t src_kinds,
                struct hk_cs *self, struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   /* Query, timestamp, and event scopes include availability writes staged on
    * the render (HK_SYNC_STAMP). Materialize their post-graphics stream before
    * taking the CDM cut. */
   if ((src_kinds & HK_SYNC_STAMP) && unlikely(cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);

   const uint16_t first_scope = hk_sync_first_scope(src_kinds);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      dep[sq] = (struct hk_sync_dep){.prior = first_scope};
      const uint16_t active = src_kinds & sync_last_mask(&cmd->sync, sq);
      u_foreach_bit(k, active)
         dep[sq].cut = hk_sync_later(dep[sq].cut, cmd->sync.last[k][sq]);

      /* "Every earlier stream" for a stream that is itself the latest one
       * on the subqueue is every stream before it. */
      if (self && dep[sq].cut == self)
         dep[sq].cut = previous_on_sq(cmd, self);
   }
}

static void hk_sync_stream_wait(struct hk_cs *cs,
                                const struct hk_sync_dep dep[HK_SYNC_NUM_SQ]);

static void stamp_wait(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       const struct hk_sync_dep dep[HK_SYNC_NUM_SQ]);
static void hk_sync_resolve_lead_ts(struct hk_cmd_buffer *cmd,
                                    bool allow_detach);

/* What every timestamp write waits for, whatever its stage: the earlier
 * resets of timestamp queries (HK_SYNC_QRESET), which are in no application
 * dependency. A stamp written ahead of a reset of its query would be zeroed
 * by it. */
static void
qreset_dep(struct hk_cmd_buffer *cmd, struct hk_cs *self,
           struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   hk_sync_src_dep(cmd, HK_SYNC_QRESET, self, dep);
}

/* Recompute the bounding VA range [xfer_min_lo, xfer_max_hi) and latest
 * stream xfer_latest_cs from xfer_writes[0..xfer_write_count-1] and xfer_any. */
static void
xfer_recompute_bounds(struct hk_sync_state *st)
{
   uint64_t min_lo = UINT64_MAX;
   uint64_t max_hi = 0;
   struct hk_cs *latest = st->xfer_any;

   for (unsigned i = 0; i < st->xfer_write_count; ++i) {
      const struct hk_sync_xfer_write *w = &st->xfer_writes[i];
      if (w->lo < min_lo)
         min_lo = w->lo;
      if (w->hi > max_hi)
         max_hi = w->hi;
      latest = hk_sync_later(latest, w->cs);
   }

   if (st->xfer_write_count == 0) {
      st->xfer_min_lo = 0;
      st->xfer_max_hi = 0;
   } else {
      st->xfer_min_lo = min_lo;
      st->xfer_max_hi = max_hi;
   }
   st->xfer_latest_cs = latest;
}

/* G17P transfer writes: see hk_sync.h. Drop the notes of streams positioned
 * at or before seq on the compute subqueue: a dependency orders them. */
static void
xfer_forget_upto(struct hk_sync_state *st, uint32_t seq)
{
   bool changed = false;
   unsigned kept = 0;
   for (unsigned i = 0; i < st->xfer_write_count; ++i) {
      if (st->xfer_writes[i].cs->sync.seq > seq)
         st->xfer_writes[kept++] = st->xfer_writes[i];
   }
   if (kept != st->xfer_write_count) {
      st->xfer_write_count = kept;
      st->xfer_version++;
      changed = true;
   }
   if (st->xfer_any && st->xfer_any->sync.seq <= seq) {
      st->xfer_any = NULL;
      st->xfer_version++;
      changed = true;
   }
   if (changed)
      xfer_recompute_bounds(st);
}

void
hk_sync_note_xfer_write(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_sync_state *st = &cmd->sync;
   const struct hk_sync_xfer_dst *dst = &st->xfer_dst;
   assert(cs->type == HK_CS_CDM);
   hk_cs_note_xfer_write_flags(cmd, cs);
   cs->sync.xfer_img_bloom |= dst->img_bloom_known ? dst->img_bloom : UINT64_MAX;

   if (dst->valid && !dst->device_address) {
      /* The common case: the same transfer launching again. */
      for (unsigned i = 0; i < st->xfer_write_count; ++i) {
         struct hk_sync_xfer_write *w = &st->xfer_writes[i];
         if (w->cs == cs && dst->lo <= w->hi && w->lo <= dst->hi) {
            if (dst->lo < w->lo || dst->hi > w->hi) {
               w->lo = MIN2(w->lo, dst->lo);
               w->hi = MAX2(w->hi, dst->hi);
               st->xfer_min_lo = MIN2(st->xfer_min_lo, w->lo);
               st->xfer_max_hi = MAX2(st->xfer_max_hi, w->hi);
               st->xfer_version++;
            }
            return;
         }
      }

      if (st->xfer_write_count < HK_SYNC_XFER_WRITES) {
         if (st->xfer_write_count == 0) {
            st->xfer_min_lo = dst->lo;
            st->xfer_max_hi = dst->hi;
         } else {
            st->xfer_min_lo = MIN2(st->xfer_min_lo, dst->lo);
            st->xfer_max_hi = MAX2(st->xfer_max_hi, dst->hi);
         }
         st->xfer_writes[st->xfer_write_count++] = (struct hk_sync_xfer_write){
            .lo = dst->lo,
            .hi = dst->hi,
            .cs = cs,
         };
         st->xfer_latest_cs = hk_sync_later(st->xfer_latest_cs, cs);
         st->xfer_version++;
         return;
      }
   }

   /* Unknown, reachable through a device address, or no room: any graphics
    * work may access it. */
   struct hk_cs *any = hk_sync_later(st->xfer_any, cs);
   if (any != st->xfer_any) {
      st->xfer_any = any;
      st->xfer_latest_cs = hk_sync_later(st->xfer_latest_cs, any);
      st->xfer_version++;
   }
}

struct hk_cs *
hk_sync_xfer_match_slow(const struct hk_cmd_buffer *cmd, uint64_t lo,
                        uint64_t hi, struct hk_cs *best)
{
   const struct hk_sync_state *st = &cmd->sync;
   if (unlikely(lo >= hi)) {
      if (lo == hi)
         return hk_sync_later(best, st->xfer_any);
      return hk_sync_later(best, st->xfer_latest_cs);
   }
   if (lo < st->xfer_max_hi && st->xfer_min_lo < hi) {
      for (unsigned i = 0; i < st->xfer_write_count; ++i) {
         const struct hk_sync_xfer_write *w = &st->xfer_writes[i];
         if (lo < w->hi && w->lo < hi)
            best = hk_sync_later(best, w->cs);
      }
   }
   return hk_sync_later(best, st->xfer_any);
}

static void usc_inval_update_coverage(struct hk_cs *cs);

void
hk_sync_order_xfer(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_sync_state *st = &cmd->sync;
   assert(cs->type == HK_CS_CDM);

   /* Graphics streams created from now on, then the ones that exist: the
    * render of the open pass instance, both halves, and its pre-graphics
    * work, which the transfer prefix precedes. */
   hk_sync_after_stream(cmd, cs, HK_SYNC_GFX);
   if (st->in_pass) {
      const struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {{0}, {.cut = cs}};
      if (cmd->current_cs.gfx && hk_sync_before(cs, cmd->current_cs.gfx)) {
         hk_sync_restore_usc_inval(cmd, cmd->current_cs.gfx);
         hk_sync_stream_wait(cmd->current_cs.gfx, dep);
         usc_inval_update_coverage(cmd->current_cs.gfx);
      }
      if (cmd->current_cs.pre_gfx &&
          hk_sync_before(cs, cmd->current_cs.pre_gfx))
         hk_sync_stream_wait(cmd->current_cs.pre_gfx, dep);
      st->usc_inval_vdm = NULL;
   }
   xfer_forget_upto(st, cs->sync.seq);
}

/* What a barrier with the given first scope waits for.
 *
 * Image barriers for graphics work pass the images they name, as blooms of
 * attachments and of transfer images, and left_out. The wait then stops at
 * the latest render or copy that uses one of them, and left_out returns the
 * latest stream of the first scope after that one, for the caller to add to
 * barrier_skip. Any other destination may write anything the work left out
 * still reads, so with left_out NULL the wait covers the whole first scope and
 * what earlier barriers left out of a requirement on it.
 *
 * HK_SYNC_CHAIN_COMPUTE has all of a first scope that reached graphics work,
 * also what image barriers left out for it (sync_raise_chains()). With left_out
 * a chain through the compute shader does not bring that back: it stays in
 * barrier_skip. The chain then goes as far as HK_SYNC_GFX_FRAG, which has the
 * rest, except for what is in HK_SYNC_GFX: all later renders wait for that. */
static void
barrier_source_dependencies_from_req(
   struct hk_cmd_buffer *cmd, uint16_t src_kinds, uint64_t img_bloom,
   bool vdm_bloom_needs_reads, uint64_t xfer_img_bloom,
   const struct hk_sync_dep req_snap[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
   const uint16_t req_mask_snap[HK_SYNC_NUM_SQ],
   const struct hk_sync_dep pass_req_snap[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
   uint16_t pass_req_mask_snap,
   struct hk_cs *att_barrier_vdm,
   const struct hk_sync_dep *cdm_ro_frag_exec,
   const struct hk_sync_dep *req_cdm_vdm_ta_snap,
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ],
   struct hk_cs *left_out[HK_SYNC_NUM_SQ])
{
   /* The barriers that an acceleration-structure build records between its own
    * commands do not continue the application's chains through the compute
    * shader. */
   if (cmd->sync.as_build)
      src_kinds = hk_sync_build_scope(hk_sync_first_scope(src_kinds));

   hk_sync_src_dep(cmd, src_kinds, NULL, dep);
   struct hk_cs *whole[HK_SYNC_NUM_SQ] = {dep[HK_SYNC_VDM].cut,
                                          dep[HK_SYNC_CDM].cut};
   if (!left_out)
      img_bloom = xfer_img_bloom = 0;
   if (img_bloom && img_bloom != UINT64_MAX && (src_kinds & HK_SYNC_GFX) &&
       dep[HK_SYNC_VDM].cut) {
      struct hk_cs *non_gfx_cut = NULL;
      u_foreach_bit(k, (src_kinds & ~HK_SYNC_GFX) &
                          sync_last_mask(&cmd->sync, HK_SYNC_VDM))
         non_gfx_cut = hk_sync_later(non_gfx_cut, cmd->sync.last[k][HK_SYNC_VDM]);
      struct hk_cs *gfx_cut = cmd->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM];
      if (gfx_cut &&
          (!non_gfx_cut || gfx_cut->sync.seq > non_gfx_cut->sync.seq)) {
         struct hk_cs *best = non_gfx_cut;
         for (struct hk_cs *it = gfx_cut; &it->node != &cmd->control_streams;
              it = list_entry(it->node.prev, struct hk_cs, node)) {
            if (non_gfx_cut && it->sync.seq <= non_gfx_cut->sync.seq)
               break;
            if (it->type != HK_CS_VDM)
               continue;
            if ((it->sync.kind & HK_SYNC_GFX) &&
                ((it->sync.kind & HK_SYNC_GFX_MEM) ||
                 it->sync.alias_image_render ||
                 it->sync.att_bloom == UINT64_MAX ||
                 (it->sync.att_bloom & img_bloom) ||
                 (vdm_bloom_needs_reads &&
                  (it->sync.read_img_bloom & img_bloom)))) {
               best = it;
               break;
            }
         }
         dep[HK_SYNC_VDM].cut = best;
      }
   }
   /* Non-attachment-only image barriers (vdm_bloom_needs_reads) still carry a
    * global execution scope across shader stages: narrow only the intra-CB cut
    * (where barrier_skip restores skipped renders on writes/chains/exec) and
    * keep cross-CB rpack_vdm_img_bloom conservative so render-pack chains do
    * not lose waits on earlier renders. */
   dep[HK_SYNC_VDM].rpack_vdm_img_bloom = vdm_bloom_needs_reads ? 0 : img_bloom;

   if (xfer_img_bloom && xfer_img_bloom != UINT64_MAX &&
       (src_kinds & HK_SYNC_XFER) && dep[HK_SYNC_CDM].cut &&
       !cmd->state.alias_host_wait && !cmd->state.touches_alias_fd) {
      struct hk_cs *non_xfer_cut = NULL;
      u_foreach_bit(k, (src_kinds & ~HK_SYNC_XFER) &
                          sync_last_mask(&cmd->sync, HK_SYNC_CDM))
         non_xfer_cut = hk_sync_later(non_xfer_cut, cmd->sync.last[k][HK_SYNC_CDM]);
      struct hk_cs *xfer_cut =
         cmd->sync.last[util_logbase2(HK_SYNC_XFER)][HK_SYNC_CDM];
      if (xfer_cut &&
          (!non_xfer_cut || xfer_cut->sync.seq > non_xfer_cut->sync.seq)) {
         struct hk_cs *best = non_xfer_cut;
         for (struct hk_cs *it = xfer_cut; &it->node != &cmd->control_streams;
              it = list_entry(it->node.prev, struct hk_cs, node)) {
            if (non_xfer_cut && it->sync.seq <= non_xfer_cut->sync.seq)
               break;
            if (it->type != HK_CS_CDM)
               continue;
            if ((it->sync.kind & HK_SYNC_XFER) &&
                (it->sync.alias_image_render || it->sync.brl_transition ||
                 it->sync.xfer_img_bloom == UINT64_MAX ||
                 (it->sync.xfer_img_bloom & xfer_img_bloom))) {
               best = it;
               break;
            }
         }
         dep[HK_SYNC_CDM].cut = best;
      }
   }

   /* The requirements this first scope continues. A scope that names timestamps
    * or query resets waits as work of every class instead. */
   uint16_t chains = hk_sync_chain_kinds(src_kinds);
   if (src_kinds & (HK_SYNC_STAMP | HK_SYNC_QRESET))
      chains |= full_kinds(src_kinds);
   const unsigned frag_k = util_logbase2(HK_SYNC_GFX_FRAG);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const uint16_t rm = chains & req_mask_snap[sq];
      if (rm) {
         const struct hk_cs *skip = left_out ? cmd->sync.barrier_skip[sq] : NULL;
         struct hk_cs *held =
            (req_mask_snap[sq] & HK_SYNC_GFX_FRAG) ? req_snap[frag_k][sq].cut
                                                   : NULL;
         u_foreach_bit(k, rm) {
            struct hk_sync_dep req = req_snap[k][sq];
            if (skip && BITFIELD_BIT(k) == HK_SYNC_CHAIN_COMPUTE && req.cut &&
                !hk_sync_before(skip, req.cut) &&
                (!held || hk_sync_before(held, req.cut)))
               req.cut = held;
            dep_max(&dep[sq], &req);
         }
      }
      if (unlikely(pass_req_snap)) {
         const uint16_t pm = chains & pass_req_mask_snap;
         u_foreach_bit(k, pm)
            dep_max(&dep[sq], &pass_req_snap[k][sq]);
      }
   }
   if (cdm_ro_frag_exec && (chains & HK_SYNC_GFX_FRAG))
      dep_max(&dep[HK_SYNC_CDM], cdm_ro_frag_exec);
   if (att_barrier_vdm && (src_kinds & HK_SYNC_GFX)) {
      struct hk_cs *gfx_cut =
         cmd->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM];
      if (left_out && img_bloom && img_bloom != UINT64_MAX && gfx_cut &&
          att_barrier_vdm->sync.seq <= gfx_cut->sync.seq) {
         whole[HK_SYNC_VDM] =
            hk_sync_later(whole[HK_SYNC_VDM], att_barrier_vdm);
      } else {
         dep[HK_SYNC_VDM].cut =
            hk_sync_later(dep[HK_SYNC_VDM].cut, att_barrier_vdm);
      }
   }
   if (req_cdm_vdm_ta_snap && (chains & HK_SYNC_COMPUTE))
      dep_max(&dep[HK_SYNC_VDM], req_cdm_vdm_ta_snap);

   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (left_out) {
         const bool narrowed =
            whole[sq] &&
            (!dep[sq].cut || hk_sync_before(dep[sq].cut, whole[sq]));
         left_out[sq] = narrowed ? whole[sq] : NULL;
      } else if (hk_sync_first_scope(src_kinds) & HK_SYNC_GFX_FRAG) {
         dep[sq].cut = hk_sync_later(dep[sq].cut, cmd->sync.barrier_skip[sq]);
      }
   }
}

static void
barrier_source_dependencies(struct hk_cmd_buffer *cmd, uint16_t src_kinds,
                            uint64_t img_bloom,
                            struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   const struct hk_sync_dep cdm_ro_frag = {
      .cut = cmd->sync.cdm_ro_img_barrier_frag_exec_max_cdm,
      .prior = cmd->sync.cdm_ro_img_barrier_frag_exec_prior,
   };
   const uint16_t req_mask[HK_SYNC_NUM_SQ] = {
      sync_req_mask(&cmd->sync, HK_SYNC_VDM),
      sync_req_mask(&cmd->sync, HK_SYNC_CDM),
   };
   barrier_source_dependencies_from_req(
      cmd, src_kinds, img_bloom, false, 0, cmd->sync.req, req_mask,
      (cmd->sync.in_pass && cmd->sync.pass_req_mask) ? cmd->sync.pass_req
                                                     : NULL,
      cmd->sync.pass_req_mask, cmd->sync.att_barrier_vdm,
      cmd->sync.cdm_ro_img_barrier_frag_exec_count ? &cdm_ro_frag : NULL,
      &cmd->sync.req_cdm_vdm_ta, dep, NULL);
}

static struct hk_cs *memory_cut(struct hk_cs *cut);

/* Narrowed VDM source dependency for HK_SYNC_GFX_IMG when no barrier in the
 * dependency can directly make attachment-only graphics writes (!direct_gfx)
 * or non-memory VDM transfer writes (!direct_xfer) available to
 * pre-rasterization image reads. Direct in-CB renders of those classes are
 * narrowed to memory writers (HK_SYNC_GFX_MEM / HK_SYNC_XFER_MEM), while all
 * chained in-CB requirements (req_snap, att_barrier_vdm) and cross-CB chain
 * stages (HK_SYNC_CHAIN_STAGES, HK_SYNC_XFER) are preserved in full so
 * multi-barrier availability/visibility chains remain intact. */
static struct hk_sync_dep
barrier_source_vtx_img_vdm_from_req(
   struct hk_cmd_buffer *cmd, uint16_t src_kinds,
   const struct hk_sync_dep req_snap[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
   uint16_t req_mask_vdm, struct hk_cs *att_barrier_vdm,
   const struct hk_sync_dep *req_cdm_vdm_ta_snap, bool direct_gfx,
   bool direct_xfer)
{
   if (cmd->sync.as_build)
      src_kinds = hk_sync_build_scope(hk_sync_first_scope(src_kinds));

   struct hk_sync_dep vdm = {0};
   uint16_t direct_prior = hk_sync_first_scope(src_kinds);
   if (!direct_gfx && (direct_prior & HK_SYNC_GFX))
      direct_prior = (direct_prior & ~HK_SYNC_GFX) | HK_SYNC_GFX_MEM;
   /* Keep HK_SYNC_XFER in cross-CB prior even when !direct_xfer: mapping it to
    * HK_SYNC_XFER_MEM would drop HK_SYNC_XFER from hk_sync_chain_kinds() and
    * break cross-CB COLOR_ATTACHMENT_WRITE -> TRANSFER -> VS chains. */
   vdm.prior = direct_prior;

   const uint16_t vdm_last_mask =
      sync_last_mask(&cmd->sync, HK_SYNC_VDM) |
      (!direct_xfer ? HK_SYNC_XFER : 0);
   u_foreach_bit(k, src_kinds & vdm_last_mask) {
      struct hk_cs *cut = cmd->sync.last[k][HK_SYNC_VDM];
      if (!direct_gfx && BITFIELD_BIT(k) == HK_SYNC_GFX)
         cut = memory_cut(cut);
      else if (!direct_xfer && BITFIELD_BIT(k) == HK_SYNC_XFER)
         cut = cmd->sync.last[util_logbase2(HK_SYNC_XFER_MEM)][HK_SYNC_VDM];
      vdm.cut = hk_sync_later(vdm.cut, cut);
   }

   uint16_t chains = hk_sync_chain_kinds(src_kinds);
   if (src_kinds & (HK_SYNC_STAMP | HK_SYNC_QRESET))
      chains |= full_kinds(src_kinds);
   u_foreach_bit(k, chains & req_mask_vdm)
      dep_max(&vdm, &req_snap[k][HK_SYNC_VDM]);
   if (att_barrier_vdm && (src_kinds & HK_SYNC_GFX))
      vdm.cut = hk_sync_later(vdm.cut, att_barrier_vdm);
   if (req_cdm_vdm_ta_snap && (chains & HK_SYNC_COMPUTE))
      dep_max(&vdm, req_cdm_vdm_ta_snap);

   return vdm;
}

/* Note what an image barrier left out of a requirement on graphics work,
 * unless another requirement covers it. */
static void
barrier_skip_note(struct hk_cmd_buffer *cmd,
                  struct hk_cs *const left_out[HK_SYNC_NUM_SQ])
{
   struct hk_sync_state *st = &cmd->sync;
   /* See sync_barrier_with_dep_bloom(). */
   if (st->as_build)
      return;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const struct hk_cs *cut =
         st->req[util_logbase2(HK_SYNC_GFX_FRAG)][sq].cut;
      if (left_out[sq] && (!cut || hk_sync_before(cut, left_out[sq])))
         st->barrier_skip[sq] =
            hk_sync_later(st->barrier_skip[sq], left_out[sq]);
   }
}

void
hk_sync_fold_barrier_skip(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (!st->barrier_skip[sq])
         continue;
      const struct hk_sync_dep dep = {.cut = st->barrier_skip[sq]};
      sync_req_dep_max(st, util_logbase2(HK_SYNC_GFX_FRAG), sq, &dep);
      st->barrier_skip[sq] = NULL;
      st->epoch++;
   }
}

static void note_last(struct hk_cmd_buffer *cmd, struct hk_cs *cs);
static void stream_wait_frag(struct hk_cs *cs,
                             const struct hk_sync_dep dep[HK_SYNC_NUM_SQ]);

/* The latest HK_SYNC_GFX_MEM stream at or before a cut: a prefix wait on it
 * covers every such stream the cut covers. */
static struct hk_cs *
memory_cut(struct hk_cs *cut)
{
   return !cut || (cut->sync.kind & HK_SYNC_GFX_MEM) ? cut
                                                     : cut->sync.prev_mem;
}

static void
usc_inval_update_coverage(struct hk_cs *cs)
{
   struct hk_cs *ta_cdm = cs->sync.dep_ta[HK_SYNC_CDM].cut;
   uint16_t ta_prior[HK_SYNC_NUM_SQ] = {
      hk_sync_prior_cover(cs->sync.dep_ta[0].prior),
      cs->sync.dep_ta[1].prior,
   };
   const uint16_t ta_kind =
      cs->type == HK_CS_VDM ? hk_sync_render_ta_kind(cs->sync.kind, true)
                            : cs->sync.kind;
   uint16_t ta_carry =
      cs->sync.brl_transition
         ? cs->sync.brl_carry
         : (ta_kind |
            (cs->sync.vtx_images ? HK_SYNC_GFX_IMG : 0) |
            (cs->sync.vtx_exec ? HK_SYNC_GFX_FRAG : 0) |
            hk_sync_stream_vtx_gates(&cs->sync));
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      ta_carry |= stream_chain(cs, cs->sync.dep_ta[sq].prior);
   struct hk_cs *v_ta = cs->sync.dep_ta[HK_SYNC_VDM].cut;
   if (v_ta) {
      ta_cdm = hk_sync_later(ta_cdm, v_ta->sync.frag_cdm_covered);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         ta_prior[sq] |= v_ta->sync.frag_prior_covered[sq];
      ta_carry |= v_ta->sync.frag_carry_covered;
   }
   cs->sync.ta_cdm_covered = ta_cdm;
   memcpy(cs->sync.ta_prior_covered, ta_prior, sizeof(ta_prior));
   cs->sync.ta_carry_covered = ta_carry;

   struct hk_cs *frag_cdm =
      hk_sync_later(ta_cdm, cs->sync.dep[HK_SYNC_CDM].cut);
   uint16_t frag_prior[HK_SYNC_NUM_SQ] = {
      hk_sync_prior_cover(ta_prior[0] | cs->sync.dep[0].prior),
      ta_prior[1] | cs->sync.dep[1].prior,
   };
   uint16_t frag_carry = stream_carry_chains(cs) | ta_carry;
   struct hk_cs *frag_vdm_mem =
      (cs->sync.kind & HK_SYNC_GFX_MEM) ? cs : NULL;
   if (v_ta)
      frag_vdm_mem = hk_sync_later(frag_vdm_mem, v_ta->sync.frag_vdm_mem_covered);
   struct hk_cs *v_frag = cs->sync.dep[HK_SYNC_VDM].cut;
   if (v_frag) {
      frag_cdm = hk_sync_later(frag_cdm, v_frag->sync.frag_cdm_covered);
      frag_vdm_mem =
         hk_sync_later(frag_vdm_mem, v_frag->sync.frag_vdm_mem_covered);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         frag_prior[sq] |= v_frag->sync.frag_prior_covered[sq];
      frag_carry |= v_frag->sync.frag_carry_covered;
   }
   cs->sync.frag_cdm_covered = frag_cdm;
   cs->sync.frag_vdm_mem_covered = frag_vdm_mem;
   memcpy(cs->sync.frag_prior_covered, frag_prior, sizeof(frag_prior));
   cs->sync.frag_carry_covered = frag_carry;
}

/* Carried classes with the ones they cover. Every requirement on a graphics
 * stage is one on the stages after it too, so all classes of graphics work
 * together hold what its earlier stages carry. */
static uint16_t
carry_cover(uint16_t carry)
{
   const uint16_t gfx = full_kinds(HK_SYNC_GFX);
   if ((carry & gfx) == gfx)
      carry |= HK_SYNC_CHAIN_GEOM;
   if (carry & HK_SYNC_CHAIN_GEOM)
      carry |= HK_SYNC_CHAIN_INPUT;
   return carry;
}

/* Whether anchor waits for the kinds of work that cs waits for, and carries the
 * same classes. Those say what the waits chain with, so the stages in the
 * first scopes need no comparison of their own, except for
 * HK_SYNC_CHAIN_COMPUTE_MEM, which carries no class. */
static bool
usc_inval_kinds_covered(const struct hk_cs *cs, const struct hk_cs *anchor)
{
   if (cs->sync.vtx_indirect && !anchor->sync.vtx_indirect)
      return false;
   const uint16_t stages =
      HK_SYNC_CHAIN_GFX | HK_SYNC_CHAIN_COMPUTE | HK_SYNC_CHAIN_BUILD;
   if ((cs->sync.ta_carry_covered &
        ~carry_cover(anchor->sync.ta_carry_covered)) ||
       (cs->sync.frag_carry_covered &
        ~carry_cover(anchor->sync.frag_carry_covered)))
      return false;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (cs->sync.ta_prior_covered[sq] &
          ~(anchor->sync.ta_prior_covered[sq] | stages))
         return false;
      if (cs->sync.frag_prior_covered[sq] &
          ~(anchor->sync.frag_prior_covered[sq] | stages))
         return false;
   }
   return true;
}

/* The anchor's render-start USC invalidate runs at the start of its VDM
 * (tiling) stream, so it is ordered after anchor->sync.ta_cdm_covered,
 * anchor->sync.ta_prior_covered, and anchor->sync.ta_carry_covered (direct
 * dep_ta waits and submit-time carry kinds plus transitive fragment waits and
 * carries of any earlier render whose 3D completion anchor's TA waits on).
 * Both TA-stage and fragment-stage CDM cuts, prior waits, and carry kinds of
 * cs must be covered by the anchor's corresponding coverage masks. */
static bool
usc_inval_waits_covered(const struct hk_cs *cs, const struct hk_cs *anchor)
{
   if (!usc_inval_kinds_covered(cs, anchor))
      return false;

   const struct hk_cs *cs_ta_cdm = cs->sync.ta_cdm_covered;
   const struct hk_cs *an_ta_cdm = anchor->sync.ta_cdm_covered;
   if (cs_ta_cdm && (!an_ta_cdm || an_ta_cdm->sync.seq < cs_ta_cdm->sync.seq))
      return false;

   const struct hk_cs *cs_frag_cdm = cs->sync.frag_cdm_covered;
   const struct hk_cs *an_frag_cdm = anchor->sync.frag_cdm_covered;
   if (cs_frag_cdm &&
       (!an_frag_cdm || an_frag_cdm->sync.seq < cs_frag_cdm->sync.seq))
      return false;
   return true;
}

static bool
usc_anchor_strictly_better_coverage(const struct hk_cs *old_anchor,
                                    const struct hk_cs *cand)
{
   if (!usc_inval_kinds_covered(old_anchor, cand))
      return true;
   if (old_anchor->sync.ta_cdm_covered &&
       (!cand->sync.ta_cdm_covered ||
        cand->sync.ta_cdm_covered->sync.seq <
           old_anchor->sync.ta_cdm_covered->sync.seq))
      return true;
   if (old_anchor->sync.frag_cdm_covered &&
       (!cand->sync.frag_cdm_covered ||
        cand->sync.frag_cdm_covered->sync.seq <
           old_anchor->sync.frag_cdm_covered->sync.seq))
      return true;
   return false;
}

/* Whether no descriptor can name this subresource of img while the pass
 * renders (struct hk_sync_att_list). Layout alone proves that for an image
 * only it can alias. Multi-planar color images are rejected because
 * HK_SYNC_ATT_COLOR does not distinguish plane aspects, and effective
 * LOAD_OP_NONE + STORE_OP_NONE attachments may stay in a shader-read layout
 * when no draw accesses them. A compatible VK_IMAGE_CREATE_ALIAS_BIT alias
 * reads the same data, but while the pass effectively writes the attachment
 * (a store or a clear) Vulkan allows no other access to that memory during
 * the render. Callers must mask loadOp/storeOp ignored by
 * VK_RENDERING_RESUMING_BIT / VK_RENDERING_SUSPENDING_BIT to NONE. */
static bool
hk_sync_att_excludes_descriptors(const struct hk_image *img,
                                 VkImageLayout layout, uint8_t aspect,
                                 VkAttachmentLoadOp load_op,
                                 VkAttachmentStoreOp store_op)
{
   if (!img || img->swapchain_memory || img->ax03 ||
       img->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       img->vk.image_type == VK_IMAGE_TYPE_3D ||
       img->vk.external_handle_types != 0 ||
       __atomic_load_n(&img->has_buf_va_alias, __ATOMIC_ACQUIRE) ||
       (aspect == HK_SYNC_ATT_COLOR && img->plane_count > 1) ||
       (img->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)))
      return false;
   if (load_op == VK_ATTACHMENT_LOAD_OP_NONE &&
       store_op == VK_ATTACHMENT_STORE_OP_NONE)
      return false;
   if ((img->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
       store_op != VK_ATTACHMENT_STORE_OP_STORE &&
       load_op != VK_ATTACHMENT_LOAD_OP_CLEAR)
      return false;
   switch (aspect) {
   case HK_SYNC_ATT_COLOR:
      return hk_pass_merge_layout_excludes_descriptors(layout);
   case HK_SYNC_ATT_DEPTH:
      return hk_pass_merge_depth_excludes_descriptors(layout);
   case HK_SYNC_ATT_STENCIL:
      return hk_pass_merge_stencil_excludes_descriptors(layout);
   default:
      return false;
   }
}

static void
hk_sync_att_note(struct hk_sync_att_list *written,
                 struct hk_sync_att_list *excl, bool *exact,
                 const struct hk_image_view *view, uint32_t layers,
                 uint8_t aspect, bool attachment, VkImageLayout layout,
                 VkAttachmentLoadOp load_op, VkAttachmentStoreOp store_op)
{
   const struct hk_image *img = container_of(view->vk.image, struct hk_image, vk);
   const uint32_t level = view->vk.base_mip_level;
   const uint32_t layer0 = view->vk.base_array_layer;
   const uint32_t layer1 = layer0 + MAX2(layers, 1u);
   /* A depth/stencil image whose aspects share a plane is written whole. */
   uint8_t written_aspects = aspect;
   if (aspect != HK_SYNC_ATT_COLOR && !hk_split_depth_stencil(img->vk.format)) {
      const VkImageAspectFlags aspects = vk_format_aspects(img->vk.format);
      written_aspects =
         ((aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? HK_SYNC_ATT_DEPTH : 0) |
         ((aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? HK_SYNC_ATT_STENCIL : 0);
   }
   if (!hk_sync_att_list_add(written, img, level, layer0, layer1,
                             written_aspects))
      *exact = false;
   if (attachment &&
       hk_sync_att_excludes_descriptors(img, layout, aspect, load_op, store_op))
      hk_sync_att_list_add(excl, img, level, layer0, layer1, aspect);
}

/* The subresources a pass instance described by info can write (attachments
 * and resolve targets over its layers) and those it binds in
 * attachment-only layouts. */
void
hk_sync_atts_from_info(const VkRenderingInfo *info, uint32_t layers,
                       struct hk_sync_att_list *written,
                       struct hk_sync_att_list *excl, bool *exact)
{
   written->count = 0;
   excl->count = 0;
   *exact = true;
   /* A sparse multiview viewMask leaves unset lower layers unrendered; keep
    * written conservative across [layer0, layer0 + layers) and omit excl so
    * unrendered layers are not treated as descriptor-excluded. */
   const bool allow_excl =
      !info->viewMask || (layers > 0 && layers <= 32 &&
                          info->viewMask == BITFIELD64_MASK(layers));
   /* Vulkan ignores loadOp on resuming passes and storeOp on suspending
    * passes; mask them to NONE so ignored ops cannot satisfy the NONE/NONE
    * or VK_IMAGE_CREATE_ALIAS_BIT exclusion checks. */
   const bool resuming = info->flags & VK_RENDERING_RESUMING_BIT;
   const bool suspending = info->flags & VK_RENDERING_SUSPENDING_BIT;
   for (uint32_t i = 0; i < info->colorAttachmentCount; ++i) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      VK_FROM_HANDLE(hk_image_view, view, att->imageView);
      if (!view)
         continue;
      const VkAttachmentLoadOp eff_load =
         resuming ? VK_ATTACHMENT_LOAD_OP_NONE : att->loadOp;
      const VkAttachmentStoreOp eff_store =
         suspending ? VK_ATTACHMENT_STORE_OP_NONE : att->storeOp;
      hk_sync_att_note(written, excl, exact, view, layers, HK_SYNC_ATT_COLOR,
                       allow_excl, att->imageLayout, eff_load, eff_store);
      VK_FROM_HANDLE(hk_image_view, res, att->resolveImageView);
      if (att->resolveMode != VK_RESOLVE_MODE_NONE && res)
         hk_sync_att_note(written, excl, exact, res, layers, HK_SYNC_ATT_COLOR,
                          false, VK_IMAGE_LAYOUT_UNDEFINED, 0, 0);
   }
   const VkRenderingAttachmentInfo *zs[2] = {info->pDepthAttachment,
                                             info->pStencilAttachment};
   const uint8_t zs_aspect[2] = {HK_SYNC_ATT_DEPTH, HK_SYNC_ATT_STENCIL};
   for (unsigned a = 0; a < 2; ++a) {
      const VkRenderingAttachmentInfo *att = zs[a];
      if (!att)
         continue;
      VK_FROM_HANDLE(hk_image_view, view, att->imageView);
      if (view) {
         const VkAttachmentLoadOp eff_load =
            resuming ? VK_ATTACHMENT_LOAD_OP_NONE : att->loadOp;
         const VkAttachmentStoreOp eff_store =
            suspending ? VK_ATTACHMENT_STORE_OP_NONE : att->storeOp;
         hk_sync_att_note(written, excl, exact, view, layers, zs_aspect[a],
                          allow_excl, att->imageLayout, eff_load, eff_store);
      }
      VK_FROM_HANDLE(hk_image_view, res, att->resolveImageView);
      if (att->resolveMode != VK_RESOLVE_MODE_NONE && res)
         hk_sync_att_note(written, excl, exact, res, layers, zs_aspect[a],
                          false, VK_IMAGE_LAYOUT_UNDEFINED, 0, 0);
   }
}

/* Whether a render wrote nothing but attachments all lying in excl: the
 * same completeness the attachment bloom relies on (no memory writes, an
 * exact pass attachment list), minus everything whose writes are not known
 * by image (layout transitions recorded as work, ALIAS_BIT renders that may
 * become memory writers at submission). */
static bool
render_written_exact(const struct hk_sync_stream *s, uint16_t kind)
{
   return !(kind & (HK_SYNC_GFX_MEM | HK_SYNC_XFER_MEM)) &&
          !s->brl_transition && !s->alias_image_render && s->atts_exact;
}

static bool
render_written_covered(const struct hk_sync_stream *s,
                       const struct hk_sync_att_list *excl)
{
   return render_written_exact(s, s->kind) &&
          hk_sync_atts_covered_by(&s->written_atts, excl);
}

static bool
vertex_images_excl_ok(const struct hk_cs *cs)
{
   return hk_sync_stream_excl_ok(&cs->sync);
}

void
hk_sync_restore_usc_inval(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   if (cs && cs->sync.usc_inval_elided) {
      if (cs->agx3_vdm_barrier_ptr) {
         uint32_t word;
         memcpy(&word, cs->agx3_vdm_barrier_ptr, sizeof(word));
         word |= AGX_VDM_BARRIER_CORE_USC_INVAL;
         memcpy(cs->agx3_vdm_barrier_ptr, &word, sizeof(word));
      }
      cs->sync.usc_inval_elided = false;
      cs->sync.usc_inval_anchor = NULL;
   }
   if (cmd && cmd->sync.usc_inval_vdm == cs)
      cmd->sync.usc_inval_vdm = NULL;
}

void
hk_sync_invalidate_usc_anchor(struct hk_cmd_buffer *cmd)
{
   cmd->sync.usc_inval_vdm = NULL;
}

static void
frag_img_barriers_recompute(struct hk_sync_state *st)
{
   uint64_t bloom = 0;
   struct hk_cs *max_vdm = NULL;
   struct hk_cs *vtx_max_vdm = NULL;
   for (unsigned i = 0; i < st->frag_img_barrier_count; ++i) {
      bloom |= st->frag_img_barriers[i].img_bloom;
      max_vdm = hk_sync_later(max_vdm, st->frag_img_barriers[i].vdm_cut);
      if (st->frag_img_barriers[i].vtx_img)
         vtx_max_vdm =
            hk_sync_later(vtx_max_vdm, st->frag_img_barriers[i].vdm_cut);
   }
   st->frag_img_barrier_bloom = bloom;
   st->frag_img_barrier_max_vdm = max_vdm;
   st->frag_img_barrier_vtx_max_vdm = vtx_max_vdm;
   st->def_img_barrier_gen++;
}

static void
frag_img_barriers_clear(struct hk_sync_state *st)
{
   st->frag_img_barrier_count = 0;
   st->frag_img_barrier_bloom = 0;
   st->frag_img_barrier_max_vdm = NULL;
   st->frag_img_barrier_vtx_max_vdm = NULL;
   st->def_img_barrier_gen++;
}

static void
frag_img_barriers_prune(struct hk_sync_state *st)
{
   if (!st->frag_img_barrier_count)
      return;
   struct hk_cs *frag_cut =
      st->req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut;
   struct hk_cs *vtx_cut =
      st->req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_VDM].cut;
   unsigned kept = 0;
   for (unsigned i = 0; i < st->frag_img_barrier_count; ++i) {
      struct hk_sync_frag_img_barrier e = st->frag_img_barriers[i];
      if (!e.vdm_cut)
         continue;
      const bool frag_cov = frag_cut && frag_cut->sync.seq >= e.vdm_cut->sync.seq;
      const bool vtx_cov =
         !e.vtx_img || (vtx_cut && vtx_cut->sync.seq >= e.vdm_cut->sync.seq);
      if (frag_cov && vtx_cov)
         continue;
      if (vtx_cov)
         e.vtx_img = false;
      st->frag_img_barriers[kept++] = e;
   }
   if (kept != st->frag_img_barrier_count) {
      st->frag_img_barrier_count = kept;
      frag_img_barriers_recompute(st);
   } else {
      struct hk_cs *vtx_max = NULL;
      for (unsigned i = 0; i < st->frag_img_barrier_count; ++i) {
         if (st->frag_img_barriers[i].vtx_img)
            vtx_max = hk_sync_later(vtx_max, st->frag_img_barriers[i].vdm_cut);
      }
      st->frag_img_barrier_vtx_max_vdm = vtx_max;
   }
}

static void
frag_img_barriers_replace_stream(struct hk_sync_state *st,
                                 struct hk_cs *old_cs, struct hk_cs *new_cs)
{
   if (!st->frag_img_barrier_count)
      return;
   unsigned kept = 0;
   bool changed = false;
   for (unsigned i = 0; i < st->frag_img_barrier_count; ++i) {
      struct hk_sync_frag_img_barrier e = st->frag_img_barriers[i];
      if (e.vdm_cut == old_cs) {
         e.vdm_cut = new_cs;
         changed = true;
      }
      if (e.vdm_cut)
         st->frag_img_barriers[kept++] = e;
   }
   if (changed) {
      st->frag_img_barrier_count = kept;
      frag_img_barriers_recompute(st);
   }
}

static struct hk_cs *
frag_img_vtx_vdm_cut(const struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                     uint64_t bloom)
{
   const struct hk_sync_state *st = &cmd->sync;
   if (!st->frag_img_barrier_vtx_max_vdm ||
       !(bloom & st->frag_img_barrier_bloom))
      return NULL;
   if (bloom == UINT64_MAX &&
       (!cs || hk_sync_before(st->frag_img_barrier_vtx_max_vdm, cs)))
      return st->frag_img_barrier_vtx_max_vdm;
   struct hk_cs *best = NULL;
   for (unsigned i = 0; i < st->frag_img_barrier_count; ++i) {
      const struct hk_sync_frag_img_barrier *e = &st->frag_img_barriers[i];
      if (!e->vtx_img || !e->vdm_cut)
         continue;
      if (bloom != UINT64_MAX && !(bloom & e->img_bloom))
         continue;
      if (!cs || hk_sync_before(e->vdm_cut, cs))
         best = hk_sync_later(best, e->vdm_cut);
   }
   return best;
}

static bool
sync_defer_frag_img_barrier(struct hk_cmd_buffer *cmd, struct hk_cs *vdm_cut,
                            uint64_t img_bloom, bool vtx_img)
{
   struct hk_sync_state *st = &cmd->sync;
   struct hk_cs *frag_cut =
      st->req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut;
   struct hk_cs *vtx_cut =
      st->req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_VDM].cut;
   const bool frag_cov = frag_cut && frag_cut->sync.seq >= vdm_cut->sync.seq;
   const bool vtx_cov =
      !vtx_img || (vtx_cut && vtx_cut->sync.seq >= vdm_cut->sync.seq);
   if (frag_cov && vtx_cov)
      return true;
   const bool need_vtx = vtx_img && !vtx_cov;
   for (unsigned i = 0; i < st->frag_img_barrier_count; ++i) {
      if (st->frag_img_barriers[i].img_bloom == img_bloom) {
         st->frag_img_barriers[i].vdm_cut =
            hk_sync_later(st->frag_img_barriers[i].vdm_cut, vdm_cut);
         st->frag_img_barriers[i].vtx_img |= need_vtx;
         st->frag_img_barrier_max_vdm =
            hk_sync_later(st->frag_img_barrier_max_vdm, vdm_cut);
         if (st->frag_img_barriers[i].vtx_img)
            st->frag_img_barrier_vtx_max_vdm =
               hk_sync_later(st->frag_img_barrier_vtx_max_vdm,
                             st->frag_img_barriers[i].vdm_cut);
         st->def_img_barrier_gen++;
         return true;
      }
   }
   if (st->frag_img_barrier_count >= HK_SYNC_FRAG_IMG_BARRIERS)
      return false;
   st->frag_img_barriers[st->frag_img_barrier_count++] =
      (struct hk_sync_frag_img_barrier){
         .vdm_cut = vdm_cut,
         .img_bloom = img_bloom,
         .vtx_img = need_vtx,
      };
   st->frag_img_barrier_bloom |= img_bloom;
   st->frag_img_barrier_max_vdm =
      hk_sync_later(st->frag_img_barrier_max_vdm, vdm_cut);
   if (need_vtx)
      st->frag_img_barrier_vtx_max_vdm =
         hk_sync_later(st->frag_img_barrier_vtx_max_vdm, vdm_cut);
   st->def_img_barrier_gen++;
   return true;
}

static void
cdm_ro_img_barriers_recompute(struct hk_sync_state *st)
{
   uint8_t frag_count = 0;
   uint8_t vtx_count = 0;
   uint8_t exec_count = 0;
   uint8_t frag_exec_count = 0;
   uint64_t frag_bloom = 0;
   uint64_t vtx_bloom = 0;
   uint16_t frag_prior = 0;
   uint16_t vtx_prior = 0;
   uint16_t exec_prior = 0;
   uint16_t frag_exec_prior = 0;
   struct hk_cs *frag_max_cdm = NULL;
   struct hk_cs *vtx_max_cdm = NULL;
   struct hk_cs *exec_max_cdm = NULL;
   struct hk_cs *frag_exec_max_cdm = NULL;
   for (unsigned i = 0; i < st->cdm_ro_img_barrier_count; ++i) {
      const struct hk_sync_cdm_ro_img_barrier *e = &st->cdm_ro_img_barriers[i];
      if (e->pending_stages & HK_SYNC_CDM_RO_STAGE_FRAG) {
         frag_count++;
         frag_bloom |= e->img_bloom;
         frag_prior |= e->cdm_prior;
         frag_max_cdm = hk_sync_later(frag_max_cdm, e->cdm_cut);
         if (e->has_gfx_exec) {
            frag_exec_count++;
            frag_exec_prior |= e->cdm_prior;
            frag_exec_max_cdm = hk_sync_later(frag_exec_max_cdm, e->cdm_cut);
         }
      }
      if (e->pending_stages & HK_SYNC_CDM_RO_STAGE_VTX) {
         vtx_count++;
         vtx_bloom |= e->img_bloom;
         vtx_prior |= e->cdm_prior;
         vtx_max_cdm = hk_sync_later(vtx_max_cdm, e->cdm_cut);
      }
      if (e->has_gfx_exec) {
         exec_count++;
         exec_prior |= e->cdm_prior;
         exec_max_cdm = hk_sync_later(exec_max_cdm, e->cdm_cut);
      }
   }
   st->cdm_ro_img_barrier_frag_count = frag_count;
   st->cdm_ro_img_barrier_vtx_count = vtx_count;
   st->cdm_ro_img_barrier_exec_count = exec_count;
   st->cdm_ro_img_barrier_frag_exec_count = frag_exec_count;
   st->cdm_ro_img_barrier_frag_bloom = frag_bloom;
   st->cdm_ro_img_barrier_vtx_bloom = vtx_bloom;
   st->cdm_ro_img_barrier_frag_prior = frag_prior;
   st->cdm_ro_img_barrier_vtx_prior = vtx_prior;
   st->cdm_ro_img_barrier_exec_prior = exec_prior;
   st->cdm_ro_img_barrier_frag_exec_prior = frag_exec_prior;
   st->cdm_ro_img_barrier_frag_max_cdm = frag_max_cdm;
   st->cdm_ro_img_barrier_vtx_max_cdm = vtx_max_cdm;
   st->cdm_ro_img_barrier_exec_max_cdm = exec_max_cdm;
   st->cdm_ro_img_barrier_frag_exec_max_cdm = frag_exec_max_cdm;
   st->cdm_ro_img_barrier_bloom = frag_bloom | vtx_bloom;
   st->cdm_ro_img_barrier_prior = frag_prior | vtx_prior;
   st->cdm_ro_img_barrier_max_cdm = hk_sync_later(frag_max_cdm, vtx_max_cdm);
   st->def_img_barrier_gen++;
}

static void
cdm_ro_img_barriers_clear(struct hk_sync_state *st)
{
   st->cdm_ro_img_barrier_count = 0;
   st->cdm_ro_img_barrier_frag_count = 0;
   st->cdm_ro_img_barrier_vtx_count = 0;
   st->cdm_ro_img_barrier_exec_count = 0;
   st->cdm_ro_img_barrier_frag_exec_count = 0;
   st->cdm_ro_img_barrier_prior = 0;
   st->cdm_ro_img_barrier_frag_prior = 0;
   st->cdm_ro_img_barrier_vtx_prior = 0;
   st->cdm_ro_img_barrier_exec_prior = 0;
   st->cdm_ro_img_barrier_frag_exec_prior = 0;
   st->cdm_ro_img_barrier_bloom = 0;
   st->cdm_ro_img_barrier_frag_bloom = 0;
   st->cdm_ro_img_barrier_vtx_bloom = 0;
   st->cdm_ro_img_barrier_max_cdm = NULL;
   st->cdm_ro_img_barrier_frag_max_cdm = NULL;
   st->cdm_ro_img_barrier_vtx_max_cdm = NULL;
   st->cdm_ro_img_barrier_exec_max_cdm = NULL;
   st->cdm_ro_img_barrier_frag_exec_max_cdm = NULL;
   st->def_img_barrier_gen++;
}

static void
cdm_ro_img_barriers_prune(struct hk_sync_state *st)
{
   if (!st->cdm_ro_img_barrier_count)
      return;
   const struct hk_sync_dep frag =
      st->req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_CDM];
   const struct hk_sync_dep vtx =
      st->req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM];
   unsigned kept = 0;
   bool changed = false;
   for (unsigned i = 0; i < st->cdm_ro_img_barrier_count; ++i) {
      struct hk_sync_cdm_ro_img_barrier e = st->cdm_ro_img_barriers[i];
      if (!e.cdm_cut && !e.cdm_prior) {
         changed = true;
         continue;
      }
      const bool frag_cov =
         (!e.cdm_cut ||
          (frag.cut && frag.cut->sync.seq >= e.cdm_cut->sync.seq)) &&
         (frag.prior & e.cdm_prior) == e.cdm_prior;
      if ((e.pending_stages & HK_SYNC_CDM_RO_STAGE_FRAG) && frag_cov) {
         e.pending_stages &= ~HK_SYNC_CDM_RO_STAGE_FRAG;
         changed = true;
      }
      if ((e.pending_stages & HK_SYNC_CDM_RO_STAGE_VTX) &&
          (!e.cdm_cut ||
           (vtx.cut && vtx.cut->sync.seq >= e.cdm_cut->sync.seq)) &&
          (vtx.prior & e.cdm_prior) == e.cdm_prior &&
          (st->cdm_img_bloom & e.img_bloom) == e.img_bloom &&
          (!e.has_gfx_exec || frag_cov)) {
         e.pending_stages &= ~HK_SYNC_CDM_RO_STAGE_VTX;
         changed = true;
      }
      if (!e.pending_stages) {
         changed = true;
         continue;
      }
      st->cdm_ro_img_barriers[kept++] = e;
   }
   if (changed) {
      st->cdm_ro_img_barrier_count = kept;
      cdm_ro_img_barriers_recompute(st);
   }
}

static void
cdm_ro_img_barriers_prune_mask(struct hk_sync_state *st, uint16_t drop_mask)
{
   if (!drop_mask || !st->cdm_ro_img_barrier_count)
      return;
   unsigned kept = 0;
   for (unsigned i = 0; i < st->cdm_ro_img_barrier_count; ++i) {
      if (drop_mask & BITFIELD_BIT(i))
         continue;
      st->cdm_ro_img_barriers[kept++] = st->cdm_ro_img_barriers[i];
   }
   if (kept != st->cdm_ro_img_barrier_count) {
      st->cdm_ro_img_barrier_count = kept;
      cdm_ro_img_barriers_recompute(st);
   }
}

static void
cdm_ro_img_barriers_replace_stream(struct hk_sync_state *st,
                                   struct hk_cs *old_cs, struct hk_cs *new_cs)
{
   if (!st->cdm_ro_img_barrier_count)
      return;
   unsigned kept = 0;
   bool changed = false;
   for (unsigned i = 0; i < st->cdm_ro_img_barrier_count; ++i) {
      struct hk_sync_cdm_ro_img_barrier e = st->cdm_ro_img_barriers[i];
      if (e.cdm_cut == old_cs) {
         e.cdm_cut = new_cs;
         changed = true;
      }
      if (e.cdm_cut || e.cdm_prior)
         st->cdm_ro_img_barriers[kept++] = e;
   }
   if (changed) {
      st->cdm_ro_img_barrier_count = kept;
      cdm_ro_img_barriers_recompute(st);
   }
}

static void
cdm_ro_img_dep_for_bloom(const struct hk_cmd_buffer *cmd,
                         const struct hk_cs *cs, uint64_t bloom,
                         uint8_t stage_mask, struct hk_sync_dep *out)
{
   *out = (struct hk_sync_dep){0};
   const struct hk_sync_state *st = &cmd->sync;
   uint8_t count;
   uint64_t mask_bloom;
   uint16_t mask_prior;
   struct hk_cs *mask_max_cdm;
   if (stage_mask == HK_SYNC_CDM_RO_STAGE_FRAG) {
      count = st->cdm_ro_img_barrier_frag_count;
      mask_bloom = st->cdm_ro_img_barrier_frag_bloom;
      mask_prior = st->cdm_ro_img_barrier_frag_prior;
      mask_max_cdm = st->cdm_ro_img_barrier_frag_max_cdm;
   } else if (stage_mask == HK_SYNC_CDM_RO_STAGE_VTX) {
      count = st->cdm_ro_img_barrier_vtx_count;
      mask_bloom = st->cdm_ro_img_barrier_vtx_bloom;
      mask_prior = st->cdm_ro_img_barrier_vtx_prior;
      mask_max_cdm = st->cdm_ro_img_barrier_vtx_max_cdm;
   } else {
      count = st->cdm_ro_img_barrier_count;
      mask_bloom = st->cdm_ro_img_barrier_bloom;
      mask_prior = st->cdm_ro_img_barrier_prior;
      mask_max_cdm = st->cdm_ro_img_barrier_max_cdm;
   }
   if (!count || !(bloom & mask_bloom))
      return;
   if (bloom == UINT64_MAX) {
      out->prior = mask_prior;
      if (mask_max_cdm && (!cs || hk_sync_before(mask_max_cdm, cs))) {
         out->cut = mask_max_cdm;
         return;
      }
      for (unsigned i = 0; i < st->cdm_ro_img_barrier_count; ++i) {
         const struct hk_sync_cdm_ro_img_barrier *e =
            &st->cdm_ro_img_barriers[i];
         if (!(e->pending_stages & stage_mask))
            continue;
         if (e->cdm_cut && (!cs || hk_sync_before(e->cdm_cut, cs)))
            out->cut = hk_sync_later(out->cut, e->cdm_cut);
      }
      return;
   }
   for (unsigned i = 0; i < st->cdm_ro_img_barrier_count; ++i) {
      const struct hk_sync_cdm_ro_img_barrier *e = &st->cdm_ro_img_barriers[i];
      if (!(e->pending_stages & stage_mask) || !(bloom & e->img_bloom))
         continue;
      if (e->cdm_cut && (!cs || hk_sync_before(e->cdm_cut, cs)))
         out->cut = hk_sync_later(out->cut, e->cdm_cut);
      out->prior |= e->cdm_prior;
   }
}

static inline uint64_t
cdm_stream_eff_img_access_bloom(const struct hk_cs *cs)
{
   if (cs->sync.cdm_img_access_cmds != cs->stats.cmds ||
       cs->sync.cdm_access_uab_poisoned ||
       cs->sync.cdm_access_uab_img_sets.count != 0 ||
       cs->sync.cdm_access_uab_img_sets.overflowed)
      return UINT64_MAX;
   return cs->sync.cdm_img_access_bloom;
}

static uint64_t
cdm_ro_compute_war_bloom(const struct hk_cmd_buffer *cmd,
                         const struct hk_cs *cdm_cut,
                         const struct hk_cs *frag_req_cut, uint64_t img_bloom)
{
   uint64_t bloom = img_bloom;
   if (!cdm_cut || bloom == UINT64_MAX)
      return bloom;
   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (it->type != HK_CS_CDM)
         continue;
      if (it->sync.seq > cdm_cut->sync.seq)
         continue;
      if (frag_req_cut && it->sync.seq <= frag_req_cut->sync.seq)
         continue;
      bloom |= cdm_stream_eff_img_access_bloom(it);
      if (bloom == UINT64_MAX)
         return UINT64_MAX;
   }
   return bloom;
}

static void
cdm_ro_img_exec_dep(const struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                    struct hk_sync_dep *out)
{
   *out = (struct hk_sync_dep){0};
   const struct hk_sync_state *st = &cmd->sync;
   if (!st->cdm_ro_img_barrier_exec_count)
      return;
   out->prior = st->cdm_ro_img_barrier_exec_prior;
   if (st->cdm_ro_img_barrier_exec_max_cdm &&
       (!cs || hk_sync_before(st->cdm_ro_img_barrier_exec_max_cdm, cs))) {
      out->cut = st->cdm_ro_img_barrier_exec_max_cdm;
      return;
   }
   for (unsigned i = 0; i < st->cdm_ro_img_barrier_count; ++i) {
      const struct hk_sync_cdm_ro_img_barrier *e = &st->cdm_ro_img_barriers[i];
      if (!e->has_gfx_exec)
         continue;
      if (e->cdm_cut && (!cs || hk_sync_before(e->cdm_cut, cs)))
         out->cut = hk_sync_later(out->cut, e->cdm_cut);
   }
}

static bool
sync_defer_cdm_ro_img_barrier_ex(struct hk_cmd_buffer *cmd,
                                 struct hk_cs *cdm_cut, uint16_t cdm_prior,
                                 uint64_t img_bloom, uint64_t img_va,
                                 uint8_t req_stages, bool has_gfx_exec,
                                 uint64_t war_bloom)
{
   struct hk_sync_state *st = &cmd->sync;
   const struct hk_sync_dep frag =
      st->req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_CDM];
   const struct hk_sync_dep vtx =
      st->req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM];
   const bool frag_cov =
      (!cdm_cut || (frag.cut && frag.cut->sync.seq >= cdm_cut->sync.seq)) &&
      (frag.prior & cdm_prior) == cdm_prior;
   const bool vtx_cov =
      (!cdm_cut || (vtx.cut && vtx.cut->sync.seq >= cdm_cut->sync.seq)) &&
      (vtx.prior & cdm_prior) == cdm_prior &&
      (st->cdm_img_bloom & img_bloom) == img_bloom &&
      (!has_gfx_exec || frag_cov);
   const uint8_t need_stages =
      req_stages & ((frag_cov ? 0 : HK_SYNC_CDM_RO_STAGE_FRAG) |
                    (vtx_cov ? 0 : HK_SYNC_CDM_RO_STAGE_VTX));
   if (!need_stages)
      return true;
   for (unsigned i = 0; i < st->cdm_ro_img_barrier_count; ++i) {
      if (st->cdm_ro_img_barriers[i].img_bloom == img_bloom) {
         struct hk_sync_cdm_ro_img_barrier *e = &st->cdm_ro_img_barriers[i];
         const bool advances =
            (cdm_cut && (!e->cdm_cut || cdm_cut->sync.seq > e->cdm_cut->sync.seq)) ||
            (cdm_prior & ~e->cdm_prior) != 0;
         if (advances && (e->pending_stages & ~need_stages))
            continue;
         e->cdm_cut = hk_sync_later(e->cdm_cut, cdm_cut);
         e->cdm_prior |= cdm_prior;
         e->pending_stages |= need_stages;
         e->war_bloom |= war_bloom;
         e->has_gfx_exec |= has_gfx_exec;
         if (e->img_va != img_va)
            e->img_va = 0;
         cdm_ro_img_barriers_recompute(st);
         return true;
      }
   }
   if (st->cdm_ro_img_barrier_count >= HK_SYNC_CDM_RO_IMG_BARRIERS)
      return false;
   st->cdm_ro_img_barriers[st->cdm_ro_img_barrier_count++] =
      (struct hk_sync_cdm_ro_img_barrier){
         .cdm_cut = cdm_cut,
         .img_bloom = img_bloom,
         .img_va = img_va,
         .war_bloom = war_bloom,
         .cdm_prior = cdm_prior,
         .pending_stages = need_stages,
         .has_gfx_exec = has_gfx_exec,
      };
   cdm_ro_img_barriers_recompute(st);
   return true;
}

static bool
sync_defer_cdm_ro_img_barrier(struct hk_cmd_buffer *cmd, struct hk_cs *cdm_cut,
                              uint16_t cdm_prior, uint64_t img_bloom,
                              uint64_t img_va)
{
   return sync_defer_cdm_ro_img_barrier_ex(cmd, cdm_cut, cdm_prior, img_bloom,
                                           img_va, HK_SYNC_CDM_RO_STAGE_ALL,
                                           false, 0);
}

void
hk_sync_fold_cdm_ro_img_barriers(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   if (!st->cdm_ro_img_barrier_count)
      return;
   if (st->cdm_ro_img_barrier_frag_count || st->cdm_ro_img_barrier_exec_count) {
      const struct hk_sync_dep fdep = {
         .cut = hk_sync_later(st->cdm_ro_img_barrier_frag_max_cdm,
                              st->cdm_ro_img_barrier_exec_max_cdm),
         .prior = st->cdm_ro_img_barrier_frag_prior |
                  st->cdm_ro_img_barrier_exec_prior,
      };
      if (fdep.cut || fdep.prior)
         sync_req_dep_max(st, util_logbase2(HK_SYNC_GFX_FRAG), HK_SYNC_CDM,
                          &fdep);
   }
   if (st->cdm_ro_img_barrier_vtx_count) {
      const struct hk_sync_dep vdep = {
         .cut = st->cdm_ro_img_barrier_vtx_max_cdm,
         .prior = st->cdm_ro_img_barrier_vtx_prior,
      };
      if (vdep.cut || vdep.prior) {
         sync_req_dep_max(st, util_logbase2(HK_SYNC_GFX_IMG), HK_SYNC_CDM,
                          &vdep);
         st->cdm_img_bloom |= st->cdm_ro_img_barrier_vtx_bloom ?: UINT64_MAX;
      }
   }
   cdm_ro_img_barriers_clear(st);
   st->epoch++;
}

static inline void
def_buf_barriers_bump_gen(struct hk_sync_state *st)
{
   if (++st->def_buf_barrier_gen == 0)
      st->def_buf_barrier_gen = 1;
}

static void
def_buf_barriers_clear(struct hk_sync_state *st)
{
   st->def_buf_barrier_count = 0;
   st->def_buf_barrier_vb_mask = 0;
   st->def_buf_barrier_ind_mask = 0;
   def_buf_barriers_bump_gen(st);
}

static void
def_buf_barriers_recompute_masks(struct hk_sync_state *st)
{
   uint32_t vb_mask = 0;
   uint32_t ind_mask = 0;
   for (unsigned i = 0; i < st->def_buf_barrier_count; ++i) {
      const uint8_t km = st->def_buf_barriers[i].flags;
      if (km & HK_SYNC_DEF_BUF_VB)
         vb_mask |= BITFIELD_BIT(i);
      if (km & HK_SYNC_DEF_BUF_INDIRECT)
         ind_mask |= BITFIELD_BIT(i);
   }
   st->def_buf_barrier_vb_mask = vb_mask;
   st->def_buf_barrier_ind_mask = ind_mask;
}

static bool
sync_defer_buf_barrier(struct hk_cmd_buffer *cmd, uint64_t lo, uint64_t hi,
                       uint8_t kind_mask,
                       const struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   struct hk_sync_state *st = &cmd->sync;
   if (!kind_mask ||
       (!dep[HK_SYNC_VDM].cut && !dep[HK_SYNC_VDM].prior &&
        !dep[HK_SYNC_CDM].cut && !dep[HK_SYNC_CDM].prior))
      return true;

   for (unsigned i = 0; i < st->def_buf_barrier_count; ++i) {
      struct hk_sync_def_buf_barrier *e = &st->def_buf_barriers[i];
      if (e->lo == lo && e->hi == hi) {
         e->flags |= kind_mask;
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
            dep_max(&e->dep[sq], &dep[sq]);
         def_buf_barriers_recompute_masks(st);
         def_buf_barriers_bump_gen(st);
         return true;
      }
   }

   if (st->def_buf_barrier_count >= HK_SYNC_MAX_DEF_BUF_BARRIERS)
      return false;

   const unsigned idx = st->def_buf_barrier_count++;
   st->def_buf_barriers[idx] = (struct hk_sync_def_buf_barrier){
      .lo = lo,
      .hi = hi,
      .dep = {dep[HK_SYNC_VDM], dep[HK_SYNC_CDM]},
      .flags = kind_mask,
   };
   if (kind_mask & HK_SYNC_DEF_BUF_VB)
      st->def_buf_barrier_vb_mask |= BITFIELD_BIT(idx);
   if (kind_mask & HK_SYNC_DEF_BUF_INDIRECT)
      st->def_buf_barrier_ind_mask |= BITFIELD_BIT(idx);
   def_buf_barriers_bump_gen(st);
   return true;
}

static void
def_buf_barriers_replace_stream(struct hk_sync_state *st, unsigned sq,
                                struct hk_cs *old_cs, struct hk_cs *new_cs)
{
   if (!st->def_buf_barrier_count)
      return;
   bool changed = false;
   unsigned kept = 0;
   for (unsigned i = 0; i < st->def_buf_barrier_count; ++i) {
      struct hk_sync_def_buf_barrier e = st->def_buf_barriers[i];
      if (e.dep[sq].cut == old_cs) {
         e.dep[sq].cut = new_cs;
         changed = true;
      }
      if (e.dep[HK_SYNC_VDM].cut || e.dep[HK_SYNC_VDM].prior ||
          e.dep[HK_SYNC_CDM].cut || e.dep[HK_SYNC_CDM].prior)
         st->def_buf_barriers[kept++] = e;
   }
   if (changed) {
      st->def_buf_barrier_count = kept;
      def_buf_barriers_recompute_masks(st);
      def_buf_barriers_bump_gen(st);
   }
}

void
hk_sync_fold_def_buf_barriers(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   if (!st->def_buf_barrier_count)
      return;
   const unsigned vb_k = util_logbase2(HK_SYNC_GFX_VTX_VB);
   for (unsigned i = 0; i < st->def_buf_barrier_count; ++i) {
      const struct hk_sync_def_buf_barrier *e = &st->def_buf_barriers[i];
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         if (e->flags & HK_SYNC_DEF_BUF_VB)
            sync_req_dep_max(st, vb_k, sq, &e->dep[sq]);
         if (e->flags & HK_SYNC_DEF_BUF_INDIRECT)
            dep_max(&st->req_vtx_indirect[sq], &e->dep[sq]);
      }
   }
   def_buf_barriers_clear(st);
   st->epoch++;
}

static void
sync_narrow_vtx_buf_dep(struct hk_cmd_buffer *cmd, uint16_t src_kinds,
                        struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   const uint16_t render_kinds = HK_SYNC_GFX | HK_SYNC_XFER;
   const bool from_renders = (src_kinds & render_kinds) != 0;
   const bool through_compute =
      (src_kinds & (render_kinds | HK_SYNC_COMPUTE | HK_SYNC_STAMP |
                    HK_SYNC_QRESET)) == HK_SYNC_COMPUTE &&
      (dep[HK_SYNC_VDM].cut || dep[HK_SYNC_VDM].prior);
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if ((from_renders || through_compute) && dev && hk_sync_image_class(cmd)) {
      dep[HK_SYNC_VDM].cut = memory_cut(dep[HK_SYNC_VDM].cut);
      dep[HK_SYNC_VDM].prior = hk_sync_vertex_prior(dep[HK_SYNC_VDM].prior);
      if (dep[HK_SYNC_VDM].prior & HK_SYNC_XFER)
         dep[HK_SYNC_VDM].prior =
            (dep[HK_SYNC_VDM].prior & ~HK_SYNC_XFER) | HK_SYNC_XFER_MEM;
   }
}

void
hk_sync_fold_att_barrier(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   struct hk_cs *cut =
      hk_sync_later(st->att_barrier_vdm, st->frag_img_barrier_max_vdm);
   struct hk_cs *vtx_cut = st->frag_img_barrier_vtx_max_vdm;
   if (!cut && !vtx_cut)
      return;
   if (cut) {
      const struct hk_sync_dep dep = {.cut = cut};
      sync_req_dep_max(st, util_logbase2(HK_SYNC_GFX_FRAG), HK_SYNC_VDM, &dep);
   }
   if (vtx_cut) {
      const struct hk_sync_dep vdep = {.cut = vtx_cut};
      sync_req_dep_max(st, util_logbase2(HK_SYNC_GFX_IMG), HK_SYNC_VDM, &vdep);
   }
   st->att_barrier_vdm = NULL;
   if (cut && (!st->att_transition_vdm ||
               cut->sync.seq >= st->att_transition_vdm->sync.seq)) {
      st->att_transition_bloom = 0;
      st->att_transition_vdm = NULL;
   }
   frag_img_barriers_clear(st);
   st->epoch++;
}

static inline void
note_non_exact_gfx_vdm(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   if (cs->type == HK_CS_VDM && (cs->sync.kind & HK_SYNC_GFX))
      cmd->sync.last_non_exact_gfx_vdm =
         hk_sync_later(cmd->sync.last_non_exact_gfx_vdm, cs);
}

static void
att_barrier_stream_wait(const struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_cs *cut);

void
hk_sync_note_pass_query(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *gfx = cmd->current_cs.gfx;
   if (!gfx) {
      /* A query begun outside a render pass may span later passes: fold any
       * deferred attachment or explicit CDM read-only image barriers so those
       * passes keep execution order. */
      hk_sync_fold_att_barrier(cmd);
      hk_sync_fold_cdm_ro_img_barriers(cmd);
      return;
   }
   gfx->sync.att_exact = false;
   note_non_exact_gfx_vdm(cmd, gfx);
   if (cmd->sync.att_barrier_vdm &&
       gfx->sync.seq <= cmd->sync.att_barrier_vdm->sync.seq)
      hk_sync_fold_att_barrier(cmd);
   if (cmd->sync.cdm_ro_img_barrier_exec_count) {
      struct hk_sync_dep cdm_exec;
      cdm_ro_img_exec_dep(cmd, gfx, &cdm_exec);
      if (cdm_exec.cut || cdm_exec.prior) {
         const struct hk_sync_dep cdep[HK_SYNC_NUM_SQ] = {{0}, cdm_exec};
         hk_sync_restore_usc_inval(cmd, gfx);
         hk_sync_stream_wait(gfx, cdep);
         usc_inval_update_coverage(gfx);
      }
      hk_sync_fold_cdm_ro_img_barriers(cmd);
   }
   bool changed = false;
   if (gfx->sync.cdm_ro_fallback.cut || gfx->sync.cdm_ro_fallback.prior) {
      const struct hk_sync_dep cdep[HK_SYNC_NUM_SQ] = {
         {0}, gfx->sync.cdm_ro_fallback,
      };
      hk_sync_restore_usc_inval(cmd, gfx);
      hk_sync_stream_wait(gfx, cdep);
      gfx->sync.cdm_ro_fallback = (struct hk_sync_dep){0};
      changed = true;
   }
   if (gfx->sync.att_barrier_fallback) {
      if (!hk_sync_load_hazard_frag(hk_cmd_buffer_device(cmd)))
         hk_sync_restore_usc_inval(cmd, gfx);
      att_barrier_stream_wait(cmd, gfx, gfx->sync.att_barrier_fallback);
      gfx->sync.att_barrier_fallback = NULL;
      changed = true;
   }
   if (!changed)
      return;
   usc_inval_update_coverage(gfx);
   cmd->sync.epoch++;
}

/* A draw reads an image that earlier renders may have had as an attachment, and
 * that isn't an attachment of this one: take the wait that was deferred to
 * renders whose attachments overlap. */
void
hk_sync_note_input_only_read(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   if (!cs->sync.att_barrier_fallback)
      return;
   /* The read goes through the texture cache, as in hk_sync_frag_images(). */
   hk_sync_restore_usc_inval(cmd, cs);
   att_barrier_stream_wait(cmd, cs, cs->sync.att_barrier_fallback);
   cs->sync.att_barrier_fallback = NULL;
   usc_inval_update_coverage(cs);
   cmd->sync.epoch++;
}

void
hk_sync_note_memory_write(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   if (cs->sync.att_barrier_fallback) {
      att_barrier_stream_wait(cmd, cs, cs->sync.att_barrier_fallback);
      cs->sync.att_barrier_fallback = NULL;
   }
   if (cs->sync.cdm_ro_fallback.cut || cs->sync.cdm_ro_fallback.prior) {
      const struct hk_sync_dep cdep[HK_SYNC_NUM_SQ] = {
         {0}, cs->sync.cdm_ro_fallback,
      };
      stream_wait_frag(cs, cdep);
      cs->sync.cdm_ro_fallback = (struct hk_sync_dep){0};
   }
   if (cs->sync.skip_fallback[HK_SYNC_VDM] ||
       cs->sync.skip_fallback[HK_SYNC_CDM]) {
      const struct hk_sync_dep skip[HK_SYNC_NUM_SQ] = {
         {.cut = cs->sync.skip_fallback[HK_SYNC_VDM]},
         {.cut = cs->sync.skip_fallback[HK_SYNC_CDM]},
      };
      stream_wait_frag(cs, skip);
      if (cs->type != HK_CS_VDM)
         memset(cs->sync.skip_fallback, 0, sizeof(cs->sync.skip_fallback));
   }
   if (cs->type == HK_CS_VDM && cmd->sync.cdm_ro_img_barrier_exec_count) {
      struct hk_sync_dep cdm_exec;
      cdm_ro_img_exec_dep(cmd, cs, &cdm_exec);
      if (cdm_exec.cut || cdm_exec.prior) {
         const struct hk_sync_dep cdep[HK_SYNC_NUM_SQ] = {{0}, cdm_exec};
         stream_wait_frag(cs, cdep);
      }
   }
   cs->sync.att_exact = false;
   hk_sync_reset_vtx_range_checked(&cs->sync);
   note_non_exact_gfx_vdm(cmd, cs);
   if (cmd->sync.att_barrier_vdm &&
       cs->sync.seq <= cmd->sync.att_barrier_vdm->sync.seq)
      hk_sync_fold_att_barrier(cmd);
   hk_sync_restore_usc_inval(cmd, cs);
   cmd->sync.usc_inval_vdm = NULL;
   const uint16_t kind =
      hk_sync_with_xfer_mem(cs->sync.kind | HK_SYNC_GFX_MEM,
                            cs->type == HK_CS_VDM);
   if (kind == cs->sync.kind)
      return;
   cs->sync.kind = kind;
   if (cs->type == HK_CS_VDM)
      cs->sync.frag_vdm_mem_covered = cs;
   note_last(cmd, cs);
}

static void
sync_barrier_with_dep_bloom(struct hk_cmd_buffer *cmd,
                            const struct hk_sync_dep dep[HK_SYNC_NUM_SQ],
                            uint16_t src_kinds, uint16_t dst_kinds,
                            bool full_xfer_barrier, uint64_t cdm_img_bloom,
                            bool gfx_may_sync_img,
                            const struct hk_sync_dep *vtx_img_vdm)
{
   /* The dependencies an acceleration-structure build records between its
    * own commands order only its compute and transfer work: nothing else is
    * recorded until the build returns, and later work is ordered after the
    * build by the application's own dependency on it. Their DRAW_INDIRECT
    * destination (the build's indirect dispatches read their sizes) names no
    * render, so they must not order later renders' vertex halves. */
   if (cmd->sync.as_build)
      dst_kinds &= HK_SYNC_COMPUTE | HK_SYNC_XFER;

   if (!src_kinds || !dst_kinds)
      return;

   if (unlikely(cmd->state.oq_pending_render) &&
       ((src_kinds & HK_SYNC_STAMP) ||
        !(cmd->pass_merge.valid &&
          cmd->state.oq_pending_render == cmd->pass_merge.cs)))
      hk_flush_oq_pending(cmd);
   if (cmd->sync.lead_ts_vdm && cmd->sync.lead_ts_vdm != cmd->current_cs.gfx)
      hk_sync_resolve_lead_ts(cmd, false);
   cmd->sync.epoch++;
   if (dep[HK_SYNC_CDM].cut && dep[HK_SYNC_CDM].cut == cmd->current_cs.cs) {
      cmd->current_cs.cs->unflushed_cut = true;
      cmd->current_cs.cs->unflushed_avail = true;
   }

   /* A dependency from the transfer stage into any graphics stage orders
    * every noted transfer write as the application asked. */
   if ((src_kinds & HK_SYNC_XFER) &&
       (dst_kinds & (HK_SYNC_GFX | HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG |
                     HK_SYNC_GFX_VTX_MEM | HK_SYNC_GFX_VTX_VB |
                     HK_SYNC_GFX_VTX_UBO)) &&
       hk_sync_xfer_pending(&cmd->sync))
      xfer_forget_upto(&cmd->sync, UINT32_MAX);



   /* Native AGX3 and M5: of the renders this dependency orders
    * pre-rasterization work after, graphics or transfer, only those that wrote
    * memory other than their attachments can hand that work anything it reads
    * without an image. Map HK_SYNC_GFX to HK_SYNC_GFX_MEM and HK_SYNC_XFER to
    * HK_SYNC_XFER_MEM separately so a pure COPY -> pre-rasterization barrier
    * does not wait on unrelated memory-writing graphics renders. The fragment
    * half and pre-raster external-memory writers (vtx_exec) keep the whole
    * dependency via HK_SYNC_GFX_FRAG; image-reading vertex work joins it via
    * HK_SYNC_GFX_IMG only when the barrier can actually synchronize an image
    * access (not a buffer-only barrier). The compute subqueue's requirement is
    * unchanged: the kernel orders both halves after compute work either way.
    *
    * A dependency from compute work alone names no render, but a chain through
    * the compute stage can lead it to one, also by way of a copy, and the same
    * holds for that one. */
   const uint16_t render_kinds = HK_SYNC_GFX | HK_SYNC_XFER;
   const bool from_renders = src_kinds & render_kinds;
   const bool through_compute =
      (src_kinds & (render_kinds | HK_SYNC_COMPUTE | HK_SYNC_STAMP |
                    HK_SYNC_QRESET)) == HK_SYNC_COMPUTE &&
      (dep[HK_SYNC_VDM].cut || dep[HK_SYNC_VDM].prior);
   const uint16_t vtx_gate_kinds =
      HK_SYNC_GFX_VTX_MEM | HK_SYNC_GFX_VTX_VB | HK_SYNC_GFX_VTX_UBO;
   const bool agx3_path = hk_sync_image_class(cmd);
   if ((from_renders || through_compute) &&
       (dst_kinds & (HK_SYNC_GFX | vtx_gate_kinds)) &&
       agx3_path) {
      struct hk_sync_dep vtx = dep[HK_SYNC_VDM];
      vtx.cut = memory_cut(vtx.cut);
      vtx.prior = hk_sync_vertex_prior(vtx.prior);
      if (vtx.prior & HK_SYNC_XFER)
         vtx.prior = (vtx.prior & ~HK_SYNC_XFER) | HK_SYNC_XFER_MEM;
      if (dst_kinds & HK_SYNC_GFX) {
         const unsigned gfx = util_logbase2(HK_SYNC_GFX);
         sync_req_dep_max(&cmd->sync, gfx, HK_SYNC_VDM, &vtx);
         sync_req_dep_max(&cmd->sync, gfx, HK_SYNC_CDM, &dep[HK_SYNC_CDM]);
         dst_kinds &= ~HK_SYNC_GFX;
         if (from_renders) {
            dst_kinds |= HK_SYNC_GFX_FRAG |
                         (gfx_may_sync_img ? HK_SYNC_GFX_IMG : 0);
            if (gfx_may_sync_img && !cdm_img_bloom)
               cdm_img_bloom = UINT64_MAX;
         } else {
            /* The compute work holds both halves through HK_SYNC_GFX, whatever
             * image it wrote. */
            sync_req_dep_max(&cmd->sync, util_logbase2(HK_SYNC_GFX_FRAG),
                             HK_SYNC_VDM, &dep[HK_SYNC_VDM]);
            if (gfx_may_sync_img)
               sync_req_dep_max(&cmd->sync, util_logbase2(HK_SYNC_GFX_IMG),
                                HK_SYNC_VDM, &dep[HK_SYNC_VDM]);
         }
      }
      u_foreach_bit(k, dst_kinds & vtx_gate_kinds) {
         sync_req_dep_max(&cmd->sync, k, HK_SYNC_VDM, &vtx);
         sync_req_dep_max(&cmd->sync, k, HK_SYNC_CDM, &dep[HK_SYNC_CDM]);
      }
      dst_kinds &= ~vtx_gate_kinds;
   }

   u_foreach_bit(d, dst_kinds) {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         const struct hk_sync_dep *src_dep =
            (sq == HK_SYNC_VDM && BITFIELD_BIT(d) == HK_SYNC_GFX_IMG &&
             vtx_img_vdm && agx3_path)
               ? vtx_img_vdm
               : &dep[sq];
         sync_req_dep_max(&cmd->sync, d, sq, src_dep);
      }
   }
   if ((dst_kinds & (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG)) &&
       (cmd->sync.att_barrier_vdm || cmd->sync.att_transition_vdm ||
        cmd->sync.frag_img_barrier_count)) {
      struct hk_cs *frag_cut =
         cmd->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_VDM].cut;
      if ((dst_kinds & HK_SYNC_GFX_FRAG) && frag_cut) {
         if (cmd->sync.att_barrier_vdm &&
             frag_cut->sync.seq >= cmd->sync.att_barrier_vdm->sync.seq)
            cmd->sync.att_barrier_vdm = NULL;
         if (cmd->sync.att_transition_vdm &&
             frag_cut->sync.seq >= cmd->sync.att_transition_vdm->sync.seq) {
            cmd->sync.att_transition_bloom = 0;
            cmd->sync.att_transition_vdm = NULL;
         }
      }
      frag_img_barriers_prune(&cmd->sync);
   }
   if (dst_kinds & HK_SYNC_GFX_FRAG) {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         struct hk_cs *skip = cmd->sync.barrier_skip[sq];
         const struct hk_cs *cut =
            cmd->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][sq].cut;
         if (skip && cut && !hk_sync_before(cut, skip))
            cmd->sync.barrier_skip[sq] = NULL;
      }
   }
   if ((dst_kinds & HK_SYNC_GFX_FRAG) && cmd->sync.cdm_att_transition_cdm) {
      const struct hk_cs *cut =
         cmd->sync.req[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_CDM].cut;
      if (cut && cut->sync.seq >= cmd->sync.cdm_att_transition_cdm->sync.seq) {
         cmd->sync.cdm_att_transition_bloom = 0;
         cmd->sync.cdm_att_transition_cdm = NULL;
      }
   }
   if ((dst_kinds & HK_SYNC_GFX_IMG) &&
       (dep[HK_SYNC_CDM].cut || dep[HK_SYNC_CDM].prior))
      cmd->sync.cdm_img_bloom |= cdm_img_bloom;
   if ((dst_kinds & (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG)) &&
       cmd->sync.cdm_ro_img_barrier_count)
      cdm_ro_img_barriers_prune(&cmd->sync);

   cmd->sync.cs_check_pending = true;
}

static void
hk_sync_barrier_with_dep(struct hk_cmd_buffer *cmd,
                         const struct hk_sync_dep dep[HK_SYNC_NUM_SQ],
                         uint16_t src_kinds, uint16_t dst_kinds,
                         bool full_xfer_barrier)
{
   sync_barrier_with_dep_bloom(cmd, dep, src_kinds, dst_kinds,
                               full_xfer_barrier, UINT64_MAX, true, NULL);
}

void
hk_sync_barrier(struct hk_cmd_buffer *cmd, uint16_t src_kinds,
                uint16_t dst_kinds)
{
   if (!src_kinds || !dst_kinds)
      return;

   if (unlikely(cmd->state.oq_pending_render) &&
       ((src_kinds & HK_SYNC_STAMP) ||
        !(cmd->pass_merge.valid &&
          cmd->state.oq_pending_render == cmd->pass_merge.cs)))
      hk_flush_oq_pending(cmd);

   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   barrier_source_dependencies(cmd, src_kinds, 0, dep);
   hk_sync_barrier_with_dep(cmd, dep, src_kinds,
                            hk_sync_second_scope(dst_kinds), true);
}

/* Add a barrier's second scope to dst if it continues a chain through
 * HK_SYNC_CHAIN_COMPUTE. */
static void
add_compute_chain_dst(VkPipelineStageFlags2 src_stages,
                      VkPipelineStageFlags2 dst_stages, uint16_t *dst)
{
   if (stage_first_scope(src_stages) & HK_SYNC_CHAIN_COMPUTE)
      *dst |= hk_sync_kinds_dst(dst_stages) | hk_sync_chain_classes(dst_stages);
}

void
hk_sync_dependency_barrier(struct hk_cmd_buffer *cmd,
                           const VkDependencyInfo *info, bool image_class)
{
   uint16_t src_kinds, dst_kinds;
   hk_sync_dependency_kinds(info, image_class, &src_kinds, &dst_kinds);
   hk_sync_dependency_chains(info, &src_kinds, &dst_kinds);

   const uint16_t mixed = HK_SYNC_CHAIN_COMPUTE | HK_SYNC_CHAIN_BUILD;
   if ((src_kinds & mixed) != mixed) {
      hk_sync_barrier(cmd, src_kinds, dst_kinds);
      return;
   }

   /* The union would make acceleration-structure builds that wait for each
    * other wait for the chain of another barrier too. Take the chain as it was
    * before: the barriers of one command do not chain with each other. */
   struct hk_sync_dep chain[HK_SYNC_NUM_SQ];
   memcpy(chain, cmd->sync.req[util_logbase2(HK_SYNC_CHAIN_COMPUTE)],
          sizeof(chain));
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      chain[sq].prior |= HK_SYNC_COMPUTE | HK_SYNC_CHAIN_COMPUTE;

   uint16_t chain_dst = 0;
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      add_compute_chain_dst(b->srcStageMask, b->dstStageMask, &chain_dst);
   }
   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      add_compute_chain_dst(b->srcStageMask, b->dstStageMask, &chain_dst);
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      add_compute_chain_dst(b->srcStageMask, b->dstStageMask, &chain_dst);
   }
   hk_sync_barrier(cmd, src_kinds & ~HK_SYNC_CHAIN_COMPUTE, dst_kinds);
   hk_sync_barrier_with_dep(cmd, chain, HK_SYNC_COMPUTE, chain_dst, true);
}

void
hk_sync_note_buffer_bind(struct hk_device *dev, struct hk_device_memory *mem,
                         VkBufferUsageFlags2 usage)
{
   if (!mem)
      return;

   const bool non_clear = (usage & ~VK_BUFFER_USAGE_TRANSFER_DST_BIT) != 0;

   if (!p_atomic_read(&mem->has_buffer_binding)) {
      p_atomic_set(&mem->has_buffer_binding, true);
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
   }

   if (non_clear && !p_atomic_read(&mem->has_non_clear_buffer_binding)) {
      p_atomic_set(&mem->has_non_clear_buffer_binding, true);
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      if (dev && p_atomic_read(&mem->has_image_binding))
         p_atomic_inc(&dev->buffer_alias_mem_gen);
   }
}

/* Classify whether rendering to `image` as an attachment can write bytes that
 * a later pre-rasterization stage or USC buffer read may validly observe
 * without going through an image (requiring HK_SYNC_GFX_MEM).
 *
 * Under Vulkan 11.8 (Memory Aliasing), a VK_IMAGE_TILING_OPTIMAL image's raw
 * storage layout is implementation-defined and cannot validly be read via an
 * aliasing VkBuffer; only WAW overwrites (by Compute, Transfer, Fragment,
 * Host, or a pre-rasterization memory writer) or another aliasing optimal
 * VkImage may validly follow it, all of which are already ordered by
 * HK_SYNC_GFX / HK_SYNC_GFX_FRAG / HK_SYNC_GFX_IMG without HK_SYNC_GFX_MEM.
 *
 * Non-optimal (linear and DRM-format-modifier), sparse, unbound, and
 * external/imported/exported ALIAS_BIT attachments still reach memory
 * (HK_SYNC_GFX_MEM). */
bool
hk_image_attachment_reaches_memory(const struct hk_image *image,
                                   bool *alias_image_out)
{
   (void)alias_image_out;
   if (image->swapchain_memory)
      return false;
   if (image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                  VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)))
      return true;
   if (!(image->vk.create_flags & VK_IMAGE_CREATE_ALIAS_BIT))
      return false;
   if (image->ax03 || image->vk.external_handle_types != 0 ||
       image->plane_count == 0 || image->plane_count > ARRAY_SIZE(image->planes))
      return true;

   for (unsigned p = 0; p < image->plane_count; ++p) {
      const struct hk_device_memory *mem = image->planes[p].mem;
      if (!mem || mem->alias_import || mem->alias_fd ||
          mem->host_alias_tracked || mem->vk.export_handle_types != 0 ||
          mem->vk.import_handle_type != 0)
         return true;
   }

   return false;
}

static bool
hk_image_va_bind_eligible(const struct hk_image *image,
                          const struct hk_device_memory *mem,
                          uint64_t *lo_out, uint64_t *hi_out)
{
   if (!image || !mem || image->disjoint || image->swapchain_memory ||
       image->ax03 || image->vk.tiling != VK_IMAGE_TILING_OPTIMAL ||
       image->vk.external_handle_types != 0 ||
       (image->vk.create_flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                                  VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                  VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)) ||
       (image->plane_count > 1 && !hk_split_depth_stencil(image->vk.format)) ||
       image->plane_count == 0 ||
       image->plane_count > ARRAY_SIZE(image->planes))
      return false;

   if (mem->alias_import || mem->alias_fd || mem->host_alias_tracked ||
       mem->vk.export_handle_types != 0 || mem->vk.import_handle_type != 0 ||
       mem->vk.host_ptr != NULL ||
       (mem->bo && (mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                                      AGX_BO_HOST_PTR))))
      return false;

   uint64_t lo = UINT64_MAX;
   uint64_t hi = 0;
   for (uint8_t p = 0; p < image->plane_count; ++p) {
      const struct hk_image_plane *plane = &image->planes[p];
      if (plane->mem != mem || !plane->addr || plane->va ||
          !plane->layout.size_B ||
          plane->bo_offset_B > UINT64_MAX - plane->layout.size_B)
         return false;
      lo = MIN2(lo, plane->bo_offset_B);
      hi = MAX2(hi, plane->bo_offset_B + plane->layout.size_B);
   }
   if (lo >= hi)
      return false;

   *lo_out = lo;
   *hi_out = hi;
   return true;
}

static bool
hk_buffer_va_bind_eligible(const struct hk_buffer *buffer,
                           const struct hk_device_memory *mem, uint64_t offset,
                           uint64_t *lo_out, uint64_t *hi_out)
{
   if (!buffer || !mem || buffer->va != NULL ||
       (buffer->vk.create_flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                                   VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                                   VK_BUFFER_CREATE_SPARSE_ALIASED_BIT)) ||
       !buffer->vk.size || offset > UINT64_MAX - buffer->vk.size)
      return false;

   if (mem->alias_import || mem->alias_fd || mem->host_alias_tracked ||
       mem->vk.export_handle_types != 0 || mem->vk.import_handle_type != 0 ||
       mem->vk.host_ptr != NULL ||
       (mem->bo && (mem->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE |
                                      AGX_BO_HOST_PTR))))
      return false;

   *lo_out = offset;
   *hi_out = offset + buffer->vk.size;
   return true;
}

static bool
hk_sync_poison_mem_image_va_binds_locked(struct hk_device_memory *mem)
{
   bool bumped = false;
   if (!mem->image_va_binds_all_aliased) {
      rb_tree_foreach(struct hk_image, other, &mem->image_va_binds,
                      va_bind_node.node) {
         if (!__atomic_load_n(&other->has_va_alias, __ATOMIC_RELAXED)) {
            __atomic_store_n(&other->has_va_alias, 1, __ATOMIC_RELAXED);
            bumped = true;
         }
      }
   }
   return bumped;
}

static bool
hk_sync_poison_mem_buf_va_binds_locked(struct hk_device_memory *mem)
{
   bool aliased = false;
   if (!mem->buf_va_binds_all_aliased) {
      rb_tree_foreach(struct hk_image, other, &mem->image_va_binds,
                      va_bind_node.node) {
         if (!__atomic_load_n(&other->has_buf_va_alias, __ATOMIC_RELAXED)) {
            __atomic_store_n(&other->has_buf_va_alias, 1, __ATOMIC_RELEASE);
            __atomic_store_n(&other->g17p_storage_uncomp_mips, 0u,
                             __ATOMIC_RELEASE);
            __atomic_store_n(&other->g17p_storage_uncomp_layers_m0, 0ull,
                             __ATOMIC_RELEASE);
            aliased = true;
         }
      }
   }
   return aliased;
}

void
hk_sync_note_image_bind(struct hk_device *dev, struct hk_image *image,
                        struct hk_device_memory *mem)
{
   if (!dev || !image || !mem)
      return;

   uint64_t lo = 0, hi = 0;
   const bool eligible = hk_image_va_bind_eligible(image, mem, &lo, &hi);
   const uint8_t img_dim = hk_image_type_dim_bit(image->vk.image_type);

   simple_mtx_lock(&dev->image_va_binds_lock);

   mem->bound_image_dims |= img_dim;
   const bool mem_has_multi_dims =
      (mem->bound_image_dims & (mem->bound_image_dims - 1)) != 0;
   bool bumped = false;
   bool buf_bumped = false;
   bool poison_all = false;
   bool cross_type = false;
   if (!eligible) {
      buf_bumped = true;
      if (mem_has_multi_dims || img_dim != HK_IMG_DIM_2D)
         cross_type = true;
      if (!mem->image_va_binds_all_aliased) {
         bumped = hk_sync_poison_mem_image_va_binds_locked(mem);
         poison_all = true;
      }
      if (image->va_bind_mem) {
         uinterval_tree_remove(&image->va_bind_mem->image_va_binds,
                               &image->va_bind_node);
         image->va_bind_mem = NULL;
      }
      image->va_bind_tracked = false;
      image->va_bind_checked = true;
      image->bound_va_aliased = true;
      __atomic_store_n(&image->has_va_alias, 1, __ATOMIC_RELEASE);
      __atomic_store_n(&image->has_buf_va_alias, 1, __ATOMIC_RELEASE);
   } else {
      if (image->va_bind_mem) {
         uinterval_tree_remove(&image->va_bind_mem->image_va_binds,
                               &image->va_bind_node);
         image->va_bind_mem = NULL;
      }
      const struct uinterval units = hk_va_bind_units(lo, hi);
      bool overlaps = mem->image_va_binds_all_aliased;
      if (overlaps) {
         if (mem_has_multi_dims || img_dim != HK_IMG_DIM_2D)
            cross_type = true;
      } else {
         uinterval_tree_foreach(struct hk_image, other, units,
                                &mem->image_va_binds, va_bind_node) {
            if (other->va_bind_lo < hi && lo < other->va_bind_hi) {
               overlaps = true;
               if (hk_image_type_dim_bit(other->vk.image_type) != img_dim)
                  cross_type = true;
               if (!__atomic_load_n(&other->has_va_alias, __ATOMIC_RELAXED)) {
                  __atomic_store_n(&other->has_va_alias, 1, __ATOMIC_RELAXED);
                  bumped = true;
               }
            }
         }
      }
      bool buf_overlaps = mem->buf_va_binds_all_aliased;
      if (!buf_overlaps) {
         uinterval_tree_foreach(struct hk_buffer, buf, units,
                                &mem->buffer_va_binds, va_bind_node) {
            if (buf->va_bind_lo < hi && lo < buf->va_bind_hi) {
               buf_overlaps = true;
               if (!overlaps) {
                  overlaps = true;
                  bumped = true;
               }
               break;
            }
         }
      }
      if (buf_overlaps)
         buf_bumped = true;
      image->va_bind_lo = lo;
      image->va_bind_hi = hi;
      image->va_bind_mem = mem;
      __atomic_store_n(&image->has_va_alias, overlaps ? 1 : 0,
                       __ATOMIC_RELEASE);
      __atomic_store_n(&image->has_buf_va_alias, buf_overlaps ? 1 : 0,
                       __ATOMIC_RELEASE);
      image->va_bind_tracked = true;
      image->va_bind_checked = true;
      image->bound_va_aliased = overlaps;
      image->va_bind_node.interval = units;
      uinterval_tree_insert(&mem->image_va_binds, &image->va_bind_node);
      p_atomic_set(&mem->has_image_va_binds, true);
   }

   if (cross_type)
      __atomic_store_n(&dev->had_cross_type_image_alias, 1, __ATOMIC_RELEASE);
   if (bumped) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      __atomic_fetch_add(&dev->image_va_alias_gen, 1, __ATOMIC_SEQ_CST);
   }
   if (buf_bumped) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      __atomic_fetch_add(&dev->buf_img_va_alias_gen, 1, __ATOMIC_SEQ_CST);
   }
   if (poison_all)
      __atomic_store_n(&mem->image_va_binds_all_aliased, true, __ATOMIC_RELEASE);
   simple_mtx_unlock(&dev->image_va_binds_lock);
}

void
hk_sync_note_buffer_va_bind(struct hk_device *dev, struct hk_buffer *buffer,
                            struct hk_device_memory *mem, uint64_t offset)
{
   if (!dev || !buffer || !mem)
      return;

   uint64_t lo = 0, hi = 0;
   const bool eligible =
      hk_buffer_va_bind_eligible(buffer, mem, offset, &lo, &hi);

   simple_mtx_lock(&dev->image_va_binds_lock);

   if (buffer->va_bind_mem) {
      uinterval_tree_remove(&buffer->va_bind_mem->buffer_va_binds,
                            &buffer->va_bind_node);
      buffer->va_bind_mem = NULL;
   }

   const bool had_img_destroy = mem->had_image_destroy;
   bool bumped = false;
   bool buf_aliased = false;
   bool poison_all = false;
   bool poison_buf_all = false;
   if (!eligible) {
      if (!mem->image_va_binds_all_aliased) {
         bumped = hk_sync_poison_mem_image_va_binds_locked(mem);
         poison_all = true;
      }
      if (!mem->buf_va_binds_all_aliased) {
         buf_aliased = hk_sync_poison_mem_buf_va_binds_locked(mem);
         poison_buf_all = true;
      }
      buffer->va_bind_tracked = false;
      buffer->va_bind_checked = true;
   } else if (mem->image_va_binds_all_aliased) {
      /* Buffer is not inserted into buffer_va_binds once image_va_binds is
       * poisoned: fall back to memory-wide buffer aliasing for tracked images. */
      if (!mem->buf_va_binds_all_aliased) {
         buf_aliased = hk_sync_poison_mem_buf_va_binds_locked(mem);
         poison_buf_all = true;
      }
      buffer->va_bind_tracked = false;
      buffer->va_bind_checked = true;
   } else {
      const struct uinterval units = hk_va_bind_units(lo, hi);
      uinterval_tree_foreach(struct hk_image, img, units, &mem->image_va_binds,
                             va_bind_node) {
         if (img->va_bind_lo < hi && lo < img->va_bind_hi) {
            if (!__atomic_load_n(&img->has_va_alias, __ATOMIC_RELAXED)) {
               __atomic_store_n(&img->has_va_alias, 1, __ATOMIC_RELAXED);
               bumped = true;
            }
            if (!__atomic_load_n(&img->has_buf_va_alias, __ATOMIC_RELAXED)) {
               __atomic_store_n(&img->has_buf_va_alias, 1, __ATOMIC_RELEASE);
               __atomic_store_n(&img->g17p_storage_uncomp_mips, 0u,
                                __ATOMIC_RELEASE);
               __atomic_store_n(&img->g17p_storage_uncomp_layers_m0, 0ull,
                                __ATOMIC_RELEASE);
               buf_aliased = true;
            }
         }
      }
      buffer->va_bind_lo = lo;
      buffer->va_bind_hi = hi;
      buffer->va_bind_mem = mem;
      buffer->va_bind_tracked = true;
      buffer->va_bind_checked = true;
      buffer->va_bind_node.interval = units;
      uinterval_tree_insert(&mem->buffer_va_binds, &buffer->va_bind_node);
      p_atomic_set(&mem->has_buffer_va_binds, true);
   }

   if (bumped) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      __atomic_fetch_add(&dev->image_va_alias_gen, 1, __ATOMIC_SEQ_CST);
   } else if (buf_aliased || poison_buf_all) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
   }
   if (bumped || buf_aliased || poison_buf_all || had_img_destroy) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      __atomic_fetch_add(&dev->buf_img_va_alias_gen, 1, __ATOMIC_SEQ_CST);
   }
   if (poison_all) {
      if ((mem->bound_image_dims & ~HK_IMG_DIM_2D) != 0)
         __atomic_store_n(&dev->had_cross_type_image_alias, 1,
                          __ATOMIC_RELEASE);
      __atomic_store_n(&mem->image_va_binds_all_aliased, true, __ATOMIC_RELEASE);
   }
   if (poison_buf_all)
      __atomic_store_n(&mem->buf_va_binds_all_aliased, true, __ATOMIC_RELEASE);
   simple_mtx_unlock(&dev->image_va_binds_lock);
}

void
hk_sync_note_buffer_destroy(struct hk_device *dev, struct hk_buffer *buffer)
{
   if (!dev || !buffer || !buffer->va_bind_tracked)
      return;

   simple_mtx_lock(&dev->image_va_binds_lock);
   if (buffer->va_bind_mem) {
      uinterval_tree_remove(&buffer->va_bind_mem->buffer_va_binds,
                            &buffer->va_bind_node);
      buffer->va_bind_mem = NULL;
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);
   buffer->va_bind_tracked = false;
}

void
hk_sync_note_memory_va_alias_all_ex(struct hk_device *dev,
                                    struct hk_device_memory *mem,
                                    bool poison_buf)
{
   if (!dev || !mem ||
       (__atomic_load_n(&mem->image_va_binds_all_aliased, __ATOMIC_ACQUIRE) &&
        (!poison_buf ||
         __atomic_load_n(&mem->buf_va_binds_all_aliased, __ATOMIC_ACQUIRE))))
      return;

   simple_mtx_lock(&dev->image_va_binds_lock);
   bool bumped = false;
   bool buf_aliased = false;
   bool poison_all = false;
   bool poison_buf_all = false;
   if (!mem->image_va_binds_all_aliased) {
      bumped = hk_sync_poison_mem_image_va_binds_locked(mem);
      poison_all = true;
   }
   if (poison_buf && !mem->buf_va_binds_all_aliased) {
      buf_aliased = hk_sync_poison_mem_buf_va_binds_locked(mem);
      poison_buf_all = true;
   }
   if (bumped) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      __atomic_fetch_add(&dev->image_va_alias_gen, 1, __ATOMIC_SEQ_CST);
   } else if (buf_aliased || poison_buf_all) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
   }
   if (buf_aliased || poison_buf_all || (poison_buf && bumped)) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      __atomic_fetch_add(&dev->buf_img_va_alias_gen, 1, __ATOMIC_SEQ_CST);
   }
   if (poison_all) {
      if ((mem->bound_image_dims & ~HK_IMG_DIM_2D) != 0)
         __atomic_store_n(&dev->had_cross_type_image_alias, 1,
                          __ATOMIC_RELEASE);
      __atomic_store_n(&mem->image_va_binds_all_aliased, true,
                       __ATOMIC_RELEASE);
   }
   if (poison_buf_all)
      __atomic_store_n(&mem->buf_va_binds_all_aliased, true, __ATOMIC_RELEASE);
   simple_mtx_unlock(&dev->image_va_binds_lock);
}

void
hk_sync_note_memory_va_alias_all(struct hk_device *dev,
                                 struct hk_device_memory *mem)
{
   hk_sync_note_memory_va_alias_all_ex(dev, mem, true);
}

void
hk_sync_note_image_destroy(struct hk_device *dev, struct hk_image *image)
{
   if (!dev || !image || !image->va_bind_tracked)
      return;

   simple_mtx_lock(&dev->image_va_binds_lock);
   const bool was_bound = image->va_bind_mem != NULL;
   if (was_bound) {
      image->va_bind_mem->had_image_destroy = true;
      uinterval_tree_remove(&image->va_bind_mem->image_va_binds,
                            &image->va_bind_node);
      image->va_bind_mem = NULL;
   }
   if (was_bound) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      __atomic_fetch_add(&dev->image_va_alias_gen, 1, __ATOMIC_SEQ_CST);
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);
   image->va_bind_tracked = false;
}

void
hk_sync_note_memory_free(struct hk_device *dev, struct hk_device_memory *mem)
{
   if (!dev || !mem ||
       (!p_atomic_read(&mem->has_image_va_binds) &&
        !p_atomic_read(&mem->has_buffer_va_binds)))
      return;

   simple_mtx_lock(&dev->image_va_binds_lock);
   bool bumped = false;
   rb_tree_foreach(struct hk_image, img, &mem->image_va_binds,
                   va_bind_node.node) {
      img->va_bind_mem = NULL;
      bumped = true;
   }
   rb_tree_foreach(struct hk_buffer, buf, &mem->buffer_va_binds,
                   va_bind_node.node)
      buf->va_bind_mem = NULL;
   rb_tree_init(&mem->image_va_binds);
   rb_tree_init(&mem->buffer_va_binds);
   if (bumped) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      __atomic_fetch_add(&dev->image_va_alias_gen, 1, __ATOMIC_SEQ_CST);
      __atomic_fetch_add(&dev->buf_img_va_alias_gen, 1, __ATOMIC_SEQ_CST);
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);
}

void
hk_sync_note_alias_att_bloom_ex(struct hk_cmd_buffer *cmd, uint64_t alias_gen,
                                uint64_t buf_img_gen)
{
   if (!cmd)
      return;
   if (!cmd->sync.used_alias_att_bloom) {
      cmd->sync.used_alias_att_bloom = true;
      cmd->sync.alias_att_bloom_gen = alias_gen;
      cmd->sync.alias_buf_img_gen = buf_img_gen;
   } else {
      if (alias_gen < cmd->sync.alias_att_bloom_gen)
         cmd->sync.alias_att_bloom_gen = alias_gen;
      if (buf_img_gen < cmd->sync.alias_buf_img_gen)
         cmd->sync.alias_buf_img_gen = buf_img_gen;
   }
}

void
hk_sync_note_alias_att_bloom(struct hk_cmd_buffer *cmd, uint64_t alias_gen)
{
   if (!cmd)
      return;
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint64_t buf_img_gen =
      dev ? __atomic_load_n(&dev->buf_img_va_alias_gen, __ATOMIC_SEQ_CST) : 0;
   hk_sync_note_alias_att_bloom_ex(cmd, alias_gen, buf_img_gen);
}

static uint64_t
hk_image_att_bloom_impl(struct hk_cmd_buffer *cmd, const struct vk_image *image)
{
   if (!image)
      return 0;

   const struct hk_image *hk_img = container_of(image, struct hk_image, vk);
   const VkImageCreateFlags sparse_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   if (hk_img->plane_count == 0 ||
       hk_img->plane_count > ARRAY_SIZE(hk_img->planes) ||
       hk_img->disjoint ||
       (hk_img->plane_count > 1 && !hk_split_depth_stencil(image->format)) ||
       hk_img->swapchain_memory || hk_img->ax03 ||
       image->external_handle_types ||
       (image->create_flags & sparse_flags) ||
       image->tiling != VK_IMAGE_TILING_OPTIMAL)
      return UINT64_MAX;

   const bool is_alias = (image->create_flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0;
   const bool track_alias_gen = is_alias || hk_img->va_bind_tracked;
   uint64_t alias_gen = 0;
   uint64_t buf_img_gen = 0;
   if (is_alias && !hk_img->va_bind_tracked)
      return UINT64_MAX;
   if (track_alias_gen && cmd) {
      const struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (!dev)
         return UINT64_MAX;
      alias_gen = __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST);
      buf_img_gen =
         __atomic_load_n(&dev->buf_img_va_alias_gen, __ATOMIC_SEQ_CST);
   }

   if (__atomic_load_n(&hk_img->has_va_alias, __ATOMIC_SEQ_CST) != 0)
      return UINT64_MAX;

   uint64_t bloom = 0;
   for (uint8_t p = 0; p < hk_img->plane_count; ++p) {
      if (!hk_img->planes[p].addr)
         return UINT64_MAX;
      bloom |= hk_sync_image_bloom(hk_img->planes[p].addr);
   }

   if (track_alias_gen && cmd)
      hk_sync_note_alias_att_bloom_ex(cmd, alias_gen, buf_img_gen);

   return bloom;
}

uint64_t
hk_image_att_bloom(const struct vk_image *image)
{
   return hk_image_att_bloom_impl(NULL, image);
}

uint64_t
hk_image_att_bloom_cmd(struct hk_cmd_buffer *cmd, const struct vk_image *image)
{
   return hk_image_att_bloom_impl(cmd, image);
}

void
hk_sync_pass_transition(struct hk_cmd_buffer *cmd, const struct vk_image *image)
{
   struct hk_sync_state *st = &cmd->sync;
   uint64_t bloom = 0;

   /* The transition comes after the first scope of the dependencies before the
    * pass. What of it is not deferred, every later render waits for. */
   if (st->att_barrier_vdm) {
      bloom = hk_image_att_bloom_cmd(cmd, image);
      /* This outlives the stream of the pass, which is dropped if the pass only
       * clears and a later one takes over the clear: that one then has to wait
       * for the earlier shader reads itself. */
      st->att_transition_bloom |= bloom;
      st->att_transition_vdm =
         hk_sync_later(st->att_transition_vdm, st->att_barrier_vdm);
   }
   if (st->cdm_ro_img_barrier_exec_max_cdm) {
      if (!bloom)
         bloom = hk_image_att_bloom_cmd(cmd, image);
      st->cdm_att_transition_bloom |= bloom;
      st->cdm_att_transition_cdm = hk_sync_later(
         st->cdm_att_transition_cdm, st->cdm_ro_img_barrier_exec_max_cdm);
   }
}


/* Whether a global VkMemoryBarrier2 whose destination scope reaches
 * pre-rasterization stages (HK_SYNC_GFX) can synchronize an image write
 * against a pre-rasterization image read (HK_SYNC_GFX_IMG), directly or as
 * part of a barrier chain. */
static bool
memory_barrier_may_sync_vtx_images(const VkMemoryBarrier2 *b)
{
   /* An execution-only barrier (dstAccessMask == 0) may bridge an availability
    * and visibility barrier chain, so keep it conservative. */
   if (!b->dstAccessMask)
      return true;

   /* Attachment, transfer, or global memory writes made available here could
    * be made visible to pre-raster image reads by a later chained barrier. */
   const VkAccessFlags2 att_write_src_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   if (b->srcAccessMask & att_write_src_access)
      return true;

   /* Only destination accesses that can read (or RMW) an image in a
    * pre-rasterization shader synchronize vertex-stage image reads; strictly
    * buffer-only accesses (VERTEX_ATTRIBUTE_READ, INDEX_READ, UNIFORM_READ,
    * INDIRECT_COMMAND_READ) cannot. */
   const VkAccessFlags2 img_dst_access =
      VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_READ_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT |
      VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
   return (b->dstAccessMask & img_dst_access) != 0;
}

/* Whether a global VkMemoryBarrier2 can directly make an attachment-only
 * graphics render's writes (HK_SYNC_GFX without HK_SYNC_GFX_MEM) available to
 * read-only pre-rasterization image reads (HK_SYNC_GFX_IMG). Attachment-only
 * renders only write via color or depth/stencil attachment accesses, so a
 * memory barrier whose srcAccessMask omits those (and MEMORY_WRITE) can only
 * directly synchronize memory-writing renders (HK_SYNC_GFX_MEM) or chain
 * writes already made available by an earlier barrier. */
static bool
memory_barrier_may_sync_vtx_img_direct_gfx(const VkMemoryBarrier2 *b)
{
   if (!b->dstAccessMask)
      return true;

   const VkAccessFlags2 gfx_att_write_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   return (b->srcAccessMask & gfx_att_write_access) != 0;
}

/* Same for non-memory VDM transfer renders (HK_SYNC_XFER without
 * HK_SYNC_XFER_MEM), which write via TRANSFER_WRITE. */
static bool
memory_barrier_may_sync_vtx_img_direct_xfer(const VkMemoryBarrier2 *b)
{
   if (!b->dstAccessMask)
      return true;

   const VkAccessFlags2 xfer_write_access =
      VK_ACCESS_2_TRANSFER_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   return (b->srcAccessMask & xfer_write_access) != 0;
}

static bool
barrier_is_att_only(const VkMemoryBarrier2 *b)
{
   if (!b->srcStageMask || !b->dstStageMask)
      return false;
   const VkPipelineStageFlags2 att_stages =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   if ((b->srcStageMask & ~att_stages) || (b->dstStageMask & ~att_stages))
      return false;
   const VkAccessFlags2 att_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   if ((b->srcAccessMask & ~att_access) || (b->dstAccessMask & ~att_access))
      return false;
   return true;
}

/* Whether a dependency consists of global memory barriers whose scopes hold
 * color and/or depth/stencil attachment stages and their accesses alone. */
bool
hk_sync_dependency_is_att_only(const VkDependencyInfo *info)
{
   if (!info || info->pNext || !info->memoryBarrierCount ||
       !info->pMemoryBarriers || info->bufferMemoryBarrierCount ||
       info->imageMemoryBarrierCount)
      return false;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      if (info->pMemoryBarriers[i].pNext ||
          !barrier_is_att_only(&info->pMemoryBarriers[i]))
         return false;
   }
   return true;
}

static bool
image_barrier_is_att_only(const VkImageMemoryBarrier2 *b)
{
   if (!b->srcStageMask || !b->dstStageMask)
      return false;
   if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
       b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
       b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
      return false;
   const VkPipelineStageFlags2 att_stages =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   if ((b->srcStageMask & ~att_stages) || (b->dstStageMask & ~att_stages))
      return false;
   const VkAccessFlags2 att_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   if ((b->srcAccessMask & ~att_access) || (b->dstAccessMask & ~att_access))
      return false;
   return true;
}

bool
hk_sync_dependency_is_disjoint_att_only(struct hk_cmd_buffer *cmd,
                                        const VkDependencyInfo *info,
                                        uint64_t dirty_bloom)
{
   if (!info || info->pNext != NULL || info->memoryBarrierCount != 0 ||
       info->bufferMemoryBarrierCount != 0 ||
       info->imageMemoryBarrierCount == 0 || !info->pImageMemoryBarriers ||
       dirty_bloom == UINT64_MAX)
      return false;

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      if (b->pNext != NULL || !image_barrier_is_att_only(b))
         return false;
      VK_FROM_HANDLE(vk_image, img, b->image);
      if (!img)
         return false;
      const uint64_t b_bloom = hk_image_att_bloom_cmd(cmd, img);
      if (!b_bloom || b_bloom == UINT64_MAX || (b_bloom & dirty_bloom) != 0)
         return false;
   }
   return true;
}

static bool
image_barrier_is_att_to_frag_read(const VkImageMemoryBarrier2 *b,
                                  const struct vk_image *img, uint64_t b_bloom)
{
   if (!img || b_bloom == 0 || b_bloom == UINT64_MAX ||
       (img->create_flags & VK_IMAGE_CREATE_ALIAS_BIT))
      return false;
   if (!b->srcStageMask || !b->dstStageMask)
      return false;
   if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
       b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
       b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
      return false;
   const VkPipelineStageFlags2 att_stages =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   if (b->srcStageMask & ~att_stages)
      return false;
   const VkPipelineStageFlags2 frag_att_or_wide =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   if ((b->dstStageMask & frag_att_or_wide) ||
       !(b->dstStageMask & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT))
      return false;
   const VkAccessFlags2 att_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   const VkAccessFlags2 read_access =
      VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;
   if ((b->srcAccessMask & ~att_access) ||
       !b->dstAccessMask || (b->dstAccessMask & ~read_access))
      return false;
   return true;
}

/* Explicit COMPUTE -> FRAGMENT_SHADER / PRE_RASTER read-only image barrier on
 * a single non-aliasing optimal image. Deferring its graphics shader-read
 * destination stages into cdm_ro_img_barriers[] (with has_gfx_exec = true and
 * war_bloom) lets unrelated attachment-only renders overlap compute while
 * preserving RAW/WAW/WAR and barrier-chain soundness. */
static bool
image_barrier_is_cdm_to_gfx_read(const VkImageMemoryBarrier2 *b,
                                 const struct vk_image *img, uint64_t b_bloom,
                                 uint16_t s, uint16_t d)
{
   if (!img || b_bloom == 0 || b_bloom == UINT64_MAX ||
       (img->create_flags & VK_IMAGE_CREATE_ALIAS_BIT) ||
       img->tiling != VK_IMAGE_TILING_OPTIMAL)
      return false;
   if (!b->srcStageMask || !b->dstStageMask)
      return false;
   if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
       b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
       b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
      return false;
   if (b->srcStageMask != VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT ||
       s != HK_SYNC_COMPUTE)
      return false;
   const VkPipelineStageFlags2 disallowed_dst =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   if (b->dstStageMask & disallowed_dst)
      return false;
   if (!(d & (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG)) ||
       (d & ~(HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG | HK_SYNC_COMPUTE)))
      return false;
   const VkAccessFlags2 read_access =
      VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;
   if (!b->dstAccessMask || (b->dstAccessMask & ~read_access))
      return false;
   return true;
}

struct sync_collected_cdm_ro {
   uint64_t img_bloom;
   uint64_t img_va;
   uint8_t stages;
};

/* Some applications transition a compute-written image from GENERAL to
 * SHADER_READ_ONLY_OPTIMAL (or READ_ONLY_OPTIMAL) naming only compute in
 * dstStageMask before sampling it in a graphics pass. Detect such barriers so
 * the compute cut is deferred per image bloom and materialized only on renders
 * that actually sample a matching image, keeping unrelated renders free of
 * cross-engine stalls. */
static bool
image_barrier_is_cdm_ro_omitting_gfx(const struct hk_cmd_buffer *cmd,
                                     const VkImageMemoryBarrier2 *b,
                                     uint16_t s, uint16_t d)
{
   if (b->oldLayout != VK_IMAGE_LAYOUT_GENERAL)
      return false;
   if (b->newLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
       b->newLayout != VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL)
      return false;
   if (!(s & HK_SYNC_COMPUTE) || (d & (HK_SYNC_GFX | HK_SYNC_GFX_FRAG)))
      return false;

   const bool same_qf =
      b->srcQueueFamilyIndex == b->dstQueueFamilyIndex &&
      b->srcQueueFamilyIndex != VK_QUEUE_FAMILY_EXTERNAL &&
      b->srcQueueFamilyIndex != VK_QUEUE_FAMILY_FOREIGN_EXT;
   const bool acquire_qf =
      cmd->vk.pool &&
      b->dstQueueFamilyIndex == cmd->vk.pool->queue_family_index;
   if (!same_qf && !acquire_qf)
      return false;

   const VkAccessFlags2 write_access =
      VK_ACCESS_2_SHADER_WRITE_BIT |
      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT;
   if (b->srcAccessMask != 0 && !(b->srcAccessMask & write_access))
      return false;

   return true;
}

static bool
image_barrier_covers_full_subresource(const struct vk_image *img,
                                      const VkImageSubresourceRange *r)
{
   if (img->aspects && r->aspectMask &&
       (r->aspectMask & img->aspects) != img->aspects)
      return false;
   const uint32_t mips = img->mip_levels ? img->mip_levels : 1;
   const uint32_t layers = img->array_layers ? img->array_layers : 1;
   const bool full_mips =
      r->baseMipLevel == 0 &&
      (r->levelCount == 0 || r->levelCount == VK_REMAINING_MIP_LEVELS ||
       r->levelCount >= mips);
   const bool full_layers =
      r->baseArrayLayer == 0 &&
      (r->layerCount == 0 || r->layerCount == VK_REMAINING_ARRAY_LAYERS ||
       r->layerCount >= layers);
   return full_mips && full_layers;
}

/* Add a barrier's first scope to the chain classes its second scope raises. */
static void
collect_barrier_chain(VkPipelineStageFlags2 src_stages,
                      VkPipelineStageFlags2 dst_stages,
                      uint16_t src_for_dst[HK_SYNC_NUM_KINDS])
{
   u_foreach_bit(k, hk_sync_chain_classes(dst_stages))
      src_for_dst[k] |= stage_first_scope(src_stages);
}

/* Split the graphics portion from the remaining sources of a compute
 * dependency. A blit can run on VDM, so the transfer portion must still
 * collect full transfer renders and their chains on both engines. Do not
 * let a different image barrier in the batch narrow that transfer scope. */
static void
collect_compute_source(VkPipelineStageFlags2 stages, uint16_t *ta,
                       uint16_t *full, bool *xfer_bloom_ok)
{
   *ta |= stage_first_scope(stages & HK_SYNC_TA_ONLY_SRC_STAGES);
   const uint16_t other = stage_first_scope(stages & ~HK_SYNC_TA_ONLY_SRC_STAGES);
   *full |= other;
   if (other & HK_SYNC_XFER)
      *xfer_bloom_ok = false;
}

struct sync_collected_def_buf {
   uint16_t src;
   uint8_t kind_mask;
   uint64_t lo;
   uint64_t hi;
};

static inline bool
sync_image_is_tracked_non_overlapping_alias(const struct vk_image *img)
{
   if (!img || !(img->create_flags & VK_IMAGE_CREATE_ALIAS_BIT))
      return false;
   const struct hk_image *hk_img = container_of(img, struct hk_image, vk);
   return hk_img->va_bind_tracked &&
          __atomic_load_n(&hk_img->has_va_alias, __ATOMIC_SEQ_CST) == 0;
}

static bool
image_barrier_is_tracked_alias_att_to_frag_read(const VkImageMemoryBarrier2 *b,
                                                const struct vk_image *img,
                                                uint64_t b_bloom)
{
   if (!sync_image_is_tracked_non_overlapping_alias(img) ||
       b_bloom == 0 || b_bloom == UINT64_MAX ||
       img->tiling != VK_IMAGE_TILING_OPTIMAL)
      return false;
   if (!b->srcStageMask || !b->dstStageMask)
      return false;
   if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
       b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
       b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
      return false;
   const VkPipelineStageFlags2 att_stages =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   if (b->srcStageMask & ~att_stages)
      return false;
   const VkPipelineStageFlags2 frag_att_or_wide =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   if ((b->dstStageMask & frag_att_or_wide) ||
       !(b->dstStageMask & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT))
      return false;
   const VkAccessFlags2 att_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
   const VkAccessFlags2 read_access =
      VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;
   if ((b->srcAccessMask & ~att_access) ||
       !b->dstAccessMask || (b->dstAccessMask & ~read_access))
      return false;
   return true;
}

static bool
image_barrier_is_tracked_alias_cdm_to_gfx_read(const VkImageMemoryBarrier2 *b,
                                               const struct vk_image *img,
                                               uint64_t b_bloom, uint16_t s,
                                               uint16_t d)
{
   if (!sync_image_is_tracked_non_overlapping_alias(img) ||
       b_bloom == 0 || b_bloom == UINT64_MAX ||
       img->tiling != VK_IMAGE_TILING_OPTIMAL)
      return false;
   if (!b->srcStageMask || !b->dstStageMask)
      return false;
   if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex ||
       b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_EXTERNAL ||
       b->srcQueueFamilyIndex == VK_QUEUE_FAMILY_FOREIGN_EXT)
      return false;
   if (b->srcStageMask != VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT ||
       s != HK_SYNC_COMPUTE)
      return false;
   const VkPipelineStageFlags2 disallowed_dst =
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
   if (b->dstStageMask & disallowed_dst)
      return false;
   if (!(d & (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG)) ||
       (d & ~(HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG | HK_SYNC_COMPUTE)))
      return false;
   const VkAccessFlags2 read_access =
      VK_ACCESS_2_SHADER_READ_BIT |
      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
      VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT;
   if (!b->dstAccessMask || (b->dstAccessMask & ~read_access))
      return false;
   return true;
}

static void
sync_collect_dependency_barriers(struct hk_cmd_buffer *cmd,
                                 const VkDependencyInfo *info,
                                 bool image_class,
                                 uint16_t src_for_dst[HK_SYNC_NUM_KINDS],
                                 uint64_t vdm_bloom_for_dst[HK_SYNC_NUM_KINDS],
                                 bool vdm_bloom_needs_reads[HK_SYNC_NUM_KINDS],
                                 uint64_t xfer_bloom_for_dst[HK_SYNC_NUM_KINDS],
                                 uint64_t *cdm_img_bloom_out,
                                 uint64_t *cdm_gfx_img_bloom_out,
                                 bool *gfx_may_sync_img_out,
                                 bool *vtx_img_direct_gfx_out,
                                 bool *vtx_img_direct_xfer_out,
                                 bool *color_att_only_mem_out,
                                 uint64_t *att_only_vdm_bloom_out,
                                 uint64_t *att_transition_bloom_out,
                                 uint64_t *cdm_att_transition_bloom_out,
                                 uint64_t *frag_img_read_bloom_out,
                                 bool *frag_img_has_vtx_out,
                                 uint64_t *cdm_ro_img_bloom_out,
                                 uint64_t *cdm_ro_img_va_out,
                                 uint16_t *cdm_ro_prune_mask_out,
                                 uint16_t *vtx_indirect_src_out,
                                 uint16_t *cdm_vdm_ta_src_out,
                                 bool *skipped_gfx_img_out,
                                 struct sync_collected_def_buf *def_buf_out,
                                 unsigned *def_buf_count_out,
                                 bool *def_buf_overflow_out,
                                 struct sync_collected_cdm_ro *cdm_gfx_ro_out,
                                 unsigned *cdm_gfx_ro_count_out,
                                 bool *cdm_gfx_ro_overflow_out)
{
   memset(src_for_dst, 0, HK_SYNC_NUM_KINDS * sizeof(src_for_dst[0]));
   if (vdm_bloom_for_dst)
      memset(vdm_bloom_for_dst, 0, HK_SYNC_NUM_KINDS * sizeof(uint64_t));
   if (vdm_bloom_needs_reads)
      memset(vdm_bloom_needs_reads, 0, HK_SYNC_NUM_KINDS * sizeof(bool));
   memset(xfer_bloom_for_dst, 0, HK_SYNC_NUM_KINDS * sizeof(uint64_t));
   if (color_att_only_mem_out)
      *color_att_only_mem_out = false;
   if (att_only_vdm_bloom_out)
      *att_only_vdm_bloom_out = 0;
   if (att_transition_bloom_out)
      *att_transition_bloom_out = 0;
   if (cdm_att_transition_bloom_out)
      *cdm_att_transition_bloom_out = 0;
   if (frag_img_read_bloom_out)
      *frag_img_read_bloom_out = 0;
   if (frag_img_has_vtx_out)
      *frag_img_has_vtx_out = false;
   if (cdm_ro_img_bloom_out)
      *cdm_ro_img_bloom_out = 0;
   if (cdm_ro_img_va_out)
      *cdm_ro_img_va_out = 0;
   if (cdm_ro_prune_mask_out)
      *cdm_ro_prune_mask_out = 0;
   if (cdm_gfx_ro_count_out)
      *cdm_gfx_ro_count_out = 0;
   if (cdm_gfx_ro_overflow_out)
      *cdm_gfx_ro_overflow_out = false;
   if (vtx_indirect_src_out)
      *vtx_indirect_src_out = 0;
   if (cdm_vdm_ta_src_out)
      *cdm_vdm_ta_src_out = 0;
   if (skipped_gfx_img_out)
      *skipped_gfx_img_out = false;
   if (def_buf_count_out)
      *def_buf_count_out = 0;
   if (def_buf_overflow_out)
      *def_buf_overflow_out = false;
   bool att_only_bloom_ok = true;
   uint64_t att_only_vdm_bloom = 0;
   bool vdm_bloom_ok[HK_SYNC_NUM_KINDS];
   bool xfer_bloom_ok[HK_SYNC_NUM_KINDS];
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      vdm_bloom_ok[k] = true;
      xfer_bloom_ok[k] = true;
   }
   uint64_t img_bloom = 0;
   uint64_t gfx_img_bloom = 0;
   bool gfx_may_sync_img = false;
   bool vtx_img_direct_gfx = false;
   bool vtx_img_direct_xfer = false;

   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool no_linear_img_alias = hk_sync_no_linear_image_alias(dev);

   const VkPipelineStageFlags2 attachment_stages =
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;

   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      const uint16_t s = stage_first_scope(b->srcStageMask);
      bool entry_vtx_ind = false;
      uint16_t d = brl_sync_mem_barrier_dst_kinds(
         b->dstStageMask, b->dstAccessMask, true, image_class, false,
         vtx_indirect_src_out ? &entry_vtx_ind : NULL, NULL);
      collect_barrier_chain(b->srcStageMask, b->dstStageMask, src_for_dst);
      if (!s || (!d && !entry_vtx_ind))
         continue;
      if (color_att_only_mem_out && !entry_vtx_ind && barrier_is_att_only(b)) {
         *color_att_only_mem_out = true;
         att_only_bloom_ok = false;
         continue;
      }
      if ((d & (HK_SYNC_GFX_VTX_MEM | HK_SYNC_GFX_VTX_VB |
                HK_SYNC_GFX_VTX_UBO)) &&
          !(d & (HK_SYNC_GFX | HK_SYNC_GFX_IMG)) &&
          memory_barrier_may_sync_vtx_images(b))
         d |= HK_SYNC_GFX_IMG;
      if (entry_vtx_ind)
         *vtx_indirect_src_out |= s;
      const bool ta_only_cdm =
         cdm_vdm_ta_src_out != NULL &&
         stage_src_is_vdm_ta_only(b->srcStageMask, b->srcAccessMask);
      u_foreach_bit(k, d) {
         if (ta_only_cdm && k == util_logbase2(HK_SYNC_COMPUTE)) {
            collect_compute_source(b->srcStageMask, cdm_vdm_ta_src_out,
                                   &src_for_dst[k], &xfer_bloom_ok[k]);
            continue;
         }
         src_for_dst[k] |= s;
         if (s & HK_SYNC_GFX)
            vdm_bloom_ok[k] = false;
         if (s & HK_SYNC_XFER)
            xfer_bloom_ok[k] = false;
      }
      if (d & HK_SYNC_GFX_IMG) {
         img_bloom = UINT64_MAX;
         if ((s & HK_SYNC_GFX) && memory_barrier_may_sync_vtx_img_direct_gfx(b))
            vtx_img_direct_gfx = true;
         if ((s & HK_SYNC_XFER) &&
             memory_barrier_may_sync_vtx_img_direct_xfer(b))
            vtx_img_direct_xfer = true;
      }
      if (d & HK_SYNC_GFX) {
         if (memory_barrier_may_sync_vtx_images(b)) {
            gfx_may_sync_img = true;
            gfx_img_bloom = UINT64_MAX;
            if ((s & HK_SYNC_GFX) &&
                memory_barrier_may_sync_vtx_img_direct_gfx(b))
               vtx_img_direct_gfx = true;
            if ((s & HK_SYNC_XFER) &&
                memory_barrier_may_sync_vtx_img_direct_xfer(b))
               vtx_img_direct_xfer = true;
         }
      }
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      const bool same_qf =
         b->srcQueueFamilyIndex == b->dstQueueFamilyIndex &&
         b->srcQueueFamilyIndex != VK_QUEUE_FAMILY_EXTERNAL &&
         b->srcQueueFamilyIndex != VK_QUEUE_FAMILY_FOREIGN_EXT;
      const uint16_t s = stage_first_scope(b->srcStageMask);
      bool entry_vtx_ind = false;
      bool entry_skipped_img = false;
      const bool buf_no_img =
         no_linear_img_alias &&
         !(dev && dev->vk.enabled_extensions.EXT_descriptor_buffer &&
           (b->dstAccessMask & (VK_ACCESS_2_MEMORY_READ_BIT |
                                VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT)));
      uint16_t d = brl_sync_mem_barrier_dst_kinds(
         b->dstStageMask, b->dstAccessMask, same_qf, image_class, buf_no_img,
         vtx_indirect_src_out ? &entry_vtx_ind : NULL,
         skipped_gfx_img_out ? &entry_skipped_img : NULL);
      collect_barrier_chain(b->srcStageMask, b->dstStageMask, src_for_dst);
      if (!s || (!d && !entry_vtx_ind))
         continue;
      if (entry_skipped_img)
         *skipped_gfx_img_out = true;

      const uint8_t def_kind_mask =
         ((d & HK_SYNC_GFX_VTX_VB) ? HK_SYNC_DEF_BUF_VB : 0) |
         (entry_vtx_ind ? HK_SYNC_DEF_BUF_INDIRECT : 0);
      uint64_t buf_lo = 0, buf_hi = 0;
      if (def_kind_mask && def_buf_out && def_buf_count_out &&
          (!def_buf_overflow_out || !*def_buf_overflow_out) &&
          hk_sync_buffer_barrier_va_range(dev, b, &buf_lo, &buf_hi)) {
         bool merged = false;
         for (unsigned j = 0; j < *def_buf_count_out; ++j) {
            if (def_buf_out[j].src == s && def_buf_out[j].lo == buf_lo &&
                def_buf_out[j].hi == buf_hi) {
               def_buf_out[j].kind_mask |= def_kind_mask;
               merged = true;
               break;
            }
         }
         if (merged) {
            d &= ~HK_SYNC_GFX_VTX_VB;
            entry_vtx_ind = false;
         } else if (*def_buf_count_out < HK_SYNC_MAX_DEF_BUF_BARRIERS) {
            def_buf_out[(*def_buf_count_out)++] =
               (struct sync_collected_def_buf){
                  .src = s,
                  .kind_mask = def_kind_mask,
                  .lo = buf_lo,
                  .hi = buf_hi,
               };
            d &= ~HK_SYNC_GFX_VTX_VB;
            entry_vtx_ind = false;
         } else if (def_buf_overflow_out) {
            *def_buf_overflow_out = true;
         }
      }

      if (entry_vtx_ind)
         *vtx_indirect_src_out |= s;
      const bool ta_only_cdm =
         cdm_vdm_ta_src_out != NULL && same_qf &&
         stage_src_is_vdm_ta_only(b->srcStageMask, b->srcAccessMask);
      u_foreach_bit(k, d) {
         if (ta_only_cdm && k == util_logbase2(HK_SYNC_COMPUTE)) {
            collect_compute_source(b->srcStageMask, cdm_vdm_ta_src_out,
                                   &src_for_dst[k], &xfer_bloom_ok[k]);
            continue;
         }
         src_for_dst[k] |= s;
         if (s & HK_SYNC_GFX)
            vdm_bloom_ok[k] = false;
         if (s & HK_SYNC_XFER)
            xfer_bloom_ok[k] = false;
      }
      if (d & HK_SYNC_GFX_IMG) {
         img_bloom = UINT64_MAX;
         /* A VkBufferMemoryBarrier2 only applies memory visibility to its
          * buffer range, never to non-aliasing optimal attachments (aliasing
          * attachments already carry HK_SYNC_GFX_MEM). Keep execution-only
          * barriers (dstAccessMask == 0) conservative for barrier chains, and
          * keep transfer-write visibility conservative for VDM transfers. */
         if (!b->dstAccessMask) {
            if (s & HK_SYNC_GFX)
               vtx_img_direct_gfx = true;
            if (s & HK_SYNC_XFER)
               vtx_img_direct_xfer = true;
         } else if ((s & HK_SYNC_XFER) &&
                    (b->srcAccessMask & (VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                         VK_ACCESS_2_MEMORY_WRITE_BIT))) {
            vtx_img_direct_xfer = true;
         }
      }
      if (d & HK_SYNC_GFX) {
         /* A VkBufferMemoryBarrier2 only applies memory visibility to its
          * buffer range, never to non-aliasing optimal attachments (aliasing
          * attachments already carry HK_SYNC_GFX_MEM). Keep execution-only
          * barriers (dstAccessMask == 0) conservative for barrier chains. */
         if (!b->dstAccessMask) {
            gfx_may_sync_img = true;
            gfx_img_bloom = UINT64_MAX;
            if (s & HK_SYNC_GFX)
               vtx_img_direct_gfx = true;
            if (s & HK_SYNC_XFER)
               vtx_img_direct_xfer = true;
         }
      }
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      uint16_t s = 0, d = 0;
      brl_sync_image_barrier_kinds(b, image_class, &s, &d);
      collect_barrier_chain(b->srcStageMask, b->dstStageMask, src_for_dst);
      const bool same_qf =
         b->srcStageMask &&
         b->srcQueueFamilyIndex == b->dstQueueFamilyIndex &&
         b->srcQueueFamilyIndex != VK_QUEUE_FAMILY_EXTERNAL &&
         b->srcQueueFamilyIndex != VK_QUEUE_FAMILY_FOREIGN_EXT;
      const bool att_only =
         same_qf && !(b->srcStageMask & ~attachment_stages);
      if (b->oldLayout != b->newLayout) {
         VK_FROM_HANDLE(vk_image, t_img, b->image);
         const uint64_t t_bloom =
            t_img ? hk_image_att_bloom_cmd(cmd, t_img) : UINT64_MAX;
         if (att_transition_bloom_out &&
             !((s & HK_SYNC_GFX) && !att_only &&
               !(vdm_bloom_for_dst && same_qf) && (d & HK_SYNC_GFX_FRAG)))
            *att_transition_bloom_out |= t_bloom;
         if (cdm_att_transition_bloom_out)
            *cdm_att_transition_bloom_out |= t_bloom;
      }
      if (cdm_ro_prune_mask_out && cmd->sync.cdm_ro_img_barrier_count &&
          b->newLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
          b->newLayout != VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL) {
         VK_FROM_HANDLE(vk_image, p_img, b->image);
         if (p_img && !(p_img->create_flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
             p_img->tiling == VK_IMAGE_TILING_OPTIMAL &&
             image_barrier_covers_full_subresource(p_img,
                                                   &b->subresourceRange)) {
            const struct hk_image *hk_p =
               container_of(p_img, struct hk_image, vk);
            const uint64_t p_va =
               hk_p->plane_count == 1 ? hk_p->planes[0].addr : 0;
            const uint64_t p_bloom = p_va ? hk_sync_image_bloom(p_va) : 0;
            if (p_bloom && (p_bloom & cmd->sync.cdm_ro_img_barrier_bloom) &&
                hk_image_att_bloom_cmd(cmd, p_img) == p_bloom) {
               for (unsigned j = 0; j < cmd->sync.cdm_ro_img_barrier_count;
                    ++j) {
                  const struct hk_sync_cdm_ro_img_barrier *e =
                     &cmd->sync.cdm_ro_img_barriers[j];
                  if (!e->has_gfx_exec && e->img_va == p_va &&
                      e->img_bloom == p_bloom)
                     *cdm_ro_prune_mask_out |= (uint16_t)BITFIELD_BIT(j);
               }
            }
         }
      }
      if (cdm_ro_img_bloom_out &&
          image_barrier_is_cdm_ro_omitting_gfx(cmd, b, s, d)) {
         VK_FROM_HANDLE(vk_image, c_img, b->image);
         const bool c_alias_ok =
            c_img && (!(c_img->create_flags & VK_IMAGE_CREATE_ALIAS_BIT) ||
                      sync_image_is_tracked_non_overlapping_alias(c_img));
         const uint64_t c_bloom =
            c_alias_ok ? (hk_image_att_bloom_cmd(cmd, c_img) ?: UINT64_MAX)
                       : UINT64_MAX;
         uint64_t c_va = 0;
         if (c_img && !(c_img->create_flags & VK_IMAGE_CREATE_ALIAS_BIT) &&
             c_bloom != UINT64_MAX && (c_bloom & (c_bloom - 1)) == 0) {
            const struct hk_image *hk_c =
               container_of(c_img, struct hk_image, vk);
            if (hk_c->plane_count == 1)
               c_va = hk_c->planes[0].addr;
         }
         if (cdm_ro_img_va_out) {
            if (*cdm_ro_img_bloom_out == 0)
               *cdm_ro_img_va_out = c_va;
            else if (*cdm_ro_img_va_out != c_va)
               *cdm_ro_img_va_out = 0;
         }
         *cdm_ro_img_bloom_out |= c_bloom;
      }
      if (!s || !d)
         continue;
      VK_FROM_HANDLE(vk_image, img, b->image);
      const uint64_t b_bloom =
         img ? hk_image_att_bloom_cmd(cmd, img) : UINT64_MAX;
      if (color_att_only_mem_out && b_bloom != UINT64_MAX &&
          image_barrier_is_att_only(b)) {
         *color_att_only_mem_out = true;
         if (b->oldLayout != b->newLayout) {
            /* A layout transition may order WAR against an earlier render that
             * sampled this image without writing it as an attachment: include
             * all prior graphics renders in att_barrier_vdm so
             * hk_sync_pass_footprints_done() checks read_img_bloom against
             * att_transition_bloom. */
            att_only_bloom_ok = false;
         } else if (att_only_bloom_ok) {
            att_only_vdm_bloom |= b_bloom;
         }
         continue;
      }
      if (frag_img_read_bloom_out && s == HK_SYNC_GFX &&
          (d & HK_SYNC_GFX_FRAG) &&
          image_barrier_is_att_to_frag_read(b, img, b_bloom)) {
         *frag_img_read_bloom_out |= b_bloom;
         if (frag_img_has_vtx_out && (d & HK_SYNC_GFX_IMG))
            *frag_img_has_vtx_out = true;
         d &= ~(HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
         if (!d)
            continue;
      }
      if (cdm_gfx_ro_out && cdm_gfx_ro_count_out &&
          (!cdm_gfx_ro_overflow_out || !*cdm_gfx_ro_overflow_out) &&
          image_barrier_is_cdm_to_gfx_read(b, img, b_bloom, s, d)) {
         const uint8_t ro_stages =
            ((d & HK_SYNC_GFX_FRAG) ? HK_SYNC_CDM_RO_STAGE_FRAG : 0) |
            ((d & HK_SYNC_GFX_IMG) ? HK_SYNC_CDM_RO_STAGE_VTX : 0);
         uint64_t b_va = 0;
         if ((b_bloom & (b_bloom - 1)) == 0) {
            const struct hk_image *hk_b =
               container_of(img, struct hk_image, vk);
            if (hk_b->plane_count == 1)
               b_va = hk_b->planes[0].addr;
         }
         bool merged = false;
         for (unsigned j = 0; j < *cdm_gfx_ro_count_out; ++j) {
            if (cdm_gfx_ro_out[j].img_bloom == b_bloom) {
               cdm_gfx_ro_out[j].stages |= ro_stages;
               if (cdm_gfx_ro_out[j].img_va != b_va)
                  cdm_gfx_ro_out[j].img_va = 0;
               merged = true;
               break;
            }
         }
         if (merged) {
            d &= ~(HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
            if (!d)
               continue;
         } else if (*cdm_gfx_ro_count_out < HK_SYNC_CDM_RO_IMG_BARRIERS) {
            cdm_gfx_ro_out[(*cdm_gfx_ro_count_out)++] =
               (struct sync_collected_cdm_ro){
                  .img_bloom = b_bloom,
                  .img_va = b_va,
                  .stages = ro_stages,
               };
            d &= ~(HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
            if (!d)
               continue;
         } else if (cdm_gfx_ro_overflow_out) {
            *cdm_gfx_ro_overflow_out = true;
         }
      }
      if (frag_img_read_bloom_out && s == HK_SYNC_GFX &&
          (d & HK_SYNC_GFX_FRAG) &&
          image_barrier_is_tracked_alias_att_to_frag_read(b, img, b_bloom)) {
         *frag_img_read_bloom_out |= b_bloom;
         if (frag_img_has_vtx_out && (d & HK_SYNC_GFX_IMG))
            *frag_img_has_vtx_out = true;
         d &= ~(HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
         if (!d)
            continue;
      }
      if (cdm_gfx_ro_out && cdm_gfx_ro_count_out &&
          (!cdm_gfx_ro_overflow_out || !*cdm_gfx_ro_overflow_out) &&
          image_barrier_is_tracked_alias_cdm_to_gfx_read(b, img, b_bloom, s,
                                                         d)) {
         const uint8_t ro_stages =
            ((d & HK_SYNC_GFX_FRAG) ? HK_SYNC_CDM_RO_STAGE_FRAG : 0) |
            ((d & HK_SYNC_GFX_IMG) ? HK_SYNC_CDM_RO_STAGE_VTX : 0);
         bool merged = false;
         for (unsigned j = 0; j < *cdm_gfx_ro_count_out; ++j) {
            if (cdm_gfx_ro_out[j].img_bloom == b_bloom) {
               cdm_gfx_ro_out[j].stages |= ro_stages;
               cdm_gfx_ro_out[j].img_va = 0;
               merged = true;
               break;
            }
         }
         if (merged) {
            d &= ~(HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
            if (!d)
               continue;
         } else if (*cdm_gfx_ro_count_out < HK_SYNC_CDM_RO_IMG_BARRIERS) {
            cdm_gfx_ro_out[(*cdm_gfx_ro_count_out)++] =
               (struct sync_collected_cdm_ro){
                  .img_bloom = b_bloom,
                  .img_va = 0,
                  .stages = ro_stages,
               };
            d &= ~(HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG);
            if (!d)
               continue;
         } else if (cdm_gfx_ro_overflow_out) {
            *cdm_gfx_ro_overflow_out = true;
         }
      }
      const bool ta_only_cdm =
         cdm_vdm_ta_src_out != NULL && same_qf &&
         b->oldLayout == b->newLayout &&
         stage_src_is_vdm_ta_only(b->srcStageMask, b->srcAccessMask);
      u_foreach_bit(k, d) {
         if (ta_only_cdm && k == util_logbase2(HK_SYNC_COMPUTE)) {
            collect_compute_source(b->srcStageMask, cdm_vdm_ta_src_out,
                                   &src_for_dst[k], &xfer_bloom_ok[k]);
            continue;
         }
         src_for_dst[k] |= s | stage_first_scope(b->srcStageMask);
         if (vdm_bloom_for_dst && (s & HK_SYNC_GFX)) {
            if (same_qf && vdm_bloom_ok[k]) {
               vdm_bloom_for_dst[k] |= b_bloom;
               if (vdm_bloom_needs_reads && !att_only)
                  vdm_bloom_needs_reads[k] = true;
            } else {
               vdm_bloom_ok[k] = false;
            }
         }
         if (s & HK_SYNC_XFER) {
            if (same_qf && xfer_bloom_ok[k])
               xfer_bloom_for_dst[k] |= b_bloom;
            else
               xfer_bloom_ok[k] = false;
         }
      }
      if (d & HK_SYNC_GFX_IMG) {
         img_bloom |= b_bloom;
         if (s & HK_SYNC_GFX)
            vtx_img_direct_gfx = true;
         if (s & HK_SYNC_XFER)
            vtx_img_direct_xfer = true;
      }
      if (d & HK_SYNC_GFX) {
         gfx_may_sync_img = true;
         gfx_img_bloom |= b_bloom;
         if (s & HK_SYNC_GFX)
            vtx_img_direct_gfx = true;
         if (s & HK_SYNC_XFER)
            vtx_img_direct_xfer = true;
      }
   }

   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      if (vdm_bloom_for_dst &&
          (!vdm_bloom_ok[k] || !(src_for_dst[k] & HK_SYNC_GFX))) {
         vdm_bloom_for_dst[k] = 0;
         if (vdm_bloom_needs_reads)
            vdm_bloom_needs_reads[k] = false;
      }
      if (!xfer_bloom_ok[k] || !(src_for_dst[k] & HK_SYNC_XFER))
         xfer_bloom_for_dst[k] = 0;
   }

   *cdm_img_bloom_out = img_bloom;
   *cdm_gfx_img_bloom_out = gfx_img_bloom ? gfx_img_bloom : UINT64_MAX;
   if (gfx_may_sync_img_out)
      *gfx_may_sync_img_out = gfx_may_sync_img;
   if (vtx_img_direct_gfx_out)
      *vtx_img_direct_gfx_out = vtx_img_direct_gfx;
   if (vtx_img_direct_xfer_out)
      *vtx_img_direct_xfer_out = vtx_img_direct_xfer;
   if (att_only_vdm_bloom_out)
      *att_only_vdm_bloom_out = att_only_bloom_ok ? att_only_vdm_bloom : 0;
}

static bool
dependency_has_host_src(const VkDependencyInfo *info)
{
   for (uint32_t i = 0; i < info->memoryBarrierCount; ++i) {
      if (info->pMemoryBarriers[i].srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT)
         return true;
   }
   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; ++i) {
      if (info->pBufferMemoryBarriers[i].srcStageMask &
          VK_PIPELINE_STAGE_2_HOST_BIT)
         return true;
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; ++i) {
      if (info->pImageMemoryBarriers[i].srcStageMask &
          VK_PIPELINE_STAGE_2_HOST_BIT)
         return true;
   }
   return false;
}

static struct hk_cs *
find_last_non_exact_gfx_vdm(struct hk_cmd_buffer *cmd, struct hk_cs *vdm_cut,
                            struct hk_cs *must_vdm)
{
   for (struct hk_cs *it = vdm_cut; &it->node != &cmd->control_streams;
        it = list_entry(it->node.prev, struct hk_cs, node)) {
      if (must_vdm && it->sync.seq <= must_vdm->sync.seq)
         break;
      if (it->type != HK_CS_VDM)
         continue;
      if ((it->sync.kind & HK_SYNC_GFX) &&
          ((it->sync.kind & HK_SYNC_GFX_MEM) || !it->sync.att_exact))
         return it;
   }
   return must_vdm;
}

/* A barrier for attachment accesses or fragment image reads only can leave the
 * wait for the renders up to vdm_cut to later renders that use the same images.
 * The latest of them that every later render has to wait for all the same: one
 * that an earlier barrier names, or one whose accesses aren't all known. All of
 * them if the command buffer uses events. */
static struct hk_cs *
last_undeferrable_vdm(
   struct hk_cmd_buffer *cmd, struct hk_cs *vdm_cut,
   const struct hk_sync_dep req_snap[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
   uint16_t req_mask_vdm)
{
   if (!vdm_cut || cmd->state.uses_events)
      return vdm_cut;

   struct hk_cs *must_vdm = NULL;
   u_foreach_bit(k, full_kinds(HK_SYNC_GFX) & req_mask_vdm)
      must_vdm = hk_sync_later(must_vdm, req_snap[k][HK_SYNC_VDM].cut);

   struct hk_cs *ne = cmd->sync.last_non_exact_gfx_vdm;
   if (!ne)
      return must_vdm;
   if (ne->sync.seq <= vdm_cut->sync.seq)
      return hk_sync_later(must_vdm, ne);
   return find_last_non_exact_gfx_vdm(cmd, vdm_cut, must_vdm);
}

/* Raise the chain classes of a dependency. What a later dependency takes over
 * from them may order any access, so they get the whole first scope, also
 * where image barriers make graphics work wait for less. Call this before that
 * changes hk_sync_state::barrier_skip. */
static void
sync_raise_chains(
   struct hk_cmd_buffer *cmd, const uint16_t src_for_dst[HK_SYNC_NUM_KINDS],
   const struct hk_sync_dep req_snap[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
   const uint16_t req_mask_snap[HK_SYNC_NUM_SQ],
   const struct hk_sync_dep pass_req_snap[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
   uint16_t pass_req_mask_snap,
   struct hk_cs *att_barrier_vdm,
   const struct hk_sync_dep *cdm_ro_frag_exec,
   const struct hk_sync_dep *req_cdm_vdm_ta_snap)
{
   /* See sync_barrier_with_dep_bloom(). */
   if (cmd->sync.as_build)
      return;

   uint16_t src = 0;
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   u_foreach_bit(k, HK_SYNC_CHAIN_CLASSES) {
      if (!src_for_dst[k])
         continue;
      if (src != src_for_dst[k]) {
         src = src_for_dst[k];
         barrier_source_dependencies_from_req(
            cmd, src, 0, false, 0, req_snap, req_mask_snap, pass_req_snap,
            pass_req_mask_snap, att_barrier_vdm, cdm_ro_frag_exec,
            req_cdm_vdm_ta_snap, dep, NULL);
      }
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         sync_req_dep_max(&cmd->sync, k, sq, &dep[sq]);
   }
}

void
hk_sync_pipeline_barrier_info(struct hk_cmd_buffer *cmd,
                              const VkDependencyInfo *info, bool image_class)
{
   /* Pipeline barriers do not name HK_SYNC_STAMP in their first scope, so
    * keep inline occlusion availability staged on a continuable render pass
    * across the barrier; any later query command, non-merged stream, or
    * command buffer end flushes or stamps it. */
   if (unlikely(cmd->state.oq_pending_render) &&
       !(cmd->pass_merge.valid &&
         cmd->state.oq_pending_render == cmd->pass_merge.cs))
      hk_flush_oq_pending(cmd);
   if (cmd->sync.lead_ts_vdm && cmd->sync.lead_ts_vdm != cmd->current_cs.gfx)
      hk_sync_resolve_lead_ts(cmd, false);
   if (cmd->sync.usc_inval_vdm && unlikely(dependency_has_host_src(info)))
      cmd->sync.usc_inval_vdm = NULL;

   uint16_t src_for_dst[HK_SYNC_NUM_KINDS];
   uint64_t vdm_bloom_for_dst[HK_SYNC_NUM_KINDS];
   bool vdm_bloom_needs_reads[HK_SYNC_NUM_KINDS] = {false};
   uint64_t xfer_bloom_for_dst[HK_SYNC_NUM_KINDS];
   uint64_t cdm_img_bloom = 0;
   uint64_t cdm_gfx_img_bloom = UINT64_MAX;
   bool gfx_may_sync_img = true;
   bool vtx_img_direct_gfx = true;
   bool vtx_img_direct_xfer = true;
   const bool in_pass = cmd->sync.in_pass;
   /* Exact per-subresource attachment-only barrier deferral (pass_att_wait)
    * uses full plane/subresource VA spans plus graphics read_img_bloom WAR
    * checks, and on !load_hazard_frag queues orders every overlapping or
    * fallback wait in both TA and FRAG (att_barrier_stream_wait()). Whole-
    * image VDM bloom narrowing (vdm_bloom_for_dst, att_only_vdm_bloom, and
    * frag_img_read_bloom) remains gated on load_hazard_frag because an image
    * barrier's global execution scope still orders earlier shader reads.
    */
   const bool narrow_att_pass = !in_pass && image_class;
   const bool narrow_att =
      narrow_att_pass && hk_sync_load_hazard_frag(hk_cmd_buffer_device(cmd));
   bool color_att_only_mem = false;
   uint64_t att_only_vdm_bloom = 0;
   uint64_t att_transition_bloom = 0;
   uint64_t cdm_att_transition_bloom = 0;
   uint64_t frag_img_read_bloom = 0;
   bool frag_img_has_vtx = false;
   uint64_t cdm_ro_img_bloom = 0;
   uint64_t cdm_ro_img_va = 0;
   uint16_t cdm_ro_prune_mask = 0;
   uint16_t vtx_indirect_src = 0;
   uint16_t cdm_vdm_ta_src = 0;
   bool skipped_gfx_img = false;
   struct sync_collected_def_buf def_bufs[HK_SYNC_MAX_DEF_BUF_BARRIERS];
   unsigned def_buf_count = 0;
   bool def_buf_overflow = false;
   const bool allow_def_buf = !in_pass && image_class && !cmd->sync.as_build;
   struct sync_collected_cdm_ro cdm_gfx_ro[HK_SYNC_CDM_RO_IMG_BARRIERS];
   unsigned cdm_gfx_ro_count = 0;
   bool cdm_gfx_ro_overflow = false;
   const bool allow_cdm_gfx_ro =
      !in_pass && image_class && !cmd->state.uses_events && !cmd->sync.as_build;
   sync_collect_dependency_barriers(
      cmd, info, image_class, src_for_dst,
      narrow_att ? vdm_bloom_for_dst : NULL,
      narrow_att ? vdm_bloom_needs_reads : NULL,
      xfer_bloom_for_dst, &cdm_img_bloom, &cdm_gfx_img_bloom, &gfx_may_sync_img,
      &vtx_img_direct_gfx, &vtx_img_direct_xfer,
      narrow_att_pass ? &color_att_only_mem : NULL,
      narrow_att ? &att_only_vdm_bloom : NULL,
      narrow_att_pass ? &att_transition_bloom : NULL,
      !in_pass ? &cdm_att_transition_bloom : NULL,
      (narrow_att && !cmd->state.uses_events) ? &frag_img_read_bloom : NULL,
      (narrow_att && !cmd->state.uses_events) ? &frag_img_has_vtx : NULL,
      !in_pass ? &cdm_ro_img_bloom : NULL,
      !in_pass ? &cdm_ro_img_va : NULL,
      !in_pass ? &cdm_ro_prune_mask : NULL,
      image_class ? &vtx_indirect_src : NULL,
      !in_pass && !cmd->sync.as_build ? &cdm_vdm_ta_src : NULL,
      &skipped_gfx_img,
      allow_def_buf ? def_bufs : NULL,
      allow_def_buf ? &def_buf_count : NULL,
      allow_def_buf ? &def_buf_overflow : NULL,
      allow_cdm_gfx_ro ? cdm_gfx_ro : NULL,
      allow_cdm_gfx_ro ? &cdm_gfx_ro_count : NULL,
      allow_cdm_gfx_ro ? &cdm_gfx_ro_overflow : NULL);
   if (skipped_gfx_img)
      cmd->sync.buf_barrier_skipped_gfx_img = true;
   if (cdm_ro_prune_mask)
      cdm_ro_img_barriers_prune_mask(&cmd->sync, cdm_ro_prune_mask);
   if (!in_pass && cdm_att_transition_bloom && cmd->sync.last_any[HK_SYNC_CDM]) {
      cmd->sync.cdm_att_transition_bloom |= cdm_att_transition_bloom;
      cmd->sync.cdm_att_transition_cdm =
         hk_sync_later(cmd->sync.cdm_att_transition_cdm,
                       cmd->sync.last_any[HK_SYNC_CDM]);
   }
   if (narrow_att_pass) {
      const unsigned frag_k = util_logbase2(HK_SYNC_GFX_FRAG);
      const uint64_t frag_vdm_bloom = narrow_att ? vdm_bloom_for_dst[frag_k] : 0;
      if ((src_for_dst[frag_k] & HK_SYNC_GFX) && !frag_vdm_bloom) {
         cmd->sync.att_transition_bloom = 0;
         cmd->sync.att_transition_vdm = NULL;
      }
      if (att_transition_bloom) {
         struct hk_cs *t_vdm = hk_sync_later(cmd->sync.last_any[HK_SYNC_VDM],
                                             cmd->sync.att_barrier_vdm);
         if (t_vdm) {
            cmd->sync.att_transition_bloom |= att_transition_bloom;
            cmd->sync.att_transition_vdm =
               hk_sync_later(cmd->sync.att_transition_vdm, t_vdm);
         }
      }
   }

   /* Snapshot pre-barrier requirements so independent barriers batched into
    * one vkCmdPipelineBarrier2() neither form a Cartesian product across
    * unrelated src/dst stages nor chain into one another. Copy only active
    * rows tracked by req_mask / pass_req_mask. */
   const uint16_t req_mask_snap[HK_SYNC_NUM_SQ] = {
      sync_req_mask(&cmd->sync, HK_SYNC_VDM),
      sync_req_mask(&cmd->sync, HK_SYNC_CDM),
   };
   const uint16_t any_req =
      (req_mask_snap[HK_SYNC_VDM] | req_mask_snap[HK_SYNC_CDM]) &
      BITFIELD_MASK(HK_SYNC_NUM_KINDS);
   struct hk_sync_dep req_snap[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   if (any_req) {
      u_foreach_bit(k, any_req) {
         req_snap[k][HK_SYNC_VDM] = cmd->sync.req[k][HK_SYNC_VDM];
         req_snap[k][HK_SYNC_CDM] = cmd->sync.req[k][HK_SYNC_CDM];
      }
   }
   struct hk_sync_dep pass_req_snap[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   const uint16_t pass_req_mask_snap =
      in_pass ? (cmd->sync.pass_req_mask & BITFIELD_MASK(HK_SYNC_NUM_KINDS))
              : 0;
   const bool has_pass_req = pass_req_mask_snap != 0;
   if (unlikely(has_pass_req)) {
      u_foreach_bit(k, pass_req_mask_snap) {
         pass_req_snap[k][HK_SYNC_VDM] = cmd->sync.pass_req[k][HK_SYNC_VDM];
         pass_req_snap[k][HK_SYNC_CDM] = cmd->sync.pass_req[k][HK_SYNC_CDM];
      }
   }
   struct hk_cs *att_vdm_snap = cmd->sync.att_barrier_vdm;
   const struct hk_sync_dep cdm_ro_frag_snap = {
      .cut = cmd->sync.cdm_ro_img_barrier_frag_exec_max_cdm,
      .prior = cmd->sync.cdm_ro_img_barrier_frag_exec_prior,
   };
   const struct hk_sync_dep *cdm_ro_frag_snap_ptr =
      cmd->sync.cdm_ro_img_barrier_frag_exec_count ? &cdm_ro_frag_snap : NULL;
   const struct hk_sync_dep req_cdm_vdm_ta_snap = cmd->sync.req_cdm_vdm_ta;
   sync_raise_chains(cmd, src_for_dst, req_snap, req_mask_snap,
                     has_pass_req ? pass_req_snap : NULL, pass_req_mask_snap,
                     att_vdm_snap, cdm_ro_frag_snap_ptr, &req_cdm_vdm_ta_snap);
   /* Noted at the end: the dependencies of one command do not chain. */
   struct hk_cs *left_out[HK_SYNC_NUM_SQ] = {NULL};

   struct {
      uint16_t src;
      bool narrow;
      bool vdm_needs_reads;
      bool include_cdm_ro_frag;
      bool keep_cdm_ta;
      uint64_t vdm_bloom;
      uint64_t xfer_bloom;
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   } dep_cache[HK_SYNC_NUM_KINDS];
   unsigned dep_cache_count = 0;

   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      if (!src_for_dst[k] || (BITFIELD_BIT(k) & HK_SYNC_CHAIN_CLASSES))
         continue;
      const uint16_t src = src_for_dst[k];
      /* Renders record which images they write and read, so a graphics
       * destination can wait for less than the whole first scope. */
      const bool narrow =
         image_class && !in_pass &&
         (BITFIELD_BIT(k) & (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG));
      const bool keep_cdm_ta = BITFIELD_BIT(k) == HK_SYNC_COMPUTE;
      const uint64_t vdm_bloom =
         narrow && narrow_att ? vdm_bloom_for_dst[k] : 0;
      const bool vdm_needs_reads =
         vdm_bloom != 0 && vdm_bloom_needs_reads[k];
      const uint64_t xfer_bloom = narrow ? xfer_bloom_for_dst[k] : 0;
      const bool include_cdm_ro_frag =
         !(BITFIELD_BIT(k) == HK_SYNC_GFX_FRAG && vdm_bloom != 0);
      const struct hk_sync_dep *dep = NULL;
      for (unsigned c = 0; c < dep_cache_count; ++c) {
         if (dep_cache[c].src == src && dep_cache[c].narrow == narrow &&
             dep_cache[c].vdm_needs_reads == vdm_needs_reads &&
             dep_cache[c].include_cdm_ro_frag == include_cdm_ro_frag &&
             dep_cache[c].keep_cdm_ta == keep_cdm_ta &&
             dep_cache[c].vdm_bloom == vdm_bloom &&
             dep_cache[c].xfer_bloom == xfer_bloom) {
            dep = dep_cache[c].dep;
            break;
         }
      }
      if (!dep) {
         struct hk_sync_dep *dst_dep = dep_cache[dep_cache_count].dep;
         struct hk_cs *skip[HK_SYNC_NUM_SQ] = {NULL};
         barrier_source_dependencies_from_req(
            cmd, src, vdm_bloom, vdm_needs_reads, xfer_bloom, req_snap,
            req_mask_snap, has_pass_req ? pass_req_snap : NULL,
            pass_req_mask_snap, att_vdm_snap,
            include_cdm_ro_frag ? cdm_ro_frag_snap_ptr : NULL,
            keep_cdm_ta ? NULL : &req_cdm_vdm_ta_snap, dst_dep,
            narrow ? skip : NULL);
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
            left_out[sq] = hk_sync_later(left_out[sq], skip[sq]);
         dep_cache[dep_cache_count].src = src;
         dep_cache[dep_cache_count].narrow = narrow;
         dep_cache[dep_cache_count].vdm_needs_reads = vdm_needs_reads;
         dep_cache[dep_cache_count].include_cdm_ro_frag = include_cdm_ro_frag;
         dep_cache[dep_cache_count].keep_cdm_ta = keep_cdm_ta;
         dep_cache[dep_cache_count].vdm_bloom = vdm_bloom;
         dep_cache[dep_cache_count].xfer_bloom = xfer_bloom;
         dep_cache_count++;
         dep = dst_dep;
      }
      const uint16_t d = BITFIELD_BIT(k);
      const uint64_t bloom = (d == HK_SYNC_GFX_IMG) ? cdm_img_bloom
                           : (d == HK_SYNC_GFX)     ? cdm_gfx_img_bloom
                                                    : UINT64_MAX;
      const bool may_sync_img = d == HK_SYNC_GFX ? gfx_may_sync_img : true;
      struct hk_sync_dep vtx_img_vdm_storage;
      const struct hk_sync_dep *vtx_img_vdm = NULL;
      if (image_class && !in_pass && !vdm_bloom &&
          ((d == HK_SYNC_GFX_IMG) || (d == HK_SYNC_GFX && may_sync_img)) &&
          ((!vtx_img_direct_gfx && (src & HK_SYNC_GFX)) ||
           (!vtx_img_direct_xfer && (src & HK_SYNC_XFER)))) {
         vtx_img_vdm_storage = barrier_source_vtx_img_vdm_from_req(
            cmd, src, req_snap, req_mask_snap[HK_SYNC_VDM], att_vdm_snap,
            &req_cdm_vdm_ta_snap, vtx_img_direct_gfx, vtx_img_direct_xfer);
         vtx_img_vdm = &vtx_img_vdm_storage;
      }
      sync_barrier_with_dep_bloom(cmd, dep, src, d, true, bloom, may_sync_img,
                                  vtx_img_vdm);
   }

   if (color_att_only_mem && !cmd->sync.as_build) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      struct hk_cs *skip[HK_SYNC_NUM_SQ];
      barrier_source_dependencies_from_req(
         cmd, HK_SYNC_GFX, att_only_vdm_bloom, false, 0, req_snap,
         req_mask_snap, NULL, 0, att_vdm_snap, NULL, &req_cdm_vdm_ta_snap, dep,
         skip);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         left_out[sq] = hk_sync_later(left_out[sq], skip[sq]);

      struct hk_cs *vdm_cut = dep[HK_SYNC_VDM].cut;
      struct hk_cs *must_vdm = last_undeferrable_vdm(
         cmd, vdm_cut, req_snap, req_mask_snap[HK_SYNC_VDM]);

      if (vdm_cut && (!must_vdm || vdm_cut->sync.seq > must_vdm->sync.seq)) {
         cmd->sync.att_barrier_vdm =
            hk_sync_later(cmd->sync.att_barrier_vdm, vdm_cut);
         dep[HK_SYNC_VDM].cut = must_vdm;
      }

      if (dep[HK_SYNC_VDM].cut || dep[HK_SYNC_VDM].prior ||
          dep[HK_SYNC_CDM].cut || dep[HK_SYNC_CDM].prior) {
         sync_barrier_with_dep_bloom(cmd, dep, HK_SYNC_GFX, HK_SYNC_GFX_FRAG,
                                     true, UINT64_MAX, true, NULL);
      } else {
         cmd->sync.epoch++;
      }
   }

   if (frag_img_read_bloom && !cmd->sync.as_build) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      struct hk_cs *skip[HK_SYNC_NUM_SQ];
      barrier_source_dependencies_from_req(
         cmd, HK_SYNC_GFX, frag_img_read_bloom, false, 0, req_snap,
         req_mask_snap, NULL, 0, att_vdm_snap,
         frag_img_has_vtx ? cdm_ro_frag_snap_ptr : NULL, &req_cdm_vdm_ta_snap,
         dep, skip);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         left_out[sq] = hk_sync_later(left_out[sq], skip[sq]);

      struct hk_cs *vdm_cut = dep[HK_SYNC_VDM].cut;
      struct hk_cs *must_vdm = last_undeferrable_vdm(
         cmd, vdm_cut, req_snap, req_mask_snap[HK_SYNC_VDM]);

      uint16_t deferred_dst =
         HK_SYNC_GFX_FRAG | (frag_img_has_vtx ? HK_SYNC_GFX_IMG : 0);
      if (vdm_cut && (!must_vdm || vdm_cut->sync.seq > must_vdm->sync.seq)) {
         if (sync_defer_frag_img_barrier(cmd, vdm_cut, frag_img_read_bloom,
                                         frag_img_has_vtx)) {
            cmd->sync.att_barrier_vdm =
               hk_sync_later(cmd->sync.att_barrier_vdm, vdm_cut);
            dep[HK_SYNC_VDM].cut = must_vdm;
         } else {
            dep[HK_SYNC_VDM].cut =
               hk_sync_later(vdm_cut, cmd->sync.frag_img_barrier_max_vdm);
            if (cmd->sync.frag_img_barrier_vtx_max_vdm)
               deferred_dst |= HK_SYNC_GFX_IMG;
            frag_img_barriers_clear(&cmd->sync);
         }
      }

      if (dep[HK_SYNC_VDM].cut || dep[HK_SYNC_VDM].prior ||
          dep[HK_SYNC_CDM].cut || dep[HK_SYNC_CDM].prior) {
         sync_barrier_with_dep_bloom(
            cmd, dep, HK_SYNC_GFX, deferred_dst, true,
            frag_img_has_vtx ? frag_img_read_bloom : UINT64_MAX, true, NULL);
      } else {
         cmd->sync.epoch++;
      }
   }

   if (cdm_ro_img_bloom && !cmd->sync.as_build) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      barrier_source_dependencies_from_req(
         cmd, HK_SYNC_COMPUTE, 0, false, 0, req_snap, req_mask_snap, NULL, 0,
         att_vdm_snap, cdm_ro_frag_snap_ptr, &req_cdm_vdm_ta_snap, dep, NULL);
      dep[HK_SYNC_VDM] = (struct hk_sync_dep){0};

      if (dep[HK_SYNC_CDM].cut || dep[HK_SYNC_CDM].prior) {
         const bool can_defer =
            image_class && dep[HK_SYNC_CDM].cut != NULL &&
            cdm_ro_img_bloom != UINT64_MAX;
         if (can_defer &&
             sync_defer_cdm_ro_img_barrier(cmd, dep[HK_SYNC_CDM].cut,
                                           dep[HK_SYNC_CDM].prior,
                                           cdm_ro_img_bloom, cdm_ro_img_va)) {
            cmd->sync.epoch++;
         } else {
            uint64_t fold_bloom = cdm_ro_img_bloom;
            if (can_defer) {
               dep[HK_SYNC_CDM].cut =
                  hk_sync_later(dep[HK_SYNC_CDM].cut,
                                cmd->sync.cdm_ro_img_barrier_max_cdm);
               dep[HK_SYNC_CDM].prior |= cmd->sync.cdm_ro_img_barrier_prior;
               fold_bloom |= cmd->sync.cdm_ro_img_barrier_bloom;
               cdm_ro_img_barriers_clear(&cmd->sync);
            }
            const uint16_t dst_mask =
               image_class ? (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG) : HK_SYNC_GFX;
            sync_barrier_with_dep_bloom(cmd, dep, HK_SYNC_COMPUTE, dst_mask,
                                        true, fold_bloom, true, NULL);
         }
      }
   }

   if (cdm_gfx_ro_count && !cmd->sync.as_build) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      struct hk_cs *skip[HK_SYNC_NUM_SQ] = {NULL};
      barrier_source_dependencies_from_req(
         cmd, HK_SYNC_COMPUTE, 0, false, 0, req_snap, req_mask_snap, NULL, 0,
         att_vdm_snap, cdm_ro_frag_snap_ptr, &req_cdm_vdm_ta_snap, dep, skip);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         left_out[sq] = hk_sync_later(left_out[sq], skip[sq]);
      if (dep[HK_SYNC_VDM].cut || dep[HK_SYNC_VDM].prior) {
         uint16_t vdm_dst = 0;
         for (unsigned j = 0; j < cdm_gfx_ro_count; ++j) {
            if (cdm_gfx_ro[j].stages & HK_SYNC_CDM_RO_STAGE_FRAG)
               vdm_dst |= HK_SYNC_GFX_FRAG;
            if (cdm_gfx_ro[j].stages & HK_SYNC_CDM_RO_STAGE_VTX)
               vdm_dst |= HK_SYNC_GFX_IMG;
         }
         const struct hk_sync_dep vdm_only[HK_SYNC_NUM_SQ] = {dep[HK_SYNC_VDM],
                                                              {0}};
         sync_barrier_with_dep_bloom(cmd, vdm_only, HK_SYNC_COMPUTE, vdm_dst,
                                     true, UINT64_MAX, true, NULL);
      }
      dep[HK_SYNC_VDM] = (struct hk_sync_dep){0};

      if (dep[HK_SYNC_CDM].cut || dep[HK_SYNC_CDM].prior) {
         const bool can_defer =
            image_class && !cdm_gfx_ro_overflow && dep[HK_SYNC_CDM].cut != NULL;
         const uint64_t base_war_bloom =
            can_defer
               ? cdm_ro_compute_war_bloom(
                    cmd, dep[HK_SYNC_CDM].cut,
                    (req_mask_snap[HK_SYNC_CDM] & HK_SYNC_GFX_FRAG)
                       ? req_snap[util_logbase2(HK_SYNC_GFX_FRAG)][HK_SYNC_CDM]
                            .cut
                       : NULL,
                    0)
               : UINT64_MAX;
         bool deferred_all = can_defer;
         unsigned failed_at = 0;
         if (can_defer) {
            for (unsigned j = 0; j < cdm_gfx_ro_count; ++j) {
               const struct sync_collected_cdm_ro *e = &cdm_gfx_ro[j];
               if (!sync_defer_cdm_ro_img_barrier_ex(
                      cmd, dep[HK_SYNC_CDM].cut, dep[HK_SYNC_CDM].prior,
                      e->img_bloom, e->img_va, e->stages, true,
                      base_war_bloom | e->img_bloom)) {
                  deferred_all = false;
                  failed_at = j;
                  break;
               }
            }
         }
         if (deferred_all) {
            cmd->sync.epoch++;
         } else {
            uint16_t dst_mask = HK_SYNC_GFX_FRAG;
            uint64_t fold_bloom = 0;
            for (unsigned j = failed_at; j < cdm_gfx_ro_count; ++j) {
               if (cdm_gfx_ro[j].stages & HK_SYNC_CDM_RO_STAGE_VTX) {
                  dst_mask |= HK_SYNC_GFX_IMG;
                  fold_bloom |= cdm_gfx_ro[j].img_bloom;
               }
            }
            if (cmd->sync.cdm_ro_img_barrier_count) {
               dep[HK_SYNC_CDM].cut =
                  hk_sync_later(dep[HK_SYNC_CDM].cut,
                                cmd->sync.cdm_ro_img_barrier_max_cdm);
               dep[HK_SYNC_CDM].prior |= cmd->sync.cdm_ro_img_barrier_prior;
               if (cmd->sync.cdm_ro_img_barrier_vtx_count) {
                  dst_mask |= HK_SYNC_GFX_IMG;
                  fold_bloom |= cmd->sync.cdm_ro_img_barrier_vtx_bloom;
               }
               cdm_ro_img_barriers_clear(&cmd->sync);
            }
            sync_barrier_with_dep_bloom(
               cmd, dep, HK_SYNC_COMPUTE, dst_mask, true,
               (dst_mask & HK_SYNC_GFX_IMG) ? (fold_bloom ?: UINT64_MAX)
                                            : UINT64_MAX,
               true, NULL);
         }
      }
   }

   if (cdm_vdm_ta_src && !cmd->sync.as_build) {
      struct hk_sync_dep direct[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cmd, cdm_vdm_ta_src, NULL, direct);

      struct hk_sync_dep full_dep[HK_SYNC_NUM_SQ] = {
         [HK_SYNC_VDM] = {0},
         [HK_SYNC_CDM] = direct[HK_SYNC_CDM],
      };
      uint16_t chains = hk_sync_chain_kinds(cdm_vdm_ta_src);
      if (cdm_vdm_ta_src & (HK_SYNC_STAMP | HK_SYNC_QRESET))
         chains |= full_kinds(cdm_vdm_ta_src);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         u_foreach_bit(k, chains & req_mask_snap[sq])
            dep_max(&full_dep[sq], &req_snap[k][sq]);
         if (unlikely(has_pass_req)) {
            u_foreach_bit(k, chains & pass_req_mask_snap)
               dep_max(&full_dep[sq], &pass_req_snap[k][sq]);
         }
         if (hk_sync_first_scope(cdm_vdm_ta_src) & HK_SYNC_GFX_FRAG) {
            full_dep[sq].cut =
               hk_sync_later(full_dep[sq].cut, cmd->sync.barrier_skip[sq]);
         }
      }
      if (cdm_ro_frag_snap_ptr && (chains & HK_SYNC_GFX_FRAG))
         dep_max(&full_dep[HK_SYNC_CDM], cdm_ro_frag_snap_ptr);
      if (att_vdm_snap &&
          (hk_sync_first_scope(cdm_vdm_ta_src) & HK_SYNC_GFX_FRAG)) {
         full_dep[HK_SYNC_VDM].cut =
            hk_sync_later(full_dep[HK_SYNC_VDM].cut, att_vdm_snap);
      }

      if (full_dep[HK_SYNC_VDM].cut || full_dep[HK_SYNC_VDM].prior ||
          full_dep[HK_SYNC_CDM].cut || full_dep[HK_SYNC_CDM].prior) {
         sync_barrier_with_dep_bloom(cmd, full_dep, cdm_vdm_ta_src,
                                     HK_SYNC_COMPUTE, true, UINT64_MAX, true,
                                     NULL);
      }
      dep_max(&cmd->sync.req_cdm_vdm_ta, &direct[HK_SYNC_VDM]);
      cmd->sync.cs_check_pending = true;
      cmd->sync.epoch++;
   }

   if (vtx_indirect_src && !cmd->sync.as_build) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      barrier_source_dependencies_from_req(
         cmd, vtx_indirect_src, 0, false, 0, req_snap, req_mask_snap,
         has_pass_req ? pass_req_snap : NULL, pass_req_mask_snap, att_vdm_snap,
         cdm_ro_frag_snap_ptr, &req_cdm_vdm_ta_snap, dep, NULL);
      if (dep[HK_SYNC_CDM].cut && dep[HK_SYNC_CDM].cut == cmd->current_cs.cs) {
         cmd->current_cs.cs->unflushed_cut = true;
         cmd->current_cs.cs->unflushed_avail = true;
      }
      if ((vtx_indirect_src & HK_SYNC_XFER) && hk_sync_xfer_pending(&cmd->sync))
         xfer_forget_upto(&cmd->sync, UINT32_MAX);
      sync_narrow_vtx_buf_dep(cmd, vtx_indirect_src, dep);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         dep_max(&cmd->sync.req_vtx_indirect[sq], &dep[sq]);
      cmd->sync.epoch++;
   }

   if (def_buf_count && !cmd->sync.as_build) {
      if (def_buf_overflow)
         hk_sync_fold_def_buf_barriers(cmd);
      for (unsigned j = 0; j < def_buf_count; ++j) {
         const struct sync_collected_def_buf *db = &def_bufs[j];
         struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
         barrier_source_dependencies_from_req(
            cmd, db->src, 0, false, 0, req_snap, req_mask_snap, NULL, 0,
            att_vdm_snap, cdm_ro_frag_snap_ptr, &req_cdm_vdm_ta_snap, dep,
            NULL);
         if (dep[HK_SYNC_CDM].cut &&
             dep[HK_SYNC_CDM].cut == cmd->current_cs.cs) {
            cmd->current_cs.cs->unflushed_cut = true;
            cmd->current_cs.cs->unflushed_avail = true;
         }
         if ((db->src & HK_SYNC_XFER) && hk_sync_xfer_pending(&cmd->sync))
            xfer_forget_upto(&cmd->sync, UINT32_MAX);
         sync_narrow_vtx_buf_dep(cmd, db->src, dep);
         if (def_buf_overflow ||
             !sync_defer_buf_barrier(cmd, db->lo, db->hi, db->kind_mask, dep)) {
            hk_sync_fold_def_buf_barriers(cmd);
            const unsigned vb_k = util_logbase2(HK_SYNC_GFX_VTX_VB);
            for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
               if (db->kind_mask & HK_SYNC_DEF_BUF_VB)
                  sync_req_dep_max(&cmd->sync, vb_k, sq, &dep[sq]);
               if (db->kind_mask & HK_SYNC_DEF_BUF_INDIRECT)
                  dep_max(&cmd->sync.req_vtx_indirect[sq], &dep[sq]);
            }
         }
      }
      cmd->sync.epoch++;
   }

   barrier_skip_note(cmd, left_out);
}

void
hk_sync_pass_barrier(struct hk_cmd_buffer *cmd, uint16_t src_kinds,
                     uint16_t dst_kinds)
{
   if (unlikely(cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);
   struct hk_sync_state *st = &cmd->sync;
   assert(st->in_pass);
   if (st->lead_ts_vdm && st->lead_ts_vdm != cmd->current_cs.gfx)
      hk_sync_resolve_lead_ts(cmd, false);
   st->epoch++;

   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   barrier_source_dependencies(cmd, src_kinds, 0, dep);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      /* Neither scope includes work before the pass instance. */
      dep[sq].prior = 0;
      if (dep[sq].cut && dep[sq].cut->sync.seq <= st->pass_start_seq)
         dep[sq].cut = NULL;
   }

   dst_kinds = hk_sync_second_scope(dst_kinds);
   if (dep[HK_SYNC_VDM].cut || dep[HK_SYNC_CDM].cut) {
      u_foreach_bit(d, dst_kinds) {
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
            dep_max(&st->pass_req[d][sq], &dep[sq]);
      }
      st->pass_req_mask |= dst_kinds;
   }
   if ((dst_kinds & HK_SYNC_GFX_IMG) && dep[HK_SYNC_CDM].cut)
      st->pass_cdm_img_bloom = UINT64_MAX;
}

void
hk_sync_pass_pipeline_barrier(struct hk_cmd_buffer *cmd,
                              const VkDependencyInfo *info, bool image_class)
{
   if (unlikely(cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);
   struct hk_sync_state *st = &cmd->sync;
   assert(st->in_pass);
   if (st->lead_ts_vdm && st->lead_ts_vdm != cmd->current_cs.gfx)
      hk_sync_resolve_lead_ts(cmd, false);
   if (st->usc_inval_vdm && unlikely(dependency_has_host_src(info)))
      st->usc_inval_vdm = NULL;
   st->epoch++;

   uint16_t src_for_dst[HK_SYNC_NUM_KINDS];
   uint64_t xfer_bloom_for_dst[HK_SYNC_NUM_KINDS];
   uint64_t cdm_img_bloom = 0;
   uint64_t cdm_gfx_img_bloom = UINT64_MAX;
   uint16_t vtx_indirect_src = 0;
   bool skipped_gfx_img = false;
   sync_collect_dependency_barriers(cmd, info, image_class, src_for_dst,
                                    NULL, NULL, xfer_bloom_for_dst,
                                    &cdm_img_bloom, &cdm_gfx_img_bloom, NULL,
                                    NULL, NULL,
                                    NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                    NULL, NULL,
                                    image_class ? &vtx_indirect_src : NULL,
                                    NULL, &skipped_gfx_img, NULL, NULL, NULL,
                                    NULL, NULL, NULL);
   if (skipped_gfx_img)
      st->buf_barrier_skipped_gfx_img = true;

   const uint16_t req_mask[HK_SYNC_NUM_SQ] = {
      sync_req_mask(st, HK_SYNC_VDM),
      sync_req_mask(st, HK_SYNC_CDM),
   };
   const uint16_t pass_req_mask_snap =
      st->pass_req_mask & BITFIELD_MASK(HK_SYNC_NUM_KINDS);
   struct hk_sync_dep pass_req_snap[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   const bool has_pass_req = pass_req_mask_snap != 0;
   if (unlikely(has_pass_req)) {
      u_foreach_bit(k, pass_req_mask_snap) {
         pass_req_snap[k][HK_SYNC_VDM] = st->pass_req[k][HK_SYNC_VDM];
         pass_req_snap[k][HK_SYNC_CDM] = st->pass_req[k][HK_SYNC_CDM];
      }
   }

   struct {
      uint16_t src;
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   } dep_cache[HK_SYNC_NUM_KINDS];
   unsigned dep_cache_count = 0;

   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      if (!src_for_dst[k])
         continue;
      const uint16_t src = src_for_dst[k];
      const struct hk_sync_dep *dep = NULL;
      for (unsigned c = 0; c < dep_cache_count; ++c) {
         if (dep_cache[c].src == src) {
            dep = dep_cache[c].dep;
            break;
         }
      }
      if (!dep) {
         struct hk_sync_dep *dst_dep = dep_cache[dep_cache_count].dep;
         barrier_source_dependencies_from_req(
            cmd, src, 0, false, 0, st->req, req_mask,
            has_pass_req ? pass_req_snap : NULL, pass_req_mask_snap,
            st->att_barrier_vdm, NULL, NULL, dst_dep, NULL);
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            dst_dep[sq].prior = 0;
            if (dst_dep[sq].cut && dst_dep[sq].cut->sync.seq <= st->pass_start_seq)
               dst_dep[sq].cut = NULL;
         }
         dep_cache[dep_cache_count].src = src;
         dep_cache_count++;
         dep = dst_dep;
      }
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         dep_max(&st->pass_req[k][sq], &dep[sq]);
      if (dep[HK_SYNC_VDM].cut || dep[HK_SYNC_CDM].cut)
         st->pass_req_mask |= BITFIELD_BIT(k);
      if (BITFIELD_BIT(k) == HK_SYNC_GFX_IMG && dep[HK_SYNC_CDM].cut)
         st->pass_cdm_img_bloom |= cdm_img_bloom;
   }

   if (vtx_indirect_src) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      barrier_source_dependencies_from_req(
         cmd, vtx_indirect_src, 0, false, 0, st->req, req_mask,
         has_pass_req ? pass_req_snap : NULL, pass_req_mask_snap,
         st->att_barrier_vdm, NULL, NULL, dep, NULL);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         dep[sq].prior = 0;
         if (dep[sq].cut && dep[sq].cut->sync.seq <= st->pass_start_seq)
            dep[sq].cut = NULL;
         dep_max(&st->pass_req_vtx_indirect[sq], &dep[sq]);
      }
   }
}

void
brl_sync_transition_prepare(struct hk_cmd_buffer *cmd, uint16_t src_kinds)
{
   struct hk_sync_state *st = &cmd->sync;
   assert(!st->brl_transition_active);
   st->epoch++;

   /* The first scope, with the requirements earlier dependencies carry into
    * it (barrier chains): of this command buffer here, of earlier ones at
    * submission (hk_sync_stream::brl_carry). A host operation in the first
    * scope has no class: Vulkan has the host signal an event before it
    * submits the wait (vkSetEvent VUID-vkSetEvent-event-09543) and finish
    * other host writes before the submission, which orders them. The kinds do
    * not tell the compute shader from acceleration-structure builds:
    * brl_sync_transition_chain() adds what only the shader continues. */
   struct hk_sync_dep *dep = st->brl_transition_dep;
   barrier_source_dependencies(
      cmd, hk_sync_build_scope(hk_sync_first_scope(src_kinds)), 0, dep);
   st->brl_transition_carry =
      full_kinds(src_kinds) |
      hk_sync_chain_kinds(dep[HK_SYNC_VDM].prior | dep[HK_SYNC_CDM].prior);

   /* Layout transitions execute in submission order on the queue: after the
    * earlier transitions of this command buffer and, since the tracking
    * knows only stage classes before it, after the transfer-class work of
    * earlier command buffers, which includes their transitions. That is
    * their work only: what earlier dependencies ask of later transfer work
    * does not apply to the transition (hk_sync_stream::brl_carry). */
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      dep[sq].cut = hk_sync_later(dep[sq].cut, st->brl_transition_last[sq]);
      dep[sq].prior |= HK_SYNC_XFER;
   }
}

void
brl_sync_transition_chain(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   const struct hk_sync_dep *req =
      st->req[util_logbase2(HK_SYNC_CHAIN_COMPUTE)];
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      dep_max(&st->brl_transition_dep[sq], &req[sq]);
      st->brl_transition_dep[sq].prior |= HK_SYNC_CHAIN_COMPUTE;
   }
   st->brl_transition_carry |=
      HK_SYNC_CHAIN_COMPUTE |
      hk_sync_chain_kinds(req[HK_SYNC_VDM].prior | req[HK_SYNC_CDM].prior);
   st->epoch++;
}

void
brl_sync_transition_begin(struct hk_cmd_buffer *cmd)
{
   if (unlikely(cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);
   struct hk_sync_state *st = &cmd->sync;
   assert(!st->brl_transition_active && !st->kind_override);
   st->brl_transition_active = true;
   st->brl_transition_seq = st->next_seq;
   st->epoch++;
}

void
brl_sync_transition_end(struct hk_cmd_buffer *cmd, uint16_t dst_kinds)
{
   struct hk_sync_state *st = &cmd->sync;
   assert(st->brl_transition_active);
   st->brl_transition_active = false;
   st->epoch++;

   /* The second scope waits on the transition's streams. An empty second
    * scope orders nothing after it but later transitions (prepare above) and
    * the end of the submission. */
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      struct hk_cs *last = st->brl_transition_last[sq];
      if (dst_kinds && last && last->sync.seq > st->brl_transition_seq)
         hk_sync_after_stream(cmd, last, dst_kinds);
   }
}

static void
stream_wait(struct hk_cs *cs, const struct hk_sync_dep dep[HK_SYNC_NUM_SQ],
            bool ta)
{
   if (ta)
      cs->sync.lead_ts_defer = false;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      /* A stream never waits on itself: a cut at its own position means the
       * work before it inside the stream, which the stream orders itself. */
      if (dep[sq].cut == cs) {
         hk_sync_dep_merge_prior(&cs->sync.dep[sq], dep[sq].prior,
                                 dep[sq].rpack_vdm_img_bloom);
         if (ta)
            hk_sync_dep_merge_prior(&cs->sync.dep_ta[sq], dep[sq].prior,
                                    dep[sq].rpack_vdm_img_bloom);
         continue;
      }
      dep_max(&cs->sync.dep[sq], &dep[sq]);
      if (ta)
         dep_max(&cs->sync.dep_ta[sq], &dep[sq]);
   }
}

/* Raise a stream's dependencies. */
static void
hk_sync_stream_wait(struct hk_cs *cs,
                    const struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   stream_wait(cs, dep, true);
}

/* A requirement of a render's fragment half alone. */
static void
stream_wait_frag(struct hk_cs *cs, const struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   stream_wait(cs, dep, false);
}

/* Order a render stream behind a deferred attachment-barrier cut. On queues
 * with ordered partial renders (load_hazard_frag), the fragment half alone
 * waits so tiling can overlap; without it (e.g. HAL200 two-pair), order both
 * TA and FRAG so an OOM partial render cannot touch overlapping attachments
 * before the earlier render finishes. */
static void
att_barrier_stream_wait(const struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        struct hk_cs *cut)
{
   const struct hk_sync_dep att[HK_SYNC_NUM_SQ] = {{.cut = cut}, {0}};
   if (hk_sync_load_hazard_frag(hk_cmd_buffer_device(cmd)))
      stream_wait_frag(cs, att);
   else
      hk_sync_stream_wait(cs, att);
}

/* The latest stream on subqueue sq positioned before cs in the list. Stream
 * positions follow (sync.seq, sync.pre_seq) (see hk_sync_stream_created). */
struct hk_cs *
hk_sync_latest_before(struct hk_cmd_buffer *cmd, unsigned sq, const struct hk_cs *cs)
{
   struct hk_cs *best = NULL;
   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (hk_sync_sq(it) == sq && hk_sync_before(it, cs))
         best = hk_sync_later(best, it);
   }
   return best;
}

static void
clamp_dep_before(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                 struct hk_sync_dep dep[HK_SYNC_NUM_SQ], bool exclude_self)
{
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (!dep[sq].cut)
         continue;
      if (exclude_self ? !hk_sync_before(dep[sq].cut, cs)
                       : hk_sync_before(cs, dep[sq].cut))
         dep[sq].cut = hk_sync_latest_before(cmd, sq, cs);
   }
}

static void
hk_sync_stream_wait_all(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   hk_sync_src_dep(cmd, HK_SYNC_ALL, cs, dep);

   /* Every stream positioned before cs. A stream can exist before streams
    * positioned after it -- a pass's pre-graphics stream precedes its render,
    * and hk_sync_heap_used reorders already-created streams -- and waiting
    * on those would be a dependency on later commands of the submission. */
   clamp_dep_before(cmd, cs, dep, true);

   hk_sync_stream_wait(cs, dep);
}

void
hk_sync_frag_images(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                    uint64_t read_bloom)
{
   struct hk_sync_state *st = &cmd->sync;
   const bool check_vdm =
      st->frag_img_barrier_count && (read_bloom & st->frag_img_barrier_bloom);
   const bool check_cdm =
      st->cdm_ro_img_barrier_frag_count &&
      (read_bloom & st->cdm_ro_img_barrier_frag_bloom);
   if (!check_vdm && !check_cdm)
      return;
   assert(cs->type == HK_CS_VDM);

   struct hk_cs *best_vdm = NULL;
   if (check_vdm) {
      if (read_bloom == UINT64_MAX) {
         if (st->frag_img_barrier_max_vdm &&
             hk_sync_before(st->frag_img_barrier_max_vdm, cs)) {
            best_vdm = st->frag_img_barrier_max_vdm;
         } else {
            for (unsigned i = 0; i < st->frag_img_barrier_count; ++i) {
               struct hk_cs *cut = st->frag_img_barriers[i].vdm_cut;
               if (cut && hk_sync_before(cut, cs))
                  best_vdm = hk_sync_later(best_vdm, cut);
            }
         }
      } else {
         for (unsigned i = 0; i < st->frag_img_barrier_count; ++i) {
            if (!(read_bloom & st->frag_img_barriers[i].img_bloom))
               continue;
            struct hk_cs *cut = st->frag_img_barriers[i].vdm_cut;
            if (cut && hk_sync_before(cut, cs))
               best_vdm = hk_sync_later(best_vdm, cut);
         }
      }
      if (best_vdm && cs->sync.dep[HK_SYNC_VDM].cut &&
          cs->sync.dep[HK_SYNC_VDM].cut->sync.seq >= best_vdm->sync.seq)
         best_vdm = NULL;
   }

   struct hk_sync_dep cdm_dep = {0};
   if (check_cdm) {
      cdm_ro_img_dep_for_bloom(cmd, cs, read_bloom, HK_SYNC_CDM_RO_STAGE_FRAG,
                               &cdm_dep);
      if (cdm_dep.cut && cs->sync.dep[HK_SYNC_CDM].cut &&
          cs->sync.dep[HK_SYNC_CDM].cut->sync.seq >= cdm_dep.cut->sync.seq)
         cdm_dep.cut = NULL;
      cdm_dep.prior &= ~cs->sync.dep[HK_SYNC_CDM].prior;
   }

   if (!best_vdm && !cdm_dep.cut && !cdm_dep.prior)
      return;

   hk_sync_restore_usc_inval(cmd, cs);
   const struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {{.cut = best_vdm}, cdm_dep};
   stream_wait_frag(cs, dep);
   usc_inval_update_coverage(cs);
}

static void
sync_vertex_images_impl(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        bool upgrade_pre_gfx)
{
   /* Vertex-stage image sampling retroactively mutates dep_ta (which may
    * introduce new waits not covered by the USC anchor) and may observe image
    * layouts or pre-raster/xfb paths outside fragment texture-cache coverage;
    * restore render-start USC invalidate on cs and drop cs as anchor. */
   hk_sync_restore_usc_inval(cmd, cs);
   struct hk_cs *pre = upgrade_pre_gfx ? cmd->current_cs.pre_gfx : NULL;
   const bool upgrade_pre =
      pre && hk_sync_before(pre, cs) && pre->sync.pre_gfx_no_img_sync;
   /* Requirements only grow when the epoch advances. A narrowed read-only
    * wait (hk_sync_vertex_images_readonly()) is not the full one. */
   if (cs->sync.vtx_img_unsafe && cs->sync.vtx_img_full &&
       cs->sync.vtx_images_epoch == cmd->sync.epoch && !upgrade_pre)
      return;

   cs->sync.lead_ts_defer = false;
   cs->sync.vtx_images = true;
   cs->sync.vtx_img_unsafe = true;
   cs->sync.vtx_img_full = true;
   cs->sync.vtx_img_dims = HK_IMG_DIM_ALL;
   cs->sync.vtx_images_epoch = cmd->sync.epoch;
   if (cs->sync.vtx_dim_vdm_fallback) {
      cs->sync.dep_ta[HK_SYNC_VDM].cut = hk_sync_later(
         cs->sync.dep_ta[HK_SYNC_VDM].cut, cs->sync.vtx_dim_vdm_fallback);
      cs->sync.vtx_dim_vdm_fallback = NULL;
   }
   hk_sync_dep_merge_prior(&cs->sync.dep_ta[HK_SYNC_VDM],
                           cs->sync.dep_ta_img_prior, UINT64_MAX);
   cs->sync.dep_ta_img_prior = 0;
   cs->sync.dep_ta[HK_SYNC_CDM].prior |= cs->sync.dep_ta_cdm_img_prior;
   cs->sync.dep_ta_cdm_img_prior = 0;
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   req_for_mask(cmd, HK_SYNC_GFX_IMG, dep);
   struct hk_cs *vtx_def = frag_img_vtx_vdm_cut(cmd, cs, UINT64_MAX);
   if (vtx_def)
      dep[HK_SYNC_VDM].cut = hk_sync_later(dep[HK_SYNC_VDM].cut, vtx_def);
   struct hk_sync_dep cdm_def;
   cdm_ro_img_dep_for_bloom(cmd, cs, UINT64_MAX, HK_SYNC_CDM_RO_STAGE_VTX,
                            &cdm_def);
   dep_max(&dep[HK_SYNC_CDM], &cdm_def);
   clamp_dep_before(cmd, cs, dep, true);
   hk_sync_stream_wait(cs, dep);
   if (pre && hk_sync_before(pre, cs)) {
      struct hk_sync_dep pdep[HK_SYNC_NUM_SQ];
      req_for_mask(cmd, HK_SYNC_GFX_IMG, pdep);
      struct hk_cs *pvtx = frag_img_vtx_vdm_cut(cmd, pre, UINT64_MAX);
      if (pvtx)
         pdep[HK_SYNC_VDM].cut = hk_sync_later(pdep[HK_SYNC_VDM].cut, pvtx);
      struct hk_sync_dep pcdm;
      cdm_ro_img_dep_for_bloom(cmd, pre, UINT64_MAX, HK_SYNC_CDM_RO_STAGE_VTX,
                               &pcdm);
      dep_max(&pdep[HK_SYNC_CDM], &pcdm);
      clamp_dep_before(cmd, pre, pdep, true);
      pre->sync.pre_gfx_no_img_sync = false;
      hk_sync_stream_wait(pre, pdep);
   }
   usc_inval_update_coverage(cs);
}

void
hk_sync_vertex_images(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   sync_vertex_images_impl(cmd, cs, true);
}

void
hk_sync_vertex_exec(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   hk_sync_restore_usc_inval(cmd, cs);
   struct hk_cs *pre = cmd->current_cs.pre_gfx;
   const bool upgrade_pre =
      pre && hk_sync_before(pre, cs) &&
      (pre->sync.pre_gfx_no_img_sync || pre->sync.depth_only_pre_gfx ||
       pre->sync.robust_index_pre_gfx || pre->sync.indirect_vdm_pre_gfx);
   if (cs->sync.vtx_exec && cs->sync.vtx_images_epoch == cmd->sync.epoch &&
       !upgrade_pre)
      return;

   cs->sync.vtx_images = true;
   cs->sync.vtx_img_unsafe = true;
   cs->sync.vtx_img_full = true;
   cs->sync.vtx_exec = true;
   cs->sync.vtx_img_dims = HK_IMG_DIM_ALL;
   cs->sync.vtx_images_epoch = cmd->sync.epoch;
   if (cs->sync.vtx_dim_vdm_fallback) {
      cs->sync.dep_ta[HK_SYNC_VDM].cut = hk_sync_later(
         cs->sync.dep_ta[HK_SYNC_VDM].cut, cs->sync.vtx_dim_vdm_fallback);
      cs->sync.vtx_dim_vdm_fallback = NULL;
   }
   hk_sync_dep_merge_prior(&cs->sync.dep_ta[HK_SYNC_VDM],
                           cs->sync.dep_ta_img_prior, UINT64_MAX);
   cs->sync.dep_ta_img_prior = 0;
   cs->sync.dep_ta[HK_SYNC_CDM].prior |= cs->sync.dep_ta_cdm_img_prior;
   cs->sync.dep_ta_cdm_img_prior = 0;
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   req_for_mask(cmd, HK_SYNC_GFX_IMG | HK_SYNC_GFX_FRAG, dep);
   dep_add_deferred(cmd, dep);
   struct hk_sync_dep cdm_def;
   cdm_ro_img_dep_for_bloom(cmd, cs, UINT64_MAX, HK_SYNC_CDM_RO_STAGE_ALL,
                            &cdm_def);
   dep_max(&dep[HK_SYNC_CDM], &cdm_def);
   clamp_dep_before(cmd, cs, dep, true);
   hk_sync_stream_wait(cs, dep);
   if (pre && hk_sync_before(pre, cs)) {
      struct hk_sync_dep pdep[HK_SYNC_NUM_SQ];
      req_for_mask(cmd, HK_SYNC_GFX_IMG | HK_SYNC_GFX_FRAG, pdep);
      dep_add_deferred(cmd, pdep);
      struct hk_sync_dep pcdm;
      cdm_ro_img_dep_for_bloom(cmd, pre, UINT64_MAX, HK_SYNC_CDM_RO_STAGE_ALL,
                               &pcdm);
      dep_max(&pdep[HK_SYNC_CDM], &pcdm);
      clamp_dep_before(cmd, pre, pdep, true);
      pre->sync.pre_gfx_no_img_sync = false;
      pre->sync.depth_only_pre_gfx = false;
      pre->sync.robust_index_pre_gfx = false;
      pre->sync.indirect_vdm_pre_gfx = false;
      hk_sync_stream_wait(pre, pdep);
   }
   usc_inval_update_coverage(cs);
}

void
hk_sync_vertex_images_bloom_dims(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                 uint64_t bloom, uint8_t dims)
{
   const uint8_t eff_dims = dims ? (dims & HK_IMG_DIM_ALL) : HK_IMG_DIM_ALL;

   /* See hk_sync_vertex_images(): retroactive dep_ta mutation and pre-raster
    * image reads restore render-start USC invalidate on cs. */
   hk_sync_restore_usc_inval(cmd, cs);
   if (cs->sync.vtx_exec) {
      hk_sync_vertex_exec(cmd, cs);
      return;
   }
   if (cs->sync.vtx_img_unsafe) {
      /* A narrowed read-only wait covers every image a read-only draw can
       * name: no descriptor names an excluded attachment or a disjoint image
       * dimension class. Hardware VS draws never execute in pre_gfx, so do
       * not upgrade pre_gfx here. */
      if (cs->sync.vtx_img_full)
         sync_vertex_images_impl(cmd, cs, false);
      else
         hk_sync_vertex_images_readonly_dims(cmd, cs, eff_dims);
      return;
   }
   const uint8_t prev_dims =
      cs->sync.vtx_images ? (cs->sync.vtx_img_dims ?: HK_IMG_DIM_ALL) : 0;
   const uint8_t new_dims = prev_dims | eff_dims;
   const bool dims_grew = (new_dims & ~prev_dims) != 0;
   if (cs->sync.vtx_images && cs->sync.vtx_images_epoch == cmd->sync.epoch &&
       !(bloom & ~cs->sync.vtx_img_bloom) && !dims_grew)
      return;

   cs->sync.lead_ts_defer = false;
   cs->sync.vtx_images = true;
   cs->sync.vtx_images_epoch = cmd->sync.epoch;
   cs->sync.vtx_img_bloom |= bloom;
   cs->sync.vtx_img_dims = new_dims;

   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   req_for_mask(cmd, HK_SYNC_GFX_IMG, dep);
   clamp_dep_before(cmd, cs, dep, true);

   /* Whole render / fragment half always keeps full HK_SYNC_GFX_IMG. */
   stream_wait_frag(cs, dep);

   /* Compute subqueue: kernels with RENDER_STAGE_PREFIXES_V2 /
    * COMPUTE_STAGE_BARRIERS order TA and FRG independently on CDM. Stall TA
    * on HK_SYNC_GFX_IMG CDM dependencies only when the image barriers that
    * raised HK_SYNC_GFX_IMG on CDM intersect the vertex shader's image bloom. */
   const uint64_t req_cdm_bloom =
      cmd->sync.cdm_img_bloom |
      (cmd->sync.in_pass ? cmd->sync.pass_cdm_img_bloom : 0);
   if (req_cdm_bloom == UINT64_MAX || (req_cdm_bloom & cs->sync.vtx_img_bloom)) {
      if (dep[HK_SYNC_CDM].cut == cs) {
         cs->sync.dep_ta[HK_SYNC_CDM].prior |= dep[HK_SYNC_CDM].prior;
      } else {
         dep_max(&cs->sync.dep_ta[HK_SYNC_CDM], &dep[HK_SYNC_CDM]);
      }
   } else {
      cs->sync.dep_ta_cdm_img_prior |= dep[HK_SYNC_CDM].prior;
   }

   /* Render subqueue: wait only on the latest in-CB render at or before the
    * image-barrier cut that wrote memory or an attachment matching our bloom
    * (and our shader image dimension mask when no cross-type image aliasing
    * exists). */
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool use_dim =
      hk_sync_stream_dim_ok(&cs->sync) && hk_sync_no_cross_type_image_alias(dev);
   struct hk_cs *vdm_cut = dep[HK_SYNC_VDM].cut;
   if (cs->sync.vtx_dim_vdm_fallback) {
      if (use_dim)
         vdm_cut = hk_sync_later(vdm_cut, cs->sync.vtx_dim_vdm_fallback);
      else
         cs->sync.dep_ta[HK_SYNC_VDM].cut = hk_sync_later(
            cs->sync.dep_ta[HK_SYNC_VDM].cut, cs->sync.vtx_dim_vdm_fallback);
      cs->sync.vtx_dim_vdm_fallback = NULL;
   }
   if (vdm_cut && vdm_cut != cs) {
      struct hk_cs *best = NULL;
      list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
         if (it->type != HK_CS_VDM || it == cs ||
             it->sync.seq > vdm_cut->sync.seq)
            continue;
         const bool writes_mem = (it->sync.kind & HK_SYNC_GFX_MEM) != 0;
         if (!writes_mem && !(it->sync.att_bloom & cs->sync.vtx_img_bloom))
            continue;
         if (!writes_mem && !it->sync.alias_image_render && use_dim &&
             !(hk_sync_vdm_eff_att_dims(it->sync.att_img_dims, false) &
               cs->sync.vtx_img_dims)) {
            cs->sync.vtx_dim_vdm_fallback =
               hk_sync_later(cs->sync.vtx_dim_vdm_fallback, it);
            continue;
         }
         if (!best || it->sync.seq > best->sync.seq)
            best = it;
      }
      if (best)
         cs->sync.dep_ta[HK_SYNC_VDM].cut =
            hk_sync_later(cs->sync.dep_ta[HK_SYNC_VDM].cut, best);
   }
   struct hk_cs *vtx_def =
      frag_img_vtx_vdm_cut(cmd, cs, cs->sync.vtx_img_bloom);
   struct hk_sync_dep cdm_def;
   cdm_ro_img_dep_for_bloom(cmd, cs, cs->sync.vtx_img_bloom,
                            HK_SYNC_CDM_RO_STAGE_VTX, &cdm_def);
   if (vtx_def || cdm_def.cut || cdm_def.prior) {
      const struct hk_sync_dep vdep[HK_SYNC_NUM_SQ] = {{.cut = vtx_def},
                                                       cdm_def};
      hk_sync_stream_wait(cs, vdep);
   }
   cs->sync.dep_ta_img_prior |= dep[HK_SYNC_VDM].prior;
   usc_inval_update_coverage(cs);
}

void
hk_sync_vertex_images_bloom(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                            uint64_t bloom)
{
   hk_sync_vertex_images_bloom_dims(cmd, cs, bloom, HK_IMG_DIM_ALL);
}

/* hk_sync_vertex_images_readonly_dims() once an exclusion or dimension proof
 * holds, without its epoch check (hk_sync_merge_rendering() re-applies it
 * when a continuation narrows excl_atts). */
static void
vertex_images_readonly_apply(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   assert(hk_sync_stream_readonly_ta_ok(&cs->sync));
   cs->sync.lead_ts_defer = false;
   cs->sync.vtx_images = true;
   cs->sync.vtx_img_unsafe = true;
   cs->sync.vtx_images_epoch = cmd->sync.epoch;

   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   req_for_mask(cmd, HK_SYNC_GFX_IMG, dep);
   struct hk_cs *vtx_def = frag_img_vtx_vdm_cut(cmd, cs, UINT64_MAX);
   if (vtx_def)
      dep[HK_SYNC_VDM].cut = hk_sync_later(dep[HK_SYNC_VDM].cut, vtx_def);
   struct hk_sync_dep cdm_def;
   cdm_ro_img_dep_for_bloom(cmd, cs, UINT64_MAX, HK_SYNC_CDM_RO_STAGE_VTX,
                            &cdm_def);
   dep_max(&dep[HK_SYNC_CDM], &cdm_def);
   clamp_dep_before(cmd, cs, dep, true);

   /* Whole render / fragment half always keeps full HK_SYNC_GFX_IMG. */
   stream_wait_frag(cs, dep);

   /* Compute subqueue: the images the vertex shader reads are unknown, so
    * the vertex half keeps every HK_SYNC_GFX_IMG compute wait at record time;
    * submission narrows pure optimal-image compute producers whose written
    * image dimensions are disjoint from cs (the DAG). */
   cs->sync.dep_ta[HK_SYNC_CDM].prior |= cs->sync.dep_ta_cdm_img_prior;
   cs->sync.dep_ta_cdm_img_prior = 0;
   if (dep[HK_SYNC_CDM].cut == cs) {
      cs->sync.dep_ta[HK_SYNC_CDM].prior |= dep[HK_SYNC_CDM].prior;
   } else {
      dep_max(&cs->sync.dep_ta[HK_SYNC_CDM], &dep[HK_SYNC_CDM]);
   }

   /* Render subqueue: wait only on the latest in-CB render at or before the
    * image-barrier cut that wrote memory, or an image cs does not bind in an
    * attachment-only layout and whose attachment dimension class intersects
    * cs->sync.vtx_img_dims. Earlier command buffers and submissions are
    * narrowed the same way at submission by ta_render_images(). */
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool use_excl = vertex_images_excl_ok(cs);
   const bool use_dim =
      hk_sync_stream_dim_ok(&cs->sync) && hk_sync_no_cross_type_image_alias(dev);
   struct hk_cs *vdm_cut = dep[HK_SYNC_VDM].cut;
   if (cs->sync.vtx_dim_vdm_fallback) {
      if (use_dim)
         vdm_cut = hk_sync_later(vdm_cut, cs->sync.vtx_dim_vdm_fallback);
      else
         cs->sync.dep_ta[HK_SYNC_VDM].cut = hk_sync_later(
            cs->sync.dep_ta[HK_SYNC_VDM].cut, cs->sync.vtx_dim_vdm_fallback);
      cs->sync.vtx_dim_vdm_fallback = NULL;
   }
   if (vdm_cut && vdm_cut != cs) {
      struct hk_cs *best = NULL;
      list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
         if (it->type != HK_CS_VDM || it == cs ||
             it->sync.seq > vdm_cut->sync.seq)
            continue;
         if (use_excl && render_written_covered(&it->sync, &cs->sync.excl_atts))
            continue;
         const bool writes_mem =
            (it->sync.kind & HK_SYNC_GFX_MEM) != 0 || it->sync.alias_image_render;
         if (use_dim &&
             !(hk_sync_vdm_eff_att_dims(it->sync.att_img_dims, writes_mem) &
               cs->sync.vtx_img_dims)) {
            cs->sync.vtx_dim_vdm_fallback =
               hk_sync_later(cs->sync.vtx_dim_vdm_fallback, it);
            continue;
         }
         if (!best || it->sync.seq > best->sync.seq)
            best = it;
      }
      if (best)
         cs->sync.dep_ta[HK_SYNC_VDM].cut =
            hk_sync_later(cs->sync.dep_ta[HK_SYNC_VDM].cut, best);
   }
   cs->sync.dep_ta_img_prior |= dep[HK_SYNC_VDM].prior;
   usc_inval_update_coverage(cs);
}

void
hk_sync_vertex_images_readonly_dims(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                    uint8_t dims)
{
   const uint8_t eff_dims = dims ? (dims & HK_IMG_DIM_ALL) : HK_IMG_DIM_ALL;
   hk_sync_restore_usc_inval(cmd, cs);
   if (cs->sync.vtx_exec) {
      hk_sync_vertex_exec(cmd, cs);
      return;
   }
   const uint8_t prev_dims =
      cs->sync.vtx_images ? (cs->sync.vtx_img_dims ?: HK_IMG_DIM_ALL) : 0;
   const uint8_t new_dims = prev_dims | eff_dims;
   const bool dims_grew = (new_dims & ~prev_dims) != 0;
   cs->sync.vtx_img_dims = new_dims;
   if (!hk_sync_stream_readonly_ta_ok(&cs->sync)) {
      sync_vertex_images_impl(cmd, cs, false);
      return;
   }
   /* Requirements only grow when the epoch advances or vtx_img_dims widens;
    * excl_atts only shrinks at a continuation, which re-applies the wait. */
   if (cs->sync.vtx_img_unsafe && cs->sync.vtx_images_epoch == cmd->sync.epoch &&
       !dims_grew)
      return;
   vertex_images_readonly_apply(cmd, cs);
}

void
hk_sync_vertex_images_readonly(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   hk_sync_vertex_images_readonly_dims(cmd, cs, HK_IMG_DIM_ALL);
}

void
hk_sync_pre_gfx_wait_all(struct hk_cmd_buffer *cmd, struct hk_cs *pre_gfx)
{
   if (!pre_gfx)
      return;
   pre_gfx->sync.depth_only_pre_gfx = false;
   pre_gfx->sync.robust_index_pre_gfx = false;
   pre_gfx->sync.indirect_vdm_pre_gfx = false;
   pre_gfx->sync.pre_gfx_no_img_sync = false;
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   req_for_kinds(cmd, HK_SYNC_ALL, dep);
   dep_add_deferred(cmd, dep);
   struct hk_sync_dep cdm_def;
   cdm_ro_img_dep_for_bloom(cmd, pre_gfx, UINT64_MAX, HK_SYNC_CDM_RO_STAGE_ALL,
                            &cdm_def);
   dep_max(&dep[HK_SYNC_CDM], &cdm_def);
   if (cmd->sync.in_pass && cmd->sync.pass_tile_last) {
      const struct hk_sync_dep tile_last = {.cut = cmd->sync.pass_tile_last};
      dep_max(&dep[hk_sync_sq(cmd->sync.pass_tile_last)], &tile_last);
   }
   clamp_dep_before(cmd, pre_gfx, dep, true);
   hk_sync_stream_wait(pre_gfx, dep);
}

void
hk_sync_pre_gfx_unbarriered_write(struct hk_cmd_buffer *cmd,
                                  struct hk_cs *pre_gfx)
{
   if (!pre_gfx)
      return;
   pre_gfx->sync.depth_only_pre_gfx = false;
   pre_gfx->sync.robust_index_pre_gfx = false;
   pre_gfx->sync.indirect_vdm_pre_gfx = false;
   pre_gfx->sync.pre_gfx_no_img_sync = false;

   /* If an open general compute stream precedes pre_gfx, close it before
    * taking a dependency on it so later compute work opens a new stream
    * instead of extending one that pre_gfx waits on. */
   if (cmd->current_cs.cs && hk_sync_before(cmd->current_cs.cs, pre_gfx))
      hk_cmd_buffer_end_compute(cmd);

   const struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {
      [HK_SYNC_VDM] = {
         .cut = hk_sync_latest_before(cmd, HK_SYNC_VDM, pre_gfx),
         .prior = hk_sync_first_scope(HK_SYNC_ALL),
         .rpack_vdm_img_bloom = UINT64_MAX,
      },
      [HK_SYNC_CDM] = {
         .cut = hk_sync_latest_before(cmd, HK_SYNC_CDM, pre_gfx),
         .prior = hk_sync_first_scope(HK_SYNC_ALL),
      },
   };
   hk_sync_stream_wait(pre_gfx, dep);
   hk_sync_after_stream(cmd, pre_gfx, HK_SYNC_ALL);
}

void
hk_sync_pre_gfx_overwrites_programs(struct hk_cmd_buffer *cmd,
                                    struct hk_cs *pre_gfx)
{
   /* No recorded requirement names these renders: the memory is the driver's.
    * Waiting for the latest one covers those before it. */
   const struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {
      [HK_SYNC_VDM] = {.cut = hk_sync_latest_before(cmd, HK_SYNC_VDM, pre_gfx)},
   };
   hk_sync_stream_wait(pre_gfx, dep);

   if (cmd->current_cs.gfx) {
      hk_sync_restore_usc_inval(cmd, cmd->current_cs.gfx);
      usc_inval_update_coverage(cmd->current_cs.gfx);
   }
   cmd->sync.usc_inval_vdm = NULL;
}

static void
sync_vertex_gate(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint16_t mask,
                 bool *flag, uint32_t *epoch)
{
   /* Deferred attachment and attachment->image-read barriers only target
    * HK_SYNC_GFX_FRAG / HK_SYNC_GFX_IMG; vertex buffer, UBO, and SSBO gates
    * only consult their own req[] classes (matching hk_sync_fold_att_barrier()). */
   assert(!(mask & (HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG)));

   /* Requirements only grow when the epoch advances. */
   if (*flag && *epoch == cmd->sync.epoch)
      return;

   *flag = true;
   *epoch = cmd->sync.epoch;

   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   req_for_mask(cmd, mask, dep);
   clamp_dep_before(cmd, cs, dep, true);
   if (dep[HK_SYNC_VDM].cut || dep[HK_SYNC_VDM].prior ||
       dep[HK_SYNC_CDM].cut || dep[HK_SYNC_CDM].prior)
      hk_sync_stream_wait(cs, dep);
   usc_inval_update_coverage(cs);

   /* Retroactively joining a HK_SYNC_GFX_VTX_* class widens cs's submit-time TA
    * carry (and may raise dep_ta from pending in-CB requirements). Restore
    * render-start USC invalidate only if cs was elided and the current anchor
    * no longer covers cs's updated waits and TA carry. */
   if (cs->sync.usc_inval_elided &&
       (!cmd->sync.usc_inval_vdm || !cs->sync.dep[HK_SYNC_VDM].cut ||
        cs->sync.dep[HK_SYNC_VDM].cut->sync.seq <
           cmd->sync.usc_inval_vdm->sync.seq ||
        !usc_inval_waits_covered(cs, cmd->sync.usc_inval_vdm)))
      hk_sync_restore_usc_inval(cmd, cs);
}

static void
sync_vtx_apply_dep(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                   struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   clamp_dep_before(cmd, cs, dep, true);
   if (dep[HK_SYNC_VDM].cut || dep[HK_SYNC_VDM].prior ||
       dep[HK_SYNC_CDM].cut || dep[HK_SYNC_CDM].prior)
      hk_sync_stream_wait(cs, dep);
   usc_inval_update_coverage(cs);

   if (cs->sync.usc_inval_elided &&
       (!cmd->sync.usc_inval_vdm || !cs->sync.dep[HK_SYNC_VDM].cut ||
        cs->sync.dep[HK_SYNC_VDM].cut->sync.seq <
           cmd->sync.usc_inval_vdm->sync.seq ||
        !usc_inval_waits_covered(cs, cmd->sync.usc_inval_vdm)))
      hk_sync_restore_usc_inval(cmd, cs);
}

void
hk_sync_vertex_mem(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   sync_vertex_gate(cmd, cs, HK_SYNC_GFX_VTX_MEM, &cs->sync.vtx_mem,
                    &cs->sync.vtx_mem_epoch);
}

void
hk_sync_vertex_vb(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   sync_vertex_gate(cmd, cs, HK_SYNC_GFX_VTX_VB, &cs->sync.vtx_vb,
                    &cs->sync.vtx_vb_epoch);

   struct hk_sync_state *st = &cmd->sync;
   if (!st->def_buf_barrier_vb_mask)
      return;
   if (cs->sync.vtx_vb_def_gen != st->def_buf_barrier_gen) {
      cs->sync.vtx_vb_def_mask = 0;
      cs->sync.vtx_vb_def_gen = st->def_buf_barrier_gen;
      cs->sync.vtx_vb_checked = false;
      cs->sync.vtx_ib_checked = false;
   }
   const uint32_t pending =
      st->def_buf_barrier_vb_mask & ~cs->sync.vtx_vb_def_mask;
   if (!pending)
      return;

   struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {{0}, {0}};
   u_foreach_bit(i, pending) {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         dep_max(&dep[sq], &st->def_buf_barriers[i].dep[sq]);
   }
   cs->sync.vtx_vb_def_mask |= pending;
   sync_vtx_apply_dep(cmd, cs, dep);
}

void
hk_sync_vertex_vb_ranges(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                         bool indexed)
{
   sync_vertex_gate(cmd, cs, HK_SYNC_GFX_VTX_VB, &cs->sync.vtx_vb,
                    &cs->sync.vtx_vb_epoch);

   struct hk_sync_state *st = &cmd->sync;
   if (!st->def_buf_barrier_vb_mask)
      return;
   if (cs->sync.vtx_vb_def_gen != st->def_buf_barrier_gen) {
      cs->sync.vtx_vb_def_mask = 0;
      cs->sync.vtx_vb_def_gen = st->def_buf_barrier_gen;
      cs->sync.vtx_vb_checked = false;
      cs->sync.vtx_ib_checked = false;
   }
   const uint32_t pending =
      st->def_buf_barrier_vb_mask & ~cs->sync.vtx_vb_def_mask;
   if (!pending)
      return;

   const struct hk_graphics_state *gfx = &cmd->state.gfx;
   const bool need_ib =
      indexed && (!cs->sync.vtx_ib_checked ||
                  cs->sync.vtx_ib_checked_addr != gfx->index.buffer.addr ||
                  cs->sync.vtx_ib_checked_range != gfx->index.buffer.range);
   const bool need_vb =
      !cs->sync.vtx_vb_checked ||
      cs->sync.vtx_vb_checked_gen != gfx->vertex_buffer_generation;
   if (!need_ib && !need_vb)
      return;

   uint32_t matched = 0;
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {{0}, {0}};

   if (need_ib && gfx->index.buffer.addr != 0) {
      const uint64_t ib_lo = gfx->index.buffer.addr;
      const uint64_t ib_range = gfx->index.buffer.range;
      if (ib_range == 0) {
         matched = pending;
      } else {
         const uint64_t ib_hi =
            ib_range > UINT64_MAX - ib_lo ? UINT64_MAX : ib_lo + ib_range;
         u_foreach_bit(i, pending) {
            const struct hk_sync_def_buf_barrier *e = &st->def_buf_barriers[i];
            if (ib_lo < e->hi && e->lo < ib_hi)
               matched |= BITFIELD_BIT(i);
         }
      }
   }

   const uint32_t rem = pending & ~matched;
   if (need_vb && rem && gfx->bound_vb_mask) {
      u_foreach_bit(slot, gfx->bound_vb_mask) {
         const uint64_t vb_lo = gfx->vb[slot].addr;
         const uint64_t vb_range = gfx->vb[slot].range;
         if (!vb_lo || !vb_range)
            continue;
         const uint64_t vb_hi =
            vb_range > UINT64_MAX - vb_lo ? UINT64_MAX : vb_lo + vb_range;
         u_foreach_bit(i, rem & ~matched) {
            const struct hk_sync_def_buf_barrier *e = &st->def_buf_barriers[i];
            if (vb_lo < e->hi && e->lo < vb_hi)
               matched |= BITFIELD_BIT(i);
         }
         if ((rem & ~matched) == 0)
            break;
      }
   }

   if (need_ib) {
      cs->sync.vtx_ib_checked = true;
      cs->sync.vtx_ib_checked_addr = gfx->index.buffer.addr;
      cs->sync.vtx_ib_checked_range = gfx->index.buffer.range;
   }
   if (need_vb) {
      cs->sync.vtx_vb_checked = true;
      cs->sync.vtx_vb_checked_gen = gfx->vertex_buffer_generation;
   }

   if (!matched)
      return;

   u_foreach_bit(i, matched) {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         dep_max(&dep[sq], &st->def_buf_barriers[i].dep[sq]);
   }
   cs->sync.vtx_vb_def_mask |= matched;
   sync_vtx_apply_dep(cmd, cs, dep);
}

void
hk_sync_vertex_ubo(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   sync_vertex_gate(cmd, cs, HK_SYNC_GFX_VTX_UBO, &cs->sync.vtx_ubo,
                    &cs->sync.vtx_ubo_epoch);
}

void
hk_sync_vertex_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_sync_state *st = &cmd->sync;
   bool need_apply = false;
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {{0}, {0}};

   if (!cs->sync.vtx_indirect || cs->sync.vtx_indirect_epoch != st->epoch) {
      cs->sync.vtx_indirect = true;
      cs->sync.vtx_indirect_epoch = st->epoch;
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         dep_max(&dep[sq], &st->req_vtx_indirect[sq]);
         if (st->in_pass)
            dep_max(&dep[sq], &st->pass_req_vtx_indirect[sq]);
      }
      need_apply = true;
   }

   if (st->def_buf_barrier_ind_mask) {
      if (cs->sync.vtx_ind_def_gen != st->def_buf_barrier_gen) {
         cs->sync.vtx_ind_def_mask = 0;
         cs->sync.vtx_ind_def_gen = st->def_buf_barrier_gen;
         cs->sync.vtx_ind_checked = false;
      }
      const uint32_t pending =
         st->def_buf_barrier_ind_mask & ~cs->sync.vtx_ind_def_mask;
      if (pending) {
         u_foreach_bit(i, pending) {
            for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
               dep_max(&dep[sq], &st->def_buf_barriers[i].dep[sq]);
         }
         cs->sync.vtx_ind_def_mask |= pending;
         need_apply = true;
      }
   }

   if (need_apply)
      sync_vtx_apply_dep(cmd, cs, dep);
}

void
hk_sync_vertex_indirect_range(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                              uint64_t addr, uint64_t size)
{
   if (!addr || !size) {
      hk_sync_vertex_indirect(cmd, cs);
      return;
   }

   struct hk_sync_state *st = &cmd->sync;
   bool need_apply = false;
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ] = {{0}, {0}};

   if (!cs->sync.vtx_indirect || cs->sync.vtx_indirect_epoch != st->epoch) {
      cs->sync.vtx_indirect = true;
      cs->sync.vtx_indirect_epoch = st->epoch;
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         dep_max(&dep[sq], &st->req_vtx_indirect[sq]);
         if (st->in_pass)
            dep_max(&dep[sq], &st->pass_req_vtx_indirect[sq]);
      }
      need_apply = true;
   }

   if (st->def_buf_barrier_ind_mask) {
      if (cs->sync.vtx_ind_def_gen != st->def_buf_barrier_gen) {
         cs->sync.vtx_ind_def_mask = 0;
         cs->sync.vtx_ind_def_gen = st->def_buf_barrier_gen;
         cs->sync.vtx_ind_checked = false;
      }
      const uint32_t pending =
         st->def_buf_barrier_ind_mask & ~cs->sync.vtx_ind_def_mask;
      if (pending && !(cs->sync.vtx_ind_checked &&
                       cs->sync.vtx_ind_checked_addr == addr &&
                       cs->sync.vtx_ind_checked_size == size)) {
         const uint64_t lo = addr;
         const uint64_t hi = size > UINT64_MAX - lo ? UINT64_MAX : lo + size;
         uint32_t matched = 0;
         u_foreach_bit(i, pending) {
            const struct hk_sync_def_buf_barrier *e = &st->def_buf_barriers[i];
            if (lo < e->hi && e->lo < hi)
               matched |= BITFIELD_BIT(i);
         }
         cs->sync.vtx_ind_checked = true;
         cs->sync.vtx_ind_checked_addr = addr;
         cs->sync.vtx_ind_checked_size = size;
         if (matched) {
            u_foreach_bit(i, matched) {
               for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
                  dep_max(&dep[sq], &st->def_buf_barriers[i].dep[sq]);
            }
            cs->sync.vtx_ind_def_mask |= matched;
            need_apply = true;
         }
      }
   }

   if (need_apply)
      sync_vtx_apply_dep(cmd, cs, dep);
}

void
hk_sync_after_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     uint16_t dst_kinds)
{
   if (unlikely(cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);
   const unsigned sq = hk_sync_sq(cs);
   const struct hk_sync_dep dep = {.cut = cs};

   cs->unflushed_cut = true;
   cs->unflushed_avail = true;
   u_foreach_bit(d, hk_sync_second_scope(dst_kinds))
      sync_req_dep_max(&cmd->sync, d, sq, &dep);
   if (sq == HK_SYNC_CDM && (dst_kinds & HK_SYNC_GFX_IMG))
      cmd->sync.cdm_img_bloom = UINT64_MAX;

   cmd->sync.cs_check_pending = true;
   cmd->sync.epoch++;
}

/* Whether a stream that an image barrier left out uses one of the images in
 * a bloom, or may use memory that no bloom names. */
static bool
skipped_stream_conflicts(const struct hk_cs *it, uint64_t bloom)
{
   if (it->type == HK_CS_VDM)
      return (it->sync.kind & HK_SYNC_GFX_MEM) ||
             it->sync.alias_image_render ||
             ((it->sync.att_bloom | it->sync.read_img_bloom) & bloom);
   return (it->sync.kind & HK_SYNC_XFER) &&
          (it->sync.alias_image_render || it->sync.brl_transition ||
           (it->sync.xfer_img_bloom & bloom));
}

/* Add to dep the renders and copies that image barriers left out
 * (hk_sync_state::barrier_skip) and that a new or continued graphics stream
 * may overwrite. The images it writes are in the bloom; UINT64_MAX if it may
 * write any memory. */
static void
barrier_skip_wait(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint64_t writes,
                  struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      struct hk_cs *skip = cmd->sync.barrier_skip[sq];
      if (skip && !hk_sync_before(skip, cs))
         skip = hk_sync_latest_before(cmd, sq, cs);
      if (!skip)
         continue;

      cs->sync.skip_fallback[sq] =
         hk_sync_later(cs->sync.skip_fallback[sq], skip);
      if (dep[sq].cut && !hk_sync_before(dep[sq].cut, skip))
         continue;
      if (writes == UINT64_MAX) {
         dep[sq].cut = skip;
         continue;
      }
      for (struct hk_cs *it = skip; &it->node != &cmd->control_streams;
           it = list_entry(it->node.prev, struct hk_cs, node)) {
         if (hk_sync_sq(it) != sq)
            continue;
         if (dep[sq].cut && !hk_sync_before(dep[sq].cut, it))
            break;
         if (skipped_stream_conflicts(it, writes)) {
            dep[sq].cut = it;
            break;
         }
      }
   }
}

static uint16_t
stream_kind(struct hk_cmd_buffer *cmd, struct hk_cs **slot, bool compute)
{
   if (cmd->sync.kind_override)
      return cmd->sync.kind_override;
   if (cmd->sync.xfer_depth || cmd->sync.brl_transition_active)
      return HK_SYNC_XFER;
   if (!compute || slot == &cmd->current_cs.pre_gfx ||
       slot == &cmd->current_cs.post_gfx)
      return HK_SYNC_GFX;
   return cmd->sync.indirect ? HK_SYNC_COMPUTE | HK_SYNC_GFX_INDIRECT
                             : HK_SYNC_COMPUTE;
}

static void
note_last(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   const unsigned sq = hk_sync_sq(cs);

   cs->sync.kind = hk_sync_with_xfer_mem(cs->sync.kind, cs->type == HK_CS_VDM);
   /* A first scope with these would wait for the stream (hk_sync_src_dep()). */
   assert(!(cs->sync.kind & HK_SYNC_CHAIN_STAGES));
   u_foreach_bit(k, cs->sync.kind)
      cmd->sync.last[k][sq] = hk_sync_later(cmd->sync.last[k][sq], cs);
   cmd->sync.last_mask[sq] |= cs->sync.kind;
   cmd->sync.last_any[sq] = hk_sync_later(cmd->sync.last_any[sq], cs);
}

/* A timestamp riding on a pure HK_SYNC_QRESET stream makes that stream write a
 * host-published timestamp in addition to resetting queries. Promote it with
 * HK_SYNC_STAMP so later timestamp query resets (HK_SYNC_QRESET_SCOPE, both in
 * this command buffer and in subsequent submissions) wait for the timestamp
 * publication before zeroing the pool. */
static void
note_timestamp_on_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   if (cs->sync.kind & HK_SYNC_QRESET_SCOPE)
      return;
   cs->sync.kind |= HK_SYNC_STAMP;
   note_last(cmd, cs);
}

void
hk_sync_promote_heap_reset(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   if (!cs || !cs->sync.heap_reset_only)
      return;
   cs->sync.heap_reset_only = false;
   cs->sync.kind |= HK_SYNC_GFX | HK_SYNC_GFX_MEM;
   cs->fs2cs_flushed = false;
   note_last(cmd, cs);
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   req_for_kinds(cmd, cs->sync.kind, dep);
   dep_add_deferred(cmd, dep);
   hk_sync_stream_wait(cs, dep);
   cmd->sync.epoch++;
}

void
hk_sync_promote_robust_index_pre_gfx(struct hk_cmd_buffer *cmd,
                                     struct hk_cs *cs)
{
   if (!cs ||
       (!cs->sync.robust_index_pre_gfx && !cs->sync.indirect_vdm_pre_gfx))
      return;
   cs->sync.robust_index_pre_gfx = false;
   cs->sync.indirect_vdm_pre_gfx = false;
   uint16_t mask = HK_SYNC_GFX_IMG;
   if (!cs->sync.depth_only_pre_gfx)
      mask |= HK_SYNC_GFX_FRAG;
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   req_for_mask(cmd, mask, dep);
   if (mask & HK_SYNC_GFX_FRAG)
      dep_add_deferred(cmd, dep);
   else
      dep[HK_SYNC_VDM].cut = hk_sync_later(
         dep[HK_SYNC_VDM].cut, cmd->sync.frag_img_barrier_vtx_max_vdm);
   struct hk_sync_dep cdm_def;
   cdm_ro_img_dep_for_bloom(
      cmd, cs, UINT64_MAX,
      (mask & HK_SYNC_GFX_FRAG) ? HK_SYNC_CDM_RO_STAGE_ALL
                                : HK_SYNC_CDM_RO_STAGE_VTX,
      &cdm_def);
   dep_max(&dep[HK_SYNC_CDM], &cdm_def);
   clamp_dep_before(cmd, cs, dep, true);
   hk_sync_stream_wait(cs, dep);
   cmd->sync.epoch++;
}

void
hk_sync_stream_created(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       struct hk_cs **slot, bool compute)
{
   struct hk_sync_state *st = &cmd->sync;
   struct hk_cs *gfx = cmd->current_cs.gfx;
   const bool pre_gfx = compute && slot == &cmd->current_cs.pre_gfx && gfx &&
                        gfx != cs;
   /* Unit-test fixtures have no device. */
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (unlikely(dev && dev->frame_anatomy)) {
      cs->anatomy_api_barriers = cmd->anatomy_bar.count;
      cs->anatomy_api_mem = cmd->anatomy_bar.mem;
      cs->anatomy_api_buf = cmd->anatomy_bar.buf;
      cs->anatomy_api_img = cmd->anatomy_bar.img;
      cs->anatomy_api_src = cmd->anatomy_bar.src;
      cs->anatomy_api_dst = cmd->anatomy_bar.dst;
      cs->anatomy_api_src_access = cmd->anatomy_bar.src_access;
      cs->anatomy_api_dst_access = cmd->anatomy_bar.dst_access;
      memset(&cmd->anatomy_bar, 0, sizeof(cmd->anatomy_bar));
   }
   const bool post_gfx = compute && slot == &cmd->current_cs.post_gfx;
   st->epoch++;

   if (st->lead_ts_vdm && st->lead_ts_vdm != cmd->current_cs.gfx)
      hk_sync_resolve_lead_ts(cmd, false);

   /* Recording order that matches list order. A render reserves the number
    * below its own for the pre-graphics stream inserted ahead of it; when it
    * takes a graphics-scoped leading timestamp that may detach into a
    * preceding carrier on close, reserve one more number below that so the
    * carrier stays strictly before any later pre-graphics stream too. */
   const bool defer_lead_ts =
      !compute && st->in_pass && st->lead_ts.handle &&
      (st->lead_scope & HK_SYNC_GFX);
   if (!compute) {
      st->next_seq += defer_lead_ts ? 3 : 2;
      cs->sync.seq = st->next_seq;
   } else if (pre_gfx) {
      cs->sync.seq = gfx->sync.seq - 1;
      cs->sync.pre_seq = ++gfx->sync.pre_count;
   } else {
      cs->sync.seq = ++st->next_seq;
   }

   const bool heap_reset_only =
      post_gfx && st->heap_reset_recording && st->pass_heap_slot != 0 &&
      !st->kind_override;
   cs->sync.heap_reset_only = heap_reset_only;
   cs->sync.kind = heap_reset_only ? 0 : stream_kind(cmd, slot, compute);
   if (!compute &&
       (!st->in_pass || cmd->in_meta || (cs->sync.kind & HK_SYNC_XFER)))
      cs->sync.has_fs = true;
   if (compute && (st->brl_transition_active ||
                   (cs->sync.kind & (HK_SYNC_XFER | HK_SYNC_GFX)) ||
                   slot == &cmd->current_cs.pre_gfx ||
                   slot == &cmd->current_cs.post_gfx)) {
      cs->sync.reads_images = true;
      cs->sync.writes_images = true;
   }
   if (compute && (cs->sync.kind & HK_SYNC_XFER)) {
      if (cmd->sync.xfer_depth && !cmd->sync.brl_transition_active &&
          !cmd->sync.kind_override && cmd->sync.xfer_dst.img_bloom_known)
         cs->sync.xfer_img_bloom |= cmd->sync.xfer_dst.img_bloom;
      else
         cs->sync.xfer_img_bloom = UINT64_MAX;
   }
   /* A transfer render writes its attachments, like any render; the draws
    * it records mark it if they write other memory
    * (hk_m5_note_render_resources). */
   const bool xfer_render = !compute && cs->sync.kind == HK_SYNC_XFER;
   const bool query_only = cs->sync.kind == HK_SYNC_STAMP ||
                           cs->sync.kind == HK_SYNC_QRESET;
   if (!heap_reset_only && !query_only &&
       ((cs->sync.kind != HK_SYNC_GFX && !xfer_render) ||
        slot == &cmd->current_cs.pre_gfx || slot == &cmd->current_cs.post_gfx))
      cs->sync.kind |= HK_SYNC_GFX_MEM;
   /* Attachment stores (clears, resolves) reach memory other resources can
    * read whenever the attachments can alias them (hk_begin_rendering()),
    * whether or not the stream records a draw. */
   if (!compute && cmd->state.gfx.render.m5_attachments_reach_memory)
      cs->sync.kind |= HK_SYNC_GFX_MEM;
   else if (!compute && cmd->state.gfx.render.m5_attachments_alias_image)
      cs->sync.alias_image_render = true;
   if (!compute) {
      cs->sync.att_bloom =
         st->in_pass ? cmd->state.gfx.render.att_bloom : UINT64_MAX;
      cs->sync.att_img_dims =
         st->in_pass ? cmd->state.gfx.render.att_img_dims : HK_IMG_DIM_ALL;
      if (st->in_pass) {
         const struct hk_rendering_state *render = &cmd->state.gfx.render;
         cs->sync.atts_exact = render->sync_atts_exact;
         cs->sync.written_atts = render->sync_written_atts;
         cs->sync.excl_atts = render->sync_excl_atts;
      }
      cs->sync.att_exact =
         st->in_pass && st->pass_fp_exact && st->pass_fp_count > 0 &&
         !(cs->sync.kind & HK_SYNC_GFX_MEM);
      if (!cs->sync.att_exact)
         note_non_exact_gfx_vdm(cmd, cs);
   }
   cs->sync.prev_mem =
      st->last[util_logbase2(HK_SYNC_GFX_MEM)][hk_sync_sq(cs)];

   /* The recorded requirement for this kind of work. A render's vertex half
    * needs only the part whose destination is not fragment-only. */
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   /* Software vertex work is outside an in-pass fragment-only destination.
    * Waiting on the current render here would create a cycle after a kept
    * local barrier. Preserve global requirements, though: internal producers
    * such as attachment decompression must still follow external writes. */
   if (st->brl_transition_active) {
      /* A driver-performed layout transition waits on its own requirement
       * only (brl_sync_transition_prepare()). */
      memcpy(dep, st->brl_transition_dep, sizeof(dep));
   } else if (compute && slot == &cmd->current_cs.pre_gfx) {
      /* Whether this pre-graphics stream waits on fragment-only work, and so
       * on deferred color-attachment-only barriers too. */
      bool pre_frag = false;
      if (cmd->state.g17p_storage_decomp_recording) {
         /* Lazy Gen9 storage-RT decompression runs in pre_gfx before a render
          * pass whose shader accesses a storage image: wait on every prior
          * dependency (including VDM colour stores, earlier split streams of
          * the active pass, and image barriers), clamped strictly before
          * pre_gfx below. */
         req_for_kinds(cmd, HK_SYNC_ALL, dep);
         dep_add_deferred(cmd, dep);
         if (st->in_pass && st->pass_tile_last) {
            const struct hk_sync_dep tile_last = {.cut = st->pass_tile_last};
            dep_max(&dep[hk_sync_sq(st->pass_tile_last)], &tile_last);
         }
         pre_frag = true;
      } else {
         /* The pre-graphics work of a pipeline without software
          * pre-rasterization stages (draw parameter patching, index rewriting,
          * statistics) reads buffers in the draw-indirect and vertex-input
          * stages alone: image barriers (HK_SYNC_GFX_IMG) do not order it.
          * A spilling render pass's pre-graphics decompression accesses the
          * spilled colour attachments themselves, so it must still honour
          * image barriers. */
         bool writes_mem = false;
         const bool non_vs_needs_img =
            hk_pre_raster_non_vs_image_sync(&cmd->state.gfx, &writes_mem);
         const bool pre_gfx_writes_mem =
            writes_mem || cmd->state.gfx.xfb_enabled ||
            (cmd->current_cs.gfx && cmd->current_cs.gfx->sync.vtx_exec);
         cs->sync.depth_only_pre_gfx =
            st->in_pass && !cmd->in_meta && (cs->sync.kind & HK_SYNC_GFX) &&
            !cmd->state.gfx.render.color_att_count &&
            (cmd->state.gfx.render.depth_att.iview ||
             cmd->state.gfx.render.stencil_att.iview) &&
            !pre_gfx_writes_mem;
         cs->sync.robust_index_pre_gfx =
            cmd->state.robust_index_recording &&
            st->in_pass && !cmd->in_meta && (cs->sync.kind & HK_SYNC_GFX);
         cs->sync.indirect_vdm_pre_gfx =
            (cmd->state.indirect_vdm_recording ||
             cmd->state.vdm_truncate_recording ||
             cmd->state.dgc_patch_recording) &&
            st->in_pass && !cmd->in_meta && (cs->sync.kind & HK_SYNC_GFX) &&
            !agx_tilebuffer_spills(&cmd->state.gfx.render.tilebuffer);
         /* A depth-only pass, a pure robust-index repair stream, or a pure GPU
          * indirect-VDM build stream has no color attachment work in pre_gfx.
          * Keep fragment-only dependencies on the render itself so draw
          * preparation can run while the preceding fragment work finishes and
          * fuse with an adjacent preceding compute stream. */
         uint16_t classes = stream_carry(cs);
         if (!agx_tilebuffer_spills(&cmd->state.gfx.render.tilebuffer) &&
             !non_vs_needs_img && !cmd->state.gfx.xfb_enabled) {
            cs->sync.pre_gfx_no_img_sync = true;
            classes &= ~HK_SYNC_GFX_IMG;
         }
         if (cs->sync.robust_index_pre_gfx || cs->sync.indirect_vdm_pre_gfx)
            classes &= ~HK_SYNC_GFX_IMG;
         req_for_kinds_ta(cmd, cs->sync.kind, dep);
         u_foreach_bit(k, classes) {
            const bool merge_pass =
               st->in_pass && BITFIELD_BIT(k) != HK_SYNC_GFX_FRAG;
            for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
               dep_max(&dep[sq], &st->req[k][sq]);
               if (merge_pass)
                  dep_max(&dep[sq], &st->pass_req[k][sq]);
            }
         }
         cs->sync.vtx_indirect = true;
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            dep_max(&dep[sq], &st->req_vtx_indirect[sq]);
            if (st->in_pass)
               dep_max(&dep[sq], &st->pass_req_vtx_indirect[sq]);
         }
         for (unsigned i = 0; i < st->def_buf_barrier_count; ++i) {
            for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
               dep_max(&dep[sq], &st->def_buf_barriers[i].dep[sq]);
         }
         pre_frag = (classes & HK_SYNC_GFX_FRAG) != 0;
         if (pre_frag) {
            barrier_skip_wait(cmd, cs,
                              st->in_pass && !pre_gfx_writes_mem
                                 ? cmd->state.gfx.render.att_bloom
                                 : UINT64_MAX,
                              dep);
         }
         if ((classes & HK_SYNC_GFX_IMG) && st->frag_img_barrier_vtx_max_vdm) {
            const struct hk_sync_dep vdef = {
               .cut = st->frag_img_barrier_vtx_max_vdm};
            dep_max(&dep[HK_SYNC_VDM], &vdef);
         }
         if ((classes & HK_SYNC_GFX_IMG) && st->cdm_ro_img_barrier_vtx_count) {
            struct hk_sync_dep cdm_def;
            cdm_ro_img_dep_for_bloom(cmd, cs, UINT64_MAX,
                                     HK_SYNC_CDM_RO_STAGE_VTX, &cdm_def);
            dep_max(&dep[HK_SYNC_CDM], &cdm_def);
         }
      }
      if (pre_frag) {
         if (st->pass_att_wait) {
            const struct hk_sync_dep att = {.cut = st->pass_att_wait};
            dep_max(&dep[HK_SYNC_VDM], &att);
         } else if (!st->in_pass && st->att_barrier_vdm) {
            const struct hk_sync_dep att = {.cut = st->att_barrier_vdm};
            dep_max(&dep[HK_SYNC_VDM], &att);
         }
         if (st->in_pass && st->att_barrier_vdm &&
             (!st->pass_att_wait ||
              st->att_barrier_vdm->sync.seq > st->pass_att_wait->sync.seq))
            cs->sync.att_barrier_fallback = st->att_barrier_vdm;
         if (st->cdm_ro_img_barrier_exec_count) {
            struct hk_sync_dep cdm_def;
            cdm_ro_img_exec_dep(cmd, cs, &cdm_def);
            dep_max(&dep[HK_SYNC_CDM], &cdm_def);
         }
      }
   } else if (heap_reset_only) {
      /* A pure ring-heap-slot reset depends only on the render using its slot
       * (added below) and earlier users of the same slot (pass_heap_slot). */
      memset(dep, 0, sizeof(dep));
   } else if (post_gfx && cs->sync.kind == HK_SYNC_STAMP &&
              st->oq_single_render_post_gfx) {
      /* Single-render occlusion availability depends only on this render
       * (added below) and prior graphics/query requirements (such as query
       * resets), without stalling behind unrelated compute or transfer
       * barriers. */
      req_for_kinds(cmd, HK_SYNC_GFX, dep);
   } else {
      req_for_kinds(cmd, cs->sync.kind, dep);
      if (compute) {
         if (cs->sync.kind & (HK_SYNC_STAMP | HK_SYNC_QRESET))
            dep_max(&dep[HK_SYNC_VDM], &st->req_cdm_vdm_ta);
         else if (cs->sync.kind & HK_SYNC_COMPUTE)
            dep_max(&cs->sync.dep_cdm_vdm_ta, &st->req_cdm_vdm_ta);
      }
   }
   if (!compute) {
      struct hk_sync_dep ta[HK_SYNC_NUM_SQ];
      if (st->brl_transition_active)
         memcpy(ta, dep, sizeof(ta));
      else
         req_for_kinds_ta(
            cmd,
            hk_sync_render_ta_kind(cs->sync.kind, hk_sync_image_class(cmd)), ta);
      if (cs->sync.kind & HK_SYNC_GFX) {
         barrier_skip_wait(cmd, cs,
                           cs->sync.kind & HK_SYNC_GFX_MEM ? UINT64_MAX
                                                           : cs->sync.att_bloom,
                           dep);
      }
      stream_wait_frag(cs, dep);
      hk_sync_stream_wait(cs, ta);
   } else {
      /* A pre-graphics stream is inserted immediately before its render
       * (seq = gfx->sync.seq - 1) and gfx waits on it. A kept in-pass barrier
       * (or an ordered continuation, hk_cs::m5_ordered) can leave gfx itself
       * (or an in-pass post_gfx stream) in pass_req / internal; waiting on
       * any stream at or after pre_gfx would create a forward wait / VDM<->CDM
       * cycle. Clamp to the latest stream strictly before pre_gfx. */
      if (pre_gfx)
         clamp_dep_before(cmd, cs, dep, true);
      hk_sync_stream_wait(cs, dep);
   }

   if (st->internal_active) {
      if (pre_gfx) {
         struct hk_sync_dep idep[HK_SYNC_NUM_SQ];
         memcpy(idep, st->internal, sizeof(idep));
         clamp_dep_before(cmd, cs, idep, true);
         hk_sync_stream_wait(cs, idep);
      } else {
         hk_sync_stream_wait(cs, st->internal);
      }
   }

   if (!compute) {
      /* Counter initialization/resumption can open the pre-graphics stream
       * before the draw creates its render stream. It is still a producer
       * for this render, just like a pre-graphics stream created afterwards. */
      if (cmd->current_cs.pre_gfx) {
         const struct hk_sync_dep pre[HK_SYNC_NUM_SQ] = {
            {0}, {.cut = cmd->current_cs.pre_gfx}};
         hk_sync_stream_wait(cs, pre);
      }
      /* Tile hazard: the pass instance shares a partly covered tile with an
       * earlier render that nothing else orders it after. Both halves wait:
       * a vertex half started ahead of the earlier render corrupts the
       * shared tile (seen with M5 staged renders); tiling can reach the
       * attachments before the fragment half starts, for example through a
       * partial render when the tiler heap fills. */
      if (st->in_pass) {
         struct hk_sync_dep tile[HK_SYNC_NUM_SQ] = {0};
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
            tile[sq].cut = st->pass_tile_wait[sq];
         hk_sync_stream_wait(cs, tile);

         /* Except where the instance shares only whole tiles with an earlier
          * render or compute fill whose fragment prior stays ordered across
          * partial renders, and tiling never accesses attachment tiles
          * (hk_sync_queue::load_hazard_frag for VDM,
          * hk_sync_queue::load_hazard_frag_cdm for CDM). */
         struct hk_sync_dep load[HK_SYNC_NUM_SQ] = {0};
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
            load[sq].cut = st->pass_tile_wait_frag[sq];
         stream_wait_frag(cs, load);

         if (st->att_barrier_vdm && st->att_barrier_vdm != cs &&
             (cmd->state.gfx.render.m5_attachments_reach_memory || cmd->in_meta)) {
            /* Attachments aliasing buffer memory may overwrite buffers read by
             * earlier renders' vertex or fragment stages, and meta draws may
             * sample images through internal descriptors: take full wait. */
            att_barrier_stream_wait(cmd, cs, st->att_barrier_vdm);
         } else {
            if (st->pass_att_wait)
               att_barrier_stream_wait(cmd, cs, st->pass_att_wait);
            if (st->att_barrier_vdm && st->att_barrier_vdm != cs &&
                (!st->pass_att_wait ||
                 st->att_barrier_vdm->sync.seq > st->pass_att_wait->sync.seq))
               cs->sync.att_barrier_fallback = st->att_barrier_vdm;
         }
      } else if (st->att_barrier_vdm && st->att_barrier_vdm != cs) {
         att_barrier_stream_wait(cmd, cs, st->att_barrier_vdm);
      }
      if (st->cdm_ro_img_barrier_count) {
         cs->sync.cdm_ro_fallback.cut = hk_sync_later(
            st->cdm_ro_img_barrier_max_cdm,
            st->cdm_ro_img_barrier_exec_max_cdm);
         if (cs->sync.cdm_ro_fallback.cut &&
             !hk_sync_before(cs->sync.cdm_ro_fallback.cut, cs))
            cs->sync.cdm_ro_fallback.cut = hk_sync_latest_before(cmd, HK_SYNC_CDM, cs);
         cs->sync.cdm_ro_fallback.prior =
            st->cdm_ro_img_barrier_prior | st->cdm_ro_img_barrier_exec_prior;
      }
      if (st->cdm_ro_img_barrier_frag_count && (!st->in_pass || cmd->in_meta)) {
         struct hk_sync_dep cdm_def;
         cdm_ro_img_dep_for_bloom(cmd, cs, UINT64_MAX,
                                  HK_SYNC_CDM_RO_STAGE_FRAG, &cdm_def);
         if (cdm_def.cut || cdm_def.prior) {
            const struct hk_sync_dep cdep[HK_SYNC_NUM_SQ] = {{0}, cdm_def};
            stream_wait_frag(cs, cdep);
         }
      }
      if (st->cdm_ro_img_barrier_exec_count) {
         const bool full_exec =
            !st->in_pass || cmd->in_meta ||
            (cs->sync.kind & HK_SYNC_GFX_MEM) || cs->sync.alias_image_render ||
            cs->sync.att_bloom == UINT64_MAX ||
            (st->in_pass && !st->pass_fp_exact && st->pass_fp_count > 0);
         struct hk_sync_dep cdm_exec = {0};
         if (full_exec) {
            cdm_ro_img_exec_dep(cmd, cs, &cdm_exec);
         } else {
            uint64_t war_att_bloom = 0;
            uint64_t any_war_att_bloom = 0;
            if (st->pass_fp_count == 0) {
               war_att_bloom = cs->sync.att_bloom;
               any_war_att_bloom = cs->sync.att_bloom;
            } else {
               for (unsigned i = 0; i < st->pass_fp_count; ++i) {
                  const struct hk_sync_footprint *fp = &st->pass_fp[i];
                  if (!fp->va_exact) {
                     war_att_bloom = UINT64_MAX;
                     any_war_att_bloom = UINT64_MAX;
                     continue;
                  }
                  const uint64_t fb = hk_sync_image_bloom(fp->va_start);
                  if (fp->shader_read_layout ||
                      (st->cdm_att_transition_cdm &&
                       (fb & st->cdm_att_transition_bloom))) {
                     any_war_att_bloom |= fb;
                     if (fp->war_eligible)
                        war_att_bloom |= fb;
                  }
               }
            }
            for (unsigned i = 0; i < st->cdm_ro_img_barrier_count; ++i) {
               const struct hk_sync_cdm_ro_img_barrier *e =
                  &st->cdm_ro_img_barriers[i];
               if (!e->has_gfx_exec)
                  continue;
               const uint64_t check_war =
                  e->war_bloom == UINT64_MAX ? any_war_att_bloom : war_att_bloom;
               if ((cs->sync.att_bloom & e->img_bloom) ||
                   (check_war & e->war_bloom)) {
                  if (e->cdm_cut && hk_sync_before(e->cdm_cut, cs))
                     cdm_exec.cut = hk_sync_later(cdm_exec.cut, e->cdm_cut);
                  cdm_exec.prior |= e->cdm_prior;
               } else if (cs->sync.att_bloom != 0) {
                  cdm_exec.prior |= e->cdm_prior;
               }
            }
         }
         if (cdm_exec.cut || cdm_exec.prior) {
            const struct hk_sync_dep cdep[HK_SYNC_NUM_SQ] = {{0}, cdm_exec};
            stream_wait_frag(cs, cdep);
         }
      }
      if (st->in_pass && st->pass_pre_gfx_wait) {
         const struct hk_sync_dep pre[HK_SYNC_NUM_SQ] = {
            {0}, {.cut = st->pass_pre_gfx_wait}};
         hk_sync_stream_wait(cs, pre);
      }
      if (st->in_pass && (st->pass_tile_last || st->resume_pending)) {
         struct hk_sync_dep cont[HK_SYNC_NUM_SQ] = {0};
         if (st->pass_tile_last) {
            cont[hk_sync_sq(st->pass_tile_last)].cut = st->pass_tile_last;
            /* Pass records consult only the last stream for shader reads.
             * Carry reads made before a split through each continuation.
             */
            if (st->pass_tile_last->type == HK_CS_VDM)
               cs->sync.read_img_bloom |= st->pass_tile_last->sync.read_img_bloom;
         }
         /* An empty suspended instance may have been replaced by compute
          * clears (hk_optimize_empty_vdm()), so graphics work on either
          * subqueue can be a producer of what this instance continues. */
         if (st->resume_pending) {
            cont[HK_SYNC_VDM].prior = hk_sync_first_scope(HK_SYNC_GFX);
            cont[HK_SYNC_CDM].prior = hk_sync_first_scope(HK_SYNC_GFX);
         }
         hk_sync_stream_wait(cs, cont);
         st->resume_pending = false;
      }
      if (st->in_pass) {
         if (!st->pass_vdm)
            st->pass_vdm = cs;
         if (!st->pass_tile_first)
            st->pass_tile_first = cs;
         st->pass_tile_last = cs;
      }

      /* The open compute stream sits before this render. It stays open
       * across the pass unless the render waits on it: then later compute
       * must not extend what the render waits for. For an M5 FS2CS batch
       * followed by an empty primary render pass, defer closing until
       * hk_sync_first_render_stream() (or the first real VDM draw / EndGraphics)
       * so consecutive FS2CS passes can coalesce into the open CDM stream. */
      if (slot == &cmd->current_cs.gfx && cmd->current_cs.cs &&
          cs->sync.dep[HK_SYNC_CDM].cut == cmd->current_cs.cs) {
         const bool defer_fs2cs =
            dev && hk_fs2cs_supported_chip(dev->dev.chip) &&
            hk_fs2cs_cs_coalesceable(cmd->current_cs.cs) && st->in_pass &&
            st->pass_vdm == cs && cs->stats.cmds == 0 &&
            cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && !cmd->in_meta;
         if (!defer_fs2cs)
            hk_cmd_buffer_end_compute(cmd);
      }
   } else if (pre_gfx) {
      /* The render consumes what its pre-graphics stream produces. */
      const struct hk_sync_dep pre[HK_SYNC_NUM_SQ] = {{0}, {.cut = cs}};
      hk_sync_stream_wait(gfx, pre);
   } else if (post_gfx) {
      /* Query availability and heap release after the render finishes. The
       * render may already have ended, so name the latest one. */
      const struct hk_sync_dep post[HK_SYNC_NUM_SQ] = {
         {.cut = gfx ? gfx : st->last_any[HK_SYNC_VDM]}, {0}};
      hk_sync_stream_wait(cs, post);
   }

   /* The geometry heap is one device-wide bump allocator (hk_cmd_draw.c,
    * hk_heap): a pass that uses it must not overlap any earlier stream.
    * With multi-slot heap rings (pass_heap_slot > 0), only wait on the
    * previous pass that used the same slot. */
   if (st->heap_pass && (!compute || pre_gfx || post_gfx))
      hk_sync_stream_wait_all(cmd, cs);
   if (st->pass_heap_slot && (!compute || pre_gfx || post_gfx)) {
      const uint8_t slot = st->pass_heap_slot - 1;
      cs->sync.heap_slot = st->pass_heap_slot;
      struct hk_sync_dep hdep[HK_SYNC_NUM_SQ] = {
         {.cut = st->last_heap_slot[slot][HK_SYNC_VDM]},
         {.cut = st->last_heap_slot[slot][HK_SYNC_CDM]},
      };
      hk_sync_stream_wait(cs, hdep);
      const unsigned sq = hk_sync_sq(cs);
      st->pass_heap_last[sq] = hk_sync_later(st->pass_heap_last[sq], cs);
   }

   if (!heap_reset_only)
      note_last(cmd, cs);
   if (st->brl_transition_active) {
      cs->sync.brl_transition = true;
      cs->sync.brl_carry = st->brl_transition_carry;
      const unsigned sq = hk_sync_sq(cs);
      st->brl_transition_last[sq] =
         hk_sync_later(st->brl_transition_last[sq], cs);
   }

   if (slot == &cmd->current_cs.cs)
      st->cs_check_pending = false;
   else if (!compute && cmd->current_cs.cs &&
            (cs->sync.dep[HK_SYNC_CDM].cut == cmd->current_cs.cs ||
             cs->sync.dep_ta[HK_SYNC_CDM].cut == cmd->current_cs.cs))
      st->cs_check_pending = true;

   /* A top-of-pipe timestamp waiting for a command to ride on. An ordered
    * start stamp latches after the command's barriers, which then include the
    * resets of timestamp queries; an unordered one is checked against them at
    * submission (hk_queue.c). */
   if (st->pending_start_ts.handle) {
      cs->timestamp.start = st->pending_start_ts;
      note_timestamp_on_stream(cmd, cs);
      cs->unordered_start_ts = st->pending_start_ts_unordered;
      if (cs->unordered_start_ts) {
         st->has_unordered_start_ts = true;
      } else {
         struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
         qreset_dep(cmd, cs, dep);
         hk_sync_stream_wait(cs, dep);
      }
      st->pending_start_ts = (struct agx_timestamp_req){0};
      st->pending_start_ts_unordered = false;
   }

   /* The command buffer's leading timestamp rides on a first render stream's
    * vertex end stamp (hk_sync_write_timestamp()), which waits for the
    * stamp's first scope. A compute stream has no separate start-side end
    * stamp, so hk_cmd_buffer_get_cs_general() flushes lead_ts into a
    * preceding timestamp-only carrier before creating one. Nothing was
    * recorded between the stamp and this stream, so the scope names the same
    * earlier work it did then. */
   if (st->lead_ts.handle) {
      assert(cs->type == HK_CS_VDM);
      assert(!cs->timestamp.vtx_end.handle);
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cmd, st->lead_scope, cs, dep);
      cs->timestamp.vtx_end = st->lead_ts;
      st->lead_ts = (struct agx_timestamp_req){0};
      if (defer_lead_ts) {
         /* Keep FRAG ordered after lead_ts now; defer the vertex-half wait
          * until the render closes (hk_sync_resolve_lead_ts()). */
         stream_wait_frag(cs, dep);
         st->lead_ts_vdm = cs;
         memcpy(st->lead_ts_dep, dep, sizeof(st->lead_ts_dep));
      } else {
         hk_sync_stream_wait(cs, dep);
      }
      /* Later stamps recorded before this stream are copies of it. */
      if (st->stamp_copy_count) {
         st->stamp_copy_after[HK_SYNC_VDM] =
            hk_sync_later(st->stamp_copy_after[HK_SYNC_VDM], cs);
      }
   }

   /* Render-start USC cache invalidate elision on single-die AGX3B/AGX3C chips
    * admitted by agx_chip_vdm_usc_inval_elide() (G15G, G15S, G15C, G16G, G17P,
    * G17G, G17S, G17C):
    *
    * When an earlier plain-graphics clean render in this same command buffer
    * already ran a render-start USC cache invalidate (st->usc_inval_vdm), no
    * compute stream, HK_SYNC_GFX_MEM write, host-source barrier, or event
    * intervened, this render is ordered after that anchor on VDM, and the
    * anchor's TA/fragment coverage covers cs's waits, the USC cache holds no
    * stale data from recycled or externally modified memory and bit 3 of the
    * initial VDM barrier word can be cleared in place.
    *
    * TA-order and OOM partial-render soundness on AGX3B (G15G/S/C, G16G, G17P)
    * without load_hazard_frag (DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS /
    * fragment_busy == false, e.g. G15G/S/C / G16G / T6041 26B123 / T6040 25G83):
    * 1. TA ordering: G15/G16/G17 kernels advertising
    *    DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2 on AGX3B always preserve
    *    tiling-prefix order across physical render pairs via
    *    tiling_prefix(wait_through[0]) (and refuse direct staged renders when
    *    a sibling pair holds prefix work), independently of fragment_busy.
    *    When cs->sync.dep[HK_SYNC_VDM].cut covers the anchor R1, wait_through[0]
    *    covers R1: non-split renders wait on R1's 3D completion in
    *    tiling_barriers; FRAGMENT_BARRIERS and STAGE_PREFIXES renders order
    *    cs's TA after R1's TA via the same-pair TA ring parent or cross-pair
    *    tiling_barriers (or R1 is already retired). Thus R1's render-start
    *    USC invalidate always executes strictly before cs's TA starts.
    *    M5 chips retain the load_hazard_frag check as a minimum-kernel floor
    *    for older M5 kernels that advertised RENDER_STAGE_PREFIXES_V2 before
    *    sibling-pair guards.
    * 2. OOM partial renders: without fragment_busy / ordered_partial, an OOM
    *    partial 3D pass on an earlier render (or on cs itself overlapping R1's
    *    final 3D) cannot dirty USC cache lines read by cs's vertex or fragment
    *    shaders: R1 and every intervening non-HK_SYNC_GFX_MEM render have no
    *    external shader writes, no XFB, and no linear/sparse/memory-reaching
    *    attachments (and submit-time alias_mem_stale restores bit 3), so
    *    their partial and final 3D passes write only optimal-tiling,
    *    non-memory-reaching image attachments via fixed-function PBE/ZLS tile
    *    stores rather than USC memory stores. Clean cs additionally requires
    *    plain_gfx && !HK_SYNC_GFX_MEM && !brl_transition && !vtx_images (with
    *    retroactive restore on vtx_images, pre_gfx, and memory writes), so cs's
    *    shaders sample/load attachments only through the texture cache or ZLS,
    *    never the USC cache. Tile-sharing renders when !load_hazard_frag also
    *    raise dep_ta[VDM], ordering both halves.
    *
    * Restricting anchors and elision to plain HK_SYNC_GFX non-BRL renders
    * guarantees identical submit-time TA carry kinds; pure attachment-only
    * XFER/BRL renders keep their own invalidate without disturbing an existing
    * plain-GFX anchor. */
   if (!compute) {
      usc_inval_update_coverage(cs);
      const bool non_sim =
         !(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
      const bool plain_gfx =
         cs->sync.kind == HK_SYNC_GFX && !cs->sync.brl_transition;
      const bool clean_render =
         plain_gfx && cs->agx3_vdm_barrier_ptr && non_sim &&
         !cmd->state.uses_events && !cmd->current_cs.pre_gfx &&
         !(cs->sync.kind & HK_SYNC_GFX_MEM) && !cs->sync.vtx_images &&
         !cs->sync.vtx_indirect && !hk_sync_stream_vtx_gates(&cs->sync);
      /* To become an anchor after an earlier GFX_MEM render, this render's
       * VDM/TA start (where its USC invalidate executes) must transitively
       * wait for that memory writer's 3D completion (via dep_ta[VDM]). */
      struct hk_cs *v_ta = cs->sync.dep_ta[HK_SYNC_VDM].cut;
      const bool anchor_covers_prev_mem =
         !cs->sync.prev_mem ||
         (v_ta && v_ta->sync.frag_vdm_mem_covered &&
          v_ta->sync.frag_vdm_mem_covered->sync.seq >=
             cs->sync.prev_mem->sync.seq);
      const bool kernel_ta_ordered =
         dev &&
         (dev->dev.params.features &
          DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2) &&
         (agx_chip_native_agx3(dev->dev.chip) || dev->load_hazard_frag);
      const bool can_elide =
         clean_render && dev &&
         agx_chip_vdm_usc_inval_elide(dev->dev.chip) &&
         kernel_ta_ordered &&
         st->usc_inval_vdm && cs->sync.dep[HK_SYNC_VDM].cut &&
         cs->sync.dep[HK_SYNC_VDM].cut->sync.seq >=
            st->usc_inval_vdm->sync.seq &&
         usc_inval_waits_covered(cs, st->usc_inval_vdm);
      if (can_elide) {
         uint32_t word;
         memcpy(&word, cs->agx3_vdm_barrier_ptr, sizeof(word));
         word &= ~AGX_VDM_BARRIER_CORE_USC_INVAL;
         memcpy(cs->agx3_vdm_barrier_ptr, &word, sizeof(word));
         cs->sync.usc_inval_elided = true;
         cs->sync.usc_inval_anchor = st->usc_inval_vdm;
         st->has_usc_inval_elided = true;
      } else if (clean_render && anchor_covers_prev_mem) {
         if (!st->usc_inval_vdm ||
             !usc_anchor_strictly_better_coverage(st->usc_inval_vdm, cs))
            st->usc_inval_vdm = cs;
      } else if (plain_gfx || (cs->sync.kind & HK_SYNC_GFX_MEM)) {
         st->usc_inval_vdm = NULL;
      }
   } else {
      st->usc_inval_vdm = NULL;
      if (pre_gfx && gfx) {
         hk_sync_restore_usc_inval(cmd, gfx);
         usc_inval_update_coverage(gfx);
      }
   }
}

/* Whether the compute stream cs already waits for every earlier compute stream
 * matching kinds: for the latest one before it, which covers the rest as a
 * prefix. When kinds is HK_SYNC_STREAM_KINDS, every earlier compute stream
 * counts; application requirements (HK_SYNC_ALL) ignore pure query-memory
 * streams (HK_SYNC_STAMP, HK_SYNC_QRESET), which no application dependency
 * names. */
static bool
cdm_waits_for_prefix(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     uint16_t kinds)
{
   const struct hk_cs *prev =
      kinds == HK_SYNC_STREAM_KINDS ? previous_on_sq(cmd, cs)
                                    : previous_on_sq_kinds(cmd, cs, kinds);
   const struct hk_cs *cut = cs->sync.dep[HK_SYNC_CDM].cut;
   return !prev || (cut && cut != cs && cut->sync.seq >= prev->sync.seq);
}

/* Whether work recorded into the open compute stream cs meets the requirement
 * dep: every stream dep names must precede cs. A cut at cs itself names the
 * earlier compute streams of prefix_kinds as well as the work inside cs. The
 * stream orders only its own work, and the kernel may run earlier compute
 * streams of the queue on other firmware channels
 * (DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL), so that cut is met only if cs
 * already waits for those streams. */
static bool
cs_meets(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
         const struct hk_sync_dep dep[HK_SYNC_NUM_SQ], uint16_t prefix_kinds)
{
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (dep[sq].cut && dep[sq].cut->sync.seq > cs->sync.seq)
         return false;
   }

   return dep[HK_SYNC_CDM].cut != cs ||
          cdm_waits_for_prefix(cmd, cs, prefix_kinds);
}

/* Whether the open general compute stream may receive work of the given
 * kinds (cs_meets()). Recorded requirements (cmd->sync.req) come from
 * application dependencies and never name pure query-memory streams
 * (HK_SYNC_STAMP, HK_SYNC_QRESET), so application work only needs the open
 * stream to cover earlier HK_SYNC_ALL compute streams. */
static bool
cs_reusable(struct hk_cmd_buffer *cmd, struct hk_cs *cs, uint16_t kinds)
{
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   req_for_kinds(cmd, kinds, dep);
   if ((kinds & (HK_SYNC_COMPUTE | HK_SYNC_STAMP | HK_SYNC_QRESET)) &&
       cmd->sync.req_cdm_vdm_ta.cut &&
       cmd->sync.req_cdm_vdm_ta.cut->sync.seq > cs->sync.seq)
      return false;
   const uint16_t prefix_kinds =
      (kinds & (HK_SYNC_STAMP | HK_SYNC_QRESET)) ? HK_SYNC_STREAM_KINDS
                                                 : HK_SYNC_ALL;
   return cs_meets(cmd, cs, dep, prefix_kinds);
}

/* Whether the compute stream cs already waits for the render r: directly,
 * or through the compute prefix it waits on, each stream of which completes
 * only after the renders it waits on. */
static bool
cdm_waits_for_render(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                     const struct hk_cs *r)
{
   const struct hk_cs *v = cs->sync.dep[HK_SYNC_VDM].cut;
   if (v && v->sync.seq >= r->sync.seq)
      return true;

   const struct hk_cs *prefix = cs->sync.dep[HK_SYNC_CDM].cut;
   if (!prefix || prefix == cs)
      return false;

   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (it->type != HK_CS_CDM || it == cs ||
          it->sync.seq > prefix->sync.seq)
         continue;
      v = it->sync.dep[HK_SYNC_VDM].cut;
      if (v && v->sync.seq >= r->sync.seq)
         return true;
   }
   return false;
}

static bool
cdm_waits_for_render_ta(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                        const struct hk_cs *r)
{
   const struct hk_cs *v = hk_sync_later(cs->sync.dep[HK_SYNC_VDM].cut,
                                         cs->sync.dep_cdm_vdm_ta.cut);
   if (v && v->sync.seq >= r->sync.seq)
      return true;

   const struct hk_cs *prefix = cs->sync.dep[HK_SYNC_CDM].cut;
   if (!prefix || prefix == cs)
      return false;

   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (it->type != HK_CS_CDM || it == cs ||
          it->sync.seq > prefix->sync.seq)
         continue;
      v = hk_sync_later(it->sync.dep[HK_SYNC_VDM].cut,
                        it->sync.dep_cdm_vdm_ta.cut);
      if (v && v->sync.seq >= r->sync.seq)
         return true;
   }
   return false;
}

/* Whether the compute stream cs already waits for all prior-submission render
 * kinds in prior_mask: directly, or through the compute prefix it waits on.
 * The stages the dependency chains from name no other render to wait for. The
 * stream takes the whole requirement over, so its chains are kept. */
static bool
cdm_waits_for_render_prior(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                           uint16_t prior_mask)
{
   prior_mask &= ~HK_SYNC_CHAIN_STAGES;
   uint16_t covered = hk_sync_prior_cover(cs->sync.dep[HK_SYNC_VDM].prior);
   if (!(prior_mask & ~covered))
      return true;

   const struct hk_cs *prefix = cs->sync.dep[HK_SYNC_CDM].cut;
   if (!prefix || prefix == cs)
      return false;

   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (it->type != HK_CS_CDM || it == cs ||
          it->sync.seq > prefix->sync.seq)
         continue;
      covered |= hk_sync_prior_cover(it->sync.dep[HK_SYNC_VDM].prior);
      if (!(prior_mask & ~covered))
         return true;
   }
   return false;
}

static bool
cdm_waits_for_render_ta_prior(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                              uint16_t prior_mask)
{
   prior_mask &= ~HK_SYNC_CHAIN_STAGES;
   uint16_t covered = hk_sync_prior_cover(cs->sync.dep[HK_SYNC_VDM].prior |
                                          cs->sync.dep_cdm_vdm_ta.prior);
   if (!(prior_mask & ~covered))
      return true;

   const struct hk_cs *prefix = cs->sync.dep[HK_SYNC_CDM].cut;
   if (!prefix || prefix == cs)
      return false;

   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (it->type != HK_CS_CDM || it == cs ||
          it->sync.seq > prefix->sync.seq)
         continue;
      covered |= hk_sync_prior_cover(it->sync.dep[HK_SYNC_VDM].prior |
                                     it->sync.dep_cdm_vdm_ta.prior);
      if (!(prior_mask & ~covered))
         return true;
   }
   return false;
}

static bool
cdm_overlap_split_enabled(struct hk_cmd_buffer *cmd)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   return dev && (agx_chip_is_agx3_single_die(dev->dev.chip) ||
                  (dev->dev.aurora_v2 != NULL &&
                   agx_chip_command_stream_generation(dev->dev.chip) ==
                      AGX_CS_GENERATION_AGX2));
}

static bool
cdm_ta_split_enabled(struct hk_cmd_buffer *cmd)
{
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   return dev &&
          (dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_TA_BARRIERS) &&
          !(dev->dev.params.features &
            DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES);
}

/* Whether a requirement on the render subqueue would make the work a compute
 * stream already holds wait for a render it does not wait for yet. A
 * requirement recorded after that work (a barrier between two dispatches) has
 * none of it in its second scope, so the work keeps the requirements it was
 * recorded under and only later work takes the new one. */
static bool
cdm_raise_delays_work(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                      const struct hk_sync_dep *vdm, bool next_waits_on_cs)
{
   if (!cs->stats.cmds || !cdm_overlap_split_enabled(cmd))
      return false;

   const bool ta_split = cdm_ta_split_enabled(cmd);
   if (vdm->cut &&
       !(ta_split ? cdm_waits_for_render(cmd, cs, vdm->cut)
                  : cdm_waits_for_render_ta(cmd, cs, vdm->cut)))
      return true;
   /* A speculative prior-submission render wait (vdm->prior with no local
    * render in this CB) arises on every ALL_COMMANDS -> ALL_COMMANDS compute
    * barrier. Only split on vdm->prior when the incoming compute does not
    * already depend on cs (e.g. an explicit GFX -> COMPUTE barrier), so pure
    * compute chains using ALL_COMMANDS keep stream coalescing and CDM packing. */
   if (!next_waits_on_cs && vdm->prior &&
       !(ta_split ? cdm_waits_for_render_prior(cmd, cs, vdm->prior)
                  : cdm_waits_for_render_ta_prior(cmd, cs, vdm->prior)))
      return true;
   return false;
}

static bool
cdm_ta_raise_delays_work(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                         const struct hk_sync_dep *vdm_ta,
                         bool next_waits_on_cs)
{
   if (!cs->stats.cmds || !cdm_overlap_split_enabled(cmd))
      return false;

   if (vdm_ta->cut && !cdm_waits_for_render_ta(cmd, cs, vdm_ta->cut))
      return true;
   if (!next_waits_on_cs && vdm_ta->prior &&
       !cdm_waits_for_render_ta_prior(cmd, cs, vdm_ta->prior))
      return true;
   return false;
}

/* Whether a render stream or pending graphics requirement waits specifically
 * on cs: appending or merging independent post-barrier compute work into cs
 * would force that graphics work to wait on the later compute too.
 *
 * When no render stream in this command buffer waits on cs yet and the next
 * compute work itself already depends on cs (e.g. an ALL_COMMANDS ->
 * ALL_COMMANDS barrier inside a pure compute chain), keep it in cs so we do
 * not shatter compute stream coalescing and multi-CB CDM packing. */
static bool
cdm_waited_by_render(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                     bool next_waits_on_cs)
{
   if (!cs->stats.cmds || !cdm_overlap_split_enabled(cmd))
      return false;

   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (it->type != HK_CS_VDM)
         continue;
      if (it->sync.dep[HK_SYNC_CDM].cut == cs ||
          it->sync.dep_ta[HK_SYNC_CDM].cut == cs)
         return true;
   }

   if (next_waits_on_cs)
      return false;

   /* Batched buffer-to-image uploads with per-texture TRANSFER -> non-TRANSFER
    * visibility barriers stay in one CDM stream so their deferred visibility
    * flush coalesces instead of splitting and flushing on every texture. Any
    * already-recorded render waiting on cs was caught by the VDM loop above,
    * and any non-upload compute work still splits normally. */
   if (cs->pending_xfer_visibility_flush &&
       cmd->state.xfer_upload_recording && !cmd->sync.in_pass)
      return false;

   const uint16_t gfx_kinds =
      HK_SYNC_GFX | HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG | HK_SYNC_GFX_VTX_MEM |
      HK_SYNC_GFX_VTX_VB | HK_SYNC_GFX_VTX_UBO;
   u_foreach_bit(k, gfx_kinds) {
      if (cmd->sync.req[k][HK_SYNC_CDM].cut == cs ||
          (cmd->sync.in_pass && cmd->sync.pass_req[k][HK_SYNC_CDM].cut == cs))
         return true;
   }
   if (cmd->sync.req_vtx_indirect[HK_SYNC_CDM].cut == cs ||
       (cmd->sync.in_pass &&
        cmd->sync.pass_req_vtx_indirect[HK_SYNC_CDM].cut == cs))
      return true;
   for (unsigned i = 0; i < cmd->sync.def_buf_barrier_count; ++i) {
      if (cmd->sync.def_buf_barriers[i].dep[HK_SYNC_CDM].cut == cs)
         return true;
   }
   for (unsigned i = 0; i < cmd->sync.cdm_ro_img_barrier_count; ++i) {
      if (cmd->sync.cdm_ro_img_barriers[i].cdm_cut == cs)
         return true;
   }
   return false;
}

bool
hk_sync_merge_delays(struct hk_cmd_buffer *cmd, const struct hk_cs *into,
                     const struct hk_cs *from)
{
   const bool from_waits_on_into = from->sync.dep[HK_SYNC_CDM].cut == into;
   /* A pre-graphics stream belongs to the render that follows it (which
    * already waits on `from`). Even when `from` stripped a fragment/image
    * dependency on `into`, skip only the pending-req tail check in
    * cdm_waited_by_render() so `into` + `from` can fuse; any render stream in
    * this command buffer waiting on `into` without waiting on `from` is still
    * caught by the VDM loops. */
   const bool from_is_pre_gfx = from->sync.pre_seq != 0;
   if (cdm_raise_delays_work(cmd, into, &from->sync.dep[HK_SYNC_VDM],
                             from_waits_on_into) ||
       cdm_ta_raise_delays_work(cmd, into, &from->sync.dep_cdm_vdm_ta,
                                from_waits_on_into) ||
       cdm_waited_by_render(cmd, into, from_waits_on_into || from_is_pre_gfx))
      return true;

   /* If a later render waits on `into` (and not on `from`, which follows it),
    * merging `from` into `into` would make that render wait for `from` too,
    * serializing independent compute work such as an AS build ahead of a
    * G-buffer pass. */
   if (from->stats.cmds) {
      list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
         if (it->type != HK_CS_VDM || it->sync.seq <= from->sync.seq)
            continue;
         if (it->sync.dep[HK_SYNC_CDM].cut == into ||
             it->sync.dep_ta[HK_SYNC_CDM].cut == into)
            return true;
      }
   }
   return false;
}

void
hk_sync_check_cs(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.cs;
   /* A transition's stream carries its own requirement alone. */
   if (!cs || cmd->sync.pin_cs || cmd->sync.brl_transition_active)
      return;

   const uint16_t kinds = stream_kind(cmd, &cmd->current_cs.cs, true);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (dev && hk_fs2cs_supported_chip(dev->dev.chip) && (cs->sync.kind & HK_SYNC_GFX) &&
       (!(kinds & (HK_SYNC_GFX | HK_SYNC_COMPUTE)) ||
        (kinds & ~(HK_SYNC_GFX | HK_SYNC_GFX_MEM | HK_SYNC_COMPUTE |
                   HK_SYNC_GFX_INDIRECT)) ||
        cmd->state.as_build_recording)) {
      hk_cmd_buffer_end_compute(cmd);
      return;
   }

   if (!cs_reusable(cmd, cs, kinds)) {
      hk_cmd_buffer_end_compute(cmd);
      return;
   }

   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   req_for_kinds(cmd, kinds, dep);
   const bool stamp_or_qreset = (kinds & (HK_SYNC_STAMP | HK_SYNC_QRESET)) != 0;
   if (stamp_or_qreset)
      dep_max(&dep[HK_SYNC_VDM], &cmd->sync.req_cdm_vdm_ta);

   /* The new work goes into a stream of its own, created under the whole
    * requirement; a first scope that names compute work orders it after
    * this stream through last[]. Likewise, if a graphics barrier or render
    * stream already waits on this stream, keep independent post-barrier
    * compute separate so graphics can overlap it. */
   const bool next_waits_on_cs = dep[HK_SYNC_CDM].cut == cs;
   if (cdm_raise_delays_work(cmd, cs, &dep[HK_SYNC_VDM], next_waits_on_cs) ||
       (!stamp_or_qreset && (kinds & HK_SYNC_COMPUTE) &&
        cdm_ta_raise_delays_work(cmd, cs, &cmd->sync.req_cdm_vdm_ta,
                                 next_waits_on_cs)) ||
       cdm_waited_by_render(cmd, cs, next_waits_on_cs)) {
      hk_cmd_buffer_end_compute(cmd);
      return;
   }

   /* The stream absorbs the requirement of the work it now carries. */
   hk_sync_stream_wait(cs, dep);
   if (!stamp_or_qreset && (kinds & HK_SYNC_COMPUTE))
      dep_max(&cs->sync.dep_cdm_vdm_ta, &cmd->sync.req_cdm_vdm_ta);
   cs->sync.kind |= kinds;
   if (kinds & HK_SYNC_GFX)
      cs->fs2cs_flushed = false;
   if (cs->sync.kind != HK_SYNC_GFX)
      cs->sync.kind |= HK_SYNC_GFX_MEM;
   note_last(cmd, cs);

   if (hk_ts_carrier_supported(hk_cmd_buffer_device(cmd)->dev.chip) &&
       cmd->sync.pending_start_ts.handle && !cs->timestamp.start.handle &&
       !cs->timestamp.end.handle) {
      cs->timestamp.start = cmd->sync.pending_start_ts;
      cs->unordered_start_ts = cmd->sync.pending_start_ts_unordered;
      if (cs->unordered_start_ts)
         cmd->sync.has_unordered_start_ts = true;
      cmd->sync.pending_start_ts = (struct agx_timestamp_req){0};
      cmd->sync.pending_start_ts_unordered = false;
   }
}

struct hk_cs *
hk_sync_get_cs_after(struct hk_cmd_buffer *cmd,
                     const struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   struct hk_cs *cs = cmd->current_cs.cs;

   /* The stream must satisfy the caller's requirement and the recorded one
    * for the kind of work about to be recorded, so that the work itself
    * finds the stream reusable. */
   struct hk_sync_dep full[HK_SYNC_NUM_SQ];
   const uint16_t kinds = stream_kind(cmd, &cmd->current_cs.cs, true);
   req_for_kinds(cmd, kinds, full);
   if (kinds & (HK_SYNC_STAMP | HK_SYNC_QRESET))
      dep_max(&full[HK_SYNC_VDM], &cmd->sync.req_cdm_vdm_ta);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      dep_max(&full[sq], &dep[sq]);

   if (cs && !cmd->sync.pin_cs &&
       (!cs_meets(cmd, cs, full, HK_SYNC_STREAM_KINDS) ||
        ((kinds & HK_SYNC_COMPUTE) && cmd->sync.req_cdm_vdm_ta.cut &&
         cmd->sync.req_cdm_vdm_ta.cut->sync.seq > cs->sync.seq)))
      hk_cmd_buffer_end_compute(cmd);

   cs = hk_cmd_buffer_get_cs(cmd, true);
   if (cs) {
      /* A pinned stream stays open: it waits for the streams before it. */
      if (full[HK_SYNC_CDM].cut == cs &&
          !cdm_waits_for_prefix(cmd, cs, HK_SYNC_STREAM_KINDS))
         full[HK_SYNC_CDM].cut = previous_on_sq(cmd, cs);
      clamp_dep_before(cmd, cs, full, false);
      hk_sync_stream_wait(cs, full);
      if (!(kinds & (HK_SYNC_STAMP | HK_SYNC_QRESET)) &&
          (kinds & HK_SYNC_COMPUTE)) {
         struct hk_sync_dep ta_req = cmd->sync.req_cdm_vdm_ta;
         if (ta_req.cut && !hk_sync_before(ta_req.cut, cs))
            ta_req.cut = hk_sync_latest_before(cmd, HK_SYNC_VDM, cs);
         dep_max(&cs->sync.dep_cdm_vdm_ta, &ta_req);
      }
   }
   return cs;
}

bool
hk_sync_post_gfx_precedes_src(struct hk_cmd_buffer *cmd, struct hk_cs *post_gfx,
                              uint16_t scope)
{
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   hk_sync_src_dep(cmd, scope, post_gfx, dep);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (dep[sq].cut && dep[sq].cut->sync.seq > post_gfx->sync.seq)
         return true;
   }
   return false;
}

void
hk_sync_note_marker_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                           uint16_t src_kinds)
{
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   hk_sync_src_dep(cmd, src_kinds | HK_SYNC_XFER, cs, dep);
   hk_sync_stream_wait(cs, dep);
   /* The marker is transfer work. A post-graphics stream opened for query
    * availability did not take the recorded transfer requirements
    * (oq_single_render_post_gfx), so the stream takes them now. */
   req_for_kinds(cmd, HK_SYNC_XFER, dep);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (dep[sq].cut && dep[sq].cut->sync.seq >= cs->sync.seq)
         dep[sq].cut = hk_sync_latest_before(cmd, sq, cs);
   }
   hk_sync_stream_wait(cs, dep);
   cs->sync.kind |= HK_SYNC_XFER | HK_SYNC_GFX_MEM;
   cs->sync.xfer_img_bloom = UINT64_MAX;
   note_last(cmd, cs);
}

static struct hk_cs *
previous_on_sq_scope(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     uint16_t scope)
{
   if (scope == HK_SYNC_STREAM_KINDS)
      return previous_on_sq(cmd, cs);

   const bool check_stamp = (scope & HK_SYNC_STAMP) != 0;
   for (struct list_head *n = cs->node.prev; n != &cmd->control_streams;
        n = n->prev) {
      struct hk_cs *it = list_entry(n, struct hk_cs, node);
      if (it->type != cs->type)
         continue;
      if ((it->sync.kind & scope) ||
          (check_stamp &&
           (it->timestamp.start.handle || it->timestamp.end.handle)))
         return it;
   }
   return NULL;
}

struct hk_cs *
hk_sync_get_cs_for_scope(struct hk_cmd_buffer *cmd, uint16_t scope)
{
   struct hk_cs *old_cs = cmd->current_cs.cs;
   const uint32_t old_seq = old_cs ? old_cs->sync.seq : 0;
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   hk_sync_src_dep(cmd, scope, old_cs, dep);
   const uint32_t prev_next_seq = cmd->sync.next_seq;
   struct hk_cs *cs = hk_sync_get_cs_after(cmd, dep);
   if (cs && (old_cs ? (cs != old_cs || cs->sync.seq != old_seq)
                     : cs->sync.seq != prev_next_seq + 1)) {
      /* Ending old_cs, draining its imm_writes onto a rotated helper stream
       * (G18G), or flushing a pending timestamp carrier before creating cs
       * updates cmd->sync.last to the stream that actually emitted the earlier
       * batch. Recompute the source dependency against the new stream using
       * scope-filtered self exclusion so cs waits on that carrier without
       * touching a destroyed empty old_cs or pulling in unrelated kinds. */
      struct hk_sync_dep after[HK_SYNC_NUM_SQ];
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         after[sq] = (struct hk_sync_dep){.prior = hk_sync_first_scope(scope)};
         u_foreach_bit(k, scope)
            after[sq].cut = hk_sync_later(after[sq].cut, cmd->sync.last[k][sq]);
         if (after[sq].cut == cs)
            after[sq].cut = previous_on_sq_scope(cmd, cs, scope);
      }
      hk_sync_stream_wait(cs, after);
   }
   return cs;
}

struct hk_cs *
hk_sync_get_marker_cs(struct hk_cmd_buffer *cmd, uint16_t src_kinds)
{
   return hk_sync_get_cs_for_scope(cmd, src_kinds | HK_SYNC_XFER);
}

void
hk_sync_inherit_stream(struct hk_cmd_buffer *cmd, struct hk_cs *dst,
                       struct hk_cs *src)
{
   hk_sync_stream_wait(dst, src->sync.dep);
   struct hk_sync_dep prev[HK_SYNC_NUM_SQ] = {0};
   prev[hk_sync_sq(src)].cut = src;
   hk_sync_stream_wait(dst, prev);
   dst->sync.kind |= src->sync.kind;
   note_last(cmd, dst);
}

/*
 * Prepare the compute stream a query command (reset, result copy) records
 * into. Query state is updated in submission order without application
 * barriers (Vulkan 1.3, 17 "Queries": vkCmdCopyQueryPoolResults sees every
 * earlier vkCmdResetQueryPool on the queue, and vkCmdBeginQuery requires the
 * query to be unavailable, which an earlier reset in the same command buffer
 * provides). The stream therefore waits on every earlier stream, and it is
 * never the stream carrying a pending end timestamp. On G17P, both start
 * and end timestamps reach query memory at command retirement, so neither
 * producer may contain the query command or be merged back into it. The caller
 * marks later streams as ordered after it where the command's semantics require
 * that.
 */
static struct hk_cs *
query_cs(struct hk_cmd_buffer *cmd, uint16_t scope)
{
   /* Hold deferred clears while flushing timestamp helpers so a timestamp-only
    * stream under HK_SYNC_STAMP cannot flush clears while query_reset_recording
    * or kind_override is active.
    */
   const bool saved_hold = cmd->state.deferred_clear_hold;
   cmd->state.deferred_clear_hold = true;
   hk_sync_flush_pending_timestamp(cmd);
   /* Timestamps written as copies of earlier ones are query results too. */
   hk_sync_flush_stamp_copies(cmd);
   hk_sync_end_cs_if_timestamped(cmd);
   cmd->state.deferred_clear_hold = saved_hold;

   if (vk_command_buffer_has_error(&cmd->vk))
      return NULL;

   /* A deferred clear can replace its render stream with compute fills.
    * Take the query dependency after the streams it names are final.
    */
   if (unlikely(cmd->state.deferred_clear_count) &&
       !cmd->state.deferred_clear_flushing && !cmd->state.deferred_clear_hold) {
      /* Record the fills outside the scope of a query reset. */
      const uint16_t kind = cmd->sync.kind_override;
      const bool reset = cmd->state.query_reset_recording;
      cmd->sync.kind_override = 0;
      cmd->state.query_reset_recording = false;
      hk_flush_deferred_clears(cmd);
      cmd->sync.kind_override = kind;
      cmd->state.query_reset_recording = reset;

      if (vk_command_buffer_has_error(&cmd->vk))
         return NULL;
   }

   struct hk_cs *cs = hk_sync_get_cs_for_scope(cmd, scope);
   if (cs && hk_ts_carrier_supported(hk_cmd_buffer_device(cmd)->dev.chip))
      cs->g17p_timestamp_query = true;
   return cs;
}

struct hk_cs *
hk_query_command_cs(struct hk_cmd_buffer *cmd)
{
   return query_cs(cmd, HK_SYNC_QUERY_SCOPE);
}

/* A timestamp query reset is ordered only against the commands that
 * reference the same queries (Vulkan 1.4, 17.2). Of those, timestamp writes
 * and query commands name HK_SYNC_QRESET in their first scope
 * (hk_sync_write_timestamp(), HK_SYNC_QUERY_SCOPE), so nothing else waits
 * for the reset; and the reset waits for every earlier stream but other
 * timestamp resets, which write the same values. */
struct hk_cs *
hk_query_reset_cs(struct hk_cmd_buffer *cmd)
{
   assert(cmd->sync.kind_override == HK_SYNC_QRESET);
   return query_cs(cmd, HK_SYNC_QRESET_SCOPE);
}

/* The stream holding the reset is a reset stream whatever else it holds:
 * later timestamps and query commands find it through cmd->sync.last. */
void
hk_sync_query_reset_done(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   cmd->sync.epoch++;
   if (cs->sync.kind & HK_SYNC_QRESET)
      return;
   cs->sync.kind |= HK_SYNC_QRESET;
   note_last(cmd, cs);
}

/* A host-availability flush is recorded at its dependency into the open
 * compute stream when that stream already holds work and is positioned after
 * every stream of the dependency's first scope, so recording the flush there
 * creates no stream and needs none. The stream takes the dependency's waits,
 * as it did when every such flush was recorded at its dependency, unless that
 * would make work it holds wait for a render it does not wait for yet
 * (cdm_raise_delays_work()). No kind names the flush. Otherwise the flush is
 * deferred to the end of the submission (hk_sync_defer_host_flush()). */
struct hk_cs *
hk_sync_host_flush(struct hk_cmd_buffer *cmd, const VkDependencyInfo *info)
{
   const uint16_t kinds = hk_sync_host_flush_kinds(info);
   if (!kinds)
      return NULL;

   struct hk_cs *cs = cmd->current_cs.cs;
   if (cs && cs->stats.cmds && !cs->g18_dispatch_sealed &&
       !cmd->sync.pin_cs &&
       !cmd->sync.brl_transition_active &&
       cs->sync.kind != HK_SYNC_QRESET &&
       cs->ts_qresets.size == 0 &&
       cs->host_qcopies.size == 0) {
      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cmd, kinds, cs, dep);

      /* Compute-stage work only enters the CDM subqueue. A speculative
       * COMPUTE prior on VDM resolves to no work, but treating it as real
       * here prevents an otherwise ordered stream from taking the flush. */
      if (kinds == HK_SYNC_COMPUTE && !dep[HK_SYNC_VDM].cut)
         dep[HK_SYNC_VDM].prior = 0;

      bool after = !cdm_raise_delays_work(cmd, cs, &dep[HK_SYNC_VDM], false);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         if (dep[sq].cut && dep[sq].cut->sync.seq > cs->sync.seq)
            after = false;
      }

      if (after) {
         hk_sync_stream_wait(cs, dep);
         cs->has_host_flush = true;
         return cs;
      }
   }

   cmd->sync.host_flush_kinds |= kinds;
   return NULL;
}

/* A standalone G17P timestamp still needs an executable command carrier.
 * Only an otherwise empty timestamp producer uses this owned scratch store;
 * ordinary compute and barriers keep their existing streams unchanged.
 */
static void
stamp_carrier_launch_cs(struct hk_cmd_buffer *cmd, struct hk_cs **slot)
{
   struct hk_cs *cs = *slot;
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_uses_indexed_sampler_path(dev->dev.chip) || !cs ||
       (!cs->timestamp.start.handle && !cs->timestamp.end.handle) ||
       cs->stats.cmds || cs->stats.flushes || cs->imm_writes.size ||
       cs->current != cs->start)
      return;

   /* Where the chip completes a compute command that holds nothing but a
    * strong CDM barrier (flags=0x5) and the stream terminate (emitted at
    * command buffer end), that is the carrier (matching
    * queue->ts_carrier_bo), avoiding a 64-thread meta-fill shader dispatch and
    * scratch pool allocation per stamp. Elsewhere the carrier keeps the
    * launch: on G15S the barrier-only command never completes
    * (AGX_RECORD_CDM_BARRIER_ONLY_COMMAND). */
   if (hk_queue_ts_carrier_allowed(&dev->dev) &&
       agx_chip_has_record(dev->dev.chip, AGX_RECORD_CDM_BARRIER_ONLY_COMMAND) &&
       cs->current && cs->end &&
       (size_t)(cs->end - cs->current) >= AGX3_CDM_BARRIER_SIZE) {
      const struct agx3_cdm_barrier_info barrier = {
         .chip = dev->dev.chip,
         .flags = 0x5,
      };
      if (agx3_cdm_barrier_pack(&barrier, cs->current)) {
         cs->current += AGX3_CDM_BARRIER_SIZE;
         return;
      }
   }

   struct agx_ptr scratch = hk_pool_alloc(cmd, 16, 16);
   if (!scratch.gpu)
      return;
   /* Keep HK_SYNC_STAMP and pin the carrier across the executable scratch
    * launch so hk_cmd_buffer_get_cs_general() neither replaces the carrier nor
    * reclassifies it as application compute work. */
   const uint16_t kind = cmd->sync.kind_override;
   const bool pinned = cmd->sync.pin_cs;
   cmd->sync.kind_override = HK_SYNC_STAMP;
   cmd->sync.pin_cs = true;
   hk_g17p_meta_fill_addr(cmd, slot, scratch.gpu, 4, 0);
   cmd->sync.pin_cs = pinned;
   cmd->sync.kind_override = kind;
   if (*slot == cs && cs->stats.cmds == 1 && cs->stats.flushes <= UINT8_MAX) {
      cs->stamp_carrier_launch = true;
      cs->stamp_carrier_flushes = cs->stats.flushes;
   }
}

static void
stamp_carrier_launch(struct hk_cmd_buffer *cmd)
{
   stamp_carrier_launch_cs(cmd, &cmd->current_cs.cs);
}

void
hk_sync_end_cs_if_timestamped(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.cs;
   if (!cs)
      return;

   const bool g17p_start =
      hk_ts_carrier_supported(hk_cmd_buffer_device(cmd)->dev.chip) &&
      cs->timestamp.start.handle;
   if (cs->timestamp.end.handle || g17p_start) {
      stamp_carrier_launch(cmd);
      hk_cmd_buffer_end_compute(cmd);
   }
}

/* Close the open compute stream before recording long independent compute work
 * (such as acceleration-structure builds) when a graphics barrier already
 * points at it. Keeping that prefix in its own stream lets the upcoming render
 * pass wait only for the work before the barrier and overlap the new compute
 * work.
 *
 * A stream that ends with the launches of the previous build stays open: the
 * graphics wait on it is a dependency on that build, and splitting there would
 * give a run of builds with a barrier after each (one build per bottom-level
 * structure) one stream per build, which costs far more than the overlap. */
void
hk_sync_end_cs_if_gfx_waits(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.cs;
   if (!cs || !cs->stats.cmds || cmd->sync.pin_cs ||
       cmd->sync.brl_transition_active)
      return;
   if (cs == cmd->sync.as_build_end_cs &&
       cs->stats.cmds == cmd->sync.as_build_end_cmds)
      return;

   const uint16_t gfx_kinds =
      HK_SYNC_GFX | HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG | HK_SYNC_GFX_VTX_MEM |
      HK_SYNC_GFX_VTX_VB | HK_SYNC_GFX_VTX_UBO;
   u_foreach_bit(k, gfx_kinds) {
      if (cmd->sync.req[k][HK_SYNC_CDM].cut == cs ||
          (cmd->sync.in_pass &&
           cmd->sync.pass_req[k][HK_SYNC_CDM].cut == cs)) {
         hk_cmd_buffer_end_compute(cmd);
         return;
      }
   }
   for (unsigned i = 0; i < cmd->sync.cdm_ro_img_barrier_count; ++i) {
      if (cmd->sync.cdm_ro_img_barriers[i].cdm_cut == cs) {
         hk_cmd_buffer_end_compute(cmd);
         return;
      }
   }
   if (cmd->sync.req_vtx_indirect[HK_SYNC_CDM].cut == cs ||
       (cmd->sync.in_pass &&
        cmd->sync.pass_req_vtx_indirect[HK_SYNC_CDM].cut == cs)) {
      hk_cmd_buffer_end_compute(cmd);
      return;
   }
   for (unsigned i = 0; i < cmd->sync.def_buf_barrier_count; ++i) {
      if (cmd->sync.def_buf_barriers[i].dep[HK_SYNC_CDM].cut == cs) {
         hk_cmd_buffer_end_compute(cmd);
         return;
      }
   }
}

/* Note the stream an acceleration-structure build ended in, and its launch
 * count, for hk_sync_end_cs_if_gfx_waits(). */
void
hk_sync_note_as_build_end(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = cmd->current_cs.cs;
   cmd->sync.as_build_end_cs = cs;
   cmd->sync.as_build_end_cmds = cs ? cs->stats.cmds : 0;
}

/* The stream on the same subqueue that precedes cs in the list. */
static struct hk_cs *
previous_on_sq(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   for (struct list_head *n = cs->node.prev; n != &cmd->control_streams;
        n = n->prev) {
      struct hk_cs *it = list_entry(n, struct hk_cs, node);
      if (it->type == cs->type)
         return it;
   }
   return NULL;
}

/* Have the stream that takes over a render's work also take over what image
 * barriers left out of the render's wait. */
static void
take_skip_fallback(struct hk_cmd_buffer *cmd, struct hk_cs *into,
                   const struct hk_cs *from)
{
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      struct hk_cs *skip = from->sync.skip_fallback[sq];
      if (skip == into)
         skip = previous_on_sq(cmd, into);
      into->sync.skip_fallback[sq] =
         hk_sync_later(into->sync.skip_fallback[sq], skip);
   }
}

/* The latest stream of any of the given kinds on the same subqueue that
 * precedes cs in the list. */
static struct hk_cs *
previous_on_sq_kinds(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     uint16_t kinds)
{
   for (struct list_head *n = cs->node.prev; n != &cmd->control_streams;
        n = n->prev) {
      struct hk_cs *it = list_entry(n, struct hk_cs, node);
      if (it->type == cs->type && (it->sync.kind & kinds))
         return it;
   }
   return NULL;
}

static void
replace_pointer(struct hk_cs **slot, struct hk_cs *from, struct hk_cs *to)
{
   if (*slot == from)
      *slot = to;
}

/* Replace a forgotten stream in a dependency array while preserving its
 * transitive prior and cross-engine requirements. When self != NULL, never
 * introduce a self-cut on self. */
static void
dep_forget_stream(struct hk_sync_dep dep[HK_SYNC_NUM_SQ], unsigned sq,
                  struct hk_cs *cs, struct hk_cs *prev,
                  const struct hk_cs *self)
{
   if (dep[sq].cut != cs)
      return;
   dep[sq].cut = prev == self ? NULL : prev;
   for (unsigned dsq = 0; dsq < HK_SYNC_NUM_SQ; ++dsq) {
      if (dsq == sq) {
         hk_sync_dep_merge_prior(&dep[sq], cs->sync.dep[sq].prior,
                                 cs->sync.dep[sq].rpack_vdm_img_bloom);
         hk_sync_dep_merge_prior(&dep[sq], cs->sync.dep_ta[sq].prior,
                                 cs->sync.dep_ta[sq].rpack_vdm_img_bloom);
      } else {
         struct hk_sync_dep d = cs->sync.dep[dsq];
         struct hk_sync_dep d_ta = cs->sync.dep_ta[dsq];
         if (self) {
            if (d.cut == self)
               d.cut = NULL;
            if (d_ta.cut == self)
               d_ta.cut = NULL;
         }
         dep_max(&dep[dsq], &d);
         dep_max(&dep[dsq], &d_ta);
      }
   }
}

/* Transfer write notes follow a stream that moves (to != NULL) or is removed
 * with nothing before it on its subqueue (to == NULL). */
static void
xfer_replace_stream(struct hk_sync_state *st, struct hk_cs *from,
                    struct hk_cs *to)
{
   unsigned kept = 0;
   for (unsigned i = 0; i < st->xfer_write_count; ++i) {
      struct hk_sync_xfer_write w = st->xfer_writes[i];
      if (w.cs == from)
         w.cs = to;
      if (w.cs)
         st->xfer_writes[kept++] = w;
   }
   st->xfer_write_count = kept;
   if (st->xfer_any == from)
      st->xfer_any = to;
   xfer_recompute_bounds(st);
   st->xfer_version++;
}

/* Every reference to cs moves to its predecessor on the subqueue: a prefix
 * that ended at cs now ends just before it. */
void
hk_sync_note_pass_pre_gfx_wait(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_sync_state *st = &cmd->sync;
   if (!cs || !st->in_pass)
      return;
   assert(cs->type == HK_CS_CDM);
   st->pass_pre_gfx_wait = hk_sync_later(st->pass_pre_gfx_wait, cs);
}

static inline void
dep_vdm_ta_forget_stream(struct hk_sync_dep *vdm_ta,
                         struct hk_sync_dep *cdm_dep, struct hk_cs *cs,
                         struct hk_cs *prev, const struct hk_cs *self)
{
   if (vdm_ta->cut != cs)
      return;
   vdm_ta->cut = prev == self ? NULL : prev;
   hk_sync_dep_merge_prior(vdm_ta, cs->sync.dep[HK_SYNC_VDM].prior,
                           cs->sync.dep[HK_SYNC_VDM].rpack_vdm_img_bloom);
   hk_sync_dep_merge_prior(vdm_ta, cs->sync.dep_ta[HK_SYNC_VDM].prior,
                           cs->sync.dep_ta[HK_SYNC_VDM].rpack_vdm_img_bloom);
   if (cdm_dep) {
      struct hk_sync_dep d = cs->sync.dep[HK_SYNC_CDM];
      struct hk_sync_dep d_ta = cs->sync.dep_ta[HK_SYNC_CDM];
      if (self) {
         if (d.cut == self)
            d.cut = NULL;
         if (d_ta.cut == self)
            d_ta.cut = NULL;
      }
      dep_max(cdm_dep, &d);
      dep_max(cdm_dep, &d_ta);
   }
}

void
hk_sync_forget_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_sync_state *st = &cmd->sync;
   struct hk_cs *prev = previous_on_sq(cmd, cs);
   const unsigned sq = hk_sync_sq(cs);
   st->epoch++;

   if (st->lead_ts_vdm == cs) {
      st->lead_ts_vdm = NULL;
      memset(st->lead_ts_dep, 0, sizeof(st->lead_ts_dep));
   } else if (st->lead_ts_vdm) {
      dep_forget_stream(st->lead_ts_dep, sq, cs, prev, NULL);
   }

   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      replace_pointer(&st->last[k][sq], cs, prev);
      dep_forget_stream(st->req[k], sq, cs, prev, NULL);
      for (unsigned dsq = 0; dsq < HK_SYNC_NUM_SQ; ++dsq) {
         if (dsq != sq && (st->req[k][dsq].cut || st->req[k][dsq].prior))
            st->req_mask[dsq] |= BITFIELD_BIT(k);
      }
      dep_forget_stream(st->pass_req[k], sq, cs, prev, NULL);
   }
   dep_forget_stream(st->req_vtx_indirect, sq, cs, prev, NULL);
   dep_forget_stream(st->pass_req_vtx_indirect, sq, cs, prev, NULL);
   if (sq == HK_SYNC_VDM) {
      const unsigned comp_k = util_logbase2(HK_SYNC_COMPUTE);
      dep_vdm_ta_forget_stream(&st->req_cdm_vdm_ta,
                               &st->req[comp_k][HK_SYNC_CDM], cs, prev, NULL);
      if (st->req[comp_k][HK_SYNC_CDM].cut ||
          st->req[comp_k][HK_SYNC_CDM].prior)
         st->req_mask[HK_SYNC_CDM] |= HK_SYNC_COMPUTE;
   }
   if (st->def_buf_barrier_count) {
      bool changed = false;
      unsigned kept = 0;
      for (unsigned i = 0; i < st->def_buf_barrier_count; ++i) {
         struct hk_sync_def_buf_barrier e = st->def_buf_barriers[i];
         if (e.dep[sq].cut == cs) {
            dep_forget_stream(e.dep, sq, cs, prev, NULL);
            changed = true;
         }
         if (e.dep[HK_SYNC_VDM].cut || e.dep[HK_SYNC_VDM].prior ||
             e.dep[HK_SYNC_CDM].cut || e.dep[HK_SYNC_CDM].prior)
            st->def_buf_barriers[kept++] = e;
      }
      if (changed) {
         st->def_buf_barrier_count = kept;
         def_buf_barriers_recompute_masks(st);
         def_buf_barriers_bump_gen(st);
      }
   }
   replace_pointer(&st->last_any[sq], cs, prev);
   dep_forget_stream(st->internal, sq, cs, prev, NULL);
   dep_forget_stream(st->brl_transition_dep, sq, cs, prev, NULL);
   replace_pointer(&st->brl_transition_last[sq], cs, prev);
   replace_pointer(&st->stamp_copy_after[sq], cs, prev);
   replace_pointer(&st->pass_vdm, cs, NULL);
   replace_pointer(&st->in_pass_marker_cs, cs, NULL);
   replace_pointer(&st->pass_heap_last[sq], cs, prev);
   for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs)
      replace_pointer(&st->last_heap_slot[hs][sq], cs, prev);
   if (st->as_build_end_cs == cs) {
      st->as_build_end_cs = NULL;
      st->as_build_end_cmds = 0;
   }
   replace_pointer(&st->att_barrier_vdm, cs, prev);
   replace_pointer(&st->barrier_skip[sq], cs, prev);
   replace_pointer(&st->att_transition_vdm, cs, prev);
   if (!st->att_transition_vdm)
      st->att_transition_bloom = 0;
   if (sq == HK_SYNC_VDM) {
      frag_img_barriers_replace_stream(st, cs, prev);
   } else {
      cdm_ro_img_barriers_replace_stream(st, cs, prev);
      replace_pointer(&st->cdm_att_transition_cdm, cs, prev);
      if (!st->cdm_att_transition_cdm)
         st->cdm_att_transition_bloom = 0;
   }
   if (st->last_non_exact_gfx_vdm == cs) {
      struct hk_cs *rebuilt = NULL;
      list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
         if (it == cs || it->type != HK_CS_VDM)
            continue;
         if ((it->sync.kind & HK_SYNC_GFX) &&
             ((it->sync.kind & HK_SYNC_GFX_MEM) || !it->sync.att_exact))
            rebuilt = hk_sync_later(rebuilt, it);
      }
      st->last_non_exact_gfx_vdm = rebuilt;
   }
   if (st->usc_inval_vdm == cs || cs->type == HK_CS_VDM)
      st->usc_inval_vdm = NULL;
   xfer_replace_stream(st, cs, prev);
   if (st->pass_tile_first == cs) {
      st->pass_tile_first = st->pass_tile_last = NULL;
   } else if (st->pass_tile_last == cs &&
              (!prev || prev->sync.seq < st->pass_tile_first->sync.seq)) {
      st->pass_tile_last = st->pass_tile_first;
   }
   records_replace_stream(cmd, cs, prev, true);

   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (it != cs) {
         dep_forget_stream(it->sync.dep, sq, cs, prev, it);
         dep_forget_stream(it->sync.dep_ta, sq, cs, prev, it);
         if (sq == HK_SYNC_VDM) {
            dep_vdm_ta_forget_stream(&it->sync.dep_cdm_vdm_ta,
                                     &it->sync.dep[HK_SYNC_CDM], cs, prev, it);
         } else if (it->sync.cdm_ro_fallback.cut == cs) {
            it->sync.cdm_ro_fallback.cut = prev == it ? NULL : prev;
            it->sync.cdm_ro_fallback.prior |= cs->sync.dep[HK_SYNC_CDM].prior;
         }
      }
      replace_pointer(&it->sync.prev_mem, cs, cs->sync.prev_mem);
      replace_pointer(&it->sync.skip_fallback[sq], cs, prev);
      if (sq == HK_SYNC_CDM) {
         replace_pointer(&it->sync.ta_cdm_covered, cs, prev);
         replace_pointer(&it->sync.frag_cdm_covered, cs, prev);
      } else {
         replace_pointer(&it->sync.att_barrier_fallback, cs, prev);
         replace_pointer(&it->sync.frag_vdm_mem_covered, cs,
                         cs->sync.prev_mem);
         replace_pointer(&it->sync.usc_inval_anchor, cs, NULL);
         if (it->type == HK_CS_VDM && it->sync.seq > cs->sync.seq) {
            usc_inval_update_coverage(it);
            if (it->sync.usc_inval_elided) {
               struct hk_cs *anchor = it->sync.usc_inval_anchor;
               if (!anchor || anchor->sync.usc_inval_elided ||
                   !it->sync.dep[HK_SYNC_VDM].cut ||
                   it->sync.dep[HK_SYNC_VDM].cut->sync.seq <
                      anchor->sync.seq ||
                   !usc_inval_waits_covered(it, anchor)) {
                  hk_sync_restore_usc_inval(cmd, it);
               }
            }
         }
      }
   }

   /* A pre-graphics or continuation stream that was waiting on nothing but
    * the removed stream inherits the removed stream's own requirement. */
   if (prev == NULL) {
      list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
         if (it != cs) {
            hk_sync_dep_merge_prior(&it->sync.dep[sq], cs->sync.dep[sq].prior,
                                    cs->sync.dep[sq].rpack_vdm_img_bloom);
            hk_sync_dep_merge_prior(&it->sync.dep_ta[sq],
                                    cs->sync.dep[sq].prior,
                                    cs->sync.dep[sq].rpack_vdm_img_bloom);
         }
      }
   }

   /* Keep saved dependencies on pending/evicted deferred clears free of
    * dangling pointers to the forgotten stream while preserving transitive
    * waits. */
   for (unsigned i = 0; i < cmd->state.deferred_clear_count; ++i) {
      struct hk_deferred_clear *dc = &cmd->state.deferred_clear[i];
      dep_forget_stream(dc->gfx_dep, sq, cs, prev, NULL);
   }
   for (unsigned i = 0; i < cmd->state.evicted_carry_clear_count; ++i) {
      struct hk_deferred_clear *dc = &cmd->state.evicted_carry_clears[i];
      dep_forget_stream(dc->gfx_dep, sq, cs, prev, NULL);
      if (dc->vdm_cs == cs)
         dc->vdm_cs = NULL;
   }

   /* A stamp the stream carried is not lost: it becomes pending again. */
   if (cs->timestamp.start.handle && !st->pending_start_ts.handle) {
      st->pending_start_ts = cs->timestamp.start;
      st->pending_start_ts_unordered = cs->unordered_start_ts;
   }
}

/* The fills recorded after the list position `after`: the compute streams
 * recorded as graphics work. Usually one. Where a dispatch seals its stream
 * (G18G) there is one per dispatch, so one per attachment at least. Each
 * waits for the one before it, so that a wait placed on the first holds the
 * others back and a wait on the last covers them all. A timestamp carrier
 * recorded on the way is not a fill. Returns the first, NULL if none. */
static struct hk_cs *
chain_fills(struct hk_cmd_buffer *cmd, const struct list_head *after,
            struct hk_cs **last_out)
{
   struct hk_cs *first = NULL, *last = NULL;
   list_for_each_entry_from(struct hk_cs, it, after->next,
                            &cmd->control_streams, node) {
      if (it->type != HK_CS_CDM || !(it->sync.kind & HK_SYNC_GFX))
         continue;
      if (last) {
         const struct hk_sync_dep chain[HK_SYNC_NUM_SQ] = {
            {0}, {.cut = last}};
         hk_sync_stream_wait(it, chain);
      } else {
         first = it;
      }
      last = it;
   }
   *last_out = last;
   return first;
}

static void
cdm_ro_img_reuse_check(const struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                       uint64_t read_bloom, uint8_t stage_mask,
                       bool *blocked_out, bool *overlaps_cs_out)
{
   *blocked_out = false;
   *overlaps_cs_out = false;
   const struct hk_sync_state *st = &cmd->sync;
   if (!st->cdm_ro_img_barrier_count || !read_bloom || !stage_mask)
      return;

   uint8_t count;
   uint64_t mask_bloom;
   uint16_t mask_prior;
   struct hk_cs *mask_max_cdm;
   if (stage_mask == HK_SYNC_CDM_RO_STAGE_FRAG) {
      count = st->cdm_ro_img_barrier_frag_count;
      mask_bloom = st->cdm_ro_img_barrier_frag_bloom;
      mask_prior = st->cdm_ro_img_barrier_frag_prior;
      mask_max_cdm = st->cdm_ro_img_barrier_frag_max_cdm;
   } else if (stage_mask == HK_SYNC_CDM_RO_STAGE_VTX) {
      count = st->cdm_ro_img_barrier_vtx_count;
      mask_bloom = st->cdm_ro_img_barrier_vtx_bloom;
      mask_prior = st->cdm_ro_img_barrier_vtx_prior;
      mask_max_cdm = st->cdm_ro_img_barrier_vtx_max_cdm;
   } else {
      count = st->cdm_ro_img_barrier_count;
      mask_bloom = st->cdm_ro_img_barrier_bloom;
      mask_prior = st->cdm_ro_img_barrier_prior;
      mask_max_cdm = st->cdm_ro_img_barrier_max_cdm;
   }
   if (!count || !(read_bloom & mask_bloom))
      return;

   /* Only the kinds of work matter here. cs takes the whole requirement over
    * if it is reused, with the stages it chains from
    * (hk_sync_replace_render_into_cs_ex()). Explicit COMPUTE -> graphics
    * read-only image barriers (has_gfx_exec) match fs2cs_dep_covered_by_cs():
    * prior-submission bits refer strictly to earlier submissions and are
    * safely unioned onto cs in hk_sync_replace_render_into_cs_ex(). */
   const uint16_t missing =
      ~cs->sync.dep[HK_SYNC_CDM].prior & ~HK_SYNC_CHAIN_STAGES;
   if (read_bloom == UINT64_MAX && !st->cdm_ro_img_barrier_exec_count) {
      if ((mask_max_cdm && hk_sync_before(cs, mask_max_cdm)) ||
          (mask_prior & missing)) {
         *blocked_out = true;
         return;
      }
      if (mask_max_cdm == cs)
         *overlaps_cs_out = true;
      return;
   }

   for (unsigned i = 0; i < st->cdm_ro_img_barrier_count; ++i) {
      const struct hk_sync_cdm_ro_img_barrier *e = &st->cdm_ro_img_barriers[i];
      if (!(e->pending_stages & stage_mask) ||
          (read_bloom != UINT64_MAX && !(read_bloom & e->img_bloom)))
         continue;
      if ((e->cdm_cut && hk_sync_before(cs, e->cdm_cut)) ||
          (!e->has_gfx_exec && (e->cdm_prior & missing))) {
         *blocked_out = true;
         return;
      }
      if (e->cdm_cut == cs)
         *overlaps_cs_out = true;
   }
}

void
hk_sync_replace_render_ex(struct hk_cmd_buffer *cmd, struct hk_cs *from,
                          const struct list_head *after, uint64_t read_bloom,
                          uint8_t cdm_ro_stages)
{
   struct hk_sync_state *st = &cmd->sync;
   assert(from->type == HK_CS_VDM);
   assert(st->in_pass);

   struct hk_cs *last, *first = chain_fills(cmd, after, &last);
   if (!first)
      return;

   if (st->lead_ts_vdm == from)
      hk_sync_resolve_lead_ts(cmd, false);
   if (from->timestamp.start.handle) {
      assert(!first->timestamp.start.handle);
      first->timestamp.start = from->timestamp.start;
      first->unordered_start_ts = from->unordered_start_ts;
      if (first->unordered_start_ts)
         st->has_unordered_start_ts = true;
      from->timestamp.start = (struct agx_timestamp_req){0};
      from->unordered_start_ts = false;
      note_timestamp_on_stream(cmd, first);
   }
   st->usc_inval_vdm = NULL;
   st->epoch++;
   first->sync.att_bloom |= from->sync.att_bloom;
   for (struct hk_cs *it = first;; it = list_entry(it->node.next, struct hk_cs, node)) {
      it->sync.cdm_pure_opt_img_poisoned = true;
      it->sync.cdm_write_img_bloom = UINT64_MAX;
      it->sync.cdm_img_access_bloom = UINT64_MAX;
      it->sync.cdm_img_access_cmds = 0;
      it->sync.cdm_access_uab_poisoned = true;
      it->sync.reads_images = true;
      it->sync.writes_images = true;
      if (it == last)
         break;
   }
   take_skip_fallback(cmd, first, from);
   struct hk_sync_dep merged[HK_SYNC_NUM_SQ] = {0};
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      dep_max(&merged[sq], &from->sync.dep[sq]);
      dep_max(&merged[sq], &from->sync.dep_ta[sq]);
   }
   hk_sync_stream_wait(first, merged);
   if (st->pass_tile_first == from)
      st->pass_tile_first = first;
   if (st->pass_tile_last == from)
      st->pass_tile_last = last;

   /* The footprints of what the fills write count as preserving by now
    * (hk_sync_pass_fill()). The first fill takes the waits such a footprint
    * has on the earlier instances, whole: it has no fragment half. */
   hk_sync_pass_footprints_done(cmd);
   struct hk_sync_dep tile[HK_SYNC_NUM_SQ] = {0};
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      tile[sq].cut =
         hk_sync_later(st->pass_tile_wait[sq], st->pass_tile_wait_frag[sq]);
   }
   tile[HK_SYNC_VDM].cut =
      hk_sync_later(tile[HK_SYNC_VDM].cut, st->pass_att_wait);
   tile[HK_SYNC_VDM].cut =
      hk_sync_later(tile[HK_SYNC_VDM].cut, from->sync.att_barrier_fallback);
   if (st->cdm_ro_img_barrier_count && read_bloom && cdm_ro_stages) {
      struct hk_sync_dep cdm_def;
      cdm_ro_img_dep_for_bloom(cmd, first, read_bloom, cdm_ro_stages, &cdm_def);
      dep_max(&tile[HK_SYNC_CDM], &cdm_def);
   }
   hk_sync_stream_wait(first, tile);
}

static bool
fs2cs_dep_covered_by_cs(const struct hk_sync_dep dep[HK_SYNC_NUM_SQ],
                        const struct hk_cs *cs)
{
   /* Intra-CB VDM dependency must be no later than what cs already waited on,
    * so coalescing neither reorders past a later VDM nor delays pass 1 on an
    * unrelated earlier VDM. Prior-submission bits refer strictly to earlier
    * submissions and are safely unioned onto cs in hk_sync_replace_render_into_cs(). */
   if (dep[HK_SYNC_VDM].cut) {
      if (!cs->sync.dep[HK_SYNC_VDM].cut ||
          cs->sync.dep[HK_SYNC_VDM].cut->sync.seq < dep[HK_SYNC_VDM].cut->sync.seq)
         return false;
   }

   /* CDM dependency may wait on cs itself (satisfied by in-stream flush) or earlier. */
   if (dep[HK_SYNC_CDM].cut && dep[HK_SYNC_CDM].cut->sync.seq > cs->sync.seq)
      return false;

   return true;
}

bool
hk_sync_can_reuse_fs2cs_cs_bloom_ex(const struct hk_cmd_buffer *cmd,
                                    const struct hk_cs *from,
                                    const struct hk_cs *cs, uint64_t read_bloom,
                                    uint8_t cdm_ro_stages, bool reads_stencil,
                                    bool *overlaps_cs_out)
{
   const struct hk_sync_state *st = &cmd->sync;
   if (!st->in_pass || !from || !cs || from->type != HK_CS_VDM ||
       cs->type != HK_CS_CDM)
      return false;

   /* cs must immediately precede from at the tail of cmd->control_streams. */
   if (cmd->control_streams.prev != &from->node || from->node.prev != &cs->node)
      return false;

   if (st->lead_ts_vdm == from || st->pending_start_ts.handle ||
       cs->timestamp.end.handle ||
       from->timestamp.start.handle || from->timestamp.end.handle ||
       from->timestamp.vtx_end.handle)
      return false;

   if (!fs2cs_dep_covered_by_cs(from->sync.dep, cs) ||
       !fs2cs_dep_covered_by_cs(from->sync.dep_ta, cs))
      return false;

   /* Deferred attachment->fragment-read and attachment-only barriers live in
    * from->sync.att_barrier_fallback rather than from->sync.dep[VDM]; reject
    * coalescing when cs does not already wait on that VDM cut so we neither
    * drop the RAW wait nor stall cs behind a later render. */
   if (from->sync.att_barrier_fallback &&
       (!cs->sync.dep[HK_SYNC_VDM].cut ||
        cs->sync.dep[HK_SYNC_VDM].cut->sync.seq <
           from->sync.att_barrier_fallback->sync.seq))
      return false;

   /* Deferred compute->read-only image barriers omit graphics from st->req;
    * check only pending entries whose image bloom and stage mask overlap this
    * pass's proven read set (or conservatively all entries when read_bloom is
    * UINT64_MAX). Reject coalescing if any matching entry depends on a CDM
    * stream after cs or carries prior-submission compute bits cs has not waited
    * on, and flag overlaps_cs when cs itself produced a matching image. */
   bool cdm_ro_blocked = false;
   bool cdm_ro_overlaps_cs = false;
   cdm_ro_img_reuse_check(cmd, cs, read_bloom, cdm_ro_stages, &cdm_ro_blocked,
                          &cdm_ro_overlaps_cs);
   if (cdm_ro_blocked)
      return false;

   /* Read-only check that every earlier pass sharing a tile with this pass
    * (treated as preserving, matching hk_sync_pass_fill()) is already covered
    * by cs. Also report whether any earlier pass recorded on cs itself
    * overlaps an attachment of this pass (even with loadOp=CLEAR/DONT_CARE)
    * or cs itself is the producer of a matching compute->read-only image
    * barrier so the caller can flush cs before coalescing into it. */
   bool overlaps_cs = !st->pass_fp_exact || from->sync.alias_image_render ||
                      cs->sync.alias_image_render || cdm_ro_overlaps_cs ||
                      (st->cdm_ro_img_barrier_exec_count &&
                       from->sync.dep[HK_SYNC_CDM].cut == cs);
   if (cmd->sync_pass_records.size) {
      util_dynarray_foreach(&cmd->sync_pass_records, struct hk_sync_pass_record,
                            rec) {
         if (!rec->last)
            continue;
         bool overlaps = false;
         for (unsigned i = 0; i < st->pass_fp_count; ++i) {
            const struct hk_sync_footprint *fp = &st->pass_fp[i];
            if (fp->is_zs) {
               if (reads_stencil && fp->is_stencil &&
                   footprints_overlap_att(&rec->fp, fp)) {
                  overlaps = true;
                  break;
               }
               continue;
            }
            if (footprints_share_tile(&rec->fp, fp)) {
               overlaps = true;
               break;
            }
         }
         if (rec->last == cs && !overlaps_cs) {
            for (unsigned i = 0; i < st->pass_fp_count; ++i) {
               const struct hk_sync_footprint *fp = &st->pass_fp[i];
               if (fp->is_zs && !(reads_stencil && fp->is_stencil))
                  continue;
               if (footprints_overlap_att(&rec->fp, fp)) {
                  overlaps_cs = true;
                  break;
               }
            }
         }
         if (!overlaps)
            continue;
         const unsigned sq = hk_sync_sq(rec->last);
         if (sq == HK_SYNC_VDM) {
            if (!cs->sync.dep[HK_SYNC_VDM].cut ||
                cs->sync.dep[HK_SYNC_VDM].cut->sync.seq < rec->last->sync.seq)
               return false;
         } else {
            if (rec->last->sync.seq > cs->sync.seq)
               return false;
         }
      }
   }

   if (overlaps_cs_out)
      *overlaps_cs_out = overlaps_cs;
   return true;
}

bool
hk_sync_can_reuse_fs2cs_cs_bloom(const struct hk_cmd_buffer *cmd,
                                 const struct hk_cs *from,
                                 const struct hk_cs *cs, uint64_t read_bloom,
                                 uint8_t cdm_ro_stages, bool *overlaps_cs_out)
{
   return hk_sync_can_reuse_fs2cs_cs_bloom_ex(cmd, from, cs, read_bloom,
                                              cdm_ro_stages, false,
                                              overlaps_cs_out);
}

bool
hk_sync_can_merge_fs2cs_prev_cdm_ex(struct hk_cmd_buffer *cmd,
                                    const struct hk_cs *from,
                                    const struct hk_cs *cs,
                                    uint16_t stream_kinds, uint64_t read_bloom,
                                    uint8_t cdm_ro_stages, bool reads_stencil)
{
   if (!hk_sync_can_reuse_fs2cs_cs_bloom_ex(cmd, from, cs, read_bloom,
                                            cdm_ro_stages, reads_stencil, NULL))
      return false;

   /* Verify the extra conditions hk_sync_merge_delays(cmd, cs, cdm_cs) will
    * enforce when hk_cmd_buffer_merge_control_streams() tries to fuse the
    * replacement CDM stream into cs.  Be strictly conservative about whether
    * the replacement stream will depend on cs (true only when
    * hk_sync_replace_render_ex() / hk_cmd_buffer_get_cs() is guaranteed to
    * record a wait on cs). */
   const struct hk_sync_state *st = &cmd->sync;
   bool cdm_ro_blocked = false;
   bool cdm_ro_overlaps_cs = false;
   cdm_ro_img_reuse_check(cmd, cs, read_bloom, cdm_ro_stages, &cdm_ro_blocked,
                          &cdm_ro_overlaps_cs);
   if (cdm_ro_blocked)
      return false;

   struct hk_sync_dep merged_dep[HK_SYNC_NUM_SQ];
   req_for_kinds(cmd, stream_kinds, merged_dep);
   const bool stamp_or_qreset =
      (stream_kinds & (HK_SYNC_STAMP | HK_SYNC_QRESET)) != 0;
   if (stamp_or_qreset)
      dep_max(&merged_dep[HK_SYNC_VDM], &st->req_cdm_vdm_ta);
   if (st->internal_active) {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         dep_max(&merged_dep[sq], &st->internal[sq]);
   }
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      dep_max(&merged_dep[sq], &from->sync.dep[sq]);
      dep_max(&merged_dep[sq], &from->sync.dep_ta[sq]);
   }
   struct hk_cs *tile_vdm =
      hk_sync_later(st->pass_tile_wait[HK_SYNC_VDM],
                    st->pass_tile_wait_frag[HK_SYNC_VDM]);
   tile_vdm = hk_sync_later(tile_vdm, st->pass_att_wait);
   tile_vdm = hk_sync_later(tile_vdm, from->sync.att_barrier_fallback);
   if (tile_vdm) {
      const struct hk_sync_dep v = {.cut = tile_vdm};
      dep_max(&merged_dep[HK_SYNC_VDM], &v);
   }
   struct hk_cs *tile_cdm =
      hk_sync_later(st->pass_tile_wait[HK_SYNC_CDM],
                    st->pass_tile_wait_frag[HK_SYNC_CDM]);
   if (tile_cdm) {
      const struct hk_sync_dep c = {.cut = tile_cdm};
      dep_max(&merged_dep[HK_SYNC_CDM], &c);
   }

   const bool next_waits_on_cs =
      merged_dep[HK_SYNC_CDM].cut == cs || cdm_ro_overlaps_cs;
   if (cdm_raise_delays_work(cmd, cs, &merged_dep[HK_SYNC_VDM],
                             next_waits_on_cs) ||
       (!stamp_or_qreset && (stream_kinds & HK_SYNC_COMPUTE) &&
        cdm_ta_raise_delays_work(cmd, cs, &st->req_cdm_vdm_ta,
                                 next_waits_on_cs)))
      return false;

   /* Mirror cdm_waited_by_render(cmd, cs, next_waits_on_cs), skipping `from`
    * itself since FS2CS is replacing and removing that VDM stream. */
   if (cs->stats.cmds && cdm_overlap_split_enabled(cmd)) {
      list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
         if (it->type != HK_CS_VDM || it == from)
            continue;
         if (it->sync.dep[HK_SYNC_CDM].cut == cs ||
             it->sync.dep_ta[HK_SYNC_CDM].cut == cs)
            return false;
      }

      if (!next_waits_on_cs) {
         const uint16_t gfx_kinds =
            HK_SYNC_GFX | HK_SYNC_GFX_FRAG | HK_SYNC_GFX_IMG |
            HK_SYNC_GFX_VTX_MEM | HK_SYNC_GFX_VTX_VB | HK_SYNC_GFX_VTX_UBO;
         u_foreach_bit(k, gfx_kinds) {
            if (st->req[k][HK_SYNC_CDM].cut == cs ||
                (st->in_pass && st->pass_req[k][HK_SYNC_CDM].cut == cs))
               return false;
         }
         if (st->req_vtx_indirect[HK_SYNC_CDM].cut == cs ||
             (st->in_pass && st->pass_req_vtx_indirect[HK_SYNC_CDM].cut == cs))
            return false;
         for (unsigned i = 0; i < st->def_buf_barrier_count; ++i) {
            if (st->def_buf_barriers[i].dep[HK_SYNC_CDM].cut == cs)
               return false;
         }
         for (unsigned i = 0; i < st->cdm_ro_img_barrier_count; ++i) {
            if (st->cdm_ro_img_barriers[i].cdm_cut == cs)
               return false;
         }
      }
   }

   return true;
}

void
hk_sync_replace_render_into_cs_ex(struct hk_cmd_buffer *cmd,
                                  struct hk_cs *from, struct hk_cs *cs,
                                  uint16_t stream_kinds, uint64_t read_bloom,
                                  uint8_t cdm_ro_stages)
{
   struct hk_sync_state *st = &cmd->sync;
   assert(from->type == HK_CS_VDM);
   assert(cs->type == HK_CS_CDM);
   assert(st->in_pass);

   if (st->lead_ts_vdm == from)
      hk_sync_resolve_lead_ts(cmd, false);
   st->usc_inval_vdm = NULL;
   st->epoch++;

   if (st->pass_tile_first == from)
      st->pass_tile_first = cs;
   if (st->pass_tile_last == from)
      st->pass_tile_last = cs;

   /* Propagate any prior-submission waits (and earlier intra-CB cuts) from
    * the replaced render onto cs; a wait on cs itself is satisfied by the
    * in-stream CDM visibility flush emitted before the coalesced dispatch. */
   struct hk_sync_dep merged[HK_SYNC_NUM_SQ] = {0};
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      dep_max(&merged[sq], &from->sync.dep[sq]);
      dep_max(&merged[sq], &from->sync.dep_ta[sq]);
   }
   merged[HK_SYNC_VDM].cut =
      hk_sync_later(merged[HK_SYNC_VDM].cut, from->sync.att_barrier_fallback);
   if (merged[HK_SYNC_CDM].cut == cs)
      merged[HK_SYNC_CDM].cut = NULL;
   if (st->cdm_ro_img_barrier_count && read_bloom && cdm_ro_stages) {
      struct hk_sync_dep cdm_def;
      cdm_ro_img_dep_for_bloom(cmd, cs, read_bloom, cdm_ro_stages, &cdm_def);
      dep_max(&merged[HK_SYNC_CDM], &cdm_def);
   }
   hk_sync_stream_wait(cs, merged);
   cs->sync.att_bloom |= from->sync.att_bloom;
   cs->sync.cdm_pure_opt_img_poisoned = true;
   cs->sync.cdm_write_img_bloom = UINT64_MAX;
   cs->sync.cdm_img_access_bloom = UINT64_MAX;
   cs->sync.cdm_img_access_cmds = 0;
   cs->sync.cdm_access_uab_poisoned = true;
   cs->sync.reads_images = true;
   cs->sync.writes_images = true;
   take_skip_fallback(cmd, cs, from);

   hk_sync_pass_footprints_done(cmd);
   cs->sync.kind |= stream_kinds;
   note_last(cmd, cs);
}

void
hk_sync_flushed_fill_subresource(struct hk_cmd_buffer *cmd,
                                 const struct list_head *after,
                                 const void *image, uint32_t level,
                                 uint32_t layer, uint32_t width,
                                 uint32_t height)
{
   struct hk_cs *last, *first = chain_fills(cmd, after, &last);
   if (!first || !width || !height)
      return;

   /* The instance this fill clears for has ended and its render is gone,
    * with its footprints: the fill gets one of its own, the whole of the
    * single level and layer it writes, preserving like any fill's
    * (hk_sync_pass_fill()). It waits for the earlier instances of this
    * command buffer that share a tile, complete writes included, and
    * submission orders it against earlier command buffers and against
    * submissions that may still run. What is recorded after the fill is
    * ordered by the barrier that follows the flush. */
   const struct hk_sync_footprint fp = {
      .preserve = true,
      .image = image,
      .level = level,
      .layer0 = layer,
      .layer1 = layer + 1,
      .cx1 = (int32_t)((width - 1) >> HK_SYNC_TILE_CELL_LOG2),
      .cy1 = (int32_t)((height - 1) >> HK_SYNC_TILE_CELL_LOG2),
   };
   struct hk_sync_dep wait[HK_SYNC_NUM_SQ] = {0};
   util_dynarray_foreach(&cmd->sync_pass_records, struct hk_sync_pass_record,
                         rec) {
      if (rec->last && footprints_share_tile(&rec->fp, &fp)) {
         const unsigned sq = hk_sync_sq(rec->last);
         wait[sq].cut = hk_sync_later(wait[sq].cut, rec->last);
      }
   }
   cmd->sync.epoch++;
   for (struct hk_cs *it = first;; it = list_entry(it->node.next, struct hk_cs, node)) {
      it->sync.cdm_pure_opt_img_poisoned = true;
      it->sync.cdm_write_img_bloom = UINT64_MAX;
      it->sync.cdm_img_access_bloom = UINT64_MAX;
      it->sync.cdm_img_access_cmds = 0;
      it->sync.cdm_access_uab_poisoned = true;
      it->sync.reads_images = true;
      it->sync.writes_images = true;
      if (it == last)
         break;
   }
   hk_sync_stream_wait(first, wait);

   sync_pass_record_append(cmd, &fp, first, last);
}

void
hk_sync_flushed_fill(struct hk_cmd_buffer *cmd, const struct list_head *after,
                     const void *image, uint32_t width, uint32_t height)
{
   hk_sync_flushed_fill_subresource(cmd, after, image, 0, 0, width, height);
}

void
hk_sync_flushed_fills_barrier(struct hk_cmd_buffer *cmd, bool attachment_only)
{
   /* With attachment_only, no barrier has asked a pre-rasterization stage to
    * wait for the clears, so the vertex half of a later render does not. If one
    * does later, the fills are in its first scope like any graphics work.
    *
    * A render that attaches a cleared image still waits with both halves, for
    * the footprint of the fill (hk_sync_flushed_fill_subresource()). It has to:
    * a partial render loads the image while tiling runs, and
    * DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS orders one after earlier
    * renders, not after compute work. */
   hk_sync_barrier(cmd, HK_SYNC_GFX,
                   attachment_only
                      ? HK_SYNC_GFX_FRAG | HK_SYNC_COMPUTE | HK_SYNC_XFER
                      : HK_SYNC_ALL);
}

void
hk_sync_apply_dep(struct hk_cmd_buffer *cmd, struct hk_cs *into,
                  const struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   cmd->sync.epoch++;
   hk_sync_stream_wait(into, dep);
}

/* Collect only the addresses in colliding buckets. Verify the set's
 * entire Bloom inside the writer/generation check. A matching hash alone
 * is insufficient: overflow or a descriptor copy poisons the address list. */
static bool
collect_img_vas(struct hk_sync_img_vas *dst, const struct hk_sync_img_vas *src,
                uint64_t bloom, uint64_t hits)
{
   if (!(bloom & hits))
      return true;
   if (__atomic_load_n(&src->incomplete, __ATOMIC_ACQUIRE))
      return false;
   uint64_t seen = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(src->va); ++i) {
      uint64_t va = __atomic_load_n(&src->va[i], __ATOMIC_RELAXED);
      if (!va)
         break;
      uint64_t bit = hk_sync_image_bloom(va);
      seen |= bit;
      if (!(bit & hits))
         continue;
      unsigned j = 0;
      while (j < ARRAY_SIZE(dst->va) && dst->va[j] && dst->va[j] != va)
         ++j;
      if (j == ARRAY_SIZE(dst->va))
         return false;
      dst->va[j] = va;
   }
   return seen == bloom;
}

static bool
resolve_cs_access_images_ex(uint64_t base_bloom,
                            const struct hk_sync_uab_set_list *uab_sets,
                            bool allow_empty, uint64_t *bloom_out,
                            struct hk_sync_img_vas *vas, uint64_t hits)
{
   if (!bloom_out || base_bloom == UINT64_MAX)
      return false;
   if (!uab_sets || uab_sets->count == 0) {
      if (uab_sets && uab_sets->overflowed)
         return false;
      *bloom_out = base_bloom;
      return true;
   }
   if (uab_sets->overflowed || uab_sets->count > HK_SYNC_MAX_UAB_SETS)
      return false;

   uint64_t resolved = base_bloom;
   for (uint8_t i = 0; i < uab_sets->count; ++i) {
      const struct hk_descriptor_set *set = uab_sets->entries[i].set;
      const uint64_t expected_alloc_id = uab_sets->entries[i].alloc_id;
      if (!set || !expected_alloc_id)
         return false;

      const uint64_t g1 =
         __atomic_load_n(&set->uab_cs_img_gen, __ATOMIC_SEQ_CST);
      const uint32_t w1 =
         __atomic_load_n(&set->uab_cs_img_writers, __ATOMIC_SEQ_CST);
      const uint64_t alloc1 =
         __atomic_load_n(&set->alloc_id, __ATOMIC_SEQ_CST);
      if (w1 != 0 || alloc1 != expected_alloc_id)
         return false;
      if (!set->layout || !set->layout->has_uab_cs_images ||
          set->layout->has_uab_cs_img_update_unused)
         return false;
      if (__atomic_load_n(&set->has_alias_fd, __ATOMIC_SEQ_CST) ||
          __atomic_load_n(&set->uab_cs_img_unsafe, __ATOMIC_SEQ_CST))
         return false;
      const uint64_t set_bloom =
         __atomic_load_n(&set->uab_cs_img_bloom, __ATOMIC_SEQ_CST);
      if (!allow_empty && !set_bloom)
         return false;
      if (vas && !collect_img_vas(vas, &set->uab_cs_img_vas, set_bloom, hits))
         return false;
      const uint64_t alloc2 =
         __atomic_load_n(&set->alloc_id, __ATOMIC_SEQ_CST);
      const uint32_t w2 =
         __atomic_load_n(&set->uab_cs_img_writers, __ATOMIC_SEQ_CST);
      const uint64_t g2 =
         __atomic_load_n(&set->uab_cs_img_gen, __ATOMIC_SEQ_CST);
      if (w2 != 0 || alloc2 != expected_alloc_id || g1 != g2)
         return false;

      resolved |= set_bloom;
      if (resolved == UINT64_MAX)
         return false;
   }
   if (!allow_empty && resolved == 0)
      return false;

   *bloom_out = resolved;
   return true;
}

bool
hk_sync_resolve_cs_access_img_bloom(uint64_t base_bloom,
                                    const struct hk_sync_uab_set_list *uab_sets,
                                    uint64_t *bloom_out)
{
   return resolve_cs_access_images_ex(base_bloom, uab_sets, true, bloom_out,
                                      NULL, 0);
}

bool
hk_sync_cdm_uab_access_disjoint_from_plane_vas(
   const struct hk_cs *cs, const uint64_t *plane_vas, uint8_t plane_va_count,
   uint64_t plane_bloom, uint64_t resolved_access_bloom)
{
   if (!cs || !plane_vas || !plane_va_count || !plane_bloom ||
       plane_bloom == UINT64_MAX || cs->sync.cdm_access_uab_poisoned ||
       cs->sync.cdm_access_uab_img_sets.overflowed ||
       !cs->sync.cdm_access_uab_img_sets.count)
      return false;
   const uint64_t base_bloom =
      cs->sync.cdm_img_access_bloom != UINT64_MAX
         ? (cs->sync.cdm_img_access_bloom | cs->sync.cdm_access_uab_base_bloom)
         : cs->sync.cdm_access_uab_base_bloom;
   const uint64_t hits = plane_bloom & resolved_access_bloom;
   if (!hits || base_bloom == UINT64_MAX || (hits & base_bloom))
      return false;

   struct hk_sync_img_vas acc_vas = {0};
   uint64_t resolved = 0;
   if (!resolve_cs_access_images_ex(base_bloom,
                                    &cs->sync.cdm_access_uab_img_sets, true,
                                    &resolved, &acc_vas, hits) ||
       resolved != resolved_access_bloom)
      return false;

   uint64_t seen_bloom = 0;
   for (uint8_t j = 0; j < plane_va_count; ++j) {
      const uint64_t va = plane_vas[j];
      if (!va)
         return false;
      seen_bloom |= hk_sync_image_bloom(va);
      for (unsigned k = 0; k < ARRAY_SIZE(acc_vas.va) && acc_vas.va[k]; ++k) {
         if (acc_vas.va[k] == va)
            return false;
      }
   }
   return (hits & ~seen_bloom) == 0;
}

void
hk_sync_merge(struct hk_cmd_buffer *cmd, struct hk_cs *into,
              struct hk_cs *from)
{
   struct hk_sync_state *st = &cmd->sync;
   const unsigned sq = hk_sync_sq(from);
   assert(sq == hk_sync_sq(into));
   if (st->lead_ts_vdm == into || st->lead_ts_vdm == from)
      hk_sync_resolve_lead_ts(cmd, false);
   st->epoch++;

   /* A cut at the destination covers its entire earlier subqueue prefix.
    * The destination itself is now ordered by the merged command stream,
    * but earlier commands still need their dependency, including any
    * timestamps the kernel publishes only after command retirement. */
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ], ta[HK_SYNC_NUM_SQ];
   memcpy(dep, from->sync.dep, sizeof(dep));
   memcpy(ta, from->sync.dep_ta, sizeof(ta));
   if (dep[sq].cut == into)
      dep[sq].cut = previous_on_sq(cmd, into);
   if (ta[sq].cut == into)
      ta[sq].cut = previous_on_sq(cmd, into);
   /* Before the dependencies are merged: only one of the two streams may be a
    * transition, whose dependencies do not all start a chain. */
   const uint16_t carry = stream_carry_chains(into) | stream_carry_chains(from);
   stream_wait_frag(into, dep);
   hk_sync_stream_wait(into, ta);
   if (into->sync.brl_transition || from->sync.brl_transition) {
      into->sync.brl_carry = carry;
      into->sync.brl_transition = true;
   }
   into->sync.kind = hk_sync_with_xfer_mem(into->sync.kind | from->sync.kind,
                                           into->type == HK_CS_VDM);
   into->sync.has_fs |= from->sync.has_fs;
   into->sync.reads_images |= from->sync.reads_images;
   into->sync.writes_images |= from->sync.writes_images;
   if (sq == HK_SYNC_CDM)
      dep_max(&into->sync.dep_cdm_vdm_ta, &from->sync.dep_cdm_vdm_ta);
   /* A pure ring-heap-slot reset that takes in other work, such as the query
    * availability written after its render or a query copy, is no longer
    * pure: submission must not defer it behind later CDM work, which may
    * wait for what the other work writes (a WAIT copy polls availability). */
   into->sync.heap_reset_only &= from->sync.heap_reset_only;
   into->sync.depth_only_pre_gfx &= from->sync.depth_only_pre_gfx;
   into->sync.robust_index_pre_gfx &= from->sync.robust_index_pre_gfx;
   into->sync.indirect_vdm_pre_gfx &= from->sync.indirect_vdm_pre_gfx;
   into->robust_index_only &= from->robust_index_only;
   into->sync.pre_gfx_no_img_sync &= from->sync.pre_gfx_no_img_sync;
   if (from->sync.heap_slot) {
      assert(!into->sync.heap_slot ||
             into->sync.heap_slot == from->sync.heap_slot);
      into->sync.heap_slot = from->sync.heap_slot;
   }
   const uint64_t into_att_bloom_before = into->sync.att_bloom;
   into->sync.att_bloom |= from->sync.att_bloom;
   if (into->sync.att_img_dims && from->sync.att_img_dims)
      into->sync.att_img_dims |= from->sync.att_img_dims;
   else if (!into->sync.att_img_dims && !into_att_bloom_before &&
            from->sync.att_img_dims)
      into->sync.att_img_dims = from->sync.att_img_dims;
   else if (!from->sync.att_img_dims && !from->sync.att_bloom &&
            into->sync.att_img_dims)
      ;
   else if (into->sync.att_bloom)
      into->sync.att_img_dims = HK_IMG_DIM_ALL;
   if (sq == HK_SYNC_CDM) {
      if (from->sync.cdm_pure_opt_img_poisoned ||
          from->sync.cdm_pure_opt_img_cmds != from->stats.cmds ||
          into->sync.cdm_pure_opt_img_cmds != into->stats.cmds) {
         into->sync.cdm_pure_opt_img_poisoned = true;
         into->sync.cdm_write_img_bloom = UINT64_MAX;
      } else {
         into->sync.cdm_pure_opt_img_cmds += from->sync.cdm_pure_opt_img_cmds;
         into->sync.cdm_write_img_dims |= from->sync.cdm_write_img_dims;
         if (!into->sync.cdm_write_img_bloom ||
             !from->sync.cdm_write_img_bloom)
            into->sync.cdm_write_img_bloom = UINT64_MAX;
         else
            into->sync.cdm_write_img_bloom |= from->sync.cdm_write_img_bloom;
      }
      const bool uab_cmds_ok =
         from->sync.cdm_img_access_cmds == from->stats.cmds &&
         into->sync.cdm_img_access_cmds == into->stats.cmds;
      const bool into_unknown_non_uab =
         into->sync.cdm_img_access_bloom == UINT64_MAX &&
         into->sync.cdm_access_uab_img_sets.count == 0;
      const bool from_unknown_non_uab =
         from->sync.cdm_img_access_bloom == UINT64_MAX &&
         from->sync.cdm_access_uab_img_sets.count == 0;
      if (from->sync.cdm_access_uab_poisoned ||
          into->sync.cdm_access_uab_poisoned || !uab_cmds_ok ||
          into_unknown_non_uab || from_unknown_non_uab) {
         into->sync.cdm_access_uab_poisoned = true;
      } else {
         if (into->sync.cdm_img_access_bloom != UINT64_MAX)
            into->sync.cdm_access_uab_base_bloom |=
               into->sync.cdm_img_access_bloom;
         if (from->sync.cdm_img_access_bloom != UINT64_MAX)
            into->sync.cdm_access_uab_base_bloom |=
               from->sync.cdm_img_access_bloom;
         into->sync.cdm_access_uab_base_bloom |=
            from->sync.cdm_access_uab_base_bloom;
         if (into->sync.cdm_access_uab_base_bloom == UINT64_MAX ||
             !hk_sync_uab_set_list_merge(&into->sync.cdm_access_uab_img_sets,
                                         &from->sync.cdm_access_uab_img_sets))
            into->sync.cdm_access_uab_poisoned = true;
      }
      if (from->sync.cdm_img_access_cmds != from->stats.cmds ||
          into->sync.cdm_img_access_cmds != into->stats.cmds) {
         into->sync.cdm_img_access_bloom = UINT64_MAX;
         into->sync.cdm_img_access_cmds = 0;
      } else {
         into->sync.cdm_img_access_cmds += from->sync.cdm_img_access_cmds;
         into->sync.cdm_img_access_bloom |= from->sync.cdm_img_access_bloom;
      }
   }
   if (!from->sync.atts_exact ||
       !hk_sync_att_list_union(&into->sync.written_atts,
                               &from->sync.written_atts))
      into->sync.atts_exact = false;
   /* Each side's vertex-half cut already holds for its own draws; later
    * narrowing must hold for both (hk_sync_att_list_intersect() keeps a
    * subset of the true intersection). */
   hk_sync_att_list_intersect(&into->sync.excl_atts, &from->sync.excl_atts);
   into->sync.vtx_img_full |= from->sync.vtx_img_full;
   into->sync.read_img_bloom |= from->sync.read_img_bloom;
   into->m5_read_img_view_bloom |= from->m5_read_img_view_bloom;
   into->sync.read_img_desc_gen = 0;
   into->sync.read_img_def_gen = 0;
   into->sync.att_exact &= from->sync.att_exact;
   if (!into->sync.att_exact || (into->sync.kind & HK_SYNC_GFX_MEM))
      note_non_exact_gfx_vdm(cmd, into);
   struct hk_cs *fb = from->sync.att_barrier_fallback;
   if (fb == into)
      fb = previous_on_sq(cmd, into);
   into->sync.att_barrier_fallback =
      hk_sync_later(into->sync.att_barrier_fallback, fb);
   struct hk_sync_dep cdm_fb = from->sync.cdm_ro_fallback;
   if (sq == HK_SYNC_CDM && cdm_fb.cut == into)
      cdm_fb.cut = previous_on_sq(cmd, into);
   dep_max(&into->sync.cdm_ro_fallback, &cdm_fb);
   take_skip_fallback(cmd, into, from);
   if ((into->sync.usc_inval_elided && !from->sync.usc_inval_elided) ||
       (from->sync.kind & HK_SYNC_GFX_MEM))
      hk_sync_restore_usc_inval(cmd, into);
   if (from->sync.kind & HK_SYNC_GFX_MEM)
      st->usc_inval_vdm = NULL;
   else if (st->usc_inval_vdm == from)
      st->usc_inval_vdm = into->sync.usc_inval_elided ? NULL : into;
   const bool into_had_vtx_images = into->sync.vtx_images;
   const uint8_t into_vtx_dims =
      into_had_vtx_images ? (into->sync.vtx_img_dims ?: HK_IMG_DIM_ALL) : 0;
   const uint8_t from_vtx_dims =
      from->sync.vtx_images ? (from->sync.vtx_img_dims ?: HK_IMG_DIM_ALL) : 0;
   into->sync.vtx_images |= from->sync.vtx_images;
   into->sync.vtx_exec |= from->sync.vtx_exec;
   into->sync.vtx_img_dims = into_vtx_dims | from_vtx_dims;
   struct hk_cs *dim_fb = from->sync.vtx_dim_vdm_fallback;
   if (dim_fb == into)
      dim_fb = previous_on_sq(cmd, into);
   into->sync.vtx_dim_vdm_fallback =
      hk_sync_later(into->sync.vtx_dim_vdm_fallback, dim_fb);
   if (into->sync.vtx_dim_vdm_fallback &&
       ((into_had_vtx_images &&
         (into->sync.vtx_img_dims & ~into_vtx_dims) != 0) ||
        (from->sync.vtx_images &&
         (into->sync.vtx_img_dims & ~from_vtx_dims) != 0) ||
        !hk_sync_stream_readonly_ta_ok(&into->sync))) {
      into->sync.dep_ta[HK_SYNC_VDM].cut = hk_sync_later(
         into->sync.dep_ta[HK_SYNC_VDM].cut, into->sync.vtx_dim_vdm_fallback);
      into->sync.vtx_dim_vdm_fallback = NULL;
   }
   into->sync.vtx_mem |= from->sync.vtx_mem;
   into->sync.vtx_vb |= from->sync.vtx_vb;
   into->sync.vtx_ubo |= from->sync.vtx_ubo;
   into->sync.vtx_indirect |= from->sync.vtx_indirect;
   into->sync.vtx_vb_def_mask = 0;
   into->sync.vtx_ind_def_mask = 0;
   into->sync.vtx_vb_def_gen = 0;
   into->sync.vtx_ind_def_gen = 0;
   hk_sync_reset_vtx_range_checked(&into->sync);
   if (into->type == HK_CS_VDM) {
      usc_inval_update_coverage(into);
      if (into->sync.usc_inval_elided &&
          (!st->usc_inval_vdm || !into->sync.dep[HK_SYNC_VDM].cut ||
           into->sync.dep[HK_SYNC_VDM].cut->sync.seq <
              st->usc_inval_vdm->sync.seq ||
           !usc_inval_waits_covered(into, st->usc_inval_vdm)))
         hk_sync_restore_usc_inval(cmd, into);
   }
   into->sync.vtx_img_bloom |= from->sync.vtx_img_bloom;
   into->sync.xfer_img_bloom |= from->sync.xfer_img_bloom;
   into->sync.dep_ta_img_prior |= from->sync.dep_ta_img_prior;
   into->sync.dep_ta_cdm_img_prior |= from->sync.dep_ta_cdm_img_prior;
   if (into->sync.vtx_img_unsafe || from->sync.vtx_img_unsafe) {
      into->sync.vtx_img_unsafe = true;
      /* Earlier command buffers stay narrowed by excl_atts or vtx_img_dims at
       * submission while either proof holds for the merged stream. */
      if (!hk_sync_stream_readonly_ta_ok(&into->sync)) {
         hk_sync_dep_merge_prior(&into->sync.dep_ta[HK_SYNC_VDM],
                                 into->sync.dep_ta_img_prior, UINT64_MAX);
         into->sync.dep_ta_img_prior = 0;
      }
      into->sync.dep_ta[HK_SYNC_CDM].prior |= into->sync.dep_ta_cdm_img_prior;
      into->sync.dep_ta_cdm_img_prior = 0;
   }

   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      replace_pointer(&st->last[k][sq], from, into);
      replace_pointer(&st->req[k][sq].cut, from, into);
      replace_pointer(&st->pass_req[k][sq].cut, from, into);
   }
   replace_pointer(&st->req_vtx_indirect[sq].cut, from, into);
   replace_pointer(&st->pass_req_vtx_indirect[sq].cut, from, into);
   def_buf_barriers_replace_stream(st, sq, from, into);
   replace_pointer(&st->last_any[sq], from, into);
   replace_pointer(&st->barrier_skip[sq], from, into);
   replace_pointer(&st->internal[sq].cut, from, into);
   replace_pointer(&st->brl_transition_dep[sq].cut, from, into);
   replace_pointer(&st->brl_transition_last[sq], from, into);
   replace_pointer(&st->stamp_copy_after[sq], from, into);
   replace_pointer(&st->pass_heap_last[sq], from, into);
   if (sq == HK_SYNC_VDM) {
      replace_pointer(&st->req_cdm_vdm_ta.cut, from, into);
      replace_pointer(&st->att_barrier_vdm, from, into);
      replace_pointer(&st->att_transition_vdm, from, into);
      frag_img_barriers_replace_stream(st, from, into);
      replace_pointer(&st->last_non_exact_gfx_vdm, from, into);
   } else {
      cdm_ro_img_barriers_replace_stream(st, from, into);
      replace_pointer(&st->cdm_att_transition_cdm, from, into);
   }
   for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs)
      replace_pointer(&st->last_heap_slot[hs][sq], from, into);
   records_replace_stream(cmd, from, into, false);
   xfer_replace_stream(st, from, into);

   list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
      if (it != into && it != from) {
         replace_pointer(&it->sync.dep[sq].cut, from, into);
         replace_pointer(&it->sync.dep_ta[sq].cut, from, into);
         if (sq == HK_SYNC_VDM)
            replace_pointer(&it->sync.dep_cdm_vdm_ta.cut, from, into);
         replace_pointer(&it->sync.prev_mem, from, into);
         replace_pointer(&it->sync.skip_fallback[sq], from, into);
         if (sq == HK_SYNC_CDM) {
            replace_pointer(&it->sync.cdm_ro_fallback.cut, from, into);
            replace_pointer(&it->sync.ta_cdm_covered, from, into);
            replace_pointer(&it->sync.frag_cdm_covered, from, into);
         } else {
            replace_pointer(&it->sync.att_barrier_fallback, from, into);
            replace_pointer(&it->sync.frag_vdm_mem_covered, from, into);
            replace_pointer(&it->sync.usc_inval_anchor, from, into);
         }
      }
   }
}

static bool
sync_cs_in_set(const struct hk_cs *cs, struct hk_cs *const *set, unsigned count)
{
   if (!cs)
      return false;
   for (unsigned i = 0; i < count; ++i) {
      if (set[i] == cs)
         return true;
   }
   return false;
}

/* Replace a contiguous run of VDM streams old_vdms[0..old_count-1] in
 * cmd->control_streams with freshly recorded tail VDM streams
 * new_vdms[0..new_count-1] (new_count < old_count).
 *
 * When saved_sync is NULL, old_vdms[] sit at the tail immediately ahead of
 * new_vdms[]. When saved_sync is non-NULL, old_vdms[] sit ahead of intervening
 * streams in cmd->control_streams: cmd->sync is restored from *saved_sync
 * (keeping the advanced next_seq), new_vdms[] are spliced in-place ahead of
 * old_vdms[0] using strictly monotonic seq slots from old_vdms[], and every
 * downstream stream and sync-state pointer into old_vdms[] is upgraded to
 * new_vdms[new_count - 1]. */
void
hk_sync_replace_vdm_run(struct hk_cmd_buffer *cmd,
                        struct hk_cs *const *old_vdms, unsigned old_count,
                        struct hk_cs *const *new_vdms, unsigned new_count,
                        const struct hk_sync_state *saved_sync,
                        size_t saved_pass_records_size)
{
   assert(old_count > 0 && new_count > 0);
   struct hk_sync_state *st = &cmd->sync;
   const bool in_place = saved_sync != NULL;
   if (in_place) {
      assert(new_count < old_count);
      const uint32_t cur_next_seq = st->next_seq;
      const bool new_has_elided = st->has_usc_inval_elided;
      *st = *saved_sync;
      st->next_seq = cur_next_seq;
      st->has_usc_inval_elided |= new_has_elided;
   }

   struct hk_cs *first_old = old_vdms[0];
   struct hk_cs *prev_vdm = previous_on_sq(cmd, first_old);
   struct hk_cs *prev_mem = first_old->sync.prev_mem;
   struct hk_cs *last_new = new_vdms[new_count - 1];

   st->epoch++;

   struct hk_sync_dep merged_dep[HK_SYNC_NUM_SQ] = {0};
   struct hk_sync_dep merged_ta[HK_SYNC_NUM_SQ] = {0};
   bool any_old_usc_inval = false;
   for (unsigned i = 0; i < old_count; ++i) {
      const struct hk_cs *o = old_vdms[i];
      assert(o->type == HK_CS_VDM);
      any_old_usc_inval |= !o->sync.usc_inval_elided;

      struct hk_sync_dep dep[HK_SYNC_NUM_SQ], ta[HK_SYNC_NUM_SQ];
      memcpy(dep, o->sync.dep, sizeof(dep));
      memcpy(ta, o->sync.dep_ta, sizeof(ta));
      if (sync_cs_in_set(dep[HK_SYNC_VDM].cut, old_vdms, old_count))
         dep[HK_SYNC_VDM].cut = prev_vdm;
      if (sync_cs_in_set(ta[HK_SYNC_VDM].cut, old_vdms, old_count))
         ta[HK_SYNC_VDM].cut = prev_vdm;
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         dep_max(&merged_dep[sq], &dep[sq]);
         dep_max(&merged_ta[sq], &ta[sq]);
         if (o->sync.skip_fallback[sq] &&
             (sq != HK_SYNC_VDM ||
              !sync_cs_in_set(o->sync.skip_fallback[sq], old_vdms, old_count))) {
            merged_dep[sq].cut =
               hk_sync_later(merged_dep[sq].cut, o->sync.skip_fallback[sq]);
         }
      }
      if (o->sync.att_barrier_fallback &&
          !sync_cs_in_set(o->sync.att_barrier_fallback, old_vdms, old_count)) {
         merged_dep[HK_SYNC_VDM].cut =
            hk_sync_later(merged_dep[HK_SYNC_VDM].cut,
                          o->sync.att_barrier_fallback);
      }
      if (o->sync.cdm_ro_fallback.cut || o->sync.cdm_ro_fallback.prior)
         dep_max(&merged_dep[HK_SYNC_CDM], &o->sync.cdm_ro_fallback);
   }

   if (sync_cs_in_set(st->usc_inval_vdm, old_vdms, old_count))
      st->usc_inval_vdm = NULL;

   for (unsigned b = 0; b < new_count; ++b) {
      struct hk_cs *n = new_vdms[b];
      assert(n->type == HK_CS_VDM);
      if (in_place) {
         list_del(&n->node);
         list_addtail(&n->node, &first_old->node);
         n->sync.seq = old_vdms[old_count - new_count + b]->sync.seq;
         memset(n->sync.dep, 0, sizeof(n->sync.dep));
         memset(n->sync.dep_ta, 0, sizeof(n->sync.dep_ta));
         memset(n->sync.skip_fallback, 0, sizeof(n->sync.skip_fallback));
         n->sync.att_barrier_fallback = NULL;
         n->sync.cdm_ro_fallback = (struct hk_sync_dep){0};
         n->sync.prev_mem = prev_mem;
         n->sync.frag_vdm_mem_covered = prev_mem;
         n->sync.frag_cdm_covered = NULL;
         n->sync.ta_cdm_covered = NULL;
         memset(n->sync.frag_prior_covered, 0,
                sizeof(n->sync.frag_prior_covered));
         memset(n->sync.ta_prior_covered, 0, sizeof(n->sync.ta_prior_covered));
         n->sync.frag_carry_covered = 0;
         n->sync.ta_carry_covered = 0;
      } else {
         if (sync_cs_in_set(n->sync.dep[HK_SYNC_VDM].cut, old_vdms, old_count))
            n->sync.dep[HK_SYNC_VDM].cut = prev_vdm;
         if (sync_cs_in_set(n->sync.dep_ta[HK_SYNC_VDM].cut, old_vdms,
                            old_count))
            n->sync.dep_ta[HK_SYNC_VDM].cut = prev_vdm;
         if (sync_cs_in_set(n->sync.att_barrier_fallback, old_vdms, old_count))
            n->sync.att_barrier_fallback = prev_vdm;
         if (sync_cs_in_set(n->sync.skip_fallback[HK_SYNC_VDM], old_vdms,
                            old_count))
            n->sync.skip_fallback[HK_SYNC_VDM] = prev_vdm;
         if (sync_cs_in_set(n->sync.prev_mem, old_vdms, old_count))
            n->sync.prev_mem = prev_mem;
         if (sync_cs_in_set(n->sync.frag_vdm_mem_covered, old_vdms, old_count))
            n->sync.frag_vdm_mem_covered = prev_mem;
      }

      stream_wait_frag(n, merged_dep);
      hk_sync_stream_wait(n, merged_ta);
      usc_inval_update_coverage(n);
      if (n->sync.usc_inval_elided) {
         if (any_old_usc_inval || !st->usc_inval_vdm ||
             st->usc_inval_vdm->sync.seq >= n->sync.seq ||
             !n->sync.dep[HK_SYNC_VDM].cut ||
             n->sync.dep[HK_SYNC_VDM].cut->sync.seq <
                st->usc_inval_vdm->sync.seq ||
             !usc_inval_waits_covered(n, st->usc_inval_vdm)) {
            hk_sync_restore_usc_inval(cmd, n);
         } else {
            n->sync.usc_inval_anchor = st->usc_inval_vdm;
         }
      }

      if (in_place && (!n->sync.att_exact || (n->sync.kind & HK_SYNC_GFX_MEM)))
         note_non_exact_gfx_vdm(cmd, n);
   }

   if (in_place) {
      for (struct list_head *node = old_vdms[old_count - 1]->node.next;
           node != &cmd->control_streams; node = node->next) {
         struct hk_cs *it = list_entry(node, struct hk_cs, node);
         for (unsigned i = 0; i < old_count; ++i) {
            struct hk_cs *o = old_vdms[i];
            replace_pointer(&it->sync.dep[HK_SYNC_VDM].cut, o, last_new);
            replace_pointer(&it->sync.dep_ta[HK_SYNC_VDM].cut, o, last_new);
            replace_pointer(&it->sync.dep_cdm_vdm_ta.cut, o, last_new);
            replace_pointer(&it->sync.prev_mem, o, last_new);
            replace_pointer(&it->sync.skip_fallback[HK_SYNC_VDM], o, last_new);
            replace_pointer(&it->sync.att_barrier_fallback, o, last_new);
            replace_pointer(&it->sync.frag_vdm_mem_covered, o, last_new);
         }
         if (it->type == HK_CS_VDM) {
            usc_inval_update_coverage(it);
            if (it->sync.usc_inval_elided) {
               struct hk_cs *anchor = it->sync.usc_inval_anchor;
               const bool anchor_was_old =
                  sync_cs_in_set(anchor, old_vdms, old_count);
               if (anchor_was_old)
                  anchor = last_new;
               bool anchor_ok = anchor && !anchor->sync.usc_inval_elided;
               if (anchor_ok && anchor_was_old) {
                  struct hk_cs *v_ta = anchor->sync.dep_ta[HK_SYNC_VDM].cut;
                  anchor_ok =
                     anchor->sync.kind == HK_SYNC_GFX &&
                     !anchor->sync.brl_transition &&
                     !(anchor->sync.kind & HK_SYNC_GFX_MEM) &&
                     (!anchor->sync.prev_mem ||
                      (v_ta && v_ta->sync.frag_vdm_mem_covered &&
                       v_ta->sync.frag_vdm_mem_covered->sync.seq >=
                          anchor->sync.prev_mem->sync.seq));
               }
               if (anchor_ok &&
                   it->sync.dep[HK_SYNC_VDM].cut &&
                   it->sync.dep[HK_SYNC_VDM].cut->sync.seq >=
                      anchor->sync.seq &&
                   usc_inval_waits_covered(it, anchor)) {
                  it->sync.usc_inval_anchor = anchor;
               } else {
                  hk_sync_restore_usc_inval(cmd, it);
               }
            }
         }
      }
   }

   for (unsigned i = 0; i < old_count; ++i) {
      struct hk_cs *o = old_vdms[i];
      if (st->lead_ts_vdm == o) {
         st->lead_ts_vdm = NULL;
         memset(st->lead_ts_dep, 0, sizeof(st->lead_ts_dep));
      } else if (st->lead_ts_vdm) {
         replace_pointer(&st->lead_ts_dep[HK_SYNC_VDM].cut, o, last_new);
      }
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         replace_pointer(&st->last[k][HK_SYNC_VDM], o, last_new);
         replace_pointer(&st->req[k][HK_SYNC_VDM].cut, o, last_new);
         replace_pointer(&st->pass_req[k][HK_SYNC_VDM].cut, o, last_new);
      }
      replace_pointer(&st->req_vtx_indirect[HK_SYNC_VDM].cut, o, last_new);
      replace_pointer(&st->pass_req_vtx_indirect[HK_SYNC_VDM].cut, o, last_new);
      replace_pointer(&st->req_cdm_vdm_ta.cut, o, last_new);
      def_buf_barriers_replace_stream(st, HK_SYNC_VDM, o, last_new);
      replace_pointer(&st->last_any[HK_SYNC_VDM], o, last_new);
      replace_pointer(&st->barrier_skip[HK_SYNC_VDM], o, last_new);
      replace_pointer(&st->internal[HK_SYNC_VDM].cut, o, last_new);
      replace_pointer(&st->brl_transition_dep[HK_SYNC_VDM].cut, o, last_new);
      replace_pointer(&st->brl_transition_last[HK_SYNC_VDM], o, last_new);
      replace_pointer(&st->stamp_copy_after[HK_SYNC_VDM], o, last_new);
      replace_pointer(&st->pass_heap_last[HK_SYNC_VDM], o, last_new);
      replace_pointer(&st->pass_vdm, o, last_new);
      replace_pointer(&st->pass_tile_first, o, last_new);
      replace_pointer(&st->pass_tile_last, o, last_new);
      replace_pointer(&st->suspended_last, o, last_new);
      replace_pointer(&st->att_barrier_vdm, o, last_new);
      replace_pointer(&st->att_transition_vdm, o, last_new);
      frag_img_barriers_replace_stream(st, o, last_new);
      replace_pointer(&st->last_non_exact_gfx_vdm, o, last_new);
      if (st->usc_inval_vdm == o)
         st->usc_inval_vdm = NULL;
      for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs)
         replace_pointer(&st->last_heap_slot[hs][HK_SYNC_VDM], o, last_new);
      xfer_replace_stream(st, o, last_new);
      records_replace_stream(cmd, o, last_new, true);
      for (unsigned d = 0; d < cmd->state.deferred_clear_count; ++d) {
         replace_pointer(
            &cmd->state.deferred_clear[d].gfx_dep[HK_SYNC_VDM].cut, o,
            last_new);
      }
      for (unsigned d = 0; d < cmd->state.evicted_carry_clear_count; ++d) {
         replace_pointer(
            &cmd->state.evicted_carry_clears[d].gfx_dep[HK_SYNC_VDM].cut, o,
            last_new);
      }
   }

   if (in_place && cmd->sync_pass_records.size > saved_pass_records_size) {
      const size_t rec_sz = sizeof(struct hk_sync_pass_record);
      const unsigned old_recs = saved_pass_records_size / rec_sz;
      const unsigned new_recs =
         (cmd->sync_pass_records.size - saved_pass_records_size) / rec_sz;
      if (new_recs <= HK_MAX_DEFERRED_CLEARS * 2u) {
         struct hk_sync_pass_record *recs = cmd->sync_pass_records.data;
         struct hk_sync_pass_record tmp[HK_MAX_DEFERRED_CLEARS * 2u];
         memcpy(tmp, &recs[old_recs], new_recs * rec_sz);
         unsigned ins = old_recs;
         for (unsigned r = 0; r < old_recs; ++r) {
            if (recs[r].last &&
                recs[r].last->sync.seq >= new_vdms[0]->sync.seq) {
               ins = r;
               break;
            }
         }
         if (ins < old_recs && recs[ins].last->sync.seq <= last_new->sync.seq)
            cmd->sync_pass_records_monotonic = false;
         if (ins < old_recs) {
            memmove(&recs[ins + new_recs], &recs[ins],
                    (old_recs - ins) * rec_sz);
         }
         memcpy(&recs[ins], tmp, new_recs * rec_sz);
      } else {
         cmd->sync_pass_records_monotonic = false;
      }
   }
}

void
hk_sync_replace_tail_vdms(struct hk_cmd_buffer *cmd,
                          struct hk_cs *const *old_vdms, unsigned old_count,
                          struct hk_cs *const *new_vdms, unsigned new_count)
{
   hk_sync_replace_vdm_run(cmd, old_vdms, old_count, new_vdms, new_count, NULL,
                           0);
}

static void
hoist_merge_a_transitive(struct hk_sync_dep dst[HK_SYNC_NUM_SQ],
                         const struct hk_sync_dep src[HK_SYNC_NUM_SQ])
{
   hk_sync_dep_merge_prior(&dst[HK_SYNC_VDM], src[HK_SYNC_VDM].prior,
                           src[HK_SYNC_VDM].rpack_vdm_img_bloom);
   dst[HK_SYNC_CDM].cut =
      hk_sync_later(dst[HK_SYNC_CDM].cut, src[HK_SYNC_CDM].cut);
   hk_sync_dep_merge_prior(&dst[HK_SYNC_CDM], src[HK_SYNC_CDM].prior,
                           src[HK_SYNC_CDM].rpack_vdm_img_bloom);
}

static bool
hoist_in_prefix(struct hk_cs *const *hoisted, unsigned limit,
                const struct hk_cs *cs)
{
   for (unsigned i = 0; i < limit; ++i) {
      if (hoisted[i] == cs)
         return true;
   }
   return false;
}

void
hk_sync_hoist_vdm_before(struct hk_cmd_buffer *cmd, struct hk_cs *a,
                         struct hk_cs *const *hoisted, unsigned count,
                         struct hk_cs *c)
{
   if (!cmd || !a || !hoisted || !count || !c)
      return;

   struct hk_sync_state *st = &cmd->sync;
   assert(a->type == HK_CS_VDM && c->type == HK_CS_VDM);

   if (st->lead_ts_vdm == a || st->lead_ts_vdm == c ||
       hoist_in_prefix(hoisted, count, st->lead_ts_vdm))
      hk_sync_resolve_lead_ts(cmd, false);

   struct hk_cs *const prev_vdm = previous_on_sq(cmd, a);

   if (a->sync.usc_inval_elided)
      hk_sync_restore_usc_inval(cmd, a);
   if (st->usc_inval_vdm == a || st->usc_inval_vdm == c)
      st->usc_inval_vdm = NULL;

   uint32_t seq_slots[HK_VDM_HOIST_MAX_INTERVENING + 1];
   assert(count <= HK_VDM_HOIST_MAX_INTERVENING);
   seq_slots[0] = a->sync.seq;

   for (unsigned i = 0; i < count; ++i) {
      struct hk_cs *b = hoisted[i];
      assert(b->type == HK_CS_VDM);
      seq_slots[i + 1] = b->sync.seq;

      if (b->sync.usc_inval_elided)
         hk_sync_restore_usc_inval(cmd, b);
      if (st->usc_inval_vdm == b)
         st->usc_inval_vdm = NULL;

      /* In the prefix model, a cut at `a` covered all VDM work <= prev_vdm
       * plus `a` (and transitively `a`'s prior/CDM waits on both its 3D and TA
       * halves). Since `b` is data-independent of `a`, keep the wait on
       * `prev_vdm` and `a`'s transitive prior/CDM waits. A cut at an earlier
       * hoisted stream `b_j` still covers `prev_vdm`, so preserve `a`'s
       * transitive prior/CDM waits too. */
      if (b->sync.dep[HK_SYNC_VDM].cut == a) {
         b->sync.dep[HK_SYNC_VDM].cut = prev_vdm;
         hoist_merge_a_transitive(b->sync.dep, a->sync.dep);
         hoist_merge_a_transitive(b->sync.dep, a->sync.dep_ta);
      } else if (hoist_in_prefix(hoisted, i, b->sync.dep[HK_SYNC_VDM].cut)) {
         hoist_merge_a_transitive(b->sync.dep, a->sync.dep);
         hoist_merge_a_transitive(b->sync.dep, a->sync.dep_ta);
      }

      if (b->sync.dep_ta[HK_SYNC_VDM].cut == a) {
         b->sync.dep_ta[HK_SYNC_VDM].cut = prev_vdm;
         hoist_merge_a_transitive(b->sync.dep_ta, a->sync.dep);
         hoist_merge_a_transitive(b->sync.dep_ta, a->sync.dep_ta);
      } else if (hoist_in_prefix(hoisted, i, b->sync.dep_ta[HK_SYNC_VDM].cut)) {
         hoist_merge_a_transitive(b->sync.dep_ta, a->sync.dep);
         hoist_merge_a_transitive(b->sync.dep_ta, a->sync.dep_ta);
      }

      replace_pointer(&b->sync.att_barrier_fallback, a, prev_vdm);
      replace_pointer(&b->sync.skip_fallback[HK_SYNC_VDM], a, prev_vdm);
      replace_pointer(&b->sync.prev_mem, a, a->sync.prev_mem);
      replace_pointer(&b->sync.frag_vdm_mem_covered, a,
                      a->sync.frag_vdm_mem_covered);
   }

   /* Rewrite cuts on `c` that named `a` to `prev_vdm` before moving `hoisted`
    * ahead of `a`, so merging `c` into `a` does not spuriously make `a+c` (or
    * its vertex half) wait on `hoisted[count - 1]` when `c` did not. */
   if (c->sync.dep[HK_SYNC_VDM].cut == a) {
      c->sync.dep[HK_SYNC_VDM].cut = prev_vdm;
      hoist_merge_a_transitive(c->sync.dep, a->sync.dep);
      hoist_merge_a_transitive(c->sync.dep, a->sync.dep_ta);
   }
   if (c->sync.dep_ta[HK_SYNC_VDM].cut == a) {
      c->sync.dep_ta[HK_SYNC_VDM].cut = prev_vdm;
      hoist_merge_a_transitive(c->sync.dep_ta, a->sync.dep);
      hoist_merge_a_transitive(c->sync.dep_ta, a->sync.dep_ta);
   }
   replace_pointer(&c->sync.att_barrier_fallback, a, prev_vdm);
   replace_pointer(&c->sync.skip_fallback[HK_SYNC_VDM], a, prev_vdm);
   replace_pointer(&c->sync.prev_mem, a, a->sync.prev_mem);
   replace_pointer(&c->sync.frag_vdm_mem_covered, a,
                   a->sync.frag_vdm_mem_covered);

   /* Move hoisted[0..count-1] in order immediately before `a`, preserving
    * strictly monotonic sync.seq within the [a .. hoisted[count-1]] span
    * without disturbing any stream outside [a .. c]. */
   for (unsigned i = 0; i < count; ++i) {
      struct hk_cs *b = hoisted[i];
      list_del(&b->node);
      list_addtail(&b->node, &a->node);
      b->sync.seq = seq_slots[i];
   }
   a->sync.seq = seq_slots[count];

   /* Any downstream stream (or CB-tail sync state) that pointed to a hoisted
    * stream B_j previously waited on `{<= prev_vdm, a, B_1..B_j}`. Because `a`
    * now sits after `B_1..B_k`, upgrade every such reference to `a`. */
   for (struct list_head *n = c->node.next; n != &cmd->control_streams;
        n = n->next) {
      struct hk_cs *it = list_entry(n, struct hk_cs, node);
      for (unsigned i = 0; i < count; ++i) {
         struct hk_cs *b = hoisted[i];
         replace_pointer(&it->sync.dep[HK_SYNC_VDM].cut, b, a);
         replace_pointer(&it->sync.dep_ta[HK_SYNC_VDM].cut, b, a);
         replace_pointer(&it->sync.dep_cdm_vdm_ta.cut, b, a);
         replace_pointer(&it->sync.prev_mem, b, a);
         replace_pointer(&it->sync.skip_fallback[HK_SYNC_VDM], b, a);
         replace_pointer(&it->sync.att_barrier_fallback, b, a);
         replace_pointer(&it->sync.frag_vdm_mem_covered, b, a);
      }
      if (it->type == HK_CS_VDM && it->sync.usc_inval_elided)
         hk_sync_restore_usc_inval(cmd, it);
   }

   for (unsigned i = 0; i < count; ++i) {
      struct hk_cs *b = hoisted[i];
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         replace_pointer(&st->last[k][HK_SYNC_VDM], b, a);
         replace_pointer(&st->req[k][HK_SYNC_VDM].cut, b, a);
         replace_pointer(&st->pass_req[k][HK_SYNC_VDM].cut, b, a);
      }
      replace_pointer(&st->req_vtx_indirect[HK_SYNC_VDM].cut, b, a);
      replace_pointer(&st->pass_req_vtx_indirect[HK_SYNC_VDM].cut, b, a);
      replace_pointer(&st->req_cdm_vdm_ta.cut, b, a);
      def_buf_barriers_replace_stream(st, HK_SYNC_VDM, b, a);
      replace_pointer(&st->last_any[HK_SYNC_VDM], b, a);
      replace_pointer(&st->barrier_skip[HK_SYNC_VDM], b, a);
      replace_pointer(&st->internal[HK_SYNC_VDM].cut, b, a);
      replace_pointer(&st->brl_transition_dep[HK_SYNC_VDM].cut, b, a);
      replace_pointer(&st->brl_transition_last[HK_SYNC_VDM], b, a);
      replace_pointer(&st->stamp_copy_after[HK_SYNC_VDM], b, a);
      replace_pointer(&st->pass_heap_last[HK_SYNC_VDM], b, a);
      replace_pointer(&st->att_barrier_vdm, b, a);
      replace_pointer(&st->att_transition_vdm, b, a);
      frag_img_barriers_replace_stream(st, b, a);
      replace_pointer(&st->last_non_exact_gfx_vdm, b, a);
      for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs)
         replace_pointer(&st->last_heap_slot[hs][HK_SYNC_VDM], b, a);
      xfer_replace_stream(st, b, a);
   }

   cmd->sync_pass_records_monotonic = false;
   st->epoch++;
}

void
hk_sync_hoist_cdm_before_vdm(struct hk_cmd_buffer *cmd, struct hk_cs *vdm_cs,
                             struct hk_cs *cdm_cs)
{
   if (!cmd || !vdm_cs || !cdm_cs)
      return;

   struct hk_sync_state *st = &cmd->sync;
   assert(vdm_cs->type == HK_CS_VDM && cdm_cs->type == HK_CS_CDM);
   assert(vdm_cs->node.next == &cdm_cs->node);
#ifndef NDEBUG
   for (struct list_head *n = cdm_cs->node.next; n != &cmd->control_streams;
        n = n->next) {
      const struct hk_cs *tail_cs = list_entry(n, struct hk_cs, node);
      assert(tail_cs->type == HK_CS_CDM);
   }
#endif
   assert(vdm_cs->sync.pre_count == 0);

   if (st->lead_ts_vdm == vdm_cs)
      hk_sync_resolve_lead_ts(cmd, false);

   struct hk_cs *const prev_vdm = previous_on_sq(cmd, vdm_cs);

   if (vdm_cs->sync.usc_inval_elided)
      hk_sync_restore_usc_inval(cmd, vdm_cs);
   st->usc_inval_vdm = NULL;

   /* In the prefix model, a cut at `vdm_cs` covered all VDM work <= prev_vdm
    * plus `vdm_cs` (and transitively `vdm_cs`'s prior/CDM waits on both its 3D
    * and TA halves). Since the caller proved `cdm_cs` is data-independent of
    * `vdm_cs`, rewrite a cut on `vdm_cs` to `prev_vdm` while preserving
    * `vdm_cs`'s transitive prior/CDM waits. */
   if (cdm_cs->sync.dep[HK_SYNC_VDM].cut == vdm_cs) {
      cdm_cs->sync.dep[HK_SYNC_VDM].cut = prev_vdm;
      hoist_merge_a_transitive(cdm_cs->sync.dep, vdm_cs->sync.dep);
      hoist_merge_a_transitive(cdm_cs->sync.dep, vdm_cs->sync.dep_ta);
   }
   if (cdm_cs->sync.dep_ta[HK_SYNC_VDM].cut == vdm_cs) {
      cdm_cs->sync.dep_ta[HK_SYNC_VDM].cut = prev_vdm;
      hoist_merge_a_transitive(cdm_cs->sync.dep_ta, vdm_cs->sync.dep);
      hoist_merge_a_transitive(cdm_cs->sync.dep_ta, vdm_cs->sync.dep_ta);
   }
   if (cdm_cs->sync.dep_cdm_vdm_ta.cut == vdm_cs) {
      cdm_cs->sync.dep_cdm_vdm_ta.cut = prev_vdm;
      hoist_merge_a_transitive(cdm_cs->sync.dep, vdm_cs->sync.dep);
      hoist_merge_a_transitive(cdm_cs->sync.dep, vdm_cs->sync.dep_ta);
   }
   replace_pointer(&cdm_cs->sync.att_barrier_fallback, vdm_cs, prev_vdm);
   replace_pointer(&cdm_cs->sync.vtx_dim_vdm_fallback, vdm_cs, prev_vdm);
   replace_pointer(&cdm_cs->sync.skip_fallback[HK_SYNC_VDM], vdm_cs, prev_vdm);
   replace_pointer(&cdm_cs->sync.prev_mem, vdm_cs, vdm_cs->sync.prev_mem);
   replace_pointer(&cdm_cs->sync.frag_vdm_mem_covered, vdm_cs,
                   vdm_cs->sync.frag_vdm_mem_covered);

   /* Move `cdm_cs` immediately before `vdm_cs` and keep list/seq order
    * strictly monotonic while leaving `vdm_cs->sync.seq - 1` free for any
    * pre-graphics stream of a merged continuation (so hk_sync_merge_rendering()
    * sets `pass_start_seq = vdm_cs->sync.seq - 2 >= cdm_cs->sync.seq`). */
   const uint32_t vdm_old_seq = vdm_cs->sync.seq;
   list_del(&cdm_cs->node);
   list_addtail(&cdm_cs->node, &vdm_cs->node);
   cdm_cs->sync.seq = vdm_old_seq;
   st->next_seq = MAX2(st->next_seq + 1, vdm_old_seq + 2);
   vdm_cs->sync.seq = st->next_seq;

   /* Order both halves of `vdm_cs` after `cdm_cs` so any continuation merged
    * into `vdm_cs` observes the hoisted compute writes. */
   vdm_cs->sync.dep[HK_SYNC_CDM].cut =
      hk_sync_later(vdm_cs->sync.dep[HK_SYNC_CDM].cut, cdm_cs);
   vdm_cs->sync.dep_ta[HK_SYNC_CDM].cut =
      hk_sync_later(vdm_cs->sync.dep_ta[HK_SYNC_CDM].cut, cdm_cs);
   usc_inval_update_coverage(vdm_cs);

   cmd->sync_pass_records_monotonic = false;
   st->epoch++;
}

/*
 * Timestamps. vkCmdWriteTimestamp2 (Vulkan 1.3, 17.5) defines an execution
 * dependency whose first scope is all earlier commands in the given stage
 * and whose second scope is the timestamp write itself. TOP_OF_PIPE in a
 * first scope is NONE, so such a stamp may be taken at any time; it becomes
 * the start stamp of the next command, except on chips whose start stamps
 * latch before a command's waits (start_stamps_ordered()), where it ends the
 * last command like any other stamp. Every other stage orders the stamp
 * after earlier work of its class, and the stamp becomes the end stamp of
 * the last command, which is then ordered after that work.
 *
 * A later stamp with a first scope must not read a lower value than an
 * earlier stamp, since the earlier write is in its scope. A pending
 * top-of-pipe stamp is therefore resolved before any dependent stamp.
 */
/* Whether a timestamp on a compute command is ordered against earlier compute
 * commands by the logical compute subqueue alone: exact-prior barriers on
 * native AGX3 and M5 parts, while the kernel runs a queue's compute commands
 * on one firmware channel. With DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL an
 * earlier compute command the stamp's command does not wait for may still be
 * running on another channel when the stamp is written. */
static inline bool
cdm_stamp_queue_ordered(const struct hk_device *dev)
{
   const uint64_t features = dev->dev.params.features;
   return agx_chip_is_admitted(dev->dev.chip) &&
          (features & DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS) &&
          !(features & DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL);
}

/* Whether the kernel writes command timestamps on the host when it retires
 * the command, which is what DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS exists for. A
 * compute command that reads such a stamp before its writer has retired gets
 * no DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS (hk_query_stamps_conflict()), and the
 * kernel holds it, and every later command of the queue, until the writer is
 * retired and its stamps are published: the compute queue drains to the
 * host. */
static inline bool
stamps_host_published(const struct hk_device *dev)
{
   return dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
}

static inline bool
stamps_host_alias_enabled(const struct hk_device *dev)
{
   return dev && dev->ts_alias_pack_enabled && stamps_host_published(dev);
}

/* Whether attaching an end timestamp directly to compute stream cs and calling
 * stamp_wait(cmd, cs, dep) would retroactively stall work already recorded in
 * cs behind an earlier render or (under COMPUTE_MULTI_CHANNEL) behind an
 * earlier independent compute stream. */
static bool
stamp_wait_delays_cdm(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                      const struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   if (cs->type != HK_CS_CDM || !cs->stats.cmds || cs->stamp_carrier_launch ||
       cmd->sync.pin_cs)
      return false;

   if (dep[HK_SYNC_VDM].cut &&
       !cdm_waits_for_render(cmd, cs, dep[HK_SYNC_VDM].cut))
      return true;

   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if ((dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL) &&
       dep[HK_SYNC_CDM].cut) {
      const struct hk_cs *have = cs->sync.dep[HK_SYNC_CDM].cut;
      if (!have || have == cs || have->sync.seq < dep[HK_SYNC_CDM].cut->sync.seq)
         return true;
   }

   return false;
}

/* An end stamp is written when a command completes, so ordering it after
 * earlier work orders that command's completion: for a render, its fragment
 * half alone. */
static void
stamp_wait(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
           const struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   if (cs->type == HK_CS_CDM) {
      const struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (cdm_stamp_queue_ordered(dev)) {
         /* With exact-prior barriers on non-serialized AGX3 queues (native
          * AGX3 and M5), the logical compute queue already orders GPU commands
          * by their mandatory kick parents. Adding the timestamp's same-CDM
          * prefix also waits for earlier CPU timestamp publication, which
          * serializes otherwise independent timed dispatches. Keep genuine
          * query-memory requirements already present on the stream, and the
          * timestamp's cross-engine scope, unchanged. Exact priors also carry
          * standalone barrier requirements across submissions; legacy kernels
          * retain the original conservative timestamp prefix.
          */
         struct hk_sync_dep timestamp_dep[HK_SYNC_NUM_SQ];
         memcpy(timestamp_dep, dep, sizeof(timestamp_dep));
         timestamp_dep[HK_SYNC_CDM] = (struct hk_sync_dep){0};
         hk_sync_stream_wait(cs, timestamp_dep);
      } else {
         hk_sync_stream_wait(cs, dep);
      }
   } else {
      stream_wait_frag(cs, dep);
   }
}

/* An event set on a command's end stamp (hk_sync_stamp_event()) orders the
 * event after its whole first scope, earlier submissions included: unlike a
 * timestamp, it keeps the same-CDM dependency stamp_wait() drops on
 * exact-prior queues. A primary-queue submission learns that it must wait for
 * the sibling kernel queues only from that dependency's prior, so dropping it
 * would let the event be set before an earlier submission's compute work
 * running on a sibling has completed. A render carrier orders its fragment
 * half, after which the kernel writes every retirement slot. */
static void
event_stamp_wait(struct hk_cs *cs, const struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   if (cs->type == HK_CS_CDM)
      hk_sync_stream_wait(cs, dep);
   else
      stream_wait_frag(cs, dep);
}

/* G17P latches a command's start stamps when the firmware takes the command,
 * before its barriers resolve: a vkCmdResetQueryPool dispatch followed by a
 * full ALL_COMMANDS barrier still overwrites the next render's vertex start
 * stamp most of the time, and dependent start stamps read earlier than the
 * previous end. Only end stamps are ordered after a command's waits, so
 * every stamp rides on a command's end: a top-of-pipe stamp (Vulkan 1.3,
 * 17.5: no first scope) on the end of the last recorded work, which may
 * latch it at any logically later point.
 *
 * M5 latches start stamps the same way: on G17S a top-of-pipe or host stamp
 * after a full ALL_COMMANDS barrier reads a few microseconds before the end
 * stamp written ahead of the barrier. Its end stamps are ordered, so it
 * takes the same end-only path.
 */
static bool
start_stamps_ordered(const struct hk_cmd_buffer *cmd)
{
   return agx_chip_start_stamps_ordered(hk_cmd_buffer_device(cmd)->dev.chip);
}

static struct hk_cs *
last_stream(struct hk_cmd_buffer *cmd)
{
   if (list_is_empty(&cmd->control_streams))
      return NULL;
   return list_last_entry(&cmd->control_streams, struct hk_cs, node);
}

/* Whether tail is the stream of the open pass-merge candidate, still the
 * latest stream with no dependency recorded since the instance ended: a
 * stamp attached to it keeps the candidacy (hk_m5_pass_merge_begin()), a
 * later stream ends it. */
static bool
pass_merge_tail(struct hk_cmd_buffer *cmd, const struct hk_cs *tail)
{
   return unlikely(cmd->pass_merge.valid) && tail &&
          cmd->pass_merge.cs == tail && last_stream(cmd) == tail &&
          cmd->sync.next_seq == cmd->pass_merge.next_seq;
}

/* A compute stream that carries timestamps alone, or copies them: it waits
 * like work of every class, and only query commands and later timestamps
 * wait for it (HK_SYNC_STAMP). */
static struct hk_cs *
timestamp_only_stream(struct hk_cmd_buffer *cmd,
                      const struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   const uint16_t kind = cmd->sync.kind_override;
   cmd->sync.kind_override = HK_SYNC_STAMP;
   struct hk_cs *cs = hk_sync_get_cs_after(cmd, dep);
   cmd->sync.kind_override = kind;
   return cs;
}

/* Whether the end stamp of tail, the latest stream, also gives a timestamp
 * recorded now whose own first scope is dep (hk_sync_src_dep() with tail as
 * self): a command carrying that stamp alone would wait for nothing tail
 * does not, tail itself aside, so its stamp could be latched no earlier.
 * Copying tail's value is then a valid result for it, and later than every
 * earlier stamp, which is in dep or at most tail's. */
static bool
stamp_covered(struct hk_cmd_buffer *cmd, struct hk_cs *tail,
              const struct hk_sync_dep dep[HK_SYNC_NUM_SQ])
{
   const struct hk_sync_state *st = &cmd->sync;
   if (st->in_pass || st->internal_active || st->brl_transition_active)
      return false;

   /* What hk_sync_stream_created() adds for such a command: the recorded
    * requirements of every class. */
   struct hk_sync_dep need[HK_SYNC_NUM_SQ];
   req_for_kinds(cmd, HK_SYNC_STAMP, need);

   /* And at submission the requirements earlier command buffers carry into
    * every class (stream_carry()). tail takes those of fewer classes unless
    * it waits for the whole earlier prefix, which covers them. */
   const bool carried =
      !(full_kinds(HK_SYNC_STAMP) & ~stream_carry(tail));

   /* On exact-prior native AGX3/M5 queues, stamp_wait() leaves a compute
    * stream's same-subqueue CDM wait unset because the logical compute queue
    * already orders GPU execution after every earlier CDM command. tail is the
    * latest stream in the command buffer, so its end stamp already covers the
    * compute subqueue; VDM dependencies are still checked in full. */
   const bool cdm_ordered =
      tail->type == HK_CS_CDM &&
      cdm_stamp_queue_ordered(hk_cmd_buffer_device(cmd));

   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (sq == HK_SYNC_CDM && cdm_ordered)
         continue;

      const struct hk_sync_dep *have = &tail->sync.dep[sq];
      dep_max(&need[sq], &dep[sq]);

      if (need[sq].prior & ~hk_sync_prior_cover(have->prior))
         return false;
      if (!carried && (have->prior & HK_SYNC_STREAM_KINDS) !=
                         HK_SYNC_STREAM_KINDS)
         return false;

      /* A wait on tail's own prefix is a wait on the streams before it. */
      struct hk_cs *cut = need[sq].cut;
      if (cut == tail)
         cut = previous_on_sq(cmd, tail);
      if (cut && (!have->cut || cut->sync.seq > have->cut->sync.seq))
         return false;
   }

   return true;
}

/* Whether cs holds nothing but timestamps and timestamp copies. */
static bool
stamp_only(const struct hk_cs *cs)
{
   return !cs->sync.heap_reset_only && !(cs->sync.kind & HK_SYNC_ALL);
}

/* Whether tail ends HK_SYNC_STAMP_CARRIER_RUN timestamp streams in a row:
 * streams created for timestamps alone (timestamp_only_stream()), each
 * carrying one. Where a carrier needs an executable store
 * (stamp_carrier_launch()), the store's launch adds its own kinds, so
 * stamp_only() does not tell a carrier there. */
static bool
stamp_carrier_run_full(struct hk_cmd_buffer *cmd, struct hk_cs *tail)
{
   unsigned n = 0;
   for (struct hk_cs *cs = tail;
        cs && cs->type == HK_CS_CDM && (cs->sync.kind & HK_SYNC_STAMP) &&
        cs->timestamp.end.handle;
        cs = cs->node.prev == &cmd->control_streams
                ? NULL
                : list_entry(cs->node.prev, struct hk_cs, node)) {
      if (++n >= HK_SYNC_STAMP_CARRIER_RUN)
         return true;
   }
   return false;
}

/* Record the pending copies in cs, a timestamp-only compute stream that
 * follows the streams they read. The launch keeps it a timestamp stream. */
static void
stamp_copies_record(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_sync_state *st = &cmd->sync;
   const uint16_t kind = st->kind_override;
   st->kind_override = HK_SYNC_STAMP;
   hk_record_stamp_copies(cmd, cs, st->stamp_copies, st->stamp_copy_count);
   st->kind_override = kind;
   st->stamp_copy_count = 0;
   st->stamp_copy_must_copy = false;
   memset(st->stamp_copy_after, 0, sizeof(st->stamp_copy_after));
   st->epoch++;
}

/* Whether cs, a compute stream, waits for every stream the pending copies
 * read. */
static bool
stamp_copies_follow(const struct hk_cmd_buffer *cmd, const struct hk_cs *cs)
{
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const struct hk_cs *after = cmd->sync.stamp_copy_after[sq];
      const struct hk_cs *cut = cs->sync.dep[sq].cut;
      if (after && (!cut || cut->sync.seq < after->sync.seq))
         return false;
   }
   return true;
}

/* Whether every pending copy still sits at the recorded tail of the command
 * buffer with no intervening non-carrier work since its copied stamp: either
 * all copies read a still-unflushed leading stamp, or each reads the end stamp
 * of the latest non-carrier stream or one of the trailing timestamp-only
 * carriers sitting on top of it. Converting copies into carriers after later
 * work would move the begin stamp past that work and collapse GPU zone
 * durations toward zero. */
static bool
stamp_copies_current(struct hk_cmd_buffer *cmd)
{
   const struct hk_sync_state *st = &cmd->sync;
   struct hk_cs *tail = last_stream(cmd);

   if (st->lead_ts.handle) {
      if (tail || cmd->current_cs.cs)
         return false;
      for (unsigned i = 0; i < st->stamp_copy_count; ++i) {
         if (st->stamp_copies[i].src.handle != st->lead_ts.handle ||
             st->stamp_copies[i].src.offset_B != st->lead_ts.offset_B)
            return false;
      }
      return true;
   }

   if (!tail || cmd->current_cs.cs)
      return false;

   struct hk_cs *base = tail;
   while (base && base->type == HK_CS_CDM && (base->sync.kind & HK_SYNC_STAMP) &&
          base->timestamp.end.handle) {
      base = base->node.prev == &cmd->control_streams
                ? NULL
                : list_entry(base->node.prev, struct hk_cs, node);
   }

   for (unsigned i = 0; i < st->stamp_copy_count; ++i) {
      bool matched = base &&
                     base->timestamp.end.handle == st->stamp_copies[i].src.handle &&
                     base->timestamp.end.offset_B == st->stamp_copies[i].src.offset_B;
      if (!matched) {
         for (struct hk_cs *cs = tail; cs && cs != base;
              cs = cs->node.prev == &cmd->control_streams
                      ? NULL
                      : list_entry(cs->node.prev, struct hk_cs, node)) {
            if (cs->timestamp.end.handle == st->stamp_copies[i].src.handle &&
                cs->timestamp.end.offset_B == st->stamp_copies[i].src.offset_B) {
               matched = true;
               break;
            }
         }
      }
      if (!matched)
         return false;
   }
   return true;
}

/* Whether the pending copies become timestamp-only carriers of their own
 * instead of one launch. Where the kernel publishes stamps on the host, the
 * launch reads stamps whose writers may not have retired yet: it gets no
 * DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS, and the kernel holds it, and every later
 * command of the compute queue, until those writers retire and their stamps
 * are published. A carrier for each copied stamp reads no query word and
 * waits for the same commands on the GPU. A copied leading stamp (two stamps
 * ahead of every stream) and a second end stamp of a render take this path.
 * Copies left by a full run of carriers (HK_SYNC_STAMP_CARRIER_RUN) keep the
 * launch, as do more copies than such a run, so a long run still costs one
 * potential hold per batch instead of a command per stamp. Inside a render
 * pass instance, during an internal resolve, with a pinned stream, with a
 * pending start timestamp, or once later work was recorded after the copied
 * stamp, the launch stays too. */
static bool
stamp_copies_host_aliasable(const struct hk_sync_state *st)
{
   for (unsigned i = 0; i < st->stamp_copy_count; ++i) {
      if (!hk_timestamp_req_host_aliasable(&st->stamp_copies[i].src) ||
          !hk_timestamp_req_host_aliasable(&st->stamp_copies[i].dst))
         return false;
   }
   return true;
}

static bool
stamp_copies_as_carriers(struct hk_cmd_buffer *cmd)
{
   const struct hk_sync_state *st = &cmd->sync;
   const struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const unsigned max_count =
      stamps_host_alias_enabled(dev) && stamp_copies_host_aliasable(st)
         ? HK_SYNC_STAMP_COPIES
         : HK_SYNC_STAMP_CARRIER_RUN;
   return st->stamp_copy_count && !st->stamp_copy_must_copy &&
          st->stamp_copy_count <= max_count &&
          stamps_host_published(dev) && !st->in_pass &&
          !st->internal_active && !st->pin_cs &&
          !st->pending_start_ts.handle &&
          !stamp_carrier_run_full(cmd, last_stream(cmd)) &&
          stamp_copies_current(cmd);
}

/* One timestamp-only carrier per pending copy, in recording order: each after
 * the commands its copy would have read (after) and after the carrier before
 * it, so the stamps stay in order and no earlier than their sources. */
static void
stamp_copies_carry(struct hk_cmd_buffer *cmd,
                   const struct hk_sync_dep after[HK_SYNC_NUM_SQ])
{
   struct hk_sync_state *st = &cmd->sync;
   const unsigned count = st->stamp_copy_count;
   struct hk_stamp_copy copies[HK_SYNC_STAMP_COPIES];
   assert(count <= ARRAY_SIZE(copies));
   memcpy(copies, st->stamp_copies, count * sizeof(copies[0]));
   st->stamp_copy_count = 0;
   st->stamp_copy_must_copy = false;
   memset(st->stamp_copy_after, 0, sizeof(st->stamp_copy_after));
   st->epoch++;

   /* The carriers belong to the stamps alone, not to an active transfer,
    * layout transition, immediate-write, query-reset, or AS-build recording
    * whose stream acquisition triggered the flush. */
   const bool brl = st->brl_transition_active;
   const uint32_t xfer = st->xfer_depth;
   const bool imm = cmd->state.imm_write_recording;
   const bool qreset = cmd->state.query_reset_recording;
   const bool as_build = cmd->state.as_build_recording;
   st->brl_transition_active = false;
   st->xfer_depth = 0;
   cmd->state.imm_write_recording = false;
   cmd->state.query_reset_recording = false;
   cmd->state.as_build_recording = false;

   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   memcpy(dep, after, sizeof(dep));

   /* Where host-published timestamp aliasing is enabled and the latest closed
    * stream already carries the source end stamp, fold matching host-aliasable
    * copies directly onto its end_aliases[] instead of emitting extra empty
    * CDM carriers. */
   struct hk_cs *alias_tail = NULL;
   if (stamps_host_alias_enabled(hk_cmd_buffer_device(cmd))) {
      struct hk_cs *tail = last_stream(cmd);
      if (tail && tail != cmd->current_cs.cs && tail->timestamp.end.handle &&
          !tail->timestamp.end.event &&
          hk_timestamp_req_host_aliasable(&tail->timestamp.end)) {
         bool covered = true;
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            if (after[sq].cut && after[sq].cut->sync.seq > tail->sync.seq) {
               covered = false;
               break;
            }
            if (after[sq].prior &
                ~hk_sync_prior_cover(tail->sync.dep[sq].prior)) {
               covered = false;
               break;
            }
         }
         if (covered)
            alias_tail = tail;
      }
   }

   for (unsigned i = 0; i < count; ++i) {
      if (alias_tail &&
          copies[i].src.handle == alias_tail->timestamp.end.handle &&
          copies[i].src.offset_B == alias_tail->timestamp.end.offset_B &&
          hk_timestamp_req_host_aliasable(&copies[i].dst) &&
          hk_cs_end_alias_add(alias_tail, copies[i].dst)) {
         st->has_end_aliases = true;
         continue;
      }
      alias_tail = NULL;

      /* A stream of its own, never one that already holds work or a stamp. */
      hk_sync_end_cs_if_timestamped(cmd);
      if (cmd->current_cs.cs)
         hk_cmd_buffer_end_compute(cmd);

      struct hk_cs *cs = timestamp_only_stream(cmd, dep);
      if (!cs) {
         hk_cmd_buffer_set_error(cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
         break;
      }
      assert(!cs->timestamp.end.handle);
      cs->timestamp.end = copies[i].dst;
      stamp_carrier_launch(cmd);
      hk_cmd_buffer_end_compute(cmd);

      const struct hk_sync_dep prev = {.cut = cs};
      dep_max(&dep[HK_SYNC_CDM], &prev);
   }

   st->brl_transition_active = brl;
   st->xfer_depth = xfer;
   cmd->state.imm_write_recording = imm;
   cmd->state.query_reset_recording = qreset;
   cmd->state.as_build_recording = as_build;
}

void
hk_sync_flush_stamp_copies_as_carriers(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   if (!stamp_copies_as_carriers(cmd))
      return;

   if (st->lead_ts.handle)
      hk_sync_flush_lead_timestamp(cmd);

   if (!stamp_copies_as_carriers(cmd))
      return;

   struct hk_sync_dep after[HK_SYNC_NUM_SQ];
   qreset_dep(cmd, NULL, after);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const struct hk_sync_dep read = {.cut = st->stamp_copy_after[sq]};
      dep_max(&after[sq], &read);
   }
   stamp_copies_carry(cmd, after);
}

void
hk_sync_flush_stamp_copies(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   if (st->lead_ts_vdm && st->lead_ts_vdm != cmd->current_cs.gfx)
      hk_sync_resolve_lead_ts(cmd, false);
   if (!st->stamp_copy_count)
      return;

   /* Copies of a leading stamp that no render stream took yet read it after
    * the command it then gets of its own. */
   if (st->lead_ts.handle)
      hk_sync_flush_lead_timestamp(cmd);

   /* And the copies write timestamp queries: after their resets. */
   struct hk_sync_dep after[HK_SYNC_NUM_SQ];
   qreset_dep(cmd, NULL, after);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const struct hk_sync_dep read = {.cut = st->stamp_copy_after[sq]};
      dep_max(&after[sq], &read);
   }

   if (stamp_copies_as_carriers(cmd)) {
      stamp_copies_carry(cmd, after);
      return;
   }

   /* The copies wait for the commands whose stamps they read. Recorded in
    * an open stream that holds application work, they would make that work
    * wait for those commands too, and every later dependency on the work
    * wait for the copies. They get a command of their own. */
   struct hk_cs *open = cmd->current_cs.cs;
   if (open && !st->pin_cs && !stamp_only(open))
      hk_cmd_buffer_end_compute(cmd);

   struct hk_cs *cs = timestamp_only_stream(cmd, after);
   if (!cs)
      return;

   stamp_copies_record(cmd, cs);
   /* Ended, a later first scope naming HK_SYNC_STAMP orders after it
    * whatever stream that work lands in. */
   hk_cmd_buffer_end_compute(cmd);
}

static bool
sync_state_has_req(const struct hk_sync_state *st)
{
   if (st->att_barrier_vdm || st->req_cdm_vdm_ta.cut ||
       st->req_cdm_vdm_ta.prior)
      return true;
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         if (st->req[k][sq].cut || st->req[k][sq].prior)
            return true;
      }
   }
   return false;
}

/* A leading timestamp (hk_sync_state::lead_ts) that no render stream took: a
 * command of its own, ordered after its first scope, as
 * hk_sync_write_timestamp() records one. */
void
hk_sync_flush_lead_timestamp(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   if (!st->lead_ts.handle)
      return;

   const struct agx_timestamp_req req = st->lead_ts;
   st->lead_ts = (struct agx_timestamp_req){0};
   st->epoch++;

   /* The carrier belongs to the leading timestamp alone, not to an active
    * transfer, layout transition, immediate-write, query-reset, or AS-build
    * recording whose compute stream triggered the flush. */
   const bool brl = st->brl_transition_active;
   const uint32_t xfer = st->xfer_depth;
   const bool imm = cmd->state.imm_write_recording;
   const bool qreset = cmd->state.query_reset_recording;
   const bool as_build = cmd->state.as_build_recording;
   st->brl_transition_active = false;
   st->xfer_depth = 0;
   cmd->state.imm_write_recording = false;
   cmd->state.query_reset_recording = false;
   cmd->state.as_build_recording = false;

   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   hk_sync_src_dep(cmd, st->lead_scope, NULL, dep);
   struct hk_cs *cs = timestamp_only_stream(cmd, dep);
   if (cs) {
      assert(!cs->timestamp.end.handle);
      cs->timestamp.end = req;
      if (st->stamp_copy_count) {
         st->stamp_copy_after[HK_SYNC_CDM] =
            hk_sync_later(st->stamp_copy_after[HK_SYNC_CDM], cs);
      }
      stamp_carrier_launch(cmd);
      hk_cmd_buffer_end_compute(cmd);
   }

   st->brl_transition_active = brl;
   st->xfer_depth = xfer;
   cmd->state.imm_write_recording = imm;
   cmd->state.query_reset_recording = qreset;
   cmd->state.as_build_recording = as_build;
}

static bool
hk_render_pack_pass_loads_attachment(const struct hk_render_pack_pass *p)
{
   for (unsigned i = 0; i < p->color_count; ++i) {
      if (p->att[i].iview && p->att[i].load_op == VK_ATTACHMENT_LOAD_OP_LOAD)
         return true;
   }
   if (p->att[HK_RENDER_PACK_DEPTH].iview &&
       p->att[HK_RENDER_PACK_DEPTH].load_op == VK_ATTACHMENT_LOAD_OP_LOAD)
      return true;
   if (p->att[HK_RENDER_PACK_STENCIL].iview &&
       p->att[HK_RENDER_PACK_STENCIL].load_op == VK_ATTACHMENT_LOAD_OP_LOAD)
      return true;
   return false;
}

static bool
lead_ts_has_stamp_copy(const struct hk_sync_state *st,
                       struct agx_timestamp_req lead_req)
{
   for (unsigned i = 0; i < st->stamp_copy_count; ++i) {
      const struct agx_timestamp_req *src = &st->stamp_copies[i].src;
      if (src->handle == lead_req.handle && src->offset_B == lead_req.offset_B)
         return true;
   }
   return false;
}

/* True iff `cs` appears in `cmd->control_streams` and every stream strictly
 * ahead of it is one of its own non-query, untimestamped pre-graphics CDM
 * streams (seq == cs->sync.seq - 1). */
static bool
cs_preceded_only_by_own_pre_gfx(const struct hk_cmd_buffer *cmd,
                                const struct hk_cs *cs)
{
   if (!cmd || !cs || cs->type != HK_CS_VDM || cs->sync.seq < 2)
      return false;

   unsigned pre_seen = 0;
   list_for_each_entry(const struct hk_cs, it, &cmd->control_streams, node) {
      if (it == cs)
         return pre_seen == cs->sync.pre_count;
      if (it->type != HK_CS_CDM || it->sync.seq != cs->sync.seq - 1 ||
          (it->sync.kind & (HK_SYNC_STAMP | HK_SYNC_QRESET)) ||
          it->timestamp.start.handle || it->timestamp.end.handle ||
          it->query_access || it->query_access_untracked ||
          it->query_access_ranges.size || it->query_reset_pending ||
          it->imm_writes.size)
         return false;
      pre_seen++;
   }
   return false;
}

static void
hk_sync_resolve_lead_ts(struct hk_cmd_buffer *cmd, bool allow_detach)
{
   struct hk_sync_state *st = &cmd->sync;
   struct hk_cs *cs = st->lead_ts_vdm;
   if (!cs)
      return;

   struct hk_sync_dep lead_dep[HK_SYNC_NUM_SQ];
   memcpy(lead_dep, st->lead_ts_dep, sizeof(lead_dep));
   st->lead_ts_vdm = NULL;
   memset(st->lead_ts_dep, 0, sizeof(st->lead_ts_dep));

   /* Keep a packable LOAD render pass eligible for cross-CB render packing
    * instead of inserting a preceding timestamp-only CDM carrier that breaks
    * packing and forces a full attachment store/reload + VDM->CDM->VDM hop. */
   const bool preserve_pack_load =
      cmd->render_pack.head &&
      (cmd->render_pack.head_stream == cs ||
       (!cmd->render_pack.head_stream && !cmd->render_pack.head_ended)) &&
      hk_render_pack_pass_loads_attachment(&cmd->render_pack.head_pass);

   const bool can_detach =
      allow_detach && !preserve_pack_load &&
      cs->type == HK_CS_VDM && cs->timestamp.vtx_end.handle &&
      !cs->oq_stamp[1].handle &&
      cs->stats.cmds >= HK_SYNC_LEAD_TS_DETACH_DRAWS && !cs->sync.pre_count &&
      !list_is_empty(&cmd->control_streams) &&
      list_first_entry(&cmd->control_streams, struct hk_cs, node) == cs &&
      cs->sync.seq >= 3;

   if (!can_detach) {
      const bool can_defer_submit =
         allow_detach &&
         cs->type == HK_CS_VDM && cs->timestamp.vtx_end.handle &&
         !cs->oq_stamp[1].handle && !cs->timestamp.start.handle &&
         !lead_dep[HK_SYNC_VDM].cut && !lead_dep[HK_SYNC_CDM].cut &&
         cs->sync.seq >= 3 &&
         !lead_ts_has_stamp_copy(st, cs->timestamp.vtx_end) &&
         cs_preceded_only_by_own_pre_gfx(cmd, cs);
      struct hk_sync_dep saved_dep_ta[HK_SYNC_NUM_SQ];
      struct hk_sync_dep stamp_req[HK_SYNC_NUM_SQ];
      if (can_defer_submit) {
         memcpy(saved_dep_ta, cs->sync.dep_ta, sizeof(saved_dep_ta));
         req_for_kinds(cmd, HK_SYNC_STAMP, stamp_req);
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            if (stamp_req[sq].cut &&
                stamp_req[sq].cut->sync.seq >= cs->sync.seq - 2)
               stamp_req[sq].cut = NULL;
         }
      }
      hk_sync_stream_wait(cs, lead_dep);
      if (can_defer_submit &&
          !stamp_req[HK_SYNC_VDM].cut && !stamp_req[HK_SYNC_CDM].cut) {
         cs->sync.lead_ts_defer = true;
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            cs->sync.lead_ts_prior[sq] =
               lead_dep[sq].prior | stamp_req[sq].prior;
            cs->sync.lead_ts_saved_dep_ta_prior[sq] = saved_dep_ta[sq].prior;
            cs->sync.lead_ts_saved_dep_ta_bloom[sq] =
               saved_dep_ta[sq].rpack_vdm_img_bloom;
         }
      }
      return;
   }

   struct hk_cs *carrier = hk_cs_create(cmd, true);
   if (!carrier) {
      hk_sync_stream_wait(cs, lead_dep);
      return;
   }

   /* Position the carrier immediately before cs with its reserved seq so
    * list order and seq order match, leaving cs->sync.seq - 1 free for any
    * future pre-graphics stream if pass-merge later reopens cs. */
   list_addtail(&carrier->node, &cs->node);
   carrier->sync.seq = cs->sync.seq - 2;
   carrier->sync.kind = HK_SYNC_STAMP;

   struct hk_sync_dep carrier_dep[HK_SYNC_NUM_SQ];
   req_for_kinds(cmd, HK_SYNC_STAMP, carrier_dep);
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (carrier_dep[sq].cut &&
          carrier_dep[sq].cut->sync.seq >= carrier->sync.seq)
         carrier_dep[sq].cut = NULL;
      dep_max(&carrier_dep[sq], &lead_dep[sq]);
   }
   hk_sync_stream_wait(carrier, carrier_dep);

   const struct agx_timestamp_req lead_req = cs->timestamp.vtx_end;
   cs->timestamp.vtx_end = (struct agx_timestamp_req){0};
   carrier->timestamp.end = lead_req;

   /* Keep carrier pure HK_SYNC_STAMP without disturbing current_cs.cs or
    * inheriting active transfer/transition state. */
   const bool brl = st->brl_transition_active;
   const uint16_t xfer = st->xfer_depth;
   const uint16_t kind = st->kind_override;
   st->brl_transition_active = false;
   st->xfer_depth = 0;
   st->kind_override = HK_SYNC_STAMP;

   struct hk_cs *c_slot = carrier;
   stamp_carrier_launch_cs(cmd, &c_slot);
   carrier = c_slot;
   hk_cmd_buffer_end_compute_internal(cmd, &c_slot);

   st->brl_transition_active = brl;
   st->xfer_depth = xfer;
   st->kind_override = kind;

   note_last(cmd, carrier);

   /* Order cs's fragment half after the carrier to preserve timestamp
    * monotonicity without blocking cs's vertex (TA) half. */
   const struct hk_sync_dep c_wait[HK_SYNC_NUM_SQ] = {
      {0},
      {.cut = carrier},
   };
   stream_wait_frag(cs, c_wait);

   if (st->stamp_copy_count) {
      bool any_from_lead = false;
      bool any_from_cs_other = false;
      for (unsigned i = 0; i < st->stamp_copy_count; ++i) {
         const struct agx_timestamp_req *src = &st->stamp_copies[i].src;
         if (src->handle == lead_req.handle &&
             src->offset_B == lead_req.offset_B) {
            any_from_lead = true;
         } else if (cs->timestamp.end.handle &&
                    src->handle == cs->timestamp.end.handle &&
                    src->offset_B == cs->timestamp.end.offset_B) {
            any_from_cs_other = true;
         }
      }
      if (any_from_lead) {
         st->stamp_copy_after[HK_SYNC_CDM] =
            hk_sync_later(st->stamp_copy_after[HK_SYNC_CDM], carrier);
         if (st->stamp_copy_after[HK_SYNC_VDM] == cs && !any_from_cs_other)
            st->stamp_copy_after[HK_SYNC_VDM] = NULL;
      }
   }

   st->epoch++;
}

void
hk_sync_flush_pending_timestamp(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   if (st->lead_ts.handle)
      hk_sync_flush_lead_timestamp(cmd);
   if (st->lead_ts_vdm && st->lead_ts_vdm != cmd->current_cs.gfx)
      hk_sync_resolve_lead_ts(cmd, false);
   if (!st->pending_start_ts.handle)
      return;

   const struct agx_timestamp_req req = st->pending_start_ts;
   const bool unordered = st->pending_start_ts_unordered;
   st->pending_start_ts = (struct agx_timestamp_req){0};
   st->pending_start_ts_unordered = false;
   /* Creating post_gfx must not take this request as its start timestamp. */
   if (unlikely(cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);
   st->epoch++;

   struct hk_cs *tail = last_stream(cmd);
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   if (tail && !tail->timestamp.end.handle) {
      qreset_dep(cmd, tail, dep);
      if (!stamp_wait_delays_cdm(cmd, tail, dep)) {
         tail->timestamp.end = req;
         note_timestamp_on_stream(cmd, tail);
         stamp_wait(cmd, tail, dep);
         if (tail == cmd->current_cs.cs) {
            stamp_carrier_launch(cmd);
            hk_cmd_buffer_end_compute(cmd);
         }
         return;
      }
      if (cmd->current_cs.cs)
         hk_cmd_buffer_end_compute(cmd);
   }

   /* Nothing to ride on: a command of its own, ordered after nothing but
    * the resets of timestamp queries. */
   qreset_dep(cmd, NULL, dep);
   struct hk_cs *cs = timestamp_only_stream(cmd, dep);
   if (!cs)
      return;
   cs->timestamp.start = req;
   cs->unordered_start_ts = unordered;
   if (unordered)
      st->has_unordered_start_ts = true;
   stamp_carrier_launch(cmd);
   hk_cmd_buffer_end_compute(cmd);
}

bool
hk_sync_can_defer_unordered_start_ts(struct hk_cmd_buffer *cmd)
{
   const struct hk_sync_state *st = &cmd->sync;

   return !last_stream(cmd) && !st->pending_start_ts.handle &&
          !st->lead_ts.handle && !sync_state_has_req(st);
}

void
hk_sync_write_timestamp(struct hk_cmd_buffer *cmd, VkPipelineStageFlags2 stage,
                        struct agx_timestamp_req req)
{
   if (unlikely(cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);
   struct hk_sync_state *st = &cmd->sync;
   const uint16_t src_kinds = hk_sync_kinds_src(stage);
   struct hk_cs *gfx = cmd->current_cs.gfx;
   st->epoch++;
   st->timestamp_writes++;

   if (st->in_pass && gfx) {
      /* Inside a render pass instance the stamp belongs to the render.
       * Vertex start for an unordered stamp where start stamps are ordered
       * (start_stamps_ordered()), fragment end otherwise; a second end
       * stamp is copied from the first after the render. */
      if (!src_kinds && !gfx->timestamp.start.handle &&
          !gfx->timestamp.end.handle && start_stamps_ordered(cmd)) {
         struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
         qreset_dep(cmd, gfx, dep);
         hk_sync_stream_wait(gfx, dep);
         gfx->timestamp.start = req;
         if (st->stamp_copy_count)
            st->stamp_copy_must_copy = true;
         return;
      }

      /* If this render pass already recorded a buffer marker on post_gfx and
       * the timestamp's first scope includes transfer work, attach the stamp
       * to the current render's post_gfx ordered after the marker rather than
       * on the render. If a mid-pass split ended the earlier render and its
       * post_gfx, open a fresh post_gfx for the current render instead of
       * reusing the already-ended marker stream. */
      struct hk_cs *marker_cs = st->in_pass_marker_cs;
      if ((src_kinds & HK_SYNC_XFER) && marker_cs) {
         const uint16_t stamp_scope =
            hk_sync_stamp_scope(src_kinds) | HK_SYNC_QRESET;
         if (cmd->current_cs.post_gfx &&
             hk_sync_post_gfx_precedes_src(cmd, cmd->current_cs.post_gfx,
                                           stamp_scope)) {
            hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
            marker_cs = st->in_pass_marker_cs;
         }
         struct hk_cs *carrier = cmd->current_cs.post_gfx;
         if (!carrier)
            carrier = hk_cmd_buffer_get_cs_general(
               cmd, &cmd->current_cs.post_gfx, true);
         else if (carrier->sync.heap_reset_only)
            hk_sync_promote_heap_reset(cmd, carrier);
         if (carrier && carrier->imm_writes.size) {
            hk_dispatch_imm_writes(cmd, carrier);
            carrier = cmd->current_cs.post_gfx;
            marker_cs = st->in_pass_marker_cs;
         }
         if (!carrier || vk_command_buffer_has_error(&cmd->vk))
            return;
         if (carrier != marker_cs && marker_cs) {
            struct hk_sync_dep prev[HK_SYNC_NUM_SQ] = {0};
            prev[HK_SYNC_CDM].cut = marker_cs;
            hk_sync_stream_wait(carrier, prev);
         }
         struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
         hk_sync_src_dep(cmd, hk_sync_stamp_scope(src_kinds) | HK_SYNC_QRESET,
                         carrier, dep);
         stamp_wait(cmd, carrier, dep);
         if (carrier->timestamp.end.handle) {
            stamp_carrier_launch_cs(cmd, &cmd->current_cs.post_gfx);
            carrier = cmd->current_cs.post_gfx;
            if (!carrier || vk_command_buffer_has_error(&cmd->vk))
               return;
            if (!carrier->timestamp.end.event &&
                stamps_host_alias_enabled(hk_cmd_buffer_device(cmd)) &&
                hk_timestamp_req_host_aliasable(&carrier->timestamp.end) &&
                hk_timestamp_req_host_aliasable(&req) &&
                hk_cs_end_alias_add(carrier, req)) {
               st->has_end_aliases = true;
               return;
            }
            if (st->stamp_copy_count == HK_SYNC_STAMP_COPIES)
               hk_sync_flush_stamp_copies(cmd);
            if (st->stamp_copy_count == HK_SYNC_STAMP_COPIES)
               return;
            assert(!carrier->timestamp.end.event);
            st->stamp_copies[st->stamp_copy_count++] = (struct hk_stamp_copy){
               .dst = req,
               .src = carrier->timestamp.end,
            };
            st->stamp_copy_after[HK_SYNC_CDM] =
               hk_sync_later(st->stamp_copy_after[HK_SYNC_CDM], carrier);
         } else {
            carrier->timestamp.end = req;
            if (st->stamp_copy_count)
               st->stamp_copy_must_copy = true;
            stamp_carrier_launch_cs(cmd, &cmd->current_cs.post_gfx);
         }
         return;
      }

      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cmd, hk_sync_stamp_scope(src_kinds) | HK_SYNC_QRESET,
                      gfx, dep);
      /* The render can only wait on streams positioned before it. The
       * latest stream of a kind may be this render's own post-graphics
       * stream (an in-pass stamp's copy, an occlusion query's availability
       * write), which itself waits on the render; waiting on it would form a
       * VDM<->CDM cycle. That stream runs after the render anyway, so the
       * stamp's first scope needs nothing from it. */
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         if (dep[sq].cut && dep[sq].cut != gfx &&
             dep[sq].cut->sync.seq > gfx->sync.seq)
            dep[sq].cut = hk_sync_latest_before(cmd, sq, gfx);
      }
      stamp_wait(cmd, gfx, dep);

      if (gfx->timestamp.end.handle) {
         if (!gfx->timestamp.end.event &&
             stamps_host_alias_enabled(hk_cmd_buffer_device(cmd)) &&
             hk_timestamp_req_host_aliasable(&gfx->timestamp.end) &&
             hk_timestamp_req_host_aliasable(&req) &&
             hk_cs_end_alias_add(gfx, req)) {
            st->has_end_aliases = true;
            return;
         }
         /* A copy of the render's end stamp, pending with the command
          * buffer's other copies until they launch together in a
          * timestamp-only command after the render
          * (hk_sync_flush_stamp_copies()). Application work recorded after
          * the render does not wait for it. A full batch launches first. */
         if (st->stamp_copy_count == HK_SYNC_STAMP_COPIES)
            hk_sync_flush_stamp_copies(cmd);
         if (st->stamp_copy_count == HK_SYNC_STAMP_COPIES)
            return;
         assert(!gfx->timestamp.end.event);
         st->stamp_copies[st->stamp_copy_count++] = (struct hk_stamp_copy){
            .dst = req,
            .src = gfx->timestamp.end,
         };
         st->stamp_copy_after[HK_SYNC_VDM] =
            hk_sync_later(st->stamp_copy_after[HK_SYNC_VDM], gfx);
      } else {
         gfx->timestamp.end = req;
         if (st->stamp_copy_count)
            st->stamp_copy_must_copy = true;
      }
      return;
   }

   if (!src_kinds) {
      if (start_stamps_ordered(cmd)) {
         hk_sync_flush_pending_timestamp(cmd);
         st->pending_start_ts = req;
         st->pending_start_ts_unordered = false;
         if (st->stamp_copy_count)
            st->stamp_copy_must_copy = true;
         /* A query reset or earlier dispatch may have left a reusable stream.
          * Consume the start stamp before recording work into it too, rather
          * than resolving it as an end stamp at the next timestamp write. */
         if (hk_ts_carrier_supported(hk_cmd_buffer_device(cmd)->dev.chip))
            st->cs_check_pending = true;
         return;
      }

      /* A leading TOP_OF_PIPE timestamp with no earlier work or barrier in
       * this command buffer can ride on the first stream's start stamp when
       * submission confirms no prior queue barrier, input wait, or live
       * cross-subqueue work precedes it (hk_queue.c); otherwise submission
       * moves it to a preceding end-stamp carrier. */
      if (hk_sync_can_defer_unordered_start_ts(cmd)) {
         st->pending_start_ts = req;
         st->pending_start_ts_unordered = true;
         if (st->stamp_copy_count)
            st->stamp_copy_must_copy = true;
         return;
      }
   }

   /* Another stamp while the leading one still waits for the command
    * buffer's first stream: a copy of it. The first stream carries the
    * leading stamp after the first scopes of both, a valid later latch for
    * the earlier one, and the copy launches after that stream
    * (hk_sync_flush_stamp_copies()). Neither gets a command of its own. */
   if (st->lead_ts.handle && st->stamp_copy_count < HK_SYNC_STAMP_COPIES) {
      assert(!last_stream(cmd));
      st->lead_scope |= src_kinds ? hk_sync_stamp_scope(src_kinds) | HK_SYNC_QRESET
                                  : HK_SYNC_QRESET;
      st->stamp_copies[st->stamp_copy_count++] = (struct hk_stamp_copy){
         .dst = req,
         .src = st->lead_ts,
      };
      return;
   }

   hk_sync_flush_pending_timestamp(cmd);

   /* Drain queued immediate writes before choosing the timestamp carrier so a
    * G18G stream rotation during drain cannot leave the end stamp on an
    * earlier stream before the writes execute. */
   if (cmd->current_cs.cs && unlikely(cmd->current_cs.cs->pending_indirect.size))
      hk_flush_pending_indirect(cmd, cmd->current_cs.cs);
   if (cmd->current_cs.cs && cmd->current_cs.cs->imm_writes.size)
      hk_dispatch_imm_writes(cmd, cmd->current_cs.cs);

   /* If pending copies can become carriers, emit them before placing a later
    * timestamp on an earlier stream so the carriers cannot latch after it.
    * Leave copies after an open pass-merge candidate pending so candidacy
    * holds; if this timestamp rides on that candidate below, stamp_copy_must_copy
    * keeps the earlier copies as value copies. */
   if (stamp_copies_as_carriers(cmd) &&
       !pass_merge_tail(cmd, last_stream(cmd)))
      hk_sync_flush_stamp_copies(cmd);
   /* A full batch launches first, as in a render pass: no stream this stamp
    * gets need follow the stamps the batch reads, so it could stay pending
    * to the end of the command buffer, and every later stamp would take a
    * command of its own. */
   if (st->stamp_copy_count == HK_SYNC_STAMP_COPIES)
      hk_sync_flush_stamp_copies(cmd);

   const uint16_t scope = hk_sync_stamp_scope(src_kinds) | HK_SYNC_QRESET;
   struct hk_cs *tail = last_stream(cmd);
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   hk_sync_src_dep(cmd, scope, tail, dep);

   /* Do not attach an end timestamp to an independent compute stream when
    * stamp_wait() would retroactively stall its recorded work behind an
    * earlier render or (under COMPUTE_MULTI_CHANNEL) behind an earlier
    * compute stream. Close the compute stream un-stalled and emit a dedicated
    * timestamp carrier ordered after both the compute work and the rest of
    * the timestamp's first scope. */
   const bool tail_delayed =
      tail && !tail->timestamp.end.handle &&
      stamp_wait_delays_cdm(cmd, tail, dep);

   if (tail && !tail->timestamp.end.handle && !tail_delayed) {
      tail->timestamp.end = req;
      note_timestamp_on_stream(cmd, tail);
      if (st->stamp_copy_count)
         st->stamp_copy_must_copy = true;
      stamp_wait(cmd, tail, dep);

      /* Later compute would move the stamp past itself; keep the stream
       * boundary so the stamp stays at the recorded position. */
      if (tail == cmd->current_cs.cs) {
         stamp_carrier_launch(cmd);
         hk_cmd_buffer_end_compute(cmd);
      } else {
         if (pass_merge_tail(cmd, tail)) {
            /* Attaching an end timestamp to the open pass-merge candidate
             * preserves candidacy: a merged render latches it when the merged
             * pass finishes, still after every prior command. */
            cmd->pass_merge.sync_epoch = cmd->sync.epoch;
         }
         if (cmd->render_pack.tail_open &&
             cmd->render_pack.tail_stream == tail &&
             cmd->render_pack.tail_seq == tail->sync.seq &&
             cmd->render_pack.tail_next_seq == cmd->sync.next_seq &&
             cmd->render_pack.tail_epoch + 1 == cmd->sync.epoch) {
            cmd->render_pack.tail_epoch = cmd->sync.epoch;
         }
      }
      return;
   }

   /* Multi-slot host-published timestamp aliasing: when the kernel publishes
    * tail's end timestamp on the host and tail already covers this stamp's
    * first scope, attach req directly to tail->timestamp.end_aliases[] so the
    * queue's host worker fans out the exact completion timestamp with zero
    * extra empty CDM kicks and while keeping pass-merge / render-pack open. */
   if (tail && tail != cmd->current_cs.cs && !st->stamp_copy_count &&
       tail->timestamp.end.handle && !tail->timestamp.end.event &&
       stamps_host_alias_enabled(hk_cmd_buffer_device(cmd)) &&
       hk_timestamp_req_host_aliasable(&tail->timestamp.end) &&
       hk_timestamp_req_host_aliasable(&req) &&
       stamp_covered(cmd, tail, dep) && hk_cs_end_alias_add(tail, req)) {
      st->has_end_aliases = true;
      if (pass_merge_tail(cmd, tail))
         cmd->pass_merge.sync_epoch = cmd->sync.epoch;
      if (cmd->render_pack.tail_open &&
          cmd->render_pack.tail_stream == tail &&
          cmd->render_pack.tail_seq == tail->sync.seq &&
          cmd->render_pack.tail_next_seq == cmd->sync.next_seq &&
          cmd->render_pack.tail_epoch + 1 == cmd->sync.epoch) {
         cmd->render_pack.tail_epoch = cmd->sync.epoch;
      }
      return;
   }

   /* Nothing was recorded since tail took its end stamp and nothing this
    * stamp waits for is missing from it: copy that stamp instead of
    * recording a command for this one alone. Not where the kernel publishes
    * tail's stamp on the host: the launch copying it would wait for tail to
    * retire with the compute queue drained, where an empty carrier of its
    * own costs one short command and no wait. Two exceptions keep the copy:
    * after the open pass-merge candidate, as a carrier is a later stream,
    * which ends the candidacy, so the next compatible render pass instance
    * would start a stream of its own (the launch follows the merged render
    * and waits for it on the compute queue only); and in a long run of
    * stamps, past HK_SYNC_STAMP_CARRIER_RUN carriers, so the run costs one
    * potential hold per copy batch instead of a command per stamp. */
   const bool merge_tail = pass_merge_tail(cmd, tail);
   const bool carrier_run_full = stamp_carrier_run_full(cmd, tail);
   if (tail && tail->timestamp.end.handle &&
       st->stamp_copy_count < HK_SYNC_STAMP_COPIES &&
       !tail->timestamp.end.event &&
       (!stamps_host_published(hk_cmd_buffer_device(cmd)) || merge_tail ||
        carrier_run_full) &&
       stamp_covered(cmd, tail, dep)) {
      const unsigned sq = hk_sync_sq(tail);
      st->stamp_copies[st->stamp_copy_count++] = (struct hk_stamp_copy){
         .dst = req,
         .src = tail->timestamp.end,
      };
      st->stamp_copy_after[sq] = hk_sync_later(st->stamp_copy_after[sq], tail);
      if (carrier_run_full)
         st->stamp_copy_must_copy = true;
      if (merge_tail)
         cmd->pass_merge.sync_epoch = cmd->sync.epoch;
      return;
   }

   /* A stamp ahead of every stream of the command buffer, on a chip whose
    * start stamps latch before barriers resolve: a first render stream
    * carries it on its vertex end stamp and waits for its first scope
    * (hk_sync_state::lead_ts), avoiding a cross-engine carrier ahead of the
    * render. If a compute stream is opened first instead, it flushes lead_ts
    * into a preceding carrier (hk_sync_flush_lead_timestamp()). A top-of-pipe
    * stamp keeps the wait on the resets of timestamp queries alone, as its
    * first scope is empty.
    */
   if (!tail && !start_stamps_ordered(cmd)) {
      st->lead_ts = req;
      st->lead_scope = src_kinds ? scope : HK_SYNC_QRESET;
      if (cmd->render_pack.head_open &&
          cmd->render_pack.head_epoch + 1 == cmd->sync.epoch) {
         cmd->render_pack.head_epoch = cmd->sync.epoch;
      }
      return;
   }

   /* A command of its own, after every earlier stream in the first scope,
    * tail included: tail is no stream this stamp rides on. Pending copies
    * that get carriers of their own take them first, in recording order,
    * rather than riding on this one as a launch. */
   if (tail_delayed) {
      if (st->stamp_copy_count)
         st->stamp_copy_must_copy = true;
      if (cmd->current_cs.cs)
         hk_cmd_buffer_end_compute(cmd);
   }
   hk_sync_end_cs_if_timestamped(cmd);
   if (stamp_copies_as_carriers(cmd))
      hk_sync_flush_stamp_copies(cmd);
   hk_sync_src_dep(cmd, scope, NULL, dep);
   struct hk_cs *cs = timestamp_only_stream(cmd, dep);
   if (!cs)
      return;
   assert(!cs->timestamp.end.handle);
   cs->timestamp.end = req;
   /* The pending copies ride on it when it follows the stamps they read. */
   if (st->stamp_copy_count && stamp_only(cs) && stamp_copies_follow(cmd, cs))
      stamp_copies_record(cmd, cs);
   stamp_carrier_launch(cmd);
   hk_cmd_buffer_end_compute(cmd);
}

/*
 * Stamp a vkCmdSetEvent2 directly onto the last recorded stream's kernel
 * retirement timestamp on HAL200/M5 when it covers the event's first scope
 * and has a free host-written retirement slot. Avoids opening a standalone
 * CDM store stream and the cross-engine VDM->CDM->VDM stalls it causes.
 */
bool
hk_sync_stamp_event(struct hk_cmd_buffer *cmd, struct agx_timestamp_req req,
                    uint16_t src_kinds)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_sync_state *st = &cmd->sync;

   if (!dev || !req.handle || !src_kinds || st->in_pass ||
       !hk_oq_render_stamps_supported(&dev->dev) ||
       !(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS) ||
       st->host_flush_kinds || cmd->state.oq_pending_render)
      return false;

   if (st->lead_ts.handle)
      return false;

   /* Flush any earlier stamp copies and pending top-of-pipe timestamps so
    * tail is positioned after them before we inspect it. */
   hk_sync_flush_stamp_copies(cmd);
   hk_sync_flush_pending_timestamp(cmd);

   struct hk_cs *tail = last_stream(cmd);
   if (!tail || hk_cs_end_alias_count(tail) > 0)
      return false;

   if (tail->type == HK_CS_VDM) {
      /* Only use the kernel retirement-written slots (vertex end, fragment
       * start, vertex start); never fragment end (hk_query_oq.h).
       *
       * The kernel publishes a render's timestamps on the host in slot order
       * (vertex start, vertex end, fragment start, fragment end). A host
       * polling vkGetEventStatus() may read any query in the event's first
       * scope once it sees the event set, so the event takes a slot after
       * every slot already holding a query of this render: a fragment-end
       * timestamp query rules out all three. The same holds when the event
       * already rides on this render and is set again. */
      const bool used[4] = {
         tail->timestamp.start.handle || tail->oq_stamp[0].handle,
         tail->timestamp.vtx_end.handle || tail->oq_stamp[1].handle,
         tail->oq_stamp[2].handle,
         tail->timestamp.end.handle || tail->oq_stamp[3].handle,
      };
      int same = -1, last_query = -1;
      for (unsigned s = 0; s < ARRAY_SIZE(used); ++s) {
         if (tail->oq_stamp[s].handle == req.handle &&
             tail->oq_stamp[s].offset_B == req.offset_B)
            same = (int)s;
         else if (used[s])
            last_query = (int)s;
      }

      int slot = -1;
      if (same >= 0) {
         slot = same > last_query ? same : -1;
      } else {
         const unsigned order[] = {1, 2, 0};
         for (unsigned i = 0; i < ARRAY_SIZE(order); ++i) {
            if ((int)order[i] > last_query && !used[order[i]]) {
               slot = (int)order[i];
               break;
            }
         }
      }
      if (slot < 0)
         return false;

      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cmd, hk_sync_stamp_scope(src_kinds), tail, dep);
      event_stamp_wait(tail, dep);
      tail->oq_stamp[slot] = req;
      tail->sync.lead_ts_defer = false;
      cmd->pass_merge.valid = false;
      const unsigned stamp_k = util_logbase2(HK_SYNC_STAMP);
      st->last[stamp_k][HK_SYNC_VDM] =
         hk_sync_later(st->last[stamp_k][HK_SYNC_VDM], tail);
      st->last_mask[HK_SYNC_VDM] |= HK_SYNC_STAMP;
      st->epoch++;
      return true;
   }

   if (tail->type == HK_CS_CDM) {
      /* A compute command has a start and an end slot: the event takes the
       * end, after any start-stamp query, or shares it with an earlier set
       * of the same event. Only a closed stream carries it: the open one
       * takes the status store itself (hk_event_write()), with no command
       * of its own, and the GPU writes the status when the stream ends. A
       * retirement stamp is written only once the kernel has retired the
       * command and published it on the host (stamps_host_published()). */
      if (tail == cmd->current_cs.cs || tail->oq_avail_deferred)
         return false;
      if (tail->timestamp.end.handle &&
          (tail->timestamp.end.handle != req.handle ||
           tail->timestamp.end.offset_B != req.offset_B))
         return false;

      struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
      hk_sync_src_dep(cmd, hk_sync_stamp_scope(src_kinds), tail, dep);
      event_stamp_wait(tail, dep);
      tail->timestamp.end = req;
      note_timestamp_on_stream(cmd, tail);
      const unsigned stamp_k = util_logbase2(HK_SYNC_STAMP);
      st->last[stamp_k][HK_SYNC_CDM] =
         hk_sync_later(st->last[stamp_k][HK_SYNC_CDM], tail);
      st->last_mask[HK_SYNC_CDM] |= HK_SYNC_STAMP;
      st->epoch++;
      return true;
   }

   return false;
}

static void
flush_pass_heap_slot(struct hk_sync_state *st)
{
   if (!st->pass_heap_slot)
      return;
   const uint8_t slot = st->pass_heap_slot - 1;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (st->pass_heap_last[sq])
         st->last_heap_slot[slot][sq] =
            hk_sync_later(st->last_heap_slot[slot][sq], st->pass_heap_last[sq]);
      st->pass_heap_last[sq] = NULL;
   }
   st->pass_heap_slot = 0;
}

void
hk_sync_begin_rendering(struct hk_cmd_buffer *cmd, bool resuming)
{
   struct hk_sync_state *st = &cmd->sync;
   if (resuming && st->pending_start_ts_unordered)
      hk_sync_flush_pending_timestamp(cmd);
   /* Copies of a leading stamp get their carriers ahead of the pass. Copies
    * of an earlier render's end stamp stay pending: the value they copy marks
    * their place already, and a carrier between two renders would make the
    * later render's stamps wait for the earlier one across engines, once per
    * pair of stamps. Work between them keeps the batch on one launch
    * (stamp_copies_current()). */
   if (unlikely(st->stamp_copy_count) && st->lead_ts.handle)
      hk_sync_flush_stamp_copies_as_carriers(cmd);
   flush_pass_heap_slot(st);
   st->epoch++;
   st->in_pass = true;
   st->pass_start_seq = st->next_seq;
   if (unlikely(st->pass_req_mask)) {
      memset(st->pass_req, 0, sizeof(st->pass_req));
      st->pass_req_mask = 0;
   }
   memset(st->pass_req_vtx_indirect, 0, sizeof(st->pass_req_vtx_indirect));
   st->pass_cdm_img_bloom = 0;
   st->pass_vdm = NULL;
   st->in_pass_marker_cs = NULL;
   st->resume_pending = resuming;
   st->heap_pass = false;
   st->pass_fp_count = 0;
   st->pass_fp_exact = !resuming;
   memset(st->pass_tile_wait, 0, sizeof(st->pass_tile_wait));
   memset(st->pass_tile_wait_frag, 0, sizeof(st->pass_tile_wait_frag));
   st->pass_att_wait = NULL;
   st->pass_pre_gfx_wait = resuming ? st->suspended_pre_gfx_wait : NULL;
   st->suspended_pre_gfx_wait = NULL;
   st->pass_tile_first = st->pass_tile_last = NULL;

   /* A resuming instance is the same render pass instance as the suspended
    * one before it: its first stream waits on that instance's last producer,
    * which can be a compute stream on the other subqueue. */
   if (resuming)
      st->pass_tile_last = st->suspended_last;
   st->suspended_last = NULL;
}

void
hk_sync_first_render_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   /* Decided when the stream was created (hk_sync_stream_created); a
    * resumed instance creates its first stream at its first draw, so the
    * decision lives there for both paths. */
   struct hk_cs *open = cmd->current_cs.cs;
   if (open && cs->sync.dep[HK_SYNC_CDM].cut == open) {
      /* If the open CDM stream is an M5 FS2CS batch and this new render pass
       * is still an empty primary non-meta candidate, leave it open until we
       * see whether the pass coalesces into it at EndRendering. Any real VDM
       * draw, EndGraphics, or subsequent non-FS2CS compute closes it before
       * anything can extend it ahead of a surviving render. */
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      if (hk_fs2cs_supported_chip(dev->dev.chip) &&
          hk_fs2cs_cs_coalesceable(open) && cs->stats.cmds == 0 &&
          cs->g17p_pass_begins &&
          cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && !cmd->in_meta)
         return;
      hk_cmd_buffer_end_compute(cmd);
   }
}

void
hk_sync_end_rendering(struct hk_cmd_buffer *cmd, bool suspending)
{
   struct hk_sync_state *st = &cmd->sync;
   flush_pass_heap_slot(st);
   st->epoch++;
   st->suspended_last = suspending ? st->pass_tile_last : NULL;
   st->suspended_pre_gfx_wait = suspending ? st->pass_pre_gfx_wait : NULL;
   const bool single_render =
      !suspending && !st->heap_pass && st->lead_ts_vdm &&
      st->pass_vdm == st->lead_ts_vdm &&
      st->pass_tile_first == st->lead_ts_vdm &&
      st->pass_tile_last == st->lead_ts_vdm;
   pass_footprints_commit(cmd);
   st->in_pass = false;
   if (unlikely(st->pass_req_mask)) {
      memset(st->pass_req, 0, sizeof(st->pass_req));
      st->pass_req_mask = 0;
   }
   memset(st->pass_req_vtx_indirect, 0, sizeof(st->pass_req_vtx_indirect));
   st->pass_cdm_img_bloom = 0;
   st->pass_vdm = NULL;
   st->in_pass_marker_cs = NULL;
   st->resume_pending = false;
   st->heap_pass = false;
   if (st->lead_ts_vdm)
      hk_sync_resolve_lead_ts(cmd, single_render);
}

void
hk_sync_merge_rendering(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_sync_state *st = &cmd->sync;
   assert(!st->in_pass && cs->type == HK_CS_VDM);
   assert(cs == list_last_entry(&cmd->control_streams, struct hk_cs, node));
   hk_sync_fold_att_barrier(cmd);
   if (cs->type == HK_CS_VDM && cmd->sync.cdm_ro_img_barrier_exec_count) {
      struct hk_sync_dep cdm_exec;
      cdm_ro_img_exec_dep(cmd, cs, &cdm_exec);
      if (cdm_exec.cut || cdm_exec.prior) {
         const struct hk_sync_dep cdep[HK_SYNC_NUM_SQ] = {{0}, cdm_exec};
         stream_wait_frag(cs, cdep);
      }
   }
   cs->sync.att_exact = false;
   hk_sync_reset_vtx_range_checked(&cs->sync);
   note_non_exact_gfx_vdm(cmd, cs);
   if (cs->sync.att_barrier_fallback) {
      att_barrier_stream_wait(cmd, cs, cs->sync.att_barrier_fallback);
      cs->sync.att_barrier_fallback = NULL;
   }
   if (cs->sync.cdm_ro_fallback.cut || cs->sync.cdm_ro_fallback.prior) {
      const struct hk_sync_dep cdep[HK_SYNC_NUM_SQ] = {
         {0}, cs->sync.cdm_ro_fallback,
      };
      stream_wait_frag(cs, cdep);
      cs->sync.cdm_ro_fallback = (struct hk_sync_dep){0};
   }
   if (!st->usc_inval_vdm || (cs->sync.kind & HK_SYNC_GFX_MEM))
      hk_sync_restore_usc_inval(cmd, cs);
   st->epoch++;

   /* What a render stream created now would wait on
    * (hk_sync_stream_created), raised on the reopened one. An intervening
    * barrier (for example an unrelated VkImageMemoryBarrier2 targeting an
    * earlier unwaited pass's attachment) may have advanced req->cut to cs
    * itself; clamp cut == cs to hk_sync_latest_before(cmd, sq, cs) rather than letting
    * stream_wait() discard it, so earlier unwaited passes on that subqueue
    * stay ordered before the merged continuation. The instance's own
    * footprints were recorded when it ended, with this same stream, so the
    * tile-hazard wait it would compute is on itself. */
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ], ta[HK_SYNC_NUM_SQ];
   req_for_kinds(cmd, cs->sync.kind, dep);
   req_for_kinds_ta(
      cmd, hk_sync_render_ta_kind(cs->sync.kind, hk_sync_image_class(cmd)), ta);
   barrier_skip_wait(cmd, cs,
                     cs->sync.kind & HK_SYNC_GFX_MEM
                        ? UINT64_MAX
                        : cmd->state.gfx.render.att_bloom,
                     dep);
   clamp_dep_before(cmd, cs, dep, true);
   clamp_dep_before(cmd, cs, ta, true);
   stream_wait_frag(cs, dep);
   hk_sync_stream_wait(cs, ta);
   if (st->internal_active) {
      struct hk_sync_dep idep[HK_SYNC_NUM_SQ];
      memcpy(idep, st->internal, sizeof(idep));
      clamp_dep_before(cmd, cs, idep, true);
      hk_sync_stream_wait(cs, idep);
   }
   usc_inval_update_coverage(cs);
   if (cs->sync.usc_inval_elided &&
       (!st->usc_inval_vdm || !usc_inval_waits_covered(cs, st->usc_inval_vdm)))
      hk_sync_restore_usc_inval(cmd, cs);
   /* The reopened stream's earlier draws read images in its vertex half,
    * which also runs the continuation's draws. */
   const struct hk_rendering_state *render = &cmd->state.gfx.render;
   const uint64_t cs_att_bloom_before = cs->sync.att_bloom;
   cs->sync.att_bloom |= render->att_bloom;
   if (cs->sync.att_img_dims && render->att_img_dims)
      cs->sync.att_img_dims |= render->att_img_dims;
   else if (!cs->sync.att_img_dims && !cs_att_bloom_before &&
            render->att_img_dims)
      cs->sync.att_img_dims = render->att_img_dims;
   else if (!render->att_img_dims && !render->att_bloom &&
            cs->sync.att_img_dims)
      ;
   else if (cs->sync.att_bloom)
      cs->sync.att_img_dims = HK_IMG_DIM_ALL;
   /* The continuation's attachments: what it writes joins written_atts, and
    * only what both instances exclude stays excluded. The caller set the
    * continuation's lists (hk_render_sync_atts()). */
   if (!render->sync_atts_exact ||
       !hk_sync_att_list_union(&cs->sync.written_atts,
                               &render->sync_written_atts))
      cs->sync.atts_exact = false;
   hk_sync_att_list_intersect(&cs->sync.excl_atts, &render->sync_excl_atts);
   if (cs->sync.vtx_images) {
      if (cs->sync.vtx_exec) {
         struct hk_sync_dep img[HK_SYNC_NUM_SQ];
         req_for_mask(cmd, HK_SYNC_GFX_IMG | HK_SYNC_GFX_FRAG, img);
         dep_add_deferred(cmd, img);
         clamp_dep_before(cmd, cs, img, true);
         hk_sync_stream_wait(cs, img);
         cs->sync.vtx_images_epoch = cmd->sync.epoch;
      } else if (cs->sync.vtx_img_unsafe &&
                 hk_sync_stream_readonly_ta_ok(&cs->sync)) {
         /* The continuation's draws run in the same vertex half: re-derive
          * the narrowed wait from the intersected exclusion list and dims. */
         vertex_images_readonly_apply(cmd, cs);
      } else if (cs->sync.vtx_img_unsafe) {
         struct hk_sync_dep img[HK_SYNC_NUM_SQ];
         req_for_mask(cmd, HK_SYNC_GFX_IMG, img);
         clamp_dep_before(cmd, cs, img, true);
         hk_sync_stream_wait(cs, img);
         cs->sync.vtx_images_epoch = cmd->sync.epoch;
      } else {
         hk_sync_vertex_images_bloom_dims(cmd, cs, cs->sync.vtx_img_bloom,
                                          cs->sync.vtx_img_dims ?: HK_IMG_DIM_ALL);
      }
   }
   const uint16_t vtx_gates = hk_sync_stream_vtx_gates(&cs->sync);
   if (vtx_gates || cs->sync.vtx_indirect) {
      struct hk_sync_dep mem[HK_SYNC_NUM_SQ] = {{0}, {0}};
      if (vtx_gates)
         req_for_mask(cmd, vtx_gates, mem);
      if (cs->sync.vtx_vb && st->def_buf_barrier_vb_mask) {
         u_foreach_bit(i, st->def_buf_barrier_vb_mask) {
            for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
               dep_max(&mem[sq], &st->def_buf_barriers[i].dep[sq]);
         }
         cs->sync.vtx_vb_def_mask = st->def_buf_barrier_vb_mask;
         cs->sync.vtx_vb_def_gen = st->def_buf_barrier_gen;
      }
      if (cs->sync.vtx_indirect) {
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
            dep_max(&mem[sq], &st->req_vtx_indirect[sq]);
         if (st->def_buf_barrier_ind_mask) {
            u_foreach_bit(i, st->def_buf_barrier_ind_mask) {
               for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
                  dep_max(&mem[sq], &st->def_buf_barriers[i].dep[sq]);
            }
            cs->sync.vtx_ind_def_mask = st->def_buf_barrier_ind_mask;
            cs->sync.vtx_ind_def_gen = st->def_buf_barrier_gen;
         }
         cs->sync.vtx_indirect_epoch = cmd->sync.epoch;
      }
      clamp_dep_before(cmd, cs, mem, true);
      if (mem[HK_SYNC_VDM].cut || mem[HK_SYNC_VDM].prior ||
          mem[HK_SYNC_CDM].cut || mem[HK_SYNC_CDM].prior)
         hk_sync_stream_wait(cs, mem);
      if (cs->sync.vtx_mem)
         cs->sync.vtx_mem_epoch = cmd->sync.epoch;
      if (cs->sync.vtx_vb)
         cs->sync.vtx_vb_epoch = cmd->sync.epoch;
      if (cs->sync.vtx_ubo)
         cs->sync.vtx_ubo_epoch = cmd->sync.epoch;
      usc_inval_update_coverage(cs);
      if (cs->sync.usc_inval_elided &&
          (!st->usc_inval_vdm || !cs->sync.dep[HK_SYNC_VDM].cut ||
           cs->sync.dep[HK_SYNC_VDM].cut->sync.seq <
              st->usc_inval_vdm->sync.seq ||
           !usc_inval_waits_covered(cs, st->usc_inval_vdm)))
         hk_sync_restore_usc_inval(cmd, cs);
   }

   /* As hk_sync_begin_rendering() followed by the creation of cs: the
    * sequence numbers the instance starts after are those below the
    * stream's own and its pre-graphics slot. */
   st->in_pass = true;
   st->pass_start_seq = cs->sync.seq - 2;
   if (unlikely(st->pass_req_mask)) {
      memset(st->pass_req, 0, sizeof(st->pass_req));
      st->pass_req_mask = 0;
   }
   memset(st->pass_req_vtx_indirect, 0, sizeof(st->pass_req_vtx_indirect));
   st->pass_vdm = cs;
   st->in_pass_marker_cs = NULL;
   st->resume_pending = false;
   st->heap_pass = false;
   flush_pass_heap_slot(st);
   st->pass_fp_count = 0;
   st->pass_fp_exact = false;
   memset(st->pass_tile_wait, 0, sizeof(st->pass_tile_wait));
   memset(st->pass_tile_wait_frag, 0, sizeof(st->pass_tile_wait_frag));
   st->pass_att_wait = NULL;
   st->pass_pre_gfx_wait = NULL;
   st->suspended_pre_gfx_wait = NULL;
   st->pass_tile_first = st->pass_tile_last = cs;
   st->suspended_last = NULL;
}

void
hk_sync_undo_merge_rendering(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                             const struct hk_sync_stream *saved_sync,
                             struct hk_cs *saved_last_non_exact_gfx_vdm)
{
   struct hk_sync_state *st = &cmd->sync;
   const bool usc_still_elided = cs->sync.usc_inval_elided;
   cs->sync = *saved_sync;
   if (!usc_still_elided) {
      cs->sync.usc_inval_elided = false;
      cs->sync.usc_inval_anchor = NULL;
   }

   st->last_non_exact_gfx_vdm = saved_last_non_exact_gfx_vdm;
   st->pass_fp_count = 0;
   st->pass_fp_exact = false;
   memset(st->pass_tile_wait, 0, sizeof(st->pass_tile_wait));
   memset(st->pass_tile_wait_frag, 0, sizeof(st->pass_tile_wait_frag));
   st->pass_att_wait = NULL;
   st->pass_pre_gfx_wait = NULL;
   st->pass_tile_first = st->pass_tile_last = NULL;
   if (unlikely(st->pass_req_mask)) {
      memset(st->pass_req, 0, sizeof(st->pass_req));
      st->pass_req_mask = 0;
   }
   memset(st->pass_req_vtx_indirect, 0, sizeof(st->pass_req_vtx_indirect));
   st->pass_cdm_img_bloom = 0;
   st->in_pass = false;
   st->pass_vdm = NULL;
   st->in_pass_marker_cs = NULL;
   st->resume_pending = false;
   st->heap_pass = false;
   flush_pass_heap_slot(st);
   st->epoch++;
}

void
hk_sync_heap_used(struct hk_cmd_buffer *cmd)
{
   if (unlikely(cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);
   struct hk_sync_state *st = &cmd->sync;
   st->heap_pass = true;
   st->epoch++;

   /* The streams of this pass already created wait like the ones still to
    * come. */
   if (cmd->current_cs.gfx) {
      hk_sync_restore_usc_inval(cmd, cmd->current_cs.gfx);
      hk_sync_stream_wait_all(cmd, cmd->current_cs.gfx);
      usc_inval_update_coverage(cmd->current_cs.gfx);
   }
   st->usc_inval_vdm = NULL;
   if (cmd->current_cs.pre_gfx)
      hk_sync_stream_wait_all(cmd, cmd->current_cs.pre_gfx);
   if (cmd->current_cs.post_gfx) {
      /* A post-graphics stream opened for query availability alone carries
       * HK_SYNC_STAMP. Once this pass uses the geometry heap, hk_heap()
       * appends the heap-reset write to it, so promote it to HK_SYNC_GFX so
       * later heap passes and graphics barriers wait for the reset. */
      struct hk_cs *post = cmd->current_cs.post_gfx;
      post->sync.heap_reset_only = false;
      if (!(post->sync.kind & HK_SYNC_GFX)) {
         post->sync.kind |= HK_SYNC_GFX | HK_SYNC_GFX_MEM;
         post->fs2cs_flushed = false;
         note_last(cmd, post);
      }
      hk_sync_stream_wait_all(cmd, post);
   }
}

void
hk_sync_heap_slot_used(struct hk_cmd_buffer *cmd, uint8_t slot)
{
   assert(slot < HK_HEAP_SLOTS);
   if (unlikely(cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);
   struct hk_sync_state *st = &cmd->sync;
   flush_pass_heap_slot(st);
   st->pass_heap_slot = slot + 1;
   st->epoch++;

   struct hk_sync_dep hdep[HK_SYNC_NUM_SQ] = {
      {.cut = st->last_heap_slot[slot][HK_SYNC_VDM]},
      {.cut = st->last_heap_slot[slot][HK_SYNC_CDM]},
   };
   struct hk_cs *streams[3] = {
      cmd->current_cs.pre_gfx,
      cmd->current_cs.gfx,
      cmd->current_cs.post_gfx,
   };
   for (unsigned i = 0; i < 3; ++i) {
      struct hk_cs *s = streams[i];
      if (!s)
         continue;
      if (s->type == HK_CS_VDM)
         hk_sync_restore_usc_inval(cmd, s);
      s->sync.heap_slot = slot + 1;
      hk_sync_stream_wait(s, hdep);
      if (s->type == HK_CS_VDM)
         usc_inval_update_coverage(s);
      const unsigned sq = hk_sync_sq(s);
      st->pass_heap_last[sq] = hk_sync_later(st->pass_heap_last[sq], s);
   }
   st->usc_inval_vdm = NULL;
}

void
hk_sync_resolve_begin(struct hk_cmd_buffer *cmd, bool resumed)
{
   if (unlikely(cmd->state.oq_pending_render))
      hk_flush_oq_pending(cmd);
   struct hk_sync_state *st = &cmd->sync;
   st->epoch++;
   /* The first stream of a resumed pass waits on the parts in earlier command
    * buffers, but if nothing is drawn after the pass resumes there is none, or
    * it was dropped with its waits. As there, compute clears may stand in for
    * a part. */
   const uint16_t prior = resumed ? hk_sync_first_scope(HK_SYNC_GFX) : 0;
   st->internal[HK_SYNC_VDM] = (struct hk_sync_dep){
      .cut = st->last_any[HK_SYNC_VDM],
      .prior = prior,
   };
   st->internal[HK_SYNC_CDM] = (struct hk_sync_dep){
      .cut = st->last_any[HK_SYNC_CDM],
      .prior = prior,
   };
   st->internal_active = true;
   st->kind_override = HK_SYNC_GFX;
}

void
hk_sync_resolve_end(struct hk_cmd_buffer *cmd)
{
   struct hk_sync_state *st = &cmd->sync;
   st->epoch++;
   st->internal_active = false;
   st->internal[0] = (struct hk_sync_dep){0};
   st->internal[1] = (struct hk_sync_dep){0};
   st->kind_override = 0;
}

static void
fold_resolve_compute_waits(struct hk_cmd_buffer *cmd, const struct hk_cs *cs,
                           uint16_t dst_kind_mask,
                           const struct hk_sync_dep *extra_dep,
                           const struct hk_sync_dep *extra_dep_ta,
                           const struct hk_sync_footprint *fp,
                           struct hk_sync_dep out[HK_SYNC_NUM_SQ])
{
   struct hk_sync_state *st = &cmd->sync;

   /* Combine pending requirements for dst_kind_mask, any extra incoming
    * dependencies captured on a dropped resolve-only render stream, internal
    * resolve dependencies, and tile-hazard waits against earlier passes
    * touching dst_image. Clamp any cut >= cs to hk_sync_latest_before(cmd, sq, cs) so
    * earlier streams stay ordered without introducing a self-wait. */
   req_for_mask(cmd, dst_kind_mask, out);
   clamp_dep_before(cmd, cs, out, true);

   if (extra_dep) {
      struct hk_sync_dep edep[HK_SYNC_NUM_SQ];
      memcpy(edep, extra_dep, sizeof(edep));
      clamp_dep_before(cmd, cs, edep, true);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         dep_max(&out[sq], &edep[sq]);
   }
   if (extra_dep_ta) {
      struct hk_sync_dep edep_ta[HK_SYNC_NUM_SQ];
      memcpy(edep_ta, extra_dep_ta, sizeof(edep_ta));
      clamp_dep_before(cmd, cs, edep_ta, true);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         dep_max(&out[sq], &edep_ta[sq]);
   }
   if (st->internal_active) {
      struct hk_sync_dep idep[HK_SYNC_NUM_SQ];
      memcpy(idep, st->internal, sizeof(idep));
      clamp_dep_before(cmd, cs, idep, true);
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         dep_max(&out[sq], &idep[sq]);
   }

   struct hk_sync_dep tile_wait[HK_SYNC_NUM_SQ] = {{0}, {0}};
   util_dynarray_foreach(&cmd->sync_pass_records, struct hk_sync_pass_record,
                         rec) {
      if (!rec->last || rec->last == cs || !hk_sync_before(rec->last, cs))
         continue;
      if (footprints_share_tile(&rec->fp, fp)) {
         const unsigned sq = hk_sync_sq(rec->last);
         tile_wait[sq].cut = hk_sync_later(tile_wait[sq].cut, rec->last);
      }
   }
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      dep_max(&out[sq], &tile_wait[sq]);
}

bool
hk_sync_fold_resolve_would_raise_wait(
   struct hk_cmd_buffer *cmd, const struct hk_cs *cs, uint16_t dst_kind_mask,
   const struct hk_sync_dep *extra_dep, const struct hk_sync_dep *extra_dep_ta,
   const struct hk_image *dst_image, uint32_t level, uint32_t layer,
   uint32_t width, uint32_t height)
{
   assert(cs && cs->type == HK_CS_VDM);

   const struct hk_sync_footprint fp = {
      .preserve = false,
      .image = &dst_image->vk,
      .level = level,
      .layer0 = layer,
      .layer1 = layer + 1,
      .cx0 = 0,
      .cx1 = (int32_t)((width - 1) >> HK_SYNC_TILE_CELL_LOG2),
      .cy0 = 0,
      .cy1 = (int32_t)((height - 1) >> HK_SYNC_TILE_CELL_LOG2),
   };
   struct hk_sync_dep needed[HK_SYNC_NUM_SQ];
   fold_resolve_compute_waits(cmd, cs, dst_kind_mask, extra_dep, extra_dep_ta,
                              &fp, needed);

   /* Refuse if folding would pull a new CDM (async compute/transfer) wait onto
    * cs's fragment half — either an intra-CB cut or a cross-CB async prior bit
    * — which would serialize cs behind independent compute/transfer work that
    * only the separate resolve pass had to wait for. VDM-only fragment waits
    * (including clamping a post-pass render->resolve self-cut to an earlier
    * VDM pass or materializing att_barrier_fallback) stay on the same VDM
    * subqueue and do not add a direct wait on async CDM work. */
   const struct hk_sync_dep *cur_cdm = &cs->sync.dep[HK_SYNC_CDM];
   if (needed[HK_SYNC_CDM].cut &&
       (!cur_cdm->cut || hk_sync_before(cur_cdm->cut, needed[HK_SYNC_CDM].cut)))
      return true;
   const uint16_t cross_cb_cdm_async =
      HK_SYNC_COMPUTE | HK_SYNC_XFER | HK_SYNC_XFER_MEM |
      HK_SYNC_CHAIN_COMPUTE | HK_SYNC_CHAIN_BUILD;
   if ((needed[HK_SYNC_CDM].prior & ~cur_cdm->prior) & cross_cb_cdm_async)
      return true;
   return false;
}

void
hk_sync_fold_resolve_ex(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                        uint16_t dst_kind_mask,
                        const struct hk_sync_dep *extra_dep,
                        const struct hk_sync_dep *extra_dep_ta,
                        const struct hk_image *dst_image, uint32_t level,
                        uint32_t layer, uint32_t width, uint32_t height)
{
   struct hk_sync_state *st = &cmd->sync;
   assert(!st->in_pass && cs->type == HK_CS_VDM);
   assert(cs == list_last_entry(&cmd->control_streams, struct hk_cs, node));
   st->epoch++;

   const struct hk_sync_footprint fp = {
      .preserve = false,
      .image = &dst_image->vk,
      .level = level,
      .layer0 = layer,
      .layer1 = layer + 1,
      .cx0 = 0,
      .cx1 = (int32_t)((width - 1) >> HK_SYNC_TILE_CELL_LOG2),
      .cy0 = 0,
      .cy1 = (int32_t)((height - 1) >> HK_SYNC_TILE_CELL_LOG2),
   };
   struct hk_sync_dep dep[HK_SYNC_NUM_SQ];
   fold_resolve_compute_waits(cmd, cs, dst_kind_mask, extra_dep, extra_dep_ta,
                              &fp, dep);
   stream_wait_frag(cs, dep);

   sync_pass_record_append(cmd, &fp, cs, cs);

   const uint64_t dst_bloom = hk_image_att_bloom_cmd(cmd, &dst_image->vk);
   if (cs->sync.att_img_dims || !cs->sync.att_bloom)
      cs->sync.att_img_dims |= hk_image_type_att_dims(dst_image->vk.image_type);
   cs->sync.att_bloom |= dst_bloom;
   cs->sync.has_fs = true;
   if (cs->sync.atts_exact &&
       !hk_sync_att_list_add(&cs->sync.written_atts, dst_image, level, layer,
                             layer + 1, HK_SYNC_ATT_COLOR))
      cs->sync.atts_exact = false;
   if (cs->type == HK_CS_VDM && cmd->sync.cdm_ro_img_barrier_exec_count) {
      struct hk_sync_dep cdm_exec;
      cdm_ro_img_exec_dep(cmd, cs, &cdm_exec);
      if (cdm_exec.cut || cdm_exec.prior) {
         const struct hk_sync_dep cdep[HK_SYNC_NUM_SQ] = {{0}, cdm_exec};
         stream_wait_frag(cs, cdep);
      }
   }
   cs->sync.att_exact = false;
   hk_sync_reset_vtx_range_checked(&cs->sync);
   note_non_exact_gfx_vdm(cmd, cs);
   if (cs->sync.att_barrier_fallback) {
      att_barrier_stream_wait(cmd, cs, cs->sync.att_barrier_fallback);
      cs->sync.att_barrier_fallback = NULL;
   }
   if (cs->sync.cdm_ro_fallback.cut || cs->sync.cdm_ro_fallback.prior) {
      const struct hk_sync_dep cdep[HK_SYNC_NUM_SQ] = {
         {0}, cs->sync.cdm_ro_fallback,
      };
      stream_wait_frag(cs, cdep);
      cs->sync.cdm_ro_fallback = (struct hk_sync_dep){0};
   }
   if (st->att_barrier_vdm && cs->sync.seq <= st->att_barrier_vdm->sync.seq)
      hk_sync_fold_att_barrier(cmd);
   hk_sync_restore_usc_inval(cmd, cs);
   st->usc_inval_vdm = NULL;

   uint16_t added_kinds = dst_kind_mask & ~HK_SYNC_GFX_FRAG;
   if (added_kinds & HK_SYNC_XFER) {
      added_kinds = hk_sync_with_xfer_mem(added_kinds, cs->type == HK_CS_VDM);
      cs->sync.xfer_img_bloom |= dst_bloom;
   }
   cs->sync.kind |= added_kinds;
   u_foreach_bit(k, added_kinds)
      st->last[k][HK_SYNC_VDM] = cs;
   st->last_mask[HK_SYNC_VDM] |= added_kinds;
   st->last_any[HK_SYNC_VDM] = cs;
   if (dst_image->vk.tiling == VK_IMAGE_TILING_LINEAR)
      hk_sync_note_memory_write(cmd, cs);
}

void
hk_sync_fold_resolve(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                     const struct hk_image *dst_image, uint32_t level,
                     uint32_t layer, uint32_t width, uint32_t height)
{
   hk_sync_fold_resolve_ex(cmd, cs, HK_SYNC_XFER, NULL, NULL, dst_image, level,
                           layer, width, height);
}

/* The submit walk owns physical packet order, tile history and deferred
 * resets. hk_sync_dag.c resolves all recorded stream and boundary edges. */
/* Resolved requirement: -1 none, 0 earlier ioctls, >0 an index. */
typedef int32_t hk_sync_value;

#define HK_SYNC_NONE (-1)

static inline hk_sync_value
value_max(hk_sync_value a, hk_sync_value b)
{
   return a > b ? a : b;
}

static inline struct hk_sync_resolved *
submit_sync(const struct hk_sync_dag *dag, struct hk_cs *cs)
{
   return dag->resolved ? &dag->resolved[cs->sync.submit_slot]
                        : &cs->sync.resolved;
}

uint16_t
hk_sync_queue_kinds(const struct hk_sync_queue *q, unsigned sq)
{
   if (!q->exact_prior)
      return q->ever[sq];

   uint16_t kinds = 0;
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      if (q->last_absolute[k][sq])
         kinds |= BITFIELD_BIT(k);
   }
   return kinds;
}

uint16_t
hk_sync_queue_carried(const struct hk_sync_queue *q, unsigned sq)
{
   /* Legacy priors carry requirements only within one submission. */
   if (!q->exact_prior)
      return 0;

   uint64_t comp = q->tail[util_logbase2(HK_SYNC_COMPUTE)][sq];
   if (sq == HK_SYNC_VDM && !q->compute_ta_barriers)
      comp = MAX2(comp, q->tail_cdm_vdm_ta);
   const uint64_t every = MIN2(comp, q->tail[util_logbase2(HK_SYNC_XFER)][sq]);
   uint16_t kinds = 0;
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      if (q->tail[k][sq] > every)
         kinds |= BITFIELD_BIT(k);
   }
   if (sq == HK_SYNC_VDM && q->tail_cdm_vdm_ta > every)
      kinds |= HK_SYNC_COMPUTE;
   return kinds;
}

/* What a command buffer carries out for a destination class, with the image
 * barriers it keeps apart until submission. */
struct hk_sync_dep
hk_sync_carried_requirement(const struct hk_cmd_buffer *cmd, unsigned k, unsigned sq)
{
   const struct hk_sync_state *st = &cmd->sync;
   struct hk_sync_dep req = st->req[k][sq];
   if (BITFIELD_BIT(k) == HK_SYNC_GFX_FRAG) {
      if (sq == HK_SYNC_VDM) {
         req.cut = hk_sync_later(req.cut, st->att_barrier_vdm);
      } else if (st->cdm_ro_img_barrier_frag_count ||
                 st->cdm_ro_img_barrier_exec_count) {
         req.cut = hk_sync_later(req.cut, st->cdm_ro_img_barrier_frag_max_cdm);
         req.cut = hk_sync_later(req.cut, st->cdm_ro_img_barrier_exec_max_cdm);
         req.prior |= st->cdm_ro_img_barrier_frag_prior |
                      st->cdm_ro_img_barrier_exec_prior;
      }
   } else if (BITFIELD_BIT(k) == HK_SYNC_GFX_IMG) {
      if (sq == HK_SYNC_VDM) {
         req.cut = hk_sync_later(req.cut, st->frag_img_barrier_vtx_max_vdm);
      } else if (st->cdm_ro_img_barrier_vtx_count) {
         req.cut = hk_sync_later(req.cut, st->cdm_ro_img_barrier_vtx_max_cdm);
         req.prior |= st->cdm_ro_img_barrier_vtx_prior;
      }
   } else if (BITFIELD_BIT(k) == HK_SYNC_GFX_VTX_VB &&
              st->def_buf_barrier_vb_mask) {
      u_foreach_bit(i, st->def_buf_barrier_vb_mask)
         dep_max(&req, &st->def_buf_barriers[i].dep[sq]);
   }
   return req;
}

struct hk_sync_dep
hk_sync_carried_indirect(const struct hk_cmd_buffer *cmd, unsigned sq)
{
   const struct hk_sync_state *st = &cmd->sync;
   struct hk_sync_dep req = st->req_vtx_indirect[sq];
   if (st->def_buf_barrier_ind_mask) {
      u_foreach_bit(i, st->def_buf_barrier_ind_mask)
         dep_max(&req, &st->def_buf_barriers[i].dep[sq]);
   }
   return req;
}

/* The memory writer classes of the given kinds, with them. */
static uint16_t
with_writers(uint16_t kinds)
{
   return kinds | (kinds & HK_SYNC_GFX ? HK_SYNC_GFX_MEM : 0) |
          (kinds & HK_SYNC_XFER ? HK_SYNC_XFER_MEM : 0);
}

/* The classes that the first scope `prior` chains through, given those it
 * names. As chain_writers(), a scope narrowed to memory writers chains through
 * transfer work or the compute stages too, unless it names every memory
 * writer. */
static uint16_t
chain_classes(uint16_t prior, uint16_t chain)
{
   if (prior & HK_SYNC_GFX_MEM)
      return chain;
   if (prior & HK_SYNC_XFER_MEM)
      chain |= HK_SYNC_XFER;
   if (prior & HK_SYNC_CHAIN_COMPUTE_MEM)
      chain |= HK_SYNC_COMPUTE | HK_SYNC_CHAIN_COMPUTE;
   return chain;
}

void
hk_sync_note_tails(struct hk_sync_tails *tails, const struct hk_cmd_buffer *cmd)
{
   /* The barriers of one command buffer are already chained with each other. */
   uint16_t before[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ];
   memcpy(before, tails->kinds, sizeof(before));
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         const struct hk_sync_dep req = hk_sync_carried_requirement(cmd, k, sq);
         uint16_t chained = 0;
         u_foreach_bit(j,
                       chain_classes(req.prior, hk_sync_chain_kinds(req.prior)))
            chained |= before[j][sq];
         tails->kinds[k][sq] |=
            chained | hk_sync_first_scope(req.prior) |
            (req.cut ? req.cut->sync.kind & HK_SYNC_ALL : 0);
         tails->chained[k][sq] |= chained & ~with_writers(req.prior);
      }
   }
   const struct hk_sync_dep tareq = cmd->sync.req_cdm_vdm_ta;
   if (tareq.cut || tareq.prior) {
      const unsigned comp_k = util_logbase2(HK_SYNC_COMPUTE);
      uint16_t chained = 0;
      u_foreach_bit(j,
                    chain_classes(tareq.prior, hk_sync_chain_kinds(tareq.prior)))
         chained |= before[j][HK_SYNC_VDM];
      tails->kinds[comp_k][HK_SYNC_VDM] |=
         chained | hk_sync_first_scope(tareq.prior) |
         (tareq.cut ? tareq.cut->sync.kind & HK_SYNC_ALL : 0);
      tails->chained[comp_k][HK_SYNC_VDM] |=
         chained & ~with_writers(tareq.prior);
   }
}

/* Whether the first scope `prior` chains through the tails of the classes
 * `chain` to work that it does not name, nor the tails of the classes that wait
 * with it anyway. Or to a stage which goes on to what the command buffers
 * before the run made a class wait for, if nothing else leads to that class and
 * the stream is not in it. */
static bool
chain_lost(const struct hk_sync_tails *tails, uint16_t inside, uint16_t classes,
           uint16_t prior, uint16_t chain, unsigned sq)
{
   uint16_t chained = 0, waits = 0;
   u_foreach_bit(k, chain_classes(prior, chain))
      chained |= tails->kinds[k][sq];
   u_foreach_bit(k, classes)
      waits |= tails->kinds[k][sq];
   if (chained & ~HK_SYNC_CHAIN_STAGES & ~with_writers(prior) &
       ~(waits & ~with_writers(inside)))
      return true;

   const uint16_t stages =
      (hk_sync_first_scope(prior) | waits) & HK_SYNC_CHAIN_STAGES;
   const uint16_t further = chained & HK_SYNC_CHAIN_STAGES &
                            ~hk_sync_prior_cover(with_writers(prior) | stages);
   return hk_sync_chain_kinds_any(stages | further) &
          ~hk_sync_chain_kinds_any(stages) & ~classes;
}

bool
hk_sync_stream_chains(const struct hk_sync_tails *tails,
                      const uint16_t inside[HK_SYNC_NUM_SQ],
                      const struct hk_cs *cs, unsigned sqs)
{
   const struct hk_sync_stream *s = &cs->sync;
   /* The merged command is not a layout transition: it takes the requirements
    * of its own classes, not those of brl_carry. */
   const uint16_t classes =
      s->brl_transition ? hk_sync_full_kinds(s->kind) : stream_carry(cs);
   const uint16_t transition = s->brl_transition ? stream_carry(cs) : 0;
   u_foreach_bit(sq, sqs) {
      const uint16_t images =
         sq == HK_SYNC_VDM ? s->dep_ta_img_prior : s->dep_ta_cdm_img_prior;
      const uint16_t whole = s->dep[sq].prior;
      const uint16_t vertex = s->dep_ta[sq].prior | images;
      if (chain_lost(tails, inside[sq], classes, whole,
                     transition | stream_chain(cs, whole), sq) ||
          chain_lost(tails, inside[sq], s->kind, vertex,
                     stream_chain(cs, vertex), sq))
         return true;

      /* The barriers before this member can chain to a member too. */
      uint16_t chained = 0;
      u_foreach_bit(k, classes)
         chained |= tails->chained[k][sq];
      if (chained & with_writers(inside[sq]) & ~with_writers(whole))
         return true;
   }
   if (cs->type == HK_CS_CDM && (sqs & BITFIELD_BIT(HK_SYNC_VDM)) &&
       s->dep_cdm_vdm_ta.prior &&
       chain_lost(tails, inside[HK_SYNC_VDM], HK_SYNC_COMPUTE,
                  s->dep_cdm_vdm_ta.prior,
                  stream_chain(cs, s->dep_cdm_vdm_ta.prior), HK_SYNC_VDM))
      return true;
   return false;
}

bool
hk_sync_tails_chain(const struct hk_sync_tails *tails,
                    const uint16_t inside[HK_SYNC_NUM_SQ],
                    const struct hk_cmd_buffer *cmd)
{
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         const uint16_t prior = hk_sync_carried_requirement(cmd, k, sq).prior;
         if (chain_lost(tails, inside[sq], BITFIELD_BIT(k), prior,
                        hk_sync_chain_kinds(prior), sq))
            return true;
      }
   }
   if (cmd->sync.req_cdm_vdm_ta.prior &&
       chain_lost(tails, inside[HK_SYNC_VDM], HK_SYNC_COMPUTE,
                  cmd->sync.req_cdm_vdm_ta.prior,
                  hk_sync_chain_kinds(cmd->sync.req_cdm_vdm_ta.prior),
                  HK_SYNC_VDM))
      return true;
   return false;
}

bool
hk_sync_host_flush_prefix(struct hk_sync_queue *q, uint16_t kinds,
                          const uint64_t base[HK_SYNC_NUM_SQ],
                          const uint32_t count[HK_SYNC_NUM_SQ],
                          uint16_t barrier[HK_SYNC_NUM_SQ],
                          uint64_t prior[HK_SYNC_NUM_SQ])
{
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      barrier[sq] = DRM_ASAHI_BARRIER_NONE;
      prior[sq] = 0;

      if (q->exact_prior) {
         /* What the DAG gives a stream of every kind whose first
          * scope is `kinds`, at the end of the submission: the latest
          * command of those kinds, and every requirement still carried, as
          * a stream recorded at the dependency itself would have picked up;
          * and the submission's last command on the subqueue (see
          * hk_sync.h). A command of this submission within the 16-bit field
          * is named by its position, any other by its ordinal. Waits are
          * prefixes. */
         uint64_t v = 0;
         u_foreach_bit(k, kinds)
            v = MAX2(v, q->last_absolute[k][sq]);
         for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k)
            v = MAX2(v, q->tail[k][sq]);
         if (sq == HK_SYNC_VDM)
            v = MAX2(v, q->tail_cdm_vdm_ta);
         v = MAX2(v, q->wait_floor[sq]);
         v = MAX2(v, q->sem_wait_floor[sq]);
         if (count[sq])
            v = MAX2(v, base[sq] + count[sq]);
         if (v > base[sq] && v - base[sq] < DRM_ASAHI_BARRIER_NONE)
            barrier[sq] = (uint16_t)(v - base[sq]);
         else
            prior[sq] = v;
      } else if (count[sq]) {
         /* Legacy prefixes carry no history to resolve against here: follow
          * the submission's last command on the subqueue, */
         barrier[sq] = MIN2(count[sq], DRM_ASAHI_BARRIER_NONE - 1);
      } else if (q->ever[sq]) {
         /* or with none, every command of earlier ioctls. */
         barrier[sq] = 0;
      }
   }

   if (q->exact_prior) {
      if (q->submitted[HK_SYNC_CDM] == UINT64_MAX)
         return false;
      /* Ordinal is intentionally omitted from recent_cdm[]: this runs outside
       * hk_sync_queue_undo_begin/end and the DAG fails closed on
       * any ordinal absent from recent_cdm[]. */
      q->submitted[HK_SYNC_CDM]++;
   }
   return true;
}

uint16_t
hk_sync_cmd_kinds(const struct hk_cmd_buffer *cmd, unsigned sq)
{
   uint16_t kinds = 0;
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      if (cmd->sync.last[k][sq])
         kinds |= BITFIELD_BIT(k);
   }
   return kinds;
}

/* Tile hazards across submissions (hk_sync.h). */
static bool
recent_may_run(const struct hk_sync_queue *q, uint64_t completed)
{
   return q->recent_count && q->recent_max > completed;
}

/* Complete writes only need tile-hazard ordering against a pass preserving
 * pixels/layers. Keep the full footprints: a future preserving pass must
 * still wait for complete writes that have not retired.
 */
static bool
submit_preserves_tiles(struct hk_cmd_buffer *const *cmdbufs, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      util_dynarray_foreach(&cmdbufs[i]->sync_pass_records,
                            struct hk_sync_pass_record, rec) {
         if (rec->fp.preserve)
            return true;
      }
   }
   return false;
}

bool
hk_sync_submit_needs_completed(const struct hk_queue *queue,
                               struct hk_cmd_buffer *const *cmdbufs,
                               unsigned count)
{
   const struct hk_sync_queue *q = &queue->sync;
   /* A serialized queue never overlaps two commands, so no earlier
    * submission can share a tile with this one while it runs. */
   if (q->serialize || !q->recent_count)
      return false;
   if (q->precise_tile_evictions && !q->last_preserve &&
       !submit_preserves_tiles(cmdbufs, count))
      return false;
   for (unsigned i = 0; i < count; ++i) {
      if (util_dynarray_num_elements(&cmdbufs[i]->sync_pass_records,
                                     struct hk_sync_pass_record))
         return true;
   }
   return false;
}

bool
hk_sync_submit_has_unretired_priors(const struct hk_queue *queue)
{
   const struct hk_sync_queue *q = &queue->sync;
   return q->exact_prior && q->retired_count > 0 &&
          (q->submitted[HK_SYNC_VDM] > q->retired_ord[HK_SYNC_VDM] ||
           q->submitted[HK_SYNC_CDM] > q->retired_ord[HK_SYNC_CDM]);
}

bool
hk_sync_submit_needs_prior_prune(const struct hk_queue *queue,
                                 struct hk_cmd_buffer *const *cmdbufs,
                                 unsigned count,
                                 const uint64_t wait_floor[HK_SYNC_NUM_SQ],
                                 bool host_flush)
{
   if (!hk_sync_submit_has_unretired_priors(queue))
      return false;

   const struct hk_sync_queue *q = &queue->sync;
   if (host_flush)
      return true;

   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (wait_floor && wait_floor[sq] > q->retired_ord[sq])
         return true;
      if (q->tail_vtx_indirect[sq] > q->retired_ord[sq] ||
          q->tail_buf_mem_linear_img[sq] > q->retired_ord[sq] ||
          (sq == HK_SYNC_VDM &&
           q->tail_cdm_vdm_ta > q->retired_ord[HK_SYNC_VDM]) ||
          q->sem_wait_floor[sq] > q->retired_ord[sq])
         return true;
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         if (q->tail[k][sq] > q->retired_ord[sq])
            return true;
      }
   }

   for (unsigned i = 0; i < count; ++i) {
      const struct hk_cmd_buffer *cmd = cmdbufs[i];
      if (cmd->sync.buf_barrier_skipped_gfx_img ||
          cmd->sync.def_buf_barrier_count ||
          cmd->sync.req_cdm_vdm_ta.prior)
         return true;
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         if (cmd->sync.req_vtx_indirect[sq].prior)
            return true;
      }
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            if (cmd->sync.req[k][sq].prior)
               return true;
         }
      }
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (cs->sync.dep[HK_SYNC_VDM].prior ||
             cs->sync.dep[HK_SYNC_CDM].prior ||
             cs->sync.dep_ta[HK_SYNC_VDM].prior ||
             cs->sync.dep_ta[HK_SYNC_CDM].prior ||
             cs->sync.dep_cdm_vdm_ta.prior ||
             cs->sync.dep_ta_img_prior || cs->sync.dep_ta_cdm_img_prior ||
             cs->sync.cdm_ro_fallback.prior ||
             cs->sync.vtx_images || cs->sync.vtx_indirect ||
             hk_sync_heap_slots(&cs->sync))
            return true;
      }
   }

   return false;
}

static void
sync_advance_retired(struct hk_sync_queue *q, uint64_t completed)
{
   if (!q->retired_count || completed <= q->retired_checked_completed)
      return;
   q->retired_checked_completed = completed;

   uint64_t prev_ord[HK_SYNC_NUM_SQ] = {
      q->retired_ord[HK_SYNC_VDM], q->retired_ord[HK_SYNC_CDM],
   };
   while (q->retired_count) {
      unsigned first = (q->retired_next + HK_SYNC_RETIRED_RING -
                        q->retired_count) % HK_SYNC_RETIRED_RING;
      if (q->retired[first].point > completed)
         break;
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
         q->retired_ord[sq] = MAX2(q->retired_ord[sq], q->retired[first].ord[sq]);
      q->retired_count--;
   }

   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const uint64_t ret = q->retired_ord[sq];
      if (!ret || ret == prev_ord[sq])
         continue;
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         if (q->last_absolute[k][sq] <= ret)
            q->last_absolute[k][sq] = 0;
         if (q->tail[k][sq] <= ret) {
            q->tail[k][sq] = 0;
            if (sq == HK_SYNC_CDM && BITFIELD_BIT(k) == HK_SYNC_GFX_IMG)
               q->tail_cdm_img_bloom = 0;
         }
      }
      if (q->tail_vtx_indirect[sq] <= ret)
         q->tail_vtx_indirect[sq] = 0;
      if (q->tail_buf_mem_linear_img[sq] <= ret)
         q->tail_buf_mem_linear_img[sq] = 0;
      if (sq == HK_SYNC_VDM && q->tail_cdm_vdm_ta <= ret)
         q->tail_cdm_vdm_ta = 0;
      if (q->sem_wait_floor[sq] <= ret)
         q->sem_wait_floor[sq] = 0;
   }
}

static void
undo_save_recent(struct hk_sync_queue *q, uint32_t idx)
{
   struct hk_sync_queue_undo *u = q->undo;
   if (!u || u->recent_full_saved)
      return;
   if (u->recent_count < HK_SYNC_UNDO_RECENT_INLINE) {
      struct hk_sync_undo_recent *e = &u->recent_saved[u->recent_count++];
      e->idx = idx;
      memcpy(&e->val, &q->recent[idx], sizeof(e->val));
      return;
   }
   memcpy(u->recent_full, q->recent, sizeof(q->recent));
   for (unsigned i = u->recent_count; i-- > 0;)
      memcpy(&u->recent_full[u->recent_saved[i].idx], &u->recent_saved[i].val,
             sizeof(u->recent_full[0]));
   u->recent_full_saved = true;
}

static void
undo_save_vdm_att(struct hk_sync_queue *q, uint32_t idx)
{
   struct hk_sync_queue_undo *u = q->undo;
   if (!u || u->vdm_att_full_saved)
      return;
   if (u->vdm_att_count < HK_SYNC_UNDO_VDM_ATT_INLINE) {
      struct hk_sync_undo_vdm_att *e = &u->vdm_att_saved[u->vdm_att_count++];
      e->idx = idx;
      memcpy(&e->val, &q->recent_vdm_att[idx], sizeof(e->val));
      return;
   }
   memcpy(u->vdm_att_full, q->recent_vdm_att, sizeof(q->recent_vdm_att));
   for (unsigned i = u->vdm_att_count; i-- > 0;)
      memcpy(&u->vdm_att_full[u->vdm_att_saved[i].idx],
             &u->vdm_att_saved[i].val, sizeof(u->vdm_att_full[0]));
   u->vdm_att_full_saved = true;
}

static void
undo_save_cdm(struct hk_sync_queue *q, uint32_t idx)
{
   struct hk_sync_queue_undo *u = q->undo;
   if (!u || u->cdm_full_saved)
      return;
   if (u->cdm_count < HK_SYNC_UNDO_CDM_INLINE) {
      struct hk_sync_undo_cdm *e = &u->cdm_saved[u->cdm_count++];
      e->idx = idx;
      memcpy(&e->val, &q->recent_cdm[idx], sizeof(e->val));
      return;
   }
   memcpy(u->cdm_full, q->recent_cdm, sizeof(q->recent_cdm));
   for (unsigned i = u->cdm_count; i-- > 0;)
      memcpy(&u->cdm_full[u->cdm_saved[i].idx], &u->cdm_saved[i].val,
             sizeof(u->cdm_full[0]));
   u->cdm_full_saved = true;
}

static void
undo_save_retired(struct hk_sync_queue *q, uint32_t idx)
{
   struct hk_sync_queue_undo *u = q->undo;
   if (!u || u->retired_full_saved)
      return;
   if (u->retired_count < HK_SYNC_UNDO_RETIRED_INLINE) {
      struct hk_sync_undo_retired *e = &u->retired_saved[u->retired_count++];
      e->idx = idx;
      memcpy(&e->val, &q->retired[idx], sizeof(e->val));
      return;
   }
   memcpy(u->retired_full, q->retired, sizeof(q->retired));
   for (unsigned i = u->retired_count; i-- > 0;)
      memcpy(&u->retired_full[u->retired_saved[i].idx],
             &u->retired_saved[i].val, sizeof(u->retired_full[0]));
   u->retired_full_saved = true;
}

void
hk_sync_queue_undo_rollback(struct hk_sync_queue *q,
                            const struct hk_sync_queue_undo *u)
{
   q->undo = NULL;
   memcpy(q, u->scalars, offsetof(struct hk_sync_queue, undo));
   if (u->recent_full_saved) {
      memcpy(q->recent, u->recent_full, sizeof(q->recent));
   } else {
      for (unsigned i = u->recent_count; i-- > 0;)
         memcpy(&q->recent[u->recent_saved[i].idx], &u->recent_saved[i].val,
                sizeof(q->recent[0]));
   }
   if (u->vdm_att_full_saved) {
      memcpy(q->recent_vdm_att, u->vdm_att_full, sizeof(q->recent_vdm_att));
   } else {
      for (unsigned i = u->vdm_att_count; i-- > 0;)
         memcpy(&q->recent_vdm_att[u->vdm_att_saved[i].idx],
                &u->vdm_att_saved[i].val, sizeof(q->recent_vdm_att[0]));
   }
   if (u->cdm_full_saved) {
      memcpy(q->recent_cdm, u->cdm_full, sizeof(q->recent_cdm));
   } else {
      for (unsigned i = u->cdm_count; i-- > 0;)
         memcpy(&q->recent_cdm[u->cdm_saved[i].idx], &u->cdm_saved[i].val,
                sizeof(q->recent_cdm[0]));
   }
   if (u->retired_full_saved) {
      memcpy(q->retired, u->retired_full, sizeof(q->retired));
   } else {
      for (unsigned i = u->retired_count; i-- > 0;)
         memcpy(&q->retired[u->retired_saved[i].idx], &u->retired_saved[i].val,
                sizeof(q->retired[0]));
   }
}

static void
sync_record_retired(struct hk_sync_queue *q, uint64_t point)
{
   if (!point)
      return;
   if (point <= q->retired_checked_completed)
      q->retired_checked_completed = 0;
   /* Keep outstanding records in point order. If several records share a
    * point (or a later record has a lower point), its cumulative ordinals
    * subsume the older record as soon as the older point can be reached.
    */
   while (q->retired_count) {
      unsigned prev = (q->retired_next + HK_SYNC_RETIRED_RING - 1) %
                      HK_SYNC_RETIRED_RING;
      if (q->retired[prev].point < point)
         break;
      q->retired_next = prev;
      q->retired_count--;
   }
   undo_save_retired(q, q->retired_next);
   q->retired[q->retired_next].point = point;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      q->retired[q->retired_next].ord[sq] = q->submitted[sq];
   q->retired_next = (q->retired_next + 1) % HK_SYNC_RETIRED_RING;
   q->retired_count = MIN2(q->retired_count + 1, HK_SYNC_RETIRED_RING);
}

/* Whether a footprint of an earlier render or compute fill that shares a
 * tile with fp needs only fp's fragment half ordered after it
 * (hk_sync_queue::load_hazard_frag for VDM,
 * hk_sync_queue::load_hazard_frag_cdm for CDM). */
static bool
load_hazard_frag(const struct hk_sync_queue *q, enum hk_sync_sq sq,
                 const struct hk_sync_footprint *earlier,
                 const struct hk_sync_footprint *fp)
{
   const bool ok =
      sq == HK_SYNC_VDM ? q->load_hazard_frag : q->load_hazard_frag_cdm;
   return ok && footprints_whole_tiles(earlier, fp);
}

/* A whole-tile load can wait at FRAG even if a different, older partial
 * tile forces a TA dependency. Preserve separate maxima for the two. */
struct tile_edges {
   uint64_t full[HK_SYNC_NUM_SQ];
   uint64_t ta[HK_SYNC_NUM_SQ];
};

static void
tile_edge(struct tile_edges *edges, unsigned sq, uint64_t ord, bool frag_only)
{
   uint64_t value = ord ?: UINT64_MAX;
   edges->full[sq] = MAX2(edges->full[sq], value);
   if (!frag_only)
      edges->ta[sq] = MAX2(edges->ta[sq], value);
}

static void
tile_candidate(struct tile_edges *edges, const struct hk_sync_queue *q,
               const struct hk_sync_footprint *fp, unsigned i)
{
   const struct hk_sync_recent *r = &q->recent[i];
   if (footprints_share_tile(&r->fp, fp))
      tile_edge(edges, r->sq, r->ordinal, load_hazard_frag(q, r->sq, &r->fp, fp));
}

static struct tile_edges
recent_conflict(const struct hk_sync_queue *q, const struct hk_sync_footprint *fp,
                uint64_t completed, const struct recent_tile_index *index,
                const uint16_t *live_recent, unsigned live_recent_count,
                uint64_t live_recent_bloom)
{
   struct tile_edges edges = {0};
   if (!recent_may_run(q, completed) ||
       (q->precise_tile_evictions && !fp->preserve && !q->last_preserve))
      return edges;

   /* Eviction loses the ordinal. Order the affected engine up to its
    * submitted prefix, retaining the stage if every evicted tile was whole. */
   const uint64_t evicted = q->precise_tile_evictions && !fp->preserve
                               ? q->evicted_preserve : q->evicted;
   if (evicted > completed) {
      if (q->evicted_cdm > completed)
         tile_edge(&edges, HK_SYNC_CDM, 0, q->load_hazard_frag_cdm &&
                   !fp->partial && q->evicted_cdm_partial <= completed);
      if (q->evicted_vdm > completed)
         tile_edge(&edges, HK_SYNC_VDM, 0, q->load_hazard_frag &&
                   !fp->partial && q->evicted_vdm_partial <= completed);
      if (!edges.full[0] && !edges.full[1]) {
         tile_edge(&edges, HK_SYNC_VDM, 0, false);
         tile_edge(&edges, HK_SYNC_CDM, 0, false);
         return edges;
      }
   }

   if (index || live_recent) {
      const uint64_t mask = tile_bloom_mask(fp);
      if ((live_recent_bloom & mask) != mask)
         return edges;
   }
   if (index) {
      for (uint16_t i = index->head[tile_bucket(fp)]; i != UINT16_MAX;
           i = index->next[i])
         tile_candidate(&edges, q, fp, i);
   } else if (live_recent) {
      for (unsigned i = 0; i < live_recent_count; ++i)
         tile_candidate(&edges, q, fp, live_recent[i]);
   } else {
      const uint32_t n = MIN2(q->recent_count, HK_SYNC_RECENT_FOOTPRINTS);
      for (uint32_t i = 0; i < n; ++i) {
         if (q->recent[i].point > completed)
            tile_candidate(&edges, q, fp, i);
      }
   }
   return edges;
}

static void
recent_build_live_accel(const struct hk_sync_queue *q, uint64_t completed,
                        struct recent_tile_index *recent_index,
                        uint16_t live_recent[HK_SYNC_RECENT_LIVE_SMALL],
                        unsigned *live_recent_count_out,
                        uint64_t *live_recent_bloom_out,
                        bool *recent_has_index_out, bool *recent_has_live_out)
{
   unsigned live_recent_count = 0;
   uint64_t live_recent_bloom = 0;
   bool recent_has_index = false;
   bool recent_has_live = false;
   const uint32_t n = MIN2(q->recent_count, HK_SYNC_RECENT_FOOTPRINTS);
   if (!q->recent_non_monotonic) {
      /* Normal submissions record monotonic timeline points, so all live
       * entries sit in a contiguous suffix ending at recent_next - 1. For
       * small live sets (e.g. depth-2 pipelining), scan those indices
       * directly (gated by a 64-bit bloom) and avoid zeroing/populating the
       * 1 KiB hash table. */
      for (uint32_t k = 0; k < n; ++k) {
         const uint32_t idx =
            (q->recent_next + HK_SYNC_RECENT_FOOTPRINTS - 1 - k) %
            HK_SYNC_RECENT_FOOTPRINTS;
         if (q->recent[idx].point <= completed)
            break;
         live_recent_bloom |= tile_bloom_mask(&q->recent[idx].fp);
         if (!recent_has_index) {
            if (live_recent_count < HK_SYNC_RECENT_LIVE_SMALL) {
               live_recent[live_recent_count++] = (uint16_t)idx;
               continue;
            }
            memset(recent_index, 0xff, sizeof(*recent_index));
            for (unsigned j = 0; j < live_recent_count; ++j) {
               const uint16_t prev = live_recent[j];
               const unsigned b = tile_bucket(&q->recent[prev].fp);
               recent_index->next[prev] = recent_index->head[b];
               recent_index->head[b] = prev;
            }
            recent_has_index = true;
         }
         const unsigned bucket = tile_bucket(&q->recent[idx].fp);
         recent_index->next[idx] = recent_index->head[bucket];
         recent_index->head[bucket] = (uint16_t)idx;
      }
      if (!recent_has_index)
         recent_has_live = true;
   } else {
      memset(recent_index, 0xff, sizeof(*recent_index));
      for (uint32_t i = 0; i < n; ++i) {
         if (q->recent[i].point <= completed)
            continue;
         live_recent_bloom |= tile_bloom_mask(&q->recent[i].fp);
         const unsigned bucket = tile_bucket(&q->recent[i].fp);
         recent_index->next[i] = recent_index->head[bucket];
         recent_index->head[bucket] = (uint16_t)i;
      }
      recent_has_index = true;
   }
   *live_recent_count_out = live_recent_count;
   *live_recent_bloom_out = live_recent_bloom;
   *recent_has_index_out = recent_has_index;
   *recent_has_live_out = recent_has_live;
}

bool
hk_sync_test_recent_conflict_parity(const struct hk_sync_queue *q,
                                    const struct hk_sync_footprint *fp,
                                    uint64_t completed, uint8_t *engines_out,
                                    uint8_t *frag_only_out)
{
   struct recent_tile_index recent_index;
   uint16_t live_recent[HK_SYNC_RECENT_LIVE_SMALL];
   unsigned live_recent_count = 0;
   uint64_t live_recent_bloom = 0;
   bool recent_has_index = false;
   bool recent_has_live = false;
   if (recent_may_run(q, completed)) {
      recent_build_live_accel(q, completed, &recent_index, live_recent,
                              &live_recent_count, &live_recent_bloom,
                              &recent_has_index, &recent_has_live);
   }

   const struct tile_edges fast = recent_conflict(
      q, fp, completed, recent_has_index ? &recent_index : NULL,
      recent_has_live ? live_recent : NULL, live_recent_count, live_recent_bloom);
   const struct tile_edges ref = recent_conflict(q, fp, completed, NULL, NULL, 0, 0);
   uint8_t mask = 0, frag = 0;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      if (fast.full[sq])
         mask |= BITFIELD_BIT(sq);
      if (fast.full[sq] && !fast.ta[sq])
         frag |= BITFIELD_BIT(sq);
   }
   if (engines_out)
      *engines_out = mask;
   if (frag_only_out)
      *frag_only_out = frag;
   return memcmp(&fast, &ref, sizeof(fast)) == 0;
}

static void
recent_add(struct hk_sync_queue *q, const struct hk_sync_footprint *fp,
           uint64_t point, enum hk_sync_sq sq, uint32_t index)
{
   if (q->recent_count && point < q->recent_last_point)
      q->recent_non_monotonic = true;
   q->recent_last_point = point;

   struct hk_sync_recent *slot = &q->recent[q->recent_next];
   if (q->recent_count >= HK_SYNC_RECENT_FOOTPRINTS) {
      q->evicted = MAX2(q->evicted, slot->point);
      if (slot->sq == HK_SYNC_CDM) {
         q->evicted_cdm = MAX2(q->evicted_cdm, slot->point);
         if (slot->fp.partial)
            q->evicted_cdm_partial = MAX2(q->evicted_cdm_partial, slot->point);
      } else {
         q->evicted_vdm = MAX2(q->evicted_vdm, slot->point);
         if (slot->fp.partial)
            q->evicted_vdm_partial = MAX2(q->evicted_vdm_partial, slot->point);
      }
      if (q->precise_tile_evictions && slot->fp.preserve)
         q->evicted_preserve = MAX2(q->evicted_preserve, slot->point);
   }
   if (q->precise_tile_evictions && fp->preserve)
      q->last_preserve = MAX2(q->last_preserve, point);
   undo_save_recent(q, q->recent_next);
   *slot = (struct hk_sync_recent){
      .fp = *fp, .point = point, .sq = sq,
      .ordinal = q->exact_prior && index ? q->submitted[sq] + index : 0,
   };
   q->recent_next = (q->recent_next + 1) % HK_SYNC_RECENT_FOOTPRINTS;
   q->recent_count = MIN2(q->recent_count + 1, HK_SYNC_RECENT_FOOTPRINTS);
   q->recent_max = MAX2(q->recent_max, point);
}

/* Raise a resolved barrier field to at least v (-1 none, 0 earlier ioctls).
 * With exact priors, a position past the 16-bit field raises the absolute
 * prior instead (see hk_sync_dag_node). */
static void
barrier_at_least(const struct hk_queue *queue, unsigned sq, uint16_t *barrier,
                 uint64_t *prior, hk_sync_value v)
{
   if (queue->sync.exact_prior && v >= DRM_ASAHI_BARRIER_NONE) {
      *prior = MAX2(*prior, queue->sync.submitted[sq] + (uint64_t)v);
      return;
   }
   const hk_sync_value cur =
      *barrier == DRM_ASAHI_BARRIER_NONE ? HK_SYNC_NONE : *barrier;
   if (v > cur)
      *barrier = (uint16_t)v;
}

struct submit_footprint {
   struct hk_sync_footprint fp;
   hk_sync_value index;
   enum hk_sync_sq sq;
   uint32_t next_by_image;
};

static inline uint64_t
sync_resolved_abs_dep(uint64_t base, uint16_t barrier, uint64_t prior)
{
   return barrier == DRM_ASAHI_BARRIER_NONE ? prior : MAX2(prior, base + barrier);
}

static inline bool
vdm_stream_ta_demote_safe(const struct hk_cs *cs, uint16_t kind,
                          bool alias_stale)
{
   return cs && cs->type == HK_CS_VDM && !cs->sync.has_fs &&
          !hk_cs_uses_rt(cs) && !(kind & HK_SYNC_GFX_MEM) &&
          !cs->sync.alias_image_render &&
          !alias_stale && !cs->sync.brl_transition &&
          render_written_exact(&cs->sync, kind) && !cs->fused_copy &&
          !cs->oq_pending_count && !cs->oq_stamps.size &&
          !cs->oq_stamp[0].handle && !cs->oq_stamp[1].handle &&
          !cs->oq_stamp[2].handle && !cs->oq_stamp[3].handle &&
          !cs->timestamp.start.handle && !cs->timestamp.end.handle &&
          !cs->timestamp.vtx_end.handle && !cs->query_access &&
          !cs->query_access_untracked && !cs->query_access_ranges.size &&
          !cs->g17p_timestamp_query && !cs->has_host_flush;
}

static void
vdm_att_ring_add(struct hk_sync_queue *q, uint64_t ordinal,
                 const struct hk_cs *cs, uint16_t kind, bool alias_stale)
{
   struct hk_sync_vdm_att *slot = &q->recent_vdm_att[q->recent_vdm_att_next];
   if (q->recent_vdm_att_count >= HK_SYNC_RECENT_VDM_ATT)
      q->recent_vdm_att_evicted =
         MAX2(q->recent_vdm_att_evicted, slot->ordinal);
   undo_save_vdm_att(q, q->recent_vdm_att_next);
   /* kind is the stream's kind at submission (an ALIAS_BIT render may have
    * become a memory writer since recording). */
   const bool mem_writer = (kind & HK_SYNC_GFX_MEM) != 0;
   const bool exact = !alias_stale && render_written_exact(&cs->sync, kind);
   memset(slot, 0, sizeof(*slot));
   slot->ordinal = ordinal;
   slot->att_bloom =
      (mem_writer || alias_stale) ? UINT64_MAX : cs->sync.att_bloom;
   slot->read_img_bloom = cs->sync.read_img_bloom;
   slot->att_img_dims =
      (mem_writer || alias_stale) ? HK_IMG_DIM_ALL : cs->sync.att_img_dims;
   slot->atts_exact = exact;
   slot->writes_memory = mem_writer;
   slot->has_fs = cs->sync.has_fs;
   slot->ta_demote_safe = vdm_stream_ta_demote_safe(cs, kind, alias_stale);
   if (exact)
      slot->written_atts = cs->sync.written_atts;
   q->recent_vdm_att_next =
      (q->recent_vdm_att_next + 1) % HK_SYNC_RECENT_VDM_ATT;
   q->recent_vdm_att_count =
      MIN2(q->recent_vdm_att_count + 1, HK_SYNC_RECENT_VDM_ATT);
}

bool
hk_sync_pure_image_compute(const struct hk_cs *cs, uint16_t kind)
{
   return cs && cs->type == HK_CS_CDM &&
          (kind & HK_SYNC_COMPUTE) != 0 &&
          (kind & ~(HK_SYNC_COMPUTE | HK_SYNC_GFX_MEM |
                    HK_SYNC_GFX_INDIRECT)) == 0 &&
          !hk_cs_uses_rt(cs) && cs->sync.cdm_pure_opt_img_cmds > 0 &&
          cs->sync.cdm_pure_opt_img_cmds == cs->stats.cmds &&
          !cs->sync.cdm_pure_opt_img_poisoned &&
          cs->sync.cdm_write_img_dims != 0 &&
          !cs->sync.brl_transition &&
          !cs->sync.heap_reset_only &&
          !hk_sync_heap_slots(&cs->sync) &&
          !cs->render_pack_compute_internal &&
          !cs->imm_writes.size &&
          !cs->pending_indirect.size &&
          !cs->query_access &&
          !cs->query_access_untracked &&
          !cs->query_access_ranges.size &&
          !cs->imm_write_query_ranges.size &&
          !cs->imm_write_query_untracked &&
          !cs->g17p_timestamp_query &&
          !cs->has_host_flush &&
          !cs->query_reset_pending &&
          !cs->host_qcopies.size &&
          !cs->oq_pending_count &&
          !cs->oq_stamps.size &&
          !cs->timestamp.start.handle &&
          !cs->timestamp.end.handle &&
          !cs->timestamp.vtx_end.handle &&
          hk_cs_end_alias_count(cs) == 0;
}

static void
cdm_ring_push(struct hk_sync_queue *q, uint64_t ordinal, uint64_t vdm_wait,
              uint8_t write_img_dims, uint64_t write_img_bloom,
              uint64_t write_img_alias_gen, bool pure_opt_img)
{
   struct hk_sync_cdm_rec *slot = &q->recent_cdm[q->recent_cdm_next];
   if (q->recent_cdm_count >= HK_SYNC_RECENT_CDM)
      q->recent_cdm_evicted = MAX2(q->recent_cdm_evicted, slot->ordinal);
   undo_save_cdm(q, q->recent_cdm_next);
   memset(slot, 0, sizeof(*slot));
   slot->ordinal = ordinal;
   slot->vdm_wait = vdm_wait;
   slot->write_img_dims = write_img_dims;
   slot->write_img_bloom = write_img_bloom;
   slot->write_img_alias_gen = write_img_alias_gen;
   slot->pure_opt_img = pure_opt_img;
   q->recent_cdm_next = (q->recent_cdm_next + 1) % HK_SYNC_RECENT_CDM;
   q->recent_cdm_count = MIN2(q->recent_cdm_count + 1, HK_SYNC_RECENT_CDM);
}

static void
cdm_ring_add(struct hk_sync_queue *q, uint64_t ordinal, const struct hk_cs *cs,
             uint16_t kind, const struct hk_sync_resolved *r, bool alias_stale,
             uint64_t cur_alias_gen)
{
   const bool pure = !alias_stale && hk_sync_pure_image_compute(cs, kind);
   const uint64_t vdm_wait = MAX2(
      sync_resolved_abs_dep(q->submitted[HK_SYNC_VDM], r->barrier[HK_SYNC_VDM],
                            r->prior[HK_SYNC_VDM]),
      sync_resolved_abs_dep(q->submitted[HK_SYNC_VDM],
                            r->barrier_ta[HK_SYNC_VDM],
                            r->prior_ta[HK_SYNC_VDM]));
   const uint64_t write_bloom =
      pure && cs->sync.cdm_write_img_bloom
         ? cs->sync.cdm_write_img_bloom
         : UINT64_MAX;
   cdm_ring_push(q, ordinal, vdm_wait, pure ? cs->sync.cdm_write_img_dims : 0,
                 write_bloom, cur_alias_gen, pure);
}

static void
cdm_ring_add_opaque(struct hk_sync_queue *q, uint64_t ordinal)
{
   cdm_ring_push(q, ordinal, 0, 0, UINT64_MAX, 0, false);
}

static void
cdm_ring_poison_ord(struct hk_sync_queue *q, uint64_t ord)
{
   const uint32_t n = MIN2(q->recent_cdm_count, HK_SYNC_RECENT_CDM);
   for (uint32_t i = 0; i < n; ++i) {
      if (q->recent_cdm[i].ordinal == ord) {
         if (q->recent_cdm[i].pure_opt_img) {
            undo_save_cdm(q, i);
            q->recent_cdm[i].pure_opt_img = false;
            q->recent_cdm[i].write_img_dims = 0;
            q->recent_cdm[i].write_img_bloom = UINT64_MAX;
            q->recent_cdm[i].write_img_alias_gen = 0;
         }
         break;
      }
   }
}

static void
sync_remap_recent_cdm(struct hk_sync_queue *q, uint64_t base_cdm,
                      const struct hk_sync_cdm_remap *map,
                      uint32_t max_old_cdm)
{
   const uint32_t ring_count = q->recent_cdm_count;
   const uint32_t ring_start =
      (q->recent_cdm_next + HK_SYNC_RECENT_CDM - ring_count) %
      HK_SYNC_RECENT_CDM;
   for (uint32_t k = 0; k < ring_count; ++k) {
      const uint32_t slot = (ring_start + k) % HK_SYNC_RECENT_CDM;
      struct hk_sync_cdm_rec *e = &q->recent_cdm[slot];
      if (e->ordinal <= base_cdm)
         continue;
      const uint64_t off = e->ordinal - base_cdm;
      if (off > max_old_cdm)
         continue;
      if (map[off].index == map[off - 1].index) {
         undo_save_cdm(q, slot);
         e->ordinal = 0;
         e->pure_opt_img = false;
         e->write_img_dims = 0;
         e->write_img_bloom = UINT64_MAX;
         e->write_img_alias_gen = 0;
      } else {
         const uint64_t mapped = base_cdm + map[off].index;
         const uint64_t new_vdm = MAX2(e->vdm_wait, map[off - 1].vdm);
         if (e->ordinal != mapped || e->vdm_wait != new_vdm) {
            undo_save_cdm(q, slot);
            e->ordinal = mapped;
            e->vdm_wait = new_vdm;
         }
      }
   }
   if (q->recent_cdm_evicted > base_cdm) {
      const uint64_t off = q->recent_cdm_evicted - base_cdm;
      if (off <= max_old_cdm) {
         const uint32_t mapped = map[off].index;
         q->recent_cdm_evicted = mapped > 0 ? base_cdm + mapped : map[off].prior;
      }
   }
}

static inline uint16_t
submit_stream_kind(const struct hk_cs *cs, bool alias_mem_stale)
{
   const uint16_t kind =
      cs->sync.kind |
      ((alias_mem_stale && cs->sync.alias_image_render) ? HK_SYNC_GFX_MEM : 0);
   return hk_sync_with_xfer_mem(kind, cs->type == HK_CS_VDM);
}

void
hk_sync_assign_submit_slots(struct hk_cmd_buffer *cmd)
{
   uint32_t slot = 0;
   list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node)
      cs->sync.submit_slot = slot++;
}

/* The part of the queue tail on subqueue sq that a leading top-of-pipe
 * timestamp of a later submission must latch after (hk_queue.c,
 * last_tail_point). The stamp's first scope is empty, so only an earlier
 * dependency whose second scope holds it orders it: one with TOP_OF_PIPE or
 * ALL_COMMANDS among its destination stages, as a second scope holds the
 * destination stages and those logically later (Vulkan 1.3, 7.1.2), and no
 * stage precedes TOP_OF_PIPE. hk_sync_kinds_dst() names every class for
 * those, and the compute and transfer classes keep their requirement through
 * every narrowing of a destination (hk_sync_barrier(),
 * brl_sync_image_barrier_kinds()): the lower of their tails is at least what
 * any such dependency asks. A tail of one class alone, such as a
 * COMPUTE_SHADER destination raises between dispatches, leaves it as it was. */
static uint64_t
stamp_tail(const struct hk_sync_queue *q, unsigned sq)
{
   uint64_t comp = q->tail[util_logbase2(HK_SYNC_COMPUTE)][sq];
   if (sq == HK_SYNC_VDM)
      comp = MAX2(comp, q->tail_cdm_vdm_ta);
   return MIN2(comp, q->tail[util_logbase2(HK_SYNC_XFER)][sq]);
}

void
hk_sync_apply_wait_tails(
   struct hk_sync_queue *q, uint64_t completed,
   const uint64_t wait_tail[HK_SYNC_NUM_KINDS][HK_SYNC_NUM_SQ],
   const uint64_t wait_any_floor[HK_SYNC_NUM_SQ], bool *stamp_raised_out)
{
   if (stamp_raised_out)
      *stamp_raised_out = false;
   if (!q->exact_prior)
      return;

   if (completed)
      sync_advance_retired(q, completed);

   const uint64_t stamp_before[HK_SYNC_NUM_SQ] = {
      stamp_raised_out ? stamp_tail(q, HK_SYNC_VDM) : 0,
      stamp_raised_out ? stamp_tail(q, HK_SYNC_CDM) : 0,
   };

   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      const uint64_t ret = q->retired_ord[sq];
      if (wait_any_floor && wait_any_floor[sq] > ret &&
          wait_any_floor[sq] > q->sem_wait_floor[sq])
         q->sem_wait_floor[sq] = wait_any_floor[sq];
      if (!wait_tail)
         continue;
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         const uint64_t v = wait_tail[k][sq];
         if (v > ret && v > q->tail[k][sq])
            q->tail[k][sq] = v;
      }
   }

   if (stamp_raised_out) {
      *stamp_raised_out =
         stamp_tail(q, HK_SYNC_VDM) > stamp_before[HK_SYNC_VDM] ||
         stamp_tail(q, HK_SYNC_CDM) > stamp_before[HK_SYNC_CDM];
   }
}

static bool
hk_sync_queue_cs_is_deferrable_heap_reset(const struct hk_sync_queue *q,
                                          const struct hk_cs *cs)
{
   return q && !q->serialize && cs && cs->type == HK_CS_CDM &&
          cs->sync.heap_reset_only && cs->sync.heap_slot > 0 &&
          cs->sync.heap_slot <= HK_HEAP_SLOTS && cs->stats.calls == 0 &&
          !cs->timestamp.start.handle && !cs->timestamp.end.handle &&
          !cs->timestamp.vtx_end.handle && !cs->oq_pending_count &&
          !cs->oq_stamps.size && !cs->query_access &&
          !cs->query_access_untracked && !cs->query_access_ranges.size &&
          !cs->imm_write_query_ranges.size && !cs->imm_write_query_untracked &&
          !cs->query_reset_pending;
}

bool
hk_sync_cs_is_deferrable_heap_reset(const struct hk_queue *queue,
                                    const struct hk_cs *cs)
{
   return hk_sync_queue_cs_is_deferrable_heap_reset(&queue->sync, cs);
}

struct hk_sync_deferred_reset {
   struct hk_cs *cs;
   struct hk_sync_resolved res;
   struct hk_sync_resolved *slot_ptr;
   struct hk_sync_resolved *out_ptr;
   bool simultaneous;
};

struct hk_sync_flushed_reset {
   struct hk_cs *before_cs;
   struct hk_sync_deferred_reset entry;
};

static inline bool
sync_prefix_covers_first(const struct hk_queue *queue,
                         const uint32_t covered[HK_SYNC_NUM_SQ],
                         const uint16_t barrier[HK_SYNC_NUM_SQ],
                         const uint64_t prior[HK_SYNC_NUM_SQ])
{
   for (unsigned d = 0; d < HK_SYNC_NUM_SQ; ++d) {
      if (covered[d] == 0)
         continue;
      const uint16_t b = barrier[d];
      if (b != DRM_ASAHI_BARRIER_NONE && covered[d] <= b)
         return true;
      if (queue->sync.exact_prior &&
          prior[d] >= queue->sync.submitted[d] + (uint64_t)covered[d])
         return true;
   }
   return false;
}

static inline void
sync_barrier_at_least_first(const struct hk_queue *queue,
                            enum hk_sync_sq first_sq,
                            uint16_t *barrier, uint64_t *prior)
{
   if (queue->sync.exact_prior) {
      const uint64_t base = queue->sync.submitted[first_sq];
      const uint64_t cur = MAX2(
         *barrier != DRM_ASAHI_BARRIER_NONE ? base + (uint64_t)*barrier : 0,
         *prior);
      if (cur < base + 1) {
         *barrier = 1;
         *prior = 0;
      }
   } else {
      barrier_at_least(queue, first_sq, barrier, prior, 1);
   }
}

static void
sync_finish_resolved_chain_and_prune(struct hk_queue *queue, bool chain,
                                     bool *seen_first,
                                     uint32_t covered[HK_SYNC_NUM_SQ],
                                     enum hk_sync_sq first_sq,
                                     struct hk_cs *cs,
                                     struct hk_sync_resolved *r)
{
   const unsigned sq = hk_sync_sq(cs);
   if (chain) {
      bool covers = false;

      if (!*seen_first) {
         /* This is the first command. */
         *seen_first = true;
         covers = true;
      } else {
         if (!sync_prefix_covers_first(queue, covered, r->barrier, r->prior)) {
            /* The first command is index 1 on its subqueue. */
            sync_barrier_at_least_first(queue, first_sq, &r->barrier[first_sq],
                                        &r->prior[first_sq]);
         }
         if (cs->type != HK_CS_CDM && cs->m5_vertex_tps) {
            r->barrier_ta[HK_SYNC_VDM] = r->barrier[HK_SYNC_VDM];
            r->prior_ta[HK_SYNC_VDM] = r->prior[HK_SYNC_VDM];
         }
         if (cs->type != HK_CS_CDM &&
             !sync_prefix_covers_first(queue, covered, r->barrier_ta,
                                       r->prior_ta)) {
            /* Order the vertex/tiling half after the first command without
             * forcing it onto the whole render's later prefixes. Also ensure
             * the whole render's first_sq prefix is at least 1 so barrier_ta
             * never exceeds barrier and FRAGMENT_BARRIERS direct publication
             * remains eligible when the whole render only covered command #1
             * transitively via the other subqueue. */
            sync_barrier_at_least_first(queue, first_sq,
                                        &r->barrier_ta[first_sq],
                                        &r->prior_ta[first_sq]);
            sync_barrier_at_least_first(queue, first_sq, &r->barrier[first_sq],
                                        &r->prior[first_sq]);
         }
         covers = true;
      }

      if (covers && covered[sq] == 0)
         covered[sq] = r->index;
   }

   /* Prune exact historical priors already retired on the queue timeline
    * before computing ta_split so stale ordinals (e.g. an old GFX_MEM
    * render) do not block fragment-only barriers or direct submission. */
   if (queue->sync.exact_prior) {
      for (unsigned d = 0; d < HK_SYNC_NUM_SQ; ++d) {
         const uint64_t ret = queue->sync.retired_ord[d];
         if (ret) {
            if (r->prior[d] <= ret)
               r->prior[d] = 0;
            if (r->prior_ta[d] <= ret)
               r->prior_ta[d] = 0;
         }
      }
   }

   /* A render's vertex half may wait for less than its fragment half
    * whenever the kernel orders the halves separately. Both the first-command
    * chain above and tile hazards maintain both halves independently, so
    * ta_split stays intact across prepended flushes, timestamp carriers, and
    * legacy input-sync chains. */
   r->ta_split = false;
   if (cs->type != HK_CS_CDM) {
      if (cs->m5_vertex_tps) {
         r->barrier_ta[HK_SYNC_VDM] = r->barrier[HK_SYNC_VDM];
         r->prior_ta[HK_SYNC_VDM] = r->prior[HK_SYNC_VDM];
      }
      for (unsigned d = 0; d < HK_SYNC_NUM_SQ; ++d) {
         r->ta_split |= r->barrier_ta[d] != r->barrier[d] ||
                        r->prior_ta[d] != r->prior[d];
      }
   } else if (queue->sync.compute_ta_barriers && queue->sync.exact_prior &&
              !queue->sync.serialize) {
      r->barrier_ta[HK_SYNC_CDM] = r->barrier[HK_SYNC_CDM];
      r->prior_ta[HK_SYNC_CDM] = r->prior[HK_SYNC_CDM];
      const uint64_t base_vdm = queue->sync.submitted[HK_SYNC_VDM];
      const uint64_t fs_vdm = sync_resolved_abs_dep(
         base_vdm, r->barrier[HK_SYNC_VDM], r->prior[HK_SYNC_VDM]);
      const uint64_t ta_vdm = sync_resolved_abs_dep(
         base_vdm, r->barrier_ta[HK_SYNC_VDM], r->prior_ta[HK_SYNC_VDM]);
      if (ta_vdm > fs_vdm) {
         r->ta_split = true;
      } else {
         r->barrier_ta[HK_SYNC_VDM] = r->barrier[HK_SYNC_VDM];
         r->prior_ta[HK_SYNC_VDM] = r->prior[HK_SYNC_VDM];
      }
   } else {
      memcpy(r->barrier_ta, r->barrier, sizeof(r->barrier_ta));
      memcpy(r->prior_ta, r->prior, sizeof(r->prior_ta));
   }
}

static void
sync_flush_deferred_slot(struct hk_queue *queue, struct hk_sync_dag *ss,
                         struct hk_sync_deferred_reset deferred[HK_HEAP_SLOTS],
                         uint8_t defer_order[HK_HEAP_SLOTS],
                         unsigned *defer_count, unsigned hs, bool chain,
                         bool *seen_first, uint32_t covered[HK_SYNC_NUM_SQ],
                         enum hk_sync_sq first_sq, struct hk_cs *before_cs,
                         struct util_dynarray *flushed_in_cb)
{
   struct hk_sync_deferred_reset *d = &deferred[hs];
   if (!d->cs)
      return;

   d->res.index = ++ss->count[HK_SYNC_CDM];
   if (queue->sync.exact_prior)
      cdm_ring_add_opaque(&queue->sync,
                          queue->sync.submitted[HK_SYNC_CDM] + d->res.index);
   ss->heap[hs][HK_SYNC_CDM] = ss->base[HK_SYNC_CDM] + d->res.index;
   ss->heap_mask[HK_SYNC_CDM] |= BITFIELD_BIT(hs);
   if (before_cs) {
      *d->slot_ptr = d->res;
      struct hk_sync_flushed_reset f = {
         .before_cs = before_cs,
         .entry = *d,
      };
      util_dynarray_append(flushed_in_cb, f);
   } else {
      sync_finish_resolved_chain_and_prune(queue, chain, seen_first, covered,
                                           first_sq, d->cs, &d->res);
      *d->slot_ptr = d->res;
      if (d->out_ptr && !d->simultaneous)
         *d->out_ptr = d->res;
   }

   d->cs = NULL;
   for (unsigned i = 0; i < *defer_count; ++i) {
      if (defer_order[i] == hs) {
         memmove(&defer_order[i], &defer_order[i + 1],
                 (*defer_count - 1 - i) * sizeof(defer_order[0]));
         (*defer_count)--;
         break;
      }
   }
}

bool
hk_sync_resolve_submit_ex(struct hk_queue *queue,
                          struct hk_cmd_buffer *const *cmdbufs, unsigned count,
                          bool first_cdm_is_flush, bool chain_first,
                          uint64_t completed, struct hk_sync_resolved *out,
                          bool *tail_raised_out)
{
   if (tail_raised_out)
      *tail_raised_out = false;

   /* Validate all ordinal arithmetic before mutating command or queue state.
    * Historical ordinals use zero for absence, so wrapping them is invalid.
    * Positions past the 16-bit relative fields become absolute ordinals.
    * The queue checks the total stream count, including room for injected
    * commands, before calling the resolver. Only walk the streams again if
    * that bound alone cannot rule out overflow. */
   if (queue->sync.exact_prior) {
      if (unlikely(queue->sync.submitted[HK_SYNC_VDM] > UINT64_MAX - UINT32_MAX ||
                   queue->sync.submitted[HK_SYNC_CDM] > UINT64_MAX - UINT32_MAX)) {
         uint64_t added[HK_SYNC_NUM_SQ] = {0, first_cdm_is_flush ? 1 : 0};
         for (unsigned i = 0; i < count; ++i) {
            list_for_each_entry(struct hk_cs, cs, &cmdbufs[i]->control_streams, node)
               ++added[hk_sync_sq(cs)];
         }
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            if (queue->sync.submitted[sq] > UINT64_MAX - added[sq])
               return false;
         }
      }
      if (completed)
         sync_advance_retired(&queue->sync, completed);
   }

   /* The temporary list orders different command buffers of this submit.
    * With only one, recorded dependencies already order all its passes.
    * Publish its original records to queue history after resolving hazards,
    * avoiding an allocation and a second copy without exposing this submit
    * as earlier history to itself.
    */
   const bool direct_footprints =
      queue->sync.direct_single_footprints && count == 1;

   bool indexed = !queue->sync.precise_tile_evictions ||
                  queue->sync.last_preserve ||
                  submit_preserves_tiles(cmdbufs, count);
   if (indexed) {
      indexed = false;
      for (unsigned i = 0; i < count && !indexed; ++i) {
         indexed = util_dynarray_num_elements(
            &cmdbufs[i]->sync_pass_records, struct hk_sync_pass_record) != 0;
      }
   }
   bool indexed_submitted = indexed && !direct_footprints;
   struct recent_tile_index recent_index;
   uint32_t submitted_head[TILE_BUCKETS];
   uint16_t live_recent[HK_SYNC_RECENT_LIVE_SMALL];
   unsigned live_recent_count = 0;
   uint64_t live_recent_bloom = 0;
   bool recent_has_index = false;
   bool recent_has_live = false;
   if (indexed_submitted)
      memset(submitted_head, 0xff, sizeof(submitted_head));
   if (indexed && recent_may_run(&queue->sync, completed)) {
      recent_build_live_accel(&queue->sync, completed, &recent_index,
                              live_recent, &live_recent_count,
                              &live_recent_bloom, &recent_has_index,
                              &recent_has_live);
   }

   struct hk_sync_dag ss;
   hk_sync_dag_init(&ss, &queue->sync, first_cdm_is_flush);
   const uint64_t stamp_before[HK_SYNC_NUM_SQ] = {
      stamp_tail(&queue->sync, HK_SYNC_VDM),
      stamp_tail(&queue->sync, HK_SYNC_CDM),
   };
   struct util_dynarray submitted;
   util_dynarray_init(&submitted, NULL);
   struct hk_sync_deferred_reset deferred[HK_HEAP_SLOTS] = {0};
   uint8_t defer_order[HK_HEAP_SLOTS] = {0};
   unsigned defer_count = 0;
   struct util_dynarray flushed_in_cb = UTIL_DYNARRAY_INIT;

   if (queue->sync.exact_prior && first_cdm_is_flush)
      cdm_ring_add_opaque(&queue->sync, ss.base[HK_SYNC_CDM] + 1);

   /* Legacy kernels attach input syncs to the first hardware command only;
    * the caller requests that chain when needed. A sparse flush must still
    * precede everything. Every
    * command that does not already follow the first one transitively gets
    * an explicit wait on it. Waits are prefixes, so following any command
    * that follows the first is enough. */
   /* The first command is the first stream of the first command buffer that
    * emits any: command buffers without streams (barrier-only or empty) send
    * nothing to the kernel. Without any command there is nothing to chain. */
   int first_sq = first_cdm_is_flush ? HK_SYNC_CDM : -1;
   for (unsigned i = 0; first_sq < 0 && i < count; ++i) {
      if (!list_is_empty(&cmdbufs[i]->control_streams))
         first_sq = hk_sync_sq(list_first_entry(&cmdbufs[i]->control_streams,
                                                struct hk_cs, node));
   }
   const bool chain = (chain_first || first_cdm_is_flush) && first_sq >= 0;

   /* covered[sq]: the lowest index on sq of a command that follows the
    * first command, 0 if none yet. A wait on prefix b of subqueue d
    * follows the first command when covered[d] is within that prefix. */
   uint32_t covered[HK_SYNC_NUM_SQ] = {0, first_cdm_is_flush ? 1 : 0};
   bool seen_first = first_cdm_is_flush;
   uint16_t submit_ever[HK_SYNC_NUM_SQ] = {0, 0};

   /* Cuts and pass records name streams within this command buffer.
    * Look up their fields in this occurrence before moving on to the next. */
   for (unsigned i = 0; i < count; ++i) {
      struct hk_cmd_buffer *cmd = cmdbufs[i];
      const bool simultaneous =
         cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      assert(!simultaneous || out || list_is_empty(&cmd->control_streams));
      ss.resolved = simultaneous ? out : NULL;
      const struct hk_device *cmd_dev = hk_cmd_buffer_device(cmd);
      const bool alias_mem_stale =
         cmd->sync.has_alias_image_render &&
         (!cmd_dev || cmd->sync.buffer_alias_mem_gen !=
                         p_atomic_read(&cmd_dev->buffer_alias_mem_gen));
      const uint64_t cur_alias_gen =
         cmd_dev
            ? __atomic_load_n(&cmd_dev->image_va_alias_gen, __ATOMIC_ACQUIRE)
            : 0;
      const bool alias_att_bloom_stale =
         cmd->sync.used_alias_att_bloom &&
         (!cmd_dev || cmd->sync.alias_att_bloom_gen != cur_alias_gen);
      ss.cur_alias_gen = cur_alias_gen;
      ss.linear_alias = !hk_sync_submit_no_linear_image_alias(cmd_dev);
      ss.type_alias = !hk_sync_no_cross_type_image_alias(cmd_dev);
      ss.compat_3d = !cmd_dev ||
                     p_atomic_read(&cmd_dev->live_3d_image_2d_view_compat);
      ss.stale_memory = alias_mem_stale;
      ss.stale_images = alias_att_bloom_stale;
      if (!simultaneous && unlikely(alias_mem_stale) &&
          cmd->sync.has_usc_inval_elided) {
         list_for_each_entry(struct hk_cs, it, &cmd->control_streams, node) {
            if (it->sync.usc_inval_elided)
               hk_sync_restore_usc_inval(cmd, it);
         }
         cmd->sync.has_usc_inval_elided = false;
      }

      assert(!cmd->sync.lead_ts_vdm);
      if (cmd->sync.heap_pass && defer_count) {
         while (defer_count)
            sync_flush_deferred_slot(queue, &ss, deferred, defer_order,
                                     &defer_count, defer_order[0], chain,
                                     &seen_first, covered, first_sq, NULL,
                                     NULL);
      }

      ss.cdm_start = ss.base[HK_SYNC_CDM] + ss.count[HK_SYNC_CDM];
      util_dynarray_clear(&flushed_in_cb);

      struct hk_sync_resolved *cmd_out_base = out;
      unsigned cmd_stream_idx = 0;
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         if (!simultaneous && unlikely(alias_mem_stale) &&
             cs->sync.alias_image_render)
            cs->sync.kind = hk_sync_with_xfer_mem(
               cs->sync.kind | HK_SYNC_GFX_MEM, cs->type == HK_CS_VDM);

         struct hk_sync_resolved *slot_ptr = submit_sync(&ss, cs);
         struct hk_sync_resolved *stream_out_ptr =
            cmd_out_base ? &cmd_out_base[cmd_stream_idx] : NULL;
         cmd_stream_idx++;

         const bool deferrable =
            unlikely(cs->sync.heap_reset_only) &&
            hk_sync_cs_is_deferrable_heap_reset(queue, cs);

         if (!deferrable && hk_sync_heap_slots(&cs->sync)) {
            u_foreach_bit(hs, hk_sync_heap_slots(&cs->sync)) {
               if (deferred[hs].cs)
                  sync_flush_deferred_slot(queue, &ss, deferred, defer_order,
                                           &defer_count, hs, chain, &seen_first,
                                           covered, first_sq, cs,
                                           &flushed_in_cb);
            }
         }
         if (defer_count) {
            for (unsigned j = 0; j < defer_count; ) {
               const unsigned hs = defer_order[j];
               if (cs->sync.dep[HK_SYNC_CDM].cut == deferred[hs].cs ||
                   cs->sync.dep_ta[HK_SYNC_CDM].cut == deferred[hs].cs) {
                  sync_flush_deferred_slot(queue, &ss, deferred, defer_order,
                                           &defer_count, hs, chain, &seen_first,
                                           covered, first_sq, cs,
                                           &flushed_in_cb);
               } else {
                  j++;
               }
            }
         }
         if (deferrable) {
            const unsigned hs = cs->sync.heap_slot - 1;
            if (deferred[hs].cs)
               sync_flush_deferred_slot(queue, &ss, deferred, defer_order,
                                        &defer_count, hs, chain, &seen_first,
                                        covered, first_sq, cs, &flushed_in_cb);
         }

         struct hk_sync_resolved tmp_res;
         struct hk_sync_resolved *r = deferrable ? &tmp_res : slot_ptr;
         if (!deferrable)
            r->index = ++ss.count[hk_sync_sq(cs)];
         else
            r->index = 0;
         const uint16_t kind = submit_stream_kind(cs, alias_mem_stale);
         hk_sync_dag_node(&ss, cmd, cs, kind, r);
         if (queue->sync.exact_prior && cs->type == HK_CS_VDM)
            vdm_att_ring_add(&queue->sync, ss.base[HK_SYNC_VDM] + r->index,
                             cs, kind, alias_att_bloom_stale || alias_mem_stale);

         if (deferrable) {
            const unsigned hs = cs->sync.heap_slot - 1;
            deferred[hs] = (struct hk_sync_deferred_reset){
               .cs = cs,
               .res = tmp_res,
               .slot_ptr = slot_ptr,
               .out_ptr = stream_out_ptr,
               .simultaneous = simultaneous,
            };
            defer_order[defer_count++] = hs;
         }
      }

      /* Tile hazards: an instance sharing a tile with an instance of an
       * earlier command buffer of this submission waits on that one, and
       * with a live earlier submission on the conflicting ordinal. A
       * legacy kernel orders the entire previous submission instead.
       * Within the command buffer the recorded
       * dependency already orders it. The vertex half waits too, as for the
       * in-pass hazard (hk_sync_stream_created()), unless this instance is
       * a render pass and every such tile is a whole tile an earlier render
       * or compute fill wrote (load_hazard_frag()): then the fragment half
       * alone (vf). */
      util_dynarray_foreach(&cmd->sync_pass_records,
                            struct hk_sync_pass_record, rec) {
         if (!rec->first || !rec->last)
            continue;
         const bool render_consumer = rec->first->type == HK_CS_VDM;
         hk_sync_value v[HK_SYNC_NUM_SQ] = {HK_SYNC_NONE, HK_SYNC_NONE};
         hk_sync_value vf[HK_SYNC_NUM_SQ] = {HK_SYNC_NONE, HK_SYNC_NONE};
#define SUBMITTED_CONFLICT(e)                                                  \
   do {                                                                        \
      if (footprints_share_tile(&(e)->fp, &rec->fp)) {                          \
         hk_sync_value *slot =                                                 \
            render_consumer &&                                                 \
               load_hazard_frag(&queue->sync, (e)->sq, &(e)->fp, &rec->fp)     \
               ? &vf[(e)->sq]                                                  \
               : &v[(e)->sq];                                                  \
         *slot = value_max(*slot, (e)->index);                                 \
      }                                                                        \
   } while (0)
         if (!direct_footprints &&
             util_dynarray_num_elements(&submitted, struct submit_footprint)) {
            if (indexed_submitted) {
               for (uint32_t j = submitted_head[tile_bucket(&rec->fp)];
                    j != TILE_INDEX_NONE;) {
                  const struct submit_footprint *e = util_dynarray_element(
                     &submitted, struct submit_footprint, j);
                  SUBMITTED_CONFLICT(e);
                  j = e->next_by_image;
               }
            } else {
               util_dynarray_foreach(&submitted, struct submit_footprint, e)
                  SUBMITTED_CONFLICT(e);
            }
         }
#undef SUBMITTED_CONFLICT
         const struct tile_edges recent =
            recent_conflict(&queue->sync, &rec->fp, completed,
                            recent_has_index ? &recent_index : NULL,
                            recent_has_live ? live_recent : NULL,
                            live_recent_count, live_recent_bloom);
         struct hk_sync_resolved *r = submit_sync(&ss, rec->first);
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            const uint64_t earlier = recent.full[sq];
            const uint64_t earlier_ta = render_consumer ? recent.ta[sq] : earlier;
            hk_sync_value whole = value_max(v[sq], vf[sq]);
            hk_sync_value ta = v[sq];
            if (queue->sync.exact_prior) {
               /* Host copies, fused renders and absorbed timestamps can
                * shift ordinals down after the footprint was recorded.
                * Bound the recorded upper limit by the committed prefix. */
               const uint64_t start = queue->sync.submitted[sq];
               if (whole == HK_SYNC_NONE && earlier)
                  r->prior[sq] = MAX2(r->prior[sq], MIN2(earlier, start));
               if (ta == HK_SYNC_NONE && earlier_ta)
                  r->prior_ta[sq] = MAX2(r->prior_ta[sq], MIN2(earlier_ta, start));
            } else {
               if (whole == HK_SYNC_NONE && earlier)
                  whole = 0;
               if (ta == HK_SYNC_NONE && earlier_ta)
                  ta = 0;
            }
            if (whole != HK_SYNC_NONE)
               barrier_at_least(queue, sq, &r->barrier[sq], &r->prior[sq],
                                whole);
            if (ta != HK_SYNC_NONE)
               barrier_at_least(queue, sq, &r->barrier_ta[sq],
                                &r->prior_ta[sq], ta);
         }
      }
      if (!direct_footprints) {
         util_dynarray_foreach(&cmd->sync_pass_records,
                               struct hk_sync_pass_record, rec) {
            if (!rec->last)
               continue;
            if (indexed_submitted && util_dynarray_num_elements(
                  &submitted, struct submit_footprint) >= TILE_INDEX_NONE)
               indexed_submitted = false;
            const struct submit_footprint e = {
               .fp = rec->fp,
               .index = (hk_sync_value)submit_sync(&ss, rec->last)->index,
               .sq = hk_sync_sq(rec->last),
               .next_by_image = indexed_submitted
                                   ? submitted_head[tile_bucket(&rec->fp)]
                                   : TILE_INDEX_NONE,
            };
            if (indexed_submitted)
               submitted_head[tile_bucket(&rec->fp)] = util_dynarray_num_elements(
                  &submitted, struct submit_footprint);
            util_dynarray_append(&submitted, e);
         }
      }

      hk_sync_dag_boundary(&ss, cmd);
      unsigned flushed_pos = 0;
      const unsigned flushed_total =
         util_dynarray_num_elements(&flushed_in_cb,
                                    struct hk_sync_flushed_reset);
      list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
         while (flushed_pos < flushed_total) {
            struct hk_sync_flushed_reset *f =
               util_dynarray_element(&flushed_in_cb,
                                     struct hk_sync_flushed_reset, flushed_pos);
            if (f->before_cs != cs)
               break;
            sync_finish_resolved_chain_and_prune(queue, chain, &seen_first,
                                                 covered, first_sq, f->entry.cs,
                                                 &f->entry.res);
            *f->entry.slot_ptr = f->entry.res;
            if (f->entry.out_ptr && !f->entry.simultaneous)
               *f->entry.out_ptr = f->entry.res;
            flushed_pos++;
         }

         const unsigned sq = hk_sync_sq(cs);
         struct hk_sync_resolved *r = submit_sync(&ss, cs);
         const uint16_t kind = submit_stream_kind(cs, alias_mem_stale);
         submit_ever[sq] |= kind;

         if (unlikely(cs->sync.heap_reset_only) &&
             hk_sync_cs_is_deferrable_heap_reset(queue, cs)) {
            if (out)
               out++;
            continue;
         }

         u_foreach_bit(hs, hk_sync_heap_slots(&cs->sync)) {
            ss.heap[hs][sq] = MAX2(ss.heap[hs][sq], ss.base[sq] + r->index);
            ss.heap_mask[sq] |= BITFIELD_BIT(hs);
         }
         if (unlikely(alias_mem_stale) && cs->sync.alias_image_render) {
            u_foreach_bit(k, kind & (HK_SYNC_GFX_MEM | HK_SYNC_XFER_MEM))
               ss.last[k][sq] = MAX2(ss.last[k][sq], ss.base[sq] + r->index);
         }

         sync_finish_resolved_chain_and_prune(queue, chain, &seen_first,
                                              covered, first_sq, cs, r);

         if (queue->sync.exact_prior && cs->type == HK_CS_CDM)
            cdm_ring_add(&queue->sync,
                         queue->sync.submitted[HK_SYNC_CDM] + r->index, cs,
                         kind, r, alias_att_bloom_stale, cur_alias_gen);

         if (out) {
            if (!simultaneous)
               *out = *r;
            out++;
         }
      }
   }

   while (defer_count) {
      sync_flush_deferred_slot(queue, &ss, deferred, defer_order, &defer_count,
                               defer_order[0], chain, &seen_first, covered,
                               first_sq, NULL, NULL);
   }
   util_dynarray_fini(&flushed_in_cb);

   /* Every footprint of this ioctl stays live on the queue until the
    * timeline point it signals (queue_submit has already advanced it).
    * Serialized queues order the next submission after this one whole. */
   if (!queue->sync.serialize || queue->sync.stage_overlap) {
      if (direct_footprints) {
         util_dynarray_foreach(&cmdbufs[0]->sync_pass_records,
                               struct hk_sync_pass_record, rec) {
            if (rec->last)
               recent_add(&queue->sync, &rec->fp, queue->drm.timeline_value,
                          hk_sync_sq(rec->last),
                          submit_sync(&ss, rec->last)->index);
         }
      } else {
         util_dynarray_foreach(&submitted, struct submit_footprint, e)
            recent_add(&queue->sync, &e->fp, queue->drm.timeline_value,
                       e->sq, e->index);
      }
   }
   util_dynarray_fini(&submitted);
   hk_sync_dag_commit(&ss, &queue->sync);
   if (queue->sync.exact_prior) {
      if (ss.count[HK_SYNC_VDM] || ss.count[HK_SYNC_CDM])
         sync_record_retired(&queue->sync, queue->drm.timeline_value);
      if (tail_raised_out) {
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
            *tail_raised_out |= stamp_tail(&queue->sync, sq) != stamp_before[sq];
      }
   }
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq)
      queue->sync.ever[sq] |= submit_ever[sq];
   if (first_cdm_is_flush)
      queue->sync.ever[HK_SYNC_CDM] |= HK_SYNC_ALL;
   return true;
}

bool
hk_sync_resolve_submit(struct hk_queue *queue,
                       struct hk_cmd_buffer *const *cmdbufs, unsigned count,
                       bool first_cdm_is_flush, bool chain_first,
                       uint64_t completed, struct hk_sync_resolved *out)
{
   return hk_sync_resolve_submit_ex(queue, cmdbufs, count, first_cdm_is_flush,
                                    chain_first, completed, out, NULL);
}

static inline void
sync_raise_vdm_dep(uint16_t *barrier, uint64_t *prior, uint64_t base_vdm,
                   uint64_t need_vdm)
{
   if (!need_vdm)
      return;
   const uint64_t cur = sync_resolved_abs_dep(base_vdm, *barrier, *prior);
   if (need_vdm <= cur)
      return;
   if (need_vdm > base_vdm && need_vdm - base_vdm < DRM_ASAHI_BARRIER_NONE) {
      *barrier = (uint16_t)(need_vdm - base_vdm);
      *prior = 0;
   } else {
      *barrier = DRM_ASAHI_BARRIER_NONE;
      *prior = need_vdm;
   }
}

static inline uint32_t
sync_cdm_dep_off(uint16_t barrier, uint64_t prior, uint64_t base_cdm,
                 uint32_t max_old_cdm)
{
   if (barrier != DRM_ASAHI_BARRIER_NONE && barrier != 0)
      return MIN2((uint32_t)barrier, max_old_cdm);
   if (prior > base_cdm) {
      const uint64_t off = prior - base_cdm;
      return (uint32_t)MIN2(off, (uint64_t)max_old_cdm);
   }
   return 0;
}

static inline void
sync_remap_cdm_ref_strip(uint16_t *barrier, uint64_t *prior, uint64_t base_cdm,
                         const struct hk_sync_cdm_remap *map,
                         uint32_t max_old_cdm)
{
   if (*barrier != DRM_ASAHI_BARRIER_NONE && *barrier != 0) {
      assert(*barrier <= max_old_cdm);
      const uint32_t mapped = map[*barrier].index;
      if (mapped > 0) {
         *barrier = (uint16_t)mapped;
      } else {
         *prior = MAX2(*prior, map[*barrier].prior);
         *barrier = DRM_ASAHI_BARRIER_NONE;
      }
   } else if (*prior > base_cdm) {
      const uint64_t off = *prior - base_cdm;
      assert(off <= max_old_cdm);
      const uint32_t mapped = map[off].index;
      if (mapped > 0)
         *prior = base_cdm + mapped;
      else
         *prior = map[off].prior;
   }
}

static inline void
sync_remap_ord_pair_strip(uint64_t *cdm_ord, uint64_t *vdm_ord,
                          uint64_t base_cdm,
                          const struct hk_sync_cdm_remap *map,
                          uint32_t max_old_cdm)
{
   if (*cdm_ord > base_cdm) {
      const uint64_t off = *cdm_ord - base_cdm;
      if (off <= max_old_cdm) {
         if (map[off].vdm > *vdm_ord)
            *vdm_ord = map[off].vdm;
         const uint32_t mapped = map[off].index;
         *cdm_ord = mapped > 0 ? base_cdm + mapped : map[off].prior;
      }
   }
}

unsigned
hk_sync_strip_host_qcopies(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, bool first_cdm_is_flush,
   const uint64_t prior_base[HK_SYNC_NUM_SQ], uint32_t *sq_cdm_count,
   struct hk_sync_resolved *resolved, unsigned stream_count,
   const bool *strip_mask, struct hk_sync_cdm_remap *map)
{
   assert(q->exact_prior && !q->serialize && resolved && strip_mask && map);

   /* Deferrable heap_reset_only CDM streams are resolved out of list order by
    * hk_sync_resolve_submit_ex(), so list-order CDM ordinal remapping cannot run
    * on them. Bail out before mutating any state. */
   for (unsigned i = 0; i < cmdbuf_count; ++i) {
      struct hk_cmd_buffer *cmdbuf = cmdbufs[i];
      list_for_each_entry(struct hk_cs, cs, &cmdbuf->control_streams, node) {
         if (cs->type == HK_CS_CDM && cs->sync.heap_reset_only)
            return 0;
      }
   }

   uint32_t old_cdm = first_cdm_is_flush ? 1 : 0;
   uint32_t new_cdm = old_cdm;
   map[0] = (struct hk_sync_cdm_remap){0};
   if (first_cdm_is_flush)
      map[1] = (struct hk_sync_cdm_remap){.index = 1};

   unsigned stripped_count = 0;
   unsigned stream_idx = 0;

   for (unsigned i = 0; i < cmdbuf_count; ++i) {
      struct hk_cmd_buffer *cmdbuf = cmdbufs[i];
      list_for_each_entry(struct hk_cs, cs, &cmdbuf->control_streams, node) {
         const unsigned idx = stream_idx++;
         assert(idx < stream_count);

         struct hk_sync_resolved *sync = &resolved[idx];

         if (stripped_count > 0) {
            const uint32_t dep_off = sync_cdm_dep_off(
               sync->barrier[HK_SYNC_CDM], sync->prior[HK_SYNC_CDM],
               prior_base[HK_SYNC_CDM], old_cdm);
            if (dep_off > 0 && map[dep_off].vdm) {
               sync_raise_vdm_dep(&sync->barrier[HK_SYNC_VDM],
                                  &sync->prior[HK_SYNC_VDM],
                                  prior_base[HK_SYNC_VDM],
                                  map[dep_off].vdm);
            }
            sync_remap_cdm_ref_strip(&sync->barrier[HK_SYNC_CDM],
                                     &sync->prior[HK_SYNC_CDM],
                                     prior_base[HK_SYNC_CDM], map, old_cdm);
            if (cs->type == HK_CS_VDM) {
               if (sync->ta_split) {
                  const uint32_t ta_off = sync_cdm_dep_off(
                     sync->barrier_ta[HK_SYNC_CDM], sync->prior_ta[HK_SYNC_CDM],
                     prior_base[HK_SYNC_CDM], old_cdm);
                  if (ta_off > 0 && map[ta_off].vdm) {
                     sync_raise_vdm_dep(&sync->barrier_ta[HK_SYNC_VDM],
                                        &sync->prior_ta[HK_SYNC_VDM],
                                        prior_base[HK_SYNC_VDM],
                                        map[ta_off].vdm);
                  }
                  sync_remap_cdm_ref_strip(&sync->barrier_ta[HK_SYNC_CDM],
                                           &sync->prior_ta[HK_SYNC_CDM],
                                           prior_base[HK_SYNC_CDM], map,
                                           old_cdm);
                  if (cs->m5_vertex_tps) {
                     sync->barrier_ta[HK_SYNC_VDM] = sync->barrier[HK_SYNC_VDM];
                     sync->prior_ta[HK_SYNC_VDM] = sync->prior[HK_SYNC_VDM];
                  }
                  sync->ta_split =
                     sync->barrier_ta[HK_SYNC_VDM] != sync->barrier[HK_SYNC_VDM] ||
                     sync->prior_ta[HK_SYNC_VDM] != sync->prior[HK_SYNC_VDM] ||
                     sync->barrier_ta[HK_SYNC_CDM] != sync->barrier[HK_SYNC_CDM] ||
                     sync->prior_ta[HK_SYNC_CDM] != sync->prior[HK_SYNC_CDM];
               } else {
                  memcpy(sync->barrier_ta, sync->barrier,
                         sizeof(sync->barrier_ta));
                  memcpy(sync->prior_ta, sync->prior, sizeof(sync->prior_ta));
               }
            } else if (sync->ta_split) {
               sync->barrier_ta[HK_SYNC_CDM] = sync->barrier[HK_SYNC_CDM];
               sync->prior_ta[HK_SYNC_CDM] = sync->prior[HK_SYNC_CDM];
               const uint64_t fs_vdm = sync_resolved_abs_dep(
                  prior_base[HK_SYNC_VDM], sync->barrier[HK_SYNC_VDM],
                  sync->prior[HK_SYNC_VDM]);
               sync_raise_vdm_dep(&sync->barrier_ta[HK_SYNC_VDM],
                                  &sync->prior_ta[HK_SYNC_VDM],
                                  prior_base[HK_SYNC_VDM], fs_vdm);
               const uint64_t ta_vdm = sync_resolved_abs_dep(
                  prior_base[HK_SYNC_VDM], sync->barrier_ta[HK_SYNC_VDM],
                  sync->prior_ta[HK_SYNC_VDM]);
               sync->ta_split = ta_vdm > fs_vdm;
               if (!sync->ta_split) {
                  sync->barrier_ta[HK_SYNC_VDM] = sync->barrier[HK_SYNC_VDM];
                  sync->prior_ta[HK_SYNC_VDM] = sync->prior[HK_SYNC_VDM];
               }
            } else {
               memcpy(sync->barrier_ta, sync->barrier, sizeof(sync->barrier_ta));
               memcpy(sync->prior_ta, sync->prior, sizeof(sync->prior_ta));
            }
         }

         if (cs->type == HK_CS_VDM)
            continue;

         assert(cs->type == HK_CS_CDM);
         old_cdm++;
         assert(old_cdm <= *sq_cdm_count);

         if (strip_mask[idx]) {
            const uint64_t cs_vdm_abs = MAX2(
               sync_resolved_abs_dep(prior_base[HK_SYNC_VDM],
                                     sync->barrier[HK_SYNC_VDM],
                                     sync->prior[HK_SYNC_VDM]),
               sync_resolved_abs_dep(prior_base[HK_SYNC_VDM],
                                     sync->barrier_ta[HK_SYNC_VDM],
                                     sync->prior_ta[HK_SYNC_VDM]));
            const uint64_t cs_cdm_abs = sync_resolved_abs_dep(
               prior_base[HK_SYNC_CDM], sync->barrier[HK_SYNC_CDM],
               sync->prior[HK_SYNC_CDM]);
            const uint64_t cs_cdm_prior =
               cs_cdm_abs <= prior_base[HK_SYNC_CDM] ? cs_cdm_abs : 0;
            map[old_cdm] = (struct hk_sync_cdm_remap){
               .index = new_cdm,
               .prior = MAX2(map[old_cdm - 1].prior, cs_cdm_prior),
               .vdm = MAX2(map[old_cdm - 1].vdm, cs_vdm_abs),
            };
            sync->index = 0;
            stripped_count++;
            continue;
         }

         map[old_cdm] = map[old_cdm - 1];
         map[old_cdm].index = ++new_cdm;
         sync->index = new_cdm;
      }
   }

   assert(stream_idx == stream_count);
   assert(old_cdm == *sq_cdm_count);

   if (stripped_count > 0) {
      const uint64_t base_cdm = prior_base[HK_SYNC_CDM];
      const uint64_t old_submitted = q->submitted[HK_SYNC_CDM];
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         sync_remap_ord_pair_strip(
            &q->last_absolute[k][HK_SYNC_CDM],
            &q->last_absolute[k][HK_SYNC_VDM], base_cdm, map, old_cdm);
         sync_remap_ord_pair_strip(
            &q->tail[k][HK_SYNC_CDM], &q->tail[k][HK_SYNC_VDM], base_cdm,
            map, old_cdm);
      }
      sync_remap_ord_pair_strip(&q->tail_vtx_indirect[HK_SYNC_CDM],
                                &q->tail_vtx_indirect[HK_SYNC_VDM], base_cdm,
                                map, old_cdm);
      sync_remap_ord_pair_strip(&q->tail_buf_mem_linear_img[HK_SYNC_CDM],
                                &q->tail_buf_mem_linear_img[HK_SYNC_VDM],
                                base_cdm, map, old_cdm);
      for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs) {
         sync_remap_ord_pair_strip(
            &q->last_heap_slot[hs][HK_SYNC_CDM],
            &q->last_heap_slot[hs][HK_SYNC_VDM], base_cdm, map, old_cdm);
      }
      sync_remap_recent_cdm(q, base_cdm, map, old_cdm);
      q->submitted[HK_SYNC_CDM] = base_cdm + new_cdm;
      if (q->retired_count) {
         const unsigned last_ret =
            (q->retired_next + HK_SYNC_RETIRED_RING - 1) % HK_SYNC_RETIRED_RING;
         if (q->retired[last_ret].ord[HK_SYNC_CDM] == old_submitted) {
            undo_save_retired(q, last_ret);
            q->retired[last_ret].ord[HK_SYNC_CDM] = q->submitted[HK_SYNC_CDM];
         }
      }
      *sq_cdm_count = new_cdm;
   }

   return stripped_count;
}

static inline void
sync_remap_vdm_ref_strip(uint16_t *barrier, uint64_t *prior, uint64_t base_vdm,
                         const uint32_t *vdm_map, uint32_t max_old_vdm)
{
   if (*barrier != DRM_ASAHI_BARRIER_NONE && *barrier != 0) {
      assert(*barrier <= max_old_vdm);
      const uint32_t mapped = vdm_map[*barrier];
      assert(mapped > 0);
      *barrier = (uint16_t)mapped;
   } else if (*prior > base_vdm) {
      const uint64_t off = *prior - base_vdm;
      assert(off <= max_old_vdm);
      const uint32_t mapped = vdm_map[off];
      assert(mapped > 0);
      *prior = base_vdm + mapped;
   }
}

static inline void
sync_remap_vdm_ord_strip(uint64_t *ord, uint64_t base_vdm,
                         const uint32_t *vdm_map, uint32_t max_old_vdm)
{
   if (*ord > base_vdm) {
      const uint64_t off = *ord - base_vdm;
      if (off <= max_old_vdm) {
         assert(vdm_map[off] > 0);
         *ord = base_vdm + vdm_map[off];
      }
   }
}

unsigned
hk_sync_strip_fused_copy_vdms(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, const uint64_t prior_base[HK_SYNC_NUM_SQ],
   uint32_t *sq_vdm_count, struct hk_sync_resolved *resolved,
   unsigned stream_count, const bool *strip_vdm_mask, uint32_t *vdm_map)
{
   assert(q->exact_prior && !q->serialize && resolved && strip_vdm_mask &&
          vdm_map);

   const uint64_t base_vdm = prior_base[HK_SYNC_VDM];
   const uint64_t base_cdm = prior_base[HK_SYNC_CDM];

   uint32_t old_vdm = 0;
   uint32_t new_vdm = 0;
   uint32_t prev_vdm_idx = UINT32_MAX;
   uint32_t prev_vdm_old = 0;
   uint32_t prev_vdm_new = 0;
   vdm_map[0] = 0;

   unsigned stripped_count = 0;
   unsigned stream_idx = 0;

   for (unsigned i = 0; i < cmdbuf_count; ++i) {
      struct hk_cmd_buffer *cmdbuf = cmdbufs[i];
      list_for_each_entry(struct hk_cs, cs, &cmdbuf->control_streams, node) {
         const unsigned idx = stream_idx++;
         assert(idx < stream_count);

         struct hk_sync_resolved *sync = &resolved[idx];

         if (cs->type == HK_CS_VDM && strip_vdm_mask[idx]) {
            old_vdm++;
            assert(old_vdm <= *sq_vdm_count);
            assert(prev_vdm_idx != UINT32_MAX && prev_vdm_old == old_vdm - 1 &&
                   prev_vdm_new > 0);
            vdm_map[old_vdm] = prev_vdm_new;

            uint64_t copy_vdm_abs = sync_resolved_abs_dep(
               base_vdm, sync->barrier[HK_SYNC_VDM], sync->prior[HK_SYNC_VDM]);
            if (copy_vdm_abs >= base_vdm + prev_vdm_old) {
               /* cs_copy's VDM prefix covered cs_prod and may also have
                * subsumed an earlier VDM dependency (e.g. a prior writer or
                * reader of RT_B). Clamp to the VDM immediately preceding
                * cs_prod so RT_B ordering is preserved without introducing a
                * self-wait. */
               copy_vdm_abs = base_vdm + prev_vdm_old - 1;
            }
            if (copy_vdm_abs > base_vdm) {
               const uint32_t off = (uint32_t)(copy_vdm_abs - base_vdm);
               assert(off < prev_vdm_old);
               copy_vdm_abs = base_vdm + vdm_map[off];
            }
            if (copy_vdm_abs <= q->retired_ord[HK_SYNC_VDM])
               copy_vdm_abs = 0;

            uint64_t copy_cdm_abs = sync_resolved_abs_dep(
               base_cdm, sync->barrier[HK_SYNC_CDM], sync->prior[HK_SYNC_CDM]);
            if (copy_cdm_abs <= q->retired_ord[HK_SYNC_CDM])
               copy_cdm_abs = 0;

            struct hk_sync_resolved *prod = &resolved[prev_vdm_idx];
            const uint64_t prod_vdm_cur = sync_resolved_abs_dep(
               base_vdm, prod->barrier[HK_SYNC_VDM], prod->prior[HK_SYNC_VDM]);
            const uint64_t prod_cdm_cur = sync_resolved_abs_dep(
               base_cdm, prod->barrier[HK_SYNC_CDM], prod->prior[HK_SYNC_CDM]);
            if (copy_vdm_abs > prod_vdm_cur || copy_cdm_abs > prod_cdm_cur) {
               if (!prod->ta_split) {
                  memcpy(prod->barrier_ta, prod->barrier,
                         sizeof(prod->barrier_ta));
                  memcpy(prod->prior_ta, prod->prior, sizeof(prod->prior_ta));
                  prod->ta_split = true;
               }
               sync_raise_vdm_dep(&prod->barrier[HK_SYNC_VDM],
                                  &prod->prior[HK_SYNC_VDM], base_vdm,
                                  copy_vdm_abs);
               sync_raise_vdm_dep(&prod->barrier[HK_SYNC_CDM],
                                  &prod->prior[HK_SYNC_CDM], base_cdm,
                                  copy_cdm_abs);
            }

            sync->index = 0;
            stripped_count++;
            continue;
         }

         if (cs->type == HK_CS_CDM && sync->index == 0)
            continue;

         if (stripped_count > 0) {
            sync_remap_vdm_ref_strip(&sync->barrier[HK_SYNC_VDM],
                                     &sync->prior[HK_SYNC_VDM], base_vdm,
                                     vdm_map, old_vdm);
            if (cs->type == HK_CS_VDM) {
               if (sync->ta_split) {
                  sync_remap_vdm_ref_strip(&sync->barrier_ta[HK_SYNC_VDM],
                                           &sync->prior_ta[HK_SYNC_VDM],
                                           base_vdm, vdm_map, old_vdm);
                  if (cs->m5_vertex_tps) {
                     sync->barrier_ta[HK_SYNC_VDM] = sync->barrier[HK_SYNC_VDM];
                     sync->prior_ta[HK_SYNC_VDM] = sync->prior[HK_SYNC_VDM];
                  }
                  sync->ta_split =
                     sync->barrier_ta[HK_SYNC_VDM] != sync->barrier[HK_SYNC_VDM] ||
                     sync->prior_ta[HK_SYNC_VDM] != sync->prior[HK_SYNC_VDM] ||
                     sync->barrier_ta[HK_SYNC_CDM] != sync->barrier[HK_SYNC_CDM] ||
                     sync->prior_ta[HK_SYNC_CDM] != sync->prior[HK_SYNC_CDM];
               } else {
                  memcpy(sync->barrier_ta, sync->barrier,
                         sizeof(sync->barrier_ta));
                  memcpy(sync->prior_ta, sync->prior, sizeof(sync->prior_ta));
               }
            } else if (sync->ta_split) {
               sync_remap_vdm_ref_strip(&sync->barrier_ta[HK_SYNC_VDM],
                                        &sync->prior_ta[HK_SYNC_VDM], base_vdm,
                                        vdm_map, old_vdm);
               const uint64_t fs_vdm = sync_resolved_abs_dep(
                  base_vdm, sync->barrier[HK_SYNC_VDM],
                  sync->prior[HK_SYNC_VDM]);
               const uint64_t ta_vdm = sync_resolved_abs_dep(
                  base_vdm, sync->barrier_ta[HK_SYNC_VDM],
                  sync->prior_ta[HK_SYNC_VDM]);
               sync->ta_split = ta_vdm > fs_vdm;
               if (!sync->ta_split) {
                  sync->barrier_ta[HK_SYNC_VDM] = sync->barrier[HK_SYNC_VDM];
                  sync->prior_ta[HK_SYNC_VDM] = sync->prior[HK_SYNC_VDM];
               }
            } else {
               memcpy(sync->barrier_ta, sync->barrier, sizeof(sync->barrier_ta));
               memcpy(sync->prior_ta, sync->prior, sizeof(sync->prior_ta));
            }
         }

         if (cs->type == HK_CS_VDM) {
            old_vdm++;
            assert(old_vdm <= *sq_vdm_count);
            vdm_map[old_vdm] = ++new_vdm;
            sync->index = new_vdm;
            prev_vdm_idx = idx;
            prev_vdm_old = old_vdm;
            prev_vdm_new = new_vdm;
         }
      }
   }

   assert(stream_idx == stream_count);
   assert(old_vdm == *sq_vdm_count);

   if (stripped_count > 0) {
      const uint64_t old_submitted = q->submitted[HK_SYNC_VDM];
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         sync_remap_vdm_ord_strip(&q->last_absolute[k][HK_SYNC_VDM], base_vdm,
                                  vdm_map, old_vdm);
         sync_remap_vdm_ord_strip(&q->tail[k][HK_SYNC_VDM], base_vdm, vdm_map,
                                  old_vdm);
      }
      sync_remap_vdm_ord_strip(&q->tail_vtx_indirect[HK_SYNC_VDM], base_vdm,
                               vdm_map, old_vdm);
      sync_remap_vdm_ord_strip(&q->tail_buf_mem_linear_img[HK_SYNC_VDM],
                               base_vdm, vdm_map, old_vdm);
      sync_remap_vdm_ord_strip(&q->tail_cdm_vdm_ta, base_vdm, vdm_map, old_vdm);
      for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs) {
         sync_remap_vdm_ord_strip(&q->last_heap_slot[hs][HK_SYNC_VDM],
                                  base_vdm, vdm_map, old_vdm);
      }

      bool prev_valid = false;
      uint32_t prev_slot = 0;
      const uint32_t ring_count = q->recent_vdm_att_count;
      const uint32_t ring_start =
         (q->recent_vdm_att_next + HK_SYNC_RECENT_VDM_ATT - ring_count) %
         HK_SYNC_RECENT_VDM_ATT;
      for (uint32_t k = 0; k < ring_count; ++k) {
         const uint32_t slot = (ring_start + k) % HK_SYNC_RECENT_VDM_ATT;
         struct hk_sync_vdm_att *e = &q->recent_vdm_att[slot];
         if (e->ordinal <= base_vdm)
            continue;
         const uint64_t off = e->ordinal - base_vdm;
         if (off > old_vdm)
            continue;
         assert(vdm_map[off] > 0);
         const uint64_t mapped = base_vdm + vdm_map[off];
         if (prev_valid && q->recent_vdm_att[prev_slot].ordinal == mapped) {
            struct hk_sync_vdm_att *p = &q->recent_vdm_att[prev_slot];
            undo_save_vdm_att(q, prev_slot);
            p->att_bloom |= e->att_bloom;
            p->read_img_bloom |= e->read_img_bloom;
            p->writes_memory |= e->writes_memory;
            p->has_fs |= e->has_fs;
            p->ta_demote_safe &= e->ta_demote_safe;
            p->att_img_dims = (p->att_img_dims && e->att_img_dims)
                                 ? (p->att_img_dims | e->att_img_dims)
                                 : HK_IMG_DIM_ALL;
            if (p->atts_exact && e->atts_exact) {
               if (!hk_sync_att_list_union(&p->written_atts, &e->written_atts))
                  p->atts_exact = false;
            } else {
               p->atts_exact = false;
            }
            undo_save_vdm_att(q, slot);
            e->ordinal = 0;
         } else {
            if (e->ordinal != mapped) {
               undo_save_vdm_att(q, slot);
               e->ordinal = mapped;
            }
            prev_slot = slot;
            prev_valid = true;
         }
      }
      sync_remap_vdm_ord_strip(&q->recent_vdm_att_evicted, base_vdm, vdm_map,
                               old_vdm);
      const uint32_t cdm_ring_count = q->recent_cdm_count;
      const uint32_t cdm_ring_start =
         (q->recent_cdm_next + HK_SYNC_RECENT_CDM - cdm_ring_count) %
         HK_SYNC_RECENT_CDM;
      for (uint32_t k = 0; k < cdm_ring_count; ++k) {
         const uint32_t slot = (cdm_ring_start + k) % HK_SYNC_RECENT_CDM;
         struct hk_sync_cdm_rec *e = &q->recent_cdm[slot];
         if (e->vdm_wait > base_vdm) {
            uint64_t mapped_vdm = e->vdm_wait;
            sync_remap_vdm_ord_strip(&mapped_vdm, base_vdm, vdm_map, old_vdm);
            if (mapped_vdm != e->vdm_wait) {
               undo_save_cdm(q, slot);
               e->vdm_wait = mapped_vdm;
            }
         }
      }

      q->submitted[HK_SYNC_VDM] = base_vdm + new_vdm;
      if (q->retired_count) {
         const unsigned last_ret =
            (q->retired_next + HK_SYNC_RETIRED_RING - 1) % HK_SYNC_RETIRED_RING;
         if (q->retired[last_ret].ord[HK_SYNC_VDM] == old_submitted) {
            undo_save_retired(q, last_ret);
            q->retired[last_ret].ord[HK_SYNC_VDM] = q->submitted[HK_SYNC_VDM];
         }
      }
      *sq_vdm_count = new_vdm;
   }

   return stripped_count;
}

static inline uint32_t
sync_vdm_dep_off(uint16_t barrier, uint64_t prior, uint64_t base_vdm,
                 uint32_t max_old_vdm)
{
   if (barrier != DRM_ASAHI_BARRIER_NONE && barrier != 0)
      return MIN2((uint32_t)barrier, max_old_vdm);
   if (prior > base_vdm) {
      const uint64_t off = prior - base_vdm;
      return (uint32_t)MIN2(off, (uint64_t)max_old_vdm);
   }
   return 0;
}

static inline void
sync_remap_vdm_ref_strip_full(uint16_t *barrier, uint64_t *prior,
                              uint64_t base_vdm, uint64_t older_vdm,
                              const struct hk_sync_vdm_remap *map,
                              uint32_t max_old_vdm)
{
   if (*barrier != DRM_ASAHI_BARRIER_NONE && *barrier != 0) {
      assert(*barrier <= max_old_vdm);
      const uint32_t mapped = map[*barrier].index;
      if (mapped > 0) {
         *barrier = (uint16_t)mapped;
      } else {
         /* Waiting on an in-submission VDM implicitly covered every earlier
          * submission's VDM (<= base_vdm), so resolve_submit_ex() may have
          * collapsed a dependency on an unretired prior-submit VDM onto this
          * barrier even if the stripped VDM itself waited on nothing. */
         *prior = MAX2(*prior, older_vdm);
         *barrier = DRM_ASAHI_BARRIER_NONE;
      }
   } else if (*prior > base_vdm) {
      const uint64_t off = *prior - base_vdm;
      assert(off <= max_old_vdm);
      const uint32_t mapped = map[off].index;
      if (mapped > 0)
         *prior = base_vdm + mapped;
      else
         *prior = older_vdm;
   }
}

static inline void
sync_remap_vdm_ord_pair_strip(uint64_t *vdm_ord, uint64_t *cdm_ord,
                              uint64_t base_vdm, uint64_t zero_fallback,
                              const struct hk_sync_vdm_remap *map,
                              uint32_t max_old_vdm)
{
   if (*vdm_ord > base_vdm) {
      const uint64_t off = *vdm_ord - base_vdm;
      if (off <= max_old_vdm) {
         if (cdm_ord && map[off].cdm > *cdm_ord)
            *cdm_ord = map[off].cdm;
         const uint32_t mapped = map[off].index;
         *vdm_ord = mapped > 0 ? base_vdm + mapped
                               : MAX2(map[off].prior, zero_fallback);
      }
   }
}

unsigned
hk_sync_strip_dead_clear_vdms(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, const uint64_t prior_base[HK_SYNC_NUM_SQ],
   uint32_t *sq_vdm_count, struct hk_sync_resolved *resolved,
   unsigned stream_count, const bool *strip_vdm_mask,
   struct hk_sync_vdm_remap *vdm_map,
   const struct hk_sync_vdm_pre_state *pre_vdm)
{
   assert(q->exact_prior && !q->serialize && resolved && strip_vdm_mask &&
          vdm_map);

   const uint64_t base_vdm = prior_base[HK_SYNC_VDM];
   const uint64_t base_cdm = prior_base[HK_SYNC_CDM];
   const uint64_t older_vdm =
      base_vdm > q->retired_ord[HK_SYNC_VDM] ? base_vdm : 0;

   uint32_t old_vdm = 0;
   uint32_t new_vdm = 0;
   vdm_map[0] = (struct hk_sync_vdm_remap){0};

   unsigned stripped_count = 0;
   unsigned stream_idx = 0;

   for (unsigned i = 0; i < cmdbuf_count; ++i) {
      struct hk_cmd_buffer *cmdbuf = cmdbufs[i];
      list_for_each_entry(struct hk_cs, cs, &cmdbuf->control_streams, node) {
         const unsigned idx = stream_idx++;
         assert(idx < stream_count);

         struct hk_sync_resolved *sync = &resolved[idx];

         /* Skip streams already stripped by host_qcopy or fused_copy. */
         if (sync->index == 0) {
            assert(!strip_vdm_mask[idx]);
            continue;
         }

         if (stripped_count > 0) {
            const uint32_t dep_off = sync_vdm_dep_off(
               sync->barrier[HK_SYNC_VDM], sync->prior[HK_SYNC_VDM], base_vdm,
               old_vdm);
            if (dep_off > 0 && vdm_map[dep_off].cdm) {
               sync_raise_vdm_dep(&sync->barrier[HK_SYNC_CDM],
                                  &sync->prior[HK_SYNC_CDM], base_cdm,
                                  vdm_map[dep_off].cdm);
            }
            sync_remap_vdm_ref_strip_full(&sync->barrier[HK_SYNC_VDM],
                                          &sync->prior[HK_SYNC_VDM], base_vdm,
                                          older_vdm, vdm_map, old_vdm);
            if (cs->type == HK_CS_VDM) {
               if (sync->ta_split) {
                  const uint32_t ta_off = sync_vdm_dep_off(
                     sync->barrier_ta[HK_SYNC_VDM],
                     sync->prior_ta[HK_SYNC_VDM], base_vdm, old_vdm);
                  if (ta_off > 0 && vdm_map[ta_off].cdm) {
                     sync_raise_vdm_dep(&sync->barrier_ta[HK_SYNC_CDM],
                                        &sync->prior_ta[HK_SYNC_CDM], base_cdm,
                                        vdm_map[ta_off].cdm);
                  }
                  sync_remap_vdm_ref_strip_full(&sync->barrier_ta[HK_SYNC_VDM],
                                                &sync->prior_ta[HK_SYNC_VDM],
                                                base_vdm, older_vdm, vdm_map,
                                                old_vdm);
                  if (cs->m5_vertex_tps) {
                     sync->barrier_ta[HK_SYNC_VDM] =
                        sync->barrier[HK_SYNC_VDM];
                     sync->prior_ta[HK_SYNC_VDM] = sync->prior[HK_SYNC_VDM];
                  }
                  sync->ta_split =
                     sync->barrier_ta[HK_SYNC_VDM] !=
                        sync->barrier[HK_SYNC_VDM] ||
                     sync->prior_ta[HK_SYNC_VDM] != sync->prior[HK_SYNC_VDM] ||
                     sync->barrier_ta[HK_SYNC_CDM] !=
                        sync->barrier[HK_SYNC_CDM] ||
                     sync->prior_ta[HK_SYNC_CDM] != sync->prior[HK_SYNC_CDM];
               } else {
                  memcpy(sync->barrier_ta, sync->barrier,
                         sizeof(sync->barrier_ta));
                  memcpy(sync->prior_ta, sync->prior, sizeof(sync->prior_ta));
               }
            } else if (sync->ta_split) {
               const uint32_t ta_off = sync_vdm_dep_off(
                  sync->barrier_ta[HK_SYNC_VDM], sync->prior_ta[HK_SYNC_VDM],
                  base_vdm, old_vdm);
               if (ta_off > 0 && vdm_map[ta_off].cdm) {
                  sync_raise_vdm_dep(&sync->barrier[HK_SYNC_CDM],
                                     &sync->prior[HK_SYNC_CDM], base_cdm,
                                     vdm_map[ta_off].cdm);
               }
               sync->barrier_ta[HK_SYNC_CDM] = sync->barrier[HK_SYNC_CDM];
               sync->prior_ta[HK_SYNC_CDM] = sync->prior[HK_SYNC_CDM];
               sync_remap_vdm_ref_strip_full(&sync->barrier_ta[HK_SYNC_VDM],
                                             &sync->prior_ta[HK_SYNC_VDM],
                                             base_vdm, older_vdm, vdm_map,
                                             old_vdm);
               const uint64_t fs_vdm = sync_resolved_abs_dep(
                  base_vdm, sync->barrier[HK_SYNC_VDM],
                  sync->prior[HK_SYNC_VDM]);
               sync_raise_vdm_dep(&sync->barrier_ta[HK_SYNC_VDM],
                                  &sync->prior_ta[HK_SYNC_VDM], base_vdm,
                                  fs_vdm);
               const uint64_t ta_vdm = sync_resolved_abs_dep(
                  base_vdm, sync->barrier_ta[HK_SYNC_VDM],
                  sync->prior_ta[HK_SYNC_VDM]);
               sync->ta_split = ta_vdm > fs_vdm;
               if (!sync->ta_split) {
                  sync->barrier_ta[HK_SYNC_VDM] = sync->barrier[HK_SYNC_VDM];
                  sync->prior_ta[HK_SYNC_VDM] = sync->prior[HK_SYNC_VDM];
               }
            } else {
               memcpy(sync->barrier_ta, sync->barrier, sizeof(sync->barrier_ta));
               memcpy(sync->prior_ta, sync->prior, sizeof(sync->prior_ta));
            }
         }

         if (cs->type == HK_CS_CDM)
            continue;

         assert(cs->type == HK_CS_VDM);
         old_vdm++;
         assert(old_vdm <= *sq_vdm_count);

         if (strip_vdm_mask[idx]) {
            const uint64_t cs_vdm_abs = MAX2(
               sync_resolved_abs_dep(base_vdm, sync->barrier[HK_SYNC_VDM],
                                     sync->prior[HK_SYNC_VDM]),
               sync_resolved_abs_dep(base_vdm, sync->barrier_ta[HK_SYNC_VDM],
                                     sync->prior_ta[HK_SYNC_VDM]));
            const uint64_t cs_cdm_abs = MAX2(
               sync_resolved_abs_dep(base_cdm, sync->barrier[HK_SYNC_CDM],
                                     sync->prior[HK_SYNC_CDM]),
               sync_resolved_abs_dep(base_cdm, sync->barrier_ta[HK_SYNC_CDM],
                                     sync->prior_ta[HK_SYNC_CDM]));
            const uint64_t cs_vdm_prior =
               cs_vdm_abs <= base_vdm ? cs_vdm_abs : 0;
            vdm_map[old_vdm] = (struct hk_sync_vdm_remap){
               .index = new_vdm,
               .prior = MAX2(vdm_map[old_vdm - 1].prior, cs_vdm_prior),
               .cdm = MAX2(vdm_map[old_vdm - 1].cdm, cs_cdm_abs),
            };
            sync->index = 0;
            stripped_count++;
            continue;
         }

         vdm_map[old_vdm] = vdm_map[old_vdm - 1];
         vdm_map[old_vdm].index = ++new_vdm;
         sync->index = new_vdm;
      }
   }

   assert(stream_idx == stream_count);
   assert(old_vdm == *sq_vdm_count);

   if (stripped_count > 0) {
      const uint64_t old_submitted = q->submitted[HK_SYNC_VDM];
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         sync_remap_vdm_ord_pair_strip(&q->last_absolute[k][HK_SYNC_VDM],
                                       &q->last_absolute[k][HK_SYNC_CDM],
                                       base_vdm, 0, vdm_map, old_vdm);
         sync_remap_vdm_ord_pair_strip(&q->tail[k][HK_SYNC_VDM],
                                       &q->tail[k][HK_SYNC_CDM], base_vdm,
                                       older_vdm, vdm_map, old_vdm);
      }
      sync_remap_vdm_ord_pair_strip(&q->tail_vtx_indirect[HK_SYNC_VDM],
                                    &q->tail_vtx_indirect[HK_SYNC_CDM],
                                    base_vdm, older_vdm, vdm_map, old_vdm);
      sync_remap_vdm_ord_pair_strip(&q->tail_buf_mem_linear_img[HK_SYNC_VDM],
                                    &q->tail_buf_mem_linear_img[HK_SYNC_CDM],
                                    base_vdm, older_vdm, vdm_map, old_vdm);
      sync_remap_vdm_ord_pair_strip(
         &q->tail_cdm_vdm_ta,
         &q->tail[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM], base_vdm,
         older_vdm, vdm_map, old_vdm);
      for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs) {
         sync_remap_vdm_ord_pair_strip(&q->last_heap_slot[hs][HK_SYNC_VDM],
                                       &q->last_heap_slot[hs][HK_SYNC_CDM],
                                       base_vdm, 0, vdm_map, old_vdm);
      }

      const uint32_t ring_count = q->recent_vdm_att_count;
      const uint32_t ring_start =
         (q->recent_vdm_att_next + HK_SYNC_RECENT_VDM_ATT - ring_count) %
         HK_SYNC_RECENT_VDM_ATT;
      for (uint32_t k = 0; k < ring_count; ++k) {
         const uint32_t slot = (ring_start + k) % HK_SYNC_RECENT_VDM_ATT;
         struct hk_sync_vdm_att *e = &q->recent_vdm_att[slot];
         if (e->ordinal <= base_vdm)
            continue;
         const uint64_t off = e->ordinal - base_vdm;
         if (off > old_vdm)
            continue;
         if (vdm_map[off].index == vdm_map[off - 1].index) {
            undo_save_vdm_att(q, slot);
            e->ordinal = 0;
            e->att_bloom = 0;
            e->read_img_bloom = 0;
            e->has_fs = false;
            e->ta_demote_safe = false;
         } else {
            const uint64_t mapped = base_vdm + vdm_map[off].index;
            if (e->ordinal != mapped) {
               undo_save_vdm_att(q, slot);
               e->ordinal = mapped;
            }
         }
      }
      sync_remap_vdm_ord_pair_strip(&q->recent_vdm_att_evicted, NULL, base_vdm,
                                    0, vdm_map, old_vdm);

      const uint32_t cdm_ring_count = q->recent_cdm_count;
      const uint32_t cdm_ring_start =
         (q->recent_cdm_next + HK_SYNC_RECENT_CDM - cdm_ring_count) %
         HK_SYNC_RECENT_CDM;
      for (uint32_t k = 0; k < cdm_ring_count; ++k) {
         const uint32_t slot = (cdm_ring_start + k) % HK_SYNC_RECENT_CDM;
         struct hk_sync_cdm_rec *e = &q->recent_cdm[slot];
         if (e->vdm_wait > base_vdm) {
            uint64_t mapped_vdm = e->vdm_wait;
            sync_remap_vdm_ord_pair_strip(&mapped_vdm, NULL, base_vdm,
                                          older_vdm, vdm_map, old_vdm);
            if (mapped_vdm != e->vdm_wait) {
               undo_save_cdm(q, slot);
               e->vdm_wait = mapped_vdm;
            }
         }
      }

      if (pre_vdm) {
         const uint64_t ret_vdm = q->retired_ord[HK_SYNC_VDM];
         for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
            if (pre_vdm->last_abs[k] > ret_vdm &&
                pre_vdm->last_abs[k] > q->last_absolute[k][HK_SYNC_VDM])
               q->last_absolute[k][HK_SYNC_VDM] = pre_vdm->last_abs[k];
            if (pre_vdm->tail[k] > ret_vdm &&
                pre_vdm->tail[k] > q->tail[k][HK_SYNC_VDM])
               q->tail[k][HK_SYNC_VDM] = pre_vdm->tail[k];
         }
         if (pre_vdm->tail_vtx_indirect > ret_vdm &&
             pre_vdm->tail_vtx_indirect > q->tail_vtx_indirect[HK_SYNC_VDM])
            q->tail_vtx_indirect[HK_SYNC_VDM] = pre_vdm->tail_vtx_indirect;
         if (pre_vdm->tail_buf_mem_linear_img > ret_vdm &&
             pre_vdm->tail_buf_mem_linear_img >
                q->tail_buf_mem_linear_img[HK_SYNC_VDM])
            q->tail_buf_mem_linear_img[HK_SYNC_VDM] =
               pre_vdm->tail_buf_mem_linear_img;
         if (pre_vdm->tail_cdm_vdm_ta > ret_vdm &&
             pre_vdm->tail_cdm_vdm_ta > q->tail_cdm_vdm_ta)
            q->tail_cdm_vdm_ta = pre_vdm->tail_cdm_vdm_ta;
         for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs) {
            if (pre_vdm->heap_slot[hs] > ret_vdm &&
                pre_vdm->heap_slot[hs] > q->last_heap_slot[hs][HK_SYNC_VDM])
               q->last_heap_slot[hs][HK_SYNC_VDM] = pre_vdm->heap_slot[hs];
         }
         if (pre_vdm->recent_vdm_att_evicted > ret_vdm &&
             pre_vdm->recent_vdm_att_evicted > q->recent_vdm_att_evicted)
            q->recent_vdm_att_evicted = pre_vdm->recent_vdm_att_evicted;
      }

      q->submitted[HK_SYNC_VDM] = base_vdm + new_vdm;
      if (q->retired_count) {
         const unsigned last_ret =
            (q->retired_next + HK_SYNC_RETIRED_RING - 1) % HK_SYNC_RETIRED_RING;
         if (q->retired[last_ret].ord[HK_SYNC_VDM] == old_submitted) {
            undo_save_retired(q, last_ret);
            q->retired[last_ret].ord[HK_SYNC_VDM] = q->submitted[HK_SYNC_VDM];
         }
      }
      *sq_vdm_count = new_vdm;
   }

   return stripped_count;
}

/* Reserve both arrays before skipping conflict waits or creating a worker
 * job. Slot zero names the prior submission and a leading timestamp carrier
 * may add one more CDM command after selection. */
bool
hk_sync_prepare_host_qcopies(struct hk_queue *queue, unsigned stream_count,
                             uint32_t cdm_count)
{
   return util_dynarray_resize(&queue->qcopy_remap, struct hk_sync_cdm_remap,
                               cdm_count + 2) &&
          util_dynarray_resize(&queue->sync_resolved, struct hk_sync_resolved,
                               stream_count);
}

/* Resolve the recorded streams even when the entire submission runs on the
 * host. A barrier can name a copy as its cut, in which case removing the
 * copy must forward its dependencies to the next submission. */
bool
hk_sync_resolve_host_qcopies(
   struct hk_queue *queue, struct hk_cmd_buffer *const *cmdbufs, unsigned count,
   bool first_cdm_is_flush, bool chain_first, uint64_t completed,
   uint32_t *sq_cdm_count, unsigned stream_count, const bool *strip_mask,
   unsigned stripped_count, bool *tail_raised_out)
{
   struct hk_sync_queue *q = &queue->sync;
   const uint64_t base[HK_SYNC_NUM_SQ] = {
      q->submitted[HK_SYNC_VDM], q->submitted[HK_SYNC_CDM],
   };
   const uint64_t before[HK_SYNC_NUM_SQ] = {
      stamp_tail(q, HK_SYNC_VDM), stamp_tail(q, HK_SYNC_CDM),
   };
   uint64_t pre_cdm_last_abs[HK_SYNC_NUM_KINDS];
   uint64_t pre_cdm_tail[HK_SYNC_NUM_KINDS];
   uint64_t pre_cdm_tail_vtx_indirect = q->tail_vtx_indirect[HK_SYNC_CDM];
   uint64_t pre_cdm_tail_buf_mem_linear_img =
      q->tail_buf_mem_linear_img[HK_SYNC_CDM];
   uint64_t pre_cdm_heap_slot[HK_HEAP_SLOTS];
   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      pre_cdm_last_abs[k] = q->last_absolute[k][HK_SYNC_CDM];
      pre_cdm_tail[k] = q->tail[k][HK_SYNC_CDM];
   }
   for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs)
      pre_cdm_heap_slot[hs] = q->last_heap_slot[hs][HK_SYNC_CDM];

   if (!hk_sync_resolve_submit_ex(queue, cmdbufs, count, first_cdm_is_flush,
                                  chain_first, completed,
                                  queue->sync_resolved.data, NULL))
      return false;

   const unsigned removed = hk_sync_strip_host_qcopies(
      q, cmdbufs, count, first_cdm_is_flush, base, sq_cdm_count,
      queue->sync_resolved.data, stream_count, strip_mask,
      queue->qcopy_remap.data);

   /* Stripping a leading host-qcopy CDM (mapped prefix 0) must never drop
    * unretired pre-submit CDM ordinals that existed before this submission. */
   if (removed > 0) {
      const uint64_t ret_cdm = q->retired_ord[HK_SYNC_CDM];
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         if (pre_cdm_last_abs[k] > ret_cdm &&
             pre_cdm_last_abs[k] > q->last_absolute[k][HK_SYNC_CDM])
            q->last_absolute[k][HK_SYNC_CDM] = pre_cdm_last_abs[k];
         if (pre_cdm_tail[k] > ret_cdm &&
             pre_cdm_tail[k] > q->tail[k][HK_SYNC_CDM])
            q->tail[k][HK_SYNC_CDM] = pre_cdm_tail[k];
      }
      if (pre_cdm_tail_vtx_indirect > ret_cdm &&
          pre_cdm_tail_vtx_indirect > q->tail_vtx_indirect[HK_SYNC_CDM])
         q->tail_vtx_indirect[HK_SYNC_CDM] = pre_cdm_tail_vtx_indirect;
      if (pre_cdm_tail_buf_mem_linear_img > ret_cdm &&
          pre_cdm_tail_buf_mem_linear_img >
             q->tail_buf_mem_linear_img[HK_SYNC_CDM])
         q->tail_buf_mem_linear_img[HK_SYNC_CDM] =
            pre_cdm_tail_buf_mem_linear_img;
      for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs) {
         if (pre_cdm_heap_slot[hs] > ret_cdm &&
             pre_cdm_heap_slot[hs] > q->last_heap_slot[hs][HK_SYNC_CDM])
            q->last_heap_slot[hs][HK_SYNC_CDM] = pre_cdm_heap_slot[hs];
      }
   }

   /* Only real GPU ordinals can order a later leading timestamp. A removed
    * CDM cut may also have raised the VDM tail during remapping. */
   *tail_raised_out = stamp_tail(q, HK_SYNC_VDM) > before[HK_SYNC_VDM] ||
                      stamp_tail(q, HK_SYNC_CDM) > before[HK_SYNC_CDM];
   return removed == stripped_count;
}

const struct hk_cs *
hk_sync_find_deferred_lead_ts(const struct hk_cmd_buffer *cmd,
                              unsigned min_draws)
{
   if (!cmd || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       cmd->sync.has_unordered_start_ts || list_is_empty(&cmd->control_streams))
      return NULL;

   list_for_each_entry(const struct hk_cs, cs, &cmd->control_streams, node) {
      if (cs->type != HK_CS_VDM)
         continue;
      if (cs->sync.lead_ts_defer && cs->timestamp.vtx_end.handle &&
          !cs->oq_stamp[1].handle && !cs->timestamp.start.handle &&
          cs->stats.cmds >= min_draws &&
          cs_preceded_only_by_own_pre_gfx(cmd, cs))
         return cs;
      return NULL;
   }
   return NULL;
}

static struct hk_cs *
find_detached_copy(const struct hk_cs *orig, const struct hk_cmd_buffer *source,
                   const struct hk_cs *target_cs, struct hk_cs *cs_storage)
{
   if (!orig)
      return NULL;
   unsigned idx = 0;
   list_for_each_entry(const struct hk_cs, it, &source->control_streams, node) {
      if (it == target_cs)
         idx++; /* Skip the inserted carrier slot immediately before target_cs. */
      if (it == orig)
         return &cs_storage[idx];
      idx++;
   }
   return NULL;
}

bool
hk_sync_build_lead_ts_detached_cb(
   struct hk_cmd_buffer *wrapper, struct hk_cs *cs_storage,
   const struct hk_cmd_buffer *source, const struct hk_cs *target_cs,
   uint64_t carrier_addr, void *carrier_cpu, size_t carrier_len,
   unsigned *count_out)
{
   if (!wrapper || !cs_storage || !source || !target_cs ||
       !target_cs->sync.lead_ts_defer || !target_cs->timestamp.vtx_end.handle ||
       target_cs->oq_stamp[1].handle || target_cs->timestamp.start.handle ||
       !cs_preceded_only_by_own_pre_gfx(source, target_cs))
      return false;

   const unsigned rec_count = util_dynarray_num_elements(
      &source->sync_pass_records, struct hk_sync_pass_record);
   if (rec_count && !source->sync_pass_records.data)
      return false;

   const unsigned orig_rec_size = wrapper->sync_pass_records.size;
   util_dynarray_clear(&wrapper->sync_pass_records);
   struct hk_sync_pass_record *rec_dst = NULL;
   if (rec_count) {
      rec_dst = util_dynarray_grow(&wrapper->sync_pass_records,
                                   struct hk_sync_pass_record, rec_count);
      if (!rec_dst) {
         wrapper->sync_pass_records.size = orig_rec_size;
         return false;
      }
   }

   wrapper->vk.base.device = source->vk.base.device;
   wrapper->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   wrapper->usage_flags =
      source->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   wrapper->has_rt_stack_replay = source->has_rt_stack_replay;
   wrapper->render_pack = source->render_pack;
   wrapper->pack_gen = 0;
   wrapper->state.uses_events = source->state.uses_events;
   wrapper->qcopy_had_untracked_host_xfer =
      source->qcopy_had_untracked_host_xfer;
   wrapper->cclear.dead_clears = NULL;
   wrapper->cclear.att_only_expose_all_gen =
      source->cclear.att_only_expose_all_gen;
   wrapper->cclear.att_only_expose_count =
      source->cclear.att_only_expose_count;
   if (source->cclear.att_only_expose_count) {
      memcpy(wrapper->cclear.att_only_expose_ranges,
             source->cclear.att_only_expose_ranges,
             source->cclear.att_only_expose_count *
                sizeof(wrapper->cclear.att_only_expose_ranges[0]));
      memcpy(wrapper->cclear.att_only_expose_flags,
             source->cclear.att_only_expose_flags,
             source->cclear.att_only_expose_count *
                sizeof(wrapper->cclear.att_only_expose_flags[0]));
   }
   wrapper->zclear.wrote_unknown_gen = source->zclear.wrote_unknown_gen;
   memset(&wrapper->sync, 0, sizeof(wrapper->sync));
   wrapper->sync.masks_tracked = true;
   wrapper->sync.epoch = source->sync.epoch;
   wrapper->sync.has_alias_image_render = source->sync.has_alias_image_render;
   wrapper->sync.buffer_alias_mem_gen = source->sync.buffer_alias_mem_gen;
   wrapper->sync.used_alias_att_bloom = source->sync.used_alias_att_bloom;
   wrapper->sync.alias_att_bloom_gen = source->sync.alias_att_bloom_gen;
   wrapper->sync.alias_buf_img_gen = source->sync.alias_buf_img_gen;
   wrapper->sync.has_usc_inval_elided = source->sync.has_usc_inval_elided;
   wrapper->sync.heap_pass = source->sync.heap_pass;
   wrapper->sync.buf_barrier_skipped_gfx_img =
      source->sync.buf_barrier_skipped_gfx_img;
   wrapper->sync.cdm_img_bloom = hk_sync_carried_cdm_img_bloom(source);
   list_inithead(&wrapper->control_streams);

   unsigned count = 0;
   struct hk_cs *carrier = NULL;
   struct hk_cs *target_copy = NULL;
   bool after_target = false;

   list_for_each_entry(const struct hk_cs, orig, &source->control_streams, node) {
      if (orig == target_cs) {
         /* Insert the barrier-only CDM timestamp carrier after any pre_gfx
          * streams of target_cs and immediately before target_cs so pre_gfx
          * and TA(target_cs) can run in parallel with prior 3D work while
          * FRAG(target_cs) stays strictly ordered after the carrier. */
         carrier = &cs_storage[count++];
         memset(carrier, 0, sizeof(*carrier));
         carrier->type = HK_CS_CDM;
         carrier->cmd = wrapper;
         carrier->addr = carrier_addr;
         carrier->start = carrier_cpu;
         carrier->current = (uint8_t *)carrier_cpu + carrier_len;
         carrier->end = carrier->current;
         carrier->timestamp.end = target_cs->timestamp.vtx_end;
         carrier->att_only_expose_mark = target_cs->att_only_expose_mark;
         carrier->att_only_expose_gen = target_cs->att_only_expose_gen;
         carrier->zclear_unknown_gen = target_cs->zclear_unknown_gen;
         carrier->sync.seq = count;
         carrier->sync.submit_slot = count - 1;
         carrier->sync.kind = HK_SYNC_STAMP;
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            carrier->sync.dep[sq].prior = target_cs->sync.lead_ts_prior[sq];
            carrier->sync.dep_ta[sq].prior = target_cs->sync.lead_ts_prior[sq];
         }
         list_addtail(&carrier->node, &wrapper->control_streams);
      }

      struct hk_cs *dst = &cs_storage[count++];
      *dst = *orig;
      list_inithead(&dst->node);
      dst->cmd = wrapper;
      dst->stream_owner = orig->stream_owner ? orig->stream_owner : orig->cmd;
      dst->sync.seq = count;
      dst->sync.submit_slot = count - 1;
      dst->sync.pre_seq = 0;
      dst->sync.prev_mem =
         find_detached_copy(orig->sync.prev_mem, source, target_cs, cs_storage);
      dst->sync.frag_cdm_covered = find_detached_copy(
         orig->sync.frag_cdm_covered, source, target_cs, cs_storage);
      dst->sync.ta_cdm_covered = find_detached_copy(
         orig->sync.ta_cdm_covered, source, target_cs, cs_storage);
      dst->sync.frag_vdm_mem_covered = find_detached_copy(
         orig->sync.frag_vdm_mem_covered, source, target_cs, cs_storage);
      dst->sync.vtx_dim_vdm_fallback = find_detached_copy(
         orig->sync.vtx_dim_vdm_fallback, source, target_cs, cs_storage);
      dst->sync.att_barrier_fallback = find_detached_copy(
         orig->sync.att_barrier_fallback, source, target_cs, cs_storage);
      dst->sync.usc_inval_anchor = find_detached_copy(
         orig->sync.usc_inval_anchor, source, target_cs, cs_storage);

      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         if (dst->sync.dep[sq].cut) {
            dst->sync.dep[sq].cut = find_detached_copy(
               dst->sync.dep[sq].cut, source, target_cs, cs_storage);
         }
         if (dst->sync.dep_ta[sq].cut) {
            dst->sync.dep_ta[sq].cut = find_detached_copy(
               dst->sync.dep_ta[sq].cut, source, target_cs, cs_storage);
         }
         if (dst->sync.skip_fallback[sq]) {
            dst->sync.skip_fallback[sq] = find_detached_copy(
               dst->sync.skip_fallback[sq], source, target_cs, cs_storage);
         }
      }
      if (dst->sync.cdm_ro_fallback.cut) {
         dst->sync.cdm_ro_fallback.cut = find_detached_copy(
            dst->sync.cdm_ro_fallback.cut, source, target_cs, cs_storage);
      }
      if (dst->sync.dep_cdm_vdm_ta.cut) {
         dst->sync.dep_cdm_vdm_ta.cut = find_detached_copy(
            dst->sync.dep_cdm_vdm_ta.cut, source, target_cs, cs_storage);
      }

      if (orig == target_cs) {
         target_copy = dst;
         dst->timestamp.vtx_end = (struct agx_timestamp_req){0};
         dst->sync.lead_ts_defer = false;
         for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
            dst->sync.dep_ta[sq].prior =
               target_cs->sync.lead_ts_saved_dep_ta_prior[sq];
            dst->sync.dep_ta[sq].rpack_vdm_img_bloom =
               target_cs->sync.lead_ts_saved_dep_ta_bloom[sq];
         }
         /* Order FRAG after the detached carrier without blocking TA. */
         dst->sync.dep[HK_SYNC_CDM].cut =
            hk_sync_later(dst->sync.dep[HK_SYNC_CDM].cut, carrier);
         after_target = true;
      } else if (after_target && carrier &&
                 (dst->g17p_timestamp_query || dst->query_access ||
                  dst->timestamp.end.handle || dst->timestamp.start.handle ||
                  (dst->sync.dep[HK_SYNC_CDM].prior & HK_SYNC_STAMP) ||
                  (dst->sync.kind & (HK_SYNC_STAMP | HK_SYNC_QRESET)))) {
         dst->sync.dep[HK_SYNC_CDM].cut =
            hk_sync_later(dst->sync.dep[HK_SYNC_CDM].cut, carrier);
         if (dst->type == HK_CS_CDM ||
             (dst->sync.dep_ta[HK_SYNC_CDM].prior & HK_SYNC_STAMP)) {
            dst->sync.dep_ta[HK_SYNC_CDM].cut =
               hk_sync_later(dst->sync.dep_ta[HK_SYNC_CDM].cut, carrier);
         }
      }

      list_addtail(&dst->node, &wrapper->control_streams);
   }

   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         wrapper->sync.last[k][sq] = find_detached_copy(
            source->sync.last[k][sq], source, target_cs, cs_storage);
         if (wrapper->sync.last[k][sq])
            wrapper->sync.last_mask[sq] |= BITFIELD_BIT(k);
      }
      wrapper->sync.last_any[sq] = find_detached_copy(
         source->sync.last_any[sq], source, target_cs, cs_storage);
   }
   if (carrier) {
      const unsigned stamp_k = util_logbase2(HK_SYNC_STAMP);
      wrapper->sync.last[stamp_k][HK_SYNC_CDM] =
         hk_sync_later(wrapper->sync.last[stamp_k][HK_SYNC_CDM], carrier);
      wrapper->sync.last_mask[HK_SYNC_CDM] |= HK_SYNC_STAMP;
      wrapper->sync.last_any[HK_SYNC_CDM] =
         hk_sync_later(wrapper->sync.last_any[HK_SYNC_CDM], carrier);
   }

   for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
      for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
         wrapper->sync.req[k][sq] = hk_sync_carried_requirement(source, k, sq);
         if (wrapper->sync.req[k][sq].cut) {
            wrapper->sync.req[k][sq].cut = find_detached_copy(
               wrapper->sync.req[k][sq].cut, source, target_cs, cs_storage);
         }
         if (wrapper->sync.req[k][sq].cut || wrapper->sync.req[k][sq].prior)
            wrapper->sync.req_mask[sq] |= BITFIELD_BIT(k);
      }
      if (carrier && target_copy &&
          wrapper->sync.req[k][HK_SYNC_VDM].cut == target_copy) {
         wrapper->sync.req[k][HK_SYNC_CDM].cut =
            hk_sync_later(wrapper->sync.req[k][HK_SYNC_CDM].cut, carrier);
         wrapper->sync.req_mask[HK_SYNC_CDM] |= BITFIELD_BIT(k);
      }
   }
   wrapper->sync.req_cdm_vdm_ta = source->sync.req_cdm_vdm_ta;
   if (wrapper->sync.req_cdm_vdm_ta.cut) {
      wrapper->sync.req_cdm_vdm_ta.cut = find_detached_copy(
         wrapper->sync.req_cdm_vdm_ta.cut, source, target_cs, cs_storage);
   }
   if (carrier && target_copy &&
       wrapper->sync.req_cdm_vdm_ta.cut == target_copy) {
      const unsigned comp_k = util_logbase2(HK_SYNC_COMPUTE);
      wrapper->sync.req[comp_k][HK_SYNC_CDM].cut =
         hk_sync_later(wrapper->sync.req[comp_k][HK_SYNC_CDM].cut, carrier);
      wrapper->sync.req_mask[HK_SYNC_CDM] |= HK_SYNC_COMPUTE;
   }

   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      wrapper->sync.req_vtx_indirect[sq] =
         hk_sync_carried_indirect(source, sq);
      if (wrapper->sync.req_vtx_indirect[sq].cut) {
         wrapper->sync.req_vtx_indirect[sq].cut = find_detached_copy(
            wrapper->sync.req_vtx_indirect[sq].cut, source, target_cs,
            cs_storage);
      }
   }
   if (carrier && target_copy &&
       wrapper->sync.req_vtx_indirect[HK_SYNC_VDM].cut == target_copy) {
      wrapper->sync.req_vtx_indirect[HK_SYNC_CDM].cut =
         hk_sync_later(wrapper->sync.req_vtx_indirect[HK_SYNC_CDM].cut, carrier);
   }

   if (rec_dst) {
      const struct hk_sync_pass_record *src_recs =
         source->sync_pass_records.data;
      for (unsigned i = 0; i < rec_count; ++i) {
         rec_dst[i] = (struct hk_sync_pass_record){
            .fp = src_recs[i].fp,
            .first = find_detached_copy(src_recs[i].first, source, target_cs,
                                        cs_storage),
            .last = find_detached_copy(src_recs[i].last, source, target_cs,
                                       cs_storage),
            .tile_bloom = src_recs[i].tile_bloom,
         };
      }
      wrapper->sync_pass_records_monotonic = source->sync_pass_records_monotonic;
      wrapper->sync_pass_has_cdm = source->sync_pass_has_cdm;
   }

   if (count_out)
      *count_out = count;
   return carrier != NULL && target_copy != NULL;
}

static inline bool
sync_ts_matches(uint32_t h1, uint32_t o1, uint32_t h2, uint32_t o2)
{
   return h1 != 0 && h1 == h2 && o1 == o2;
}

static bool
sync_prev_has_ts(const struct hk_cs *prev_cs,
                 struct agx_timestamp_req prev_start,
                 const struct hk_sync_absorbed_ts *prev_abs,
                 uint32_t handle, uint32_t offset_B)
{
   if (sync_ts_matches(prev_start.handle, prev_start.offset_B, handle, offset_B) ||
       sync_ts_matches(prev_cs->timestamp.end.handle,
                       prev_cs->timestamp.end.offset_B, handle, offset_B))
      return true;
   if (prev_cs->type == HK_CS_VDM) {
      if (sync_ts_matches(prev_cs->timestamp.vtx_end.handle,
                          prev_cs->timestamp.vtx_end.offset_B, handle,
                          offset_B))
         return true;
      for (unsigned i = 0; i < ARRAY_SIZE(prev_cs->oq_stamp); ++i) {
         if (sync_ts_matches(prev_cs->oq_stamp[i].handle,
                             prev_cs->oq_stamp[i].offset_B, handle, offset_B))
            return true;
      }
   }
   const unsigned n_al = hk_cs_end_alias_count(prev_cs);
   for (unsigned a = 0; a < n_al; ++a) {
      const struct agx_timestamp_req *al = hk_cs_end_alias_get(prev_cs, a);
      if (sync_ts_matches(al->handle, al->offset_B, handle, offset_B))
         return true;
   }
   for (unsigned a = 0; a < prev_abs->count; ++a) {
      if (sync_ts_matches(prev_abs->ts[a].handle, prev_abs->ts[a].offset_B,
                          handle, offset_B))
         return true;
   }
   return false;
}

static bool
sync_carrier_aliases_prev(const struct hk_cs *prev_cs,
                          struct agx_timestamp_req prev_start,
                          const struct hk_sync_absorbed_ts *prev_abs,
                          const struct hk_cs *carrier)
{
   if (sync_prev_has_ts(prev_cs, prev_start, prev_abs,
                        carrier->timestamp.end.handle,
                        carrier->timestamp.end.offset_B))
      return true;
   const unsigned n_al = hk_cs_end_alias_count(carrier);
   for (unsigned a = 0; a < n_al; ++a) {
      const struct agx_timestamp_req *al = hk_cs_end_alias_get(carrier, a);
      if (sync_prev_has_ts(prev_cs, prev_start, prev_abs, al->handle,
                           al->offset_B))
         return true;
   }
   return false;
}

/* The carrier leaves the submission with its launch, so both the barrier-only
 * and the launch form qualify. */
static inline bool
sync_is_absorbable_bare_carrier(const struct hk_cs *cs,
                                bool allow_aliased_carriers)
{
   return (hk_cs_is_bare_cdm_stamp_carrier_allow_aliases(cs) ||
           hk_cs_is_launch_stamp_carrier(cs)) &&
          (allow_aliased_carriers || hk_cs_end_alias_count(cs) == 0);
}

/* Whether a timestamp that cs's command publishes lands in the slot. */
static bool
sync_cs_stamps_slot(const struct hk_cs *cs, const struct agx_timestamp_req *slot)
{
   const struct hk_sync_absorbed_ts none = {0};
   return sync_prev_has_ts(cs, cs->timestamp.start, &none, slot->handle,
                           slot->offset_B);
}

/* Give the query of a carrier about to be dropped the value of src, the end
 * timestamp of the command at stream prev_idx, by patching the copies of that
 * query. Succeeds only if the first stream of the submission after prev that
 * touches the carrier's query is such a copy: the copy stores the value in the
 * query, so everything after it reads the query as usual. That stream must
 * also copy src, which holds it back until the kernel has published src
 * (hk_query_stamps_conflict()), and wait for the carrier, whose place prev
 * takes. Nothing before it may write src.
 *
 * Between prev and the carrier are only streams the absorption loop skipped,
 * which count, and carriers it already dropped. Those do not: their queries
 * differ from both (sync_carrier_aliases_prev()), or src is the one prev took
 * over. */
static bool
sync_redirect_stamp(struct hk_cmd_buffer *const *cmdbufs, unsigned cmdbuf_count,
                    unsigned prev_cb, const struct hk_cs *prev,
                    unsigned prev_idx, const struct hk_cs *carrier,
                    unsigned carrier_idx, const struct agx_timestamp_req *src,
                    const struct hk_sync_resolved *resolved,
                    uint64_t prior_base_cdm, uint32_t cdm_total,
                    const bool *skip_mask, const bool *absorbed_mask)
{
   const struct agx_timestamp_req *dst = &carrier->timestamp.end;
   if (!src->handle || !src->addr || src->event || !dst->handle ||
       hk_cs_end_alias_count(carrier))
      return false;

   unsigned idx = prev_idx;
   const struct list_head *node = prev->node.next;
   for (unsigned c = prev_cb; c < cmdbuf_count; ++c) {
      const struct list_head *head = &cmdbufs[c]->control_streams;
      if (c != prev_cb)
         node = head->next;
      for (; node != head; node = node->next) {
         const struct hk_cs *cs = list_entry(node, struct hk_cs, node);
         ++idx;
         if (idx == carrier_idx || absorbed_mask[idx])
            continue;
         if (sync_cs_stamps_slot(cs, src) || sync_cs_stamps_slot(cs, dst))
            return false;

         const enum hk_query_word_use src_use =
            hk_cs_query_word_use(cs, src->handle, src->offset_B);
         const enum hk_query_word_use dst_use =
            hk_cs_query_word_use(cs, dst->handle, dst->offset_B);
         if (src_use == HK_QUERY_WORD_OTHER || dst_use == HK_QUERY_WORD_OTHER)
            return false;
         if (dst_use == HK_QUERY_WORD_UNUSED)
            continue;

         if (src_use == HK_QUERY_WORD_UNUSED || (skip_mask && skip_mask[idx]) ||
             sync_cdm_dep_off(resolved[idx].barrier[HK_SYNC_CDM],
                              resolved[idx].prior[HK_SYNC_CDM], prior_base_cdm,
                              cdm_total) < resolved[carrier_idx].index)
            return false;

         util_dynarray_foreach(&cs->stamp_redirects, struct hk_stamp_redirect,
                               r) {
            uint64_t *entry =
               hk_stamp_redirect_entry(r, dst->handle, dst->offset_B);
            if (entry)
               *entry = src->addr;
         }
         return true;
      }
   }
   return false;
}

void
hk_sync_write_stamp_redirects(struct hk_cmd_buffer *const *cmdbufs,
                              unsigned cmdbuf_count, bool clear)
{
   bool any = false;
   for (unsigned i = 0; i < cmdbuf_count; ++i) {
      if (likely(!cmdbufs[i]->has_stamp_redirects))
         continue;
      list_for_each_entry(struct hk_cs, cs, &cmdbufs[i]->control_streams, node) {
         util_dynarray_foreach(&cs->stamp_redirects, struct hk_stamp_redirect,
                               r) {
            const size_t size = r->count * sizeof(*r->table);
            if (clear)
               memset(r->table, 0, size);
            util_flush_inval_range_no_fence(r->table, size);
            any = true;
         }
      }
   }
   if (any)
      util_post_flush_fence();
}

unsigned
hk_sync_absorb_bare_stamp_carriers_ex(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, bool first_cdm_is_flush, const struct hk_cs *uts_cs,
   bool ts_carrier, const uint64_t prior_base[HK_SYNC_NUM_SQ],
   uint32_t *sq_cdm_count, struct hk_sync_resolved *resolved,
   unsigned stream_count, bool *absorbed_mask,
   struct hk_sync_absorbed_ts *absorbed_ts,
   const struct hk_sync_absorb_opts *opts)
{
   if (!q || !q->exact_prior || q->serialize || !sq_cdm_count || !resolved ||
       !absorbed_mask || !absorbed_ts || stream_count < 2)
      return 0;

   const bool allow_vdm_absorb = opts ? opts->allow_vdm_absorb : false;
   const bool render_ts_copies = opts ? opts->render_ts_copies : false;
   const bool compute_ts_copies = opts ? opts->compute_ts_copies : false;
   const bool allow_aliased_carriers =
      opts ? opts->allow_aliased_carriers : false;
   const bool multi_channel_cdm = opts ? opts->multi_channel_cdm : false;
   const bool redirect_stamps = opts ? opts->redirect_stamps : false;
   const bool *skip_mask = opts ? opts->skip_mask : NULL;
   const struct hk_sync_cdm_pre_state *pre_cdm = opts ? opts->pre_cdm : NULL;

   const uint32_t old_cdm_total = *sq_cdm_count;
   if (old_cdm_total < (allow_vdm_absorb ? 1u : 2u))
      return 0;

   /* Deferred ring-heap-slot resets are normally emitted at the tail of the
    * submission (indices regular_cdm + 1 .. old_cdm_total) after all regular
    * CDM streams. Allow bare-stamp absorption across the monotonic regular
    * prefix 1..regular_cdm and remap/shift tail-deferred resets in a second
    * pass; skip absorption only if a deferred reset was flushed mid-submit or
    * any non-deferred CDM ordinal is non-monotonic. */
   uint32_t regular_cdm = first_cdm_is_flush ? 1 : 0;
   uint32_t deferred_hr_count = 0;
   {
      unsigned idx = 0;
      for (unsigned i = 0; i < cmdbuf_count; ++i) {
         list_for_each_entry(struct hk_cs, cs, &cmdbufs[i]->control_streams, node) {
            if (skip_mask && skip_mask[idx]) {
               idx++;
               continue;
            }
            if (cs->type == HK_CS_CDM) {
               if (resolved[idx].index == regular_cdm + 1) {
                  regular_cdm++;
               } else if (hk_sync_queue_cs_is_deferrable_heap_reset(q, cs) &&
                          resolved[idx].index > regular_cdm &&
                          resolved[idx].index <= old_cdm_total) {
                  deferred_hr_count++;
               } else {
                  return 0;
               }
            }
            idx++;
         }
      }
      if (idx != stream_count || regular_cdm + deferred_hr_count != old_cdm_total ||
          regular_cdm < (allow_vdm_absorb ? 1u : 2u))
         return 0;
      if (deferred_hr_count > 0) {
         uint32_t min_def = UINT32_MAX;
         uint32_t max_def = 0;
         unsigned seen_def = 0;
         idx = 0;
         for (unsigned i = 0; i < cmdbuf_count; ++i) {
            list_for_each_entry(struct hk_cs, cs, &cmdbufs[i]->control_streams, node) {
               if (skip_mask && skip_mask[idx]) {
                  idx++;
                  continue;
               }
               /* No stream in the submission (VDM or CDM, including another
                * deferred reset) may depend on an ordinal > regular_cdm; if
                * one does, a deferred reset was flushed mid-submit rather than
                * remaining purely tail-deferred. */
               const uint32_t dep_off = sync_cdm_dep_off(
                  resolved[idx].barrier[HK_SYNC_CDM],
                  resolved[idx].prior[HK_SYNC_CDM],
                  prior_base[HK_SYNC_CDM], old_cdm_total);
               if (dep_off > regular_cdm)
                  return 0;
               if (cs->type == HK_CS_CDM && resolved[idx].index > regular_cdm) {
                  if (!hk_sync_queue_cs_is_deferrable_heap_reset(q, cs) ||
                      resolved[idx].index > old_cdm_total)
                     return 0;
                  min_def = MIN2(min_def, resolved[idx].index);
                  max_def = MAX2(max_def, resolved[idx].index);
                  seen_def++;
               }
               idx++;
            }
         }
         if (seen_def != deferred_hr_count || min_def != regular_cdm + 1 ||
             max_def != old_cdm_total)
            return 0;
      }
   }

   struct hk_sync_cdm_remap map_stack[128];
   struct hk_sync_cdm_remap *map = map_stack;
   if (unlikely((size_t)old_cdm_total + 1 > ARRAY_SIZE(map_stack))) {
      map = malloc(((size_t)old_cdm_total + 1) * sizeof(*map));
      if (!map)
         return 0;
   }

   memset(absorbed_mask, 0, stream_count * sizeof(*absorbed_mask));
   memset(absorbed_ts, 0, stream_count * sizeof(*absorbed_ts));

   uint32_t old_cdm = first_cdm_is_flush ? 1 : 0;
   uint32_t new_cdm = old_cdm;
   map[0] = (struct hk_sync_cdm_remap){0};
   if (first_cdm_is_flush)
      map[1] = (struct hk_sync_cdm_remap){.index = 1};

   enum {
      ABSORB_PREV_NONE = 0,
      ABSORB_PREV_CDM,
      ABSORB_PREV_VDM,
   } prev_kind = ABSORB_PREV_NONE;
   unsigned prev_idx = 0;
   const struct hk_cs *prev_cs = NULL;
   unsigned prev_slots_used = 0;
   unsigned prev_slots_cap = 0;
   uint64_t prev_vdm_abs = 0;
   uint64_t prev_vdm_dep_abs = 0;
   uint64_t prev_cdm_abs = 0;
   struct agx_timestamp_req prev_start = {0};
   /* The end timestamp of prev, its own or the first one it absorbed. */
   struct agx_timestamp_req prev_end = {0};
   unsigned prev_cb = 0;
   unsigned absorbed_count = 0;
   unsigned stream_idx = 0;

   for (unsigned i = 0; i < cmdbuf_count; ++i) {
      struct hk_cmd_buffer *cmdbuf = cmdbufs[i];
      list_for_each_entry(struct hk_cs, cs, &cmdbuf->control_streams, node) {
         assert(stream_idx < stream_count);
         if ((skip_mask && skip_mask[stream_idx]) ||
             (cs->type == HK_CS_CDM && resolved[stream_idx].index > regular_cdm)) {
            stream_idx++;
            continue;
         }
         struct hk_sync_resolved *sync = &resolved[stream_idx];

         if (absorbed_count > 0) {
            const uint32_t dep_off = sync_cdm_dep_off(
               sync->barrier[HK_SYNC_CDM], sync->prior[HK_SYNC_CDM],
               prior_base[HK_SYNC_CDM], old_cdm);
            if (dep_off > 0 && map[dep_off].vdm) {
               sync_raise_vdm_dep(&sync->barrier[HK_SYNC_VDM],
                                  &sync->prior[HK_SYNC_VDM],
                                  prior_base[HK_SYNC_VDM],
                                  map[dep_off].vdm);
            }
            /* On cdm_stamp_queue_ordered() queues, stamp_wait() zeroes
             * same-CDM timestamp deps, relying on earlier CDM timestamps
             * staying on the single-channel CDM subqueue. Once an earlier bare
             * carrier was absorbed onto a VDM render (map[old_cdm].vdm != 0),
             * every later timestamped CDM stream must wait on that VDM render
             * to preserve strict timestamp monotonicity (Q_later >= Q_earlier). */
            if (cs->type == HK_CS_CDM && map[old_cdm].vdm &&
                (cs->timestamp.end.handle || cs->timestamp.start.handle)) {
               sync_raise_vdm_dep(&sync->barrier[HK_SYNC_VDM],
                                  &sync->prior[HK_SYNC_VDM],
                                  prior_base[HK_SYNC_VDM],
                                  map[old_cdm].vdm);
            }
            sync_remap_cdm_ref_strip(&sync->barrier[HK_SYNC_CDM],
                                     &sync->prior[HK_SYNC_CDM],
                                     prior_base[HK_SYNC_CDM], map, old_cdm);
            if (cs->type == HK_CS_VDM) {
               if (sync->ta_split) {
                  const uint32_t ta_off = sync_cdm_dep_off(
                     sync->barrier_ta[HK_SYNC_CDM], sync->prior_ta[HK_SYNC_CDM],
                     prior_base[HK_SYNC_CDM], old_cdm);
                  if (ta_off > 0 && map[ta_off].vdm) {
                     sync_raise_vdm_dep(&sync->barrier_ta[HK_SYNC_VDM],
                                        &sync->prior_ta[HK_SYNC_VDM],
                                        prior_base[HK_SYNC_VDM],
                                        map[ta_off].vdm);
                  }
                  sync_remap_cdm_ref_strip(&sync->barrier_ta[HK_SYNC_CDM],
                                           &sync->prior_ta[HK_SYNC_CDM],
                                           prior_base[HK_SYNC_CDM], map,
                                           old_cdm);
                  if (cs->m5_vertex_tps) {
                     sync->barrier_ta[HK_SYNC_VDM] = sync->barrier[HK_SYNC_VDM];
                     sync->prior_ta[HK_SYNC_VDM] = sync->prior[HK_SYNC_VDM];
                  }
                  sync->ta_split =
                     sync->barrier_ta[HK_SYNC_VDM] != sync->barrier[HK_SYNC_VDM] ||
                     sync->prior_ta[HK_SYNC_VDM] != sync->prior[HK_SYNC_VDM] ||
                     sync->barrier_ta[HK_SYNC_CDM] != sync->barrier[HK_SYNC_CDM] ||
                     sync->prior_ta[HK_SYNC_CDM] != sync->prior[HK_SYNC_CDM];
               } else {
                  memcpy(sync->barrier_ta, sync->barrier,
                         sizeof(sync->barrier_ta));
                  memcpy(sync->prior_ta, sync->prior, sizeof(sync->prior_ta));
               }
            } else if (sync->ta_split) {
               sync->barrier_ta[HK_SYNC_CDM] = sync->barrier[HK_SYNC_CDM];
               sync->prior_ta[HK_SYNC_CDM] = sync->prior[HK_SYNC_CDM];
               const uint64_t fs_vdm = sync_resolved_abs_dep(
                  prior_base[HK_SYNC_VDM], sync->barrier[HK_SYNC_VDM],
                  sync->prior[HK_SYNC_VDM]);
               sync_raise_vdm_dep(&sync->barrier_ta[HK_SYNC_VDM],
                                  &sync->prior_ta[HK_SYNC_VDM],
                                  prior_base[HK_SYNC_VDM], fs_vdm);
               const uint64_t ta_vdm = sync_resolved_abs_dep(
                  prior_base[HK_SYNC_VDM], sync->barrier_ta[HK_SYNC_VDM],
                  sync->prior_ta[HK_SYNC_VDM]);
               sync->ta_split = ta_vdm > fs_vdm;
               if (!sync->ta_split) {
                  sync->barrier_ta[HK_SYNC_VDM] = sync->barrier[HK_SYNC_VDM];
                  sync->prior_ta[HK_SYNC_VDM] = sync->prior[HK_SYNC_VDM];
               }
            } else {
               memcpy(sync->barrier_ta, sync->barrier, sizeof(sync->barrier_ta));
               memcpy(sync->prior_ta, sync->prior, sizeof(sync->prior_ta));
            }
         }

         if (cs->type == HK_CS_VDM) {
            unsigned cap = 0;
            const bool can_absorb = allow_vdm_absorb && !cs->oq_stamp[3].handle &&
                                    !cs->timestamp.end.event;
            if (can_absorb) {
               cap = (cs->timestamp.end.handle == 0 ? 1u : 0u) +
                     (render_ts_copies ? 8u : 0u);
            }
            if (cap > 0 || (can_absorb && redirect_stamps)) {
               prev_kind = ABSORB_PREV_VDM;
               prev_idx = stream_idx;
               prev_cb = i;
               prev_end = cs->timestamp.end;
               prev_cs = cs;
               prev_slots_used = 0;
               prev_slots_cap = cap;
               prev_vdm_abs = prior_base[HK_SYNC_VDM] + sync->index;
               prev_vdm_dep_abs = sync_resolved_abs_dep(
                  prior_base[HK_SYNC_VDM], sync->barrier[HK_SYNC_VDM],
                  sync->prior[HK_SYNC_VDM]);
               prev_cdm_abs = sync_resolved_abs_dep(
                  prior_base[HK_SYNC_CDM], sync->barrier[HK_SYNC_CDM],
                  sync->prior[HK_SYNC_CDM]);
               prev_start = (ts_carrier && cs == uts_cs)
                               ? (struct agx_timestamp_req){0}
                               : cs->timestamp.start;
            } else {
               prev_kind = ABSORB_PREV_NONE;
            }
            stream_idx++;
            continue;
         }

         assert(cs->type == HK_CS_CDM);
         old_cdm++;
         assert(old_cdm <= old_cdm_total);

         const uint64_t cs_vdm_abs = sync_resolved_abs_dep(
            prior_base[HK_SYNC_VDM], sync->barrier[HK_SYNC_VDM],
            sync->prior[HK_SYNC_VDM]);
         const uint64_t cs_cdm_abs = sync_resolved_abs_dep(
            prior_base[HK_SYNC_CDM], sync->barrier[HK_SYNC_CDM],
            sync->prior[HK_SYNC_CDM]);

         /* Rule A (adjacent empty CDM carriers) and Rule B (compute): absorb
          * onto the preceding CDM command's free primary ts.end or kernel
          * ts_end_copies[8] slot when VDM/CDM dependencies are already covered.
          * On DRM_ASAHI_FEATURE_COMPUTE_MULTI_CHANNEL kernels, independent
          * earlier CDM commands can outlive prev_cs unless prev_cs itself
          * waited on every unretired CDM ordinal strictly before prev_cs in
          * cs's prefix. */
         const uint64_t prev_cdm_ord = prior_base[HK_SYNC_CDM] + new_cdm;
         const bool cdm_prefix_covered =
            !multi_channel_cdm || prev_cdm_ord == 0 ||
            MIN2(cs_cdm_abs, prev_cdm_ord - 1) <=
               MAX2(prev_cdm_abs, q->retired_ord[HK_SYNC_CDM]);
         const bool slot_free = prev_slots_used < prev_slots_cap;
         if (prev_kind == ABSORB_PREV_CDM &&
             !sync->ta_split &&
             (slot_free || redirect_stamps) &&
             sync_is_absorbable_bare_carrier(cs, allow_aliased_carriers) &&
             cs_vdm_abs <= prev_vdm_abs &&
             cs_cdm_abs <= prev_cdm_ord &&
             cdm_prefix_covered &&
             sync->prior[HK_SYNC_CDM] <=
                MAX2(prev_cdm_abs, q->retired_ord[HK_SYNC_CDM]) &&
             !sync_carrier_aliases_prev(prev_cs, prev_start,
                                        &absorbed_ts[prev_idx], cs) &&
             (slot_free ||
              sync_redirect_stamp(cmdbufs, cmdbuf_count, prev_cb, prev_cs,
                                  prev_idx, cs, stream_idx, &prev_end, resolved,
                                  prior_base[HK_SYNC_CDM], old_cdm_total,
                                  skip_mask, absorbed_mask))) {
            map[old_cdm] = map[old_cdm - 1];
            map[old_cdm].index = new_cdm;
            sync->index = 0;
            absorbed_mask[stream_idx] = true;
            if (slot_free) {
               absorbed_ts[prev_idx].ts[absorbed_ts[prev_idx].count++] =
                  (struct hk_sync_absorbed_slot){
                     .addr = cs->timestamp.end.addr,
                     .handle = cs->timestamp.end.handle,
                     .offset_B = cs->timestamp.end.offset_B,
                  };
               if (!prev_end.handle)
                  prev_end = cs->timestamp.end;
               if (++prev_slots_used >= prev_slots_cap && !redirect_stamps)
                  prev_kind = ABSORB_PREV_NONE;
            }
            absorbed_count++;
            stream_idx++;
            continue;
         }

         /* Rule B (render): absorb onto the preceding VDM render's free primary
          * ts_frag.end or kernel ts_frag_end_copies[8] slot only when:
          * - the carrier actually depends on graphics work (cs_vdm_abs > 0)
          *   and no newer render than prev (cs_vdm_abs <= prev_vdm_abs);
          * - no earlier unretired render R1 in the carrier's VDM prefix can
          *   overlap and outlive prev (R1/R2 monotonicity guard);
          * - no unretired CDM work in the carrier's CDM prefix is newer than
          *   prev's own fragment CDM wait (relies on hk_sync_stamp_scope()
          *   always adding HK_SYNC_STAMP so prior CDM stamps stay covered). */
         if (prev_kind == ABSORB_PREV_VDM &&
             !sync->ta_split &&
             (slot_free || redirect_stamps) &&
             sync_is_absorbable_bare_carrier(cs, allow_aliased_carriers) &&
             cs_vdm_abs > 0 && cs_vdm_abs <= prev_vdm_abs &&
             MIN2(cs_vdm_abs, prev_vdm_abs - 1) <=
                MAX2(prev_vdm_dep_abs, q->retired_ord[HK_SYNC_VDM]) &&
             cs_cdm_abs <= MAX2(prev_cdm_abs, q->retired_ord[HK_SYNC_CDM]) &&
             !sync_carrier_aliases_prev(prev_cs, prev_start,
                                        &absorbed_ts[prev_idx], cs) &&
             (slot_free ||
              sync_redirect_stamp(cmdbufs, cmdbuf_count, prev_cb, prev_cs,
                                  prev_idx, cs, stream_idx, &prev_end, resolved,
                                  prior_base[HK_SYNC_CDM], old_cdm_total,
                                  skip_mask, absorbed_mask))) {
            const uint64_t cs_cdm_prior =
               cs_cdm_abs <= prior_base[HK_SYNC_CDM] ? cs_cdm_abs : 0;
            /* Later streams whose CDM wait was co-folded into this in-submit
             * carrier may also have carried an unretired pre-submit CDM wait
             * (<= prior_base[HK_SYNC_CDM]). When no earlier CDM remains in
             * this submission (new_cdm == 0), retain at least
             * prior_base[HK_SYNC_CDM] if it is still unretired so co-folded
             * compute waits survive. */
            const uint64_t min_prior =
               (new_cdm == 0 &&
                prior_base[HK_SYNC_CDM] > q->retired_ord[HK_SYNC_CDM])
                  ? prior_base[HK_SYNC_CDM]
                  : 0;
            map[old_cdm] = (struct hk_sync_cdm_remap){
               .index = new_cdm,
               .prior = MAX2(MAX2(map[old_cdm - 1].prior, cs_cdm_prior),
                             min_prior),
               .vdm = MAX2(map[old_cdm - 1].vdm, prev_vdm_abs),
            };
            sync->index = 0;
            absorbed_mask[stream_idx] = true;
            if (slot_free) {
               absorbed_ts[prev_idx].ts[absorbed_ts[prev_idx].count++] =
                  (struct hk_sync_absorbed_slot){
                     .addr = cs->timestamp.end.addr,
                     .handle = cs->timestamp.end.handle,
                     .offset_B = cs->timestamp.end.offset_B,
                  };
               if (!prev_end.handle)
                  prev_end = cs->timestamp.end;
               if (++prev_slots_used >= prev_slots_cap && !redirect_stamps)
                  prev_kind = ABSORB_PREV_NONE;
            }
            absorbed_count++;
            stream_idx++;
            continue;
         }

         map[old_cdm] = map[old_cdm - 1];
         map[old_cdm].index = ++new_cdm;
         sync->index = new_cdm;
         /* Deferrable heap resets bypass the ordinary CDM submission path and
          * are emitted via hk_queue_emit_deferred_heap_reset(), which does not
          * consume absorbed_ts. Never absorb a stamp carrier onto one. */
         unsigned cap = 0;
         const bool can_absorb = !cs->g18_dispatch_sealed &&
                                 !cs->timestamp.end.event &&
                                 !hk_sync_queue_cs_is_deferrable_heap_reset(q, cs);
         if (can_absorb) {
            cap = (cs->timestamp.end.handle == 0 ? 1u : 0u) +
                  (compute_ts_copies ? 8u : 0u);
         }
         if (cap > 0 || (can_absorb && redirect_stamps)) {
            prev_kind = ABSORB_PREV_CDM;
            prev_idx = stream_idx;
            prev_cb = i;
            prev_end = cs->timestamp.end;
            prev_cs = cs;
            prev_slots_used = 0;
            prev_slots_cap = cap;
            prev_vdm_abs = cs_vdm_abs;
            prev_cdm_abs = cs_cdm_abs;
            prev_start = (ts_carrier && cs == uts_cs)
                            ? (struct agx_timestamp_req){0}
                            : cs->timestamp.start;
         } else {
            prev_kind = ABSORB_PREV_NONE;
         }
         stream_idx++;
      }
   }

   assert(stream_idx == stream_count);
   assert(old_cdm == regular_cdm);

   if (absorbed_count > 0 && deferred_hr_count > 0) {
      unsigned idx = 0;
      for (unsigned i = 0; i < cmdbuf_count; ++i) {
         list_for_each_entry(struct hk_cs, cs, &cmdbufs[i]->control_streams, node) {
            if (skip_mask && skip_mask[idx]) {
               idx++;
               continue;
            }
            if (cs->type == HK_CS_CDM && resolved[idx].index > regular_cdm) {
               struct hk_sync_resolved *sync = &resolved[idx];
               const uint32_t old_idx = sync->index;
               const uint32_t dep_off = sync_cdm_dep_off(
                  sync->barrier[HK_SYNC_CDM], sync->prior[HK_SYNC_CDM],
                  prior_base[HK_SYNC_CDM], regular_cdm);
               if (dep_off > 0 && map[dep_off].vdm) {
                  sync_raise_vdm_dep(&sync->barrier[HK_SYNC_VDM],
                                     &sync->prior[HK_SYNC_VDM],
                                     prior_base[HK_SYNC_VDM],
                                     map[dep_off].vdm);
               }
               sync_remap_cdm_ref_strip(&sync->barrier[HK_SYNC_CDM],
                                        &sync->prior[HK_SYNC_CDM],
                                        prior_base[HK_SYNC_CDM], map,
                                        regular_cdm);
               memcpy(sync->barrier_ta, sync->barrier, sizeof(sync->barrier_ta));
               memcpy(sync->prior_ta, sync->prior, sizeof(sync->prior_ta));
               sync->ta_split = false;
               const uint32_t shifted = old_idx - absorbed_count;
               sync->index = shifted;
               map[old_idx] = (struct hk_sync_cdm_remap){
                  .index = shifted,
                  .prior = map[regular_cdm].prior,
                  .vdm = map[regular_cdm].vdm,
               };
            }
            idx++;
         }
      }
      old_cdm = old_cdm_total;
      new_cdm += deferred_hr_count;
   } else if (deferred_hr_count > 0) {
      old_cdm = old_cdm_total;
      new_cdm += deferred_hr_count;
   }
   assert(old_cdm == old_cdm_total);

   if (absorbed_count > 0) {
      const uint64_t base_cdm = prior_base[HK_SYNC_CDM];
      const uint64_t old_submitted = q->submitted[HK_SYNC_CDM];
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         sync_remap_ord_pair_strip(
            &q->last_absolute[k][HK_SYNC_CDM],
            &q->last_absolute[k][HK_SYNC_VDM], base_cdm, map, old_cdm);
         sync_remap_ord_pair_strip(
            &q->tail[k][HK_SYNC_CDM], &q->tail[k][HK_SYNC_VDM], base_cdm,
            map, old_cdm);
      }
      sync_remap_ord_pair_strip(&q->tail_vtx_indirect[HK_SYNC_CDM],
                                &q->tail_vtx_indirect[HK_SYNC_VDM], base_cdm,
                                map, old_cdm);
      sync_remap_ord_pair_strip(&q->tail_buf_mem_linear_img[HK_SYNC_CDM],
                                &q->tail_buf_mem_linear_img[HK_SYNC_VDM],
                                base_cdm, map, old_cdm);
      for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs) {
         sync_remap_ord_pair_strip(
            &q->last_heap_slot[hs][HK_SYNC_CDM],
            &q->last_heap_slot[hs][HK_SYNC_VDM], base_cdm, map, old_cdm);
      }
      sync_remap_recent_cdm(q, base_cdm, map, old_cdm);
      if (absorbed_ts) {
         unsigned idx = 0;
         for (unsigned i = 0; i < cmdbuf_count; ++i) {
            list_for_each_entry(struct hk_cs, cs, &cmdbufs[i]->control_streams,
                                node) {
               if (cs->type == HK_CS_CDM && resolved[idx].index > 0 &&
                   absorbed_ts[idx].count > 0)
                  cdm_ring_poison_ord(q, base_cdm + resolved[idx].index);
               idx++;
            }
         }
      }
      if (pre_cdm) {
         const uint64_t ret_cdm = q->retired_ord[HK_SYNC_CDM];
         for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
            if (pre_cdm->last_abs[k] > ret_cdm &&
                pre_cdm->last_abs[k] > q->last_absolute[k][HK_SYNC_CDM])
               q->last_absolute[k][HK_SYNC_CDM] = pre_cdm->last_abs[k];
            if (pre_cdm->tail[k] > ret_cdm &&
                pre_cdm->tail[k] > q->tail[k][HK_SYNC_CDM])
               q->tail[k][HK_SYNC_CDM] = pre_cdm->tail[k];
         }
         if (pre_cdm->tail_vtx_indirect > ret_cdm &&
             pre_cdm->tail_vtx_indirect > q->tail_vtx_indirect[HK_SYNC_CDM])
            q->tail_vtx_indirect[HK_SYNC_CDM] = pre_cdm->tail_vtx_indirect;
         if (pre_cdm->tail_buf_mem_linear_img > ret_cdm &&
             pre_cdm->tail_buf_mem_linear_img >
                q->tail_buf_mem_linear_img[HK_SYNC_CDM])
            q->tail_buf_mem_linear_img[HK_SYNC_CDM] =
               pre_cdm->tail_buf_mem_linear_img;
         for (unsigned hs = 0; hs < HK_HEAP_SLOTS; ++hs) {
            if (pre_cdm->heap_slot[hs] > ret_cdm &&
                pre_cdm->heap_slot[hs] > q->last_heap_slot[hs][HK_SYNC_CDM])
               q->last_heap_slot[hs][HK_SYNC_CDM] = pre_cdm->heap_slot[hs];
         }
      }
      q->submitted[HK_SYNC_CDM] = base_cdm + new_cdm;
      if (q->retired_count) {
         const unsigned last_ret =
            (q->retired_next + HK_SYNC_RETIRED_RING - 1) % HK_SYNC_RETIRED_RING;
         if (q->retired[last_ret].ord[HK_SYNC_CDM] == old_submitted) {
            undo_save_retired(q, last_ret);
            q->retired[last_ret].ord[HK_SYNC_CDM] = q->submitted[HK_SYNC_CDM];
         }
      }
      *sq_cdm_count = new_cdm;
   }

   if (unlikely(map != map_stack))
      free(map);
   return absorbed_count;
}

unsigned
hk_sync_absorb_bare_stamp_carriers(
   struct hk_sync_queue *q, struct hk_cmd_buffer *const *cmdbufs,
   unsigned cmdbuf_count, bool first_cdm_is_flush, const struct hk_cs *uts_cs,
   bool ts_carrier, const uint64_t prior_base[HK_SYNC_NUM_SQ],
   uint32_t *sq_cdm_count, struct hk_sync_resolved *resolved,
   unsigned stream_count, bool *absorbed_mask,
   struct agx_timestamp_req *absorbed_ts)
{
   if (!absorbed_ts || stream_count < 2)
      return 0;

   struct hk_sync_absorbed_ts tmp_stack[64];
   struct hk_sync_absorbed_ts *tmp = tmp_stack;
   if (unlikely(stream_count > ARRAY_SIZE(tmp_stack))) {
      tmp = malloc((size_t)stream_count * sizeof(*tmp));
      if (!tmp)
         return 0;
   }

   unsigned absorbed = hk_sync_absorb_bare_stamp_carriers_ex(
      q, cmdbufs, cmdbuf_count, first_cdm_is_flush, uts_cs, ts_carrier,
      prior_base, sq_cdm_count, resolved, stream_count, absorbed_mask, tmp,
      NULL);

   memset(absorbed_ts, 0, stream_count * sizeof(*absorbed_ts));
   if (absorbed > 0) {
      for (unsigned i = 0; i < stream_count; ++i) {
         if (tmp[i].count) {
            absorbed_ts[i] = (struct agx_timestamp_req){
               .addr = tmp[i].ts[0].addr,
               .handle = tmp[i].ts[0].handle,
               .offset_B = tmp[i].ts[0].offset_B,
            };
         }
      }
   }

   if (unlikely(tmp != tmp_stack))
      free(tmp);
   return absorbed;
}

/* VK_KHR_device_address_commands: a VkMemoryRangeBarrierKHR is a buffer
 * barrier without a buffer. The barrier code never reads
 * VkBufferMemoryBarrier2::buffer, offset or size (an address range of one
 * buffer is no narrower than the whole buffer to it), so a range becomes a
 * whole-buffer barrier with the same scopes and queue families. Sets
 * *barriers_out to NULL and returns VK_SUCCESS when the dependency has no
 * range barriers; returns VK_ERROR_OUT_OF_HOST_MEMORY on count overflow or
 * host allocation failure; otherwise returns VK_SUCCESS with the lowered
 * dependency in *out and the allocated barrier array in *barriers_out, which
 * the caller frees. */
VkResult
hk_lower_range_barriers(const VkDependencyInfo *in, VkDependencyInfo *out,
                        VkBufferMemoryBarrier2 **barriers_out)
{
   *barriers_out = NULL;
   if (likely(!in->pNext))
      return VK_SUCCESS;

   const VkMemoryRangeBarriersInfoKHR *ranges =
      vk_find_struct_const(in->pNext, MEMORY_RANGE_BARRIERS_INFO_KHR);
   if (!ranges || !ranges->memoryRangeBarrierCount)
      return VK_SUCCESS;

   if (unlikely(ranges->memoryRangeBarrierCount >
                UINT32_MAX - in->bufferMemoryBarrierCount))
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   const uint32_t count =
      in->bufferMemoryBarrierCount + ranges->memoryRangeBarrierCount;
   if (unlikely((size_t)count > SIZE_MAX / sizeof(VkBufferMemoryBarrier2)))
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkBufferMemoryBarrier2 *b = malloc((size_t)count * sizeof(*b));
   if (unlikely(!b))
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   if (in->bufferMemoryBarrierCount)
      memcpy(b, in->pBufferMemoryBarriers,
             (size_t)in->bufferMemoryBarrierCount * sizeof(*b));
   for (uint32_t i = 0; i < ranges->memoryRangeBarrierCount; ++i) {
      const VkMemoryRangeBarrierKHR *r = &ranges->pMemoryRangeBarriers[i];
      b[in->bufferMemoryBarrierCount + i] = (VkBufferMemoryBarrier2){
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
         .srcStageMask = r->srcStageMask,
         .srcAccessMask = r->srcAccessMask,
         .dstStageMask = r->dstStageMask,
         .dstAccessMask = r->dstAccessMask,
         .srcQueueFamilyIndex = r->srcQueueFamilyIndex,
         .dstQueueFamilyIndex = r->dstQueueFamilyIndex,
         .buffer = VK_NULL_HANDLE,
         .offset = 0,
         .size = VK_WHOLE_SIZE,
      };
   }

   *out = *in;
   /* The driver honours no other structure in this chain. */
   out->pNext = NULL;
   out->bufferMemoryBarrierCount = count;
   out->pBufferMemoryBarriers = b;
   *barriers_out = b;
   return VK_SUCCESS;
}
