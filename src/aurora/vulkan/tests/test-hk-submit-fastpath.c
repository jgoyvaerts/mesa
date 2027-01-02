/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "hk_cclear.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_query_pool.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "hk_sync.h"
#include "vk_sync.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void
init_cmd(struct hk_cmd_buffer *cmd, struct hk_device *dev)
{
   memset(cmd, 0, sizeof(*cmd));
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   cmd->vk.record_result = VK_SUCCESS;
   list_inithead(&cmd->control_streams);
}

static void
test_submit_flags(void)
{
   struct hk_device dev;
   memset(&dev, 0, sizeof(dev));

   /* Empty CB: VALID only, no slow-path bits set. */
   struct hk_cmd_buffer empty_cb;
   init_cmd(&empty_cb, &dev);
   hk_cmd_buffer_finalize_submit_flags(&empty_cb);
   assert(empty_cb.submit_flags == HK_CMD_SUBMIT_FLAGS_VALID);

   /* Pure VDM CB: VALID | HAS_VDM only. */
   struct hk_cmd_buffer vdm_cb;
   struct hk_cs vdm_cs = {.type = HK_CS_VDM, .stats = {.cmds = 1}};
   init_cmd(&vdm_cb, &dev);
   list_addtail(&vdm_cs.node, &vdm_cb.control_streams);
   hk_cmd_buffer_finalize_submit_flags(&vdm_cb);
   assert(vdm_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM));

   /* VDM CB with drain_render_stores_after sets HAS_RENDER_STORE_DRAIN. */
   vdm_cs.drain_render_stores_after = true;
   hk_cmd_buffer_finalize_submit_flags(&vdm_cb);
   assert(vdm_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM |
           HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN));
   vdm_cs.drain_render_stores_after = false;
   hk_cmd_buffer_finalize_submit_flags(&vdm_cb);
   assert(vdm_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM));

   /* Pure CDM CB without atomics: VALID | HAS_COMPUTE only. */
   struct hk_cmd_buffer cdm_cb;
   struct hk_cs cdm_cs = {.type = HK_CS_CDM, .stats = {.cmds = 1}};
   init_cmd(&cdm_cb, &dev);
   list_addtail(&cdm_cs.node, &cdm_cb.control_streams);
   hk_cmd_buffer_finalize_submit_flags(&cdm_cb);
   assert(cdm_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_COMPUTE));

   /* CDM CB with uses_global_atomics sets HAS_CDM_ATOMICS. */
   cdm_cs.uses_global_atomics = true;
   hk_cmd_buffer_finalize_submit_flags(&cdm_cb);
   assert(cdm_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_COMPUTE |
           HK_CMD_SUBMIT_HAS_CDM_ATOMICS));
   cdm_cs.uses_global_atomics = false;

   /* Individual slow-path features each set their exact bit. */
   struct hk_cmd_buffer feat_cb;
   init_cmd(&feat_cb, &dev);
   feat_cb.alias_sites.size = sizeof(struct hk_alias_site);
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_ALIAS_SITES));

   init_cmd(&feat_cb, &dev);
   feat_cb.sparse_sites.size = sizeof(struct hk_sparse_site);
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_SPARSE_SITES));

   /* Simultaneous-use CB with unpatched sparse_sites sets SIM_SPARSE_SITES
    * too so submit packing synchronizes with concurrent patching; already-
    * patched CBs clear both bits. */
   feat_cb.usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_SPARSE_SITES |
           HK_CMD_SUBMIT_HAS_SIM_SPARSE_SITES));
   p_atomic_set(&feat_cb.sparse_patched, 1);
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags == HK_CMD_SUBMIT_FLAGS_VALID);

   init_cmd(&feat_cb, &dev);
   feat_cb.zclear.has_passes = true;
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_ZCLEAR));

   init_cmd(&feat_cb, &dev);
   feat_cb.sync.has_unordered_start_ts = true;
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_UNORDERED_TS));

   init_cmd(&feat_cb, &dev);
   feat_cb.state.alias_host_wait = true;
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_ALIAS_HOST_WAIT));

   init_cmd(&feat_cb, &dev);
   feat_cb.has_rt_stack_replay = true;
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_RT_REPLAY));

   /* Cover-consumer gating flag: cover_copies, cover_draw, and cover/affine
    * fused copies set HK_CMD_SUBMIT_HAS_COVER_CONSUMERS; plain VDM/CDM and
    * non-cover fused copies leave it clear. */
   init_cmd(&feat_cb, &dev);
   feat_cb.cover_copies.size = sizeof(uint64_t);
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_COVER_COPIES |
           HK_CMD_SUBMIT_HAS_COVER_CONSUMERS));

   struct hk_cs cov_cs = {.type = HK_CS_VDM, .stats = {.cmds = 1}};
   cov_cs.cover_draw.depth = true;
   init_cmd(&feat_cb, &dev);
   list_addtail(&cov_cs.node, &feat_cb.control_streams);
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM |
           HK_CMD_SUBMIT_HAS_COVER_CONSUMERS));

   cov_cs.cover_draw.depth = false;
   cov_cs.cover_draw.bg.usc = 0x1234;
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM |
           HK_CMD_SUBMIT_HAS_COVER_CONSUMERS));

   struct hk_fused_copy fc = {0};
   cov_cs.cover_draw.bg.usc = 0;
   cov_cs.fused_copy = &fc;
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM));

   fc.has_cover_draw = true;
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM |
           HK_CMD_SUBMIT_HAS_COVER_CONSUMERS));

   fc.has_cover_draw = false;
   fc.has_affine_ubo = true;
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM |
           HK_CMD_SUBMIT_HAS_COVER_CONSUMERS));

   /* Deferred leading timestamp sets HAS_LEAD_TS. */
   struct hk_cs lead_cs = {
      .type = HK_CS_VDM,
      .stats = {.cmds = HK_SYNC_LEAD_TS_DETACH_DRAWS},
      .sync = {.seq = 3, .lead_ts_defer = true},
      .timestamp = {.vtx_end = {.handle = 1}},
   };
   init_cmd(&feat_cb, &dev);
   list_addtail(&lead_cs.node, &feat_cb.control_streams);
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM |
           HK_CMD_SUBMIT_HAS_LEAD_TS));

   /* Pure timestamp query reset sets HAS_PURE_TS_QRESET. */
   uint64_t qpool_mem[4] = {0};
   struct agx_bo qpool_bo = {
      ._map = qpool_mem,
      .size = sizeof(qpool_mem),
   };
   struct hk_query_pool qpool = {
      .vk = {.query_type = VK_QUERY_TYPE_TIMESTAMP, .query_count = 4},
      .bo = &qpool_bo,
      .bo_map = qpool_mem,
      .handle = 1,
      .query_start = 0,
      .query_stride = sizeof(uint64_t),
   };
   struct hk_ts_query_reset qreset = {
      .pool = &qpool,
      .first_query = 0,
      .query_count = 1,
   };
   struct hk_cs qreset_cs = {
      .type = HK_CS_CDM,
      .sync = {.kind = HK_SYNC_QRESET},
      .query_access = true,
      .stats = {.cmds = 1, .query_reset_dispatches = 1},
      .ts_qresets = {.data = &qreset, .size = sizeof(qreset)},
   };
   init_cmd(&feat_cb, &dev);
   list_addtail(&qreset_cs.node, &feat_cb.control_streams);
   hk_cmd_buffer_finalize_submit_flags(&feat_cb);
   assert(feat_cb.submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_COMPUTE |
           HK_CMD_SUBMIT_HAS_PURE_TS_QRESET));

   /* Aggregation across multiple finalized CBs preserves exact union + VALID. */
   struct vk_command_buffer *list1[2] = {&vdm_cb.vk, &empty_cb.vk};
   struct vk_queue_submit sub1 = {
      .command_buffer_count = 2,
      .command_buffers = list1,
   };
   struct vk_command_buffer *err = NULL;
   uint32_t agg = hk_submit_aggregate_flags(&sub1, &err);
   assert(!err);
   assert(agg == (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM));

   /* Unfinalized (synthetic/test) CB falls back conservatively to ALL_SLOW. */
   struct hk_cmd_buffer unfinalized_cb;
   init_cmd(&unfinalized_cb, &dev);
   struct vk_command_buffer *list2[2] = {&vdm_cb.vk, &unfinalized_cb.vk};
   struct vk_queue_submit sub2 = {
      .command_buffer_count = 2,
      .command_buffers = list2,
   };
   agg = hk_submit_aggregate_flags(&sub2, &err);
   assert(!err);
   assert(!(agg & HK_CMD_SUBMIT_FLAGS_VALID));
   assert((agg & HK_CMD_SUBMIT_ALL_SLOW_MASK) == HK_CMD_SUBMIT_ALL_SLOW_MASK);

   /* Errored CB is reported in the same single pass. */
   struct hk_cmd_buffer err_cb;
   init_cmd(&err_cb, &dev);
   err_cb.vk.record_result = VK_ERROR_OUT_OF_HOST_MEMORY;
   struct vk_command_buffer *list3[2] = {&vdm_cb.vk, &err_cb.vk};
   struct vk_queue_submit sub3 = {
      .command_buffer_count = 2,
      .command_buffers = list3,
   };
   agg = hk_submit_aggregate_flags(&sub3, &err);
   assert(err == &err_cb.vk);
   assert(agg == 0);

   /* Precomputed submit_summary fields match the streams and sync state. */
   struct hk_cmd_buffer sum_cb;
   init_cmd(&sum_cb, &dev);
   struct hk_cs s_cdm0 = {.type = HK_CS_CDM, .stats = {.cmds = 1}};
   struct hk_cs s_vdm = {.type = HK_CS_VDM, .stats = {.cmds = 1}};
   struct hk_cs s_cdm1 = {.type = HK_CS_CDM, .stats = {.cmds = 1}};
   s_cdm0.ts_qresets.size = 1;
   s_cdm1.host_qcopies.size = 1;
   s_vdm.scratch.vs.main = true;
   s_vdm.scratch.fs.preamble = 16;
   s_cdm1.scratch.cs.main = true;
   list_addtail(&s_cdm0.node, &sum_cb.control_streams);
   list_addtail(&s_vdm.node, &sum_cb.control_streams);
   list_addtail(&s_cdm1.node, &sum_cb.control_streams);
   sum_cb.sync.req[0][HK_SYNC_CDM].prior = HK_SYNC_COMPUTE;
   sum_cb.sync.att_barrier_vdm = &s_vdm;
   sum_cb.sync.last[0][HK_SYNC_VDM] = &s_vdm;
   hk_cmd_buffer_finalize_submit_flags(&sum_cb);
   assert(sum_cb.submit_summary.sq_count[HK_SYNC_VDM] == 1);
   assert(sum_cb.submit_summary.sq_count[HK_SYNC_CDM] == 2);
   assert(!sum_cb.submit_summary.has_single_stream);
   assert(sum_cb.submit_summary.has_host_qreset);
   assert(sum_cb.submit_summary.has_host_qcopy);
   assert(sum_cb.submit_summary.has_vs_scratch);
   assert(sum_cb.submit_summary.has_fs_scratch);
   assert(sum_cb.submit_summary.has_cs_scratch);
   assert(!empty_cb.submit_summary.has_vs_scratch &&
          !empty_cb.submit_summary.has_fs_scratch &&
          !empty_cb.submit_summary.has_cs_scratch);
   assert(sum_cb.submit_summary.has_head_vdm_edge);
   assert(sum_cb.submit_summary.has_tail_vdm_edge);
   assert(sum_cb.submit_summary.req_mask[HK_SYNC_CDM] == BITFIELD_BIT(0));
   assert(sum_cb.submit_summary.req_mask[HK_SYNC_VDM] == HK_SYNC_GFX_FRAG);
   assert(sum_cb.submit_summary.last_mask[HK_SYNC_VDM] == BITFIELD_BIT(0));
   assert(sum_cb.submit_summary.last_mask[HK_SYNC_CDM] == 0);
   assert(sum_cb.submit_summary.est_payload_bytes > 0);
   assert(empty_cb.submit_summary.sq_count[HK_SYNC_VDM] == 0 &&
          empty_cb.submit_summary.sq_count[HK_SYNC_CDM] == 0 &&
          !empty_cb.submit_summary.has_head_vdm_edge &&
          !empty_cb.submit_summary.has_tail_vdm_edge);
   assert(cdm_cb.submit_summary.has_single_stream &&
          !cdm_cb.submit_summary.has_head_vdm_edge &&
          !cdm_cb.submit_summary.has_tail_vdm_edge);
}

static void
ref_mark_skipped_timeline_waits(const struct vk_sync_wait *waits,
                                uint32_t wait_count, bool *skip_out)
{
   for (uint32_t i = 0; i < wait_count; ++i) {
      bool skip = false;
      if (wait_count > 1 &&
          (vk_sync_get_flags(waits[i].sync) & VK_SYNC_IS_TIMELINE)) {
         const uint64_t v1 = waits[i].wait_value;
         for (uint32_t j = 0; j < wait_count; ++j) {
            const uint64_t v2 = waits[j].wait_value;
            if (i != j && waits[i].sync == waits[j].sync &&
                (v1 < v2 || (v1 == v2 && i < j))) {
               skip = true;
               break;
            }
         }
      }
      skip_out[i] = skip;
   }
}

static void
test_wait_dedup_equivalence(void)
{
   static const struct vk_sync_type tl_type = {
      .features = VK_SYNC_FEATURE_TIMELINE,
   };
   static const struct vk_sync_type bin_type = {
      .features = VK_SYNC_FEATURE_BINARY,
   };

   struct vk_sync tls[16];
   struct vk_sync bins[8];
   memset(tls, 0, sizeof(tls));
   memset(bins, 0, sizeof(bins));
   for (unsigned i = 0; i < ARRAY_SIZE(tls); ++i) {
      tls[i].type = &tl_type;
      tls[i].flags = VK_SYNC_IS_TIMELINE;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(bins); ++i) {
      bins[i].type = &bin_type;
      bins[i].flags = 0;
   }

   /* Deterministic LCG covering sizes 0..128 (inline, stack-HT, heap-HT). */
   const uint32_t sizes[] = {0, 1, 2, 3, 4, 5, 8, 16, 32, 33, 64, 65, 128};
   uint64_t rng = UINT64_C(0x9e3779b97f4a7c15);
   for (unsigned s = 0; s < ARRAY_SIZE(sizes); ++s) {
      const uint32_t n = sizes[s];
      struct vk_sync_wait waits[128];
      bool fast_skip[128];
      bool ref_skip[128];
      for (unsigned trial = 0; trial < 20; ++trial) {
         for (uint32_t i = 0; i < n; ++i) {
            rng = rng * UINT64_C(6364136223846793005) + 1;
            const bool is_tl = (rng & 3) != 0;
            uint64_t val = 0;
            switch ((rng >> 4) & 7) {
            case 0: val = 0; break;
            case 1: val = 1; break;
            case 2: val = 5; break;
            case 3: val = 5; break; /* frequent equal-value ties */
            case 4: val = 10; break;
            case 5: val = UINT64_MAX; break;
            default: val = (rng >> 16) & 0x1f; break;
            }
            waits[i] = (struct vk_sync_wait){
               .sync = is_tl ? &tls[(rng >> 8) % ARRAY_SIZE(tls)]
                             : &bins[(rng >> 8) % ARRAY_SIZE(bins)],
               .wait_value = is_tl ? val : 0,
            };
         }
         memset(fast_skip, 0xaa, sizeof(fast_skip));
         memset(ref_skip, 0x55, sizeof(ref_skip));
         hk_submit_mark_skipped_timeline_waits(waits, n, fast_skip);
         ref_mark_skipped_timeline_waits(waits, n, ref_skip);
         for (uint32_t i = 0; i < n; ++i)
            assert(fast_skip[i] == ref_skip[i]);
      }
   }
}

static struct hk_sync_footprint
make_fp(uintptr_t img_id, uint8_t level, uint16_t layer0, uint16_t layer1,
        uint16_t cx0, uint16_t cy0, uint16_t cx1, uint16_t cy1, bool preserve,
        bool partial)
{
   return (struct hk_sync_footprint){
      .image = (const struct vk_image *)(img_id << 8),
      .level = level,
      .layer0 = layer0,
      .layer1 = layer1,
      .cx0 = cx0,
      .cy0 = cy0,
      .cx1 = cx1,
      .cy1 = cy1,
      .preserve = preserve,
      .partial = partial,
   };
}

static void
push_recent(struct hk_sync_queue *q, struct hk_sync_footprint fp,
            uint64_t point, enum hk_sync_sq sq)
{
   if (q->recent_count && point < q->recent_last_point)
      q->recent_non_monotonic = true;
   q->recent_last_point = point;
   struct hk_sync_recent *slot = &q->recent[q->recent_next];
   q->recent_next = (q->recent_next + 1) % HK_SYNC_RECENT_FOOTPRINTS;
   if (q->recent_count < HK_SYNC_RECENT_FOOTPRINTS)
      q->recent_count++;
   *slot = (struct hk_sync_recent){
      .fp = fp,
      .point = point,
      .sq = sq,
   };
   q->recent_max = MAX2(q->recent_max, point);
   if (fp.preserve)
      q->last_preserve = MAX2(q->last_preserve, point);
}

static void
test_recent_conflict_bloom_parity(void)
{
   const unsigned counts[] = {0, 1, 4, 7, 8, 9, 11, 16, 32, 64};

   for (unsigned non_mono = 0; non_mono < 2; ++non_mono) {
      for (unsigned ci = 0; ci < ARRAY_SIZE(counts); ++ci) {
         struct hk_sync_queue q;
         memset(&q, 0, sizeof(q));
         q.load_hazard_frag = true;
         q.precise_tile_evictions = true;

         const unsigned live_n = counts[ci];
         /* Add 4 completed entries first. */
         for (unsigned i = 0; i < 4; ++i) {
            push_recent(&q, make_fp(1 + i, 0, 0, 1, 0, 0, 3, 3, true, false),
                        10 + i, HK_SYNC_VDM);
         }
         /* Add live_n entries with point > completed (completed = 20). */
         for (unsigned i = 0; i < live_n; ++i) {
            const uint64_t pt = non_mono ? (100 - (i % 7) + i) : (21 + i);
            const enum hk_sync_sq sq =
               (i % 3 == 0) ? HK_SYNC_CDM : HK_SYNC_VDM;
            push_recent(&q,
                        make_fp(10 + (i % 13), i % 3, i % 2, (i % 2) + 1, 0, 0,
                                4, 4, (i & 1) != 0, (i % 5) == 0),
                        pt, sq);
         }

         /* Probe matching, mismatched-mip, mismatched-layer, disjoint-tile,
          * disjoint-image, preserve=false, and partial=true footprints. */
         for (unsigned img = 1; img <= 30; ++img) {
            for (uint8_t lvl = 0; lvl < 4; ++lvl) {
               for (unsigned pres = 0; pres < 2; ++pres) {
                  for (unsigned part = 0; part < 2; ++part) {
                     struct hk_sync_footprint fp = make_fp(
                        img, lvl, 0, 2, 1, 1, 3, 3, pres != 0, part != 0);
                     uint8_t eng = 0, frag = 0;
                     assert(hk_sync_test_recent_conflict_parity(&q, &fp, 20,
                                                                &eng, &frag));
                  }
               }
            }
         }

         /* Eviction > completed must bypass bloom and return all engines. */
         q.recent_max = MAX2(q.recent_max, 25);
         q.evicted = 25;
         q.evicted_preserve = 25;
         struct hk_sync_footprint disjoint =
            make_fp(999, 0, 0, 1, 0, 0, 1, 1, true, false);
         uint8_t eng = 0, frag = 0;
         assert(hk_sync_test_recent_conflict_parity(&q, &disjoint, 20, &eng,
                                                    &frag));
         assert(eng == BITFIELD_MASK(HK_SYNC_NUM_SQ));
      }
   }
}

static void
test_queue_trim_scratch(void)
{
   struct hk_queue *q = calloc(1, sizeof(*q));
   assert(q != NULL);

   /* Steady-state capacities at or below retain caps must stay warm. */
   q->rpack.slices = calloc(HK_QUEUE_RPACK_SLICES_MAX_RETAIN,
                            sizeof(*q->rpack.slices));
   q->rpack.slices_cap = HK_QUEUE_RPACK_SLICES_MAX_RETAIN;
   assert(q->rpack.slices != NULL);
   assert(util_dynarray_ensure_cap(&q->rpack.slice_cs,
                                   HK_QUEUE_CS_SCRATCH_MAX_RETAIN));
   assert(util_dynarray_ensure_cap(&q->rpack.aux_cs,
                                   HK_QUEUE_CS_SCRATCH_MAX_RETAIN));
   assert(util_dynarray_ensure_cap(&q->ts_mat.cbs,
                                   HK_QUEUE_TS_MAT_CBS_MAX_RETAIN *
                                      sizeof(struct hk_cmd_buffer)));
   assert(util_dynarray_ensure_cap(&q->ts_mat.cs_buf,
                                   HK_QUEUE_CS_SCRATCH_MAX_RETAIN));
   q->lead_ts_detach.wrappers = calloc(HK_QUEUE_LEAD_TS_WRAPPERS_MAX_RETAIN,
                                       sizeof(*q->lead_ts_detach.wrappers));
   q->lead_ts_detach.wrappers_cap = HK_QUEUE_LEAD_TS_WRAPPERS_MAX_RETAIN;
   assert(q->lead_ts_detach.wrappers != NULL);
   assert(util_dynarray_ensure_cap(&q->lead_ts_detach.cs_buf,
                                   HK_QUEUE_CS_SCRATCH_MAX_RETAIN));
   assert(util_dynarray_ensure_cap(&q->sync_resolved,
                                   HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN));
   assert(util_dynarray_ensure_cap(&q->absorb_mask,
                                   HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN));
   assert(util_dynarray_ensure_cap(&q->absorb_ts,
                                   HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN));
   assert(util_dynarray_ensure_cap(&q->qcopy_remap,
                                   HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN));

   hk_queue_trim_scratch(q);
   assert(q->rpack.slices != NULL &&
          q->rpack.slices_cap == HK_QUEUE_RPACK_SLICES_MAX_RETAIN);
   assert(q->rpack.slice_cs.capacity >= HK_QUEUE_CS_SCRATCH_MAX_RETAIN);
   assert(q->rpack.aux_cs.capacity >= HK_QUEUE_CS_SCRATCH_MAX_RETAIN);
   assert(q->ts_mat.cbs.capacity >=
          HK_QUEUE_TS_MAT_CBS_MAX_RETAIN * sizeof(struct hk_cmd_buffer));
   assert(q->ts_mat.cs_buf.capacity >= HK_QUEUE_CS_SCRATCH_MAX_RETAIN);
   assert(q->lead_ts_detach.wrappers != NULL &&
          q->lead_ts_detach.wrappers_cap ==
             HK_QUEUE_LEAD_TS_WRAPPERS_MAX_RETAIN);
   assert(q->lead_ts_detach.cs_buf.capacity >= HK_QUEUE_CS_SCRATCH_MAX_RETAIN);
   assert(q->sync_resolved.capacity >= HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN);
   assert(q->absorb_mask.capacity >= HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN);
   assert(q->absorb_ts.capacity >= HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN);
   assert(q->qcopy_remap.capacity >= HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN);

   /* Oversized spike capacities must be released cleanly back to 0. */
   free(q->rpack.slices);
   q->rpack.slices = calloc(HK_QUEUE_RPACK_SLICES_MAX_RETAIN + 4,
                            sizeof(*q->rpack.slices));
   q->rpack.slices_cap = HK_QUEUE_RPACK_SLICES_MAX_RETAIN + 4;
   assert(q->rpack.slices != NULL);
   assert(util_dynarray_ensure_cap(&q->rpack.slice_cs,
                                   HK_QUEUE_CS_SCRATCH_MAX_RETAIN + 4096));
   assert(util_dynarray_ensure_cap(&q->rpack.aux_cs,
                                   HK_QUEUE_CS_SCRATCH_MAX_RETAIN + 4096));
   assert(util_dynarray_ensure_cap(&q->ts_mat.cbs,
                                   (HK_QUEUE_TS_MAT_CBS_MAX_RETAIN + 2) *
                                      sizeof(struct hk_cmd_buffer)));
   assert(util_dynarray_ensure_cap(&q->ts_mat.cs_buf,
                                   HK_QUEUE_CS_SCRATCH_MAX_RETAIN + 4096));
   free(q->lead_ts_detach.wrappers);
   q->lead_ts_detach.wrappers =
      calloc(HK_QUEUE_LEAD_TS_WRAPPERS_MAX_RETAIN + 2,
             sizeof(*q->lead_ts_detach.wrappers));
   q->lead_ts_detach.wrappers_cap = HK_QUEUE_LEAD_TS_WRAPPERS_MAX_RETAIN + 2;
   assert(q->lead_ts_detach.wrappers != NULL);
   assert(util_dynarray_ensure_cap(&q->lead_ts_detach.cs_buf,
                                   HK_QUEUE_CS_SCRATCH_MAX_RETAIN + 4096));
   assert(util_dynarray_ensure_cap(&q->sync_resolved,
                                   HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN + 4096));
   assert(util_dynarray_ensure_cap(&q->absorb_mask,
                                   HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN + 4096));
   assert(util_dynarray_ensure_cap(&q->absorb_ts,
                                   HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN + 4096));
   assert(util_dynarray_ensure_cap(&q->qcopy_remap,
                                   HK_QUEUE_SYNC_SCRATCH_MAX_RETAIN + 4096));

   hk_queue_trim_scratch(q);
   assert(q->rpack.slices == NULL && q->rpack.slices_cap == 0);
   assert(q->rpack.slice_cs.capacity == 0 && q->rpack.slice_cs.data == NULL);
   assert(q->rpack.aux_cs.capacity == 0 && q->rpack.aux_cs.data == NULL);
   assert(q->ts_mat.cbs.capacity == 0 && q->ts_mat.cbs.data == NULL);
   assert(q->ts_mat.cs_buf.capacity == 0 && q->ts_mat.cs_buf.data == NULL);
   assert(q->lead_ts_detach.wrappers == NULL &&
          q->lead_ts_detach.wrappers_cap == 0);
   assert(q->lead_ts_detach.cs_buf.capacity == 0 &&
          q->lead_ts_detach.cs_buf.data == NULL);
   assert(q->sync_resolved.capacity == 0 && q->sync_resolved.data == NULL);
   assert(q->absorb_mask.capacity == 0 && q->absorb_mask.data == NULL);
   assert(q->absorb_ts.capacity == 0 && q->absorb_ts.data == NULL);
   assert(q->qcopy_remap.capacity == 0 && q->qcopy_remap.data == NULL);

   free(q);
}

static void
test_effective_submit_flags_storage_wrapped(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_cmd_buffer *prep_cb = calloc(1, sizeof(*prep_cb));
   struct hk_cmd_buffer *vdm_rich_cb = calloc(1, sizeof(*vdm_rich_cb));
   struct hk_cmd_buffer *lead_cb = calloc(1, sizeof(*lead_cb));
   struct hk_cmd_buffer *cdm_atomic_cb = calloc(1, sizeof(*cdm_atomic_cb));
   struct hk_cmd_buffer *qreset_cb = calloc(1, sizeof(*qreset_cb));
   struct hk_cmd_buffer *slice0 = calloc(1, sizeof(*slice0));
   struct hk_cmd_buffer *slice1 = calloc(1, sizeof(*slice1));
   assert(dev && prep_cb && vdm_rich_cb && lead_cb && cdm_atomic_cb &&
          qreset_cb && slice0 && slice1);

   /* Finalized storage-decomp prep CB: pure CDM (VALID | HAS_COMPUTE). */
   struct hk_cs prep_cs = {.type = HK_CS_CDM, .stats = {.cmds = 1}};
   init_cmd(prep_cb, dev);
   list_addtail(&prep_cs.node, &prep_cb->control_streams);
   hk_cmd_buffer_finalize_submit_flags(prep_cb);
   assert(prep_cb->submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_COMPUTE));

   /* Finalized graphics CB with VDM + zclear + cclear + unordered_ts +
    * rt_replay + render_store_drain + sim_sparse_sites (no CDM). */
   struct hk_cclear_pass dummy_cclear = {0};
   struct hk_cs vdm_cs = {
      .type = HK_CS_VDM,
      .drain_render_stores_after = true,
      .stats = {.cmds = 1},
   };
   init_cmd(vdm_rich_cb, dev);
   list_addtail(&vdm_cs.node, &vdm_rich_cb->control_streams);
   vdm_rich_cb->zclear.has_passes = true;
   vdm_rich_cb->cclear.passes = &dummy_cclear;
   vdm_rich_cb->sync.has_unordered_start_ts = true;
   vdm_rich_cb->has_rt_stack_replay = true;
   vdm_rich_cb->sparse_sites.size = sizeof(struct hk_sparse_site);
   vdm_rich_cb->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   hk_cmd_buffer_finalize_submit_flags(vdm_rich_cb);
   const uint32_t expected_rich =
      HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM |
      HK_CMD_SUBMIT_HAS_ZCLEAR | HK_CMD_SUBMIT_HAS_CCLEAR |
      HK_CMD_SUBMIT_HAS_UNORDERED_TS | HK_CMD_SUBMIT_HAS_RT_REPLAY |
      HK_CMD_SUBMIT_HAS_RENDER_STORE_DRAIN | HK_CMD_SUBMIT_HAS_SPARSE_SITES |
      HK_CMD_SUBMIT_HAS_SIM_SPARSE_SITES;
   assert(vdm_rich_cb->submit_flags == expected_rich);
   assert(!(vdm_rich_cb->submit_flags & HK_CMD_SUBMIT_HAS_COMPUTE));

   /* Finalized graphics CB with deferred leading timestamp (mutually exclusive
    * with has_unordered_start_ts on a single CB). */
   struct hk_cs lead_cs = {
      .type = HK_CS_VDM,
      .stats = {.cmds = HK_SYNC_LEAD_TS_DETACH_DRAWS},
      .sync = {.seq = 3, .lead_ts_defer = true},
      .timestamp = {.vtx_end = {.handle = 1}},
   };
   init_cmd(lead_cb, dev);
   list_addtail(&lead_cs.node, &lead_cb->control_streams);
   hk_cmd_buffer_finalize_submit_flags(lead_cb);
   assert(lead_cb->submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM |
           HK_CMD_SUBMIT_HAS_LEAD_TS));

   /* Finalized CDM CB with global atomics. */
   struct hk_cs atomic_cs = {
      .type = HK_CS_CDM,
      .uses_global_atomics = true,
      .stats = {.cmds = 1},
   };
   init_cmd(cdm_atomic_cb, dev);
   list_addtail(&atomic_cs.node, &cdm_atomic_cb->control_streams);
   hk_cmd_buffer_finalize_submit_flags(cdm_atomic_cb);
   assert(cdm_atomic_cb->submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_COMPUTE |
           HK_CMD_SUBMIT_HAS_CDM_ATOMICS));

   /* Finalized pure timestamp query reset CB. */
   uint64_t qpool_mem[4] = {0};
   struct agx_bo qpool_bo = {
      ._map = qpool_mem,
      .size = sizeof(qpool_mem),
   };
   struct hk_query_pool qpool = {
      .vk = {.query_type = VK_QUERY_TYPE_TIMESTAMP, .query_count = 4},
      .bo = &qpool_bo,
      .bo_map = qpool_mem,
      .handle = 1,
      .query_start = 0,
      .query_stride = sizeof(uint64_t),
   };
   struct hk_ts_query_reset qreset = {
      .pool = &qpool,
      .first_query = 0,
      .query_count = 1,
   };
   struct hk_cs qreset_cs = {
      .type = HK_CS_CDM,
      .sync = {.kind = HK_SYNC_QRESET},
      .query_access = true,
      .stats = {.cmds = 1, .query_reset_dispatches = 1},
      .ts_qresets = {.data = &qreset, .size = sizeof(qreset)},
   };
   init_cmd(qreset_cb, dev);
   list_addtail(&qreset_cs.node, &qreset_cb->control_streams);
   hk_cmd_buffer_finalize_submit_flags(qreset_cb);
   assert(qreset_cb->submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_COMPUTE |
           HK_CMD_SUBMIT_HAS_PURE_TS_QRESET));

   /* Unwrapped submissions return orig_submit_flags verbatim, including
    * HAS_PURE_TS_QRESET when present. */
   struct vk_command_buffer *unwrapped_list[1] = {&qreset_cb->vk};
   struct vk_queue_submit unwrapped_sub = {
      .command_buffer_count = 1,
      .command_buffers = unwrapped_list,
   };
   assert(hk_effective_submit_flags(false, &unwrapped_sub,
                                    qreset_cb->submit_flags) ==
          qreset_cb->submit_flags);

   /* Positive: finalized pre-prep storage-wrapped submit preserves every
    * original classification bit (including VDM, zclear, cclear, unordered TS,
    * lead TS, RT replay, render-store drain, sim sparse sites) and adds
    * HAS_COMPUTE from the spliced decompress CDM CB. */
   struct vk_command_buffer *wrapped_rich_list[3] = {
      &prep_cb->vk, &vdm_rich_cb->vk, &lead_cb->vk};
   struct vk_queue_submit wrapped_rich_sub = {
      .command_buffer_count = 3,
      .command_buffers = wrapped_rich_list,
   };
   uint32_t eff = hk_effective_submit_flags(
      true, &wrapped_rich_sub, expected_rich | HK_CMD_SUBMIT_HAS_LEAD_TS);
   assert(eff == (expected_rich | HK_CMD_SUBMIT_HAS_LEAD_TS |
                  HK_CMD_SUBMIT_HAS_COMPUTE));
   assert(!(eff & HK_CMD_SUBMIT_HAS_PURE_TS_QRESET));

   /* Positive: CDM atomics survive storage wrapping too. */
   struct vk_command_buffer *wrapped_atomic_list[2] = {&prep_cb->vk,
                                                       &cdm_atomic_cb->vk};
   struct vk_queue_submit wrapped_atomic_sub = {
      .command_buffer_count = 2,
      .command_buffers = wrapped_atomic_list,
   };
   eff = hk_effective_submit_flags(true, &wrapped_atomic_sub,
                                   cdm_atomic_cb->submit_flags);
   assert(eff == (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_COMPUTE |
                  HK_CMD_SUBMIT_HAS_CDM_ATOMICS));

   /* Negative: storage-wrapped submit containing a pure TS qreset CB (either
    * before or after the spliced decompress CDM CB) MUST NOT retain
    * HAS_PURE_TS_QRESET. */
   struct vk_command_buffer *wrapped_qr_pre[2] = {&prep_cb->vk, &qreset_cb->vk};
   struct vk_queue_submit sub_qr_pre = {
      .command_buffer_count = 2,
      .command_buffers = wrapped_qr_pre,
   };
   eff = hk_effective_submit_flags(true, &sub_qr_pre, qreset_cb->submit_flags);
   assert(eff == (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_COMPUTE));
   assert(!(eff & HK_CMD_SUBMIT_HAS_PURE_TS_QRESET));

   struct vk_command_buffer *wrapped_qr_post[2] = {&qreset_cb->vk,
                                                   &prep_cb->vk};
   struct vk_queue_submit sub_qr_post = {
      .command_buffer_count = 2,
      .command_buffers = wrapped_qr_post,
   };
   eff = hk_effective_submit_flags(true, &sub_qr_post, qreset_cb->submit_flags);
   assert(eff == (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_COMPUTE));
   assert(!(eff & HK_CMD_SUBMIT_HAS_PURE_TS_QRESET));

   /* Negative: intra-CB sliced (unfinalized, submit_flags == 0) wrapped submit
    * leaves FLAGS_VALID clear, conservatively enables all slow-path flags
    * (unordered TS, zclear, cclear, VDM, compute, etc.), and still keeps
    * HAS_PURE_TS_QRESET cleared so slices are never host-elided. */
   init_cmd(slice0, dev);
   init_cmd(slice1, dev);
   struct vk_command_buffer *sliced_list[3] = {&slice0->vk, &prep_cb->vk,
                                               &slice1->vk};
   struct vk_queue_submit sliced_sub = {
      .command_buffer_count = 3,
      .command_buffers = sliced_list,
   };
   eff = hk_effective_submit_flags(true, &sliced_sub, expected_rich);
   assert(!(eff & HK_CMD_SUBMIT_FLAGS_VALID));
   assert(eff ==
          (HK_CMD_SUBMIT_ALL_SLOW_MASK & ~HK_CMD_SUBMIT_HAS_PURE_TS_QRESET));
   assert(!(eff & HK_CMD_SUBMIT_HAS_PURE_TS_QRESET));

   free(slice1);
   free(slice0);
   free(qreset_cb);
   free(cdm_atomic_cb);
   free(lead_cb);
   free(vdm_rich_cb);
   free(prep_cb);
   free(dev);
}

static void
test_render_pack_runs_unfinalized_drain_fallback(void)
{
   struct hk_device *dev = calloc(1, sizeof(*dev));
   struct hk_queue *queue = calloc(1, sizeof(*queue));
   struct hk_cmd_buffer *cb0 = calloc(1, sizeof(*cb0));
   struct hk_cmd_buffer *cb1 = calloc(1, sizeof(*cb1));
   assert(dev && queue && cb0 && cb1);

   dev->dev.chip = AGX_CHIP_G17S;

   /* cb0 is a finalized VDM CB without drain_render_stores_after. */
   struct hk_cs cs0 = {.type = HK_CS_VDM, .stats = {.cmds = 1}};
   init_cmd(cb0, dev);
   list_addtail(&cs0.node, &cb0->control_streams);
   hk_cmd_buffer_finalize_submit_flags(cb0);
   assert(cb0->submit_flags ==
          (HK_CMD_SUBMIT_FLAGS_VALID | HK_CMD_SUBMIT_HAS_VDM));

   /* cb1 is unfinalized (FLAGS_VALID clear, e.g. an intra-CB slice or
    * synthetic CB) and carries a stream with drain_render_stores_after. */
   struct hk_cs cs1 = {
      .type = HK_CS_VDM,
      .drain_render_stores_after = true,
      .stats = {.cmds = 1},
   };
   init_cmd(cb1, dev);
   list_addtail(&cs1.node, &cb1->control_streams);
   assert(!(cb1->submit_flags & HK_CMD_SUBMIT_FLAGS_VALID));

   struct vk_command_buffer *cbs[2] = {&cb0->vk, &cb1->vk};
   struct vk_queue_submit sub = {
      .command_buffer_count = 2,
      .command_buffers = cbs,
   };
   struct vk_queue_submit eff = {0};

   /* Negative: unfinalized cb1's drain_render_stores_after must be detected by
    * the !FLAGS_VALID fallback, disabling render-pack before allocating
    * packing scratch. */
   assert(!hk_render_pack_runs(dev, queue, &sub, &eff));
   assert(queue->rpack.targets.data == NULL);
   assert(queue->rpack.runs.data == NULL);

   /* Negative + tail write-back: even when unfinalized drain disables packing,
    * a stale render_pack.linked tail on cb0 must still be restored to 0. */
   uint8_t term_buf[64] = {0};
   cb0->render_pack.terminate = term_buf;
   assert(hk_render_pack_write_tail(dev->dev.chip, &cb0->render_pack,
                                    UINT64_C(0x100000)));
   assert(cb0->render_pack.linked == UINT64_C(0x100000));
   assert(!hk_render_pack_runs(dev, queue, &sub, &eff));
   assert(queue->rpack.targets.data == NULL);
   assert(queue->rpack.runs.data == NULL);
   assert(cb0->render_pack.linked == 0);

   /* Positive control: once cs1.drain_render_stores_after is cleared on the
    * same unfinalized CB, render-pack is enabled and allocates packing
    * scratch, proving only the !FLAGS_VALID drain fallback suppressed it. */
   cs1.drain_render_stores_after = false;
   (void)hk_render_pack_runs(dev, queue, &sub, &eff);
   assert(queue->rpack.targets.data != NULL);
   assert(queue->rpack.runs.data != NULL);

   util_dynarray_fini(&queue->rpack.targets);
   util_dynarray_fini(&queue->rpack.runs);
   util_dynarray_fini(&queue->rpack.table_rebases);
   free(cb1);
   free(cb0);
   free(queue);
   free(dev);
}

int
main(void)
{
   test_submit_flags();
   test_effective_submit_flags_storage_wrapped();
   test_render_pack_runs_unfinalized_drain_fallback();
   test_wait_dedup_equivalence();
   test_recent_conflict_bloom_parity();
   test_queue_trim_scratch();
   puts("hk_submit_fastpath: ok");
   return 0;
}
