/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_query_pool.h"
#include "hk_query_oq.h"
#include "hk_frame_anatomy.h"

#include <errno.h>
#include <poll.h>
#include <unistd.h>
#include <xf86drm.h>
#include <sys/eventfd.h>

#include "agx_compile.h"
#include "agx_pack.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_queue.h"
#include "hk_pipeline_statistics_core.h"
#include "hk_queue.h"
#include "hk_shader.h"
#include "hk_acceleration_structure.h"
#include "hk_video.h"

#include "libagx_dgc.h"
#include "libagx_shaders.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_enum_to_str.h"

#include "aurora/lib/agx_bo.h"
#include "aurora/libagx/libagx.h"
#include "aurora/libagx/query.h"
#include "aurora/libagx/gen1_as.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#include "drm-uapi/asahi_drm.h"
#include "c11/threads.h"
#include "util/os_time.h"
#include "util/u_dynarray.h"
#include "vulkan/vulkan_core.h"

struct hk_query_report {
   uint64_t value;
};
static_assert(sizeof(struct hk_query_report) == sizeof(uint64_t),
              "CPU result ABI requires contiguous u64 reports");

static inline bool
hk_has_available(const struct hk_query_pool *pool)
{
   return pool->vk.query_type != VK_QUERY_TYPE_TIMESTAMP;
}

static inline bool
hk_is_acceleration_structure_query(VkQueryType type)
{
   return type == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR ||
          type == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR ||
          type == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR ||
          type == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR;
}

static inline void *
hk_query_pool_map(const struct hk_query_pool *pool)
{
   if (likely(pool->bo_map))
      return pool->bo_map;
   if (pool->host_storage)
      return pool->host_storage;
   return pool->bo ? agx_bo_map(pool->bo) : NULL;
}

static uint16_t *
hk_pool_oq_index_ptr(const struct hk_query_pool *pool)
{
   /* A pool whose BO allocation failed (every BO creation fails once the VM
    * is lost) reaches here from hk_CreateQueryPool's error path. */
   void *map = hk_query_pool_map(pool);
   return map ? (uint16_t *)((char *)map + pool->query_start) : NULL;
}

static inline bool
hk_query_type_supported(VkQueryType type)
{
   switch (type) {
   case VK_QUERY_TYPE_OCCLUSION:
   case VK_QUERY_TYPE_TIMESTAMP:
   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT:
   case VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT:
   case VK_QUERY_TYPE_PIPELINE_STATISTICS:
   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
   case VK_QUERY_TYPE_RESULT_STATUS_ONLY_KHR:
   case VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR:
      return true;
   default:
      return hk_is_acceleration_structure_query(type);
   }
}

static inline bool
hk_query_range_valid(const struct hk_query_pool *pool, uint32_t first,
                     uint32_t count)
{
   return first <= pool->vk.query_count &&
          count <= pool->vk.query_count - first;
}

static uint32_t
hk_reports_per_query(struct hk_query_pool *pool)
{
   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION:
   case VK_QUERY_TYPE_TIMESTAMP:
   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT:
   case VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR:
      return 1;
   case VK_QUERY_TYPE_PIPELINE_STATISTICS:
      return util_bitcount(pool->vk.pipeline_statistics);
   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
      // Primitives succeeded and primitives needed
      return 2;
   case VK_QUERY_TYPE_RESULT_STATUS_ONLY_KHR:
   case VK_QUERY_TYPE_VIDEO_ENCODE_FEEDBACK_KHR:
      return hk_video_query_slot_count(pool);
   default:
      return 0;
   }
}

static uint64_t
hk_query_available_size(const struct hk_query_pool *pool)
{
   return sizeof(uint32_t) << pool->avail_shift;
}

static uint64_t
hk_query_available_offset(struct hk_query_pool *pool, uint32_t query)
{
   assert(hk_has_available(pool));
   assert(query < pool->vk.query_count);
   return (uint64_t)query * hk_query_available_size(pool);
}

static uint64_t
hk_query_available_addr(struct hk_query_pool *pool, uint32_t query)
{
   return pool->bo->va->addr + hk_query_available_offset(pool, query);
}

/* The availability slot of a query, nonzero once available. A 64-bit slot
 * holds 1 when a queued store made the query available and a retirement
 * timestamp when the kernel did (hk_cmd_end_query_stamped()). */
static uint64_t
hk_query_available_value(struct hk_query_pool *pool, uint32_t query)
{
   void *slot = (char *)hk_query_pool_map(pool) +
                hk_query_available_offset(pool, query);
   if (pool->avail_shift)
      return p_atomic_read((uint64_t *)slot);
   return p_atomic_read((uint32_t *)slot);
}

static void
hk_query_set_available_host(struct hk_query_pool *pool, uint32_t query,
                            bool available)
{
   void *slot = (char *)hk_query_pool_map(pool) +
                hk_query_available_offset(pool, query);
   if (pool->avail_shift)
      *(uint64_t *)slot = available;
   else
      *(uint32_t *)slot = available;
}

static uint64_t
hk_query_offset(struct hk_query_pool *pool, uint32_t query)
{
   assert(query < pool->vk.query_count);
   return pool->query_start + query * pool->query_stride;
}

static uint64_t
hk_query_report_addr(struct hk_device *dev, struct hk_query_pool *pool,
                     uint32_t query)
{
   if (pool->oq_queries) {
      uint16_t *oq_index = hk_pool_oq_index_ptr(pool);
      return dev->occlusion_queries.bo->va->addr +
             (oq_index[query] * sizeof(uint64_t));
   } else {
      return pool->bo->va->addr + hk_query_offset(pool, query);
   }
}

static struct hk_query_report *
hk_query_report_map(struct hk_device *dev, struct hk_query_pool *pool,
                    uint32_t query)
{
   if (pool->oq_queries) {
      if (!dev->occlusion_queries.bo)
         return NULL;
      uint64_t *queries = (uint64_t *)agx_bo_map(dev->occlusion_queries.bo);
      uint16_t *oq_index = hk_pool_oq_index_ptr(pool);

      if (!queries || !oq_index || oq_index[query] == LIBAGX_QUERY_INDEX_UNUSED)
         return NULL;

      return (struct hk_query_report *)&queries[oq_index[query]];
   } else {
      char *map = hk_query_pool_map(pool);
      return map ? (void *)(map + hk_query_offset(pool, query)) : NULL;
   }
}

static bool
hk_as_property_kind(VkQueryType queryType, uint32_t *kind_out)
{
   switch (queryType) {
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR:
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR:
      *kind_out = 0;
      return true;
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR:
      *kind_out = 1;
      return true;
   case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR:
      *kind_out = 2;
      return true;
   default:
      return false;
   }
}

/* Explicit weak tail for pure-buffer precompiled query helpers when the
 * caller (or stream close) supplies the visibility flush explicitly. */
static inline enum agx_barrier
hk_query_explicit_barrier(const struct hk_device *dev)
{
   return hk_cdm_flush_recorded(dev) && !HK_PERF(dev, FULLCDMBARRIER)
             ? AGX_BARRIER_NONE
             : AGX_BARRIER_ALL;
}

/* Flush a standalone or closing query stream with memory/wide-visibility scope
 * only where aliasing, visible-completion, or G15 cross-engine visibility
 * requires it, keeping single-die AGX3B/C device-scoped otherwise. */
static inline void
hk_query_flush_stream(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!cs)
      return;
   const bool need_mem = hk_cmd_alias_scope(cmd) ||
                         hk_cdm_visible_completion(dev) ||
                         agx_chip_indirect_geometry_flush(dev->dev.chip) ||
                         cs->has_unflushed_sparse_xfer_dst;
   if (hk_cdm_visibility_flush_needed(dev, cs, need_mem)) {
      hk_cdm_ensure_flush_space(cmd, cs);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
      hk_cdm_visibility_flush(dev, cs, need_mem);
   }
   if (!need_mem && cs->current != cs->memory_flush_end)
      hk_cdm_note_alias_site(cmd, cs);
}

/* Publish @count 32-bit availability stores (value = 1) after an explicit
 * hk_cdm_publish_flush() without emitting per-store flushes or poisoning
 * cdm_stream_has_images. */
static void
hk_query_publish_avail_addrs(struct hk_cmd_buffer *cmd, const uint64_t *addrs,
                             uint32_t count)
{
   if (!count)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const enum agx_barrier barrier = hk_query_explicit_barrier(dev);
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;

   if (count == 1) {
      libagx_write_u32(cmd, agx_1d(1), barrier, addrs[0], 1);
   } else {
      struct libagx_imm_write stack_writes[64];
      struct libagx_imm_write *writes =
         count <= ARRAY_SIZE(stack_writes)
            ? stack_writes
            : malloc(count * sizeof(*writes));
      if (!writes) {
         cmd->state.xfer_global_store_recording = was_global_store;
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      for (uint32_t i = 0; i < count; ++i) {
         writes[i] = (struct libagx_imm_write){
            .address = addrs[i],
            .value = 1,
            .kind = LIBAGX_IMM_WRITE_STORE,
         };
      }
      const uint64_t params =
         hk_pool_upload(cmd, writes, count * sizeof(*writes), 16);
      if (writes != stack_writes)
         free(writes);
      if (!vk_command_buffer_has_error(&cmd->vk))
         libagx_write_u32s(cmd, agx_1d(count), barrier, params);
   }

   cmd->state.xfer_global_store_recording = was_global_store;
   if (!vk_command_buffer_has_error(&cmd->vk) && cmd->current_cs.cs &&
       cmd->current_cs.cs->current == cmd->current_cs.cs->weak_barrier_end) {
      cmd->current_cs.cs->has_unflushed_xfer_write = true;
      cmd->current_cs.cs->has_unflushed_xfer_buffer_only = false;
   }
}

void
hk_cmd_write_as_properties_batch(
   struct hk_cmd_buffer *cmd, const struct hk_as_pending_prop_write *writes,
   uint32_t count)
{
   if (!count)
      return;

   VkCommandBuffer commandBuffer = hk_cmd_buffer_to_handle(cmd);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool soft_as = !dev->g17p_native_as && !dev->m5_native_as &&
                        dev->vk.as_build_ops != NULL;
   hk_cmd_split_compute_before_query_access(cmd, writes[0].pool->handle);
   struct hk_cs *cs = hk_query_command_cs(cmd);
   if (!cs)
      return;

   if (soft_as) {
      for (uint32_t i = 0; i < count; ++i) {
         const struct hk_as_pending_prop_write *w = &writes[i];
         VK_FROM_HANDLE(vk_acceleration_structure, as, w->as);
         hk_soft_as_write_property(commandBuffer, as, w->query_type,
                                   hk_query_report_addr(dev, w->pool, w->query));
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
      }
   } else {
      /* Each launch only reads its structure and writes one report, and no
       * report is written twice without a reset in between: let them overlap
       * across every GPU generation. Emit the single pre-batch visibility flush
       * lazily right before the first launch so OOM in metadata/vertex-table
       * setup stops before touching the control stream. */
      const bool need_mem = hk_cmd_alias_scope(cmd);
      bool pre_flushed = false;
      const enum agx_barrier barrier =
         hk_cdm_flush_recorded(dev) && !HK_PERF(dev, FULLCDMBARRIER)
            ? AGX_BARRIER_OVERLAP
            : AGX_BARRIER_ALL;
      const bool was_global_store = cmd->state.xfer_global_store_recording;
      cmd->state.xfer_global_store_recording = true;
      for (uint32_t i = 0; i < count; ++i) {
         const struct hk_as_pending_prop_write *w = &writes[i];
         VK_FROM_HANDLE(vk_acceleration_structure, as, w->as);
         if (dev->g17p_native_as) {
            uint64_t metadata = hk_gen1_as_metadata_addr(cmd, as);
            if (!metadata) {
               cmd->state.xfer_global_store_recording = was_global_store;
               return;
            }
            if (!pre_flushed) {
               hk_cdm_ensure_flush_space(cmd, cs);
               if (vk_command_buffer_has_error(&cmd->vk)) {
                  cmd->state.xfer_global_store_recording = was_global_store;
                  return;
               }
               hk_cdm_visibility_flush(dev, cs, need_mem);
               if (!need_mem)
                  hk_cdm_note_alias_site(cmd, cs);
               cs->overlap_precomp_end = NULL;
               pre_flushed = true;
            }
            libagx_gen1_as_property(
               cmd, agx_1d(1), barrier,
               vk_acceleration_structure_get_va(as), metadata,
               hk_query_report_addr(dev, w->pool, w->query),
               w->query_type ==
                     VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR
                  ? 0
               : w->query_type ==
                     VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR
                  ? 1
               : w->query_type ==
                     VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR
                  ? 2
                  : 3,
               0, as->size);
         } else {
            uint32_t kind = 0;
            hk_as_property_kind(w->query_type, &kind);
            if (!pre_flushed) {
               hk_cdm_ensure_flush_space(cmd, cs);
               if (vk_command_buffer_has_error(&cmd->vk)) {
                  cmd->state.xfer_global_store_recording = was_global_store;
                  return;
               }
               hk_cdm_visibility_flush(dev, cs, need_mem);
               if (!need_mem)
                  hk_cdm_note_alias_site(cmd, cs);
               cs->overlap_precomp_end = NULL;
               pre_flushed = true;
            }
            libagx_agx3_as_property(
               cmd, agx_1d(1), barrier,
               ALIGN_POT(vk_acceleration_structure_get_va(as), UINT64_C(1024)),
               hk_query_report_addr(dev, w->pool, w->query), kind);
         }
         if (vk_command_buffer_has_error(&cmd->vk)) {
            cmd->state.xfer_global_store_recording = was_global_store;
            return;
         }
      }
      cmd->state.xfer_global_store_recording = was_global_store;
   }

   cs = hk_cmd_buffer_get_cs(cmd, true);
   if (!cs)
      return;
   hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
   hk_cdm_publish_flush(dev, cs);

   /* Acceleration-structure property pools have no kernel timestamp binding
    * (pool->handle), so publishing availability touches nothing the kernel
    * publishes. Coalesce contiguous 32-bit availability slots into one meta
    * fill per run where supported, and otherwise pack all remaining
    * availability stores into a single libagx_write_u32[s] launch behind the
    * one publish flush above. */
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   uint32_t i = 0;
   while (i < count) {
      struct hk_query_pool *pool = writes[i].pool;
      uint32_t first = writes[i].query;
      if (hk_query_reset_publish_meta_fill(dev->dev.chip, pool->avail_shift)) {
         uint32_t run = 1;
         while (i + run < count && writes[i + run].pool == pool &&
                writes[i + run].query == first + run)
            run++;
         cmd->state.xfer_global_store_recording = true;
         hk_g17p_meta_fill_addr(cmd, &cmd->current_cs.cs,
                                hk_query_available_addr(pool, first),
                                (uint64_t)run * sizeof(uint32_t), 1);
         cmd->state.xfer_global_store_recording = was_global_store;
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
         i += run;
         continue;
      }

      uint32_t run = 1;
      while (i + run < count &&
             !hk_query_reset_publish_meta_fill(dev->dev.chip,
                                               writes[i + run].pool->avail_shift))
         run++;

      uint64_t stack_addrs[64];
      uint64_t *addrs =
         run <= ARRAY_SIZE(stack_addrs) ? stack_addrs : malloc(run * sizeof(*addrs));
      if (!addrs) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      for (uint32_t j = 0; j < run; ++j) {
         addrs[j] =
            hk_query_available_addr(writes[i + j].pool, writes[i + j].query);
      }
      hk_query_publish_avail_addrs(cmd, addrs, run);
      if (addrs != stack_addrs)
         free(addrs);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
      i += run;
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdWriteAccelerationStructuresPropertiesKHR(
   VkCommandBuffer commandBuffer, uint32_t accelerationStructureCount,
   const VkAccelerationStructureKHR *pAccelerationStructures,
   VkQueryType queryType, VkQueryPool queryPool, uint32_t firstQuery)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   uint32_t kind;
   if (!hk_as_property_kind(queryType, &kind)) {
      hk_copy_pending_drain(cmd);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   const bool soft_as = !dev->g17p_native_as && !dev->m5_native_as &&
                        dev->vk.as_build_ops != NULL;
   if ((!dev->g17p_native_as && !dev->m5_native_as && !soft_as) ||
       pool->vk.query_type != queryType ||
       firstQuery > pool->vk.query_count ||
       accelerationStructureCount > pool->vk.query_count - firstQuery) {
      hk_copy_pending_drain(cmd);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (!accelerationStructureCount)
      return;

   if (unlikely(cmd->as_build_pending.infos.size) && !soft_as) {
      hk_copy_pending_drain_buffers(cmd);
      hk_tiled_upload_pending_drain(cmd);
      if (hk_as_build_pending_try_queue_prop_writes(
             cmd, accelerationStructureCount, pAccelerationStructures,
             queryType, pool, firstQuery))
         return;
   }

   hk_copy_pending_drain(cmd);

   struct hk_as_pending_prop_write stack_writes[64];
   struct hk_as_pending_prop_write *writes =
      accelerationStructureCount <= ARRAY_SIZE(stack_writes)
         ? stack_writes
         : malloc(accelerationStructureCount * sizeof(*writes));
   if (!writes) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   for (uint32_t i = 0; i < accelerationStructureCount; ++i) {
      writes[i] = (struct hk_as_pending_prop_write){
         .as = pAccelerationStructures[i],
         .query_type = queryType,
         .pool = pool,
         .query = firstQuery + i,
      };
   }
   hk_cmd_write_as_properties_batch(cmd, writes, accelerationStructureCount);
   if (writes != stack_writes)
      free(writes);
}

static void
hk_note_dispatched_imm_write_queries(struct hk_cs *cs)
{
   if (cs->imm_write_query_untracked) {
      cs->query_access_untracked = true;
      cs->imm_write_query_untracked = false;
   }
   util_dynarray_foreach(&cs->imm_write_query_ranges,
                         struct hk_query_access_range, r) {
      hk_cs_note_query_range(cs, r->handle, r->start_B, r->end_B - r->start_B);
   }
   util_dynarray_clear(&cs->imm_write_query_ranges);
}

void
hk_finish_dispatched_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                                struct hk_cs *dst,
                                struct util_dynarray *writes)
{
   if (dst != cs) {
      if (dst->sync.heap_reset_only)
         hk_sync_promote_heap_reset(cmd, dst);
      hk_sync_inherit_stream(cmd, dst, cs);
      if (cmd->sync.in_pass_marker_cs == cs)
         cmd->sync.in_pass_marker_cs = dst;
      if (cs->imm_write_query_untracked) {
         dst->imm_write_query_untracked = true;
         cs->imm_write_query_untracked = false;
      }
      if (cs->imm_write_query_ranges.size) {
         if (!dst->imm_write_query_ranges.data)
            dst->imm_write_query_ranges = UTIL_DYNARRAY_INIT;
         util_dynarray_append_dynarray(&dst->imm_write_query_ranges,
                                       &cs->imm_write_query_ranges);
         util_dynarray_clear(&cs->imm_write_query_ranges);
      }
      if (cs->qcopy_dst_write_untracked)
         dst->qcopy_dst_write_untracked = true;
      if (cs->qcopy_dst_writes.size && !dst->qcopy_dst_write_untracked) {
         util_dynarray_foreach(&cs->qcopy_dst_writes,
                               struct hk_qcopy_dst_write, w) {
            hk_cs_note_qcopy_dst_write(dst, w->lo, w->hi - w->lo);
         }
      }
   }
   util_dynarray_foreach(writes, struct libagx_imm_write, write) {
      if (write->kind == LIBAGX_IMM_WRITE_HEAP_RESET) {
         hk_drm_attachment_set_add(&dst->compute_attachments, write->address,
                                   sizeof(struct poly_heap));
         hk_drm_attachment_set_add(&dst->compute_attachments,
                                   write->address + write->value,
                                   sizeof(uint32_t));
      } else {
         hk_drm_attachment_set_add(&dst->compute_attachments, write->address,
                                   sizeof(write->value));
      }
   }
   hk_note_dispatched_imm_write_queries(dst);
}

void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   /* As soon as we mark a query available, it needs to be available system
    * wide, otherwise a CPU-side get result can query. As such, we cache flush
    * before and then let coherency works its magic. Without this barrier, we
    * get flakes in
    *
    * dEQP-VK.query_pool.occlusion_query.get_results_conservative_size_64_wait_query_without_availability_draw_triangles_discard
    *
    * Non-query immediate data writes (buffer markers and coalesced 4B buffer
    * updates) do not set imm_writes_need_flush and avoid the redundant flush.
    */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (unlikely(cs->pending_indirect.size))
      hk_flush_pending_indirect(cmd, cs);
   /* Detach the queued writes before emitting so recursive lookups or error
    * paths cannot re-enter or double-drain this stream. */
   struct util_dynarray writes = cs->imm_writes;
   cs->imm_writes = UTIL_DYNARRAY_INIT;
   const bool need_flush = cs->imm_writes_need_flush;
   const bool ordered = cs->imm_writes_ordered;
   const bool sparse_dst = cs->imm_writes_sparse_dst;
   cs->imm_writes_need_flush = false;
   cs->imm_writes_ordered = false;
   cs->imm_writes_sparse_dst = false;

   if (cs->sync.heap_reset_only) {
      bool heap_only = !need_flush;
      util_dynarray_foreach(&writes, struct libagx_imm_write, w) {
         if (w->kind != LIBAGX_IMM_WRITE_HEAP_RESET) {
            heap_only = false;
            break;
         }
      }
      if (!heap_only)
         hk_sync_promote_heap_reset(cmd, cs);
   }

   if (need_flush)
      hk_cdm_publish_flush(dev, cs);

   perf_debug(cmd, "Queued writes");

   uint32_t count =
      util_dynarray_num_elements(&writes, struct libagx_imm_write);
   assert(count > 0);

   uint64_t params = hk_pool_upload(cmd, writes.data, writes.size, 16);
   if (vk_command_buffer_has_error(&cmd->vk)) {
      util_dynarray_fini(&writes);
      return;
   }

   /* Hold deferred clears across the precompiled dispatch so the stream getter
    * cannot flush a render clear and recursively finalize/destroy `cs`. Also
    * clear imm_write_recording so the helper dispatch acquires its stream as
    * normal compute work. */
   const bool saved_hold = cmd->state.deferred_clear_hold;
   const bool saved_imm_rec = cmd->state.imm_write_recording;
   cmd->state.deferred_clear_hold = true;
   cmd->state.imm_write_recording = false;

   /* A deferred stream (hk_query_oq.c) is judged at the end of the command
    * buffer, when it is no longer current: a post-graphics dispatch would
    * open a new stream after every later command, a query copy or reset
    * included. Write into the stream itself, as native AGX3 and general CS
    * immediate writes do. */
   const bool pin = agx_chip_native_agx3(dev->dev.chip) ||
                    cs != cmd->current_cs.post_gfx;
   /* A batch of heap resets writes the driver's heaps only. Any other write
    * may be to application memory: besides where it was recorded, it counts
    * as a write of anything here, where it is emitted
    * (struct hk_zclear_state). */
   bool heaps_only = true;
   util_dynarray_foreach(&writes, struct libagx_imm_write, w)
      heaps_only &= w->kind == LIBAGX_IMM_WRITE_HEAP_RESET;
   if (heaps_only)
      hk_zclear_internal_begin(cmd);
   const enum agx_barrier base_barrier = hk_query_explicit_barrier(dev);
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   const bool was_sparse_dst = cmd->state.sparse_xfer_dst_recording;
   cmd->state.xfer_global_store_recording = true;
   cmd->state.sparse_xfer_dst_recording = sparse_dst;
   if (pin) {
      /* End-of-stream writes belong to this exact stream. Pin it while the
       * common helper obtains its CDM stream so writes stay ordered in place. */
      struct hk_cs *saved = cmd->current_cs.cs;
      bool pinned = cmd->sync.pin_cs;
      cmd->current_cs.cs = cs;
      cmd->sync.pin_cs = true;
      if (ordered && count > 1) {
         libagx_write_u32s_ordered(cmd, agx_1d(1), base_barrier, params, count);
      } else {
         libagx_write_u32s(cmd, agx_1d(count), base_barrier, params);
      }
      cmd->state.xfer_global_store_recording = was_global_store;
      cmd->state.sparse_xfer_dst_recording = was_sparse_dst;
      if (heaps_only)
         hk_zclear_internal_end(cmd);
      struct hk_cs *dst = cmd->current_cs.cs ? cmd->current_cs.cs : cs;
      if (!vk_command_buffer_has_error(&cmd->vk)) {
         if (sparse_dst && dst && dst->current != dst->memory_flush_end)
            dst->has_unflushed_sparse_xfer_dst = true;
         if (heaps_only && !need_flush) {
            const bool need_mem =
               hk_cdm_visible_completion(dev) ||
               agx_chip_indirect_geometry_flush(dev->dev.chip);
            if (hk_cdm_visibility_flush_needed(dev, dst, need_mem)) {
               hk_cdm_ensure_flush_space(cmd, dst);
               if (!vk_command_buffer_has_error(&cmd->vk))
                  hk_cdm_visibility_flush(dev, dst, need_mem);
            }
         } else if (need_flush) {
            hk_query_flush_stream(cmd, dst);
         } else if (dst &&
                    (dst->current == dst->weak_barrier_end ||
                     (sparse_dst && dst->current != dst->memory_flush_end))) {
            dst->has_unflushed_xfer_write = true;
            dst->has_unflushed_xfer_buffer_only = false;
         }
      }
      cmd->current_cs.cs = (saved == cs) ? dst : saved;
      if (dst != cs && cmd->current_cs.post_gfx == cs)
         cmd->current_cs.post_gfx = dst;
      cmd->sync.pin_cs = pinned;
      cmd->state.imm_write_recording = saved_imm_rec;
      cmd->state.deferred_clear_hold = saved_hold;

      if (!vk_command_buffer_has_error(&cmd->vk))
         hk_finish_dispatched_imm_writes(cmd, cs, dst, &writes);
      util_dynarray_fini(&writes);
      return;
   }

   /* Preserve pure heap-reset classification while the helper reacquires
    * post_gfx to emit this stream's own ring-heap-slot reset write. Any
    * non-heap write or cache flush already promoted cs above. */
   const bool saved_heap_rec = cmd->sync.heap_reset_recording;
   cmd->sync.heap_reset_recording = cs->sync.heap_reset_only;
   if (ordered && count > 1) {
      libagx_write_u32s_ordered(cmd, agx_1d(1), base_barrier | AGX_POSTGFX,
                                params, count);
   } else {
      libagx_write_u32s(cmd, agx_1d(count), base_barrier | AGX_POSTGFX, params);
   }
   cmd->state.xfer_global_store_recording = was_global_store;
   cmd->state.sparse_xfer_dst_recording = was_sparse_dst;
   if (heaps_only)
      hk_zclear_internal_end(cmd);
   cmd->sync.heap_reset_recording = saved_heap_rec;
   struct hk_cs *dst = cmd->current_cs.post_gfx ? cmd->current_cs.post_gfx : cs;
   if (!vk_command_buffer_has_error(&cmd->vk)) {
      if (sparse_dst && dst && dst->current != dst->memory_flush_end)
         dst->has_unflushed_sparse_xfer_dst = true;
      if (heaps_only && !need_flush) {
         const bool need_mem =
            hk_cdm_visible_completion(dev) ||
            agx_chip_indirect_geometry_flush(dev->dev.chip);
         if (hk_cdm_visibility_flush_needed(dev, dst, need_mem)) {
            hk_cdm_ensure_flush_space(cmd, dst);
            if (!vk_command_buffer_has_error(&cmd->vk))
               hk_cdm_visibility_flush(dev, dst, need_mem);
         }
      } else if (need_flush) {
         hk_query_flush_stream(cmd, dst);
      } else if (dst &&
                 (dst->current == dst->weak_barrier_end ||
                  (sparse_dst && dst->current != dst->memory_flush_end))) {
         dst->has_unflushed_xfer_write = true;
         dst->has_unflushed_xfer_buffer_only = false;
      }
   }
   cmd->state.imm_write_recording = saved_imm_rec;
   cmd->state.deferred_clear_hold = saved_hold;
   if (!vk_command_buffer_has_error(&cmd->vk))
      hk_finish_dispatched_imm_writes(cmd, cs, dst, &writes);
   util_dynarray_fini(&writes);
}

void
hk_record_stamp_copies(struct hk_cmd_buffer *cmd, struct hk_cs *cs,
                       const struct hk_stamp_copy *copies, unsigned count)
{
   assert(cs->type == HK_CS_CDM && count > 0);
   assert(cs == cmd->current_cs.cs);

   perf_debug(cmd, "Timestamp copies");

   struct agx_ptr params =
      hk_pool_alloc(cmd, count * sizeof(struct libagx_timestamp_copy), 16);
   if (!params.cpu) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   struct libagx_timestamp_copy *pairs = params.cpu;
   for (unsigned i = 0; i < count; ++i) {
      /* Only timestamp queries are copied (agx_timestamp_req::event). */
      assert(copies[i].src.addr && !copies[i].src.event && copies[i].dst.addr);
      pairs[i] = (struct libagx_timestamp_copy){
         .dest = copies[i].dst.addr,
         .src = copies[i].src.addr,
      };
   }

   /* One launch, then one explicit flush for all of them. */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   libagx_copy_timestamps(cmd, agx_1d(count), hk_query_explicit_barrier(dev),
                          params.gpu);
   cmd->state.xfer_global_store_recording = was_global_store;
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   /* Both words are query memory the launch accesses. */
   struct hk_cs *launch = cmd->current_cs.cs;
   hk_query_flush_stream(cmd, launch);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;
   for (unsigned i = 0; i < count; ++i) {
      hk_cmd_note_query_range(cmd, launch, copies[i].src.handle,
                              copies[i].src.offset_B, sizeof(uint64_t));
      hk_cmd_note_query_range(cmd, launch, copies[i].dst.handle,
                              copies[i].dst.offset_B, sizeof(uint64_t));
   }
}

/* Free the geometry heap whose descriptor is at heap_addr after this pass,
 * recording in the slot's dev->rodata.heap_overflow word whether an allocation
 * of the pass ran past it (LIBAGX_IMM_WRITE_HEAP_RESET; hk_check_status()
 * handles it). */
void
hk_queue_reset_heap(struct hk_cmd_buffer *cmd, uint64_t heap_addr)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const bool fresh_ring_reset =
      !cmd->current_cs.post_gfx && cmd->sync.pass_heap_slot != 0;
   cmd->sync.heap_reset_recording = fresh_ring_reset;
   /* Writes the driver's own heap. */
   hk_zclear_internal_begin(cmd);
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.post_gfx, true);
   hk_zclear_internal_end(cmd);
   cmd->sync.heap_reset_recording = false;
   if (!cs)
      return;
   if (!fresh_ring_reset && cs->sync.heap_reset_only)
      hk_sync_promote_heap_reset(cmd, cs);

   /* Each slot reports into its own word, so the driver knows which slot
    * overflowed (hk_device_grow_geometry_heap()). */
   assert(heap_addr >= dev->rodata.heap &&
          (heap_addr - dev->rodata.heap) % HK_HEAP_DESC_STRIDE_B == 0);
   const uint64_t slot =
      (heap_addr - dev->rodata.heap) / HK_HEAP_DESC_STRIDE_B;
   assert(slot < HK_HEAP_SLOTS);
   const struct libagx_imm_write imm = {
      .address = heap_addr,
      .value = (uint32_t)(dev->rodata.heap_overflow_addr +
                          slot * sizeof(uint32_t) - heap_addr),
      .kind = LIBAGX_IMM_WRITE_HEAP_RESET,
   };
   if (!cs->imm_writes.data)
      cs->imm_writes = UTIL_DYNARRAY_INIT;
   util_dynarray_append(&cs->imm_writes, imm);
}

void
hk_queue_write(struct hk_cmd_buffer *cmd, uint64_t address, uint32_t value,
               bool after_gfx)
{
   struct hk_cs *cs = hk_cmd_buffer_get_cs_general(
      cmd, after_gfx ? &cmd->current_cs.post_gfx : &cmd->current_cs.cs, true);
   if (!cs)
      return;

   /* TODO: Generalize this mechanism suitably */
   if (after_gfx) {
      struct libagx_imm_write imm = {.address = address, .value = value};

      if (!cs->imm_writes.data) {
         cs->imm_writes = UTIL_DYNARRAY_INIT;
      }

      util_dynarray_append(&cs->imm_writes, imm);
      cs->imm_writes_need_flush = true;
      return;
   }

   /* As soon as we mark a query available, it needs to be available system
    * wide, otherwise a CPU-side get result can query. As such, we cache flush
    * before and then let coherency works its magic. Without this barrier, we
    * get flakes in
    *
    * dEQP-VK.query_pool.occlusion_query.get_results_conservative_size_64_wait_query_without_availability_draw_triangles_discard
    */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   hk_cdm_publish_flush(dev, cs);

   perf_debug(cmd, "Queued write");
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   if (agx_chip_native_agx3(dev->dev.chip)) {
      hk_g17p_meta_fill_addr(cmd, &cmd->current_cs.cs, address,
                             sizeof(value), value);
   } else {
      libagx_write_u32(cmd, agx_1d(1), hk_query_explicit_barrier(dev), address,
                       value);
   }
   cmd->state.xfer_global_store_recording = was_global_store;
   if (!vk_command_buffer_has_error(&cmd->vk) && cmd->current_cs.cs &&
       cmd->current_cs.cs->current == cmd->current_cs.cs->weak_barrier_end) {
      cmd->current_cs.cs->has_unflushed_xfer_write = true;
      cmd->current_cs.cs->has_unflushed_xfer_buffer_only = false;
   }
}

/* Publish @value after the pre-graphics helpers already recorded for the
 * current render, in the same stream. */
static void
hk_queue_write_pre_gfx(struct hk_cmd_buffer *cmd, uint64_t address,
                       uint32_t value)
{
   hk_zclear_internal_begin(cmd);
   struct hk_cs *cs =
      hk_cmd_buffer_get_cs_general(cmd, &cmd->current_cs.pre_gfx, true);
   if (!cs) {
      hk_zclear_internal_end(cmd);
      return;
   }

   /* Make the producers' counters visible before the availability word, as
    * hk_queue_write() does. */
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   hk_cdm_publish_flush(dev, cs);
   const bool was_global_store = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   libagx_write_u32(cmd, agx_1d(1), hk_query_explicit_barrier(dev) | AGX_PREGFX,
                    address, value);
   cmd->state.xfer_global_store_recording = was_global_store;
   hk_zclear_internal_end(cmd);
   if (!vk_command_buffer_has_error(&cmd->vk) && cmd->current_cs.pre_gfx &&
       cmd->current_cs.pre_gfx->current ==
          cmd->current_cs.pre_gfx->weak_barrier_end) {
      cmd->current_cs.pre_gfx->has_unflushed_xfer_write = true;
      cmd->current_cs.pre_gfx->has_unflushed_xfer_buffer_only = false;
   }
}

static void
hk_queue_query_available_write(struct hk_cmd_buffer *cmd,
                               struct hk_query_pool *pool, uint32_t query,
                               uint32_t value, bool after_gfx)
{
   /* A post-graphics availability stream writes only query memory: classify
    * it as HK_SYNC_STAMP so application pipeline barriers do not stall later
    * graphics or compute work behind it, while query commands, timestamps,
    * and events still order after it (hk_sync.h). */
   const uint16_t saved_kind = cmd->sync.kind_override;
   if (after_gfx) {
      /* An open post-graphics stream may be older than a reset of this query,
       * which would then erase the write. End it if anything was recorded
       * after it: the write goes to a new stream, after that work. */
      if (cmd->current_cs.post_gfx &&
          hk_sync_post_gfx_precedes_src(cmd, cmd->current_cs.post_gfx,
                                        HK_SYNC_QUERY_SCOPE))
         hk_cmd_buffer_end_compute_internal(cmd, &cmd->current_cs.post_gfx);
      cmd->sync.kind_override = HK_SYNC_STAMP;
   }
   hk_queue_write(cmd, hk_query_available_addr(pool, query), value, after_gfx);
   cmd->sync.kind_override = saved_kind;
   if (!pool->handle || vk_command_buffer_has_error(&cmd->vk))
      return;

   const uint64_t offset_B = hk_query_available_offset(pool, query);
   const uint64_t size_B = hk_query_available_size(pool);
   if (after_gfx) {
      hk_cmd_note_imm_write_query_range(cmd, cmd->current_cs.post_gfx,
                                        pool->handle, offset_B, size_B);
   } else {
      hk_cmd_note_query_range(cmd, cmd->current_cs.cs, pool->handle, offset_B,
                              size_B);
   }
}

static void
hk_cmd_end_query_stamped(struct hk_cmd_buffer *cmd, struct hk_cs *render,
                         struct hk_query_pool *pool, uint32_t query)
{
   const uint64_t offset_B = hk_query_available_offset(pool, query);

   /* Fast path: stage up to 3 availability writes inline on the active render
    * stream so single-render command buffers never allocate and discard a
    * post_gfx CDM stream and its 64 KiB control-stream root. */
   if (!cmd->current_cs.post_gfx &&
       (!cmd->state.oq_pending_render ||
        cmd->state.oq_pending_render == render) &&
       offset_B <= UINT32_MAX) {
      const struct hk_oq_pending entry = {
         .avail_addr = hk_query_available_addr(pool, query),
         .handle = pool->handle,
         .offset_B = (uint32_t)offset_B,
         .avail_size = (uint8_t)hk_query_available_size(pool),
      };
      if (render->oq_pending_count < ARRAY_SIZE(render->oq_pending)) {
         render->oq_pending[render->oq_pending_count++] = entry;
      } else {
         if (!render->oq_pending_extra.data)
            render->oq_pending_extra = UTIL_DYNARRAY_INIT;
         util_dynarray_append(&render->oq_pending_extra, entry);
      }
      cmd->state.oq_pending_render = render;
      cmd->render_pack.tail_open = false;
      return;
   }

   hk_flush_oq_pending(cmd);

   const uint32_t render_seq = render->sync.seq;
   const bool saved_oq_single = cmd->sync.oq_single_render_post_gfx;
   cmd->sync.oq_single_render_post_gfx = true;
   hk_queue_query_available_write(cmd, pool, query, 1, true);
   cmd->sync.oq_single_render_post_gfx = saved_oq_single;

   struct hk_cs *cs = cmd->current_cs.post_gfx;
   if (!cs || vk_command_buffer_has_error(&cmd->vk))
      return;

   if (offset_B > UINT32_MAX)
      return;

   if (!cs->oq_stamps.data)
      cs->oq_stamps = UTIL_DYNARRAY_INIT;

   const struct hk_oq_stamp stamp = {
      .handle = pool->handle,
      .offset_B = (uint32_t)offset_B,
      .render_seq = render_seq,
   };
   util_dynarray_append(&cs->oq_stamps, stamp);
}

/* Mark the stream that received a query copy or reset (query_access), and
 * record the words it touches in a kernel-bound timestamp buffer so
 * submission can still set DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS when none of
 * them has a host publication pending. Pools without a binding have no such
 * words. */
static void
hk_note_query_access(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                     uint32_t first_index, uint32_t num_queries)
{
   struct hk_cs *cs = cmd->current_cs.cs;
   if (!cs)
      return;

   cs->query_access = true;
   if (!pool->handle || !num_queries || !hk_cmd_tracks_query_ranges(cmd))
      return;

   if (hk_has_available(pool)) {
      hk_cs_note_query_range(
         cs, pool->handle, hk_query_available_offset(pool, first_index),
         (uint64_t)num_queries * hk_query_available_size(pool));
   } else if (pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP) {
      hk_cs_note_query_range(cs, pool->handle,
                             hk_query_offset(pool, first_index),
                             (uint64_t)num_queries * pool->query_stride);
   } else {
      cs->query_access_untracked = true;
   }
}

static VkResult hk_ensure_occlusion_query(struct hk_device *dev,
                                          struct hk_query_pool *pool,
                                          uint32_t query);

/* See hk_graphics_state::occlusion. */
static void
hk_oq_end_segment(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   if (!gfx->occlusion.in_segment)
      return;

   for (unsigned i = 0; i < gfx->occlusion.active_count; ++i) {
      /* The segment's count goes to the query's own counter, so it needs one
       * now even if no draw assigned it (hk_ensure_occlusion_query_for_draw). */
      struct hk_query_pool *pool = gfx->occlusion.active[i].pool;
      const uint32_t query = gfx->occlusion.active[i].query;
      VkResult result =
         hk_ensure_occlusion_query(hk_cmd_buffer_device(cmd), pool, query);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
      const uint32_t merge =
         p_atomic_read(&hk_pool_oq_index_ptr(pool)[query]) |
         (gfx->occlusion.segment << 16);
      util_dynarray_append(&cmd->oq_merges, merge);
      gfx->occlusion.active[i].overlapped = true;
   }
   gfx->occlusion.in_segment = false;
}

/* Point draws at what the active queries now need. */
static void
hk_oq_select_counter(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_graphics_state *gfx = &cmd->state.gfx;

   gfx->occlusion.pending_pool = NULL;
   if (gfx->occlusion.active_count == 0) {
      gfx->occlusion.mode = AGX_VISIBILITY_MODE_NONE;
   } else if (gfx->occlusion.active_count == 1) {
      /* Draws count into the query's counter; the first draw assigns it if
       * nothing has yet. */
      struct hk_query_pool *pool = gfx->occlusion.active[0].pool;
      const uint32_t query = gfx->occlusion.active[0].query;
      const uint16_t index = p_atomic_read(&hk_pool_oq_index_ptr(pool)[query]);
      if (index != LIBAGX_QUERY_INDEX_UNUSED) {
         gfx->occlusion.index = index;
      } else {
         gfx->occlusion.pending_pool = pool;
         gfx->occlusion.pending_query = query;
      }
      gfx->occlusion.mode = gfx->occlusion.active[0].precise
                               ? AGX_VISIBILITY_MODE_COUNTING
                               : AGX_VISIBILITY_MODE_BOOLEAN;
   } else {
      const uint64_t zero = 0;
      unsigned index;
      VkResult result = hk_descriptor_table_add(
         dev, &dev->occlusion_queries, &zero, sizeof(zero), &index);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }

      const uint16_t segment = index;
      util_dynarray_append(&cmd->oq_segments, segment);
      gfx->occlusion.segment = segment;
      gfx->occlusion.in_segment = true;
      gfx->occlusion.index = segment;
      gfx->occlusion.mode = AGX_VISIBILITY_MODE_COUNTING;
   }
}

void
hk_flush_oq_merges(struct hk_cmd_buffer *cmd)
{
   const unsigned count =
      util_dynarray_num_elements(&cmd->oq_merges, uint32_t);
   /* A query still active at the previous flush ends overlapped with no
    * merge left: its availability still waits here. */
   if (!count && !cmd->oq_merged_available.size)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   const uint32_t kind_override = cmd->sync.kind_override;

   /* The counters arrive when the render finishes. */
   if (unlikely(cmd->sync.in_pass && cmd->used_gfx &&
                cmd->state.gfx.render.deferred_color_mask))
      hk_m5_materialize_deferred_colors(cmd, NULL);
   cmd->sync.kind_override = HK_SYNC_ALL;
   hk_cmd_buffer_end_graphics(cmd);
   hk_cmd_buffer_end_compute(cmd);
   struct hk_cs *cs = hk_query_command_cs(cmd);
   const uint64_t merges =
      cs && count
         ? hk_pool_upload(cmd, cmd->oq_merges.data, count * sizeof(uint32_t), 4)
         : 0;
   if (!cs || (count && !merges)) {
      cmd->sync.kind_override = kind_override;
      return;
   }

   if (count) {
      struct libagx_merge_occlusion_args info = {
         .results = dev->occlusion_queries.bo->va->addr,
         .merges = merges,
         .count = count,
      };
      const bool was_global_store = cmd->state.xfer_global_store_recording;
      cmd->state.xfer_global_store_recording = true;
      libagx_merge_occlusion_struct(cmd, agx_1d(1),
                                    hk_query_explicit_barrier(dev), info);
      cmd->state.xfer_global_store_recording = was_global_store;
   }
   /* The merged counters and availability words are not recorded as ranges */
   if (cmd->current_cs.cs) {
      cmd->current_cs.cs->query_access = true;
      cmd->current_cs.cs->query_access_untracked = true;
   }

   const uint32_t avail_count =
      util_dynarray_num_elements(&cmd->oq_merged_available, uint64_t);
   if (!vk_command_buffer_has_error(&cmd->vk)) {
      struct hk_cs *dst_cs = cmd->current_cs.cs ? cmd->current_cs.cs : cs;
      if (avail_count > 0) {
         hk_ensure_cs_has_space(cmd, dst_cs, AGX3_CDM_BARRIER_SIZE);
         hk_cdm_publish_flush(dev, dst_cs);
         const uint64_t *addrs = cmd->oq_merged_available.data;
         if (avail_count == 1 && agx_chip_native_agx3(dev->dev.chip)) {
            const bool was_global_store =
               cmd->state.xfer_global_store_recording;
            cmd->state.xfer_global_store_recording = true;
            hk_g17p_meta_fill_addr(cmd, &cmd->current_cs.cs, addrs[0],
                                   sizeof(uint32_t), 1);
            cmd->state.xfer_global_store_recording = was_global_store;
         } else {
            hk_query_publish_avail_addrs(cmd, addrs, avail_count);
         }
      } else if (count > 0) {
         hk_query_flush_stream(cmd, dst_cs);
      }
   }

   /* Draws into a query that is still active must not race the addition. */
   hk_sync_after_stream(cmd, cmd->current_cs.cs ? cmd->current_cs.cs : cs,
                        HK_SYNC_ALL);

   cmd->sync.kind_override = kind_override;
   util_dynarray_clear(&cmd->oq_merges);
   util_dynarray_clear(&cmd->oq_merged_available);
}

void
hk_release_oq_segments(struct hk_cmd_buffer *cmd)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   util_dynarray_foreach(&cmd->oq_segments, uint16_t, segment)
      hk_descriptor_table_remove(dev, &dev->occlusion_queries, *segment);
   util_dynarray_clear(&cmd->oq_segments);
   util_dynarray_clear(&cmd->oq_merges);
   util_dynarray_clear(&cmd->oq_merged_available);
}

static void
hk_dispatch_query_reset(struct hk_cmd_buffer *cmd, uint32_t num_queries,
                        unsigned barrier, struct libagx_reset_query_args args)
{
   const unsigned variant = libagx_query_layout_variant(
      args.reports_per_query, args.availability != 0, args.oq_index != 0,
      args.availability_shift);
   libagx_reset_query_struct(cmd, agx_1d(num_queries), barrier, args, variant);
}

static void
emit_zero_queries_g17p(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                       uint32_t first_index, uint32_t num_queries,
                       bool set_available)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (first_index > pool->vk.query_count ||
       num_queries > pool->vk.query_count - first_index) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (num_queries == 0)
      return;

   if (pool->vk.query_type != VK_QUERY_TYPE_TIMESTAMP &&
       pool->vk.query_type != VK_QUERY_TYPE_OCCLUSION &&
       pool->vk.query_type != VK_QUERY_TYPE_PIPELINE_STATISTICS &&
       pool->vk.query_type != VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT &&
       pool->vk.query_type != VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT &&
       pool->vk.query_type != VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT &&
       !hk_is_acceleration_structure_query(pool->vk.query_type)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   const uint32_t reports = hk_reports_per_query(pool);
   if (!reports || pool->query_stride !=
                      (uint64_t)reports * sizeof(struct hk_query_report) ||
       (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION &&
        pool->oq_queries != pool->vk.query_count)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* Use the same indexed batch as AGX2. The hardware counter heap is not
    * necessarily contiguous, so the kernel follows the pool's u16 remap.
    * Publishing availability is a separate operation when synthesizing
    * multiview results: the helper's strong barrier, given memory scope
    * below, makes every zero report visible before the following
    * availability store. */
   const bool publish_available =
      set_available && hk_has_available(pool) &&
      hk_query_reset_publish_meta_fill(dev->dev.chip, pool->avail_shift);
   struct libagx_reset_query_args info = {
      .availability = hk_has_available(pool) ? pool->bo->va->addr : 0,
      .results = pool->oq_queries ? dev->occlusion_queries.bo->va->addr
                                  : pool->bo->va->addr + pool->query_start,
      .oq_index = pool->oq_queries ? pool->bo->va->addr + pool->query_start : 0,
      .first_query = first_index,
      .reports_per_query = reports,
      .set_available = set_available && !publish_available,
      .availability_shift = pool->avail_shift,
   };
   struct drm_asahi_attachment reset_spans[2];
   uint32_t reset_span_count = 0;
   if (hk_has_available(pool)) {
      reset_spans[reset_span_count++] = (struct drm_asahi_attachment){
         .pointer = hk_query_available_addr(pool, first_index),
         .size = (uint64_t)num_queries * hk_query_available_size(pool),
      };
   }
   if (pool->oq_queries) {
      reset_spans[reset_span_count++] = (struct drm_asahi_attachment){
         .pointer = dev->occlusion_queries.bo->va->addr,
         .size = (uint64_t)AGX_MAX_OCCLUSION_QUERIES * sizeof(uint64_t),
      };
   } else {
      reset_spans[reset_span_count++] = (struct drm_asahi_attachment){
         .pointer = hk_query_report_addr(dev, pool, first_index),
         .size = (uint64_t)num_queries * pool->query_stride,
      };
   }
   hk_cmd_reserve_compute_attachments(cmd, reset_spans, reset_span_count);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   struct hk_cs *cs =
      set_available ? cmd->current_cs.cs : hk_cmd_buffer_get_cs(cmd, true);
   if (!set_available && !cs)
      return;
   if (!set_available && !cs->query_reset_pending && cs->stats.cmds) {
      /* Earlier copies may still be reading this pool. Only consecutive
       * resets can omit this dependency. */
      const bool need_mem = hk_cmd_alias_scope(cmd);
      if (hk_cdm_visibility_flush_needed(dev, cs, need_mem)) {
         hk_cdm_ensure_flush_space(cmd, cs);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
         hk_cdm_visibility_flush(dev, cs, need_mem);
      }
      if (!need_mem)
         hk_cdm_note_alias_site(cmd, cs);
      cs->overlap_precomp_end = NULL;
   }

   const bool was_global_store = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   hk_dispatch_query_reset(
      cmd, num_queries,
      set_available ? hk_query_explicit_barrier(dev) : AGX_BARRIER_OVERLAP,
      info);
   cmd->state.xfer_global_store_recording = was_global_store;
   hk_note_query_access(cmd, pool, first_index, num_queries);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   cs = cmd->current_cs.cs;
   assert(cs);
   if (!set_available) {
      cs->query_reset_pending = true;
      cs->stats.query_reset_dispatches++;
      cs->stats.query_reset_queries += num_queries;
   }
   if (hk_has_available(pool)) {
      hk_drm_attachment_set_add(&cs->compute_attachments,
         hk_query_available_addr(pool, first_index),
         (uint64_t)num_queries * hk_query_available_size(pool));
   }
   if (pool->oq_queries) {
      /* A later-recorded command may assign a counter before this reset runs. */
      hk_drm_attachment_set_add(&cs->compute_attachments,
         dev->occlusion_queries.bo->va->addr,
         (uint64_t)AGX_MAX_OCCLUSION_QUERIES * sizeof(uint64_t));
   } else {
      hk_drm_attachment_set_add(&cs->compute_attachments,
         hk_query_report_addr(dev, pool, first_index),
         (uint64_t)num_queries * pool->query_stride);
   }

   if (publish_available) {
      hk_ensure_cs_has_space(cmd, cs, AGX3_CDM_BARRIER_SIZE);
      hk_cdm_publish_flush(dev, cs);
      cmd->state.xfer_global_store_recording = true;
      hk_g17p_meta_fill_addr(cmd, &cmd->current_cs.cs,
         hk_query_available_addr(pool, first_index),
         (uint64_t)num_queries * hk_query_available_size(pool), 1);
      cmd->state.xfer_global_store_recording = was_global_store;
      if (pool->handle && !vk_command_buffer_has_error(&cmd->vk)) {
         hk_cmd_note_query_range(
            cmd, cmd->current_cs.cs, pool->handle,
            hk_query_available_offset(pool, first_index),
            (uint64_t)num_queries * hk_query_available_size(pool));
      }
   } else if (set_available) {
      hk_query_flush_stream(cmd, cs);
   }
}

static void
emit_zero_queries(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                  uint32_t first_index, uint32_t num_queries,
                  bool set_available)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   perf_debug(cmd, "Query pool zero");

   if (!hk_query_range_valid(pool, first_index, num_queries) ||
       !hk_query_type_supported(pool->vk.query_type)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (num_queries == 0)
      return;

   if (hk_query_reset_batch_supported(dev->dev.chip)) {
      emit_zero_queries_g17p(cmd, pool, first_index, num_queries,
                             set_available);
      return;
   }

   const uint32_t reports = hk_reports_per_query(pool);
   if (!reports) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   struct libagx_reset_query_args info = {
      .availability = hk_has_available(pool) ? pool->bo->va->addr : 0,
      .results = pool->oq_queries ? dev->occlusion_queries.bo->va->addr
                                  : pool->bo->va->addr + pool->query_start,
      .oq_index = pool->oq_queries ? pool->bo->va->addr + pool->query_start : 0,

      .first_query = first_index,
      .reports_per_query = reports,
      .set_available = set_available,
      .availability_shift = pool->avail_shift,
   };

   const bool was_global_store = cmd->state.xfer_global_store_recording;
   cmd->state.xfer_global_store_recording = true;
   hk_dispatch_query_reset(cmd, num_queries, hk_query_explicit_barrier(dev),
                           info);
   cmd->state.xfer_global_store_recording = was_global_store;
   hk_note_query_access(cmd, pool, first_index, num_queries);
   if (!vk_command_buffer_has_error(&cmd->vk) && cmd->current_cs.cs) {
      if (set_available) {
         hk_query_flush_stream(cmd, cmd->current_cs.cs);
      } else {
         cmd->current_cs.cs->stats.query_reset_dispatches++;
         cmd->current_cs.cs->stats.query_reset_queries += num_queries;
      }
   }
}

static void
host_zero_queries(struct hk_device *dev, struct hk_query_pool *pool,
                  uint32_t first_index, uint32_t num_queries,
                  bool set_available)
{
   if (!num_queries || !hk_query_range_valid(pool, first_index, num_queries))
      return;

   char *pool_map = hk_query_pool_map(pool);
   if (!pool_map)
      return;
   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      const struct hk_pipeline_statistics_layout layout = {
         .query_count = pool->vk.query_count,
         .reports_per_query = hk_reports_per_query(pool),
         .query_start_B = pool->query_start,
         .query_stride_B = pool->query_stride,
         .size_B = pool->query_start +
                   ((uint64_t)pool->vk.query_count * pool->query_stride),
      };
      hk_pipeline_statistics_reset_host(pool_map, &layout, first_index,
                                        num_queries, set_available);
      return;
   }

   const bool has_avail = hk_has_available(pool);
   if (has_avail) {
      const uint64_t avail_size = hk_query_available_size(pool);
      char *avail_dst = pool_map + hk_query_available_offset(pool, first_index);
      if (!set_available) {
         memset(avail_dst, 0, (size_t)num_queries * (size_t)avail_size);
      } else if (pool->avail_shift) {
         uint64_t *slots = (uint64_t *)avail_dst;
         for (uint32_t i = 0; i < num_queries; ++i)
            slots[i] = 1;
      } else {
         uint32_t *slots = (uint32_t *)avail_dst;
         for (uint32_t i = 0; i < num_queries; ++i)
            slots[i] = 1;
      }
   }

   if (pool->oq_queries) {
      if (!p_atomic_read(&pool->oq_any_allocated))
         return;
      uint64_t *queries = (uint64_t *)agx_bo_map(dev->occlusion_queries.bo);
      const uint16_t *oq_index = (const uint16_t *)(pool_map + pool->query_start);
      for (uint32_t i = 0; i < num_queries; ++i) {
         const uint16_t idx = oq_index[first_index + i];
         if (idx != LIBAGX_QUERY_INDEX_UNUSED)
            queries[idx] = 0;
      }
      return;
   }

   static_assert(LIBAGX_QUERY_UNAVAILABLE == UINT64_MAX,
                 "bulk memset relies on 0xff byte fill for unavailable sentinel");
   const size_t report_bytes = (size_t)num_queries * (size_t)pool->query_stride;
   char *report_dst = pool_map + hk_query_offset(pool, first_index);
   memset(report_dst, (has_avail || set_available) ? 0x00 : 0xff, report_bytes);
}

/* Whether renders count the pool's queries themselves, in their visibility
 * counters or in their fragment and mesh shaders. Everything else is counted
 * by compute work, whose results a flush in front of the availability store
 * writes back. */
static bool
hk_query_counted_by_render(const struct hk_query_pool *pool)
{
   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION:
   case VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT:
      return true;
   case VK_QUERY_TYPE_PIPELINE_STATISTICS:
      return pool->vk.pipeline_statistics &
             (VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
              VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT);
   default:
      return false;
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateQueryPool(VkDevice device, const VkQueryPoolCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_query_pool *pool;

   if (!hk_query_type_supported(pCreateInfo->queryType))
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   bool occlusion = pCreateInfo->queryType == VK_QUERY_TYPE_OCCLUSION;
   bool timestamp = pCreateInfo->queryType == VK_QUERY_TYPE_TIMESTAMP;
   unsigned occlusion_queries = occlusion ? pCreateInfo->queryCount : 0;

   /* Counters are assigned on first use (hk_ensure_occlusion_query()), and
    * every pool of the device shares AGX_MAX_OCCLUSION_QUERIES of them. A
    * pool with more queries than that can never have all of them in use:
    * refuse it here, as an eager allocation would, rather than let a later
    * recording fail once its queries have taken the rest. */
   if (occlusion_queries > AGX_MAX_OCCLUSION_QUERIES) {
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "occlusion query pool of %u queries: the device "
                       "has %u counters",
                       occlusion_queries, AGX_MAX_OCCLUSION_QUERIES);
   }

   pool =
      vk_query_pool_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*pool));
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Occlusion availability lives in 64-bit slots of a bound timestamp
    * buffer (hk_cmd_end_query_stamped()) on chips whose kernel writes them at
    * render retirement. */
   const bool stamped =
      occlusion && hk_oq_render_stamps_supported(&dev->dev);
   pool->avail_shift = stamped ? 1 : 0;

   /* We place the availability first and then data. Pipeline-statistics pools
    * use the independently tested 64-bit layout path so large query counts
    * cannot wrap a 32-bit BO size. */
   size_t bo_size = 0;
   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      struct hk_pipeline_statistics_layout layout;
      if (!hk_pipeline_statistics_layout_init(
             pool->vk.query_count, pool->vk.pipeline_statistics, &layout) ||
          layout.size_B > SIZE_MAX) {
         vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      pool->query_start = layout.query_start_B;
      pool->query_stride = layout.query_stride_B;
      bo_size = layout.size_B;
   } else {
      pool->query_start = 0;
      if (hk_has_available(pool)) {
         pool->query_start =
            align64((uint64_t)pool->vk.query_count *
                       hk_query_available_size(pool),
                    sizeof(struct hk_query_report));
      }

      const uint32_t reports_per_query = hk_reports_per_query(pool);
      pool->query_stride =
         (uint64_t)reports_per_query * sizeof(struct hk_query_report);
   }

   if (pool->vk.query_count > 0) {
      if (pool->vk.query_type != VK_QUERY_TYPE_PIPELINE_STATISTICS) {
         bo_size = pool->query_start;

         /* For occlusion queries, we stick the query index remapping here */
         if (occlusion_queries)
            bo_size += sizeof(uint16_t) * (size_t)pool->vk.query_count;
         else
            bo_size += pool->query_stride * (size_t)pool->vk.query_count;
      }

      /* Kernel timestamp requests carry a 32-bit byte offset. Validate the
       * addressable range up front so a created timestamp pool never fails
       * recording later, and fall back to queued availability stores for
       * oversized occlusion pools. */
      if (timestamp &&
          hk_query_offset(pool, pool->vk.query_count - 1) > UINT32_MAX) {
         vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      const bool can_bind_stamped =
         stamped &&
         hk_query_available_offset(pool, pool->vk.query_count - 1) <=
            UINT32_MAX;

      /* The kernel requires that timestamp buffers are SHARED */
      enum agx_bo_flags flags = AGX_BO_WRITEBACK;
      if (timestamp || can_bind_stamped)
         flags |= AGX_BO_SHARED;

      if (hk_is_video_query_type(pool->vk.query_type) &&
          dev->dev.ops.bo_alloc == NULL) {
         pool->host_storage =
            vk_zalloc2(&dev->vk.alloc, pAllocator, bo_size, 8,
                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         pool->bo_map = pool->host_storage;
         if (!pool->host_storage) {
            hk_DestroyQueryPool(device, hk_query_pool_to_handle(pool),
                                pAllocator);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
      } else {
         pool->bo = agx_bo_create(&dev->dev, bo_size, 0, flags, "Query pool");
         pool->bo_map = pool->bo ? agx_bo_map(pool->bo) : NULL;
         if (!pool->bo || !pool->bo_map) {
            hk_DestroyQueryPool(device, hk_query_pool_to_handle(pool),
                                pAllocator);
            return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }
      }

      /* Timestamp buffers must be explicitly bound as such before we can use
       * them.
       */
      if (timestamp) {
         int ret = agx_bind_timestamps(&dev->dev, pool->bo, &pool->handle);
         if (ret) {
            hk_DestroyQueryPool(device, hk_query_pool_to_handle(pool),
                                pAllocator);
            return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }

         assert(pool->handle && "handles are nonzero");
         hk_frame_anatomy_bind_pool(dev, pool->handle, agx_bo_map(pool->bo),
                                    pool->bo->size);
      }

      /* Without a binding, every query end keeps the queued store. */
      if (can_bind_stamped &&
          agx_bind_timestamps(&dev->dev, pool->bo, &pool->handle))
         pool->handle = 0;
   }

   uint16_t *oq_index = hk_pool_oq_index_ptr(pool);
   assert(oq_index || !occlusion_queries);

   /* See hk_oq_submission_done(): only the AGX3 paths need the submission
    * point. */
   if (pool->vk.query_count > 0 && hk_query_counted_by_render(pool) &&
       agx_chip_agx3_path(dev->dev.chip)) {
      pool->oq_submit =
         vk_zalloc2(&dev->vk.alloc, pAllocator,
                    sizeof(*pool->oq_submit) * pool->vk.query_count, 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pool->oq_submit) {
         hk_DestroyQueryPool(device, hk_query_pool_to_handle(pool), pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   /* Applications may reserve far more queries than they use. Keep the pool's
    * logical indices independent of the finite hardware counter heap, and
    * assign a counter only when a command needs one. */
   if (occlusion_queries)
      memset(oq_index, 0xff, occlusion_queries * sizeof(*oq_index));
   pool->oq_queries = occlusion_queries;

   if (pCreateInfo->flags & VK_QUERY_POOL_CREATE_RESET_BIT_KHR) {
      if (hk_is_video_query_type(pool->vk.query_type))
         hk_video_query_reset_host(pool, 0, pool->vk.query_count);
      else
         host_zero_queries(dev, pool, 0, pool->vk.query_count, false);
   }

   if (timestamp && dev->host_qcopy_enabled)
      p_atomic_set(&dev->has_timestamp_query_pool, true);

   *pQueryPool = hk_query_pool_to_handle(pool);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyQueryPool(VkDevice device, VkQueryPool queryPool,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   if (!pool)
      return;

   if (pool->oq_queries && p_atomic_read(&pool->oq_any_allocated)) {
      uint16_t *oq_index = hk_pool_oq_index_ptr(pool);
      for (unsigned i = 0; oq_index && i < pool->oq_queries; ++i) {
         if (oq_index[i] != LIBAGX_QUERY_INDEX_UNUSED)
            hk_descriptor_table_remove(dev, &dev->occlusion_queries,
                                       oq_index[i]);
      }
   }

   if (pool->handle) {
      if (dev->host_qcopy_enabled &&
          pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP &&
          unlikely(p_atomic_read(&dev->host_qcopy_inflight) > 0)) {
         hk_device_wait_host_qcopy_range(dev, pool->handle, 0, UINT64_MAX);
      }
      hk_query_stamps_unbind(dev, pool->handle);
      hk_frame_anatomy_unbind_pool(dev, pool->handle);
      dev->dev.ops.bo_unbind_object(&dev->dev, pool->handle);
   }

   agx_bo_unreference(&dev->dev, pool->bo);
   vk_free2(&dev->vk.alloc, pAllocator, pool->host_storage);
   vk_free2(&dev->vk.alloc, pAllocator, pool->oq_submit);
   vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
hk_ResetQueryPool(VkDevice device, VkQueryPool queryPool, uint32_t firstQuery,
                  uint32_t queryCount)
{
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   VK_FROM_HANDLE(hk_device, dev, device);

   if (!queryCount || !hk_query_range_valid(pool, firstQuery, queryCount))
      return;

   if (hk_is_video_query_type(pool->vk.query_type)) {
      hk_video_query_reset_host(pool, firstQuery, queryCount);
      return;
   }

   if (dev->host_qcopy_enabled &&
       pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP && pool->handle &&
       unlikely(p_atomic_read(&dev->host_qcopy_inflight) > 0)) {
      const uint64_t start_B = hk_query_offset(pool, firstQuery);
      const uint64_t end_B =
         start_B + (uint64_t)queryCount * pool->query_stride;
      hk_device_wait_host_qcopy_range(dev, pool->handle, start_B, end_B);
   }

   host_zero_queries(dev, pool, firstQuery, queryCount, false);

   for (uint32_t i = 0; pool->oq_submit && i < queryCount; i++)
      p_atomic_set(&pool->oq_submit[firstQuery + i].point, 0);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                     uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   if (hk_cmd_buffer_is_video(cmd)) {
      if (hk_query_range_valid(pool, firstQuery, queryCount))
         hk_video_cmd_reset_query_pool(cmd, pool, firstQuery, queryCount);
      return;
   }
   cmd->state.reorder_fence_epoch++;
   hk_copy_pending_drain(cmd);

   perf_debug(cmd, "Reset query pool");

   /* The reset runs after every earlier use of the pool and before every
    * later one (Vulkan 1.4, 17.2): its result every later query command on
    * the queue observes without further synchronization. Zeroing is compute
    * on every generation.
    *
    * Only timestamp writes and query commands use timestamp queries, and both
    * order themselves after the reset (hk_query_reset_cs()), so nothing else
    * waits for it. The other query types are written by draws and dispatches
    * as well: everything after their reset waits on it. */
   if (!hk_query_range_valid(pool, firstQuery, queryCount) ||
       !hk_query_type_supported(pool->vk.query_type)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (!queryCount)
      return;

   /* Additions recorded before the reset must not land after it. */
   if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION)
      hk_flush_oq_merges(cmd);

   const bool stamps = pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP;

   hk_cmd_split_compute_before_query_access(cmd, pool->handle);

   cmd->sync.kind_override = stamps ? HK_SYNC_QRESET : HK_SYNC_ALL;
   cmd->state.query_reset_recording = true;
   struct hk_cs *cs = stamps ? hk_query_reset_cs(cmd) : hk_query_command_cs(cmd);
   if (cs) {
      cmd->sync.has_gpu_query_reset = true;
      emit_zero_queries(cmd, pool, firstQuery, queryCount, false);
      if (stamps && !vk_command_buffer_has_error(&cmd->vk)) {
         struct hk_cs *reset_cs = cmd->current_cs.cs ? cmd->current_cs.cs : cs;
         const struct hk_ts_query_reset rec = {
            .pool = pool,
            .first_query = firstQuery,
            .query_count = queryCount,
         };
         if (reset_cs && !reset_cs->ts_qreset_overflow) {
            if (!reset_cs->ts_qresets.data)
               reset_cs->ts_qresets = UTIL_DYNARRAY_INIT;
            struct hk_ts_query_reset *slot = util_dynarray_grow(
               &reset_cs->ts_qresets, struct hk_ts_query_reset, 1);
            if (slot)
               *slot = rec;
            else
               reset_cs->ts_qreset_overflow = true;
         }
         if (cmd->ts_qreset_inline_count < HK_CMD_TS_QRESET_INLINE) {
            cmd->ts_qreset_inline[cmd->ts_qreset_inline_count++] = rec;
         } else if (!reset_cs || reset_cs->ts_qreset_overflow) {
            cmd->ts_qreset_overflow = true;
         }
      }
   }
   cmd->state.query_reset_recording = false;
   cmd->sync.kind_override = 0;
   if (!cs)
      return;

   struct hk_cs *last = cmd->current_cs.cs ? cmd->current_cs.cs : cs;
   if (stamps)
      hk_sync_query_reset_done(cmd, last);
   else
      hk_sync_after_stream(cmd, last, HK_SYNC_ALL);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdWriteTimestamp2(VkCommandBuffer commandBuffer,
                      VkPipelineStageFlags2 stage, VkQueryPool queryPool,
                      uint32_t query)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   cmd->state.reorder_fence_epoch++;
   hk_fs2cs_flush_pending(cmd);
   hk_copy_pending_drain(cmd);
   hk_m5_pass_merge_end_ordered(cmd, "timestamp");
   hk_flush_deferred_clears(cmd);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (pool->vk.query_type != VK_QUERY_TYPE_TIMESTAMP ||
       query >= pool->vk.query_count) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   if (unlikely(dev->frame_anatomy)) {
      hk_frame_anatomy_note(dev, "timestamp stage=0x%llx query=%u in_pass=%u",
                            (unsigned long long)stage, query,
                            cmd->state.gfx.render.tilebuffer.nr_samples != 0 &&
                               cmd->current_cs.gfx != NULL);
   }

   const uint64_t offset_B = hk_query_offset(pool, query);
   assert(!pool->handle || offset_B <= UINT32_MAX);
   void *pool_map = hk_query_pool_map(pool);
   const bool host_mappable =
      pool->bo != NULL && pool->handle != 0 && pool_map != NULL &&
      pool->query_stride >= sizeof(uint64_t) &&
      offset_B <= pool->bo->size - sizeof(uint64_t) &&
      (((uintptr_t)pool_map | offset_B) & (alignof(uint64_t) - 1u)) == 0;
   const struct agx_timestamp_req req = {
      .addr = hk_query_report_addr(dev, pool, query),
      .pool_bo = host_mappable ? pool->bo : NULL,
      .pool_map = host_mappable ? pool_map : NULL,
      .handle = pool->handle,
      .offset_B = (uint32_t)offset_B,
   };

   /* The stamp rides on a command's native start or end timestamp; which
    * command, and what it must wait on, follows from the stage. */
   hk_sync_write_timestamp(cmd, stage, req);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   /* From the Vulkan spec:
    *
    *   "If vkCmdWriteTimestamp2 is called while executing a render pass
    *    instance that has multiview enabled, the timestamp uses N consecutive
    *    query indices in the query pool (starting at query) where N is the
    *    number of bits set in the view mask of the subpass the command is
    *    executed in. The resulting query values are determined by an
    *    implementation-dependent choice of one of the following behaviors:"
    *
    * In our case, only the first query is used, so we emit zeros for the
    * remaining queries, as described in the first behavior listed in the
    * Vulkan spec:
    *
    *   "The first query is a timestamp value and (if more than one bit is set
    *   in the view mask) zero is written to the remaining queries."
    */
   if (cmd->state.gfx.render.view_mask != 0) {
      const uint32_t num_queries =
         util_bitcount(cmd->state.gfx.render.view_mask);
      if (num_queries > 1) {
         if (num_queries - 1 > pool->vk.query_count - query - 1) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         emit_zero_queries(cmd, pool, query + 1, num_queries - 1, true);
      }
   }
}

static VkResult
hk_ensure_occlusion_query(struct hk_device *dev, struct hk_query_pool *pool,
                          uint32_t query)
{
   uint16_t *entry = &hk_pool_oq_index_ptr(pool)[query];
   if (p_atomic_read(entry) != LIBAGX_QUERY_INDEX_UNUSED)
      return VK_SUCCESS;

   const uint64_t zero = 0;
   unsigned index;
   VkResult result = hk_descriptor_table_add(
      dev, &dev->occlusion_queries, &zero, sizeof(zero), &index);
   if (result != VK_SUCCESS) {
      /* The recording fails with it (vk_command_buffer_set_error()), and an
       * application that submits it anyway loses the device. vk_errorf()
       * reaches only debug messengers in release builds: say why here. */
      mesa_loge_once("occlusion queries: all %u counters are assigned to "
                     "queries of live pools; a recording that begins one "
                     "more fails with %s",
                     AGX_MAX_OCCLUSION_QUERIES, vk_Result_to_str(result));
      return result;
   }

   /* Different command buffers may record the same query concurrently. Publish
    * one initialized counter and return any redundant allocation to the heap. */
   uint16_t previous =
      p_atomic_cmpxchg(entry, LIBAGX_QUERY_INDEX_UNUSED, (uint16_t)index);
   if (previous != LIBAGX_QUERY_INDEX_UNUSED)
      hk_descriptor_table_remove(dev, &dev->occlusion_queries, index);
   else
      p_atomic_set(&pool->oq_any_allocated, true);
   return VK_SUCCESS;
}

bool
hk_ensure_occlusion_query_for_draw(struct hk_cmd_buffer *cmd)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_query_pool *pool = gfx->occlusion.pending_pool;
   if (!pool || gfx->occlusion.mode == AGX_VISIBILITY_MODE_NONE)
      return true;

   uint32_t query = gfx->occlusion.pending_query;
   VkResult result =
      hk_ensure_occlusion_query(hk_cmd_buffer_device(cmd), pool, query);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return false;
   }

   gfx->occlusion.index = hk_pool_oq_index_ptr(pool)[query];
   gfx->occlusion.pending_pool = NULL;
   gfx->dirty |= HK_DIRTY_OCCLUSION;
   return true;
}

static void
hk_cmd_begin_end_query(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                       uint32_t query, uint32_t index,
                       VkQueryControlFlags flags, bool end)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   bool graphics = false, pre_gfx = false, overlapped = false;

   if (!hk_query_type_supported(pool->vk.query_type) ||
       query >= pool->vk.query_count) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION: {
      if (query >= pool->oq_queries) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      hk_cmd_mark_gfx_used(cmd);
      if (agx_chip_agx3_path(dev->dev.chip)) {
         /* A reset precedes each legal query use and zeros any assigned
          * counter at execution time. An empty Begin/End pair therefore
          * only needs to publish availability, without reserving a counter. */
         cmd->state.gfx.occlusion.pending_pool = end ? NULL : pool;
         cmd->state.gfx.occlusion.pending_query = query;
      } else {
         VkResult result = hk_ensure_occlusion_query(dev, pool, query);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
         uint16_t *oq_index = hk_pool_oq_index_ptr(pool);
         cmd->state.gfx.occlusion.index = oq_index[query];
      }

      if (agx_chip_native_agx3(dev->dev.chip)) {
         struct hk_graphics_state *gfx = &cmd->state.gfx;

         hk_oq_end_segment(cmd);
         if (end) {
            for (unsigned i = 0; i < gfx->occlusion.active_count; ++i) {
               if (gfx->occlusion.active[i].pool == pool &&
                   gfx->occlusion.active[i].query == query) {
                  overlapped = gfx->occlusion.active[i].overlapped;
                  gfx->occlusion.active[i] =
                     gfx->occlusion.active[--gfx->occlusion.active_count];
                  break;
               }
            }
         } else if (gfx->occlusion.active_count <
                    HK_MAX_ACTIVE_OCCLUSION_QUERIES) {
            unsigned i = gfx->occlusion.active_count++;
            gfx->occlusion.active[i].pool = pool;
            gfx->occlusion.active[i].query = query;
            gfx->occlusion.active[i].precise =
               flags & VK_QUERY_CONTROL_PRECISE_BIT;
            gfx->occlusion.active[i].overlapped = false;
         } else {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         }
         hk_oq_select_counter(cmd);
         if (!end) {
            gfx->occlusion.begin_render_seq =
               cmd->current_cs.gfx ? cmd->current_cs.gfx->sync.seq : UINT32_MAX;
         }
      } else if (end) {
         cmd->state.gfx.occlusion.mode = AGX_VISIBILITY_MODE_NONE;
      } else {
         cmd->state.gfx.occlusion.mode = flags & VK_QUERY_CONTROL_PRECISE_BIT
                                            ? AGX_VISIBILITY_MODE_COUNTING
                                            : AGX_VISIBILITY_MODE_BOOLEAN;
         cmd->state.gfx.occlusion.begin_render_seq =
            cmd->current_cs.gfx ? cmd->current_cs.gfx->sync.seq : UINT32_MAX;
      }

      cmd->state.gfx.dirty |= HK_DIRTY_OCCLUSION;
      graphics = true;
      break;
   }

   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT: {
      if (index >= ARRAY_SIZE(cmd->state.gfx.xfb_query)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      hk_cmd_mark_gfx_used(cmd);
      uint64_t addr = hk_query_report_addr(dev, pool, query);
      cmd->state.gfx.xfb_query[index] = end ? 0 : addr;

      /* The counters are written by the geometry helpers in the
       * pre-graphics stream of the render that draws. The general compute
       * stream is not ordered after that stream: opened by work recorded
       * before the render, it stays open across the render and runs ahead of
       * the helpers. Publish availability after the helpers in the same
       * pre-graphics stream. Publish it after the graphics work when there is
       * no such stream, or when the render pass was split: the helpers of
       * its earlier renders are in streams of their own. */
      if (cmd->current_cs.pre_gfx && cmd->current_cs.gfx &&
          cmd->current_cs.gfx == cmd->sync.pass_vdm)
         pre_gfx = true;
      else
         graphics = true;
      break;
   }

   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT: {
      if (index >= ARRAY_SIZE(cmd->state.gfx.prims_generated_query)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      hk_cmd_mark_gfx_used(cmd);
      /* Counted like the transform feedback query's primitives-needed
       * report: in the pre-graphics helpers of each draw. */
      uint64_t addr = hk_query_report_addr(dev, pool, query);
      cmd->state.gfx.prims_generated_query[index] = end ? 0 : addr;
      /* As for the pipeline statistics written by the same helpers, publish
       * availability after the graphics work. */
      graphics = true;
      break;
   }

   case VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT: {
      hk_cmd_mark_gfx_used(cmd);
      hk_root_mark_dirty(&cmd->state.gfx.descriptors);
      cmd->state.gfx.descriptors.root.mesh_prims_query =
         end ? 0 : hk_query_report_addr(dev, pool, query);
      graphics = true;
      break;
   }

   case VK_QUERY_TYPE_PIPELINE_STATISTICS: {
      hk_cmd_mark_gfx_used(cmd);
      struct hk_root_descriptor_table *root = &cmd->state.gfx.descriptors.root;
      hk_root_mark_dirty(&cmd->state.gfx.descriptors);

      root->draw.pipeline_stats =
         end ? 0 : hk_query_report_addr(dev, pool, query);
      root->draw.pipeline_stats_flags =
         end ? 0 : pool->vk.pipeline_statistics;

      /* IA/VS/clip counters may be written by the pre-graphics helper and FS
       * counters by the VDM workload itself, so any graphics statistic makes
       * availability a post-graphics write. A compute-only query increments
       * and publishes availability in the same ordered general CDM stream.
       * Mixed queries also select post-graphics; when no VDM is live that
       * stream is appended after the current compute stream. */
      graphics = pool->vk.pipeline_statistics &
                 ~VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
      break;
   }

   default:
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* We need to set available=1 after the graphics work finishes. */
   if (end) {
      perf_debug(cmd, "Query ending, type %u", pool->vk.query_type);
      if (pool->oq_submit) {
         const struct hk_oq_end oq_end = {.pool = pool, .query = query};
         util_dynarray_append(&cmd->oq_ends, oq_end);
      }
      /* Renders of one queue may finish out of order: a query that spans
       * renders keeps the store, which waits on every render before it.
       * Only native AGX3 occlusion pools have a bound availability buffer
       * (pool->handle, see hk_CreateQueryPool()); transform feedback
       * queries publish after their pre-graphics helpers. */
      if (overlapped) {
         const uint64_t address = hk_query_available_addr(pool, query);
         util_dynarray_append(&cmd->oq_merged_available, address);
      } else if (pre_gfx) {
         hk_queue_write_pre_gfx(cmd, hk_query_available_addr(pool, query), 1);
         if (pool->handle && !vk_command_buffer_has_error(&cmd->vk)) {
            hk_cmd_note_query_range(cmd, cmd->current_cs.pre_gfx,
                                    pool->handle,
                                    hk_query_available_offset(pool, query),
                                    hk_query_available_size(pool));
         }
      } else {
         struct hk_cs *oq_render = cmd->current_cs.gfx;
         if (!oq_render && !cmd->current_cs.post_gfx &&
             cmd->pass_merge.valid && cmd->pass_merge.cs &&
             !list_is_empty(&cmd->control_streams) &&
             list_last_entry(&cmd->control_streams, struct hk_cs, node) ==
                cmd->pass_merge.cs)
            oq_render = cmd->pass_merge.cs;

         if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION &&
             pool->handle && oq_render &&
             oq_render->sync.seq ==
                cmd->state.gfx.occlusion.begin_render_seq) {
            hk_cmd_end_query_stamped(cmd, oq_render, pool, query);
         } else {
            hk_queue_query_available_write(cmd, pool, query, 1, graphics);
         }
      }

      if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION &&
          !cmd->state.gfx.occlusion.active_count)
         cmd->state.gfx.occlusion.begin_render_seq = 0;
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                           uint32_t query, VkQueryControlFlags flags,
                           uint32_t index)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   if (hk_cmd_buffer_is_video(cmd)) {
      hk_video_cmd_begin_query(cmd, pool, query);
      return;
   }
   cmd->state.reorder_fence_epoch++;
   hk_fs2cs_flush_pending(cmd);
   hk_copy_pending_drain(cmd);
   /* Occlusion queries only toggle VDM visibility-counter state and publish
    * query-pool availability after the render; they do not access attachment
    * memory or break an ordered render continuation. */
   if (pool->vk.query_type != VK_QUERY_TYPE_OCCLUSION)
      hk_m5_pass_merge_end_ordered(cmd, "query");
   hk_flush_deferred_clears(cmd);
   hk_sync_note_pass_query(cmd);

   hk_cmd_begin_end_query(cmd, pool, query, index, flags, false);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                         uint32_t query, uint32_t index)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   if (hk_cmd_buffer_is_video(cmd)) {
      hk_video_cmd_end_query(cmd, pool, query);
      return;
   }
   cmd->state.reorder_fence_epoch++;
   hk_fs2cs_flush_pending(cmd);
   hk_copy_pending_drain(cmd);
   if (pool->vk.query_type != VK_QUERY_TYPE_OCCLUSION)
      hk_m5_pass_merge_end_ordered(cmd, "query");
   hk_flush_deferred_clears(cmd);
   hk_sync_note_pass_query(cmd);

   hk_cmd_begin_end_query(cmd, pool, query, index, 0, true);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   /* From the Vulkan spec:
    *
    *   "If queries are used while executing a render pass instance that has
    *    multiview enabled, the query uses N consecutive query indices in
    *    the query pool (starting at query) where N is the number of bits set
    *    in the view mask in the subpass the query is used in. How the
    *    numerical results of the query are distributed among the queries is
    *    implementation-dependent."
    *
    * In our case, only the first query is used, so we emit zeros for the
    * remaining queries.
    */
   if (cmd->state.gfx.render.view_mask != 0) {
      const uint32_t num_queries =
         util_bitcount(cmd->state.gfx.render.view_mask);
      if (num_queries > 1) {
         if (num_queries - 1 > pool->vk.query_count - query - 1) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
            return;
         }
         perf_debug(cmd, "Multiview query zeroing");
         emit_zero_queries(cmd, pool, query + 1, num_queries - 1, true);
      }
   }
}

static bool
hk_query_is_available(struct hk_device *dev, struct hk_query_pool *pool,
                      uint32_t query)
{
   if (hk_has_available(pool)) {
      return hk_query_available_value(pool, query) != 0;
   } else {
      const struct hk_query_report *report =
         hk_query_report_map(dev, pool, query);

      return report &&
             __atomic_load_n(&report->value, __ATOMIC_ACQUIRE) !=
                LIBAGX_QUERY_UNAVAILABLE;
   }
}

#define HK_QUERY_TIMEOUT 2000000000ull

/* Change the latest submission of a query. Readers must not pair the queue of
 * one submission with the point of another, and going back to an earlier
 * submission brings an old point back: a point that did not change does not
 * tell them that nothing did, but the sequence number does. */
static void
hk_oq_set_latest_submit(struct hk_oq_submit *s, struct hk_queue *queue,
                        uint64_t point)
{
   p_atomic_inc(&s->seq);
   p_atomic_set(&s->queue, queue);
   p_atomic_set(&s->point, point);
   p_atomic_inc(&s->seq);
}

void
hk_query_note_submit(struct hk_cmd_buffer *cmd, struct hk_queue *queue,
                     uint64_t point)
{
   util_dynarray_foreach(&cmd->oq_ends, struct hk_oq_end, e) {
      struct hk_oq_submit *s = &e->pool->oq_submit[e->query];
      /* A submission can end a query more than once, with resets in between.
       * The one before it is still the one before it. */
      if (s->queue == queue && s->point == point)
         continue;
      s->prev_queue = s->queue;
      s->prev_point = s->point;
      hk_oq_set_latest_submit(s, queue, point);
   }
}

/* The kernel did not get the submission at point: it was refused, or the
 * driver submits it again in another way. The submission before it is the
 * latest one again. That one may still run, with its mark set and its counts on
 * their way, so its queries are not without a submission. */
void
hk_query_forget_submit(struct hk_cmd_buffer *cmd, struct hk_queue *queue,
                       uint64_t point)
{
   util_dynarray_foreach(&cmd->oq_ends, struct hk_oq_end, e) {
      struct hk_oq_submit *s = &e->pool->oq_submit[e->query];
      if (s->queue != queue || s->point != point)
         continue;
      hk_oq_set_latest_submit(s, s->prev_queue, s->prev_point);
      /* Last, so that whoever sees this count finds the change as well, but
       * before the queue uses the point again (hk_oq_latest_signalled()). */
      p_atomic_inc(&s->forgotten);
   }
}

/* The latest submission that ended query, point 0 if there is none.
 *
 * To trust a mark, read the mark first and then this. A submission is noted
 * before the kernel gets it, so a reader that sees the mark it wrote also
 * finds the submission here. In the other order, point 0 only says that
 * nothing was submitted yet: the submission and its mark may both come before
 * the reader gets to the mark. */
static struct hk_oq_submit
hk_oq_latest_submit(struct hk_query_pool *pool, uint32_t query)
{
   struct hk_oq_submit *s = &pool->oq_submit[query];
   struct hk_oq_submit latest = {0};
   uint32_t seq;
   do {
      seq = p_atomic_read(&s->seq);
      latest.point = p_atomic_read(&s->point);
      latest.queue = p_atomic_read(&s->queue);
   } while ((seq & 1) || seq != p_atomic_read(&s->seq));
   return latest;
}

/* Whether a submission is known to be complete, without asking the kernel.
 * Timeline values only grow, so a point at or below one this queue has been
 * seen to reach is complete: one syncobj wait per submission, not one per
 * query read. */
static bool
hk_oq_submit_signalled(struct hk_oq_submit s)
{
   return !s.point || s.point <= p_atomic_read(&s.queue->drm.signalled_value);
}

/* Look up the latest submission that ended query, and return whether it is
 * known to be complete. *forgotten is how many were forgotten before that.
 *
 * Once a submission is forgotten, its queue uses the point again for other
 * work. That may complete while the submission before the forgotten one still
 * runs, so a point that was reached only counts if nothing was forgotten since
 * the lookup. The count changes before the queue can use the point again:
 * whoever sees that work complete also sees the new count, if it reads the
 * count afterwards. */
static bool
hk_oq_latest_signalled(struct hk_query_pool *pool, uint32_t query,
                       struct hk_oq_submit *latest, uint32_t *forgotten)
{
   struct hk_oq_submit *s = &pool->oq_submit[query];
   do {
      *forgotten = p_atomic_read(&s->forgotten);
      *latest = hk_oq_latest_submit(pool, query);
      if (!hk_oq_submit_signalled(*latest))
         return false;
   } while (p_atomic_read(&s->forgotten) != *forgotten);
   return true;
}

struct hk_pending_query_stamp {
   uint32_t handle;
   uint64_t offset_B;
   struct hk_queue *queue;
   uint64_t point;
};

struct hk_pending_query_access {
   /* 0 denotes an untracked wildcard access (conflicts with every pool/range
    * until point completes on queue). */
   uint32_t handle;
   uint64_t start_B;
   uint64_t end_B;
   struct hk_queue *queue;
   uint64_t point;
};

/* The conflict scan is linear: every pending stamp is compared with every
 * range of the stream, without the hash index. This caps that work at a fixed
 * number of comparisons under dev->query_stamps.lock. A stream whose scan
 * would exceed it fails closed: it gets no NO_QUERY_ACCESS, as if it
 * conflicted. */
#define HK_QUERY_STAMPS_CONFLICT_BUDGET 4096u

static size_t
hk_query_stamps_next_prune_threshold(size_t count)
{
   /* Double while small for O(1) amortized pruning, but cap linear growth
    * above 512 entries so retired stamps cannot accumulate past
    * HK_QUERY_STAMPS_CONFLICT_BUDGET and force false fail-closed conflicts. */
   return MIN2(MAX2(64u, count * 2), count + 512u);
}

void
hk_query_stamps_init(struct hk_device *dev)
{
   simple_mtx_init(&dev->query_stamps.lock, mtx_plain);
   dev->query_stamps.pending = UTIL_DYNARRAY_INIT;
   dev->query_stamps.slot_index = NULL;
   dev->query_stamps.slot_cap = 0;
   dev->query_stamps.prune_threshold = 64;
   dev->query_stamps.updates_since_prune = 0;
   dev->query_stamps.pending_count = 0;
   dev->query_stamps.pending_handle_mask = 0;
   dev->query_stamps.oom = false;
   dev->query_stamps.has_unaligned_stamp = false;
   dev->query_stamps.stamp_queues_overflow = false;
   dev->query_stamps.stamp_queue_count = 0;
   dev->query_stamps.gpu_access = UTIL_DYNARRAY_INIT;
   dev->query_stamps.gpu_access_prune_threshold = 64;
   dev->query_stamps.gpu_access_updates_since_prune = 0;
   dev->query_stamps.gpu_access_count = 0;
   dev->query_stamps.gpu_access_oom = false;
   memset(dev->query_stamps.gpu_access_hint, 0,
          sizeof(dev->query_stamps.gpu_access_hint));
   dev->query_stamps.ready = true;
}

void
hk_query_stamps_finish(struct hk_device *dev)
{
   if (!dev->query_stamps.ready)
      return;
   free(dev->query_stamps.slot_index);
   dev->query_stamps.slot_index = NULL;
   dev->query_stamps.slot_cap = 0;
   util_dynarray_fini(&dev->query_stamps.pending);
   util_dynarray_fini(&dev->query_stamps.gpu_access);
   simple_mtx_destroy(&dev->query_stamps.lock);
   dev->query_stamps.ready = false;
}

static uint64_t
hk_query_stamp_hash(uint32_t handle, uint64_t offset_B,
                    const struct hk_queue *queue)
{
   uint64_t h = (uint64_t)handle * UINT64_C(0x9e3779b97f4a7c15);
   h ^= offset_B + UINT64_C(0xbf58476d1ce4e5b9) + (h << 6) + (h >> 2);
   h ^= (uint64_t)(uintptr_t)queue + UINT64_C(0x94d049bb133111eb) +
        (h << 6) + (h >> 2);
   h ^= h >> 30;
   h *= UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 27;
   h *= UINT64_C(0x94d049bb133111eb);
   h ^= h >> 31;
   return h;
}

static void
hk_query_stamps_note_queue_locked(struct hk_device *dev, struct hk_queue *queue)
{
   if (!queue || dev->query_stamps.stamp_queues_overflow)
      return;
   for (uint32_t i = 0; i < dev->query_stamps.stamp_queue_count; ++i) {
      if (dev->query_stamps.stamp_queues[i] == queue)
         return;
   }
   if (dev->query_stamps.stamp_queue_count <
       ARRAY_SIZE(dev->query_stamps.stamp_queues)) {
      dev->query_stamps.stamp_queues[dev->query_stamps.stamp_queue_count++] =
         queue;
   } else {
      dev->query_stamps.stamp_queues_overflow = true;
   }
}

static bool
hk_query_stamps_rebuild_index_locked(struct hk_device *dev, size_t min_entries)
{
   const struct hk_pending_query_stamp *entries =
      dev->query_stamps.pending.data;
   const size_t count = util_dynarray_num_elements(
      &dev->query_stamps.pending, struct hk_pending_query_stamp);
   const size_t target = MAX2(count, min_entries);

   dev->query_stamps.stamp_queue_count = 0;
   dev->query_stamps.stamp_queues_overflow = false;
   dev->query_stamps.has_unaligned_stamp = false;
   dev->query_stamps.pending_handle_mask = 0;

   if (target == 0) {
      if (dev->query_stamps.slot_index) {
         if (dev->query_stamps.slot_cap > 1024) {
            free(dev->query_stamps.slot_index);
            dev->query_stamps.slot_index = NULL;
            dev->query_stamps.slot_cap = 0;
         } else {
            memset(dev->query_stamps.slot_index, 0,
                   dev->query_stamps.slot_cap * sizeof(uint32_t));
         }
      }
      return true;
   }

   if (count >= UINT32_MAX || target > SIZE_MAX / 2) {
      __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
      return false;
   }

   size_t want_cap = 64;
   while (want_cap < target * 2) {
      if (want_cap > SIZE_MAX / 2) {
         __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
         return false;
      }
      want_cap *= 2;
   }

   if (want_cap > dev->query_stamps.slot_cap) {
      if (want_cap > SIZE_MAX / sizeof(uint32_t)) {
         __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
         return false;
      }
      uint32_t *new_index = calloc(want_cap, sizeof(uint32_t));
      if (!new_index) {
         __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
         return false;
      }
      free(dev->query_stamps.slot_index);
      dev->query_stamps.slot_index = new_index;
      dev->query_stamps.slot_cap = want_cap;
   } else if (dev->query_stamps.slot_cap > 1024 &&
              want_cap * 4 <= dev->query_stamps.slot_cap) {
      uint32_t *shrunk = calloc(want_cap, sizeof(uint32_t));
      if (shrunk) {
         free(dev->query_stamps.slot_index);
         dev->query_stamps.slot_index = shrunk;
         dev->query_stamps.slot_cap = want_cap;
      } else {
         memset(dev->query_stamps.slot_index, 0,
                dev->query_stamps.slot_cap * sizeof(uint32_t));
      }
   } else {
      memset(dev->query_stamps.slot_index, 0,
             dev->query_stamps.slot_cap * sizeof(uint32_t));
   }

   const size_t mask = dev->query_stamps.slot_cap - 1;
   uint32_t *index = dev->query_stamps.slot_index;
   for (size_t i = 0; i < count; ++i) {
      hk_query_stamps_note_queue_locked(dev, entries[i].queue);
      dev->query_stamps.pending_handle_mask |=
         BITFIELD64_BIT(entries[i].handle & 63u);
      if ((entries[i].offset_B & (sizeof(uint64_t) - 1u)) != 0)
         dev->query_stamps.has_unaligned_stamp = true;
      size_t pos = (size_t)hk_query_stamp_hash(
         entries[i].handle, entries[i].offset_B, entries[i].queue) & mask;
      while (index[pos] != 0)
         pos = (pos + 1) & mask;
      index[pos] = (uint32_t)(i + 1);
   }
   return true;
}

static struct hk_pending_query_stamp *
hk_query_stamps_find_locked(struct hk_device *dev, struct hk_queue *queue,
                            uint32_t handle, uint64_t offset_B)
{
   if (!dev->query_stamps.slot_cap)
      return NULL;

   struct hk_pending_query_stamp *entries = dev->query_stamps.pending.data;
   const size_t mask = dev->query_stamps.slot_cap - 1;
   const uint32_t *index = dev->query_stamps.slot_index;
   size_t pos = (size_t)hk_query_stamp_hash(handle, offset_B, queue) & mask;
   for (;;) {
      const uint32_t slot = index[pos];
      if (!slot)
         return NULL;
      struct hk_pending_query_stamp *e = &entries[slot - 1];
      if (e->handle == handle && e->offset_B == offset_B && e->queue == queue)
         return e;
      pos = (pos + 1) & mask;
   }
}

/* A stamp is published once its queue point is reached: the kernel writes a
 * command's timestamps before it signals the command's fence, and the queue
 * syncobj point waits for every command of its submission. */
static bool
hk_query_stamp_done_locked(struct hk_device *dev,
                           const struct hk_pending_query_stamp *e,
                           bool allow_query)
{
   if (e->point <= p_atomic_read(&e->queue->drm.signalled_value))
      return true;
   if (!allow_query)
      return false;

   uint64_t reached = 0;
   if (drmSyncobjQuery(dev->dev.fd, &e->queue->drm.syncobj, &reached, 1) == 0) {
      hk_queue_note_signalled(e->queue, reached);
      if (e->point <= reached)
         return true;
   }
   return false;
}

struct hk_query_queue_set {
   struct hk_queue *inline_buf[32];
   struct hk_queue **items;
   size_t count;
   size_t cap;
   bool oom;
};

static void
hk_query_queue_set_init(struct hk_query_queue_set *set)
{
   set->items = set->inline_buf;
   set->count = 0;
   set->cap = ARRAY_SIZE(set->inline_buf);
   set->oom = false;
}

static void
hk_query_queue_set_fini(struct hk_query_queue_set *set)
{
   if (set->items != set->inline_buf)
      free(set->items);
}

static bool
hk_query_queue_set_take(struct hk_query_queue_set *set, struct hk_queue *queue)
{
   for (size_t q = 0; q < set->count; ++q) {
      if (set->items[q] == queue)
         return false;
   }
   if (set->oom)
      return false;
   if (set->count == set->cap) {
      if (set->cap > SIZE_MAX / 2 / sizeof(*set->items)) {
         set->oom = true;
         return false;
      }
      const size_t new_cap = set->cap * 2;
      struct hk_queue **new_items = malloc(new_cap * sizeof(*new_items));
      if (!new_items) {
         set->oom = true;
         return false;
      }
      memcpy(new_items, set->items, set->count * sizeof(*new_items));
      if (set->items != set->inline_buf)
         free(set->items);
      set->items = new_items;
      set->cap = new_cap;
   }
   set->items[set->count++] = queue;
   return true;
}

static void
hk_query_stamps_prune_locked(struct hk_device *dev, bool query_queues,
                             struct hk_queue *skip_queue, uint64_t skip_point)
{
   struct hk_pending_query_stamp *entries = dev->query_stamps.pending.data;
   const size_t old_count = util_dynarray_num_elements(
      &dev->query_stamps.pending, struct hk_pending_query_stamp);
   size_t count = old_count;
   struct hk_query_queue_set queried;
   hk_query_queue_set_init(&queried);

   size_t i = 0;
   while (i < count) {
      bool allow_query = false;
      if (query_queues &&
          !(entries[i].queue == skip_queue && entries[i].point == skip_point) &&
          entries[i].point >
             p_atomic_read(&entries[i].queue->drm.signalled_value)) {
         allow_query = hk_query_queue_set_take(&queried, entries[i].queue);
      }

      if (hk_query_stamp_done_locked(dev, &entries[i], allow_query)) {
         entries[i] = entries[--count];
      } else {
         i++;
      }
   }
   hk_query_queue_set_fini(&queried);

   dev->query_stamps.pending.size =
      count * sizeof(struct hk_pending_query_stamp);
   __atomic_store_n(&dev->query_stamps.pending_count, (uint32_t)count,
                    __ATOMIC_RELEASE);
   dev->query_stamps.prune_threshold =
      hk_query_stamps_next_prune_threshold(count);
   dev->query_stamps.updates_since_prune = 0;
   if (count != old_count)
      hk_query_stamps_rebuild_index_locked(dev, count);
}

/* Drop the pending stamps of a destroyed pool (handle) or of a finished
 * queue: neither can be published to, or observed through, again. */
static void
hk_query_stamps_drop(struct hk_device *dev, uint32_t handle,
                     const struct hk_queue *queue)
{
   if (!dev->query_stamps.ready)
      return;

   simple_mtx_lock(&dev->query_stamps.lock);
   struct hk_pending_query_stamp *entries = dev->query_stamps.pending.data;
   const size_t old_count = util_dynarray_num_elements(
      &dev->query_stamps.pending, struct hk_pending_query_stamp);
   size_t count = old_count;
   size_t i = 0;
   while (i < count) {
      if ((handle && entries[i].handle == handle) ||
          (queue && entries[i].queue == queue))
         entries[i] = entries[--count];
      else
         i++;
   }
   dev->query_stamps.pending.size =
      count * sizeof(struct hk_pending_query_stamp);
   __atomic_store_n(&dev->query_stamps.pending_count, (uint32_t)count,
                    __ATOMIC_RELEASE);
   dev->query_stamps.prune_threshold =
      MIN2(dev->query_stamps.prune_threshold,
           hk_query_stamps_next_prune_threshold(count));
   dev->query_stamps.updates_since_prune = 0;
   if (count != old_count)
      hk_query_stamps_rebuild_index_locked(dev, count);
   else if (queue) {
      for (uint32_t qi = 0; qi < dev->query_stamps.stamp_queue_count; ++qi) {
         if (dev->query_stamps.stamp_queues[qi] == queue) {
            dev->query_stamps.stamp_queues[qi] =
               dev->query_stamps
                  .stamp_queues[--dev->query_stamps.stamp_queue_count];
            break;
         }
      }
   }

   struct hk_pending_query_access *accesses = dev->query_stamps.gpu_access.data;
   size_t acount = util_dynarray_num_elements(&dev->query_stamps.gpu_access,
                                              struct hk_pending_query_access);
   size_t ai = 0;
   while (ai < acount) {
      if ((handle && accesses[ai].handle == handle) ||
          (queue && accesses[ai].queue == queue))
         accesses[ai] = accesses[--acount];
      else
         ai++;
   }
   dev->query_stamps.gpu_access.size =
      acount * sizeof(struct hk_pending_query_access);
   __atomic_store_n(&dev->query_stamps.gpu_access_count, (uint32_t)acount,
                    __ATOMIC_RELEASE);
   dev->query_stamps.gpu_access_prune_threshold =
      MIN2(dev->query_stamps.gpu_access_prune_threshold,
           hk_query_stamps_next_prune_threshold(acount));
   dev->query_stamps.gpu_access_updates_since_prune = 0;
   simple_mtx_unlock(&dev->query_stamps.lock);
}

void
hk_query_stamps_unbind(struct hk_device *dev, uint32_t handle)
{
   if (handle)
      hk_query_stamps_drop(dev, handle, NULL);
}

void
hk_query_stamps_clear_queue(struct hk_device *dev, struct hk_queue *queue)
{
   hk_query_stamps_drop(dev, 0, queue);
}

static bool
hk_query_stamp_overlaps_cs(const struct hk_pending_query_stamp *e,
                           const struct hk_cs *cs)
{
   const uint64_t stamp_start = e->offset_B;
   const uint64_t stamp_end = stamp_start + sizeof(uint64_t);

   util_dynarray_foreach(&cs->query_access_ranges, struct hk_query_access_range,
                         r) {
      if (r->handle == e->handle && stamp_start < r->end_B &&
          r->start_B < stamp_end)
         return true;
   }
   return false;
}

/* Whether cs may touch a query word whose host publication is still pending,
 * so it must not get DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS. True whenever the
 * answer is unknown. A stream with no recorded words cannot conflict,
 * whether or not it copies or resets queries (query_access). */
bool
hk_query_stamps_conflict(struct hk_device *dev, struct hk_queue *queue,
                         uint64_t current_point, const struct hk_cs *cs)
{
   if (!(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS))
      return true;
   if (!dev->query_stamps.ready || cs->query_access_untracked)
      return true;
   if (!cs->query_access_ranges.size)
      return false;

   if (__atomic_load_n(&dev->query_stamps.pending_count, __ATOMIC_ACQUIRE) == 0 &&
       !__atomic_load_n(&dev->query_stamps.oom, __ATOMIC_ACQUIRE))
      return false;

   const size_t range_count = util_dynarray_num_elements(
      &cs->query_access_ranges, struct hk_query_access_range);

   /* Build a 64-bit bloom mask of the pool handles this stream touches and
    * count the 8-byte-aligned query words covered outside the lock so disjoint
    * pools reject in O(1) and small ranges probe slot_index in O(words * queues)
    * instead of linearly scanning thousands of in-flight timestamps. */
   uint64_t handle_mask = 0;
   uint64_t total_words = 0;
   util_dynarray_foreach(&cs->query_access_ranges, struct hk_query_access_range,
                         r) {
      if (r->start_B >= r->end_B)
         continue;
      handle_mask |= BITFIELD64_BIT(r->handle & 63u);
      const uint64_t first_off =
         r->start_B & ~(uint64_t)(sizeof(uint64_t) - 1u);
      const uint64_t last_off =
         (r->end_B - 1u) & ~(uint64_t)(sizeof(uint64_t) - 1u);
      const uint64_t n_words =
         ((last_off - first_off) / sizeof(uint64_t)) + 1u;
      if (total_words <= HK_QUERY_STAMPS_CONFLICT_BUDGET) {
         total_words = n_words > HK_QUERY_STAMPS_CONFLICT_BUDGET - total_words
                          ? HK_QUERY_STAMPS_CONFLICT_BUDGET + 1u
                          : total_words + n_words;
      }
   }
   if (!total_words)
      return false;

   simple_mtx_lock(&dev->query_stamps.lock);
   if (dev->query_stamps.oom) {
      simple_mtx_unlock(&dev->query_stamps.lock);
      return true;
   }

   struct hk_pending_query_stamp *entries = dev->query_stamps.pending.data;
   const size_t count = util_dynarray_num_elements(
      &dev->query_stamps.pending, struct hk_pending_query_stamp);
   if (!count || !(handle_mask & dev->query_stamps.pending_handle_mask)) {
      simple_mtx_unlock(&dev->query_stamps.lock);
      return false;
   }

   /* Keep conflict checks read-only on pending[] and slot_index[]: entry
    * retirement and O(N) hash-table rebuilds belong in the amortized prune
    * path so conflict checks stay bounded under the lock. */
   struct hk_query_queue_set queried;
   hk_query_queue_set_init(&queried);
   bool conflict = false;

   const uint32_t n_queues = dev->query_stamps.stamp_queue_count;
   const bool use_hash_lookup =
      !dev->query_stamps.has_unaligned_stamp &&
      !dev->query_stamps.stamp_queues_overflow &&
      dev->query_stamps.slot_cap > 0 && n_queues > 0 &&
      total_words <= 256u &&
      total_words * (uint64_t)n_queues <= HK_QUERY_STAMPS_CONFLICT_BUDGET &&
      (count > 16u || total_words * (uint64_t)n_queues < count);

   if (use_hash_lookup) {
      util_dynarray_foreach(&cs->query_access_ranges,
                            struct hk_query_access_range, r) {
         if (r->start_B >= r->end_B)
            continue;
         const uint64_t first_off =
            r->start_B & ~(uint64_t)(sizeof(uint64_t) - 1u);
         const uint64_t last_off =
            (r->end_B - 1u) & ~(uint64_t)(sizeof(uint64_t) - 1u);
         for (uint64_t off = first_off;; off += sizeof(uint64_t)) {
            for (uint32_t qi = 0; qi < n_queues; ++qi) {
               struct hk_queue *sq = dev->query_stamps.stamp_queues[qi];
               struct hk_pending_query_stamp *e =
                  hk_query_stamps_find_locked(dev, sq, r->handle, off);
               if (!e)
                  continue;
               const bool same_submit =
                  e->queue == queue && e->point == current_point;
               if (same_submit) {
                  conflict = true;
                  break;
               }
               if (e->point <= p_atomic_read(&e->queue->drm.signalled_value))
                  continue;
               bool allow_query = hk_query_queue_set_take(&queried, e->queue);
               if (!hk_query_stamp_done_locked(dev, e, allow_query)) {
                  conflict = true;
                  break;
               }
            }
            if (conflict || off == last_off)
               break;
         }
         if (conflict)
            break;
      }
   } else {
      size_t work = 0;
      for (size_t i = 0; i < count; ++i) {
         const bool same_submit =
            entries[i].queue == queue && entries[i].point == current_point;
         if (!(handle_mask & BITFIELD64_BIT(entries[i].handle & 63u)) ||
             (!same_submit &&
              entries[i].point <=
                 p_atomic_read(&entries[i].queue->drm.signalled_value))) {
            if (++work > HK_QUERY_STAMPS_CONFLICT_BUDGET) {
               conflict = true;
               break;
            }
            continue;
         }
         if (work + range_count > HK_QUERY_STAMPS_CONFLICT_BUDGET) {
            conflict = true;
            break;
         }
         work += range_count;
         if (!hk_query_stamp_overlaps_cs(&entries[i], cs))
            continue;
         if (same_submit) {
            conflict = true;
            break;
         }
         bool allow_query = hk_query_queue_set_take(&queried, entries[i].queue);
         if (!hk_query_stamp_done_locked(dev, &entries[i], allow_query)) {
            conflict = true;
            break;
         }
      }
   }
   hk_query_queue_set_fini(&queried);
   simple_mtx_unlock(&dev->query_stamps.lock);
   return conflict;
}

static void
hk_query_stamps_note_one_locked(struct hk_device *dev, struct hk_queue *queue,
                                uint64_t point, uint32_t handle,
                                uint64_t offset_B)
{
   if (!handle || dev->query_stamps.oom)
      return;

   struct hk_pending_query_stamp *existing =
      hk_query_stamps_find_locked(dev, queue, handle, offset_B);
   if (existing) {
      if (point > existing->point)
         existing->point = point;
      /* Fixed-size query pools reuse existing slots every frame. Without
       * amortized pruning on reuse, once pending[] has grown past
       * HK_QUERY_STAMPS_CONFLICT_BUDGET (e.g. after a startup burst), retired
       * entries stay wedged above the budget forever and force every
       * conflict check to fail closed. */
      size_t count = util_dynarray_num_elements(
         &dev->query_stamps.pending, struct hk_pending_query_stamp);
      if (count >= HK_QUERY_STAMPS_CONFLICT_BUDGET / 2 &&
          ++dev->query_stamps.updates_since_prune >= MAX2(128u, count / 16)) {
         hk_query_stamps_prune_locked(dev, true, queue, point);
      }
      return;
   }

   size_t count = util_dynarray_num_elements(&dev->query_stamps.pending,
                                             struct hk_pending_query_stamp);
   if (count >= dev->query_stamps.prune_threshold) {
      hk_query_stamps_prune_locked(dev, true, queue, point);
      count = util_dynarray_num_elements(&dev->query_stamps.pending,
                                         struct hk_pending_query_stamp);
   }

   if (count >= UINT32_MAX - 1) {
      __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
      return;
   }

   if (!dev->query_stamps.slot_cap ||
       (count + 1) * 2 > dev->query_stamps.slot_cap) {
      if (!hk_query_stamps_rebuild_index_locked(dev, count + 1))
         return;
   }

   struct hk_pending_query_stamp *slot = util_dynarray_grow_bytes(
      &dev->query_stamps.pending, 1, sizeof(*slot));
   if (!slot) {
      __atomic_store_n(&dev->query_stamps.oom, true, __ATOMIC_RELEASE);
      return;
   }

   *slot = (struct hk_pending_query_stamp){
      .handle = handle,
      .offset_B = offset_B,
      .queue = queue,
      .point = point,
   };
   hk_query_stamps_note_queue_locked(dev, queue);
   dev->query_stamps.pending_handle_mask |= BITFIELD64_BIT(handle & 63u);
   if ((offset_B & (sizeof(uint64_t) - 1u)) != 0)
      dev->query_stamps.has_unaligned_stamp = true;

   const size_t mask = dev->query_stamps.slot_cap - 1;
   uint32_t *index = dev->query_stamps.slot_index;
   size_t pos = (size_t)hk_query_stamp_hash(handle, offset_B, queue) & mask;
   while (index[pos] != 0)
      pos = (pos + 1) & mask;
   index[pos] = (uint32_t)(count + 1);
   __atomic_store_n(&dev->query_stamps.pending_count, (uint32_t)(count + 1),
                    __ATOMIC_RELEASE);
}

void
hk_query_stamps_note_req(struct hk_device *dev, struct hk_queue *queue,
                         uint64_t point, uint32_t handle, uint32_t offset_B)
{
   if (!handle || !dev->query_stamps.ready ||
       !(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS))
      return;

   simple_mtx_lock(&dev->query_stamps.lock);
   hk_query_stamps_note_one_locked(dev, queue, point, handle, offset_B);
   simple_mtx_unlock(&dev->query_stamps.lock);
}

static bool
hk_query_gpu_access_done_locked(struct hk_device *dev,
                                const struct hk_pending_query_access *a,
                                bool allow_query)
{
   if (a->point <= p_atomic_read(&a->queue->drm.signalled_value))
      return true;
   if (!allow_query)
      return false;

   uint64_t reached = 0;
   if (drmSyncobjQuery(dev->dev.fd, &a->queue->drm.syncobj, &reached, 1) == 0) {
      hk_queue_note_signalled(a->queue, reached);
      if (a->point <= reached)
         return true;
   }
   return false;
}

static void
hk_query_gpu_access_prune_locked(struct hk_device *dev, bool query_queues,
                                 struct hk_queue *skip_queue,
                                 uint64_t skip_point)
{
   struct hk_pending_query_access *entries = dev->query_stamps.gpu_access.data;
   size_t count = util_dynarray_num_elements(&dev->query_stamps.gpu_access,
                                             struct hk_pending_query_access);
   struct hk_query_queue_set queried;
   hk_query_queue_set_init(&queried);

   size_t i = 0;
   while (i < count) {
      bool allow_query = false;
      if (query_queues &&
          !(entries[i].queue == skip_queue && entries[i].point == skip_point) &&
          entries[i].point >
             p_atomic_read(&entries[i].queue->drm.signalled_value)) {
         allow_query = hk_query_queue_set_take(&queried, entries[i].queue);
      }

      if (hk_query_gpu_access_done_locked(dev, &entries[i], allow_query)) {
         entries[i] = entries[--count];
      } else {
         i++;
      }
   }
   hk_query_queue_set_fini(&queried);

   dev->query_stamps.gpu_access.size =
      count * sizeof(struct hk_pending_query_access);
   __atomic_store_n(&dev->query_stamps.gpu_access_count, (uint32_t)count,
                    __ATOMIC_RELEASE);
   dev->query_stamps.gpu_access_prune_threshold =
      hk_query_stamps_next_prune_threshold(count);
   dev->query_stamps.gpu_access_updates_since_prune = 0;
}

/* Collapse live GPU query accesses sharing (handle, queue) into a single
 * conservative bounding range when live count reaches the scan budget, so
 * pathological bursts never wedge host-reset checks permanently. */
static void
hk_query_gpu_access_collapse_locked(struct hk_device *dev)
{
   struct hk_pending_query_access *entries = dev->query_stamps.gpu_access.data;
   const size_t count = util_dynarray_num_elements(
      &dev->query_stamps.gpu_access, struct hk_pending_query_access);
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      size_t j = 0;
      for (; j < out; ++j) {
         if (entries[j].handle == entries[i].handle &&
             entries[j].queue == entries[i].queue) {
            entries[j].start_B = MIN2(entries[j].start_B, entries[i].start_B);
            entries[j].end_B = MAX2(entries[j].end_B, entries[i].end_B);
            entries[j].point = MAX2(entries[j].point, entries[i].point);
            break;
         }
      }
      if (j == out)
         entries[out++] = entries[i];
   }
   dev->query_stamps.gpu_access.size =
      out * sizeof(struct hk_pending_query_access);
   __atomic_store_n(&dev->query_stamps.gpu_access_count, (uint32_t)out,
                    __ATOMIC_RELEASE);
   dev->query_stamps.gpu_access_prune_threshold =
      hk_query_stamps_next_prune_threshold(out);
   dev->query_stamps.gpu_access_updates_since_prune = 0;
}

static inline uint32_t
hk_query_gpu_access_hint_bucket(uint32_t handle, const struct hk_queue *queue,
                                uint64_t start_B, uint64_t end_B)
{
   uint64_t h = (uint64_t)handle * UINT64_C(0x9e3779b97f4a7c15);
   h ^= start_B + UINT64_C(0xbf58476d1ce4e5b9) + (h << 6) + (h >> 2);
   h ^= end_B + UINT64_C(0x94d049bb133111eb) + (h << 6) + (h >> 2);
   h ^= (uint64_t)(uintptr_t)queue + (h << 6) + (h >> 2);
   h ^= h >> 30;
   h *= UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 27;
   /* 2-way bucket index in [0, 510], even-aligned. */
   return (uint32_t)(h & (ARRAY_SIZE(((struct hk_device *)0)->query_stamps.gpu_access_hint) - 2u));
}

static void
hk_query_stamps_note_gpu_access_locked(struct hk_device *dev,
                                       struct hk_queue *queue, uint64_t point,
                                       uint32_t handle, uint64_t start_B,
                                       uint64_t end_B)
{
   if (dev->query_stamps.gpu_access_oom || (!handle && start_B >= end_B))
      return;
   if (handle && start_B >= end_B)
      return;

   struct hk_pending_query_access *entries = dev->query_stamps.gpu_access.data;
   size_t count = util_dynarray_num_elements(&dev->query_stamps.gpu_access,
                                             struct hk_pending_query_access);

   /* Deduplicate exact (handle, queue, range) or untracked (0, queue) entries
    * in place to keep steady-state fixed-pool reuse O(1) without growth.
    * Tracked entries probe the 2-way hint table in O(1) instead of linearly
    * scanning 64 entries on every submit. */
   uint32_t hint_bucket = 0;
   if (likely(handle != 0)) {
      hint_bucket =
         hk_query_gpu_access_hint_bucket(handle, queue, start_B, end_B);
      for (unsigned w = 0; w < 2; ++w) {
         const uint32_t raw = dev->query_stamps.gpu_access_hint[hint_bucket + w];
         if (raw && (size_t)(raw - 1u) < count) {
            struct hk_pending_query_access *e = &entries[raw - 1u];
            if (e->handle == handle && e->queue == queue &&
                e->start_B == start_B && e->end_B == end_B) {
               if (point > e->point)
                  e->point = point;
               if (count >= HK_QUERY_STAMPS_CONFLICT_BUDGET / 2 &&
                   ++dev->query_stamps.gpu_access_updates_since_prune >=
                      MAX2(128u, count / 16)) {
                  hk_query_gpu_access_prune_locked(dev, true, queue, point);
               }
               return;
            }
         }
      }
   } else {
      for (size_t i = count; i > 0; --i) {
         struct hk_pending_query_access *e = &entries[i - 1];
         if (e->handle == 0 && e->queue == queue) {
            if (point > e->point)
               e->point = point;
            if (count >= HK_QUERY_STAMPS_CONFLICT_BUDGET / 2 &&
                ++dev->query_stamps.gpu_access_updates_since_prune >=
                   MAX2(128u, count / 16)) {
               hk_query_gpu_access_prune_locked(dev, true, queue, point);
            }
            return;
         }
      }
   }

   if (count >= dev->query_stamps.gpu_access_prune_threshold) {
      hk_query_gpu_access_prune_locked(dev, true, queue, point);
      count = util_dynarray_num_elements(&dev->query_stamps.gpu_access,
                                         struct hk_pending_query_access);
   }

   if (count >= HK_QUERY_STAMPS_CONFLICT_BUDGET) {
      hk_query_gpu_access_collapse_locked(dev);
      count = util_dynarray_num_elements(&dev->query_stamps.gpu_access,
                                         struct hk_pending_query_access);
   }

   if (count >= UINT32_MAX - 1) {
      __atomic_store_n(&dev->query_stamps.gpu_access_oom, true,
                       __ATOMIC_RELEASE);
      return;
   }

   struct hk_pending_query_access *slot = util_dynarray_grow_bytes(
      &dev->query_stamps.gpu_access, 1, sizeof(*slot));
   if (!slot) {
      __atomic_store_n(&dev->query_stamps.gpu_access_oom, true,
                       __ATOMIC_RELEASE);
      return;
   }

   *slot = (struct hk_pending_query_access){
      .handle = handle,
      .start_B = start_B,
      .end_B = end_B,
      .queue = queue,
      .point = point,
   };
   if (likely(handle != 0)) {
      dev->query_stamps.gpu_access_hint[hint_bucket + 1] =
         dev->query_stamps.gpu_access_hint[hint_bucket];
      dev->query_stamps.gpu_access_hint[hint_bucket] = (uint32_t)(count + 1);
   }
   __atomic_store_n(&dev->query_stamps.gpu_access_count, (uint32_t)(count + 1),
                    __ATOMIC_RELEASE);
}

static bool
hk_query_range_overlaps_resets(uint32_t handle, uint64_t start_B,
                               uint64_t end_B,
                               const struct hk_ts_query_reset *resets,
                               unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_query_pool *pool = resets[i].pool;
      if (pool->handle != handle)
         continue;
      const uint64_t r_start =
         pool->query_start + (uint64_t)resets[i].first_query * pool->query_stride;
      const uint64_t r_end =
         r_start + (uint64_t)resets[i].query_count * pool->query_stride;
      if (start_B < r_end && r_start < end_B)
         return true;
   }
   return false;
}

/* Whether any in-flight kernel timestamp write (WAW) or GPU query memory
 * access such as vkCmdCopyQueryPoolResults / libagx_copy_timestamps /
 * libagx_reset_query / event synchronization (WAR/WAW) on any queue overlaps
 * resets[0..count-1]. Fails closed whenever the answer is unknown. */
bool
hk_query_stamps_host_reset_conflict(struct hk_device *dev,
                                    const struct hk_ts_query_reset *resets,
                                    unsigned count,
                                    enum hk_host_qreset_conflict *reason_out)
{
   if (reason_out)
      *reason_out = HK_HOST_QRESET_OK;
   if (!count)
      return false;

   if (!(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS) ||
       !dev->query_stamps.ready) {
      if (reason_out)
         *reason_out = HK_HOST_QRESET_CONFLICT_UNAVAILABLE;
      return true;
   }

   uint64_t handle_mask = 0;
   uint64_t total_queries = 0;
   bool hash_lookup_layout_ok = true;
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_query_pool *pool = resets[i].pool;
      if (!pool || pool->vk.query_type != VK_QUERY_TYPE_TIMESTAMP ||
          !pool->handle || !resets[i].query_count ||
          !hk_query_range_valid(pool, resets[i].first_query,
                                resets[i].query_count)) {
         if (reason_out)
            *reason_out = HK_HOST_QRESET_CONFLICT_UNAVAILABLE;
         return true;
      }
      if (pool->query_start != 0 || pool->query_stride != sizeof(uint64_t))
         hash_lookup_layout_ok = false;
      if (total_queries <= HK_QUERY_STAMPS_CONFLICT_BUDGET)
         total_queries += resets[i].query_count;
      handle_mask |= BITFIELD64_BIT(pool->handle & 63u);
   }

   if (__atomic_load_n(&dev->query_stamps.pending_count, __ATOMIC_ACQUIRE) == 0 &&
       !__atomic_load_n(&dev->query_stamps.oom, __ATOMIC_ACQUIRE) &&
       __atomic_load_n(&dev->query_stamps.gpu_access_count,
                       __ATOMIC_ACQUIRE) == 0 &&
       !__atomic_load_n(&dev->query_stamps.gpu_access_oom, __ATOMIC_ACQUIRE))
      return false;

   simple_mtx_lock(&dev->query_stamps.lock);
   if (dev->query_stamps.oom || dev->query_stamps.gpu_access_oom) {
      simple_mtx_unlock(&dev->query_stamps.lock);
      if (reason_out)
         *reason_out = HK_HOST_QRESET_CONFLICT_UNAVAILABLE;
      return true;
   }

   struct hk_query_queue_set queried;
   hk_query_queue_set_init(&queried);
   bool conflict = false;
   enum hk_host_qreset_conflict reason = HK_HOST_QRESET_OK;
   size_t work = 0;

   size_t stamp_count = util_dynarray_num_elements(
      &dev->query_stamps.pending, struct hk_pending_query_stamp);
   const uint32_t n_queues = dev->query_stamps.stamp_queue_count;
   /* Fast O(total_queries * n_queues) hash-indexed probe via slot_index:
    * avoids blowing HK_QUERY_STAMPS_CONFLICT_BUDGET when a workload keeps
    * thousands of unrelated timestamp slots live in flight (e.g. UE5/DX12
    * ring pools with 4096+ queries) while resetting 1-24 slots. */
   const bool use_hash_lookup =
      stamp_count > 0 && hash_lookup_layout_ok &&
      !dev->query_stamps.has_unaligned_stamp &&
      !dev->query_stamps.stamp_queues_overflow &&
      dev->query_stamps.slot_cap > 0 && n_queues > 0 &&
      total_queries <= 256u &&
      total_queries * (uint64_t)n_queues <= HK_QUERY_STAMPS_CONFLICT_BUDGET;

   if (use_hash_lookup) {
      for (unsigned i = 0; i < count && !conflict; ++i) {
         const struct hk_query_pool *pool = resets[i].pool;
         for (uint32_t q = 0; q < resets[i].query_count && !conflict; ++q) {
            const uint64_t offset_B =
               (uint64_t)(resets[i].first_query + q) * sizeof(uint64_t);
            for (uint32_t qi = 0; qi < n_queues; ++qi) {
               struct hk_queue *sq = dev->query_stamps.stamp_queues[qi];
               struct hk_pending_query_stamp *e = hk_query_stamps_find_locked(
                  dev, sq, pool->handle, offset_B);
               if (!e)
                  continue;
               if (e->point <= p_atomic_read(&e->queue->drm.signalled_value))
                  continue;
               bool allow_query = hk_query_queue_set_take(&queried, e->queue);
               if (!hk_query_stamp_done_locked(dev, e, allow_query)) {
                  conflict = true;
                  reason = HK_HOST_QRESET_CONFLICT_STAMP;
                  break;
               }
            }
         }
      }
   } else if (stamp_count > 0) {
      if (stamp_count > HK_QUERY_STAMPS_CONFLICT_BUDGET / 2) {
         hk_query_stamps_prune_locked(dev, true, NULL, 0);
         stamp_count = util_dynarray_num_elements(
            &dev->query_stamps.pending, struct hk_pending_query_stamp);
      }
      const struct hk_pending_query_stamp *stamps =
         dev->query_stamps.pending.data;
      for (size_t i = 0; i < stamp_count; ++i) {
         if (!(handle_mask & BITFIELD64_BIT(stamps[i].handle & 63u)) ||
             stamps[i].point <=
                p_atomic_read(&stamps[i].queue->drm.signalled_value)) {
            if (++work > HK_QUERY_STAMPS_CONFLICT_BUDGET) {
               conflict = true;
               reason = HK_HOST_QRESET_CONFLICT_BUDGET;
               break;
            }
            continue;
         }
         if (work + count > HK_QUERY_STAMPS_CONFLICT_BUDGET) {
            conflict = true;
            reason = HK_HOST_QRESET_CONFLICT_BUDGET;
            break;
         }
         work += count;
         if (!hk_query_range_overlaps_resets(
                stamps[i].handle, stamps[i].offset_B,
                stamps[i].offset_B + sizeof(uint64_t), resets, count))
            continue;
         bool allow_query = hk_query_queue_set_take(&queried, stamps[i].queue);
         if (!hk_query_stamp_done_locked(dev, &stamps[i], allow_query)) {
            conflict = true;
            reason = HK_HOST_QRESET_CONFLICT_STAMP;
            break;
         }
      }
   }

   if (!conflict) {
      size_t access_count = util_dynarray_num_elements(
         &dev->query_stamps.gpu_access, struct hk_pending_query_access);
      if (access_count > HK_QUERY_STAMPS_CONFLICT_BUDGET / 2) {
         hk_query_gpu_access_prune_locked(dev, true, NULL, 0);
         access_count = util_dynarray_num_elements(
            &dev->query_stamps.gpu_access, struct hk_pending_query_access);
      }
      const struct hk_pending_query_access *accesses =
         dev->query_stamps.gpu_access.data;
      for (size_t i = 0; i < access_count; ++i) {
         if (accesses[i].point <=
             p_atomic_read(&accesses[i].queue->drm.signalled_value)) {
            if (++work > HK_QUERY_STAMPS_CONFLICT_BUDGET) {
               conflict = true;
               reason = HK_HOST_QRESET_CONFLICT_BUDGET;
               break;
            }
            continue;
         }
         const bool untracked = accesses[i].handle == 0;
         if (!untracked &&
             !(handle_mask & BITFIELD64_BIT(accesses[i].handle & 63u))) {
            if (++work > HK_QUERY_STAMPS_CONFLICT_BUDGET) {
               conflict = true;
               reason = HK_HOST_QRESET_CONFLICT_BUDGET;
               break;
            }
            continue;
         }
         if (!untracked) {
            if (work + count > HK_QUERY_STAMPS_CONFLICT_BUDGET) {
               conflict = true;
               reason = HK_HOST_QRESET_CONFLICT_BUDGET;
               break;
            }
            work += count;
            if (!hk_query_range_overlaps_resets(
                   accesses[i].handle, accesses[i].start_B, accesses[i].end_B,
                   resets, count))
               continue;
         }
         bool allow_query =
            hk_query_queue_set_take(&queried, accesses[i].queue);
         if (!hk_query_gpu_access_done_locked(dev, &accesses[i], allow_query)) {
            conflict = true;
            reason = HK_HOST_QRESET_CONFLICT_GPU_ACCESS;
            break;
         }
      }
   }

   hk_query_queue_set_fini(&queried);
   simple_mtx_unlock(&dev->query_stamps.lock);
   if (reason_out)
      *reason_out = reason;
   return conflict;
}

static bool
hk_ts_qreset_ranges_valid(const struct hk_ts_query_reset *resets,
                          unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_ts_query_reset *r = &resets[i];
      if (!r->pool || r->pool->vk.query_type != VK_QUERY_TYPE_TIMESTAMP ||
          !r->pool->handle || r->pool->query_start != 0 ||
          r->pool->query_stride != sizeof(uint64_t) || !r->query_count ||
          !hk_query_range_valid(r->pool, r->first_query, r->query_count))
         return false;
      void *map = hk_query_pool_map(r->pool);
      if (!map || ((uintptr_t)map & (alignof(uint64_t) - 1u)) != 0)
         return false;
   }
   return true;
}

static bool
hk_cs_is_pure_ts_qreset_common(const struct hk_cs *cs, unsigned expected_count)
{
   if (!cs || cs->type != HK_CS_CDM || cs->sync.kind != HK_SYNC_QRESET ||
       !cs->query_access || cs->query_access_untracked ||
       cs->query_reset_pending || cs->ts_qreset_overflow ||
       cs->has_host_flush ||
       cs->stats.calls != 0 || cs->stats.cmds == 0 ||
       cs->stats.query_reset_dispatches != cs->stats.cmds ||
       cs->stats.query_reset_dispatches != expected_count ||
       cs->stats.query_copy_dispatches != 0 ||
       cs->timestamp.start.handle || cs->timestamp.end.handle ||
       cs->timestamp.vtx_end.handle || hk_cs_end_alias_count(cs) != 0 ||
       cs->imm_writes.size != 0 ||
       cs->imm_write_query_ranges.size != 0 || cs->imm_write_query_untracked ||
       cs->pending_indirect.size != 0 || cs->as_build ||
       cs->gen1_native_rq || cs->m5_native_rq || cs->uses_global_atomics ||
       cs->cdm_barrier_split || cs->calls_stream || cs->stream_linked ||
       cs->sync.heap_reset_only || cs->g18_dispatch_sealed)
      return false;

   return true;
}

bool
hk_cs_is_pure_ts_qreset(const struct hk_cs *cs)
{
   if (!cs)
      return false;
   const unsigned n =
      util_dynarray_num_elements(&cs->ts_qresets, struct hk_ts_query_reset);
   if (n == 0 || !hk_cs_is_pure_ts_qreset_common(cs, n))
      return false;
   return hk_ts_qreset_ranges_valid(cs->ts_qresets.data, n);
}

const struct hk_ts_query_reset *
hk_cmd_ts_qresets(const struct hk_cmd_buffer *cmd, unsigned *count_out)
{
   if (count_out)
      *count_out = 0;
   if (!cmd || !list_is_singular(&cmd->control_streams))
      return NULL;

   const struct hk_cs *cs =
      list_first_entry(&cmd->control_streams, struct hk_cs, node);
   const unsigned cs_count =
      util_dynarray_num_elements(&cs->ts_qresets, struct hk_ts_query_reset);
   if (cs_count > 0) {
      if (count_out)
         *count_out = cs_count;
      return cs->ts_qresets.data;
   }
   if (cmd->ts_qreset_inline_count > 0) {
      if (count_out)
         *count_out = cmd->ts_qreset_inline_count;
      return cmd->ts_qreset_inline;
   }
   return NULL;
}

bool
hk_cmd_is_pure_ts_qreset(const struct hk_cmd_buffer *cmd)
{
   if (!cmd || cmd->ts_qreset_overflow ||
       cmd->state.uses_events || cmd->uses_heap ||
       cmd->sync.pending_start_ts.handle || cmd->sync.lead_ts.handle ||
       cmd->sync.has_unordered_start_ts || cmd->sync.stamp_copy_count ||
       cmd->sync.host_flush_kinds || cmd->sync.att_barrier_vdm ||
       cmd->sync.cdm_ro_img_barrier_count ||
       cmd->state.deferred_clear_count || cmd->sync_pass_records.size != 0 ||
       cmd->oq_ends.size != 0 || cmd->render_pack.empty_resume ||
       cmd->render_pack.empty_suspend ||
       !list_is_singular(&cmd->control_streams))
      return false;

   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      for (unsigned k = 0; k < HK_SYNC_NUM_KINDS; ++k) {
         if (cmd->sync.req[k][sq].cut || cmd->sync.req[k][sq].prior)
            return false;
      }
   }

   const struct hk_cs *cs =
      list_first_entry(&cmd->control_streams, struct hk_cs, node);
   if (cs->sync.dep[HK_SYNC_VDM].cut != NULL ||
       cs->sync.dep[HK_SYNC_CDM].cut != NULL)
      return false;

   unsigned n = 0;
   const struct hk_ts_query_reset *resets = hk_cmd_ts_qresets(cmd, &n);
   if (!resets || n == 0 || !hk_cs_is_pure_ts_qreset_common(cs, n))
      return false;

   return hk_ts_qreset_ranges_valid(resets, n);
}

/* Host-side equivalent of LIBAGX_RESET_QUERY_1 for VK_QUERY_TYPE_TIMESTAMP:
 * writes aligned 64-bit LIBAGX_QUERY_UNAVAILABLE sentinels into the coherent
 * UMA timestamp BO followed by a release fence before any subsequent submit or
 * syncobj signal transfer. */
void
hk_host_reset_timestamp_queries(const struct hk_ts_query_reset *resets,
                                unsigned count)
{
   /* Bracket relaxed atomic 64-bit stores with release fences instead of
    * emitting a per-slot stlr barrier on ARM64 while preserving full release
    * ordering for concurrent host readers and subsequent submits. */
   __atomic_thread_fence(__ATOMIC_RELEASE);
   for (unsigned i = 0; i < count; ++i) {
      const struct hk_ts_query_reset *r = &resets[i];
      if (!r->pool || !r->query_count ||
          !hk_query_range_valid(r->pool, r->first_query, r->query_count))
         continue;
      char *pool_map = hk_query_pool_map(r->pool);
      if (!pool_map)
         continue;
      assert(r->pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP);
      assert(r->pool->query_start == 0 &&
             r->pool->query_stride == sizeof(uint64_t));
      uint64_t *slots =
         (uint64_t *)(pool_map + hk_query_offset(r->pool, r->first_query));
      for (uint32_t q = 0; q < r->query_count; ++q)
         __atomic_store_n(&slots[q], LIBAGX_QUERY_UNAVAILABLE,
                          __ATOMIC_RELAXED);
   }
   __atomic_thread_fence(__ATOMIC_RELEASE);
}

void
hk_query_stamps_note_cs(struct hk_device *dev, struct hk_queue *queue,
                        uint64_t point, const struct hk_cs *cs)
{
   if (!dev->query_stamps.ready ||
       !(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS))
      return;

   const unsigned alias_count = hk_cs_end_alias_count(cs);
   bool any_stamps = cs->timestamp.start.handle || cs->timestamp.end.handle ||
                     cs->timestamp.vtx_end.handle || alias_count > 0;
   if (!any_stamps && cs->type == HK_CS_VDM) {
      for (unsigned i = 0; i < ARRAY_SIZE(cs->oq_stamp); ++i) {
         if (cs->oq_stamp[i].handle) {
            any_stamps = true;
            break;
         }
      }
   }
   const bool any_gpu_access =
      (cs->type == HK_CS_CDM &&
       (cs->query_access_untracked || cs->query_access_ranges.size > 0)) ||
      cs->imm_write_query_untracked || cs->imm_write_query_ranges.size > 0;
   if (!any_stamps && !any_gpu_access)
      return;

   simple_mtx_lock(&dev->query_stamps.lock);
   if (any_stamps) {
      hk_query_stamps_note_one_locked(dev, queue, point,
                                      cs->timestamp.start.handle,
                                      cs->timestamp.start.offset_B);
      hk_query_stamps_note_one_locked(dev, queue, point,
                                      cs->timestamp.end.handle,
                                      cs->timestamp.end.offset_B);
      hk_query_stamps_note_one_locked(dev, queue, point,
                                      cs->timestamp.vtx_end.handle,
                                      cs->timestamp.vtx_end.offset_B);
      for (unsigned i = 0; i < alias_count; ++i) {
         const struct agx_timestamp_req *a = hk_cs_end_alias_get(cs, i);
         hk_query_stamps_note_one_locked(dev, queue, point, a->handle,
                                         a->offset_B);
      }
      if (cs->type == HK_CS_VDM) {
         for (unsigned i = 0; i < ARRAY_SIZE(cs->oq_stamp); ++i) {
            hk_query_stamps_note_one_locked(dev, queue, point,
                                            cs->oq_stamp[i].handle,
                                            cs->oq_stamp[i].offset_B);
         }
      }
   }
   if (any_gpu_access) {
      if ((cs->type == HK_CS_CDM && cs->query_access_untracked) ||
          cs->imm_write_query_untracked) {
         hk_query_stamps_note_gpu_access_locked(dev, queue, point, 0, 0,
                                                UINT64_MAX);
      } else {
         if (cs->type == HK_CS_CDM) {
            util_dynarray_foreach(&cs->query_access_ranges,
                                  struct hk_query_access_range, r) {
               hk_query_stamps_note_gpu_access_locked(dev, queue, point,
                                                      r->handle, r->start_B,
                                                      r->end_B);
            }
         }
         util_dynarray_foreach(&cs->imm_write_query_ranges,
                               struct hk_query_access_range, r) {
            hk_query_stamps_note_gpu_access_locked(dev, queue, point, r->handle,
                                                   r->start_B, r->end_B);
         }
      }
   }
   simple_mtx_unlock(&dev->query_stamps.lock);
}

void
hk_query_stamps_note_untracked_access(struct hk_device *dev,
                                      struct hk_queue *queue, uint64_t point)
{
   if (!dev->query_stamps.ready ||
       !(dev->dev.params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS))
      return;

   simple_mtx_lock(&dev->query_stamps.lock);
   hk_query_stamps_note_gpu_access_locked(dev, queue, point, 0, 0, UINT64_MAX);
   simple_mtx_unlock(&dev->query_stamps.lock);
}

/*
 * What a render counts (hk_query_counted_by_render()) reaches memory with its
 * end-of-render cache maintenance. The availability word is written by a
 * compute stream that the firmware starts once the render's fragment work is
 * done, which can be before that maintenance: the CPU then reads availability
 * 1 and a count of 0 that is right shortly after. The flush in that compute
 * stream (hk_cdm_publish_flush()) cannot be relied on for this: on the M5 Max,
 * about half of the fragment shader invocation counts still came too late.
 * The kernel signals a submission only after the maintenance of all its
 * renders, so a CPU read of such a result also requires the submission that
 * ended the query.
 *
 * This is the AGX3 firmware path: A18 Pro and M4 Pro both return early zero
 * occlusion counts. G13 and G14 read correct counts as soon as the
 * availability word is set (0 of 51,200 reads wrong, where the A18 Pro
 * got 31), so they keep that cheaper and earlier check alone.
 *
 * A wait also ends once the kernel marks the query for its retired render
 * (hk_cmd_end_query_stamped()): the result is final then, however long the
 * rest of the submission runs.
 *
 * A query that nothing submitted has ended is done at once, also for a wait.
 * That says nothing about a mark that is read afterwards
 * (hk_oq_latest_submit()).
 *
 * A submission is noted before the kernel gets it, and forgotten again if the
 * kernel does not (hk_query_forget_submit()). Nothing signals its point then,
 * until the queue happens to use it for other work, and that says nothing about
 * the query (hk_oq_latest_signalled()). Whether its point was reached or not, a
 * wait that finds a submission forgotten looks the latest one up again. It does
 * not do so for one that was only replaced: that one completes, and a query
 * that is submitted over and over could keep the wait going forever.
 *
 * pending is what a read of several queries found incomplete so far, zero at
 * first: queries of one submission share one syncobj query.
 */
static VkResult
hk_oq_submission_done(struct hk_device *dev, struct hk_query_pool *pool,
                      uint32_t query, bool wait, struct hk_oq_submit *pending,
                      bool *done)
{
   *done = true;
   if (!pool->oq_submit)
      return VK_SUCCESS;

   uint32_t forgotten;
   struct hk_oq_submit latest;
   if (hk_oq_latest_signalled(pool, query, &latest, &forgotten))
      return VK_SUCCESS;

   struct hk_queue *queue = latest.queue;
   uint64_t point = latest.point;

   /* A timeline reaches its points in order. */
   if (!wait && queue == pending->queue && point >= pending->point) {
      *done = false;
      return VK_SUCCESS;
   }

   uint32_t syncobj = queue->drm.syncobj;
   long sleep_ns = 10000;
   int done_fd = -1;
   VkResult result = VK_SUCCESS;

   /* Bounded waits so a lost device is noticed; a hung submission ends in
    * the kernel's own timeout. */
   for (;;) {
      /* Nothing signals the mark of a retired render. While it may still
       * come, sleep between looks at it and at the syncobj, as
       * hk_query_wait_for_available() does. A short syncobj wait would not
       * do: the kernel rounds it up to timer ticks, 1 to 2 ms at 1000 Hz.
       * Once the queued store has written its 1, only the submission is
       * left. */
      const uint64_t mark =
         wait && pool->avail_shift ? hk_query_available_value(pool, query) : 1;
      if (mark > 1)
         break;

      int64_t timeout =
         wait && mark ? (int64_t)os_time_get_absolute_timeout(100000000) : 0;
      /* WAIT_FOR_SUBMIT: the point is noted just before the submit ioctl. */
      int ret = drmSyncobjTimelineWait(dev->dev.fd, &syncobj, &point, 1,
                                       timeout,
                                       DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
                                       NULL);
      if (ret == 0) {
         hk_queue_note_signalled(queue, point);
      } else if (ret != -ETIME) {
         result =
            vk_device_set_lost(&dev->vk, "query submission wait: %d", ret);
         break;
      } else if (!wait) {
         *pending = (struct hk_oq_submit){.queue = queue, .point = point};
         *done = false;
         break;
      } else {
         result = vk_device_check_status(&dev->vk);
         if (result != VK_SUCCESS)
            break;
      }

      /* Also if the point was reached: other work may have reached it. */
      if (p_atomic_read(&pool->oq_submit[query].forgotten) != forgotten) {
         if (hk_oq_latest_signalled(pool, query, &latest, &forgotten))
            break;

         /* The eventfd waits for the submission before. */
         if (done_fd >= 0)
            close(done_fd);
         done_fd = -1;
         queue = latest.queue;
         point = latest.point;
         syncobj = queue->drm.syncobj;
         continue;
      }
      if (ret == 0)
         break;

      if (!mark) {
         /* The submission ends the sleep when it completes, also if the
          * kernel does not have it yet. No flags: WAIT_AVAILABLE would end
          * every sleep once the kernel has it. */
         if (done_fd == -1) {
            done_fd = eventfd(0, EFD_CLOEXEC);
            if (done_fd < 0 ||
                drmSyncobjEventfd(dev->dev.fd, syncobj, point, done_fd, 0)) {
               if (done_fd >= 0)
                  close(done_fd);
               done_fd = -2;
            }
         }

         /* ppoll() ignores a negative fd and just sleeps. A signal handler
          * may end the sleep early, which only means another look. */
         struct pollfd pfd = {.fd = done_fd, .events = POLLIN};
         ppoll(&pfd, 1, &(struct timespec){.tv_nsec = sleep_ns}, NULL);
         sleep_ns = MIN2(sleep_ns * 2, 250000);
      }
   }

   if (done_fd >= 0)
      close(done_fd);
   return result;
}

/* Whether every queue has completed all the work submitted to it: nothing
 * waits in a submit thread and each queue timeline reached its last point. */
static bool
hk_queues_idle(struct hk_device *dev)
{
   if (dev->host_qcopy_enabled && p_atomic_read(&dev->host_qcopy_inflight) > 0)
      return false;

   vk_foreach_queue(vk_queue, &dev->vk) {
      struct hk_queue *queue = container_of(vk_queue, struct hk_queue, vk);

      mtx_lock(&vk_queue->submit.mutex);
      const bool queued = !list_is_empty(&vk_queue->submit.submits);
      mtx_unlock(&vk_queue->submit.mutex);
      if (queued)
         return false;

      if (queue->is_video_encode) {
         if (p_atomic_read(&queue->video_inflight) > 0)
            return false;
         continue;
      }

      const uint64_t submitted = p_atomic_read(&queue->drm.timeline_value);
      if (submitted <= p_atomic_read(&queue->drm.signalled_value))
         continue;

      uint64_t point = 0;
      if (!queue->drm.syncobj ||
          drmSyncobjQuery(dev->dev.fd, &queue->drm.syncobj, &point, 1))
         return false;
      hk_queue_note_signalled(queue, point);
      if (point < submitted)
         return false;
   }
   return true;
}

/* Wait until query becomes available. *never is set, with VK_SUCCESS, for a
 * query that no submitted work will make available.
 *
 * On M5 the kernel fails a command caught in another command's GPU recovery
 * as a victim: its fence completes with an error, the VM stays usable (its
 * status word stays zero; hk_check_status() loses the device otherwise),
 * and the command does not write the queries it would have ended or
 * timestamped. Vulkan only says a query that never becomes available "may"
 * lose the device (vkGetQueryPoolResults, VK_QUERY_RESULT_WAIT_BIT); losing
 * it here would turn the survivable victim into a device loss. So once
 * every queue is idle with the device intact, report the query unavailable
 * instead of waiting for the timeout. */
static VkResult
hk_query_wait_for_available(struct hk_device *dev, struct hk_query_pool *pool,
                            uint32_t query, bool *never)
{
   const uint64_t start_ns = os_time_get_nano();
   const uint64_t abs_timeout_ns = os_time_get_absolute_timeout(HK_QUERY_TIMEOUT);
   const uint64_t spin_deadline_ns = MIN2(start_ns + 20000ull, abs_timeout_ns);
   const bool victims = agx_chip_hal300_path(dev->dev.chip);
   uint64_t sleep_ns = 10000; /* 10 us initial backoff, capped at 250 us */
   uint64_t next_idle_check_ns = 0;

   *never = false;

   /* Short time-bounded CPU pause loop before checking device status or
    * sleeping so queries retiring within ~20 us avoid back-to-back
    * thrd_yield() / clock_gettime() / status-check overhead. */
   for (uint32_t spin = 0;; spin++) {
      if (hk_query_is_available(dev, pool, query))
         return VK_SUCCESS;

      if ((spin & 15u) == 15u && os_time_get_nano() >= spin_deadline_ns)
         break;
      /* Cap iterations so mock monotonic clocks advancing by 1 ns/call do not
       * spin excessively before checking device status. */
      if (spin >= 16384u)
         break;

#if defined(__aarch64__)
      __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
      __asm__ volatile("pause" ::: "memory");
#endif
   }

   for (;;) {
      if (hk_query_is_available(dev, pool, query))
         return VK_SUCCESS;

      VkResult status = vk_device_check_status(&dev->vk);
      if (status != VK_SUCCESS)
         return status;

      const uint64_t now_ns = os_time_get_nano();
      if (now_ns >= abs_timeout_ns)
         break;

      /* Rate-limit M5 recovery-victim idle probes so waiting does not hammer
       * vk_queue->submit.mutex and drmSyncobjQuery in a tight loop. */
      if (victims && now_ns >= next_idle_check_ns) {
         if (hk_queues_idle(dev)) {
            /* The last producer may have retired after the check above. */
            if (hk_query_is_available(dev, pool, query))
               return VK_SUCCESS;
            status = vk_device_check_status(&dev->vk);
            if (status != VK_SUCCESS)
               return status;

            mesa_logw_once("query %u became unavailable for good: all submitted "
                           "work completed without writing it (a command the "
                           "kernel failed as a recovery victim)", query);
            *never = true;
            return VK_SUCCESS;
         }
         next_idle_check_ns = now_ns + 500000; /* 500 us */
      }

      const uint64_t rem_ns = abs_timeout_ns - now_ns;
      const uint64_t delay_ns = MIN2(sleep_ns, rem_ns);
      struct timespec ts = {
         .tv_sec = (time_t)(delay_ns / 1000000000ull),
         .tv_nsec = (long)(delay_ns % 1000000000ull),
      };
      thrd_sleep(&ts, NULL);
      sleep_ns = MIN2(sleep_ns * 2, (uint64_t)250000);
   }

   if (hk_query_is_available(dev, pool, query))
      return VK_SUCCESS;

   return vk_device_set_lost(&dev->vk, "query timeout");
}

/* Brief bounded userspace poll for occlusion query retirement before sleeping
 * in hk_oq_submission_done(). Only returns true once the result is guaranteed
 * visible after end-of-render cache maintenance: either the kernel wrote a
 * retirement timestamp (> 1 in a 64-bit availability slot) or the query is
 * available and the submission recorded for it by then has already
 * signalled. */
static bool
hk_oq_spin_until_retired(struct hk_device *dev, struct hk_query_pool *pool,
                         uint32_t query)
{
   const uint64_t spin_deadline_ns = os_time_get_nano() + 20000ull;
   struct hk_oq_submit latest;
   uint32_t forgotten;

   for (uint32_t spin = 0; spin < 16384u; spin++) {
      if (pool->avail_shift && hk_query_available_value(pool, query) > 1)
         return true;

      /* The mark before the submission, see hk_oq_latest_submit(). */
      if (hk_query_is_available(dev, pool, query) &&
          hk_oq_latest_signalled(pool, query, &latest, &forgotten))
         return true;

      if ((spin & 15u) == 15u && os_time_get_nano() >= spin_deadline_ns)
         break;

#if defined(__aarch64__)
      __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
      __asm__ volatile("pause" ::: "memory");
#endif
   }

   return false;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetQueryPoolResults(VkDevice device, VkQueryPool queryPool,
                       uint32_t firstQuery, uint32_t queryCount,
                       size_t dataSize, void *pData, VkDeviceSize stride,
                       VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   if (!hk_query_type_supported(pool->vk.query_type) ||
       !hk_query_range_valid(pool, firstQuery, queryCount))
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   if (!queryCount)
      return vk_device_check_status(&dev->vk);

   const bool wait = (flags & VK_QUERY_RESULT_WAIT_BIT) != 0;
   if (hk_is_video_query_type(pool->vk.query_type)) {
      const uint32_t fb_count = hk_video_query_feedback_count(pool);
      const uint32_t extra =
         !!(flags & (VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                     VK_QUERY_RESULT_WITH_STATUS_BIT_KHR));
      const uint32_t word_count = fb_count + extra;
      const uint64_t word_size = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
      const uint64_t tuple_size = word_size * (uint64_t)word_count;
      if (!word_count || !pData || !hk_query_pool_map(pool) ||
          dataSize < tuple_size ||
          (queryCount > 1 &&
           stride > (dataSize - tuple_size) / (queryCount - 1)))
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      VkResult status = VK_SUCCESS;
      for (uint32_t i = 0; i < queryCount; i++) {
         const uint32_t query = firstQuery + i;
         bool available = hk_query_is_available(dev, pool, query);
         if (!available && wait) {
            bool never = false;
            VkResult wait_res =
               hk_query_wait_for_available(dev, pool, query, &never);
            if (wait_res != VK_SUCCESS)
               return wait_res;
            available = !never && hk_query_is_available(dev, pool, query);
         }
         void *dst = (char *)pData + (size_t)i * (size_t)stride;
         if (!hk_video_query_read_cpu(pool, query, dst, flags, available))
            status = VK_NOT_READY;
      }
      return status;
   }

   const uint32_t reports = hk_reports_per_query(pool);
   const uint64_t word_size = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
   const uint64_t tuple_size =
      word_size *
      ((uint64_t)reports + !!(flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
   static const uint64_t zeros[32] = {0};
   if (!reports || reports > ARRAY_SIZE(zeros) || !pData ||
       !hk_query_pool_map(pool) ||
       dataSize < tuple_size ||
       (queryCount > 1 && stride > (dataSize - tuple_size) / (queryCount - 1)))
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* If a pure host ts_alias job writing into this timestamp range already has
    * its GPU prerequisite signalled, wait for the host worker to finish
    * copying the aliased slots before polling availability without WAIT_BIT.
    * Never blocks while the GPU submission is still in flight. */
   if (pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP &&
       dev->host_qcopy_enabled && dev->ts_alias_pack_enabled && !wait &&
       unlikely(p_atomic_read(&dev->host_qcopy_inflight) > 0)) {
      bool any_unavail = false;
      for (uint32_t i = 0; i < queryCount; i++) {
         if (!hk_query_is_available(dev, pool, firstQuery + i)) {
            any_unavail = true;
            break;
         }
      }
      if (any_unavail) {
         const uint64_t start_B = hk_query_offset(pool, firstQuery);
         const uint64_t end_B =
            start_B + (uint64_t)queryCount * pool->query_stride;
         hk_device_flush_ready_host_ts_aliases(dev, pool->handle, start_B,
                                               end_B);
      }
   }

   VkResult status = VK_SUCCESS;
   struct hk_oq_submit pending = {0};
   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t query = firstQuery + i;

      bool available = hk_query_is_available(dev, pool, query);
      bool never = false;
      if (!available && wait) {
         /* Briefly spin for queries microseconds from retiring when kernel
          * retirement timestamps are bound, then sleep until the query's
          * render retires or its submission completes. */
         if (pool->oq_submit) {
            if (pool->avail_shift)
               available = hk_oq_spin_until_retired(dev, pool, query);
            if (!available) {
               bool sub_done = false;
               VkResult wait_res = hk_oq_submission_done(
                  dev, pool, query, true, &pending, &sub_done);
               if (wait_res != VK_SUCCESS)
                  return wait_res;
               available = hk_query_is_available(dev, pool, query);
            }
         }
         if (!available) {
            VkResult wait_res =
               hk_query_wait_for_available(dev, pool, query, &never);
            if (wait_res != VK_SUCCESS)
               return wait_res;

            available = !never;
         }
      }

      /* The query is marked: only now look up the submission that has to be
       * complete, also after a wait above. That one may have found none, or
       * an earlier one, if another thread submitted in the meantime. If it
       * did wait for the right one, this costs a few reads of memory.
       *
       * A retirement timestamp (any value but the queued store's 1) was
       * written after the end-of-render maintenance: no submission wait. */
      if (available &&
          !(pool->avail_shift && hk_query_available_value(pool, query) > 1)) {
         VkResult done = hk_oq_submission_done(dev, pool, query, wait, &pending,
                                               &available);
         if (done != VK_SUCCESS)
            return done;
      }

      const struct hk_query_report *src = hk_query_report_map(dev, pool, query);
      void *dst = (char *)pData + (size_t)i * (size_t)stride;
      if (never) {
         /* Zero results, reported unavailable: nothing was written. */
         hk_query_write_cpu_result(dst, zeros, reports, false,
                                   flags | VK_QUERY_RESULT_PARTIAL_BIT);
         if (!(flags & VK_QUERY_RESULT_PARTIAL_BIT))
            status = VK_NOT_READY;
         continue;
      }
      uint64_t report_vals[ARRAY_SIZE(zeros)];
      const uint64_t *report_ptr = zeros;
      if (src) {
         for (uint32_t r = 0; r < reports; ++r)
            report_vals[r] = __atomic_load_n(&src[r].value, __ATOMIC_ACQUIRE);
         if (!hk_has_available(pool)) {
            assert(reports == 1);
            if (report_vals[0] == LIBAGX_QUERY_UNAVAILABLE)
               available = false;
         }
         report_ptr = report_vals;
      }
      if (!hk_query_write_cpu_result(dst, report_ptr,
                                     reports, available, flags))
         status = VK_NOT_READY;
   }

   /* Availability can already be set when entering this call. Check GPU abort
    * status after observing it too, including robust-index allocation failure. */
   VkResult device_status = vk_device_check_status(&dev->vk);
   return device_status == VK_SUCCESS ? status : device_status;
}

/* Allocate the table through which submission may redirect the queries of a
 * timestamp copy (struct hk_stamp_redirect). The table belongs to the
 * recording, so only a command buffer with one pending execution gets one;
 * others, and copies that fail to allocate it, always read their queries. */
static bool
hk_alloc_stamp_redirect(struct hk_cmd_buffer *cmd, struct hk_query_pool *pool,
                        uint32_t first_query, uint32_t count, bool wait,
                        struct hk_stamp_redirect *out, uint64_t *addr_out)
{
   if (pool->vk.query_type != VK_QUERY_TYPE_TIMESTAMP || !pool->handle ||
       hk_has_available(pool) || count > HK_STAMP_REDIRECT_MAX_QUERIES ||
       !hk_cmd_uses_no_query_access(cmd) ||
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT))
      return false;

   const uint32_t size = count * sizeof(uint64_t);
   struct agx_ptr table = hk_pool_alloc(cmd, size, sizeof(uint64_t));
   if (!table.cpu)
      return false;

   memset(table.cpu, 0, size);
   *out = (struct hk_stamp_redirect){
      .table = table.cpu,
      .handle = pool->handle,
      .count = count,
      .offset_B = hk_query_offset(pool, first_query),
      .stride_B = pool->query_stride,
      .wait = wait,
   };
   *addr_out = table.gpu;
   return true;
}

static void
hk_cmd_copy_query_pool_results(struct hk_cmd_buffer *cmd,
                               struct hk_query_pool *pool, uint32_t firstQuery,
                               uint32_t queryCount, struct hk_buffer *dst_buffer,
                               VkDeviceSize dstOffset, VkDeviceSize stride,
                               VkQueryResultFlags flags)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);

   if (!hk_query_type_supported(pool->vk.query_type) ||
       !hk_query_range_valid(pool, firstQuery, queryCount)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   if (!queryCount)
      return;

   const unsigned reports = hk_reports_per_query(pool);
   const unsigned word_size = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
   const uint64_t tuple_size =
      word_size *
      ((uint64_t)reports + !!(flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
   if (!reports || !dst_buffer || dstOffset > dst_buffer->vk.size ||
       tuple_size > dst_buffer->vk.size - dstOffset ||
       (queryCount > 1 &&
        stride > (dst_buffer->vk.size - dstOffset - tuple_size) /
                    (queryCount - 1))) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   if (pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION)
      hk_flush_oq_merges(cmd);

   const bool dst_mem_eligible =
      dev->host_qcopy_enabled && hk_buffer_qcopy_dst_mem_is_eligible(dst_buffer);
   const bool host_qcopy_candidate =
      dst_mem_eligible &&
      pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP && pool->handle != 0 &&
      pool->bo != NULL && hk_query_pool_map(pool) != NULL &&
      dst_buffer->qcopy_dst_mem->bo != NULL &&
      dst_buffer->qcopy_dst_mem->bo->dev->ops.bo_mmap_independent &&
      ((dstOffset | stride) & (word_size - 1)) == 0;

   /* Query availability writes may be deferred to the post-graphics stream.
    * Finish the producing streams before creating a waiting consumer so it
    * cannot spin ahead of its own availability write. Do this before
    * hk_query_command_cs attaches dependencies to the consumer stream. */
   /* Acceleration-structure property queries are always written inline in
    * current_cs.cs (never deferred to post_gfx), so WAIT_BIT does not need to
    * split the active stream. */
   if (agx_chip_is_admitted(dev->dev.chip) &&
       (flags & VK_QUERY_RESULT_WAIT_BIT) &&
       !hk_is_acceleration_structure_query(pool->vk.query_type)) {
      if (unlikely(cmd->sync.in_pass && cmd->used_gfx &&
                   cmd->state.gfx.render.deferred_color_mask))
         hk_m5_materialize_deferred_colors(cmd, NULL);
      hk_cmd_buffer_end_graphics(cmd);
      hk_cmd_buffer_end_compute(cmd);
   } else if (host_qcopy_candidate && !cmd->sync.pin_cs &&
              cmd->current_cs.cs &&
              !hk_cs_has_only_host_qcopies(cmd->current_cs.cs) &&
              (cmd->current_cs.cs->stats.cmds > 0 ||
               cmd->current_cs.cs->stats.flushes > 0 ||
               cmd->current_cs.cs->imm_writes.size > 0 ||
               cmd->current_cs.cs->timestamp.start.handle ||
               cmd->current_cs.cs->timestamp.end.handle ||
               cmd->current_cs.cs->timestamp.vtx_end.handle)) {
      /* Keep host-copyable timestamp copies in their own pure stream even when
       * WAIT_BIT is omitted, so submit-time stripping does not get blocked by
       * preceding compute work, flushes, markers, or timestamps in the same
       * command buffer. */
      hk_cmd_buffer_end_compute(cmd);
   }

   hk_cmd_split_compute_before_query_access(cmd, pool->handle);

   /* The copy reads results and availability every earlier stream may still
    * be producing. Ordering the destination buffer against later use is the
    * application's (it is a transfer operation, Vulkan 1.3, 17.2). */
   if (!hk_query_command_cs(cmd))
      return;

   perf_debug(cmd, "Query pool copy");

   const uint64_t dst_addr = hk_buffer_address_rw(dst_buffer, dstOffset);
   const uint64_t dst_span_size =
      (uint64_t)(queryCount - 1) * stride + tuple_size;

   /* A redirected copy also writes the queries it reads. */
   struct hk_stamp_redirect redirect;
   uint64_t redirect_addr = 0;
   const bool redirectable = hk_alloc_stamp_redirect(
      cmd, pool, firstQuery, queryCount,
      (flags & VK_QUERY_RESULT_WAIT_BIT) != 0, &redirect, &redirect_addr);
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   const bool sparse_dst = hk_buffer_sparse_unmapped_dst(dev, dst_buffer);
   if (agx_chip_native_agx3(dev->dev.chip)) {
      /* The copy reads each counter through the pool's index table. Assign
       * the counters now even if their producers have not been recorded. */
      for (uint32_t i = 0; pool->oq_queries && i < queryCount; i++) {
         VkResult result = hk_ensure_occlusion_query(dev, pool, firstQuery + i);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
      }

      struct libagx_copy_query_g17p_args info = {
         .availability = hk_has_available(pool) ? pool->bo->va->addr : 0,
         .results = pool->oq_queries ? dev->occlusion_queries.bo->va->addr
                                    : pool->bo->va->addr + pool->query_start,
         .oq_index = pool->oq_queries ? pool->bo->va->addr + pool->query_start : 0,
         .first_query = firstQuery,
         .dst_addr = dst_addr,
         .dst_stride = stride,
         .reports_per_query = reports,
         .flags = flags,
         .availability_shift = pool->avail_shift,
         .redirect = redirect_addr,
      };

      const struct drm_asahi_attachment spans[2] = {
         {.pointer = info.dst_addr, .size = dst_span_size},
         {.pointer = hk_query_report_addr(dev, pool, firstQuery),
          .size = (uint64_t)queryCount * pool->query_stride},
      };
      const uint32_t span_count = redirectable ? 2 : 1;
      hk_cmd_reserve_compute_attachments(cmd, spans, span_count);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;

      struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
      if (!cs)
         return;
      const bool need_mem = hk_cmd_alias_scope(cmd);
      const bool skip_leading_flush =
         !redirectable && !sparse_dst && !need_mem &&
         agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) &&
         !HK_PERF(dev, FULLCDMBARRIER) &&
         !cs->has_unflushed_sparse_xfer_dst &&
         !cs->pending_xfer_visibility_flush &&
         !cs->pending_memory_read_flush &&
         !cs->pending_ssbo_image_flush &&
         !cs->pending_image_write_flush &&
         !cs->pending_gfx_visibility_flush &&
         !cs->pending_att_flush &&
         cs->query_copy_end && cs->current == cs->query_copy_end;
      if (!skip_leading_flush) {
         hk_cdm_ensure_flush_space(cmd, cs);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
         hk_cdm_visibility_flush(dev, cs, need_mem);
         if (!need_mem)
            hk_cdm_note_alias_site(cmd, cs);
      }
      const unsigned variant = libagx_query_layout_variant(
         reports, info.availability != 0, info.oq_index != 0,
         info.availability_shift);
      const bool was_global_store = cmd->state.xfer_global_store_recording;
      const bool was_sparse_dst = cmd->state.sparse_xfer_dst_recording;
      cmd->state.xfer_global_store_recording = true;
      cmd->state.sparse_xfer_dst_recording = sparse_dst;
      libagx_copy_query_g17p_struct(cmd, agx_1d(queryCount), AGX_BARRIER_NONE,
                                   info, variant);
      cmd->state.xfer_global_store_recording = was_global_store;
      cmd->state.sparse_xfer_dst_recording = was_sparse_dst;
      hk_note_query_access(cmd, pool, firstQuery, queryCount);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;

      cs = cmd->current_cs.cs;
      if (cs && (cs->current == cs->weak_barrier_end ||
                 (sparse_dst && cs->current != cs->memory_flush_end))) {
         cs->has_unflushed_xfer_write = true;
         cs->has_unflushed_xfer_buffer_only = false;
         if (sparse_dst && cs->current != cs->memory_flush_end)
            cs->has_unflushed_sparse_xfer_dst = true;
      }
      if (cs && !redirectable && !sparse_dst &&
          cs->current == cs->weak_barrier_end)
         cs->query_copy_end = cs->current;
      for (uint32_t i = 0; i < span_count; ++i) {
         hk_drm_attachment_set_add(&cs->compute_attachments, spans[i].pointer,
                                   spans[i].size);
      }
   } else {
      struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
      if (!cs)
         return;
      const bool agx2 = agx_chip_command_stream_generation(dev->dev.chip) ==
                        AGX_CS_GENERATION_AGX2;
      const bool need_mem = hk_cmd_alias_scope(cmd);
      const bool skip_leading_flush =
         !redirectable && !sparse_dst && !need_mem &&
         agx_chip_cdm_pure_ssbo_weak(dev->dev.chip) &&
         !HK_PERF(dev, FULLCDMBARRIER) &&
         !cs->has_unflushed_sparse_xfer_dst &&
         !cs->pending_xfer_visibility_flush &&
         !cs->pending_memory_read_flush &&
         !cs->pending_ssbo_image_flush &&
         !cs->pending_image_write_flush &&
         !cs->pending_gfx_visibility_flush &&
         !cs->pending_att_flush &&
         cs->query_copy_end && cs->current == cs->query_copy_end;
      if (!skip_leading_flush) {
         hk_cdm_ensure_flush_space(cmd, cs);
         if (vk_command_buffer_has_error(&cmd->vk))
            return;
         hk_cdm_visibility_flush(dev, cs, need_mem);
         if (!agx2 && !need_mem)
            hk_cdm_note_alias_site(cmd, cs);
      }

      struct libagx_copy_query_args info = {
         .availability = hk_has_available(pool) ? pool->bo->va->addr : 0,
         .results = pool->oq_queries ? dev->occlusion_queries.bo->va->addr
                                     : pool->bo->va->addr + pool->query_start,
         .oq_index = pool->oq_queries ? pool->bo->va->addr + pool->query_start : 0,

         .first_query = firstQuery,
         .dst_addr = dst_addr,
         .dst_stride = stride,
         .reports_per_query = reports,
         .flags = flags,
         .availability_shift = pool->avail_shift,
         .redirect = redirect_addr,
      };

      const unsigned variant = libagx_query_layout_variant(
         info.reports_per_query, info.availability != 0, info.oq_index != 0,
         info.availability_shift);
      const bool was_global_store = cmd->state.xfer_global_store_recording;
      const bool was_sparse_dst = cmd->state.sparse_xfer_dst_recording;
      cmd->state.xfer_global_store_recording = true;
      cmd->state.sparse_xfer_dst_recording = sparse_dst;
      libagx_copy_query_struct(cmd, agx_1d(queryCount),
                               hk_query_explicit_barrier(dev), info, variant);
      cmd->state.xfer_global_store_recording = was_global_store;
      cmd->state.sparse_xfer_dst_recording = was_sparse_dst;
      hk_note_query_access(cmd, pool, firstQuery, queryCount);
      if (vk_command_buffer_has_error(&cmd->vk))
         return;
      cs = cmd->current_cs.cs;
      if (cs && (cs->current == cs->weak_barrier_end ||
                 (sparse_dst && cs->current != cs->memory_flush_end))) {
         cs->has_unflushed_xfer_write = true;
         cs->has_unflushed_xfer_buffer_only = false;
         if (sparse_dst && cs->current != cs->memory_flush_end)
            cs->has_unflushed_sparse_xfer_dst = true;
      }
      if (cs && !redirectable && !sparse_dst &&
          cs->current == cs->weak_barrier_end)
         cs->query_copy_end = cs->current;
   }

   struct hk_cs *cs = cmd->current_cs.cs;
   if (!cs)
      return;
   cs->stats.query_copy_dispatches++;
   cs->stats.query_copy_queries += queryCount;
   cs->stats.query_copy_counters += (uint64_t)queryCount * reports;
   if (redirectable) {
      if (!cs->stamp_redirects.data)
         cs->stamp_redirects = UTIL_DYNARRAY_INIT;
      /* On failure, the stream has a copy without a descriptor and
       * submission leaves all of its queries alone. */
      util_dynarray_append(&cs->stamp_redirects, redirect);
      cmd->has_stamp_redirects = true;
   }

   if (dev->host_qcopy_enabled) {
      bool dst_eligible_after = dst_mem_eligible;
      uint64_t dst_bind_gen = 0;
      if (host_qcopy_candidate) {
         dst_bind_gen = hk_device_memory_note_qcopy_dst_use(
            dev, dst_buffer->qcopy_dst_mem);
         dst_eligible_after = hk_buffer_qcopy_dst_mem_is_eligible(dst_buffer);
      }
      if (hk_cmd_track_qcopy_dst_buf(cmd, dst_buffer))
         hk_cs_note_qcopy_dst_write(cs, dst_addr, dst_span_size);
      if (dst_buffer->qcopy_dst_mem != NULL || dst_buffer->raw_addr_wrapper) {
         if (p_atomic_read_relaxed(&dev->has_timestamp_query_pool)) {
            cs->qcopy_dst_has_write = true;
         } else if (hk_cdm_host_flush_needed(dev) &&
                    dst_buffer->qcopy_dst_mem &&
                    !p_atomic_read_relaxed(
                       &dst_buffer->qcopy_dst_mem->qcopy_unflushed_gpu_write)) {
            p_atomic_set(&dst_buffer->qcopy_dst_mem->qcopy_unflushed_gpu_write,
                         true);
         }
      }
      const uint32_t alias_gen = p_atomic_read(&dev->qcopy_alias_gen);
      const bool dst_gpu_readable = !dst_eligible_after;
      cs->query_copy_dst_gpu_readable |= dst_gpu_readable;
      if (!dst_gpu_readable) {
         if (!cs->query_copy_alias_gen_valid) {
            cs->query_copy_alias_gen_valid = true;
            cs->query_copy_alias_gen = alias_gen;
         } else if (cs->query_copy_alias_gen != alias_gen) {
            cs->query_copy_dst_gpu_readable = true;
         }
      }

      if (host_qcopy_candidate && !cs->query_copy_dst_gpu_readable) {
         struct hk_device_memory *dst_mem = dst_buffer->qcopy_dst_mem;
         const uint64_t pool_off = hk_query_offset(pool, firstQuery);
         const uint64_t pool_span =
            (uint64_t)queryCount * pool->query_stride;
         const bool pool_fits =
            pool_off <= pool->bo->size &&
            pool_span <= pool->bo->size - pool_off;
         const bool dst_fits =
            dst_buffer->storage_backing_offset <= dst_mem->bo->size &&
            dstOffset <=
               dst_mem->bo->size - dst_buffer->storage_backing_offset &&
            dst_span_size <=
               dst_mem->bo->size -
                  (dst_buffer->storage_backing_offset + dstOffset);
         if (pool_fits && dst_fits) {
            void *dst_base = hk_device_memory_copy_map(dst_mem);
            if (dst_base) {
               const struct hk_host_qcopy_op op = {
                  .pool_bo = pool->bo,
                  .pool_map = hk_query_pool_map(pool),
                  .pool_offset = pool_off,
                  .pool_stride = pool->query_stride,
                  .pool_handle = pool->handle,
                  .first_query = firstQuery,
                  .query_count = queryCount,
                  .flags = flags,
                  .dst_bo = dst_mem->bo,
                  .dst_map = (uint8_t *)dst_base +
                             dst_buffer->storage_backing_offset + dstOffset,
                  .dst_stride = stride,
                  .dst_va = dst_addr,
                  .dst_size = dst_span_size,
                  .dst_mem = dst_mem,
                  .dst_bind_gen = dst_bind_gen,
                  .dst_multi_usage = !hk_buffer_qcopy_dst_mem_is_safe(dst_buffer),
               };
               if (cs->host_qcopies.size == 0) {
                  cs->qcopy_mem_barrier_gen = cmd->qcopy_xfer_mem_barrier_gen;
                  cs->qcopy_exec_barrier_gen = cmd->qcopy_xfer_exec_barrier_gen;
               }
               if (!cs->host_qcopies.data)
                  cs->host_qcopies = UTIL_DYNARRAY_INIT;
               struct hk_host_qcopy_op *slot = util_dynarray_grow(
                  &cs->host_qcopies, struct hk_host_qcopy_op, 1);
               if (slot)
                  *slot = op;
               if (!cmd->sync.pin_cs && hk_cs_has_only_host_qcopies(cs))
                  hk_cmd_buffer_end_compute(cmd);
            }
         }
      }
   }
}

void
hk_cmd_copy_query_pool_results_immediate(
   struct hk_cmd_buffer *cmd, struct hk_query_pool *pool, uint32_t firstQuery,
   uint32_t queryCount, struct hk_buffer *dst_buffer, VkDeviceSize dstOffset,
   VkDeviceSize stride, VkQueryResultFlags flags)
{
   if (hk_cmd_buffer_device(cmd)->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;
   hk_cover_buffer_write(dst_buffer, HK_COVER_WRITE_QUERY);
   hk_cmd_note_alias_fd_buffer(cmd, dst_buffer);

   cmd->sync.kind_override = HK_SYNC_ALL;
   hk_cmd_copy_query_pool_results(cmd, pool, firstQuery, queryCount,
                                  dst_buffer, dstOffset, stride, flags);
   cmd->sync.kind_override = 0;
}

void
hk_cmd_copy_query_pool_results_batch(struct hk_cmd_buffer *cmd,
                                     const struct hk_as_pending_qcopy *qcopies,
                                     uint32_t count)
{
   if (!count)
      return;

   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (count == 1 || !hk_cdm_flush_recorded(dev)) {
      for (uint32_t i = 0; i < count; ++i) {
         hk_cmd_copy_query_pool_results_immediate(
            cmd, qcopies[i].pool, qcopies[i].first_query,
            qcopies[i].query_count, qcopies[i].dst_buffer,
            qcopies[i].dst_offset, qcopies[i].stride, qcopies[i].flags);
         if (vk_command_buffer_has_error(&cmd->vk))
            break;
      }
      return;
   }

   struct drm_asahi_attachment stack_spans[64];
   unsigned stack_reports[64];
   struct drm_asahi_attachment *spans =
      count <= ARRAY_SIZE(stack_spans)
         ? stack_spans
         : malloc(count * sizeof(*spans));
   unsigned *reports =
      count <= ARRAY_SIZE(stack_reports)
         ? stack_reports
         : malloc(count * sizeof(*reports));
   if (!spans || !reports) {
      if (spans != stack_spans)
         free(spans);
      if (reports != stack_reports)
         free(reports);
      for (uint32_t i = 0; i < count; ++i) {
         hk_cmd_copy_query_pool_results_immediate(
            cmd, qcopies[i].pool, qcopies[i].first_query,
            qcopies[i].query_count, qcopies[i].dst_buffer,
            qcopies[i].dst_offset, qcopies[i].stride, qcopies[i].flags);
         if (vk_command_buffer_has_error(&cmd->vk))
            break;
      }
      return;
   }

   bool can_batch = true;
   for (uint32_t i = 0; i < count; ++i) {
      const struct hk_as_pending_qcopy *q = &qcopies[i];
      struct hk_query_pool *pool = q->pool;
      if (!pool || !q->query_count || !q->dst_buffer ||
          !hk_is_acceleration_structure_query(pool->vk.query_type) ||
          !hk_query_type_supported(pool->vk.query_type) ||
          !hk_query_range_valid(pool, q->first_query, q->query_count) ||
          pool->oq_queries || pool->handle != 0) {
         can_batch = false;
         break;
      }
      const unsigned r = hk_reports_per_query(pool);
      const unsigned word_size = (q->flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
      const uint64_t tuple_size =
         word_size *
         ((uint64_t)r + !!(q->flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
      if (!r || q->dst_offset > q->dst_buffer->vk.size ||
          tuple_size > q->dst_buffer->vk.size - q->dst_offset ||
          (q->query_count > 1 &&
           q->stride > (q->dst_buffer->vk.size - q->dst_offset - tuple_size) /
                          (q->query_count - 1))) {
         can_batch = false;
         break;
      }
      reports[i] = r;
      spans[i] = (struct drm_asahi_attachment){
         .pointer = hk_buffer_address_rw(q->dst_buffer, q->dst_offset),
         .size = (uint64_t)(q->query_count - 1) * q->stride + tuple_size,
      };
   }

   if (!can_batch) {
      if (spans != stack_spans)
         free(spans);
      if (reports != stack_reports)
         free(reports);
      for (uint32_t i = 0; i < count; ++i) {
         hk_cmd_copy_query_pool_results_immediate(
            cmd, qcopies[i].pool, qcopies[i].first_query,
            qcopies[i].query_count, qcopies[i].dst_buffer,
            qcopies[i].dst_offset, qcopies[i].stride, qcopies[i].flags);
         if (vk_command_buffer_has_error(&cmd->vk))
            break;
      }
      return;
   }

   if (dev->g17p_storage_decomp.enabled)
      cmd->g17p_storage.writes_buffer_mem = true;
   for (uint32_t i = 0; i < count; ++i) {
      hk_cover_buffer_write(qcopies[i].dst_buffer, HK_COVER_WRITE_QUERY);
      hk_cmd_note_alias_fd_buffer(cmd, qcopies[i].dst_buffer);
   }

   cmd->sync.kind_override = HK_SYNC_ALL;
   hk_cmd_split_compute_before_query_access(cmd, 0);
   if (!hk_query_command_cs(cmd)) {
      cmd->sync.kind_override = 0;
      goto out;
   }

   perf_debug(cmd, "Query pool copy batch");
   const uint32_t att_limit = hk_compute_attachment_limit(dev);
   uint32_t i = 0;
   while (i < count) {
      const uint32_t chunk_start = i;
      hk_cmd_reserve_compute_attachments(cmd, &spans[chunk_start], 1);
      if (vk_command_buffer_has_error(&cmd->vk)) {
         cmd->sync.kind_override = 0;
         goto out;
      }

      struct hk_cs *cs = hk_cmd_buffer_get_cs(cmd, true);
      if (!cs) {
         cmd->sync.kind_override = 0;
         goto out;
      }

      const bool agx2 = agx_chip_command_stream_generation(dev->dev.chip) ==
                        AGX_CS_GENERATION_AGX2;
      const bool need_mem = hk_cmd_alias_scope(cmd);
      hk_cdm_ensure_flush_space(cmd, cs);
      if (vk_command_buffer_has_error(&cmd->vk)) {
         cmd->sync.kind_override = 0;
         goto out;
      }
      hk_cdm_visibility_flush(dev, cs, need_mem);
      if (!agx2 && !need_mem)
         hk_cdm_note_alias_site(cmd, cs);
      cs->overlap_precomp_end = NULL;

      /* Disjoint AS query copies only read report/availability slots and write
       * distinct buffer spans using global stores (never PBE image stores), so
       * one pre-batch visibility flush covers each chunk and its launches can
       * overlap without poisoning cdm_stream_has_images across all GPUs. */
      const enum agx_barrier barrier =
         !HK_PERF(dev, FULLCDMBARRIER) ? AGX_BARRIER_OVERLAP : AGX_BARRIER_ALL;
      const bool can_split_att =
         att_limit != 0 && !cmd->sync.pin_cs && !cs->g18_dispatch_sealed;
      const bool was_global_store = cmd->state.xfer_global_store_recording;
      const bool was_sparse_dst = cmd->state.sparse_xfer_dst_recording;
      cmd->state.xfer_global_store_recording = true;
      while (i < count) {
         if (i > chunk_start && cs && can_split_att &&
             !hk_drm_attachment_set_can_add(&cs->compute_attachments, &spans[i],
                                            1, att_limit))
            break;

         const struct hk_as_pending_qcopy *q = &qcopies[i];
         const bool q_sparse_dst =
            hk_buffer_sparse_unmapped_dst(dev, q->dst_buffer);
         cmd->state.sparse_xfer_dst_recording = q_sparse_dst;
         struct hk_query_pool *pool = q->pool;
         const bool has_avail = hk_has_available(pool);
         const unsigned variant = libagx_query_layout_variant(
            reports[i], has_avail, false, pool->avail_shift);
         if (agx_chip_native_agx3(dev->dev.chip)) {
            struct libagx_copy_query_g17p_args info = {
               .availability = has_avail ? pool->bo->va->addr : 0,
               .results = pool->bo->va->addr + pool->query_start,
               .oq_index = 0,
               .first_query = q->first_query,
               .dst_addr = spans[i].pointer,
               .dst_stride = q->stride,
               .reports_per_query = reports[i],
               .flags = q->flags,
               .availability_shift = pool->avail_shift,
               .redirect = 0,
            };
            libagx_copy_query_g17p_struct(cmd, agx_1d(q->query_count), barrier,
                                          info, variant);
         } else {
            struct libagx_copy_query_args info = {
               .availability = has_avail ? pool->bo->va->addr : 0,
               .results = pool->bo->va->addr + pool->query_start,
               .oq_index = 0,
               .first_query = q->first_query,
               .dst_addr = spans[i].pointer,
               .dst_stride = q->stride,
               .reports_per_query = reports[i],
               .flags = q->flags,
               .availability_shift = pool->avail_shift,
               .redirect = 0,
            };
            libagx_copy_query_struct(cmd, agx_1d(q->query_count), barrier, info,
                                     variant);
         }
         hk_note_query_access(cmd, pool, q->first_query, q->query_count);
         if (vk_command_buffer_has_error(&cmd->vk)) {
            cmd->state.xfer_global_store_recording = was_global_store;
            cmd->state.sparse_xfer_dst_recording = was_sparse_dst;
            cmd->sync.kind_override = 0;
            goto out;
         }

         cs = cmd->current_cs.cs;
         if (cs) {
            if (q_sparse_dst && cs->current != cs->memory_flush_end) {
               cs->has_unflushed_xfer_write = true;
               cs->has_unflushed_xfer_buffer_only = false;
               cs->has_unflushed_sparse_xfer_dst = true;
            }
            hk_drm_attachment_set_add(&cs->compute_attachments,
                                      spans[i].pointer, spans[i].size);
            cs->stats.query_copy_dispatches++;
            cs->stats.query_copy_queries += q->query_count;
            cs->stats.query_copy_counters +=
               (uint64_t)q->query_count * reports[i];
            if (dev->host_qcopy_enabled) {
               if (hk_cmd_track_qcopy_dst_buf(cmd, q->dst_buffer))
                  hk_cs_note_qcopy_dst_write(cs, spans[i].pointer,
                                             spans[i].size);
               if (q->dst_buffer->qcopy_dst_mem != NULL ||
                   q->dst_buffer->raw_addr_wrapper)
                  cs->qcopy_dst_has_write = true;
               const uint32_t alias_gen = p_atomic_read(&dev->qcopy_alias_gen);
               const bool dst_gpu_readable =
                  !hk_buffer_qcopy_dst_mem_is_eligible(q->dst_buffer);
               cs->query_copy_dst_gpu_readable |= dst_gpu_readable;
               if (!dst_gpu_readable) {
                  if (!cs->query_copy_alias_gen_valid) {
                     cs->query_copy_alias_gen_valid = true;
                     cs->query_copy_alias_gen = alias_gen;
                  } else if (cs->query_copy_alias_gen != alias_gen) {
                     cs->query_copy_dst_gpu_readable = true;
                  }
               }
            }
         }
         i++;
      }
      cmd->state.xfer_global_store_recording = was_global_store;
      cmd->state.sparse_xfer_dst_recording = was_sparse_dst;
      if (cmd->current_cs.cs) {
         cmd->current_cs.cs->overlap_precomp_end = NULL;
         if (cmd->current_cs.cs->current ==
             cmd->current_cs.cs->weak_barrier_end) {
            cmd->current_cs.cs->has_unflushed_xfer_write = true;
            cmd->current_cs.cs->has_unflushed_xfer_buffer_only = false;
         }
      }
   }
   cmd->sync.kind_override = 0;

out:
   if (spans != stack_spans)
      free(spans);
   if (reports != stack_reports)
      free(reports);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyQueryPoolResults(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                           uint32_t firstQuery, uint32_t queryCount,
                           VkBuffer dstBuffer, VkDeviceSize dstOffset,
                           VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(hk_query_pool, pool, queryPool);
   VK_FROM_HANDLE(hk_buffer, dst_buffer, dstBuffer);

   if (hk_cmd_buffer_is_video(cmd)) {
      if (hk_query_range_valid(pool, firstQuery, queryCount))
         hk_video_cmd_copy_query_pool_results(cmd, pool, firstQuery, queryCount,
                                              dst_buffer, dstOffset, stride,
                                              flags);
      return;
   }

   cmd->state.reorder_fence_epoch++;

   if (unlikely(cmd->as_build_pending.infos.size) &&
       hk_is_acceleration_structure_query(pool->vk.query_type)) {
      hk_copy_pending_drain_buffers(cmd);
      hk_tiled_upload_pending_drain(cmd);
      if (hk_as_build_pending_try_queue_qcopy(cmd, pool, firstQuery, queryCount,
                                              dst_buffer, dstOffset, stride,
                                              flags))
         return;
   }

   hk_copy_pending_drain(cmd);
   hk_cmd_copy_query_pool_results_immediate(cmd, pool, firstQuery, queryCount,
                                            dst_buffer, dstOffset, stride,
                                            flags);
}

VKAPI_ATTR void VKAPI_CALL
hk_CmdCopyQueryPoolResultsToMemoryKHR(
   VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery,
   uint32_t queryCount, const VkStridedDeviceAddressRangeKHR *pDstRange,
   VkAddressCommandFlagsKHR dstFlags, VkQueryResultFlags queryResultFlags)
{
   VK_FROM_HANDLE(hk_cmd_buffer, cmd, commandBuffer);
   cmd->state.reorder_fence_epoch++;
   hk_copy_pending_drain(cmd);

   uint64_t offset_B;
   VkBuffer dst = hk_address_range_buffer(cmd, pDstRange->address,
                                          pDstRange->size, dstFlags, &offset_B,
                                          true);
   if (dst != VK_NULL_HANDLE)
      hk_CmdCopyQueryPoolResults(commandBuffer, queryPool, firstQuery,
                                 queryCount, dst, offset_B, pDstRange->stride,
                                 queryResultFlags);
}
