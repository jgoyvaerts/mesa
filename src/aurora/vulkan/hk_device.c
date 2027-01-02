/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_device.h"
#include "hk_buffer_view.h"
#include "hk_frame_anatomy.h"
#include "hk_query_pool.h"

#include "hk_acceleration_structure.h"

#include "aurora/lib/agx_ioto_state_core.h"

#include "agx_bg_eot.h"
#include "agx_helpers.h"
#include "agx_scratch.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_compute_kick.h"
#include "hk_descriptor_table.h"
#include "hk_entrypoints.h"
#include "hk_event.h"
#include "hk_instance.h"
#include "hk_native_sampler.h"
#include "hk_nir_lower_mesh.h"
#include "hk_ray_tracing_pipeline.h"
#include "hk_physical_device.h"
#include "hk_shader.h"

#include "aurora/compiler/agx_debug.h"
#include "aurora/genxml/agx_pack.h"
#include "aurora/lib/agx_bo.h"
#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_device_aurora.h"
#include "aurora/lib/agx3b_grid_helper_core.h"
#include "compiler/nir/nir_builder.h"
#include "poly/geometry.h"
#include "util/disk_cache.h"
#ifdef ENABLE_SHADER_CACHE
#include "util/disk_cache_os.h"
#endif
#include "util/hash_table.h"
#include "util/mesa-blake3.h"
#include "util/os_file.h"
#include "util/os_misc.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "util/u_call_once.h"
#include "util/u_cpu_detect.h"
#include "util/u_debug.h"
#include "util/u_memory.h"
#include "util/u_process.h"
#include "util/u_queue.h"
#include "vulkan/vulkan_core.h"
#include "vulkan/wsi/wsi_common.h"
#include "layout.h"
#include "vk_cmd_enqueue_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "vk_debug_utils.h"
#include "vk_device.h"
#include "vk_drm_syncobj.h"
#include "vk_enum_to_str.h"
#include "vk_pipeline_cache.h"
#include "vk_shader.h"

#include <errno.h>
#include <stdio.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#include <unistd.h>
#include <fcntl.h>
#include <xf86drm.h>

static bool
hk_g17p_prewarm_poly_kernels(struct hk_device *dev)
{
#define PREWARM(program, args)                                                \
   do {                                                                        \
      if (agx_chip_hal300_path(dev->dev.chip)                                  \
             ? !agx_get_precompiled(&dev->bg_eot, program)                     \
             : !hk_g17p_compute_program_cache_prewarm(                         \
                  dev, program, sizeof(struct args)))                          \
         return false;                                                         \
   } while (0)

   PREWARM(LIBAGX_GS_SETUP_INDIRECT, libagx_gs_setup_indirect_args);
   PREWARM(LIBAGX_GS_SETUP_INDIRECT_BATCH, libagx_gs_setup_indirect_batch_args);
   PREWARM(LIBAGX_PREFIX_SUM_GEOM, libagx_prefix_sum_geom_args);
   PREWARM(LIBAGX_PREFIX_SUM_TESS_0, libagx_prefix_sum_tess_args);
   PREWARM(LIBAGX_PREFIX_SUM_TESS_1, libagx_prefix_sum_tess_args);
   PREWARM(LIBAGX_PREFIX_SUM_TESS_BATCH, libagx_prefix_sum_tess_batch_args);
   PREWARM(LIBAGX_TESS_SETUP_INDIRECT, libagx_tess_setup_indirect_args);
   PREWARM(LIBAGX_TESS_SETUP_INDIRECT_BATCH,
           libagx_tess_setup_indirect_batch_args);
   PREWARM(LIBAGX_TESS_ISOLINE_0, libagx_tess_isoline_args);
   PREWARM(LIBAGX_TESS_ISOLINE_1, libagx_tess_isoline_args);
   PREWARM(LIBAGX_TESS_TRI_0, libagx_tess_tri_args);
   PREWARM(LIBAGX_TESS_TRI_1, libagx_tess_tri_args);
   PREWARM(LIBAGX_TESS_QUAD_0, libagx_tess_quad_args);
   PREWARM(LIBAGX_TESS_QUAD_1, libagx_tess_quad_args);

#undef PREWARM

   /* M5 and G18G reset the geometry heap with an immediate-write kernel. */
   if (agx_chip_hal300_path(dev->dev.chip) &&
       !agx_get_precompiled(&dev->bg_eot, LIBAGX_WRITE_U32S))
      return false;

   return true;
}

/* clang-format off */
static const struct debug_named_value hk_perf_options[] = {
   {"notess",    HK_PERF_NOTESS,   "Skip draws with tessellation"},
   {"noborder",  HK_PERF_NOBORDER, "Disable custom border colour emulation"},
   {"nobarrier", HK_PERF_NOBARRIER,"Ignore pipeline barriers"},
   {"nobatch",   HK_PERF_NOBATCH,  "Disable submission batching"},
   {"norobust",  HK_PERF_NOROBUST, "Disable robustness"},
   {"fullcdmbarrier", HK_PERF_FULLCDMBARRIER,
    "Force the full CDM barrier word on every chip"},
   DEBUG_NAMED_VALUE_END
};

/* These options select extra entries to populate, never different code
 * for an existing cache key. Keep them separate from BRL_PERFTEST.
 */
static const struct debug_named_value hk_prelink_options[] = {
   {"fragment", HK_PERF_PRELINKFS,
    "Prelink static fragment state, inline-blend programs included, at "
    "pipeline creation and on pipeline cache hits, for replay"},
   {"unusedr8", HK_PERF_PRELINKR8,
    "Also prelink masked unused color slots with R8 UNORM during replay"},
   DEBUG_NAMED_VALUE_END
};
/* clang-format on */

/*
 * We preupload some constants so we can cheaply reference later without extra
 * allocation and copying.
 *
 * TODO: This is small, don't waste a whole BO.
 */
VkResult
hk_upload_rodata(struct hk_device *dev)
{
   const unsigned sampler_size =
      agx_chip_sampler_heap_element_size(dev->dev.chip);
   if (!sampler_size)
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "%s has no known sampler heap element size",
                       agx_chip_name(dev->dev.chip));

   VkResult result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   /* Background reloads use the same two native texel-fetch selectors as
    * ordinary shaders: staged multisample reads name entry one. */
   const unsigned sampler_count = agx_chip_native_agx3(dev->dev.chip) ? 2 : 1;
   const size_t mesh_launch_offs =
      align(sampler_count * sampler_size, sizeof(uint64_t));
   const size_t rodata_size =
      mesh_launch_offs + HK_MESH_LAUNCHES_MAX * sizeof(uint32_t);
   dev->rodata.bo =
      agx_bo_create(&dev->dev, rodata_size, 0, 0, "Read only data");

   if (!dev->rodata.bo)
      goto fail;

   uint8_t *map = agx_bo_map(dev->rodata.bo);
   if (!map)
      goto fail;
   uint32_t offs = 0;

   offs = align(offs, 8);
   if (agx_chip_command_stream_generation(dev->dev.chip) ==
       AGX_CS_GENERATION_AGX2) {
      agx_pack(&dev->dev.txf_sampler, USC_SAMPLER, cfg) {
         cfg.start = 0;
         cfg.count = 1;
         cfg.buffer = dev->rodata.bo->va->addr + offs;
      }
   } else {
      memset(&dev->dev.txf_sampler, 0, sizeof(dev->dev.txf_sampler));
   }

   struct hk_native_sampler_descriptor txf;
   if (!hk_pack_native_txf_sampler(dev->dev.chip, &txf)) {
      result = vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                          "%s cannot pack the texel-fetch sampler",
                          agx_chip_name(dev->dev.chip));
      goto fail;
   }
   for (unsigned i = 0; i < sampler_count; ++i)
      memcpy(map + offs + i * sampler_size, &txf, sampler_size);
   offs += sampler_count * sampler_size;

   offs = align(offs, sizeof(uint64_t));
   assert(offs == mesh_launch_offs);
   uint32_t *launch_indices = (uint32_t *)(map + offs);
   for (unsigned i = 0; i < HK_MESH_LAUNCHES_MAX; ++i)
      launch_indices[i] = i;
   dev->rodata.mesh_launch_indices = dev->rodata.bo->va->addr + offs;
   offs += HK_MESH_LAUNCHES_MAX * sizeof(uint32_t);

   if (agx_chip_agx3_path(dev->dev.chip)) {
      const uint64_t pointers[2] = {
         dev->sampled_images.base_va,
         dev->samplers.table.bo->va->addr,
      };

      dev->rodata.indexed_heap_pointers_bo =
         agx_bo_create(&dev->dev, sizeof(pointers), 0, 0,
                       "Indexed descriptor heap pointers");
      if (!dev->rodata.indexed_heap_pointers_bo)
         goto fail;

      void *pointers_map = agx_bo_map(dev->rodata.indexed_heap_pointers_bo);
      if (!pointers_map)
         goto fail;
      memcpy(pointers_map, pointers, sizeof(pointers));
      dev->rodata.indexed_heap_pointers =
         dev->rodata.indexed_heap_pointers_bo->va->addr;
   }

   /* The heap descriptor is NOT read-only data: hk_init_heap() writes it from
    * the CPU on the first tessellated or geometry-shaded draw, and the libagx
    * allocator then atomically bumps poly_heap::bottom from the GPU on every
    * such draw (src/poly/geometry.h poly_heap_alloc_offs). Keep it in its
    * own buffer object so the sampler table next to the texel-fetch sampler
    * never changes after device creation. Map it write-back so CPU atomics on
    * the per-slot overflow words (p_atomic_cmpxchg() in
    * hk_device_grow_geometry_heap()) do not fault on non-cacheable memory on
    * AArch64.
    */
   static_assert(HK_HEAP_DESC_STRIDE_B >= sizeof(struct poly_heap) &&
                    (HK_HEAP_DESC_STRIDE_B % 128u) == 0,
                 "geometry heap descriptors must be 128-byte cacheline isolated");
   const size_t heap_descs_B = HK_HEAP_SLOTS * HK_HEAP_DESC_STRIDE_B;
   const size_t heap_overflow_B = HK_HEAP_SLOTS * sizeof(uint32_t);
   dev->rodata.heap_bo = agx_bo_create(&dev->dev,
                                       heap_descs_B + heap_overflow_B,
                                       0, AGX_BO_WRITEBACK,
                                       "Geometry heap descriptor");
   if (!dev->rodata.heap_bo)
      goto fail;

   void *heap_map = agx_bo_map(dev->rodata.heap_bo);
   if (!heap_map)
      goto fail;
   memset(heap_map, 0, heap_descs_B + heap_overflow_B);
   if (agx_bo_sync_for_device(dev->rodata.heap_bo, 0,
                              heap_descs_B + heap_overflow_B))
      goto fail;
   dev->rodata.heap = dev->rodata.heap_bo->va->addr;
   dev->rodata.heap_overflow_addr = dev->rodata.heap + heap_descs_B;
   dev->rodata.heap_overflow =
      (uint32_t *)((uint8_t *)heap_map + heap_descs_B);

   return VK_SUCCESS;

fail:
   agx_bo_unreference(&dev->dev, dev->rodata.heap_bo);
   agx_bo_unreference(&dev->dev, dev->rodata.indexed_heap_pointers_bo);
   agx_bo_unreference(&dev->dev, dev->rodata.bo);
   memset(&dev->rodata, 0, sizeof(dev->rodata));
   return result;
}

static uint32_t
internal_key_hash(const void *key_)
{
   const struct hk_internal_key *key = key_;

   return _mesa_hash_data(key, sizeof(struct hk_internal_key) + key->key_size);
}

static bool
internal_key_equal(const void *a_, const void *b_)
{
   const struct hk_internal_key *a = a_;
   const struct hk_internal_key *b = b_;

   return a->builder == b->builder && a->key_size == b->key_size &&
          a->stop == b->stop && memcmp(a->key, b->key, a->key_size) == 0;
}

VkResult
hk_init_internal_shaders(struct hk_internal_shaders *s)
{
   s->ht = _mesa_hash_table_create(NULL, internal_key_hash, internal_key_equal);
   if (!s->ht)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   if (!agx_inflight_cache_sync_init(&s->sync)) {
      _mesa_hash_table_destroy(s->ht, NULL);
      s->ht = NULL;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   return VK_SUCCESS;
}

void
hk_destroy_internal_shaders(struct hk_device *dev,
                            struct hk_internal_shaders *s, bool part)
{
   if (s->ht) {
      hash_table_foreach(s->ht, ent) {
         if (part) {
            struct agx_shader_part *part = ent->data;
            free(part->binary);

            /* The agx_shader_part itself is ralloc'd against the hash table so
             * will be freed.
             */
         } else {
            struct hk_api_shader *obj = ent->data;
            hk_api_shader_destroy(&dev->vk, &obj->vk, NULL);
         }
      }

      _mesa_hash_table_destroy(s->ht, NULL);
      s->ht = NULL;
   }

   agx_inflight_cache_sync_fini(&s->sync);
}

DERIVE_HASH_TABLE(agx_sampler_packed);

static VkResult
hk_init_sampler_heap(struct hk_device *dev, struct hk_sampler_heap *h)
{
   const unsigned sampler_size =
      agx_chip_sampler_heap_element_size(dev->dev.chip);
   if (!sampler_size ||
       agx_chip_sampler_generation(dev->dev.chip) ==
          AGX_SAMPLER_GENERATION_UNKNOWN)
      return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                       "%s has no known sampler generation (element size %u)",
                       agx_chip_name(dev->dev.chip), sampler_size);

   h->ht = agx_sampler_packed_table_create(NULL);
   if (!h->ht)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   memset(h->copy_1to1_safe, 0, sizeof(h->copy_1to1_safe));

   VkResult result =
      hk_descriptor_table_init(dev, &h->table, sampler_size, 1024,
                               hk_sampler_heap_capacity(dev->dev.chip));

   if (result != VK_SUCCESS) {
      ralloc_free(h->ht);
      return result;
   }

   if (agx_chip_agx3_path(dev->dev.chip)) {
      /* Native indexed read() and sample() share the sampler table prefix.
       * Reserve texel-fetch sampler zero once, so mixed shaders need no
       * per-fetch pointer switch or descriptor copy. Preserve at least the
       * previous application capacity with explicit-bias companion samplers.
       * The native sampler index is 12 bits. */
      struct hk_native_sampler_descriptor txf;
      uint32_t index = UINT32_MAX;
      result = hk_pack_native_txf_sampler(dev->dev.chip, &txf)
         ? hk_descriptor_table_add(dev, &h->table, &txf, sampler_size, &index)
         : vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                     "%s cannot pack the reserved texel-fetch sampler",
                     agx_chip_name(dev->dev.chip));
      if (result != VK_SUCCESS) {
         hk_descriptor_table_finish(dev, &h->table);
         ralloc_free(h->ht);
         return result;
      }
      assert(index == 0);
   }
   simple_mtx_init(&h->lock, mtx_plain);
   return VK_SUCCESS;
}

static void
hk_destroy_sampler_heap(struct hk_device *dev, struct hk_sampler_heap *h)
{
   hk_descriptor_table_finish(dev, &h->table);
   ralloc_free(h->ht);
   simple_mtx_destroy(&h->lock);
}

static VkResult
hk_sampler_desc_tail_valid(struct hk_device *dev,
                           const struct hk_sampler_heap *h,
                           const struct hk_native_sampler_descriptor *desc)
{
   /* Only the first eight bytes carry recovered sampler state.  The sparse
    * tail is required to be zero, so the packed word is a complete dedup key;
    * assert that invariant before an upload can silently alias future data. */
   const uint8_t *bytes = (const uint8_t *)desc;
   for (unsigned i = sizeof(struct agx_sampler_packed);
        i < h->table.desc_size; ++i) {
      assert(bytes[i] == 0);
      if (bytes[i] != 0)
         return vk_errorf(dev, VK_ERROR_FEATURE_NOT_PRESENT,
                          "sampler descriptor byte %u is %u, not zero: the "
                          "packed dedup key would alias", i, bytes[i]);
   }
   return VK_SUCCESS;
}

static VkResult
hk_sampler_heap_add_locked(struct hk_device *dev, struct hk_sampler_heap *h,
                           const struct hk_native_sampler_descriptor *desc,
                           bool capture, struct hk_rc_sampler **out)
{
   VkResult valid = hk_sampler_desc_tail_valid(dev, h, desc);
   if (valid != VK_SUCCESS)
      return valid;

   struct agx_sampler_packed key;
   memcpy(&key, desc, sizeof(key));
   struct hash_entry *ent = _mesa_hash_table_search(h->ht, &key);
   if (ent != NULL) {
      struct hk_rc_sampler *rc = ent->data;

      assert(rc->refcount != 0);
      if (unlikely(rc->refcount == UINT32_MAX))
         return vk_error(dev, VK_ERROR_TOO_MANY_OBJECTS);
      rc->refcount++;
      rc->replay |= capture;
      *out = rc;

      return VK_SUCCESS;
   }

   struct hk_rc_sampler *rc = ralloc(h->ht, struct hk_rc_sampler);
   if (!rc)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   uint32_t index;
   VkResult result =
      capture ? hk_descriptor_table_add_replay(dev, &h->table, desc,
                                               h->table.desc_size, &index)
              : hk_descriptor_table_add(dev, &h->table, desc,
                                        h->table.desc_size, &index);
   if (result != VK_SUCCESS) {
      ralloc_free(rc);
      return result;
   }

   *rc = (struct hk_rc_sampler){
      .key = key,
      .refcount = 1,
      .index = index,
      .replay = capture,
   };

   _mesa_hash_table_insert(h->ht, &rc->key, rc);
   *out = rc;

   return VK_SUCCESS;
}

VkResult
hk_sampler_heap_add(struct hk_device *dev,
                    const struct hk_native_sampler_descriptor *desc,
                    struct hk_rc_sampler **out)
{
   struct hk_sampler_heap *h = &dev->samplers;

   simple_mtx_lock(&h->lock);
   VkResult result = hk_sampler_heap_add_locked(dev, h, desc, false, out);
   simple_mtx_unlock(&h->lock);

   return result;
}

/* For a sampler created to be captured (VK_EXT_descriptor_buffer). */
VkResult
hk_sampler_heap_add_capture(struct hk_device *dev,
                            const struct hk_native_sampler_descriptor *desc,
                            struct hk_rc_sampler **out)
{
   struct hk_sampler_heap *h = &dev->samplers;

   simple_mtx_lock(&h->lock);
   VkResult result = hk_sampler_heap_add_locked(dev, h, desc, true, out);
   simple_mtx_unlock(&h->lock);

   return result;
}

/* VK_EXT_descriptor_buffer replay: the hardware sampler must sit at the heap
 * index the captured descriptors name. Share an identical sampler when one
 * already sits at `index` (even if another identical entry occupies a
 * different slot); otherwise take that index, failing if it is in use. Every
 * live entry for a packed key chains off the hash-table entry so subsequent
 * replays at `index` still deduplicate and removal cleans up the right entry. */
VkResult
hk_sampler_heap_add_at(struct hk_device *dev,
                       const struct hk_native_sampler_descriptor *desc,
                       uint32_t index, struct hk_rc_sampler **out)
{
   struct hk_sampler_heap *h = &dev->samplers;
   VkResult valid = hk_sampler_desc_tail_valid(dev, h, desc);
   if (valid != VK_SUCCESS)
      return valid;

   struct agx_sampler_packed key;
   memcpy(&key, desc, sizeof(key));

   simple_mtx_lock(&h->lock);
   struct hash_entry *ent = _mesa_hash_table_search(h->ht, &key);
   if (ent != NULL) {
      for (struct hk_rc_sampler *rc = ent->data; rc != NULL;
           rc = rc->next_same_key) {
         if (rc->index == index) {
            assert(rc->refcount != 0);
            if (unlikely(rc->refcount == UINT32_MAX)) {
               simple_mtx_unlock(&h->lock);
               return vk_error(dev, VK_ERROR_TOO_MANY_OBJECTS);
            }
            rc->refcount++;
            rc->replay = true;
            *out = rc;
            simple_mtx_unlock(&h->lock);
            return VK_SUCCESS;
         }
      }
   }

   struct hk_rc_sampler *rc = ralloc(h->ht, struct hk_rc_sampler);
   VkResult result = rc ? hk_descriptor_table_add_at(dev, &h->table, desc,
                                                     h->table.desc_size, index)
                        : VK_ERROR_OUT_OF_HOST_MEMORY;
   if (result != VK_SUCCESS) {
      ralloc_free(rc);
      simple_mtx_unlock(&h->lock);
      return result;
   }

   *rc = (struct hk_rc_sampler){
      .key = key,
      .refcount = 1,
      .index = index,
      .replay = true,
   };
   if (ent == NULL) {
      _mesa_hash_table_insert(h->ht, &rc->key, rc);
   } else {
      struct hk_rc_sampler *head = ent->data;
      rc->next_same_key = head->next_same_key;
      head->next_same_key = rc;
   }
   *out = rc;

   simple_mtx_unlock(&h->lock);
   return VK_SUCCESS;
}

static void
hk_sampler_heap_remove_locked(struct hk_device *dev, struct hk_sampler_heap *h,
                              struct hk_rc_sampler *rc)
{
   assert(rc->refcount != 0);
   rc->refcount--;

   if (rc->refcount == 0) {
      if (rc->index < HK_SAMPLER_HEAP_MAX_SLOTS)
         BITSET_CLEAR(h->copy_1to1_safe, rc->index);
      if (rc->replay)
         hk_descriptor_table_remove_replay(dev, &h->table, rc->index);
      else
         hk_descriptor_table_remove(dev, &h->table, rc->index);
      /* Unlink from the per-key chain. Promoting the successor in place keeps
       * the identical key and hash in the existing bucket without allocation. */
      struct hash_entry *ent = _mesa_hash_table_search(h->ht, &rc->key);
      if (ent != NULL) {
         if (ent->data == rc) {
            if (rc->next_same_key != NULL) {
               struct hk_rc_sampler *next = rc->next_same_key;
               ent->key = &next->key;
               ent->data = next;
            } else {
               _mesa_hash_table_remove(h->ht, ent);
            }
         } else {
            struct hk_rc_sampler *prev = ent->data;
            while (prev != NULL && prev->next_same_key != rc)
               prev = prev->next_same_key;
            assert(prev != NULL);
            if (prev != NULL)
               prev->next_same_key = rc->next_same_key;
         }
      }
      ralloc_free(rc);
   }
}

void
hk_sampler_heap_remove(struct hk_device *dev, struct hk_rc_sampler *rc)
{
   struct hk_sampler_heap *h = &dev->samplers;

   simple_mtx_lock(&h->lock);
   hk_sampler_heap_remove_locked(dev, h, rc);
   simple_mtx_unlock(&h->lock);
}

void
hk_sampler_heap_note_copy_1to1_safe(struct hk_device *dev,
                                    struct hk_rc_sampler *rc, bool safe,
                                    int delta)
{
   struct hk_sampler_heap *h = &dev->samplers;
   if (!rc || !h->ht || rc->index >= HK_SAMPLER_HEAP_MAX_SLOTS)
      return;

   simple_mtx_lock(&h->lock);
   if (safe) {
      if (delta > 0) {
         assert(rc->copy_1to1_safe_refs < UINT32_MAX);
         if (likely(rc->copy_1to1_safe_refs < UINT32_MAX))
            rc->copy_1to1_safe_refs++;
      } else if (rc->copy_1to1_safe_refs > 0) {
         rc->copy_1to1_safe_refs--;
      }
   } else {
      if (delta > 0) {
         assert(rc->copy_1to1_unsafe_refs < UINT32_MAX);
         if (likely(rc->copy_1to1_unsafe_refs < UINT32_MAX))
            rc->copy_1to1_unsafe_refs++;
      } else if (rc->copy_1to1_unsafe_refs > 0) {
         rc->copy_1to1_unsafe_refs--;
      }
   }
   if (rc->copy_1to1_safe_refs > 0 && rc->copy_1to1_unsafe_refs == 0)
      BITSET_SET(h->copy_1to1_safe, rc->index);
   else
      BITSET_CLEAR(h->copy_1to1_safe, rc->index);
   simple_mtx_unlock(&h->lock);
}

bool
hk_sampler_heap_is_copy_1to1_safe(struct hk_device *dev, uint16_t raw_index)
{
   struct hk_sampler_heap *h = &dev->samplers;
   if (!h->ht || raw_index >= HK_SAMPLER_HEAP_MAX_SLOTS)
      return false;

   simple_mtx_lock(&h->lock);
   const bool safe = BITSET_TEST(h->copy_1to1_safe, raw_index);
   simple_mtx_unlock(&h->lock);
   return safe;
}

/* Register the kernel-maintained VM status mirror so the per-wait
 * device-lost check is a load instead of a GET_PARAMS ioctl. The kernel stores a job's sticky error in the word before it
 * signals that job's fence, exactly the ordering the per-wait query relies
 * on, and refuses registration whenever the query could report more than the
 * VM's own status. Any failure here leaves the query path in place.
 */
static void
hk_init_vm_status_mirror(struct hk_device *dev)
{
   /* virtio: dev->dev.fd is the virtgpu fd, asahi ioctls don't go there. */
   if (dev->dev.is_virtio ||
       !(dev->dev.params.features & DRM_ASAHI_FEATURE_VM_STATUS) ||
       !(dev->dev.params.features & DRM_ASAHI_FEATURE_VM_STATUS_MIRROR))
      return;

   /* drm/aurora keeps the word in the status page every VM maps: read it
    * there. hk_finish_vm_status_mirror() drops it before agx_close_device()
    * destroys the VM and unmaps the page. */
   const int32_t *direct = agx_vm_status_word(&dev->dev);
   if (direct) {
      dev->vm_status_mirror.word = (int32_t *)direct;
      return;
   }

   struct agx_bo *bo =
      agx_bo_create(&dev->dev, 16384, 0, AGX_BO_WRITEBACK, "VM status mirror");
   if (!bo)
      return;

   int32_t *word = agx_bo_map(bo);
   if (!word) {
      agx_bo_unreference(&dev->dev, bo);
      return;
   }
   __atomic_store_n(word, 0, __ATOMIC_RELEASE);

   struct drm_asahi_vm_status_mirror mirror = {
      .vm_id = dev->dev.vm_id,
      .handle = bo->uapi_handle,
      .offset = 0,
   };
   struct drm_asahi_get_params query = {
      .param_group = DRM_ASAHI_PARAM_GROUP_VM_STATUS_MIRROR,
      .pointer = (uintptr_t)&mirror,
      .size = sizeof(mirror),
   };
   if (dev->dev.ops.simple_ioctl(&dev->dev, DRM_IOCTL_ASAHI_GET_PARAMS, &query)) {
      agx_bo_unreference(&dev->dev, bo);
      return;
   }

   dev->vm_status_mirror.bo = bo;
   dev->vm_status_mirror.word = word;
}

#define HK_CODE_CHUNK_INITIAL_SIZE (128u * 1024u)
#define HK_CODE_CHUNK_MAX_SIZE_8G  (256u * 1024u)
#define HK_CODE_CHUNK_MAX_SIZE_16G (512u * 1024u)
#define HK_CODE_CHUNK_MAX_SIZE     (1024u * 1024u)
#define HK_CODE_ALIGNMENT          256u

/* Reserve 128 MiB of the 4 GiB USC window for non-shader runtime slabs
 * (Ioto program slabs, USC command slabs, BG/EOT) so shader compilation
 * cannot starve command-buffer recording. */
#define HK_CODE_USC_RESERVE_BYTES  (128ull * 1024u * 1024u)

struct hk_code_dedup_bo {
   struct list_head link;
   struct list_head entries;
   struct agx_bo *bo;
};

struct hk_code_dedup_key {
   blake3_hash blake3;
   uint32_t size;
};

struct hk_code_dedup_entry {
   struct hk_code_dedup_key key;
   uint32_t offset;
   struct agx_bo *bo;
   struct list_head bo_link;
};

static uint32_t
hk_code_dedup_hash(const void *key)
{
   const struct hk_code_dedup_key *k = key;
   uint32_t h;
   memcpy(&h, k->blake3, sizeof(h));
   return h ^ k->size;
}

static bool
hk_code_dedup_equal(const void *a, const void *b)
{
   const struct hk_code_dedup_key *ka = a;
   const struct hk_code_dedup_key *kb = b;
   return ka->size == kb->size &&
          memcmp(ka->blake3, kb->blake3, sizeof(ka->blake3)) == 0;
}

struct hk_code_waiter {
   struct hk_code_waiter *next;
   struct util_queue_fence ready;
};

/* A hash entry with NULL data points to the uploader's stack key. Only
 * callers requesting those same bytes wait, each on its own stack fence. */
struct hk_code_pending {
   struct hk_code_dedup_key key;
   struct hk_code_waiter *waiters;
};

struct hk_code_shard {
   /* Keep the contended lock off the lookup table's read-mostly lines. */
   alignas(128) simple_mtx_t lock;
   alignas(128) struct hash_table ht;
};

struct hk_code_dedup {
   struct hk_code_shard shards[16];
};

static struct hk_code_shard *
hk_code_shard_for(struct hk_code_dedup *dedup, uint32_t hash)
{
   return &dedup->shards[hash % ARRAY_SIZE(dedup->shards)];
}

/* Refill checks two BOs in rotation, so it can reclaim dead BOs faster
 * than they are added without rescanning all live shaders at each roll.
 * Under USC pressure or after allocation failure, check the entire list.
 * Lock order is refill (if held), shards in ascending order, then heap.
 * Hits take their reference under a shard lock, so refcnt == 1 is stable
 * until removal. Release BOs outside the lookup and allocator locks. */
static bool
hk_code_heap_sweep_dead(struct hk_device *dev, bool full)
{
   struct hk_code_heap *heap = &dev->code_heap;
   struct hk_code_dedup *dedup = heap->dedup;
   if (!dedup)
      return false;

   /* Cold refills normally see only live BOs. Rotate past them without
    * stopping lookups. Carry no pointers across the unlock: a concurrent
    * sweep can reclaim a candidate and a hit can revive it. */
   simple_mtx_lock(&heap->lock);
   unsigned count = heap->dedup_bo_ht->entries;
   if (!full)
      count = MIN2(count, 2u);
   while (count) {
      struct hk_code_dedup_bo *dbo =
         list_first_entry(&heap->dedup_bos, struct hk_code_dedup_bo, link);
      if (p_atomic_read(&dbo->bo->refcnt) == 1)
         break;
      list_del(&dbo->link);
      list_addtail(&dbo->link, &heap->dedup_bos);
      --count;
   }
   simple_mtx_unlock(&heap->lock);
   if (!count)
      return false;

   struct list_head dead_bos;
   list_inithead(&dead_bos);

   for (unsigned i = 0; i < ARRAY_SIZE(dedup->shards); ++i)
      simple_mtx_lock(&dedup->shards[i].lock);
   simple_mtx_lock(&heap->lock);
   count = full ? heap->dedup_bo_ht->entries
                : MIN2(count, heap->dedup_bo_ht->entries);
   for (unsigned i = 0; i < count; ++i) {
      struct hk_code_dedup_bo *dbo =
         list_first_entry(&heap->dedup_bos, struct hk_code_dedup_bo, link);
      list_del(&dbo->link);
      if (p_atomic_read(&dbo->bo->refcnt) != 1) {
         list_addtail(&dbo->link, &heap->dedup_bos);
         continue;
      }
      list_for_each_entry_safe(struct hk_code_dedup_entry, ent,
                               &dbo->entries, bo_link) {
         const uint32_t hash = hk_code_dedup_hash(&ent->key);
         struct hash_table *ht = &hk_code_shard_for(dedup, hash)->ht;
         struct hash_entry *he =
            _mesa_hash_table_search_pre_hashed(ht, hash, &ent->key);
         if (he && he->data == ent)
            _mesa_hash_table_remove(ht, he);
         list_del(&ent->bo_link);
         free(ent);
      }
      _mesa_hash_table_remove_key(heap->dedup_bo_ht, dbo->bo);
      list_addtail(&dbo->link, &dead_bos);
   }
   simple_mtx_unlock(&heap->lock);
   for (unsigned i = 0; i < ARRAY_SIZE(dedup->shards); ++i)
      simple_mtx_unlock(&dedup->shards[i].lock);

   const bool freed_any = !list_is_empty(&dead_bos);
   list_for_each_entry_safe(struct hk_code_dedup_bo, dbo, &dead_bos, link) {
      list_del(&dbo->link);
      agx_bo_unreference(&dev->dev, dbo->bo);
      free(dbo);
   }
   return freed_any;
}

static bool
hk_code_heap_clear_dedup(struct hk_device *dev)
{
   struct hk_code_heap *heap = &dev->code_heap;
   struct hk_code_dedup *dedup;
   struct hash_table *old_bo_ht = NULL;
   struct list_head old_bos;
   list_inithead(&old_bos);

   simple_mtx_lock(&heap->lock);
   dedup = heap->dedup;
   old_bo_ht = heap->dedup_bo_ht;
   heap->dedup = NULL;
   heap->dedup_bo_ht = NULL;
   if (heap->dedup_bos.next) {
      list_splicetail(&heap->dedup_bos, &old_bos);
      list_inithead(&heap->dedup_bos);
   }
   simple_mtx_unlock(&heap->lock);

   bool freed_any = false;
   list_for_each_entry_safe(struct hk_code_dedup_bo, dbo, &old_bos, link) {
      list_del(&dbo->link);
      list_for_each_entry_safe(struct hk_code_dedup_entry, ent, &dbo->entries,
                               bo_link) {
         list_del(&ent->bo_link);
         free(ent);
      }
      agx_bo_unreference(&dev->dev, dbo->bo);
      free(dbo);
      freed_any = true;
   }
   if (old_bo_ht)
      _mesa_hash_table_destroy(old_bo_ht, NULL);
   if (dedup) {
      for (unsigned i = 0; i < ARRAY_SIZE(dedup->shards); ++i) {
         _mesa_hash_table_fini(&dedup->shards[i].ht, NULL);
         simple_mtx_destroy(&dedup->shards[i].lock);
      }
      align_free(dedup);
   }
   return freed_any;
}

static bool
hk_code_usc_has_headroom(struct hk_device *dev, size_t alloc_bytes,
                         uint64_t *usc_free_out)
{
   /* Unit tests that mock agx_bo_create leave shader_base == 0 and usc_heap
    * uninitialized. Every real AGX2/AGX3 device initializes shader_base and
    * usc_heap in agx_open_device(). */
   if (!dev->dev.shader_base)
      return true;

   simple_mtx_lock(&dev->dev.usc_vma_lock);
   const uint64_t usc_free = dev->dev.usc_heap.free_size;
   simple_mtx_unlock(&dev->dev.usc_vma_lock);

   if (usc_free_out)
      *usc_free_out = usc_free;

   const uint64_t guard = dev->dev.guard_size;
   if ((uint64_t)alloc_bytes > UINT64_MAX - guard ||
       (uint64_t)alloc_bytes + guard > UINT64_MAX - HK_CODE_USC_RESERVE_BYTES)
      return false;

   const uint64_t need =
      HK_CODE_USC_RESERVE_BYTES + (uint64_t)alloc_bytes + guard;
   return usc_free >= need;
}

uint32_t
hk_code_heap_max_chunk_size(uint64_t sysmem_B)
{
   if (sysmem_B <= 8ull * 1024 * 1024 * 1024)
      return HK_CODE_CHUNK_MAX_SIZE_8G;
   if (sysmem_B <= 16ull * 1024 * 1024 * 1024)
      return HK_CODE_CHUNK_MAX_SIZE_16G;
   return HK_CODE_CHUNK_MAX_SIZE;
}

void
hk_code_heap_init(struct hk_code_heap *heap, uint64_t sysmem_B)
{
   simple_mtx_init(&heap->lock, mtx_plain);
   simple_mtx_init(&heap->refill_lock, mtx_plain);
   heap->chunk = NULL;
   heap->offset = 0;
   heap->max_chunk_size = hk_code_heap_max_chunk_size(sysmem_B);
   heap->next_chunk_size =
      MIN2(HK_CODE_CHUNK_INITIAL_SIZE, heap->max_chunk_size);
   list_inithead(&heap->dedup_bos);
   heap->dedup =
      align_malloc(sizeof(*heap->dedup), alignof(struct hk_code_dedup));
   heap->dedup_bo_ht =
      _mesa_hash_table_create(NULL, _mesa_hash_pointer, _mesa_key_pointer_equal);
   if (!heap->dedup || !heap->dedup_bo_ht) {
      align_free(heap->dedup);
      if (heap->dedup_bo_ht)
         _mesa_hash_table_destroy(heap->dedup_bo_ht, NULL);
      heap->dedup = NULL;
      heap->dedup_bo_ht = NULL;
      return;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(heap->dedup->shards); ++i) {
      struct hk_code_shard *shard = &heap->dedup->shards[i];
      simple_mtx_init(&shard->lock, mtx_plain);
      _mesa_hash_table_init(&shard->ht, NULL, hk_code_dedup_hash,
                            hk_code_dedup_equal);
   }
}

void
hk_code_heap_finish(struct hk_device *dev)
{
   hk_code_heap_clear_dedup(dev);
   agx_bo_unreference(&dev->dev, dev->code_heap.chunk);
   dev->code_heap.chunk = NULL;
   dev->code_heap.offset = 0;
   simple_mtx_destroy(&dev->code_heap.refill_lock);
   simple_mtx_destroy(&dev->code_heap.lock);
}

static struct agx_bo *
hk_code_create_bo(struct hk_device *dev, size_t size)
{
   /* Slow path (new chunk or oversized shader): reclaim chunks whose shaders
    * have all been destroyed so destroyed pipelines do not pin USC space. */
   hk_code_heap_sweep_dead(dev, false);

   uint64_t usc_free = 0;
   if (!hk_code_usc_has_headroom(dev, size, &usc_free)) {
      agx_bo_cache_evict_all(&dev->dev);
      if (!hk_code_usc_has_headroom(dev, size, &usc_free)) {
         if (hk_code_heap_sweep_dead(dev, true))
            agx_bo_cache_evict_all(&dev->dev);
         if (!hk_code_usc_has_headroom(dev, size, &usc_free)) {
            mesa_loge_once(
               "hk_code_alloc: USC window headroom exhausted "
               "(free 0x%" PRIx64 " B, need %zu B + %llu B reserve)",
               usc_free, size, (unsigned long long)HK_CODE_USC_RESERVE_BYTES);
            return NULL;
         }
      }
   }

   struct agx_bo *bo =
      agx_bo_create(&dev->dev, size, 0,
                    AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_SHADER_HEAP,
                    "Shader code");
   if (!bo && hk_code_heap_sweep_dead(dev, true)) {
      agx_bo_cache_evict_all(&dev->dev);
      bo = agx_bo_create(&dev->dev, size, 0,
                         AGX_BO_EXEC | AGX_BO_LOW_VA | AGX_BO_SHADER_HEAP,
                         "Shader code");
   }
   return bo;
}

static struct agx_bo *
hk_code_try_alloc_locked(struct hk_code_heap *heap, size_t size, uint32_t *offset)
{
   const uint32_t at = ALIGN_POT(heap->offset, HK_CODE_ALIGNMENT);
   if (!heap->chunk || (heap->max_chunk_size && size > heap->max_chunk_size) ||
       size > heap->chunk->size || at > heap->chunk->size - size)
      return NULL;

   heap->offset = at + (uint32_t)size;
   *offset = at;
   agx_bo_reference(heap->chunk);
   return heap->chunk;
}

static struct agx_bo *
hk_code_alloc_slow(struct hk_device *dev, size_t size, uint32_t *offset)
{
   struct hk_code_heap *heap = &dev->code_heap;
   const uint32_t max_chunk =
      heap->max_chunk_size ? heap->max_chunk_size : HK_CODE_CHUNK_MAX_SIZE;

   if (size > max_chunk) {
      struct agx_bo *bo = hk_code_create_bo(dev, size);
      if (!bo || !agx_bo_map(bo)) {
         agx_bo_unreference(&dev->dev, bo);
         return NULL;
      }
      *offset = 0;
      return bo;
   }

   /* Only one thread needs to create the next chunk. Keep GEM_CREATE,
    * VM_BIND and mmap outside both the allocator and lookup locks. */
   simple_mtx_lock(&heap->refill_lock);
   simple_mtx_lock(&heap->lock);
   struct agx_bo *bo = hk_code_try_alloc_locked(heap, size, offset);
   uint32_t chunk_size = heap->next_chunk_size
                            ? heap->next_chunk_size
                            : MIN2(HK_CODE_CHUNK_INITIAL_SIZE, max_chunk);
   simple_mtx_unlock(&heap->lock);
   if (bo) {
      simple_mtx_unlock(&heap->refill_lock);
      return bo;
   }

   chunk_size = MIN2(chunk_size, max_chunk);
   while (chunk_size < size)
      chunk_size = chunk_size <= max_chunk / 2u ? chunk_size * 2u : max_chunk;

   struct agx_bo *new_chunk = hk_code_create_bo(dev, chunk_size);
   if (!new_chunk || !agx_bo_map(new_chunk)) {
      simple_mtx_unlock(&heap->refill_lock);
      agx_bo_unreference(&dev->dev, new_chunk);
      return NULL;
   }

   simple_mtx_lock(&heap->lock);
   struct agx_bo *old = heap->chunk;
   heap->chunk = new_chunk;
   heap->offset = (uint32_t)size;
   heap->next_chunk_size =
      chunk_size <= max_chunk / 2u ? chunk_size * 2u : max_chunk;
   *offset = 0;
   agx_bo_reference(new_chunk);
   simple_mtx_unlock(&heap->lock);
   simple_mtx_unlock(&heap->refill_lock);
   agx_bo_unreference(&dev->dev, old);
   return new_chunk;
}

struct agx_bo *
hk_code_alloc(struct hk_device *dev, size_t size, uint32_t *offset)
{
   struct hk_code_heap *heap = &dev->code_heap;
   simple_mtx_lock(&heap->lock);
   struct agx_bo *bo = hk_code_try_alloc_locked(heap, size, offset);
   simple_mtx_unlock(&heap->lock);
   return bo ? bo : hk_code_alloc_slow(dev, size, offset);
}

/* The caller's allocation reference pins the BO until publication.
 * Only the heap lock is needed to update its reverse index. */
static bool
hk_code_track_locked(struct hk_code_heap *heap, struct agx_bo *bo,
                     struct hk_code_dedup_entry *ent)
{
   struct hash_entry *he = _mesa_hash_table_search(heap->dedup_bo_ht, bo);
   struct hk_code_dedup_bo *dbo = he ? he->data : NULL;
   if (!dbo) {
      dbo = malloc(sizeof(*dbo));
      if (!dbo)
         return false;
      if (!_mesa_hash_table_insert(heap->dedup_bo_ht, bo, dbo)) {
         free(dbo);
         return false;
      }
      dbo->bo = bo;
      agx_bo_reference(bo);
      list_inithead(&dbo->entries);
      list_addtail(&dbo->link, &heap->dedup_bos);
   }
   ent->bo = bo;
   list_addtail(&ent->bo_link, &dbo->entries);
   return true;
}

struct agx_bo *
hk_code_upload(struct hk_device *dev, const void *data, size_t size,
               uint32_t *offset)
{
   if (!data || !size)
      return NULL;

   struct hk_code_heap *heap = &dev->code_heap;
   if (unlikely(!heap->dedup || size > UINT32_MAX)) {
      struct agx_bo *bo = hk_code_alloc(dev, size, offset);
      if (!bo)
         return NULL;
      agx_bo_assert_range(bo, *offset, size);
      memcpy((uint8_t *)agx_bo_map(bo) + *offset, data, size);
      return bo;
   }

   struct hk_code_pending pending;
   _mesa_blake3_compute(data, size, pending.key.blake3);
   pending.key.size = (uint32_t)size;
   const uint32_t hash = hk_code_dedup_hash(&pending.key);
   struct hk_code_shard *shard = hk_code_shard_for(heap->dedup, hash);

   simple_mtx_lock(&shard->lock);
   struct hash_entry *he;
   for (;;) {
      he = _mesa_hash_table_search_pre_hashed(&shard->ht, hash, &pending.key);
      if (!he)
         break;

      struct hk_code_dedup_entry *ent = he->data;
      if (ent) {
         struct agx_bo *bo = ent->bo;
         agx_bo_reference(bo);
         *offset = ent->offset;
         simple_mtx_unlock(&shard->lock);
         return bo;
      }

      /* Recheck the table after waking. The uploader may have failed or
       * its BO may already have been reclaimed. Reacquire the lock before
       * destroying the fence so the publisher has finished signalling it. */
      struct hk_code_pending *owner =
         container_of(he->key, struct hk_code_pending, key);
      struct hk_code_waiter waiter = {.next = owner->waiters};
      util_queue_fence_init(&waiter.ready);
      util_queue_fence_reset(&waiter.ready);
      owner->waiters = &waiter;
      simple_mtx_unlock(&shard->lock);
      util_queue_fence_wait(&waiter.ready);
      simple_mtx_lock(&shard->lock);
      util_queue_fence_destroy(&waiter.ready);
   }

   pending.waiters = NULL;
   const bool reserved = _mesa_hash_table_insert_pre_hashed(
      &shard->ht, hash, &pending.key, NULL) != NULL;
   simple_mtx_unlock(&shard->lock);

   struct hk_code_dedup_entry *ent = reserved ? malloc(sizeof(*ent)) : NULL;
   simple_mtx_lock(&heap->lock);
   struct agx_bo *bo = hk_code_try_alloc_locked(heap, size, offset);
   if (!bo) {
      simple_mtx_unlock(&heap->lock);
      bo = hk_code_alloc_slow(dev, size, offset);
      simple_mtx_lock(&heap->lock);
   }
   const bool tracked = bo && ent && hk_code_track_locked(heap, bo, ent);
   simple_mtx_unlock(&heap->lock);

   if (bo) {
      agx_bo_assert_range(bo, *offset, size);
      memcpy((uint8_t *)agx_bo_map(bo) + *offset, data, size);
   }
   if (!reserved)
      return bo;

   if (tracked) {
      ent->key = pending.key;
      ent->offset = *offset;
   } else {
      free(ent);
   }

   /* Other keys may have resized the table. Replace the reservation only
    * after the copy is complete, or remove it so a waiter can retry. */
   simple_mtx_lock(&shard->lock);
   he = _mesa_hash_table_search_pre_hashed(&shard->ht, hash, &pending.key);
   assert(he && he->key == &pending.key && !he->data);
   if (tracked) {
      he->key = &ent->key;
      he->data = ent;
   } else {
      _mesa_hash_table_remove(&shard->ht, he);
   }
   for (struct hk_code_waiter *w = pending.waiters; w; w = w->next)
      util_queue_fence_signal(&w->ready);
   simple_mtx_unlock(&shard->lock);
   return bo;
}

static struct agx_bo *
hk_code_alloc_linked(struct agx_device *adev, size_t size, uint32_t *offset)
{
   return hk_code_alloc(container_of(adev, struct hk_device, dev), size,
                        offset);
}

static struct agx_bo *
hk_code_upload_linked(struct agx_device *adev, const void *data, size_t size,
                      uint32_t *offset)
{
   return hk_code_upload(container_of(adev, struct hk_device, dev), data, size,
                         offset);
}

/* Release before agx_close_device(), whose BO-cache eviction then frees the
 * object; the kernel's own reference keeps its copy of the pages valid. */
static void
hk_finish_vm_status_mirror(struct hk_device *dev)
{
   if (dev->vm_status_mirror.bo)
      agx_bo_unreference(&dev->dev, dev->vm_status_mirror.bo);
   dev->vm_status_mirror.bo = NULL;
   dev->vm_status_mirror.word = NULL;
}

VkResult
hk_check_status(struct vk_device *device)
{
   struct hk_device *dev = container_of(device, struct hk_device, vk);
   /* A geometry, tessellation or index pass needed more of the geometry heap
    * than its slot holds (LIBAGX_IMM_WRITE_HEAP_RESET), and left out or cut
    * the draws without memory. Grow the slots so later recordings fit. This
    * alone does not lose the device. */
   bool heap_overflow = false;
   for (unsigned s = 0; dev->rodata.heap_overflow && s < HK_HEAP_SLOTS; ++s)
      heap_overflow |= p_atomic_read(&dev->rodata.heap_overflow[s]) != 0;
   if (heap_overflow)
      hk_device_grow_geometry_heap(dev);
   if (dev->vm_status_mirror.word) {
      /* Acquire: the kernel stored the error before signalling the fence
       * this thread has already observed through its syncobj wait. */
      int32_t error = __atomic_load_n(dev->vm_status_mirror.word, __ATOMIC_ACQUIRE);
      if (error)
         return vk_device_set_lost(&dev->vk, "GPU VM %u failed: %s",
                                   dev->dev.vm_id, strerror(-error));
   } else if (dev->dev.async_errors) {
      /* virtio submits are asynchronous: the host counts the ones its kernel
       * rejected (a lost VM rejects every later submit) instead of failing them. */
      uint32_t errors = p_atomic_read(dev->dev.async_errors);
      if (errors != dev->async_errors_base)
         return vk_device_set_lost(&dev->vk, "host rejected %u virtio commands",
                                   errors - dev->async_errors_base);
   } else if (!dev->dev.is_virtio &&
              (dev->dev.params.features & DRM_ASAHI_FEATURE_VM_STATUS)) {
      struct drm_asahi_vm_status status = {.vm_id = dev->dev.vm_id};
      struct drm_asahi_get_params query = {
         .param_group = DRM_ASAHI_PARAM_GROUP_VM_STATUS,
         .pointer = (uintptr_t)&status,
         .size = sizeof(status),
      };
      /* A DRM syncobj can signal an error fence successfully. The kernel
       * publishes this sticky VM error before signaling such a fence. */
      if (dev->dev.ops.simple_ioctl(&dev->dev, DRM_IOCTL_ASAHI_GET_PARAMS, &query))
         return vk_device_set_lost(&dev->vk, "VM status query failed: %m");
      if (status.error)
         return vk_device_set_lost(&dev->vk, "GPU VM %u failed: %s",
                                    status.vm_id, strerror(-status.error));
   }
   VkResult async_status = hk_device_check_async_fences(dev);
   if (async_status != VK_SUCCESS)
      return async_status;
   return vk_check_printf_status(&dev->vk, &dev->dev.printf);
}

/* The common wait entrypoints already invoke check_status. Their polling
 * counterparts only inspect the syncobj, so cover those two paths here too.
 * Older kernels perform no additional ioctl; known-lost devices short circuit.
 */
VKAPI_ATTR VkResult VKAPI_CALL
hk_GetFenceStatus(VkDevice device, VkFence fence)
{
   VkResult result = vk_common_GetFenceStatus(device, fence);
   if (result < 0)
      return result;

   VK_FROM_HANDLE(hk_device, dev, device);
   VkResult status = vk_device_check_status_after_wait(&dev->vk);
   return status == VK_SUCCESS ? result : status;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetSemaphoreCounterValue(VkDevice device, VkSemaphore semaphore,
                            uint64_t *value)
{
   VkResult result = vk_common_GetSemaphoreCounterValue(device, semaphore, value);
   if (result < 0)
      return result;

   VK_FROM_HANDLE(hk_device, dev, device);
   VkResult status = vk_device_check_status(&dev->vk);
   return status == VK_SUCCESS ? result : status;
}

/* Trim AGX2 spill scratch BOs only after they have sat unused for at least
 * this long and all queues are idle, avoiding per-frame re-allocation thrash
 * when an app calls vkDeviceWaitIdle() every frame. */
#define HK_SCRATCH_IDLE_TRIM_NS (5ll * 1000 * 1000 * 1000)

size_t
hk_device_trim_scratch_idle(struct hk_device *dev, int64_t now_ns,
                            int64_t idle_ns)
{
   if (agx_chip_agx3_path(dev->dev.chip))
      return 0;

   size_t freed = 0;
   simple_mtx_lock(&dev->scratch.lock);
   freed += agx_scratch_trim_if_idle(&dev->scratch.vs, now_ns, idle_ns);
   freed += agx_scratch_trim_if_idle(&dev->scratch.fs, now_ns, idle_ns);
   freed += agx_scratch_trim_if_idle(&dev->scratch.cs, now_ns, idle_ns);
   simple_mtx_unlock(&dev->scratch.lock);
   return freed;
}

/* All Borealis deferred-host-operation commands finish synchronously. A
 * completed operation has no useful work left for an additional thread.
 * Keep the common entrypoint unchanged for other drivers' compatibility
 * paths that report VK_OPERATION_DEFERRED_KHR for completed work. */
VKAPI_ATTR uint32_t VKAPI_CALL
hk_GetDeferredOperationMaxConcurrencyKHR(UNUSED VkDevice device,
                                         UNUSED VkDeferredOperationKHR operation)
{
   return 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_DeviceWaitIdle(VkDevice _device)
{
   VkResult result = vk_common_DeviceWaitIdle(_device);
   if (result == VK_SUCCESS) {
      VK_FROM_HANDLE(hk_device, dev, _device);
      hk_device_trim_scratch_idle(dev, os_time_get_nano(),
                                  HK_SCRATCH_IDLE_TRIM_NS);
   }
   return result;
}

static VkResult
hk_get_timestamp(struct vk_device *device, uint64_t *timestamp)
{
   struct hk_device *dev = container_of(device, struct hk_device, vk);
   *timestamp = agx_get_gpu_timestamp(&dev->dev);
   return VK_SUCCESS;
}

/*
 * Residency of one byte of a sparse residency buffer, read from that buffer's
 * live bitmap exactly the way hk_g17p_sparse_buffer_copy() and
 * lower_sparse_buffer_deref() read it: a header carrying the resource base and
 * the page count, followed by one bit per AIL page.  Reading it in the shader
 * rather than at record time is what lets a sparse bind submitted after the
 * command buffer was recorded still affect this dispatch.
 *
 * Every dereference is funnelled through the zero page when the value that
 * produced it is not trustworthy, so no branch is needed and no load can fault.
 */
static nir_def *
hk_g17p_page_resident(nir_builder *b, nir_def *safe_map, nir_def *has_map,
                      nir_def *resource_base, nir_def *page_count,
                      nir_def *addr)
{
   static_assert(AIL_PAGESIZE == (1u << 14), "update shader lookup");
   nir_def *page = nir_ushr_imm(b, nir_isub(b, addr, resource_base), 14);
   nir_def *in_range = nir_ult(b, page, nir_u2u64(b, page_count));
   nir_def *valid = nir_iand(b, has_map, in_range);

   nir_def *word_addr = nir_iadd_imm(
      b,
      nir_iadd(b, safe_map,
               nir_imul_imm(b, nir_ushr_imm(b, page, 5), sizeof(uint32_t))),
      sizeof(struct hk_sparse_buffer_map_header));
   nir_def *safe_word_addr = nir_bcsel(
      b, valid, word_addr, nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));
   nir_def *word = nir_load_global(b, 1, 32, safe_word_addr,
                                   .align_mul = sizeof(uint32_t));
   /* Test the bit with a variable MASK, not `(word >> (page & 31)) & 1`.
    * nir_opt_algebraic drops the `& 31` because NIR defines a shift to mask
    * its count, agx_nir_fuse_algebraic_late then folds the result into
    * ubitfield_extract(word, page, 1), and that pass runs before
    * agx_nir_lower_algebraic_late puts AGX's shift mask back -- so the raw
    * page number would reach the hardware as the extract offset.  Same shape,
    * same reason, as lower_sparse_buffer_deref() and
    * lower_sparse_buffer_texture(); an argument buffer past 512 KB would
    * otherwise read its residency from an arbitrary bit. */
   nir_def *mask =
      nir_ishl(b, nir_imm_int(b, 1), nir_iand_imm(b, nir_u2u32(b, page), 31));

   return nir_iand(b, in_range, nir_ine_imm(b, nir_iand(b, word, mask), 0));
}

/*
 * Residency of a whole VkDispatchIndirectCommand.
 *
 * The record is twelve bytes at a four-byte-aligned offset, so it can straddle
 * a page boundary: at offset 16376 or 16380 within a 16 KiB page its tail lives
 * in the next one.  Testing only the first page there would let the z or y
 * count come from the scratch page, which is exactly the arbitrary grid this
 * lookup exists to prevent, so test the last byte as well.  Where both bytes
 * share a page the second lookup reads the same word and costs one load.
 */
static nir_def *
hk_g17p_grid_helper_resident(nir_builder *b, nir_def *root, nir_def *grid_addr)
{
   nir_def *map_addr = nir_load_global(
      b, 1, 64,
      nir_iadd_imm(b, root,
                   hk_root_descriptor_offset(cs.grid_helper_sparse_map_addr)),
      .align_mul = 8);
   nir_def *has_map = nir_ine_imm(b, map_addr, 0);
   nir_def *safe_map = nir_bcsel(b, has_map, map_addr,
                                 nir_imm_int64(b, AGX_ZERO_PAGE_ADDRESS));

   nir_def *resource_base = nir_load_global(
      b, 1, 64,
      nir_iadd_imm(b, safe_map,
                   offsetof(struct hk_sparse_buffer_map_header,
                            resource_base)),
      .align_mul = alignof(uint64_t));
   nir_def *page_count = nir_load_global(
      b, 1, 32,
      nir_iadd_imm(b, safe_map,
                   offsetof(struct hk_sparse_buffer_map_header, page_count)),
      .align_mul = alignof(uint32_t));

   nir_def *first = hk_g17p_page_resident(b, safe_map, has_map, resource_base,
                                          page_count, grid_addr);
   nir_def *last = hk_g17p_page_resident(
      b, safe_map, has_map, resource_base, page_count,
      nir_iadd_imm(b, grid_addr, sizeof(VkDispatchIndirectCommand) - 1));

   /* No bitmap means this is not a sparse residency buffer, so every byte of
    * it is there to be read. */
   return nir_ior(b, nir_inot(b, has_map), nir_iand(b, first, last));
}

/*
 * The native G17P indirect-compute grid helper.
 *
 * A native indirect dispatch is two CDM records: a direct-shaped main launch
 * with bit 23 set, whose inline dimension words the hardware ignores, and a
 * compact helper launch naming a program plus a six-u32 geometry block.  The
 * compact record carries no dimensions and no argument table, so nothing in
 * the command stream can turn a runtime VkDispatchIndirectCommand into a
 * launch geometry except a program that reads it and writes the block.
 *
 * The contract this implements is agx3b_grid_helper_core.h's, which was
 * grounded byte-exactly against Apple's own compiler: geometry[0..2] are
 * GLOBAL THREAD counts (threadgroups * local size), geometry[3..5] are the
 * local size.  The kernel is written in NIR rather than reusing Apple's
 * compiled image because that image's uniform ABI is not established, while
 * Honeykrisp's own root ABI is the one every other G17P compute dispatch
 * already uses.
 *
 * Every invocation writes the same six values, so the helper needs no
 * invocation guard and therefore no system values: the compact record does not
 * say how many threads it launches, and an idempotent kernel is correct for
 * any answer.
 */
static VkResult
hk_build_g17p_grid_helper(struct hk_device *dev,
                          const VkAllocationCallbacks *pAllocator,
                          bool sparse, struct hk_api_shader **helper)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      sparse ? "G17P indirect grid helper (sparse)"
             : "G17P indirect grid helper");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *root = nir_load_root_agx(&b);
   nir_def *grid_addr = nir_load_global(
      &b, 1, 64,
      nir_iadd_imm(&b, root, hk_root_descriptor_offset(cs.group_count_addr)),
      .align_mul = 8);
   nir_def *geometry_addr = nir_load_global(
      &b, 1, 64,
      nir_iadd_imm(&b, root,
                   hk_root_descriptor_offset(cs.grid_helper_geometry_addr)),
      .align_mul = 8);
   nir_def *local = nir_load_global(
      &b, 3, 32,
      nir_iadd_imm(&b, root,
                   hk_root_descriptor_offset(cs.grid_helper_local_size)),
      .align_mul = 4);

   /* VkDispatchIndirectCommand is exactly three u32 threadgroup counts. */
   nir_def *groups = nir_load_global(&b, 3, 32, grid_addr, .align_mul = 4);

   /* sparseResidencyNonResidentStrict is advertised, so arguments in an
    * unbound page must read as zero.  The primary mapping sends those
    * reads to the scratch page instead, so substitute the zero grid here
    * rather than relying on the read-only shadow. */
   if (sparse) {
      nir_def *resident =
         hk_g17p_grid_helper_resident(&b, root, grid_addr);
      groups = nir_bcsel(&b, resident, groups, nir_imm_zero(&b, 3, 32));
   }

   nir_def *global = nir_imul(&b, groups, local);

   nir_store_global(&b, global, geometry_addr, .align_mul = 4);
   nir_store_global(&b, local,
                    nir_iadd_imm(&b, geometry_addr,
                                 AGX3_G17P_INDIRECT_GEOMETRY_LOCAL_OFFSET),
                    .align_mul = 4);

   struct vk_shader_compile_info info = {
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
      .stage = MESA_SHADER_COMPUTE,
   };
   return hk_compile_shader(dev, &info, NULL, NULL, pAllocator, helper);
}

static void
hk_destroy_g17p_grid_helpers(struct hk_device *dev,
                             const VkAllocationCallbacks *pAllocator)
{
   struct hk_api_shader **helpers[] = {
      &dev->g17p_grid_helper,
      &dev->g17p_grid_helper_sparse,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(helpers); ++i) {
      if (*helpers[i]) {
         hk_api_shader_destroy(&dev->vk, &(*helpers[i])->vk, pAllocator);
         *helpers[i] = NULL;
      }
   }
}

/* The helpers are internal shaders built from fixed NIR, like the empty
 * fragment shader: a failure to compile one is a driver bug or an allocation
 * failure, never a property of the application, so it fails device creation
 * instead of leaving a device that refuses every indirect dispatch at record
 * time. */
static VkResult
hk_init_g17p_grid_helper(struct hk_device *dev,
                         const VkAllocationCallbacks *pAllocator)
{
   if (!agx_chip_native_indirect_compute(dev->dev.chip))
      return VK_SUCCESS;

   /* HAL200 (G16G/G17P) and G15 with the HAL200-layout spill-carrying launch
    * emit Mode-1 GROUPS_MODE (0x08000000) directly for non-sparse indirect
    * dispatches and only need the sparse residency grid helper. Legacy G15
    * keeps the non-sparse grid helper for Mode-2 launches. */
   VkResult result = VK_SUCCESS;
   if (!agx_dev_native_indirect_groups(&dev->dev)) {
      result = hk_build_g17p_grid_helper(dev, pAllocator, false,
                                         &dev->g17p_grid_helper);
   }

   /* Only a sparse residency buffer can carry a residency bitmap, so only a
    * device that enabled the feature can ever select this helper; skip
    * compiling it otherwise. */
   if (result == VK_SUCCESS && dev->vk.enabled_features.sparseResidencyBuffer)
      result = hk_build_g17p_grid_helper(dev, pAllocator, true,
                                         &dev->g17p_grid_helper_sparse);

   if (result == VK_SUCCESS)
      return VK_SUCCESS;

   hk_destroy_g17p_grid_helpers(dev, pAllocator);

   /* Running out of memory is reported as such. Any other compiler result
    * (FEATURE_NOT_PRESENT, UNKNOWN) describes the helper, not anything the
    * application asked for, and is not a vkCreateDevice result an
    * application can act on. */
   if (result == VK_ERROR_OUT_OF_HOST_MEMORY ||
       result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
      return result;

   return vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                    "G17P indirect grid helper failed to compile: %s",
                    vk_Result_to_str(result));
}

/* Whether memory can be mapped at a second GPU virtual address at any time
 * in the life of `dev`, from what it enabled (hk_cdm_alias_scope()):
 *
 * - sparse buffers and images, and capture/replay buffers of
 *   VK_EXT_buffer_device_address, have an address of their own, and the
 *   memory bound to them keeps its own as well;
 * - an fd import gets an address of its own. Importing one GEM object again,
 *   our own export included, gives the same BO and address (agx_bo_import()),
 *   but two dma-bufs can share pages under different GEM objects (two
 *   udmabufs over one memfd), and a host import may map a dma-buf's pages;
 * - a host import gets an address of its own, and the same pages may be
 *   imported again, or be mapped by the application at a second virtual
 *   address that another import, or memory of another kind, reaches. With
 *   hk_host_memory_import_read_only every host import is read-only for the
 *   GPU, so the GPU writes no imported page and a read through the import
 *   cannot miss a write through another address.
 *
 * Nothing else maps memory the GPU writes at two addresses: capture/replay
 * memory has its address in the capture/replay region alone, and other
 * buffers and images bound to it take that address; the read-only shadow of
 * every allocation is read only through sparse buffers; and the driver's
 * other second mappings (descriptor tables, acceleration structure tables,
 * shader code) hold memory written by the CPU alone. The structures of these
 * features may only be used when they are enabled, so a device that enabled
 * none of them never has such memory.
 *
 * With VA-tagged caches every resource through which these features map
 * memory at a second address is seen as it is created, so the scope follows
 * the live ones instead (host_alias.dynamic, hk_cdm_alias_scope()): buffers
 * and image planes with an address of their own, fd and dma-buf imports,
 * and host imports that may alias (hk_host_import_aliases()). An
 * acceleration structure's address is its buffer's, also on replay, so its
 * capture/replay is covered by the buffer's. An import of private anonymous
 * memory of this process (malloc, aligned_alloc, an anonymous private mmap)
 * that overlaps no other import of the device has its pages at no other GPU
 * address: they are mapped at one virtual address of the process, and the
 * GPU reaches them only through the import's own, unless the application
 * moved an imported range with mremap and imported it again
 * (hk_host_alias.h).
 */
static bool
hk_device_may_alias_memory(const struct hk_device *dev,
                           const struct hk_instance *instance)
{
   const struct vk_features *f = &dev->vk.enabled_features;
   const struct vk_device_extension_table *ext = &dev->vk.enabled_extensions;

   if (f->sparseBinding || f->sparseResidencyBuffer ||
       f->sparseResidencyImage2D || f->sparseResidencyImage3D ||
       f->sparseResidency2Samples || f->sparseResidency4Samples ||
       f->sparseResidency8Samples || f->sparseResidency16Samples ||
       f->sparseResidencyAliased || f->bufferDeviceAddressCaptureReplayEXT)
      return true;

   if (ext->KHR_external_memory_fd || ext->EXT_external_memory_dma_buf ||
       ext->ANDROID_native_buffer)
      return true;

   return ext->EXT_external_memory_host &&
          !instance->drirc.misc.host_memory_import_read_only;
}

/* ASAHI_MESA_DEBUG=hktrace: name at device creation every enabled feature
 * or extension through which memory can get a second GPU address
 * (hk_device_may_alias_memory()), and the rule the device took. */
static void
hk_device_trace_alias_reasons(const struct hk_device *dev,
                              const struct hk_instance *instance)
{
   const struct vk_features *f = &dev->vk.enabled_features;
   const struct vk_device_extension_table *ext = &dev->vk.enabled_extensions;
   char reasons[512] = "";
   size_t n = 0;
#define HK_ALIAS_REASON(cond, name)                                            \
   do {                                                                        \
      if ((cond) && n < sizeof(reasons))                                       \
         n += snprintf(reasons + n, sizeof(reasons) - n, " %s", name);         \
   } while (0)
   HK_ALIAS_REASON(f->sparseBinding, "sparseBinding");
   HK_ALIAS_REASON(f->sparseResidencyBuffer, "sparseResidencyBuffer");
   HK_ALIAS_REASON(f->sparseResidencyImage2D, "sparseResidencyImage2D");
   HK_ALIAS_REASON(f->sparseResidencyImage3D, "sparseResidencyImage3D");
   HK_ALIAS_REASON(f->sparseResidency2Samples || f->sparseResidency4Samples ||
                      f->sparseResidency8Samples || f->sparseResidency16Samples,
                   "sparseResidencyNSamples");
   HK_ALIAS_REASON(f->sparseResidencyAliased, "sparseResidencyAliased");
   HK_ALIAS_REASON(f->bufferDeviceAddressCaptureReplayEXT,
                   "bufferDeviceAddressCaptureReplayEXT");
   HK_ALIAS_REASON(ext->KHR_external_memory_fd, "KHR_external_memory_fd");
   HK_ALIAS_REASON(ext->EXT_external_memory_dma_buf, "EXT_external_memory_dma_buf");
   HK_ALIAS_REASON(ext->ANDROID_native_buffer, "ANDROID_native_buffer");
   HK_ALIAS_REASON(ext->EXT_external_memory_host &&
                      !instance->drirc.misc.host_memory_import_read_only,
                   "EXT_external_memory_host(writable)");
#undef HK_ALIAS_REASON
   fprintf(stderr, "M5_HOST_ALIAS device rule=%s may_alias=%u reasons:%s\n",
           dev->host_alias.dynamic ? "per-resource"
           : dev->may_alias_memory ? "per-device"
                                   : "none",
           dev->may_alias_memory, n ? reasons : " none");
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateDevice(VkPhysicalDevice physicalDevice,
                const VkDeviceCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
   VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);
   VkResult result = VK_ERROR_OUT_OF_HOST_MEMORY;
   struct hk_device *dev;
   struct hk_instance *instance = (struct hk_instance *)pdev->vk.instance;

   dev = vk_zalloc2(&instance->vk.alloc, pAllocator, sizeof(*dev), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!dev)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_device_dispatch_table dispatch_table;

   /* For secondary command buffer support, overwrite any command entrypoints
    * in the main device-level dispatch table with
    * vk_cmd_enqueue_unless_primary_Cmd*.
    */
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &vk_cmd_enqueue_unless_primary_device_entrypoints, true);

   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &hk_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &wsi_device_entrypoints, false);

   /* Populate primary cmd_dispatch table */
   vk_device_dispatch_table_from_entrypoints(&dev->cmd_dispatch,
                                             &hk_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(&dev->cmd_dispatch,
                                             &wsi_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(
      &dev->cmd_dispatch, &vk_common_device_entrypoints, false);

   /* A vk_cmd_enqueue trampoline calls cmd_dispatch on primaries: where that
    * has no function, leave the entry point NULL, so vkGetDeviceProcAddr
    * reports the hole instead of handing out a jump to address 0. Every
    * other entry in dispatch_table is also in cmd_dispatch. */
   PFN_vkVoidFunction *disp = (PFN_vkVoidFunction *)&dispatch_table;
   const PFN_vkVoidFunction *cmd_disp =
      (const PFN_vkVoidFunction *)&dev->cmd_dispatch;
   for (unsigned i = 0; i < sizeof(dispatch_table) / sizeof(*disp); i++) {
      if (!cmd_disp[i])
         disp[i] = NULL;
   }

   /* Bypass the generic vk_cmd_enqueue_unless_primary_*() trampolines on hot
    * draw/bind/dispatch commands: primary command buffers without defer_cmd
    * tail-branch directly to hk_Cmd*() with zero stack frame or indirect jump. */
   dispatch_table.CmdDraw = hk_primary_CmdDraw;
   dispatch_table.CmdDrawIndexed = hk_primary_CmdDrawIndexed;
   dispatch_table.CmdDrawMultiIndexedEXT = hk_primary_CmdDrawMultiIndexedEXT;
   dispatch_table.CmdBindDescriptorSets = hk_primary_CmdBindDescriptorSets;
   dispatch_table.CmdBindDescriptorSets2 = hk_primary_CmdBindDescriptorSets2KHR;
   dispatch_table.CmdBindVertexBuffers = hk_primary_CmdBindVertexBuffers;
   dispatch_table.CmdBindVertexBuffers2 = hk_primary_CmdBindVertexBuffers2;
   dispatch_table.CmdBindIndexBuffer = hk_primary_CmdBindIndexBuffer;
   dispatch_table.CmdBindIndexBuffer2 = hk_primary_CmdBindIndexBuffer2KHR;
   dispatch_table.CmdPushConstants = hk_primary_CmdPushConstants;
   dispatch_table.CmdPushConstants2 = hk_primary_CmdPushConstants2KHR;
   dispatch_table.CmdDispatch = hk_primary_CmdDispatch;
   dispatch_table.CmdDispatchBase = hk_primary_CmdDispatchBase;
   dispatch_table.CmdPipelineBarrier2 = hk_primary_CmdPipelineBarrier2;
   dispatch_table.CmdBeginRendering = hk_primary_CmdBeginRendering;
   dispatch_table.CmdEndRendering = hk_primary_CmdEndRendering;
   dispatch_table.CmdEndRendering2KHR = hk_primary_CmdEndRendering2KHR;
   dispatch_table.CmdBindPipeline = hk_primary_CmdBindPipeline;
   dispatch_table.CmdSetViewport = hk_primary_CmdSetViewport;
   dispatch_table.CmdSetScissor = hk_primary_CmdSetScissor;
   dispatch_table.CmdSetViewportWithCount = hk_primary_CmdSetViewportWithCount;
   dispatch_table.CmdSetScissorWithCount = hk_primary_CmdSetScissorWithCount;

   const uint64_t heap_capacity = pdev->mem_heaps[0].capacity;
   hk_code_heap_init(&dev->code_heap, heap_capacity);
   dev->dev.code_alloc = hk_code_alloc_linked;
   dev->dev.code_upload = hk_code_upload_linked;

   result = vk_device_init(&dev->vk, &pdev->vk, &dispatch_table, pCreateInfo,
                           pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.command_dispatch_table = &dev->cmd_dispatch;
   dev->vk.sync_bind_sparse = true;
   dev->may_alias_memory = hk_device_may_alias_memory(dev, instance);
   dev->disallow_minmax_emulation =
      !dev->vk.enabled_features.samplerFilterMinmax &&
      !dev->vk.enabled_extensions.EXT_sampler_filter_minmax;
   simple_mtx_init(&dev->host_alias.lock, mtx_plain);
   simple_mtx_init(&dev->host_alias.cmd_lock, mtx_plain);
   simple_mtx_init(&dev->image_va_binds_lock, mtx_plain);
   simple_mtx_init(&dev->linear_alias_lock, mtx_plain);
   u_rwlock_init(&dev->pack_atomics_lock);
   dev->pack_atomics_lock_init = true;
   list_inithead(&dev->host_alias.cmd_buffers);
   u_rwlock_init(&dev->host_alias.patch_lock);
   simple_mtx_init(&dev->lazy_twin_patch_lock, mtx_plain);
   hk_sparse_alias_init(&dev->sparse_alias);
   /* dev->dev is opened below: the chip comes from pdev. */
   hk_g17p_storage_decomp_device_init(dev, pdev->dev.chip);
   dev->host_alias.trace = hk_va_tagged_caches(pdev->dev.chip) &&
      (pdev->dev.debug & AGX_DBG_HKTRACE);
   /* A device whose dependencies always take memory scope has none to
    * decide per resource (agx_cdm_ordering_memory_scope()). */
   if (dev->may_alias_memory && hk_va_tagged_caches(pdev->dev.chip) &&
       !agx_cdm_ordering_memory_scope(&pdev->dev)) {
      /* The word hk_cdm_flush() records for a memory-scoped strong flush. */
      const struct agx3_cdm_barrier_info info = {
         .chip = pdev->dev.chip,
         .flags = 0x5,
         .wide_visibility = agx_chip_cdm_memory_scope_wide_vis(pdev->dev.chip),
         .flush_memory = agx_chip_has_record(
            pdev->dev.chip, AGX_RECORD_CDM_BARRIER_FLUSH_MEMORY),
      };
      uint8_t packed[AGX3_CDM_BARRIER_SIZE];
      if (agx3_cdm_barrier_pack(&info, packed)) {
         dev->host_alias.flush_word = agx3_cmdstream_load_le32(packed);
         dev->host_alias.dynamic = true;
         dev->host_alias.scoped_fd = true;
         dev->may_alias_memory = false;
      }
   }
   if (dev->host_alias.trace)
      hk_device_trace_alias_reasons(dev, instance);

   drmDevicePtr drm_device = NULL;
   int ret = drmGetDeviceFromDevId(pdev->render_dev, 0, &drm_device);
   if (ret != 0) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to get DRM device: %m");
      goto fail_init;
   }

   const char *path = drm_device->nodes[DRM_NODE_RENDER];
   dev->dev.fd = open(path, O_RDWR | O_CLOEXEC);
   if (dev->dev.fd < 0) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                         "failed to open device %s", path);
      drmFreeDevice(&drm_device);
      goto fail_init;
   }

   /* Prefer BRL_PERFTEST; fall back to legacy HK_PERFTEST when unset
    * (LEGACY-ASAHI(2027-02-28)). */
   const char *perftest_env =
      os_get_option("BRL_PERFTEST") != NULL ? "BRL_PERFTEST" : "HK_PERFTEST";
   dev->perftest = debug_get_flags_option(perftest_env, hk_perf_options, 0);
   dev->perftest |= debug_get_flags_option("BRL_PRELINK", hk_prelink_options, 0);
   dev->dev.compute_timeout_ms = instance->drirc.misc.compute_timeout_ms;

   /* The default AGX2 CDM barrier word on this chip: the reduced 0x1ff on
    * the dies it was measured on (agx2_cdm_barrier_default_word()), the
    * full word elsewhere. fullcdmbarrier and a device that created a sparse
    * resource upgrade to the full word in hk_cdm_flush().
    */
   dev->cdm_barrier_default_mask =
      agx2_cdm_barrier_default_word(pdev->dev.chip);

   /* Native graphics and M5 compile the emulation in only once a custom
    * border sampler exists (hk_shader.c, allow_lazy_border), and most samples
    * then pay one branch, so D3D content keeps its correct borders there.
    * DXVK and vkd3d-proton enable VK_EXT_custom_border_color, which also sends
    * VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK down the custom path (workaround_rgba4
    * in hk_sampler.c); without the emulation that border samples as the
    * clamp-to-1 plane's opaque white. */
   if (instance->drirc.misc.disable_border_emulation &&
       !agx_chip_agx3_path(pdev->dev.chip)) {
      dev->perftest |= HK_PERF_NOBORDER;
   }

   if (HK_PERF(dev, NOROBUST)) {
      dev->vk.enabled_features.robustBufferAccess = false;
      dev->vk.enabled_features.robustBufferAccess2 = false;
      dev->vk.enabled_features.robustImageAccess = false;
      dev->vk.enabled_features.robustImageAccess2 = false;
      dev->vk.enabled_features.pipelineRobustness = false;
   }

   /* Reserve the capture/replay VA subheap only when the device enables a
    * feature that allocates from it (buffer device address or descriptor
    * buffer capture/replay). */
   dev->dev.reserve_capture_replay =
      dev->vk.enabled_features.bufferDeviceAddressCaptureReplay ||
      dev->vk.enabled_features.bufferDeviceAddressCaptureReplayEXT ||
      dev->vk.enabled_features.descriptorBufferCaptureReplay;

   /* All BOs use the single UMA heap. Cached BOs remain pinned after
    * vkFreeMemory, and driver-internal live BOs consume the same heap, so
    * include both across every logical device. */
   assert(pdev->mem_heap_count == 1);
   dev->dev.bo_cache.size_counter = pdev->mem_heaps[0].cached;
   dev->dev.live_bo_size_counter = pdev->mem_heaps[0].internal;
   bool succ = agx_open_device(NULL, &dev->dev);
   drmFreeDevice(&drm_device);
   if (!succ) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to get DRM device: %m");
      goto fail_fd;
   }

   dev->cdm_host_write_flush = hk_cdm_host_write_flush_word(dev);

   /* The kernel's feature word, read when the device was opened: queues copy
    * this into their submission tracking when they are created. */
   dev->load_hazard_frag = dev->dev.params.features &
                           DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS;
   dev->load_hazard_frag_cdm = dev->load_hazard_frag &&
                               dev->dev.ordered_partial_renders_compute;

   /* Splitting a long submission lets the GPU start work from the first ioctl
    * while the kernel validates later ioctls, so a profile may cap batch size.
    * Not on the legacy command stream, where no gain was measured: the G15
    * kernel backend groups renders for the firmware only within a submission,
    * so short submissions leave the GPU idle between groups. */
   if (dev->dev.params.gpu_hal_generation != DRM_ASAHI_GPU_HAL_LEGACY)
      dev->submit_batch_size = instance->drirc.performance.submit_batch_size;

   vk_device_set_drm_fd(&dev->vk, dev->dev.fd);
   dev->host_qcopy_enabled = hk_queue_host_qcopy_supported(&dev->dev);
   dev->host_qcopy_kernel_signals =
      dev->host_qcopy_enabled &&
      hk_gpu_waits_type_is_wrapped(&pdev->syncobj_sync_type);
   dev->host_qcopy_flush_ready =
      dev->host_qcopy_kernel_signals ? hk_device_flush_ready_host_qcopies
                                     : NULL;
   dev->host_qcopy_wait_clock =
      dev->host_qcopy_kernel_signals ? hk_device_wait_host_qcopy_clock
                                     : NULL;
   dev->host_qcopy_stats =
      dev->host_qcopy_enabled && (dev->dev.debug & AGX_DBG_PERF) != 0;
   dev->host_qreset_enabled = hk_queue_host_qreset_supported(&dev->dev);
   dev->host_qreset_stats =
      dev->host_qreset_enabled && (dev->dev.debug & AGX_DBG_PERF) != 0;
   dev->ts_alias_pack_enabled =
      hk_queue_ts_alias_pack_supported(&dev->dev, dev->host_qcopy_enabled);
   simple_mtx_init(&dev->async_fences.lock, mtx_plain);
   simple_mtx_init(&dev->host_seq.lock, mtx_plain);
   simple_mtx_init(&dev->qcopy_dst_bind_lock, mtx_plain);
   list_inithead(&dev->async_fences.queues);
   hk_gpu_waits_init(dev);
   dev->vk.copy_sync_payloads = dev->gpu_waits.enabled
      ? hk_gpu_waits_copy_sync_payloads
      : vk_drm_syncobj_copy_payloads;
   dev->vk.command_buffer_ops = &hk_cmd_buffer_ops;
   dev->vk.check_status = hk_check_status;
   dev->vk.get_timestamp = hk_get_timestamp;
   hk_init_vm_status_mirror(dev);
   if (dev->dev.async_errors)
      dev->async_errors_base = p_atomic_read(dev->dev.async_errors);
   if (!dev->dev.is_virtio &&
       agx_aurora_v2_has_progress_timeline(&dev->dev)) {
      dev->vk.host_seq_passed = hk_queue_host_seq_passed;
      dev->vk.host_seq_status = hk_queue_host_seq_status;
      dev->vk.host_seq_spin_us = 200;
   }

   /* This holds for current platforms. We do not currently implement
    * timestamp scaling, this would require changes in the query copy kernel
    * as well. Calibrated timestamps depends on this.
    */
   assert(dev->dev.user_timestamp_to_ns.num ==
             dev->dev.user_timestamp_to_ns.den &&
          "user timestamps are in ns");

   if ((agx_chip_g17_m5(dev->dev.chip) ||
        hk_sparse_texel_residency_from_map(&dev->dev)) &&
       dev->vk.enabled_features.sparseResidencyBuffer) {
      const uint64_t pages = dev->dev.main_heap_size / AIL_PAGESIZE;
      const uint64_t bytes = align64(16 + DIV_ROUND_UP(pages, 8), AIL_PAGESIZE);
      dev->physical_sparse_map = agx_bo_create(
         &dev->dev, bytes, AIL_PAGESIZE,
         AGX_BO_WRITEBACK | AGX_BO_ZERO_ON_REUSE,
         "Physical sparse buffer page map");
      if (!dev->physical_sparse_map || !agx_bo_map(dev->physical_sparse_map)) {
         result = vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto fail_dev;
      }
      memset(agx_bo_map(dev->physical_sparse_map), 0, bytes);
      if (agx_bo_sync_for_device(dev->physical_sparse_map, 0, bytes)) {
         result = vk_error(dev, VK_ERROR_DEVICE_LOST);
         goto fail_dev;
      }
   }

   /* VK_EXT_buffer_device_address capture/replay buffers reserve their VA
    * and bind the fill page until memory is bound, like sparse buffers, so
    * they need it too (hk_CreateBuffer()). */
   if (dev->vk.enabled_features.sparseBinding ||
       dev->vk.enabled_features.bufferDeviceAddressCaptureReplayEXT) {
      dev->sparse_fill = agx_bo_create(&dev->dev, AIL_PAGESIZE, 0, 0,
                                       "Sparse fill page");
      if (!dev->sparse_fill || !agx_bo_map(dev->sparse_fill)) {
         result = vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto fail_dev;
      }
      memset(agx_bo_map(dev->sparse_fill), 0, AIL_PAGESIZE);
      if (agx_bo_sync_for_device(dev->sparse_fill, 0, AIL_PAGESIZE)) {
         result = vk_error(dev, VK_ERROR_DEVICE_LOST);
         goto fail_dev;
      }
   }

   if (dev->vk.enabled_features.shaderSharedInt64Atomics ||
       dev->vk.enabled_features.shaderBufferInt64Atomics ||
       dev->vk.enabled_features.shaderImageInt64Atomics ||
       dev->vk.enabled_features.sparseImageInt64Atomics ||
       dev->vk.enabled_features.shaderBufferFloat64Atomics ||
       dev->vk.enabled_features.shaderBufferFloat64AtomicAdd ||
       dev->vk.enabled_features.shaderBufferFloat64AtomicMinMax ||
       dev->vk.enabled_features.shaderSharedFloat64Atomics ||
       dev->vk.enabled_features.shaderSharedFloat64AtomicAdd ||
       dev->vk.enabled_features.shaderSharedFloat64AtomicMinMax) {
      const size_t lock_table_size =
         AGX_GLOBAL_ATOMIC64_LOCKS * sizeof(uint32_t);
      static_assert(
         (AGX_GLOBAL_ATOMIC64_LOCKS * sizeof(uint32_t)) % AIL_PAGESIZE == 0,
         "Atomic64 spinlock table must be a whole number of pages");
      static_assert(
         AGX_GLOBAL_ATOMIC64_LOCKS >= 1024u,
         "Atomic64 spinlock table must fit 1024-slot shared overflow locks");
      dev->shared_atomic64_locks =
         agx_bo_create(&dev->dev, lock_table_size, 0, 0,
                       "Atomic64 spinlocks");
      if (!dev->shared_atomic64_locks ||
          !agx_bo_map(dev->shared_atomic64_locks)) {
         result = vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto fail_dev;
      }
      memset(agx_bo_map(dev->shared_atomic64_locks), 0, lock_table_size);
      if (agx_bo_sync_for_device(dev->shared_atomic64_locks, 0,
                                 lock_table_size)) {
         result = vk_error(dev, VK_ERROR_DEVICE_LOST);
         goto fail_dev;
      }
   }

   result = hk_init_sampler_heap(dev, &dev->samplers);
   if (result != VK_SUCCESS)
      goto fail_dev;

   if (agx_chip_agx3_path(dev->dev.chip)) {
      /* Capacity stays HK_MAX_DESCRIPTORS, but memory is added a chunk at a
       * time as image and buffer views are created. */
      result = hk_descriptor_table_init(dev, &dev->sampled_images, 32,
                                        HK_DESCRIPTOR_TABLE_CHUNK_B / 32,
                                        HK_MAX_DESCRIPTORS);
      if (result != VK_SUCCESS)
         goto fail_samplers;

      struct hk_native_texture_descriptor null_texture;
      hk_set_null_native_texture(agx_chip_descriptor_generation(dev->dev.chip),
                                 &null_texture);
      uint32_t null_index;
      result = hk_descriptor_table_add(dev, &dev->sampled_images,
                                       &null_texture, 32, &null_index);
      if (result != VK_SUCCESS)
         goto fail_sampled_images;
      assert(null_index == 0);

      /* Reserved right after the null texture, so their indices are the
       * same on every device with the same features. */
      if (dev->vk.enabled_features.descriptorBuffer) {
         result = hk_texel_windows_init(dev);
         if (result != VK_SUCCESS)
            goto fail_sampled_images;
      }
   }

   result = hk_descriptor_table_init(
      dev, &dev->occlusion_queries, sizeof(uint64_t), AGX_MAX_OCCLUSION_QUERIES,
      AGX_MAX_OCCLUSION_QUERIES);
   if (result != VK_SUCCESS)
      goto fail_sampled_images;
   dev->occlusion_queries.cacheline_spread = true;

   result = hk_upload_rodata(dev);
   if (result != VK_SUCCESS)
      goto fail_queries;

   /* XXX: error handling, and should this even go on the device? */
   agx_bg_eot_init(&dev->bg_eot, &dev->dev);
   if (!dev->bg_eot.ht) {
      /* Its pool may already have a buffer. */
      agx_bg_eot_cleanup(&dev->bg_eot);
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_rodata;
   }
   hk_g17p_bg_eot_dev_cache_init(dev);
   hk_fs2cs_cache_init(dev);

   /* Geometry and tessellation are advertised core functionality on G17P and
    * M5. Upload their immutable internal kernels with the device instead of
    * making the first vkCmdDraw that needs each kernel serialize on the
    * cache lock and allocate its executable image. */
   if (agx_chip_agx3_path(dev->dev.chip) &&
       !hk_g17p_prewarm_poly_kernels(dev)) {
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto fail_bg_eot;
   }

   result = hk_init_internal_shaders(&dev->prolog_epilog);
   if (result != VK_SUCCESS)
      goto fail_bg_eot;

   result = hk_init_internal_shaders(&dev->kernels);
   if (result != VK_SUCCESS)
      goto fail_internal_shaders;

   uint32_t max_queue_count = 0;
   for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      max_queue_count =
         MAX2(max_queue_count, pCreateInfo->pQueueCreateInfos[i].queueCount);
   }

   /* Create queues round-robin across requested families so each family claims
    * an independent kernel queue before any family takes a second one
    * (hk_queue_share()). */
   for (unsigned q = 0; q < max_queue_count; q++) {
      for (unsigned i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
         if (q >= pCreateInfo->pQueueCreateInfos[i].queueCount)
            continue;
         result = hk_queue_init(dev, &pCreateInfo->pQueueCreateInfos[i], q);
         if (result != VK_SUCCESS)
            goto fail_queues;
      }
   }

   dev->heap_slot_reuse_enabled = hk_device_has_single_heap_queue(dev);
   dev->heap_queue_serialized =
      dev->heap_slot_reuse_enabled && hk_queue_serialized(dev);
   dev->heap_slot_size_B = HK_GEOMETRY_HEAP_SIZE_B;
   dev->heap_slot_max_B = hk_geometry_heap_max_size_B(heap_capacity);

   struct vk_pipeline_cache_create_info cache_info = {
      .weak_ref = true,
      /* Recent shaders outlive their pipelines for other pipelines that use
       * them, such as vkd3d-proton's, each created with its own empty cache.
       * 1/256 of the heap: 144 MiB of a 36 GiB heap.
       */
      .lru_bytes = heap_capacity / 256,
   };
   dev->vk.mem_cache = vk_pipeline_cache_create(&dev->vk, &cache_info, NULL);
   if (dev->vk.mem_cache == NULL) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_queues;
   }

   result = hk_device_init_accel_struct_state(dev);
   if (result != VK_SUCCESS)
      goto fail_mem_cache;

   result = hk_device_init_meta(dev);
   if (result != VK_SUCCESS)
      goto fail_accel_struct;

   /* Precompile an empty fragment shader that can be used to handle API-level
    * null fragment shaders. We do this at device-time to make binds cheap.
    * Regardless, compiling this shader should be fast.
    */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  &agx_nir_options, "empty FS");
   struct vk_shader_compile_info info = {
      .nir = b.shader,
      .robustness = &vk_robustness_disabled,
      .stage = MESA_SHADER_FRAGMENT,
   };
   hk_compile_shader(dev, &info, NULL, NULL, pAllocator, &dev->null_fs);
   if (!dev->null_fs) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_meta;
   }

   result = hk_init_g17p_grid_helper(dev, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_null_fs;

   *pDevice = hk_device_to_handle(dev);

   hk_cmd_pending_init(dev);
   hk_query_stamps_init(dev);
   hk_events_init(dev);
   hk_device_init_cmd_bos(dev);
   simple_mtx_init(&dev->vdm.lock, mtx_plain);
   for (unsigned class = 0; class < HK_CMD_SLAB_COUNT; ++class) {
      list_inithead(&dev->vdm.slabs[class]);
      list_inithead(&dev->vdm.full[class]);
   }
   simple_mtx_init(&dev->scratch.lock, mtx_plain);
   simple_mtx_init(&dev->heap_lock, mtx_plain);
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s)
      simple_mtx_init(&dev->heap_slot_users[s].lock, mtx_plain);
   u_rwlock_init(&dev->sparse_buffers.lock);
   rb_tree_init(&dev->sparse_buffers.with_map);
   rb_tree_init(&dev->sparse_buffers.without_map);
   dev->sparse_buffers.map_min_va = UINT64_MAX;
   dev->sparse_buffers.map_max_end = 0;
   u_rwlock_init(&dev->descriptor_buffers.lock);
   list_inithead(&dev->descriptor_buffers.list);
   u_rwlock_init(&dev->alias_ranges.lock);
   rb_tree_init(&dev->alias_ranges.tree);
   u_rwlock_init(&dev->shader_binary_cache.lock);
   dev->shader_binary_cache.count = 0;
   dev->shader_binary_cache.clock_hand = 0;
   dev->shader_binary_cache.initialized = true;
   agx_scratch_init(&dev->dev, &dev->scratch.vs);
   agx_scratch_init(&dev->dev, &dev->scratch.fs);
   agx_scratch_init(&dev->dev, &dev->scratch.cs);
   dev->scratch.vs.defer_free = true;
   dev->scratch.fs.defer_free = true;
   dev->scratch.cs.defer_free = true;

   u_rwlock_init(&dev->external_bos.lock);
   dev->external_bos.counts = UTIL_DYNARRAY_INIT;
   dev->external_bos.list = UTIL_DYNARRAY_INIT;

   /* Opt-in profiler; never fails device creation. */
   hk_frame_anatomy_init(dev);
   hk_compute_kick_init(dev, instance->drirc.misc.compute_kick_ms);
   hk_device_bg_compile_init(dev);

   /* A quarter of the cores at minimum priority: the application's own
    * threads keep the rest. */
   const unsigned mono_threads = MAX2(util_get_cpu_caps()->nr_cpus / 4, 1);
   dev->fs_mono_queue_ok = util_queue_init(
      &dev->fs_mono_queue, "hk_fs_mono", 64, mono_threads,
      UTIL_QUEUE_INIT_RESIZE_IF_FULL | UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY |
         UTIL_QUEUE_INIT_SET_FULL_THREAD_AFFINITY,
      NULL);
   dev->fs_mono_at_creation =
      HK_PERF(dev, PRELINKFS) ||
      hk_device_is_replay(&instance->vk.app_info, util_get_process_name());

   /* Limit the backlog to one ready shader. Each worker may hold a very
    * large NIR and the caller can prepare another while the queue drains.
    * Never invoke application allocation callbacks from these threads.
    * Only spin up the pool on chips that compile per-raygen kernels when
    * VK_KHR_ray_tracing_pipeline is enabled; the count scales by system RAM
    * (10/8/4/2/1 workers for >=96/48/24/12/<12 GiB) so high-memory Macs
    * compile multi-raygen pipelines fast without exhausting RAM on 16 GiB
    * machines. */
   if (dev->vk.enabled_extensions.KHR_ray_tracing_pipeline &&
       agx_chip_is_admitted(dev->dev.chip) &&
       dev->vk.alloc.pfnAllocation == vk_default_allocator()->pfnAllocation) {
      unsigned workers = 1;
      uint64_t total_ram_B = 0;
      if (os_get_total_physical_memory(&total_ram_B)) {
         if (total_ram_B >= (96ull << 30))
            workers = 10;
         else if (total_ram_B >= (48ull << 30))
            workers = 8;
         else if (total_ram_B >= (24ull << 30))
            workers = 4;
         else if (total_ram_B >= (12ull << 30))
            workers = 2;
      }
      workers = MIN2(util_get_cpu_caps()->nr_cpus, workers);
      if (workers > 1)
         dev->rt_compile_queue_ok = util_queue_init(
            &dev->rt_compile_queue, "hk:rt", 1, workers, 0, dev);
   }

   /* A replay has no workers, but reserves its jobs all the same. */
   uint64_t sysmem_B = 0;
   os_get_total_physical_memory(&sysmem_B);
   dev->reopt.max_jobs = HK_REOPT_MAX_PENDING_JOBS;
   dev->reopt.max_bytes = hk_reopt_max_pending_bytes(sysmem_B);

   const bool tier0_requested = hk_device_tier0_reopt_requested(
      &instance->vk.app_info, util_get_process_name());
   if (hk_device_tier0_reopt_supported(dev->dev.chip, tier0_requested,
                                       agx_get_compiler_debug())) {
      const unsigned nr_cpus = util_get_cpu_caps()->nr_cpus;
      const unsigned reopt_threads = CLAMP(nr_cpus / 4u, 1u, 4u);
      const unsigned reopt_flags = UTIL_QUEUE_INIT_RESIZE_IF_FULL |
                                   UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY |
                                   UTIL_QUEUE_INIT_SET_FULL_THREAD_AFFINITY;
      const bool queue_ok = util_queue_init(&dev->reopt.queue, "hk:reopt",
                                            HK_REOPT_MAX_PENDING_JOBS,
                                            reopt_threads, reopt_flags, NULL);
      if (queue_ok &&
          util_queue_init(&dev->reopt.recover_queue, "hk:recover",
                          HK_REOPT_MAX_PENDING_JOBS,
                          MAX2(reopt_threads / 2u, 1u), reopt_flags, NULL)) {
         mtx_init(&dev->reopt.pause_mtx, mtx_plain);
         cnd_init(&dev->reopt.pause_cnd);
         dev->reopt.cold_cnd_init =
            u_cnd_monotonic_init(&dev->reopt.cold_cnd) == thrd_success;
         dev->reopt.pause_count = 0;
         list_inithead(&dev->reopt.new_pending);
         list_inithead(&dev->reopt.recover_used_pending);
         list_inithead(&dev->reopt.recover_cold_pending);
         dev->reopt.key_table = NULL;
         dev->reopt.sched_lists_init = true;
         dev->reopt.initialized = true;
         dev->reopt.enabled = true;
      } else if (queue_ok) {
         util_queue_destroy(&dev->reopt.queue);
      }
   }
   dev->reopt.replay =
      !dev->reopt.initialized &&
      hk_device_is_replay(&instance->vk.app_info, util_get_process_name());
   if (!dev->rt_compile_queue_ok && !dev->reopt.replay &&
       agx_chip_is_admitted(dev->dev.chip) &&
       dev->vk.alloc.pfnAllocation == vk_default_allocator()->pfnAllocation) {
      const unsigned workers = CLAMP(util_get_cpu_caps()->nr_cpus / 4u, 1u, 4u);
      const unsigned flags = UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY |
                             UTIL_QUEUE_INIT_SET_FULL_THREAD_AFFINITY;
      dev->rt_compile_queue_ok = util_queue_init(
         &dev->rt_compile_queue, "hk:twinw", 1, workers, flags, dev);
   }
   if (dev->rt_compile_queue_ok)
      hk_twin_prebuild_init(dev);

   hk_bvh_prewarm_start(dev);

   return VK_SUCCESS;

fail_null_fs:
   hk_api_shader_destroy(&dev->vk, &dev->null_fs->vk, pAllocator);
fail_meta:
   hk_device_finish_meta(dev);
fail_accel_struct:
   hk_device_finish_accel_struct_state(dev);
fail_mem_cache:
   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);
fail_queues:
   /* Aliases were created after their backing queues. Finish
    * them first so a submit worker cannot refer to a freed backing queue. */
   while (!list_is_empty(&dev->vk.queues)) {
      struct vk_queue *iter =
         list_last_entry(&dev->vk.queues, struct vk_queue, link);
      struct hk_queue *queue = container_of(iter, struct hk_queue, vk);
      hk_queue_finish(dev, queue);
   }
   hk_destroy_internal_shaders(dev, &dev->kernels, false);
fail_internal_shaders:
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);
fail_bg_eot:
   /* Prewarming may have populated only part of this cache. */
   hk_g17p_compute_program_cache_finish(dev);
   hk_fs2cs_cache_finish(dev);
   hk_g17p_bg_eot_dev_cache_finish(dev);
   agx_bg_eot_cleanup(&dev->bg_eot);
fail_rodata:
   agx_bo_unreference(&dev->dev, dev->rodata.heap_bo);
   agx_bo_unreference(&dev->dev, dev->rodata.indexed_heap_pointers_bo);
   agx_bo_unreference(&dev->dev, dev->rodata.bo);
fail_queries:
   hk_descriptor_table_finish(dev, &dev->occlusion_queries);
fail_sampled_images:
   hk_texel_windows_finish(dev);
   if (agx_chip_agx3_path(dev->dev.chip))
      hk_descriptor_table_finish(dev, &dev->sampled_images);
fail_samplers:
   hk_destroy_sampler_heap(dev, &dev->samplers);
fail_dev:
   hk_finish_vm_status_mirror(dev);
   agx_bo_unreference(&dev->dev, dev->physical_sparse_map);
   agx_bo_unreference(&dev->dev, dev->sparse_fill);
   agx_bo_unreference(&dev->dev, dev->shared_atomic64_locks);
   hk_code_heap_clear_dedup(dev);
   agx_bo_unreference(&dev->dev, dev->code_heap.chunk);
   dev->code_heap.chunk = NULL;
   agx_close_device(&dev->dev);
   /* agx_close_device owns the DRM fd after agx_open_device succeeds. */
   hk_gpu_waits_finish(dev);
   simple_mtx_destroy(&dev->qcopy_dst_bind_lock);
   simple_mtx_destroy(&dev->host_seq.lock);
   simple_mtx_destroy(&dev->async_fences.lock);
   goto fail_init;
fail_fd:
   close(dev->dev.fd);
fail_init:
   hk_g17p_storage_decomp_device_finish(dev);
   hk_sparse_alias_fini(&dev->sparse_alias);
   vk_device_finish(&dev->vk);
fail_alloc:
   hk_code_heap_clear_dedup(dev);
   simple_mtx_destroy(&dev->code_heap.refill_lock);
   simple_mtx_destroy(&dev->code_heap.lock);
   vk_free(&dev->vk.alloc, dev);
   return result;
}

/* At most this long, for all queues together, at vkDestroyDevice. */
#define HK_DESTROY_WAIT_NS (5ull * 1000000000ull)

VKAPI_ATTR void VKAPI_CALL
hk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, _device);

   if (!dev)
      return;

   /* Join queue submit threads first (aliases before backing queues) so no
    * worker can call hk_queue_submit() while device caches, kernels, or
    * external BO tracking are being torn down, and so any ready threaded
    * submit can flush deferred siblings before parked submits are dropped. */
   if (dev->vk.queues.next) {
      list_for_each_entry_rev(struct vk_queue, iter, &dev->vk.queues, link) {
         if (p_atomic_read(&iter->submit.mode) == VK_QUEUE_SUBMIT_MODE_THREADED)
            vk_queue_stop_submissions(iter);
      }
      list_for_each_entry_rev(struct vk_queue, iter, &dev->vk.queues, link)
         vk_queue_stop_submissions(iter);
   }

   /* Its thread and kicks use the queues and the device's kernels. */
   hk_compute_kick_stop(dev);

   /* Freeing the device's memory below unmaps it from the GPU at once, so let
    * the GPU finish what the queues submitted first, including work the
    * application did not wait for. Bounded, so a submission that cannot
    * complete does not hang teardown. */
   hk_device_wait_submitted(dev, HK_DESTROY_WAIT_NS);

   /* Join host query-copy workers before tearing down device-wide state. */
   if (dev->vk.queues.next) {
      list_for_each_entry_rev(struct vk_queue, iter, &dev->vk.queues, link) {
         struct hk_queue *queue = container_of(iter, struct hk_queue, vk);
         hk_host_qcopy_worker_finish(dev, queue);
      }
   }

   /* Stop and drain BVH meta-pipeline pre-warming before tearing down
    * twin prebuild, background compile coordination, reopt, and disk cache. */
   hk_bvh_prewarm_finish(dev);

   /* Drain twin prebuilds before tearing down reopt, since twin compilation
    * may submit Tier-1 re-optimization jobs. */
   hk_twin_prebuild_finish(dev);
   if (dev->rt_compile_queue_ok) {
      util_queue_destroy(&dev->rt_compile_queue);
      dev->rt_compile_queue_ok = false;
   }

   /* Stop and drain any background Tier 1 re-optimization jobs before tearing
    * down fs_mono_queue, pipeline caches, shader heaps, and device memory. */
   hk_device_bg_compile_stop(dev);
   if (dev->reopt.initialized) {
      mtx_lock(&dev->reopt.pause_mtx);
      __atomic_store_n(&dev->reopt.stopping, 1, __ATOMIC_RELEASE);
      cnd_broadcast(&dev->reopt.pause_cnd);
      if (dev->reopt.cold_cnd_init)
         u_cnd_monotonic_broadcast(&dev->reopt.cold_cnd);
      const bool join_cold = dev->reopt.cold_thread_started;
      mtx_unlock(&dev->reopt.pause_mtx);
      dev->reopt.enabled = false;
      if (join_cold) {
         thrd_join(dev->reopt.cold_thread, NULL);
         dev->reopt.cold_thread_started = false;
      }
      util_queue_finish(&dev->reopt.recover_queue);
      util_queue_finish(&dev->reopt.queue);
      hk_device_reopt_drain_pending(dev);
      if (dev->reopt.key_table) {
         _mesa_hash_table_destroy(dev->reopt.key_table, NULL);
         dev->reopt.key_table = NULL;
      }
      util_queue_destroy(&dev->reopt.queue);
      util_queue_destroy(&dev->reopt.recover_queue);
      if (dev->reopt.cold_cnd_init) {
         u_cnd_monotonic_destroy(&dev->reopt.cold_cnd);
         dev->reopt.cold_cnd_init = false;
      }
      cnd_destroy(&dev->reopt.pause_cnd);
      mtx_destroy(&dev->reopt.pause_mtx);
      dev->reopt.initialized = false;
#ifdef ENABLE_SHADER_CACHE
      struct disk_cache *disk_cache = hk_device_physical(dev)->vk.disk_cache;
      if (disk_cache && util_queue_is_initialized(&disk_cache->cache_queue))
         disk_cache_wait_for_idle(disk_cache);
#endif
   }

   /* Finishes the running compiles and signals the queued ones without
    * running them, before any shader they would link is destroyed. */
   if (dev->fs_mono_queue_ok) {
      util_queue_destroy(&dev->fs_mono_queue);
      dev->fs_mono_queue_ok = false;
   }
   hk_device_bg_compile_finish(dev);

   /* Shaders kept only by the cache's LRU go before what they use. */
   vk_pipeline_cache_trim(dev->vk.mem_cache);

   util_dynarray_fini(&dev->external_bos.counts);
   util_dynarray_fini(&dev->external_bos.list);
   u_rwlock_destroy(&dev->external_bos.lock);

   hk_device_finish_meta(dev);
   hk_shader_binary_cache_finish(dev);
   hk_g17p_compute_program_cache_finish(dev);
   hk_device_finish_accel_struct_state(dev);
   hk_rt_device_finish(dev);
   hk_destroy_internal_shaders(dev, &dev->kernels, false);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, true);

   vk_pipeline_cache_destroy(dev->vk.mem_cache, NULL);

   /* Retire pending profiler records while the queue syncobjs exist. */
   hk_frame_anatomy_finish(dev);

   /* Aliases were created after their backing queues. Finish
    * them first so a submit worker cannot refer to a freed backing queue. */
   while (!list_is_empty(&dev->vk.queues)) {
      struct vk_queue *iter =
         list_last_entry(&dev->vk.queues, struct vk_queue, link);
      struct hk_queue *queue = container_of(iter, struct hk_queue, vk);
      hk_queue_finish(dev, queue);
   }

   /* No submit thread is left to call into the kicker. */
   hk_compute_kick_finish(dev);

   vk_device_finish(&dev->vk);
   hk_gpu_waits_finish(dev);
   simple_mtx_destroy(&dev->qcopy_dst_bind_lock);
   simple_mtx_destroy(&dev->host_seq.lock);
   simple_mtx_destroy(&dev->async_fences.lock);

   /* All submit workers/queues are gone. No command bytes can be handed to
    * a new recording during teardown. Kernel job pins retain failed work. */
   hk_cmd_pending_finish(dev);
   simple_mtx_destroy(&dev->cmd_pending_lock);
   hk_events_finish(dev);
   if (dev->host_qreset_stats) {
      const uint64_t elided_cbs =
         p_atomic_read(&dev->host_qreset_counters.elided_cbs);
      const uint64_t elided_streams =
         p_atomic_read(&dev->host_qreset_counters.elided_streams);
      const uint64_t elided_resets =
         p_atomic_read(&dev->host_qreset_counters.elided_resets);
      const uint64_t elided_queries =
         p_atomic_read(&dev->host_qreset_counters.elided_queries);
      const uint64_t fb_ext_wait =
         p_atomic_read(&dev->host_qreset_counters.fb_ext_wait);
      const uint64_t fb_wait_pending =
         p_atomic_read(&dev->host_qreset_counters.fb_wait_pending);
      const uint64_t fb_stamp =
         p_atomic_read(&dev->host_qreset_counters.fb_stamp);
      const uint64_t fb_gpu_access =
         p_atomic_read(&dev->host_qreset_counters.fb_gpu_access);
      const uint64_t fb_budget =
         p_atomic_read(&dev->host_qreset_counters.fb_budget);
      const uint64_t fb_unavailable =
         p_atomic_read(&dev->host_qreset_counters.fb_unavailable);
      const uint64_t fb_host_qcopy =
         p_atomic_read(&dev->host_qreset_counters.fb_host_qcopy);
      const uint64_t fb_same_submit =
         p_atomic_read(&dev->host_qreset_counters.fb_same_submit);
      if (elided_cbs || elided_streams || fb_ext_wait || fb_wait_pending ||
          fb_stamp || fb_gpu_access || fb_budget || fb_unavailable ||
          fb_host_qcopy || fb_same_submit) {
         fprintf(stderr,
                 "borealis: host_qreset stats: elided_cbs=%" PRIu64
                 " elided_streams=%" PRIu64 " elided_resets=%" PRIu64
                 " elided_queries=%" PRIu64 " fb_ext_wait=%" PRIu64
                 " fb_wait_pending=%" PRIu64 " fb_stamp=%" PRIu64
                 " fb_gpu_access=%" PRIu64 " fb_budget=%" PRIu64
                 " fb_unavailable=%" PRIu64 " fb_host_qcopy=%" PRIu64
                 " fb_same_submit=%" PRIu64 "\n",
                 elided_cbs, elided_streams, elided_resets, elided_queries,
                 fb_ext_wait, fb_wait_pending, fb_stamp, fb_gpu_access,
                 fb_budget, fb_unavailable, fb_host_qcopy, fb_same_submit);
      }
   }
   hk_query_stamps_finish(dev);
   hk_device_finish_cmd_bos(dev);
   hk_device_finish_vdm_slabs(dev);
   simple_mtx_destroy(&dev->vdm.lock);

   agx_scratch_fini(&dev->scratch.vs);
   agx_scratch_fini(&dev->scratch.fs);
   agx_scratch_fini(&dev->scratch.cs);
   simple_mtx_destroy(&dev->scratch.lock);
   u_rwlock_destroy(&dev->sparse_buffers.lock);
   u_rwlock_destroy(&dev->descriptor_buffers.lock);
   u_rwlock_destroy(&dev->alias_ranges.lock);

   if (dev->null_fs) {
      hk_api_shader_destroy(&dev->vk, &dev->null_fs->vk, pAllocator);
   }

   hk_destroy_g17p_grid_helpers(dev, pAllocator);

   hk_destroy_sampler_heap(dev, &dev->samplers);
   hk_texel_windows_finish(dev);
   if (agx_chip_agx3_path(dev->dev.chip))
      hk_descriptor_table_finish(dev, &dev->sampled_images);
   hk_descriptor_table_finish(dev, &dev->occlusion_queries);
   agx_bo_unreference(&dev->dev, dev->rodata.heap_bo);
   agx_bo_unreference(&dev->dev, dev->rodata.indexed_heap_pointers_bo);
   agx_bo_unreference(&dev->dev, dev->rodata.bo);
   hk_device_finish_geometry_heaps(dev);
   simple_mtx_destroy(&dev->heap_lock);
   for (unsigned s = 0; s < HK_HEAP_SLOTS; ++s)
      simple_mtx_destroy(&dev->heap_slot_users[s].lock);
   hk_fs2cs_cache_finish(dev);
   hk_g17p_bg_eot_dev_cache_finish(dev);
   agx_bg_eot_cleanup(&dev->bg_eot);
   hk_finish_vm_status_mirror(dev);
   agx_bo_unreference(&dev->dev, dev->physical_sparse_map);
   agx_bo_unreference(&dev->dev, dev->sparse_fill);
   agx_bo_unreference(&dev->dev, dev->shared_atomic64_locks);
   hk_code_heap_finish(dev);
   hk_g17p_storage_decomp_device_finish(dev);
   hk_sparse_alias_fini(&dev->sparse_alias);
   hk_host_imports_fini(&dev->host_alias.imports);
   simple_mtx_destroy(&dev->host_alias.lock);
   simple_mtx_destroy(&dev->host_alias.cmd_lock);
   simple_mtx_destroy(&dev->image_va_binds_lock);
   simple_mtx_destroy(&dev->linear_alias_lock);
   if (dev->pack_atomics_lock_init)
      u_rwlock_destroy(&dev->pack_atomics_lock);
   u_rwlock_destroy(&dev->host_alias.patch_lock);
   simple_mtx_destroy(&dev->lazy_twin_patch_lock);
   agx_close_device(&dev->dev);
   vk_free(&dev->vk.alloc, dev);
}

static void hk_bg_compile_ensure_small_cpu_mask(void);

void
hk_device_bg_compile_init(struct hk_device *dev)
{
   hk_bg_compile_ensure_small_cpu_mask();
   const unsigned nr_cpus = MAX2(util_get_cpu_caps()->nr_cpus, 1u);
   const unsigned reopt_threads = CLAMP(nr_cpus / 4u, 1u, 4u);
   const unsigned recover_threads = MAX2(reopt_threads / 2u, 1u);
   dev->bg_compile.idle_limit = reopt_threads + recover_threads;
   dev->bg_compile.active_limit = 1u;
   dev->bg_compile.active = 0;
   dev->bg_compile.high_waiters = 0;
   dev->bg_compile.stopping = 0;
   dev->bg_compile.last_submit_ns = 0;
   memset(dev->bg_compile.waiters, 0, sizeof(dev->bg_compile.waiters));
   if (mtx_init(&dev->bg_compile.lock, mtx_plain) != thrd_success)
      return;
   if (u_cnd_monotonic_init(&dev->bg_compile.cnd) != thrd_success) {
      mtx_destroy(&dev->bg_compile.lock);
      return;
   }
   dev->bg_compile.initialized = true;
}

void
hk_device_bg_compile_stop(struct hk_device *dev)
{
   if (!dev->bg_compile.initialized)
      return;
   mtx_lock(&dev->bg_compile.lock);
   __atomic_store_n(&dev->bg_compile.stopping, 1, __ATOMIC_RELEASE);
   u_cnd_monotonic_broadcast(&dev->bg_compile.cnd);
   mtx_unlock(&dev->bg_compile.lock);
}

void
hk_device_bg_compile_finish(struct hk_device *dev)
{
   if (!dev->bg_compile.initialized)
      return;
   u_cnd_monotonic_destroy(&dev->bg_compile.cnd);
   mtx_destroy(&dev->bg_compile.lock);
   dev->bg_compile.initialized = false;
}

void
hk_device_bg_compile_wake(struct hk_device *dev)
{
   if (!dev->bg_compile.initialized)
      return;
   mtx_lock(&dev->bg_compile.lock);
   u_cnd_monotonic_broadcast(&dev->bg_compile.cnd);
   mtx_unlock(&dev->bg_compile.lock);
}

static uint32_t
hk_bg_compile_budget_locked(const struct hk_device *dev, uint64_t now,
                            uint64_t *next_idle_ns)
{
   const uint64_t last =
      __atomic_load_n(&dev->bg_compile.last_submit_ns, __ATOMIC_RELAXED);
   if (last != 0 && now >= last && now - last < HK_BG_COMPILE_ACTIVE_WINDOW_NS) {
      if (next_idle_ns)
         *next_idle_ns = last + HK_BG_COMPILE_ACTIVE_WINDOW_NS;
      return MAX2(dev->bg_compile.active_limit, 1u);
   }
   if (next_idle_ns)
      *next_idle_ns = 0;
   return MAX2(dev->bg_compile.idle_limit, 1u);
}

bool
hk_device_bg_compile_acquire(struct hk_device *dev,
                             enum hk_bg_compile_prio prio,
                             bool (*cancel_fn)(void *), void *cancel_data)
{
   if (!dev->bg_compile.initialized)
      return !(cancel_fn && cancel_fn(cancel_data));

   assert(prio < HK_BG_COMPILE_PRIO_COUNT);
   mtx_lock(&dev->bg_compile.lock);
   dev->bg_compile.waiters[prio]++;
   if (prio == HK_BG_COMPILE_PRIO_HIGH)
      __atomic_add_fetch(&dev->bg_compile.high_waiters, 1, __ATOMIC_RELAXED);

   bool acquired = false;
   for (;;) {
      if (__atomic_load_n(&dev->bg_compile.stopping, __ATOMIC_ACQUIRE) ||
          (cancel_fn && cancel_fn(cancel_data)))
         break;

      const uint64_t now = (uint64_t)os_time_get_nano();
      uint64_t next_idle_ns = 0;
      const uint32_t budget =
         hk_bg_compile_budget_locked(dev, now, &next_idle_ns);
      uint32_t higher_waiters = 0;
      for (unsigned p = prio + 1; p < HK_BG_COMPILE_PRIO_COUNT; ++p)
         higher_waiters += dev->bg_compile.waiters[p];

      if (dev->bg_compile.active < budget &&
          dev->bg_compile.active + higher_waiters < budget) {
         __atomic_add_fetch(&dev->bg_compile.active, 1, __ATOMIC_RELAXED);
         acquired = true;
         break;
      }

      if (next_idle_ns != 0 &&
          dev->bg_compile.active < MAX2(dev->bg_compile.idle_limit, 1u)) {
         struct timespec ts = {
            .tv_sec = (time_t)(next_idle_ns / 1000000000ull),
            .tv_nsec = (long)(next_idle_ns % 1000000000ull),
         };
         u_cnd_monotonic_timedwait(&dev->bg_compile.cnd, &dev->bg_compile.lock,
                                   &ts);
      } else {
         u_cnd_monotonic_wait(&dev->bg_compile.cnd, &dev->bg_compile.lock);
      }
   }

   dev->bg_compile.waiters[prio]--;
   if (prio == HK_BG_COMPILE_PRIO_HIGH)
      __atomic_sub_fetch(&dev->bg_compile.high_waiters, 1, __ATOMIC_RELAXED);
   if (!acquired && prio > HK_BG_COMPILE_PRIO_LOW) {
      bool lower_waiting = false;
      for (unsigned p = 0; p < (unsigned)prio; ++p) {
         if (dev->bg_compile.waiters[p] > 0) {
            lower_waiting = true;
            break;
         }
      }
      if (lower_waiting)
         u_cnd_monotonic_broadcast(&dev->bg_compile.cnd);
   }
   mtx_unlock(&dev->bg_compile.lock);
   return acquired;
}

void
hk_device_bg_compile_release(struct hk_device *dev)
{
   if (!dev->bg_compile.initialized)
      return;
   mtx_lock(&dev->bg_compile.lock);
   assert(dev->bg_compile.active > 0);
   __atomic_sub_fetch(&dev->bg_compile.active, 1, __ATOMIC_RELAXED);
   u_cnd_monotonic_broadcast(&dev->bg_compile.cnd);
   mtx_unlock(&dev->bg_compile.lock);
}

bool
hk_bg_compile_build_small_cpu_mask(const uint64_t *caps, unsigned num_cpus,
                                   const uint32_t *initial_mask,
                                   unsigned mask_bits, uint32_t *out_mask)
{
   if (!caps || !num_cpus || !out_mask || mask_bits < 32u)
      return false;

   const unsigned words = mask_bits / 32u;
   memset(out_mask, 0, words * sizeof(uint32_t));

   uint64_t min_cap = caps[0];
   uint64_t max_cap = caps[0];
   for (unsigned i = 1; i < num_cpus; ++i) {
      min_cap = MIN2(min_cap, caps[i]);
      max_cap = MAX2(max_cap, caps[i]);
   }
   if (min_cap >= max_cap)
      return false;

   const unsigned limit = MIN2(num_cpus, words * 32u);
   bool any = false;
   for (unsigned i = 0; i < limit; ++i) {
      if (caps[i] >= max_cap)
         continue;
      if (initial_mask && !(initial_mask[i / 32u] & (1u << (i % 32u))))
         continue;
      out_mask[i / 32u] |= 1u << (i % 32u);
      any = true;
   }
   return any;
}

#if defined(__linux__)
static once_flag hk_bg_small_cpu_once = ONCE_FLAG_INIT;
static uint32_t hk_bg_small_cpu_mask[UTIL_MAX_CPUS / 32u];
static unsigned hk_bg_small_cpu_mask_bits;
static bool hk_bg_has_small_cpu_mask;

static void
hk_bg_compile_init_small_cpu_mask(void)
{
   const struct util_cpu_caps_t *cpu_caps = util_get_cpu_caps();
   if (!cpu_caps->min_cpu_capacity || !cpu_caps->max_cpus)
      return;

   const unsigned max_cpus = MIN2((unsigned)cpu_caps->max_cpus, UTIL_MAX_CPUS);
   const unsigned mask_bits =
      MIN2((unsigned)cpu_caps->num_cpu_mask_bits, UTIL_MAX_CPUS);
   uint64_t *caps = malloc(sizeof(*caps) * max_cpus);
   if (!caps)
      return;

   bool ok = true;
   for (unsigned i = 0; i < max_cpus; ++i) {
      char path[PATH_MAX];
      snprintf(path, sizeof(path),
               "/sys/devices/system/cpu/cpu%u/cpu_capacity", i);
      size_t size = 0;
      char *text = os_read_file(path, &size);
      if (!text) {
         ok = false;
         break;
      }
      errno = 0;
      caps[i] = strtoull(text, NULL, 10);
      free(text);
      if (errno || !caps[i]) {
         ok = false;
         break;
      }
   }

   if (ok &&
       hk_bg_compile_build_small_cpu_mask(caps, max_cpus,
                                          cpu_caps->initial_affinity_mask,
                                          mask_bits, hk_bg_small_cpu_mask)) {
      hk_bg_small_cpu_mask_bits = mask_bits;
      hk_bg_has_small_cpu_mask = true;
   }
   free(caps);
}
#endif

static void
hk_bg_compile_ensure_small_cpu_mask(void)
{
#if defined(__linux__)
   call_once(&hk_bg_small_cpu_once, hk_bg_compile_init_small_cpu_mask);
#endif
}

/* Keep continuous background shader compiler workers (hk:recover, hk:reopt,
 * hk_fs_mono) on efficiency CPUs when heterogeneous capacities exist.
 * uclamp.max alone only guides EAS wakeup placement and does not prevent CFS
 * from pulling busy background threads onto idle performance cores under
 * non-EAS governors (such as performance). */
void
hk_device_bg_compile_apply_thread_placement(void)
{
#if defined(__linux__)
   static _Thread_local bool applied = false;
   if (likely(applied))
      return;
   applied = true;

   hk_bg_compile_ensure_small_cpu_mask();
   if (hk_bg_has_small_cpu_mask) {
      util_set_current_thread_affinity(hk_bg_small_cpu_mask, NULL,
                                       hk_bg_small_cpu_mask_bits);
   }
#endif
}

void
hk_device_bg_compile_apply_low_priority(void)
{
#if defined(__linux__)
   util_set_current_thread_initial_affinity();
#if defined(SCHED_BATCH)
   struct sched_param sched_param = {0};
   sched_setscheduler(0, SCHED_BATCH, &sched_param);
#endif
   setpriority(PRIO_PROCESS, syscall(SYS_gettid), 19);
   util_thread_lower_max_util_clamp(util_get_cpu_caps()->min_cpu_capacity);
#endif
   hk_device_bg_compile_apply_thread_placement();
}
