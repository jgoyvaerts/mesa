/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hk_private.h"

#include "hk_device.h"
#include "hk_native_descriptor_pack.h"
#include "vk_descriptor_update_template.h"
#include "vk_object.h"

#include "util/cache_ops.h"
#include "util/list.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "util/vma.h"

struct hk_descriptor_set_layout;

/* Software tail following a generation-sized native texture descriptor. */
struct hk_sampled_image_descriptor_sw {
   union {
      struct agx_sampler_packed sampler;
      /* G17P uses heap samplers, leaving the embedded AGX2 word available. */
      struct {
         uint16_t unbiased_sampler_index;
         uint16_t unbiased_clamp_0_sampler_index;
         float lod_bias;
      } g17p;
   };
   /* Raw native heap index on G17P; AGX2-biased index on other chips. */
   uint16_t sampler_index;

   /* Negative if there is no border colour, else the clamp=0 sampler index used
    * for custom border colour emulation. Bit 14 marks an integer-typed
    * border (VkBorderColor INT variants); bit 13 marks a deferred AGX3/Gen10
    * FLOAT_OPAQUE_BLACK standalone sampler whose clamp=1 (OPAQUE_WHITE) heap
    * index is stored in lod_bias_fp16 (and unbiased in min_lod_fp16) when the
    * hardware sampler carries LOD bias, or in min_lod_fp16 on Gen4 native AGX3
    * where lod_bias_fp16 holds software LOD bias; indices stay below bit 12.
    */
   int16_t clamp_0_sampler_index_or_negative;
#define HK_BORDER_IS_INT_BIT      (1 << 14)
#define HK_BORDER_CLAMP_1_ALT_BIT (1 << 13)
#define HK_BORDER_INDEX_MASK      ((1 << 13) - 1)

   /* We want LOD bias and min LOD together as fp16 in this order and 32-bit
    * aligned. This lets us keep everything vectorized on the shader side, since
    * this matches the AGX2 lod_bias + min_lod descriptor.
    */
   uint16_t lod_bias_fp16;
   uint16_t min_lod_fp16;

   /* This is only used for txf, it can be separate from the other stuff */
   uint16_t min_lod_uint16;
   /* Low two bits: 0 = none, 1 = SINT, 2 = UINT, 3 = normalized USCALED.
    * For kind 3, bit 2 selects 16 rather than 8 bits, and bits 3..6 mark
    * swizzled output channels to rescale (constant zero/one stay unchanged).
    * Bit 7 selects packed 10:10:10:2; bits 8..11 mark its swizzled 2-bit
    * channels. Bits 12..13 carry the emulated sampler reduction mode for
    * Gen4/Gen4_HAL200 (0 = weighted average, 1 = min, 2 = max). */
   uint16_t scaled_conversion;
#define HK_SAMPLER_REDUCTION_MODE_SHIFT 12
#define HK_SAMPLER_REDUCTION_MODE_MASK  (3u << HK_SAMPLER_REDUCTION_MODE_SHIFT)
#define HK_SAMPLER_REDUCTION_MODE_MIN   (1u << HK_SAMPLER_REDUCTION_MODE_SHIFT)
#define HK_SAMPLER_REDUCTION_MODE_MAX   (2u << HK_SAMPLER_REDUCTION_MODE_SHIFT)
   /* TODO: This should probably be a heap! */
   uint32_t border[4];
   /* Native G17P global texture index; the descriptor's size is unchanged. */
   uint32_t sampled_heap_index;
};
static_assert(offsetof(struct hk_sampled_image_descriptor_sw, sampled_heap_index) == 36,
              "native texture heap index keeps the reserved software tail ABI");
static_assert(sizeof(struct hk_sampled_image_descriptor_sw) ==
                 HK_SAMPLED_IMAGE_SW_SIZE,
              "hk_sampled_image_descriptor_sw has no holes");

struct hk_sampled_image_descriptor {
   struct hk_native_texture_descriptor tex;
   struct hk_sampled_image_descriptor_sw sw;
};
static_assert(sizeof(struct hk_sampled_image_descriptor) == 72,
              "maximum sampled descriptor has no holes");

struct hk_storage_image_descriptor {
   struct hk_native_texture_descriptor tex;
   struct hk_native_pbe_descriptor pbe;
   uint32_t texture_heap_index;
   uint32_t pad;
   uint64_t atomic_sw;
};
static_assert(sizeof(struct hk_storage_image_descriptor) == 80,
              "maximum storage descriptor has no holes");
/* The G17P state-0 read/write pair takes the PBE as record 1 after the
 * texture: hk_g17p_storage_image_pointers() and
 * agx_nir_lower_g17p_storage_image() derive one offset from the other. */
static_assert(offsetof(struct hk_storage_image_descriptor, pbe) -
                    offsetof(struct hk_storage_image_descriptor, tex) ==
                 32,
              "G17P storage descriptor records are 32 bytes apart");

/* This has to match nir_address_format_64bit_bounded_global */
struct hk_buffer_address {
   uint64_t base_addr;
   uint32_t size;
   /*
    * G17P sparse-buffer descriptors store the page number of the residency
    * map here. Descriptor lowering consumes it and restores the address
    * format's required zero byte offset before explicit-I/O lowering.
    */
   uint32_t sparse_map_page;
};

struct hk_storage_buffer_address {
   struct hk_buffer_address base;
   uint64_t size64;
   uint64_t _pad;
};
static_assert(sizeof(struct hk_storage_buffer_address) == 32,
              "32-byte storage buffer descriptor");
static_assert(offsetof(struct hk_storage_buffer_address, base) == 0,
              "32-bit paths load hk_buffer_address at offset 0");
static_assert(offsetof(struct hk_storage_buffer_address, size64) == 16,
              "64-bit indexing loads size64 at offset 16");

/* Backing BO chunks for VkDescriptorPool are allocated lazily on first
 * vkAllocateDescriptorSets() and grow geometrically up to the pool's declared
 * capacity so oversized mostly-empty pools do not eagerly pin memory upfront. */
#define HK_DESC_POOL_INITIAL_CHUNK_SIZE (64u * 1024u)
#define HK_DESC_POOL_MAX_CHUNK_SIZE     (4u * 1024u * 1024u)

struct hk_descriptor_pool_chunk {
   struct agx_bo *bo;
   uint8_t *mapped_ptr;
   struct util_vma_heap heap;
   uint64_t linear_offset;
   uint64_t dirty_offset;
   uint64_t used_bytes;
   bool used_since_reset;
};

struct hk_descriptor_pool {
   struct vk_object_base base;

   struct list_head sets;
   /* Set objects without dynamic descriptors that can be used again, returned
    * on free/reset. They still own what hk_descriptor_set_release() frees. */
   struct list_head free_sets;

   /* Chunk 0 lives inline so single-chunk pools avoid extra heap allocations
    * and synthetic test pools can attach pool->bo directly. Additional chunks
    * live behind pointers in extra_chunks so each chunk's intrusive
    * util_vma_heap list_head keeps a stable address across growth/removal. */
   struct agx_bo *bo;
   uint8_t *mapped_ptr;
   struct util_vma_heap heap;

   /* Pools without VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT allocate
    * monotonically from linear_offset and reset to 0 on vkResetDescriptorPool.
    * On AGX3 chips, dirty_offset tracks the high-water mark of bytes dirtied
    * by earlier allocation cycles so non-UAB hk_ResetDescriptorPool() can stay
    * O(1) and hk_descriptor_set_create() zeroes only recycled ranges
    * [0, dirty_offset) on demand, keeping lines L1-hot for the immediately
    * following descriptor writes. On AGX3 chips, bytes in
    * [MAX2(dirty_offset, linear_offset), bo->size) remain zero and evicted
    * (from AGX_BO_ZERO_ON_REUSE or a prior bulk UAB reset). */
   bool linear;
   uint64_t linear_offset;
   uint64_t dirty_offset;

   struct util_dynarray extra_chunks;
   uint64_t chunk0_used_bytes;
   bool chunk0_used_since_reset;

   /* Logical byte capacity declared at hk_CreateDescriptorPool() (0 for
    * synthetic test pools that attach pool->bo manually), total bytes
    * allocated to live sets, total backing BO bytes across all chunks,
    * geometric growth cursor, active linear chunk index (0 = inline chunk 0),
    * and whether any set has been freed since pool creation/reset. */
   uint64_t capacity;
   uint64_t used_bytes;
   uint64_t allocated_bytes;
   uint64_t next_chunk_size;
   uint32_t cur_chunk;
   bool has_freed_sets;

   /* Only for linear pools, whose sets all end together: a reference on each
    * layout the sets use, instead of one for each set. The last ones added are
    * in held_layouts[], by a hash of the pointer. One that was replaced there
    * is added again when it is next used. */
   struct util_dynarray layouts;
   struct hk_descriptor_set_layout *held_layouts[64];

   /* A set allocated since the last reset has dynamic descriptors, so its
    * object cannot be used again. */
   bool has_dynamic_sets;

   /* A set allocated since the last reset allows update-after-bind, so
    * hk_ResetDescriptorPool() can bump UAB generations in O(1) without
    * walking pool->sets. */
   bool has_uab_sets;

   /* True on pools created by hk_CreateDescriptorPool() whose free_sets list is
    * initialized and drained on destruction. */
   bool recycle_sets;

   /* Pool-local cursor into a globally-unique disjoint batch of allocation IDs
    * reserved from dev->next_desc_set_alloc_id (externally synchronized with
    * the pool). Avoids per-allocation atomic RMWs across all pools. */
   uint64_t next_alloc_id;
   uint64_t alloc_id_limit;

   /* True if created with VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT. */
   bool update_after_bind;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_descriptor_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)

struct hk_storage_backing {
   uint64_t address;
   uint64_t offset;
   uint32_t size;
   uint32_t handle;
};

/* Packed atomic state for vertex-visible ALIAS_BIT image generation tracking:
 * 0 = no ALIAS_BIT image recorded; UINT64_MAX = mixed/unsafe; otherwise
 * (alias_gen + 1) for alias_gen in [0, UINT64_MAX - 2]. */
#define HK_VS_IMG_ALIAS_NONE   0ULL
#define HK_VS_IMG_ALIAS_UNSAFE UINT64_MAX

/* Sentinel in hk_descriptor_set::pending_zero_len while a concurrent bind or
 * copy-source reader is materializing deferred allocation-time zeroes. */
#define HK_DESC_PENDING_ZERO_IN_PROGRESS UINT32_MAX

/* Monotonic plane addresses for late image bindings. Zero terminates a
 * short list. Losing detail never invalidates the coarser Bloom filter. */
struct hk_sync_img_vas {
   uint64_t va[16];
   bool incomplete;
};

struct hk_descriptor_set {
   struct vk_object_base base;

   /* Link in hk_descriptor_pool::sets */
   struct list_head link;

   /* Fields unconditionally initialized on every allocation/recycle. */
   struct hk_descriptor_set_layout *layout;
   void *mapped_ptr;
   uint64_t addr;
   /* Unique non-zero allocation ID assigned on allocation/recycle and cleared
    * to 0 on destroy or pool reset so submit-time deferred UAB resolution and
    * caching reject recycled or invalidated sets. */
   uint64_t alloc_id;
   /* Packed [start, end) byte span (start | ((uint64_t)end << 32)) of
    * CPU-cached set bytes zeroed or initialized with immutable samplers at
    * allocation time and deferred out of hk_AllocateDescriptorSets() so the
    * immediately following descriptor update coalesces them into a single
    * dc civac pass (or vkCmdBindDescriptorSets() evicts them if never updated).
    * Zero when no deferred bytes remain. */
   uint64_t uncleaned_span;
   /* Optional CPU provenance, for ordinary single-element storage bindings. */
   struct hk_storage_backing *storage_backings;
   uint64_t *dynamic_buffer_sizes;
   uint32_t size;
   /* Deferred allocation-time zero prefix [0, pending_zero_len) on recycled
    * non-UAB linear pool sets without immutable samplers. Skipped completely
    * when a full-coverage template overwrites the entire set; materialized
    * before partial updates, copies, or command-buffer binds.
    * HK_DESC_PENDING_ZERO_IN_PROGRESS serializes concurrent binds/copies. */
   uint32_t pending_zero_len;
   /* Allocated element capacity of storage_backings for reuse across pool resets. */
   uint32_t storage_backing_cap;
   /* True if the pool or layout permits update-after-bind / update-while-pending. */
   bool update_after_bind;
   /* True when backed by a CPU write-back (AGX_BO_WRITEBACK) descriptor pool
    * BO and cache maintenance ops are available, so descriptor writes evict
    * written lines out of CPU L2 (dc civac) before GPU consumption. */
   bool cpu_cached;

   /* --- Start of compact zero-on-recycle region --- */
   /* Monotonic atomic update counter incremented on every descriptor write or
    * copy into this set, so command-buffer root retention detects in-place
    * descriptor updates. */
   uint32_t update_seq;

   /* Seqlock pair for concurrent non-dynamic UBO/SSBO descriptor writes and
    * copies: writers increment buf_update_writers and buf_update_gen before
    * writing mapped_ptr, and increment buf_update_gen then decrement
    * buf_update_writers afterwards (all SEQ_CST). */
   uint32_t buf_update_gen;
   uint32_t buf_update_writers;
   /* High-water byte offset written by non-dynamic buffer descriptor updates
    * (only trusted when buf_written_end_valid is set at create time). */
   uint32_t buf_written_end;
   bool buf_written_end_valid;
   /* Atomic monotonic flag: true if any non-dynamic buffer descriptor written
    * or copied into this set used alias_fd, raw_addr_wrapper, a non-single-
    * address (e.g. sparse) buffer, or a sparse_map_page descriptor. */
   bool has_unsafe_buf;

   /* Exact-image bloom filters for vertex-visible and graphics-visible image
    * descriptors written into this set (monotonic OR of
    * hk_sync_image_bloom(plane->addr)).
    * vs_img_alias_state atomically packs (used, image_va_alias_gen) using
    * HK_VS_IMG_ALIAS_NONE / (gen + 1) / HK_VS_IMG_ALIAS_UNSAFE.
    * The *_unsafe flag is set if any such descriptor is a texel buffer or an
    * image that may alias, is linear/external/sparse, or uses swapchain
    * memory; graphics-visible ALIAS_BIT images always set gfx_img_unsafe. */
   uint64_t vs_img_bloom;
   uint64_t gfx_img_bloom;
   uint64_t gfx_img_alias_bloom;
   uint64_t cs_img_bloom;
   uint64_t cs_storage_img_bloom;
   uint64_t vs_img_alias_state;
   uint64_t gfx_img_alias_state;
   uint64_t cs_img_alias_state;
   uint64_t cs_storage_img_alias_state;
   /* Like gfx_img_unsafe, but set only for unsafe VkImageView descriptors
    * (not VkBufferView texel buffers, which cannot alias non-aliasable optimal
    * render attachments). */
   uint64_t gfx_img_view_bloom;
   bool vs_img_unsafe;
   bool gfx_img_unsafe;
   bool gfx_img_alias_unsafe;
   bool cs_img_unsafe;
   bool cs_storage_img_unsafe;
   bool gfx_img_view_unsafe;
   uint8_t gfx_att_img_count;
   /* Atomic monotonic flag: true if any fd/dma-buf imported resource has been
    * written or copied into this set. */
   bool has_alias_fd;
   /* Atomic monotonic flag: true if any writable SPARSE_RESIDENCY_BIT storage
    * or storage-texel buffer descriptor has been written or copied into this
    * set. */
   bool has_sparse_residency_writable_buf;
   /* Atomic monotonic flag: true if any sampler requiring software MIN/MAX
    * emulation (sampler->minmax_flags != 0) has been written, initialized, or
    * copied into this set. */
   bool has_minmax_sampler;
   /* Atomic monotonic HK_BORDER_SAMPLER_* bitmask of emulated border samplers
    * written, initialized, or copied into this set. */
   uint8_t border_sampler_flags;
   /* --- End of compact zero-on-recycle region --- */

   /* Monotonic compute/vertex image blooms, plane-VA provenance lists, and
    * seqlock-style writer/generation counters for UPDATE_AFTER_BIND descriptor
    * sets, read at submit time with SEQ_CST bracketing.
    * Zeroed on recycle only when transitioning from or to a UAB set. */
   uint64_t uab_cs_img_bloom;
   uint64_t uab_cs_img_gen;
   uint32_t uab_cs_img_writers;
   struct hk_sync_img_vas uab_cs_img_vas;
   bool uab_cs_img_unsafe;
   /* Bracket publication of vertex image summaries for late bindings. */
   uint32_t uab_vs_img_writers;
   uint32_t uab_vs_img_gen;
   struct hk_sync_img_vas uab_vs_img_vas;
   /* Submit-time deferred tracking of storage images written to a compute-
    * visible UAB descriptor set (layout->has_uab_cs_images). Bracketed by
    * uab_cs_storage_img_writers (SEQ_CST) so queue submit can verify no
    * concurrent host update is in flight and read a complete monotonic
    * union of all storage images written to this set allocation. */
   uint64_t uab_cs_storage_img_bloom;
   uint32_t uab_cs_storage_img_writers;
   uint32_t uab_cs_storage_img_gen;
   struct hk_sync_img_vas uab_cs_storage_img_vas;
   bool uab_cs_storage_img_unsafe;

   /* Only entries [0, gfx_att_img_count) are valid; no recycle zero needed. */
   const struct vk_image *gfx_att_imgs[8];

   struct hk_buffer_address dynamic_buffers[];
};

bool hk_descriptor_set_storage_backing(const struct hk_descriptor_set *set,
                                       uint32_t binding, struct hk_storage_backing *backing);

VK_DEFINE_NONDISP_HANDLE_CASTS(hk_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

static inline uint64_t
hk_descriptor_set_addr(const struct hk_descriptor_set *set)
{
   return set->addr;
}

/* Set whenever this thread executes dc civac (util_flush_inval_range_no_fence)
 * on a CPU-cached (AGX_BO_WRITEBACK) descriptor pool without an immediate
 * util_post_flush_fence(). AGX_BO_WRITEBACK on Apple Silicon is Inner Shareable
 * coherent with the GPU (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), so dc civac is
 * a performance eviction out of CPU L2 rather than a coherency requirement.
 * Deferring the completion fence to vkEndCommandBuffer() / vkQueueSubmit()
 * eliminates per-update dsb sy pipeline stalls while guaranteeing all
 * same-thread descriptor cache-maintenance ops retire before submission. */
extern _Thread_local bool hk_desc_flush_fence_pending;

static inline void
hk_desc_note_unfence_flush(void)
{
   hk_desc_flush_fence_pending = true;
}

static inline void
hk_desc_clear_unfence_flush(void)
{
   hk_desc_flush_fence_pending = false;
}

static inline void
hk_desc_drain_flush_fence(void)
{
   if (unlikely(hk_desc_flush_fence_pending)) {
      util_post_flush_fence();
      hk_desc_flush_fence_pending = false;
   }
}

static inline uint64_t
hk_desc_uncleaned_pack(uint32_t start, uint32_t end)
{
   return start < end ? ((uint64_t)start | ((uint64_t)end << 32)) : 0;
}

void hk_descriptor_set_materialize_zero_concurrent(
   struct hk_descriptor_set *set);

static inline void
hk_descriptor_set_flush_uncleaned(struct hk_descriptor_set *set)
{
   if (unlikely(__atomic_load_n(&set->pending_zero_len, __ATOMIC_ACQUIRE) != 0))
      hk_descriptor_set_materialize_zero_concurrent(set);
   if (likely(!__atomic_load_n(&set->uncleaned_span, __ATOMIC_RELAXED)))
      return;
   const uint64_t span =
      __atomic_exchange_n(&set->uncleaned_span, 0, __ATOMIC_ACQ_REL);
   if (!span || !set->mapped_ptr)
      return;
   const uint32_t start = (uint32_t)span;
   const uint32_t end = (uint32_t)(span >> 32);
   if (end > start && end <= set->size) {
      util_flush_inval_range_no_fence((uint8_t *)set->mapped_ptr + start,
                                      end - start);
      hk_desc_note_unfence_flush();
   }
}

struct hk_push_descriptor_set {
   blake3_hash layout_hash;
   uint64_t immutable_samplers_hash;
   VkDescriptorSetLayoutCreateFlags layout_flags;
   /* Bytes of data the last update's layout uses */
   uint32_t size;
   /* High-water mark of bytes written into data[] since allocation/reset,
    * so pool recycling only zeroes the touched prefix instead of all 16 KiB. */
   uint32_t dirty_size;
   /* Snapshot of the last pool upload for this push set in this command
    * buffer; populated only when backed by CPU-cached (AGX_BO_WRITEBACK)
    * command memory so a subsequent flush can compare bytes without reading
    * write-combined mappings. */
   uint64_t last_gpu_addr;
   const void *last_cpu_ptr;
   uint32_t last_size;
   /* True whenever push_set->data or layout size changed since last upload. */
   bool data_dirty;
   uint64_t vs_img_bloom;
   uint64_t gfx_img_bloom;
   uint64_t gfx_img_alias_bloom;
   uint64_t cs_img_bloom;
   uint64_t cs_storage_img_bloom;
   uint64_t vs_img_alias_state;
   uint64_t gfx_img_alias_state;
   uint64_t cs_img_alias_state;
   uint64_t cs_storage_img_alias_state;
   bool vs_img_unsafe;
   bool gfx_img_unsafe;
   bool gfx_img_alias_unsafe;
   bool cs_img_unsafe;
   bool cs_storage_img_unsafe;
   /* Like gfx_img_unsafe, but set only for unsafe VkImageView descriptors
    * (not VkBufferView texel buffers, which cannot alias non-aliasable optimal
    * render attachments). */
   uint64_t gfx_img_view_bloom;
   const struct vk_image *gfx_att_imgs[8];
   uint8_t gfx_att_img_count;
   bool gfx_img_view_unsafe;
   bool has_alias_fd;
   bool has_sparse_residency_writable_buf;
   bool has_minmax_sampler;
   uint8_t border_sampler_flags;
   uint8_t data[HK_PUSH_DESCRIPTOR_SET_SIZE];
};

static inline void
hk_push_descriptor_set_reset_upload(struct hk_push_descriptor_set *push_set)
{
   push_set->last_gpu_addr = 0;
   push_set->last_cpu_ptr = NULL;
   push_set->last_size = 0;
   push_set->data_dirty = true;
}

bool hk_push_descriptor_set_update(struct hk_push_descriptor_set *push_set,
                                   struct hk_descriptor_set_layout *layout,
                                   uint32_t write_count,
                                   const VkWriteDescriptorSet *writes);

bool hk_push_descriptor_set_update_template(
   struct hk_push_descriptor_set *push_set,
   struct hk_descriptor_set_layout *layout,
   const struct vk_descriptor_update_template *template, const void *data);

void hk_get_descriptor(struct hk_device *dev,
                       const VkDescriptorGetInfoEXT *pDescriptorInfo,
                       size_t dataSize, void *pDescriptor,
                       bool track_desc_buffer_samplers);
