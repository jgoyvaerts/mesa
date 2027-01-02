/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_buffer.h"
#include "hk_acceleration_structure.h"

#include <errno.h>

#include "agx_bo.h"
#include "agx_chip.h"
#include "agx_device.h"
#include "agx_device_aurora.h"
#include "agx_va_runtime_hole.h"
#include "hk_device.h"
#include "hk_queue.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_frame_anatomy.h"
#include "hk_physical_device.h"
#include "hk_sparse_alias.h"
#include "hk_sync.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"

VkResult
hk_update_physical_sparse_map(struct hk_device *dev, uint64_t address,
                               uint64_t size, bool nonresident)
{
   struct agx_bo *bo = dev->physical_sparse_map;
   if (!bo || !size)
      return VK_SUCCESS;
   const uint64_t base = dev->dev.main_heap_base;
   const uint64_t span = dev->dev.main_heap_size;
   if (address < base || address - base > span ||
       size > span - (address - base) ||
       (address | size) & (AIL_PAGESIZE - 1))
      return vk_error(dev, VK_ERROR_UNKNOWN);

   const uint64_t first = (address - base) / AIL_PAGESIZE;
   const uint64_t last = first + size / AIL_PAGESIZE;
   uint32_t *header = agx_bo_map(bo);
   uint32_t *map = header + 4;
   int32_t changed = 0;
   for (uint64_t page = first; page < last;) {
      const unsigned count = MIN2(last - page, 32 - (page & 31));
      const uint32_t mask = BITFIELD_MASK(count) << (page & 31);
      if (nonresident) {
         uint32_t old = __atomic_fetch_or(&map[page >> 5], mask,
                                           __ATOMIC_RELAXED);
         changed += util_bitcount(~old & mask);
      } else {
         uint32_t old = __atomic_fetch_and(&map[page >> 5], ~mask,
                                            __ATOMIC_RELAXED);
         changed -= util_bitcount(old & mask);
      }
      page += count;
   }
   __atomic_fetch_add(&header[0], changed, __ATOMIC_RELEASE);
   const uint64_t offset = 16 + (first >> 5) * sizeof(uint32_t);
   const uint64_t end = 16 + DIV_ROUND_UP(last, 32) * sizeof(uint32_t);
   if (agx_bo_sync_for_device(bo, offset, end - offset) ||
       agx_bo_sync_for_device(bo, 0, 16))
      return vk_error(dev, VK_ERROR_DEVICE_LOST);
   return VK_SUCCESS;
}

uint32_t
hk_buffer_sparse_texel_word(const struct hk_buffer *buffer,
                            unsigned blocksize_B)
{
   /* A non-power-of-two element size (the emulated RGB32 layout) takes the
    * raw load path, which claims residency anyway. */
   if (!buffer || !buffer->sparse_map ||
       !util_is_power_of_two_nonzero(blocksize_B))
      return 0;

   const uint64_t map_addr = hk_buffer_sparse_map_addr(buffer);
   const uint64_t map_page = map_addr / AIL_PAGESIZE;
   assert((map_addr % AIL_PAGESIZE) == 0);
   /* The packed field leaves 28 bits for the map page.  Fail loudly rather
    * than silently truncating if the VA layout ever outgrows it; a wrong map
    * address would read residency from arbitrary memory. */
   if (map_page >= (1u << (32 - AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT))) {
      assert(!"sparse residency map outside the packed VA range");
      return 0;
   }
   return (uint32_t)(map_page << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT) |
          (uint32_t)util_logbase2(blocksize_B);
}

static int
hk_sparse_buffer_order(const struct rb_node *a, const struct rb_node *b)
{
   const struct hk_buffer *x = rb_node_data(struct hk_buffer, a, sparse_node);
   const struct hk_buffer *y = rb_node_data(struct hk_buffer, b, sparse_node);
   assert(x->vk.device_address != y->vk.device_address);
   return y->vk.device_address < x->vk.device_address ? -1 : 1;
}

static struct rb_tree *
hk_sparse_buffer_tree(struct hk_device *dev, const struct hk_buffer *buffer)
{
   return buffer->sparse_map ? &dev->sparse_buffers.with_map
                             : &dev->sparse_buffers.without_map;
}

void
hk_sparse_buffer_register(struct hk_device *dev, struct hk_buffer *buffer)
{
   const uint64_t lo = buffer->vk.device_address;
   const uint64_t hi = lo + buffer->vk.size;
   assert(buffer->va && lo == buffer->va->addr && hi > lo);

   u_rwlock_wrlock(&dev->sparse_buffers.lock);
   rb_tree_insert(hk_sparse_buffer_tree(dev, buffer), &buffer->sparse_node,
                  hk_sparse_buffer_order);
   if (buffer->sparse_map) {
      if (!dev->sparse_buffers.map_count || lo < dev->sparse_buffers.map_min_va)
         __atomic_store_n(&dev->sparse_buffers.map_min_va, lo, __ATOMIC_RELEASE);
      if (!dev->sparse_buffers.map_count || hi > dev->sparse_buffers.map_max_end)
         __atomic_store_n(&dev->sparse_buffers.map_max_end, hi, __ATOMIC_RELEASE);
      __atomic_fetch_add(&dev->sparse_buffers.map_count, 1, __ATOMIC_RELEASE);
   }
   __atomic_fetch_add(&dev->sparse_buffers.count, 1, __ATOMIC_RELEASE);
   u_rwlock_wrunlock(&dev->sparse_buffers.lock);
}

void
hk_sparse_buffer_unregister(struct hk_device *dev, struct hk_buffer *buffer)
{
   u_rwlock_wrlock(&dev->sparse_buffers.lock);
   rb_tree_remove(hk_sparse_buffer_tree(dev, buffer), &buffer->sparse_node);
   if (buffer->sparse_map)
      __atomic_fetch_sub(&dev->sparse_buffers.map_count, 1, __ATOMIC_RELEASE);
   __atomic_fetch_sub(&dev->sparse_buffers.count, 1, __ATOMIC_RELEASE);
   u_rwlock_wrunlock(&dev->sparse_buffers.lock);
}

/* Sparse buffers have their own VA reservations even when they bind the
 * same pages. The intervals are disjoint, so the first overlap suffices.
 * Use the buffer size, not the page-rounded reservation. Hold the read lock.
 */
static const struct hk_buffer *
hk_sparse_buffer_intersect(const struct rb_tree *tree, uint64_t address,
                           uint64_t size)
{
   struct rb_node *node = tree->root;
   while (node) {
      const struct hk_buffer *buffer =
         rb_node_data(struct hk_buffer, node, sparse_node);
      const uint64_t start = buffer->vk.device_address;
      if (address < start && start - address >= size)
         node = node->left;
      else if (address >= start + buffer->vk.size)
         node = node->right;
      else
         return buffer;
   }
   return NULL;
}

static const struct hk_buffer *
hk_sparse_buffer_at_locked(struct hk_device *dev, uint64_t address)
{
   const struct hk_buffer *buffer =
      hk_sparse_buffer_intersect(&dev->sparse_buffers.with_map, address, 1);
   if (buffer)
      return buffer;

   return hk_sparse_buffer_intersect(&dev->sparse_buffers.without_map, address, 1);
}

static inline bool
hk_sparse_map_may_overlap(const struct hk_device *dev, uint64_t address,
                          uint64_t size)
{
   if (!__atomic_load_n(&dev->sparse_buffers.map_count, __ATOMIC_ACQUIRE))
      return false;

   const uint64_t lo =
      __atomic_load_n(&dev->sparse_buffers.map_min_va, __ATOMIC_ACQUIRE);
   const uint64_t hi =
      __atomic_load_n(&dev->sparse_buffers.map_max_end, __ATOMIC_ACQUIRE);
   return address < hi && (address >= lo || lo - address < size);
}

uint32_t
hk_sparse_texel_word_at(struct hk_device *dev, uint64_t address,
                        unsigned blocksize_B)
{
   /* The index covers the buffer from before vkCreateBuffer() returns
    * until vkDestroyBuffer(), so a live address is already counted. */
   if (!hk_sparse_map_may_overlap(dev, address, 1))
      return 0;

   u_rwlock_rdlock(&dev->sparse_buffers.lock);
   const uint32_t word = hk_buffer_sparse_texel_word(
      hk_sparse_buffer_intersect(&dev->sparse_buffers.with_map, address, 1),
      blocksize_B);
   u_rwlock_rdunlock(&dev->sparse_buffers.lock);
   return word;
}

uint32_t
hk_sparse_map_page_at(struct hk_device *dev, uint64_t address)
{
   /* G17P and M5 lower storage buffers through this word (hk_ssbo_addr_has_map).
    * Elsewhere it is the address format's byte offset and must stay zero. */
   if (!agx_sparse_map_scheme(&dev->dev) ||
       !hk_sparse_map_may_overlap(dev, address, 1))
      return 0;

   uint32_t page = 0;
   u_rwlock_rdlock(&dev->sparse_buffers.lock);
   const struct hk_buffer *buffer =
      hk_sparse_buffer_intersect(&dev->sparse_buffers.with_map, address, 1);
   if (buffer) {
      const uint64_t map_addr = hk_buffer_sparse_map_addr(buffer);
      assert((map_addr % AIL_PAGESIZE) == 0);
      assert((map_addr / AIL_PAGESIZE) <= UINT32_MAX);
      page = map_addr / AIL_PAGESIZE;
   }
   u_rwlock_rdunlock(&dev->sparse_buffers.lock);
   return page;
}

bool
hk_sparse_residency_overlaps(struct hk_device *dev, uint64_t address,
                             uint64_t size)
{
   if (!hk_sparse_map_may_overlap(dev, address, size) || !size)
      return false;

   u_rwlock_rdlock(&dev->sparse_buffers.lock);
   const bool overlaps = hk_sparse_buffer_intersect(
      &dev->sparse_buffers.with_map, address, size) != NULL;
   u_rwlock_rdunlock(&dev->sparse_buffers.lock);
   return overlaps;
}

const struct hk_buffer *
hk_sparse_buffer_at(struct hk_device *dev, uint64_t address)
{
   if (!__atomic_load_n(&dev->sparse_buffers.count, __ATOMIC_ACQUIRE))
      return NULL;

   u_rwlock_rdlock(&dev->sparse_buffers.lock);
   const struct hk_buffer *buffer = hk_sparse_buffer_at_locked(dev, address);
   u_rwlock_rdunlock(&dev->sparse_buffers.lock);
   return buffer;
}

uint64_t
hk_descriptor_buffer_end(struct hk_device *dev, uint64_t address)
{
   uint64_t end = 0;
   u_rwlock_rdlock(&dev->descriptor_buffers.lock);
   list_for_each_entry(struct hk_buffer, buffer, &dev->descriptor_buffers.list,
                       descriptor_buffer_link) {
      const uint64_t start = buffer->vk.device_address;
      if (address >= start && address - start < buffer->vk.size)
         end = MAX2(end, start + buffer->vk.size);
   }
   u_rwlock_rdunlock(&dev->descriptor_buffers.lock);
   return end;
}

/* Note a buffer that just got its address. */
static void
hk_descriptor_buffer_add(struct hk_device *dev, struct hk_buffer *buffer)
{
   if (!(buffer->vk.usage &
         (VK_BUFFER_USAGE_2_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
          VK_BUFFER_USAGE_2_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT)) ||
       !buffer->vk.device_address || buffer->descriptor_buffer_link.next)
      return;

   u_rwlock_wrlock(&dev->descriptor_buffers.lock);
   list_addtail(&buffer->descriptor_buffer_link, &dev->descriptor_buffers.list);
   u_rwlock_wrunlock(&dev->descriptor_buffers.lock);
}

bool
hk_sparse_address_is_sparse(struct hk_device *dev, uint64_t address)
{
   if (!__atomic_load_n(&dev->sparse_buffers.count, __ATOMIC_ACQUIRE))
      return false;

   u_rwlock_rdlock(&dev->sparse_buffers.lock);
   const bool sparse = hk_sparse_buffer_at_locked(dev, address) != NULL;
   u_rwlock_rdunlock(&dev->sparse_buffers.lock);
   return sparse;
}

bool
hk_sparse_address_covers(struct hk_device *dev, uint64_t address,
                         uint64_t size, bool tail)
{
   if (!__atomic_load_n(&dev->sparse_buffers.count, __ATOMIC_ACQUIRE))
      return false;

   bool covered = false;
   u_rwlock_rdlock(&dev->sparse_buffers.lock);
   const struct hk_buffer *buffer = hk_sparse_buffer_at_locked(dev, address);
   if (buffer) {
      const uint64_t off = address - buffer->va->addr;
      covered = tail || size == VK_WHOLE_SIZE ||
                size <= buffer->vk.size - off;
   }
   u_rwlock_rdunlock(&dev->sparse_buffers.lock);
   return covered;
}

static bool
hk_buffer_is_sparse(const struct hk_buffer *buffer)
{
   return buffer->sparse_map != NULL ||
          (buffer->va != NULL &&
           (buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT));
}

static uint32_t
hk_get_buffer_alignment(const struct hk_physical_device *pdev,
                        VkBufferUsageFlags2KHR usage_flags,
                        VkBufferCreateFlags create_flags)
{
   uint32_t alignment = 16;

   if (usage_flags & VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT_KHR)
      alignment = MAX2(alignment, HK_MIN_UBO_ALIGNMENT);

   if (usage_flags & VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT_KHR)
      alignment = MAX2(alignment, HK_MIN_SSBO_ALIGNMENT);

   if (usage_flags & (VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT_KHR |
                      VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT_KHR))
      alignment = MAX2(alignment, HK_MIN_TEXEL_BUFFER_ALIGNMENT);

   /* Descriptor buffer addresses must meet descriptorBufferOffsetAlignment */
   if (usage_flags & (VK_BUFFER_USAGE_2_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
                      VK_BUFFER_USAGE_2_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                      VK_BUFFER_USAGE_2_PUSH_DESCRIPTORS_DESCRIPTOR_BUFFER_BIT_EXT))
      alignment = MAX2(alignment, HK_MIN_UBO_ALIGNMENT);

   if (usage_flags & VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR)
      alignment = MAX2(alignment, HK_MIN_AS_STORAGE_ALIGNMENT);

   if (usage_flags & VK_BUFFER_USAGE_2_SHADER_BINDING_TABLE_BIT_KHR)
      alignment = MAX2(alignment, HK_MIN_SBT_ALIGNMENT);

   if (usage_flags & (VK_BUFFER_USAGE_2_VIDEO_ENCODE_DST_BIT_KHR |
                      VK_BUFFER_USAGE_2_VIDEO_DECODE_SRC_BIT_KHR))
      alignment = MAX2(alignment, 64);

   if (create_flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
                       VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT))
      alignment = MAX2(alignment, 16384);

   return alignment;
}

/* Alignment of the address of a buffer with a VA range of its own. Sparse
 * memory binds in 16 KiB pages, but D3D12 applications rely on 64 KiB aligned
 * addresses of reserved buffers. */
static uint32_t
hk_get_buffer_va_alignment(const struct hk_physical_device *pdev,
                           VkBufferUsageFlags2KHR usage_flags,
                           VkBufferCreateFlags create_flags)
{
   uint32_t alignment = hk_get_buffer_alignment(pdev, usage_flags, create_flags);

   if (create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)
      alignment = MAX2(alignment, 64 * 1024);

   return alignment;
}

static void
hk_get_buffer_replay_addrs(const VkBufferCreateInfo *pCreateInfo,
                           uint64_t *bda_addr_out,
                           uint64_t *sparse_map_addr_out)
{
   uint64_t addr = 0;
   uint64_t sparse_map_addr = 0;
   vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO: {
         const VkBufferOpaqueCaptureAddressCreateInfo *bda = ext;
         if (bda->opaqueCaptureAddress != 0) {
            assert(addr == 0 || bda->opaqueCaptureAddress == addr);
            addr = bda->opaqueCaptureAddress;
         }
         break;
      }

      case VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_CREATE_INFO_EXT: {
         const VkBufferDeviceAddressCreateInfoEXT *bda = ext;
         if (bda->deviceAddress != 0) {
            assert(addr == 0 || bda->deviceAddress == addr);
            addr = bda->deviceAddress;
         }
         break;
      }

      case VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT: {
         /* VK_EXT_descriptor_buffer replay: hk_GetBufferOpaqueCapture-
          * DescriptorDataEXT() recorded the buffer's VA and, for sparse-
          * resident buffers, its residency map's VA. */
         if (!(pCreateInfo->flags &
               VK_BUFFER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT))
            break;
         const VkOpaqueCaptureDescriptorDataCreateInfoEXT *info = ext;
         if (!info->opaqueCaptureDescriptorData)
            break;
         struct hk_buffer_capture capture;
         memcpy(&capture, info->opaqueCaptureDescriptorData, sizeof(capture));
         if (capture.va != 0) {
            assert(addr == 0 || capture.va == addr);
            addr = capture.va;
         }
         if (capture.sparse_map_va != 0) {
            assert(sparse_map_addr == 0 ||
                   capture.sparse_map_va == sparse_map_addr);
            sparse_map_addr = capture.sparse_map_va;
         }
         break;
      }

      default:
         break;
      }
   }

   *bda_addr_out = addr;
   *sparse_map_addr_out = sparse_map_addr;
}

VkResult
hk_bind_scratch_primary(struct hk_device *dev, struct agx_va *va,
                        unsigned offset_B, size_t size_B)
{
   uint64_t addr = va->addr + offset_B;
   uint32_t flags = DRM_ASAHI_BIND_READ | agx_fill_bind_flags(&dev->dev);

   /* The kernel refuses a fill it cannot back (ENOMEM; on M5 also its
    * hypervisor page-table budget): that is device memory exhaustion. */
   /* Map read-write scratch to the primary (bottom half) VA range */
   int ret = agx_bo_bind(&dev->dev, dev->sparse_fill, addr, size_B, 0,
                         flags | DRM_ASAHI_BIND_WRITE);
   if (ret)
      return errno == ENOMEM ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_ERROR_UNKNOWN;

   return VK_SUCCESS;
}

VkResult
hk_bind_scratch(struct hk_device *dev, struct agx_va *va, unsigned offset_B,
                size_t size_B)
{
   VkResult res = hk_bind_scratch_primary(dev, va, offset_B, size_B);
   if (res != VK_SUCCESS)
      return res;

   uint64_t addr = va->addr + offset_B;
   uint32_t flags = DRM_ASAHI_BIND_READ | agx_fill_bind_flags(&dev->dev);

   /* Map read-only scratch to the secondary (top half) VA range */
   int ret = agx_bo_bind(&dev->dev, dev->dev.zero_bo,
                         addr + dev->dev.sparse_ro_offset, size_B, 0, flags);
   if (ret)
      return errno == ENOMEM ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_ERROR_UNKNOWN;

   return VK_SUCCESS;
}

VkResult
hk_bind_unbound_sparse_buffer(struct hk_device *dev, struct agx_va *va,
                              size_t size_B)
{
   if (agx_va_needs_zero_guard(&dev->dev, va) &&
       !(va->flags & AGX_VA_EXTRA) &&
       va->size_B - dev->dev.guard_size == size_B) {
      const uint32_t fill_flags = DRM_ASAHI_BIND_READ |
                                  agx_fill_bind_flags(&dev->dev);
      const uint64_t ro_addr = agx_rw_addr_to_ro(&dev->dev, va->addr);
      struct drm_asahi_gem_bind_op ops[4];
      uint32_t count = 0;

      if (!hk_sparse_buffer_unmapped(&dev->dev)) {
         ops[count++] = (struct drm_asahi_gem_bind_op){
            .flags = fill_flags | DRM_ASAHI_BIND_WRITE,
            .handle = dev->sparse_fill->uapi_handle,
            .offset = 0,
            .range = size_B,
            .addr = va->addr,
         };
      }
      ops[count++] = (struct drm_asahi_gem_bind_op){
         .flags = fill_flags,
         .handle = dev->dev.zero_bo->uapi_handle,
         .offset = 0,
         .range = size_B,
         .addr = ro_addr,
      };
      ops[count++] = (struct drm_asahi_gem_bind_op){
         .flags = DRM_ASAHI_BIND_READ,
         .handle = dev->dev.zero_bo->uapi_handle,
         .offset = 0,
         .range = dev->dev.guard_size,
         .addr = va->addr + size_B,
      };
      ops[count++] = (struct drm_asahi_gem_bind_op){
         .flags = DRM_ASAHI_BIND_READ,
         .handle = dev->dev.zero_bo->uapi_handle,
         .offset = 0,
         .range = dev->dev.guard_size,
         .addr = ro_addr + size_B,
      };

      for (uint32_t i = 0; i < count; ++i) {
         if (agx_va_overlaps_runtime_graph_hole(dev->dev.chip, ops[i].addr,
                                                ops[i].range)) {
            errno = EINVAL;
            return VK_ERROR_UNKNOWN;
         }
      }

      int ret = dev->dev.ops.bo_bind(&dev->dev, ops, count);
      if (ret)
         return errno == ENOMEM ? VK_ERROR_OUT_OF_DEVICE_MEMORY
                                : VK_ERROR_UNKNOWN;

      va->guard_bound = true;
      va->ro_guard_bound = true;
      return VK_SUCCESS;
   }

   if (!hk_sparse_buffer_unmapped(&dev->dev))
      return hk_bind_scratch(dev, va, 0, size_B);

   int ret = agx_bo_bind(&dev->dev, dev->dev.zero_bo,
                         va->addr + dev->dev.sparse_ro_offset, size_B, 0,
                         DRM_ASAHI_BIND_READ | agx_fill_bind_flags(&dev->dev));
   if (ret)
      return errno == ENOMEM ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_ERROR_UNKNOWN;

   return VK_SUCCESS;
}

/* M5 publishes every scratch-filled sparse page through the hypervisor,
 * which allocates one page-table frame from its own heap per 32 MiB of VA and
 * never frees it. Keep each device within its advertised
 * sparseAddressSpaceSize; beyond it creation fails cleanly.
 */
VkResult
hk_reserve_sparse_scratch(struct hk_device *dev, uint64_t size_B)
{
   if (!agx_chip_g17_m5(dev->dev.chip))
      return VK_SUCCESS;

   uint64_t used = p_atomic_add_return(&dev->sparse_scratch_B, size_B);
   if (used > HK_M5_SPARSE_ADDR_SPACE_SIZE) {
      p_atomic_add(&dev->sparse_scratch_B, -(int64_t)size_B);
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "M5 sparse address space exhausted");
   }
   return VK_SUCCESS;
}

void
hk_release_sparse_scratch(struct hk_device *dev, uint64_t size_B)
{
   if (size_B)
      p_atomic_add(&dev->sparse_scratch_B, -(int64_t)size_B);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateBuffer(VkDevice device, const VkBufferCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator, VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_buffer *buffer;

   if (pCreateInfo->size > HK_MAX_BUFFER_SIZE)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   buffer =
      vk_buffer_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*buffer));
   if (!buffer)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)
      p_atomic_set(&dev->sparse_used, 1);

   if (buffer->vk.create_flags &
       VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) {
      uint64_t sparse_map_addr;
      hk_get_buffer_replay_addrs(pCreateInfo, &buffer->opaque_capture_address,
                                 &sparse_map_addr);
   }

   /* A sparse buffer has an address of its own, and so has a capture/replay
    * buffer of VK_EXT_buffer_device_address, whose memory need not replay
    * and whose address may be asked before the bind
    * (VUID-vkGetBufferDeviceAddress-bufferDeviceAddress-03324).
    * Any other buffer takes its memory's address plus the offset, which
    * replays with capture/replay memory
    * (VUID-VkBindBufferMemoryInfo-bufferDeviceAddressCaptureReplay-09200,
    * VUID-VkBindBufferMemoryInfo-buffer-09201). */
   if (buffer->vk.size > 0 &&
       ((buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) ||
        ((buffer->vk.create_flags &
          VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) &&
         dev->vk.enabled_features.bufferDeviceAddressCaptureReplayEXT))) {

      const uint32_t alignment = hk_get_buffer_va_alignment(
         hk_device_physical(dev), buffer->vk.usage, buffer->vk.create_flags);
      assert(alignment >= 16384);

      /* Only the address has the larger alignment. The zero guard page follows
       * the range, so it has to end where the memory does. */
      const uint64_t vma_size_B = align64(buffer->vk.size, AIL_PAGESIZE);

      /* A buffer with its own VA replays it for descriptor buffers too. */
      const bool desc_capture_replay =
         buffer->vk.create_flags &
         VK_BUFFER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT;
      const bool bda_capture_replay =
         desc_capture_replay ||
         (buffer->vk.create_flags &
          VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT);

      enum agx_va_flags flags = AGX_VA_SPARSE_ALIAS;
      uint64_t bda_fixed_addr = 0;
      uint64_t sparse_map_fixed_addr = 0;
      if (bda_capture_replay) {
         if (dev->dev.replay_heap_initialized)
            flags |= AGX_VA_CAPTURE_REPLAY;
         hk_get_buffer_replay_addrs(pCreateInfo, &bda_fixed_addr,
                                    &sparse_map_fixed_addr);
         if (bda_fixed_addr != 0)
            flags |= AGX_VA_FIXED;
      }

      buffer->va =
         agx_va_alloc(&dev->dev, vma_size_B, alignment, flags, bda_fixed_addr);

      if (!buffer->va) {
         vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
         /* A replay address that is already taken is the application's
          * error to handle, not an out-of-memory condition. */
         if (bda_fixed_addr != 0)
            return vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                             "Capture/replay address %#llx is in use",
                             (unsigned long long)bda_fixed_addr);
         return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "Sparse VMA allocation failed");
      }
      buffer->vk.device_address = buffer->va->addr;

      if ((buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT) &&
          p_atomic_read(&dev->sparse_alias.overflowed))
         buffer->ro_shadow_active = true;

      /* Single-VA sparse buffers on soft-fault chips leave unbound primary
       * pages unmapped (hardware zero-read / dropped-write) without eagerly
       * populating an RO shadow view through SPTM. Binding-only buffers stay
       * single-VA for life; residency buffers with dynamic host-alias tracking
       * lazily materialize their RO shadow on first fixed-function hardware
       * read (hk_buffer_ensure_ro_shadow()).
       */
      const bool skip_eager_ro_bind =
         hk_buffer_single_va_sparse(dev, buffer) ||
         (agx_sparse_map_scheme(&dev->dev) &&
          (buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) &&
          !(buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT));
      if (!skip_eager_ro_bind) {
         VkResult result = hk_reserve_sparse_scratch(dev, vma_size_B);
         if (result != VK_SUCCESS) {
            agx_va_free(&dev->dev, buffer->va, true);
            buffer->va = NULL;
            vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
            return result;
         }
         buffer->sparse_scratch_B =
            agx_chip_g17_m5(dev->dev.chip) ? vma_size_B : 0;
         result = hk_bind_unbound_sparse_buffer(dev, buffer->va, vma_size_B);
         if (result != VK_SUCCESS) {
            hk_release_sparse_scratch(dev, buffer->sparse_scratch_B);
            agx_va_free(&dev->dev, buffer->va, true);
            buffer->va = NULL;
            vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
            return result;
         }
      } else if (agx_va_bind_zero_guard(&dev->dev, buffer->va, true)) {
         int err = errno;
         agx_va_free(&dev->dev, buffer->va, true);
         buffer->va = NULL;
         vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
         return err == ENOMEM ? VK_ERROR_OUT_OF_DEVICE_MEMORY
                              : VK_ERROR_UNKNOWN;
      }

      if (agx_chip_agx3_path(dev->dev.chip) &&
          (buffer->vk.create_flags &
           VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT)) {
         const uint64_t entries = DIV_ROUND_UP(vma_size_B, AIL_PAGESIZE);

         if (entries > UINT32_MAX ||
             DIV_ROUND_UP(entries, 32) >
                (SIZE_MAX - sizeof(struct hk_sparse_buffer_map_header)) /
                   sizeof(uint32_t)) {
            hk_release_sparse_scratch(dev, buffer->sparse_scratch_B);
            agx_va_free(&dev->dev, buffer->va, true);
            buffer->va = NULL;
            vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
            return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                             "Sparse buffer residency map is too large");
         }

         const uint64_t map_size_B = align64(
            sizeof(struct hk_sparse_buffer_map_header) +
               (DIV_ROUND_UP(entries, 32) * sizeof(uint32_t)),
            AIL_PAGESIZE);

         buffer->sparse_map = agx_bo_create(
            &dev->dev, map_size_B, AIL_PAGESIZE,
            AGX_BO_WRITEBACK | AGX_BO_ZERO_ON_REUSE,
            "Vulkan sparse buffer residency map");
         if (!buffer->sparse_map || !agx_bo_map(buffer->sparse_map)) {
            agx_bo_unreference(&dev->dev, buffer->sparse_map);
            buffer->sparse_map = NULL;
            hk_release_sparse_scratch(dev, buffer->sparse_scratch_B);
            agx_va_free(&dev->dev, buffer->va, true);
            buffer->va = NULL;
            vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
            return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                             "Sparse buffer residency map allocation failed");
         }

         buffer->sparse_map_entries = entries;
         struct hk_sparse_buffer_map_header *map =
            agx_bo_map(buffer->sparse_map);
         memset(map, 0, map_size_B);
         map->resource_base = buffer->va->addr;
         map->page_count = entries;

         agx_bo_sync_for_device(buffer->sparse_map, 0, map_size_B);

         if (desc_capture_replay) {
            if (sparse_map_fixed_addr % AIL_PAGESIZE != 0) {
               agx_bo_unreference(&dev->dev, buffer->sparse_map);
               buffer->sparse_map = NULL;
               hk_release_sparse_scratch(dev, buffer->sparse_scratch_B);
               agx_va_free(&dev->dev, buffer->va, true);
               buffer->va = NULL;
               vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
               return vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                                "Misaligned sparse map capture/replay address %#llx",
                                (unsigned long long)sparse_map_fixed_addr);
            }

            enum agx_va_flags map_flags =
               sparse_map_fixed_addr ? AGX_VA_FIXED : 0;
            if (dev->dev.replay_heap_initialized)
               map_flags |= AGX_VA_CAPTURE_REPLAY;

            /* Reserve the deterministic map_size_B span rather than
             * buffer->sparse_map->size so BO-cache over-allocation cannot
             * change the VA footprint between capture and replay. */
            buffer->sparse_map_va = agx_va_alloc(
               &dev->dev, map_size_B, AIL_PAGESIZE, map_flags,
               sparse_map_fixed_addr);
            if (!buffer->sparse_map_va) {
               agx_bo_unreference(&dev->dev, buffer->sparse_map);
               buffer->sparse_map = NULL;
               hk_release_sparse_scratch(dev, buffer->sparse_scratch_B);
               agx_va_free(&dev->dev, buffer->va, true);
               buffer->va = NULL;
               vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
               if (sparse_map_fixed_addr != 0)
                  return vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                                   "Sparse map capture/replay address %#llx is in use",
                                   (unsigned long long)sparse_map_fixed_addr);
               return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                                "Sparse map capture/replay VA allocation failed");
            }

            if (agx_bo_bind(&dev->dev, buffer->sparse_map,
                            buffer->sparse_map_va->addr, map_size_B, 0,
                            DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE)) {
               agx_va_free(&dev->dev, buffer->sparse_map_va, false);
               buffer->sparse_map_va = NULL;
               agx_bo_unreference(&dev->dev, buffer->sparse_map);
               buffer->sparse_map = NULL;
               hk_release_sparse_scratch(dev, buffer->sparse_scratch_B);
               agx_va_free(&dev->dev, buffer->va, true);
               buffer->va = NULL;
               vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
               return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                                "Sparse map capture/replay bind failed");
            }
         }
      }
   }

   if (hk_buffer_in_physical_sparse_map(dev, buffer)) {
      VkResult result = hk_update_physical_sparse_map(
         dev, buffer->va->addr, align64(buffer->vk.size, AIL_PAGESIZE), true);
      if (result != VK_SUCCESS) {
         hk_update_physical_sparse_map(dev, buffer->va->addr,
            align64(buffer->vk.size, AIL_PAGESIZE), false);
         if (buffer->sparse_map_va) {
            agx_va_free(&dev->dev, buffer->sparse_map_va, true);
            buffer->sparse_map_va = NULL;
         }
         agx_bo_unreference(&dev->dev, buffer->sparse_map);
         hk_release_sparse_scratch(dev, buffer->sparse_scratch_B);
         agx_va_free(&dev->dev, buffer->va, true);
         vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
         return result;
      }
   }

   /* Bound memory is reached through this buffer's own address as well as
    * the memory's, or other resources' (hk_cdm_alias_scope()). It counts
    * before memory can be bound to it. */
   if (buffer->va) {
      if (dev->host_alias.dynamic && hk_buffer_single_va_sparse(dev, buffer)) {
         if (buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT) {
            simple_mtx_init(&buffer->ro_shadow_lock, mtx_plain);
            buffer->ro_shadow_lock_init = true;
         }
         buffer->sparse_alias_tracked = true;
         p_atomic_inc(&dev->sparse_alias.active_objects);
      } else {
         hk_device_va_alias_get(dev, (buffer->vk.create_flags &
                                      VK_BUFFER_CREATE_SPARSE_BINDING_BIT)
                                        ? HK_ALIAS_CAUSE_SPARSE
                                        : HK_ALIAS_CAUSE_CAPTURE_REPLAY);
      }
   }

   if (buffer->va) {
      hk_alias_range_add(dev, &buffer->alias_range, buffer->va->addr,
                         buffer->vk.size);
      hk_descriptor_buffer_add(dev, buffer);
   }

   if (hk_buffer_is_sparse(buffer))
      hk_sparse_buffer_register(dev, buffer);

   if (hk_device_lazy_sparse_bda(&dev->dev) &&
       (buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT)) {
      struct hk_physical_device *pdev = hk_device_physical(dev);
      if (!p_atomic_read(&pdev->sparse_bda_residency) &&
          p_atomic_cmpxchg(&pdev->sparse_bda_residency, 0, 1) == 0)
         hk_sparse_bda_residency_remember(pdev);
   }

   *pBuffer = hk_buffer_to_handle(buffer);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyBuffer(VkDevice device, VkBuffer _buffer,
                 const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_buffer, buffer, _buffer);

   if (!buffer)
      return;

   hk_device_quiesce_buffer_submissions(dev, _buffer);
   hk_alias_range_remove(dev, &buffer->alias_range);

   if (buffer->descriptor_buffer_link.next) {
      u_rwlock_wrlock(&dev->descriptor_buffers.lock);
      list_del(&buffer->descriptor_buffer_link);
      u_rwlock_wrunlock(&dev->descriptor_buffers.lock);
   }

   if (hk_buffer_is_sparse(buffer))
      hk_sparse_buffer_unregister(dev, buffer);

   if (hk_buffer_in_physical_sparse_map(dev, buffer))
      hk_update_physical_sparse_map(dev, buffer->va->addr,
         align64(buffer->vk.size, AIL_PAGESIZE), false);

   if (buffer->va) {
      agx_va_free(&dev->dev, buffer->va, true);
      if (buffer->ro_shadow_scoped) {
         if (buffer->ro_shadow_writable)
            hk_device_ro_shadow_writable_put(dev);
         hk_device_ro_shadow_put(dev);
      }
      if (buffer->sparse_alias_tracked) {
         hk_sparse_va_table_fini(dev, &buffer->sparse_va_table);
         p_atomic_dec(&dev->sparse_alias.active_objects);
      } else {
         assert(!buffer->ro_shadow_scoped);
         hk_device_va_alias_put(dev);
      }
   }
   if (buffer->ro_shadow_lock_init) {
      simple_mtx_destroy(&buffer->ro_shadow_lock);
      buffer->ro_shadow_lock_init = false;
   }
   hk_release_sparse_scratch(dev, buffer->sparse_scratch_B);

   if (buffer->sparse_map_va) {
      agx_va_free(&dev->dev, buffer->sparse_map_va, true);
      buffer->sparse_map_va = NULL;
   }
   agx_bo_unreference(&dev->dev, buffer->sparse_map);

   if (unlikely(buffer->cover_reject))
      hk_frame_anatomy_forget_buffer(dev, buffer);
   hk_sparse_alias_unbind_direct(dev, &buffer->sparse_direct_bind);
   hk_sync_note_buffer_destroy(dev, buffer);
   hk_device_memory_note_buffer_destroy(dev, buffer);

   vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDeviceBufferMemoryRequirements(
   VkDevice device, const VkDeviceBufferMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   struct hk_physical_device *pdev = hk_device_physical(dev);

   VkBufferUsageFlags2KHR usage = pInfo->pCreateInfo->usage;
   const VkBufferUsageFlags2CreateInfoKHR *usage2 = vk_find_struct_const(
      pInfo->pCreateInfo->pNext, BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR);
   if (usage2)
      usage = usage2->usage;

   const uint32_t alignment =
      hk_get_buffer_alignment(pdev, usage, pInfo->pCreateInfo->flags);

   uint32_t memory_types = BITFIELD_MASK(pdev->mem_type_count);
   if (usage & (VK_BUFFER_USAGE_2_VIDEO_ENCODE_DST_BIT_KHR |
                VK_BUFFER_USAGE_2_VIDEO_DECODE_SRC_BIT_KHR)) {
      memory_types = 0;
      for (unsigned i = 0; i < pdev->mem_type_count; i++) {
         if (pdev->mem_types[i].propertyFlags &
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            memory_types |= BITFIELD_BIT(i);
      }
   }

   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements){
      .size = align64(pInfo->pCreateInfo->size, alignment),
      .alignment = alignment,
      .memoryTypeBits = memory_types,
   };

   vk_foreach_struct(sType, ext, pMemoryRequirements->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *dedicated = ext;
         dedicated->prefersDedicatedAllocation = false;
         dedicated->requiresDedicatedAllocation = false;
         break;
      }
      default:
         vk_debug_ignored_stype(sType);
         break;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_GetPhysicalDeviceExternalBufferProperties(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceExternalBufferInfo *pExternalBufferInfo,
   VkExternalBufferProperties *pExternalBufferProperties)
{
   /* The Vulkan 1.3.256 spec says:
    *
    *    VUID-VkPhysicalDeviceExternalBufferInfo-handleType-parameter
    *
    *    "handleType must be a valid VkExternalMemoryHandleTypeFlagBits value"
    *
    * This differs from VkPhysicalDeviceExternalImageFormatInfo, which
    * surprisingly permits handleType == 0.
    */
   assert(pExternalBufferInfo->handleType != 0);

   /* All of the current flags are for sparse which we don't support yet.
    * Even when we do support it, doing sparse on external memory sounds
    * sketchy.  Also, just disallowing flags is the safe option.
    */
   if (pExternalBufferInfo->flags)
      goto unsupported;

   switch (pExternalBufferInfo->handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT:
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
      pExternalBufferProperties->externalMemoryProperties =
         hk_dma_buf_mem_props;
      return;
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT: {
      VK_FROM_HANDLE(hk_physical_device, pdev, physicalDevice);
      if (!pdev->vk.supported_extensions.EXT_external_memory_host)
         goto unsupported;
      pExternalBufferProperties->externalMemoryProperties =
         hk_host_ptr_mem_props;
      return;
   }
   default:
      goto unsupported;
   }

unsupported:
   /* From the Vulkan 1.3.256 spec:
    *
    *    compatibleHandleTypes must include at least handleType.
    */
   pExternalBufferProperties->externalMemoryProperties =
      (VkExternalMemoryProperties){
         .compatibleHandleTypes = pExternalBufferInfo->handleType,
      };
}

/* Register private direct bindings even before the first draw input. A
 * writable descriptor may be obtained by address before an alias is bound.
 * Keep device-private descriptor targets distinguishable from unknown VAs. */
static const char *
hk_cover_note_buffer_bind(struct hk_device *dev, struct hk_buffer *buffer,
                          struct hk_device_memory *mem, uint64_t offset)
{
   if (!dev->dev.ops.bo_mmap_independent) {
      hk_cover_note_write(mem, HK_COVER_WRITE_BIND);
      return "no_independent_map";
   }
   if (!mem->bo || !mem->bo->va || !mem->vk.size ||
       mem->vk.size > mem->bo->size || offset > mem->vk.size ||
       buffer->vk.size > mem->vk.size - offset ||
       hk_device_memory_addr(mem) > UINT64_MAX - mem->vk.size) {
      hk_cover_note_write(mem, HK_COVER_WRITE_BIND);
      return "allocation_bounds";
   }
   if (buffer->va) {
      hk_cover_note_write(mem, HK_COVER_WRITE_BIND);
      return buffer->vk.create_flags ? "create_flags" : "untracked_binding";
   }

   const struct hk_physical_device *pdev = hk_device_physical(dev);
   const char *reject = NULL;
   if (!buffer->va_bind_tracked || buffer->vk.create_flags)
      reject = buffer->vk.create_flags ? "create_flags" : "untracked_binding";
   else if (!pdev || mem->vk.memory_type_index >= pdev->mem_type_count)
      reject = "memory_type";
   else
      reject = hk_cover_memory_reject(
         mem, pdev->mem_types[mem->vk.memory_type_index].propertyFlags);
   const VkBufferUsageFlags2 usage = buffer->vk.usage;
   const VkBufferUsageFlags2 allowed =
      VK_BUFFER_USAGE_2_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_2_INDEX_BUFFER_BIT |
      VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_2_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
      VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT |
      VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT |
      VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT |
      VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_2_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
      VK_BUFFER_USAGE_2_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT |
      VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
      VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
      VK_BUFFER_USAGE_2_SHADER_BINDING_TABLE_BIT_KHR |
      VK_BUFFER_USAGE_2_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
      VK_BUFFER_USAGE_2_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
      VK_BUFFER_USAGE_2_PUSH_DESCRIPTORS_DESCRIPTOR_BUFFER_BIT_EXT;

   if (reject)
      hk_cover_note_write(mem, HK_COVER_WRITE_BIND);
   else if (!usage || (usage & ~allowed))
      hk_cover_note_range(mem, offset, buffer->vk.size, HK_COVER_WRITE_USAGE);
   /* All commands that write an acceleration structure set
    * cover_physical_writes, which only counts for memory with cover_bda. */
   if (usage & (VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR))
      p_atomic_set(&mem->cover_bda, true);

   simple_mtx_lock(&dev->image_va_binds_lock);
   if (!mem->cover_size) {
      mem->cover_size = mem->vk.size;
      mem->cover_reject = reject;
      mem->cover_private = !reject && (mem->bo->flags & AGX_BO_GPU_CACHED);
      rb_tree_insert(&dev->cover_inputs, &mem->cover_node, hk_cover_input_order);
   }
   simple_mtx_unlock(&dev->image_va_binds_lock);
   return reject;
}

static void
hk_unbind_buffer_memory_on_error(struct hk_device *dev,
                                 struct hk_buffer *buffer, bool unbind_rw,
                                 bool unbind_ro)
{
   if (buffer->va) {
      const size_t size = align64(buffer->vk.size, AIL_PAGESIZE);
      if (unbind_ro) {
         agx_bo_bind(&dev->dev, NULL,
                     buffer->vk.device_address + dev->dev.sparse_ro_offset,
                     size, 0, DRM_ASAHI_BIND_UNBIND);
      }
      if (unbind_rw) {
         agx_bo_bind(&dev->dev, NULL, buffer->vk.device_address, size, 0,
                     DRM_ASAHI_BIND_UNBIND);
      }
   } else {
      buffer->vk.device_address = 0;
      buffer->bound_mem = NULL;
      buffer->bound_offset = 0;
      buffer->gpu_cached = false;
      buffer->storage_backing_handle = 0;
      buffer->storage_backing_offset = 0;
      buffer->qcopy_dst_mem = NULL;
      buffer->odd_u16_tail_zero = false;
   }

   buffer->alias_fd = false;
   buffer->alias_fd_mem = NULL;
   buffer->qcopy_dst_mem_safe = false;
   if (unlikely(buffer->cover_reject))
      hk_frame_anatomy_forget_buffer(dev, buffer);
   hk_sparse_alias_unbind_direct(dev, &buffer->sparse_direct_bind);
   hk_sync_note_buffer_destroy(dev, buffer);
   hk_device_memory_note_buffer_destroy(dev, buffer);
}

static VkResult
hk_bind_buffer_memory(struct hk_device *dev, const VkBindBufferMemoryInfo *info)
{
   VK_FROM_HANDLE(hk_device_memory, mem, info->memory);
   VK_FROM_HANDLE(hk_buffer, buffer, info->buffer);

   if (mem) {
      /* Record exact direct page range before publishing has_buffer_binding
       * so concurrent sparse binds see sparse_direct_ever_tracked first and
       * never fall back to whole-BO direct aliasing. */
      if (!buffer->va) {
         hk_sparse_alias_bind_direct(dev, &buffer->sparse_direct_bind, mem,
                                     info->memoryOffset, buffer->vk.size);
      }
      hk_sync_note_buffer_bind(dev, mem, buffer->vk.usage);
      hk_sync_note_buffer_va_bind(dev, buffer, mem, info->memoryOffset);
      hk_device_memory_note_buffer_bind_range(
         dev, mem, buffer, info->memoryOffset,
         buffer->va ? 0 : buffer->vk.size);

      const uint64_t offset = info->memoryOffset;
      const char *reject = hk_cover_note_buffer_bind(dev, buffer, mem, offset);
      if (unlikely(reject && dev->frame_anatomy)) {
         uint64_t addr = buffer->va ? hk_buffer_address_ro(buffer, 0)
                                    : hk_device_memory_addr(mem) + offset;
         hk_frame_anatomy_reject_buffer(dev, buffer, mem, addr, reject);
      }

      if (mem->alias_fd) {
         buffer->alias_fd = true;
         buffer->alias_fd_mem = mem;
         const VkBufferUsageFlags2KHR promote_usage =
            VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_2_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
            VK_BUFFER_USAGE_2_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
            VK_BUFFER_USAGE_2_PUSH_DESCRIPTORS_DESCRIPTOR_BUFFER_BIT_EXT |
            VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
            VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_2_SHADER_BINDING_TABLE_BIT_KHR;
         const VkBufferCreateFlags promote_flags =
            VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT |
            VK_BUFFER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT |
            VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
            VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
            VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
         if (buffer->va || (buffer->vk.usage & promote_usage) ||
             (buffer->vk.create_flags & promote_flags))
            hk_device_memory_promote_alias_fd(dev, mem);
      }

      if (dev->host_qcopy_enabled) {
         const bool disallowed_qcopy =
            buffer->va != NULL || buffer->vk.create_flags != 0 ||
            !buffer->va_bind_tracked ||
            (buffer->vk.usage & ~HK_QCOPY_ALLOWED_USAGE) != 0;
         if (disallowed_qcopy &&
             !p_atomic_xchg(&mem->has_qcopy_disallowed_usage, true)) {
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            if (p_atomic_read(&mem->has_qcopy_dst_binding)) {
               p_atomic_inc(&dev->qcopy_alias_gen);
               if (unlikely(p_atomic_read(&dev->host_qcopy_inflight) > 0))
                  hk_device_wait_host_qcopy_dst_bo(dev, mem->bo);
            }
         }
         if (buffer->vk.usage & ~VK_BUFFER_USAGE_TRANSFER_DST_BIT) {
            const bool had_qcopy =
               p_atomic_read(&mem->has_qcopy_dst_binding);
            const bool newly_gpu_readable =
               !p_atomic_xchg(&mem->has_gpu_readable_binding, true);
            if (newly_gpu_readable) {
               __atomic_thread_fence(__ATOMIC_SEQ_CST);
               if (had_qcopy || p_atomic_read(&mem->has_qcopy_dst_binding)) {
                  p_atomic_inc(&dev->qcopy_alias_gen);
                  if (unlikely(p_atomic_read(&dev->host_qcopy_inflight) > 0))
                     hk_device_wait_host_qcopy_dst_bo(dev, mem->bo);
               }
            }
         } else {
            /* If mem already has a GPU-readable buffer or image binding,
             * this TRANSFER_DST-only buffer is not pure-safe (though it
             * remains eligible through the multi-usage path if mem is not
             * demoted). Otherwise publish has_qcopy_dst_binding before
             * re-checking (Dekker pair with the GPU-readable/image bind
             * paths). */
            if (p_atomic_read(&mem->has_gpu_readable_binding) ||
                p_atomic_read(&mem->has_image_binding)) {
               buffer->qcopy_dst_mem_safe = false;
            } else {
               if (!p_atomic_read(&mem->has_qcopy_dst_binding)) {
                  p_atomic_set(&mem->has_qcopy_dst_binding, true);
                  __atomic_thread_fence(__ATOMIC_SEQ_CST);
               }
               const bool aliased =
                  p_atomic_read(&mem->has_gpu_readable_binding) ||
                  p_atomic_read(&mem->has_image_binding);
               buffer->qcopy_dst_mem_safe = !aliased;
            }
         }
      }
   }

   /* A shader can write the memory through the buffer, whatever its
    * usage says (struct hk_memory_shader_reach). Only tracked on devices
    * where zclear load elision is enabled. */
   if (mem) {
      if (hk_zclear_device_enabled(dev)) {
         hk_device_memory_note_binding(
            mem, info->memoryOffset, info->memoryOffset + buffer->vk.size,
            buffer->va != NULL);
      }
   }

   if (buffer->va) {
      /* The VA allocation includes an overread guard, not backed by this
       * buffer's memory. Mapping it too can exceed the BO when a captured
       * BDA buffer occupies the last suballocation (Firefox/Zink). */
      size_t size = align64(buffer->vk.size, 16384);

      const uint32_t cache_flags =
         agx_aurora_bind_cache_flags(&dev->dev, mem->bo);

      /* Lower mapping: read-write */
      int ret = agx_bo_bind(&dev->dev, mem->bo, buffer->vk.device_address,
                            size, info->memoryOffset,
                            DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE |
                               cache_flags);
      if (ret) {
         hk_unbind_buffer_memory_on_error(dev, buffer, false, false);
         return VK_ERROR_UNKNOWN;
      }

      /* Upper mapping: read-only */
      ret =
         agx_bo_bind(&dev->dev, mem->bo,
                     buffer->vk.device_address + dev->dev.sparse_ro_offset,
                     size, info->memoryOffset,
                     DRM_ASAHI_BIND_READ | cache_flags);
      if (ret) {
         hk_unbind_buffer_memory_on_error(dev, buffer, true, false);
         return VK_ERROR_UNKNOWN;
      }
   } else {
      assert(buffer->vk.device_address == 0);
      buffer->bound_mem = mem;
      buffer->bound_offset = info->memoryOffset;
      buffer->vk.device_address =
         hk_device_memory_addr(mem) + info->memoryOffset;
      buffer->gpu_cached =
         dev->dev.aurora_v2 != NULL && mem->bo != NULL &&
         agx_aurora_cache_mapping(mem->bo->flags);
      if (!(mem->bo->flags &
            (AGX_BO_SHARED | AGX_BO_SHAREABLE | AGX_BO_HOST_PTR))) {
         buffer->storage_backing_handle = mem->bo->handle;
         buffer->storage_backing_offset = info->memoryOffset;
         if (dev->host_qcopy_enabled) {
            const struct hk_physical_device *pdev_bind =
               hk_device_physical(dev);
            const VkMemoryPropertyFlags prop_flags =
               mem->vk.memory_type_index < pdev_bind->mem_type_count
                  ? pdev_bind->mem_types[mem->vk.memory_type_index]
                       .propertyFlags
                  : 0;
            const VkMemoryPropertyFlags host_coherent =
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            const bool capture_replay =
               (mem->vk.alloc_flags &
                VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) != 0;
            if (!capture_replay && !(mem->bo->flags & AGX_BO_READONLY) &&
                (prop_flags & host_coherent) == host_coherent) {
               buffer->qcopy_dst_mem = mem;
            }
         }

         if ((buffer->vk.usage & VK_BUFFER_USAGE_2_INDEX_BUFFER_BIT_KHR) &&
             (buffer->vk.size & 3) == 2 &&
             info->memoryOffset == 0 &&
             mem->dedicated_buffer == hk_buffer_to_handle(buffer) &&
             !(mem->bo->flags & AGX_BO_READONLY) &&
             !(mem->vk.alloc_flags &
               (VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
                VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) &&
             mem->bo->size >= buffer->vk.size + 2) {
            const struct hk_physical_device *pdev_bind =
               hk_device_physical(dev);
            const VkMemoryPropertyFlags prop_flags =
               mem->vk.memory_type_index < pdev_bind->mem_type_count
                  ? pdev_bind->mem_types[mem->vk.memory_type_index]
                       .propertyFlags
                  : 0;
            if (!(prop_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
               if (mem->vk.alloc_flags &
                   VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT) {
                  buffer->odd_u16_tail_zero = true;
               } else if (!(mem->bo->flags & AGX_BO_GPU_CACHED)) {
                  uint8_t *map = hk_device_memory_copy_map(mem);
                  if (map) {
                     uint16_t zero = 0;
                     memcpy(map + buffer->vk.size, &zero, sizeof(zero));
                     if (agx_bo_sync_for_device(mem->bo, buffer->vk.size,
                                                sizeof(zero)) == 0)
                        buffer->odd_u16_tail_zero = true;
                  }
               }
            }
         }
      }
   }

   if (dev->g17p_native_as &&
       (buffer->vk.usage & VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR) &&
       !hk_gen1_publish_buffer_as_addresses(dev, &buffer->vk)) {
      hk_unbind_buffer_memory_on_error(dev, buffer, true, true);
      /* No address space below an acceleration structure in this buffer
       * for its traversal base. */
      return vk_errorf(
         dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
         "no traversal base for an acceleration structure in this buffer");
   }
   if (dev->m5_native_as)
      hk_m5_as_buffer_bound(dev, &buffer->vk);
   hk_descriptor_buffer_add(dev, buffer);

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_BindBufferMemory2(VkDevice device, uint32_t bindInfoCount,
                     const VkBindBufferMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VkResult first_error_or_success = VK_SUCCESS;

   /* VK_KHR_maintenance6: attempt every bind, also after one has failed. */
   for (uint32_t i = 0; i < bindInfoCount; ++i) {
      const VkResult result = hk_bind_buffer_memory(dev, &pBindInfos[i]);

      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status != NULL && status->pResult != NULL)
         *status->pResult = result;

      if (first_error_or_success == VK_SUCCESS)
         first_error_or_success = result;
   }

   return first_error_or_success;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_GetBufferOpaqueCaptureDescriptorDataEXT(
   VkDevice device, const VkBufferCaptureDescriptorDataInfoEXT *pInfo,
   void *pData)
{
   VK_FROM_HANDLE(hk_buffer, buffer, pInfo->buffer);

   /* A buffer bound to memory takes the memory's (replayed) address; only a
    * VA of its own (and, for sparse-resident buffers, its residency map's VA)
    * needs replaying. */
   const struct hk_buffer_capture capture = {
      .va = buffer->va ? buffer->va->addr : 0,
      .sparse_map_va =
         buffer->sparse_map_va ? buffer->sparse_map_va->addr : 0,
   };
   memcpy(pData, &capture, sizeof(capture));
   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
hk_GetBufferDeviceAddress(VkDevice device,
                          const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_buffer, buffer, pInfo->buffer);

   if (dev->host_qcopy_enabled && buffer->qcopy_dst_mem &&
       unlikely(!p_atomic_read_relaxed(
          &buffer->qcopy_dst_mem->qcopy_bda_queried))) {
      hk_device_memory_note_qcopy_bda_queried(dev, buffer->qcopy_dst_mem);
   }
   return buffer->vk.device_address;
}

VKAPI_ATTR uint64_t VKAPI_CALL
hk_GetBufferOpaqueCaptureAddress(UNUSED VkDevice device,
                                 const VkBufferDeviceAddressInfo *pInfo)
{
   VK_FROM_HANDLE(hk_buffer, buffer, pInfo->buffer);

   /* The address asked for is the answer (vkGetBufferOpaqueCaptureAddress),
    * also before the bind, which this query does not need. A KHR
    * capture/replay buffer has no address of its own until then: 0 is no
    * specific address. */
   if (buffer->opaque_capture_address)
      return buffer->opaque_capture_address;
   if (!buffer->vk.device_address)
      return 0;

   return hk_buffer_address_rw(buffer, 0);
}

VkResult
hk_buffer_ensure_ro_shadow_locked(struct hk_device *dev,
                                  struct hk_buffer *buffer,
                                  bool *ro_shadow_began)
{
   if (ro_shadow_began)
      *ro_shadow_began = false;

   if (!buffer || !buffer->va ||
       !(buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT) ||
       __atomic_load_n(&buffer->ro_shadow_active, __ATOMIC_RELAXED))
      return VK_SUCCESS;

   const uint64_t vma_size_B = align64(buffer->vk.size, AIL_PAGESIZE);
   const uint64_t ro_addr = agx_rw_addr_to_ro(&dev->dev, buffer->va->addr);
   if (agx_va_overlaps_runtime_graph_hole(dev->dev.chip, ro_addr, vma_size_B)) {
      errno = EINVAL;
      return vk_errorf(dev, VK_ERROR_UNKNOWN,
                       "Sparse RO shadow overlaps runtime graph hole");
   }

   VkResult result = hk_reserve_sparse_scratch(dev, vma_size_B);
   if (result != VK_SUCCESS)
      return result;
   const uint64_t scratch_B = agx_chip_g17_m5(dev->dev.chip) ? vma_size_B : 0;

   struct util_dynarray ops = UTIL_DYNARRAY_INIT;
   struct util_dynarray refs = UTIL_DYNARRAY_INIT;
   struct drm_asahi_gem_bind_op *zero_op =
      util_dynarray_grow_bytes(&ops, 1, sizeof(*zero_op));
   if (!zero_op) {
      util_dynarray_fini(&ops);
      util_dynarray_fini(&refs);
      hk_release_sparse_scratch(dev, scratch_B);
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Sparse RO shadow op allocation failed");
   }
   *zero_op = (struct drm_asahi_gem_bind_op){
      .handle = dev->dev.zero_bo->uapi_handle,
      .flags = DRM_ASAHI_BIND_READ | agx_fill_bind_flags(&dev->dev),
      .addr = ro_addr,
      .offset = 0,
      .range = vma_size_B,
   };

   if (!hk_sparse_alias_collect_ro_binds(dev, buffer, ro_addr, vma_size_B,
                                         &ops, &refs)) {
      util_dynarray_foreach(&refs, struct agx_bo *, bo_ptr)
         agx_bo_unreference(&dev->dev, *bo_ptr);
      util_dynarray_fini(&ops);
      util_dynarray_fini(&refs);
      hk_release_sparse_scratch(dev, scratch_B);
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "Sparse RO shadow replay collection failed");
   }

   const unsigned op_count =
      util_dynarray_num_elements(&ops, struct drm_asahi_gem_bind_op);
   int ret = dev->dev.ops.bo_bind(&dev->dev, ops.data, op_count);
   const int err = ret ? (errno ? errno : EIO) : 0;

   util_dynarray_foreach(&refs, struct agx_bo *, bo_ptr)
      agx_bo_unreference(&dev->dev, *bo_ptr);
   util_dynarray_fini(&ops);
   util_dynarray_fini(&refs);

   if (ret == AGX_BO_BIND_PARTIAL) {
      hk_release_sparse_scratch(dev, scratch_B);
      return vk_device_set_lost(&dev->vk,
                                "Partial sparse RO shadow VM_BIND: %m");
   } else if (ret) {
      hk_release_sparse_scratch(dev, scratch_B);
      return vk_errorf(
         dev, err == ENOMEM ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_ERROR_UNKNOWN,
         "Sparse RO shadow VM_BIND failed: %s", strerror(err));
   }

   buffer->sparse_scratch_B = scratch_B;
   const bool scoped = dev->host_alias.dynamic &&
                       buffer->sparse_alias_tracked &&
                       hk_sparse_buffer_unmapped(&dev->dev) &&
                       !p_atomic_read(&dev->sparse_alias.overflowed);
   if (scoped) {
      /* Scope the lazy RO shadow strictly to fixed-function VDM readers
       * (index / indirect args) and keep per-page sparse VA-alias tracking
       * active so dev->alias_live stays 0 until a real multi-VA binding
       * occurs. Publish ro_shadow_scoped before ro_shadow_active so
       * concurrent shader/descriptor readers stay on the primary VA.
       * Buffers limited to read-only / TRANSFER_DST usages already self-flush
       * every transfer write via has_unflushed_sparse_xfer_dst and do not
       * raise ro_shadow_writable_live or patch unrelated command buffers. */
      const bool writable =
         hk_buffer_ro_shadow_requires_write_tracking(dev, buffer);
      __atomic_store_n(&buffer->ro_shadow_scoped, true, __ATOMIC_RELEASE);
      hk_device_ro_shadow_add(dev);
      if (writable) {
         buffer->ro_shadow_writable = true;
         if (hk_device_ro_shadow_writable_add(dev) && ro_shadow_began)
            *ro_shadow_began = true;
      }
      __atomic_store_n(&buffer->ro_shadow_active, true, __ATOMIC_RELEASE);
   } else {
      /* Raise HK_ALIAS_CAUSE_SPARSE before tearing down per-page tracking so
       * alias_live never transiently drops to 0 while the new RO shadow is
       * live. */
      hk_device_va_alias_get(dev, HK_ALIAS_CAUSE_SPARSE);
      __atomic_store_n(&buffer->ro_shadow_active, true, __ATOMIC_RELEASE);

      if (buffer->sparse_alias_tracked) {
         hk_sparse_va_table_fini(dev, &buffer->sparse_va_table);
         p_atomic_dec(&dev->sparse_alias.active_objects);
         buffer->sparse_alias_tracked = false;
      }
   }

   return VK_SUCCESS;
}

VkResult
hk_buffer_ensure_ro_shadow(struct hk_device *dev, struct hk_buffer *buffer)
{
   if (!buffer || !buffer->va || !buffer->ro_shadow_lock_init ||
       __atomic_load_n(&buffer->ro_shadow_active, __ATOMIC_ACQUIRE))
      return VK_SUCCESS;

   bool ro_shadow_began = false;
   simple_mtx_lock(&buffer->ro_shadow_lock);
   VkResult result =
      hk_buffer_ensure_ro_shadow_locked(dev, buffer, &ro_shadow_began);
   simple_mtx_unlock(&buffer->ro_shadow_lock);
   if (ro_shadow_began)
      hk_device_ro_shadow_began(dev);
   return result;
}

uint64_t
hk_buffer_address_sparse_ro(const struct hk_buffer *buffer, uint64_t offset)
{
   struct hk_device *dev = (struct hk_device *)buffer->vk.base.device;

   /* Single-VA sparse buffers and scoped-RO-shadow buffers keep shader,
    * descriptor, VBO, and meta reads on the primary VA (soft-fault zero-reads
    * on unbound pages). */
   assert(buffer->va != NULL);
   if (hk_buffer_primary_ro_sparse(dev, buffer))
      return vk_buffer_address(&buffer->vk, offset);
   return agx_rw_addr_to_ro(&dev->dev, vk_buffer_address(&buffer->vk, offset));
}

uint64_t
hk_buffer_address_sparse_vdm_ro(const struct hk_buffer *buffer, uint64_t offset)
{
   struct hk_device *dev = (struct hk_device *)buffer->vk.base.device;

   /* Fixed-function VDM hardware (index / indirect buffers) reads through the
    * zero-page RO shadow once materialized; binding-only single-VA buffers
    * stay on the primary VA. */
   assert(buffer->va != NULL);
   if (hk_buffer_single_va_sparse(dev, buffer))
      return vk_buffer_address(&buffer->vk, offset);
   return agx_rw_addr_to_ro(&dev->dev, vk_buffer_address(&buffer->vk, offset));
}
