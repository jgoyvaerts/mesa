/*
 * Copyright 2027 Aurora Silicon Contributors
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include "hk_buffer.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_entrypoints.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "vk_acceleration_structure.h"
#include "vk_alloc.h"

#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

#define MIB (UINT64_C(1024) * 1024)

struct bind_record {
   struct agx_bo *bo;
   uint64_t address;
   size_t size;
   uint32_t flags;
};

static struct bind_record bind_records[16];
static unsigned bind_record_count;
static uint64_t bind_fail_addr;
static bool bo_fails;
static struct agx_bo *live_bos[16];

__typeof__(agx_bo_bind) __wrap_agx_bo_bind;

int
__wrap_agx_bo_bind(struct agx_device *dev, struct agx_bo *bo, uint64_t address,
                   size_t size, uint64_t offset, uint32_t flags)
{
   (void)dev;
   (void)offset;
   if (bind_record_count < ARRAY_SIZE(bind_records)) {
      bind_records[bind_record_count++] = (struct bind_record){
         .bo = bo,
         .address = address,
         .size = size,
         .flags = flags,
      };
   }
   return (bind_fail_addr && address == bind_fail_addr) ? -1 : 0;
}

static bool
has_unbind_record(uint64_t address, size_t size)
{
   for (unsigned i = 0; i < bind_record_count; ++i) {
      if (bind_records[i].bo == NULL &&
          bind_records[i].address == address &&
          bind_records[i].size == size &&
          bind_records[i].flags == DRM_ASAHI_BIND_UNBIND) {
         return true;
      }
   }
   return false;
}

static unsigned
count_unbind_records(void)
{
   unsigned n = 0;
   for (unsigned i = 0; i < bind_record_count; ++i) {
      if (bind_records[i].flags == DRM_ASAHI_BIND_UNBIND)
         ++n;
   }
   return n;
}

static struct agx_bo *
mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
              enum agx_bo_flags flags, struct agx_va *va)
{
   if (bo_fails) {
      if (va)
         agx_va_free(dev, va, false);
      errno = ENOMEM;
      return NULL;
   }
   struct agx_bo *bo = calloc(1, sizeof(*bo));
   assert(bo != NULL);
   unsigned handle;
   for (handle = 1; handle < ARRAY_SIZE(live_bos); ++handle) {
      if (!live_bos[handle])
         break;
   }
   assert(handle < ARRAY_SIZE(live_bos));
   live_bos[handle] = bo;
   bo->dev = dev;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->va = va ?: agx_va_alloc(dev, size, align, 0, 0);
   assert(bo->va != NULL);
   return bo;
}

static void
mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   (void)dev;
   assert(handle && handle < ARRAY_SIZE(live_bos) && live_bos[handle]);
   free(live_bos[handle]);
   live_bos[handle] = NULL;
}

static VkResult
alloc_host_mem(struct hk_device *dev, VkDeviceSize size, VkDeviceMemory *out)
{
   const VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = size,
      .memoryTypeIndex = 0,
   };
   return hk_AllocateMemory(hk_device_to_handle(dev), &ai, NULL, out);
}

static void
test_as_publish_fail_rollback_and_uaf(struct hk_device *dev)
{
   VkDeviceMemory mem = VK_NULL_HANDLE;
   assert(alloc_host_mem(dev, MIB, &mem) == VK_SUCCESS);
   struct hk_device_memory *dm = hk_device_memory_from_handle(mem);
   dm->alias_fd = true;

   struct hk_buffer *buf = calloc(1, sizeof(*buf));
   assert(buf != NULL);
   vk_object_base_init(&dev->vk, &buf->vk.base, VK_OBJECT_TYPE_BUFFER);
   buf->vk.size = AIL_PAGESIZE;
   buf->vk.usage = VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                   VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT;

   struct vk_acceleration_structure as = {
      .buffer = &buf->vk,
      .offset = 256,
      .size = 256,
   };
   const struct hk_gen1_as_slot slot = {.as = &as, .window = UINT32_MAX};
   util_dynarray_append(&dev->gen1_ases, slot);

   const VkBindBufferMemoryInfo bi = {
      .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
      .buffer = hk_buffer_to_handle(buf),
      .memory = mem,
      .memoryOffset = AIL_PAGESIZE,
   };

   dev->g17p_native_as = true;
   bo_fails = true;
   const VkResult res = hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bi);
   bo_fails = false;
   dev->g17p_native_as = false;
   util_dynarray_clear(&dev->gen1_ases);

   assert(res == VK_ERROR_OUT_OF_DEVICE_MEMORY);

   /* Freeing the memory after a failed bind must not leave a dangling
    * qcopy_dst_mem pointer for hk_GetBufferDeviceAddress() to dereference. */
   hk_FreeMemory(hk_device_to_handle(dev), mem, NULL);
   agx_bo_cache_evict_all(&dev->dev);

   const VkBufferDeviceAddressInfo bda_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = hk_buffer_to_handle(buf),
   };
   assert(hk_GetBufferDeviceAddress(hk_device_to_handle(dev), &bda_info) == 0);

   assert(buf->vk.device_address == 0);
   assert(buf->bound_mem == NULL);
   assert(buf->bound_offset == 0);
   assert(buf->qcopy_dst_mem == NULL);
   assert(!buf->qcopy_dst_mem_safe);
   assert(buf->storage_backing_handle == 0);
   assert(buf->storage_backing_offset == 0);
   assert(!buf->alias_fd);
   assert(buf->alias_fd_mem == NULL);
   assert(buf->va_bind_mem == NULL);
   assert(!buf->va_bind_tracked);
   assert(buf->linear_alias_mem == NULL);
   assert(buf->sparse_direct_bind.mem == NULL);

   /* Retrying bind on the same buffer after rollback must succeed cleanly. */
   VkDeviceMemory mem2 = VK_NULL_HANDLE;
   assert(alloc_host_mem(dev, MIB, &mem2) == VK_SUCCESS);
   const VkBindBufferMemoryInfo retry_bi = {
      .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
      .buffer = hk_buffer_to_handle(buf),
      .memory = mem2,
      .memoryOffset = 2 * AIL_PAGESIZE,
   };
   assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &retry_bi) ==
          VK_SUCCESS);
   const uint64_t expected_addr =
      hk_device_memory_addr(hk_device_memory_from_handle(mem2)) +
      2 * AIL_PAGESIZE;
   assert(hk_GetBufferDeviceAddress(hk_device_to_handle(dev), &bda_info) ==
          expected_addr);

   hk_sparse_alias_unbind_direct(dev, &buf->sparse_direct_bind);
   hk_sync_note_buffer_destroy(dev, buf);
   hk_device_memory_note_buffer_destroy(dev, buf);
   vk_object_base_finish(&buf->vk.base);
   free(buf);
   hk_FreeMemory(hk_device_to_handle(dev), mem2, NULL);
   agx_bo_cache_evict_all(&dev->dev);
}

static void
test_va_bind_failures_rollback(struct hk_device *dev)
{
   const uint64_t ro_offset = dev->dev.sparse_ro_offset;
   VkDeviceMemory mem = VK_NULL_HANDLE;
   assert(alloc_host_mem(dev, MIB, &mem) == VK_SUCCESS);
   struct hk_device_memory *dm = hk_device_memory_from_handle(mem);
   dm->alias_fd = true;

   struct agx_va va = {
      .addr = UINT64_C(0x1000000000),
      .size_B = 2 * AIL_PAGESIZE,
   };
   struct hk_buffer *buf = calloc(1, sizeof(*buf));
   assert(buf != NULL);
   vk_object_base_init(&dev->vk, &buf->vk.base, VK_OBJECT_TYPE_BUFFER);
   buf->vk.size = AIL_PAGESIZE;
   buf->vk.usage = VK_BUFFER_USAGE_2_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                   VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT;
   buf->va = &va;
   buf->vk.device_address = va.addr;

   const VkBindBufferMemoryInfo bi = {
      .sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO,
      .buffer = hk_buffer_to_handle(buf),
      .memory = mem,
      .memoryOffset = 0,
   };

   /* 1. Lower RW bind failure: no unbind emitted, tracking rolled back. */
   bind_record_count = 0;
   bind_fail_addr = va.addr;
   assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bi) ==
          VK_ERROR_UNKNOWN);
   bind_fail_addr = 0;
   assert(count_unbind_records() == 0);
   assert(buf->vk.device_address == va.addr);
   assert(!buf->alias_fd && buf->alias_fd_mem == NULL);
   assert(buf->va_bind_mem == NULL && !buf->va_bind_tracked);
   assert(buf->linear_alias_mem == NULL);

   /* 2. Upper RO bind failure: lower RW mapping must be unbound. */
   bind_record_count = 0;
   bind_fail_addr = va.addr + ro_offset;
   assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bi) ==
          VK_ERROR_UNKNOWN);
   bind_fail_addr = 0;
   assert(count_unbind_records() == 1);
   assert(has_unbind_record(va.addr, AIL_PAGESIZE));
   assert(!has_unbind_record(va.addr + ro_offset, AIL_PAGESIZE));
   assert(buf->vk.device_address == va.addr);
   assert(!buf->alias_fd && buf->alias_fd_mem == NULL);
   assert(buf->va_bind_mem == NULL && !buf->va_bind_tracked);
   assert(buf->linear_alias_mem == NULL);

   /* 3. Gen1 AS publish failure after both RW+RO bind: both must be unbound. */
   struct vk_acceleration_structure as = {
      .buffer = &buf->vk,
      .offset = 256,
      .size = 256,
   };
   const struct hk_gen1_as_slot slot = {.as = &as, .window = UINT32_MAX};
   util_dynarray_append(&dev->gen1_ases, slot);

   bind_record_count = 0;
   dev->g17p_native_as = true;
   bo_fails = true;
   assert(hk_BindBufferMemory2(hk_device_to_handle(dev), 1, &bi) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   bo_fails = false;
   dev->g17p_native_as = false;
   util_dynarray_clear(&dev->gen1_ases);

   assert(count_unbind_records() == 2);
   assert(has_unbind_record(va.addr + ro_offset, AIL_PAGESIZE));
   assert(has_unbind_record(va.addr, AIL_PAGESIZE));
   assert(buf->vk.device_address == va.addr);
   assert(!buf->alias_fd && buf->alias_fd_mem == NULL);
   assert(buf->va_bind_mem == NULL && !buf->va_bind_tracked);
   assert(buf->linear_alias_mem == NULL);

   vk_object_base_finish(&buf->vk.base);
   free(buf);
   hk_FreeMemory(hk_device_to_handle(dev), mem, NULL);
   agx_bo_cache_evict_all(&dev->dev);
}

int
main(void)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(instance && pdev && dev);

   pdev->vk.instance = &instance->vk;
   vk_object_base_init(NULL, &instance->vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance->vk.base.client_visible = true;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.physical = &pdev->vk;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   dev->dev.chip = AGX_CHIP_G17P;
   dev->dev.sparse_ro_offset = UINT64_C(0x8000000000);
   dev->host_qcopy_enabled = true;

   static struct hk_heap_usage heap_usage;
   pdev->heap_usage = &heap_usage;
   pdev->mem_type_count = 1;
   pdev->mem_types[0] = (VkMemoryType){
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      .heapIndex = 0,
   };
   pdev->mem_heaps[0].size = 8 * 1024 * MIB;
   pdev->mem_heaps[0].allocation_limit = pdev->mem_heaps[0].size;
   pdev->mem_heaps[0].capacity = pdev->mem_heaps[0].size;
   pdev->mem_heaps[0].used = &heap_usage.used[0];
   pdev->mem_heaps[0].cached = &heap_usage.cached[0];

   simple_mtx_init(&dev->host_alias.lock, mtx_plain);
   simple_mtx_init(&dev->host_alias.cmd_lock, mtx_plain);
   list_inithead(&dev->host_alias.cmd_buffers);
   u_rwlock_init(&dev->host_alias.patch_lock);
   simple_mtx_init(&dev->dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&dev->dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&dev->dev.bo_cache.lock, mtx_plain);
   list_inithead(&dev->dev.bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->dev.bo_cache.buckets); ++i)
      list_inithead(&dev->dev.bo_cache.buckets[i]);
   simple_mtx_init(&dev->dev.vma_lock, mtx_plain);
   simple_mtx_init(&dev->dev.usc_vma_lock, mtx_plain);
   simple_mtx_init(&dev->image_va_binds_lock, mtx_plain);
   simple_mtx_init(&dev->linear_alias_lock, mtx_plain);
   simple_mtx_init(&dev->gen1_as_lock, mtx_plain);
   util_dynarray_init(&dev->gen1_ases, NULL);

   util_vma_heap_init(&dev->dev.main_heap, UINT64_C(0x2000000000),
                      UINT64_C(1) << 40);
   dev->dev.ops.bo_alloc = mock_bo_alloc;
   dev->dev.ops.bo_free = mock_bo_free;

   test_as_publish_fail_rollback_and_uaf(dev);
   test_va_bind_failures_rollback(dev);

   util_dynarray_fini(&dev->gen1_ases);
   simple_mtx_destroy(&dev->gen1_as_lock);
   simple_mtx_destroy(&dev->linear_alias_lock);
   simple_mtx_destroy(&dev->image_va_binds_lock);
   util_vma_heap_finish(&dev->dev.main_heap);
   simple_mtx_destroy(&dev->dev.usc_vma_lock);
   simple_mtx_destroy(&dev->dev.vma_lock);
   simple_mtx_destroy(&dev->dev.bo_cache.lock);
   simple_mtx_destroy(&dev->dev.bo_mmap_lock);
   simple_mtx_destroy(&dev->dev.bo_map_lock);
   u_rwlock_destroy(&dev->host_alias.patch_lock);
   simple_mtx_destroy(&dev->host_alias.cmd_lock);
   simple_mtx_destroy(&dev->host_alias.lock);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   vk_object_base_finish(&instance->vk.base);
   free(dev);
   free(pdev);
   free(instance);

   puts("PASS: hk_bind_buffer_memory error-path rollback");
   return 0;
}
