/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Push descriptor layouts at maxPushDescriptors whose immutable samplers
 * convert a multi-planar format, which multiplies the stride by the plane
 * count, fit the push storage, and an update writes only within it; an
 * update whose layout does not fit is refused.
 */
#undef NDEBUG
#include "hk_buffer.h"
#include "hk_buffer_view.h"
#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "hk_sync.h"
#include "vk_ycbcr_conversion.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CANARY 0xa5

struct canaried_push_set {
   struct hk_push_descriptor_set set;
   uint8_t after[1024];
};

static struct hk_descriptor_set_layout *
create_layout(struct hk_device *dev,
              const VkDescriptorSetLayoutBinding *bindings,
              uint32_t binding_count)
{
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = binding_count,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &info, NULL,
                                       &handle) == VK_SUCCESS);
   return hk_descriptor_set_layout_from_handle(handle);
}

/* Pushes every element of the combined image sampler bindings of layout,
 * without an image, and checks that the bytes past the layout's, and past the
 * storage, keep their canary. Returns whether the update wrote the last
 * element of the last binding. */
static bool
push_all(struct hk_descriptor_set_layout *layout,
         const VkDescriptorSetLayoutBinding *bindings, uint32_t binding_count)
{
   struct canaried_push_set *push = malloc(sizeof(*push));
   assert(push);
   memset(push, CANARY, sizeof(*push));

   VkDescriptorImageInfo images[128] = {0};
   VkWriteDescriptorSet writes[8];
   uint32_t write_count = 0;
   assert(binding_count <= ARRAY_SIZE(writes));
   for (uint32_t b = 0; b < binding_count; ++b) {
      if (bindings[b].descriptorType !=
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
         continue;
      assert(bindings[b].descriptorCount <= ARRAY_SIZE(images));
      writes[write_count++] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = bindings[b].binding,
         .descriptorCount = bindings[b].descriptorCount,
         .descriptorType = bindings[b].descriptorType,
         .pImageInfo = images,
      };
   }
   const bool accepted =
      hk_push_descriptor_set_update(&push->set, layout, write_count, writes);
   assert(accepted == (layout->non_variable_descriptor_buffer_size <=
                       sizeof(push->set.data)));

   const uint32_t size = push->set.size;
   assert(size <= sizeof(push->set.data));
   for (uint32_t i = size; i < sizeof(push->set.data); ++i)
      assert(push->set.data[i] == CANARY);
   for (uint32_t i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);

   const struct hk_descriptor_set_binding_layout *last =
      &layout->binding[bindings[binding_count - 1].binding];
   const uint32_t last_offset =
      last->offset + (last->array_size - 1) * last->stride;
   bool written = false;
   for (uint32_t i = 0; size && i < last->stride; ++i)
      written |= push->set.data[last_offset + i] != CANARY;

   free(push);
   return written;
}

static void
check_chip(enum agx_chip chip, struct hk_sampler *samplers)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(pdev && dev);
   pdev->dev.chip = chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   VkSampler handles[HK_MAX_PUSH_DESCRIPTORS * 4];
   for (unsigned i = 0; i < ARRAY_SIZE(handles); ++i)
      handles[i] = hk_sampler_to_handle(&samplers[i % 2]);

   /* maxPushDescriptors combined image samplers whose immutable samplers
    * convert a three-plane format, and the same after a storage buffer and a
    * storage image, whose alignment pads the samplers' binding. */
   const VkDescriptorSetLayoutBinding full[] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, HK_MAX_PUSH_DESCRIPTORS,
       VK_SHADER_STAGE_FRAGMENT_BIT, handles},
   };
   const VkDescriptorSetLayoutBinding mixed[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL, NULL},
      {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       HK_MAX_PUSH_DESCRIPTORS - 2, VK_SHADER_STAGE_FRAGMENT_BIT, handles},
   };
   struct {
      const VkDescriptorSetLayoutBinding *bindings;
      uint32_t count;
   } cases[] = {{full, ARRAY_SIZE(full)}, {mixed, ARRAY_SIZE(mixed)}};

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      struct hk_descriptor_set_layout *layout =
         create_layout(dev, cases[c].bindings, cases[c].count);
      const struct hk_descriptor_set_binding_layout *samplers_binding =
         &layout->binding[cases[c].count - 1];
      const uint32_t native =
         hk_sampled_image_descriptor_layout(layout->descriptor_generation)
            .stride;
      assert(samplers_binding->stride == HK_MAX_PLANES * native);
      assert(layout->non_variable_descriptor_buffer_size <=
             HK_PUSH_DESCRIPTOR_SET_SIZE);
      assert(push_all(layout, cases[c].bindings, cases[c].count));
      vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   }

   /* A push layout beyond maxPushDescriptors that does not fit is left empty
    * rather than written past the storage. */
   const VkDescriptorSetLayoutBinding over[] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ARRAY_SIZE(handles),
       VK_SHADER_STAGE_FRAGMENT_BIT, handles},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(dev, over, ARRAY_SIZE(over));
   assert(layout->non_variable_descriptor_buffer_size >
          HK_PUSH_DESCRIPTOR_SET_SIZE);
   assert(!push_all(layout, over, ARRAY_SIZE(over)));
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);

   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   free(dev);
   free(pdev);
}

static unsigned mock_bo_alloc_calls;
static size_t mock_bo_alloc_last_size;

static struct agx_bo *
mock_bo_alloc_fail(struct agx_device *dev, size_t size, size_t align,
                   enum agx_bo_flags flags, struct agx_va *va)
{
   mock_bo_alloc_calls++;
   mock_bo_alloc_last_size = size;
   if (va)
      agx_va_free(dev, va, false);
   return NULL;
}

static void
check_push_inline_uniform_and_empty_writes(enum agx_chip chip)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(pdev && dev);
   pdev->dev.chip = chip;
   dev->dev.chip = chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 32, VK_SHADER_STAGE_ALL,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_ALL,
       NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(dev, bindings, ARRAY_SIZE(bindings));
   const uint32_t inline_off = layout->binding[0].offset;

   struct canaried_push_set *push = malloc(sizeof(*push));
   assert(push);
   memset(push, CANARY, sizeof(*push));

   uint8_t payload[32];
   for (unsigned i = 0; i < sizeof(payload); ++i)
      payload[i] = (uint8_t)(0x10 + i);

   const VkWriteDescriptorSetInlineUniformBlock inline_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK,
      .dataSize = sizeof(payload),
      .pData = payload,
   };
   const VkWriteDescriptorSet write_full = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .pNext = &inline_write,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = sizeof(payload),
      .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
   };
   assert(hk_push_descriptor_set_update(&push->set, layout, 1, &write_full));
   assert(memcmp(push->set.data + inline_off, payload, sizeof(payload)) == 0);
   assert(push->set.data_dirty);

   /* Re-pushing identical inline uniform bytes keeps data_dirty clear. */
   push->set.data_dirty = false;
   assert(hk_push_descriptor_set_update(&push->set, layout, 1, &write_full));
   assert(!push->set.data_dirty);

   /* Partial inline uniform write at a non-zero byte offset updates only the
    * addressed slice and marks data_dirty. */
   const uint8_t patch[8] = {0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba, 0xbe};
   const VkWriteDescriptorSetInlineUniformBlock inline_patch = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK,
      .dataSize = sizeof(patch),
      .pData = patch,
   };
   const VkWriteDescriptorSet write_patch = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .pNext = &inline_patch,
      .dstBinding = 0,
      .dstArrayElement = 8,
      .descriptorCount = sizeof(patch),
      .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
   };
   assert(hk_push_descriptor_set_update(&push->set, layout, 1, &write_patch));
   assert(push->set.data_dirty);
   assert(memcmp(push->set.data + inline_off, payload, 8) == 0);
   assert(memcmp(push->set.data + inline_off + 8, patch, sizeof(patch)) == 0);
   assert(memcmp(push->set.data + inline_off + 16, payload + 16, 16) == 0);

   /* Zero-count writes with NULL pNext must be ignored without dereferencing
    * pNext or dirtying the push set. */
   push->set.data_dirty = false;
   const VkWriteDescriptorSet empty_writes[] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorCount = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 1,
         .descriptorCount = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      },
   };
   assert(hk_push_descriptor_set_update(&push->set, layout,
                                        ARRAY_SIZE(empty_writes),
                                        empty_writes));
   assert(!push->set.data_dirty);

   for (uint32_t i = push->set.size; i < sizeof(push->set.data); ++i)
      assert(push->set.data[i] == CANARY);
   for (uint32_t i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);

   free(push);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   free(dev);
   free(pdev);
}

static void
check_desc_offset_wraparound(enum agx_chip chip)
{
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(pdev && dev);
   pdev->dev.chip = chip;
   dev->dev.chip = chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(dev, bindings, ARRAY_SIZE(bindings));
   const uint32_t stride = layout->binding[0].stride;
   assert(stride == sizeof(struct hk_storage_buffer_address));
   assert((UINT64_C(1) << 32) % stride == 0);

   struct hk_buffer buf0 = {0}, buf_oob = {0};
   vk_object_base_init(&dev->vk, &buf0.vk.base, VK_OBJECT_TYPE_BUFFER);
   buf0.vk.device_address = UINT64_C(0x10000000);
   buf0.vk.size = 256;
   vk_object_base_init(&dev->vk, &buf_oob.vk.base, VK_OBJECT_TYPE_BUFFER);
   buf_oob.vk.device_address = UINT64_C(0x20000000);
   buf_oob.vk.size = 512;

   struct canaried_push_set *push = malloc(sizeof(*push));
   assert(push);
   memset(push, CANARY, sizeof(*push));

   const VkDescriptorBufferInfo info0 = {
      .buffer = hk_buffer_to_handle(&buf0),
      .offset = 0,
      .range = 256,
   };
   const VkWriteDescriptorSet w0 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &info0,
   };
   assert(hk_push_descriptor_set_update(&push->set, layout, 1, &w0));
   uint8_t saved[sizeof(struct hk_storage_buffer_address)];
   memcpy(saved, push->set.data + layout->binding[0].offset, sizeof(saved));

   /* An element index whose 32-bit product with stride wraps to 0 must be
    * rejected instead of overwriting element 0. */
   const uint32_t wrap_elem = (uint32_t)((UINT64_C(1) << 32) / stride);
   const VkDescriptorBufferInfo info_oob = {
      .buffer = hk_buffer_to_handle(&buf_oob),
      .offset = 0,
      .range = 512,
   };
   const VkWriteDescriptorSet w_oob = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = wrap_elem,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &info_oob,
   };
   assert(hk_push_descriptor_set_update(&push->set, layout, 1, &w_oob));
   assert(memcmp(push->set.data + layout->binding[0].offset, saved,
                 sizeof(saved)) == 0);

   free(push);
   vk_object_base_finish(&buf_oob.vk.base);
   vk_object_base_finish(&buf0.vk.base);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   free(dev);
   free(pdev);
}

static void
check_pool_and_variable_set_size_overflow(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(instance && pdev && dev);
   vk_object_base_init(NULL, &instance->vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance->vk.base.client_visible = true;
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&instance->vk.debug_utils.callbacks);
   mtx_init(&instance->vk.debug_report.callbacks_mutex, mtx_plain);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   dev->dev.chip = chip;
   simple_mtx_init(&dev->dev.bo_cache.lock, mtx_plain);
   simple_mtx_init(&dev->dev.vma_lock, mtx_plain);
   simple_mtx_init(&dev->dev.usc_vma_lock, mtx_plain);
   list_inithead(&dev->dev.bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->dev.bo_cache.buckets); ++i)
      list_inithead(&dev->dev.bo_cache.buckets[i]);
   dev->dev.ops.bo_alloc = mock_bo_alloc_fail;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);

   /* 1. descriptorCount * stride wraps 32 bits to 0: must compute the full
    * 4 GiB 64-bit capacity (and reject on 32-bit) rather than wrapping to 0,
    * without eagerly allocating a BO at hk_CreateDescriptorPool() time. */
   const uint32_t ssbo_wrap_count =
      (uint32_t)((UINT64_C(1) << 32) / sizeof(struct hk_storage_buffer_address));
   const VkDescriptorPoolSize pool_size_wrap = {
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = ssbo_wrap_count,
   };
   const VkDescriptorPoolCreateInfo pool_ci_desc_wrap = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 0,
      .poolSizeCount = 1,
      .pPoolSizes = &pool_size_wrap,
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   mock_bo_alloc_calls = 0;
   mock_bo_alloc_last_size = 0;
#if SIZE_MAX > UINT32_MAX
   assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &pool_ci_desc_wrap,
                                  NULL, &pool) == VK_SUCCESS);
   assert(pool != VK_NULL_HANDLE);
   assert(mock_bo_alloc_calls == 0);
   assert(hk_descriptor_pool_from_handle(pool)->bo == NULL);
   assert(hk_descriptor_pool_from_handle(pool)->capacity == (UINT64_C(1) << 32));
   hk_DestroyDescriptorPool(hk_device_to_handle(dev), pool, NULL);
   pool = VK_NULL_HANDLE;
#else
   assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &pool_ci_desc_wrap,
                                  NULL, &pool) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(pool == VK_NULL_HANDLE);
   assert(mock_bo_alloc_calls == 0);
#endif

   /* 2. maxSets * HK_MIN_UBO_ALIGNMENT wraps 32 bits to 0: must compute a
    * 4 GiB 64-bit capacity rather than wrapping to 0. */
   const uint32_t max_sets_wrap =
      (uint32_t)((UINT64_C(1) << 32) / HK_MIN_UBO_ALIGNMENT);
   const VkDescriptorPoolCreateInfo pool_ci_sets_wrap = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = max_sets_wrap,
      .poolSizeCount = 0,
      .pPoolSizes = NULL,
   };
   mock_bo_alloc_calls = 0;
   mock_bo_alloc_last_size = 0;
#if SIZE_MAX > UINT32_MAX
   assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &pool_ci_sets_wrap,
                                  NULL, &pool) == VK_SUCCESS);
   assert(pool != VK_NULL_HANDLE);
   assert(mock_bo_alloc_calls == 0);
   assert(hk_descriptor_pool_from_handle(pool)->bo == NULL);
   assert(hk_descriptor_pool_from_handle(pool)->capacity == (UINT64_C(1) << 32));
   hk_DestroyDescriptorPool(hk_device_to_handle(dev), pool, NULL);
   pool = VK_NULL_HANDLE;
#else
   assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &pool_ci_sets_wrap,
                                  NULL, &pool) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(pool == VK_NULL_HANDLE);
   assert(mock_bo_alloc_calls == 0);
#endif

   /* 2b. Per-type descriptor pool sizing avoids inflating small-descriptor slots
    * to the pool-wide max_align while still covering worst-case alternating
    * inter-binding alignment padding, and defers BO creation until first set
    * allocation (starting with HK_DESC_POOL_INITIAL_CHUNK_SIZE). */
   {
      const VkDescriptorPoolSize mixed_sizes[] = {
         { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 10000 },
         { .type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
           .descriptorCount = 10000 },
         { .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 16 },
      };
      const VkDescriptorPoolCreateInfo mixed_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 64,
         .poolSizeCount = ARRAY_SIZE(mixed_sizes),
         .pPoolSizes = mixed_sizes,
      };
      mock_bo_alloc_calls = 0;
      mock_bo_alloc_last_size = 0;
      assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &mixed_ci,
                                     NULL, &pool) == VK_SUCCESS);
      assert(mock_bo_alloc_calls == 0);
      struct hk_descriptor_pool *mixed_pool =
         hk_descriptor_pool_from_handle(pool);
      assert(mixed_pool->bo == NULL);
      /* Old global max_align (32 B on AGX3, 16 B on AGX2) bloated 10k UBO +
       * 10k AS to >= 640 KiB on AGX3; per-type sizing stays near ~320 KiB
       * (UBO 160 KB + AS 80 KB + SI 1.5 KB + worst-case padding + sets). */
      const uint64_t agx3_old_size =
         (uint64_t)32 * 10000 + (uint64_t)32 * 10000 + (uint64_t)96 * 16 +
         (uint64_t)HK_MIN_UBO_ALIGNMENT * 64;
      if (agx_chip_agx3_path(chip))
         assert(mixed_pool->capacity < agx3_old_size * 2 / 3);

      /* First allocation requests only the initial lazy chunk, not full capacity. */
      const VkDescriptorSetLayoutBinding ubo_b = {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_ALL,
      };
      const VkDescriptorSetLayoutCreateInfo ubo_lci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings = &ubo_b,
      };
      VkDescriptorSetLayout ubo_lh = VK_NULL_HANDLE;
      assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &ubo_lci,
                                          NULL, &ubo_lh) == VK_SUCCESS);
      VkDescriptorSet ubo_set = VK_NULL_HANDLE;
      const VkDescriptorSetAllocateInfo ubo_ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &ubo_lh,
      };
      assert(hk_AllocateDescriptorSets(hk_device_to_handle(dev), &ubo_ai,
                                       &ubo_set) ==
             VK_ERROR_OUT_OF_DEVICE_MEMORY);
      assert(ubo_set == VK_NULL_HANDLE);
      assert(mock_bo_alloc_calls >= 1);
      assert(mock_bo_alloc_last_size == HK_DESC_POOL_INITIAL_CHUNK_SIZE);
      assert(mixed_pool->bo == NULL);
      vk_descriptor_set_layout_unref(
         &dev->vk, &hk_descriptor_set_layout_from_handle(ubo_lh)->vk);
      hk_DestroyDescriptorPool(hk_device_to_handle(dev), pool, NULL);
      pool = VK_NULL_HANDLE;

      /* Inline uniform block pool with 64 KiB of inline bytes across 8 bindings
       * must NOT multiply every byte by HK_MIN_UBO_ALIGNMENT (64x = 4 MiB). */
      const VkDescriptorPoolInlineUniformBlockCreateInfo iub_ci = {
         .sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO,
         .maxInlineUniformBlockBindings = 8,
      };
      const VkDescriptorPoolSize iub_sizes[] = {
         { .type = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
           .descriptorCount = 65536 },
         { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1024 },
      };
      const VkDescriptorPoolCreateInfo iub_pool_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .pNext = &iub_ci,
         .maxSets = 8,
         .poolSizeCount = ARRAY_SIZE(iub_sizes),
         .pPoolSizes = iub_sizes,
      };
      mock_bo_alloc_calls = 0;
      mock_bo_alloc_last_size = 0;
      assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &iub_pool_ci,
                                     NULL, &pool) == VK_SUCCESS);
      assert(mock_bo_alloc_calls == 0);
      assert(hk_descriptor_pool_from_handle(pool)->capacity <= 128 * 1024);
      hk_DestroyDescriptorPool(hk_device_to_handle(dev), pool, NULL);
      pool = VK_NULL_HANDLE;

      /* Adversarial alternating layout: 64 AS (8 B) interleaved with 64
       * STORAGE_IMAGE (96 B / 32 B align on AGX3) must fit inside the computed
       * pool capacity with zero underallocation. */
      VkDescriptorSetLayoutBinding alt_bindings[128];
      for (unsigned b = 0; b < 64; ++b) {
         alt_bindings[2 * b] = (VkDescriptorSetLayoutBinding){
            .binding = 2 * b,
            .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         };
         alt_bindings[2 * b + 1] = (VkDescriptorSetLayoutBinding){
            .binding = 2 * b + 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         };
      }
      const VkDescriptorSetLayoutCreateInfo alt_layout_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(alt_bindings),
         .pBindings = alt_bindings,
      };
      VkDescriptorSetLayout alt_layout_h = VK_NULL_HANDLE;
      assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev),
                                          &alt_layout_ci, NULL,
                                          &alt_layout_h) == VK_SUCCESS);
      struct hk_descriptor_set_layout *alt_layout =
         hk_descriptor_set_layout_from_handle(alt_layout_h);
      const uint64_t actual_set_size =
         align64(alt_layout->non_variable_descriptor_buffer_size,
                 HK_MIN_UBO_ALIGNMENT);

      const VkDescriptorPoolSize alt_pool_sizes[] = {
         { .type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
           .descriptorCount = 64 },
         { .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 64 },
      };
      const VkDescriptorPoolCreateInfo alt_pool_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = ARRAY_SIZE(alt_pool_sizes),
         .pPoolSizes = alt_pool_sizes,
      };
      mock_bo_alloc_calls = 0;
      mock_bo_alloc_last_size = 0;
      assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &alt_pool_ci,
                                     NULL, &pool) == VK_SUCCESS);
      assert(mock_bo_alloc_calls == 0);
      assert(hk_descriptor_pool_from_handle(pool)->capacity >= actual_set_size);
      hk_DestroyDescriptorPool(hk_device_to_handle(dev), pool, NULL);
      pool = VK_NULL_HANDLE;
      vk_descriptor_set_layout_unref(&dev->vk, &alt_layout->vk);
   }

   /* 3. Variable-count descriptor set allocation where stride * (count + 1)
    * wraps 32 bits to 0 (both count == UINT32_MAX and count == 2^28 - 1) must
    * return VK_ERROR_OUT_OF_POOL_MEMORY rather than succeeding with size 0. */
   const VkDescriptorPoolCreateInfo empty_pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 0,
      .poolSizeCount = 0,
   };
   assert(hk_CreateDescriptorPool(hk_device_to_handle(dev), &empty_pool_ci,
                                  NULL, &pool) == VK_SUCCESS);

   const VkDescriptorBindingFlags var_flags =
      VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_ci = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1,
      .pBindingFlags = &var_flags,
   };
   const VkDescriptorSetLayoutBinding var_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutCreateInfo var_layout_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &flags_ci,
      .bindingCount = 1,
      .pBindings = &var_binding,
   };
   VkDescriptorSetLayout var_layout = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &var_layout_ci,
                                       NULL, &var_layout) == VK_SUCCESS);

   const uint32_t bad_var_counts[] = {UINT32_MAX, ssbo_wrap_count - 1};
   for (unsigned i = 0; i < ARRAY_SIZE(bad_var_counts); ++i) {
      const VkDescriptorSetVariableDescriptorCountAllocateInfo var_alloc = {
         .sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
         .descriptorSetCount = 1,
         .pDescriptorCounts = &bad_var_counts[i],
      };
      const VkDescriptorSetAllocateInfo alloc_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .pNext = &var_alloc,
         .descriptorPool = pool,
         .descriptorSetCount = 1,
         .pSetLayouts = &var_layout,
      };
      VkDescriptorSet set = VK_NULL_HANDLE;
      assert(hk_AllocateDescriptorSets(hk_device_to_handle(dev), &alloc_ci,
                                       &set) == VK_ERROR_OUT_OF_POOL_MEMORY);
      assert(set == VK_NULL_HANDLE);
   }

   vk_descriptor_set_layout_unref(
      &dev->vk, &hk_descriptor_set_layout_from_handle(var_layout)->vk);
   hk_DestroyDescriptorPool(hk_device_to_handle(dev), pool, NULL);
   simple_mtx_destroy(&dev->dev.usc_vma_lock);
   simple_mtx_destroy(&dev->dev.vma_lock);
   simple_mtx_destroy(&dev->dev.bo_cache.lock);
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   mtx_destroy(&instance->vk.debug_report.callbacks_mutex);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   vk_object_base_finish(&instance->vk.base);
   free(dev);
   free(pdev);
   free(instance);
}

static size_t cap_alloc_last_size;

static void *VKAPI_PTR
cap_alloc_cb(void *pUserData, size_t size, size_t alignment,
             VkSystemAllocationScope allocationScope)
{
   (void)pUserData;
   (void)allocationScope;
   cap_alloc_last_size = size;
   if (size > 64u * 1024u)
      return NULL;
   const size_t align = MAX2(alignment, sizeof(void *));
   void *ptr = NULL;
   if (posix_memalign(&ptr, align, MAX2(size, (size_t)1)) != 0)
      return NULL;
   return ptr;
}

static void *VKAPI_PTR
cap_realloc_cb(void *pUserData, void *pOriginal, size_t size, size_t alignment,
               VkSystemAllocationScope allocationScope)
{
   (void)pUserData;
   (void)alignment;
   (void)allocationScope;
   if (size > 64u * 1024u)
      return NULL;
   return realloc(pOriginal, size);
}

static void VKAPI_PTR
cap_free_cb(void *pUserData, void *pMemory)
{
   (void)pUserData;
   free(pMemory);
}

static void
init_minimal_device(enum agx_chip chip, struct hk_instance **instance_out,
                    struct hk_physical_device **pdev_out,
                    struct hk_device **dev_out)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(instance && pdev && dev);
   vk_object_base_init(NULL, &instance->vk.base, VK_OBJECT_TYPE_INSTANCE);
   instance->vk.base.client_visible = true;
   mtx_init(&instance->vk.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&instance->vk.debug_utils.callbacks);
   mtx_init(&instance->vk.debug_report.callbacks_mutex, mtx_plain);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   dev->dev.chip = chip;
   vk_object_base_init(NULL, &pdev->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   *instance_out = instance;
   *pdev_out = pdev;
   *dev_out = dev;
}

static void
finish_minimal_device(struct hk_instance *instance,
                      struct hk_physical_device *pdev, struct hk_device *dev)
{
   vk_object_base_finish(&dev->vk.base);
   vk_object_base_finish(&pdev->vk.base);
   mtx_destroy(&instance->vk.debug_report.callbacks_mutex);
   mtx_destroy(&instance->vk.debug_utils.callbacks_mutex);
   vk_object_base_finish(&instance->vk.base);
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_dynamic_buffer_bounds(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);
   VkDevice vk_dev = hk_device_to_handle(dev);

   const VkDescriptorSetLayoutBinding dyn_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutBinding ssbo_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &dyn_binding,
   };
   const VkDescriptorSetLayoutCreateInfo ssbo_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &ssbo_binding,
   };
   VkDescriptorSetLayout dyn_layout_h = VK_NULL_HANDLE;
   VkDescriptorSetLayout ssbo_layout_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(vk_dev, &dyn_ci, NULL, &dyn_layout_h) ==
          VK_SUCCESS);
   assert(hk_CreateDescriptorSetLayout(vk_dev, &ssbo_ci, NULL, &ssbo_layout_h) ==
          VK_SUCCESS);
   struct hk_descriptor_set_layout *dyn_layout =
      hk_descriptor_set_layout_from_handle(dyn_layout_h);
   struct hk_descriptor_set_layout *ssbo_layout =
      hk_descriptor_set_layout_from_handle(ssbo_layout_h);

   const size_t dyn_set_size =
      sizeof(struct hk_descriptor_set) + sizeof(struct hk_buffer_address);
   const size_t non_dyn_set_size = sizeof(struct hk_descriptor_set);
   const size_t canary_len = 128;

   uint8_t *dyn_src_mem = malloc(dyn_set_size + canary_len);
   uint8_t *dyn_dst_mem = malloc(dyn_set_size + canary_len);
   uint8_t *non_dyn_dst_mem = malloc(non_dyn_set_size + canary_len);
   assert(dyn_src_mem && dyn_dst_mem && non_dyn_dst_mem);

   struct hk_descriptor_set *dyn_src = (struct hk_descriptor_set *)dyn_src_mem;
   struct hk_descriptor_set *dyn_dst = (struct hk_descriptor_set *)dyn_dst_mem;
   struct hk_descriptor_set *non_dyn_dst =
      (struct hk_descriptor_set *)non_dyn_dst_mem;
   uint8_t *dyn_src_canary = dyn_src_mem + dyn_set_size;
   uint8_t *dyn_dst_canary = dyn_dst_mem + dyn_set_size;
   uint8_t *non_dyn_dst_canary = non_dyn_dst_mem + non_dyn_set_size;

   memset(dyn_src_mem, 0, dyn_set_size);
   memset(dyn_src_canary, CANARY, canary_len);
   vk_object_base_init(&dev->vk, &dyn_src->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET);
   dyn_src->layout = dyn_layout;

   memset(dyn_dst_mem, 0, dyn_set_size);
   memset(dyn_dst_canary, CANARY, canary_len);
   vk_object_base_init(&dev->vk, &dyn_dst->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET);
   dyn_dst->layout = dyn_layout;

   uint8_t ssbo_mem[64];
   memset(ssbo_mem, CANARY, sizeof(ssbo_mem));
   memset(non_dyn_dst_mem, 0, non_dyn_set_size);
   memset(non_dyn_dst_canary, CANARY, canary_len);
   vk_object_base_init(&dev->vk, &non_dyn_dst->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET);
   non_dyn_dst->layout = ssbo_layout;
   non_dyn_dst->mapped_ptr = ssbo_mem;
   non_dyn_dst->size = sizeof(ssbo_mem);

   struct hk_buffer bufs[2] = {0};
   for (unsigned i = 0; i < 2; ++i) {
      vk_object_base_init(&dev->vk, &bufs[i].vk.base, VK_OBJECT_TYPE_BUFFER);
      bufs[i].vk.device_address = UINT64_C(0x40000000) + i * 0x10000;
      bufs[i].vk.size = 512;
   }
   const VkDescriptorBufferInfo infos[2] = {
      {.buffer = hk_buffer_to_handle(&bufs[0]), .offset = 0, .range = 256},
      {.buffer = hk_buffer_to_handle(&bufs[1]), .offset = 0, .range = 512},
   };

   /* 1. Oversized dynamic buffer write must clamp to dynamic_descriptor_count
    * and never overwrite trailing heap memory past dynamic_buffers[]. */
   const VkWriteDescriptorSet w_over = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(dyn_src),
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .pBufferInfo = infos,
   };
   hk_UpdateDescriptorSets(vk_dev, 1, &w_over, 0, NULL);
   assert(dyn_src->dynamic_buffers[0].base_addr == bufs[0].vk.device_address);
   assert(dyn_src->dynamic_buffers[0].size == 256);
   for (unsigned i = 0; i < canary_len; ++i)
      assert(dyn_src_canary[i] == CANARY);

   /* 2. Wrapping/OOB dstArrayElement must not write past dynamic_buffers[]. */
   const VkWriteDescriptorSet w_wrap = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(dyn_src),
      .dstBinding = 0,
      .dstArrayElement = UINT32_MAX,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .pBufferInfo = &infos[1],
   };
   hk_UpdateDescriptorSets(vk_dev, 1, &w_wrap, 0, NULL);
   assert(dyn_src->dynamic_buffers[0].base_addr == bufs[0].vk.device_address);
   for (unsigned i = 0; i < canary_len; ++i)
      assert(dyn_src_canary[i] == CANARY);

   /* 3. Dynamic copy past dynamic_descriptor_count and dynamic->non-dynamic
    * copy must not overflow destination dynamic_buffers[]. */
   const VkCopyDescriptorSet copies[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(dyn_src),
         .srcBinding = 0,
         .srcArrayElement = 0,
         .dstSet = hk_descriptor_set_to_handle(dyn_dst),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 2,
      },
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(dyn_src),
         .srcBinding = 0,
         .srcArrayElement = 0,
         .dstSet = hk_descriptor_set_to_handle(non_dyn_dst),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
      },
   };
   hk_UpdateDescriptorSets(vk_dev, 0, NULL, ARRAY_SIZE(copies), copies);
   assert(dyn_dst->dynamic_buffers[0].base_addr == bufs[0].vk.device_address);
   for (unsigned i = 0; i < canary_len; ++i)
      assert(dyn_dst_canary[i] == CANARY);
   for (unsigned i = 0; i < canary_len; ++i)
      assert(non_dyn_dst_canary[i] == CANARY);

   for (unsigned i = 0; i < 2; ++i)
      vk_object_base_finish(&bufs[i].vk.base);
   vk_object_base_finish(&non_dyn_dst->base);
   vk_object_base_finish(&dyn_dst->base);
   vk_object_base_finish(&dyn_src->base);
   free(non_dyn_dst_mem);
   free(dyn_dst_mem);
   free(dyn_src_mem);
   vk_descriptor_set_layout_unref(&dev->vk, &ssbo_layout->vk);
   vk_descriptor_set_layout_unref(&dev->vk, &dyn_layout->vk);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_binding_and_var_count_oob(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);
   VkDevice vk_dev = hk_device_to_handle(dev);

   const VkDescriptorPoolCreateInfo empty_pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 0,
      .poolSizeCount = 0,
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(vk_dev, &empty_pool_ci, NULL, &pool) ==
          VK_SUCCESS);

   const VkDescriptorSetLayoutBinding dyn_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &dyn_binding,
   };
   VkDescriptorSetLayout dyn_layout_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(vk_dev, &dyn_ci, NULL, &dyn_layout_h) ==
          VK_SUCCESS);

   /* 1. Variable-count allocate info with NULL pDescriptorCounts (or fewer
    * counts than descriptorSetCount) must not crash or read OOB. */
   const VkDescriptorSetVariableDescriptorCountAllocateInfo null_counts = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
      .descriptorSetCount = 1,
      .pDescriptorCounts = NULL,
   };
   const VkDescriptorSetLayout layouts2[2] = {dyn_layout_h, dyn_layout_h};
   const VkDescriptorSetAllocateInfo alloc_null = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .pNext = &null_counts,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dyn_layout_h,
   };
   VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   assert(hk_AllocateDescriptorSets(vk_dev, &alloc_null, &sets[0]) ==
          VK_SUCCESS);
   assert(sets[0] != VK_NULL_HANDLE);

   const uint32_t single_count = 0;
   const VkDescriptorSetVariableDescriptorCountAllocateInfo short_counts = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
      .descriptorSetCount = 1,
      .pDescriptorCounts = &single_count,
   };
   const VkDescriptorSetAllocateInfo alloc_short = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .pNext = &short_counts,
      .descriptorPool = pool,
      .descriptorSetCount = 2,
      .pSetLayouts = layouts2,
   };
   VkDescriptorSet sets2[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   assert(hk_AllocateDescriptorSets(vk_dev, &alloc_short, sets2) == VK_SUCCESS);
   assert(sets2[0] != VK_NULL_HANDLE && sets2[1] != VK_NULL_HANDLE);

   /* 2. Out-of-range dstBinding/srcBinding must be ignored without OOB layout
    * indexing or bumping update_seq. */
   struct hk_descriptor_set *set0 = hk_descriptor_set_from_handle(sets[0]);
   const uint32_t seq_before = set0->update_seq;
   const VkDescriptorBufferInfo buf_info = {.buffer = VK_NULL_HANDLE};
   const VkWriteDescriptorSet w_oob_binding = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = sets[0],
      .dstBinding = 0x100000u,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &buf_info,
   };
   const VkCopyDescriptorSet c_oob_binding = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = sets[0],
      .srcBinding = 0x100000u,
      .dstSet = sets[0],
      .dstBinding = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(vk_dev, 1, &w_oob_binding, 1, &c_oob_binding);
   assert(set0->update_seq == seq_before);

   struct hk_descriptor_set_layout *dyn_layout =
      hk_descriptor_set_layout_from_handle(dyn_layout_h);
   struct canaried_push_set *push = calloc(1, sizeof(*push));
   assert(push);
   memset(push->after, CANARY, sizeof(push->after));
   assert(hk_push_descriptor_set_update(&push->set, dyn_layout, 1,
                                        &w_oob_binding));
   for (unsigned i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);
   free(push);

   hk_DestroyDescriptorPool(vk_dev, pool, NULL);
   vk_descriptor_set_layout_unref(&dev->vk, &dyn_layout->vk);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_null_write_and_get_descriptor_bounds(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);
   VkDevice vk_dev = hk_device_to_handle(dev);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 32, VK_SHADER_STAGE_ALL,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_ALL,
       NULL},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(dev, bindings, ARRAY_SIZE(bindings));

   uint8_t set_mem[256];
   memset(set_mem, CANARY, sizeof(set_mem));
   struct hk_descriptor_set set = {0};
   vk_object_base_init(&dev->vk, &set.base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set.layout = layout;
   set.mapped_ptr = set_mem;
   set.size = sizeof(set_mem);

   /* 1. Missing pNext or NULL payload pointers must not dereference NULL. */
   const VkWriteDescriptorSet null_writes[] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 0,
         .descriptorCount = 16,
         .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
         .pNext = NULL,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
         .pNext = NULL,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 2,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = NULL,
      },
   };
   hk_UpdateDescriptorSets(vk_dev, ARRAY_SIZE(null_writes), null_writes, 0,
                           NULL);
   for (unsigned i = 0; i < sizeof(set_mem); ++i)
      assert(set_mem[i] == CANARY);

   struct canaried_push_set *push = malloc(sizeof(*push));
   assert(push);
   memset(push, CANARY, sizeof(*push));
   assert(hk_push_descriptor_set_update(&push->set, layout,
                                        ARRAY_SIZE(null_writes), null_writes));
   for (unsigned i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);
   free(push);

   /* 2. Undersized dataSize on texel buffer descriptors or unsupported types
    * in vkGetDescriptorEXT must zero [0..dataSize) without overflowing past
    * pDescriptor + dataSize or aborting. */
   struct {
      uint8_t out[16];
      uint8_t canary[128];
   } small;
   const VkDescriptorType texel_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_MAX_ENUM,
   };
   for (unsigned t = 0; t < ARRAY_SIZE(texel_types); ++t) {
      memset(small.out, 0x5a, sizeof(small.out));
      memset(small.canary, CANARY, sizeof(small.canary));
      const VkDescriptorGetInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = texel_types[t],
      };
      hk_GetDescriptorEXT(vk_dev, &info, sizeof(small.out), small.out);
      for (unsigned i = 0; i < sizeof(small.out); ++i)
         assert(small.out[i] == 0);
      for (unsigned i = 0; i < sizeof(small.canary); ++i)
         assert(small.canary[i] == CANARY);
   }

   vk_object_base_finish(&set.base);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_storage_backing_cross_binding_invalidation(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);
   VkDevice vk_dev = hk_device_to_handle(dev);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   const VkDescriptorSetLayoutCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   VkDescriptorSetLayout layout_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(vk_dev, &ci, NULL, &layout_h) ==
          VK_SUCCESS);
   struct hk_descriptor_set_layout *layout =
      hk_descriptor_set_layout_from_handle(layout_h);
   assert(layout->binding[0].offset == 0);
   assert(layout->binding[0].stride == sizeof(struct hk_storage_buffer_address));
   assert(layout->binding[1].offset == sizeof(struct hk_storage_buffer_address));

   uint8_t set_mem[64] = {0};
   struct hk_descriptor_set set = {0};
   vk_object_base_init(&dev->vk, &set.base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set.layout = layout;
   set.mapped_ptr = set_mem;
   set.size = sizeof(set_mem);
   set.storage_backings = calloc(layout->binding_count,
                                 sizeof(*set.storage_backings));
   assert(set.storage_backings);

   struct hk_buffer bufs[3] = {0};
   for (unsigned i = 0; i < 3; ++i) {
      vk_object_base_init(&dev->vk, &bufs[i].vk.base, VK_OBJECT_TYPE_BUFFER);
      bufs[i].vk.device_address = UINT64_C(0x50000000) + i * 0x10000;
      bufs[i].vk.size = 1024;
      bufs[i].storage_backing_handle = 0x10 + i;
      bufs[i].storage_backing_offset = i * 64;
   }

   const VkDescriptorBufferInfo info0 = {
      .buffer = hk_buffer_to_handle(&bufs[0]), .offset = 0, .range = 1024};
   const VkDescriptorBufferInfo info1 = {
      .buffer = hk_buffer_to_handle(&bufs[1]), .offset = 0, .range = 1024};
   const VkDescriptorBufferInfo info2 = {
      .buffer = hk_buffer_to_handle(&bufs[2]), .offset = 0, .range = 1024};

   const VkWriteDescriptorSet init_writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &info0,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 1,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &info1,
      },
   };
   hk_UpdateDescriptorSets(vk_dev, ARRAY_SIZE(init_writes), init_writes, 0,
                           NULL);

   struct hk_storage_backing backing = {0};
   assert(hk_descriptor_set_storage_backing(&set, 1, &backing));
   assert(backing.handle == bufs[1].storage_backing_handle);

   /* 1. Single-element cross-binding write (dstBinding=0, dstArrayElement=1)
    * overwrites binding 1's descriptor bytes and must invalidate binding 1's
    * cached storage backing rather than leaving bufs[1] stale. */
   const VkWriteDescriptorSet cross_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set),
      .dstBinding = 0,
      .dstArrayElement = 1,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &info2,
   };
   hk_UpdateDescriptorSets(vk_dev, 1, &cross_write, 0, NULL);
   assert(!hk_descriptor_set_storage_backing(&set, 1, &backing));

   /* Re-seed binding 1, then overwrite it via single-element cross-binding
    * copy (dstBinding=0, dstArrayElement=1, descriptorCount=1). */
   hk_UpdateDescriptorSets(vk_dev, 1, &init_writes[1], 0, NULL);
   assert(hk_descriptor_set_storage_backing(&set, 1, &backing));
   assert(backing.handle == bufs[1].storage_backing_handle);

   const VkCopyDescriptorSet cross_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&set),
      .srcBinding = 0,
      .srcArrayElement = 0,
      .dstSet = hk_descriptor_set_to_handle(&set),
      .dstBinding = 0,
      .dstArrayElement = 1,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(vk_dev, 0, NULL, 1, &cross_copy);
   assert(!hk_descriptor_set_storage_backing(&set, 1, &backing));

   for (unsigned i = 0; i < 3; ++i)
      vk_object_base_finish(&bufs[i].vk.base);
   free(set.storage_backings);
   vk_object_base_finish(&set.base);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_memsize_overflow_and_push_template_dyn(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);
   dev->vk.alloc = (VkAllocationCallbacks){
      .pfnAllocation = cap_alloc_cb,
      .pfnReallocation = cap_realloc_cb,
      .pfnFree = cap_free_cb,
   };
   VkDevice vk_dev = hk_device_to_handle(dev);

   const VkDescriptorPoolCreateInfo empty_pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 0,
      .poolSizeCount = 0,
   };
   VkDescriptorPool pool = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(vk_dev, &empty_pool_ci, NULL, &pool) ==
          VK_SUCCESS);

   const VkDescriptorSetLayoutBinding dyn_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &dyn_binding,
   };
   VkDescriptorSetLayout dyn_layout_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(vk_dev, &dyn_ci, NULL, &dyn_layout_h) ==
          VK_SUCCESS);
   struct hk_descriptor_set_layout *dyn_layout =
      hk_descriptor_set_layout_from_handle(dyn_layout_h);

   /* 1. dynamic_descriptor_count * sizeof(hk_buffer_address) == 2^32 must NOT
    * wrap 32-bit mem_size down to sizeof(hk_descriptor_set) and succeed. */
   const uint32_t saved_dyn = dyn_layout->vk.dynamic_descriptor_count;
   dyn_layout->vk.dynamic_descriptor_count =
      (uint32_t)((UINT64_C(1) << 32) / sizeof(struct hk_buffer_address));
   const VkDescriptorSetAllocateInfo alloc_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dyn_layout_h,
   };
   VkDescriptorSet set_h = VK_NULL_HANDLE;
   cap_alloc_last_size = 0;
   const VkResult res = hk_AllocateDescriptorSets(vk_dev, &alloc_ci, &set_h);
   dyn_layout->vk.dynamic_descriptor_count = saved_dyn;
   assert(res == VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(set_h == VK_NULL_HANDLE);
   assert(cap_alloc_last_size > UINT32_MAX || cap_alloc_last_size == 0);

   /* 2. Push descriptor template update must ignore dynamic buffer entries
    * rather than writing past the stack-allocated temporary hk_descriptor_set. */
   struct {
      struct vk_descriptor_update_template tmpl;
      struct vk_descriptor_template_entry entries[1];
   } tmpl_box = {0};
   tmpl_box.tmpl.entry_count = 1;
   tmpl_box.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .binding = 0,
      .array_element = 0,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(VkDescriptorBufferInfo),
   };
   struct hk_buffer buf = {0};
   vk_object_base_init(&dev->vk, &buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   buf.vk.device_address = UINT64_C(0x60000000);
   buf.vk.size = 256;
   const VkDescriptorBufferInfo info = {
      .buffer = hk_buffer_to_handle(&buf),
      .offset = 0,
      .range = 256,
   };
   struct canaried_push_set *push = calloc(1, sizeof(*push));
   assert(push);
   memset(push->after, CANARY, sizeof(push->after));
   assert(hk_push_descriptor_set_update_template(&push->set, dyn_layout,
                                                 &tmpl_box.tmpl, &info));
   for (unsigned i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);
   free(push);
   vk_object_base_finish(&buf.vk.base);

   hk_DestroyDescriptorPool(vk_dev, pool, NULL);
   vk_descriptor_set_layout_unref(&dev->vk, &dyn_layout->vk);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_g18g_table_descriptor_slice(enum agx_chip chip)
{
   struct hk_descriptor_state *desc = calloc(1, sizeof(*desc));
   struct hk_push_descriptor_set *push = calloc(1, sizeof(*push));
   assert(desc && push);

   uint8_t set_mem[64];
   memset(set_mem, 0x3c, sizeof(set_mem));
   struct hk_descriptor_set_layout layout = {
      .native_sampler_indices = agx_chip_agx3_path(chip),
   };
   struct hk_descriptor_set bound_set = {
      .layout = &layout,
      .mapped_ptr = set_mem,
      .size = sizeof(set_mem),
   };

   const uint8_t *ptr = NULL;
   bool native_smp = false;

   /* Unbound set is refused. */
   assert(!hk_g18g_descriptor_set_slice(chip, desc, 0, 0, 32, &ptr, &native_smp));
   assert(!hk_g18g_descriptor_set_slice(chip, desc, HK_MAX_SETS, 0, 32, &ptr,
                                        &native_smp));

   /* Ordinary bound set succeeds within size and respects UAB flag. */
   desc->sets[0] = &bound_set;
   assert(hk_g18g_descriptor_set_slice(chip, desc, 0, 32, 32, &ptr, &native_smp));
   assert(ptr == set_mem + 32);
   assert(native_smp == agx_chip_agx3_path(chip));
   assert(!hk_g18g_descriptor_set_slice(chip, desc, 0, 48, 32, &ptr, &native_smp));

   layout.vk.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
   assert(!hk_g18g_descriptor_set_slice(chip, desc, 0, 0, 32, &ptr, &native_smp));
   layout.vk.flags = 0;

   /* Active push descriptor set succeeds within push->size. */
   memset(push->data, 0x5a, 64);
   push->size = 64;
   desc->sets[0] = NULL;
   desc->push[0] = push;
   assert(!hk_g18g_descriptor_set_slice(chip, desc, 0, 0, 32, &ptr, &native_smp));

   desc->push_active = BITFIELD_BIT(0);
   assert(hk_g18g_descriptor_set_slice(chip, desc, 0, 32, 32, &ptr, &native_smp));
   assert(ptr == push->data + 32);
   assert(native_smp == agx_chip_agx3_path(chip));
   assert(!hk_g18g_descriptor_set_slice(chip, desc, 0, 33, 32, &ptr, &native_smp));

   /* Descriptor buffer sets are always refused even if push/sets are present. */
   desc->buffer_active = BITFIELD_BIT(0);
   assert(!hk_g18g_descriptor_set_slice(chip, desc, 0, 0, 32, &ptr, &native_smp));

   free(push);
   free(desc);
}

static void
check_push_descriptor_image_tracking(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);

   struct hk_image img_a = {0}, img_b = {0}, img_unsafe = {0};
   vk_object_base_init(&dev->vk, &img_a.vk.base, VK_OBJECT_TYPE_IMAGE);
   img_a.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img_a.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img_a.vk.usage =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   img_a.plane_count = 1;
   img_a.planes[0].addr = UINT64_C(0x10000000);

   vk_object_base_init(&dev->vk, &img_b.vk.base, VK_OBJECT_TYPE_IMAGE);
   img_b.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img_b.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img_b.vk.usage =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   img_b.plane_count = 1;
   img_b.planes[0].addr = UINT64_C(0x20000000);

   vk_object_base_init(&dev->vk, &img_unsafe.vk.base, VK_OBJECT_TYPE_IMAGE);
   img_unsafe.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img_unsafe.vk.tiling = VK_IMAGE_TILING_LINEAR;
   img_unsafe.vk.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
   img_unsafe.plane_count = 1;
   img_unsafe.planes[0].addr = UINT64_C(0x30000000);

   struct hk_image_view view_a = {0}, view_b = {0}, view_unsafe = {0};
   vk_object_base_init(&dev->vk, &view_a.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view_a.vk.image = &img_a.vk;
   view_a.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   view_a.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view_a.border_swizzle_word = UINT32_C(0x80000000);
   view_a.plane_count = 1;

   vk_object_base_init(&dev->vk, &view_b.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view_b.vk.image = &img_b.vk;
   view_b.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   view_b.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view_b.border_swizzle_word = UINT32_C(0x80000000);
   view_b.plane_count = 1;

   vk_object_base_init(&dev->vk, &view_unsafe.vk.base,
                       VK_OBJECT_TYPE_IMAGE_VIEW);
   view_unsafe.vk.image = &img_unsafe.vk;
   view_unsafe.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   view_unsafe.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view_unsafe.border_swizzle_word = UINT32_C(0x80000000);
   view_unsafe.plane_count = 1;

   struct hk_rc_sampler hw = {.index = 1};
   struct hk_sampler samp_plain = {.plane_count = 1, .planes = {{.hw = &hw}}};
   struct hk_sampler samp_minmax = {
      .plane_count = 1,
      .planes = {{.hw = &hw}},
      .minmax_flags = 1,
   };
   vk_object_base_init(&dev->vk, &samp_plain.vk.base, VK_OBJECT_TYPE_SAMPLER);
   vk_object_base_init(&dev->vk, &samp_minmax.vk.base, VK_OBJECT_TYPE_SAMPLER);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2,
       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(dev, bindings, ARRAY_SIZE(bindings));

   struct hk_push_descriptor_set *push = calloc(1, sizeof(*push));
   assert(push);

   const uint64_t bloom_a = hk_sync_image_bloom(img_a.planes[0].addr);
   const uint64_t bloom_b = hk_sync_image_bloom(img_b.planes[0].addr);
   assert(bloom_a != bloom_b);

   /* 1. Full write with img_unsafe + img_a + minmax sampler sets unsafe and
    * minmax flags. */
   const VkDescriptorImageInfo imgs_1[2] = {
      {.imageView = hk_image_view_to_handle(&view_unsafe)},
      {.imageView = hk_image_view_to_handle(&view_a)},
   };
   const VkDescriptorImageInfo samp_1 = {
      .sampler = hk_sampler_to_handle(&samp_minmax),
   };
   const VkWriteDescriptorSet writes_1[] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = imgs_1,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 1,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .pImageInfo = &samp_1,
      },
   };
   assert(hk_push_descriptor_set_update(push, layout, ARRAY_SIZE(writes_1),
                                        writes_1));
   assert(push->gfx_img_unsafe);
   assert(push->vs_img_unsafe);
   assert(push->has_minmax_sampler);

   /* 2. Partial write covering only element 0 must conservatively preserve
    * prior unsafe/bloom/minmax state (same layout_hash). */
   const VkDescriptorImageInfo img_b_info = {
      .imageView = hk_image_view_to_handle(&view_b),
   };
   const VkWriteDescriptorSet partial_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &img_b_info,
   };
   assert(hk_push_descriptor_set_update(push, layout, 1, &partial_write));
   assert(push->gfx_img_unsafe);
   assert(push->vs_img_unsafe);
   assert(push->has_minmax_sampler);
   assert((push->gfx_img_bloom & bloom_a) == bloom_a);
   assert((push->gfx_img_bloom & bloom_b) == bloom_b);

   /* 3. Split full-coverage write (elem 0 + elem 1) without updating sampler
    * resets image blooms/unsafe cleanly while preserving minmax sampler. */
   const VkWriteDescriptorSet split_img_writes[] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &img_b_info,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .dstArrayElement = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &img_b_info,
      },
   };
   assert(hk_push_descriptor_set_update(
      push, layout, ARRAY_SIZE(split_img_writes), split_img_writes));
   assert(!push->gfx_img_unsafe);
   assert(!push->vs_img_unsafe);
   assert(!push->gfx_img_view_unsafe);
   assert(push->gfx_img_bloom == bloom_b);
   assert(push->vs_img_bloom == bloom_b);
   assert(push->gfx_img_view_bloom == bloom_b);
   assert(push->gfx_att_img_count == 1 &&
          push->gfx_att_imgs[0] == &img_b.vk);
   assert(push->has_minmax_sampler);

   /* 4. Full-coverage template update (DXVK path) replaces both image and
    * sampler tracking cleanly. */
   struct push_tmpl_data {
      VkDescriptorImageInfo imgs[2];
      VkDescriptorImageInfo samp;
   } tmpl_data = {
      .imgs = {{.imageView = hk_image_view_to_handle(&view_a)},
               {.imageView = hk_image_view_to_handle(&view_a)}},
      .samp = {.sampler = hk_sampler_to_handle(&samp_plain)},
   };
   struct {
      struct vk_descriptor_update_template tmpl;
      struct vk_descriptor_template_entry entries[2];
   } full_tmpl = {0};
   full_tmpl.tmpl.entry_count = 2;
   full_tmpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .binding = 0,
      .array_element = 0,
      .array_count = 2,
      .offset = offsetof(struct push_tmpl_data, imgs),
      .stride = sizeof(VkDescriptorImageInfo),
   };
   full_tmpl.entries[1] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_SAMPLER,
      .binding = 1,
      .array_element = 0,
      .array_count = 1,
      .offset = offsetof(struct push_tmpl_data, samp),
      .stride = sizeof(VkDescriptorImageInfo),
   };
   assert(hk_push_descriptor_set_update_template(push, layout, &full_tmpl.tmpl,
                                                 &tmpl_data));
   assert(!push->gfx_img_unsafe);
   assert(!push->vs_img_unsafe);
   assert(!push->has_minmax_sampler);
   assert(push->gfx_img_bloom == bloom_a);
   assert(push->vs_img_bloom == bloom_a);
   assert(push->gfx_att_img_count == 1 &&
          push->gfx_att_imgs[0] == &img_a.vk);

   /* 5. Partial template update (1 of 2 array elements) preserves prior
    * image bloom rather than dropping img_a. */
   struct {
      struct vk_descriptor_update_template tmpl;
      struct vk_descriptor_template_entry entries[1];
   } partial_tmpl = {0};
   partial_tmpl.tmpl.entry_count = 1;
   partial_tmpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .binding = 0,
      .array_element = 1,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(VkDescriptorImageInfo),
   };
   assert(hk_push_descriptor_set_update_template(
      push, layout, &partial_tmpl.tmpl, &img_b_info));
   assert((push->gfx_img_bloom & bloom_a) == bloom_a);
   assert((push->gfx_img_bloom & bloom_b) == bloom_b);
   assert(push->gfx_att_img_count == 2);

   /* 6. Combined image sampler with immutable deferred_rgba4_border sampler:
    * push 1 binds an RGBA4 view (setting HK_BORDER_SAMPLER_CUSTOM), then
    * push 2 updates only an unrelated UBO binding. border_sampler_flags must
    * NOT be wiped by the partial push (both direct writes and templates). */
   struct hk_rc_sampler hw_b0 = {.index = 1};
   struct hk_rc_sampler hw_b1 = {.index = 2};
   struct hk_rc_sampler hw_b2 = {.index = 3};
   struct hk_sampler samp_def_rgba4 = {
      .has_border = true,
      .deferred_rgba4_border = true,
      .plane_count = 2,
      .planes = {{.hw = &hw_b0}, {.hw = &hw_b1}},
      .rgba4_clamp_1_hw = &hw_b2,
   };
   vk_object_base_init(&dev->vk, &samp_def_rgba4.vk.base,
                       VK_OBJECT_TYPE_SAMPLER);
   const VkSampler imm_samp_h = hk_sampler_to_handle(&samp_def_rgba4);
   const VkDescriptorSetLayoutBinding imm_bindings[] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
         .pImmutableSamplers = &imm_samp_h,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo imm_lci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(imm_bindings),
      .pBindings = imm_bindings,
   };
   VkDescriptorSetLayout imm_layout_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &imm_lci, NULL,
                                       &imm_layout_h) == VK_SUCCESS);
   struct hk_descriptor_set_layout *imm_layout =
      hk_descriptor_set_layout_from_handle(imm_layout_h);
   assert(imm_layout->immutable_border_sampler_flags == 0);

   struct hk_image_view view_rgba4 = {0};
   vk_object_base_init(&dev->vk, &view_rgba4.vk.base,
                       VK_OBJECT_TYPE_IMAGE_VIEW);
   view_rgba4.vk.image = &img_a.vk;
   view_rgba4.vk.format = VK_FORMAT_R4G4B4A4_UNORM_PACK16;
   view_rgba4.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view_rgba4.border_swizzle_word = UINT32_C(0x80000000);
   view_rgba4.is_rgba4 = true;
   view_rgba4.plane_count = 1;

   const VkDescriptorImageInfo rgba4_info = {
      .imageView = hk_image_view_to_handle(&view_rgba4),
   };
   const VkWriteDescriptorSet w_rgba4 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &rgba4_info,
   };
   assert(hk_push_descriptor_set_update(push, imm_layout, 1, &w_rgba4));
   assert((push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   const VkDescriptorBufferInfo null_ubo = {
      .buffer = VK_NULL_HANDLE,
      .offset = 0,
      .range = VK_WHOLE_SIZE,
   };
   const VkWriteDescriptorSet w_ubo = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 1,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = &null_ubo,
   };
   assert(hk_push_descriptor_set_update(push, imm_layout, 1, &w_ubo));
   assert((push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   /* Same via update template covering only the UBO binding. */
   struct {
      struct vk_descriptor_update_template tmpl;
      struct vk_descriptor_template_entry entries[1];
   } ubo_tmpl = {0};
   ubo_tmpl.tmpl.entry_count = 1;
   ubo_tmpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .binding = 1,
      .array_element = 0,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(VkDescriptorBufferInfo),
   };
   assert(hk_push_descriptor_set_update_template(push, imm_layout,
                                                 &ubo_tmpl.tmpl, &null_ubo));
   assert((push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   /* Rewriting binding 0 with a non-RGBA4 view DOES clear the custom flag. */
   const VkDescriptorImageInfo non_rgba4_info = {
      .imageView = hk_image_view_to_handle(&view_a),
   };
   const VkWriteDescriptorSet w_non_rgba4 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &non_rgba4_info,
   };
   assert(hk_push_descriptor_set_update(push, imm_layout, 1, &w_non_rgba4));
   assert((push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) == 0);

   vk_object_base_finish(&view_rgba4.vk.base);
   vk_descriptor_set_layout_unref(&dev->vk, &imm_layout->vk);
   vk_object_base_finish(&samp_def_rgba4.vk.base);

   free(push);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   vk_object_base_finish(&samp_minmax.vk.base);
   vk_object_base_finish(&samp_plain.vk.base);
   vk_object_base_finish(&view_unsafe.vk.base);
   vk_object_base_finish(&view_b.vk.base);
   vk_object_base_finish(&view_a.vk.base);
   vk_object_base_finish(&img_unsafe.vk.base);
   vk_object_base_finish(&img_b.vk.base);
   vk_object_base_finish(&img_a.vk.base);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_push_coverage_pruning(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);

   struct hk_image img_a = {0};
   vk_object_base_init(&dev->vk, &img_a.vk.base, VK_OBJECT_TYPE_IMAGE);
   img_a.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img_a.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img_a.vk.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
   img_a.plane_count = 1;
   img_a.planes[0].addr = UINT64_C(0x10000000);

   struct hk_image_view view_a = {0};
   vk_object_base_init(&dev->vk, &view_a.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view_a.vk.image = &img_a.vk;
   view_a.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   view_a.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view_a.plane_count = 1;
   memset(&view_a.planes[0].sampled, 0x11, sizeof(view_a.planes[0].sampled));
   view_a.planes[0].sampled_heap_index = 1;

   struct hk_rc_sampler hw = {.index = 1};
   struct hk_sampler imm_minmax_border = {
      .plane_count = 1,
      .planes = {{.hw = &hw}},
      .minmax_flags = 1,
      .has_border = true,
      .deferred_rgba4_border = false,
   };
   struct hk_sampler dyn_minmax = {
      .plane_count = 1,
      .planes = {{.hw = &hw}},
      .minmax_flags = 1,
   };
   struct hk_sampler dyn_plain = {
      .plane_count = 1,
      .planes = {{.hw = &hw}},
   };
   vk_object_base_init(&dev->vk, &imm_minmax_border.vk.base,
                       VK_OBJECT_TYPE_SAMPLER);
   vk_object_base_init(&dev->vk, &dyn_minmax.vk.base, VK_OBJECT_TYPE_SAMPLER);
   vk_object_base_init(&dev->vk, &dyn_plain.vk.base, VK_OBJECT_TYPE_SAMPLER);

   const VkDescriptorSetLayoutBinding img_binding = {
      0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
      NULL,
   };
   struct hk_descriptor_set_layout *img_layout =
      create_layout(dev, &img_binding, 1);

   const VkSampler imm_h = hk_sampler_to_handle(&imm_minmax_border);
   const VkDescriptorSetLayoutBinding imm_bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &imm_h},
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
       NULL},
   };
   struct hk_descriptor_set_layout *imm_layout =
      create_layout(dev, imm_bindings, ARRAY_SIZE(imm_bindings));
   assert(imm_layout->has_minmax_immutable_sampler);
   assert((imm_layout->immutable_border_sampler_flags &
           HK_BORDER_SAMPLER_CUSTOM) != 0);

   const VkDescriptorSetLayoutBinding dyn_samp_bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       NULL},
   };
   struct hk_descriptor_set_layout *dyn_samp_layout =
      create_layout(dev, dyn_samp_bindings, ARRAY_SIZE(dyn_samp_bindings));

   struct hk_push_descriptor_set *push = calloc(1, sizeof(*push));
   assert(push);

   /* Seed image metadata on img_layout first. */
   const VkDescriptorImageInfo img_info = {
      .imageView = hk_image_view_to_handle(&view_a),
   };
   const VkWriteDescriptorSet w_img = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &img_info,
   };
   assert(hk_push_descriptor_set_update(push, img_layout, 1, &w_img));
   assert(push->gfx_img_bloom != 0);

   const VkDescriptorBufferInfo null_ubo = {
      .buffer = VK_NULL_HANDLE,
      .offset = 0,
      .range = VK_WHOLE_SIZE,
   };
   const VkWriteDescriptorSet w_ubo = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 1,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = &null_ubo,
   };

   /* Positive: layout switch (hash_changed) clears stale image blooms and
    * installs immutable minmax + border flags without needing a binding scan;
    * same-layout partial UBO push retains both immutable flags and stays
    * clean. */
   assert(hk_push_descriptor_set_update(push, imm_layout, 1, &w_ubo));
   assert(push->gfx_img_bloom == 0);
   assert(push->has_minmax_sampler);
   assert((push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   push->data_dirty = false;
   assert(hk_push_descriptor_set_update(push, imm_layout, 1, &w_ubo));
   assert(!push->data_dirty);
   assert(push->has_minmax_sampler);
   assert((push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   /* Negative + Positive: on a dynamic sampler layout with clean image
    * metadata, partial UBO update preserves dynamic minmax, while full
    * overwrite with a plain sampler clears it (both direct write and
    * template). */
   const VkDescriptorImageInfo mm_info = {
      .sampler = hk_sampler_to_handle(&dyn_minmax),
   };
   const VkDescriptorImageInfo plain_info = {
      .sampler = hk_sampler_to_handle(&dyn_plain),
   };
   const VkWriteDescriptorSet w_mm = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
      .pImageInfo = &mm_info,
   };
   assert(hk_push_descriptor_set_update(push, dyn_samp_layout, 1, &w_mm));
   assert(push->has_minmax_sampler);
   assert(push->border_sampler_flags == 0);

   assert(hk_push_descriptor_set_update(push, dyn_samp_layout, 1, &w_ubo));
   assert(push->has_minmax_sampler);

   const VkWriteDescriptorSet w_plain = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
      .pImageInfo = &plain_info,
   };
   assert(hk_push_descriptor_set_update(push, dyn_samp_layout, 1, &w_plain));
   assert(!push->has_minmax_sampler);

   /* Repeat via template update: partial UBO keeps minmax, full sampler clears
    * it. */
   assert(hk_push_descriptor_set_update(push, dyn_samp_layout, 1, &w_mm));
   assert(push->has_minmax_sampler);

   struct {
      struct vk_descriptor_update_template tmpl;
      struct vk_descriptor_template_entry entries[1];
   } ubo_tmpl = {0}, samp_tmpl = {0};
   ubo_tmpl.tmpl.entry_count = 1;
   ubo_tmpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .binding = 1,
      .array_element = 0,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(VkDescriptorBufferInfo),
   };
   assert(hk_push_descriptor_set_update_template(push, dyn_samp_layout,
                                                 &ubo_tmpl.tmpl, &null_ubo));
   assert(push->has_minmax_sampler);

   samp_tmpl.tmpl.entry_count = 1;
   samp_tmpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_SAMPLER,
      .binding = 0,
      .array_element = 0,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(VkDescriptorImageInfo),
   };
   assert(hk_push_descriptor_set_update_template(push, dyn_samp_layout,
                                                 &samp_tmpl.tmpl, &plain_info));
   assert(!push->has_minmax_sampler);

   /* NULL push_set / layout guards still return false cleanly. */
   assert(!hk_push_descriptor_set_update(NULL, dyn_samp_layout, 1, &w_ubo));
   assert(!hk_push_descriptor_set_update(push, NULL, 1, &w_ubo));
   assert(!hk_push_descriptor_set_update_template(NULL, dyn_samp_layout,
                                                  &ubo_tmpl.tmpl, &null_ubo));

   free(push);
   vk_descriptor_set_layout_unref(&dev->vk, &dyn_samp_layout->vk);
   vk_descriptor_set_layout_unref(&dev->vk, &imm_layout->vk);
   vk_descriptor_set_layout_unref(&dev->vk, &img_layout->vk);
   vk_object_base_finish(&dyn_plain.vk.base);
   vk_object_base_finish(&dyn_minmax.vk.base);
   vk_object_base_finish(&imm_minmax_border.vk.base);
   vk_object_base_finish(&view_a.vk.base);
   vk_object_base_finish(&img_a.vk.base);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_push_template_per_entry_dirty_tracking(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);

   struct hk_image img_a = {0}, img_b = {0};
   vk_object_base_init(&dev->vk, &img_a.vk.base, VK_OBJECT_TYPE_IMAGE);
   img_a.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img_a.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img_a.vk.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
   img_a.plane_count = 1;
   img_a.planes[0].addr = UINT64_C(0x10000000);

   vk_object_base_init(&dev->vk, &img_b.vk.base, VK_OBJECT_TYPE_IMAGE);
   img_b.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img_b.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img_b.vk.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
   img_b.plane_count = 1;
   img_b.planes[0].addr = UINT64_C(0x20000000);

   struct hk_image_view view_a = {0}, view_b = {0};
   vk_object_base_init(&dev->vk, &view_a.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view_a.vk.image = &img_a.vk;
   view_a.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   view_a.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view_a.plane_count = 1;
   memset(&view_a.planes[0].sampled, 0x11, sizeof(view_a.planes[0].sampled));
   view_a.planes[0].sampled_heap_index = 1;

   vk_object_base_init(&dev->vk, &view_b.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view_b.vk.image = &img_b.vk;
   view_b.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   view_b.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view_b.plane_count = 1;
   memset(&view_b.planes[0].sampled, 0x22, sizeof(view_b.planes[0].sampled));
   view_b.planes[0].sampled_heap_index = 2;

   /* Positive: > 512 B push layout (16 separate SAMPLED_IMAGE bindings)
    * deduplicates identical template pushes via per-entry span tracking and
    * catches a single change in the final binding well past byte 512. */
   VkDescriptorSetLayoutBinding many_bindings[16];
   for (uint32_t b = 0; b < ARRAY_SIZE(many_bindings); ++b) {
      many_bindings[b] = (VkDescriptorSetLayoutBinding){
         .binding = b,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      };
   }
   struct hk_descriptor_set_layout *large_layout =
      create_layout(dev, many_bindings, ARRAY_SIZE(many_bindings));
   assert(large_layout->non_variable_descriptor_buffer_size > 512);

   struct {
      struct vk_descriptor_update_template tmpl;
      struct vk_descriptor_template_entry entries[16];
   } many_tmpl = {0};
   many_tmpl.tmpl.entry_count = 16;
   VkDescriptorImageInfo imgs[16];
   for (uint32_t b = 0; b < 16; ++b) {
      imgs[b] = (VkDescriptorImageInfo){
         .imageView = hk_image_view_to_handle(&view_a),
      };
      many_tmpl.entries[b] = (struct vk_descriptor_template_entry){
         .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .binding = b,
         .array_element = 0,
         .array_count = 1,
         .offset = b * sizeof(VkDescriptorImageInfo),
         .stride = sizeof(VkDescriptorImageInfo),
      };
   }

   struct canaried_push_set *push = calloc(1, sizeof(*push));
   assert(push);
   memset(push->after, CANARY, sizeof(push->after));

   assert(hk_push_descriptor_set_update_template(&push->set, large_layout,
                                                 &many_tmpl.tmpl, imgs));
   assert(push->set.size > 512);
   assert(push->set.data_dirty);

   /* Identical re-push on > 512 B layout must leave data_dirty false. */
   push->set.data_dirty = false;
   assert(hk_push_descriptor_set_update_template(&push->set, large_layout,
                                                 &many_tmpl.tmpl, imgs));
   assert(!push->set.data_dirty);

   /* Mutating only binding 15 (past byte 512) must flip data_dirty true. */
   imgs[15].imageView = hk_image_view_to_handle(&view_b);
   assert(hk_push_descriptor_set_update_template(&push->set, large_layout,
                                                 &many_tmpl.tmpl, imgs));
   assert(push->set.data_dirty);

   /* Re-pushing the updated data stays clean again. */
   push->set.data_dirty = false;
   assert(hk_push_descriptor_set_update_template(&push->set, large_layout,
                                                 &many_tmpl.tmpl, imgs));
   assert(!push->set.data_dirty);

   /* Negative 1: an ignored dynamic buffer entry in a template leaves a clean
    * push set undirtied and does not touch bytes past push->set. */
   struct {
      struct vk_descriptor_update_template tmpl;
      struct vk_descriptor_template_entry entries[1];
   } dyn_tmpl = {0};
   dyn_tmpl.tmpl.entry_count = 1;
   dyn_tmpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .binding = 0,
      .array_element = 0,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(VkDescriptorBufferInfo),
   };
   const VkDescriptorBufferInfo dummy_buf = {0};
   assert(hk_push_descriptor_set_update_template(&push->set, large_layout,
                                                 &dyn_tmpl.tmpl, &dummy_buf));
   assert(!push->set.data_dirty);
   for (unsigned i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);

   /* Negative 2: a single template entry whose span exceeds 512 B falls back
    * conservatively to data_dirty = true without overflowing stack or push
    * storage. */
   const VkDescriptorSetLayoutBinding big_array_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 16,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   struct hk_descriptor_set_layout *arr_layout =
      create_layout(dev, &big_array_binding, 1);
   assert(arr_layout->non_variable_descriptor_buffer_size > 512);

   struct {
      struct vk_descriptor_update_template tmpl;
      struct vk_descriptor_template_entry entries[1];
   } big_entry_tmpl = {0};
   big_entry_tmpl.tmpl.entry_count = 1;
   big_entry_tmpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .binding = 0,
      .array_element = 0,
      .array_count = 16,
      .offset = 0,
      .stride = sizeof(VkDescriptorImageInfo),
   };
   assert(hk_push_descriptor_set_update_template(&push->set, arr_layout,
                                                 &big_entry_tmpl.tmpl, imgs));
   push->set.data_dirty = false;
   assert(hk_push_descriptor_set_update_template(&push->set, arr_layout,
                                                 &big_entry_tmpl.tmpl, imgs));
   assert(push->set.data_dirty);
   for (unsigned i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);

   /* Positive 2: direct push write of a 4-element sampled-image array (256..288 B,
    * > old 256 B cap on AGX3 and <= 512 B) deduplicates on identical re-push. */
   const VkWriteDescriptorSet w4 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 4,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = imgs,
   };
   push->set.data_dirty = false;
   assert(hk_push_descriptor_set_update(&push->set, arr_layout, 1, &w4));
   assert(!push->set.data_dirty);

   free(push);
   vk_descriptor_set_layout_unref(&dev->vk, &arr_layout->vk);
   vk_descriptor_set_layout_unref(&dev->vk, &large_layout->vk);
   vk_object_base_finish(&view_b.vk.base);
   vk_object_base_finish(&view_a.vk.base);
   vk_object_base_finish(&img_b.vk.base);
   vk_object_base_finish(&img_a.vk.base);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_push_cs_image_bloom_tracking(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);

   struct hk_image img_a = {0}, img_b = {0}, img_alias = {0};
   vk_object_base_init(&dev->vk, &img_a.vk.base, VK_OBJECT_TYPE_IMAGE);
   vk_object_base_init(&dev->vk, &img_b.vk.base, VK_OBJECT_TYPE_IMAGE);
   vk_object_base_init(&dev->vk, &img_alias.vk.base, VK_OBJECT_TYPE_IMAGE);
   img_a.vk.format = img_b.vk.format = img_alias.vk.format =
      VK_FORMAT_R8G8B8A8_UNORM;
   img_a.vk.tiling = img_b.vk.tiling = img_alias.vk.tiling =
      VK_IMAGE_TILING_OPTIMAL;
   img_a.vk.usage = img_b.vk.usage = img_alias.vk.usage =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
   img_alias.vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
   img_a.plane_count = img_b.plane_count = img_alias.plane_count = 1;
   img_a.planes[0].addr = UINT64_C(0x10000000);
   img_b.planes[0].addr = UINT64_C(0x20000000);
   while (hk_sync_image_bloom(img_b.planes[0].addr) &
          hk_sync_image_bloom(img_a.planes[0].addr))
      img_b.planes[0].addr += UINT64_C(0x10000);
   img_alias.planes[0].addr = UINT64_C(0x30000000);

   const uint64_t bloom_a = hk_sync_image_bloom(img_a.planes[0].addr);
   const uint64_t bloom_b = hk_sync_image_bloom(img_b.planes[0].addr);

   struct hk_image_view view_a = {0}, view_b = {0}, view_alias = {0};
   vk_object_base_init(&dev->vk, &view_a.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   vk_object_base_init(&dev->vk, &view_b.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   vk_object_base_init(&dev->vk, &view_alias.vk.base,
                       VK_OBJECT_TYPE_IMAGE_VIEW);
   view_a.vk.image = &img_a.vk;
   view_b.vk.image = &img_b.vk;
   view_alias.vk.image = &img_alias.vk;
   view_a.vk.format = view_b.vk.format = view_alias.vk.format =
      VK_FORMAT_R8G8B8A8_UNORM;
   view_a.vk.aspects = view_b.vk.aspects = view_alias.vk.aspects =
      VK_IMAGE_ASPECT_COLOR_BIT;
   view_a.plane_count = view_b.plane_count = view_alias.plane_count = 1;
   memset(&view_a.planes[0].sampled, 0x11, sizeof(view_a.planes[0].sampled));
   memset(&view_a.planes[0].storage, 0x21, sizeof(view_a.planes[0].storage));
   memset(&view_b.planes[0].sampled, 0x12, sizeof(view_b.planes[0].sampled));
   memset(&view_b.planes[0].storage, 0x22, sizeof(view_b.planes[0].storage));
   memset(&view_alias.planes[0].sampled, 0x13,
          sizeof(view_alias.planes[0].sampled));
   memset(&view_alias.planes[0].storage, 0x23,
          sizeof(view_alias.planes[0].storage));
   view_a.planes[0].sampled_heap_index = 1;
   view_a.planes[0].storage_heap_index = 11;
   view_b.planes[0].sampled_heap_index = 2;
   view_b.planes[0].storage_heap_index = 12;
   view_alias.planes[0].sampled_heap_index = 3;
   view_alias.planes[0].storage_heap_index = 13;

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       NULL},
      {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(dev, bindings, ARRAY_SIZE(bindings));

   struct hk_push_descriptor_set *push = calloc(1, sizeof(*push));
   assert(push);

   const VkDescriptorImageInfo info_a = {
      .imageView = hk_image_view_to_handle(&view_a),
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkDescriptorImageInfo info_b = {
      .imageView = hk_image_view_to_handle(&view_b),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDescriptorImageInfo info_alias = {
      .imageView = hk_image_view_to_handle(&view_alias),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkDescriptorBufferInfo null_ubo = {
      .buffer = VK_NULL_HANDLE,
      .offset = 0,
      .range = VK_WHOLE_SIZE,
   };

   /* 1. Initial push writes sampled img_a + storage img_b. */
   const VkWriteDescriptorSet w_init[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &info_a,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &info_b,
      },
   };
   assert(hk_push_descriptor_set_update(push, layout, 2, w_init));
   assert(push->cs_img_bloom == (bloom_a | bloom_b));
   assert(push->cs_storage_img_bloom == bloom_b);
   assert(!push->cs_img_unsafe && !push->cs_storage_img_unsafe);

   /* 2. Partial UBO push preserves compute image blooms. */
   const VkWriteDescriptorSet w_ubo = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 2,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = &null_ubo,
   };
   assert(hk_push_descriptor_set_update(push, layout, 1, &w_ubo));
   assert(push->cs_img_bloom == (bloom_a | bloom_b));
   assert(push->cs_storage_img_bloom == bloom_b);

   /* 3. Pushing ALIAS_BIT storage image marks unsafe; full overwrite of both
    *    compute image bindings with clean optimal images resets blooms and
    *    clears unsafe. */
   const VkWriteDescriptorSet w_alias = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 1,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = &info_alias,
   };
   assert(hk_push_descriptor_set_update(push, layout, 1, &w_alias));
   assert(push->cs_img_unsafe && push->cs_storage_img_unsafe);

   const VkWriteDescriptorSet w_clean[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &info_b,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &info_a,
      },
   };
   assert(hk_push_descriptor_set_update(push, layout, 2, w_clean));
   assert(!push->cs_img_unsafe && !push->cs_storage_img_unsafe);
   assert(push->cs_img_bloom == (bloom_a | bloom_b));
   assert(push->cs_storage_img_bloom == bloom_a);

   /* 4. Layout with a compute-visible MUTABLE_EXT binding conservatively
    *    keeps cs_img_bloom/unsafe across same-layout updates, while switching
    *    to another layout clears them. */
   const VkDescriptorType mut_types[] = {
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   const VkMutableDescriptorTypeListEXT mut_lists[2] = {
      {.descriptorTypeCount = 0, .pDescriptorTypes = NULL},
      {.descriptorTypeCount = ARRAY_SIZE(mut_types),
       .pDescriptorTypes = mut_types},
   };
   const VkMutableDescriptorTypeCreateInfoEXT mut_ci = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = ARRAY_SIZE(mut_lists),
      .pMutableDescriptorTypeLists = mut_lists,
   };
   const VkDescriptorSetLayoutBinding mut_bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
   };
   const VkDescriptorSetLayoutCreateInfo mut_lci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &mut_ci,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(mut_bindings),
      .pBindings = mut_bindings,
   };
   VkDescriptorSetLayout mut_layout_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &mut_lci, NULL,
                                       &mut_layout_h) == VK_SUCCESS);
   struct hk_descriptor_set_layout *mut_layout =
      hk_descriptor_set_layout_from_handle(mut_layout_h);

   const VkWriteDescriptorSet w_mut_init[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &info_a,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &info_alias,
      },
   };
   assert(hk_push_descriptor_set_update(push, mut_layout, 2, w_mut_init));
   assert(push->cs_img_unsafe && push->cs_storage_img_unsafe);

   const VkWriteDescriptorSet w_mut_clean[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &info_b,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &info_b,
      },
   };
   assert(hk_push_descriptor_set_update(push, mut_layout, 2, w_mut_clean));
   assert(push->cs_img_unsafe && push->cs_storage_img_unsafe);

   assert(hk_push_descriptor_set_update(push, layout, 2, w_clean));
   assert(!push->cs_img_unsafe && !push->cs_storage_img_unsafe);
   assert(push->cs_img_bloom == (bloom_a | bloom_b));
   assert(push->cs_storage_img_bloom == bloom_a);

   free(push);
   vk_descriptor_set_layout_unref(&dev->vk, &mut_layout->vk);
   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
   vk_object_base_finish(&view_alias.vk.base);
   vk_object_base_finish(&view_b.vk.base);
   vk_object_base_finish(&view_a.vk.base);
   vk_object_base_finish(&img_alias.vk.base);
   vk_object_base_finish(&img_b.vk.base);
   vk_object_base_finish(&img_a.vk.base);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_push_immutable_samplers_and_layout_switch_zeroing(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);
   VkDevice vk_dev = hk_device_to_handle(dev);

   struct hk_rc_sampler hw_a = {.index = 7};
   struct hk_rc_sampler hw_b0 = {.index = 11};
   struct hk_rc_sampler hw_b1 = {.index = 12};
   struct hk_rc_sampler hw_c = {.index = 19};
   memset(&hw_a.key, 0x11, sizeof(hw_a.key));
   memset(&hw_b0.key, 0x22, sizeof(hw_b0.key));
   memset(&hw_b1.key, 0x33, sizeof(hw_b1.key));
   memset(&hw_c.key, 0x44, sizeof(hw_c.key));

   struct hk_sampler imm_a = {
      .plane_count = 1,
      .planes = {{.hw = &hw_a}},
      .lod_bias_fp16 = 0x3c00,
   };
   struct hk_sampler imm_b = {
      .plane_count = 2,
      .planes = {{.hw = &hw_b0}, {.hw = &hw_b1}},
      .has_border = true,
      .deferred_rgba4_border = false,
      .custom_border = {.uint32 = {0x3f800000u, 0x3f000000u, 0u, 0x3f800000u}},
   };
   /* Same shader-visible fields as imm_a (so vk.blake3 matches!), but
    * distinct hardware sampler index and key. */
   struct hk_sampler imm_c = {
      .plane_count = 1,
      .planes = {{.hw = &hw_c}},
      .lod_bias_fp16 = 0x3c00,
   };
   vk_object_base_init(&dev->vk, &imm_a.vk.base, VK_OBJECT_TYPE_SAMPLER);
   vk_object_base_init(&dev->vk, &imm_b.vk.base, VK_OBJECT_TYPE_SAMPLER);
   vk_object_base_init(&dev->vk, &imm_c.vk.base, VK_OBJECT_TYPE_SAMPLER);

   const VkSampler h_a = hk_sampler_to_handle(&imm_a);
   const VkSampler h_b = hk_sampler_to_handle(&imm_b);
   const VkSampler h_c = hk_sampler_to_handle(&imm_c);

   const VkDescriptorSetLayoutBinding imm_bindings_a[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &h_a},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
       VK_SHADER_STAGE_FRAGMENT_BIT, &h_b},
      {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
       NULL},
   };
   const VkDescriptorSetLayoutBinding imm_bindings_c[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &h_c},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
       VK_SHADER_STAGE_FRAGMENT_BIT, &h_b},
      {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
       NULL},
   };
   const VkDescriptorSetLayoutBinding plain_bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
       NULL},
   };

   struct hk_descriptor_set_layout *layout_a =
      create_layout(dev, imm_bindings_a, ARRAY_SIZE(imm_bindings_a));
   struct hk_descriptor_set_layout *layout_c =
      create_layout(dev, imm_bindings_c, ARRAY_SIZE(imm_bindings_c));
   struct hk_descriptor_set_layout *plain_layout =
      create_layout(dev, plain_bindings, ARRAY_SIZE(plain_bindings));

   /* Confirm layout_a and layout_c share shader-cache vk.blake3 while
    * differing in immutable_samplers_hash. */
   assert(memcmp(layout_a->vk.blake3, layout_c->vk.blake3,
                 sizeof(layout_a->vk.blake3)) == 0);
   assert(layout_a->immutable_samplers_hash != 0);
   assert(layout_c->immutable_samplers_hash != 0);
   assert(layout_a->immutable_samplers_hash !=
          layout_c->immutable_samplers_hash);
   assert(plain_layout->immutable_samplers_hash == 0);

   /* Build a reference pool-allocated descriptor set with layout_a and
    * layout_c to assert byte-for-byte parity with hk_descriptor_set_create(). */
   const VkDescriptorPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = 0,
      .maxSets = 0,
   };
   VkDescriptorPool ref_pool_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(vk_dev, &pool_ci, NULL, &ref_pool_h) ==
          VK_SUCCESS);
   struct hk_descriptor_pool *ref_pool =
      hk_descriptor_pool_from_handle(ref_pool_h);
   uint8_t *ref_mem = calloc(1, 4096);
   assert(ref_mem);
   struct agx_va ref_va = {.addr = UINT64_C(0x50000000), .size_B = 4096};
   struct agx_bo ref_bo = {.va = &ref_va, .size = 4096};
   ref_pool->bo = &ref_bo;
   ref_pool->mapped_ptr = ref_mem;

   VkDescriptorSetLayout ref_layouts[2] = {
      hk_descriptor_set_layout_to_handle(layout_a),
      hk_descriptor_set_layout_to_handle(layout_c),
   };
   VkDescriptorSet ref_sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   const VkDescriptorSetAllocateInfo ref_ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = ref_pool_h,
      .descriptorSetCount = 2,
      .pSetLayouts = ref_layouts,
   };
   assert(hk_AllocateDescriptorSets(vk_dev, &ref_ai, ref_sets) == VK_SUCCESS);
   struct hk_descriptor_set *ref_a = hk_descriptor_set_from_handle(ref_sets[0]);
   struct hk_descriptor_set *ref_c = hk_descriptor_set_from_handle(ref_sets[1]);

   struct hk_image img = {0};
   vk_object_base_init(&dev->vk, &img.vk.base, VK_OBJECT_TYPE_IMAGE);
   img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img.vk.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
   img.plane_count = 1;
   img.planes[0].addr = UINT64_C(0x12000000);

   struct hk_image_view view = {0};
   vk_object_base_init(&dev->vk, &view.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view.vk.image = &img.vk;
   view.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   view.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view.plane_count = 1;
   memset(&view.planes[0].sampled, 0x3c, sizeof(view.planes[0].sampled));
   view.planes[0].sampled_heap_index = 42;

   struct hk_buffer ubo = {0};
   vk_object_base_init(&dev->vk, &ubo.vk.base, VK_OBJECT_TYPE_BUFFER);
   ubo.vk.base.device = &dev->vk;
   ubo.vk.device_address = UINT64_C(0x34000000);
   ubo.vk.size = 256;

   const VkDescriptorBufferInfo ubo_info = {
      .buffer = hk_buffer_to_handle(&ubo),
      .offset = 0,
      .range = 256,
   };
   const VkWriteDescriptorSet w_ubo_b2 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 2,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = &ubo_info,
   };
   const VkWriteDescriptorSet w_ubo_b1 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 1,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = &ubo_info,
   };

   struct canaried_push_set *push = malloc(sizeof(*push));
   assert(push);
   memset(push, CANARY, sizeof(*push));

   /* 1. First push on layout_a writing ONLY binding 2 (UBO) must initialize
    *    bindings 0 and 1 immutable samplers byte-for-byte identically to
    *    hk_descriptor_set_create(), and leave bytes past size as CANARY. */
   assert(hk_push_descriptor_set_update(&push->set, layout_a, 1, &w_ubo_b2));
   assert(push->set.data_dirty);
   assert(memcmp(push->set.data + layout_a->binding[0].offset,
                 (const uint8_t *)ref_a->mapped_ptr + layout_a->binding[0].offset,
                 layout_a->binding[0].stride) == 0);
   assert(memcmp(push->set.data + layout_a->binding[1].offset,
                 (const uint8_t *)ref_a->mapped_ptr + layout_a->binding[1].offset,
                 layout_a->binding[1].stride) == 0);
   for (uint32_t i = push->set.size; i < sizeof(push->set.data); ++i)
      assert(push->set.data[i] == CANARY);
   for (uint32_t i = 0; i < sizeof(push->after); ++i)
      assert(push->after[i] == CANARY);

   /* 2. Steady-state same-layout fast path: re-pushing identical UBO keeps
    *    data_dirty false and preserves immutable samplers. Pushing an image
    *    view to binding 1 then re-pushing binding 2 preserves the view too. */
   push->set.data_dirty = false;
   assert(hk_push_descriptor_set_update(&push->set, layout_a, 1, &w_ubo_b2));
   assert(!push->set.data_dirty);
   assert(memcmp(push->set.data + layout_a->binding[0].offset,
                 (const uint8_t *)ref_a->mapped_ptr + layout_a->binding[0].offset,
                 layout_a->binding[0].stride) == 0);

   const VkDescriptorImageInfo view_info = {
      .imageView = hk_image_view_to_handle(&view),
   };
   const VkWriteDescriptorSet w_cis_b1 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 1,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &view_info,
   };
   assert(hk_push_descriptor_set_update(&push->set, layout_a, 1, &w_cis_b1));
   uint8_t saved_b1[HK_MAX_DESCRIPTOR_SIZE];
   assert(layout_a->binding[1].stride <= sizeof(saved_b1));
   memcpy(saved_b1, push->set.data + layout_a->binding[1].offset,
          layout_a->binding[1].stride);
   assert(memcmp(saved_b1,
                 (const uint8_t *)ref_a->mapped_ptr + layout_a->binding[1].offset,
                 layout_a->binding[1].stride) != 0);
   push->set.data_dirty = false;
   assert(hk_push_descriptor_set_update(&push->set, layout_a, 1, &w_ubo_b2));
   assert(!push->set.data_dirty);
   assert(memcmp(push->set.data + layout_a->binding[1].offset, saved_b1,
                 layout_a->binding[1].stride) == 0);

   /* 3. Switching from layout_a to layout_c (identical vk.blake3, different
    *    immutable sampler heap index) must refresh binding 0 to imm_c and
    *    zero stale image view bytes in binding 1 back to imm_b + null tex. */
   push->set.data_dirty = false;
   assert(hk_push_descriptor_set_update(&push->set, layout_c, 1, &w_ubo_b2));
   assert(push->set.data_dirty);
   assert(memcmp(push->set.data + layout_c->binding[0].offset,
                 (const uint8_t *)ref_c->mapped_ptr + layout_c->binding[0].offset,
                 layout_c->binding[0].stride) == 0);
   assert(memcmp(push->set.data + layout_c->binding[0].offset,
                 (const uint8_t *)ref_a->mapped_ptr + layout_a->binding[0].offset,
                 layout_a->binding[0].stride) != 0);
   assert(memcmp(push->set.data + layout_c->binding[1].offset,
                 (const uint8_t *)ref_c->mapped_ptr + layout_c->binding[1].offset,
                 layout_c->binding[1].stride) == 0);

   /* 4. Switching to plain_layout and writing ONLY binding 1 (UBO) must zero
    *    binding 0 completely (no stale immutable sampler bytes left behind). */
   assert(hk_push_descriptor_set_update(&push->set, plain_layout, 1,
                                        &w_ubo_b1));
   assert(push->set.data_dirty);
   for (uint32_t i = 0; i < plain_layout->binding[0].stride; ++i)
      assert(push->set.data[plain_layout->binding[0].offset + i] == 0);

   /* 5. Template update path: switching back from plain_layout to layout_a
    *    updating only binding 2 initializes immutable samplers identically. */
   struct {
      struct vk_descriptor_update_template tmpl;
      struct vk_descriptor_template_entry entries[1];
   } ubo_tmpl = {0};
   ubo_tmpl.tmpl.entry_count = 1;
   ubo_tmpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .binding = 2,
      .array_element = 0,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(VkDescriptorBufferInfo),
   };
   assert(hk_push_descriptor_set_update_template(&push->set, layout_a,
                                                 &ubo_tmpl.tmpl, &ubo_info));
   assert(push->set.data_dirty);
   assert(memcmp(push->set.data + layout_a->binding[0].offset,
                 (const uint8_t *)ref_a->mapped_ptr + layout_a->binding[0].offset,
                 layout_a->binding[0].stride) == 0);
   assert(memcmp(push->set.data + layout_a->binding[1].offset,
                 (const uint8_t *)ref_a->mapped_ptr + layout_a->binding[1].offset,
                 layout_a->binding[1].stride) == 0);

   /* 6. Meta save/restore must preserve immutable_samplers_hash so a partial
    *    push after hk_meta_end() does not see a spurious hash_changed and wipe
    *    previously pushed descriptors in other bindings. */
   assert(hk_push_descriptor_set_update(&push->set, layout_a, 1, &w_cis_b1));
   assert(memcmp(push->set.data + layout_a->binding[1].offset, saved_b1,
                 layout_a->binding[1].stride) == 0);

   struct hk_cmd_buffer *meta_cmd = calloc(1, sizeof(*meta_cmd));
   assert(meta_cmd);
   meta_cmd->vk.base.device = &dev->vk;
   meta_cmd->state.cs.descriptors.push[0] = &push->set;
   meta_cmd->state.cs.descriptors.push_active = BITFIELD_BIT(0);
   struct hk_meta_save save = {0};
   hk_meta_begin(meta_cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);

   /* Meta pushes an unrelated layout with immutable_samplers_hash == 0. */
   assert(hk_push_descriptor_set_update(&push->set, plain_layout, 1,
                                        &w_ubo_b1));
   assert(push->set.immutable_samplers_hash == 0);

   hk_meta_end(meta_cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
   assert(push->set.immutable_samplers_hash ==
          layout_a->immutable_samplers_hash);

   /* Partial update of binding 2 under layout_a must preserve binding 1. */
   assert(hk_push_descriptor_set_update(&push->set, layout_a, 1, &w_ubo_b2));
   assert(memcmp(push->set.data + layout_a->binding[1].offset, saved_b1,
                 layout_a->binding[1].stride) == 0);

   util_dynarray_fini(&meta_cmd->meta_push_saves);
   free(meta_cmd);

   /* 7. hk_copy_push_descriptor_set() must preserve every push-descriptor
    *    image/alias/unsafe metadata field across hk_meta_begin()/hk_meta_end(),
    *    both when push set 0 is active AND when a regular set 0 is bound
    *    alongside an allocated push[0]. */
   {
      struct hk_cmd_buffer *mcmd = calloc(1, sizeof(*mcmd));
      assert(mcmd);
      mcmd->vk.base.device = &dev->vk;
      mcmd->state.cs.descriptors.push[0] = &push->set;

      struct hk_image dummy_att_a = {0}, dummy_att_b = {0};
      push->set.vs_img_bloom = UINT64_C(0x1111);
      push->set.gfx_img_bloom = UINT64_C(0x2222);
      push->set.gfx_img_alias_bloom = UINT64_C(0x3333);
      push->set.cs_img_bloom = UINT64_C(0x4444);
      push->set.cs_storage_img_bloom = UINT64_C(0x5555);
      push->set.vs_img_alias_state = 10;
      push->set.gfx_img_alias_state = 11;
      push->set.cs_img_alias_state = 12;
      push->set.cs_storage_img_alias_state = 13;
      push->set.vs_img_unsafe = true;
      push->set.gfx_img_unsafe = true;
      push->set.gfx_img_alias_unsafe = true;
      push->set.cs_img_unsafe = true;
      push->set.cs_storage_img_unsafe = true;
      push->set.gfx_img_view_bloom = UINT64_C(0x6666);
      push->set.gfx_att_imgs[0] = &dummy_att_a.vk;
      push->set.gfx_att_imgs[1] = &dummy_att_b.vk;
      push->set.gfx_att_img_count = 2;
      push->set.gfx_img_view_unsafe = true;
      push->set.has_alias_fd = true;
      push->set.has_sparse_residency_writable_buf = true;
      push->set.has_minmax_sampler = true;
      push->set.border_sampler_flags = HK_BORDER_SAMPLER_CUSTOM;

      /* 7a. Active push set 0 across different-layout meta push. */
      mcmd->state.cs.descriptors.push_active = BITFIELD_BIT(0);
      struct hk_meta_save msave = {0};
      hk_meta_begin(mcmd, &msave, VK_PIPELINE_BIND_POINT_COMPUTE);
      assert(hk_push_descriptor_set_update(&push->set, plain_layout, 1,
                                           &w_ubo_b1));
      assert(push->set.cs_storage_img_alias_state == HK_VS_IMG_ALIAS_NONE);
      assert(push->set.cs_img_alias_state == HK_VS_IMG_ALIAS_NONE);
      assert(push->set.vs_img_alias_state == HK_VS_IMG_ALIAS_NONE);
      assert(push->set.gfx_img_alias_state == HK_VS_IMG_ALIAS_NONE);
      assert(push->set.cs_storage_img_bloom == 0);
      assert(!push->set.cs_storage_img_unsafe);
      assert(!push->set.has_alias_fd);
      assert(!push->set.has_sparse_residency_writable_buf);
      assert(!push->set.has_minmax_sampler);
      assert(push->set.border_sampler_flags == 0);

      hk_meta_end(mcmd, &msave, VK_PIPELINE_BIND_POINT_COMPUTE);
      assert(push->set.vs_img_bloom == UINT64_C(0x1111));
      assert(push->set.gfx_img_bloom == UINT64_C(0x2222));
      assert(push->set.gfx_img_alias_bloom == UINT64_C(0x3333));
      assert(push->set.cs_img_bloom == UINT64_C(0x4444));
      assert(push->set.cs_storage_img_bloom == UINT64_C(0x5555));
      assert(push->set.vs_img_alias_state == 10);
      assert(push->set.gfx_img_alias_state == 11);
      assert(push->set.cs_img_alias_state == 12);
      assert(push->set.cs_storage_img_alias_state == 13);
      assert(push->set.vs_img_unsafe);
      assert(push->set.gfx_img_unsafe);
      assert(push->set.gfx_img_alias_unsafe);
      assert(push->set.cs_img_unsafe);
      assert(push->set.cs_storage_img_unsafe);
      assert(push->set.gfx_img_view_bloom == UINT64_C(0x6666));
      assert(push->set.gfx_att_img_count == 2);
      assert(push->set.gfx_att_imgs[0] == &dummy_att_a.vk);
      assert(push->set.gfx_att_imgs[1] == &dummy_att_b.vk);
      assert(push->set.gfx_img_view_unsafe);
      assert(push->set.has_alias_fd);
      assert(push->set.has_sparse_residency_writable_buf);
      assert(push->set.has_minmax_sampler);
      assert(push->set.border_sampler_flags == HK_BORDER_SAMPLER_CUSTOM);

      /* 7b. Regular set 0 bound alongside saved push[0]: hk_meta_end() must
       *     still restore push[0] metadata intact instead of leaving meta's
       *     cleared state behind. */
      mcmd->state.cs.descriptors.push_active = 0;
      mcmd->state.cs.descriptors.sets[0] = ref_a;
      mcmd->state.cs.descriptors.bound_sets_mask = BITFIELD_BIT(0);
      memset(&msave, 0, sizeof(msave));
      hk_meta_begin(mcmd, &msave, VK_PIPELINE_BIND_POINT_COMPUTE);
      assert(hk_push_descriptor_set_update(&push->set, plain_layout, 1,
                                           &w_ubo_b1));
      assert(push->set.cs_storage_img_alias_state == HK_VS_IMG_ALIAS_NONE);
      hk_meta_end(mcmd, &msave, VK_PIPELINE_BIND_POINT_COMPUTE);
      assert(mcmd->state.cs.descriptors.sets[0] == ref_a);
      assert(push->set.cs_storage_img_alias_state == 13);
      assert(push->set.cs_img_alias_state == 12);
      assert(push->set.cs_storage_img_bloom == UINT64_C(0x5555));
      assert(push->set.has_alias_fd);
      assert(push->set.has_sparse_residency_writable_buf);

      util_dynarray_fini(&mcmd->meta_push_saves);
      free(mcmd);
   }

   free(push);
   ref_pool->bo = NULL;
   ref_pool->mapped_ptr = NULL;
   hk_DestroyDescriptorPool(vk_dev, ref_pool_h, NULL);
   free(ref_mem);
   vk_descriptor_set_layout_unref(&dev->vk, &plain_layout->vk);
   vk_descriptor_set_layout_unref(&dev->vk, &layout_c->vk);
   vk_descriptor_set_layout_unref(&dev->vk, &layout_a->vk);
   vk_object_base_finish(&ubo.vk.base);
   vk_object_base_finish(&view.vk.base);
   vk_object_base_finish(&img.vk.base);
   vk_object_base_finish(&imm_c.vk.base);
   vk_object_base_finish(&imm_b.vk.base);
   vk_object_base_finish(&imm_a.vk.base);
   finish_minimal_device(instance, pdev, dev);
}

static void
check_push_mutable_coverage(enum agx_chip chip)
{
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   init_minimal_device(chip, &instance, &pdev, &dev);

   struct hk_image img_a = {0}, img_b = {0};
   vk_object_base_init(&dev->vk, &img_a.vk.base, VK_OBJECT_TYPE_IMAGE);
   img_a.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img_a.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img_a.vk.usage =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   img_a.plane_count = 1;
   img_a.planes[0].addr = UINT64_C(0x10000000);

   vk_object_base_init(&dev->vk, &img_b.vk.base, VK_OBJECT_TYPE_IMAGE);
   img_b.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   img_b.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   img_b.vk.usage =
      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   img_b.plane_count = 1;
   img_b.planes[0].addr = UINT64_C(0x20000000);

   struct hk_image_view view_a = {0}, view_b = {0};
   vk_object_base_init(&dev->vk, &view_a.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view_a.vk.image = &img_a.vk;
   view_a.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   view_a.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view_a.plane_count = 1;
   memset(&view_a.planes[0].sampled, 0x11, sizeof(view_a.planes[0].sampled));
   view_a.planes[0].sampled_heap_index = 1;

   vk_object_base_init(&dev->vk, &view_b.vk.base, VK_OBJECT_TYPE_IMAGE_VIEW);
   view_b.vk.image = &img_b.vk;
   view_b.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   view_b.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   view_b.plane_count = 1;
   memset(&view_b.planes[0].sampled, 0x22, sizeof(view_b.planes[0].sampled));
   view_b.planes[0].sampled_heap_index = 2;

   struct hk_buffer_view bview = {0};
   vk_object_base_init(&dev->vk, &bview.vk.base, VK_OBJECT_TYPE_BUFFER_VIEW);
   bview.sampled_heap_index = 5;

   struct hk_rc_sampler hw0 = {.index = 2}, hw1 = {.index = 3};
   struct hk_sampler samp_mm_border = {
      .plane_count = 2,
      .planes = {{.hw = &hw0}, {.hw = &hw1}},
      .minmax_flags = HK_SAMPLER_REDUCTION_MODE_MIN,
      .has_border = true,
      .deferred_rgba4_border = false,
   };
   struct hk_sampler samp_plain = {
      .plane_count = 1,
      .planes = {{.hw = &hw0}},
   };
   vk_object_base_init(&dev->vk, &samp_mm_border.vk.base,
                       VK_OBJECT_TYPE_SAMPLER);
   vk_object_base_init(&dev->vk, &samp_plain.vk.base, VK_OBJECT_TYPE_SAMPLER);

   struct hk_buffer ubo = {0};
   vk_object_base_init(&dev->vk, &ubo.vk.base, VK_OBJECT_TYPE_BUFFER);
   ubo.vk.base.device = &dev->vk;
   ubo.vk.device_address = UINT64_C(0x40000000);
   ubo.vk.size = 256;

   const VkDescriptorType mut_types[] = {
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
   };
   const VkMutableDescriptorTypeListEXT mut_lists[] = {
      {
         .descriptorTypeCount = ARRAY_SIZE(mut_types),
         .pDescriptorTypes = mut_types,
      },
      {0},
   };
   const VkMutableDescriptorTypeCreateInfoEXT mut_ci = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = ARRAY_SIZE(mut_lists),
      .pMutableDescriptorTypeLists = mut_lists,
   };
   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2,
       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
   };
   const VkDescriptorSetLayoutCreateInfo lci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &mut_ci,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = ARRAY_SIZE(bindings),
      .pBindings = bindings,
   };
   VkDescriptorSetLayout lh = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(dev), &lci, NULL,
                                       &lh) == VK_SUCCESS);
   struct hk_descriptor_set_layout *mut_layout =
      hk_descriptor_set_layout_from_handle(lh);

   struct hk_push_descriptor_set *push = calloc(1, sizeof(*push));
   assert(push);

   const VkDescriptorImageInfo img_a_info = {
      .imageView = hk_image_view_to_handle(&view_a),
   };
   const VkDescriptorImageInfo img_b_info = {
      .imageView = hk_image_view_to_handle(&view_b),
   };
   const VkDescriptorImageInfo mm_info = {
      .sampler = hk_sampler_to_handle(&samp_mm_border),
   };
   const VkDescriptorImageInfo plain_info = {
      .sampler = hk_sampler_to_handle(&samp_plain),
   };
   const VkDescriptorBufferInfo ubo_info[2] = {
      {.buffer = hk_buffer_to_handle(&ubo), .offset = 0, .range = 128},
      {.buffer = hk_buffer_to_handle(&ubo), .offset = 128, .range = 128},
   };

   /* 1. Seed mutable binding 0: elem 0 = SAMPLED_IMAGE (view_a),
    *    elem 1 = SAMPLER (minmax + custom border). */
   const VkWriteDescriptorSet seed_writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &img_a_info,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .dstArrayElement = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .pImageInfo = &mm_info,
      },
   };
   assert(hk_push_descriptor_set_update(push, mut_layout, 2, seed_writes));
   const uint64_t bloom_a = hk_sync_image_bloom(img_a.planes[0].addr);
   const uint64_t bloom_b = hk_sync_image_bloom(img_b.planes[0].addr);
   assert(push->vs_img_bloom == bloom_a);
   assert(push->gfx_img_bloom == bloom_a);
   assert(push->gfx_img_view_bloom == bloom_a);
   assert(push->gfx_att_img_count == 1 && push->gfx_att_imgs[0] == &img_a.vk);
   assert(push->has_minmax_sampler);
   assert((push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   /* 2. Partial push updating ONLY binding 1 (UBO) must preserve ALL hazard
    *    blooms and sampler flags belonging to mutable binding 0. */
   const VkWriteDescriptorSet w_ubo = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 1,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = &ubo_info[0],
   };
   assert(hk_push_descriptor_set_update(push, mut_layout, 1, &w_ubo));
   assert(push->vs_img_bloom == bloom_a);
   assert(push->gfx_img_bloom == bloom_a);
   assert(push->gfx_img_view_bloom == bloom_a);
   assert(push->gfx_att_img_count == 1 && push->gfx_att_imgs[0] == &img_a.vk);
   assert(push->has_minmax_sampler);
   assert((push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   /* 3. Partial overwrite of mutable binding 0 (only elem 0 with UBO) must
    *    NOT wipe elem 1's sampler flags or blooms. */
   const VkWriteDescriptorSet w_mut_partial = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = &ubo_info[0],
   };
   assert(hk_push_descriptor_set_update(push, mut_layout, 1, &w_mut_partial));
   assert(push->vs_img_bloom == bloom_a);
   assert(push->gfx_img_bloom == bloom_a);
   assert(push->has_minmax_sampler);
   assert((push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   /* 4. Write to mutable binding 0 with NULL payload must NOT count as
    *    covering the binding. */
   const VkWriteDescriptorSet w_mut_null = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = NULL,
   };
   assert(hk_push_descriptor_set_update(push, mut_layout, 1, &w_mut_null));
   assert(push->vs_img_bloom == bloom_a);
   assert(push->has_minmax_sampler);
   assert((push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   /* 5. Full concrete overwrite of mutable binding 0 (elem 0..1 with UBOs)
    *    cleanly prunes stale image blooms and minmax/border flags. */
   const VkWriteDescriptorSet w_mut_full_ubo = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = ubo_info,
   };
   assert(hk_push_descriptor_set_update(push, mut_layout, 1, &w_mut_full_ubo));
   assert(push->vs_img_bloom == 0);
   assert(push->gfx_img_bloom == 0);
   assert(push->gfx_img_view_bloom == 0);
   assert(push->gfx_att_img_count == 0);
   assert(!push->has_minmax_sampler);
   assert(push->border_sampler_flags == 0);

   /* 6. Overwriting a mutable binding with a new image (view_b) + plain
    *    sampler replaces bloom_a with bloom_b and clears minmax/border. */
   assert(hk_push_descriptor_set_update(push, mut_layout, 2, seed_writes));
   const VkWriteDescriptorSet replace_writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &img_b_info,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = 0,
         .dstArrayElement = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .pImageInfo = &plain_info,
      },
   };
   assert(hk_push_descriptor_set_update(push, mut_layout, 2, replace_writes));
   assert(push->vs_img_bloom == bloom_b);
   assert(push->gfx_img_bloom == bloom_b);
   assert(push->gfx_att_img_count == 1 && push->gfx_att_imgs[0] == &img_b.vk);
   assert(!push->has_minmax_sampler);
   assert(push->border_sampler_flags == 0);

   /* 7. Texel buffer in mutable binding sets *_unsafe, preserved across
    *    partial UBO push, cleared on full buffer overwrite. */
   const VkBufferView bv_h = hk_buffer_view_to_handle(&bview);
   const VkWriteDescriptorSet w_mut_texel = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      .pTexelBufferView = &bv_h,
   };
   assert(hk_push_descriptor_set_update(push, mut_layout, 1, &w_mut_texel));
   assert(push->vs_img_unsafe && push->gfx_img_unsafe);
   assert(hk_push_descriptor_set_update(push, mut_layout, 1, &w_ubo));
   assert(push->vs_img_unsafe && push->gfx_img_unsafe);
   assert(hk_push_descriptor_set_update(push, mut_layout, 1, &w_mut_full_ubo));
   assert(!push->vs_img_unsafe && !push->gfx_img_unsafe);

   /* 8. Template update path: partial UBO / partial mutable push preserves
    *    blooms & sampler flags; full mutable concrete overwrite prunes them. */
   assert(hk_push_descriptor_set_update(push, mut_layout, 2, seed_writes));
   assert(push->vs_img_bloom == bloom_a && push->gfx_img_bloom == bloom_a);
   assert(push->has_minmax_sampler &&
          (push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   struct {
      struct vk_descriptor_update_template tmpl;
      struct vk_descriptor_template_entry entries[1];
   } ubo_tmpl = {0}, partial_mut_tmpl = {0}, full_mut_tmpl = {0};

   ubo_tmpl.tmpl.entry_count = 1;
   ubo_tmpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .binding = 1,
      .array_element = 0,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(VkDescriptorBufferInfo),
   };
   assert(hk_push_descriptor_set_update_template(push, mut_layout,
                                                 &ubo_tmpl.tmpl, &ubo_info[0]));
   assert(push->vs_img_bloom == bloom_a && push->gfx_img_bloom == bloom_a);
   assert(push->has_minmax_sampler &&
          (push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   partial_mut_tmpl.tmpl.entry_count = 1;
   partial_mut_tmpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .binding = 0,
      .array_element = 0,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(VkDescriptorBufferInfo),
   };
   assert(hk_push_descriptor_set_update_template(push, mut_layout,
                                                 &partial_mut_tmpl.tmpl,
                                                 &ubo_info[0]));
   assert(push->vs_img_bloom == bloom_a && push->gfx_img_bloom == bloom_a);
   assert(push->has_minmax_sampler &&
          (push->border_sampler_flags & HK_BORDER_SAMPLER_CUSTOM) != 0);

   full_mut_tmpl.tmpl.entry_count = 1;
   full_mut_tmpl.entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .binding = 0,
      .array_element = 0,
      .array_count = 2,
      .offset = 0,
      .stride = sizeof(VkDescriptorBufferInfo),
   };
   assert(hk_push_descriptor_set_update_template(push, mut_layout,
                                                 &full_mut_tmpl.tmpl,
                                                 ubo_info));
   assert(push->vs_img_bloom == 0 && push->gfx_img_bloom == 0);
   assert(push->gfx_att_img_count == 0);
   assert(!push->has_minmax_sampler && push->border_sampler_flags == 0);

   free(push);
   vk_descriptor_set_layout_unref(&dev->vk, &mut_layout->vk);
   vk_object_base_finish(&ubo.vk.base);
   vk_object_base_finish(&samp_plain.vk.base);
   vk_object_base_finish(&samp_mm_border.vk.base);
   vk_object_base_finish(&bview.vk.base);
   vk_object_base_finish(&view_b.vk.base);
   vk_object_base_finish(&view_a.vk.base);
   vk_object_base_finish(&img_b.vk.base);
   vk_object_base_finish(&img_a.vk.base);
   finish_minimal_device(instance, pdev, dev);
}

int
main(int argc, char **argv)
{
   const char *only = argc > 1 ? argv[1] : NULL;
   struct vk_ycbcr_conversion conversion = {
      .state.format = VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
   };
   vk_object_base_init(NULL, &conversion.base,
                       VK_OBJECT_TYPE_SAMPLER_YCBCR_CONVERSION);
   struct hk_rc_sampler hw[2] = {{.index = 1}, {.index = 2}};

   /* A converting sampler takes up to two hardware samplers (hk_sampler.c);
    * both counts reach every plane of the binding. */
   struct hk_sampler samplers[2];
   for (unsigned i = 0; i < 2; ++i) {
      samplers[i] = (struct hk_sampler){
         .plane_count = i + 1,
         .planes = {{.hw = &hw[0]}, {.hw = &hw[1]}},
      };
      vk_object_base_init(NULL, &samplers[i].vk.base, VK_OBJECT_TYPE_SAMPLER);
      samplers[i].vk.ycbcr_conversion = &conversion;
      samplers[i].ycbcr = conversion.state;
   }

   const enum agx_chip chips[] = {AGX_CHIP_G13G, AGX_CHIP_G14G, AGX_CHIP_G15G,
                                  AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17C,
                                  AGX_CHIP_G18G};
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      if (!only || strcmp(only, "push-size") == 0)
         check_chip(chips[i], samplers);
      if (!only || strcmp(only, "push-inline") == 0)
         check_push_inline_uniform_and_empty_writes(chips[i]);
      if (!only || strcmp(only, "offset-wrap") == 0)
         check_desc_offset_wraparound(chips[i]);
      if (!only || strcmp(only, "pool-overflow") == 0)
         check_pool_and_variable_set_size_overflow(chips[i]);
      if (!only || strcmp(only, "dynamic-oob") == 0)
         check_dynamic_buffer_bounds(chips[i]);
      if (!only || strcmp(only, "binding-and-var-oob") == 0)
         check_binding_and_var_count_oob(chips[i]);
      if (!only || strcmp(only, "null-and-getdesc") == 0)
         check_null_write_and_get_descriptor_bounds(chips[i]);
      if (!only || strcmp(only, "storage-backing-stale") == 0)
         check_storage_backing_cross_binding_invalidation(chips[i]);
      if (!only || strcmp(only, "memsize-and-push-template") == 0)
         check_memsize_overflow_and_push_template_dyn(chips[i]);
      if (!only || strcmp(only, "g18g-table-slice") == 0)
         check_g18g_table_descriptor_slice(chips[i]);
      if (!only || strcmp(only, "push-image-tracking") == 0)
         check_push_descriptor_image_tracking(chips[i]);
      if (!only || strcmp(only, "push-coverage-pruning") == 0)
         check_push_coverage_pruning(chips[i]);
      if (!only || strcmp(only, "push-template-dedup") == 0)
         check_push_template_per_entry_dirty_tracking(chips[i]);
      if (!only || strcmp(only, "push-cs-image-bloom") == 0)
         check_push_cs_image_bloom_tracking(chips[i]);
      if (!only || strcmp(only, "push-imm-zeroing") == 0)
         check_push_immutable_samplers_and_layout_switch_zeroing(chips[i]);
      if (!only || strcmp(only, "push-mutable-coverage") == 0)
         check_push_mutable_coverage(chips[i]);
   }

   printf("PASS: push descriptor size/inline/offset-wrap and descriptor set "
          "bounds/backing/overflow checks on %zu chips\n",
          ARRAY_SIZE(chips));
   return 0;
}
