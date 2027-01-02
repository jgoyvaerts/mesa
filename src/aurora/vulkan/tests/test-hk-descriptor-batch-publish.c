/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify byte-for-byte descriptor parity, zero cache ops for uncached pools /
 * push descriptors / vkGetDescriptorEXT, and exact dc civac publication for
 * CPU-cached (AGX_BO_WRITEBACK) descriptor pools across AGX2, Gen9, and Gen10.
 */
#undef NDEBUG
#include "agx_nir.h"
#include "hk_buffer.h"
#include "hk_buffer_view.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_descriptor_table.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "hk_sync.h"
#include "util/blob.h"
#include "vk_acceleration_structure.h"
#include "vk_instance.h"
#include "vk_ycbcr_conversion.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_FLUSHES 32

struct flush_rec {
   const void *start;
   size_t size;
};

static struct flush_rec flushes[MAX_FLUSHES];
static unsigned flush_count;
static unsigned fence_count;

void __wrap_util_flush_inval_range_no_fence(void *start, size_t size);
void
__wrap_util_flush_inval_range_no_fence(void *start, size_t size)
{
   if (flush_count < MAX_FLUSHES) {
      flushes[flush_count].start = start;
      flushes[flush_count].size = size;
   }
   flush_count++;
}

void __wrap_util_flush_inval_range(void *start, size_t size);
void
__wrap_util_flush_inval_range(void *start, size_t size)
{
   if (flush_count < MAX_FLUSHES) {
      flushes[flush_count].start = start;
      flushes[flush_count].size = size;
   }
   flush_count++;
   fence_count++;
}

void __wrap_util_post_flush_fence(void);
void
__wrap_util_post_flush_fence(void)
{
   fence_count++;
}

static void
reset_flushes(void)
{
   flush_count = 0;
   fence_count = 0;
   memset(flushes, 0, sizeof(flushes));
}

static bool
flushes_cover(const void *base, size_t len)
{
   uintptr_t lo = (uintptr_t)base;
   const uintptr_t hi = lo + len;
   bool advanced = true;
   while (lo < hi && advanced) {
      advanced = false;
      for (unsigned i = 0; i < flush_count && i < MAX_FLUSHES; ++i) {
         const uintptr_t s = (uintptr_t)flushes[i].start;
         const uintptr_t e = s + flushes[i].size;
         if (s <= lo && lo < e) {
            lo = e;
            advanced = true;
         }
      }
   }
   return lo >= hi;
}

/* Bytes that a write must leave alone are filled with this first. */
#define UNWRITTEN 0xdd

/* Check that only the first written_B bytes of each slot were written. */
static void
assert_slot_gaps_unwritten(const uint8_t *slots, unsigned count,
                           uint32_t stride, uint32_t written_B)
{
   for (unsigned i = 0; i < count; ++i) {
      for (uint32_t b = written_B; b < stride; ++b)
         assert(slots[(size_t)i * stride + b] == UNWRITTEN);
   }
}

struct test_env {
   struct vk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_image img;
   struct hk_image_view views_1p[4];
   struct hk_image_view views_3p[4];
   struct hk_rc_sampler rc_samplers[4];
   struct hk_sampler samplers_1p[4];
   struct hk_sampler samplers_ycbcr[4];
   struct vk_ycbcr_conversion ycbcr;
   struct hk_buffer buffers[4];
   struct hk_buffer_view bviews[4];
   struct vk_acceleration_structure accels[4];
};

static void
fill_pattern(void *ptr, size_t size, uint8_t seed)
{
   uint8_t *p = ptr;
   for (size_t i = 0; i < size; ++i)
      p[i] = (uint8_t)(seed + i * 13);
}

static struct test_env *
create_env(enum agx_chip chip, bool m5_native_as)
{
   struct test_env *e = calloc(1, sizeof(*e));
   assert(e);

   vk_object_base_init(NULL, &e->instance.base, VK_OBJECT_TYPE_INSTANCE);
   e->instance.base.client_visible = true;
   list_inithead(&e->instance.debug_utils.callbacks);
   list_inithead(&e->instance.debug_report.callbacks);
   e->pdev.vk.instance = &e->instance;
   e->pdev.dev.chip = chip;
   vk_object_base_init(NULL, &e->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   e->dev.vk.physical = &e->pdev.vk;
   e->dev.dev.chip = chip;
   e->dev.m5_native_as = m5_native_as;
   e->dev.vk.alloc = *vk_default_allocator();
   vk_object_base_init(&e->dev.vk, &e->dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   e->img.vk.samples = VK_SAMPLE_COUNT_1_BIT;

   e->ycbcr.state.format = VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
   vk_object_base_init(NULL, &e->ycbcr.base,
                       VK_OBJECT_TYPE_SAMPLER_YCBCR_CONVERSION);

   for (unsigned i = 0; i < 4; ++i) {
      e->rc_samplers[i].index = 10 + i;
      fill_pattern(&e->rc_samplers[i].key, sizeof(e->rc_samplers[i].key),
                   0x10 + i);

      vk_object_base_init(&e->dev.vk, &e->samplers_1p[i].vk.base,
                          VK_OBJECT_TYPE_SAMPLER);
      e->samplers_1p[i].plane_count = 1;
      e->samplers_1p[i].planes[0].hw = &e->rc_samplers[i];
      e->samplers_1p[i].lod_bias_fp16 = 0x3c00 + i;
      e->samplers_1p[i].mip_lod_bias = 0.25f * (float)i;

      vk_object_base_init(&e->dev.vk, &e->samplers_ycbcr[i].vk.base,
                          VK_OBJECT_TYPE_SAMPLER);
      e->samplers_ycbcr[i].plane_count = 1;
      e->samplers_ycbcr[i].planes[0].hw = &e->rc_samplers[i];
      e->samplers_ycbcr[i].vk.ycbcr_conversion = &e->ycbcr;
      e->samplers_ycbcr[i].ycbcr = e->ycbcr.state;

      vk_object_base_init(&e->dev.vk, &e->views_1p[i].vk.base,
                          VK_OBJECT_TYPE_IMAGE_VIEW);
      e->views_1p[i].vk.image = &e->img.vk;
      e->views_1p[i].vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      e->views_1p[i].vk.swizzle = (VkComponentMapping){
         .r = VK_COMPONENT_SWIZZLE_R,
         .g = VK_COMPONENT_SWIZZLE_G,
         .b = VK_COMPONENT_SWIZZLE_B,
         .a = VK_COMPONENT_SWIZZLE_A,
      };
      e->views_1p[i].plane_count = 1;
      e->views_1p[i].sampled_min_lod_fp16 = 0x1000 + i;
      e->views_1p[i].sampled_min_lod_uint16 = 1 + i;
      e->views_1p[i].planes[0].sampled_heap_index = 100 + i;
      e->views_1p[i].planes[0].input_heap_index = 200 + i;
      e->views_1p[i].planes[0].storage_heap_index = 300 + i;
      e->views_1p[i].planes[0].storage_pbe_valid = true;
      e->views_1p[i].planes[0].storage_atomic_sw = UINT64_C(0x1122334455660000) + i;
      for (unsigned w = 0; w < 4; ++w)
         e->views_1p[i].planes[0].storage_window[w] = 0x400 + i * 4 + w;
      fill_pattern(&e->views_1p[i].planes[0].sampled,
                   sizeof(e->views_1p[i].planes[0].sampled), 0x20 + i);
      fill_pattern(&e->views_1p[i].planes[0].ia,
                   sizeof(e->views_1p[i].planes[0].ia), 0x30 + i);
      fill_pattern(&e->views_1p[i].planes[0].ro_storage,
                   sizeof(e->views_1p[i].planes[0].ro_storage), 0x40 + i);
      fill_pattern(&e->views_1p[i].planes[0].storage,
                   sizeof(e->views_1p[i].planes[0].storage), 0x50 + i);

      vk_object_base_init(&e->dev.vk, &e->views_3p[i].vk.base,
                          VK_OBJECT_TYPE_IMAGE_VIEW);
      e->views_3p[i].vk.image = &e->img.vk;
      e->views_3p[i].vk.format = VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
      e->views_3p[i].plane_count = 3;
      for (unsigned p = 0; p < 3; ++p) {
         e->views_3p[i].planes[p].sampled_heap_index = 500 + i * 3 + p;
         fill_pattern(&e->views_3p[i].planes[p].sampled,
                      sizeof(e->views_3p[i].planes[p].sampled),
                      0x60 + i * 3 + p);
      }

      vk_object_base_init(&e->dev.vk, &e->buffers[i].vk.base,
                          VK_OBJECT_TYPE_BUFFER);
      e->buffers[i].vk.device_address = UINT64_C(0x10000000) + i * 0x10000;
      e->buffers[i].vk.size = 4096 + i * 256;

      vk_object_base_init(&e->dev.vk, &e->bviews[i].vk.base,
                          VK_OBJECT_TYPE_BUFFER_VIEW);
      fill_pattern(&e->bviews[i].tex, sizeof(e->bviews[i].tex), 0x80 + i);
      fill_pattern(&e->bviews[i].pbe, sizeof(e->bviews[i].pbe), 0x90 + i);
      e->bviews[i].sampled_heap_index = 700 + i;
      e->bviews[i].buffer_metadata = (struct hk_g17p_buffer_texture_metadata){
         .elements = 256 + i,
         .offset_el = i * 4,
         .address = UINT64_C(0x20000000) + i * 0x1000,
      };

      vk_object_base_init(&e->dev.vk, &e->accels[i].base,
                          VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR);
      e->accels[i].addr = UINT64_C(0x30000000) + i * 0x2000 + 0x100;
   }

   return e;
}

static void
destroy_env(struct test_env *e)
{
   for (unsigned i = 0; i < 4; ++i) {
      vk_object_base_finish(&e->samplers_1p[i].vk.base);
      vk_object_base_finish(&e->samplers_ycbcr[i].vk.base);
      vk_object_base_finish(&e->views_1p[i].vk.base);
      vk_object_base_finish(&e->views_3p[i].vk.base);
      vk_object_base_finish(&e->buffers[i].vk.base);
      vk_object_base_finish(&e->bviews[i].vk.base);
      vk_object_base_finish(&e->accels[i].base);
   }
   vk_object_base_finish(&e->ycbcr.base);
   vk_object_base_finish(&e->dev.vk.base);
   vk_object_base_finish(&e->pdev.vk.base);
   vk_object_base_finish(&e->instance.base);
   free(e);
}

static struct hk_descriptor_set_layout *
create_layout(struct test_env *e, VkDescriptorSetLayoutCreateFlags flags,
              const VkDescriptorSetLayoutBinding *bindings,
              uint32_t binding_count, const void *pNext)
{
   const VkDescriptorSetLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = pNext,
      .flags = flags,
      .bindingCount = binding_count,
      .pBindings = bindings,
   };
   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(hk_device_to_handle(&e->dev), &info,
                                       NULL, &handle) == VK_SUCCESS);
   return hk_descriptor_set_layout_from_handle(handle);
}

static void
init_set(struct hk_descriptor_set *set, struct hk_descriptor_set_layout *layout,
         uint8_t *buf, uint32_t size)
{
   memset(set, 0, sizeof(*set));
   vk_object_base_init(NULL, &set->base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   set->layout = layout;
   set->mapped_ptr = buf;
   set->size = size;
}

static void
test_copy_strided_buffer_array(enum agx_chip chip, bool m5_native_as)
{
   struct test_env *e = create_env(chip, m5_native_as);
   VkDevice dev = hk_device_to_handle(&e->dev);
   const VkDescriptorSetLayoutBinding buffer_bindings[] = {
      {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 3, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
   };
   const VkDescriptorSetLayoutBinding mutable_binding = {
      .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
      .descriptorCount = 3, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   const VkMutableDescriptorTypeListEXT list = {
      .descriptorTypeCount = ARRAY_SIZE(types), .pDescriptorTypes = types,
   };
   const VkMutableDescriptorTypeCreateInfoEXT mutable_info = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = 1, .pMutableDescriptorTypeLists = &list,
   };
   struct hk_descriptor_set_layout *packed_layout =
      create_layout(e, 0, buffer_bindings, ARRAY_SIZE(buffer_bindings), NULL);
   struct hk_descriptor_set_layout *strided_layout =
      create_layout(e, 0, &mutable_binding, 1, &mutable_info);
   const uint32_t packed_stride = packed_layout->binding[0].stride;
   const uint32_t strided_stride = strided_layout->binding[0].stride;
   assert(packed_stride == sizeof(struct hk_storage_buffer_address));
   assert(strided_stride > packed_stride);

   uint8_t packed[4 * sizeof(struct hk_storage_buffer_address)];
   uint8_t strided[3 * HK_MAX_DESCRIPTOR_SIZE];
   assert(packed_layout->binding[1].offset == 3 * packed_stride);
   assert(strided_layout->binding[0].offset == 0);

   struct hk_descriptor_set dense, strided_set;
   init_set(&dense, packed_layout, packed, sizeof(packed));
   init_set(&strided_set, strided_layout, strided,
            (2 * strided_stride) + packed_stride);

   e->buffers[0].storage_backing_handle = 42;
   e->buffers[0].storage_backing_offset = 4096;
   const VkDescriptorBufferInfo buffers[] = {
      {.buffer = hk_buffer_to_handle(&e->buffers[0]), .offset = 64, .range = 256},
      {.buffer = hk_buffer_to_handle(&e->buffers[1]), .offset = 128, .range = 512},
      {.buffer = hk_buffer_to_handle(&e->buffers[2]), .offset = 192, .range = 768},
   };

   struct hk_storage_backing backings[ARRAY_SIZE(buffer_bindings)] = {0};
   dense.storage_backings = backings;
   VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&dense),
      .dstBinding = 1, .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = buffers,
   };
   hk_UpdateDescriptorSets(dev, 1, &write, 0, NULL);
   struct hk_storage_backing backing;
   assert(hk_descriptor_set_storage_backing(&dense, 1, &backing));
   assert(backing.handle == 42 && backing.offset == 4096 + 64);

   /* The last source slot is only as long as the buffer descriptor. */
   write.dstSet = hk_descriptor_set_to_handle(&strided_set);
   write.dstBinding = 0;
   write.descriptorCount = ARRAY_SIZE(buffers);
   hk_UpdateDescriptorSets(dev, 1, &write, 0, NULL);

   memset(packed, 0x6a, 3 * packed_stride);
   VkCopyDescriptorSet copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = write.dstSet, .srcArrayElement = 1,
      .dstSet = hk_descriptor_set_to_handle(&dense), .dstArrayElement = 1,
      .descriptorCount = 2,
   };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy);
   assert(flush_count == 0 && fence_count == 0);
   assert(packed[0] == 0x6a);
   for (unsigned i = 1; i < 3; i++)
      assert(!memcmp(packed + i * packed_stride, strided + i * strided_stride,
                     packed_stride));
   assert(hk_descriptor_set_storage_backing(&dense, 1, &backing));
   assert(backing.handle == 42);

   /* The same count starting one slot later overwrites the singleton. */
   copy.dstArrayElement++;
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy);
   assert(!hk_descriptor_set_storage_backing(&dense, 1, &backing));
   assert(!memcmp(packed + 3 * packed_stride, strided + 2 * strided_stride,
                  packed_stride));

   /* The reverse copy touches the descriptor bytes and preserves the gaps. */
   memset(strided, 0xc5, sizeof(strided));
   copy.srcSet = hk_descriptor_set_to_handle(&dense);
   copy.dstSet = hk_descriptor_set_to_handle(&strided_set);
   copy.dstArrayElement = 1;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy);
   assert(flush_count == 0 && fence_count == 0);
   for (unsigned i = 1; i < 3; i++) {
      assert(!memcmp(packed + i * packed_stride, strided + i * strided_stride,
                     packed_stride));
      for (unsigned j = packed_stride; j < strided_stride; j++)
         assert(strided[i * strided_stride + j] == 0xc5);
   }

   vk_object_base_finish(&strided_set.base);
   vk_object_base_finish(&dense.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &strided_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &packed_layout->vk);
   destroy_env(e);
}

static void
test_contiguous_array_types(enum agx_chip chip, bool m5_native_as)
{
   struct test_env *e = create_env(chip, m5_native_as);
   VkDevice dev = hk_device_to_handle(&e->dev);

   VkSampler imm_1p[4];
   for (unsigned i = 0; i < 4; ++i)
      imm_1p[i] = hk_sampler_to_handle(&e->samplers_1p[i]);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_ALL, NULL},
      {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_ALL, imm_1p},
      {3, VK_DESCRIPTOR_TYPE_SAMPLER, 4, VK_SHADER_STAGE_ALL, NULL},
      {4, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 4, VK_SHADER_STAGE_ALL, NULL},
      {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4, VK_SHADER_STAGE_ALL, NULL},
      {6, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {7, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {8, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {10, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);

   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);
   uint8_t *buf_batch = calloc(1, set_size + 64);
   uint8_t *buf_single = calloc(1, set_size + 64);
   uint8_t *buf_tmpl = calloc(1, set_size + 64);
   assert(buf_batch && buf_single && buf_tmpl);
   memset(buf_batch + set_size, 0xa5, 64);
   memset(buf_single + set_size, 0xa5, 64);
   memset(buf_tmpl + set_size, 0xa5, 64);

   struct hk_descriptor_set set_batch, set_single, set_tmpl;
   init_set(&set_batch, layout, buf_batch, set_size);
   init_set(&set_single, layout, buf_single, set_size);
   init_set(&set_tmpl, layout, buf_tmpl, set_size);

   VkDescriptorImageInfo img_infos[4];
   VkDescriptorBufferInfo buf_infos[4];
   VkBufferView bview_handles[4];
   VkAccelerationStructureKHR accel_handles[4];
   for (unsigned i = 0; i < 4; ++i) {
      img_infos[i] = (VkDescriptorImageInfo){
         .sampler = hk_sampler_to_handle(&e->samplers_1p[i]),
         .imageView = hk_image_view_to_handle(&e->views_1p[i]),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      buf_infos[i] = (VkDescriptorBufferInfo){
         .buffer = hk_buffer_to_handle(&e->buffers[i]),
         .offset = i * 64,
         .range = 1024 + i * 64,
      };
      bview_handles[i] = hk_buffer_view_to_handle(&e->bviews[i]);
      accel_handles[i] = vk_acceleration_structure_to_handle(&e->accels[i]);
   }
   VkWriteDescriptorSetAccelerationStructureKHR accel_ext = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 4,
      .pAccelerationStructures = accel_handles,
   };

   for (unsigned b = 0; b < ARRAY_SIZE(bindings); ++b) {
      const VkDescriptorType type = bindings[b].descriptorType;
      VkWriteDescriptorSet w = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set_batch),
         .dstBinding = b,
         .dstArrayElement = 0,
         .descriptorCount = 4,
         .descriptorType = type,
      };
      if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
         w.pTexelBufferView = bview_handles;
      } else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                 type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
         w.pBufferInfo = buf_infos;
      } else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
         w.pNext = &accel_ext;
      } else {
         w.pImageInfo = img_infos;
      }

      reset_flushes();
      hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
      assert(flush_count == 0 && fence_count == 0);

      /* Compare byte-for-byte with four individual single-element updates. */
      for (unsigned j = 0; j < 4; ++j) {
         VkWriteDescriptorSet single = w;
         VkWriteDescriptorSetAccelerationStructureKHR single_accel = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
            .accelerationStructureCount = 1,
            .pAccelerationStructures = &accel_handles[j],
         };
         single.dstSet = hk_descriptor_set_to_handle(&set_single);
         single.dstArrayElement = j;
         single.descriptorCount = 1;
         if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
             type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
            single.pTexelBufferView = &bview_handles[j];
         else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                  type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            single.pBufferInfo = &buf_infos[j];
         else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
            single.pNext = &single_accel;
         else
            single.pImageInfo = &img_infos[j];
         hk_UpdateDescriptorSets(dev, 1, &single, 0, NULL);
      }

      /* Also verify that a template update produces identical bytes. */
      struct vk_descriptor_update_template *tmpl =
         calloc(1, sizeof(*tmpl) + sizeof(tmpl->entries[0]));
      assert(tmpl);
      vk_object_base_init(&e->dev.vk, &tmpl->base,
                          VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE);
      tmpl->entry_count = 1;
      tmpl->entries[0] = (struct vk_descriptor_template_entry){
         .type = type,
         .binding = b,
         .array_element = 0,
         .array_count = 4,
         .offset = 0,
         .stride = (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                    type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
                      ? sizeof(VkBufferView)
                   : (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                      type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                      ? sizeof(VkDescriptorBufferInfo)
                   : (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
                      ? sizeof(VkAccelerationStructureKHR)
                      : sizeof(VkDescriptorImageInfo),
      };
      const void *tmpl_data =
         (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
            ? (const void *)bview_handles
         : (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
            type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            ? (const void *)buf_infos
         : (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
            ? (const void *)accel_handles
            : (const void *)img_infos;

      reset_flushes();
      hk_UpdateDescriptorSetWithTemplate(
         dev, hk_descriptor_set_to_handle(&set_tmpl),
         vk_descriptor_update_template_to_handle(tmpl), tmpl_data);
      assert(flush_count == 0 && fence_count == 0);
      vk_object_base_finish(&tmpl->base);
      free(tmpl);
   }

   assert(memcmp(buf_batch, buf_single, set_size) == 0);
   assert(memcmp(buf_tmpl, buf_single, set_size) == 0);
   for (unsigned i = 0; i < 64; ++i) {
      assert(buf_batch[set_size + i] == 0xa5);
      assert(buf_single[set_size + i] == 0xa5);
      assert(buf_tmpl[set_size + i] == 0xa5);
   }

   /* Push descriptor updates must produce zero cache cleans and identical bytes. */
   struct hk_descriptor_set_layout *push_layout = create_layout(
      e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, bindings,
      ARRAY_SIZE(bindings), NULL);
   struct hk_push_descriptor_set push_set;
   memset(&push_set, 0, sizeof(push_set));
   VkWriteDescriptorSet push_writes[ARRAY_SIZE(bindings)];
   for (unsigned b = 0; b < ARRAY_SIZE(bindings); ++b) {
      const VkDescriptorType type = bindings[b].descriptorType;
      push_writes[b] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstBinding = b,
         .dstArrayElement = 0,
         .descriptorCount = 4,
         .descriptorType = type,
      };
      if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
         push_writes[b].pTexelBufferView = bview_handles;
      else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
               type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
         push_writes[b].pBufferInfo = buf_infos;
      else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
         push_writes[b].pNext = &accel_ext;
      else
         push_writes[b].pImageInfo = img_infos;
   }
   reset_flushes();
   assert(hk_push_descriptor_set_update(&push_set, push_layout,
                                        ARRAY_SIZE(push_writes), push_writes));
   assert(flush_count == 0);
   assert(memcmp(push_set.data, buf_single,
                 push_layout->non_variable_descriptor_buffer_size) == 0);

   /* vkGetDescriptorEXT must produce zero cache cleans and matching bytes. */
   uint8_t ext_buf[128];
   reset_flushes();
   VkDescriptorGetInfoEXT get_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .data.pSampledImage = &img_infos[0],
   };
   hk_GetDescriptorEXT(dev, &get_info, sizeof(ext_buf), ext_buf);
   assert(flush_count == 0);
   assert(memcmp(ext_buf, buf_single + layout->binding[0].offset,
                 layout->binding[0].stride) == 0);

   vk_descriptor_set_layout_unref(&e->dev.vk, &push_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(buf_batch);
   free(buf_single);
   free(buf_tmpl);
   destroy_env(e);
}

/* Check that a write sets every byte in [slots, slots + size_B), whatever was
 * there, and does not touch the byte at next. */
static void
assert_fills_slots(VkDevice dev, const VkWriteDescriptorSet *w, uint8_t *slots,
                   size_t size_B, uint8_t *next)
{
   uint8_t *first = malloc(size_B);
   assert(first);
   if (next)
      *next = UNWRITTEN;
   memset(slots, 0x00, size_B);
   hk_UpdateDescriptorSets(dev, 1, w, 0, NULL);
   memcpy(first, slots, size_B);
   memset(slots, 0xff, size_B);
   hk_UpdateDescriptorSets(dev, 1, w, 0, NULL);
   assert(memcmp(first, slots, size_B) == 0);
   assert(!next || *next == UNWRITTEN);
   free(first);
}

static void
test_mutable_and_ycbcr_gap_safety(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorType mutable_types[] = {
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
   };
   const VkMutableDescriptorTypeListEXT mutable_lists[] = {
      {ARRAY_SIZE(mutable_types), mutable_types},
      {0, NULL},
   };
   const VkMutableDescriptorTypeCreateInfoEXT mutable_info = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = ARRAY_SIZE(mutable_lists),
      .pMutableDescriptorTypeLists = mutable_lists,
   };
   VkSampler ycbcr_samplers[4];
   for (unsigned i = 0; i < 4; ++i)
      ycbcr_samplers[i] = hk_sampler_to_handle(&e->samplers_ycbcr[i]);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 4, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_ALL,
       ycbcr_samplers},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), &mutable_info);

   assert(layout->binding[0].stride == HK_MAX_DESCRIPTOR_SIZE);
   const uint32_t sampled_native =
      hk_sampled_image_descriptor_layout(layout->descriptor_generation).stride;
   assert(layout->binding[1].stride == 3 * sampled_native);

   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);
   uint8_t *buf = aligned_alloc(64, align64(set_size, 64));
   assert(buf);
   memset(buf, 0, align64(set_size, 64));
   struct hk_descriptor_set set;
   init_set(&set, layout, buf, set_size);

   VkDescriptorImageInfo img_1p[4], img_3p[4];
   VkDescriptorBufferInfo buf_infos[4], null_buf_infos[4];
   VkBufferView bviews[4];
   VkAccelerationStructureKHR accels[4];
   for (unsigned i = 0; i < 4; ++i) {
      img_1p[i] = (VkDescriptorImageInfo){
         .imageView = hk_image_view_to_handle(&e->views_1p[i]),
      };
      img_3p[i] = (VkDescriptorImageInfo){
         .imageView = hk_image_view_to_handle(&e->views_3p[i]),
      };
      buf_infos[i] = (VkDescriptorBufferInfo){
         .buffer = hk_buffer_to_handle(&e->buffers[i]),
         .offset = 0,
         .range = 256,
      };
      null_buf_infos[i] = (VkDescriptorBufferInfo){
         .buffer = VK_NULL_HANDLE,
         .offset = 0,
         .range = VK_WHOLE_SIZE,
      };
      bviews[i] = hk_buffer_view_to_handle(&e->bviews[i]);
      accels[i] = vk_acceleration_structure_to_handle(&e->accels[i]);
   }

   uint8_t *const mutable_slots = buf + layout->binding[0].offset;
   uint8_t *const ycbcr_slots = buf + layout->binding[1].offset;

   /* Mutable SAMPLED_IMAGE writes 72B of the 96B slot. */
   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set),
      .dstBinding = 0,
      .descriptorCount = 4,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = img_1p,
   };
   reset_flushes();
   memset(buf, UNWRITTEN, set_size);
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert_slot_gaps_unwritten(mutable_slots, 4, 96, 72);

   /* Mutable non-null UNIFORM_BUFFER writes 16B of the 96B slot. */
   w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   w.pImageInfo = NULL;
   w.pBufferInfo = buf_infos;
   memset(buf, UNWRITTEN, set_size);
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert_slot_gaps_unwritten(mutable_slots, 4, 96,
                              sizeof(struct hk_buffer_address));

   /* Mutable null UNIFORM_BUFFER on G17P zeroes the rest of the 96B slot. */
   memset(buf, UNWRITTEN, set_size);
   w.pBufferInfo = null_buf_infos;
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   for (unsigned i = 0; i < 4; ++i) {
      for (unsigned b = sizeof(struct hk_buffer_address); b < 96; ++b)
         assert(mutable_slots[i * 96 + b] == 0);
   }

   /* Mutable ACCELERATION_STRUCTURE_KHR writes 8B of the 96B slot. */
   VkWriteDescriptorSetAccelerationStructureKHR accel_ext = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 4,
      .pAccelerationStructures = accels,
   };
   w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
   w.pBufferInfo = NULL;
   w.pNext = &accel_ext;
   memset(buf, UNWRITTEN, set_size);
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert_slot_gaps_unwritten(mutable_slots, 4, 96, sizeof(uint64_t));

   /* Mutable STORAGE_IMAGE and UNIFORM_TEXEL_BUFFER fill the 96B slot: the
    * bytes do not depend on what was there, and the next binding is left
    * alone. */
   w.pNext = NULL;
   w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
   w.pImageInfo = img_1p;
   assert_fills_slots(dev, &w, mutable_slots, 4 * 96, ycbcr_slots);

   w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
   w.pImageInfo = NULL;
   w.pTexelBufferView = bviews;
   assert_fills_slots(dev, &w, mutable_slots, 4 * 96, ycbcr_slots);

   /* 3-plane YCbCr binding with 1-plane views writes one plane of three. */
   w.dstBinding = 1;
   w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
   w.pTexelBufferView = NULL;
   w.pImageInfo = img_1p;
   memset(buf, UNWRITTEN, set_size);
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert_slot_gaps_unwritten(ycbcr_slots, 4, 3 * sampled_native,
                              sampled_native);

   /* 3-plane YCbCr binding with 3-plane views writes all of it. */
   w.pImageInfo = img_3p;
   assert_fills_slots(dev, &w, ycbcr_slots, (size_t)4 * 3 * sampled_native,
                      NULL);
   assert(flush_count == 0 && fence_count == 0);

   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(buf);
   destroy_env(e);
}

static void
test_allocate_immutable_samplers(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   VkSampler imm[8];
   for (unsigned i = 0; i < 8; ++i)
      imm[i] = hk_sampler_to_handle(&e->samplers_1p[i % 4]);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLER, 8, VK_SHADER_STAGE_ALL, imm},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8, VK_SHADER_STAGE_ALL, imm},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);

   uint8_t *pool_mem = malloc(4096);
   assert(pool_mem);
   memset(pool_mem, 0xee, 4096);

   struct agx_va va = {.addr = UINT64_C(0x40000000), .size_B = 4096};
   struct agx_bo bo = {.va = &va, .size = 4096};
   struct hk_descriptor_pool pool;
   memset(&pool, 0, sizeof(pool));
   vk_object_base_init(&e->dev.vk, &pool.base, VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   list_inithead(&pool.sets);
   pool.bo = &bo;
   pool.mapped_ptr = pool_mem;
   util_vma_heap_init(&pool.heap, va.addr, bo.size);

   VkDescriptorSetLayout layout_handle = hk_descriptor_set_layout_to_handle(layout);
   const VkDescriptorSetAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = hk_descriptor_pool_to_handle(&pool),
      .descriptorSetCount = 1,
      .pSetLayouts = &layout_handle,
   };
   VkDescriptorSet set_handle = VK_NULL_HANDLE;

   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &alloc_info, &set_handle) == VK_SUCCESS);
   struct hk_descriptor_set *set = hk_descriptor_set_from_handle(set_handle);

   VkDescriptorSetLayout two_layouts[2] = {layout_handle, layout_handle};
   const VkDescriptorSetAllocateInfo two_alloc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = hk_descriptor_pool_to_handle(&pool),
      .descriptorSetCount = 2,
      .pSetLayouts = two_layouts,
   };
   VkDescriptorSet two_handles[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   assert(hk_AllocateDescriptorSets(dev, &two_alloc_info, two_handles) ==
          VK_SUCCESS);
   hk_FreeDescriptorSets(dev, hk_descriptor_pool_to_handle(&pool), 2,
                         two_handles);
   assert(flush_count == 0 && fence_count == 0);

   /* Verify the initialized sampler bytes match a direct SAMPLER write. */
   const uint32_t stride = layout->binding[0].stride;
   for (unsigned i = 0; i < 8; ++i) {
      const struct hk_sampled_image_descriptor *s0 =
         (const void *)((const uint8_t *)set->mapped_ptr +
                        layout->binding[0].offset + i * stride);
      const struct hk_sampled_image_descriptor *s1 =
         (const void *)((const uint8_t *)set->mapped_ptr +
                        layout->binding[1].offset + i * stride);
      assert(memcmp(s0, s1, sizeof(*s0)) == 0);
      assert(s0->sw.sampler_index ==
             hk_sampler_descriptor_index(layout, e->rc_samplers[i % 4].index));
      assert(s0->sw.clamp_0_sampler_index_or_negative == -1);
      assert(s0->sw.lod_bias_fp16 == e->samplers_1p[i % 4].lod_bias_fp16);
   }

   hk_FreeDescriptorSets(dev, hk_descriptor_pool_to_handle(&pool), 1,
                         &set_handle);
   util_vma_heap_finish(&pool.heap);
   vk_object_base_finish(&pool.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(pool_mem);
   destroy_env(e);
}

/* Reference single-element encoders matching aurora-wip base 8e288e5db so we
 * verify the rewritten encoders produce identical descriptor bytes across
 * AGX2, Gen9, and Gen10 (not merely self-consistency of the new code). */
static uint32_t
ref_8e288e5db_border_swizzle_word(const struct hk_image_view *view)
{
   const VkComponentSwizzle swizzle[4] = {view->vk.swizzle.r, view->vk.swizzle.g,
                                          view->vk.swizzle.b, view->vk.swizzle.a};
   uint32_t word = BITFIELD_BIT(31);
   for (unsigned c = 0; c < 4; ++c) {
      const unsigned code = swizzle[c] == VK_COMPONENT_SWIZZLE_ZERO ? 4
                            : swizzle[c] == VK_COMPONENT_SWIZZLE_ONE ? 5
                            : swizzle[c] - VK_COMPONENT_SWIZZLE_R;
      word |= code << (3 * c);
   }
   return word;
}

static void
ref_8e288e5db_write_sampled_one(const struct hk_descriptor_set_layout *layout,
                                uint32_t binding, uint32_t elem,
                                const VkDescriptorImageInfo *info,
                                VkDescriptorType descriptor_type,
                                uint8_t *dst, uint32_t dst_size)
{
   const unsigned generation = layout->descriptor_generation;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(generation);
   const struct hk_descriptor_set_binding_layout *binding_layout =
      &layout->binding[binding];

   struct hk_sampled_image_descriptor desc[3] = {};
   for (unsigned i = 0; i < 3; ++i) {
      /* Gen10 shares AGX3's reserved sampler 0 and -1 no-border sentinel. */
      if (hk_descriptor_generation_is_agx3(generation)) {
         desc[i].sw.sampler_index = hk_sampler_descriptor_index(layout, 0);
         desc[i].sw.clamp_0_sampler_index_or_negative = -1;
      }
   }

   uint8_t plane_count = 1;
   uint8_t view_planes = 0;

   if (descriptor_type != VK_DESCRIPTOR_TYPE_SAMPLER && info &&
       info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, view, info->imageView);
      plane_count = view->plane_count;
      view_planes = plane_count;
      for (uint8_t plane = 0; plane < plane_count; ++plane) {
         if (descriptor_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
            desc[plane].tex = view->planes[plane].ia;
            desc[plane].sw.sampled_heap_index =
               view->planes[plane].input_heap_index;
         } else {
            desc[plane].tex = view->planes[plane].sampled;
            desc[plane].sw.sampled_heap_index =
               view->planes[plane].sampled_heap_index;
         }
         desc[plane].sw.min_lod_fp16 = view->sampled_min_lod_fp16;
         desc[plane].sw.min_lod_uint16 = view->sampled_min_lod_uint16;
         if ((generation == 9 || layout->border_swizzle_from_image) &&
             (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
              (hk_descriptor_generation_is_agx3(generation) &&
               descriptor_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT &&
               view->plane_count == 1 && !view->g17p_uscaled_normalized)))
            desc[plane].sw.border[0] = ref_8e288e5db_border_swizzle_word(view);
      }
   }

   if (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER ||
       descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      const struct hk_sampler *sampler =
         binding_layout->immutable_samplers
            ? binding_layout->immutable_samplers[elem]
            : hk_sampler_from_handle(info->sampler);
      plane_count = MAX2(plane_count, sampler->plane_count);
      for (uint8_t plane = 0; plane < plane_count; ++plane) {
         uint8_t sp = MIN2(plane, sampler->plane_count - 1);
         desc[plane].sw.sampler_index = hk_sampler_descriptor_index(
            layout, sampler->planes[sp].hw->index);
         /* Gen10 takes the G17P bias words too since aurora-wip 9b926517d. */
         if (generation == 9 || generation == 10) {
            desc[plane].sw.g17p.unbiased_sampler_index =
               sampler->planes[sp].hw->index;
            desc[plane].sw.g17p.unbiased_clamp_0_sampler_index = 0;
            desc[plane].sw.g17p.lod_bias = sampler->mip_lod_bias;
         } else {
            desc[plane].sw.sampler = sampler->planes[sp].hw->key;
         }
         desc[plane].sw.lod_bias_fp16 = sampler->lod_bias_fp16;
         desc[plane].sw.clamp_0_sampler_index_or_negative = -1;
      }
   }

   for (unsigned plane = view_planes; plane < plane_count; ++plane)
      hk_set_null_native_texture(generation, &desc[plane].tex);

   const size_t desc_size = (size_t)native.stride * plane_count;
   assert(desc_size <= dst_size);
   uint8_t packed[3 * HK_MAX_DESCRIPTOR_SIZE];
   memset(packed, 0, desc_size);
   for (unsigned plane = 0; plane < plane_count; ++plane) {
      uint8_t *p = packed + plane * native.stride;
      memcpy(p + native.texture, &desc[plane].tex,
             hk_texture_descriptor_size(generation));
      memcpy(p + native.sampler, &desc[plane].sw, sizeof(desc[plane].sw));
   }
   memcpy(dst, packed, desc_size);
}

static void
ref_8e288e5db_write_storage_one(const struct hk_descriptor_set_layout *layout,
                                uint32_t binding,
                                const VkDescriptorImageInfo *info,
                                uint8_t *dst, uint32_t dst_size)
{
   const unsigned generation = layout->descriptor_generation;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   const uint32_t stride = layout->binding[binding].stride;
   const uint32_t write_size = MIN2(stride, HK_MAX_DESCRIPTOR_SIZE);
   assert(write_size <= dst_size);

   struct hk_storage_image_descriptor desc = {};
   uint32_t store_window[4] = {0};
   bool supported = false;
   bool texture_supported = false;

   if (info && info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, view, info->imageView);
      const bool native_basic =
         hk_native_pbe_hardware_supported(generation) &&
         view->plane_count == 1 &&
         view->vk.image->samples == VK_SAMPLE_COUNT_1_BIT &&
         view->planes[0].storage_pbe_valid;
      supported = hk_native_pbe_supported(generation) || native_basic;
      texture_supported =
         supported || (hk_descriptor_generation_is_agx3(generation) &&
                       view->plane_count == 1);
      if (texture_supported) {
         desc.tex = view->planes[0].ro_storage;
         desc.texture_heap_index = view->planes[0].storage_heap_index;
      }
      if (supported) {
         desc.pbe = view->planes[0].storage;
         desc.atomic_sw = view->planes[0].storage_atomic_sw;
         memcpy(store_window, view->planes[0].storage_window,
                sizeof(store_window));
      }
   }

   if (!texture_supported)
      hk_set_null_native_texture(generation, &desc.tex);
   if (!supported)
      hk_set_null_native_pbe(generation, &desc.pbe);

   uint8_t packed[HK_MAX_DESCRIPTOR_SIZE] = {0};
   memcpy(packed + native.texture, &desc.tex,
          hk_texture_descriptor_size(generation));
   memcpy(packed + native.pbe, &desc.pbe, hk_pbe_descriptor_size(generation));
   if (stride >= AGX_G17P_STORAGE_HEAP_INDEX_OFFSET + sizeof(uint64_t))
      memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET,
             &desc.texture_heap_index, sizeof(desc.texture_heap_index));
   if (stride >= AGX_G17P_IMAGE_ATOMIC_SW_OFFSET + sizeof(desc.atomic_sw))
      memcpy(packed + AGX_G17P_IMAGE_ATOMIC_SW_OFFSET, &desc.atomic_sw,
             sizeof(desc.atomic_sw));
   if (stride >= HK_M5_STORE_WINDOW_OFFSET + HK_M5_STORE_WINDOW_SIZE)
      memcpy(packed + HK_M5_STORE_WINDOW_OFFSET, store_window,
             sizeof(store_window));
   memcpy(dst, packed, write_size);
}

static void
ref_8e288e5db_write_bview_one(const struct hk_descriptor_set_layout *layout,
                              uint32_t binding, VkBufferView bview,
                              bool storage, uint8_t *dst, uint32_t dst_size)
{
   const unsigned generation = layout->descriptor_generation;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   const uint32_t stride = layout->binding[binding].stride;
   const uint32_t write_size = MIN2(stride, HK_MAX_DESCRIPTOR_SIZE);
   assert(write_size <= dst_size);

   struct hk_storage_image_descriptor desc = {};
   uint32_t heap_index = 0;
   if ((!storage || hk_descriptor_generation_is_agx3(generation) ||
        hk_native_pbe_supported(generation)) &&
       bview != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_buffer_view, view, bview);
      desc.tex = view->tex;
      if (storage)
         desc.pbe = view->pbe;
      heap_index = view->sampled_heap_index;
   } else {
      /* Gen10 uses AGX3 heap index 0 for null texel buffers and keeps bytes
       * [0..32) zero like Gen9 and hk_texel_buffer_descriptor(). */
      if (!hk_descriptor_generation_is_agx3(generation))
         hk_set_null_native_texture(generation, &desc.tex);
      hk_set_null_native_pbe(generation, &desc.pbe);
   }

   uint8_t packed[HK_MAX_DESCRIPTOR_SIZE] = {0};
   memcpy(packed + native.texture, &desc.tex,
          hk_texture_descriptor_size(generation));
   memcpy(packed + native.pbe, &desc.pbe, hk_pbe_descriptor_size(generation));
   if (heap_index &&
       stride >= AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET + sizeof(heap_index)) {
      memcpy(packed + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET, &heap_index,
             sizeof(heap_index));
      memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, &heap_index,
             sizeof(heap_index));
   }
   if (heap_index && stride >= AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE) {
      VK_FROM_HANDLE(hk_buffer_view, view, bview);
      memcpy(packed + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET,
             &view->buffer_metadata, sizeof(view->buffer_metadata));
   }
   memcpy(dst, packed, write_size);
}

static void
test_base_encoder_parity_vs_8e288e5db(enum agx_chip chip, bool m5_native_as)
{
   struct test_env *e = create_env(chip, m5_native_as);
   VkDevice dev = hk_device_to_handle(&e->dev);

   /* Exercise storage_pbe_valid = false on index 2 and VK_NULL_HANDLE on 3. */
   e->views_1p[2].planes[0].storage_pbe_valid = false;

   VkSampler imm_1p[4];
   for (unsigned i = 0; i < 4; ++i)
      imm_1p[i] = hk_sampler_to_handle(&e->samplers_1p[i]);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_ALL, NULL},
      {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_ALL, imm_1p},
      {3, VK_DESCRIPTOR_TYPE_SAMPLER, 4, VK_SHADER_STAGE_ALL, NULL},
      {4, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 4, VK_SHADER_STAGE_ALL, NULL},
      {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4, VK_SHADER_STAGE_ALL, NULL},
      {6, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {7, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {8, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {10, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);

   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);
   uint8_t *buf_new = calloc(1, set_size);
   uint8_t *buf_ref = calloc(1, set_size);
   assert(buf_new && buf_ref);

   struct hk_descriptor_set set_new;
   init_set(&set_new, layout, buf_new, set_size);

   VkDescriptorImageInfo img_infos[4], stor_infos[4];
   VkDescriptorBufferInfo buf_infos[4];
   VkBufferView bview_handles[4];
   VkAccelerationStructureKHR accel_handles[4];
   for (unsigned i = 0; i < 4; ++i) {
      img_infos[i] = (VkDescriptorImageInfo){
         .sampler = hk_sampler_to_handle(&e->samplers_1p[i]),
         .imageView = hk_image_view_to_handle(&e->views_1p[i]),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      stor_infos[i] = (VkDescriptorImageInfo){
         .imageView = (i == 3) ? VK_NULL_HANDLE
                               : hk_image_view_to_handle(&e->views_1p[i]),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      buf_infos[i] = (VkDescriptorBufferInfo){
         .buffer = hk_buffer_to_handle(&e->buffers[i]),
         .offset = i * 64,
         .range = 1024 + i * 64,
      };
      bview_handles[i] =
         (i == 3) ? VK_NULL_HANDLE : hk_buffer_view_to_handle(&e->bviews[i]);
      accel_handles[i] = vk_acceleration_structure_to_handle(&e->accels[i]);
   }
   VkWriteDescriptorSetAccelerationStructureKHR accel_ext = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 4,
      .pAccelerationStructures = accel_handles,
   };

   for (unsigned b = 0; b < ARRAY_SIZE(bindings); ++b) {
      const VkDescriptorType type = bindings[b].descriptorType;
      const uint32_t stride = layout->binding[b].stride;
      VkWriteDescriptorSet w = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set_new),
         .dstBinding = b,
         .dstArrayElement = 0,
         .descriptorCount = 4,
         .descriptorType = type,
      };
      if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
         w.pTexelBufferView = bview_handles;
      else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
               type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
         w.pBufferInfo = buf_infos;
      else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
         w.pNext = &accel_ext;
      else if (type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
         w.pImageInfo = stor_infos;
      else
         w.pImageInfo = img_infos;

      hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);

      for (unsigned j = 0; j < 4; ++j) {
         uint8_t *ref_dst = buf_ref + layout->binding[b].offset + j * stride;
         const uint32_t rem = set_size - (uint32_t)(ref_dst - buf_ref);
         if (type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
            ref_8e288e5db_write_storage_one(layout, b, &stor_infos[j], ref_dst,
                                            rem);
         } else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                    type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
            ref_8e288e5db_write_bview_one(
               layout, b, bview_handles[j],
               type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, ref_dst, rem);
         } else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
            const struct hk_buffer_address ba = {
               .base_addr = e->buffers[j].vk.device_address + buf_infos[j].offset,
               .size = buf_infos[j].range,
               .sparse_map_page = 0,
            };
            memcpy(ref_dst, &ba, sizeof(ba));
         } else if (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            const struct hk_storage_buffer_address sba = {
               .base = {
                  .base_addr = e->buffers[j].vk.device_address + buf_infos[j].offset,
                  .size = buf_infos[j].range,
                  .sparse_map_page = 0,
               },
               .size64 = buf_infos[j].range,
               ._pad = 0,
            };
            memcpy(ref_dst, &sba, sizeof(sba));
         } else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
            uint64_t addr = e->accels[j].addr;
            if (m5_native_as)
               addr = ALIGN_POT(addr, UINT64_C(1024));
            memcpy(ref_dst, &addr, sizeof(addr));
         } else {
            ref_8e288e5db_write_sampled_one(layout, b, j, &img_infos[j], type,
                                            ref_dst, rem);
         }
      }
   }

   assert(memcmp(buf_new, buf_ref, set_size) == 0);

   /* Also verify immutable combined-image-sampler allocation (info == NULL). */
   uint8_t *pool_mem = malloc(set_size + 4096);
   assert(pool_mem);
   memset(pool_mem, 0x00, set_size + 4096);
   struct agx_va va = {.addr = UINT64_C(0x50000000), .size_B = set_size + 4096};
   struct agx_bo bo = {.va = &va, .size = set_size + 4096};
   struct hk_descriptor_pool pool = {0};
   vk_object_base_init(&e->dev.vk, &pool.base, VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   list_inithead(&pool.sets);
   pool.bo = &bo;
   pool.mapped_ptr = pool_mem;
   util_vma_heap_init(&pool.heap, va.addr, bo.size);

   VkDescriptorSetLayout lh = hk_descriptor_set_layout_to_handle(layout);
   VkDescriptorSet alloc_handle = VK_NULL_HANDLE;
   const VkDescriptorSetAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = hk_descriptor_pool_to_handle(&pool),
      .descriptorSetCount = 1,
      .pSetLayouts = &lh,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_info, &alloc_handle) == VK_SUCCESS);
   struct hk_descriptor_set *alloc_set =
      hk_descriptor_set_from_handle(alloc_handle);

   const uint32_t imm_stride = layout->binding[2].stride;
   uint8_t *imm_ref = calloc(1, 4 * imm_stride);
   assert(imm_ref);
   for (unsigned j = 0; j < 4; ++j) {
      ref_8e288e5db_write_sampled_one(
         layout, 2, j, NULL, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         imm_ref + j * imm_stride, imm_stride);
   }
   assert(memcmp((const uint8_t *)alloc_set->mapped_ptr +
                    layout->binding[2].offset,
                 imm_ref, 4 * imm_stride) == 0);

   free(imm_ref);
   hk_FreeDescriptorSets(dev, hk_descriptor_pool_to_handle(&pool), 1,
                         &alloc_handle);
   util_vma_heap_finish(&pool.heap);
   vk_object_base_finish(&pool.base);
   free(pool_mem);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(buf_new);
   free(buf_ref);
   destroy_env(e);
}

/* A set's update_seq moves on a switch to another set mid-call and at the end
 * of the call, for writes, copies (a dynamic buffer too) and templates. */
static void
test_update_seq(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);
   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);

   struct hk_descriptor_set *sets[3];
   uint8_t *bufs[3];
   for (unsigned i = 0; i < 3; ++i) {
      sets[i] = calloc(1, sizeof(*sets[i]) + sizeof(struct hk_buffer_address));
      bufs[i] = calloc(1, set_size);
      assert(sets[i] && bufs[i]);
      init_set(sets[i], layout, bufs[i], set_size);
   }

   const VkDescriptorBufferInfo info = {
      .buffer = hk_buffer_to_handle(&e->buffers[0]),
      .offset = 0,
      .range = 256,
   };
   VkWriteDescriptorSet w[2];
   for (unsigned i = 0; i < 2; ++i) {
      w[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(sets[i]),
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &info,
      };
   }

   reset_flushes();
   hk_UpdateDescriptorSets(dev, 2, w, 0, NULL);
   assert(sets[0]->update_seq == 1 && sets[1]->update_seq == 1);

   /* sets[2] is the copy source. */
   const VkCopyDescriptorSet c[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(sets[2]),
         .srcBinding = 0,
         .dstSet = hk_descriptor_set_to_handle(sets[0]),
         .dstBinding = 0,
         .descriptorCount = 1,
      },
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(sets[2]),
         .srcBinding = 1,
         .dstSet = hk_descriptor_set_to_handle(sets[1]),
         .dstBinding = 1,
         .descriptorCount = 1,
      },
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 2, c);
   assert(sets[0]->update_seq == 2 && sets[1]->update_seq == 2);

   VkWriteDescriptorSet w_dyn = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(sets[0]),
      .dstBinding = 1,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .pBufferInfo = &info,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_dyn, 0, NULL);
   assert(sets[0]->update_seq == 3);

   hk_UpdateDescriptorSets(dev, 1, &w[0], 0, NULL);
   assert(sets[0]->update_seq == 4);

   struct vk_descriptor_update_template *tmpl =
      calloc(1, sizeof(*tmpl) + sizeof(tmpl->entries[0]));
   assert(tmpl);
   vk_object_base_init(&e->dev.vk, &tmpl->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE);
   tmpl->entry_count = 1;
   tmpl->entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .binding = 0,
      .array_element = 0,
      .array_count = 1,
      .offset = 0,
      .stride = sizeof(info),
   };
   hk_UpdateDescriptorSetWithTemplate(dev, hk_descriptor_set_to_handle(sets[0]),
                                      vk_descriptor_update_template_to_handle(tmpl),
                                      &info);
   assert(sets[0]->update_seq == 5);
   assert(flush_count == 0 && fence_count == 0);
   vk_object_base_finish(&tmpl->base);
   free(tmpl);

   for (unsigned i = 0; i < 3; ++i) {
      vk_object_base_finish(&sets[i]->base);
      free(sets[i]);
      free(bufs[i]);
   }
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   destroy_env(e);
}

static void
test_get_descriptor_ext_parity_and_tail_zeroing(enum agx_chip chip,
                                                bool m5_native_as)
{
   struct test_env *e = create_env(chip, m5_native_as);
   VkDevice dev = hk_device_to_handle(&e->dev);

   /* Precompute border_swizzle_word on views[0] and leave views[1] unset to
    * exercise both the precomputed and lazy-fallback paths. */
   e->views_1p[0].border_swizzle_word =
      hk_compute_border_swizzle_word(&e->views_1p[0].vk.swizzle);
   e->views_1p[1].border_swizzle_word = 0;

   /* Reference one-binding layouts for each type so we verify hk_GetDescriptorEXT
    * is byte-identical to ref_8e288e5db_* with every padding byte zeroed even
    * when pDescriptor starts filled with 0xAA poison. */
   const VkDescriptorType types[] = {
      VK_DESCRIPTOR_TYPE_SAMPLER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };

   for (unsigned ti = 0; ti < ARRAY_SIZE(types); ++ti) {
      const VkDescriptorType type = types[ti];
      const uint32_t data_size = hk_descriptor_buffer_size(&e->dev.dev, type);
      assert(data_size > 0 && data_size <= 256);

      uint8_t got[256];
      uint8_t ref[256];
      memset(got, 0xaa, sizeof(got));
      memset(ref, 0, sizeof(ref));

      VkDescriptorSetLayoutBinding b = {
         .binding = 0,
         .descriptorType = type,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_ALL,
      };
      struct hk_descriptor_set_layout *layout = create_layout(
         e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, &b, 1,
         NULL);

      VkSampler samp_h = hk_sampler_to_handle(&e->samplers_1p[0]);
      VkDescriptorImageInfo img0 = {
         .sampler = samp_h,
         .imageView = hk_image_view_to_handle(&e->views_1p[0]),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      VkDescriptorImageInfo img_null = {
         .sampler = samp_h,
         .imageView = VK_NULL_HANDLE,
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      VkDescriptorAddressInfoEXT addr_info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = 0x40000000ull + ti * 0x1000ull,
         .range = 4096,
         .format = VK_FORMAT_R32G32B32A32_SFLOAT,
      };
      VkDescriptorAddressInfoEXT null_addr = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
         .address = 0,
         .range = 0,
         .format = VK_FORMAT_UNDEFINED,
      };

      VkDescriptorGetInfoEXT info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = type,
      };

      if (type == VK_DESCRIPTOR_TYPE_SAMPLER) {
         info.data.pSampler = &samp_h;
         hk_GetDescriptorEXT(dev, &info, data_size, got);
         VkDescriptorImageInfo si = {.sampler = samp_h};
         ref_8e288e5db_write_sampled_one(layout, 0, 0, &si, type, ref,
                                         data_size);
         assert(memcmp(got, ref, data_size) == 0);
      } else if (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                 type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                 type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
         for (unsigned v = 0; v < 3; ++v) {
            const VkDescriptorImageInfo *cur =
               v == 0 ? &img0
               : v == 1
                  ? &(VkDescriptorImageInfo){
                       .sampler = samp_h,
                       .imageView = hk_image_view_to_handle(&e->views_1p[1]),
                       .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                    }
                  : &img_null;
            if (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
               info.data.pCombinedImageSampler = cur;
            else if (type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
               info.data.pSampledImage = cur;
            else
               info.data.pInputAttachmentImage = cur;

            memset(got, 0xaa, sizeof(got));
            memset(ref, 0, sizeof(ref));
            hk_GetDescriptorEXT(dev, &info, data_size, got);
            ref_8e288e5db_write_sampled_one(layout, 0, 0, cur, type, ref,
                                            data_size);
            assert(memcmp(got, ref, data_size) == 0);
         }
      } else if (type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
         for (unsigned v = 0; v < 2; ++v) {
            info.data.pStorageImage = v == 0 ? &img0 : &img_null;
            memset(got, 0xaa, sizeof(got));
            memset(ref, 0, sizeof(ref));
            hk_GetDescriptorEXT(dev, &info, data_size, got);
            ref_8e288e5db_write_storage_one(layout, 0, info.data.pStorageImage,
                                            ref, data_size);
            assert(memcmp(got, ref, data_size) == 0);
         }
      } else if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
         for (unsigned v = 0; v < 2; ++v) {
            const VkDescriptorAddressInfoEXT *cur = v == 0 ? &addr_info : &null_addr;
            info.data.pUniformBuffer = cur;
            memset(got, 0xaa, sizeof(got));
            memset(ref, 0, sizeof(ref));
            hk_GetDescriptorEXT(dev, &info, data_size, got);
            struct hk_buffer_address ba = {
               .base_addr = v == 0 ? cur->address : AGX_ZERO_PAGE_ADDRESS,
               .size = v == 0 ? cur->range : 0,
               .sparse_map_page = 0,
            };
            memcpy(ref, &ba, sizeof(ba));
            assert(memcmp(got, ref, data_size) == 0);
         }
      } else if (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
         for (unsigned v = 0; v < 2; ++v) {
            const VkDescriptorAddressInfoEXT *cur = v == 0 ? &addr_info : &null_addr;
            info.data.pStorageBuffer = cur;
            memset(got, 0xaa, sizeof(got));
            memset(ref, 0, sizeof(ref));
            hk_GetDescriptorEXT(dev, &info, data_size, got);
            struct hk_storage_buffer_address sba = {
               .base = {
                  .base_addr = v == 0 ? cur->address : AGX_ZERO_PAGE_ADDRESS,
                  .size = v == 0 ? cur->range : 0,
                  .sparse_map_page = 0,
               },
               .size64 = v == 0 ? cur->range : 0,
               ._pad = 0,
            };
            memcpy(ref, &sba, sizeof(sba));
            assert(memcmp(got, ref, data_size) == 0);
         }
      } else if (type == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
         const uint64_t raw = 0x123456780ull + 0x180ull;
         info.data.accelerationStructure = raw;
         memset(got, 0xaa, sizeof(got));
         memset(ref, 0, sizeof(ref));
         hk_GetDescriptorEXT(dev, &info, data_size, got);
         uint64_t expected = m5_native_as ? ALIGN_POT(raw, UINT64_C(1024)) : raw;
         memcpy(ref, &expected, sizeof(expected));
         assert(memcmp(got, ref, data_size) == 0);
      } else {
         /* Null texel buffer must zero both metadata bytes and trailing padding
          * even when pDescriptor starts filled with 0xAA poison. */
         if (type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)
            info.data.pUniformTexelBuffer = &null_addr;
         else
            info.data.pStorageTexelBuffer = &null_addr;
         memset(got, 0xaa, sizeof(got));
         memset(ref, 0, sizeof(ref));
         hk_GetDescriptorEXT(dev, &info, data_size, got);
         hk_texel_buffer_descriptor(&e->dev, &null_addr,
                                    type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                                    ref);
         assert(memcmp(got, ref, data_size) == 0);
      }

      /* Guard bytes past data_size must stay untouched. */
      for (unsigned k = data_size; k < sizeof(got); ++k)
         assert(got[k] == 0xaa);

      vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   }

   destroy_env(e);
}

static void
test_gen10_mutable_and_null_descriptors(enum agx_chip chip, bool m5_native_as)
{
   struct test_env *e = create_env(chip, m5_native_as);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorType mutable_types[] = {
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
   };
   const VkMutableDescriptorTypeListEXT mutable_lists[] = {
      {ARRAY_SIZE(mutable_types), mutable_types},
   };
   const VkMutableDescriptorTypeCreateInfoEXT mutable_info = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = ARRAY_SIZE(mutable_lists),
      .pMutableDescriptorTypeLists = mutable_lists,
   };

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 4, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_SAMPLER, 2, VK_SHADER_STAGE_ALL, NULL},
      {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2, VK_SHADER_STAGE_ALL, NULL},
      {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), &mutable_info);
   assert(layout->descriptor_generation == 10);
   assert(layout->binding[0].stride == HK_MAX_DESCRIPTOR_SIZE);

   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);
   uint8_t *buf = aligned_alloc(64, align64(set_size, 64));
   assert(buf);
   memset(buf, 0, align64(set_size, 64));
   struct hk_descriptor_set set;
   init_set(&set, layout, buf, set_size);

   /* 1. Null UBO / SSBO written into a reused Gen10 mutable slot must zero
    *    bytes [16..96) so prior storage heap index / metadata / store window
    *    do not survive. */
   VkDescriptorImageInfo img_1p[4];
   VkDescriptorBufferInfo null_bufs[4];
   for (unsigned i = 0; i < 4; ++i) {
      img_1p[i] = (VkDescriptorImageInfo){
         .imageView = hk_image_view_to_handle(&e->views_1p[i]),
      };
      null_bufs[i] = (VkDescriptorBufferInfo){
         .buffer = VK_NULL_HANDLE,
         .offset = 0,
         .range = VK_WHOLE_SIZE,
      };
   }

   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set),
      .dstBinding = 0,
      .descriptorCount = 4,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = img_1p,
   };
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);

   w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
   w.pImageInfo = NULL;
   w.pBufferInfo = null_bufs;
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert(flush_count == 0 && fence_count == 0);

   const struct hk_buffer_address expected_null_buf = {
      .base_addr = AGX_ZERO_PAGE_ADDRESS,
   };
   for (unsigned i = 0; i < 4; ++i) {
      const uint8_t *slot =
         buf + layout->binding[0].offset + i * HK_MAX_DESCRIPTOR_SIZE;
      assert(memcmp(slot, &expected_null_buf, sizeof(expected_null_buf)) == 0);
      for (unsigned b = sizeof(expected_null_buf); b < HK_MAX_DESCRIPTOR_SIZE; ++b)
         assert(slot[b] == 0);
   }

   /* Single-element null SSBO into a dirty mutable slot also zeroes [16..96). */
   memset(buf + layout->binding[0].offset, 0xcc, HK_MAX_DESCRIPTOR_SIZE);
   w.descriptorCount = 1;
   w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   {
      const uint8_t *slot = buf + layout->binding[0].offset;
      assert(memcmp(slot, &expected_null_buf, sizeof(expected_null_buf)) == 0);
      for (unsigned b = sizeof(expected_null_buf); b < HK_MAX_DESCRIPTOR_SIZE; ++b)
         assert(slot[b] == 0);
   }

   /* 2. Null uniform/storage texel buffers on Gen10 must zero bytes [0..32)
    *    just like Gen9 and hk_GetDescriptorEXT(), so a mutable slot nulled
    *    via a texel buffer reads as a zero-sized null buffer. */
   const VkBufferView null_bviews[4] = {
      VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
   };
   for (unsigned s = 0; s < 2; ++s) {
      const VkDescriptorType t =
         s ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
           : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
      memset(buf + layout->binding[0].offset, 0xdd, 4 * HK_MAX_DESCRIPTOR_SIZE);
      w.descriptorCount = 4;
      w.descriptorType = t;
      w.pBufferInfo = NULL;
      w.pTexelBufferView = null_bviews;
      hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);

      const uint32_t db_size = hk_descriptor_buffer_size(&e->dev.dev, t);
      uint8_t db_desc[256];
      memset(db_desc, 0xaa, sizeof(db_desc));
      const VkDescriptorAddressInfoEXT null_addr = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
      };
      VkDescriptorGetInfoEXT gi = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = t,
      };
      if (s)
         gi.data.pStorageTexelBuffer = &null_addr;
      else
         gi.data.pUniformTexelBuffer = &null_addr;
      hk_GetDescriptorEXT(dev, &gi, db_size, db_desc);

      for (unsigned i = 0; i < 4; ++i) {
         const uint8_t *slot =
            buf + layout->binding[0].offset + i * HK_MAX_DESCRIPTOR_SIZE;
         for (unsigned b = 0; b < 32; ++b)
            assert(slot[b] == 0);
         assert(memcmp(slot, db_desc, HK_MAX_DESCRIPTOR_SIZE) == 0);
      }
   }

   /* 3. Null samplers and sampler-less descriptors on Gen10 must publish the
    *    no-border sentinel (-1) in clamp_0_sampler_index_or_negative so
    *    has_custom_border_color_agx (clamp_0 >= 0) evaluates to false. */
   const VkDescriptorImageInfo null_samp_infos[2] = {
      {.sampler = VK_NULL_HANDLE, .imageView = VK_NULL_HANDLE},
      {.sampler = VK_NULL_HANDLE, .imageView = hk_image_view_to_handle(&e->views_1p[0])},
   };
   const VkWriteDescriptorSet sw[] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 1,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .pImageInfo = null_samp_infos,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 2,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = null_samp_infos,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 3,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &img_1p[0],
      },
   };
   hk_UpdateDescriptorSets(dev, ARRAY_SIZE(sw), sw, 0, NULL);

   for (unsigned b = 1; b <= 3; ++b) {
      const uint32_t stride = layout->binding[b].stride;
      for (unsigned i = 0; i < layout->binding[b].array_size; ++i) {
         const struct hk_sampled_image_descriptor *d =
            (const void *)(buf + layout->binding[b].offset + i * stride);
         assert(d->sw.sampler_index == 0);
         assert(d->sw.clamp_0_sampler_index_or_negative == -1);
      }
   }

   const VkSampler null_sampler = VK_NULL_HANDLE;
   const VkDescriptorGetInfoEXT null_get_cases[] = {
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_SAMPLER,
         .data.pSampler = NULL,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_SAMPLER,
         .data.pSampler = &null_sampler,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .data.pCombinedImageSampler = NULL,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .data.pCombinedImageSampler = &null_samp_infos[0],
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .data.pCombinedImageSampler = &null_samp_infos[1],
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
         .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .data.pSampledImage = &img_1p[0],
      },
   };
   for (unsigned c = 0; c < ARRAY_SIZE(null_get_cases); ++c) {
      const uint32_t db_size =
         hk_descriptor_buffer_size(&e->dev.dev, null_get_cases[c].type);
      uint8_t db_desc[256];
      memset(db_desc, 0xaa, sizeof(db_desc));
      hk_GetDescriptorEXT(dev, &null_get_cases[c], db_size, db_desc);
      const struct hk_sampled_image_descriptor *d = (const void *)db_desc;
      assert(d->sw.sampler_index == 0);
      assert(d->sw.clamp_0_sampler_index_or_negative == -1);
   }

   vk_object_base_finish(&set.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(buf);
   destroy_env(e);
}

static void
test_mutable_missing_type_lists(enum agx_chip chip)
{
   struct test_env *e = create_env(chip, false);
   const VkDevice dev = hk_device_to_handle(&e->dev);
   const unsigned gen = agx_chip_descriptor_generation(chip);
   const uint32_t expected_stride =
      hk_descriptor_generation_is_agx2(gen)
         ? hk_sampled_image_descriptor_layout(gen).stride
         : HK_MAX_DESCRIPTOR_SIZE;

   /* Omitted VkMutableDescriptorTypeCreateInfoEXT is valid per
    * VK_EXT_mutable_descriptor_type and must use the worst-case mutable size. */
   const VkDescriptorSetLayoutBinding single_mutable = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
      .descriptorCount = 2,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo omitted_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &single_mutable,
   };
   VkDescriptorSetLayoutSupport support = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT,
   };
   hk_GetDescriptorSetLayoutSupport(dev, &omitted_ci, &support);
   assert(support.supported);

   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(dev, &omitted_ci, NULL, &handle) ==
          VK_SUCCESS);
   VK_FROM_HANDLE(hk_descriptor_set_layout, layout, handle);
   assert(layout->binding[0].stride == expected_stride);
   assert(layout->non_variable_descriptor_buffer_size == 2 * expected_stride);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);

   /* Short VkMutableDescriptorTypeCreateInfoEXT (count < bindingCount):
    * binding 1 has no list entry and must fall back to the empty-list sizing
    * rather than asserting or reading out of bounds. */
   const VkDescriptorType b0_types[] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
   const VkMutableDescriptorTypeListEXT short_list = {
      .descriptorTypeCount = ARRAY_SIZE(b0_types),
      .pDescriptorTypes = b0_types,
   };
   const VkMutableDescriptorTypeCreateInfoEXT short_info = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = 1,
      .pMutableDescriptorTypeLists = &short_list,
   };
   const VkDescriptorSetLayoutBinding two_mutable[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo short_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &short_info,
      .bindingCount = ARRAY_SIZE(two_mutable),
      .pBindings = two_mutable,
   };
   support.supported = VK_FALSE;
   hk_GetDescriptorSetLayoutSupport(dev, &short_ci, &support);
   assert(support.supported);

   handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(dev, &short_ci, NULL, &handle) ==
          VK_SUCCESS);
   layout = hk_descriptor_set_layout_from_handle(handle);
   assert(layout->binding[0].stride == sizeof(struct hk_buffer_address));
   assert(layout->binding[1].stride == expected_stride);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);

   destroy_env(e);
}

static void
test_mutable_descriptor_stride_sizing(enum agx_chip chip)
{
   struct test_env *e = create_env(chip, false);
   const VkDevice dev = hk_device_to_handle(&e->dev);
   const struct hk_physical_device *pdev = &e->pdev;
   const unsigned gen = agx_chip_descriptor_generation(chip);
   const bool agx2 = hk_descriptor_generation_is_agx2(gen);
   const uint32_t sampled_stride =
      hk_sampled_image_descriptor_layout(gen).stride;
   const uint32_t sampled_db_stride =
      util_next_power_of_two(sampled_stride);
   const uint32_t max_packed = agx2 ? sampled_stride : HK_MAX_DESCRIPTOR_SIZE;
   const uint32_t max_db = util_next_power_of_two(max_packed);

   const VkDescriptorType as_only[] = {
      VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
   };
   const VkDescriptorType buf_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
   };
   const VkDescriptorType buf_as_types[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
   };
   const VkDescriptorType sampled_only[] = {
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
   };
   const VkDescriptorType sampled_ubo[] = {
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
   };
   const VkDescriptorType vkd3d_typed[] = {
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };
   const VkDescriptorType texel_only[] = {
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
   };
   const VkDescriptorType texel_ssbo[] = {
      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
   };
   /* An AGX3 texel buffer descriptor is its 96-byte record, which leaves room
    * for a storage buffer descriptor in a 128-byte mutable element. The
    * 48-byte AGX2 record leaves none in 64 bytes, so it is padded. */
   const uint32_t texel_packed = agx2 ? 48 : 96;
   const uint32_t texel_db = agx2 ? 64 : 96;
   for (unsigned t = 0; t < ARRAY_SIZE(texel_only); ++t)
      assert(hk_descriptor_buffer_size(&pdev->dev, texel_only[t]) == texel_db);
   assert(hk_descriptor_buffer_size(&pdev->dev,
                                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) ==
          util_next_power_of_two(texel_packed));

   /* Sets may start at any multiple of the largest binding alignment. */
   const uint32_t set_align = hk_descriptor_buffer_offset_alignment(&pdev->dev);
   assert(set_align == (agx2 ? 64 : 32));
   for (unsigned t = 0; t <= VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT; ++t) {
      uint32_t stride = 0, align_val = 0;
      if (hk_descriptor_stride_align_for_type(pdev, t, NULL, &stride,
                                              &align_val) &&
          align_val)
         assert(set_align % align_val == 0);
   }

   const struct {
      const VkDescriptorType *types;
      uint32_t count;
      uint32_t expected_packed;
      uint32_t expected_align;
      uint32_t expected_db;
   } cases[] = {
      {as_only, ARRAY_SIZE(as_only), 8, 8, 8},
      {buf_types, ARRAY_SIZE(buf_types), 32, 32, 32},
      {buf_as_types, ARRAY_SIZE(buf_as_types), 32, 32, 32},
      {sampled_only, ARRAY_SIZE(sampled_only), sampled_stride,
       agx2 ? sampled_stride : 8, sampled_db_stride},
      /* On AGX3, sampled_stride is 72 (align 8) and UBO is 16 (align 16), so
       * packed pool/push stride must align to 80 while DB rounds to 128. */
      {sampled_ubo, ARRAY_SIZE(sampled_ubo),
       align(sampled_stride, agx2 ? sampled_stride : 16),
       agx2 ? sampled_stride : 16, sampled_db_stride},
      {vkd3d_typed, ARRAY_SIZE(vkd3d_typed), max_packed,
       agx2 ? sampled_stride : HK_G17P_STORAGE_ALIGNMENT, max_db},
      {texel_only, ARRAY_SIZE(texel_only), texel_packed,
       agx2 ? 8 : HK_G17P_STORAGE_ALIGNMENT, texel_db},
      {texel_ssbo, ARRAY_SIZE(texel_ssbo), align(texel_packed, 32), 32,
       texel_db},
      {NULL, 0, max_packed,
       agx2 ? sampled_stride : HK_G17P_STORAGE_ALIGNMENT, max_db},
   };

   const VkDescriptorSetLayoutCreateFlags push_flags[] = {
      0,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      const VkMutableDescriptorTypeListEXT list = {
         .descriptorTypeCount = cases[c].count,
         .pDescriptorTypes = cases[c].types,
      };
      const VkMutableDescriptorTypeListEXT *list_ptr =
         cases[c].count ? &list : NULL;

      for (unsigned f = 0; f < ARRAY_SIZE(push_flags); ++f) {
         uint32_t stride = 0, align_val = 0;
         assert(hk_descriptor_stride_align_for_layout(
            pdev, push_flags[f], VK_DESCRIPTOR_TYPE_MUTABLE_EXT, list_ptr,
            &stride, &align_val));
         assert(stride == cases[c].expected_packed);
         assert(align_val == cases[c].expected_align);
         assert((stride % align_val) == 0);
      }

      uint32_t db_stride = 0, db_align = 0;
      assert(hk_descriptor_stride_align_for_layout(
         pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
         VK_DESCRIPTOR_TYPE_MUTABLE_EXT, list_ptr, &db_stride, &db_align));
      assert(db_stride == cases[c].expected_db);
      assert(db_stride % db_align == 0);
      if (cases[c].types != texel_only && cases[c].types != texel_ssbo) {
         assert(db_stride == 8 || db_stride == 16 || db_stride == 32 ||
                db_stride == 64 || db_stride == 128);
      }
   }

   /* End-to-end layout check: DESCRIPTOR_BUFFER_BIT_EXT | PUSH_DESCRIPTOR_BIT
    * with {SAMPLED_IMAGE, UNIFORM_BUFFER} must keep the 16-byte aligned
    * stride (80 on AGX3) rather than dropping to misaligned 72. */
   const VkMutableDescriptorTypeListEXT su_list = {
      .descriptorTypeCount = ARRAY_SIZE(sampled_ubo),
      .pDescriptorTypes = sampled_ubo,
   };
   const VkMutableDescriptorTypeCreateInfoEXT su_info = {
      .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
      .mutableDescriptorTypeListCount = 1,
      .pMutableDescriptorTypeLists = &su_list,
   };
   const VkDescriptorSetLayoutBinding su_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_MUTABLE_EXT,
      .descriptorCount = 3,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   const VkDescriptorSetLayoutCreateInfo push_db_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &su_info,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
               VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &su_binding,
   };
   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(dev, &push_db_ci, NULL, &handle) ==
          VK_SUCCESS);
   VK_FROM_HANDLE(hk_descriptor_set_layout, layout, handle);
   const uint32_t expected_su =
      align(sampled_stride, agx2 ? sampled_stride : 16);
   assert(layout->binding[0].stride == expected_su);
   assert((layout->binding[0].stride % 16) == 0);
   assert(layout->non_variable_descriptor_buffer_size == 3 * expected_su);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);

   destroy_env(e);
}

static void
test_layout_binding_and_sampler_wrap(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   const VkDevice dev = hk_device_to_handle(&e->dev);

   /* binding == UINT32_MAX: binding + 1 must not wrap to 0 and write OOB. */
   const VkDescriptorSetLayoutBinding max_binding = {
      .binding = UINT32_MAX,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo max_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &max_binding,
   };
   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(dev, &max_ci, NULL, &handle) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(handle == VK_NULL_HANDLE);

   /* Sum of immutable sampler counts overflowing uint32_t must fail cleanly
    * rather than wrapping to a tiny allocation and overflowing samplers[]. */
   const VkSampler dummy_sampler = hk_sampler_to_handle(&e->samplers_1p[0]);
   const VkDescriptorSetLayoutBinding wrap_samplers[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .descriptorCount = 0x80000001u,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
         .pImmutableSamplers = &dummy_sampler,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .descriptorCount = 0x80000001u,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
         .pImmutableSamplers = &dummy_sampler,
      },
   };
   const VkDescriptorSetLayoutCreateInfo wrap_samplers_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(wrap_samplers),
      .pBindings = wrap_samplers,
   };
   assert(hk_CreateDescriptorSetLayout(dev, &wrap_samplers_ci, NULL, &handle) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(handle == VK_NULL_HANDLE);

   destroy_env(e);
}

static void
test_layout_size_and_dynamic_overflow(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   const VkDevice dev = hk_device_to_handle(&e->dev);

   /* 16-byte UBO * 0x10000000 wraps uint32_t to 0, colliding binding 1 at
    * offset 0 and returning a bogus 16-byte layout size if unchecked. */
   const VkDescriptorSetLayoutBinding ubo_wrap[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 0x10000000u,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo ubo_wrap_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(ubo_wrap),
      .pBindings = ubo_wrap,
   };
   VkDescriptorSetLayout handle = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorSetLayout(dev, &ubo_wrap_ci, NULL, &handle) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(handle == VK_NULL_HANDLE);

   /* Variable-count binding whose stride * descriptorCount wraps uint32_t must
    * not wrap max_buffer_size to a tiny value. */
   const VkDescriptorBindingFlags var_flags[2] = {
      0,
      VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo var_flags_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(var_flags),
      .pBindingFlags = var_flags,
   };
   const VkDescriptorSetLayoutBinding var_wrap[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 0x10000000u,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo var_wrap_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &var_flags_ci,
      .bindingCount = ARRAY_SIZE(var_wrap),
      .pBindings = var_wrap,
   };
   assert(hk_CreateDescriptorSetLayout(dev, &var_wrap_ci, NULL, &handle) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(handle == VK_NULL_HANDLE);

   /* Dynamic buffer count exceeding uint8_t capacity must not wrap
    * dynamic_buffer_index onto earlier bindings. */
   const VkDescriptorSetLayoutBinding dyn_wrap[2] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 256,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   };
   const VkDescriptorSetLayoutCreateInfo dyn_wrap_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(dyn_wrap),
      .pBindings = dyn_wrap,
   };
   assert(hk_CreateDescriptorSetLayout(dev, &dyn_wrap_ci, NULL, &handle) ==
          VK_ERROR_OUT_OF_HOST_MEMORY);
   assert(handle == VK_NULL_HANDLE);

   destroy_env(e);
}

static void
test_descriptor_table_reserve_underflow(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   struct hk_descriptor_table table = {0};
   simple_mtx_init(&table.mutex, mtx_plain);
   table.desc_size = 32;
   table.alloc = 64;
   table.max_alloc = 64;
   table.next_desc = 16;

   uint32_t first = 0xdeadbeefu;
   /* count > max_alloc must not underflow (max_alloc - count) and wrap
    * next_desc backwards onto already-allocated slots. */
   assert(hk_descriptor_table_reserve_range(&e->dev, &table, UINT32_MAX,
                                            &first) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(table.next_desc == 16);
   assert(first == 0xdeadbeefu);

   assert(hk_descriptor_table_reserve_range(&e->dev, &table, UINT32_MAX - 15u,
                                            &first) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(table.next_desc == 16);

   assert(hk_descriptor_table_reserve_range(&e->dev, &table, 49, &first) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(table.next_desc == 16);

   /* Exact remaining capacity still succeeds. */
   assert(hk_descriptor_table_reserve_range(&e->dev, &table, 48, &first) ==
          VK_SUCCESS);
   assert(first == 16);
   assert(table.next_desc == 64);

   simple_mtx_destroy(&table.mutex);
   destroy_env(e);
}

static void
test_desc_set_plane_and_storage_bounds(void)
{
   /* Negative controls on sampled/storage plane bounds, sampler plane_count=0
    * underflow, custom-border multi-plane mismatch, and storage view NULL
    * image / AGX2 multi-plane assert abort. */
   struct test_env *e_agx3 = create_env(AGX_CHIP_G17P, false);
   struct test_env *e_agx2 = create_env(AGX_CHIP_G13G, false);
   VkDevice dev3 = hk_device_to_handle(&e_agx3->dev);
   VkDevice dev2 = hk_device_to_handle(&e_agx2->dev);

   /* 1. Sampler with plane_count == 0 must not underflow to planes[255]. */
   struct hk_sampler bad_zero_samp = e_agx3->samplers_1p[0];
   bad_zero_samp.plane_count = 0;
   VkDescriptorImageInfo bad_samp_info = {
      .sampler = hk_sampler_to_handle(&bad_zero_samp),
      .imageView = hk_image_view_to_handle(&e_agx3->views_1p[0]),
   };
   const VkDescriptorGetInfoEXT get_zero_samp = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .data.pCombinedImageSampler = &bad_samp_info,
   };
   uint8_t out[256];
   const size_t comb_sz = hk_descriptor_buffer_size(
      &e_agx3->dev.dev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_zero_samp, comb_sz, out);
   const struct hk_sampled_image_descriptor *d_zero = (const void *)out;
   assert(d_zero->sw.sampler_index == 0);
   assert(d_zero->sw.clamp_0_sampler_index_or_negative == -1);

   /* 1b. Sampler with plane_count == 3 (> ARRAY_SIZE(sampler->planes) == 2)
    * must not read past sampler->planes[2]. */
   struct hk_sampler bad_3p_samp = e_agx3->samplers_1p[0];
   bad_3p_samp.plane_count = 3;
   VkDescriptorImageInfo bad_3p_samp_info = {
      .sampler = hk_sampler_to_handle(&bad_3p_samp),
      .imageView = hk_image_view_to_handle(&e_agx3->views_1p[0]),
   };
   const VkDescriptorGetInfoEXT get_3p_samp = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .data.pCombinedImageSampler = &bad_3p_samp_info,
   };
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_3p_samp, sizeof(out), out);
   const struct hk_sampled_image_descriptor *d_3p = (const void *)out;
   assert(d_3p->sw.sampler_index == 0);
   assert(d_3p->sw.clamp_0_sampler_index_or_negative == -1);

   /* 2. Custom-border sampler paired with 3-plane YCbCr view must not abort. */
   struct hk_sampler border_samp = e_agx3->samplers_1p[0];
   border_samp.has_border = true;
   border_samp.plane_count = 2;
   border_samp.planes[1].hw = &e_agx3->rc_samplers[1];
   VkDescriptorImageInfo border_3p_info = {
      .sampler = hk_sampler_to_handle(&border_samp),
      .imageView = hk_image_view_to_handle(&e_agx3->views_3p[0]),
   };
   const VkDescriptorGetInfoEXT get_border_3p = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .data.pCombinedImageSampler = &border_3p_info,
   };
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_border_3p, sizeof(out), out);
   const struct hk_sampled_image_descriptor *d_b3p = (const void *)out;
   assert(d_b3p->sw.sampler_index == 0);
   assert(d_b3p->sw.clamp_0_sampler_index_or_negative == -1);

   /* 3. View with plane_count > 3 must not overflow stack desc[3]. */
   struct hk_image_view bad_4p_view = e_agx3->views_3p[0];
   bad_4p_view.plane_count = 4;
   VkDescriptorImageInfo bad_4p_info = {
      .imageView = hk_image_view_to_handle(&bad_4p_view),
   };
   const VkDescriptorGetInfoEXT get_4p = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .data.pSampledImage = &bad_4p_info,
   };
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_4p, sizeof(out), out);
   const struct hk_sampled_image_descriptor *d_4p = (const void *)out;
   assert(d_4p->sw.sampled_heap_index == 0);
   assert(d_4p->sw.sampler_index == 0);

   /* 4. AGX2 storage image with multi-plane view must not hit assert(plane_count == 1). */
   VkDescriptorImageInfo stor_3p_info = {
      .imageView = hk_image_view_to_handle(&e_agx2->views_3p[0]),
   };
   const VkDescriptorGetInfoEXT get_stor_3p = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .data.pStorageImage = &stor_3p_info,
   };
   const size_t stor2_sz = hk_descriptor_buffer_size(
      &e_agx2->dev.dev, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
   uint8_t null_stor2[256];
   const VkDescriptorImageInfo null_img_info = {.imageView = VK_NULL_HANDLE};
   const VkDescriptorGetInfoEXT get_null_stor = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .data.pStorageImage = &null_img_info,
   };
   memset(null_stor2, 0x55, sizeof(null_stor2));
   hk_GetDescriptorEXT(dev2, &get_null_stor, stor2_sz, null_stor2);
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev2, &get_stor_3p, stor2_sz, out);
   assert(memcmp(out, null_stor2, stor2_sz) == 0);

   /* 5. AGX3 storage image with NULL view->vk.image must not SIGSEGV; PBE half
    * falls back to null while texture half remains readable. */
   struct hk_image_view null_img_view = e_agx3->views_1p[0];
   null_img_view.vk.image = NULL;
   VkDescriptorImageInfo stor_null_img = {
      .imageView = hk_image_view_to_handle(&null_img_view),
   };
   const VkDescriptorGetInfoEXT get_stor_null_img = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .data.pStorageImage = &stor_null_img,
   };
   const size_t stor3_sz = hk_descriptor_buffer_size(
      &e_agx3->dev.dev, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
   uint8_t null_stor3[256];
   memset(null_stor3, 0x55, sizeof(null_stor3));
   hk_GetDescriptorEXT(dev3, &get_null_stor, stor3_sz, null_stor3);
   memset(out, 0xaa, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_stor_null_img, stor3_sz, out);
   assert(memcmp(out, &e_agx3->views_1p[0].planes[0].ro_storage, 32) == 0);
   assert(memcmp(out + 32, null_stor3 + 32, 32) == 0);

   /* Positive control: valid 2-plane sampler paired with 3-plane YCbCr view
    * replicates sampler->planes[1] to plane 2 cleanly. */
   struct hk_sampler valid_2p_samp = e_agx3->samplers_1p[0];
   valid_2p_samp.plane_count = 2;
   valid_2p_samp.planes[1].hw = &e_agx3->rc_samplers[1];
   VkDescriptorImageInfo ycbcr_3p_info = {
      .sampler = hk_sampler_to_handle(&valid_2p_samp),
      .imageView = hk_image_view_to_handle(&e_agx3->views_3p[0]),
   };
   const VkDescriptorGetInfoEXT get_ycbcr_3p = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .data.pCombinedImageSampler = &ycbcr_3p_info,
   };
   memset(out, 0, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_ycbcr_3p, sizeof(out), out);
   const struct hk_sampled_image_descriptor *d_ycbcr = (const void *)out;
   assert(d_ycbcr[0].sw.sampler_index == e_agx3->rc_samplers[0].index);
   assert(d_ycbcr[1].sw.sampler_index == e_agx3->rc_samplers[1].index);
   assert(d_ycbcr[2].sw.sampler_index == e_agx3->rc_samplers[1].index);

   /* Positive boundary controls: valid 1-plane custom-border sampler and
    * valid 1-plane storage views on both AGX2 and AGX3 pack non-null data. */
   border_samp.custom_border.uint32[0] = 0x3f800000;
   border_samp.custom_border.uint32[3] = 0x3f000000;
   VkDescriptorImageInfo valid_border_info = {
      .sampler = hk_sampler_to_handle(&border_samp),
      .imageView = hk_image_view_to_handle(&e_agx3->views_1p[0]),
   };
   const VkDescriptorGetInfoEXT get_valid_border = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .data.pCombinedImageSampler = &valid_border_info,
   };
   memset(out, 0, sizeof(out));
   hk_GetDescriptorEXT(dev3, &get_valid_border,
                       hk_descriptor_buffer_size(&e_agx3->dev.dev,
                                                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                       out);
   const struct hk_sampled_image_descriptor *bd = (const void *)out;
   assert(bd->sw.clamp_0_sampler_index_or_negative >= 0);
   assert(bd->sw.border[0] == 0x3f800000);
   assert(bd->sw.border[3] == 0x3f000000);

   VkDescriptorImageInfo valid_stor_2 = {
      .imageView = hk_image_view_to_handle(&e_agx2->views_1p[0]),
   };
   const VkDescriptorGetInfoEXT get_valid_stor_2 = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .data.pStorageImage = &valid_stor_2,
   };
   memset(out, 0, sizeof(out));
   hk_GetDescriptorEXT(dev2, &get_valid_stor_2,
                       hk_descriptor_buffer_size(&e_agx2->dev.dev,
                                                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
                       out);
   assert(memcmp(out, &e_agx2->views_1p[0].planes[0].ro_storage,
                 hk_texture_descriptor_size(agx_chip_descriptor_generation(AGX_CHIP_G13G))) == 0);

   destroy_env(e_agx2);
   destroy_env(e_agx3);
}

static void
test_desc_set_buffer_range_and_accel_guards(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17S, true);
   VkDevice dev = hk_device_to_handle(&e->dev);

   /* Negative control: hk_GetDescriptorEXT with range > UINT32_MAX (e.g.,
    * VK_WHOLE_SIZE or 8 GiB) must clamp to UINT32_MAX without SIGABRT. */
   const VkDescriptorAddressInfoEXT huge_buf = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
      .address = UINT64_C(0x40000000),
      .range = VK_WHOLE_SIZE,
   };
   const VkDescriptorGetInfoEXT get_huge = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .data.pStorageBuffer = &huge_buf,
   };
   struct hk_storage_buffer_address got = {0};
   hk_GetDescriptorEXT(dev, &get_huge, sizeof(got), &got);
   assert(got.base.base_addr == UINT64_C(0x40000000));
   assert(got.base.size == UINT32_MAX);
   assert(got.size64 == UINT64_MAX);

   /* Negative control: hk_UpdateDescriptorSets with offset > buffer->size,
    * >4 GiB buffer + VK_WHOLE_SIZE, 64-bit offset+range wraparound, and
    * offset+range > buffer->size must not SIGABRT. */
   const VkDescriptorSetLayoutBinding b = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 4,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   struct hk_descriptor_set_layout *layout = create_layout(e, 0, &b, 1, NULL);
   uint8_t buf[128] = {0};
   struct hk_descriptor_set set;
   init_set(&set, layout, buf, sizeof(buf));

   struct hk_buffer large_buf = e->buffers[0];
   large_buf.vk.size = UINT64_C(1) << 33;
   struct hk_buffer small_buf = e->buffers[0];
   small_buf.vk.size = 4096;
   const VkDescriptorBufferInfo binfos[4] = {
      {.buffer = hk_buffer_to_handle(&e->buffers[0]),
       .offset = e->buffers[0].vk.size + 64,
       .range = 128},
      {.buffer = hk_buffer_to_handle(&large_buf),
       .offset = 0,
       .range = VK_WHOLE_SIZE},
      {.buffer = hk_buffer_to_handle(&small_buf),
       .offset = 64,
       .range = UINT64_MAX - 1},
      {.buffer = hk_buffer_to_handle(&small_buf),
       .offset = 2048,
       .range = 4096},
   };
   const VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set),
      .dstBinding = 0,
      .descriptorCount = 4,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = binfos,
   };
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   const struct hk_storage_buffer_address *slots =
      (const struct hk_storage_buffer_address *)(buf + layout->binding[0].offset);
   assert(slots[0].base.base_addr == AGX_ZERO_PAGE_ADDRESS &&
          slots[0].base.size == 0 && slots[0].size64 == 0);
   assert(slots[1].base.base_addr == large_buf.vk.device_address &&
          slots[1].base.size == UINT32_MAX &&
          slots[1].size64 == (UINT64_C(1) << 33));
   assert(slots[2].base.base_addr == small_buf.vk.device_address + 64 &&
          slots[2].base.size == 4096 - 64 &&
          slots[2].size64 == 4096 - 64);
   assert(slots[3].base.base_addr == small_buf.vk.device_address + 2048 &&
          slots[3].base.size == 2048 && slots[3].size64 == 2048);

   /* Zero-page / OOB storage buffer write must not record non-zero backing. */
   const VkDescriptorSetLayoutBinding b1 = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   struct hk_descriptor_set_layout *layout1 = create_layout(e, 0, &b1, 1, NULL);
   uint8_t buf1[64] = {0};
   struct hk_descriptor_set set1;
   init_set(&set1, layout1, buf1, sizeof(buf1));
   set1.storage_backings = calloc(1, sizeof(*set1.storage_backings));
   assert(set1.storage_backings);
   struct hk_buffer backed_buf = e->buffers[0];
   backed_buf.storage_backing_handle = 42;
   backed_buf.storage_backing_offset = 128;
   const VkDescriptorBufferInfo oob_backed = {
      .buffer = hk_buffer_to_handle(&backed_buf),
      .offset = backed_buf.vk.size + 64,
      .range = 64,
   };
   const VkWriteDescriptorSet w_oob = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set1),
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &oob_backed,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_oob, 0, NULL);
   struct hk_storage_backing got_backing = {.handle = 99};
   assert(!hk_descriptor_set_storage_backing(&set1, 0, &got_backing));
   free(set1.storage_backings);
   vk_object_base_finish(&set1.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout1->vk);

   /* Negative + positive boundary controls for M5 1024-byte AS VA alignment. */
   uint64_t as_out = 0xdeadbeef;
   const VkDescriptorGetInfoEXT get_as_wrap = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      .data.accelerationStructure = UINT64_MAX - 511,
   };
   hk_GetDescriptorEXT(dev, &get_as_wrap, sizeof(as_out), &as_out);
   assert(as_out == 0);

   const VkDescriptorGetInfoEXT get_as_max = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      .data.accelerationStructure = UINT64_MAX - 1023,
   };
   hk_GetDescriptorEXT(dev, &get_as_max, sizeof(as_out), &as_out);
   assert(as_out == UINT64_MAX - 1023);

   vk_object_base_finish(&set.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   destroy_env(e);
}

static void
test_desc_set_copy_transactional_backing(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorSetLayoutBinding bindings[2] = {
      {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
      {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);

   uint8_t dst_buf[128] = {0};
   uint8_t src_buf[4] = {0}; /* Intentionally too small for a 16B buffer descriptor */
   struct hk_descriptor_set dst, src;
   init_set(&dst, layout, dst_buf, sizeof(dst_buf));
   init_set(&src, layout, src_buf, sizeof(src_buf));
   dst.storage_backings = calloc(layout->binding_count, sizeof(*dst.storage_backings));
   assert(dst.storage_backings);

   /* Populate dst binding 0 with a live storage backing. */
   e->buffers[0].storage_backing_handle = 42;
   e->buffers[0].storage_backing_offset = 0x200;
   const VkDescriptorBufferInfo live_info = {
      .buffer = hk_buffer_to_handle(&e->buffers[0]),
      .offset = 0x100,
      .range = 1024,
   };
   const VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&dst),
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &live_info,
   };
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);

   struct hk_storage_backing before = {0};
   assert(hk_descriptor_set_storage_backing(&dst, 0, &before));
   assert(before.handle == 42 && before.offset == 0x300 && before.size == 1024);

   /* Negative control: refused copy (src too small -> no bytes copied) must
    * NOT clobber dst's existing storage_backings[0]. */
   const VkCopyDescriptorSet refused_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&src),
      .srcBinding = 0,
      .srcArrayElement = 0,
      .dstSet = hk_descriptor_set_to_handle(&dst),
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &refused_copy);

   struct hk_storage_backing after = {0};
   if (!hk_descriptor_set_storage_backing(&dst, 0, &after) ||
       after.handle != before.handle || after.offset != before.offset ||
       after.size != before.size) {
      fprintf(stderr, "FAIL: refused copy clobbered dst storage_backings\n");
      free(dst.storage_backings);
      vk_object_base_finish(&dst.base);
      vk_object_base_finish(&src.base);
      vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
      destroy_env(e);
      exit(EXIT_FAILURE);
   }

   /* Positive control: valid copy from binding 0 -> binding 1 propagates the
    * descriptor and storage backing cleanly. */
   const VkCopyDescriptorSet valid_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&dst),
      .srcBinding = 0,
      .srcArrayElement = 0,
      .dstSet = hk_descriptor_set_to_handle(&dst),
      .dstBinding = 1,
      .dstArrayElement = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &valid_copy);
   struct hk_storage_backing copied = {0};
   assert(hk_descriptor_set_storage_backing(&dst, 1, &copied));
   assert(copied.handle == 42 && copied.offset == 0x300 && copied.size == 1024);

   free(dst.storage_backings);
   vk_object_base_finish(&dst.base);
   vk_object_base_finish(&src.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   destroy_env(e);
}

static void
test_desc_set_null_and_pool_guards(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorSetLayoutBinding b = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   struct hk_descriptor_set_layout *layout = create_layout(e, 0, &b, 1, NULL);

   /* Negative controls: NULL arguments across public descriptor entry points
    * must return clean errors / no-ops instead of crashing with SIGSEGV. */
   VkDescriptorPool pool = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(dev, NULL, NULL, &pool) != VK_SUCCESS);
   const VkDescriptorPoolCreateInfo bad_pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 2,
      .poolSizeCount = 1,
      .pPoolSizes = NULL,
   };
   assert(hk_CreateDescriptorPool(dev, &bad_pool_info, NULL, &pool) != VK_SUCCESS);
   assert(pool == VK_NULL_HANDLE);
   assert(hk_CreateDescriptorPool(dev, &bad_pool_info, NULL, NULL) != VK_SUCCESS);

   /* Empty pool (0 bytes) with valid allocation info using NULL pSetLayouts[0]
    * or NULL descriptorPool must fail cleanly and zero pDescriptorSets. */
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 0,
      .poolSizeCount = 0,
      .pPoolSizes = NULL,
   };
   assert(hk_CreateDescriptorPool(dev, &pool_info, NULL, &pool) == VK_SUCCESS);
   assert(pool != VK_NULL_HANDLE);

   /* Empty layout (0-byte BO requirement) lets set 0 allocate from the mock
    * pool before index 1's VK_NULL_HANDLE triggers multi-set rollback. */
   struct hk_descriptor_set_layout *empty_layout =
      create_layout(e, 0, NULL, 0, NULL);

   VkDescriptorSet out_sets[2] = {
      (VkDescriptorSet)(uintptr_t)0xdead,
      (VkDescriptorSet)(uintptr_t)0xbeef,
   };
   assert(hk_AllocateDescriptorSets(dev, NULL, out_sets) != VK_SUCCESS);

   /* Place VK_NULL_HANDLE at index 1 so index 0 is allocated and rolled back. */
   const VkDescriptorSetLayout layouts_with_null[2] = {
      hk_descriptor_set_layout_to_handle(empty_layout),
      VK_NULL_HANDLE,
   };
   const VkDescriptorSetAllocateInfo alloc_null_layout = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 2,
      .pSetLayouts = layouts_with_null,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_null_layout, out_sets) != VK_SUCCESS);
   assert(out_sets[0] == VK_NULL_HANDLE && out_sets[1] == VK_NULL_HANDLE);
   struct hk_descriptor_pool *hk_pool = hk_descriptor_pool_from_handle(pool);
   assert(list_is_empty(&hk_pool->sets));

   const VkDescriptorSetAllocateInfo alloc_null_pool = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = VK_NULL_HANDLE,
      .descriptorSetCount = 1,
      .pSetLayouts = &layouts_with_null[0],
   };
   out_sets[0] = (VkDescriptorSet)(uintptr_t)0xdead;
   assert(hk_AllocateDescriptorSets(dev, &alloc_null_pool, out_sets) != VK_SUCCESS);
   assert(out_sets[0] == VK_NULL_HANDLE);
   vk_descriptor_set_layout_unref(&e->dev.vk, &empty_layout->vk);

   /* Free/Reset/Update/Push/StorageBacking/GetDescriptorEXT NULL guards. */
   assert(hk_FreeDescriptorSets(dev, VK_NULL_HANDLE, 1, out_sets) == VK_SUCCESS);
   assert(hk_FreeDescriptorSets(dev, pool, 1, NULL) == VK_SUCCESS);
   assert(hk_ResetDescriptorPool(dev, VK_NULL_HANDLE, 0) == VK_SUCCESS);
   assert(hk_ResetDescriptorPool(dev, pool, 0) == VK_SUCCESS);

   hk_UpdateDescriptorSets(dev, 1, NULL, 0, NULL);
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, NULL);

   struct hk_push_descriptor_set push = {0};
   assert(!hk_push_descriptor_set_update(NULL, layout, 0, NULL));
   assert(!hk_push_descriptor_set_update(&push, NULL, 0, NULL));
   assert(hk_push_descriptor_set_update(&push, layout, 1, NULL));
   assert(!hk_push_descriptor_set_update_template(NULL, layout, NULL, NULL));
   assert(!hk_push_descriptor_set_update_template(&push, NULL, NULL, NULL));

   struct hk_descriptor_set set = {0};
   struct hk_storage_backing sb = {0};
   set.storage_backings = &sb;
   assert(!hk_descriptor_set_storage_backing(&set, 0, &sb));
   set.layout = layout;
   assert(!hk_descriptor_set_storage_backing(&set, 0, NULL));

   uint8_t desc_out[32] = {0};
   const VkDescriptorGetInfoEXT get_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
   };
   hk_GetDescriptorEXT(VK_NULL_HANDLE, &get_info, sizeof(desc_out), desc_out);

   hk_DestroyDescriptorPool(dev, pool, NULL);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   destroy_env(e);
}

/* Several writes to one set in any order touch only their own elements. */
static void
test_scattered_writes(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   enum { N_ELEMS = 16 };
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = N_ELEMS,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, &binding, 1, NULL);
   const uint32_t stride = layout->binding[0].stride;
   assert(stride == sizeof(struct hk_buffer_address));

   const uint32_t set_size =
      align64(layout->non_variable_descriptor_buffer_size, 64);
   uint8_t *buf = aligned_alloc(64, set_size);
   assert(buf);

   struct hk_descriptor_set set;
   init_set(&set, layout, buf, set_size);

   static const struct {
      uint32_t count;
      uint32_t elems[3];
   } orders[] = {
      {3, {0, 2, 4}}, {2, {0, 5}}, {2, {2, 0}}, {3, {4, 2, 0}}, {2, {5, 0}},
   };

   reset_flushes();
   for (unsigned o = 0; o < ARRAY_SIZE(orders); ++o) {
      VkDescriptorBufferInfo infos[3];
      VkWriteDescriptorSet writes[3];
      uint32_t written = 0;
      for (unsigned i = 0; i < orders[o].count; ++i) {
         infos[i] = (VkDescriptorBufferInfo){
            .buffer = hk_buffer_to_handle(&e->buffers[i]),
            .offset = 64 * i,
            .range = 256,
         };
         writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = hk_descriptor_set_to_handle(&set),
            .dstArrayElement = orders[o].elems[i],
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &infos[i],
         };
         written |= BITFIELD_BIT(orders[o].elems[i]);
      }

      memset(buf, UNWRITTEN, set_size);
      hk_UpdateDescriptorSets(dev, orders[o].count, writes, 0, NULL);

      const uint8_t *slots = buf + layout->binding[0].offset;
      for (unsigned i = 0; i < orders[o].count; ++i) {
         struct hk_buffer_address addr;
         memcpy(&addr, slots + orders[o].elems[i] * stride, sizeof(addr));
         assert(addr.base_addr ==
                e->buffers[i].vk.device_address + infos[i].offset);
      }
      for (unsigned i = 0; i < N_ELEMS; ++i) {
         if (!(written & BITFIELD_BIT(i)))
            assert_slot_gaps_unwritten(slots + i * stride, 1, stride, 0);
      }
   }
   assert(flush_count == 0 && fence_count == 0);

   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   free(buf);
   destroy_env(e);
}

static void
test_linear_descriptor_pool_and_freelist(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17C, true);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorSetLayoutBinding cs_ssbo_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutBinding fs_ubo_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
   };
   const VkDescriptorSetLayoutBinding dyn_ubo_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   VkSampler imm_sampler = hk_sampler_to_handle(&e->samplers_1p[0]);
   const VkDescriptorSetLayoutBinding imm_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pImmutableSamplers = &imm_sampler,
   };

   struct hk_descriptor_set_layout *cs_layout =
      create_layout(e, 0, &cs_ssbo_binding, 1, NULL);
   struct hk_descriptor_set_layout *fs_layout =
      create_layout(e, 0, &fs_ubo_binding, 1, NULL);
   struct hk_descriptor_set_layout *dyn_layout =
      create_layout(e, 0, &dyn_ubo_binding, 1, NULL);
   struct hk_descriptor_set_layout *imm_layout =
      create_layout(e, 0, &imm_binding, 1, NULL);

   /* Precomputed layout flags match binding properties and survive layout
    * serialization/deserialization. */
   assert(cs_layout->has_compute_storage_backing);
   assert(!cs_layout->has_immutable_samplers);
   assert(!fs_layout->has_compute_storage_backing);
   assert(!fs_layout->has_immutable_samplers);
   assert(!dyn_layout->has_compute_storage_backing);
   assert(imm_layout->has_immutable_samplers);

   struct blob blob;
   blob_init(&blob);
   assert(hk_descriptor_set_layout_serialize(&blob, cs_layout));
   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct hk_descriptor_set_layout *cs_deser =
      hk_descriptor_set_layout_deserialize(&e->dev, &reader);
   assert(cs_deser != NULL);
   assert(cs_deser->has_compute_storage_backing);
   assert(!cs_deser->has_immutable_samplers);
   vk_descriptor_set_layout_unref(&e->dev.vk, &cs_deser->vk);
   blob_finish(&blob);

   blob_init(&blob);
   assert(hk_descriptor_set_layout_serialize(&blob, fs_layout));
   blob_reader_init(&reader, blob.data, blob.size);
   struct hk_descriptor_set_layout *fs_deser =
      hk_descriptor_set_layout_deserialize(&e->dev, &reader);
   assert(fs_deser != NULL);
   assert(!fs_deser->has_compute_storage_backing);
   vk_descriptor_set_layout_unref(&e->dev.vk, &fs_deser->vk);
   blob_finish(&blob);

   /* Linear pool (no FREE_DESCRIPTOR_SET_BIT): bump allocation, multi-set
    * rollback on OOM, reset to 0, and zero-dynamic set recycling. */
   const uint32_t set_stride =
      align64(cs_layout->non_variable_descriptor_buffer_size, HK_MIN_UBO_ALIGNMENT);
   assert(set_stride > 0);
   const size_t pool_bytes = (size_t)set_stride * 2;
   uint8_t *pool_mem = calloc(1, pool_bytes);
   assert(pool_mem);
   struct agx_va va = {.addr = UINT64_C(0x60000000), .size_B = pool_bytes};
   struct agx_bo bo = {.va = &va, .size = pool_bytes};

   const VkDescriptorPoolCreateInfo linear_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = 0,
      .maxSets = 0,
   };
   VkDescriptorPool linear_pool_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(dev, &linear_ci, NULL, &linear_pool_h) ==
          VK_SUCCESS);
   struct hk_descriptor_pool *linear_pool =
      hk_descriptor_pool_from_handle(linear_pool_h);
   assert(linear_pool->linear);
   assert(linear_pool->recycle_sets);
   assert(linear_pool->linear_offset == 0);
   linear_pool->bo = &bo;
   linear_pool->mapped_ptr = pool_mem;

   VkDescriptorSetLayout two_cs[2] = {
      hk_descriptor_set_layout_to_handle(cs_layout),
      hk_descriptor_set_layout_to_handle(fs_layout),
   };
   VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   const VkDescriptorSetAllocateInfo alloc_two = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = linear_pool_h,
      .descriptorSetCount = 2,
      .pSetLayouts = two_cs,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_two, sets) == VK_SUCCESS);
   struct hk_descriptor_set *s0 = hk_descriptor_set_from_handle(sets[0]);
   struct hk_descriptor_set *s1 = hk_descriptor_set_from_handle(sets[1]);
   assert(s0->addr == va.addr);
   assert(s1->addr == va.addr + set_stride);
   assert(linear_pool->linear_offset == pool_bytes);
   assert(s0->storage_backings != NULL);
   assert(s1->storage_backings == NULL);
   /* The pool, and not each set, holds the layouts until it is reset. */
   assert(p_atomic_read(&cs_layout->vk.ref_cnt) == 2);
   assert(p_atomic_read(&fs_layout->vk.ref_cnt) == 2);
   s0->update_seq = 7;
   s0->vs_img_bloom = 0x1234;
   s1->update_seq = 9;
   s1->vs_img_bloom = 0x5678;

   /* Native AGX3 linear pools defer zeroing of recycled [0, linear_offset)
    * bytes until re-allocation (tracked via pool->dirty_offset) so
    * vkResetDescriptorPool() stays O(1) without bulk memset or dc civac. */
   e->dev.dev.chip = AGX_CHIP_G17P;
   memset(pool_mem, 0x5a, pool_bytes);
   reset_flushes();

   /* Resetting returns linear_offset to 0, records dirty_offset, and moves
    * both sets to free_sets without touching pool memory. */
   assert(hk_ResetDescriptorPool(dev, linear_pool_h, 0) == VK_SUCCESS);
   assert(flush_count == 0 && fence_count == 0);
   assert(linear_pool->dirty_offset == pool_bytes);
   assert(linear_pool->linear_offset == 0);
   assert(list_is_empty(&linear_pool->sets));
   assert(list_length(&linear_pool->free_sets) == 2);
   assert(p_atomic_read(&cs_layout->vk.ref_cnt) == 1);
   assert(p_atomic_read(&fs_layout->vk.ref_cnt) == 1);

   /* An empty pool can be reset too without dropping dirty_offset. */
   assert(hk_ResetDescriptorPool(dev, linear_pool_h, 0) == VK_SUCCESS);
   assert(linear_pool->dirty_offset == pool_bytes);
   assert(list_is_empty(&linear_pool->sets));
   assert(list_length(&linear_pool->free_sets) == 2);

   /* Re-allocating reuses recycled set objects, zeroes ONLY the re-allocated
    * slice [0, set_stride) (leaving [set_stride, pool_bytes) untouched), and
    * emits no flushes or fences on a non-WB pool. */
   reset_flushes();
   VkDescriptorSetLayout one_cs = hk_descriptor_set_layout_to_handle(cs_layout);
   VkDescriptorSet reused_h = VK_NULL_HANDLE;
   const VkDescriptorSetAllocateInfo alloc_one = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = linear_pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &one_cs,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_one, &reused_h) == VK_SUCCESS);
   assert(flush_count == 0 && fence_count == 0);
   struct hk_descriptor_set *reused = hk_descriptor_set_from_handle(reused_h);
   assert(reused->pending_zero_len == set_stride);
   hk_descriptor_set_flush_uncleaned(reused);
   assert(reused->pending_zero_len == 0);
   assert(flush_count == 0 && fence_count == 0);
   for (uint32_t b = 0; b < set_stride; ++b)
      assert(pool_mem[b] == 0);
   for (uint32_t b = set_stride; b < pool_bytes; ++b)
      assert(pool_mem[b] == 0x5a);
   e->dev.dev.chip = AGX_CHIP_G17C;
   assert(reused == s0 || reused == s1);
   assert(reused->addr == va.addr);
   assert(reused->update_seq == 0);
   assert(reused->vs_img_bloom == 0);
   assert(linear_pool->linear_offset == set_stride);

   /* Multi-set alloc that fails on the second set rolls back linear_offset so a
    * subsequent 1-set alloc still lands at va.addr + set_stride. */
   VkDescriptorSet fail_sets[2] = {
      (VkDescriptorSet)(uintptr_t)0x1,
      (VkDescriptorSet)(uintptr_t)0x2,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_two, fail_sets) ==
          VK_ERROR_OUT_OF_POOL_MEMORY);
   assert(fail_sets[0] == VK_NULL_HANDLE && fail_sets[1] == VK_NULL_HANDLE);
   assert(linear_pool->linear_offset == set_stride);

   VkDescriptorSet second_h = VK_NULL_HANDLE;
   assert(hk_AllocateDescriptorSets(dev, &alloc_one, &second_h) == VK_SUCCESS);
   assert(hk_descriptor_set_from_handle(second_h)->addr == va.addr + set_stride);
   assert(p_atomic_read(&cs_layout->vk.ref_cnt) == 2);

   /* Dynamic-descriptor sets bypass free_sets recycling on reset. */
   VkDescriptorSetLayout one_dyn = hk_descriptor_set_layout_to_handle(dyn_layout);
   VkDescriptorSet dyn_h = VK_NULL_HANDLE;
   const VkDescriptorSetAllocateInfo alloc_dyn = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = linear_pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &one_dyn,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_dyn, &dyn_h) == VK_SUCCESS);
   assert(hk_ResetDescriptorPool(dev, linear_pool_h, 0) == VK_SUCCESS);
   assert(linear_pool->linear_offset == 0);
   unsigned free_count = 0;
   list_for_each_entry(struct hk_descriptor_set, iter, &linear_pool->free_sets,
                       link)
      free_count++;
   assert(free_count == 2);

   assert(p_atomic_read(&dyn_layout->vk.ref_cnt) == 1);

   /* Destroying a pool with sets drops its layouts. */
   assert(hk_AllocateDescriptorSets(dev, &alloc_two, sets) == VK_SUCCESS);
   linear_pool->bo = NULL;
   linear_pool->mapped_ptr = NULL;
   hk_DestroyDescriptorPool(dev, linear_pool_h, NULL);
   assert(p_atomic_read(&cs_layout->vk.ref_cnt) == 1);
   assert(p_atomic_read(&fs_layout->vk.ref_cnt) == 1);

   /* Non-linear pool (FREE_DESCRIPTOR_SET_BIT): uses VMA heap for BO space and
    * recycles zero-dynamic set structs across vkFreeDescriptorSets. */
   const VkDescriptorPoolCreateInfo free_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
      .maxSets = 0,
   };
   VkDescriptorPool free_pool_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(dev, &free_ci, NULL, &free_pool_h) ==
          VK_SUCCESS);
   struct hk_descriptor_pool *free_pool =
      hk_descriptor_pool_from_handle(free_pool_h);
   assert(!free_pool->linear);
   assert(free_pool->recycle_sets);
   free_pool->bo = &bo;
   free_pool->mapped_ptr = pool_mem;
   util_vma_heap_init(&free_pool->heap, va.addr, bo.size);

   const VkDescriptorSetAllocateInfo alloc_free_one = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = free_pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &one_cs,
   };
   VkDescriptorSet fh0 = VK_NULL_HANDLE, fh1 = VK_NULL_HANDLE;
   assert(hk_AllocateDescriptorSets(dev, &alloc_free_one, &fh0) == VK_SUCCESS);
   struct hk_descriptor_set *fs0 = hk_descriptor_set_from_handle(fh0);
   assert(hk_FreeDescriptorSets(dev, free_pool_h, 1, &fh0) == VK_SUCCESS);
   assert(hk_AllocateDescriptorSets(dev, &alloc_free_one, &fh1) == VK_SUCCESS);
   assert(hk_descriptor_set_from_handle(fh1) == fs0);

   assert(hk_FreeDescriptorSets(dev, free_pool_h, 1, &fh1) == VK_SUCCESS);

   /* Bulk reset of a fragmented non-linear pool re-initializes the VMA heap in
    * one shot while recycling non-dynamic set structs and freeing dynamic sets. */
   VkDescriptorSet frag_sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   assert(hk_AllocateDescriptorSets(dev,
                                    &(VkDescriptorSetAllocateInfo){
                                       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                       .descriptorPool = free_pool_h,
                                       .descriptorSetCount = 2,
                                       .pSetLayouts = two_cs,
                                    },
                                    frag_sets) == VK_SUCCESS);
   VkDescriptorSet frag_dyn = VK_NULL_HANDLE;
   assert(hk_AllocateDescriptorSets(dev,
                                    &(VkDescriptorSetAllocateInfo){
                                       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                       .descriptorPool = free_pool_h,
                                       .descriptorSetCount = 1,
                                       .pSetLayouts = &one_dyn,
                                    },
                                    &frag_dyn) == VK_SUCCESS);
   assert(hk_FreeDescriptorSets(dev, free_pool_h, 1, &frag_sets[0]) == VK_SUCCESS);
   assert(free_pool->heap.free_size < bo.size);

   assert(hk_ResetDescriptorPool(dev, free_pool_h, 0) == VK_SUCCESS);
   assert(list_is_empty(&free_pool->sets));
   assert(free_pool->heap.free_size == bo.size);
   assert(util_vma_heap_get_max_free_continuous_size(&free_pool->heap) == bo.size);

   /* Full pool capacity is immediately re-allocatable after bulk VMA reset. */
   VkDescriptorSet post_reset[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   assert(hk_AllocateDescriptorSets(dev,
                                    &(VkDescriptorSetAllocateInfo){
                                       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                       .descriptorPool = free_pool_h,
                                       .descriptorSetCount = 2,
                                       .pSetLayouts = two_cs,
                                    },
                                    post_reset) == VK_SUCCESS);

   free_pool->bo = NULL;
   free_pool->mapped_ptr = NULL;
   hk_DestroyDescriptorPool(dev, free_pool_h, NULL);

   free(pool_mem);
   vk_descriptor_set_layout_unref(&e->dev.vk, &imm_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &dyn_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &fs_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &cs_layout->vk);
   destroy_env(e);
}

static void
test_storage_texel_buffer_clears_raw_rgba32(enum agx_chip chip)
{
   struct test_env *e = create_env(chip, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const uint32_t mode_batches[3][4] = {
      {
         AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
         AGX_G17P_BUFFER_TEXTURE_RAW_R32,
         AGX_G17P_BUFFER_TEXTURE_RAW_RG32,
         AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
      },
      {
         AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
         AGX_G17P_BUFFER_TEXTURE_RAW_R32,
         AGX_G17P_BUFFER_TEXTURE_RAW_RG32,
         AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
      },
      {
         AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
         AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT,
         AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT,
         AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT,
      },
   };

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 4, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);

   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);
   uint8_t *buf = calloc(1, set_size);
   assert(buf);

   struct hk_descriptor_set set;
   init_set(&set, layout, buf, set_size);

   VkBufferView views[4] = {
      hk_buffer_view_to_handle(&e->bviews[0]),
      hk_buffer_view_to_handle(&e->bviews[1]),
      hk_buffer_view_to_handle(&e->bviews[2]),
      hk_buffer_view_to_handle(&e->bviews[3]),
   };
   const VkWriteDescriptorSet writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 4,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
         .pTexelBufferView = views,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&set),
         .dstBinding = 1,
         .dstArrayElement = 0,
         .descriptorCount = 4,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
         .pTexelBufferView = views,
      },
   };

   for (unsigned b = 0; b < ARRAY_SIZE(mode_batches); ++b) {
      for (unsigned i = 0; i < 4; ++i)
         e->bviews[i].buffer_metadata.rgb32 = mode_batches[b][i];

      hk_UpdateDescriptorSets(dev, 2, writes, 0, NULL);

      for (unsigned i = 0; i < 4; ++i) {
         struct hk_g17p_buffer_texture_metadata meta_u, meta_s;
         const uint8_t *u_slot =
            buf + layout->binding[0].offset + i * layout->binding[0].stride;
         const uint8_t *s_slot =
            buf + layout->binding[1].offset + i * layout->binding[1].stride;
         memcpy(&meta_u, u_slot + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET,
                sizeof(meta_u));
         memcpy(&meta_s, s_slot + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET,
                sizeof(meta_s));

         assert(meta_u.elements == e->bviews[i].buffer_metadata.elements);
         assert(meta_u.offset_el == e->bviews[i].buffer_metadata.offset_el);
         assert(meta_u.address == e->bviews[i].buffer_metadata.address);
         assert(meta_u.rgb32 == e->bviews[i].buffer_metadata.rgb32);

         assert(meta_s.elements == e->bviews[i].buffer_metadata.elements);
         assert(meta_s.offset_el == e->bviews[i].buffer_metadata.offset_el);
         assert(meta_s.address == e->bviews[i].buffer_metadata.address);
         const uint32_t expected_storage_mode =
            AGX_G17P_BUFFER_TEXTURE_RAW_IS_RGB32(
               e->bviews[i].buffer_metadata.rgb32)
               ? AGX_G17P_BUFFER_TEXTURE_RAW_NONE
               : e->bviews[i].buffer_metadata.rgb32;
         assert(meta_s.rgb32 == expected_storage_mode);
      }
   }

   free(buf);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   destroy_env(e);
}

static void
test_copy_dynamic_storage_buffer_sizes(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17S, true);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
      .descriptorCount = 2,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, &binding, 1, NULL);

   const size_t set_bytes =
      sizeof(struct hk_descriptor_set) +
      layout->vk.dynamic_descriptor_count *
         (sizeof(struct hk_buffer_address) + sizeof(uint64_t));
   struct hk_descriptor_set *src = calloc(1, set_bytes);
   struct hk_descriptor_set *dst = calloc(1, set_bytes);
   assert(src && dst);

   uint8_t dummy_buf[64] = {0};
   init_set(src, layout, dummy_buf, sizeof(dummy_buf));
   init_set(dst, layout, dummy_buf, sizeof(dummy_buf));
   src->dynamic_buffer_sizes =
      (uint64_t *)&src->dynamic_buffers[layout->vk.dynamic_descriptor_count];
   dst->dynamic_buffer_sizes =
      (uint64_t *)&dst->dynamic_buffers[layout->vk.dynamic_descriptor_count];

   struct hk_buffer huge = e->buffers[0];
   const uint64_t five_gib = UINT64_C(5) * 1024 * 1024 * 1024;
   huge.vk.size = five_gib + 4096;

   const VkDescriptorBufferInfo buf_infos[2] = {
      {.buffer = hk_buffer_to_handle(&huge), .offset = 64, .range = five_gib},
      {.buffer = hk_buffer_to_handle(&e->buffers[1]),
       .offset = 128,
       .range = 2048},
   };
   const VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(src),
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
      .pBufferInfo = buf_infos,
   };
   hk_UpdateDescriptorSets(dev, 1, &w, 0, NULL);
   assert(src->dynamic_buffer_sizes[0] == five_gib);
   assert(src->dynamic_buffer_sizes[1] == 2048);

   const VkCopyDescriptorSet copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(src),
      .srcBinding = 0,
      .srcArrayElement = 0,
      .dstSet = hk_descriptor_set_to_handle(dst),
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 2,
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy);

   assert(dst->dynamic_buffers[0].base_addr == huge.vk.device_address + 64);
   assert(dst->dynamic_buffers[0].size == UINT32_MAX);
   assert(dst->dynamic_buffer_sizes[0] == five_gib);
   assert(dst->dynamic_buffers[1].base_addr ==
          e->buffers[1].vk.device_address + 128);
   assert(dst->dynamic_buffers[1].size == 2048);
   assert(dst->dynamic_buffer_sizes[1] == 2048);

   free(dst);
   free(src);
   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   destroy_env(e);
}

/* Verify that one vkUpdateDescriptorSets advances update_seq of every set that
 * its writes and copies touch, for few and for many sets. */
static void
test_multiset_update_seq(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);
   const uint32_t set_size = align64(layout->non_variable_descriptor_buffer_size,
                                     HK_MIN_UBO_ALIGNMENT);

   enum { N_SETS = 40 };
   struct hk_descriptor_set *sets[N_SETS + 1];
   uint8_t *bufs[N_SETS + 1];
   for (unsigned i = 0; i <= N_SETS; ++i) {
      sets[i] = calloc(1, sizeof(*sets[i]));
      bufs[i] = calloc(1, set_size);
      assert(sets[i] && bufs[i]);
      init_set(sets[i], layout, bufs[i], set_size);
   }

   const VkDescriptorBufferInfo info = {
      .buffer = hk_buffer_to_handle(&e->buffers[0]),
      .offset = 0,
      .range = 256,
   };

   /* 16 distinct writes + 16 distinct copies in one call. */
   VkWriteDescriptorSet writes16[16];
   VkCopyDescriptorSet copies16[16];
   for (unsigned i = 0; i < 16; ++i) {
      writes16[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(sets[i]),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &info,
      };
      copies16[i] = (VkCopyDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(sets[N_SETS]),
         .srcBinding = 0,
         .srcArrayElement = 0,
         .dstSet = hk_descriptor_set_to_handle(sets[16 + i]),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
      };
   }
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 16, writes16, 16, copies16);
   for (unsigned i = 0; i < 32; ++i)
      assert(sets[i]->update_seq == 1);

   /* Interleaved writes and a copy that touch sets[0], sets[1], sets[0]. */
   VkWriteDescriptorSet w_interleaved[2] = { writes16[0], writes16[1] };
   VkCopyDescriptorSet c_interleaved = copies16[0];
   c_interleaved.dstSet = hk_descriptor_set_to_handle(sets[0]);
   c_interleaved.dstArrayElement = 1;
   hk_UpdateDescriptorSets(dev, 2, w_interleaved, 1, &c_interleaved);
   assert(sets[0]->update_seq > 1);
   assert(sets[1]->update_seq == 2);

   /* 40 distinct sets in one call. */
   VkWriteDescriptorSet writes40[N_SETS];
   uint32_t prev_seq[N_SETS];
   for (unsigned i = 0; i < N_SETS; ++i) {
      prev_seq[i] = sets[i]->update_seq;
      writes40[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(sets[i]),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &info,
      };
   }
   hk_UpdateDescriptorSets(dev, N_SETS, writes40, 0, NULL);
   assert(flush_count == 0 && fence_count == 0);
   for (unsigned i = 0; i < N_SETS; ++i)
      assert(sets[i]->update_seq == prev_seq[i] + 1);

   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   for (unsigned i = 0; i <= N_SETS; ++i) {
      free(bufs[i]);
      free(sets[i]);
   }
   destroy_env(e);
}

/* Verify that CPU-cached (AGX_BO_WRITEBACK) descriptor pools clean and
 * invalidate (dc civac) written/zeroed ranges across allocation, coalesced and
 * disjoint updates, copies (both dst and src), templates, bind-time eviction
 * of never-updated sets, and deferred fence hoisting, while dynamic-only
 * updates and non-UAB linear pool resets emit zero flushes and zero per-call
 * fences. */
static void
test_cached_descriptor_pool_dc_civac(void)
{
   struct test_env *e = create_env(AGX_CHIP_G16G, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   VkSampler imm_sampler = hk_sampler_to_handle(&e->samplers_1p[0]);
   const VkDescriptorSetLayoutBinding bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_ALL, NULL},
      {2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16, VK_SHADER_STAGE_ALL, NULL},
      {3, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, &imm_sampler},
      {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *layout =
      create_layout(e, 0, bindings, ARRAY_SIZE(bindings), NULL);

   /* 1. Non-linear WB pool: allocate zeroes each set + writes immutable
    *    sampler into L1-hot memory and records uncleaned_span instead of
    *    flushing immediately. A never-updated set flushes on bind via
    *    hk_descriptor_set_flush_uncleaned() without a per-call fence. */
   const size_t pool_size = 8192;
   uint8_t *pool_mem = calloc(1, pool_size);
   assert(pool_mem);
   struct agx_va va = {.addr = UINT64_C(0x70000000), .size_B = pool_size};
   struct agx_bo bo = {
      .va = &va,
      .size = pool_size,
      .flags = AGX_BO_WRITEBACK,
   };
   struct hk_descriptor_pool pool;
   memset(&pool, 0, sizeof(pool));
   vk_object_base_init(&e->dev.vk, &pool.base, VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   list_inithead(&pool.sets);
   pool.bo = &bo;
   pool.mapped_ptr = pool_mem;
   util_vma_heap_init(&pool.heap, va.addr, bo.size);

   VkDescriptorSetLayout layout_h[2] = {
      hk_descriptor_set_layout_to_handle(layout),
      hk_descriptor_set_layout_to_handle(layout),
   };
   VkDescriptorSet set_h[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   const VkDescriptorSetAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = hk_descriptor_pool_to_handle(&pool),
      .descriptorSetCount = 2,
      .pSetLayouts = layout_h,
   };
   hk_desc_clear_unfence_flush();
   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &alloc_info, set_h) == VK_SUCCESS);
   struct hk_descriptor_set *s0 = hk_descriptor_set_from_handle(set_h[0]);
   struct hk_descriptor_set *s1 = hk_descriptor_set_from_handle(set_h[1]);
   assert(s0->cpu_cached && s1->cpu_cached);
   assert(flush_count == 0 && fence_count == 0);
   assert(!hk_desc_flush_fence_pending);
   assert(s0->uncleaned_span == hk_desc_uncleaned_pack(0, s0->size));
   assert(s1->uncleaned_span == hk_desc_uncleaned_pack(0, s1->size));

   /* Bind-time eviction of never-updated s0 flushes [0, s0->size) once,
    * marks fence pending, and second bind is a 0-flush no-op. */
   hk_descriptor_set_flush_uncleaned(s0);
   assert(flush_count == 1 && fence_count == 0);
   assert(hk_desc_flush_fence_pending);
   assert(s0->uncleaned_span == 0);
   assert(flushes_cover(s0->mapped_ptr, s0->size));
   hk_descriptor_set_flush_uncleaned(s0);
   assert(flush_count == 1 && fence_count == 0);
   hk_desc_drain_flush_fence();
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);

   /* 2. Adjacent bindings 0 & 1 on already-clean s0 coalesce into one dc civac
    *    with deferred fence (0 per-call fences, 1 fence on drain). */
   const VkDescriptorBufferInfo buf_info[2] = {
      {.buffer = hk_buffer_to_handle(&e->buffers[0]), .offset = 0, .range = 256},
      {.buffer = hk_buffer_to_handle(&e->buffers[1]), .offset = 64, .range = 512},
   };
   const VkWriteDescriptorSet adj_writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set_h[0],
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = buf_info,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set_h[0],
         .dstBinding = 1,
         .dstArrayElement = 0,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = buf_info,
      },
   };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 2, adj_writes, 0, NULL);
   assert(flush_count == 1);
   assert(fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover((uint8_t *)s0->mapped_ptr + layout->binding[0].offset,
                        2 * layout->binding[0].stride));
   assert(flushes_cover((uint8_t *)s0->mapped_ptr + layout->binding[1].offset,
                        2 * layout->binding[1].stride));
   hk_desc_drain_flush_fence();
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);

   /* 3. Disjoint writes (> 128 B apart in binding 2) emit 2 flushes + deferred fence. */
   const VkDescriptorImageInfo img_info = {
      .imageView = hk_image_view_to_handle(&e->views_1p[0]),
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet split_writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set_h[0],
         .dstBinding = 2,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &img_info,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = set_h[0],
         .dstBinding = 2,
         .dstArrayElement = 15,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &img_info,
      },
   };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 2, split_writes, 0, NULL);
   assert(flush_count == 2);
   assert(fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover((uint8_t *)s0->mapped_ptr + layout->binding[2].offset,
                        layout->binding[2].stride));
   assert(flushes_cover((uint8_t *)s0->mapped_ptr + layout->binding[2].offset +
                           15 * layout->binding[2].stride,
                        layout->binding[2].stride));
   hk_desc_drain_flush_fence();
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);

   /* 4. Dynamic buffer write lives in CPU-side struct only -> 0 flushes and
    *    leaves uncleaned_span untouched on s1. */
   const VkWriteDescriptorSet dyn_write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set_h[1],
      .dstBinding = 4,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .pBufferInfo = &buf_info[0],
   };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 1, &dyn_write, 0, NULL);
   assert(flush_count == 0 && fence_count == 0 && !hk_desc_flush_fence_pending);
   assert(s1->uncleaned_span == hk_desc_uncleaned_pack(0, s1->size));

   /* 5. Copy into s1 coalesces s1's uncleaned_span [0, s1->size) with dst
    *    and flushes src (CPU-read into L2) -> 2 flushes + deferred fence. */
   const VkCopyDescriptorSet copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = set_h[0],
      .srcBinding = 0,
      .srcArrayElement = 0,
      .dstSet = set_h[1],
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 2,
   };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy);
   assert(flush_count == 2);
   assert(fence_count == 0 && hk_desc_flush_fence_pending);
   assert(s1->uncleaned_span == 0);
   assert(flushes_cover(s1->mapped_ptr, s1->size));
   assert(flushes_cover((uint8_t *)s0->mapped_ptr + layout->binding[0].offset,
                        2 * layout->binding[0].stride));
   hk_desc_drain_flush_fence();
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);

   /* 6. Template update on already-clean s1 flushes only the written binding
    *    behind the deferred fence. */
   struct vk_descriptor_update_template *tmpl =
      calloc(1, sizeof(*tmpl) + sizeof(tmpl->entries[0]));
   assert(tmpl);
   vk_object_base_init(&e->dev.vk, &tmpl->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE);
   tmpl->entry_count = 1;
   tmpl->entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .binding = 0,
      .array_element = 0,
      .array_count = 2,
      .offset = 0,
      .stride = sizeof(VkDescriptorBufferInfo),
   };
   reset_flushes();
   hk_UpdateDescriptorSetWithTemplate(
      dev, set_h[1], vk_descriptor_update_template_to_handle(tmpl), buf_info);
   assert(flush_count == 1);
   assert(fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover((uint8_t *)s1->mapped_ptr + layout->binding[0].offset,
                        2 * layout->binding[0].stride));
   hk_desc_drain_flush_fence();
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);
   vk_object_base_finish(&tmpl->base);
   free(tmpl);

   hk_FreeDescriptorSets(dev, hk_descriptor_pool_to_handle(&pool), 2, set_h);
   util_vma_heap_finish(&pool.heap);
   vk_object_base_finish(&pool.base);
   free(pool_mem);

   /* 7. Linear WB pool: fresh allocate records only immutable sampler binding
    *    in uncleaned_span (0 flushes on alloc); vkResetDescriptorPool() is O(1)
    *    with 0 flushes/fences and records dirty_offset; subsequent re-alloc
    *    zeroes [0, set->size) into L1 and first multi-write update emits ONE
    *    coalesced dc civac covering the whole set (0 per-call fences). */
   const VkDescriptorPoolCreateInfo lin_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = 0,
      .maxSets = 0,
   };
   VkDescriptorPool lin_pool_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(dev, &lin_ci, NULL, &lin_pool_h) ==
          VK_SUCCESS);
   struct hk_descriptor_pool *lin_pool =
      hk_descriptor_pool_from_handle(lin_pool_h);
   uint8_t *lin_mem = calloc(1, pool_size);
   assert(lin_mem);
   struct agx_va lin_va = {.addr = UINT64_C(0x71000000), .size_B = pool_size};
   struct agx_bo lin_bo = {
      .va = &lin_va,
      .size = pool_size,
      .flags = AGX_BO_WRITEBACK,
   };
   lin_pool->bo = &lin_bo;
   lin_pool->mapped_ptr = lin_mem;

   VkDescriptorSet lin_set_h = VK_NULL_HANDLE;
   const VkDescriptorSetAllocateInfo lin_alloc = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = lin_pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &layout_h[0],
   };
   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &lin_alloc, &lin_set_h) == VK_SUCCESS);
   struct hk_descriptor_set *ls = hk_descriptor_set_from_handle(lin_set_h);
   assert(ls->cpu_cached);
   assert(flush_count == 0 && fence_count == 0 && !hk_desc_flush_fence_pending);
   assert(ls->uncleaned_span ==
          hk_desc_uncleaned_pack(layout->binding[3].offset,
                                 layout->binding[3].offset +
                                    layout->binding[3].stride));
   hk_descriptor_set_flush_uncleaned(ls);
   assert(flush_count == 1 && fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover((uint8_t *)ls->mapped_ptr + layout->binding[3].offset,
                        layout->binding[3].stride));
   hk_desc_drain_flush_fence();
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);
   const size_t used_before_reset = lin_pool->linear_offset;
   assert(used_before_reset > 0);

   /* Reset is O(1): zero flushes, zero fences, records dirty_offset. */
   memset(lin_mem, 0x77, used_before_reset);
   reset_flushes();
   assert(hk_ResetDescriptorPool(dev, lin_pool_h, 0) == VK_SUCCESS);
   assert(flush_count == 0 && fence_count == 0 && !hk_desc_flush_fence_pending);
   assert(lin_pool->dirty_offset == used_before_reset);
   assert(lin_pool->linear_offset == 0);

   /* Re-allocating over dirty_offset zeroes the set in L1 without flushing,
    * then 2 distant writes + the zeroed range coalesce into 1 single dc civac. */
   assert(hk_AllocateDescriptorSets(dev, &lin_alloc, &lin_set_h) == VK_SUCCESS);
   ls = hk_descriptor_set_from_handle(lin_set_h);
   assert(flush_count == 0 && fence_count == 0);
   assert(ls->uncleaned_span == hk_desc_uncleaned_pack(0, ls->size));
   /* Unwritten binding 0 bytes were lazily zeroed on allocation. */
   for (uint32_t b = 0; b < layout->binding[3].offset; ++b)
      assert(((const uint8_t *)ls->mapped_ptr)[b] == 0);

   const VkWriteDescriptorSet reused_writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = lin_set_h,
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = buf_info,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = lin_set_h,
         .dstBinding = 2,
         .dstArrayElement = 15,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &img_info,
      },
   };
   hk_UpdateDescriptorSets(dev, 2, reused_writes, 0, NULL);
   assert(flush_count == 1 && fence_count == 0 && hk_desc_flush_fence_pending);
   assert(ls->uncleaned_span == 0);
   assert(flushes_cover(ls->mapped_ptr, ls->size));
   hk_desc_drain_flush_fence();
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);

   lin_pool->bo = NULL;
   lin_pool->mapped_ptr = NULL;
   hk_DestroyDescriptorPool(dev, lin_pool_h, NULL);
   free(lin_mem);

   vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
   destroy_env(e);
}

static void
test_fused_array_metadata_and_copy_batch(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   /* 1. Two-slot hk_desc_flush_batch coalescing on AGX_BO_WRITEBACK pools:
    *    N contiguous vkCopyDescriptorSets (src -> dst) coalesce into 2 flushes
    *    (one for dst, one for src) + 1 fence instead of 2*N ping-pong flushes,
    *    bridge writes merge two distant slots into 1 flush, and >2 disjoint
    *    spans spill cleanly while covering every written/read byte. */
   const VkDescriptorSetLayoutBinding copy_bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *copy_layout =
      create_layout(e, 0, copy_bindings, ARRAY_SIZE(copy_bindings), NULL);
   const uint32_t sampled_stride = copy_layout->binding[0].stride;
   assert(sampled_stride > 42 && sampled_stride <= 128);

   const size_t pool_size = 16384;
   uint8_t *pool_mem = calloc(1, pool_size);
   assert(pool_mem);
   struct agx_va va = {.addr = UINT64_C(0x72000000), .size_B = pool_size};
   struct agx_bo bo = {
      .va = &va,
      .size = pool_size,
      .flags = AGX_BO_WRITEBACK,
   };
   struct hk_descriptor_pool pool;
   memset(&pool, 0, sizeof(pool));
   vk_object_base_init(&e->dev.vk, &pool.base, VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   list_inithead(&pool.sets);
   list_inithead(&pool.free_sets);
   pool.bo = &bo;
   pool.mapped_ptr = pool_mem;
   util_vma_heap_init(&pool.heap, va.addr, bo.size);

   VkDescriptorSetLayout copy_layouts[2] = {
      hk_descriptor_set_layout_to_handle(copy_layout),
      hk_descriptor_set_layout_to_handle(copy_layout),
   };
   VkDescriptorSet copy_sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   const VkDescriptorSetAllocateInfo copy_alloc = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = hk_descriptor_pool_to_handle(&pool),
      .descriptorSetCount = 2,
      .pSetLayouts = copy_layouts,
   };
   assert(hk_AllocateDescriptorSets(dev, &copy_alloc, copy_sets) == VK_SUCCESS);
   struct hk_descriptor_set *s0 = hk_descriptor_set_from_handle(copy_sets[0]);
   struct hk_descriptor_set *s1 = hk_descriptor_set_from_handle(copy_sets[1]);

   VkCopyDescriptorSet contig_copies[6];
   for (uint32_t i = 0; i < ARRAY_SIZE(contig_copies); ++i) {
      contig_copies[i] = (VkCopyDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = copy_sets[0],
         .srcBinding = 0,
         .srcArrayElement = i,
         .dstSet = copy_sets[1],
         .dstBinding = 0,
         .dstArrayElement = i,
         .descriptorCount = 1,
      };
   }
   reset_flushes();
   hk_desc_clear_unfence_flush();
   hk_UpdateDescriptorSets(dev, 0, NULL, ARRAY_SIZE(contig_copies),
                           contig_copies);
   assert(flush_count == 2);
   assert(fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover(
      (uint8_t *)s1->mapped_ptr + copy_layout->binding[0].offset,
      ARRAY_SIZE(contig_copies) * sampled_stride));
   assert(flushes_cover(
      (uint8_t *)s0->mapped_ptr + copy_layout->binding[0].offset,
      ARRAY_SIZE(contig_copies) * sampled_stride));
   hk_desc_drain_flush_fence();
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);

   /* Negative: 3 copies spaced >128 B apart in both src and dst exceed the 2
    * coalescing slots and emit separate flushes behind the deferred fence. */
   const uint32_t disjoint_elems[3] = {0, 6, 12};
   VkCopyDescriptorSet disjoint_copies[3];
   for (uint32_t i = 0; i < 3; ++i) {
      disjoint_copies[i] = (VkCopyDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = copy_sets[0],
         .srcBinding = 0,
         .srcArrayElement = disjoint_elems[i],
         .dstSet = copy_sets[1],
         .dstBinding = 0,
         .dstArrayElement = disjoint_elems[i],
         .descriptorCount = 1,
      };
   }
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 0, NULL, ARRAY_SIZE(disjoint_copies),
                           disjoint_copies);
   assert(flush_count == 6);
   assert(fence_count == 0 && hk_desc_flush_fence_pending);
   for (uint32_t i = 0; i < 3; ++i) {
      assert(flushes_cover((uint8_t *)s1->mapped_ptr +
                              copy_layout->binding[0].offset +
                              disjoint_elems[i] * sampled_stride,
                           sampled_stride));
      assert(flushes_cover((uint8_t *)s0->mapped_ptr +
                              copy_layout->binding[0].offset +
                              disjoint_elems[i] * sampled_stride,
                           sampled_stride));
   }
   hk_desc_drain_flush_fence();
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);

   /* Drain s0's allocation-time uncleaned_span first so bridge_writes tests
    * the 2-slot bridge-merge path in hk_desc_flush_range() rather than the
    * whole-set uncleaned_span fast path. */
   hk_descriptor_set_flush_uncleaned(s0);
   hk_desc_drain_flush_fence();

   /* Bridge merge: elem 0 and elem 4 are >128 B apart (2 slots), then elem 2
    * lies within 128 B of both and collapses them into a single flush. */
   const VkDescriptorImageInfo one_img = {
      .imageView = hk_image_view_to_handle(&e->views_1p[0]),
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet bridge_writes[3] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = copy_sets[0],
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &one_img,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = copy_sets[0],
         .dstBinding = 0,
         .dstArrayElement = 4,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &one_img,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = copy_sets[0],
         .dstBinding = 0,
         .dstArrayElement = 2,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &one_img,
      },
   };
   reset_flushes();
   hk_UpdateDescriptorSets(dev, 3, bridge_writes, 0, NULL);
   assert(flush_count == 1);
   assert(fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover(
      (uint8_t *)s0->mapped_ptr + copy_layout->binding[0].offset,
      5 * sampled_stride));
   hk_desc_drain_flush_fence();
   assert(fence_count == 1 && !hk_desc_flush_fence_pending);

   hk_FreeDescriptorSets(dev, hk_descriptor_pool_to_handle(&pool), 2,
                         copy_sets);
   util_vma_heap_finish(&pool.heap);
   vk_object_base_finish(&pool.base);
   free(pool_mem);
   vk_descriptor_set_layout_unref(&e->dev.vk, &copy_layout->vk);

   /* 2. Fused single-pass sampled, combined, storage, and texel buffer array
    *    metadata tracking (blooms, gfx_att_imgs dedup/overflow, ALIAS_BIT
    *    generation tracking, has_va_alias, alias_fd, minmax, border flags). */
   struct hk_image imgs[10];
   struct hk_image_view views[10];
   memset(imgs, 0, sizeof(imgs));
   memset(views, 0, sizeof(views));
   for (unsigned i = 0; i < 10; ++i) {
      vk_object_base_init(&e->dev.vk, &imgs[i].vk.base, VK_OBJECT_TYPE_IMAGE);
      imgs[i].vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      imgs[i].vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      imgs[i].vk.samples = VK_SAMPLE_COUNT_1_BIT;
      imgs[i].vk.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_STORAGE_BIT;
      imgs[i].plane_count = 1;
      imgs[i].planes[0].addr = UINT64_C(0x40000000) + (uint64_t)i * 0x100000;

      vk_object_base_init(&e->dev.vk, &views[i].vk.base,
                          VK_OBJECT_TYPE_IMAGE_VIEW);
      views[i].vk.image = &imgs[i].vk;
      views[i].vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      views[i].vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      views[i].plane_count = 1;
      views[i].planes[0].sampled_heap_index = 1000 + i;
      views[i].planes[0].storage_heap_index = 2000 + i;
      views[i].planes[0].storage_pbe_valid = true;
   }

   const VkDescriptorSetLayoutBinding meta_bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 12,
       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4,
       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
      {2, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4,
       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
   };
   struct hk_descriptor_set_layout *meta_layout =
      create_layout(e, 0, meta_bindings, ARRAY_SIZE(meta_bindings), NULL);
   const uint32_t meta_size = meta_layout->non_variable_descriptor_buffer_size;
   uint8_t *meta_buf = calloc(1, meta_size);
   assert(meta_buf);

   /* 2a. 8 unique + 2 duplicate attachment images stay at count 8 (no overflow),
    *     then adding a 9th unique image overflows to ARRAY_SIZE + 1 (9). */
   struct hk_descriptor_set mset;
   init_set(&mset, meta_layout, meta_buf, meta_size);
   mset.base.device = &e->dev.vk;

   VkDescriptorImageInfo sampled_infos[10];
   uint64_t expected_bloom8 = 0;
   for (unsigned i = 0; i < 8; ++i) {
      sampled_infos[i] = (VkDescriptorImageInfo){
         .sampler = hk_sampler_to_handle(&e->samplers_1p[0]),
         .imageView = hk_image_view_to_handle(&views[i]),
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      expected_bloom8 |= hk_sync_image_bloom(imgs[i].planes[0].addr);
   }
   sampled_infos[8] = sampled_infos[0];
   sampled_infos[9] = sampled_infos[1];

   const VkWriteDescriptorSet w_bloom8 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&mset),
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 10,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = sampled_infos,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_bloom8, 0, NULL);
   assert(mset.gfx_att_img_count == 8);
   assert(mset.vs_img_bloom == expected_bloom8);
   assert(mset.gfx_img_bloom == expected_bloom8);
   assert(mset.gfx_img_view_bloom == expected_bloom8);
   assert(!mset.vs_img_unsafe && !mset.gfx_img_unsafe &&
          !mset.gfx_img_view_unsafe);
   assert(!mset.has_alias_fd && !mset.has_minmax_sampler &&
          mset.border_sampler_flags == 0);

   const VkDescriptorImageInfo ninth_info = {
      .sampler = hk_sampler_to_handle(&e->samplers_1p[0]),
      .imageView = hk_image_view_to_handle(&views[8]),
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet w_ninth = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&mset),
      .dstBinding = 0,
      .dstArrayElement = 10,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &ninth_info,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_ninth, 0, NULL);
   assert(mset.gfx_att_img_count == ARRAY_SIZE(mset.gfx_att_imgs) + 1);
   const uint64_t expected_bloom9 =
      expected_bloom8 | hk_sync_image_bloom(imgs[8].planes[0].addr);
   assert(mset.vs_img_bloom == expected_bloom9);
   assert(mset.gfx_img_bloom == expected_bloom9);
   assert(mset.gfx_img_view_bloom == expected_bloom9);
   vk_object_base_finish(&mset.base);

   /* Late sampled and storage updates publish a monotonic vertex union,
    * including bindings that share a set with late descriptors. */
   const VkDescriptorBindingFlags late_flags[] = {
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
   };
   const VkDescriptorSetLayoutBindingFlagsCreateInfo late_info = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(late_flags),
      .pBindingFlags = late_flags,
   };
   VkDescriptorSetLayoutBinding late_bindings[] = {meta_bindings[0], meta_bindings[1]};
   late_bindings[1].stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
   struct hk_descriptor_set_layout *late_layout = create_layout(
      e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      late_bindings, ARRAY_SIZE(late_flags), &late_info);
   assert(late_layout->has_uab_vs_images);
   assert(late_layout->has_uab_cs_images);
   assert(!late_layout->has_uab_cs_storage_update_unused);

   /* VUID-03047: pool flag without per-binding UAB flags must not mark image
    * bindings as UAB. */
   struct hk_descriptor_set_layout *pool_only_layout = create_layout(
      e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      late_bindings, ARRAY_SIZE(late_flags), NULL);
   assert(pool_only_layout->has_update_after_bind);
   assert(!pool_only_layout->has_uab_vs_images);
   assert(!pool_only_layout->has_uab_gfx_images);
   assert(!pool_only_layout->has_uab_cs_images);
   assert(!pool_only_layout->has_uab_cs_storage_update_unused);
   vk_descriptor_set_layout_unref(&e->dev.vk, &pool_only_layout->vk);

   struct hk_descriptor_set late_set;
   const uint32_t late_size = late_layout->non_variable_descriptor_buffer_size;
   uint8_t *late_buf = calloc(1, late_size);
   assert(late_buf);
   init_set(&late_set, late_layout, late_buf, late_size);
   late_set.base.device = &e->dev.vk;
   VkWriteDescriptorSet late_write = w_bloom8;
   late_write.dstSet = hk_descriptor_set_to_handle(&late_set);
   hk_UpdateDescriptorSets(dev, 1, &late_write, 0, NULL);
   assert(late_set.vs_img_bloom == expected_bloom8);
   assert(late_set.uab_vs_img_gen == 2 && !late_set.uab_vs_img_writers);
   VkDescriptorImageInfo late_storage = ninth_info;
   late_storage.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   late_write.dstBinding = 1;
   late_write.descriptorCount = 1;
   late_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
   late_write.pImageInfo = &late_storage;
   hk_UpdateDescriptorSets(dev, 1, &late_write, 0, NULL);
   assert(late_set.vs_img_bloom == expected_bloom9 && !late_set.vs_img_unsafe);
   assert(late_set.uab_vs_img_gen == 4 && !late_set.uab_vs_img_writers);
   assert(late_set.uab_cs_storage_img_gen == 2 &&
          !late_set.uab_cs_storage_img_writers);
   assert(!late_set.uab_vs_img_vas.incomplete);
   assert(late_set.uab_vs_img_vas.va[8] == imgs[8].planes[0].addr);
   assert(!late_set.uab_vs_img_vas.va[9]);
   assert(!late_set.uab_cs_storage_img_vas.incomplete);
   assert(late_set.uab_cs_storage_img_vas.va[0] == imgs[8].planes[0].addr);
   assert(!late_set.uab_cs_storage_img_vas.va[1]);

   /* Self-copy (src == dst) within a CS storage binding must preserve
    * uab_cs_storage_img_bloom without spuriously poisoning unsafe, while
    * marking uab_cs_storage_img_vas.incomplete and bumping gen. */
   const uint64_t expected_cs_bloom =
      hk_sync_image_bloom(imgs[8].planes[0].addr);
   assert(late_set.uab_cs_storage_img_bloom == expected_cs_bloom);
   const VkCopyDescriptorSet cs_self_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&late_set),
      .srcBinding = 1,
      .srcArrayElement = 0,
      .dstSet = hk_descriptor_set_to_handle(&late_set),
      .dstBinding = 1,
      .dstArrayElement = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &cs_self_copy);
   assert(!late_set.uab_cs_storage_img_unsafe);
   assert(late_set.uab_cs_storage_img_bloom == expected_cs_bloom);
   assert(late_set.uab_cs_storage_img_vas.incomplete);
   assert(late_set.uab_cs_storage_img_gen == 4 &&
          !late_set.uab_cs_storage_img_writers);

   const VkCopyDescriptorSet late_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&late_set),
      .dstSet = hk_descriptor_set_to_handle(&late_set),
      .dstArrayElement = 10,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &late_copy);
   assert(late_set.uab_vs_img_vas.incomplete);
   assert(late_set.vs_img_unsafe);
   vk_object_base_finish(&late_set.base);

   /* Cross-binding copy starting in a non-compute/non-storage binding (binding 0,
    * count 12) and spilling into the CS storage binding (binding 1) must fail
    * closed and poison both uab_cs_storage_img_unsafe and
    * uab_cs_storage_img_vas.incomplete. */
   struct hk_descriptor_set late_set2;
   memset(late_buf, 0, late_size);
   init_set(&late_set2, late_layout, late_buf, late_size);
   late_set2.base.device = &e->dev.vk;
   VkWriteDescriptorSet late_storage_w2 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&late_set2),
      .dstBinding = 1,
      .dstArrayElement = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = &late_storage,
   };
   hk_UpdateDescriptorSets(dev, 1, &late_storage_w2, 0, NULL);
   assert(!late_set2.cs_storage_img_unsafe);
   assert(!late_set2.uab_cs_storage_img_unsafe);
   assert(!late_set2.uab_cs_storage_img_vas.incomplete);
   assert(late_set2.uab_cs_storage_img_gen == 2 &&
          !late_set2.uab_cs_storage_img_writers);
   const VkCopyDescriptorSet span_copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&late_set2),
      .srcBinding = 0,
      .srcArrayElement = 0,
      .dstSet = hk_descriptor_set_to_handle(&late_set2),
      .dstBinding = 0,
      .dstArrayElement = 11,
      .descriptorCount = 2,
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &span_copy);
   assert(late_set2.cs_storage_img_unsafe);
   assert(late_set2.uab_cs_storage_img_unsafe);
   assert(late_set2.uab_cs_storage_img_vas.incomplete);
   assert(late_set2.uab_cs_storage_img_gen == 4 &&
          !late_set2.uab_cs_storage_img_writers);
   vk_object_base_finish(&late_set2.base);

   /* note_uab_image() overflow (>16 unique plane VAs) marks vas.incomplete
    * without invalidating the coarser uab_cs_storage_img_bloom. */
   struct hk_descriptor_set late_set3;
   memset(late_buf, 0, late_size);
   init_set(&late_set3, late_layout, late_buf, late_size);
   late_set3.base.device = &e->dev.vk;
   struct hk_image ovf_img = imgs[8];
   struct hk_image_view ovf_view = views[8];
   ovf_view.vk.image = &ovf_img.vk;
   uint64_t expected_ovf_bloom = 0;
   for (unsigned i = 0; i < 17; ++i) {
      ovf_img.planes[0].addr = UINT64_C(0x90000000) + (uint64_t)i * 0x10000;
      expected_ovf_bloom |= hk_sync_image_bloom(ovf_img.planes[0].addr);
      VkDescriptorImageInfo oi = {
         .imageView = hk_image_view_to_handle(&ovf_view),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      VkWriteDescriptorSet ow = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&late_set3),
         .dstBinding = 1,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &oi,
      };
      hk_UpdateDescriptorSets(dev, 1, &ow, 0, NULL);
      if (i < 16)
         assert(!late_set3.uab_cs_storage_img_vas.incomplete);
   }
   assert(late_set3.uab_cs_storage_img_vas.incomplete);
   assert(!late_set3.uab_cs_storage_img_unsafe);
   assert(late_set3.uab_cs_storage_img_bloom == expected_ovf_bloom);
   assert(late_set3.uab_cs_storage_img_gen == 34 &&
          !late_set3.uab_cs_storage_img_writers);
   vk_object_base_finish(&late_set3.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &late_layout->vk);
   free(late_buf);

   /* Cross-binding overflow poisoning in write_storage_image_view_desc_array(),
    * write_buffer_view_desc_array(), and hk_UpdateDescriptorSets() (both
    * non-UAB and UAB sets). */
   {
      /* (a) Storage image write starting in a FRAGMENT-only binding and
       *     spilling into a COMPUTE storage image binding. */
      const VkDescriptorSetLayoutBinding stor_ovf_bindings[] = {
         {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
          NULL},
         {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
          NULL},
      };
      const VkDescriptorBindingFlags stor_uab_flags[] = {
         0,
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      };
      const VkDescriptorSetLayoutBindingFlagsCreateInfo stor_uab_info = {
         .sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(stor_uab_flags),
         .pBindingFlags = stor_uab_flags,
      };
      struct hk_descriptor_set_layout *stor_non_uab = create_layout(
         e, 0, stor_ovf_bindings, ARRAY_SIZE(stor_ovf_bindings), NULL);
      struct hk_descriptor_set_layout *stor_uab = create_layout(
         e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
         stor_ovf_bindings, ARRAY_SIZE(stor_ovf_bindings), &stor_uab_info);
      assert(stor_uab->has_uab_cs_images);

      const uint32_t ssz = stor_non_uab->non_variable_descriptor_buffer_size;
      uint8_t *smem = calloc(1, ssz);
      assert(smem);
      const VkDescriptorImageInfo two_stor[2] = {
         {.imageView = hk_image_view_to_handle(&views[0]),
          .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
         {.imageView = hk_image_view_to_handle(&views[1]),
          .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
      };
      const uint64_t two_bloom = hk_sync_image_bloom(imgs[0].planes[0].addr) |
                                 hk_sync_image_bloom(imgs[1].planes[0].addr);

      struct hk_descriptor_set s_plain;
      init_set(&s_plain, stor_non_uab, smem, ssz);
      s_plain.base.device = &e->dev.vk;
      const VkWriteDescriptorSet w_stor_ovf = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&s_plain),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = two_stor,
      };
      hk_UpdateDescriptorSets(dev, 1, &w_stor_ovf, 0, NULL);
      assert(s_plain.cs_img_bloom == two_bloom);
      assert(s_plain.cs_storage_img_bloom == two_bloom);
      vk_object_base_finish(&s_plain.base);

      struct hk_descriptor_set s_uab;
      memset(smem, 0, ssz);
      init_set(&s_uab, stor_uab, smem, ssz);
      s_uab.base.device = &e->dev.vk;
      VkWriteDescriptorSet w_stor_uab = w_stor_ovf;
      w_stor_uab.dstSet = hk_descriptor_set_to_handle(&s_uab);
      hk_UpdateDescriptorSets(dev, 1, &w_stor_uab, 0, NULL);
      assert(s_uab.uab_cs_img_unsafe && s_uab.uab_cs_img_vas.incomplete);
      assert(s_uab.uab_cs_storage_img_unsafe &&
             s_uab.uab_cs_storage_img_vas.incomplete);
      assert(!s_uab.uab_cs_img_writers && !s_uab.uab_cs_storage_img_writers);
      assert(s_uab.uab_cs_storage_img_gen >= 2);
      vk_object_base_finish(&s_uab.base);
      vk_descriptor_set_layout_unref(&e->dev.vk, &stor_uab->vk);
      vk_descriptor_set_layout_unref(&e->dev.vk, &stor_non_uab->vk);
      free(smem);

      /* (b) Uniform texel buffer write (storage=false) starting in a
       *     FRAGMENT-only binding and overflowing into VS/CS bindings must
       *     poison all image/UAB unsafe flags regardless of stage/storage. */
      const VkDescriptorSetLayoutBinding bv_ovf_bindings[] = {
         {0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1,
          VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
         {1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1,
          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT, NULL},
         {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
          NULL},
      };
      const VkDescriptorBindingFlags bv_uab_flags[] = {
         0,
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      };
      const VkDescriptorSetLayoutBindingFlagsCreateInfo bv_uab_info = {
         .sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(bv_uab_flags),
         .pBindingFlags = bv_uab_flags,
      };
      struct hk_descriptor_set_layout *bv_non_uab = create_layout(
         e, 0, bv_ovf_bindings, ARRAY_SIZE(bv_ovf_bindings), NULL);
      struct hk_descriptor_set_layout *bv_uab = create_layout(
         e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
         bv_ovf_bindings, ARRAY_SIZE(bv_ovf_bindings), &bv_uab_info);
      assert(bv_uab->has_uab_vs_images && bv_uab->has_uab_cs_images);

      const uint32_t bvsz = bv_non_uab->non_variable_descriptor_buffer_size;
      uint8_t *bvmem = calloc(1, bvsz);
      assert(bvmem);
      const VkBufferView two_bvs[2] = {
         hk_buffer_view_to_handle(&e->bviews[0]),
         hk_buffer_view_to_handle(&e->bviews[1]),
      };

      struct hk_descriptor_set bv_plain;
      init_set(&bv_plain, bv_non_uab, bvmem, bvsz);
      bv_plain.base.device = &e->dev.vk;
      const VkWriteDescriptorSet w_bv_ovf = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&bv_plain),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
         .pTexelBufferView = two_bvs,
      };
      hk_UpdateDescriptorSets(dev, 1, &w_bv_ovf, 0, NULL);
      assert(bv_plain.vs_img_unsafe);
      assert(bv_plain.gfx_img_unsafe && bv_plain.gfx_img_alias_unsafe);
      assert(bv_plain.cs_img_unsafe && bv_plain.cs_storage_img_unsafe);
      vk_object_base_finish(&bv_plain.base);

      struct hk_descriptor_set bv_uab_set;
      memset(bvmem, 0, bvsz);
      init_set(&bv_uab_set, bv_uab, bvmem, bvsz);
      bv_uab_set.base.device = &e->dev.vk;
      VkWriteDescriptorSet w_bv_uab = w_bv_ovf;
      w_bv_uab.dstSet = hk_descriptor_set_to_handle(&bv_uab_set);
      hk_UpdateDescriptorSets(dev, 1, &w_bv_uab, 0, NULL);
      assert(bv_uab_set.vs_img_unsafe && bv_uab_set.uab_vs_img_vas.incomplete);
      assert(bv_uab_set.uab_cs_img_unsafe &&
             bv_uab_set.uab_cs_img_vas.incomplete);
      assert(bv_uab_set.uab_cs_storage_img_unsafe &&
             bv_uab_set.uab_cs_storage_img_vas.incomplete);
      assert(!bv_uab_set.uab_vs_img_writers &&
             !bv_uab_set.uab_cs_img_writers &&
             !bv_uab_set.uab_cs_storage_img_writers);
      assert(bv_uab_set.uab_vs_img_gen >= 2 &&
             bv_uab_set.uab_cs_storage_img_gen >= 2);
      vk_object_base_finish(&bv_uab_set.base);
      vk_descriptor_set_layout_unref(&e->dev.vk, &bv_uab->vk);
      vk_descriptor_set_layout_unref(&e->dev.vk, &bv_non_uab->vk);
      free(bvmem);

      /* (c) Non-image (UBO) write overflowing a binding on a UAB set must
       *     poison uab_cs_img, uab_cs_storage_img, and uab_vs_img. */
      const VkDescriptorSetLayoutBinding ubo_ovf_bindings[] = {
         {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
          NULL},
         {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
          VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      };
      const VkDescriptorBindingFlags ubo_ovf_flags[] = {
         0,
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      };
      const VkDescriptorSetLayoutBindingFlagsCreateInfo ubo_ovf_info = {
         .sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(ubo_ovf_flags),
         .pBindingFlags = ubo_ovf_flags,
      };
      struct hk_descriptor_set_layout *ubo_uab_layout = create_layout(
         e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
         ubo_ovf_bindings, ARRAY_SIZE(ubo_ovf_bindings), &ubo_ovf_info);
      const uint32_t usz = ubo_uab_layout->non_variable_descriptor_buffer_size;
      uint8_t *umem = calloc(1, usz);
      assert(umem);
      struct hk_descriptor_set uset;
      init_set(&uset, ubo_uab_layout, umem, usz);
      uset.base.device = &e->dev.vk;
      const VkDescriptorBufferInfo two_ubos[2] = {
         {.buffer = hk_buffer_to_handle(&e->buffers[0]), .offset = 0,
          .range = 64},
         {.buffer = hk_buffer_to_handle(&e->buffers[1]), .offset = 0,
          .range = 64},
      };
      const VkWriteDescriptorSet w_ubo_ovf = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&uset),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = two_ubos,
      };
      hk_UpdateDescriptorSets(dev, 1, &w_ubo_ovf, 0, NULL);
      assert(uset.uab_cs_img_unsafe && uset.uab_cs_img_vas.incomplete);
      assert(uset.uab_cs_storage_img_unsafe &&
             uset.uab_cs_storage_img_vas.incomplete);
      assert(uset.vs_img_unsafe && uset.uab_vs_img_vas.incomplete);
      assert(!uset.uab_cs_img_writers && !uset.uab_cs_storage_img_writers &&
             !uset.uab_vs_img_writers);
      vk_object_base_finish(&uset.base);
      vk_descriptor_set_layout_unref(&e->dev.vk, &ubo_uab_layout->vk);
      free(umem);
   }

   /* Tightened vs_img_unsafe copy on has_uab_vs_images:
    * 1) Non-VS single-binding copy does not touch vs_img_unsafe or uab_vs_img.
    * 2) Single-binding copy from a clean non-UAB VS set merges vs_img_bloom
    *    without poisoning vs_img_unsafe while marking uab_vs_img_vas.incomplete
    *    and bracketing uab_vs_img_gen/writers. */
   {
      const VkDescriptorSetLayoutBinding split_vs_bindings[] = {
         {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_VERTEX_BIT,
          NULL},
         {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
          NULL},
      };
      const VkDescriptorBindingFlags split_vs_flags[] = {
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      };
      const VkDescriptorSetLayoutBindingFlagsCreateInfo split_vs_info = {
         .sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = ARRAY_SIZE(split_vs_flags),
         .pBindingFlags = split_vs_flags,
      };
      struct hk_descriptor_set_layout *vs_uab_layout = create_layout(
         e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
         split_vs_bindings, ARRAY_SIZE(split_vs_bindings), &split_vs_info);
      struct hk_descriptor_set_layout *vs_plain_layout = create_layout(
         e, 0, split_vs_bindings, ARRAY_SIZE(split_vs_bindings), NULL);
      assert(vs_uab_layout->has_uab_vs_images &&
             vs_uab_layout->has_uab_cs_images);
      const uint32_t vsz = vs_uab_layout->non_variable_descriptor_buffer_size;
      uint8_t *vmem_src = calloc(1, vsz);
      uint8_t *vmem_dst = calloc(1, vsz);
      assert(vmem_src && vmem_dst);
      struct hk_descriptor_set vsrc, vdst;
      init_set(&vsrc, vs_plain_layout, vmem_src, vsz);
      init_set(&vdst, vs_uab_layout, vmem_dst, vsz);
      vsrc.base.device = &e->dev.vk;
      vdst.base.device = &e->dev.vk;

      const VkDescriptorImageInfo vs_info = {
         .imageView = hk_image_view_to_handle(&views[2]),
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      const VkDescriptorImageInfo cs_info = {
         .imageView = hk_image_view_to_handle(&views[3]),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkWriteDescriptorSet w_vsrc[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = hk_descriptor_set_to_handle(&vsrc),
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = &vs_info,
         },
         {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = hk_descriptor_set_to_handle(&vsrc),
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo = &cs_info,
         },
      };
      hk_UpdateDescriptorSets(dev, 2, w_vsrc, 0, NULL);

      /* Copy CS-only binding 1 -> binding 1: must NOT touch vs_img_unsafe. */
      const VkCopyDescriptorSet copy_cs_only = {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(&vsrc),
         .srcBinding = 1,
         .dstSet = hk_descriptor_set_to_handle(&vdst),
         .dstBinding = 1,
         .descriptorCount = 1,
      };
      hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy_cs_only);
      assert(!vdst.vs_img_unsafe);
      assert(vdst.uab_vs_img_gen == 0 && !vdst.uab_vs_img_writers);

      /* Copy clean non-UAB VS binding 0 -> binding 0: keeps vs_img_unsafe
       * false, merges bloom, marks vas.incomplete, bumps uab_vs_img_gen. */
      const VkCopyDescriptorSet copy_vs_clean = {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(&vsrc),
         .srcBinding = 0,
         .dstSet = hk_descriptor_set_to_handle(&vdst),
         .dstBinding = 0,
         .descriptorCount = 1,
      };
      hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy_vs_clean);
      assert(!vdst.vs_img_unsafe);
      assert(vdst.vs_img_bloom == hk_sync_image_bloom(imgs[2].planes[0].addr));
      assert(vdst.uab_vs_img_vas.incomplete);
      assert(vdst.uab_vs_img_gen == 2 && !vdst.uab_vs_img_writers);

      vk_object_base_finish(&vsrc.base);
      vk_object_base_finish(&vdst.base);
      vk_descriptor_set_layout_unref(&e->dev.vk, &vs_plain_layout->vk);
      vk_descriptor_set_layout_unref(&e->dev.vk, &vs_uab_layout->vk);
      free(vmem_src);
      free(vmem_dst);
   }

   /* Non-buffer overwrites into a VK_DESCRIPTOR_TYPE_MUTABLE_EXT binding must
    * advance buf_update_gen (including sampled-image single-element fast-path
    * bailout, storage image, texel buffer view, and acceleration structure). */
   {
      const VkDescriptorType mut_types[] = {
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
         VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      };
      const VkMutableDescriptorTypeListEXT mut_list = {
         .descriptorTypeCount = ARRAY_SIZE(mut_types),
         .pDescriptorTypes = mut_types,
      };
      const VkDescriptorBindingFlags mut_flags =
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
      const VkDescriptorSetLayoutBindingFlagsCreateInfo mut_flags_info = {
         .sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 1,
         .pBindingFlags = &mut_flags,
      };
      const VkMutableDescriptorTypeCreateInfoEXT mut_info = {
         .sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT,
         .pNext = &mut_flags_info,
         .mutableDescriptorTypeListCount = 1,
         .pMutableDescriptorTypeLists = &mut_list,
      };
      const VkDescriptorSetLayoutBinding mut_binding = {
         0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, 2, VK_SHADER_STAGE_ALL, NULL,
      };
      struct hk_descriptor_set_layout *mut_layout = create_layout(
         e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
         &mut_binding, 1, &mut_info);
      const uint32_t msz = mut_layout->non_variable_descriptor_buffer_size;
      uint8_t *mmem = calloc(1, msz);
      assert(mmem);
      struct hk_descriptor_set mset;
      init_set(&mset, mut_layout, mmem, msz);
      mset.base.device = &e->dev.vk;

      const VkDescriptorBufferInfo m_ubo = {
         .buffer = hk_buffer_to_handle(&e->buffers[0]),
         .offset = 0,
         .range = 64,
      };
      const VkWriteDescriptorSet mw_ubo = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&mset),
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &m_ubo,
      };
      hk_UpdateDescriptorSets(dev, 1, &mw_ubo, 0, NULL);
      assert(mset.buf_update_gen == 2 && !mset.buf_update_writers);

      const VkDescriptorImageInfo m_samp = {
         .imageView = hk_image_view_to_handle(&views[0]),
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
      const VkWriteDescriptorSet mw_samp = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&mset),
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .pImageInfo = &m_samp,
      };
      hk_UpdateDescriptorSets(dev, 1, &mw_samp, 0, NULL);
      assert(mset.buf_update_gen == 4 && !mset.buf_update_writers);

      const VkDescriptorImageInfo m_stor = {
         .imageView = hk_image_view_to_handle(&views[1]),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkWriteDescriptorSet mw_stor = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&mset),
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &m_stor,
      };
      hk_UpdateDescriptorSets(dev, 1, &mw_stor, 0, NULL);
      assert(mset.buf_update_gen == 6 && !mset.buf_update_writers);

      const VkBufferView m_bv = hk_buffer_view_to_handle(&e->bviews[0]);
      const VkWriteDescriptorSet mw_bv = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&mset),
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
         .pTexelBufferView = &m_bv,
      };
      hk_UpdateDescriptorSets(dev, 1, &mw_bv, 0, NULL);
      assert(mset.buf_update_gen == 8 && !mset.buf_update_writers);

      const VkAccelerationStructureKHR m_as =
         vk_acceleration_structure_to_handle(&e->accels[0]);
      const VkWriteDescriptorSetAccelerationStructureKHR m_as_info = {
         .sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
         .accelerationStructureCount = 1,
         .pAccelerationStructures = &m_as,
      };
      const VkWriteDescriptorSet mw_as = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .pNext = &m_as_info,
         .dstSet = hk_descriptor_set_to_handle(&mset),
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      };
      hk_UpdateDescriptorSets(dev, 1, &mw_as, 0, NULL);
      assert(mset.buf_update_gen == 10 && !mset.buf_update_writers);

      vk_object_base_finish(&mset.base);
      vk_descriptor_set_layout_unref(&e->dev.vk, &mut_layout->vk);
      free(mmem);
   }

   /* Buffer descriptor seqlock (buf_update_gen/writers), buf_written_end
    * high-water mark, and has_unsafe_buf positive + negative propagation:
    * non-UAB layouts skip SEQ_CST seqlock bumps on the hot path while still
    * tracking buf_written_end and has_unsafe_buf; UAB layouts bracket writes
    * and copies with buf_update_gen/writers. */
   for (int is_uab = 0; is_uab < 2; ++is_uab) {
      const VkDescriptorSetLayoutBinding buf_bindings[] = {
         {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2, VK_SHADER_STAGE_COMPUTE_BIT,
          NULL},
         {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_COMPUTE_BIT,
          NULL},
      };
      const VkDescriptorBindingFlags buf_bflags[2] = {
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      };
      const VkDescriptorSetLayoutBindingFlagsCreateInfo buf_bflags_info = {
         .sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = 2,
         .pBindingFlags = buf_bflags,
      };
      struct hk_descriptor_set_layout *buf_layout = create_layout(
         e,
         is_uab ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT
                : 0,
         buf_bindings, ARRAY_SIZE(buf_bindings),
         is_uab ? &buf_bflags_info : NULL);
      const uint32_t bsz = buf_layout->non_variable_descriptor_buffer_size;
      uint8_t *bmem_src = calloc(1, bsz);
      uint8_t *bmem_dst = calloc(1, bsz);
      assert(bmem_src && bmem_dst);
      struct hk_descriptor_set bset_src, bset_dst;
      init_set(&bset_src, buf_layout, bmem_src, bsz);
      init_set(&bset_dst, buf_layout, bmem_dst, bsz);
      bset_src.base.device = &e->dev.vk;
      bset_dst.base.device = &e->dev.vk;
      bset_src.buf_written_end_valid = true;
      bset_dst.buf_written_end_valid = true;

      struct hk_buffer clean_bufs[2] = {e->buffers[0], e->buffers[1]};
      clean_bufs[0].storage_backing_handle = 1;
      clean_bufs[1].storage_backing_handle = 2;
      const VkDescriptorBufferInfo bi_clean[2] = {
         {.buffer = hk_buffer_to_handle(&clean_bufs[0]), .offset = 0,
          .range = 1024},
         {.buffer = hk_buffer_to_handle(&clean_bufs[1]), .offset = 0,
          .range = 1024},
      };
      const VkWriteDescriptorSet wb_single = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&bset_src),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &bi_clean[0],
      };
      hk_UpdateDescriptorSets(dev, 1, &wb_single, 0, NULL);
      assert(bset_src.buf_update_gen == (is_uab ? 2u : 0u) &&
             !bset_src.buf_update_writers);
      assert(bset_src.buf_written_end >=
             buf_layout->binding[0].offset + buf_layout->binding[0].stride);
      assert(!bset_src.has_unsafe_buf);

      const VkWriteDescriptorSet wb_arr = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&bset_src),
         .dstBinding = 1,
         .dstArrayElement = 0,
         .descriptorCount = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = bi_clean,
      };
      hk_UpdateDescriptorSets(dev, 1, &wb_arr, 0, NULL);
      assert(bset_src.buf_update_gen == (is_uab ? 4u : 0u) &&
             !bset_src.buf_update_writers);
      assert(bset_src.buf_written_end >=
             buf_layout->binding[1].offset + 2 * buf_layout->binding[1].stride);
      assert(!bset_src.has_unsafe_buf);

      struct hk_buffer raw_buf = clean_bufs[0];
      raw_buf.raw_addr_wrapper = true;
      const VkDescriptorBufferInfo bi_raw = {
         .buffer = hk_buffer_to_handle(&raw_buf),
         .offset = 0,
         .range = 1024,
      };
      const VkWriteDescriptorSet wb_raw = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&bset_src),
         .dstBinding = 0,
         .dstArrayElement = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &bi_raw,
      };
      hk_UpdateDescriptorSets(dev, 1, &wb_raw, 0, NULL);
      assert(bset_src.buf_update_gen == (is_uab ? 6u : 0u) &&
             !bset_src.buf_update_writers);
      assert(bset_src.has_unsafe_buf);

      const VkCopyDescriptorSet cb_unsafe = {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(&bset_src),
         .srcBinding = 0,
         .srcArrayElement = 0,
         .dstSet = hk_descriptor_set_to_handle(&bset_dst),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 1,
      };
      hk_UpdateDescriptorSets(dev, 0, NULL, 1, &cb_unsafe);
      assert(bset_dst.buf_update_gen == (is_uab ? 2u : 0u) &&
             !bset_dst.buf_update_writers);
      assert(bset_dst.has_unsafe_buf);
      assert(bset_dst.buf_written_end == bset_dst.size);

      vk_object_base_finish(&bset_src.base);
      vk_object_base_finish(&bset_dst.base);
      vk_descriptor_set_layout_unref(&e->dev.vk, &buf_layout->vk);
      free(bmem_src);
      free(bmem_dst);
   }

   /* Non-UAB dst_is_cs_img copy with src_spans_bindings must fail closed and
    * mark both cs_img_unsafe and cs_storage_img_unsafe. */
   {
      const VkDescriptorSetLayoutBinding src_span_bindings[] = {
         {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
          NULL},
         {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
          NULL},
      };
      const VkDescriptorSetLayoutBinding dst_cs_bindings[] = {
         {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2, VK_SHADER_STAGE_COMPUTE_BIT,
          NULL},
      };
      struct hk_descriptor_set_layout *src_span_layout = create_layout(
         e, 0, src_span_bindings, ARRAY_SIZE(src_span_bindings), NULL);
      struct hk_descriptor_set_layout *dst_cs_layout = create_layout(
         e, 0, dst_cs_bindings, ARRAY_SIZE(dst_cs_bindings), NULL);
      const uint32_t ssz = src_span_layout->non_variable_descriptor_buffer_size;
      const uint32_t dsz = dst_cs_layout->non_variable_descriptor_buffer_size;
      uint8_t *smem = calloc(1, ssz);
      uint8_t *dmem = calloc(1, dsz);
      assert(smem && dmem);
      struct hk_descriptor_set csrc, cdst;
      init_set(&csrc, src_span_layout, smem, ssz);
      init_set(&cdst, dst_cs_layout, dmem, dsz);
      csrc.base.device = &e->dev.vk;
      cdst.base.device = &e->dev.vk;

      const VkCopyDescriptorSet copy_span = {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(&csrc),
         .srcBinding = 0,
         .srcArrayElement = 0,
         .dstSet = hk_descriptor_set_to_handle(&cdst),
         .dstBinding = 0,
         .dstArrayElement = 0,
         .descriptorCount = 2,
      };
      hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy_span);
      assert(cdst.cs_img_unsafe);
      assert(cdst.cs_storage_img_unsafe);

      vk_object_base_finish(&csrc.base);
      vk_object_base_finish(&cdst.base);
      vk_descriptor_set_layout_unref(&e->dev.vk, &src_span_layout->vk);
      vk_descriptor_set_layout_unref(&e->dev.vk, &dst_cs_layout->vk);
      free(smem);
      free(dmem);
   }

   /* 2b. ALIAS_BIT tracking: matching image_va_alias_gen encodes gen + 1 and
    *     keeps vs_img_unsafe false; a subsequent different gen trips
    *     HK_VS_IMG_ALIAS_UNSAFE + vs_img_unsafe. */
   imgs[0].vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
   imgs[0].va_bind_tracked = true;
   imgs[1].vk.create_flags = VK_IMAGE_CREATE_ALIAS_BIT;
   imgs[1].va_bind_tracked = true;
   e->dev.image_va_alias_gen = 5;

   struct hk_descriptor_set aset;
   init_set(&aset, meta_layout, meta_buf, meta_size);
   aset.base.device = &e->dev.vk;
   const VkWriteDescriptorSet w_alias_same = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&aset),
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = sampled_infos,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_alias_same, 0, NULL);
   assert(aset.vs_img_alias_state == 6);
   assert(!aset.vs_img_unsafe);
   assert(aset.gfx_img_unsafe && aset.gfx_img_view_unsafe);

   e->dev.image_va_alias_gen = 6;
   const VkWriteDescriptorSet w_alias_diff = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&aset),
      .dstBinding = 0,
      .dstArrayElement = 2,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &sampled_infos[0],
   };
   hk_UpdateDescriptorSets(dev, 1, &w_alias_diff, 0, NULL);
   assert(aset.vs_img_alias_state == HK_VS_IMG_ALIAS_UNSAFE);
   assert(aset.vs_img_unsafe);
   vk_object_base_finish(&aset.base);
   imgs[0].vk.create_flags = 0;
   imgs[1].vk.create_flags = 0;

   /* 2c. Combined array with has_va_alias, alias_fd, minmax sampler, and
    *     deferred RGBA4 border sampler (negative on non-RGBA4 view, positive
    *     on RGBA4 view). */
   struct hk_sampler minmax_sampler = e->samplers_1p[0];
   vk_object_base_init(&e->dev.vk, &minmax_sampler.vk.base,
                       VK_OBJECT_TYPE_SAMPLER);
   minmax_sampler.minmax_flags = HK_SAMPLER_REDUCTION_MODE_MIN;

   struct hk_sampler deferred_border = e->samplers_1p[0];
   vk_object_base_init(&e->dev.vk, &deferred_border.vk.base,
                       VK_OBJECT_TYPE_SAMPLER);
   deferred_border.plane_count = 2;
   deferred_border.planes[0].hw = &e->rc_samplers[0];
   deferred_border.planes[1].hw = &e->rc_samplers[1];
   deferred_border.rgba4_clamp_1_hw = &e->rc_samplers[2];
   deferred_border.has_border = true;
   deferred_border.deferred_rgba4_border = true;

   imgs[2].has_va_alias = 1;
   imgs[3].alias_fd = true;
   views[4].is_rgba4 = true;

   struct hk_descriptor_set cset;
   init_set(&cset, meta_layout, meta_buf, meta_size);
   cset.base.device = &e->dev.vk;
   const VkDescriptorImageInfo mixed_infos[2] = {
      {
         .sampler = hk_sampler_to_handle(&minmax_sampler),
         .imageView = hk_image_view_to_handle(&views[2]),
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      },
      {
         .sampler = hk_sampler_to_handle(&deferred_border),
         .imageView = hk_image_view_to_handle(&views[3]),
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      },
   };
   const VkWriteDescriptorSet w_mixed = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&cset),
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = mixed_infos,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_mixed, 0, NULL);
   assert(cset.vs_img_unsafe && cset.gfx_img_unsafe);
   assert(!cset.gfx_img_view_unsafe);
   assert(cset.has_alias_fd);
   assert(cset.has_minmax_sampler);
   /* Negative: deferred RGBA4 combined with non-RGBA4 view must not set flag. */
   assert(cset.border_sampler_flags == 0);

   const VkDescriptorImageInfo rgba4_info = {
      .sampler = hk_sampler_to_handle(&deferred_border),
      .imageView = hk_image_view_to_handle(&views[4]),
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkWriteDescriptorSet w_rgba4 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&cset),
      .dstBinding = 0,
      .dstArrayElement = 2,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &rgba4_info,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_rgba4, 0, NULL);
   assert(cset.border_sampler_flags == HK_BORDER_SAMPLER_CUSTOM);
   vk_object_base_finish(&cset.base);
   vk_object_base_finish(&minmax_sampler.vk.base);
   vk_object_base_finish(&deferred_border.vk.base);
   imgs[2].has_va_alias = 0;

   /* 2d. Fused storage image array tracks blooms, gfx_att_imgs, and alias_fd. */
   struct hk_descriptor_set sset;
   init_set(&sset, meta_layout, meta_buf, meta_size);
   sset.base.device = &e->dev.vk;
   const VkDescriptorImageInfo stor_infos[3] = {
      {.imageView = hk_image_view_to_handle(&views[3]),
       .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
      {.imageView = hk_image_view_to_handle(&views[5]),
       .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
      {.imageView = hk_image_view_to_handle(&views[6]),
       .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
   };
   const VkWriteDescriptorSet w_stor = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&sset),
      .dstBinding = 1,
      .dstArrayElement = 0,
      .descriptorCount = 3,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = stor_infos,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_stor, 0, NULL);
   const uint64_t stor_bloom =
      hk_sync_image_bloom(imgs[3].planes[0].addr) |
      hk_sync_image_bloom(imgs[5].planes[0].addr) |
      hk_sync_image_bloom(imgs[6].planes[0].addr);
   assert(sset.vs_img_bloom == stor_bloom);
   assert(sset.gfx_img_bloom == stor_bloom);
   assert(sset.gfx_img_view_bloom == stor_bloom);
   assert(sset.gfx_att_img_count == 3);
   assert(sset.has_alias_fd);
   assert(!sset.vs_img_unsafe && !sset.gfx_img_unsafe);
   vk_object_base_finish(&sset.base);
   imgs[3].alias_fd = false;

   /* 2e. Fused texel buffer array: all-null views leave unsafe false
    *     (negative), while a non-null view marks vs_img_unsafe & gfx_img_unsafe
    *     (positive). */
   struct hk_descriptor_set tset;
   init_set(&tset, meta_layout, meta_buf, meta_size);
   const VkBufferView null_bvs[4] = {
      VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
   };
   const VkWriteDescriptorSet w_bv_null = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&tset),
      .dstBinding = 2,
      .dstArrayElement = 0,
      .descriptorCount = 4,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      .pTexelBufferView = null_bvs,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_bv_null, 0, NULL);
   assert(!tset.vs_img_unsafe && !tset.gfx_img_unsafe);

   const VkBufferView valid_bvs[2] = {
      VK_NULL_HANDLE, hk_buffer_view_to_handle(&e->bviews[0]),
   };
   const VkWriteDescriptorSet w_bv_valid = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&tset),
      .dstBinding = 2,
      .dstArrayElement = 0,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      .pTexelBufferView = valid_bvs,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_bv_valid, 0, NULL);
   assert(tset.vs_img_unsafe && tset.gfx_img_unsafe);
   vk_object_base_finish(&tset.base);

   free(meta_buf);
   vk_descriptor_set_layout_unref(&e->dev.vk, &meta_layout->vk);

   /* 3. Recycled storage_backings across vkResetDescriptorPool():
    *    compute storage set reuses its backing buffer with stale entries
    *    zeroed, while a subsequent non-storage layout frees it cleanly. */
   const VkDescriptorSetLayoutBinding cs_binding = {
      0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL,
   };
   const VkDescriptorSetLayoutBinding fs_binding = {
      0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL,
   };
   struct hk_descriptor_set_layout *cs_layout =
      create_layout(e, 0, &cs_binding, 1, NULL);
   struct hk_descriptor_set_layout *fs_layout =
      create_layout(e, 0, &fs_binding, 1, NULL);
   assert(cs_layout->has_compute_storage_backing);
   assert(!fs_layout->has_compute_storage_backing);

   const VkDescriptorPoolCreateInfo lin_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = 0,
      .maxSets = 0,
   };
   VkDescriptorPool lin_pool_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(dev, &lin_ci, NULL, &lin_pool_h) ==
          VK_SUCCESS);
   struct hk_descriptor_pool *lin_pool =
      hk_descriptor_pool_from_handle(lin_pool_h);
   const size_t lin_bytes = 4096;
   uint8_t *lin_mem = calloc(1, lin_bytes);
   assert(lin_mem);
   struct agx_va lin_va = {.addr = UINT64_C(0x73000000), .size_B = lin_bytes};
   struct agx_bo lin_bo = {.va = &lin_va, .size = lin_bytes};
   lin_pool->bo = &lin_bo;
   lin_pool->mapped_ptr = lin_mem;

   VkDescriptorSetLayout cs_h = hk_descriptor_set_layout_to_handle(cs_layout);
   VkDescriptorSetLayout fs_h = hk_descriptor_set_layout_to_handle(fs_layout);
   VkDescriptorSet ds_h = VK_NULL_HANDLE;
   const VkDescriptorSetAllocateInfo alloc_cs = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = lin_pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &cs_h,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_cs, &ds_h) == VK_SUCCESS);
   struct hk_descriptor_set *cs_set = hk_descriptor_set_from_handle(ds_h);
   assert(cs_set->storage_backings != NULL);
   assert(cs_set->storage_backing_cap >= cs_layout->binding_count);
   struct hk_storage_backing *orig_backings = cs_set->storage_backings;
   cs_set->storage_backings[0].handle = 0x1234u;

   assert(hk_ResetDescriptorPool(dev, lin_pool_h, 0) == VK_SUCCESS);
   assert(hk_AllocateDescriptorSets(dev, &alloc_cs, &ds_h) == VK_SUCCESS);
   struct hk_descriptor_set *reused_cs = hk_descriptor_set_from_handle(ds_h);
   assert(reused_cs == cs_set);
   assert(reused_cs->storage_backings == orig_backings);
   assert(reused_cs->storage_backing_cap >= cs_layout->binding_count);
   assert(reused_cs->storage_backings[0].handle == 0);

   /* Negative: allocating a non-storage set from the recycled slot frees the
    * old storage_backings instead of leaving it attached. */
   const VkDescriptorSetAllocateInfo alloc_fs = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = lin_pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &fs_h,
   };
   assert(hk_ResetDescriptorPool(dev, lin_pool_h, 0) == VK_SUCCESS);
   assert(hk_AllocateDescriptorSets(dev, &alloc_fs, &ds_h) == VK_SUCCESS);
   struct hk_descriptor_set *reused_fs = hk_descriptor_set_from_handle(ds_h);
   assert(reused_fs == cs_set);
   assert(reused_fs->storage_backings == NULL);
   assert(reused_fs->storage_backing_cap == 0);

   lin_pool->bo = NULL;
   lin_pool->mapped_ptr = NULL;
   hk_DestroyDescriptorPool(dev, lin_pool_h, NULL);
   free(lin_mem);
   vk_descriptor_set_layout_unref(&e->dev.vk, &cs_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &fs_layout->vk);

   /* 4. Push descriptor commit: incremental suffix copy preserves deduplicated
    *    gfx_att_imgs across pushes and overflows cleanly past 8 unique images. */
   const VkDescriptorSetLayoutBinding push_binding = {
      0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 10, VK_SHADER_STAGE_ALL_GRAPHICS,
      NULL,
   };
   struct hk_descriptor_set_layout *push_layout =
      create_layout(e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                    &push_binding, 1, NULL);
   struct hk_push_descriptor_set push_set;
   memset(&push_set, 0, sizeof(push_set));

   VkDescriptorImageInfo push_infos[10];
   for (unsigned i = 0; i < 10; ++i) {
      push_infos[i] = (VkDescriptorImageInfo){
         .imageView = hk_image_view_to_handle(&views[i]),
         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      };
   }

   const VkWriteDescriptorSet p_write0 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 0,
      .descriptorCount = 2,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &push_infos[0],
   };
   assert(hk_push_descriptor_set_update(&push_set, push_layout, 1, &p_write0));
   assert(push_set.gfx_att_img_count == 2);

   const VkWriteDescriptorSet p_write1 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 1,
      .descriptorCount = 3,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &push_infos[1],
   };
   assert(hk_push_descriptor_set_update(&push_set, push_layout, 1, &p_write1));
   assert(push_set.gfx_att_img_count == 4);
   for (unsigned i = 0; i < 4; ++i)
      assert(push_set.gfx_att_imgs[i] == &imgs[i].vk);

   const VkWriteDescriptorSet p_write2 = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstBinding = 0,
      .dstArrayElement = 4,
      .descriptorCount = 5,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &push_infos[4],
   };
   assert(hk_push_descriptor_set_update(&push_set, push_layout, 1, &p_write2));
   assert(push_set.gfx_att_img_count == ARRAY_SIZE(push_set.gfx_att_imgs) + 1);

   vk_descriptor_set_layout_unref(&e->dev.vk, &push_layout->vk);
   for (unsigned i = 0; i < 10; ++i) {
      vk_object_base_finish(&views[i].vk.base);
      vk_object_base_finish(&imgs[i].vk.base);
   }
   destroy_env(e);
}

/* Verify O(1) linear reset invariants and contrasting edge cases:
 * - pool->has_uab_sets bumps UAB gens on reset without scanning pool->sets.
 * - UAB sets eagerly flush on allocation (no deferred uncleaned_span race).
 * - Multi-set allocation failure rollback advances dirty_offset so rolled-back
 *   immutable-sampler bytes are zeroed on the next allocation.
 * - Partial dirty_offset overlap zeroes/tracks only the recycled prefix.
 * - Distant immutable sampler bindings on a virgin linear set flush separately
 *   without widening uncleaned_span over untouched gaps.
 * - Recycled sets with object_name / private_data re-init vk_object_base cleanly.
 * - Linear pool with >32 distinct layouts clears all held_layouts[64] on reset. */
static void
test_lazy_reset_uab_rollback_and_recycle_guards(void)
{
   struct test_env *e = create_env(AGX_CHIP_G17P, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   /* 1. Layout-level UAB set inside a non-UAB linear pool:
    *    - eager dc civac on alloc (uncleaned_span == 0, fence deferred)
    *    - pool->has_uab_sets bumps both UAB gens on hk_ResetDescriptorPool() */
   const VkDescriptorSetLayoutBinding uab_binding = {
      0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2, VK_SHADER_STAGE_ALL, NULL,
   };
   const VkDescriptorBindingFlags uab_flag =
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo uab_flags_ci = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1,
      .pBindingFlags = &uab_flag,
   };
   struct hk_descriptor_set_layout *uab_layout = create_layout(
      e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      &uab_binding, 1, &uab_flags_ci);

   const VkDescriptorSetLayoutBinding plain_binding = {
      0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL,
   };
   struct hk_descriptor_set_layout *plain_layout =
      create_layout(e, 0, &plain_binding, 1, NULL);

   const VkDescriptorPoolCreateInfo lin_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = 0,
      .maxSets = 0,
   };
   VkDescriptorPool pool_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(dev, &lin_ci, NULL, &pool_h) == VK_SUCCESS);
   struct hk_descriptor_pool *pool = hk_descriptor_pool_from_handle(pool_h);
   const size_t pool_size = 4096;
   uint8_t *pool_mem = calloc(1, pool_size);
   assert(pool_mem);
   struct agx_va va = {.addr = UINT64_C(0x74000000), .size_B = pool_size};
   struct agx_bo bo = {
      .va = &va,
      .size = pool_size,
      .flags = AGX_BO_WRITEBACK,
   };
   pool->bo = &bo;
   pool->mapped_ptr = pool_mem;

   /* Prime dirty_offset via a plain allocation + reset, then allocate a UAB set
    * over dirty_offset to verify:
    * - UAB sets eagerly flush on alloc (uncleaned_span == 0, deferred fence)
    * - Resetting a linear pool with has_uab_sets bumps both UAB gens AND
    *   bulk-zeroes + flushes MAX2(used, dirty_offset) with deferred fence and
    *   resets dirty_offset = 0, so the next UAB alloc emits 0 flushes. */
   VkDescriptorSetLayout uab_h = hk_descriptor_set_layout_to_handle(uab_layout);
   VkDescriptorSetLayout plain_h =
      hk_descriptor_set_layout_to_handle(plain_layout);
   VkDescriptorSet ds = VK_NULL_HANDLE;
   const VkDescriptorSetAllocateInfo alloc_plain = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &plain_h,
   };
   const VkDescriptorSetAllocateInfo alloc_uab = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &uab_h,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_plain, &ds) == VK_SUCCESS);
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   assert(pool->dirty_offset > 0);

   /* Allocating a UAB set over dirty_offset zeroes AND eagerly flushes it
    * (leaving uncleaned_span == 0 so concurrent UAB updaters cannot race). */
   memset(pool_mem, 0xaa, pool->dirty_offset);
   hk_desc_clear_unfence_flush();
   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &alloc_uab, &ds) == VK_SUCCESS);
   struct hk_descriptor_set *uab_set = hk_descriptor_set_from_handle(ds);
   assert(pool->has_uab_sets);
   assert(uab_set->uncleaned_span == 0);
   assert(flush_count == 1 && fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover(uab_set->mapped_ptr, pool->dirty_offset));
   for (uint32_t b = 0; b < uab_set->size; ++b)
      assert(((const uint8_t *)uab_set->mapped_ptr)[b] == 0);

   /* Resetting a linear pool with has_uab_sets bumps both UAB gens AND
    * bulk-zeroes/evicts MAX2(used, dirty_offset) with a deferred fence,
    * resetting dirty_offset to 0 so subsequent UAB allocations need 0 flushes. */
   const uint32_t uab_set_size = uab_set->size;
   const uint64_t uab_aid_before = uab_set->alloc_id;
   const uint32_t uab_buf_gen_before = uab_set->buf_update_gen;
   const uint32_t uab_vs_gen_before = uab_set->uab_vs_img_gen;
   const uint32_t uab_cs_gen_before = uab_set->uab_cs_storage_img_gen;
   assert(uab_aid_before != 0);
   assert(uab_set->buf_written_end_valid && uab_set->buf_written_end == 0);
   memset(pool_mem, 0xbb, uab_set_size);
   hk_desc_clear_unfence_flush();
   reset_flushes();
   const uint64_t sg_before = e->dev.uab_sampler_update_gen;
   const uint64_t rg_before = e->dev.uab_resource_update_gen;
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   /* Linear pool reset fast-path must still invalidate alloc_id and bump all
    * deferred UAB seqlock generations before recycling set objects. */
   assert(uab_set->alloc_id == 0);
   assert(uab_set->buf_update_gen == uab_buf_gen_before + 1);
   assert(uab_set->uab_vs_img_gen == uab_vs_gen_before + 1);
   assert(uab_set->uab_cs_storage_img_gen == uab_cs_gen_before + 1);
   assert(!pool->has_uab_sets);
   assert(pool->dirty_offset == 0);
   assert(e->dev.uab_sampler_update_gen == sg_before + 1);
   assert(e->dev.uab_resource_update_gen == rg_before + 1);
   assert(flush_count == 1 && fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover(pool_mem, uab_set_size));
   for (uint32_t b = 0; b < uab_set_size; ++b)
      assert(pool_mem[b] == 0);

   /* Subsequent UAB allocation on the clean pool emits zero flushes and gets a
    * strictly fresh nonzero alloc_id even when recycling the same pointer. */
   hk_desc_drain_flush_fence();
   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &alloc_uab, &ds) == VK_SUCCESS);
   struct hk_descriptor_set *uab_set2 = hk_descriptor_set_from_handle(ds);
   assert(uab_set2 == uab_set);
   assert(uab_set2->alloc_id != 0 && uab_set2->alloc_id != uab_aid_before);
   assert(uab_set2->buf_update_gen == 0 && uab_set2->buf_update_writers == 0);
   assert(flush_count == 0 && fence_count == 0 && !hk_desc_flush_fence_pending);
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   assert(uab_set2->alloc_id == 0);

   /* Non-UAB allocation followed by reset must NOT bump UAB gens. */
   assert(hk_AllocateDescriptorSets(dev, &alloc_plain, &ds) == VK_SUCCESS);
   assert(!pool->has_uab_sets);
   const uint64_t sg_plain = e->dev.uab_sampler_update_gen;
   const uint64_t rg_plain = e->dev.uab_resource_update_gen;
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   assert(e->dev.uab_sampler_update_gen == sg_plain);
   assert(e->dev.uab_resource_update_gen == rg_plain);

   /* 1b. Pool-level VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT linear
    *     pool: rollback leaving linear_offset == 0 && dirty_offset > 0 is
    *     bulk-cleaned on reset (clearing dirty_offset = 0) with deferred fence. */
   {
      const VkDescriptorPoolCreateInfo uab_pool_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
         .maxSets = 0,
      };
      VkDescriptorPool up_h = VK_NULL_HANDLE;
      assert(hk_CreateDescriptorPool(dev, &uab_pool_ci, NULL, &up_h) ==
             VK_SUCCESS);
      struct hk_descriptor_pool *up = hk_descriptor_pool_from_handle(up_h);
      assert(up->linear && up->update_after_bind);
      uint8_t *up_mem = calloc(1, 1024);
      assert(up_mem);
      struct agx_va up_va = {.addr = UINT64_C(0x74200000), .size_B = 1024};
      struct agx_bo up_bo = {
         .va = &up_va,
         .size = 1024,
         .flags = AGX_BO_WRITEBACK,
      };
      up->bo = &up_bo;
      up->mapped_ptr = up_mem;
      const uint32_t uab_sz = align64(uab_layout->non_variable_descriptor_buffer_size,
                                      HK_MIN_UBO_ALIGNMENT);
      up_bo.size = uab_sz + 32; /* fits 1 set, 2nd fails -> rollback */
      VkDescriptorSetLayout two_uab[2] = {uab_h, uab_h};
      VkDescriptorSet rb_out[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
      const VkDescriptorSetAllocateInfo rb_ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = up_h,
         .descriptorSetCount = 2,
         .pSetLayouts = two_uab,
      };
      assert(hk_AllocateDescriptorSets(dev, &rb_ai, rb_out) ==
             VK_ERROR_OUT_OF_POOL_MEMORY);
      assert(up->linear_offset == 0 && up->dirty_offset == uab_sz);
      up_bo.size = 1024;
      memset(up_mem, 0xcc, uab_sz);
      hk_desc_clear_unfence_flush();
      reset_flushes();
      assert(hk_ResetDescriptorPool(dev, up_h, 0) == VK_SUCCESS);
      assert(up->dirty_offset == 0);
      assert(flush_count == 1 && fence_count == 0 && hk_desc_flush_fence_pending);
      assert(flushes_cover(up_mem, uab_sz));
      for (uint32_t b = 0; b < uab_sz; ++b)
         assert(up_mem[b] == 0);
      hk_desc_drain_flush_fence();
      up->bo = NULL;
      up->mapped_ptr = NULL;
      hk_DestroyDescriptorPool(dev, up_h, NULL);
      free(up_mem);
   }

   /* 2. Partial dirty_offset overlap: shrink dirty_offset to 64 B, allocate a
    *    larger set (> 64 B), verify [0, 64) is deferred in pending_zero_len
    *    until bind/flush (leaving [64, size) in its virgin zero state). */
   pool->dirty_offset = 64;
   memset(pool_mem, 0x55, 64);
   memset(pool_mem + 64, 0, pool_size - 64);
   const VkDescriptorSetLayoutBinding big_binding = {
      0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4, VK_SHADER_STAGE_ALL, NULL,
   };
   struct hk_descriptor_set_layout *big_layout =
      create_layout(e, 0, &big_binding, 1, NULL);
   VkDescriptorSetLayout big_h = hk_descriptor_set_layout_to_handle(big_layout);
   const VkDescriptorSetAllocateInfo alloc_big = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &big_h,
   };
   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &alloc_big, &ds) == VK_SUCCESS);
   struct hk_descriptor_set *big_set = hk_descriptor_set_from_handle(ds);
   assert(big_set->size > 64);
   assert(big_set->pending_zero_len == 64);
   assert(big_set->uncleaned_span == 0);
   assert(flush_count == 0);
   hk_descriptor_set_flush_uncleaned(big_set);
   assert(big_set->pending_zero_len == 0);
   assert(flush_count == 1 && flushes_cover(big_set->mapped_ptr, 64));
   for (uint32_t b = 0; b < 64; ++b)
      assert(((const uint8_t *)big_set->mapped_ptr)[b] == 0);
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);

   /* 3. Distant immutable sampler bindings on a virgin linear pool do NOT widen
    *    uncleaned_span across a >128 B untouched middle binding. */
   VkSampler imm_sampler = hk_sampler_to_handle(&e->samplers_1p[0]);
   const VkDescriptorSetLayoutBinding dist_bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, &imm_sampler},
      {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 8, VK_SHADER_STAGE_ALL, NULL},
      {2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, &imm_sampler},
   };
   struct hk_descriptor_set_layout *dist_layout =
      create_layout(e, 0, dist_bindings, ARRAY_SIZE(dist_bindings), NULL);
   VkDescriptorSetLayout dist_h =
      hk_descriptor_set_layout_to_handle(dist_layout);
   pool->dirty_offset = 0;
   memset(pool_mem, 0, pool_size);
   hk_desc_clear_unfence_flush();
   reset_flushes();
   const VkDescriptorSetAllocateInfo alloc_dist = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &dist_h,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_dist, &ds) == VK_SUCCESS);
   struct hk_descriptor_set *dist_set = hk_descriptor_set_from_handle(ds);
   /* Binding 0 flushed immediately on alloc; binding 2 deferred in uncleaned_span. */
   assert(flush_count == 1 && fence_count == 0);
   assert(flushes_cover(
      (uint8_t *)dist_set->mapped_ptr + dist_layout->binding[0].offset,
      dist_layout->binding[0].stride));
   assert(dist_set->uncleaned_span ==
          hk_desc_uncleaned_pack(dist_layout->binding[2].offset,
                                 dist_layout->binding[2].offset +
                                    dist_layout->binding[2].stride));
   hk_descriptor_set_flush_uncleaned(dist_set);
   assert(flush_count == 2);
   assert(flushes_cover(
      (uint8_t *)dist_set->mapped_ptr + dist_layout->binding[2].offset,
      dist_layout->binding[2].stride));
   hk_desc_drain_flush_fence();
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);

   /* 4. Multi-set alloc failure rollback updates dirty_offset so immutable
    *    samplers written by the rolled-back first set are zeroed on reuse. */
   pool->dirty_offset = 0;
   memset(pool_mem, 0, pool_size);
   const uint32_t dist_size =
      align64(dist_layout->non_variable_descriptor_buffer_size,
              HK_MIN_UBO_ALIGNMENT);
   bo.size = dist_size + 64; /* fits 1 dist_set, fails on 2nd */
   VkDescriptorSetLayout two_dist[2] = {dist_h, dist_h};
   VkDescriptorSet rollback_sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   const VkDescriptorSetAllocateInfo alloc_rollback = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool_h,
      .descriptorSetCount = 2,
      .pSetLayouts = two_dist,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_rollback, rollback_sets) ==
          VK_ERROR_OUT_OF_POOL_MEMORY);
   assert(pool->linear_offset == 0);
   assert(pool->dirty_offset == dist_size);
   bo.size = pool_size;
   /* Next plain set allocated at offset 0 defers zeroing of rolled-back
    * immutable bytes into pending_zero_len and zeroes them on bind/flush. */
   assert(hk_AllocateDescriptorSets(dev, &alloc_plain, &ds) == VK_SUCCESS);
   struct hk_descriptor_set *clean_after_rb = hk_descriptor_set_from_handle(ds);
   assert(clean_after_rb->pending_zero_len == clean_after_rb->size);
   hk_descriptor_set_flush_uncleaned(clean_after_rb);
   assert(clean_after_rb->pending_zero_len == 0);
   for (uint32_t b = 0; b < clean_after_rb->size; ++b)
      assert(((const uint8_t *)clean_after_rb->mapped_ptr)[b] == 0);

   /* 5. Recycled sets with debug object_name or private_data re-initialize
    *    vk_object_base cleanly. */
   clean_after_rb->base.object_name =
      vk_strdup(&e->dev.vk.alloc, "test-set", VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   assert(clean_after_rb->base.object_name != NULL);
   uint64_t *pd_slot =
      util_sparse_array_get(&clean_after_rb->base.private_data, 0);
   assert(pd_slot != NULL);
   *pd_slot = UINT64_C(0xdeadbeefcafebabe);
   assert(clean_after_rb->base.private_data.root != 0);
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   assert(hk_AllocateDescriptorSets(dev, &alloc_plain, &ds) == VK_SUCCESS);
   struct hk_descriptor_set *reused_named = hk_descriptor_set_from_handle(ds);
   assert(reused_named->base.object_name == NULL);
   assert(reused_named->base.private_data.root == 0);
   assert(reused_named->base.device == &e->dev.vk);
   assert(reused_named->base.type == VK_OBJECT_TYPE_DESCRIPTOR_SET);
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);

   /* 6. >32 distinct layouts exercise clear_all path on held_layouts[64]. */
   struct hk_descriptor_set_layout *many_layouts[40];
   for (unsigned i = 0; i < ARRAY_SIZE(many_layouts); ++i) {
      many_layouts[i] = create_layout(e, 0, &plain_binding, 1, NULL);
      VkDescriptorSetLayout lh =
         hk_descriptor_set_layout_to_handle(many_layouts[i]);
      const VkDescriptorSetAllocateInfo ai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = pool_h,
         .descriptorSetCount = 1,
         .pSetLayouts = &lh,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai, &ds) == VK_SUCCESS);
   }
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   for (unsigned i = 0; i < ARRAY_SIZE(pool->held_layouts); ++i)
      assert(pool->held_layouts[i] == NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(many_layouts); ++i) {
      assert(p_atomic_read(&many_layouts[i]->vk.ref_cnt) == 1);
      vk_descriptor_set_layout_unref(&e->dev.vk, &many_layouts[i]->vk);
   }

   /* 7. hk_UpdateDescriptorSetWithTemplate() on a recycled set with pending
    *    full uncleaned_span coalesces into one whole-set flush with 0 fences. */
   const VkDescriptorSetLayoutBinding two_ubo_bs[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *two_ubo_l =
      create_layout(e, 0, two_ubo_bs, ARRAY_SIZE(two_ubo_bs), NULL);
   VkDescriptorSetLayout two_ubo_h =
      hk_descriptor_set_layout_to_handle(two_ubo_l);
   const VkDescriptorSetAllocateInfo alloc_two_ubo = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &two_ubo_h,
   };
   struct hk_buffer ubo_buf = {0};
   vk_object_base_init(&e->dev.vk, &ubo_buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   ubo_buf.vk.base.device = &e->dev.vk;
   ubo_buf.vk.size = 4096;
   ubo_buf.vk.device_address = UINT64_C(0x88000000);
   VkDescriptorBufferInfo bi[2] = {
      {.buffer = hk_buffer_to_handle(&ubo_buf), .offset = 0, .range = 256},
      {.buffer = hk_buffer_to_handle(&ubo_buf), .offset = 256, .range = 256},
   };

   struct vk_descriptor_update_template *tpl = calloc(
      1, sizeof(*tpl) + 2 * sizeof(struct vk_descriptor_template_entry));
   assert(tpl);
   vk_object_base_init(&e->dev.vk, &tpl->base,
                       VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE);
   tpl->type = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
   tpl->entry_count = 2;
   tpl->entries[0] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .binding = 0, .array_element = 0, .array_count = 1,
      .offset = 0, .stride = sizeof(VkDescriptorBufferInfo),
   };
   tpl->entries[1] = (struct vk_descriptor_template_entry){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .binding = 1, .array_element = 0, .array_count = 1,
      .offset = sizeof(VkDescriptorBufferInfo),
      .stride = sizeof(VkDescriptorBufferInfo),
   };

   assert(pool->dirty_offset >= 128);
   hk_desc_clear_unfence_flush();
   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &alloc_two_ubo, &ds) == VK_SUCCESS);
   struct hk_descriptor_set *tpl_set = hk_descriptor_set_from_handle(ds);
   assert(tpl_set->pending_zero_len == tpl_set->size);
   assert(tpl_set->uncleaned_span == 0);
   assert(flush_count == 0);
   hk_UpdateDescriptorSetWithTemplate(
      dev, ds, vk_descriptor_update_template_to_handle(tpl), bi);
   assert(tpl_set->pending_zero_len == 0);
   assert(tpl_set->uncleaned_span == 0);
   assert(flush_count == 1 && fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover(tpl_set->mapped_ptr, tpl_set->size));
   hk_desc_drain_flush_fence();
   vk_object_base_finish(&tpl->base);
   free(tpl);

   /* 8. Interleaved A, B, A writes in a single hk_UpdateDescriptorSets() call
    *    where A starts with a partial pending_zero_len [0, 64) that excludes
    *    binding 2 (>128 B away), and B is clean:
    *    A's initial write materializes [0, 64) into uncleaned_span and flushes
    *    on A->B, B flushes, and the second write to A's distant binding 2 is
    *    also flushed. */
   const VkDescriptorSetLayoutBinding aba_bs[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
      {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4, VK_SHADER_STAGE_ALL, NULL},
      {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, NULL},
   };
   struct hk_descriptor_set_layout *aba_l =
      create_layout(e, 0, aba_bs, ARRAY_SIZE(aba_bs), NULL);
   VkDescriptorSetLayout aba_h = hk_descriptor_set_layout_to_handle(aba_l);
   assert(aba_l->binding[2].offset >= 256);
   const VkDescriptorSetAllocateInfo alloc_aba = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &aba_h,
   };
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   pool->dirty_offset = 64; /* partial overlap [0, 64) excludes binding 2 */
   VkDescriptorSet ds_a = VK_NULL_HANDLE, ds_b = VK_NULL_HANDLE;
   assert(hk_AllocateDescriptorSets(dev, &alloc_aba, &ds_a) == VK_SUCCESS);
   assert(hk_AllocateDescriptorSets(dev, &alloc_two_ubo, &ds_b) == VK_SUCCESS);
   struct hk_descriptor_set *set_a = hk_descriptor_set_from_handle(ds_a);
   struct hk_descriptor_set *set_b = hk_descriptor_set_from_handle(ds_b);
   assert(set_a->pending_zero_len == 64 && set_a->uncleaned_span == 0);
   assert(set_b->pending_zero_len == 0 && set_b->uncleaned_span == 0);
   hk_desc_clear_unfence_flush();
   reset_flushes();
   const VkWriteDescriptorSet aba[3] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds_a, .dstBinding = 0, .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
       .pBufferInfo = &bi[0]},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds_b, .dstBinding = 0, .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
       .pBufferInfo = &bi[0]},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds_a, .dstBinding = 2, .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
       .pBufferInfo = &bi[1]},
   };
   hk_UpdateDescriptorSets(dev, 3, aba, 0, NULL);
   assert(set_a->uncleaned_span == 0);
   assert(fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover(set_a->mapped_ptr, 64));
   assert(flushes_cover((uint8_t *)set_a->mapped_ptr + aba_l->binding[2].offset,
                        sizeof(struct hk_buffer_address)));
   assert(flushes_cover(set_b->mapped_ptr, sizeof(struct hk_buffer_address)));
   hk_desc_drain_flush_fence();
   vk_descriptor_set_layout_unref(&e->dev.vk, &aba_l->vk);
   vk_object_base_finish(&ubo_buf.vk.base);
   vk_descriptor_set_layout_unref(&e->dev.vk, &two_ubo_l->vk);

   pool->bo = NULL;
   pool->mapped_ptr = NULL;
   hk_DestroyDescriptorPool(dev, pool_h, NULL);
   free(pool_mem);
   vk_descriptor_set_layout_unref(&e->dev.vk, &dist_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &big_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &plain_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &uab_layout->vk);
   destroy_env(e);
}

static void
test_cs_image_bloom_tracking(void)
{
   struct test_env *e = create_env(AGX_CHIP_G16G, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   struct hk_image imgs[6];
   struct hk_image_view views[6];
   for (unsigned i = 0; i < 6; ++i) {
      memset(&imgs[i], 0, sizeof(imgs[i]));
      vk_object_base_init(&e->dev.vk, &imgs[i].vk.base, VK_OBJECT_TYPE_IMAGE);
      imgs[i].vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      imgs[i].vk.usage =
         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
      imgs[i].plane_count = 1;
      imgs[i].planes[0].addr = UINT64_C(0x30000000) + i * UINT64_C(0x100000);

      memset(&views[i], 0, sizeof(views[i]));
      vk_object_base_init(&e->dev.vk, &views[i].vk.base,
                          VK_OBJECT_TYPE_IMAGE_VIEW);
      views[i].vk.image = &imgs[i].vk;
      views[i].vk.format = VK_FORMAT_R8G8B8A8_UNORM;
      views[i].vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      views[i].plane_count = 1;
      memset(&views[i].planes[0].sampled, 0x10 + i,
             sizeof(views[i].planes[0].sampled));
      memset(&views[i].planes[0].storage, 0x20 + i,
             sizeof(views[i].planes[0].storage));
      views[i].planes[0].sampled_heap_index = i + 1;
      views[i].planes[0].storage_heap_index = i + 11;
   }
   imgs[2].vk.create_flags |= VK_IMAGE_CREATE_ALIAS_BIT;
   imgs[3].vk.tiling = VK_IMAGE_TILING_LINEAR;
   imgs[4].alias_fd = true;
   imgs[5].has_va_alias = 1;

   const uint64_t bloom0 = hk_sync_image_bloom(imgs[0].planes[0].addr);
   const uint64_t bloom1 = hk_sync_image_bloom(imgs[1].planes[0].addr);

   const VkDescriptorSetLayoutBinding cs_bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT,
       NULL},
      {2, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1,
       VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {3, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1,
       VK_SHADER_STAGE_COMPUTE_BIT, NULL},
      {4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
       NULL},
   };
   struct hk_descriptor_set_layout *cs_layout =
      create_layout(e, 0, cs_bindings, ARRAY_SIZE(cs_bindings), NULL);
   assert(!cs_layout->has_uab_cs_images);

   const VkDescriptorBindingFlags uab_flag =
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo uab_flags_ci = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1,
      .pBindingFlags = &uab_flag,
   };
   const VkDescriptorSetLayoutBinding uab_binding = {
      0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL,
   };
   struct hk_descriptor_set_layout *uab_layout = create_layout(
      e, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      &uab_binding, 1, &uab_flags_ci);
   assert(uab_layout->has_uab_cs_images);

   const uint32_t set_size =
      align64(cs_layout->non_variable_descriptor_buffer_size,
              HK_MIN_UBO_ALIGNMENT);
   uint8_t *buf_a = calloc(1, set_size);
   uint8_t *buf_b = calloc(1, set_size);
   uint8_t *buf_uab = calloc(1, align64(
      uab_layout->non_variable_descriptor_buffer_size, HK_MIN_UBO_ALIGNMENT));
   assert(buf_a && buf_b && buf_uab);

   struct hk_descriptor_set set_a, set_b, set_uab;
   init_set(&set_a, cs_layout, buf_a, set_size);
   set_a.base.device = &e->dev.vk;
   init_set(&set_b, cs_layout, buf_b, set_size);
   set_b.base.device = &e->dev.vk;
   init_set(&set_uab, uab_layout, buf_uab,
            align64(uab_layout->non_variable_descriptor_buffer_size,
                    HK_MIN_UBO_ALIGNMENT));
   set_uab.base.device = &e->dev.vk;

   /* 1. Graphics-only sampled image leaves cs_img_bloom untouched. */
   const VkDescriptorImageInfo img0_info = {
      .imageView = hk_image_view_to_handle(&views[0]),
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
   };
   const VkDescriptorImageInfo img1_info = {
      .imageView = hk_image_view_to_handle(&views[1]),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet w_frag = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set_a),
      .dstBinding = 4,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &img0_info,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_frag, 0, NULL);
   assert(set_a.cs_img_bloom == 0 && set_a.cs_storage_img_bloom == 0);
   assert(!set_a.cs_img_unsafe && !set_a.cs_storage_img_unsafe);

   /* 2. Compute sampled image sets cs_img_bloom only (not storage bloom). */
   const VkWriteDescriptorSet w_cs_samp = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set_a),
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &img0_info,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_cs_samp, 0, NULL);
   assert(set_a.cs_img_bloom == bloom0);
   assert(set_a.cs_storage_img_bloom == 0);
   assert(!set_a.cs_img_unsafe && !set_a.cs_storage_img_unsafe);

   /* 3. Compute storage image sets both cs_img_bloom and cs_storage_img_bloom. */
   const VkWriteDescriptorSet w_cs_stor = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&set_a),
      .dstBinding = 1,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .pImageInfo = &img1_info,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_cs_stor, 0, NULL);
   assert(set_a.cs_img_bloom == (bloom0 | bloom1));
   assert(set_a.cs_storage_img_bloom == bloom1);
   assert(!set_a.cs_img_unsafe && !set_a.cs_storage_img_unsafe);

   /* 4. hk_CopyDescriptorSets propagates blooms cleanly across compute bindings,
    *    and fails closed when copying from a non-compute or UAB source. */
   const VkCopyDescriptorSet copy_ok[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(&set_a),
         .srcBinding = 0,
         .dstSet = hk_descriptor_set_to_handle(&set_b),
         .dstBinding = 0,
         .descriptorCount = 1,
      },
      {
         .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
         .srcSet = hk_descriptor_set_to_handle(&set_a),
         .srcBinding = 1,
         .dstSet = hk_descriptor_set_to_handle(&set_b),
         .dstBinding = 1,
         .descriptorCount = 1,
      },
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 2, copy_ok);
   assert(set_b.cs_img_bloom == (bloom0 | bloom1));
   assert(set_b.cs_storage_img_bloom == bloom1);
   assert(!set_b.cs_img_unsafe && !set_b.cs_storage_img_unsafe);

   /* Copy from graphics-only binding to compute binding fails closed. */
   const VkCopyDescriptorSet copy_bad_stage = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&set_a),
      .srcBinding = 4,
      .dstSet = hk_descriptor_set_to_handle(&set_b),
      .dstBinding = 0,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy_bad_stage);
   assert(set_b.cs_img_unsafe);
   assert(!set_b.cs_storage_img_unsafe);

   /* Copy from UAB layout to non-UAB storage binding fails closed on both. */
   const VkCopyDescriptorSet copy_uab = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = hk_descriptor_set_to_handle(&set_uab),
      .srcBinding = 0,
      .dstSet = hk_descriptor_set_to_handle(&set_b),
      .dstBinding = 1,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &copy_uab);
   assert(set_b.cs_img_unsafe && set_b.cs_storage_img_unsafe);

   /* 5. Unsafe images (ALIAS_BIT, LINEAR, alias_fd, has_va_alias) mark
    *    cs_img_unsafe + cs_storage_img_unsafe on storage writes. */
   for (unsigned i = 2; i < 6; ++i) {
      struct hk_descriptor_set uset;
      init_set(&uset, cs_layout, buf_b, set_size);
      uset.base.device = &e->dev.vk;
      const VkDescriptorImageInfo uinfo = {
         .imageView = hk_image_view_to_handle(&views[i]),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
      const VkWriteDescriptorSet w_u = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = hk_descriptor_set_to_handle(&uset),
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &uinfo,
      };
      hk_UpdateDescriptorSets(dev, 1, &w_u, 0, NULL);
      assert(uset.cs_img_unsafe && uset.cs_storage_img_unsafe);
      vk_object_base_finish(&uset.base);
   }

   /* 6. Uniform vs storage texel buffers mark cs_img_unsafe (and
    *    cs_storage_img_unsafe for storage). */
   const VkBufferView bv = hk_buffer_view_to_handle(&e->bviews[0]);
   struct hk_descriptor_set tb_set;
   init_set(&tb_set, cs_layout, buf_b, set_size);
   const VkWriteDescriptorSet w_utb = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&tb_set),
      .dstBinding = 2,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      .pTexelBufferView = &bv,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_utb, 0, NULL);
   assert(tb_set.cs_img_unsafe && !tb_set.cs_storage_img_unsafe);

   const VkWriteDescriptorSet w_stb = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = hk_descriptor_set_to_handle(&tb_set),
      .dstBinding = 3,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      .pTexelBufferView = &bv,
   };
   hk_UpdateDescriptorSets(dev, 1, &w_stb, 0, NULL);
   assert(tb_set.cs_img_unsafe && tb_set.cs_storage_img_unsafe);
   vk_object_base_finish(&tb_set.base);

   vk_object_base_finish(&set_uab.base);
   vk_object_base_finish(&set_b.base);
   vk_object_base_finish(&set_a.base);
   free(buf_uab);
   free(buf_b);
   free(buf_a);
   vk_descriptor_set_layout_unref(&e->dev.vk, &uab_layout->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &cs_layout->vk);
   for (unsigned i = 0; i < 6; ++i) {
      vk_object_base_finish(&views[i].vk.base);
      vk_object_base_finish(&imgs[i].vk.base);
   }
   destroy_env(e);
}

struct pool_zero_bo_mock {
   uint32_t next_handle;
   unsigned alloc_calls;
   bool fail_alloc;
};

static struct pool_zero_bo_mock pool_zero_mock;

static struct agx_bo *
pool_zero_mock_bo_alloc(struct agx_device *dev, size_t size, size_t align,
                        enum agx_bo_flags flags, struct agx_va *va)
{
   (void)va;
   pool_zero_mock.alloc_calls++;
   if (pool_zero_mock.fail_alloc)
      return NULL;
   const uint32_t handle = ++pool_zero_mock.next_handle;
   simple_mtx_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   agx_include_bo_handle(dev, handle);
   simple_mtx_unlock(&dev->bo_map_lock);

   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;
   bo->va = agx_va_alloc(dev, size, align > AIL_PAGESIZE ? align : AIL_PAGESIZE,
                         0, 0);
   assert(bo->va != NULL);
   return bo;
}

static void
pool_zero_mock_bo_mmap(struct agx_device *dev, struct agx_bo *bo,
                       void *fixed_addr, size_t length)
{
   (void)dev;
   (void)fixed_addr;
   bo->_map_size = length ?: bo->size;
   bo->_map = calloc(1, bo->_map_size);
   assert(bo->_map != NULL);
}

static void
pool_zero_mock_bo_munmap(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   free(bo->_map);
   bo->_map = NULL;
   bo->_map_size = 0;
}

static void
pool_zero_mock_bo_free(struct agx_device *dev, uint32_t handle)
{
   (void)dev;
   (void)handle;
}

static int
pool_zero_mock_bo_madvise(struct agx_device *dev, uint32_t handle, bool dontneed,
                          bool *retained)
{
   (void)dev;
   (void)handle;
   (void)dontneed;
   if (retained)
      *retained = true;
   return 0;
}

static void
test_agx3_hal300_and_g18g_pool_and_set_zeroing(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G17G,
      AGX_CHIP_G17S,
      AGX_CHIP_G17C,
      AGX_CHIP_G17D,
      AGX_CHIP_G18G,
      AGX_CHIP_G13G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      const bool expect_zero = agx_chip_agx3_path(chip);

      struct test_env *e = create_env(chip, agx_chip_g17_m5(chip));
      struct agx_device *d = &e->dev.dev;
      memset(&pool_zero_mock, 0, sizeof(pool_zero_mock));
      d->fd = -1;
      d->guard_size = AIL_PAGESIZE;
      d->ops.bo_alloc = pool_zero_mock_bo_alloc;
      d->ops.bo_mmap = pool_zero_mock_bo_mmap;
      d->ops.bo_munmap = pool_zero_mock_bo_munmap;
      d->ops.bo_free = pool_zero_mock_bo_free;
      d->ops.bo_madvise = pool_zero_mock_bo_madvise;
      simple_mtx_init(&d->bo_map_lock, mtx_plain);
      simple_mtx_init(&d->bo_cache.lock, mtx_plain);
      simple_mtx_init(&d->vma_lock, mtx_plain);
      simple_mtx_init(&d->usc_vma_lock, mtx_plain);
      util_sparse_array_init(&d->bo_map, sizeof(struct agx_bo), 64);
      list_inithead(&d->bo_cache.lru);
      for (unsigned i = 0; i < ARRAY_SIZE(d->bo_cache.buckets); ++i)
         list_inithead(&d->bo_cache.buckets[i]);
      util_vma_heap_init(&d->main_heap, UINT64_C(0x10000000),
                         UINT64_C(0x40000000));

      VkDevice dev = hk_device_to_handle(&e->dev);

      /* 1. Recycled BO from userspace BO cache in hk_CreateDescriptorPool():
       *    M5 (HAL300), G18G, and native AGX3 must pass AGX_BO_ZERO_ON_REUSE
       *    and zero all stale bytes; AGX2 (G13G) does not. */
      const enum agx_bo_flags wb =
         hk_g17p_cached_cmd_memory(d) ? AGX_BO_WRITEBACK : 0;
      struct agx_bo *dirty_bo = agx_bo_create(d, AIL_PAGESIZE, 0, wb, "stale");
      assert(dirty_bo != NULL);
      uint8_t *dirty_map = agx_bo_map(dirty_bo);
      assert(dirty_map != NULL);
      memset(dirty_map, 0xde, dirty_bo->size);
      const uint32_t cached_handle = dirty_bo->handle;
      agx_bo_unreference(d, dirty_bo);

      const unsigned allocs_before = pool_zero_mock.alloc_calls;
      const VkDescriptorPoolSize pool_sz = {
         .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = 8,
      };
      const VkDescriptorPoolCreateInfo pool_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
         .maxSets = 4,
         .poolSizeCount = 1,
         .pPoolSizes = &pool_sz,
      };
      VkDescriptorPool free_pool_h = VK_NULL_HANDLE;
      assert(hk_CreateDescriptorPool(dev, &pool_ci, NULL, &free_pool_h) ==
             VK_SUCCESS);
      struct hk_descriptor_pool *free_pool =
         hk_descriptor_pool_from_handle(free_pool_h);
      /* Lazy allocation: zero BOs claimed at pool creation time. */
      assert(free_pool->bo == NULL && free_pool->mapped_ptr == NULL);
      assert(pool_zero_mock.alloc_calls == allocs_before);

      /* 2. First allocation claims the cached BO (with AGX_BO_ZERO_ON_REUSE on
       *    AGX3), and freed-set re-allocation zeroes stale bytes on AGX3. */
      const VkDescriptorSetLayoutBinding b_img = {
         0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2, VK_SHADER_STAGE_ALL, NULL,
      };
      struct hk_descriptor_set_layout *layout =
         create_layout(e, 0, &b_img, 1, NULL);
      VkDescriptorSetLayout lh = hk_descriptor_set_layout_to_handle(layout);
      const VkDescriptorSetAllocateInfo ai_free = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = free_pool_h,
         .descriptorSetCount = 1,
         .pSetLayouts = &lh,
      };
      VkDescriptorSet ds = VK_NULL_HANDLE;
      assert(hk_AllocateDescriptorSets(dev, &ai_free, &ds) == VK_SUCCESS);
      assert(free_pool->bo != NULL && free_pool->mapped_ptr != NULL);
      assert(free_pool->bo->handle == cached_handle);
      assert(pool_zero_mock.alloc_calls == allocs_before);
      for (size_t i = 0; i < free_pool->bo->size; ++i)
         assert(free_pool->mapped_ptr[i] == (expect_zero ? 0 : 0xde));
      struct hk_descriptor_set *s = hk_descriptor_set_from_handle(ds);
      const uint64_t addr0 = s->addr;
      const uint32_t sz0 = s->size;
      assert(sz0 > 0);
      memset(s->mapped_ptr, 0xaa, sz0);
      assert(hk_FreeDescriptorSets(dev, free_pool_h, 1, &ds) == VK_SUCCESS);

      assert(hk_AllocateDescriptorSets(dev, &ai_free, &ds) == VK_SUCCESS);
      s = hk_descriptor_set_from_handle(ds);
      assert(s->addr == addr0 && s->size == sz0);
      for (uint32_t i = 0; i < sz0; ++i)
         assert(((const uint8_t *)s->mapped_ptr)[i] ==
                (expect_zero ? 0 : 0xaa));
      if (expect_zero && s->cpu_cached)
         assert(s->uncleaned_span == hk_desc_uncleaned_pack(0, sz0));
      hk_DestroyDescriptorPool(dev, free_pool_h, NULL);

      /* 3. Linear non-UAB pool reset + lazy re-alloc zeroing. */
      const VkDescriptorPoolCreateInfo lin_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = 0,
         .maxSets = 4,
         .poolSizeCount = 1,
         .pPoolSizes = &pool_sz,
      };
      VkDescriptorPool lin_pool_h = VK_NULL_HANDLE;
      assert(hk_CreateDescriptorPool(dev, &lin_ci, NULL, &lin_pool_h) ==
             VK_SUCCESS);
      struct hk_descriptor_pool *lin_pool =
         hk_descriptor_pool_from_handle(lin_pool_h);
      const VkDescriptorSetAllocateInfo ai_lin = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = lin_pool_h,
         .descriptorSetCount = 1,
         .pSetLayouts = &lh,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai_lin, &ds) == VK_SUCCESS);
      s = hk_descriptor_set_from_handle(ds);
      memset(s->mapped_ptr, 0x5a, s->size);
      assert(hk_ResetDescriptorPool(dev, lin_pool_h, 0) == VK_SUCCESS);
      assert(lin_pool->dirty_offset == sz0);
      assert(hk_AllocateDescriptorSets(dev, &ai_lin, &ds) == VK_SUCCESS);
      s = hk_descriptor_set_from_handle(ds);
      assert(s->pending_zero_len == (expect_zero ? sz0 : 0));
      hk_descriptor_set_flush_uncleaned(s);
      assert(s->pending_zero_len == 0);
      for (uint32_t i = 0; i < sz0; ++i)
         assert(((const uint8_t *)s->mapped_ptr)[i] ==
                (expect_zero ? 0 : 0x5a));
      hk_DestroyDescriptorPool(dev, lin_pool_h, NULL);

      /* 4. Linear UAB pool reset bulk zeroing + dc civac eviction. */
      const VkDescriptorPoolCreateInfo uab_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
         .maxSets = 4,
         .poolSizeCount = 1,
         .pPoolSizes = &pool_sz,
      };
      VkDescriptorPool uab_pool_h = VK_NULL_HANDLE;
      assert(hk_CreateDescriptorPool(dev, &uab_ci, NULL, &uab_pool_h) ==
             VK_SUCCESS);
      struct hk_descriptor_pool *uab_pool =
         hk_descriptor_pool_from_handle(uab_pool_h);
      const VkDescriptorSetAllocateInfo ai_uab = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = uab_pool_h,
         .descriptorSetCount = 1,
         .pSetLayouts = &lh,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai_uab, &ds) == VK_SUCCESS);
      s = hk_descriptor_set_from_handle(ds);
      memset(s->mapped_ptr, 0xbb, sz0);
      hk_desc_clear_unfence_flush();
      reset_flushes();
      assert(hk_ResetDescriptorPool(dev, uab_pool_h, 0) == VK_SUCCESS);
      if (expect_zero) {
         assert(uab_pool->dirty_offset == 0);
         for (uint32_t i = 0; i < sz0; ++i)
            assert(uab_pool->mapped_ptr[i] == 0);
         if ((uab_pool->bo->flags & AGX_BO_WRITEBACK) && util_has_cache_ops()) {
            assert(flush_count == 1 && fence_count == 0 &&
                   hk_desc_flush_fence_pending);
            assert(flushes_cover(uab_pool->mapped_ptr, sz0));
            hk_desc_drain_flush_fence();
         }
      } else {
         assert(uab_pool->dirty_offset == sz0);
         assert(uab_pool->mapped_ptr[0] == 0xbb);
      }
      hk_DestroyDescriptorPool(dev, uab_pool_h, NULL);

      vk_descriptor_set_layout_unref(&e->dev.vk, &layout->vk);
      agx_bo_cache_evict_all(d);
      util_vma_heap_finish(&d->main_heap);
      util_sparse_array_finish(&d->bo_map);
      simple_mtx_destroy(&d->usc_vma_lock);
      simple_mtx_destroy(&d->vma_lock);
      simple_mtx_destroy(&d->bo_cache.lock);
      simple_mtx_destroy(&d->bo_map_lock);
      destroy_env(e);
   }
}

static void
test_lazy_chunked_descriptor_pool(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G17P,
      AGX_CHIP_G13G,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const enum agx_chip chip = chips[c];
      const bool expect_zero = agx_chip_agx3_path(chip);

      struct test_env *e = create_env(chip, agx_chip_g17_m5(chip));
      struct agx_device *d = &e->dev.dev;
      memset(&pool_zero_mock, 0, sizeof(pool_zero_mock));
      d->fd = -1;
      d->guard_size = AIL_PAGESIZE;
      d->ops.bo_alloc = pool_zero_mock_bo_alloc;
      d->ops.bo_mmap = pool_zero_mock_bo_mmap;
      d->ops.bo_munmap = pool_zero_mock_bo_munmap;
      d->ops.bo_free = pool_zero_mock_bo_free;
      d->ops.bo_madvise = pool_zero_mock_bo_madvise;
      simple_mtx_init(&d->bo_map_lock, mtx_plain);
      simple_mtx_init(&d->bo_cache.lock, mtx_plain);
      simple_mtx_init(&d->vma_lock, mtx_plain);
      simple_mtx_init(&d->usc_vma_lock, mtx_plain);
      util_sparse_array_init(&d->bo_map, sizeof(struct agx_bo), 64);
      list_inithead(&d->bo_cache.lru);
      for (unsigned i = 0; i < ARRAY_SIZE(d->bo_cache.buckets); ++i)
         list_inithead(&d->bo_cache.buckets[i]);
      util_vma_heap_init(&d->main_heap, UINT64_C(0x10000000),
                         UINT64_C(0x40000000));

      VkDevice dev = hk_device_to_handle(&e->dev);

      /* Layout whose set size is 8 KiB so crossing 64 KiB + 128 KiB chunks
       * takes only a handful of sets. */
      const VkDescriptorSetLayoutBinding b_big = {
         0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 512, VK_SHADER_STAGE_ALL, NULL,
      };
      struct hk_descriptor_set_layout *big_layout =
         create_layout(e, 0, &b_big, 1, NULL);
      VkDescriptorSetLayout big_lh =
         hk_descriptor_set_layout_to_handle(big_layout);
      const uint32_t big_sz = align64(big_layout->non_variable_descriptor_buffer_size,
                                      HK_MIN_UBO_ALIGNMENT);
      assert(big_sz == 8192);

      /* 1. Huge 4 MiB linear pool allocates 0 BOs at creation time and grows
       *    geometrically (64 KiB -> 128 KiB -> 256 KiB) on demand. */
      const VkDescriptorPoolSize big_pool_sz = {
         .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 262144, /* >= 4 MiB */
      };
      const VkDescriptorPoolCreateInfo lin_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = 0,
         .maxSets = 512,
         .poolSizeCount = 1,
         .pPoolSizes = &big_pool_sz,
      };
      VkDescriptorPool lin_h = VK_NULL_HANDLE;
      assert(hk_CreateDescriptorPool(dev, &lin_ci, NULL, &lin_h) == VK_SUCCESS);
      struct hk_descriptor_pool *lin = hk_descriptor_pool_from_handle(lin_h);
      assert(lin->bo == NULL && lin->allocated_bytes == 0);
      assert(lin->capacity >= 4u * 1024u * 1024u);
      assert(pool_zero_mock.alloc_calls == 0);

      VkDescriptorSet sets[32];
      VkDescriptorSetLayout layouts[32];
      for (unsigned i = 0; i < ARRAY_SIZE(layouts); ++i)
         layouts[i] = big_lh;

      /* Allocate 8 sets (64 KiB) -> stays within Chunk 0 (64 KiB). */
      const VkDescriptorSetAllocateInfo ai8 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = lin_h,
         .descriptorSetCount = 8,
         .pSetLayouts = layouts,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai8, sets) == VK_SUCCESS);
      assert(lin->bo != NULL && lin->bo->size == HK_DESC_POOL_INITIAL_CHUNK_SIZE);
      assert(util_dynarray_num_elements(&lin->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 0);
      assert(lin->allocated_bytes == HK_DESC_POOL_INITIAL_CHUNK_SIZE);
      assert(lin->used_bytes == 8u * big_sz);

      /* Allocate 17 more sets (136 KiB) -> grows Extra 0 (128 KiB) + Extra 1 (256 KiB). */
      const VkDescriptorSetAllocateInfo ai17 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = lin_h,
         .descriptorSetCount = 17,
         .pSetLayouts = layouts,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai17, sets) == VK_SUCCESS);
      assert(util_dynarray_num_elements(&lin->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 2);
      struct hk_descriptor_pool_chunk *ex0 =
         *util_dynarray_element(&lin->extra_chunks,
                                struct hk_descriptor_pool_chunk *, 0);
      struct hk_descriptor_pool_chunk *ex1 =
         *util_dynarray_element(&lin->extra_chunks,
                                struct hk_descriptor_pool_chunk *, 1);
      assert(ex0->bo->size == 128u * 1024u);
      assert(ex1->bo->size == 256u * 1024u);
      assert(lin->allocated_bytes == (64u + 128u + 256u) * 1024u);
      /* Dirty first set of Extra 0 to verify lazy AGX3 zeroing across chunks. */
      memset(ex0->mapped_ptr, 0x5a, big_sz);

      /* 2. Linear reset keeps chunks touched in cycle 1 warm, then reclaims
       *    idle extra chunks after cycle 2 only touches Chunk 0. */
      const unsigned allocs_before_reset = pool_zero_mock.alloc_calls;
      assert(hk_ResetDescriptorPool(dev, lin_h, 0) == VK_SUCCESS);
      assert(util_dynarray_num_elements(&lin->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 2);
      assert(ex0->dirty_offset == 128u * 1024u);
      assert(ex1->dirty_offset == big_sz);

      /* Cycle 2: allocate 9 sets (fills Chunk 0 + 1 set in Extra 0). Zero new
       * BOs allocated; Extra 0's recycled bytes are zeroed on AGX3. */
      const VkDescriptorSetAllocateInfo ai9 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = lin_h,
         .descriptorSetCount = 9,
         .pSetLayouts = layouts,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai9, sets) == VK_SUCCESS);
      assert(pool_zero_mock.alloc_calls == allocs_before_reset);
      struct hk_descriptor_set *s8 = hk_descriptor_set_from_handle(sets[8]);
      assert(s8->mapped_ptr == ex0->mapped_ptr);
      assert(s8->pending_zero_len == (expect_zero ? big_sz : 0));
      hk_descriptor_set_flush_uncleaned(s8);
      assert(s8->pending_zero_len == 0);
      for (uint32_t i = 0; i < big_sz; ++i)
         assert(((const uint8_t *)s8->mapped_ptr)[i] ==
                (expect_zero ? 0 : 0x5a));

      /* Reset after cycle 2: Extra 1 went completely idle and must be freed;
       * Chunk 0 and Extra 0 stay warm. */
      assert(hk_ResetDescriptorPool(dev, lin_h, 0) == VK_SUCCESS);
      assert(util_dynarray_num_elements(&lin->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 1);
      assert(lin->allocated_bytes == (64u + 128u) * 1024u);

      /* Cycle 3: allocate 1 set (only Chunk 0 touched), then reset -> Extra 0
       * is now reclaimed too, leaving only Chunk 0 warm. */
      const VkDescriptorSetAllocateInfo ai1 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = lin_h,
         .descriptorSetCount = 1,
         .pSetLayouts = layouts,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai1, sets) == VK_SUCCESS);
      assert(hk_ResetDescriptorPool(dev, lin_h, 0) == VK_SUCCESS);
      assert(util_dynarray_num_elements(&lin->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 0);
      assert(lin->allocated_bytes == HK_DESC_POOL_INITIAL_CHUNK_SIZE);
      assert(lin->next_chunk_size == 128u * 1024u);

      /* 3. BO alloc failure during chunk growth rolls back cleanly. */
      assert(hk_AllocateDescriptorSets(dev, &ai8, sets) == VK_SUCCESS);
      assert(lin->used_bytes == 8u * big_sz);
      pool_zero_mock.fail_alloc = true;
      agx_bo_cache_evict_all(d);
      VkDescriptorSet fail_sets[2] = {
         (VkDescriptorSet)(uintptr_t)0x1, (VkDescriptorSet)(uintptr_t)0x2,
      };
      const VkDescriptorSetAllocateInfo ai2 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = lin_h,
         .descriptorSetCount = 2,
         .pSetLayouts = layouts,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai2, fail_sets) ==
             VK_ERROR_OUT_OF_DEVICE_MEMORY);
      assert(fail_sets[0] == VK_NULL_HANDLE && fail_sets[1] == VK_NULL_HANDLE);
      assert(lin->used_bytes == 8u * big_sz);
      assert(util_dynarray_num_elements(&lin->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 0);
      pool_zero_mock.fail_alloc = false;
      hk_DestroyDescriptorPool(dev, lin_h, NULL);

      /* 4. Multi-set rollback across a newly created chunk boundary on exact
       *    capacity exhaustion (VK_ERROR_OUT_OF_POOL_MEMORY). */
      agx_bo_cache_evict_all(d);
      const VkDescriptorPoolSize cap_sz = {
         .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 5120, /* ~80 KiB -> capacity = 96 KiB */
      };
      const VkDescriptorPoolCreateInfo cap_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = 0,
         .maxSets = 12,
         .poolSizeCount = 1,
         .pPoolSizes = &cap_sz,
      };
      VkDescriptorPool cap_h = VK_NULL_HANDLE;
      assert(hk_CreateDescriptorPool(dev, &cap_ci, NULL, &cap_h) == VK_SUCCESS);
      struct hk_descriptor_pool *cap = hk_descriptor_pool_from_handle(cap_h);
      const uint32_t max_big_sets = (uint32_t)(cap->capacity / big_sz);
      assert(max_big_sets > 8 && max_big_sets < 16);
      const VkDescriptorSetAllocateInfo ai_cap8 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = cap_h,
         .descriptorSetCount = 8,
         .pSetLayouts = layouts,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai_cap8, sets) == VK_SUCCESS);
      assert(util_dynarray_num_elements(&cap->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 0);
      const uint32_t overflow_n = max_big_sets - 8 + 1;
      const VkDescriptorSetAllocateInfo ai_over = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = cap_h,
         .descriptorSetCount = overflow_n,
         .pSetLayouts = layouts,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai_over, sets) ==
             VK_ERROR_OUT_OF_POOL_MEMORY);
      for (uint32_t i = 0; i < overflow_n; ++i)
         assert(sets[i] == VK_NULL_HANDLE);
      assert(util_dynarray_num_elements(&cap->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 0);
      assert(cap->used_bytes == 8u * big_sz);
      assert(cap->cur_chunk == 0 && cap->linear_offset == 8u * big_sz);
      const VkDescriptorSetAllocateInfo ai_exact = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = cap_h,
         .descriptorSetCount = max_big_sets - 8,
         .pSetLayouts = layouts,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai_exact, sets) == VK_SUCCESS);
      assert(util_dynarray_num_elements(&cap->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 1);
      hk_DestroyDescriptorPool(dev, cap_h, NULL);

      /* 5. Linear UAB multi-chunk reset bulk-zeroes and flushes all touched chunks. */
      agx_bo_cache_evict_all(d);
      const VkDescriptorPoolCreateInfo uab_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
         .maxSets = 32,
         .poolSizeCount = 1,
         .pPoolSizes = &big_pool_sz,
      };
      VkDescriptorPool uab_h = VK_NULL_HANDLE;
      assert(hk_CreateDescriptorPool(dev, &uab_ci, NULL, &uab_h) == VK_SUCCESS);
      struct hk_descriptor_pool *uab = hk_descriptor_pool_from_handle(uab_h);
      const VkDescriptorSetAllocateInfo ai_uab10 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = uab_h,
         .descriptorSetCount = 10,
         .pSetLayouts = layouts,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai_uab10, sets) == VK_SUCCESS);
      assert(util_dynarray_num_elements(&uab->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 1);
      struct hk_descriptor_pool_chunk *uab_ex0 =
         *util_dynarray_element(&uab->extra_chunks,
                                struct hk_descriptor_pool_chunk *, 0);
      memset(uab->mapped_ptr, 0xbb, big_sz);
      memset(uab_ex0->mapped_ptr, 0xcc, big_sz);
      hk_desc_clear_unfence_flush();
      reset_flushes();
      assert(hk_ResetDescriptorPool(dev, uab_h, 0) == VK_SUCCESS);
      if (expect_zero) {
         assert(uab->dirty_offset == 0 && uab_ex0->dirty_offset == 0);
         assert(uab->mapped_ptr[0] == 0 && uab_ex0->mapped_ptr[0] == 0);
         if ((uab->bo->flags & AGX_BO_WRITEBACK) && util_has_cache_ops()) {
            assert(flush_count == 2 && fence_count == 0 &&
                   hk_desc_flush_fence_pending);
            assert(flushes_cover(uab->mapped_ptr, 8u * big_sz));
            assert(flushes_cover(uab_ex0->mapped_ptr, 2u * big_sz));
            hk_desc_drain_flush_fence();
         }
      }
      hk_DestroyDescriptorPool(dev, uab_h, NULL);

      /* 6. FREE_DESCRIPTOR_SET_BIT chunk growth, empty-chunk hysteresis, and
       *    VK_ERROR_FRAGMENTED_POOL enforcement on single-chunk pool. */
      agx_bo_cache_evict_all(d);
      const VkDescriptorPoolCreateInfo free_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
         .maxSets = 512,
         .poolSizeCount = 1,
         .pPoolSizes = &big_pool_sz,
      };
      VkDescriptorPool free_h = VK_NULL_HANDLE;
      assert(hk_CreateDescriptorPool(dev, &free_ci, NULL, &free_h) == VK_SUCCESS);
      struct hk_descriptor_pool *fp = hk_descriptor_pool_from_handle(free_h);
      assert(fp->bo == NULL);

      const VkDescriptorSetAllocateInfo ai_f25 = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = free_h,
         .descriptorSetCount = 25,
         .pSetLayouts = layouts,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai_f25, sets) == VK_SUCCESS);
      assert(util_dynarray_num_elements(&fp->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 2);
      assert(hk_FreeDescriptorSets(dev, free_h, 17, &sets[8]) == VK_SUCCESS);
      assert(util_dynarray_num_elements(&fp->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 1);
      assert(hk_FreeDescriptorSets(dev, free_h, 8, &sets[0]) == VK_SUCCESS);
      assert(util_dynarray_num_elements(&fp->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 0);
      assert(fp->allocated_bytes == HK_DESC_POOL_INITIAL_CHUNK_SIZE);
      assert(fp->used_bytes == 0);
      hk_DestroyDescriptorPool(dev, free_h, NULL);

      agx_bo_cache_evict_all(d);
      const VkDescriptorSetLayoutBinding b_small = {
         0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 64, VK_SHADER_STAGE_ALL, NULL,
      };
      const VkDescriptorSetLayoutBinding b_dbl = {
         0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 128, VK_SHADER_STAGE_ALL, NULL,
      };
      struct hk_descriptor_set_layout *small_layout =
         create_layout(e, 0, &b_small, 1, NULL);
      struct hk_descriptor_set_layout *dbl_layout =
         create_layout(e, 0, &b_dbl, 1, NULL);
      const uint32_t small_sz =
         align64(small_layout->non_variable_descriptor_buffer_size,
                 HK_MIN_UBO_ALIGNMENT);
      const uint32_t dbl_sz =
         align64(dbl_layout->non_variable_descriptor_buffer_size,
                 HK_MIN_UBO_ALIGNMENT);
      assert(small_sz == 1024 && dbl_sz == 2048);

      const VkDescriptorPoolSize frag_pool_sz = {
         .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 1024, /* 16 KiB + 32*64 -> 32 KiB single chunk */
      };
      const VkDescriptorPoolCreateInfo frag_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
         .maxSets = 32,
         .poolSizeCount = 1,
         .pPoolSizes = &frag_pool_sz,
      };
      VkDescriptorPool frag_h = VK_NULL_HANDLE;
      assert(hk_CreateDescriptorPool(dev, &frag_ci, NULL, &frag_h) == VK_SUCCESS);
      struct hk_descriptor_pool *frag = hk_descriptor_pool_from_handle(frag_h);
      assert(frag->capacity <= HK_DESC_POOL_INITIAL_CHUNK_SIZE);
      const uint32_t n_small = (uint32_t)(frag->capacity / small_sz);
      assert(n_small >= 16 && n_small <= 32);
      VkDescriptorSetLayout small_lh =
         hk_descriptor_set_layout_to_handle(small_layout);
      VkDescriptorSetLayout dbl_lh =
         hk_descriptor_set_layout_to_handle(dbl_layout);
      VkDescriptorSet frag_sets[32];
      VkDescriptorSetLayout frag_layouts[32];
      for (uint32_t i = 0; i < n_small; ++i)
         frag_layouts[i] = small_lh;
      const VkDescriptorSetAllocateInfo ai_frag = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = frag_h,
         .descriptorSetCount = n_small,
         .pSetLayouts = frag_layouts,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai_frag, frag_sets) == VK_SUCCESS);
      assert(frag->bo != NULL && frag->bo->size == frag->capacity);
      for (uint32_t i = 0; i < n_small; i += 2)
         assert(hk_FreeDescriptorSets(dev, frag_h, 1, &frag_sets[i]) ==
                VK_SUCCESS);
      VkDescriptorSet dbl_set = VK_NULL_HANDLE;
      const VkDescriptorSetAllocateInfo ai_dbl = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = frag_h,
         .descriptorSetCount = 1,
         .pSetLayouts = &dbl_lh,
      };
      assert(hk_AllocateDescriptorSets(dev, &ai_dbl, &dbl_set) ==
             VK_ERROR_FRAGMENTED_POOL);
      assert(dbl_set == VK_NULL_HANDLE);
      assert(util_dynarray_num_elements(&frag->extra_chunks,
                                        struct hk_descriptor_pool_chunk *) == 0);
      hk_DestroyDescriptorPool(dev, frag_h, NULL);

      vk_descriptor_set_layout_unref(&e->dev.vk, &dbl_layout->vk);
      vk_descriptor_set_layout_unref(&e->dev.vk, &small_layout->vk);
      vk_descriptor_set_layout_unref(&e->dev.vk, &big_layout->vk);
      agx_bo_cache_evict_all(d);
      util_vma_heap_finish(&d->main_heap);
      util_sparse_array_finish(&d->bo_map);
      simple_mtx_destroy(&d->usc_vma_lock);
      simple_mtx_destroy(&d->vma_lock);
      simple_mtx_destroy(&d->bo_cache.lock);
      simple_mtx_destroy(&d->bo_map_lock);
      destroy_env(e);
   }
}

static void
test_deferred_zero_full_cover_template_and_p56(void)
{
   struct test_env *e = create_env(AGX_CHIP_G16G, false);
   VkDevice dev = hk_device_to_handle(&e->dev);

   /* 1. Layout with an 8-byte inter-binding alignment hole (72B SAMPLED_IMAGE
    *    at [0, 72), 8B hole at [72, 80), 16B UBO at [80, 96), 72B SAMPLER at
    *    [96, 168), and 24B trailing HK_MIN_UBO_ALIGNMENT pad [168, 192)). */
   const VkDescriptorSetLayoutBinding hole_bindings[] = {
      {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
       NULL},
      {2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL},
   };
   struct hk_descriptor_set_layout *hole_l =
      create_layout(e, 0, hole_bindings, ARRAY_SIZE(hole_bindings), NULL);
   assert(hole_l->layout_id != 0);
   assert(hole_l->pad_holes_complete);
   assert(hole_l->pad_hole_count == 2);
   assert(hole_l->pad_holes[0].offset == 72 && hole_l->pad_holes[0].size == 8);
   assert(hole_l->pad_holes[1].offset == 168 && hole_l->pad_holes[1].size == 24);
   assert(!hole_l->has_compute_storage_backing);

   /* Graphics-only SSBO layout does not allocate compute storage_backings. */
   const VkDescriptorSetLayoutBinding gfx_ssbo_b = {
      0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL,
   };
   struct hk_descriptor_set_layout *gfx_ssbo_l =
      create_layout(e, 0, &gfx_ssbo_b, 1, NULL);
   assert(!gfx_ssbo_l->has_compute_storage_backing);

   struct tpl_payload {
      VkDescriptorImageInfo img;
      VkDescriptorBufferInfo buf;
      VkDescriptorImageInfo samp;
   };
   const VkDescriptorUpdateTemplateEntry full_entries[3] = {
      {
         .dstBinding = 2, .dstArrayElement = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .offset = offsetof(struct tpl_payload, samp),
         .stride = sizeof(VkDescriptorImageInfo),
      },
      {
         .dstBinding = 0, .dstArrayElement = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .offset = offsetof(struct tpl_payload, img),
         .stride = sizeof(VkDescriptorImageInfo),
      },
      {
         .dstBinding = 1, .dstArrayElement = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .offset = offsetof(struct tpl_payload, buf),
         .stride = sizeof(VkDescriptorBufferInfo),
      },
   };
   const VkDescriptorUpdateTemplateCreateInfo full_tpl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = 3,
      .pDescriptorUpdateEntries = full_entries,
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = hk_descriptor_set_layout_to_handle(hole_l),
   };
   VkDescriptorUpdateTemplate full_tpl_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorUpdateTemplate(dev, &full_tpl_ci, NULL,
                                            &full_tpl_h) == VK_SUCCESS);
   struct vk_descriptor_update_template *full_tpl =
      vk_descriptor_update_template_from_handle(full_tpl_h);
   assert(full_tpl->driver_full_cover_layout_id == hole_l->layout_id);

   /* Partial template (omitting binding 2) must NOT be marked full_cover. */
   const VkDescriptorUpdateTemplateCreateInfo partial_tpl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = 2,
      .pDescriptorUpdateEntries = &full_entries[1],
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = hk_descriptor_set_layout_to_handle(hole_l),
   };
   VkDescriptorUpdateTemplate partial_tpl_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorUpdateTemplate(dev, &partial_tpl_ci, NULL,
                                            &partial_tpl_h) == VK_SUCCESS);
   struct vk_descriptor_update_template *partial_tpl =
      vk_descriptor_update_template_from_handle(partial_tpl_h);
   assert(partial_tpl->driver_full_cover_layout_id == 0);

   /* Negative full_cover cases: immutable samplers, MUTABLE_EXT, variable count. */
   VkSampler imm_s = hk_sampler_to_handle(&e->samplers_1p[0]);
   const VkDescriptorSetLayoutBinding imm_b = {
      0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, &imm_s,
   };
   struct hk_descriptor_set_layout *imm_l = create_layout(e, 0, &imm_b, 1, NULL);
   const VkDescriptorUpdateTemplateEntry imm_e = {
      .dstBinding = 0, .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
   };
   const VkDescriptorUpdateTemplateCreateInfo imm_tpl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = 1,
      .pDescriptorUpdateEntries = &imm_e,
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = hk_descriptor_set_layout_to_handle(imm_l),
   };
   VkDescriptorUpdateTemplate imm_tpl_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorUpdateTemplate(dev, &imm_tpl_ci, NULL,
                                            &imm_tpl_h) == VK_SUCCESS);
   assert(vk_descriptor_update_template_from_handle(imm_tpl_h)
             ->driver_full_cover_layout_id == 0);
   vk_descriptor_update_template_unref(
      &e->dev.vk, vk_descriptor_update_template_from_handle(imm_tpl_h));
   vk_descriptor_set_layout_unref(&e->dev.vk, &imm_l->vk);

   const VkDescriptorBindingFlags var_flag =
      VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo var_flags_ci = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 1,
      .pBindingFlags = &var_flag,
   };
   const VkDescriptorSetLayoutBinding var_b = {
      0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4, VK_SHADER_STAGE_FRAGMENT_BIT,
      NULL,
   };
   struct hk_descriptor_set_layout *var_l =
      create_layout(e, 0, &var_b, 1, &var_flags_ci);
   const VkDescriptorUpdateTemplateEntry var_e = {
      .dstBinding = 0, .descriptorCount = 4,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
   };
   const VkDescriptorUpdateTemplateCreateInfo var_tpl_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
      .descriptorUpdateEntryCount = 1,
      .pDescriptorUpdateEntries = &var_e,
      .templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
      .descriptorSetLayout = hk_descriptor_set_layout_to_handle(var_l),
   };
   VkDescriptorUpdateTemplate var_tpl_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorUpdateTemplate(dev, &var_tpl_ci, NULL,
                                            &var_tpl_h) == VK_SUCCESS);
   assert(vk_descriptor_update_template_from_handle(var_tpl_h)
             ->driver_full_cover_layout_id == 0);
   vk_descriptor_update_template_unref(
      &e->dev.vk, vk_descriptor_update_template_from_handle(var_tpl_h));
   vk_descriptor_set_layout_unref(&e->dev.vk, &var_l->vk);

   /* Set up a linear WB pool and prime dirty_offset. */
   const VkDescriptorPoolCreateInfo lin_ci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = 0,
      .maxSets = 0,
   };
   VkDescriptorPool pool_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(dev, &lin_ci, NULL, &pool_h) == VK_SUCCESS);
   struct hk_descriptor_pool *pool = hk_descriptor_pool_from_handle(pool_h);
   const size_t pool_size = 8192;
   uint8_t *pool_mem = calloc(1, pool_size);
   assert(pool_mem);
   struct agx_va va = {.addr = UINT64_C(0x75000000), .size_B = pool_size};
   struct agx_bo bo = {
      .va = &va, .size = pool_size, .flags = AGX_BO_WRITEBACK,
   };
   pool->bo = &bo;
   pool->mapped_ptr = pool_mem;

   VkDescriptorSetLayout hole_h = hk_descriptor_set_layout_to_handle(hole_l);
   const VkDescriptorSetAllocateInfo alloc_hole = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &hole_h,
   };
   VkDescriptorSet ds = VK_NULL_HANDLE;

   /* Build expected bytes via hk_UpdateDescriptorSets on a clean virgin set
    * to prove full_cover + single_fast produces byte-identical output. */
   const struct tpl_payload payload = {
      .img = {.imageView = hk_image_view_to_handle(&e->views_1p[0]),
              .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      .buf = {.buffer = hk_buffer_to_handle(&e->buffers[0]),
              .offset = 0, .range = 256},
      .samp = {.sampler = hk_sampler_to_handle(&e->samplers_1p[0])},
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_hole, &ds) == VK_SUCCESS);
   struct hk_descriptor_set *ref_set = hk_descriptor_set_from_handle(ds);
   const uint32_t hole_sz = ref_set->size;
   assert(hole_sz == 192);
   const VkWriteDescriptorSet ref_writes[3] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds, .dstBinding = 0, .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
       .pImageInfo = &payload.img},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds, .dstBinding = 1, .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
       .pBufferInfo = &payload.buf},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds, .dstBinding = 2, .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
       .pImageInfo = &payload.samp},
   };
   hk_UpdateDescriptorSets(dev, 3, ref_writes, 0, NULL);
   uint8_t expected[192];
   memcpy(expected, ref_set->mapped_ptr, hole_sz);

   /* 2. Full-cover template on recycled linear set:
    *    - alloc defers zeroing (sentinel 0x5a untouched, 0 flushes)
    *    - full_cover template zeroes both alignment holes, overwrites all
    *      bindings byte-identically to reference, and emits 1 single flush. */
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   assert(pool->dirty_offset == hole_sz);
   memset(pool_mem, 0x5a, hole_sz);
   hk_desc_clear_unfence_flush();
   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &alloc_hole, &ds) == VK_SUCCESS);
   struct hk_descriptor_set *fc_set = hk_descriptor_set_from_handle(ds);
   assert(fc_set->pending_zero_len == hole_sz);
   assert(fc_set->uncleaned_span == 0);
   assert(flush_count == 0);
   /* Confirm deferred: alloc did not touch the recycled bytes yet. */
   assert(((const uint8_t *)fc_set->mapped_ptr)[0] == 0x5a);
   assert(((const uint8_t *)fc_set->mapped_ptr)[72] == 0x5a);
   hk_UpdateDescriptorSetWithTemplate(dev, ds, full_tpl_h, &payload);
   assert(fc_set->pending_zero_len == 0);
   assert(fc_set->uncleaned_span == 0);
   assert(flush_count == 1 && fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover(fc_set->mapped_ptr, hole_sz));
   assert(memcmp(fc_set->mapped_ptr, expected, hole_sz) == 0);
   /* Both alignment holes [72, 80) and [168, 192) are zeroed. */
   for (uint32_t b = 72; b < 80; ++b)
      assert(((const uint8_t *)fc_set->mapped_ptr)[b] == 0);
   for (uint32_t b = 168; b < 192; ++b)
      assert(((const uint8_t *)fc_set->mapped_ptr)[b] == 0);
   hk_desc_drain_flush_fence();

   /* 2b. Compatible-but-distinct layout has a different layout_id (no ABA):
    *     updating a set allocated with hole_l2 using full_tpl does not rely on
    *     hole_l's full_cover_layout_id and still materializes zeroes cleanly. */
   struct hk_descriptor_set_layout *hole_l2 =
      create_layout(e, 0, hole_bindings, ARRAY_SIZE(hole_bindings), NULL);
   assert(hole_l2->layout_id != 0 && hole_l2->layout_id != hole_l->layout_id);
   VkDescriptorSetLayout hole_h2 = hk_descriptor_set_layout_to_handle(hole_l2);
   const VkDescriptorSetAllocateInfo alloc_hole2 = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &hole_h2,
   };
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   memset(pool_mem, 0x5a, hole_sz);
   hk_desc_clear_unfence_flush();
   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &alloc_hole2, &ds) == VK_SUCCESS);
   hk_UpdateDescriptorSetWithTemplate(dev, ds, full_tpl_h, &payload);
   assert(memcmp(hk_descriptor_set_from_handle(ds)->mapped_ptr, expected,
                 hole_sz) == 0);
   assert(flush_count == 1 && fence_count == 0 && hk_desc_flush_fence_pending);
   hk_desc_drain_flush_fence();
   vk_descriptor_set_layout_unref(&e->dev.vk, &hole_l2->vk);

   /* 3. Partial template on recycled linear set materializes full zeroes so
    *    unwritten binding 2 [96, 168) is zeroed (no stale 0x5a bytes). */
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   memset(pool_mem, 0x5a, hole_sz);
   hk_desc_clear_unfence_flush();
   reset_flushes();
   assert(hk_AllocateDescriptorSets(dev, &alloc_hole, &ds) == VK_SUCCESS);
   struct hk_descriptor_set *pt_set = hk_descriptor_set_from_handle(ds);
   assert(pt_set->pending_zero_len == hole_sz);
   hk_UpdateDescriptorSetWithTemplate(dev, ds, partial_tpl_h, &payload);
   assert(pt_set->pending_zero_len == 0);
   assert(flush_count == 1 && fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover(pt_set->mapped_ptr, hole_sz));
   assert(memcmp(pt_set->mapped_ptr, expected, 96) == 0);
   for (uint32_t b = 96; b < hole_sz; ++b)
      assert(((const uint8_t *)pt_set->mapped_ptr)[b] == 0);
   hk_desc_drain_flush_fence();

   /* 4. Multi-entry non-full_cover template on a clean virgin set coalesces
    *    adjacent entries into a single dc civac flush. */
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   pool->dirty_offset = 0;
   memset(pool_mem, 0, pool_size);
   assert(hk_AllocateDescriptorSets(dev, &alloc_hole, &ds) == VK_SUCCESS);
   struct hk_descriptor_set *clean_set = hk_descriptor_set_from_handle(ds);
   assert(clean_set->pending_zero_len == 0 && clean_set->uncleaned_span == 0);
   hk_desc_clear_unfence_flush();
   reset_flushes();
   hk_UpdateDescriptorSetWithTemplate(dev, ds, partial_tpl_h, &payload);
   assert(flush_count == 1 && fence_count == 0 && hk_desc_flush_fence_pending);
   assert(flushes_cover(clean_set->mapped_ptr, 96));
   hk_desc_drain_flush_fence();

   /* 5. vkCopyDescriptorSets reading from a never-updated recycled srcSet with
    *    pending_zero_len > 0 materializes zeroes (never copies stale 0x5a). */
   assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
   pool->dirty_offset = hole_sz * 2;
   memset(pool_mem, 0x5a, hole_sz * 2);
   VkDescriptorSetLayout two_hole[2] = {hole_h, hole_h};
   VkDescriptorSet copy_pair[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
   const VkDescriptorSetAllocateInfo alloc_pair = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool_h,
      .descriptorSetCount = 2,
      .pSetLayouts = two_hole,
   };
   assert(hk_AllocateDescriptorSets(dev, &alloc_pair, copy_pair) == VK_SUCCESS);
   struct hk_descriptor_set *src_uninit = hk_descriptor_set_from_handle(copy_pair[0]);
   struct hk_descriptor_set *dst_uninit = hk_descriptor_set_from_handle(copy_pair[1]);
   assert(src_uninit->pending_zero_len == hole_sz);
   assert(dst_uninit->pending_zero_len == hole_sz);
   const VkCopyDescriptorSet cp = {
      .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
      .srcSet = copy_pair[0], .srcBinding = 1,
      .dstSet = copy_pair[1], .dstBinding = 1,
      .descriptorCount = 1,
   };
   hk_UpdateDescriptorSets(dev, 0, NULL, 1, &cp);
   assert(src_uninit->pending_zero_len == 0 && dst_uninit->pending_zero_len == 0);
   for (uint32_t b = 0; b < hole_sz; ++b) {
      assert(((const uint8_t *)src_uninit->mapped_ptr)[b] == 0);
      assert(((const uint8_t *)dst_uninit->mapped_ptr)[b] == 0);
   }
   hk_desc_drain_flush_fence();

   /* 6. Pool-batched alloc_id uniqueness across >1024 allocations and 2 pools. */
   VkDescriptorPool pool2_h = VK_NULL_HANDLE;
   assert(hk_CreateDescriptorPool(dev, &lin_ci, NULL, &pool2_h) == VK_SUCCESS);
   struct hk_descriptor_pool *pool2 = hk_descriptor_pool_from_handle(pool2_h);
   uint8_t *pool2_mem = calloc(1, pool_size);
   assert(pool2_mem);
   struct agx_va va2 = {.addr = UINT64_C(0x76000000), .size_B = pool_size};
   struct agx_bo bo2 = {.va = &va2, .size = pool_size};
   pool2->bo = &bo2;
   pool2->mapped_ptr = pool2_mem;

   uint64_t prev_id1 = 0, prev_id2 = 0;
   const VkDescriptorSetAllocateInfo alloc_p2 = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool2_h,
      .descriptorSetCount = 1,
      .pSetLayouts = &hole_h,
   };
   for (unsigned iter = 0; iter < 1100; ++iter) {
      assert(hk_ResetDescriptorPool(dev, pool_h, 0) == VK_SUCCESS);
      assert(hk_AllocateDescriptorSets(dev, &alloc_hole, &ds) == VK_SUCCESS);
      uint64_t id1 = hk_descriptor_set_from_handle(ds)->alloc_id;
      assert(id1 != 0 && id1 > prev_id1);
      prev_id1 = id1;
      if (iter < 10) {
         assert(hk_ResetDescriptorPool(dev, pool2_h, 0) == VK_SUCCESS);
         assert(hk_AllocateDescriptorSets(dev, &alloc_p2, &ds) == VK_SUCCESS);
         uint64_t id2 = hk_descriptor_set_from_handle(ds)->alloc_id;
         assert(id2 != 0 && id2 > prev_id2 && id2 != id1);
         prev_id2 = id2;
      }
   }

   /* 7. get_storage_buffer_address short-circuit caches qcopy_gpu_bound_demoted
    *    once mem->qcopy_gpu_conflict_demoted is set. */
   struct hk_device_memory qmem = {0};
   vk_object_base_init(&e->dev.vk, &qmem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   qmem.qcopy_gpu_conflict_demoted = true;
   struct hk_buffer qbuf = {0};
   vk_object_base_init(&e->dev.vk, &qbuf.vk.base, VK_OBJECT_TYPE_BUFFER);
   qbuf.vk.size = 4096;
   qbuf.vk.device_address = UINT64_C(0x90000000);
   qbuf.qcopy_dst_mem = &qmem;
   assert(!qbuf.qcopy_gpu_bound_demoted);
   const VkDescriptorBufferInfo qbi = {
      .buffer = hk_buffer_to_handle(&qbuf), .offset = 0, .range = 256,
   };
   const VkWriteDescriptorSet qw = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = ds, .dstBinding = 1, .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .pBufferInfo = &qbi,
   };
   hk_UpdateDescriptorSets(dev, 1, &qw, 0, NULL);
   assert(qbuf.qcopy_gpu_bound_demoted);
   vk_object_base_finish(&qbuf.vk.base);
   vk_object_base_finish(&qmem.vk.base);

   pool2->bo = NULL;
   pool2->mapped_ptr = NULL;
   hk_DestroyDescriptorPool(dev, pool2_h, NULL);
   free(pool2_mem);
   pool->bo = NULL;
   pool->mapped_ptr = NULL;
   hk_DestroyDescriptorPool(dev, pool_h, NULL);
   free(pool_mem);
   vk_descriptor_update_template_unref(&e->dev.vk, full_tpl);
   vk_descriptor_update_template_unref(&e->dev.vk, partial_tpl);
   vk_descriptor_set_layout_unref(&e->dev.vk, &gfx_ssbo_l->vk);
   vk_descriptor_set_layout_unref(&e->dev.vk, &hole_l->vk);
   destroy_env(e);
}

int
main(int argc, char **argv)
{
   const char *mode = argc > 1 ? argv[1] : NULL;
   if (mode) {
      if (strcmp(mode, "mutable-missing") == 0) {
         test_mutable_missing_type_lists(AGX_CHIP_G13G);
         test_mutable_missing_type_lists(AGX_CHIP_G17P);
         return 0;
      }
      if (strcmp(mode, "layout-binding-wrap") == 0) {
         test_layout_binding_and_sampler_wrap();
         return 0;
      }
      if (strcmp(mode, "layout-size-overflow") == 0) {
         test_layout_size_and_dynamic_overflow();
         return 0;
      }
      if (strcmp(mode, "table-reserve") == 0) {
         test_descriptor_table_reserve_underflow();
         return 0;
      }
      if (strcmp(mode, "--check-desc-set-plane-and-storage-bounds") == 0) {
         test_desc_set_plane_and_storage_bounds();
         return 0;
      }
      if (strcmp(mode, "--check-desc-set-buffer-range-and-accel-guards") == 0) {
         test_desc_set_buffer_range_and_accel_guards();
         return 0;
      }
      if (strcmp(mode, "--check-desc-set-copy-transactional-backing") == 0) {
         test_desc_set_copy_transactional_backing();
         return 0;
      }
      if (strcmp(mode, "--check-desc-set-null-and-pool-guards") == 0) {
         test_desc_set_null_and_pool_guards();
         return 0;
      }
      fprintf(stderr, "unknown mode: %s\n", mode);
      return 2;
   }

   test_copy_strided_buffer_array(AGX_CHIP_G15G, false);
   test_copy_strided_buffer_array(AGX_CHIP_G16G, false);
   test_copy_strided_buffer_array(AGX_CHIP_G17P, false);
   test_copy_strided_buffer_array(AGX_CHIP_G17S, true);
   test_contiguous_array_types(AGX_CHIP_G13G, false);
   test_contiguous_array_types(AGX_CHIP_G15G, false);
   test_contiguous_array_types(AGX_CHIP_G16G, false);
   test_contiguous_array_types(AGX_CHIP_G17P, false);
   test_contiguous_array_types(AGX_CHIP_G17S, true);
   test_contiguous_array_types(AGX_CHIP_G17C, true);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G13G, false);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G15G, false);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G16G, false);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G17P, false);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G17S, true);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G17C, true);
   test_base_encoder_parity_vs_8e288e5db(AGX_CHIP_G18G, false);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G13G, false);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G15G, false);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G16G, false);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G17P, false);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G17S, true);
   test_get_descriptor_ext_parity_and_tail_zeroing(AGX_CHIP_G18G, false);
   test_mutable_and_ycbcr_gap_safety();
   test_scattered_writes();
   test_gen10_mutable_and_null_descriptors(AGX_CHIP_G17S, true);
   test_gen10_mutable_and_null_descriptors(AGX_CHIP_G18G, false);
   test_allocate_immutable_samplers();
   test_update_seq();
   test_mutable_missing_type_lists(AGX_CHIP_G13G);
   test_mutable_missing_type_lists(AGX_CHIP_G17P);
   test_mutable_descriptor_stride_sizing(AGX_CHIP_G13G);
   test_mutable_descriptor_stride_sizing(AGX_CHIP_G17P);
   test_mutable_descriptor_stride_sizing(AGX_CHIP_G17S);
   test_layout_binding_and_sampler_wrap();
   test_layout_size_and_dynamic_overflow();
   test_descriptor_table_reserve_underflow();
   test_desc_set_plane_and_storage_bounds();
   test_desc_set_buffer_range_and_accel_guards();
   test_desc_set_copy_transactional_backing();
   test_desc_set_null_and_pool_guards();
   test_linear_descriptor_pool_and_freelist();
   test_storage_texel_buffer_clears_raw_rgba32(AGX_CHIP_G15G);
   test_storage_texel_buffer_clears_raw_rgba32(AGX_CHIP_G17P);
   test_storage_texel_buffer_clears_raw_rgba32(AGX_CHIP_G17S);
   test_copy_dynamic_storage_buffer_sizes();
   test_multiset_update_seq();
   test_cached_descriptor_pool_dc_civac();
   test_fused_array_metadata_and_copy_batch();
   test_lazy_reset_uab_rollback_and_recycle_guards();
   test_cs_image_bloom_tracking();
   test_agx3_hal300_and_g18g_pool_and_set_zeroing();
   test_lazy_chunked_descriptor_pool();
   test_deferred_zero_full_cover_template_and_p56();
   printf("PASS: descriptor array writes, cached pool dc civac, vkGetDescriptorEXT, and 8e288e5db parity across AGX2, Gen9, and Gen10\n");
   return 0;
}
