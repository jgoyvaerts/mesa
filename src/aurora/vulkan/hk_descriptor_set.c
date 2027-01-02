/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "hk_descriptor_set.h"
#include "aurora/lib/agx_abi.h"

#include "vk_acceleration_structure.h"
#include "aurora/lib/agx_bo.h"
#include "util/half_float.h"
#include "vulkan/vulkan_core.h"

#include "agx_helpers.h"
#include "hk_buffer.h"
#include "hk_cmd_buffer.h"
#include "hk_buffer_view.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_entrypoints.h"
#include "hk_agx3_ioto_program_core.h"
#include "hk_image_view.h"
#include "hk_image.h"
#include "hk_physical_device.h"
#include "hk_sampler.h"
#include "hk_sync.h"
#include "aurora/compiler/agx_nir.h"

#include "util/cache_ops.h"
#include "util/log.h"
#include "util/u_debug.h"
#include "vk_common_entrypoints.h"

#include <inttypes.h>
#include <sched.h>

_Thread_local bool hk_desc_flush_fence_pending;

static inline uint32_t
align_u32(uint32_t v, uint32_t a)
{
   assert(a != 0 && a == (a & -a));
   return (v + a - 1) & ~(a - 1);
}

static inline void *
desc_ubo_data(struct hk_descriptor_set *set, uint32_t binding, uint32_t elem,
              uint32_t *size_out)
{
   if (!set || !set->layout || !set->mapped_ptr ||
       binding >= set->layout->binding_count) {
      if (size_out != NULL)
         *size_out = 0;
      return NULL;
   }

   const struct hk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];
   if (binding_layout->stride == 0) {
      if (size_out != NULL)
         *size_out = 0;
      return NULL;
   }

   /* An element at or past the end of the set has no bytes: the callers
    * that write refuse it, in every build. Compute the byte offset in 64
    * bits so large element indices cannot wrap below set->size. */
   const uint64_t offset =
      (uint64_t)binding_layout->offset + (uint64_t)elem * binding_layout->stride;

   if (offset >= set->size) {
      if (size_out != NULL)
         *size_out = 0;
      return NULL;
   }

   if (size_out != NULL)
      *size_out = set->size - (uint32_t)offset;

   return (char *)set->mapped_ptr + offset;
}

static inline void
hk_invalidate_storage_backings(struct hk_descriptor_set *set)
{
   if (set->storage_backings && set->layout) {
      memset(set->storage_backings, 0,
             set->layout->binding_count * sizeof(*set->storage_backings));
   }
}

static void
write_desc(struct hk_descriptor_set *set, uint32_t binding, uint32_t elem,
           const void *desc_data, size_t desc_size)
{
   uint32_t dst_size;
   void *dst = desc_ubo_data(set, binding, elem, &dst_size);
   if (desc_size == 0 || desc_size > dst_size)
      return;

   memcpy(dst, desc_data, desc_size);
}

/*
 * An acceleration structure descriptor is just its BVH address; the software
 * traversal walks it with global loads.  A null handle writes zero, which the
 * traversal treats as an empty structure.
 */
static VkFilter
hk_scaled_view_filter(VkDescriptorType descriptor_type,
                      const struct hk_descriptor_set_binding_layout *binding_layout,
                      uint32_t elem, const VkDescriptorImageInfo *info)
{
   if (descriptor_type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      return VK_FILTER_NEAREST;

   const struct hk_sampler *sampler =
      binding_layout->immutable_samplers
         ? (elem < binding_layout->array_size
               ? binding_layout->immutable_samplers[elem]
               : NULL)
         : (info && info->sampler ? hk_sampler_from_handle(info->sampler)
                                  : NULL);
   if (sampler == NULL)
      return VK_FILTER_NEAREST;

   return (sampler->mag_filter == VK_FILTER_LINEAR ||
           sampler->min_filter == VK_FILTER_LINEAR)
             ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
}

static inline uint64_t
get_accel_struct_addr(VkAccelerationStructureKHR _accel_struct)
{
   VK_FROM_HANDLE(vk_acceleration_structure, accel_struct, _accel_struct);
   uint64_t addr =
      accel_struct ? vk_acceleration_structure_get_va(accel_struct) : 0;
   if (accel_struct && addr) {
      struct hk_device *dev = container_of(accel_struct->base.device,
                                             struct hk_device, vk);
      if (dev->m5_native_as)
         addr = addr <= UINT64_MAX - 1023 ? ALIGN_POT(addr, UINT64_C(1024)) : 0;
   }
   return addr;
}

static void
write_accel_struct_desc(struct hk_descriptor_set *set,
                        VkAccelerationStructureKHR _accel_struct,
                        uint32_t binding, uint32_t elem)
{
   const uint64_t addr = get_accel_struct_addr(_accel_struct);
   write_desc(set, binding, elem, &addr, sizeof(addr));
}

static inline void
hk_desc_buf_write_begin(struct hk_descriptor_set *set)
{
   if (likely(!set->layout->has_update_after_bind))
      return;
   __atomic_add_fetch(&set->buf_update_writers, 1, __ATOMIC_SEQ_CST);
   __atomic_add_fetch(&set->buf_update_gen, 1, __ATOMIC_SEQ_CST);
}

static inline void
hk_desc_buf_write_end(struct hk_descriptor_set *set)
{
   if (likely(!set->layout->has_update_after_bind))
      return;
   __atomic_add_fetch(&set->buf_update_gen, 1, __ATOMIC_SEQ_CST);
   __atomic_sub_fetch(&set->buf_update_writers, 1, __ATOMIC_SEQ_CST);
}

static void
write_accel_struct_desc_array(struct hk_descriptor_set *set, const void *data,
                              size_t data_stride, uint32_t binding,
                              uint32_t first_elem, uint32_t count)
{
   if (count == 0 || !data || !set->layout ||
       binding >= set->layout->binding_count)
      return;

   const struct hk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];
   const uint32_t stride = binding_layout->stride;
   if (stride == 0)
      return;
   const bool need_buf_gen =
      binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT ||
      (uint64_t)first_elem + count > binding_layout->array_size;
   if (stride != sizeof(uint64_t)) {
      if (need_buf_gen)
         hk_desc_buf_write_begin(set);
      for (uint32_t i = 0; i < count; ++i) {
         if (i > UINT32_MAX - first_elem)
            break;
         const VkAccelerationStructureKHR *accel_struct =
            (const void *)((const uint8_t *)data + i * data_stride);
         write_accel_struct_desc(set, *accel_struct, binding, first_elem + i);
      }
      if (need_buf_gen)
         hk_desc_buf_write_end(set);
      return;
   }

   uint32_t available;
   uint8_t *dst = desc_ubo_data(set, binding, first_elem, &available);
   const uint32_t write_count = MIN2(count, available / sizeof(uint64_t));
   if (write_count == 0)
      return;

   if (need_buf_gen)
      hk_desc_buf_write_begin(set);
   for (uint32_t i = 0; i < write_count; ++i) {
      const VkAccelerationStructureKHR *accel_struct =
         (const void *)((const uint8_t *)data + i * data_stride);
      const uint64_t addr = get_accel_struct_addr(*accel_struct);
      memcpy(dst + (size_t)i * sizeof(addr), &addr, sizeof(addr));
   }
   if (need_buf_gen)
      hk_desc_buf_write_end(set);
}

/* Select the existing heap entry for zero bias, avoiding an extra allocation. */
static uint16_t
unbiased_sampler_index(const struct hk_sampler *sampler, unsigned plane)
{
   const struct hk_rc_sampler *hw = sampler->planes[plane].unbiased;
   return hw ? hw->index : sampler->planes[plane].hw->index;
}

static void
write_g17p_sampler_bias(struct hk_sampled_image_descriptor_sw *sw,
                       const struct hk_sampler *sampler, unsigned plane)
{
   sw->g17p.lod_bias = sampler->mip_lod_bias;
   sw->g17p.unbiased_sampler_index = unbiased_sampler_index(sampler, plane);
   sw->g17p.unbiased_clamp_0_sampler_index =
      sampler->has_border ? unbiased_sampler_index(sampler, 1) : 0;
}

/* The G17P descriptor of a single-plane view, optionally with a single-plane
 * sampler without a custom border: exactly the bytes the general path below
 * writes for that case, built directly instead of through its three-plane
 * staging.  Returns false for every other case. */
/* A custom border follows the view's component mapping. An image without its
 * sampler has no use for its border words, so its first one carries the mapping
 * for the shader: three bits per channel, 0-3 for a source channel, 4 for zero,
 * 5 for one, and the top bit to say it is there. */
static inline uint32_t
hk_border_swizzle_word(const struct hk_image_view *view)
{
   return hk_image_view_border_swizzle_word(view);
}

static inline bool
hk_descriptor_type_is_image(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
          type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
          type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT ||
          type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
          type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
}

static inline bool
hk_descriptor_set_is_uab(const struct hk_descriptor_set *set)
{
   if (!set->base.device)
      return false;
   return set->update_after_bind ||
          hk_descriptor_set_layout_allows_update_after_bind(set->layout);
}

static inline void
hk_uab_desc_type_gens(VkDescriptorType type, bool *touches_sampler,
                      bool *touches_resource)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      *touches_sampler = true;
      break;
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      *touches_sampler = true;
      *touches_resource = true;
      break;
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      *touches_resource = true;
      break;
   default:
      break;
   }
}

static inline void
hk_uab_write_begin(struct hk_device *dev, bool touches_sampler,
                   bool touches_resource)
{
   if (touches_sampler) {
      __atomic_fetch_add(&dev->uab_sampler_writers, 1, __ATOMIC_SEQ_CST);
      __atomic_fetch_add(&dev->uab_sampler_update_gen, 1, __ATOMIC_SEQ_CST);
   }
   if (touches_resource) {
      __atomic_fetch_add(&dev->uab_resource_writers, 1, __ATOMIC_SEQ_CST);
      __atomic_fetch_add(&dev->uab_resource_update_gen, 1, __ATOMIC_SEQ_CST);
   }
}

static inline void
hk_uab_write_end(struct hk_device *dev, bool touches_sampler,
                 bool touches_resource)
{
   if (touches_sampler) {
      __atomic_fetch_add(&dev->uab_sampler_update_gen, 1, __ATOMIC_SEQ_CST);
      __atomic_fetch_sub(&dev->uab_sampler_writers, 1, __ATOMIC_SEQ_CST);
   }
   if (touches_resource) {
      __atomic_fetch_add(&dev->uab_resource_update_gen, 1, __ATOMIC_SEQ_CST);
      __atomic_fetch_sub(&dev->uab_resource_writers, 1, __ATOMIC_SEQ_CST);
   }
}

static inline void
hk_uab_bump_both_gens(struct hk_device *dev)
{
   __atomic_fetch_add(&dev->uab_sampler_update_gen, 1, __ATOMIC_SEQ_CST);
   __atomic_fetch_add(&dev->uab_resource_update_gen, 1, __ATOMIC_SEQ_CST);
}

static inline void
hk_uab_cs_img_write_begin(struct hk_descriptor_set *set)
{
   __atomic_fetch_add(&set->uab_cs_img_writers, 1, __ATOMIC_SEQ_CST);
   __atomic_fetch_add(&set->uab_cs_img_gen, 1, __ATOMIC_SEQ_CST);
}

static inline void
hk_uab_cs_img_write_end(struct hk_descriptor_set *set)
{
   __atomic_fetch_add(&set->uab_cs_img_gen, 1, __ATOMIC_SEQ_CST);
   __atomic_fetch_sub(&set->uab_cs_img_writers, 1, __ATOMIC_SEQ_CST);
}

static inline void
hk_uab_cs_img_mark_unsafe(struct hk_descriptor_set *set)
{
   hk_uab_cs_img_write_begin(set);
   __atomic_store_n(&set->uab_cs_img_vas.incomplete, true, __ATOMIC_RELEASE);
   __atomic_store_n(&set->uab_cs_img_unsafe, true, __ATOMIC_SEQ_CST);
   hk_uab_cs_img_write_end(set);
}

static inline void
hk_uab_vs_img_write_begin(struct hk_descriptor_set *set)
{
   __atomic_fetch_add(&set->uab_vs_img_writers, 1, __ATOMIC_SEQ_CST);
   __atomic_fetch_add(&set->uab_vs_img_gen, 1, __ATOMIC_SEQ_CST);
}

static inline void
hk_uab_vs_img_write_end(struct hk_descriptor_set *set)
{
   __atomic_fetch_add(&set->uab_vs_img_gen, 1, __ATOMIC_SEQ_CST);
   __atomic_fetch_sub(&set->uab_vs_img_writers, 1, __ATOMIC_SEQ_CST);
}

static inline void
hk_uab_vs_img_mark_unsafe(struct hk_descriptor_set *set)
{
   hk_uab_vs_img_write_begin(set);
   __atomic_store_n(&set->uab_vs_img_vas.incomplete, true, __ATOMIC_RELEASE);
   __atomic_store_n(&set->vs_img_unsafe, true, __ATOMIC_SEQ_CST);
   hk_uab_vs_img_write_end(set);
}

static inline void
hk_uab_cs_storage_img_write_begin(struct hk_descriptor_set *set)
{
   __atomic_fetch_add(&set->uab_cs_storage_img_writers, 1, __ATOMIC_SEQ_CST);
   __atomic_fetch_add(&set->uab_cs_storage_img_gen, 1, __ATOMIC_SEQ_CST);
}

static inline void
hk_uab_cs_storage_img_write_end(struct hk_descriptor_set *set)
{
   __atomic_fetch_add(&set->uab_cs_storage_img_gen, 1, __ATOMIC_SEQ_CST);
   __atomic_fetch_sub(&set->uab_cs_storage_img_writers, 1, __ATOMIC_SEQ_CST);
}

static inline void
hk_uab_cs_storage_img_mark_unsafe(struct hk_descriptor_set *set)
{
   hk_uab_cs_storage_img_write_begin(set);
   __atomic_store_n(&set->uab_cs_storage_img_vas.incomplete, true,
                    __ATOMIC_RELEASE);
   __atomic_store_n(&set->uab_cs_storage_img_unsafe, true, __ATOMIC_SEQ_CST);
   hk_uab_cs_storage_img_write_end(set);
}

static inline void
hk_uab_cs_img_note_image(const struct vk_image *vk_img, uint64_t *bloom_out,
                         bool *unsafe_out)
{
   if (!vk_img)
      return;
   const struct hk_image *image = container_of(vk_img, struct hk_image, vk);
   const VkImageCreateFlags unsafe_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_ALIAS_BIT;
   if ((vk_img->create_flags & unsafe_flags) || vk_img->external_handle_types ||
       vk_img->tiling != VK_IMAGE_TILING_OPTIMAL || image->swapchain_memory ||
       image->ax03 || image->alias_fd || image->plane_count == 0 ||
       image->plane_count > ARRAY_SIZE(image->planes) ||
       __atomic_load_n(&image->has_va_alias, __ATOMIC_SEQ_CST) != 0) {
      *unsafe_out = true;
      return;
   }
   uint64_t bloom = 0;
   for (uint8_t p = 0; p < image->plane_count; ++p) {
      if (!image->planes[p].addr) {
         *unsafe_out = true;
         return;
      }
      bloom |= hk_sync_image_bloom(image->planes[p].addr);
   }
   if (!bloom) {
      *unsafe_out = true;
      return;
   }
   *bloom_out |= bloom;
}

static inline void
hk_descriptor_set_note_alias_fd_buffer(struct hk_descriptor_set *set,
                                       const struct hk_buffer *buffer)
{
   if (likely(!buffer || !buffer->alias_fd))
      return;
   __atomic_store_n(&set->has_alias_fd, true, __ATOMIC_RELEASE);
   if (hk_descriptor_set_is_uab(set)) {
      struct hk_device *dev = (struct hk_device *)set->base.device;
      if (buffer->alias_fd_mem)
         hk_device_memory_promote_alias_fd(dev, buffer->alias_fd_mem);
      else
         hk_device_promote_scoped_alias_fd(dev);
   }
}

static inline void
hk_descriptor_set_note_sparse_writable_buffer(struct hk_descriptor_set *set,
                                              const struct hk_buffer *buffer)
{
   if (likely(!buffer ||
              !(buffer->vk.create_flags &
                VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT)))
      return;
   __atomic_store_n(&set->has_sparse_residency_writable_buf, true,
                    __ATOMIC_RELEASE);
}

static inline void
hk_descriptor_set_note_alias_fd_image(struct hk_descriptor_set *set,
                                      const struct vk_image *vk_img)
{
   if (!vk_img)
      return;
   const struct hk_image *image = container_of(vk_img, struct hk_image, vk);
   if (likely(!image->alias_fd))
      return;
   __atomic_store_n(&set->has_alias_fd, true, __ATOMIC_RELEASE);
   if (hk_descriptor_set_is_uab(set)) {
      struct hk_device *dev = (struct hk_device *)set->base.device;
      hk_image_promote_alias_fd(dev, image);
   }
}

static inline void
hk_descriptor_set_note_alias_fd_buffer_view(struct hk_descriptor_set *set,
                                            const struct hk_buffer_view *view)
{
   if (!view)
      return;
   const struct hk_buffer *buf =
      view->vk.buffer ? container_of(view->vk.buffer, struct hk_buffer, vk)
                      : NULL;
   if (likely(!view->alias_fd && (!buf || !buf->alias_fd)))
      return;
   __atomic_store_n(&set->has_alias_fd, true, __ATOMIC_RELEASE);
   if (hk_descriptor_set_is_uab(set)) {
      struct hk_device *dev = (struct hk_device *)set->base.device;
      struct hk_device_memory *mem =
         view->alias_fd_mem ? view->alias_fd_mem
                            : (buf ? buf->alias_fd_mem : NULL);
      if (mem)
         hk_device_memory_promote_alias_fd(dev, mem);
      else
         hk_device_promote_scoped_alias_fd(dev);
   }
}

static inline uint64_t
hk_vs_img_alias_encode(uint64_t alias_gen)
{
   return alias_gen < HK_VS_IMG_ALIAS_UNSAFE - 1
             ? alias_gen + 1
             : HK_VS_IMG_ALIAS_UNSAFE;
}

static inline void
hk_descriptor_set_merge_vs_img_alias(uint64_t *dst_state, bool *dst_unsafe,
                                     uint64_t src_state)
{
   if (src_state == HK_VS_IMG_ALIAS_NONE)
      return;
   if (src_state == HK_VS_IMG_ALIAS_UNSAFE) {
      __atomic_store_n(dst_state, HK_VS_IMG_ALIAS_UNSAFE, __ATOMIC_RELEASE);
      __atomic_store_n(dst_unsafe, true, __ATOMIC_RELAXED);
      return;
   }

   uint64_t cur = __atomic_load_n(dst_state, __ATOMIC_ACQUIRE);
   while (cur != src_state) {
      if (cur == HK_VS_IMG_ALIAS_NONE) {
         if (__atomic_compare_exchange_n(dst_state, &cur, src_state, true,
                                         __ATOMIC_RELEASE, __ATOMIC_ACQUIRE))
            return;
         continue;
      }
      if (cur != HK_VS_IMG_ALIAS_UNSAFE &&
          !__atomic_compare_exchange_n(dst_state, &cur, HK_VS_IMG_ALIAS_UNSAFE,
                                       true, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE))
         continue;
      __atomic_store_n(dst_unsafe, true, __ATOMIC_RELAXED);
      return;
   }
}

static inline void
hk_descriptor_set_note_gfx_att_imgs(struct hk_descriptor_set *set,
                                    const struct vk_image *const *imgs,
                                    uint8_t img_count)
{
   if (!img_count)
      return;
   if (img_count > ARRAY_SIZE(set->gfx_att_imgs)) {
      __atomic_store_n(&set->gfx_att_img_count,
                       ARRAY_SIZE(set->gfx_att_imgs) + 1, __ATOMIC_RELEASE);
      return;
   }
   uint8_t n = __atomic_load_n(&set->gfx_att_img_count, __ATOMIC_RELAXED);
   if (n > ARRAY_SIZE(set->gfx_att_imgs))
      return;
   const uint8_t orig_n = n;
   for (uint8_t k = 0; k < img_count; ++k) {
      const struct vk_image *vk_img = imgs[k];
      bool found = false;
      for (uint8_t i = 0; i < n; ++i) {
         if (set->gfx_att_imgs[i] == vk_img) {
            found = true;
            break;
         }
      }
      if (found)
         continue;
      if (n < ARRAY_SIZE(set->gfx_att_imgs)) {
         set->gfx_att_imgs[n++] = vk_img;
      } else {
         n = (uint8_t)(ARRAY_SIZE(set->gfx_att_imgs) + 1);
         break;
      }
   }
   if (n != orig_n)
      __atomic_store_n(&set->gfx_att_img_count, n, __ATOMIC_RELEASE);
}

struct hk_vs_img_accum {
   uint64_t vs_bloom;
   uint64_t gfx_bloom;
   uint64_t gfx_alias_bloom;
   uint64_t gfx_view_bloom;
   uint64_t cs_bloom;
   uint64_t cs_storage_bloom;
   uint64_t vs_alias_state;
   uint64_t gfx_alias_state;
   uint64_t cs_alias_state;
   uint64_t cs_storage_alias_state;
   const struct vk_image *gfx_att_imgs[ARRAY_SIZE(
      ((struct hk_descriptor_set *)0)->gfx_att_imgs)];
   uint8_t gfx_att_img_count;
   bool track_gfx_att;
   bool vs_unsafe;
   bool gfx_unsafe;
   bool gfx_alias_unsafe;
   bool gfx_view_unsafe;
   bool cs_unsafe;
   bool cs_storage_unsafe;
};

static inline void
hk_vs_img_accum_init(struct hk_vs_img_accum *accum,
                     const struct hk_descriptor_set *set, bool active)
{
   accum->vs_bloom = 0;
   accum->gfx_bloom = 0;
   accum->gfx_alias_bloom = 0;
   accum->gfx_view_bloom = 0;
   accum->cs_bloom = 0;
   accum->cs_storage_bloom = 0;
   accum->vs_alias_state = HK_VS_IMG_ALIAS_NONE;
   accum->gfx_alias_state = HK_VS_IMG_ALIAS_NONE;
   accum->cs_alias_state = HK_VS_IMG_ALIAS_NONE;
   accum->cs_storage_alias_state = HK_VS_IMG_ALIAS_NONE;
   accum->gfx_att_img_count = 0;
   accum->track_gfx_att =
      active &&
      __atomic_load_n(&set->gfx_att_img_count, __ATOMIC_RELAXED) <=
         ARRAY_SIZE(accum->gfx_att_imgs);
   accum->vs_unsafe = false;
   accum->gfx_unsafe = false;
   accum->gfx_alias_unsafe = false;
   accum->gfx_view_unsafe = false;
   accum->cs_unsafe = false;
   accum->cs_storage_unsafe = false;
}

static inline void
hk_vs_img_accum_note_image(struct hk_vs_img_accum *accum, bool vs, bool gfx,
                           bool cs, bool cs_storage,
                           const struct vk_image *vk_img,
                           VkImageAspectFlags view_aspects)
{
   if (!vk_img)
      return;
   const struct hk_image *image = container_of(vk_img, struct hk_image, vk);
   const bool can_be_att =
      ((vk_img->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0) ||
      ((vk_img->stencil_usage &
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0);
   const VkImageCreateFlags unsafe_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
   if ((vk_img->create_flags & unsafe_flags) || vk_img->external_handle_types ||
       vk_img->tiling != VK_IMAGE_TILING_OPTIMAL || image->swapchain_memory ||
       image->ax03 || image->plane_count == 0 ||
       image->plane_count > ARRAY_SIZE(image->planes)) {
      if (vs)
         accum->vs_unsafe = true;
      if (gfx) {
         accum->gfx_unsafe = true;
         accum->gfx_alias_unsafe = true;
         accum->gfx_view_unsafe = true;
      }
      if (cs)
         accum->cs_unsafe = true;
      if (cs_storage)
         accum->cs_storage_unsafe = true;
      return;
   }
   if (cs && image->alias_fd) {
      accum->cs_unsafe = true;
      if (cs_storage)
         accum->cs_storage_unsafe = true;
   }
   uint64_t bloom = 0;
   bool missing_addr = false;
   for (uint8_t p = 0; p < image->plane_count; ++p) {
      if (!image->planes[p].addr) {
         missing_addr = true;
         break;
      }
      bloom |= hk_sync_image_bloom(image->planes[p].addr);
   }
   if (gfx && can_be_att) {
      if (missing_addr || image->disjoint ||
          (image->plane_count > 1 && !hk_split_depth_stencil(vk_img->format))) {
         accum->gfx_view_unsafe = true;
      } else {
         uint64_t view_bloom = bloom;
         if (hk_split_depth_stencil(vk_img->format) && image->plane_count == 2) {
            uint64_t aspect_bloom = 0;
            if (view_aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
               aspect_bloom |= hk_sync_image_bloom(image->planes[0].addr);
            if (view_aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
               aspect_bloom |= hk_sync_image_bloom(image->planes[1].addr);
            if (aspect_bloom)
               view_bloom = aspect_bloom;
         }
         accum->gfx_view_bloom |= view_bloom;
         if (accum->track_gfx_att) {
            uint8_t n = accum->gfx_att_img_count;
            bool found = false;
            for (uint8_t i = 0; i < n; ++i) {
               if (accum->gfx_att_imgs[i] == vk_img) {
                  found = true;
                  break;
               }
            }
            if (!found) {
               if (n < ARRAY_SIZE(accum->gfx_att_imgs)) {
                  accum->gfx_att_imgs[n] = vk_img;
                  accum->gfx_att_img_count = n + 1;
               } else {
                  accum->gfx_att_img_count =
                     (uint8_t)(ARRAY_SIZE(accum->gfx_att_imgs) + 1);
                  accum->track_gfx_att = false;
               }
            }
         }
      }
   }
   const bool is_alias = (vk_img->create_flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0;
   if (gfx && is_alias)
      accum->gfx_view_unsafe = true;
   uint64_t alias_gen = 0;
   bool vs_track_alias = false;
   bool cs_track_alias = false;
   if (is_alias) {
      /* Preserve gfx_img_unsafe for callers that do not validate
       * gfx_img_alias_state; track VA-bind generations for VS, graphics
       * read-blooms, and compute CDM blooms on non-overlapping ALIAS_BIT
       * optimal images. */
      if (gfx)
         accum->gfx_unsafe = true;
      if (!vs && !gfx && !cs)
         return;
      const struct hk_device *dev =
         vk_img->base.device
            ? container_of(vk_img->base.device, struct hk_device, vk)
            : NULL;
      const bool va_eligible =
         dev && !image->disjoint &&
         (image->plane_count <= 1 || hk_split_depth_stencil(vk_img->format)) &&
         image->va_bind_tracked;
      const VkImageCreateFlags cs_unsafe_flags =
         VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
         VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
      const bool cs_va_eligible =
         va_eligible && dev->host_alias.dynamic &&
         !(vk_img->create_flags & cs_unsafe_flags) &&
         !vk_img->external_handle_types &&
         vk_img->tiling == VK_IMAGE_TILING_OPTIMAL &&
         !image->swapchain_memory && !image->ax03 && !image->alias_fd;
      if (gfx && !va_eligible)
         accum->gfx_alias_unsafe = true;
      if (vs && !va_eligible)
         accum->vs_unsafe = true;
      else if (vs)
         vs_track_alias = true;
      if (cs && !cs_va_eligible) {
         accum->cs_unsafe = true;
         if (cs_storage)
            accum->cs_storage_unsafe = true;
      } else if (cs) {
         cs_track_alias = true;
      }
      if (!vs_track_alias && !cs_track_alias && (!gfx || !va_eligible))
         return;
      alias_gen = __atomic_load_n(&dev->image_va_alias_gen, __ATOMIC_SEQ_CST);
   }
   /* gfx_img_view_bloom/unsafe intentionally excludes non-attachment images
    * even when they alias memory (has_va_alias != 0): every attachment-level
    * consumer checks has_va_alias directly on the attachment image, and
    * attachment-capable views already recorded their plane bloom above. */
   if (__atomic_load_n(&image->has_va_alias, __ATOMIC_SEQ_CST) != 0) {
      if (vs)
         accum->vs_unsafe = true;
      if (gfx) {
         accum->gfx_unsafe = true;
         accum->gfx_alias_unsafe = true;
      }
      if (cs)
         accum->cs_unsafe = true;
      if (cs_storage)
         accum->cs_storage_unsafe = true;
      return;
   }
   if (missing_addr) {
      if (vs)
         accum->vs_unsafe = true;
      if (gfx) {
         accum->gfx_unsafe = true;
         accum->gfx_alias_unsafe = true;
      }
      if (cs)
         accum->cs_unsafe = true;
      if (cs_storage)
         accum->cs_storage_unsafe = true;
      return;
   }
   if (is_alias) {
      const uint64_t encoded = hk_vs_img_alias_encode(alias_gen);
      if (vs_track_alias) {
         if (encoded == HK_VS_IMG_ALIAS_UNSAFE) {
            accum->vs_alias_state = HK_VS_IMG_ALIAS_UNSAFE;
            accum->vs_unsafe = true;
         } else if (accum->vs_alias_state == HK_VS_IMG_ALIAS_NONE) {
            accum->vs_alias_state = encoded;
         } else if (accum->vs_alias_state != encoded) {
            accum->vs_alias_state = HK_VS_IMG_ALIAS_UNSAFE;
            accum->vs_unsafe = true;
         }
      }
      if (gfx) {
         if (encoded == HK_VS_IMG_ALIAS_UNSAFE) {
            accum->gfx_alias_state = HK_VS_IMG_ALIAS_UNSAFE;
            accum->gfx_alias_unsafe = true;
         } else if (accum->gfx_alias_state == HK_VS_IMG_ALIAS_NONE) {
            accum->gfx_alias_state = encoded;
         } else if (accum->gfx_alias_state != encoded) {
            accum->gfx_alias_state = HK_VS_IMG_ALIAS_UNSAFE;
            accum->gfx_alias_unsafe = true;
         }
      }
      if (cs_track_alias) {
         if (encoded == HK_VS_IMG_ALIAS_UNSAFE) {
            accum->cs_alias_state = HK_VS_IMG_ALIAS_UNSAFE;
            accum->cs_unsafe = true;
         } else if (accum->cs_alias_state == HK_VS_IMG_ALIAS_NONE) {
            accum->cs_alias_state = encoded;
         } else if (accum->cs_alias_state != encoded) {
            accum->cs_alias_state = HK_VS_IMG_ALIAS_UNSAFE;
            accum->cs_unsafe = true;
         }
         if (cs_storage) {
            if (encoded == HK_VS_IMG_ALIAS_UNSAFE) {
               accum->cs_storage_alias_state = HK_VS_IMG_ALIAS_UNSAFE;
               accum->cs_storage_unsafe = true;
            } else if (accum->cs_storage_alias_state == HK_VS_IMG_ALIAS_NONE) {
               accum->cs_storage_alias_state = encoded;
            } else if (accum->cs_storage_alias_state != encoded) {
               accum->cs_storage_alias_state = HK_VS_IMG_ALIAS_UNSAFE;
               accum->cs_storage_unsafe = true;
            }
         }
      }
   }
   if (bloom) {
      if (vs)
         accum->vs_bloom |= bloom;
      if (gfx) {
         if (!is_alias)
            accum->gfx_bloom |= bloom;
         else
            accum->gfx_alias_bloom |= bloom;
      }
      if (cs && (!is_alias || cs_track_alias) && !image->alias_fd) {
         accum->cs_bloom |= bloom;
         if (cs_storage)
            accum->cs_storage_bloom |= bloom;
      }
   } else {
      if (gfx && is_alias)
         accum->gfx_alias_unsafe = true;
      if (cs) {
         accum->cs_unsafe = true;
         if (cs_storage)
            accum->cs_storage_unsafe = true;
      }
   }
}

static inline void
hk_vs_img_accum_commit(struct hk_descriptor_set *set,
                       const struct hk_vs_img_accum *accum)
{
   if (accum->vs_bloom)
      __atomic_fetch_or(&set->vs_img_bloom, accum->vs_bloom, __ATOMIC_RELAXED);
   if (accum->gfx_bloom)
      __atomic_fetch_or(&set->gfx_img_bloom, accum->gfx_bloom,
                        __ATOMIC_RELAXED);
   if (accum->gfx_alias_bloom)
      __atomic_fetch_or(&set->gfx_img_alias_bloom, accum->gfx_alias_bloom,
                        __ATOMIC_RELAXED);
   if (accum->gfx_view_bloom)
      __atomic_fetch_or(&set->gfx_img_view_bloom, accum->gfx_view_bloom,
                        __ATOMIC_RELAXED);
   if (accum->cs_bloom)
      __atomic_fetch_or(&set->cs_img_bloom, accum->cs_bloom, __ATOMIC_RELAXED);
   if (accum->cs_storage_bloom)
      __atomic_fetch_or(&set->cs_storage_img_bloom, accum->cs_storage_bloom,
                        __ATOMIC_RELAXED);
   if (accum->gfx_att_img_count)
      hk_descriptor_set_note_gfx_att_imgs(set, accum->gfx_att_imgs,
                                          accum->gfx_att_img_count);
   if (unlikely(accum->vs_alias_state != HK_VS_IMG_ALIAS_NONE))
      hk_descriptor_set_merge_vs_img_alias(&set->vs_img_alias_state,
                                           &set->vs_img_unsafe,
                                           accum->vs_alias_state);
   if (unlikely(accum->gfx_alias_state != HK_VS_IMG_ALIAS_NONE))
      hk_descriptor_set_merge_vs_img_alias(&set->gfx_img_alias_state,
                                           &set->gfx_img_alias_unsafe,
                                           accum->gfx_alias_state);
   if (unlikely(accum->cs_alias_state != HK_VS_IMG_ALIAS_NONE))
      hk_descriptor_set_merge_vs_img_alias(&set->cs_img_alias_state,
                                           &set->cs_img_unsafe,
                                           accum->cs_alias_state);
   if (unlikely(accum->cs_storage_alias_state != HK_VS_IMG_ALIAS_NONE))
      hk_descriptor_set_merge_vs_img_alias(&set->cs_storage_img_alias_state,
                                           &set->cs_storage_img_unsafe,
                                           accum->cs_storage_alias_state);
   if (unlikely(accum->vs_unsafe))
      __atomic_store_n(&set->vs_img_unsafe, true, __ATOMIC_RELAXED);
   if (unlikely(accum->gfx_unsafe))
      __atomic_store_n(&set->gfx_img_unsafe, true, __ATOMIC_RELAXED);
   if (unlikely(accum->gfx_alias_unsafe))
      __atomic_store_n(&set->gfx_img_alias_unsafe, true, __ATOMIC_RELAXED);
   if (unlikely(accum->gfx_view_unsafe))
      __atomic_store_n(&set->gfx_img_view_unsafe, true, __ATOMIC_RELAXED);
   if (unlikely(accum->cs_unsafe))
      __atomic_store_n(&set->cs_img_unsafe, true, __ATOMIC_RELAXED);
   if (unlikely(accum->cs_storage_unsafe))
      __atomic_store_n(&set->cs_storage_img_unsafe, true, __ATOMIC_RELAXED);
}

static inline uint16_t
hk_sampler_index_encode(bool native_sampler_indices, uint16_t heap_index)
{
   return heap_index + (native_sampler_indices ? 0 : 28);
}

static ALWAYS_INLINE bool
write_sampled_image_view_desc_agx3_single(
   unsigned generation, bool native_sampler_indices,
   bool border_swizzle_from_image,
   const struct hk_image_view *view, const struct hk_sampler *sampler,
   VkDescriptorType descriptor_type,
   const struct hk_native_texture_descriptor *null_tex,
   void *dst, uint32_t dst_size, size_t *written_out)
{
   static_assert(sizeof(struct hk_sampled_image_descriptor) ==
                    HK_TEXTURE_DESCRIPTOR_AGX3_SIZE +
                       sizeof(struct hk_sampled_image_descriptor_sw),
                 "AGX3 sampled descriptor is texture then software words");

   const bool gen9 = (generation == 9);
   const bool agx3 = hk_descriptor_generation_is_agx3(generation);

   if (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER ||
       (!view && descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
      if (!null_tex || !sampler || sampler->has_border ||
          sampler->plane_count != 1 || !sampler->planes[0].hw ||
          sampler->planes[0].hw->index >= (1 << 12))
         return false;

      if (sizeof(struct hk_sampled_image_descriptor) > dst_size) {
         *written_out = 0;
         return true;
      }

      struct hk_sampled_image_descriptor desc = {
         .tex = *null_tex,
         .sw =
            {
               .sampler_index = hk_sampler_index_encode(
                  native_sampler_indices, sampler->planes[0].hw->index),
               .clamp_0_sampler_index_or_negative = -1,
               .lod_bias_fp16 = sampler->lod_bias_fp16,
               .scaled_conversion = sampler->minmax_flags,
            },
      };
      write_g17p_sampler_bias(&desc.sw, sampler, 0);
      memcpy(dst, &desc, sizeof(desc));
      *written_out = sizeof(desc);
      return true;
   }

   if (!view || view->plane_count != 1 ||
       (gen9 && view->g17p_uscaled_normalized))
      return false;

   if (descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      if (!sampler || sampler->has_border || sampler->plane_count != 1 ||
          !sampler->planes[0].hw || sampler->planes[0].hw->index >= (1 << 12))
         return false;
   } else {
      sampler = NULL;
   }

   if (sizeof(struct hk_sampled_image_descriptor) > dst_size) {
      *written_out = 0;
      return true;
   }

   const bool ia = descriptor_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
   struct hk_sampled_image_descriptor desc = {
      .tex = ia ? view->planes[0].ia : view->planes[0].sampled,
      .sw =
         {
            .sampler_index =
               sampler
                  ? hk_sampler_index_encode(native_sampler_indices,
                                            sampler->planes[0].hw->index)
                  : (agx3 ? hk_sampler_index_encode(native_sampler_indices, 0)
                          : 0),
            .clamp_0_sampler_index_or_negative = (sampler || agx3) ? -1 : 0,
            .lod_bias_fp16 = sampler ? sampler->lod_bias_fp16 : 0,
            .min_lod_fp16 = view->sampled_min_lod_fp16,
            .min_lod_uint16 = view->sampled_min_lod_uint16,
            .scaled_conversion =
               (gen9 ? view->g17p_scaled_conversion : 0) |
               (sampler ? sampler->minmax_flags : 0),
            .sampled_heap_index = ia ? view->planes[0].input_heap_index
                                     : view->planes[0].sampled_heap_index,
         },
   };
   if (sampler)
      write_g17p_sampler_bias(&desc.sw, sampler, 0);
   else if (gen9 || border_swizzle_from_image)
      desc.sw.border[0] = hk_border_swizzle_word(view);

   memcpy(dst, &desc, sizeof(desc));
   *written_out = sizeof(desc);
   return true;
}

static ATTRIBUTE_NOINLINE size_t
write_sampled_image_view_desc_general(
   const struct hk_descriptor_set_layout *layout,
   const struct hk_descriptor_set_binding_layout *binding_layout,
   unsigned generation, struct hk_sampled_image_descriptor_layout native,
   unsigned tex_size, bool direct_copy, const VkDescriptorImageInfo *const info,
   uint32_t elem, VkDescriptorType descriptor_type, void *dst,
   uint32_t dst_size)
{
   struct hk_sampled_image_descriptor desc[3] = {};

   /* "Zero" initialize.  The null texture word is filled below, only for
    * the planes that are written out without an image view's word. */
   for (unsigned i = 0; i < 3; ++i) {
      /* AGX3 native entry zero is the reserved robust sampler. Chips without
       * native sampler indices retain their biased software index. A zero clamp
       * companion means custom border present; -1 is the no-border sentinel. */
      if (hk_descriptor_generation_is_agx3(generation)) {
         desc[i].sw.sampler_index = hk_sampler_descriptor_index(layout, 0);
         desc[i].sw.clamp_0_sampler_index_or_negative = -1;
      }
   }

   uint8_t plane_count = 1;
   /* Planes [0, view_planes) carry the image view's texture word. */
   uint8_t view_planes = 0;
   bool ia = (descriptor_type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);

   if (descriptor_type != VK_DESCRIPTOR_TYPE_SAMPLER && info &&
       info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_image_view, view, info->imageView);

      if (view->plane_count > 0 &&
          view->plane_count <= MIN2(ARRAY_SIZE(desc), ARRAY_SIZE(view->planes))) {
         plane_count = view->plane_count;
         view_planes = view->plane_count;
         for (uint8_t plane = 0; plane < plane_count; plane++) {
            desc[plane].tex =
               ia ? view->planes[plane].ia : view->planes[plane].sampled;
            desc[plane].sw.sampled_heap_index = ia ?
               view->planes[plane].input_heap_index :
               view->planes[plane].sampled_heap_index;

            desc[plane].sw.min_lod_fp16 = view->sampled_min_lod_fp16;
            desc[plane].sw.min_lod_uint16 = view->sampled_min_lod_uint16;
            if ((generation == 9 || layout->border_swizzle_from_image) &&
                descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
               desc[plane].sw.border[0] = hk_border_swizzle_word(view);
            if (generation == 9 && view->g17p_scaled_conversion)
               desc[plane].sw.scaled_conversion = view->g17p_scaled_conversion;
            /* Pure tests, cheapest first: almost no format is USCALED. */
            if (generation == 9 && view->g17p_uscaled_normalized &&
                view->planes[plane].filterable_valid &&
                hk_scaled_view_filter(descriptor_type, binding_layout, elem,
                                      info) == VK_FILTER_LINEAR) {
               desc[plane].tex = view->planes[plane].sampled_filterable;
               desc[plane].sw.sampled_heap_index =
                  view->planes[plane].filterable_heap_index;
               const struct util_format_description *fmt =
                  util_format_description(
                     hk_format_to_pipe_format(view->vk.format));
               const VkComponentSwizzle sw[4] = {
                  view->vk.swizzle.r, view->vk.swizzle.g,
                  view->vk.swizzle.b, view->vk.swizzle.a};
               uint16_t kind = 3 | ((fmt->channel[0].size == 16) << 2) |
                                   ((fmt->channel[0].size == 10) << 7);
               for (unsigned c = 0; c < 4; ++c) {
                  unsigned comp = sw[c] == VK_COMPONENT_SWIZZLE_IDENTITY ? c :
                     sw[c] >= VK_COMPONENT_SWIZZLE_R ? sw[c] - VK_COMPONENT_SWIZZLE_R : 4;
                  if (comp < 4 && fmt->swizzle[comp] < PIPE_SWIZZLE_0) {
                     kind |= BITFIELD_BIT(3 + c);
                     if (fmt->channel[fmt->swizzle[comp]].size == 2)
                        kind |= BITFIELD_BIT(8 + c);
                  }
               }
               desc[plane].sw.scaled_conversion = kind;
            }
            /* The normalized descriptor path -- sample a UNORM view and rescale
             * per channel in the shader -- returned the wrong texel for every
             * scaled format it was measured against, so scaled sampling uses the
             * integer descriptor set above. */
         }
      }
   }

   if (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER ||
       descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      struct hk_sampler *sampler = NULL;
      if (binding_layout->immutable_samplers) {
         if (elem < binding_layout->array_size)
            sampler = binding_layout->immutable_samplers[elem];
      } else if (info) {
         sampler = hk_sampler_from_handle(info->sampler);
      }

      const bool sampler_planes_valid =
         sampler && sampler->plane_count > 0 &&
         sampler->plane_count <= ARRAY_SIZE(sampler->planes) &&
         (!sampler->has_border ||
          (plane_count == 1 && sampler->plane_count == 2 &&
           sampler->planes[1].hw != NULL &&
           sampler->planes[1].hw->index < (1 << 12) &&
           (!sampler->deferred_rgba4_border ||
            (sampler->rgba4_clamp_1_hw != NULL &&
             sampler->rgba4_clamp_1_hw->index < (1 << 12)))));

      if (sampler_planes_valid) {
         if (!sampler->has_border)
            plane_count = MAX2(plane_count, sampler->plane_count);

         /* A null converted image and a standalone sampler each have a single
          * output record in vkGetDescriptorEXT, even with two filter modes.
          * Any converted sample of the null image stops at its first plane.
          */
         if (view_planes == 0 && sampler->vk.ycbcr_conversion &&
             native.stride > 0)
            plane_count =
               MIN2(plane_count, binding_layout->stride / native.stride);

         bool hw_valid = true;
         for (uint8_t plane = 0; plane < plane_count; plane++) {
            /* We need to replicate the last sampler plane out to all image
             * planes due to sampler table entry limitations. See
             * hk_CreateSampler in hk_sampler.c for more details.
             */
            uint8_t sampler_plane = MIN2(plane, sampler->plane_count - 1);
            if (!sampler->planes[sampler_plane].hw ||
                sampler->planes[sampler_plane].hw->index >= (1 << 12)) {
               hw_valid = false;
               continue;
            }

            /* Publish the device's sampler-index ABI, including every replicated
             * image plane. G17P consumes the native heap index directly. */
            desc[plane].sw.sampler_index = hk_sampler_descriptor_index(
               layout, sampler->planes[sampler_plane].hw->index);
            if (generation == 9 || generation == 10)
               write_g17p_sampler_bias(&desc[plane].sw, sampler, sampler_plane);
            else
               desc[plane].sw.sampler =
                  sampler->minmax_flags ? sampler->minmax_orig_word
                                        : sampler->planes[sampler_plane].hw->key;
            desc[plane].sw.lod_bias_fp16 = sampler->lod_bias_fp16;
            desc[plane].sw.clamp_0_sampler_index_or_negative = -1;
            desc[plane].sw.scaled_conversion |= sampler->minmax_flags;
         }

         if (hw_valid && sampler->has_border) {
            const bool combined_non_rgba4 =
               sampler->deferred_rgba4_border &&
               descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
               !(info && info->imageView != VK_NULL_HANDLE &&
                 hk_image_view_from_handle(info->imageView)->is_rgba4);
            if (combined_non_rgba4) {
               /* A combined image sampler bound to a non-RGBA4 view uses native
                * OPAQUE_BLACK directly and never needs border emulation. */
               if (generation == 9 || generation == 10)
                  desc[0].sw.g17p.unbiased_clamp_0_sampler_index = 0;
            } else {
               const bool standalone_deferred =
                  sampler->deferred_rgba4_border &&
                  descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER;
               const struct hk_rc_sampler *alt_unbiased =
                  sampler->rgba4_clamp_1_unbiased
                     ? sampler->rgba4_clamp_1_unbiased
                     : sampler->rgba4_clamp_1_hw;

               if (sampler->deferred_rgba4_border && !standalone_deferred) {
                  /* Combined image sampler bound to an RGBA4 view: switch
                   * directly to OPAQUE_WHITE + TRANSPARENT_BLACK emulation. */
                  desc[0].sw.sampler_index = hk_sampler_descriptor_index(
                     layout, sampler->rgba4_clamp_1_hw->index);
                  if (generation == 9 || generation == 10)
                     desc[0].sw.g17p.unbiased_sampler_index =
                        alt_unbiased->index;
               }

               desc[0].sw.clamp_0_sampler_index_or_negative =
                  hk_sampler_descriptor_index(layout,
                                              sampler->planes[1].hw->index) |
                  (sampler->border_is_int ? HK_BORDER_IS_INT_BIT : 0) |
                  (standalone_deferred ? HK_BORDER_CLAMP_1_ALT_BIT : 0);

               if (standalone_deferred) {
                  /* Keep native OPAQUE_BLACK in sampler_index for border-free
                   * shaders and carry OPAQUE_WHITE in unused Gen9/Gen10
                   * sampler fields for border-emulating twins if RGBA4
                   * appears later. Gen4 native AGX3 keeps software LOD bias in
                   * lod_bias_fp16 and has no unbiased companion sampler, so it
                   * carries OPAQUE_WHITE in min_lod_fp16 instead. */
                  if (layout->sampler_lod_bias_in_desc) {
                     desc[0].sw.min_lod_fp16 = hk_sampler_descriptor_index(
                        layout, sampler->rgba4_clamp_1_hw->index);
                  } else {
                     desc[0].sw.lod_bias_fp16 = hk_sampler_descriptor_index(
                        layout, sampler->rgba4_clamp_1_hw->index);
                     desc[0].sw.min_lod_fp16 = hk_sampler_descriptor_index(
                        layout, alt_unbiased->index);
                  }
               }

               assert(desc[0].sw.clamp_0_sampler_index_or_negative >= 0 &&
                      "we have a border colour");

               static_assert(sizeof(desc[0].sw.border) ==
                                sizeof(sampler->custom_border),
                             "fixed format");

               memcpy(desc[0].sw.border, sampler->custom_border.uint32,
                      sizeof(sampler->custom_border));

               if ((generation == 9 || layout->border_swizzle_from_image) &&
                   descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
                   info && info->imageView != VK_NULL_HANDLE) {
                  VK_FROM_HANDLE(hk_image_view, view, info->imageView);
                  const uint32_t word = hk_border_swizzle_word(view);

                  for (unsigned c = 0; c < 4; ++c) {
                     const unsigned code = (word >> (3 * c)) & 7;
                     desc[0].sw.border[c] =
                        code < 4
                           ? sampler->custom_border.uint32[code]
                           : code == 4 ? 0
                           : sampler->border_is_int ? 1 : fui(1.0f);
                  }
               }
            }
         }
      }
   }

   if (plane_count == 0 || plane_count > ARRAY_SIZE(desc))
      return 0;

   const size_t desc_size = (size_t)native.stride * plane_count;
   if (desc_size == 0 || desc_size > dst_size)
      return 0;

   for (unsigned plane = view_planes; plane < plane_count; ++plane)
      hk_set_null_native_texture(generation, &desc[plane].tex);

   /* When the semantic struct already matches the native layout, publish it
    * with one bulk copy. This avoids the intermediate packed array while
    * preserving the existing whole-descriptor destination copy. In particular,
    * do not split mapped descriptor BO writes into separate texture/tail copies.
    */
   if (direct_copy) {
      memcpy(dst, desc, desc_size);
      return desc_size;
   }

   /* Only the written planes are read, so only they need zeroing. */
   uint8_t packed[3 * HK_MAX_DESCRIPTOR_SIZE];
   if (desc_size > sizeof(packed))
      return 0;
   memset(packed, 0, desc_size);
   for (unsigned plane = 0; plane < plane_count; ++plane) {
      uint8_t *plane_dst = packed + plane * native.stride;
      memcpy(plane_dst + native.texture, &desc[plane].tex, tex_size);
      memcpy(plane_dst + native.sampler, &desc[plane].sw, sizeof(desc[plane].sw));
   }
   memcpy(dst, packed, desc_size);
   return desc_size;
}

static inline uint8_t
hk_sampler_border_flags(const struct hk_sampler *sampler,
                        VkDescriptorType descriptor_type,
                        const struct hk_image_view *view)
{
   if (likely(!sampler || !sampler->has_border))
      return 0;
   if (!sampler->deferred_rgba4_border)
      return HK_BORDER_SAMPLER_CUSTOM;
   if (descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      return (view && view->is_rgba4) ? HK_BORDER_SAMPLER_CUSTOM : 0;
   return HK_BORDER_SAMPLER_DEFERRED_RGBA4;
}

static inline void
hk_descriptor_set_mark_border(struct hk_descriptor_set *set, uint8_t flags)
{
   if (!flags)
      return;
   const uint8_t prev =
      __atomic_fetch_or(&set->border_sampler_flags, flags, __ATOMIC_ACQ_REL);
   if ((prev & flags) != flags && set->base.device != NULL) {
      struct hk_device *dev =
         container_of(set->base.device, struct hk_device, vk);
      __atomic_fetch_add(&hk_device_physical(dev)->border_desc_update_gen, 1u,
                         __ATOMIC_ACQ_REL);
   }
}

static inline void
hk_descriptor_set_mark_minmax(struct hk_descriptor_set *set)
{
   if (!__atomic_exchange_n(&set->has_minmax_sampler, true,
                            __ATOMIC_ACQ_REL) &&
       set->base.device != NULL) {
      struct hk_device *dev =
         container_of(set->base.device, struct hk_device, vk);
      __atomic_fetch_add(&hk_device_physical(dev)->minmax_desc_update_gen, 1u,
                         __ATOMIC_ACQ_REL);
   }
}

static ALWAYS_INLINE bool
write_sampled_image_view_desc_single_fast(struct hk_descriptor_set *set,
                                          const VkDescriptorImageInfo *info,
                                          uint32_t binding, uint32_t elem,
                                          VkDescriptorType descriptor_type)
{
   const struct hk_descriptor_set_layout *layout = set->layout;
   if (unlikely(!layout || binding >= layout->binding_count))
      return false;

   const unsigned generation = layout->descriptor_generation;
   if (unlikely(generation != 9 && generation != 10))
      return false;

   const struct hk_descriptor_set_binding_layout *binding_layout =
      &layout->binding[binding];
   if (unlikely(elem >= binding_layout->array_size ||
                (layout->has_update_after_bind &&
                 binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)))
      return false;

   if (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER) {
      const struct hk_sampler *sampler = NULL;
      if (binding_layout->immutable_samplers)
         sampler = binding_layout->immutable_samplers[elem];
      else if (info->sampler != VK_NULL_HANDLE)
         sampler = hk_sampler_from_handle(info->sampler);
      if (unlikely(!sampler || sampler->has_border ||
                   sampler->minmax_flags != 0 || sampler->plane_count != 1 ||
                   !sampler->planes[0].hw ||
                   sampler->planes[0].hw->index >= (1 << 12)))
         return false;

      struct hk_native_texture_descriptor null_tex;
      if (unlikely(!hk_set_null_native_texture(generation, &null_tex)))
         return false;

      uint32_t available = 0;
      uint8_t *dst =
         binding_layout->stride
            ? desc_ubo_data(set, binding, elem, &available)
            : NULL;
      if (likely(available >= sizeof(struct hk_sampled_image_descriptor))) {
         size_t written;
         bool ok = write_sampled_image_view_desc_agx3_single(
            generation, layout->native_sampler_indices,
            layout->border_swizzle_from_image, NULL, sampler, descriptor_type,
            &null_tex, dst, available, &written);
         assert(ok);
         (void)ok;
         return true;
      }
      return available == 0;
   }

   const VkShaderStageFlags stages = binding_layout->stage_flags;
   if (unlikely((layout->has_uab_cs_images &&
                 (stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) ||
                (layout->has_uab_vs_images &&
                 (stages & VK_SHADER_STAGE_VERTEX_BIT) != 0)))
      return false;

   const struct hk_image_view *view =
      info->imageView != VK_NULL_HANDLE
         ? hk_image_view_from_handle(info->imageView)
         : NULL;
   if (unlikely(!view || view->plane_count != 1 ||
                (generation == 9 && view->g17p_uscaled_normalized)))
      return false;

   const struct hk_sampler *sampler = NULL;
   if (descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      if (binding_layout->immutable_samplers) {
         sampler = binding_layout->immutable_samplers[elem];
      } else if (info->sampler != VK_NULL_HANDLE) {
         sampler = hk_sampler_from_handle(info->sampler);
      }
      if (unlikely(!sampler || sampler->has_border ||
                   sampler->minmax_flags != 0 || sampler->plane_count != 1 ||
                   !sampler->planes[0].hw ||
                   sampler->planes[0].hw->index >= (1 << 12)))
         return false;
   }

   const bool need_vs = (stages & VK_SHADER_STAGE_VERTEX_BIT) != 0 &&
                        !layout->has_uab_vs_images;
   const bool need_gfx = (stages & VK_SHADER_STAGE_ALL_GRAPHICS) != 0 &&
                         !layout->has_uab_gfx_images;
   const bool need_cs = (stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                        !layout->has_uab_cs_images;
   const bool track_img_blooms = need_vs || need_gfx || need_cs;

   const struct vk_image *vk_img = view->vk.image;
   uint64_t bloom = 0;
   bool can_be_att = false;
   if (likely(vk_img != NULL)) {
      const struct hk_image *image = container_of(vk_img, struct hk_image, vk);
      if (unlikely(image->alias_fd))
         return false;
      if (track_img_blooms) {
         const VkImageCreateFlags slow_flags =
            VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
            VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
            VK_IMAGE_CREATE_SPARSE_ALIASED_BIT |
            VK_IMAGE_CREATE_ALIAS_BIT;
         if (unlikely((vk_img->create_flags & slow_flags) ||
                      vk_img->external_handle_types ||
                      vk_img->tiling != VK_IMAGE_TILING_OPTIMAL ||
                      image->swapchain_memory || image->ax03 ||
                      image->plane_count != 1 || !image->planes[0].addr ||
                      __atomic_load_n(&image->has_va_alias,
                                      __ATOMIC_SEQ_CST) != 0))
            return false;
         can_be_att =
            ((vk_img->usage &
              (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0) ||
            ((vk_img->stencil_usage &
              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0);
         if (unlikely(need_gfx && can_be_att && image->disjoint))
            return false;
         bloom = hk_sync_image_bloom(image->planes[0].addr);
      }
   }

   uint32_t available = 0;
   uint8_t *dst =
      binding_layout->stride
         ? desc_ubo_data(set, binding, elem, &available)
         : NULL;
   if (likely(available >= sizeof(struct hk_sampled_image_descriptor))) {
      size_t written;
      bool ok = write_sampled_image_view_desc_agx3_single(
         generation, layout->native_sampler_indices,
         layout->border_swizzle_from_image, view, sampler, descriptor_type,
         NULL, dst, available, &written);
      assert(ok);
      (void)ok;
   } else if (unlikely(available > 0)) {
      return false;
   }

   if (likely(vk_img != NULL && track_img_blooms && bloom != 0)) {
      if (need_vs &&
          (__atomic_load_n(&set->vs_img_bloom, __ATOMIC_RELAXED) & bloom) !=
             bloom)
         __atomic_fetch_or(&set->vs_img_bloom, bloom, __ATOMIC_RELAXED);
      if (need_gfx) {
         if ((__atomic_load_n(&set->gfx_img_bloom, __ATOMIC_RELAXED) &
              bloom) != bloom)
            __atomic_fetch_or(&set->gfx_img_bloom, bloom, __ATOMIC_RELAXED);
         if (can_be_att) {
            if ((__atomic_load_n(&set->gfx_img_view_bloom, __ATOMIC_RELAXED) &
                 bloom) != bloom)
               __atomic_fetch_or(&set->gfx_img_view_bloom, bloom,
                                 __ATOMIC_RELAXED);
            if (__atomic_load_n(&set->gfx_att_img_count, __ATOMIC_RELAXED) <=
                ARRAY_SIZE(set->gfx_att_imgs))
               hk_descriptor_set_note_gfx_att_imgs(set, &vk_img, 1);
         }
      }
      if (need_cs &&
          (__atomic_load_n(&set->cs_img_bloom, __ATOMIC_RELAXED) & bloom) !=
             bloom)
         __atomic_fetch_or(&set->cs_img_bloom, bloom, __ATOMIC_RELAXED);
   }

   return true;
}

/* Concurrent updates to different descriptors in one set are legal.
 * Append under the same writer count as the Bloom publication. Never
 * remove an old address, even when a descriptor is overwritten. */
static void
note_uab_image(struct hk_sync_img_vas *vas, const struct hk_image *image)
{
   if (__atomic_load_n(&vas->incomplete, __ATOMIC_RELAXED))
      return;
   if (!image->plane_count || image->plane_count > ARRAY_SIZE(image->planes))
      goto incomplete;

   for (unsigned p = 0; p < image->plane_count; ++p) {
      uint64_t va = image->planes[p].addr;
      if (!va)
         goto incomplete;
      unsigned i;
      for (i = 0; i < ARRAY_SIZE(vas->va); ++i) {
         uint64_t cur = __atomic_load_n(&vas->va[i], __ATOMIC_RELAXED);
         if (!cur && __atomic_compare_exchange_n(&vas->va[i], &cur, va, false,
                                                 __ATOMIC_RELAXED,
                                                 __ATOMIC_RELAXED))
            break;
         if (cur == va)
            break;
      }
      if (i == ARRAY_SIZE(vas->va))
         goto incomplete;
   }
   return;

incomplete:
   __atomic_store_n(&vas->incomplete, true, __ATOMIC_RELEASE);
}

static void
write_sampled_image_view_desc_array(struct hk_descriptor_set *set,
                                    const void *data, size_t data_stride,
                                    uint32_t binding, uint32_t first_elem,
                                    uint32_t count,
                                    VkDescriptorType descriptor_type)
{
   if (count == 0 || !set->layout || binding >= set->layout->binding_count)
      return;

   const struct hk_descriptor_set_layout *layout = set->layout;
   const struct hk_descriptor_set_binding_layout *binding_layout =
      &layout->binding[binding];
   const bool is_sampler_type =
      descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER ||
      descriptor_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
   const bool has_view_type = descriptor_type != VK_DESCRIPTOR_TYPE_SAMPLER;
   const VkShaderStageFlags stages = binding_layout->stage_flags;
   const bool spans_bindings =
      (uint64_t)first_elem + count > binding_layout->array_size;
   const bool need_vs =
      (stages & VK_SHADER_STAGE_VERTEX_BIT) != 0 || spans_bindings;
   const bool need_gfx =
      ((stages & VK_SHADER_STAGE_ALL_GRAPHICS) != 0 || spans_bindings) &&
      !layout->has_uab_gfx_images;
   const bool need_cs =
      ((stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 || spans_bindings) &&
      !layout->has_uab_cs_images;
   const bool track_img_blooms =
      data != NULL && has_view_type && (need_vs || need_gfx || need_cs);
   const bool need_uab_cs =
      data != NULL && has_view_type && layout->has_uab_cs_images &&
      ((stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 || spans_bindings);
   uint64_t uab_cs_bloom = 0;
   bool uab_cs_unsafe = spans_bindings;
   if (need_uab_cs)
      hk_uab_cs_img_write_begin(set);

   const bool need_uab_cs_storage =
      layout->has_uab_cs_images && spans_bindings;
   if (need_uab_cs_storage)
      hk_uab_cs_storage_img_write_begin(set);

   const bool late_vs =
      track_img_blooms && need_vs && layout->has_uab_vs_images;
   if (late_vs)
      hk_uab_vs_img_write_begin(set);

   const bool need_buf_gen =
      binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT || spans_bindings;
   if (need_buf_gen)
      hk_desc_buf_write_begin(set);

   struct hk_vs_img_accum accum;
   hk_vs_img_accum_init(&accum, set, track_img_blooms);

   bool track_minmax =
      is_sampler_type &&
      !__atomic_load_n(&set->has_minmax_sampler, __ATOMIC_RELAXED);
   bool found_minmax = false;
   const uint8_t existing_border =
      is_sampler_type
         ? __atomic_load_n(&set->border_sampler_flags, __ATOMIC_RELAXED)
         : HK_BORDER_SAMPLER_ALL;
   uint8_t border_flags = 0;

   const unsigned generation = layout->descriptor_generation;
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(generation);
   const unsigned tex_size = hk_texture_descriptor_size(generation);
   const uint32_t stride = binding_layout->stride;

   static_assert(sizeof(struct hk_sampled_image_descriptor) ==
                    sizeof(struct hk_native_texture_descriptor) +
                       sizeof(struct hk_sampled_image_descriptor_sw),
                 "sampled descriptor has no holes");
   const bool direct_copy =
      native.texture == offsetof(struct hk_sampled_image_descriptor, tex) &&
      native.sampler == offsetof(struct hk_sampled_image_descriptor, sw) &&
      native.stride == sizeof(struct hk_sampled_image_descriptor);

   const bool agx3_fast = (generation == 9 || generation == 10);
   struct hk_native_texture_descriptor null_tex;
   bool has_null_tex = false;
   if (agx3_fast && (descriptor_type == VK_DESCRIPTOR_TYPE_SAMPLER || !data))
      has_null_tex = hk_set_null_native_texture(generation, &null_tex);

   uint32_t available = 0;
   uint8_t *dst =
      stride ? desc_ubo_data(set, binding, first_elem, &available) : NULL;

   const bool has_imm_samplers = binding_layout->immutable_samplers != NULL;
   const uint32_t imm_count = binding_layout->array_size;

   for (uint32_t i = 0; i < count; ++i) {
      const VkDescriptorImageInfo *info =
         data ? (const void *)((const uint8_t *)data + i * data_stride) : NULL;
      const bool elem_valid = i <= UINT32_MAX - first_elem;
      const uint32_t elem = elem_valid ? first_elem + i : 0;

      const struct hk_image_view *view =
         (has_view_type && info && info->imageView != VK_NULL_HANDLE)
            ? hk_image_view_from_handle(info->imageView)
            : NULL;

      const struct hk_sampler *sampler = NULL;
      if (is_sampler_type) {
         if (has_imm_samplers) {
            if (elem_valid && elem < imm_count)
               sampler = binding_layout->immutable_samplers[elem];
         } else if (info && info->sampler != VK_NULL_HANDLE) {
            sampler = hk_sampler_from_handle(info->sampler);
         }
      }

      if (view && view->vk.image) {
         if (track_img_blooms)
            hk_vs_img_accum_note_image(&accum, need_vs, need_gfx, need_cs,
                                       false, view->vk.image, view->vk.aspects);
         if (need_uab_cs && !uab_cs_unsafe)
            hk_uab_cs_img_note_image(view->vk.image, &uab_cs_bloom,
                                     &uab_cs_unsafe);
         const struct hk_image *image =
            container_of(view->vk.image, struct hk_image, vk);
         if (late_vs)
            note_uab_image(&set->uab_vs_img_vas, image);
         if (need_uab_cs)
            note_uab_image(&set->uab_cs_img_vas, image);
         if (unlikely(image->alias_fd))
            hk_descriptor_set_note_alias_fd_image(set, view->vk.image);
      }

      if (sampler) {
         if (unlikely(track_minmax && sampler->minmax_flags)) {
            found_minmax = true;
            track_minmax = false;
         }
         if (unlikely(((existing_border | border_flags) !=
                       HK_BORDER_SAMPLER_ALL) &&
                      sampler->has_border)) {
            border_flags |=
               hk_sampler_border_flags(sampler, descriptor_type, view);
         }
      }

      if (available > 0 && elem_valid) {
         size_t written;
         if (!agx3_fast ||
             !write_sampled_image_view_desc_agx3_single(
                generation, layout->native_sampler_indices,
                layout->border_swizzle_from_image, view, sampler,
                descriptor_type, has_null_tex ? &null_tex : NULL, dst,
                available, &written)) {
            write_sampled_image_view_desc_general(
               layout, binding_layout, generation, native, tex_size,
               direct_copy, info, elem, descriptor_type, dst, available);
         }

         dst += stride;
         available = available >= stride ? available - stride : 0;
      }
   }

   if (track_img_blooms)
      hk_vs_img_accum_commit(set, &accum);
   if (unlikely(spans_bindings && need_cs))
      __atomic_store_n(&set->cs_storage_img_unsafe, true, __ATOMIC_RELAXED);
   if (need_uab_cs) {
      if (uab_cs_bloom)
         __atomic_fetch_or(&set->uab_cs_img_bloom, uab_cs_bloom,
                           __ATOMIC_SEQ_CST);
      if (uab_cs_unsafe) {
         __atomic_store_n(&set->uab_cs_img_vas.incomplete, true,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&set->uab_cs_img_unsafe, true, __ATOMIC_SEQ_CST);
      }
      hk_uab_cs_img_write_end(set);
   }
   if (need_uab_cs_storage) {
      __atomic_store_n(&set->uab_cs_storage_img_vas.incomplete, true,
                       __ATOMIC_RELEASE);
      __atomic_store_n(&set->uab_cs_storage_img_unsafe, true, __ATOMIC_SEQ_CST);
      hk_uab_cs_storage_img_write_end(set);
   }
   if (late_vs) {
      if (spans_bindings) {
         __atomic_store_n(&set->uab_vs_img_vas.incomplete, true,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&set->vs_img_unsafe, true, __ATOMIC_SEQ_CST);
      }
      hk_uab_vs_img_write_end(set);
   }
   if (need_buf_gen)
      hk_desc_buf_write_end(set);
   if (unlikely(found_minmax))
      hk_descriptor_set_mark_minmax(set);
   if (unlikely(border_flags & ~existing_border))
      hk_descriptor_set_mark_border(set, border_flags);
}

struct hk_storage_desc_layout_info {
   unsigned generation;
   struct hk_storage_image_descriptor_layout native;
   unsigned tex_size;
   unsigned pbe_size;
   uint32_t stride;
   uint32_t write_size;
   bool native_pbe_hw;
   bool native_pbe;
   bool is_agx3;
   bool full_agx3_record;
};

static inline size_t
write_storage_image_view_desc_one(
   const struct hk_storage_desc_layout_info *ctx,
   const struct hk_image_view *view, void *dst, uint32_t dst_size)
{
   const uint32_t write_size = ctx->write_size;
   if (write_size > dst_size)
      return 0;

   bool supported = false;
   bool texture_supported = false;
   if (view && view->plane_count == 1) {
      /* Gate on what the PBE packer accepts (storage_pbe_valid carries every
       * real constraint) plus the shape limits of this fallback; any
       * uncompressed channel layout packs. */
      /* Layered views carry the native array PBE that PACK_IMGWIR-staged
       * writes address (1D and 2D arrays, and cubes, which storage packs as
       * 2D arrays), and 3D views the native 3D PBE. */
      const bool native_basic =
         ctx->native_pbe_hw &&
         view->vk.image != NULL &&
         view->planes[0].storage_pbe_valid;
      supported = ctx->native_pbe || native_basic;
      /* A readable native texture does not require a writable PBE. In
       * particular, linear and multisampled storage views have a valid
       * texture descriptor even when the native PBE packer cannot represent
       * their layout.
       * Keep imageLoad/imageSize bound to that view instead of replacing
       * both halves with a null descriptor because stores are unsupported.
       */
      texture_supported = supported || ctx->is_agx3;
   }

   /* The M5 store window record; zero (the native store) unless the view's
    * PBE is a store window. */
   static_assert(sizeof(((struct hk_image_view *)0)->planes[0].storage_window) ==
                    HK_M5_STORE_WINDOW_SIZE,
                 "store window record");

   uint8_t packed[HK_MAX_DESCRIPTOR_SIZE];
   if (ctx->full_agx3_record) {
      /* Every byte of the 96-byte AGX3 storage record is written below, so
       * avoid zero-initializing the stack buffer or staging through an
       * intermediate hk_storage_image_descriptor copy. */
      static_assert(AGX_G17P_STORAGE_HEAP_INDEX_OFFSET == 64 &&
                       AGX_G17P_IMAGE_ATOMIC_SW_OFFSET == 72 &&
                       HK_M5_STORE_WINDOW_OFFSET == 80 &&
                       HK_M5_STORE_WINDOW_SIZE == 16 &&
                       HK_MAX_DESCRIPTOR_SIZE == 96,
                    "full AGX3 storage image record layout");

      if (texture_supported) {
         memcpy(packed, &view->planes[0].ro_storage, 32);
         const uint64_t heap_idx = view->planes[0].storage_heap_index;
         memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, &heap_idx,
                sizeof(heap_idx));
      } else {
         struct hk_native_texture_descriptor null_tex = {};
         hk_set_null_native_texture(ctx->generation, &null_tex);
         memcpy(packed, &null_tex, 32);
         memset(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, 0,
                sizeof(uint64_t));
      }

      if (supported) {
         memcpy(packed + 32, &view->planes[0].storage, 32);
         memcpy(packed + AGX_G17P_IMAGE_ATOMIC_SW_OFFSET,
                &view->planes[0].storage_atomic_sw,
                sizeof(view->planes[0].storage_atomic_sw));
         memcpy(packed + HK_M5_STORE_WINDOW_OFFSET,
                view->planes[0].storage_window, HK_M5_STORE_WINDOW_SIZE);
      } else {
         struct hk_native_pbe_descriptor null_pbe = {};
         hk_set_null_native_pbe(ctx->generation, &null_pbe);
         memcpy(packed + 32, &null_pbe, 32);
         memset(packed + AGX_G17P_IMAGE_ATOMIC_SW_OFFSET, 0,
                sizeof(uint64_t) + HK_M5_STORE_WINDOW_SIZE);
      }

      memcpy(dst, packed, HK_MAX_DESCRIPTOR_SIZE);
      return HK_MAX_DESCRIPTOR_SIZE;
   }

   memset(packed, 0, write_size);
   if (texture_supported) {
      memcpy(packed + ctx->native.texture, &view->planes[0].ro_storage,
             ctx->tex_size);
      if (ctx->stride >= AGX_G17P_STORAGE_HEAP_INDEX_OFFSET + sizeof(uint64_t))
         memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET,
                &view->planes[0].storage_heap_index,
                sizeof(view->planes[0].storage_heap_index));
   } else {
      struct hk_native_texture_descriptor null_tex = {};
      hk_set_null_native_texture(ctx->generation, &null_tex);
      memcpy(packed + ctx->native.texture, &null_tex, ctx->tex_size);
   }

   if (supported) {
      memcpy(packed + ctx->native.pbe, &view->planes[0].storage, ctx->pbe_size);
      if (ctx->stride >=
          AGX_G17P_IMAGE_ATOMIC_SW_OFFSET +
             sizeof(view->planes[0].storage_atomic_sw))
         memcpy(packed + AGX_G17P_IMAGE_ATOMIC_SW_OFFSET,
                &view->planes[0].storage_atomic_sw,
                sizeof(view->planes[0].storage_atomic_sw));
      if (ctx->stride >= HK_M5_STORE_WINDOW_OFFSET + HK_M5_STORE_WINDOW_SIZE)
         memcpy(packed + HK_M5_STORE_WINDOW_OFFSET,
                view->planes[0].storage_window, HK_M5_STORE_WINDOW_SIZE);
   } else {
      struct hk_native_pbe_descriptor null_pbe = {};
      hk_set_null_native_pbe(ctx->generation, &null_pbe);
      memcpy(packed + ctx->native.pbe, &null_pbe, ctx->pbe_size);
   }

   /* A descriptor buffer stride (128) exceeds the record; the caller zeroed
    * the rest (hk_GetDescriptorEXT()). */
   memcpy(dst, packed, write_size);
   return write_size;
}

static bool
hk_uab_cs_storage_img_bloom_from_image(const struct vk_image *vk_img,
                                       uint64_t *bloom_out)
{
   if (!vk_img)
      return false;
   const struct hk_image *image = container_of(vk_img, struct hk_image, vk);
   const VkImageCreateFlags unsafe_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
      VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT |
      VK_IMAGE_CREATE_ALIAS_BIT;
   if ((vk_img->create_flags & unsafe_flags) || vk_img->external_handle_types ||
       vk_img->tiling != VK_IMAGE_TILING_OPTIMAL || image->swapchain_memory ||
       image->ax03 || image->alias_fd || image->plane_count == 0 ||
       image->plane_count > ARRAY_SIZE(image->planes) ||
       __atomic_load_n(&image->has_va_alias, __ATOMIC_SEQ_CST) != 0)
      return false;
   uint64_t bloom = 0;
   for (uint8_t p = 0; p < image->plane_count; ++p) {
      if (!image->planes[p].addr)
         return false;
      bloom |= hk_sync_image_bloom(image->planes[p].addr);
   }
   if (!bloom)
      return false;
   *bloom_out = bloom;
   return true;
}

static void
write_storage_image_view_desc_array(struct hk_descriptor_set *set,
                                    const void *data, size_t data_stride,
                                    uint32_t binding, uint32_t first_elem,
                                    uint32_t count)
{
   if (count == 0 || !set->layout || binding >= set->layout->binding_count)
      return;

   const struct hk_descriptor_set_layout *layout = set->layout;
   const struct hk_descriptor_set_binding_layout *binding_layout =
      &layout->binding[binding];
   const VkShaderStageFlags stages = binding_layout->stage_flags;
   const bool spans_bindings =
      (uint64_t)first_elem + count > binding_layout->array_size;
   const bool need_vs =
      (stages & VK_SHADER_STAGE_VERTEX_BIT) != 0 || spans_bindings;
   const bool need_gfx =
      ((stages & VK_SHADER_STAGE_ALL_GRAPHICS) != 0 || spans_bindings) &&
      !layout->has_uab_gfx_images;
   const bool need_cs =
      ((stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 || spans_bindings) &&
      !layout->has_uab_cs_images;
   const bool track_img_blooms =
      data != NULL && (need_vs || need_gfx || need_cs);
   const bool need_uab_cs =
      data != NULL && layout->has_uab_cs_images &&
      ((stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 || spans_bindings);
   uint64_t uab_cs_bloom = 0;
   bool uab_cs_unsafe = spans_bindings;
   if (need_uab_cs)
      hk_uab_cs_img_write_begin(set);

   const bool track_uab_cs_storage =
      data != NULL &&
      ((stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 || spans_bindings) &&
      layout->has_uab_cs_images;
   uint64_t uab_cs_storage_bloom = 0;
   bool uab_cs_storage_unsafe = spans_bindings;
   if (track_uab_cs_storage)
      hk_uab_cs_storage_img_write_begin(set);

   const bool late_vs =
      track_img_blooms && need_vs && layout->has_uab_vs_images;
   if (late_vs)
      hk_uab_vs_img_write_begin(set);

   const bool need_buf_gen =
      binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT || spans_bindings;
   if (need_buf_gen)
      hk_desc_buf_write_begin(set);

   struct hk_vs_img_accum accum;
   hk_vs_img_accum_init(&accum, set, track_img_blooms);

   const uint32_t stride = binding_layout->stride;
   const uint32_t write_size = MIN2(stride, HK_MAX_DESCRIPTOR_SIZE);

   const unsigned generation = layout->descriptor_generation;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   const unsigned tex_size = hk_texture_descriptor_size(generation);
   const unsigned pbe_size = hk_pbe_descriptor_size(generation);
   const struct hk_storage_desc_layout_info ctx = {
      .generation = generation,
      .native = native,
      .tex_size = tex_size,
      .pbe_size = pbe_size,
      .stride = stride,
      .write_size = write_size,
      .native_pbe_hw = hk_native_pbe_hardware_supported(generation),
      .native_pbe = hk_native_pbe_supported(generation),
      .is_agx3 = hk_descriptor_generation_is_agx3(generation),
      .full_agx3_record =
         write_size == HK_MAX_DESCRIPTOR_SIZE &&
         stride >= HK_MAX_DESCRIPTOR_SIZE &&
         native.texture == 0 && tex_size == 32 &&
         native.pbe == 32 && pbe_size == 32,
   };

   uint32_t available = 0;
   uint8_t *dst =
      write_size ? desc_ubo_data(set, binding, first_elem, &available) : NULL;

   for (uint32_t i = 0; i < count; ++i) {
      const VkDescriptorImageInfo *info =
         data ? (const void *)((const uint8_t *)data + i * data_stride) : NULL;
      const struct hk_image_view *view =
         (info && info->imageView != VK_NULL_HANDLE)
            ? hk_image_view_from_handle(info->imageView)
            : NULL;

      if (view && view->vk.image) {
         if (track_img_blooms)
            hk_vs_img_accum_note_image(&accum, need_vs, need_gfx, need_cs,
                                       need_cs, view->vk.image,
                                       view->vk.aspects);
         if (need_uab_cs && !uab_cs_unsafe)
            hk_uab_cs_img_note_image(view->vk.image, &uab_cs_bloom,
                                     &uab_cs_unsafe);
         if (track_uab_cs_storage && !uab_cs_storage_unsafe) {
            uint64_t img_bloom = 0;
            if (hk_uab_cs_storage_img_bloom_from_image(view->vk.image,
                                                       &img_bloom))
               uab_cs_storage_bloom |= img_bloom;
            else
               uab_cs_storage_unsafe = true;
         }
         struct hk_image *image =
            container_of(view->vk.image, struct hk_image, vk);
         if (late_vs)
            note_uab_image(&set->uab_vs_img_vas, image);
         if (track_uab_cs_storage)
            note_uab_image(&set->uab_cs_storage_img_vas, image);
         if (need_uab_cs)
            note_uab_image(&set->uab_cs_img_vas, image);
         if (unlikely(image->alias_fd))
            hk_descriptor_set_note_alias_fd_image(set, view->vk.image);
         if (unlikely(!(view->vk.create_flags &
                        VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA) &&
                      image->sparse_lazy_storage_ro &&
                      __atomic_load_n(&image->sparse_ro_only,
                                      __ATOMIC_ACQUIRE) != 0)) {
            struct hk_device *dev =
               container_of(view->vk.base.device, struct hk_device, vk);
            hk_sparse_alias_promote_image_rw(dev, image);
         }
      }

      if (write_size > 0 && available >= write_size) {
         write_storage_image_view_desc_one(&ctx, view, dst, available);
         dst += stride;
         available = available >= stride ? available - stride : 0;
      }
   }

   if (track_img_blooms)
      hk_vs_img_accum_commit(set, &accum);
   if (need_uab_cs) {
      if (uab_cs_bloom)
         __atomic_fetch_or(&set->uab_cs_img_bloom, uab_cs_bloom,
                           __ATOMIC_SEQ_CST);
      if (uab_cs_unsafe) {
         __atomic_store_n(&set->uab_cs_img_vas.incomplete, true,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&set->uab_cs_img_unsafe, true, __ATOMIC_SEQ_CST);
      }
      hk_uab_cs_img_write_end(set);
   }
   if (late_vs) {
      if (spans_bindings) {
         __atomic_store_n(&set->uab_vs_img_vas.incomplete, true,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&set->vs_img_unsafe, true, __ATOMIC_SEQ_CST);
      }
      hk_uab_vs_img_write_end(set);
   }
   if (track_uab_cs_storage) {
      if (uab_cs_storage_bloom)
         __atomic_fetch_or(&set->uab_cs_storage_img_bloom,
                           uab_cs_storage_bloom, __ATOMIC_SEQ_CST);
      if (uab_cs_storage_unsafe) {
         __atomic_store_n(&set->uab_cs_storage_img_vas.incomplete, true,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&set->uab_cs_storage_img_unsafe, true,
                          __ATOMIC_SEQ_CST);
      }
      hk_uab_cs_storage_img_write_end(set);
   }
   if (need_buf_gen)
      hk_desc_buf_write_end(set);
}

static struct hk_storage_buffer_address
get_storage_buffer_address(const VkDescriptorBufferInfo *const info,
                           bool read_only, bool dynamic)
{
   if (!info) {
      return (struct hk_storage_buffer_address){
         .base.base_addr = AGX_ZERO_PAGE_ADDRESS,
      };
   }

   VK_FROM_HANDLE(hk_buffer, buffer, info->buffer);
   if (!buffer || info->range == 0 || info->offset >= buffer->vk.size) {
      return (struct hk_storage_buffer_address){
         .base.base_addr = AGX_ZERO_PAGE_ADDRESS,
      };
   }

   /* Dynamic offsets are supplied later. Any byte from the descriptor
    * offset to the end of this buffer could become a destination. */
   if (!read_only)
      hk_cover_buffer_write_range(buffer, info->offset,
                                  dynamic ? VK_WHOLE_SIZE : info->range,
                                  HK_COVER_WRITE_STORAGE);
   hk_buffer_note_qcopy_gpu_bound(
      container_of(buffer->vk.base.device, struct hk_device, vk), buffer);
   const uint64_t avail = buffer->vk.size - info->offset;
   const uint64_t range =
      info->range == VK_WHOLE_SIZE ? avail : MIN2(info->range, avail);
   const struct hk_addr_range addr_range =
      hk_buffer_addr_range(buffer, info->offset, range, read_only);
   const uint32_t clamped_size =
      (uint32_t)MIN2(addr_range.range, (uint64_t)UINT32_MAX);

   /* G17P and M5 lower storage buffers through this word. Elsewhere the word
    * is the address format's byte offset and must stay zero. */
   uint32_t sparse_map_page = 0;
   if (!read_only && buffer->sparse_map &&
       agx_sparse_map_scheme(
          &((const struct hk_device *)buffer->vk.base.device)->dev)) {
      const uint64_t map_addr = hk_buffer_sparse_map_addr(buffer);
      assert((map_addr % AIL_PAGESIZE) == 0);
      if ((map_addr / AIL_PAGESIZE) <= UINT32_MAX)
         sparse_map_page = (uint32_t)(map_addr / AIL_PAGESIZE);
   }

   return (struct hk_storage_buffer_address){
      .base = {
         .base_addr = addr_range.addr,
         .size = clamped_size,
         .sparse_map_page = sparse_map_page,
      },
      .size64 = addr_range.range,
   };
}

static bool
ordinary_storage_binding(const struct hk_descriptor_set *set, uint32_t binding)
{
   if (!set || !set->layout || !set->storage_backings ||
       binding >= set->layout->binding_count)
      return false;

   const struct hk_descriptor_set_binding_layout *b = &set->layout->binding[binding];
   return b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && !b->flags &&
          b->array_size == 1 &&
          b->stride == sizeof(struct hk_storage_buffer_address);
}

bool
hk_descriptor_set_storage_backing(const struct hk_descriptor_set *set,
                                  uint32_t binding, struct hk_storage_backing *backing)
{
   if (!backing || !ordinary_storage_binding(set, binding))
      return false;
   if (!set->storage_backings[binding].handle)
      return false;

   *backing = set->storage_backings[binding];
   return true;
}

static inline void
hk_desc_buf_note_written_end(struct hk_descriptor_set *set, uint64_t end_byte)
{
   const uint32_t clamped =
      end_byte > set->size ? set->size : (uint32_t)end_byte;
   if (likely(!set->layout->has_update_after_bind)) {
      if (clamped > set->buf_written_end)
         set->buf_written_end = clamped;
      return;
   }
   uint32_t cur = __atomic_load_n(&set->buf_written_end, __ATOMIC_RELAXED);
   while (clamped > cur &&
          !__atomic_compare_exchange_n(&set->buf_written_end, &cur, clamped,
                                       true, __ATOMIC_RELEASE,
                                       __ATOMIC_RELAXED))
      ;
}

static inline void
hk_desc_buf_note_buffer(struct hk_descriptor_set *set,
                        const struct hk_buffer *buf,
                        const struct hk_storage_buffer_address *desc)
{
   if (desc->base.sparse_map_page ||
       (buf && (buf->alias_fd || buf->raw_addr_wrapper ||
                !hk_buffer_has_one_address(buf))))
      __atomic_store_n(&set->has_unsafe_buf, true, __ATOMIC_RELEASE);
}

static void
write_buffer_desc(struct hk_descriptor_set *set,
                  const VkDescriptorBufferInfo *const info, uint32_t binding,
                  uint32_t elem, bool read_only)
{
   if (!info || !set->layout || binding >= set->layout->binding_count)
      return;

   const struct hk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];
   const struct hk_buffer *buf = NULL;
   if (info->buffer != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_buffer, b, info->buffer);
      buf = b;
      hk_descriptor_set_note_alias_fd_buffer(set, b);
      if (!read_only)
         hk_descriptor_set_note_sparse_writable_buffer(set, buf);
   }
   const struct hk_storage_buffer_address desc =
      get_storage_buffer_address(info, read_only, false);
   if (elem >= binding_layout->array_size) {
      hk_invalidate_storage_backings(set);
   } else if (ordinary_storage_binding(set, binding) && elem == 0) {
      VK_FROM_HANDLE(hk_buffer, buffer, info->buffer);
      struct hk_storage_backing *backing = &set->storage_backings[binding];
      *backing = (struct hk_storage_backing){0};
      if (!read_only && buffer && desc.base.size > 0 &&
          buffer->storage_backing_handle &&
          info->offset <= UINT64_MAX - buffer->storage_backing_offset) {
         *backing = (struct hk_storage_backing){
            .address = desc.base.base_addr,
            .offset = buffer->storage_backing_offset + info->offset,
            .size = desc.base.size,
            .handle = buffer->storage_backing_handle,
         };
      }
   }

   const uint32_t stride = binding_layout->stride;
   const void *desc_ptr = &desc.base;
   size_t desc_size = sizeof(desc.base);
   if (!read_only && stride >= sizeof(desc)) {
      desc_ptr = &desc;
      desc_size = sizeof(desc);
   }

   hk_desc_buf_write_begin(set);
   hk_desc_buf_note_buffer(set, buf, &desc);
   /* A null descriptor in a mutable slot reads as null through any type, so it
    * must not keep the previous descriptor's heap index past the buffer
    * record. All zero is the null of every type on AGX3. */
   if (info->buffer == VK_NULL_HANDLE && stride > desc_size &&
       hk_descriptor_generation_is_agx3(set->layout->descriptor_generation)) {
      uint8_t packed[HK_MAX_DESCRIPTOR_SIZE] = {0};
      memcpy(packed, desc_ptr, desc_size);
      write_desc(set, binding, elem, packed, MIN2(stride, sizeof(packed)));
   } else {
      write_desc(set, binding, elem, desc_ptr, desc_size);
   }
   if (stride > 0) {
      const uint64_t end_off =
         (uint64_t)binding_layout->offset + ((uint64_t)elem + 1u) * stride;
      hk_desc_buf_note_written_end(set, end_off);
   }
   hk_desc_buf_write_end(set);
}

static void
write_buffer_desc_array(struct hk_descriptor_set *set, const void *data,
                        size_t data_stride, uint32_t binding,
                        uint32_t first_elem, uint32_t count, bool read_only)
{
   if (count == 0 || !data || !set->layout ||
       binding >= set->layout->binding_count)
      return;

   if (count == 1) {
      write_buffer_desc(set, data, binding, first_elem, read_only);
      return;
   }

   hk_invalidate_storage_backings(set);
   const uint32_t stride = set->layout->binding[binding].stride;
   const size_t entry_size =
      (!read_only && stride >= sizeof(struct hk_storage_buffer_address))
         ? sizeof(struct hk_storage_buffer_address)
         : sizeof(struct hk_buffer_address);
   if (stride == 0)
      return;
   if (stride != entry_size) {
      for (uint32_t i = 0; i < count; ++i) {
         if (i > UINT32_MAX - first_elem)
            break;
         const VkDescriptorBufferInfo *info =
            (const void *)((const uint8_t *)data + i * data_stride);
         write_buffer_desc(set, info, binding, first_elem + i, read_only);
      }
      return;
   }

   uint32_t available;
   uint8_t *dst = desc_ubo_data(set, binding, first_elem, &available);
   const uint32_t write_count = MIN2(count, available / (uint32_t)entry_size);
   if (write_count == 0)
      return;

   hk_desc_buf_write_begin(set);
   for (uint32_t i = 0; i < write_count; ++i) {
      const VkDescriptorBufferInfo *info =
         (const void *)((const uint8_t *)data + i * data_stride);
      const struct hk_buffer *buf = NULL;
      if (info && info->buffer != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(hk_buffer, b, info->buffer);
         buf = b;
         hk_descriptor_set_note_alias_fd_buffer(set, b);
         if (!read_only)
            hk_descriptor_set_note_sparse_writable_buffer(set, buf);
      }
      const struct hk_storage_buffer_address desc =
         get_storage_buffer_address(info, read_only, false);
      hk_desc_buf_note_buffer(set, buf, &desc);
      const void *src_ptr =
         entry_size == sizeof(desc) ? (const void *)&desc : (const void *)&desc.base;
      memcpy(dst + (size_t)i * entry_size, src_ptr, entry_size);
   }
   const uint64_t end_off = (uint64_t)set->layout->binding[binding].offset +
                            ((uint64_t)first_elem + write_count) * stride;
   hk_desc_buf_note_written_end(set, end_off);
   hk_desc_buf_write_end(set);
}

static void
write_dynamic_buffer_desc_array(struct hk_descriptor_set *set, const void *data,
                                size_t data_stride, uint32_t binding,
                                uint32_t first_elem, uint32_t count,
                                bool read_only)
{
   if (count == 0 || !data || !set->layout ||
       binding >= set->layout->binding_count)
      return;

   const struct hk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];
   if (!vk_descriptor_type_is_dynamic(binding_layout->type))
      return;

   const uint64_t dyn_start =
      (uint64_t)binding_layout->dynamic_buffer_index + first_elem;
   const uint32_t dyn_count = set->layout->vk.dynamic_descriptor_count;
   if (dyn_start >= dyn_count)
      return;

   const uint32_t write_count =
      (uint32_t)MIN2((uint64_t)count, (uint64_t)dyn_count - dyn_start);
   struct hk_buffer_address *dst = &set->dynamic_buffers[dyn_start];

   for (uint32_t i = 0; i < write_count; ++i) {
      const VkDescriptorBufferInfo *info =
         (const void *)((const uint8_t *)data + i * data_stride);
      if (info && info->buffer != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(hk_buffer, buf, info->buffer);
         hk_descriptor_set_note_alias_fd_buffer(set, buf);
         if (!read_only)
            hk_descriptor_set_note_sparse_writable_buffer(set, buf);
      }
      const struct hk_storage_buffer_address desc =
         get_storage_buffer_address(info, read_only, true);
      dst[i] = desc.base;
      if (set->dynamic_buffer_sizes)
         set->dynamic_buffer_sizes[dyn_start + i] = desc.size64;
   }
}

static inline void
write_buffer_view_metadata(uint8_t *dst, const struct hk_buffer_view *view,
                           bool storage)
{
   static_assert(sizeof(view->buffer_metadata) == 24,
                 "texel-buffer software descriptor ABI");
   struct hk_g17p_buffer_texture_metadata meta = view->buffer_metadata;
   /* RGB32 is supported for uniform texel buffers only. Non-sparse 32-bit
    * R32/RG32/RGBA32 storage texel buffers keep their raw kind and lower to
    * coherent device memory in agx_nir_lower_texture.c.
    */
   if (storage && AGX_G17P_BUFFER_TEXTURE_RAW_IS_RGB32(meta.rgb32))
      meta.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_NONE;
   memcpy(dst, &meta, sizeof(meta));
}

static size_t
write_buffer_view_desc_one(
   unsigned generation,
   const struct hk_storage_image_descriptor_layout native, unsigned tex_size,
   unsigned pbe_size, bool can_use_view, uint32_t stride, uint32_t write_size,
   const struct hk_buffer_view *view, bool storage, void *dst,
   uint32_t dst_size)
{
   if (write_size > dst_size)
      return 0;

   uint8_t packed[HK_MAX_DESCRIPTOR_SIZE];
   if (write_size == HK_MAX_DESCRIPTOR_SIZE &&
       stride >= AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE &&
       native.texture == 0 && tex_size == 32 &&
       native.pbe == 32 && pbe_size == 32) {
      /* Every byte of the 96-byte AGX3 texel-buffer record is written below,
       * avoiding intermediate hk_storage_image_descriptor and packed zeroing. */
      static_assert(AGX_G17P_STORAGE_HEAP_INDEX_OFFSET == 64 &&
                       AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET == 68 &&
                       AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET == 72 &&
                       AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE == 96 &&
                       HK_MAX_DESCRIPTOR_SIZE == 96,
                    "full AGX3 texel buffer record layout");

      if (can_use_view && view != NULL) {
         const uint32_t heap_index = view->sampled_heap_index;
         memcpy(packed, &view->tex, 32);
         if (storage)
            memcpy(packed + 32, &view->pbe, 32);
         else
            memset(packed + 32, 0, 32);
         if (heap_index) {
            memcpy(packed + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET, &heap_index,
                   sizeof(heap_index));
            memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, &heap_index,
                   sizeof(heap_index));
            write_buffer_view_metadata(
               packed + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET, view, storage);
         } else {
            memset(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, 0, 32);
         }
      } else {
         if (!hk_descriptor_generation_is_agx3(generation)) {
            struct hk_native_texture_descriptor null_tex = {};
            hk_set_null_native_texture(generation, &null_tex);
            memcpy(packed, &null_tex, 32);
         } else {
            memset(packed, 0, 32);
         }
         struct hk_native_pbe_descriptor null_pbe = {};
         hk_set_null_native_pbe(generation, &null_pbe);
         memcpy(packed + 32, &null_pbe, 32);
         memset(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, 0, 32);
      }

      memcpy(dst, packed, HK_MAX_DESCRIPTOR_SIZE);
      return HK_MAX_DESCRIPTOR_SIZE;
   }

   struct hk_storage_image_descriptor desc = {};
   uint32_t heap_index = 0;

   /* Native buffer-image reads use the same texture heap and software
    * metadata as uniform texel buffers. A missing writable PBE must not
    * replace their readable texture with the null descriptor. */
   if (can_use_view && view != NULL) {
      desc.tex = view->tex;
      if (storage)
         desc.pbe = view->pbe;
      heap_index = view->sampled_heap_index;
   } else {
      /* A mutable slot can be read as any type, and vkd3d-proton nulls it with
       * a null texel buffer. AGX3 finds a texture by heap index and index 0 is
       * the null texture, so keep the bytes zero: read as a storage or uniform
       * buffer they are then the null buffer, not a size taken from a packed
       * texture word. */
      if (!hk_descriptor_generation_is_agx3(generation))
         hk_set_null_native_texture(generation, &desc.tex);
      hk_set_null_native_pbe(generation, &desc.pbe);
   }

   memset(packed, 0, write_size);
   memcpy(packed + native.texture, &desc.tex, tex_size);
   memcpy(packed + native.pbe, &desc.pbe, pbe_size);
   if (heap_index &&
       stride >= AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET + sizeof(heap_index)) {
      memcpy(packed + AGX_G17P_SAMPLED_HEAP_INDEX_OFFSET, &heap_index,
             sizeof(heap_index));
      memcpy(packed + AGX_G17P_STORAGE_HEAP_INDEX_OFFSET, &heap_index,
             sizeof(heap_index));
   }
   if (heap_index &&
       stride >= AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE) {
      write_buffer_view_metadata(
         packed + AGX_G17P_BUFFER_TEXTURE_METADATA_OFFSET, view, storage);
   }
   memcpy(dst, packed, write_size);
   return write_size;
}

static void
write_buffer_view_desc_array(struct hk_descriptor_set *set, const void *data,
                             size_t data_stride, uint32_t binding,
                             uint32_t first_elem, uint32_t count, bool storage)
{
   if (count == 0 || !data || !set->layout ||
       binding >= set->layout->binding_count)
      return;

   const struct hk_descriptor_set_binding_layout *binding_layout =
      &set->layout->binding[binding];
   /* A texel buffer read by a graphics stage has no image to narrow by. */
   const VkShaderStageFlags stages = binding_layout->stage_flags;
   const bool vs_binding = (stages & VK_SHADER_STAGE_VERTEX_BIT) != 0;
   const bool gfx_binding = (stages & VK_SHADER_STAGE_ALL_GRAPHICS) != 0;
   const bool cs_binding = (stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
   const bool overflows_binding =
      (uint64_t)first_elem + count > binding_layout->array_size;
   const bool need_uab_cs =
      set->layout->has_uab_cs_images && (cs_binding || overflows_binding);
   const bool need_uab_cs_storage =
      set->layout->has_uab_cs_images &&
      ((cs_binding && storage) || overflows_binding);
   const bool need_uab_vs =
      set->layout->has_uab_vs_images && (vs_binding || overflows_binding);
   const bool need_buf_gen =
      binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT ||
      overflows_binding;
   if (need_uab_cs)
      hk_uab_cs_img_write_begin(set);
   if (need_uab_cs_storage)
      hk_uab_cs_storage_img_write_begin(set);
   if (need_uab_vs)
      hk_uab_vs_img_write_begin(set);
   if (need_buf_gen)
      hk_desc_buf_write_begin(set);
   bool saw_non_null = false;

   const uint32_t stride = binding_layout->stride;
   const uint32_t write_size = MIN2(stride, HK_MAX_DESCRIPTOR_SIZE);

   const unsigned generation = set->layout->descriptor_generation;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   const unsigned tex_size = hk_texture_descriptor_size(generation);
   const unsigned pbe_size = hk_pbe_descriptor_size(generation);
   const bool can_use_view = !storage ||
                             hk_descriptor_generation_is_agx3(generation) ||
                             hk_native_pbe_supported(generation);

   uint32_t available = 0;
   uint8_t *dst =
      write_size ? desc_ubo_data(set, binding, first_elem, &available) : NULL;

   for (uint32_t i = 0; i < count; ++i) {
      const VkBufferView bv =
         *(const VkBufferView *)((const uint8_t *)data + i * data_stride);
      const struct hk_buffer_view *view =
         bv != VK_NULL_HANDLE ? hk_buffer_view_from_handle(bv) : NULL;

      if (view) {
         saw_non_null = true;
         if (storage && view->vk.buffer) {
            const struct hk_buffer *buf =
               container_of(view->vk.buffer, struct hk_buffer, vk);
            hk_cover_buffer_write_range(buf, view->vk.offset, view->vk.range,
                                        HK_COVER_WRITE_STORAGE);
            hk_descriptor_set_note_sparse_writable_buffer(set, buf);
         }
         hk_descriptor_set_note_alias_fd_buffer_view(set, view);
         if (unlikely(view->buffer_metadata.rgb32 >=
                      AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8))
            hk_note_long_texel_descriptor(
               hk_device_physical(container_of(view->vk.base.device,
                                               struct hk_device, vk)),
               storage);
      }

      if (write_size > 0 && available >= write_size) {
         write_buffer_view_desc_one(generation, native, tex_size, pbe_size,
                                    can_use_view, stride, write_size, view,
                                    storage, dst, available);
         dst += stride;
         available = available >= stride ? available - stride : 0;
      }
   }

   if (saw_non_null || overflows_binding) {
      if (vs_binding || overflows_binding)
         __atomic_store_n(&set->vs_img_unsafe, true, __ATOMIC_RELEASE);
      if (gfx_binding || overflows_binding) {
         __atomic_store_n(&set->gfx_img_unsafe, true, __ATOMIC_RELAXED);
         __atomic_store_n(&set->gfx_img_alias_unsafe, true, __ATOMIC_RELAXED);
      }
      if (cs_binding || overflows_binding) {
         __atomic_store_n(&set->cs_img_unsafe, true, __ATOMIC_RELAXED);
         if (storage || overflows_binding)
            __atomic_store_n(&set->cs_storage_img_unsafe, true,
                             __ATOMIC_RELAXED);
      }
   }
   if (need_uab_vs) {
      if (saw_non_null || overflows_binding) {
         __atomic_store_n(&set->uab_vs_img_vas.incomplete, true,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&set->vs_img_unsafe, true, __ATOMIC_SEQ_CST);
      }
      hk_uab_vs_img_write_end(set);
   }
   if (need_uab_cs_storage) {
      if (saw_non_null || overflows_binding) {
         __atomic_store_n(&set->uab_cs_storage_img_vas.incomplete, true,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&set->uab_cs_storage_img_unsafe, true,
                          __ATOMIC_SEQ_CST);
      }
      hk_uab_cs_storage_img_write_end(set);
   }
   if (need_uab_cs) {
      if (saw_non_null || overflows_binding) {
         __atomic_store_n(&set->uab_cs_img_vas.incomplete, true,
                          __ATOMIC_RELEASE);
         __atomic_store_n(&set->uab_cs_img_unsafe, true, __ATOMIC_SEQ_CST);
      }
      hk_uab_cs_img_write_end(set);
   }
   if (need_buf_gen)
      hk_desc_buf_write_end(set);
}

static void
write_inline_uniform_data(struct hk_descriptor_set *set,
                          const VkWriteDescriptorSetInlineUniformBlock *info,
                          uint32_t binding, uint32_t offset, uint32_t max_size)
{
   if (!info || !info->pData || !set->layout ||
       binding >= set->layout->binding_count ||
       set->layout->binding[binding].stride != 1)
      return;

   const uint32_t copy_size = MIN2(info->dataSize, max_size);
   write_desc(set, binding, offset, info->pData, copy_size);
}

/* Move update_seq of the last set written once another one is written. The
 * caller does it for the final set. The increment orders the writes before it
 * for a thread that reads the new value. */
static inline void
hk_desc_update_seq_mark(struct hk_descriptor_set **last_set,
                        struct hk_descriptor_set *set)
{
   struct hk_descriptor_set *prev = *last_set;
   if (likely(prev == set))
      return;
   if (unlikely(prev != NULL))
      p_atomic_inc(&prev->update_seq);
   *last_set = set;
}

struct hk_desc_flush_span {
   const struct hk_descriptor_set *set;
   uintptr_t start;
   uintptr_t end;
};

struct hk_desc_flush_batch {
   struct hk_desc_flush_span slots[2];
   uint8_t next_evict;
   bool flushed;
};

static inline bool
hk_desc_flush_span_near(uintptr_t a_start, uintptr_t a_end, uintptr_t b_start,
                        uintptr_t b_end)
{
   return (b_start <= a_end && b_end >= a_start) ||
          (b_start > a_end && b_start - a_end <= 128u) ||
          (a_start > b_end && a_start - b_end <= 128u);
}

static inline void
hk_desc_flush_range(struct hk_desc_flush_batch *batch,
                    const struct hk_descriptor_set *set, const void *ptr,
                    size_t size)
{
   if (!batch || !size || !ptr || !set || !set->cpu_cached)
      return;

   const uintptr_t s = (uintptr_t)ptr;
   const uintptr_t e = s + size;
   /* Fast path for the common single-write/single-set update into an empty
    * batch: avoids both two-slot scans on the first span. */
   if (likely(batch->slots[0].end == 0 && batch->slots[1].end == 0)) {
      batch->slots[0] = (struct hk_desc_flush_span){
         .set = set,
         .start = s,
         .end = e,
      };
      batch->next_evict = 1u;
      return;
   }
   /* Coalesce overlapping or near-adjacent spans (<= 128 B gap, i.e. within
    * one cache line) across two active slots so vkCopyDescriptorSets (dst +
    * src) and two-set/two-region updates coalesce instead of ping-ponging. */
   for (unsigned i = 0; i < ARRAY_SIZE(batch->slots); ++i) {
      struct hk_desc_flush_span *slot = &batch->slots[i];
      if (slot->set == set && slot->end > slot->start &&
          hk_desc_flush_span_near(slot->start, slot->end, s, e)) {
         slot->start = MIN2(slot->start, s);
         slot->end = MAX2(slot->end, e);
         const unsigned other_idx = 1u - i;
         struct hk_desc_flush_span *other = &batch->slots[other_idx];
         if (other->set == set && other->end > other->start &&
             hk_desc_flush_span_near(slot->start, slot->end, other->start,
                                     other->end)) {
            slot->start = MIN2(slot->start, other->start);
            slot->end = MAX2(slot->end, other->end);
            *other = (struct hk_desc_flush_span){0};
         }
         batch->next_evict = (uint8_t)other_idx;
         return;
      }
   }

   for (unsigned i = 0; i < ARRAY_SIZE(batch->slots); ++i) {
      if (batch->slots[i].end <= batch->slots[i].start) {
         batch->slots[i] = (struct hk_desc_flush_span){
            .set = set,
            .start = s,
            .end = e,
         };
         batch->next_evict = (uint8_t)(1u - i);
         return;
      }
   }

   const unsigned victim = batch->next_evict & 1u;
   util_flush_inval_range_no_fence(
      (void *)batch->slots[victim].start,
      batch->slots[victim].end - batch->slots[victim].start);
   batch->flushed = true;
   batch->slots[victim] = (struct hk_desc_flush_span){
      .set = set,
      .start = s,
      .end = e,
   };
   batch->next_evict = (uint8_t)(1u - victim);
}

static inline void
hk_desc_flush_binding_range(struct hk_desc_flush_batch *batch,
                            struct hk_descriptor_set *set, uint32_t binding,
                            uint32_t first_elem, uint32_t count)
{
   if (!batch || !set || !set->cpu_cached || !count || !set->layout ||
       binding >= set->layout->binding_count)
      return;

   const uint32_t stride = set->layout->binding[binding].stride;
   if (!stride)
      return;

   uint32_t available = 0;
   void *dst = desc_ubo_data(set, binding, first_elem, &available);
   if (!dst || !available)
      return;

   const uint64_t span = (uint64_t)count * (uint64_t)stride;
   hk_desc_flush_range(batch, set, dst, (size_t)MIN2((uint64_t)available, span));
}

void
hk_descriptor_set_materialize_zero_concurrent(struct hk_descriptor_set *set)
{
   if (!set)
      return;
   for (;;) {
      uint32_t cur =
         __atomic_load_n(&set->pending_zero_len, __ATOMIC_ACQUIRE);
      if (cur == 0)
         return;
      if (cur == HK_DESC_PENDING_ZERO_IN_PROGRESS) {
         sched_yield();
         continue;
      }
      if (__atomic_compare_exchange_n(&set->pending_zero_len, &cur,
                                      HK_DESC_PENDING_ZERO_IN_PROGRESS, false,
                                      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
         if (set->mapped_ptr) {
            const uint32_t clamped = MIN2(cur, set->size);
            if (clamped > 0) {
               memset(set->mapped_ptr, 0, clamped);
               if (set->cpu_cached)
                  util_flush_inval_range(set->mapped_ptr, clamped);
            }
         }
         __atomic_store_n(&set->pending_zero_len, 0, __ATOMIC_RELEASE);
         return;
      }
   }
}

static inline void
hk_descriptor_set_materialize_zero_exclusive(struct hk_descriptor_set *set)
{
   const uint32_t zlen =
      __atomic_load_n(&set->pending_zero_len, __ATOMIC_RELAXED);
   if (likely(zlen == 0))
      return;
   assert(zlen != HK_DESC_PENDING_ZERO_IN_PROGRESS);
   __atomic_store_n(&set->pending_zero_len, 0, __ATOMIC_RELAXED);
   if (!set->mapped_ptr)
      return;
   const uint32_t clamped = MIN2(zlen, set->size);
   if (clamped == 0)
      return;
   memset(set->mapped_ptr, 0, clamped);
   if (set->cpu_cached) {
      assert(__atomic_load_n(&set->uncleaned_span, __ATOMIC_RELAXED) == 0);
      __atomic_store_n(&set->uncleaned_span,
                       hk_desc_uncleaned_pack(0, clamped), __ATOMIC_RELAXED);
   }
}

static inline void
hk_desc_flush_uncleaned_into_batch(struct hk_desc_flush_batch *batch,
                                   struct hk_descriptor_set *set)
{
   if (!batch || !set || !set->cpu_cached)
      return;
   const uint64_t span =
      __atomic_load_n(&set->uncleaned_span, __ATOMIC_RELAXED);
   if (likely(!span))
      return;
   /* uncleaned_span is only set on non-UAB sets, and dstSet is externally
    * synchronized across vkUpdateDescriptorSets / vkCopyDescriptorSets /
    * vkUpdateDescriptorSetWithTemplate, so a relaxed store suffices here
    * without an atomic RMW barrier on every newly allocated set update. */
   __atomic_store_n(&set->uncleaned_span, 0, __ATOMIC_RELAXED);
   if (!set->mapped_ptr)
      return;
   const uint32_t start = (uint32_t)span;
   const uint32_t end = (uint32_t)(span >> 32);
   if (end > start && end <= set->size) {
      hk_desc_flush_range(batch, set, (uint8_t *)set->mapped_ptr + start,
                          end - start);
   }
}

/* Track deferred allocation-time uncleaned bytes for a set receiving BO
 * writes. When a non-UAB set's uncleaned_span already covers [0, set->size),
 * skip per-binding desc_ubo_data() / hk_desc_flush_range() work and emit one
 * coalesced whole-set dc civac once consecutive writes to this set finish. */
static inline void
hk_desc_flush_bo_write(struct hk_desc_flush_batch *batch,
                       struct hk_descriptor_set **pending_set,
                       bool *pending_full_flush,
                       struct hk_descriptor_set *set, uint32_t binding,
                       uint32_t first_elem, uint32_t count)
{
   if (!batch || !set || !set->cpu_cached)
      return;

   if (*pending_set != set) {
      if (*pending_set != NULL) {
         hk_desc_flush_uncleaned_into_batch(batch, *pending_set);
         *pending_set = NULL;
         *pending_full_flush = false;
      }
      const uint64_t uspan =
         __atomic_load_n(&set->uncleaned_span, __ATOMIC_RELAXED);
      if (uspan) {
         *pending_set = set;
         *pending_full_flush =
            !set->update_after_bind && set->size > 0 &&
            uspan == hk_desc_uncleaned_pack(0, set->size);
      }
   }

   if (!*pending_full_flush)
      hk_desc_flush_binding_range(batch, set, binding, first_elem, count);
}

static inline void
hk_desc_flush_finish(struct hk_desc_flush_batch *batch)
{
   for (unsigned i = 0; i < ARRAY_SIZE(batch->slots); ++i) {
      if (batch->slots[i].end > batch->slots[i].start) {
         util_flush_inval_range_no_fence(
            (void *)batch->slots[i].start,
            batch->slots[i].end - batch->slots[i].start);
         batch->flushed = true;
         batch->slots[i] = (struct hk_desc_flush_span){0};
      }
   }
   if (batch->flushed) {
      hk_desc_note_unfence_flush();
      batch->flushed = false;
   }
}

static ATTRIBUTE_NOINLINE void
hk_copy_descriptor_sets(struct hk_device *dev, uint32_t descriptorCopyCount,
                        const VkCopyDescriptorSet *pDescriptorCopies,
                        struct hk_descriptor_set **last_set,
                        struct hk_desc_flush_batch *flush_batch,
                        bool *active_uab_samp, bool *active_uab_res)
{
   if (descriptorCopyCount == 0 || !pDescriptorCopies)
      return;
   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *copy = &pDescriptorCopies[i];
      VK_FROM_HANDLE(hk_descriptor_set, src, copy->srcSet);
      VK_FROM_HANDLE(hk_descriptor_set, dst, copy->dstSet);
      if (!src || !dst || !src->layout || !dst->layout ||
          copy->srcBinding >= src->layout->binding_count ||
          copy->dstBinding >= dst->layout->binding_count)
         continue;

      const struct hk_descriptor_set_binding_layout *src_binding_layout =
         &src->layout->binding[copy->srcBinding];
      const struct hk_descriptor_set_binding_layout *dst_binding_layout =
         &dst->layout->binding[copy->dstBinding];

      if (hk_descriptor_set_is_uab(dst)) {
         bool uab_samp = false, uab_res = false;
         hk_uab_desc_type_gens(dst_binding_layout->type, &uab_samp, &uab_res);
         hk_uab_desc_type_gens(src_binding_layout->type, &uab_samp, &uab_res);
         if ((uint64_t)copy->dstArrayElement + copy->descriptorCount >
             dst_binding_layout->array_size) {
            uab_samp = true;
            uab_res = true;
         }
         const bool begin_samp = uab_samp && !*active_uab_samp;
         const bool begin_res = uab_res && !*active_uab_res;
         if (begin_samp || begin_res) {
            hk_uab_write_begin(dev, begin_samp, begin_res);
            *active_uab_samp |= begin_samp;
            *active_uab_res |= begin_res;
         }
      }

      const bool dst_overflows =
         (uint64_t)copy->dstArrayElement + copy->descriptorCount >
         dst_binding_layout->array_size;
      const bool src_overflows =
         (uint64_t)copy->srcArrayElement + copy->descriptorCount >
         src_binding_layout->array_size;
      const bool dst_spans_bindings = dst_overflows;
      const bool src_spans_bindings = src_overflows;
      const bool dst_is_vs_img =
         (dst_binding_layout->stage_flags & VK_SHADER_STAGE_VERTEX_BIT) &&
         hk_descriptor_type_is_image(dst_binding_layout->type);
      const bool dst_is_cs_img =
         (dst_binding_layout->stage_flags & VK_SHADER_STAGE_COMPUTE_BIT) &&
         hk_descriptor_type_is_image(dst_binding_layout->type);
      const bool dst_is_storage =
         dst_binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
         dst_binding_layout->type ==
            VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
         dst_binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
      const bool dst_uab_cs_img =
         dst->layout->has_uab_cs_images && (dst_spans_bindings || dst_is_cs_img);
      const bool dst_uab_cs_storage_img =
         dst->layout->has_uab_cs_images &&
         (dst_spans_bindings || (dst_is_cs_img && dst_is_storage));
      const bool dst_uab_vs_img =
         dst->layout->has_uab_vs_images && (dst_spans_bindings || dst_is_vs_img);
      if (dst_uab_cs_img)
         hk_uab_cs_img_write_begin(dst);
      if (dst_uab_cs_storage_img)
         hk_uab_cs_storage_img_write_begin(dst);
      if (dst_uab_vs_img)
         hk_uab_vs_img_write_begin(dst);

      bool updated = false;
      const bool buf_copy =
         dst_binding_layout->stride > 0 &&
         (dst_binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
          dst_binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
          dst_binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT ||
          src_binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
          src_binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
          src_binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT ||
          dst_spans_bindings);
      if (buf_copy)
         hk_desc_buf_write_begin(dst);

      /* Equal strides make the existing per-record copies contiguous. Use
       * memmove when copying within the same set so overlapping ranges do
       * not trigger undefined behaviour.
       */
      if (dst_binding_layout->stride > 0 && src_binding_layout->stride > 0) {
         hk_descriptor_set_materialize_zero_exclusive(dst);
         if (unlikely(__atomic_load_n(&src->pending_zero_len,
                                      __ATOMIC_ACQUIRE) != 0))
            hk_descriptor_set_materialize_zero_concurrent(src);
      }
      if (dst_binding_layout->stride > 0 &&
          dst_binding_layout->stride == src_binding_layout->stride) {
         uint32_t dst_max_size, src_max_size;
         void *dst_map = desc_ubo_data(dst, copy->dstBinding,
                                      copy->dstArrayElement, &dst_max_size);
         const void *src_map = desc_ubo_data(src, copy->srcBinding,
                                            copy->srcArrayElement, &src_max_size);
         const size_t size =
            (size_t)copy->descriptorCount * dst_binding_layout->stride;
         /* A range past the end of either set is not copied. */
         if (copy->descriptorCount > 0 && dst_map && src_map &&
             size <= dst_max_size && size <= src_max_size) {
            if (src == dst)
               memmove(dst_map, src_map, size);
            else if (size == sizeof(struct hk_buffer_address))
               memcpy(dst_map, src_map, sizeof(struct hk_buffer_address));
            else
               memcpy(dst_map, src_map, size);
            hk_desc_flush_range(flush_batch, dst, dst_map, size);
            hk_desc_flush_uncleaned_into_batch(flush_batch, dst);
            hk_desc_flush_range(flush_batch, src, src_map, size);
            updated = true;
         }
      } else if (dst_binding_layout->stride > 0 && src_binding_layout->stride > 0) {
         const uint32_t dst_stride = dst_binding_layout->stride;
         const uint32_t src_stride = src_binding_layout->stride;
         const uint32_t copy_size = MIN2(dst_stride, src_stride);
         uint32_t dst_max_size, src_max_size;
         uint8_t *dst_map = desc_ubo_data(dst, copy->dstBinding,
                                          copy->dstArrayElement, &dst_max_size);
         const uint8_t *src_map = desc_ubo_data(
            src, copy->srcBinding, copy->srcArrayElement, &src_max_size);

         if (copy->descriptorCount > 0 && dst_map && src_map &&
             copy_size <= dst_max_size && copy_size <= src_max_size) {
            /* The last record only needs copy_size bytes, even when the
             * source or destination stride includes padding. */
            uint32_t count = copy->descriptorCount;
            if ((uint64_t)(count - 1) * dst_stride > dst_max_size - copy_size)
               count = 1 + (dst_max_size - copy_size) / dst_stride;
            if ((uint64_t)(count - 1) * src_stride > src_max_size - copy_size)
               count = 1 + (src_max_size - copy_size) / src_stride;

            for (uint32_t j = 0; j < count; j++) {
               memmove(dst_map + (size_t)j * dst_stride,
                       src_map + (size_t)j * src_stride, copy_size);
            }
            if (count > 0) {
               const size_t dst_bytes =
                  (size_t)(count - 1) * dst_stride + copy_size;
               const size_t src_bytes =
                  (size_t)(count - 1) * src_stride + copy_size;
               hk_desc_flush_range(flush_batch, dst, dst_map, dst_bytes);
               hk_desc_flush_uncleaned_into_batch(flush_batch, dst);
               hk_desc_flush_range(flush_batch, src, src_map, src_bytes);
            }
            updated = true;
         }
      }
      if (buf_copy) {
         if (updated) {
            if (unlikely(__atomic_load_n(&src->has_alias_fd, __ATOMIC_ACQUIRE)))
               __atomic_store_n(&dst->has_alias_fd, true, __ATOMIC_RELEASE);
            if (__atomic_load_n(&src->has_unsafe_buf, __ATOMIC_ACQUIRE) ||
                src_spans_bindings ||
                (src_binding_layout->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
                 src_binding_layout->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER))
               __atomic_store_n(&dst->has_unsafe_buf, true, __ATOMIC_RELEASE);
            hk_desc_buf_note_written_end(dst, dst->size);
         }
         hk_desc_buf_write_end(dst);
      }

      if (vk_descriptor_type_is_dynamic(src_binding_layout->type) &&
          vk_descriptor_type_is_dynamic(dst_binding_layout->type)) {
         const uint64_t dst_dyn_start =
            (uint64_t)dst_binding_layout->dynamic_buffer_index +
            copy->dstArrayElement;
         const uint64_t src_dyn_start =
            (uint64_t)src_binding_layout->dynamic_buffer_index +
            copy->srcArrayElement;
         const uint32_t dst_dyn_count = dst->layout->vk.dynamic_descriptor_count;
         const uint32_t src_dyn_count = src->layout->vk.dynamic_descriptor_count;
         if (copy->descriptorCount > 0 && dst_dyn_start < dst_dyn_count &&
             src_dyn_start < src_dyn_count) {
            const uint64_t dst_avail = (uint64_t)dst_dyn_count - dst_dyn_start;
            const uint64_t src_avail = (uint64_t)src_dyn_count - src_dyn_start;
            const uint32_t copy_count =
               (uint32_t)MIN2((uint64_t)copy->descriptorCount,
                              MIN2(dst_avail, src_avail));
            if (copy_count > 0) {
               memmove(&dst->dynamic_buffers[dst_dyn_start],
                       &src->dynamic_buffers[src_dyn_start],
                       (size_t)copy_count * sizeof(dst->dynamic_buffers[0]));
               if (dst->dynamic_buffer_sizes && src->dynamic_buffer_sizes) {
                  memmove(&dst->dynamic_buffer_sizes[dst_dyn_start],
                          &src->dynamic_buffer_sizes[src_dyn_start],
                          (size_t)copy_count *
                             sizeof(dst->dynamic_buffer_sizes[0]));
               } else if (dst->dynamic_buffer_sizes) {
                  for (uint32_t j = 0; j < copy_count; j++) {
                     dst->dynamic_buffer_sizes[dst_dyn_start + j] =
                        dst->dynamic_buffers[dst_dyn_start + j].size;
                  }
               }
               updated = true;
            }
         }
      }

      if (updated) {
         /* Only update or invalidate storage backings when the copy actually
          * wrote descriptors so refused out-of-range copies never clobber live
          * backing provenance. */
         if (dst->storage_backings && copy->descriptorCount > 0 &&
             (uint64_t)copy->dstArrayElement + copy->descriptorCount >
                dst_binding_layout->array_size) {
            hk_invalidate_storage_backings(dst);
         } else if (copy->descriptorCount == 1 &&
                    ordinary_storage_binding(dst, copy->dstBinding) &&
                    !copy->dstArrayElement) {
            struct hk_storage_backing backing = {0};
            if (!copy->srcArrayElement)
               hk_descriptor_set_storage_backing(src, copy->srcBinding,
                                                 &backing);
            dst->storage_backings[copy->dstBinding] = backing;
         }

         if (unlikely(__atomic_load_n(&src->has_alias_fd, __ATOMIC_ACQUIRE))) {
            __atomic_store_n(&dst->has_alias_fd, true, __ATOMIC_RELEASE);
            if (hk_descriptor_set_is_uab(dst)) {
               hk_device_promote_scoped_alias_fd(
                  (struct hk_device *)dst->base.device);
            }
         }

         if (dst_is_vs_img) {
            /* A copied Bloom does not carry per-plane provenance. */
            if (dst->layout->has_uab_vs_images)
               __atomic_store_n(&dst->uab_vs_img_vas.incomplete, true,
                                __ATOMIC_RELEASE);
            if (src->layout->has_uab_vs_images || src_spans_bindings ||
                dst_spans_bindings ||
                !(src_binding_layout->stage_flags & VK_SHADER_STAGE_VERTEX_BIT) ||
                !hk_descriptor_type_is_image(src_binding_layout->type) ||
                __atomic_load_n(&src->vs_img_unsafe, __ATOMIC_RELAXED)) {
               __atomic_store_n(&dst->vs_img_unsafe, true, __ATOMIC_SEQ_CST);
            } else {
               uint64_t b = __atomic_load_n(&src->vs_img_bloom, __ATOMIC_RELAXED);
               if (b)
                  __atomic_fetch_or(&dst->vs_img_bloom, b, __ATOMIC_RELAXED);
               const uint64_t src_state =
                  __atomic_load_n(&src->vs_img_alias_state, __ATOMIC_ACQUIRE);
               if (src_state != HK_VS_IMG_ALIAS_NONE) {
                  hk_descriptor_set_merge_vs_img_alias(&dst->vs_img_alias_state,
                                                       &dst->vs_img_unsafe,
                                                       src_state);
               }
            }
         } else if (dst_spans_bindings && dst->layout->has_uab_vs_images) {
            __atomic_store_n(&dst->uab_vs_img_vas.incomplete, true,
                             __ATOMIC_RELEASE);
            __atomic_store_n(&dst->vs_img_unsafe, true, __ATOMIC_SEQ_CST);
         }
         if (unlikely(__atomic_load_n(&src->has_sparse_residency_writable_buf,
                                      __ATOMIC_ACQUIRE))) {
            __atomic_store_n(&dst->has_sparse_residency_writable_buf, true,
                             __ATOMIC_RELEASE);
         }
         if (unlikely(__atomic_load_n(&src->has_minmax_sampler,
                                      __ATOMIC_ACQUIRE))) {
            hk_descriptor_set_mark_minmax(dst);
         }
         const uint8_t src_border =
            __atomic_load_n(&src->border_sampler_flags, __ATOMIC_ACQUIRE);
         if (unlikely(src_border))
            hk_descriptor_set_mark_border(dst, src_border);
         if ((dst_binding_layout->stage_flags & VK_SHADER_STAGE_ALL_GRAPHICS) &&
             hk_descriptor_type_is_image(dst_binding_layout->type)) {
            const bool copy_bad =
               src->layout->has_uab_gfx_images || src_spans_bindings ||
               dst_spans_bindings ||
               !(src_binding_layout->stage_flags &
                 VK_SHADER_STAGE_ALL_GRAPHICS);
            if (copy_bad ||
                __atomic_load_n(&src->gfx_img_unsafe, __ATOMIC_RELAXED)) {
               __atomic_store_n(&dst->gfx_img_unsafe, true, __ATOMIC_RELAXED);
            } else {
               uint64_t b = __atomic_load_n(&src->gfx_img_bloom, __ATOMIC_RELAXED);
               if (b)
                  __atomic_fetch_or(&dst->gfx_img_bloom, b, __ATOMIC_RELAXED);
            }
            if (copy_bad ||
                __atomic_load_n(&src->gfx_img_alias_unsafe, __ATOMIC_RELAXED)) {
               __atomic_store_n(&dst->gfx_img_alias_unsafe, true,
                                __ATOMIC_RELAXED);
            } else {
               uint64_t b = __atomic_load_n(&src->gfx_img_bloom, __ATOMIC_RELAXED);
               if (b)
                  __atomic_fetch_or(&dst->gfx_img_bloom, b, __ATOMIC_RELAXED);
               uint64_t ab =
                  __atomic_load_n(&src->gfx_img_alias_bloom, __ATOMIC_RELAXED);
               if (ab)
                  __atomic_fetch_or(&dst->gfx_img_alias_bloom, ab,
                                    __ATOMIC_RELAXED);
               const uint64_t src_state =
                  __atomic_load_n(&src->gfx_img_alias_state, __ATOMIC_ACQUIRE);
               if (src_state != HK_VS_IMG_ALIAS_NONE) {
                  hk_descriptor_set_merge_vs_img_alias(
                     &dst->gfx_img_alias_state, &dst->gfx_img_alias_unsafe,
                     src_state);
               }
            }
            if (copy_bad ||
                __atomic_load_n(&src->gfx_img_view_unsafe, __ATOMIC_RELAXED)) {
               __atomic_store_n(&dst->gfx_img_view_unsafe, true, __ATOMIC_RELAXED);
            } else {
               uint64_t vb = __atomic_load_n(&src->gfx_img_view_bloom, __ATOMIC_RELAXED);
               if (vb)
                  __atomic_fetch_or(&dst->gfx_img_view_bloom, vb, __ATOMIC_RELAXED);
               uint8_t sn = __atomic_load_n(&src->gfx_att_img_count, __ATOMIC_ACQUIRE);
               if (sn > ARRAY_SIZE(src->gfx_att_imgs)) {
                  __atomic_store_n(&dst->gfx_att_img_count,
                                   ARRAY_SIZE(dst->gfx_att_imgs) + 1,
                                   __ATOMIC_RELAXED);
               } else if (sn > 0) {
                  hk_descriptor_set_note_gfx_att_imgs(dst, src->gfx_att_imgs,
                                                      sn);
               }
            }
         }
         if (dst_is_cs_img) {
            const bool cs_copy_bad =
               src->layout->has_uab_cs_images || src_spans_bindings ||
               dst_spans_bindings ||
               !(src_binding_layout->stage_flags & VK_SHADER_STAGE_COMPUTE_BIT);
            if (cs_copy_bad ||
                __atomic_load_n(&src->cs_img_unsafe, __ATOMIC_RELAXED)) {
               __atomic_store_n(&dst->cs_img_unsafe, true, __ATOMIC_RELAXED);
            } else {
               uint64_t cb = __atomic_load_n(&src->cs_img_bloom, __ATOMIC_RELAXED);
               if (cb)
                  __atomic_fetch_or(&dst->cs_img_bloom, cb, __ATOMIC_RELAXED);
               const uint64_t cs_state =
                  __atomic_load_n(&src->cs_img_alias_state, __ATOMIC_ACQUIRE);
               if (cs_state != HK_VS_IMG_ALIAS_NONE) {
                  hk_descriptor_set_merge_vs_img_alias(&dst->cs_img_alias_state,
                                                       &dst->cs_img_unsafe,
                                                       cs_state);
               }
            }
            if (dst_is_storage) {
               const bool src_is_storage =
                  src_binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                  src_binding_layout->type ==
                     VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
                  src_binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
               if (cs_copy_bad || !src_is_storage ||
                   __atomic_load_n(&src->cs_storage_img_unsafe,
                                   __ATOMIC_RELAXED)) {
                  __atomic_store_n(&dst->cs_storage_img_unsafe, true,
                                   __ATOMIC_RELAXED);
               } else {
                  uint64_t sb = __atomic_load_n(&src->cs_storage_img_bloom,
                                                __ATOMIC_RELAXED);
                  if (sb)
                     __atomic_fetch_or(&dst->cs_storage_img_bloom, sb,
                                       __ATOMIC_RELAXED);
                  const uint64_t s_state = __atomic_load_n(
                     &src->cs_storage_img_alias_state, __ATOMIC_ACQUIRE);
                  if (s_state != HK_VS_IMG_ALIAS_NONE) {
                     hk_descriptor_set_merge_vs_img_alias(
                        &dst->cs_storage_img_alias_state,
                        &dst->cs_storage_img_unsafe, s_state);
                  }
               }
            }
         }

         if (dst_uab_cs_storage_img) {
            __atomic_store_n(&dst->uab_cs_storage_img_vas.incomplete, true,
                             __ATOMIC_RELEASE);
            const bool uab_src_is_storage =
               src_binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
               src_binding_layout->type ==
                  VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
               src_binding_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
            bool uab_copy_ok =
               !src_spans_bindings && !dst_spans_bindings && dst_is_cs_img &&
               dst_is_storage && uab_src_is_storage &&
               (src_binding_layout->stage_flags &
                VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
               !__atomic_load_n(&src->has_alias_fd, __ATOMIC_ACQUIRE);
            uint64_t uab_sb = 0;
            if (uab_copy_ok) {
               if (src == dst) {
                  if (__atomic_load_n(&src->uab_cs_storage_img_writers,
                                      __ATOMIC_SEQ_CST) != 1u ||
                      __atomic_load_n(&src->uab_cs_storage_img_unsafe,
                                      __ATOMIC_SEQ_CST))
                     uab_copy_ok = false;
               } else if (src->layout->has_uab_cs_images) {
                  const uint32_t g1 = __atomic_load_n(
                     &src->uab_cs_storage_img_gen, __ATOMIC_SEQ_CST);
                  const uint32_t w1 = __atomic_load_n(
                     &src->uab_cs_storage_img_writers, __ATOMIC_SEQ_CST);
                  const bool src_unsafe =
                     __atomic_load_n(&src->uab_cs_storage_img_unsafe,
                                     __ATOMIC_SEQ_CST) ||
                     __atomic_load_n(&src->has_alias_fd, __ATOMIC_SEQ_CST);
                  uab_sb = __atomic_load_n(&src->uab_cs_storage_img_bloom,
                                           __ATOMIC_SEQ_CST);
                  const uint32_t w2 = __atomic_load_n(
                     &src->uab_cs_storage_img_writers, __ATOMIC_SEQ_CST);
                  const uint32_t g2 = __atomic_load_n(
                     &src->uab_cs_storage_img_gen, __ATOMIC_SEQ_CST);
                  if (w1 != 0 || w2 != 0 || g1 != g2 || src_unsafe)
                     uab_copy_ok = false;
               } else {
                  if (__atomic_load_n(&src->cs_storage_img_unsafe,
                                      __ATOMIC_SEQ_CST) ||
                      __atomic_load_n(&src->cs_storage_img_alias_state,
                                      __ATOMIC_SEQ_CST) !=
                         HK_VS_IMG_ALIAS_NONE ||
                      __atomic_load_n(&src->has_alias_fd, __ATOMIC_SEQ_CST))
                     uab_copy_ok = false;
                  else
                     uab_sb = __atomic_load_n(&src->cs_storage_img_bloom,
                                              __ATOMIC_SEQ_CST);
               }
            }
            if (!uab_copy_ok) {
               __atomic_store_n(&dst->uab_cs_storage_img_unsafe, true,
                                __ATOMIC_SEQ_CST);
            } else if (uab_sb) {
               __atomic_fetch_or(&dst->uab_cs_storage_img_bloom, uab_sb,
                                 __ATOMIC_SEQ_CST);
            }
         }

         if (unlikely(dst_spans_bindings)) {
            __atomic_store_n(&dst->vs_img_unsafe, true, __ATOMIC_RELEASE);
            __atomic_store_n(&dst->gfx_img_unsafe, true, __ATOMIC_RELAXED);
            __atomic_store_n(&dst->gfx_img_alias_unsafe, true,
                             __ATOMIC_RELAXED);
            __atomic_store_n(&dst->gfx_img_view_unsafe, true,
                             __ATOMIC_RELAXED);
            __atomic_store_n(&dst->cs_img_unsafe, true, __ATOMIC_RELAXED);
            __atomic_store_n(&dst->cs_storage_img_unsafe, true,
                             __ATOMIC_RELAXED);
         }

         if (dst_uab_cs_img) {
            if (src != dst || dst_spans_bindings || src_spans_bindings)
               __atomic_store_n(&dst->uab_cs_img_vas.incomplete, true,
                                __ATOMIC_RELEASE);
            const bool copy_bad =
               dst_overflows || src_overflows ||
               !(src_binding_layout->stage_flags & VK_SHADER_STAGE_COMPUTE_BIT) ||
               !hk_descriptor_type_is_image(src_binding_layout->type);
            if (copy_bad) {
               __atomic_store_n(&dst->uab_cs_img_unsafe, true,
                                __ATOMIC_SEQ_CST);
            } else if (src == dst) {
               /* Self-copy within compute-image bindings of the same set adds
                * no new images beyond its existing monotonic bloom. */
            } else if (src->layout->has_uab_cs_images) {
               const uint64_t g1 =
                  __atomic_load_n(&src->uab_cs_img_gen, __ATOMIC_SEQ_CST);
               const uint32_t w1 =
                  __atomic_load_n(&src->uab_cs_img_writers, __ATOMIC_SEQ_CST);
               const bool src_unsafe =
                  __atomic_load_n(&src->uab_cs_img_unsafe, __ATOMIC_SEQ_CST) ||
                  __atomic_load_n(&src->has_alias_fd, __ATOMIC_SEQ_CST);
               const uint64_t sb =
                  __atomic_load_n(&src->uab_cs_img_bloom, __ATOMIC_SEQ_CST);
               const uint32_t w2 =
                  __atomic_load_n(&src->uab_cs_img_writers, __ATOMIC_SEQ_CST);
               const uint64_t g2 =
                  __atomic_load_n(&src->uab_cs_img_gen, __ATOMIC_SEQ_CST);
               if (w1 != 0 || w2 != 0 || g1 != g2 || src_unsafe) {
                  __atomic_store_n(&dst->uab_cs_img_unsafe, true,
                                   __ATOMIC_SEQ_CST);
               } else if (sb) {
                  __atomic_fetch_or(&dst->uab_cs_img_bloom, sb,
                                    __ATOMIC_SEQ_CST);
               }
            } else {
               if (__atomic_load_n(&src->cs_img_unsafe, __ATOMIC_SEQ_CST) ||
                   __atomic_load_n(&src->cs_img_alias_state, __ATOMIC_SEQ_CST) !=
                      HK_VS_IMG_ALIAS_NONE ||
                   __atomic_load_n(&src->cs_storage_img_alias_state,
                                   __ATOMIC_SEQ_CST) != HK_VS_IMG_ALIAS_NONE ||
                   __atomic_load_n(&src->has_alias_fd, __ATOMIC_SEQ_CST)) {
                  __atomic_store_n(&dst->uab_cs_img_unsafe, true,
                                   __ATOMIC_SEQ_CST);
               } else {
                  const uint64_t sb =
                     __atomic_load_n(&src->cs_img_bloom, __ATOMIC_SEQ_CST);
                  if (sb)
                     __atomic_fetch_or(&dst->uab_cs_img_bloom, sb,
                                       __ATOMIC_SEQ_CST);
               }
            }
         }

         hk_desc_update_seq_mark(last_set, dst);
      }
      if (dst_uab_vs_img)
         hk_uab_vs_img_write_end(dst);
      if (dst_uab_cs_storage_img)
         hk_uab_cs_storage_img_write_end(dst);
      if (dst_uab_cs_img)
         hk_uab_cs_img_write_end(dst);
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_UpdateDescriptorSets(VkDevice device, uint32_t descriptorWriteCount,
                        const VkWriteDescriptorSet *pDescriptorWrites,
                        uint32_t descriptorCopyCount,
                        const VkCopyDescriptorSet *pDescriptorCopies)
{
   VK_FROM_HANDLE(hk_device, dev, device);

   if (!pDescriptorWrites)
      descriptorWriteCount = 0;
   if (!pDescriptorCopies)
      descriptorCopyCount = 0;

   struct hk_descriptor_set *last_set = NULL;
   struct hk_descriptor_set *pending_uncleaned_set = NULL;
   bool pending_full_flush = false;
   struct hk_desc_flush_batch flush_batch = {0};
   bool active_uab_samp = false, active_uab_res = false;

   for (uint32_t w = 0; w < descriptorWriteCount; w++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[w];
      VK_FROM_HANDLE(hk_descriptor_set, set, write->dstSet);

      if (write->descriptorCount == 0 || !set || !set->layout ||
          write->dstBinding >= set->layout->binding_count)
         continue;

      if (unlikely(!vk_descriptor_type_is_dynamic(write->descriptorType) &&
                   __atomic_load_n(&set->pending_zero_len, __ATOMIC_RELAXED) !=
                      0))
         hk_descriptor_set_materialize_zero_exclusive(set);

      if (set->storage_backings &&
          write->descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
          write->descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
          ((uint64_t)write->dstArrayElement + write->descriptorCount >
              set->layout->binding[write->dstBinding].array_size ||
           ordinary_storage_binding(set, write->dstBinding))) {
         hk_invalidate_storage_backings(set);
      }

      if (hk_descriptor_set_is_uab(set)) {
         bool uab_samp = false, uab_res = false;
         const struct hk_descriptor_set_binding_layout *b =
            &set->layout->binding[write->dstBinding];
         hk_uab_desc_type_gens(write->descriptorType, &uab_samp, &uab_res);
         hk_uab_desc_type_gens(b->type, &uab_samp, &uab_res);
         if ((uint64_t)write->dstArrayElement + write->descriptorCount >
             b->array_size) {
            uab_samp = true;
            uab_res = true;
            if (set->layout->has_uab_cs_images) {
               hk_uab_cs_img_mark_unsafe(set);
               hk_uab_cs_storage_img_mark_unsafe(set);
            }
            if (set->layout->has_uab_vs_images)
               hk_uab_vs_img_mark_unsafe(set);
         }
         const bool begin_samp = uab_samp && !active_uab_samp;
         const bool begin_res = uab_res && !active_uab_res;
         if (begin_samp || begin_res) {
            hk_uab_write_begin(dev, begin_samp, begin_res);
            active_uab_samp |= begin_samp;
            active_uab_res |= begin_res;
         }
      }

      bool did_write = true;
      uint32_t flush_count = write->descriptorCount;
      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         if (likely(write->descriptorCount == 1 && write->pImageInfo != NULL) &&
             likely(write_sampled_image_view_desc_single_fast(
                set, write->pImageInfo, write->dstBinding,
                write->dstArrayElement, write->descriptorType)))
            break;
         write_sampled_image_view_desc_array(
            set, write->pImageInfo, sizeof(*write->pImageInfo),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            write->descriptorType);
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         write_storage_image_view_desc_array(
            set, write->pImageInfo, sizeof(*write->pImageInfo),
            write->dstBinding, write->dstArrayElement, write->descriptorCount);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         write_buffer_view_desc_array(
            set, write->pTexelBufferView, sizeof(*write->pTexelBufferView),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            write->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         if (!write->pBufferInfo) {
            did_write = false;
            break;
         }
         if (likely(write->descriptorCount == 1)) {
            write_buffer_desc(set, write->pBufferInfo, write->dstBinding,
                              write->dstArrayElement,
                              write->descriptorType ==
                                 VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
         } else {
            write_buffer_desc_array(
               set, write->pBufferInfo, sizeof(*write->pBufferInfo),
               write->dstBinding, write->dstArrayElement, write->descriptorCount,
               write->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         if (!write->pBufferInfo) {
            did_write = false;
            break;
         }
         write_dynamic_buffer_desc_array(
            set, write->pBufferInfo, sizeof(*write->pBufferInfo),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            write->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
         flush_count = 0;
         break;

      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
         const VkWriteDescriptorSetAccelerationStructureKHR *write_accel =
            vk_find_struct_const(write->pNext,
                                 WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
         if (!write_accel || !write_accel->pAccelerationStructures) {
            did_write = false;
            break;
         }
         const uint32_t as_count =
            MIN2(write->descriptorCount,
                 write_accel->accelerationStructureCount);
         write_accel_struct_desc_array(
            set, write_accel->pAccelerationStructures,
            sizeof(*write_accel->pAccelerationStructures), write->dstBinding,
            write->dstArrayElement, as_count);
         flush_count = as_count;
         break;
      }

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
         const VkWriteDescriptorSetInlineUniformBlock *write_inline =
            vk_find_struct_const(write->pNext,
                                 WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
         if (!write_inline || !write_inline->pData) {
            did_write = false;
            break;
         }
         write_inline_uniform_data(set, write_inline, write->dstBinding,
                                   write->dstArrayElement,
                                   write->descriptorCount);
         flush_count =
            set->layout->binding[write->dstBinding].stride == 1
               ? MIN2(write->descriptorCount, write_inline->dataSize)
               : 0;
         break;
      }

      default:
         did_write = false;
         break;
      }

      if (did_write) {
         if (likely(flush_count > 0)) {
            hk_desc_flush_bo_write(&flush_batch, &pending_uncleaned_set,
                                   &pending_full_flush, set, write->dstBinding,
                                   write->dstArrayElement, flush_count);
         }
         hk_desc_update_seq_mark(&last_set, set);
      }
   }

   if (pending_uncleaned_set != NULL) {
      hk_desc_flush_uncleaned_into_batch(&flush_batch, pending_uncleaned_set);
      pending_uncleaned_set = NULL;
      pending_full_flush = false;
   }

   if (unlikely(descriptorCopyCount)) {
      struct hk_descriptor_set *copy_last_set = last_set;
      hk_copy_descriptor_sets(dev, descriptorCopyCount, pDescriptorCopies,
                              &copy_last_set, &flush_batch, &active_uab_samp,
                              &active_uab_res);
      last_set = copy_last_set;
   }

   if (active_uab_samp || active_uab_res)
      hk_uab_write_end(dev, active_uab_samp, active_uab_res);

   hk_desc_flush_finish(&flush_batch);

   if (likely(last_set != NULL))
      p_atomic_inc(&last_set->update_seq);
}

/* Points a push descriptor set at layout for an update, and returns false,
 * leaving it empty, if the layout does not fit the storage. Every push layout
 * within the limits does (HK_PUSH_DESCRIPTOR_SET_SIZE): this keeps one that
 * does not from being written, saved or uploaded past it, and says so.
 */
struct hk_push_update_coverage {
   bool vs_images;
   bool gfx_images;
   bool cs_images;
   bool samplers;
};

static inline bool
hk_push_binding_is_img_or_texel(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      return true;
   default:
      return false;
   }
}

static inline bool
hk_push_binding_is_sampler(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_SAMPLER ||
          type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
          type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
}

static inline bool
hk_push_type_writes_mutable(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      return true;
   default:
      return false;
   }
}

static inline uint32_t
hk_push_write_effective_count(const VkWriteDescriptorSet *write,
                              VkDescriptorType binding_type)
{
   if (write->descriptorCount == 0)
      return 0;
   if (binding_type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
      if (!hk_push_type_writes_mutable(write->descriptorType))
         return 0;
   } else if (write->descriptorType != binding_type) {
      return 0;
   }

   switch (write->descriptorType) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return write->pImageInfo ? write->descriptorCount : 0;

   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      return write->pTexelBufferView ? write->descriptorCount : 0;

   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      return write->pBufferInfo ? write->descriptorCount : 0;

   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
      const VkWriteDescriptorSetAccelerationStructureKHR *write_accel =
         vk_find_struct_const(write->pNext,
                              WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
      if (!write_accel || !write_accel->pAccelerationStructures)
         return 0;
      return MIN2(write->descriptorCount,
                  write_accel->accelerationStructureCount);
   }

   default:
      return 0;
   }
}

static inline bool
hk_push_binding_needs_sampler_coverage(
   const struct hk_descriptor_set_binding_layout *bl)
{
   if (!hk_push_binding_is_sampler(bl->type))
      return false;
   if (!bl->immutable_samplers)
      return true;
   /* For COMBINED_IMAGE_SAMPLER with an immutable deferred_rgba4_border
    * sampler, layout->immutable_border_sampler_flags intentionally leaves
    * border flags at 0 and HK_BORDER_SAMPLER_CUSTOM is only set at descriptor
    * write time when an RGBA4 image view is bound. Require coverage so a
    * partial push update to another binding cannot clear that bit. */
   if (bl->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      return false;
   for (uint32_t i = 0; i < bl->array_size; ++i) {
      const struct hk_sampler *s = bl->immutable_samplers[i];
      if (s && s->has_border && s->deferred_rgba4_border)
         return true;
   }
   return false;
}

static struct hk_push_update_coverage
hk_push_needed_coverage(const struct hk_push_descriptor_set *push_set,
                        const struct hk_descriptor_set_layout *layout,
                        bool *hash_changed_out)
{
   if (!push_set || !layout) {
      *hash_changed_out = false;
      return (struct hk_push_update_coverage){0};
   }

   const bool hash_changed =
      memcmp(push_set->layout_hash, layout->vk.blake3,
             sizeof(push_set->layout_hash)) != 0 ||
      push_set->immutable_samplers_hash != layout->immutable_samplers_hash;
   *hash_changed_out = hash_changed;
   if (hash_changed)
      return (struct hk_push_update_coverage){0};

   return (struct hk_push_update_coverage){
      .vs_images = push_set->vs_img_bloom != 0 ||
                   push_set->vs_img_alias_state != HK_VS_IMG_ALIAS_NONE ||
                   push_set->vs_img_unsafe,
      .gfx_images = push_set->gfx_img_bloom != 0 ||
                    push_set->gfx_img_alias_bloom != 0 ||
                    push_set->gfx_img_alias_state != HK_VS_IMG_ALIAS_NONE ||
                    push_set->gfx_img_view_bloom != 0 ||
                    push_set->gfx_att_img_count != 0 ||
                    push_set->gfx_img_unsafe ||
                    push_set->gfx_img_alias_unsafe ||
                    push_set->gfx_img_view_unsafe,
      .cs_images = push_set->cs_img_bloom != 0 ||
                   push_set->cs_storage_img_bloom != 0 ||
                   push_set->cs_img_alias_state != HK_VS_IMG_ALIAS_NONE ||
                   push_set->cs_storage_img_alias_state != HK_VS_IMG_ALIAS_NONE ||
                   push_set->cs_img_unsafe ||
                   push_set->cs_storage_img_unsafe,
      .samplers = (push_set->has_minmax_sampler &&
                   !layout->has_minmax_immutable_sampler) ||
                  (push_set->border_sampler_flags &
                   ~layout->immutable_border_sampler_flags) != 0,
   };
}

static struct hk_push_update_coverage
hk_push_writes_coverage(const struct hk_descriptor_set_layout *layout,
                        struct hk_push_update_coverage want,
                        uint32_t write_count,
                        const VkWriteDescriptorSet *writes)
{
   if (!layout || (!want.vs_images && !want.gfx_images && !want.cs_images &&
                   !want.samplers))
      return (struct hk_push_update_coverage){0};
   if (!writes)
      write_count = 0;

   struct hk_push_update_coverage cov = want;
   for (uint32_t b = 0; b < layout->binding_count; ++b) {
      const struct hk_descriptor_set_binding_layout *bl = &layout->binding[b];
      if (bl->array_size == 0)
         continue;
      if (cov.cs_images && bl->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          (bl->stage_flags & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
          !layout->has_uab_cs_images)
         cov.cs_images = false;
      const bool is_img = (cov.vs_images || cov.gfx_images || cov.cs_images) &&
                          hk_push_binding_is_img_or_texel(bl->type);
      const bool need_vs = cov.vs_images && is_img &&
                           (bl->stage_flags & VK_SHADER_STAGE_VERTEX_BIT) != 0 &&
                           !layout->has_uab_vs_images;
      const bool need_gfx =
         cov.gfx_images && is_img &&
         (bl->stage_flags & VK_SHADER_STAGE_ALL_GRAPHICS) != 0 &&
         !layout->has_uab_gfx_images;
      const bool need_cs = cov.cs_images && is_img &&
                           (bl->stage_flags & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                           !layout->has_uab_cs_images;
      const bool need_samp =
         cov.samplers && hk_push_binding_needs_sampler_coverage(bl);
      if (!need_vs && !need_gfx && !need_cs && !need_samp)
         continue;

      bool covered = false;
      uint64_t mask = 0;
      for (uint32_t w = 0; w < write_count; ++w) {
         const VkWriteDescriptorSet *write = &writes[w];
         if (write->dstBinding != b ||
             write->dstArrayElement >= bl->array_size)
            continue;
         const uint32_t eff_count =
            hk_push_write_effective_count(write, bl->type);
         if (eff_count == 0)
            continue;
         if (bl->array_size > 64) {
            if (write->dstArrayElement == 0 &&
                eff_count >= bl->array_size) {
               covered = true;
               break;
            }
            continue;
         }
         const uint32_t take =
            MIN2(eff_count, bl->array_size - write->dstArrayElement);
         mask |= BITFIELD64_MASK(take) << write->dstArrayElement;
      }
      if (bl->array_size <= 64)
         covered = (mask == BITFIELD64_MASK(bl->array_size));

      if (!covered) {
         if (need_vs)
            cov.vs_images = false;
         if (need_gfx)
            cov.gfx_images = false;
         if (need_cs)
            cov.cs_images = false;
         if (need_samp)
            cov.samplers = false;
         if (!cov.vs_images && !cov.gfx_images && !cov.cs_images &&
             !cov.samplers)
            break;
      }
   }
   return cov;
}

static struct hk_push_update_coverage
hk_push_template_coverage(const struct hk_descriptor_set_layout *layout,
                          struct hk_push_update_coverage want,
                          const struct vk_descriptor_update_template *template,
                          const void *data)
{
   if (!layout || !template || !data ||
       (!want.vs_images && !want.gfx_images && !want.cs_images &&
        !want.samplers))
      return (struct hk_push_update_coverage){0};

   struct hk_push_update_coverage cov = want;
   for (uint32_t b = 0; b < layout->binding_count; ++b) {
      const struct hk_descriptor_set_binding_layout *bl = &layout->binding[b];
      if (bl->array_size == 0)
         continue;
      if (cov.cs_images && bl->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          (bl->stage_flags & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
          !layout->has_uab_cs_images)
         cov.cs_images = false;
      const bool is_img = (cov.vs_images || cov.gfx_images || cov.cs_images) &&
                          hk_push_binding_is_img_or_texel(bl->type);
      const bool need_vs = cov.vs_images && is_img &&
                           (bl->stage_flags & VK_SHADER_STAGE_VERTEX_BIT) != 0 &&
                           !layout->has_uab_vs_images;
      const bool need_gfx =
         cov.gfx_images && is_img &&
         (bl->stage_flags & VK_SHADER_STAGE_ALL_GRAPHICS) != 0 &&
         !layout->has_uab_gfx_images;
      const bool need_cs = cov.cs_images && is_img &&
                           (bl->stage_flags & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                           !layout->has_uab_cs_images;
      const bool need_samp =
         cov.samplers && hk_push_binding_needs_sampler_coverage(bl);
      if (!need_vs && !need_gfx && !need_cs && !need_samp)
         continue;

      bool covered = false;
      uint64_t mask = 0;
      for (uint32_t i = 0; i < template->entry_count; ++i) {
         const struct vk_descriptor_template_entry *entry =
            &template->entries[i];
         if (entry->binding != b || entry->array_count == 0 ||
             entry->array_element >= bl->array_size)
            continue;
         if (bl->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
            if (!hk_push_type_writes_mutable(entry->type))
               continue;
         } else if (entry->type != bl->type) {
            continue;
         }
         if (bl->array_size > 64) {
            if (entry->array_element == 0 &&
                entry->array_count >= bl->array_size) {
               covered = true;
               break;
            }
            continue;
         }
         const uint32_t take =
            MIN2(entry->array_count, bl->array_size - entry->array_element);
         mask |= BITFIELD64_MASK(take) << entry->array_element;
      }
      if (bl->array_size <= 64)
         covered = (mask == BITFIELD64_MASK(bl->array_size));

      if (!covered) {
         if (need_vs)
            cov.vs_images = false;
         if (need_gfx)
            cov.gfx_images = false;
         if (need_cs)
            cov.cs_images = false;
         if (need_samp)
            cov.samplers = false;
         if (!cov.vs_images && !cov.gfx_images && !cov.cs_images &&
             !cov.samplers)
            break;
      }
   }
   return cov;
}

static bool
hk_push_descriptor_set_begin(struct hk_push_descriptor_set *push_set,
                             struct hk_descriptor_set_layout *layout,
                             struct hk_descriptor_set *set,
                             bool hash_changed,
                             struct hk_push_update_coverage cov)
{
   if (!push_set || !layout || !set)
      return false;

   if (hash_changed || cov.vs_images) {
      push_set->vs_img_bloom = 0;
      push_set->vs_img_alias_state = HK_VS_IMG_ALIAS_NONE;
      push_set->vs_img_unsafe = false;
   }
   if (hash_changed || cov.gfx_images) {
      push_set->gfx_img_bloom = 0;
      push_set->gfx_img_alias_bloom = 0;
      push_set->gfx_img_alias_state = HK_VS_IMG_ALIAS_NONE;
      push_set->gfx_img_view_bloom = 0;
      push_set->gfx_att_img_count = 0;
      push_set->gfx_img_unsafe = false;
      push_set->gfx_img_alias_unsafe = false;
      push_set->gfx_img_view_unsafe = false;
   }
   if (hash_changed || cov.cs_images) {
      push_set->cs_img_bloom = 0;
      push_set->cs_storage_img_bloom = 0;
      push_set->cs_img_alias_state = HK_VS_IMG_ALIAS_NONE;
      push_set->cs_storage_img_alias_state = HK_VS_IMG_ALIAS_NONE;
      push_set->cs_img_unsafe = false;
      push_set->cs_storage_img_unsafe = false;
   }
   if (hash_changed || cov.samplers) {
      push_set->has_minmax_sampler = false;
      push_set->border_sampler_flags = 0;
   }
   if (hash_changed) {
      push_set->has_alias_fd = false;
      push_set->has_sparse_residency_writable_buf = false;
      memcpy(push_set->layout_hash, layout->vk.blake3,
             sizeof(push_set->layout_hash));
      push_set->immutable_samplers_hash = layout->immutable_samplers_hash;
      push_set->data_dirty = true;
   }
   if (unlikely(layout->has_minmax_immutable_sampler))
      push_set->has_minmax_sampler = true;
   if (unlikely(layout->immutable_border_sampler_flags))
      push_set->border_sampler_flags |= layout->immutable_border_sampler_flags;
   if (push_set->layout_flags != layout->vk.flags) {
      push_set->layout_flags = layout->vk.flags;
      push_set->data_dirty = true;
   }
   if (layout->non_variable_descriptor_buffer_size > sizeof(push_set->data)) {
      mesa_loge("push descriptor layout of %u bytes refused: the push set "
                "holds %zu",
                layout->non_variable_descriptor_buffer_size,
                sizeof(push_set->data));
      memset(push_set->layout_hash, 0, sizeof(push_set->layout_hash));
      push_set->immutable_samplers_hash = 0;
      push_set->size = 0;
      hk_push_descriptor_set_reset_upload(push_set);
      return false;
   }

   if (push_set->size != layout->non_variable_descriptor_buffer_size) {
      push_set->size = layout->non_variable_descriptor_buffer_size;
      push_set->data_dirty = true;
   }
   if (push_set->size > push_set->dirty_size)
      push_set->dirty_size = push_set->size;
   *set = (struct hk_descriptor_set){
      .layout = layout,
      .size = sizeof(push_set->data),
      .mapped_ptr = push_set->data,
      .vs_img_bloom = push_set->vs_img_bloom,
      .gfx_img_bloom = push_set->gfx_img_bloom,
      .gfx_img_alias_bloom = push_set->gfx_img_alias_bloom,
      .gfx_img_view_bloom = push_set->gfx_img_view_bloom,
      .cs_img_bloom = push_set->cs_img_bloom,
      .cs_storage_img_bloom = push_set->cs_storage_img_bloom,
      .gfx_att_img_count = push_set->gfx_att_img_count,
      .vs_img_alias_state = push_set->vs_img_alias_state,
      .gfx_img_alias_state = push_set->gfx_img_alias_state,
      .cs_img_alias_state = push_set->cs_img_alias_state,
      .cs_storage_img_alias_state = push_set->cs_storage_img_alias_state,
      .vs_img_unsafe = push_set->vs_img_unsafe,
      .gfx_img_unsafe = push_set->gfx_img_unsafe,
      .gfx_img_alias_unsafe = push_set->gfx_img_alias_unsafe,
      .gfx_img_view_unsafe = push_set->gfx_img_view_unsafe,
      .cs_img_unsafe = push_set->cs_img_unsafe,
      .cs_storage_img_unsafe = push_set->cs_storage_img_unsafe,
      .has_alias_fd = push_set->has_alias_fd,
      .has_sparse_residency_writable_buf =
         push_set->has_sparse_residency_writable_buf,
      .has_minmax_sampler = push_set->has_minmax_sampler,
      .border_sampler_flags = push_set->border_sampler_flags,
   };
   if (push_set->gfx_att_img_count <= ARRAY_SIZE(push_set->gfx_att_imgs)) {
      memcpy(set->gfx_att_imgs, push_set->gfx_att_imgs,
             push_set->gfx_att_img_count * sizeof(push_set->gfx_att_imgs[0]));
   }
   if (hash_changed) {
      if (push_set->size > 0)
         memset(push_set->data, 0, push_set->size);
      if (layout->has_immutable_samplers) {
         for (uint32_t b = 0; b < layout->binding_count; b++) {
            const struct hk_descriptor_set_binding_layout *binding =
               &layout->binding[b];
            if ((binding->type != VK_DESCRIPTOR_TYPE_SAMPLER &&
                 binding->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) ||
                binding->immutable_samplers == NULL ||
                (binding->flags &
                 VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))
               continue;

            write_sampled_image_view_desc_array(
               set, NULL, 0, b, 0, binding->array_size, binding->type);
         }
      }
   }
   return true;
}

static inline bool
hk_push_write_span(const struct hk_descriptor_set_layout *layout,
                   uint32_t binding_idx, uint32_t elem, uint32_t count,
                   VkDescriptorType type, uint32_t *off_out, uint32_t *len_out)
{
   if (binding_idx >= layout->binding_count)
      return false;
   const struct hk_descriptor_set_binding_layout *bl =
      &layout->binding[binding_idx];
   if (bl->type != type && bl->type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
      return false;
   uint64_t off, len;
   if (type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      off = (uint64_t)bl->offset + elem;
      len = count;
   } else {
      off = (uint64_t)bl->offset + (uint64_t)elem * bl->stride;
      len = (uint64_t)count * bl->stride;
   }
   if (off > HK_PUSH_DESCRIPTOR_SET_SIZE ||
       len > HK_PUSH_DESCRIPTOR_SET_SIZE - off)
      return false;
   *off_out = (uint32_t)off;
   *len_out = (uint32_t)len;
   return true;
}

static inline void
hk_push_descriptor_set_commit(struct hk_push_descriptor_set *push_set,
                              const struct hk_descriptor_set *set)
{
   push_set->vs_img_bloom |= set->vs_img_bloom;
   push_set->gfx_img_bloom |= set->gfx_img_bloom;
   push_set->gfx_img_alias_bloom |= set->gfx_img_alias_bloom;
   push_set->gfx_img_view_bloom |= set->gfx_img_view_bloom;
   push_set->cs_img_bloom |= set->cs_img_bloom;
   push_set->cs_storage_img_bloom |= set->cs_storage_img_bloom;
   /* set->gfx_att_imgs starts as a copy of push_set->gfx_att_imgs and updates
    * only append deduplicated images past the previous count or overflow to
    * ARRAY_SIZE + 1, so only the newly appended suffix needs copying back. */
   if (set->gfx_att_img_count > push_set->gfx_att_img_count) {
      if (set->gfx_att_img_count <= ARRAY_SIZE(push_set->gfx_att_imgs)) {
         memcpy(&push_set->gfx_att_imgs[push_set->gfx_att_img_count],
                &set->gfx_att_imgs[push_set->gfx_att_img_count],
                (set->gfx_att_img_count - push_set->gfx_att_img_count) *
                   sizeof(push_set->gfx_att_imgs[0]));
      }
      push_set->gfx_att_img_count = set->gfx_att_img_count;
   }
   push_set->vs_img_unsafe |= set->vs_img_unsafe;
   push_set->gfx_img_unsafe |= set->gfx_img_unsafe;
   push_set->gfx_img_alias_unsafe |= set->gfx_img_alias_unsafe;
   push_set->gfx_img_view_unsafe |= set->gfx_img_view_unsafe;
   push_set->cs_img_unsafe |= set->cs_img_unsafe;
   push_set->cs_storage_img_unsafe |= set->cs_storage_img_unsafe;
   push_set->has_alias_fd |= set->has_alias_fd;
   push_set->has_sparse_residency_writable_buf |=
      set->has_sparse_residency_writable_buf;
   push_set->has_minmax_sampler |= set->has_minmax_sampler;
   push_set->border_sampler_flags |= set->border_sampler_flags;
   /* set->*_img_alias_state was seeded from push_set->*_img_alias_state in
    * hk_push_descriptor_set_begin() and already merged every update. */
   push_set->vs_img_alias_state = set->vs_img_alias_state;
   push_set->gfx_img_alias_state = set->gfx_img_alias_state;
   push_set->cs_img_alias_state = set->cs_img_alias_state;
   push_set->cs_storage_img_alias_state = set->cs_storage_img_alias_state;
}

bool
hk_push_descriptor_set_update(struct hk_push_descriptor_set *push_set,
                              struct hk_descriptor_set_layout *layout,
                              uint32_t write_count,
                              const VkWriteDescriptorSet *writes)
{
   struct hk_descriptor_set set;
   bool hash_changed = false;
   const struct hk_push_update_coverage want =
      hk_push_needed_coverage(push_set, layout, &hash_changed);
   const struct hk_push_update_coverage cov =
      hk_push_writes_coverage(layout, want, write_count, writes);
   if (!hk_push_descriptor_set_begin(push_set, layout, &set, hash_changed, cov))
      return false;

   if (!writes)
      write_count = 0;

   for (uint32_t w = 0; w < write_count; w++) {
      const VkWriteDescriptorSet *write = &writes[w];
      if (write->descriptorCount == 0 ||
          write->dstBinding >= layout->binding_count)
         continue;

      uint32_t span_off = 0, span_len = 0;
      uint8_t prev[512];
      bool track_span = false;
      if (!push_set->data_dirty) {
         if (hk_push_write_span(layout, write->dstBinding,
                                write->dstArrayElement, write->descriptorCount,
                                write->descriptorType, &span_off, &span_len) &&
             span_len <= sizeof(prev)) {
            if (span_len > 0) {
               memcpy(prev, push_set->data + span_off, span_len);
               track_span = true;
            }
         } else {
            push_set->data_dirty = true;
         }
      }

      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         if (likely(write->descriptorCount == 1 && write->pImageInfo != NULL) &&
             likely(write_sampled_image_view_desc_single_fast(
                &set, write->pImageInfo, write->dstBinding,
                write->dstArrayElement, write->descriptorType)))
            break;
         write_sampled_image_view_desc_array(
            &set, write->pImageInfo, sizeof(*write->pImageInfo),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            write->descriptorType);
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         write_storage_image_view_desc_array(
            &set, write->pImageInfo, sizeof(*write->pImageInfo),
            write->dstBinding, write->dstArrayElement, write->descriptorCount);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         write_buffer_view_desc_array(
            &set, write->pTexelBufferView, sizeof(*write->pTexelBufferView),
            write->dstBinding, write->dstArrayElement, write->descriptorCount,
            write->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         if (!write->pBufferInfo)
            break;
         if (likely(write->descriptorCount == 1)) {
            write_buffer_desc(
               &set, write->pBufferInfo, write->dstBinding,
               write->dstArrayElement,
               write->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
         } else {
            write_buffer_desc_array(
               &set, write->pBufferInfo, sizeof(*write->pBufferInfo),
               write->dstBinding, write->dstArrayElement, write->descriptorCount,
               write->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
         }
         break;

      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
         const VkWriteDescriptorSetAccelerationStructureKHR *write_accel =
            vk_find_struct_const(write->pNext,
                                 WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
         if (!write_accel || !write_accel->pAccelerationStructures)
            break;
         write_accel_struct_desc_array(
            &set, write_accel->pAccelerationStructures,
            sizeof(*write_accel->pAccelerationStructures), write->dstBinding,
            write->dstArrayElement,
            MIN2(write->descriptorCount,
                 write_accel->accelerationStructureCount));
         break;
      }

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
         const VkWriteDescriptorSetInlineUniformBlock *write_inline =
            vk_find_struct_const(write->pNext,
                                 WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
         if (!write_inline || !write_inline->pData)
            break;
         write_inline_uniform_data(&set, write_inline, write->dstBinding,
                                   write->dstArrayElement,
                                   write->descriptorCount);
         break;
      }

      default:
         break;
      }

      if (track_span &&
          memcmp(prev, push_set->data + span_off, span_len) != 0)
         push_set->data_dirty = true;
   }

   hk_push_descriptor_set_commit(push_set, &set);
   return true;
}

static void hk_descriptor_pool_free(struct hk_descriptor_pool *pool,
                                    uint64_t addr, uint64_t size);

static inline unsigned
hk_descriptor_pool_layout_slot(const struct hk_descriptor_set_layout *layout)
{
   static_assert(ARRAY_SIZE(((struct hk_descriptor_pool *)0)->held_layouts) == 64,
                 "6-bit index");
   return ((uint64_t)(uintptr_t)layout * UINT64_C(0x9e3779b97f4a7c15)) >> 58;
}

/* Hold a reference on the layout of a new set: for a linear pool until all its
 * sets end, else until this one does. */
static bool
hk_descriptor_pool_hold_layout(struct hk_descriptor_pool *pool,
                               struct hk_descriptor_set_layout *layout)
{
   if (!pool->linear) {
      vk_descriptor_set_layout_ref(&layout->vk);
      return true;
   }

   const unsigned index = hk_descriptor_pool_layout_slot(layout);
   if (likely(pool->held_layouts[index] == layout))
      return true;

   struct hk_descriptor_set_layout **held = util_dynarray_grow(
      &pool->layouts, struct hk_descriptor_set_layout *, 1);
   if (!held)
      return false;
   vk_descriptor_set_layout_ref(&layout->vk);
   *held = layout;
   pool->held_layouts[index] = layout;
   return true;
}

/* Drop the references of a linear pool that has no more sets. */
static void
hk_descriptor_pool_drop_layouts(struct hk_device *dev,
                                struct hk_descriptor_pool *pool)
{
   if (!pool->layouts.size)
      return;
   const bool clear_all =
      pool->layouts.size >=
      (ARRAY_SIZE(pool->held_layouts) / 2) *
         sizeof(struct hk_descriptor_set_layout *);
   util_dynarray_foreach(&pool->layouts, struct hk_descriptor_set_layout *,
                         layout) {
      if (!clear_all)
         pool->held_layouts[hk_descriptor_pool_layout_slot(*layout)] = NULL;
      vk_descriptor_set_layout_unref(&dev->vk, &(*layout)->vk);
   }
   util_dynarray_clear(&pool->layouts);
   if (clear_all)
      memset(pool->held_layouts, 0, sizeof(pool->held_layouts));
}

/* Free what a set object owns, but not the object. */
static void
hk_descriptor_set_release(struct hk_descriptor_set *set)
{
   free(set->storage_backings);
   set->storage_backings = NULL;
   set->storage_backing_cap = 0;
   vk_object_base_finish(&set->base);
}

static void
hk_descriptor_set_destroy(struct hk_device *dev,
                          struct hk_descriptor_pool *pool,
                          struct hk_descriptor_set *set, bool recycle,
                          bool free_vma)
{
   const bool is_uab =
      set->update_after_bind ||
      (set->layout &&
       hk_descriptor_set_layout_allows_update_after_bind(set->layout));
   if (unlikely(is_uab)) {
      __atomic_store_n(&set->alloc_id, 0, __ATOMIC_SEQ_CST);
      __atomic_fetch_add(&set->uab_cs_img_gen, 1, __ATOMIC_SEQ_CST);
      __atomic_add_fetch(&set->buf_update_gen, 1, __ATOMIC_SEQ_CST);
      __atomic_add_fetch(&set->uab_vs_img_gen, 1, __ATOMIC_SEQ_CST);
      __atomic_add_fetch(&set->uab_cs_storage_img_gen, 1, __ATOMIC_SEQ_CST);
      hk_uab_bump_both_gens(dev);
   } else {
      __atomic_store_n(&set->alloc_id, 0, __ATOMIC_RELAXED);
   }

   list_del(&set->link);
   if (free_vma && set->size > 0 && !pool->linear)
      hk_descriptor_pool_free(pool, set->addr, set->size);
   const bool can_recycle =
      recycle && pool->recycle_sets && set->layout &&
      set->layout->vk.dynamic_descriptor_count == 0;
   if (set->layout && !pool->linear)
      vk_descriptor_set_layout_unref(&dev->vk, &set->layout->vk);

   if (can_recycle) {
      list_add(&set->link, &pool->free_sets);
   } else {
      hk_descriptor_set_release(set);
      vk_free(&dev->vk.alloc, set);
   }
}

static inline uint32_t
hk_descriptor_pool_extra_chunk_count(const struct hk_descriptor_pool *pool)
{
   return util_dynarray_num_elements(&pool->extra_chunks,
                                     struct hk_descriptor_pool_chunk *);
}

static inline struct hk_descriptor_pool_chunk *
hk_descriptor_pool_extra_chunk(const struct hk_descriptor_pool *pool,
                               uint32_t extra_idx)
{
   return *util_dynarray_element(&pool->extra_chunks,
                                 struct hk_descriptor_pool_chunk *, extra_idx);
}

static void
hk_descriptor_pool_chunk_destroy(struct hk_device *dev,
                                 struct hk_descriptor_pool *pool,
                                 struct hk_descriptor_pool_chunk *chunk)
{
   if (chunk->bo) {
      assert(pool->allocated_bytes >= chunk->bo->size);
      pool->allocated_bytes -= chunk->bo->size;
   }
   util_vma_heap_finish(&chunk->heap);
   agx_bo_unreference(&dev->dev, chunk->bo);
   vk_free(&dev->vk.alloc, chunk);
}

static void
hk_descriptor_pool_destroy_chunk0(struct hk_device *dev,
                                  struct hk_descriptor_pool *pool)
{
   if (pool->bo) {
      assert(pool->allocated_bytes >= pool->bo->size);
      pool->allocated_bytes -= pool->bo->size;
      agx_bo_unreference(&dev->dev, pool->bo);
      pool->bo = NULL;
   }
   pool->mapped_ptr = NULL;
   pool->linear_offset = 0;
   pool->dirty_offset = 0;
   pool->chunk0_used_bytes = 0;
   pool->chunk0_used_since_reset = false;
   util_vma_heap_finish(&pool->heap);
   util_vma_heap_init(&pool->heap, 0, 0);
}

static void
hk_descriptor_pool_recalibrate_next_chunk(struct hk_descriptor_pool *pool)
{
   uint64_t max_bo = pool->bo ? pool->bo->size : 0;
   util_dynarray_foreach(&pool->extra_chunks, struct hk_descriptor_pool_chunk *,
                         cp) {
      if ((*cp)->bo && (*cp)->bo->size > max_bo)
         max_bo = (*cp)->bo->size;
   }
   const uint64_t doubled =
      max_bo >= (uint64_t)HK_DESC_POOL_MAX_CHUNK_SIZE / 2
         ? (uint64_t)HK_DESC_POOL_MAX_CHUNK_SIZE
         : max_bo * 2;
   const uint64_t next = CLAMP(doubled,
                               (uint64_t)HK_DESC_POOL_INITIAL_CHUNK_SIZE,
                               (uint64_t)HK_DESC_POOL_MAX_CHUNK_SIZE);
   pool->next_chunk_size = MIN2(pool->capacity, next);
}

static void
hk_descriptor_pool_reclaim_empty_chunks(struct hk_device *dev,
                                        struct hk_descriptor_pool *pool)
{
   if (pool->linear || pool->capacity == 0)
      return;

   const uint32_t count = hk_descriptor_pool_extra_chunk_count(pool);
   if (count == 0)
      return;

   struct hk_descriptor_pool_chunk **chunks = pool->extra_chunks.data;
   /* Keep at most one empty chunk across the pool as hysteresis against
    * allocation/free thrashing at a chunk boundary; chunk 0 itself counts when
    * empty so an idle pool shrinks back to chunk 0 alone. */
   uint32_t empty_kept = (pool->bo && pool->chunk0_used_bytes == 0) ? 1u : 0u;
   uint32_t dst = 0;
   bool freed_any = false;
   for (uint32_t i = 0; i < count; i++) {
      struct hk_descriptor_pool_chunk *chunk = chunks[i];
      if (chunk->used_bytes == 0) {
         if (empty_kept == 0) {
            empty_kept = 1;
            chunks[dst++] = chunk;
         } else {
            hk_descriptor_pool_chunk_destroy(dev, pool, chunk);
            freed_any = true;
         }
      } else {
         chunks[dst++] = chunk;
      }
   }
   pool->extra_chunks.size = dst * sizeof(struct hk_descriptor_pool_chunk *);
   if (freed_any)
      hk_descriptor_pool_recalibrate_next_chunk(pool);
}

static void
hk_destroy_descriptor_pool(struct hk_device *dev,
                           const VkAllocationCallbacks *pAllocator,
                           struct hk_descriptor_pool *pool)
{
   if (pool->update_after_bind)
      hk_uab_bump_both_gens(dev);
   list_for_each_entry_safe(struct hk_descriptor_set, set, &pool->sets, link)
      hk_descriptor_set_destroy(dev, pool, set, false, false);
   hk_descriptor_pool_drop_layouts(dev, pool);
   util_dynarray_fini(&pool->layouts);

   if (pool->recycle_sets) {
      list_for_each_entry_safe(struct hk_descriptor_set, set, &pool->free_sets,
                               link) {
         list_del(&set->link);
         hk_descriptor_set_release(set);
         vk_free(&dev->vk.alloc, set);
      }
   }

   util_dynarray_foreach(&pool->extra_chunks, struct hk_descriptor_pool_chunk *,
                         cp)
      hk_descriptor_pool_chunk_destroy(dev, pool, *cp);
   util_dynarray_fini(&pool->extra_chunks);

   util_vma_heap_finish(&pool->heap);
   agx_bo_unreference(&dev->dev, pool->bo);

   vk_object_free(&dev->vk, pAllocator, pool);
}

static inline uint64_t
hk_sat_add_u64(uint64_t a, uint64_t b)
{
   return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateDescriptorPool(VkDevice _device,
                        const VkDescriptorPoolCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   if (!dev || !pCreateInfo || !pDescriptorPool)
      return VK_ERROR_INITIALIZATION_FAILED;
   if (pCreateInfo->poolSizeCount > 0 && !pCreateInfo->pPoolSizes) {
      *pDescriptorPool = VK_NULL_HANDLE;
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   }
   struct hk_physical_device *pdev = hk_device_physical(dev);
   struct hk_descriptor_pool *pool;

   pool = vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool),
                           VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   list_inithead(&pool->sets);
   list_inithead(&pool->free_sets);
   util_dynarray_init(&pool->layouts, NULL);
   util_dynarray_init(&pool->extra_chunks, NULL);
   pool->recycle_sets = true;
   pool->linear =
      !(pCreateInfo->flags & VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);
   pool->update_after_bind =
      (pCreateInfo->flags & VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) != 0;

   /* The heap must be a valid empty heap before anything can fail: the error
    * paths below run hk_destroy_descriptor_pool(), which calls
    * util_vma_heap_finish() and walks heap->holes.  On a vk_object_zalloc'd
    * pool that list head is all zeroes, so walking it dereferences NULL and
    * the application takes a SIGSEGV instead of the VkResult it asked for.
    * Firefox hit exactly this on G17P: one failed "Descriptor pool" BO -- the
    * VM was already carrying a sticky error from an earlier submission --
    * turned an orderly VK_ERROR_OUT_OF_DEVICE_MEMORY into a browser crash
    * inside hk_destroy_descriptor_pool().
    */
   util_vma_heap_init(&pool->heap, 0, 0);

   const VkMutableDescriptorTypeCreateInfoEXT *mutable_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT);
   const VkDescriptorPoolInlineUniformBlockCreateInfo *iub_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO);

   /* Size the backing BO using each descriptor type's actual stride plus an
    * exact upper bound on worst-case inter-binding alignment padding rather
    * than padding every single descriptor slot to the pool-wide max_align.
    *
    * Within any set, aligning a binding to 2^(bit+1) can pay step = 2^bit
    * bytes only after a preceding binding whose stride is not a multiple of
    * 2^(bit+1), and at most once per binding requiring alignment >= 2^(bit+1).
    * Summing MIN2(misalign_bindings[bit], align_bindings[bit]) * 2^bit across
    * every power-of-two step up to max_align guarantees zero underallocation
    * for any valid binding layout or allocation order from the pool. */
   uint64_t bo_size = 0;
   uint32_t max_align = 0;
   uint64_t misalign_bindings[7] = {0};
   uint64_t align_bindings[7] = {0};
   uint64_t iub_bytes = 0;
   static_assert((2u << (ARRAY_SIZE(align_bindings) - 1)) >=
                    HK_MIN_UBO_ALIGNMENT,
                 "alignment bit table must cover HK_MIN_UBO_ALIGNMENT");

   const uint32_t pool_size_count =
      pCreateInfo->pPoolSizes ? pCreateInfo->poolSizeCount : 0;
   for (unsigned i = 0; i < pool_size_count; ++i) {
      const VkDescriptorType type = pCreateInfo->pPoolSizes[i].type;
      const VkMutableDescriptorTypeListEXT *type_list = NULL;
      if (type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
          mutable_info && mutable_info->pMutableDescriptorTypeLists &&
          i < mutable_info->mutableDescriptorTypeListCount)
         type_list = &mutable_info->pMutableDescriptorTypeLists[i];

      uint32_t stride = 0, alignment = 0;
      if (!hk_descriptor_stride_align_for_type(pdev, type, type_list, &stride,
                                               &alignment)) {
         *pDescriptorPool = VK_NULL_HANDLE;
         hk_destroy_descriptor_pool(dev, pAllocator, pool);
         return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
      }
      max_align = MAX2(max_align, alignment);

      const uint64_t count = pCreateInfo->pPoolSizes[i].descriptorCount;
      if (stride == 0 || count == 0)
         continue;

      const uint64_t entry_size = (uint64_t)stride * count;
      if (entry_size > UINT64_MAX - bo_size) {
         hk_destroy_descriptor_pool(dev, pAllocator, pool);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      bo_size += entry_size;

      if (type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         iub_bytes = hk_sat_add_u64(iub_bytes, count);
         continue;
      }

      for (unsigned bit = 0; bit < ARRAY_SIZE(align_bindings); ++bit) {
         const uint32_t target_align = 2u << bit;
         if (alignment >= target_align)
            align_bindings[bit] = hk_sat_add_u64(align_bindings[bit], count);
         /* A mutable binding in a layout may declare a smaller subset of types
          * than the pool's type_list, so treat mutable bindings as potentially
          * misaligning any target alignment. */
         if (type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT ||
             (stride & (target_align - 1u)) != 0)
            misalign_bindings[bit] =
               hk_sat_add_u64(misalign_bindings[bit], count);
      }
   }

   if (iub_bytes > 0) {
      const uint64_t iub_max_bindings =
         iub_info ? (uint64_t)iub_info->maxInlineUniformBlockBindings
                  : (iub_bytes / 4u) + ((iub_bytes % 4u) != 0);
      for (unsigned bit = 0; bit < ARRAY_SIZE(align_bindings); ++bit) {
         const uint32_t target_align = 2u << bit;
         if (HK_MIN_UBO_ALIGNMENT >= target_align)
            align_bindings[bit] =
               hk_sat_add_u64(align_bindings[bit], iub_max_bindings);
         misalign_bindings[bit] =
            hk_sat_add_u64(misalign_bindings[bit], iub_max_bindings);
      }
   }

   for (unsigned bit = 0; bit < ARRAY_SIZE(align_bindings); ++bit) {
      const uint64_t step = UINT64_C(1) << bit;
      if (2 * step > max_align)
         break;
      const uint64_t transitions =
         MIN2(misalign_bindings[bit], align_bindings[bit]);
      uint64_t pad = 0;
      if (__builtin_mul_overflow(transitions, step, &pad) ||
          pad > UINT64_MAX - bo_size) {
         hk_destroy_descriptor_pool(dev, pAllocator, pool);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      bo_size += pad;
   }

   /* Individual descriptor sets are aligned to the min UBO alignment to
    * ensure that we don't end up with unaligned data access in any shaders.
    * Allocate enough extra space that we can chop it into maxSets pieces and
    * align each one of them to HK_MIN_UBO_ALIGNMENT.
    */
   const uint64_t set_align_pad =
      (uint64_t)HK_MIN_UBO_ALIGNMENT * pCreateInfo->maxSets;
   if (set_align_pad > UINT64_MAX - bo_size) {
      hk_destroy_descriptor_pool(dev, pAllocator, pool);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   bo_size += set_align_pad;

   if (bo_size) {
      if (bo_size > SIZE_MAX - (AIL_PAGESIZE - 1)) {
         hk_destroy_descriptor_pool(dev, pAllocator, pool);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      /* Round declared capacity up to GPU page alignment, matching the backing
       * granularity while deferring all BO allocation until sets are actually
       * allocated from this pool. */
      pool->capacity = align64(bo_size, AIL_PAGESIZE);
      pool->next_chunk_size =
         MIN2(pool->capacity, (uint64_t)HK_DESC_POOL_INITIAL_CHUNK_SIZE);
   }

   *pDescriptorPool = hk_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

static VkResult
hk_descriptor_pool_grow(struct hk_device *dev, struct hk_descriptor_pool *pool,
                        uint64_t min_size, uint64_t max_chunk_limit)
{
   const uint64_t remaining = pool->capacity - pool->used_bytes;
   uint64_t target = pool->next_chunk_size;
   if (target == 0)
      target = HK_DESC_POOL_INITIAL_CHUNK_SIZE;
   if (target > remaining)
      target = remaining;
   if (target < min_size)
      target = min_size;
   target = align64(target, AIL_PAGESIZE);
   if (target > max_chunk_limit)
      target = max_chunk_limit;
   assert(target >= min_size);
   if (target > SIZE_MAX - (AIL_PAGESIZE - 1))
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   /* Descriptor-set memory is never fully written: a binding the application
    * declares and never updates -- PARTIALLY_BOUND, an unwritten array
    * element, the deliberately over-allocated variable-count tail -- is still
    * dereferenced by the shader.  On AGX2 an unmapped or nonsense address read
    * out of those bytes is absorbed by hardware soft fault; AGX3 chips without
    * soft faults halt with a GMMU fault and take the device with them, so the
    * bytes have to be predictable.  A recycled cache BO carries whatever the
    * previous owner (a command slab, an upload pool, a geometry heap) left
    * behind, which is exactly the shape of a wild descriptor address.
    *
    * M3 and later: write descriptors through the CPU cache; write-combined
    * stores of every descriptor and of the per-allocation zeroing stalled the
    * recording core. Written ranges are cleaned and invalidated (dc civac) at
    * update/allocation/bind time (and bulk-cleaned on linear UAB pool resets)
    * with completion fences hoisted to command-buffer publication or
    * submission boundaries so GPU descriptor loads do not snoop CPU L2. */
   const enum agx_bo_flags pool_flags =
      (agx_chip_agx3_path(dev->dev.chip) ? AGX_BO_ZERO_ON_REUSE : 0) |
      (hk_g17p_cached_cmd_memory(&dev->dev) ? AGX_BO_WRITEBACK : 0);

   struct agx_bo *bo;
   if (!pool->bo) {
      bo = agx_bo_create(&dev->dev, target, 0, pool_flags, "Descriptor pool");
      if (!bo)
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

      uint8_t *mapped = agx_bo_map(bo);
      if (!mapped || !bo->va || bo->size < target) {
         agx_bo_unreference(&dev->dev, bo);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      pool->bo = bo;
      pool->mapped_ptr = mapped;
      pool->linear_offset = 0;
      pool->dirty_offset = 0;
      pool->chunk0_used_bytes = 0;
      pool->chunk0_used_since_reset = false;
      if (!pool->linear) {
         util_vma_heap_finish(&pool->heap);
         util_vma_heap_init(&pool->heap, bo->va->addr, bo->size);
      }
   } else {
      struct hk_descriptor_pool_chunk *chunk =
         vk_zalloc(&dev->vk.alloc, sizeof(*chunk), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!chunk)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      util_vma_heap_init(&chunk->heap, 0, 0);

      bo = agx_bo_create(&dev->dev, target, 0, pool_flags, "Descriptor pool");
      if (!bo) {
         util_vma_heap_finish(&chunk->heap);
         vk_free(&dev->vk.alloc, chunk);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      uint8_t *mapped = agx_bo_map(bo);
      if (!mapped || !bo->va || bo->size < target) {
         util_vma_heap_finish(&chunk->heap);
         agx_bo_unreference(&dev->dev, bo);
         vk_free(&dev->vk.alloc, chunk);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      struct hk_descriptor_pool_chunk **slot = util_dynarray_grow(
         &pool->extra_chunks, struct hk_descriptor_pool_chunk *, 1);
      if (!slot) {
         util_vma_heap_finish(&chunk->heap);
         agx_bo_unreference(&dev->dev, bo);
         vk_free(&dev->vk.alloc, chunk);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      chunk->bo = bo;
      chunk->mapped_ptr = mapped;
      if (!pool->linear) {
         util_vma_heap_finish(&chunk->heap);
         util_vma_heap_init(&chunk->heap, bo->va->addr, bo->size);
      }
      *slot = chunk;
   }

   pool->allocated_bytes += bo->size;
   const uint64_t next_grown =
      pool->next_chunk_size >= (uint64_t)HK_DESC_POOL_MAX_CHUNK_SIZE / 2
         ? (uint64_t)HK_DESC_POOL_MAX_CHUNK_SIZE
         : MAX2(pool->next_chunk_size * 2,
                (uint64_t)HK_DESC_POOL_INITIAL_CHUNK_SIZE);
   pool->next_chunk_size = MIN2(pool->capacity, next_grown);
   return VK_SUCCESS;
}

static bool
hk_descriptor_pool_try_linear_chunk(struct hk_device *dev, struct agx_bo *bo,
                                    uint8_t *mapped_ptr,
                                    uint64_t *linear_offset,
                                    uint64_t dirty_offset,
                                    bool *used_since_reset, uint64_t size,
                                    uint64_t alignment, uint64_t *addr_out,
                                    void **map_out, bool *cpu_cached_out,
                                    uint32_t *zero_len_out)
{
   if (!bo || !bo->va || !mapped_ptr)
      return false;

   const uint64_t offset = align64(*linear_offset, alignment);
   if (offset < *linear_offset || offset > bo->size || size > bo->size - offset)
      return false;

   *linear_offset = offset + size;
   if (used_since_reset)
      *used_since_reset = true;
   *addr_out = bo->va->addr + offset;
   *map_out = mapped_ptr + offset;
   *cpu_cached_out = (bo->flags & AGX_BO_WRITEBACK) && util_has_cache_ops();
   if (agx_chip_agx3_path(dev->dev.chip) && offset < dirty_offset)
      *zero_len_out = (uint32_t)MIN2(size, dirty_offset - offset);
   else
      *zero_len_out = 0;
   return true;
}

static bool
hk_descriptor_pool_try_heap_chunk(struct hk_device *dev, struct agx_bo *bo,
                                  uint8_t *mapped_ptr,
                                  struct util_vma_heap *heap,
                                  uint64_t *chunk_used_bytes,
                                  bool *used_since_reset, uint64_t size,
                                  uint64_t alignment, uint64_t *addr_out,
                                  void **map_out, bool *cpu_cached_out,
                                  uint32_t *zero_len_out)
{
   if (!bo || !bo->va || !mapped_ptr)
      return false;

   const uint64_t addr = util_vma_heap_alloc(heap, size, alignment);
   if (addr == 0)
      return false;

   assert(addr >= bo->va->addr);
   assert(addr + size <= bo->va->addr + bo->size);
   *chunk_used_bytes += size;
   if (used_since_reset)
      *used_since_reset = true;
   *addr_out = addr;
   *map_out = mapped_ptr + (addr - bo->va->addr);
   *cpu_cached_out = (bo->flags & AGX_BO_WRITEBACK) && util_has_cache_ops();
   *zero_len_out = agx_chip_agx3_path(dev->dev.chip) ? (uint32_t)size : 0;
   return true;
}

static VkResult
hk_descriptor_pool_alloc(struct hk_device *dev, struct hk_descriptor_pool *pool,
                         uint64_t size, uint64_t alignment, uint64_t *addr_out,
                         void **map_out, bool *cpu_cached_out,
                         uint32_t *zero_len_out)
{
   if (!pool || size == 0)
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   /* Synthetic test pools attach pool->bo directly with pool->capacity == 0. */
   if (pool->capacity == 0) {
      if (pool->linear) {
         return hk_descriptor_pool_try_linear_chunk(
                   dev, pool->bo, pool->mapped_ptr, &pool->linear_offset,
                   pool->dirty_offset, &pool->chunk0_used_since_reset, size,
                   alignment, addr_out, map_out, cpu_cached_out, zero_len_out)
                   ? VK_SUCCESS
                   : VK_ERROR_OUT_OF_POOL_MEMORY;
      }
      return hk_descriptor_pool_try_heap_chunk(
                dev, pool->bo, pool->mapped_ptr, &pool->heap,
                &pool->chunk0_used_bytes, &pool->chunk0_used_since_reset, size,
                alignment, addr_out, map_out, cpu_cached_out, zero_len_out)
                ? VK_SUCCESS
                : VK_ERROR_OUT_OF_POOL_MEMORY;
   }

   if (size > pool->capacity - pool->used_bytes)
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   if (pool->linear) {
      const uint32_t extra_count = hk_descriptor_pool_extra_chunk_count(pool);
      if (pool->cur_chunk == 0 && pool->bo) {
         if (hk_descriptor_pool_try_linear_chunk(
                dev, pool->bo, pool->mapped_ptr, &pool->linear_offset,
                pool->dirty_offset, &pool->chunk0_used_since_reset, size,
                alignment, addr_out, map_out, cpu_cached_out, zero_len_out)) {
            pool->used_bytes += size;
            return VK_SUCCESS;
         }
      }

      /* Advance monotonically through any already-warm extra chunks from prior
       * reset cycles so multi-set rollback only ever needs to rewind chunks
       * from saved_cur_chunk onward. */
      const uint32_t start_extra = pool->cur_chunk > 0 ? pool->cur_chunk - 1 : 0;
      for (uint32_t i = start_extra; i < extra_count; i++) {
         struct hk_descriptor_pool_chunk *chunk =
            hk_descriptor_pool_extra_chunk(pool, i);
         if (hk_descriptor_pool_try_linear_chunk(
                dev, chunk->bo, chunk->mapped_ptr, &chunk->linear_offset,
                chunk->dirty_offset, &chunk->used_since_reset, size, alignment,
                addr_out, map_out, cpu_cached_out, zero_len_out)) {
            pool->cur_chunk = i + 1;
            pool->used_bytes += size;
            return VK_SUCCESS;
         }
      }

      VkResult res = hk_descriptor_pool_grow(dev, pool, size, UINT64_MAX);
      if (res != VK_SUCCESS)
         return res;

      const uint32_t new_extra = hk_descriptor_pool_extra_chunk_count(pool);
      if (new_extra == 0) {
         pool->cur_chunk = 0;
         const bool ok = hk_descriptor_pool_try_linear_chunk(
            dev, pool->bo, pool->mapped_ptr, &pool->linear_offset,
            pool->dirty_offset, &pool->chunk0_used_since_reset, size, alignment,
            addr_out, map_out, cpu_cached_out, zero_len_out);
         assert(ok);
      } else {
         pool->cur_chunk = new_extra;
         struct hk_descriptor_pool_chunk *chunk =
            hk_descriptor_pool_extra_chunk(pool, new_extra - 1);
         const bool ok = hk_descriptor_pool_try_linear_chunk(
            dev, chunk->bo, chunk->mapped_ptr, &chunk->linear_offset,
            chunk->dirty_offset, &chunk->used_since_reset, size, alignment,
            addr_out, map_out, cpu_cached_out, zero_len_out);
         assert(ok);
      }
      pool->used_bytes += size;
      return VK_SUCCESS;
   }

   if (pool->bo &&
       hk_descriptor_pool_try_heap_chunk(
          dev, pool->bo, pool->mapped_ptr, &pool->heap,
          &pool->chunk0_used_bytes, &pool->chunk0_used_since_reset, size,
          alignment, addr_out, map_out, cpu_cached_out, zero_len_out)) {
      pool->used_bytes += size;
      return VK_SUCCESS;
   }

   util_dynarray_foreach(&pool->extra_chunks, struct hk_descriptor_pool_chunk *,
                         cp) {
      struct hk_descriptor_pool_chunk *chunk = *cp;
      if (hk_descriptor_pool_try_heap_chunk(
             dev, chunk->bo, chunk->mapped_ptr, &chunk->heap,
             &chunk->used_bytes, &chunk->used_since_reset, size, alignment,
             addr_out, map_out, cpu_cached_out, zero_len_out)) {
         pool->used_bytes += size;
         return VK_SUCCESS;
      }
   }

   /* Cap backing growth once sets have been freed so pathological checkerboard
    * fragmentation reports VK_ERROR_FRAGMENTED_POOL instead of growing chunks
    * without bound. Single-chunk pools that already back the full capacity get
    * zero slack; multi-chunk pools allow modest chunk-boundary slack. */
   uint64_t max_chunk_limit = UINT64_MAX;
   if (pool->has_freed_sets) {
      const uint64_t slack =
         (pool->bo && pool->bo->size >= pool->capacity)
            ? 0
            : align64(MIN2(pool->capacity / 4,
                           (uint64_t)HK_DESC_POOL_MAX_CHUNK_SIZE),
                      AIL_PAGESIZE);
      const uint64_t max_backing =
         slack > UINT64_MAX - pool->capacity ? UINT64_MAX
                                             : pool->capacity + slack;
      const uint64_t min_chunk = align64(size, AIL_PAGESIZE);
      const uint64_t avail_aligned =
         pool->allocated_bytes < max_backing
            ? ((max_backing - pool->allocated_bytes) &
               ~((uint64_t)AIL_PAGESIZE - 1))
            : 0;
      if (min_chunk > avail_aligned)
         return VK_ERROR_FRAGMENTED_POOL;
      max_chunk_limit = avail_aligned;
   }

   VkResult res = hk_descriptor_pool_grow(dev, pool, size, max_chunk_limit);
   if (res != VK_SUCCESS)
      return res;

   const uint32_t new_extra = hk_descriptor_pool_extra_chunk_count(pool);
   if (new_extra == 0) {
      const bool ok = hk_descriptor_pool_try_heap_chunk(
         dev, pool->bo, pool->mapped_ptr, &pool->heap,
         &pool->chunk0_used_bytes, &pool->chunk0_used_since_reset, size,
         alignment, addr_out, map_out, cpu_cached_out, zero_len_out);
      assert(ok);
   } else {
      struct hk_descriptor_pool_chunk *chunk =
         hk_descriptor_pool_extra_chunk(pool, new_extra - 1);
      const bool ok = hk_descriptor_pool_try_heap_chunk(
         dev, chunk->bo, chunk->mapped_ptr, &chunk->heap, &chunk->used_bytes,
         &chunk->used_since_reset, size, alignment, addr_out, map_out,
         cpu_cached_out, zero_len_out);
      assert(ok);
   }
   pool->used_bytes += size;
   return VK_SUCCESS;
}

static void
hk_descriptor_pool_free(struct hk_descriptor_pool *pool, uint64_t addr,
                        uint64_t size)
{
   if (!pool || size == 0)
      return;

   if (pool->bo && pool->bo->va && addr >= pool->bo->va->addr &&
       addr + size <= pool->bo->va->addr + pool->bo->size) {
      util_vma_heap_free(&pool->heap, addr, size);
      if (pool->chunk0_used_bytes >= size)
         pool->chunk0_used_bytes -= size;
      else
         pool->chunk0_used_bytes = 0;
      if (pool->used_bytes >= size)
         pool->used_bytes -= size;
      else
         pool->used_bytes = 0;
      pool->has_freed_sets = true;
      return;
   }

   util_dynarray_foreach(&pool->extra_chunks, struct hk_descriptor_pool_chunk *,
                         cp) {
      struct hk_descriptor_pool_chunk *chunk = *cp;
      if (chunk->bo && chunk->bo->va && addr >= chunk->bo->va->addr &&
          addr + size <= chunk->bo->va->addr + chunk->bo->size) {
         util_vma_heap_free(&chunk->heap, addr, size);
         assert(chunk->used_bytes >= size);
         chunk->used_bytes -= size;
         assert(pool->used_bytes >= size);
         pool->used_bytes -= size;
         pool->has_freed_sets = true;
         return;
      }
   }

   assert(!"descriptor set address not found in any pool chunk");
}

#define HK_DESC_ALLOC_ID_BATCH UINT64_C(1024)

static inline uint64_t
hk_descriptor_pool_next_alloc_id(struct hk_device *dev,
                                 struct hk_descriptor_pool *pool)
{
   if (unlikely(pool->next_alloc_id >= pool->alloc_id_limit)) {
      uint64_t base = __atomic_fetch_add(&dev->next_desc_set_alloc_id,
                                         HK_DESC_ALLOC_ID_BATCH,
                                         __ATOMIC_RELAXED);
      uint64_t limit = base + HK_DESC_ALLOC_ID_BATCH;
      if (unlikely(base == 0))
         base = 1;
      if (unlikely(limit == 0))
         limit = UINT64_MAX;
      pool->next_alloc_id = base;
      pool->alloc_id_limit = limit;
   }
   return pool->next_alloc_id++;
}

static VkResult
hk_descriptor_set_create(struct hk_device *dev, struct hk_descriptor_pool *pool,
                         struct hk_descriptor_set_layout *layout,
                         uint32_t variable_count,
                         struct hk_desc_flush_batch *flush_batch,
                         struct hk_descriptor_set **out_set)
{
   struct hk_descriptor_set *set;
   VkResult result;

   if (!dev || !pool || !layout || !out_set)
      return VK_ERROR_INITIALIZATION_FAILED;

   struct hk_storage_backing *reused_backings = NULL;
   uint32_t reused_backings_cap = 0;
   bool recycled = false;
   bool was_uab = false;

   if (layout->vk.dynamic_descriptor_count == 0 && pool->recycle_sets &&
       !list_is_empty(&pool->free_sets)) {
      recycled = true;
      set = list_first_entry(&pool->free_sets, struct hk_descriptor_set, link);
      list_del(&set->link);
      was_uab = set->update_after_bind;
      if (layout->has_compute_storage_backing && set->storage_backings &&
          set->storage_backing_cap >= layout->binding_count) {
         reused_backings = set->storage_backings;
         reused_backings_cap = set->storage_backing_cap;
         set->storage_backings = NULL;
         set->storage_backing_cap = 0;
      }
      if (unlikely(set->storage_backings != NULL)) {
         free(set->storage_backings);
         set->storage_backings = NULL;
         set->storage_backing_cap = 0;
      }
      if (unlikely(set->base.object_name != NULL ||
                   set->base.private_data.root != 0 ||
                   set->base.device != &dev->vk ||
                   set->base.type != VK_OBJECT_TYPE_DESCRIPTOR_SET)) {
         vk_object_base_finish(&set->base);
         vk_object_base_init(&dev->vk, &set->base,
                             VK_OBJECT_TYPE_DESCRIPTOR_SET);
      } else {
         set->base.client_visible = false;
      }
      memset(&set->update_seq, 0,
             offsetof(struct hk_descriptor_set, uab_cs_img_bloom) -
                offsetof(struct hk_descriptor_set, update_seq));
      set->dynamic_buffer_sizes = NULL;
      set->uncleaned_span = 0;
      set->pending_zero_len = 0;
   } else {
      size_t dyn_bytes = 0;
      size_t size64_bytes = 0;
      size_t total_dyn_bytes = 0;
      size_t mem_size = 0;
      if (__builtin_mul_overflow((size_t)layout->vk.dynamic_descriptor_count,
                                 sizeof(struct hk_buffer_address),
                                 &dyn_bytes) ||
          __builtin_mul_overflow((size_t)layout->vk.dynamic_descriptor_count,
                                 sizeof(uint64_t), &size64_bytes) ||
          __builtin_add_overflow(dyn_bytes, size64_bytes, &total_dyn_bytes) ||
          __builtin_add_overflow(sizeof(struct hk_descriptor_set),
                                 total_dyn_bytes, &mem_size))
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      set = vk_object_zalloc(&dev->vk, NULL, mem_size,
                             VK_OBJECT_TYPE_DESCRIPTOR_SET);
      if (!set)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      set->dynamic_buffer_sizes =
         layout->vk.dynamic_descriptor_count > 0
            ? (uint64_t *)&set->dynamic_buffers[layout->vk.dynamic_descriptor_count]
            : NULL;
   }

   uint64_t set_size = layout->non_variable_descriptor_buffer_size;

   if (layout->binding_count > 0 &&
       (layout->binding[layout->binding_count - 1].flags &
        VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)) {
      uint32_t stride = layout->binding[layout->binding_count - 1].stride;

      /* Off by one so we don't underallocate the end. Otherwise vkd3d-proton
       * descriptor-performance underallocates.
       */
      set_size += (uint64_t)stride * ((uint64_t)variable_count + 1);
   }

   if (set_size > UINT32_MAX - (HK_MIN_UBO_ALIGNMENT - 1)) {
      free(reused_backings);
      vk_object_free(&dev->vk, NULL, set);
      return VK_ERROR_OUT_OF_POOL_MEMORY;
   }
   set_size = align64(set_size, HK_MIN_UBO_ALIGNMENT);
   if (set_size > UINT32_MAX) {
      free(reused_backings);
      vk_object_free(&dev->vk, NULL, set);
      return VK_ERROR_OUT_OF_POOL_MEMORY;
   }
   set->size = set_size;

   bool cpu_cached = false;
   uint32_t zero_len = 0;
   if (set->size > 0) {
      result = hk_descriptor_pool_alloc(dev, pool, set->size,
                                        HK_MIN_UBO_ALIGNMENT, &set->addr,
                                        &set->mapped_ptr, &cpu_cached,
                                        &zero_len);
      if (result != VK_SUCCESS) {
         free(reused_backings);
         vk_object_free(&dev->vk, NULL, set);
         return result;
      }

      /* Zeroing the pool BO on reuse is not enough on its own: a pool
       * outlives its sets, and vkFreeDescriptorSets/vkResetDescriptorPool
       * return the range to the VMA heap with the destroyed set's bytes
       * intact.  The next set allocated over that range would otherwise
       * inherit a live-looking texture, PBE or buffer address belonging to an
       * object that has since been destroyed.  All-zero reads as the reserved
       * null texture / heap index 0, which is bound and safe.
       */
   } else {
      set->addr = 0;
      set->mapped_ptr = NULL;
   }

   if (!hk_descriptor_pool_hold_layout(pool, layout)) {
      free(reused_backings);
      vk_object_free(&dev->vk, NULL, set);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   set->layout = layout;
   set->buf_written_end_valid = true;
   set->buf_written_end = 0;
   pool->has_dynamic_sets |= layout->vk.dynamic_descriptor_count > 0;
   set->update_after_bind =
      pool->update_after_bind ||
      hk_descriptor_set_layout_allows_update_after_bind(layout);
   pool->has_uab_sets |= set->update_after_bind;
   if (unlikely(recycled && (was_uab || set->update_after_bind))) {
      memset(&set->uab_cs_img_bloom, 0,
             offsetof(struct hk_descriptor_set, gfx_att_imgs) -
                offsetof(struct hk_descriptor_set, uab_cs_img_bloom));
   }
   const uint64_t alloc_id = hk_descriptor_pool_next_alloc_id(dev, pool);
   if (unlikely(set->update_after_bind))
      __atomic_store_n(&set->alloc_id, alloc_id, __ATOMIC_SEQ_CST);
   else
      __atomic_store_n(&set->alloc_id, alloc_id, __ATOMIC_RELAXED);
   set->cpu_cached = cpu_cached;

   /* Record what backs each ordinary compute-visible storage buffer binding on
    * every chip: the compute alternates and pair fusion check it before they
    * take a dispatch (hk_check_storage_backing()), and gate themselves per
    * chip. */
   if (layout->has_compute_storage_backing) {
      if (reused_backings) {
         memset(reused_backings, 0,
                layout->binding_count * sizeof(*reused_backings));
         set->storage_backings = reused_backings;
         set->storage_backing_cap = reused_backings_cap;
      } else {
         set->storage_backings =
            calloc(layout->binding_count, sizeof(*set->storage_backings));
         if (set->storage_backings)
            set->storage_backing_cap = layout->binding_count;
      }
   }

   /* Fresh linear AGX3 pool chunks are zeroed and evicted upfront by
    * AGX_BO_ZERO_ON_REUSE. After a non-UAB hk_ResetDescriptorPool(), each
    * chunk's dirty_offset records the high-water mark of recycled bytes.
    * For recycled non-UAB linear sets without immutable samplers, defer the
    * memset into pending_zero_len so an immediately following full-coverage
    * vkUpdateDescriptorSetWithTemplate() overwrites the set directly without
    * dead zeroing (and partial updates, copies, or binds materialize zeroes
    * before any GPU or CPU read). */
   static_assert(HK_MAX_DESCRIPTOR_SET_SIZE < HK_DESC_PENDING_ZERO_IN_PROGRESS,
                 "pending_zero_len sentinel cannot collide with valid set size");
   const bool defer_zero =
      zero_len > 0 && zero_len < HK_DESC_PENDING_ZERO_IN_PROGRESS &&
      pool->linear && !set->update_after_bind &&
      !layout->has_immutable_samplers;
   uint32_t uncleaned_start = 0;
   uint32_t uncleaned_end = 0;
   if (defer_zero) {
      __atomic_store_n(&set->pending_zero_len, zero_len, __ATOMIC_RELAXED);
   } else if (zero_len > 0) {
      memset(set->mapped_ptr, 0, zero_len);
      if (set->cpu_cached)
         uncleaned_end = zero_len;
   }

   if (unlikely(layout->has_minmax_immutable_sampler))
      hk_descriptor_set_mark_minmax(set);
   if (unlikely(layout->immutable_border_sampler_flags))
      hk_descriptor_set_mark_border(set, layout->immutable_border_sampler_flags);

   if (layout->has_immutable_samplers) {
      for (uint32_t b = 0; b < layout->binding_count; b++) {
         const struct hk_descriptor_set_binding_layout *binding =
            &layout->binding[b];
         if (binding->type != VK_DESCRIPTOR_TYPE_SAMPLER &&
             binding->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
            continue;

         if (binding->immutable_samplers == NULL)
            continue;

         uint32_t array_size = binding->array_size;
         if (binding->flags &
             VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)
            array_size = MIN2(variable_count, binding->array_size);

         write_sampled_image_view_desc_array(
            set, NULL, 0, b, 0, array_size, binding->type);
         if (set->cpu_cached && array_size > 0 && binding->stride > 0 &&
             binding->offset < set->size) {
            const uint32_t b_start = binding->offset;
            const uint64_t b_span = (uint64_t)array_size * binding->stride;
            const uint32_t b_end =
               b_start + (uint32_t)MIN2((uint64_t)(set->size - b_start), b_span);
            if (b_end > b_start) {
               if (uncleaned_end == 0) {
                  uncleaned_start = b_start;
                  uncleaned_end = b_end;
               } else if ((b_start <= uncleaned_end && b_end >= uncleaned_start) ||
                          (b_start > uncleaned_end &&
                           b_start - uncleaned_end <= 128u) ||
                          (uncleaned_start > b_end &&
                           uncleaned_start - b_end <= 128u)) {
                  uncleaned_start = MIN2(uncleaned_start, b_start);
                  uncleaned_end = MAX2(uncleaned_end, b_end);
               } else {
                  hk_desc_flush_range(
                     flush_batch, set,
                     (uint8_t *)set->mapped_ptr + uncleaned_start,
                     uncleaned_end - uncleaned_start);
                  uncleaned_start = b_start;
                  uncleaned_end = b_end;
               }
            }
         }
      }
   }

   if (uncleaned_end > uncleaned_start) {
      if (unlikely(set->update_after_bind)) {
         /* Eagerly evict UAB sets at allocation time so concurrent UAB
          * updaters or already-pending bindings do not race over initial
          * zero/immutable-sampler lines. */
         hk_desc_flush_range(flush_batch, set,
                             (uint8_t *)set->mapped_ptr + uncleaned_start,
                             uncleaned_end - uncleaned_start);
      } else {
         set->uncleaned_span =
            hk_desc_uncleaned_pack(uncleaned_start, uncleaned_end);
      }
   }

   list_addtail(&set->link, &pool->sets);
   *out_set = set;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_AllocateDescriptorSets(VkDevice device,
                          const VkDescriptorSetAllocateInfo *pAllocateInfo,
                          VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   if (!dev || !pAllocateInfo ||
       (pAllocateInfo->descriptorSetCount > 0 && !pDescriptorSets))
      return VK_ERROR_INITIALIZATION_FAILED;

   VK_FROM_HANDLE(hk_descriptor_pool, pool, pAllocateInfo->descriptorPool);
   if (!pool || (pAllocateInfo->descriptorSetCount > 0 &&
                 !pAllocateInfo->pSetLayouts)) {
      for (uint32_t j = 0; j < pAllocateInfo->descriptorSetCount; j++)
         pDescriptorSets[j] = VK_NULL_HANDLE;
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   }

   VkResult result = VK_SUCCESS;
   uint32_t i;
   const uint32_t saved_cur_chunk = pool->cur_chunk;
   const uint32_t saved_extra_chunks =
      hk_descriptor_pool_extra_chunk_count(pool);
   const bool saved_had_chunk0 = pool->bo != NULL;
   const uint64_t saved_used_bytes = pool->used_bytes;
   const uint64_t saved_next_chunk_size = pool->next_chunk_size;
   const bool saved_has_freed_sets = pool->has_freed_sets;
   const uint64_t saved_linear_offset =
      saved_cur_chunk == 0
         ? pool->linear_offset
         : (saved_cur_chunk <= saved_extra_chunks
               ? hk_descriptor_pool_extra_chunk(pool, saved_cur_chunk - 1)
                    ->linear_offset
               : 0);

   struct hk_descriptor_set *set = NULL;
   struct hk_desc_flush_batch flush_batch = {0};

   const VkDescriptorSetVariableDescriptorCountAllocateInfo *var_desc_count =
      vk_find_struct_const(
         pAllocateInfo->pNext,
         DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);

   /* allocate a set of buffers for each shader to contain descriptors */
   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(hk_descriptor_set_layout, layout,
                     pAllocateInfo->pSetLayouts[i]);
      if (!layout) {
         result = vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
         break;
      }
      /* If descriptorSetCount is zero or this structure is not included in
       * the pNext chain, then the variable lengths are considered to be zero.
       */
      const uint32_t variable_count =
         var_desc_count && i < var_desc_count->descriptorSetCount &&
         var_desc_count->pDescriptorCounts
            ? var_desc_count->pDescriptorCounts[i]
            : 0;

      result = hk_descriptor_set_create(dev, pool, layout, variable_count,
                                        &flush_batch, &set);
      if (result != VK_SUCCESS)
         break;

      pDescriptorSets[i] = hk_descriptor_set_to_handle(set);
   }

   if (result == VK_SUCCESS) {
      hk_desc_flush_finish(&flush_batch);
   } else {
      for (uint32_t j = 0; j < i; j++) {
         VK_FROM_HANDLE(hk_descriptor_set, rolled, pDescriptorSets[j]);
         if (rolled)
            hk_descriptor_set_destroy(dev, pool, rolled, false, true);
      }
      if (pool->linear) {
         if (saved_had_chunk0 && pool->bo) {
            if (saved_cur_chunk == 0) {
               if (pool->linear_offset > saved_linear_offset) {
                  const uint64_t end = MIN2(pool->linear_offset, pool->bo->size);
                  if (end > pool->dirty_offset)
                     pool->dirty_offset = end;
               }
               pool->linear_offset = saved_linear_offset;
            }
         }
         for (uint32_t idx = saved_cur_chunk > 0 ? saved_cur_chunk - 1 : 0;
              idx < saved_extra_chunks; idx++) {
            struct hk_descriptor_pool_chunk *chunk =
               hk_descriptor_pool_extra_chunk(pool, idx);
            const uint64_t base_off =
               (idx + 1 == saved_cur_chunk) ? saved_linear_offset : 0;
            if (chunk->bo && chunk->linear_offset > base_off) {
               const uint64_t end = MIN2(chunk->linear_offset, chunk->bo->size);
               if (end > chunk->dirty_offset)
                  chunk->dirty_offset = end;
            }
            chunk->linear_offset = base_off;
         }
         pool->cur_chunk = saved_cur_chunk;
         pool->used_bytes = saved_used_bytes;
      }

      /* Release any chunks newly created during this failed allocation batch. */
      const uint32_t cur_extra_chunks =
         hk_descriptor_pool_extra_chunk_count(pool);
      for (uint32_t idx = saved_extra_chunks; idx < cur_extra_chunks; idx++) {
         hk_descriptor_pool_chunk_destroy(
            dev, pool, hk_descriptor_pool_extra_chunk(pool, idx));
      }
      pool->extra_chunks.size =
         saved_extra_chunks * sizeof(struct hk_descriptor_pool_chunk *);
      if (!saved_had_chunk0 && pool->bo)
         hk_descriptor_pool_destroy_chunk0(dev, pool);
      pool->next_chunk_size = saved_next_chunk_size;
      pool->has_freed_sets = saved_has_freed_sets;
      if (flush_batch.flushed)
         hk_desc_note_unfence_flush();
      for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
         pDescriptorSets[i] = VK_NULL_HANDLE;
      }
   }
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_FreeDescriptorSets(VkDevice device, VkDescriptorPool descriptorPool,
                      uint32_t descriptorSetCount,
                      const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_descriptor_pool, pool, descriptorPool);
   if (!dev || !pool || !pDescriptorSets)
      return VK_SUCCESS;

   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(hk_descriptor_set, set, pDescriptorSets[i]);

      if (set)
         hk_descriptor_set_destroy(dev, pool, set, true, true);
   }
   hk_descriptor_pool_reclaim_empty_chunks(dev, pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
hk_DestroyDescriptorPool(VkDevice device, VkDescriptorPool _pool,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_descriptor_pool, pool, _pool);

   if (!dev || !pool)
      return;

   hk_destroy_descriptor_pool(dev, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_ResetDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool,
                       VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(hk_device, dev, device);
   VK_FROM_HANDLE(hk_descriptor_pool, pool, descriptorPool);
   if (!dev || !pool)
      return VK_SUCCESS;

   bool bump_uab = pool->update_after_bind;
   if (pool->linear && pool->recycle_sets && !pool->has_dynamic_sets) {
      bump_uab |= pool->has_uab_sets;
      list_for_each_entry(struct hk_descriptor_set, set, &pool->sets, link) {
         if (unlikely(bump_uab)) {
            __atomic_store_n(&set->alloc_id, 0, __ATOMIC_SEQ_CST);
            __atomic_fetch_add(&set->uab_cs_img_gen, 1, __ATOMIC_SEQ_CST);
            __atomic_add_fetch(&set->buf_update_gen, 1, __ATOMIC_SEQ_CST);
            __atomic_add_fetch(&set->uab_vs_img_gen, 1, __ATOMIC_SEQ_CST);
            __atomic_add_fetch(&set->uab_cs_storage_img_gen, 1, __ATOMIC_SEQ_CST);
         } else {
            __atomic_store_n(&set->alloc_id, 0, __ATOMIC_RELAXED);
         }
      }
      /* Nothing of a set has to end now, so leave the objects alone. */
      list_splice(&pool->sets, &pool->free_sets);
      list_inithead(&pool->sets);
   } else {
      list_for_each_entry_safe(struct hk_descriptor_set, set, &pool->sets, link)
         hk_descriptor_set_destroy(dev, pool, set, true, false);
   }
   if (bump_uab)
      hk_uab_bump_both_gens(dev);
   hk_descriptor_pool_drop_layouts(dev, pool);
   pool->has_dynamic_sets = false;
   pool->has_uab_sets = false;
   pool->used_bytes = 0;
   pool->has_freed_sets = false;
   pool->cur_chunk = 0;
   pool->chunk0_used_bytes = 0;
   pool->chunk0_used_since_reset = false;
   if (!pool->linear) {
      util_vma_heap_finish(&pool->heap);
      if (pool->bo && pool->bo->va && pool->bo->size > 0)
         util_vma_heap_init(&pool->heap, pool->bo->va->addr, pool->bo->size);
      else
         util_vma_heap_init(&pool->heap, 0, 0);
   } else if (pool->bo) {
      const uint64_t used = MIN2(pool->linear_offset, pool->bo->size);
      const uint64_t clean_len = MAX2(used, pool->dirty_offset);
      if (bump_uab && clean_len > 0 &&
          agx_chip_agx3_path(dev->dev.chip) && pool->mapped_ptr) {
         /* UAB sets cannot defer allocation-time eviction into uncleaned_span
          * without racing concurrent updaters, so bulk-zero and evict linear
          * UAB pools once at reset (still deferring the fence) instead of
          * issuing a separate dc civac on every subsequent UAB allocation. */
         memset(pool->mapped_ptr, 0, clean_len);
         if ((pool->bo->flags & AGX_BO_WRITEBACK) && util_has_cache_ops()) {
            util_flush_inval_range_no_fence(pool->mapped_ptr, clean_len);
            hk_desc_note_unfence_flush();
         }
         pool->dirty_offset = 0;
      } else {
         pool->dirty_offset = clean_len;
      }
   }
   pool->linear_offset = 0;

   /* Keep extra chunks that were touched during the just-finished cycle warm
    * for steady-state zero-BO-churn resets; reclaim any extra chunks that went
    * an entire cycle idle (e.g. after a loading spike). */
   const uint32_t extra_count = hk_descriptor_pool_extra_chunk_count(pool);
   if (extra_count > 0) {
      struct hk_descriptor_pool_chunk **chunks = pool->extra_chunks.data;
      uint32_t dst = 0;
      bool freed_any = false;
      for (uint32_t i = 0; i < extra_count; i++) {
         struct hk_descriptor_pool_chunk *chunk = chunks[i];
         if (!chunk->used_since_reset) {
            hk_descriptor_pool_chunk_destroy(dev, pool, chunk);
            freed_any = true;
            continue;
         }
         chunk->used_bytes = 0;
         chunk->used_since_reset = false;
         if (!pool->linear) {
            util_vma_heap_finish(&chunk->heap);
            if (chunk->bo && chunk->bo->va && chunk->bo->size > 0)
               util_vma_heap_init(&chunk->heap, chunk->bo->va->addr,
                                  chunk->bo->size);
            else
               util_vma_heap_init(&chunk->heap, 0, 0);
         } else if (chunk->bo) {
            const uint64_t used = MIN2(chunk->linear_offset, chunk->bo->size);
            const uint64_t clean_len = MAX2(used, chunk->dirty_offset);
            if (bump_uab && clean_len > 0 &&
                agx_chip_agx3_path(dev->dev.chip) && chunk->mapped_ptr) {
               memset(chunk->mapped_ptr, 0, clean_len);
               if ((chunk->bo->flags & AGX_BO_WRITEBACK) &&
                   util_has_cache_ops()) {
                  util_flush_inval_range_no_fence(chunk->mapped_ptr, clean_len);
                  hk_desc_note_unfence_flush();
               }
               chunk->dirty_offset = 0;
            } else {
               chunk->dirty_offset = clean_len;
            }
         }
         chunk->linear_offset = 0;
         chunks[dst++] = chunk;
      }
      pool->extra_chunks.size = dst * sizeof(struct hk_descriptor_pool_chunk *);
      if (freed_any)
         hk_descriptor_pool_recalibrate_next_chunk(pool);
   }

   return VK_SUCCESS;
}

struct hk_byte_span {
   uint32_t start;
   uint32_t end;
};

static bool
hk_template_check_full_cover(
   const struct hk_descriptor_set_layout *layout,
   const struct vk_descriptor_update_template *template)
{
   if (!layout || !layout->layout_id || !template ||
       template->type != VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET)
      return false;

   if (layout->non_variable_descriptor_buffer_size == 0 ||
       layout->has_immutable_samplers || layout->has_variable_binding ||
       layout->has_mutable_binding || !layout->pad_holes_complete ||
       (layout->vk.flags &
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT))
      return false;

   const uint64_t aligned_set_size =
      align64(layout->non_variable_descriptor_buffer_size,
              HK_MIN_UBO_ALIGNMENT);
   if (aligned_set_size == 0 || aligned_set_size > UINT32_MAX)
      return false;
   const uint32_t set_size = (uint32_t)aligned_set_size;

   const uint32_t max_spans =
      (uint32_t)layout->pad_hole_count + template->entry_count;
   if (max_spans < template->entry_count)
      return false;

   struct hk_byte_span stack_spans[64];
   struct hk_byte_span *spans = stack_spans;
   if (max_spans > ARRAY_SIZE(stack_spans)) {
      spans = malloc((size_t)max_spans * sizeof(*spans));
      if (!spans)
         return false;
   }

   uint32_t span_count = 0;
   for (uint8_t h = 0; h < layout->pad_hole_count; ++h) {
      const uint32_t hs = layout->pad_holes[h].offset;
      const uint32_t he = hs + layout->pad_holes[h].size;
      if (he < hs || he > set_size) {
         if (spans != stack_spans)
            free(spans);
         return false;
      }
      spans[span_count++] = (struct hk_byte_span){.start = hs, .end = he};
   }

   const uint32_t sampled_stride =
      hk_sampled_image_descriptor_layout(layout->descriptor_generation).stride;

   for (uint32_t i = 0; i < template->entry_count; ++i) {
      const struct vk_descriptor_template_entry *entry = &template->entries[i];
      if (entry->array_count == 0)
         continue;
      if (entry->binding >= layout->binding_count) {
         if (spans != stack_spans)
            free(spans);
         return false;
      }
      const struct hk_descriptor_set_binding_layout *b =
         &layout->binding[entry->binding];
      if (entry->type != b->type) {
         if (spans != stack_spans)
            free(spans);
         return false;
      }
      if (vk_descriptor_type_is_dynamic(entry->type))
         continue;
      if (b->stride == 0 ||
          (uint64_t)entry->array_element + entry->array_count > b->array_size) {
         if (spans != stack_spans)
            free(spans);
         return false;
      }

      bool exact_stride = false;
      switch (entry->type) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         exact_stride = (b->stride == sampled_stride);
         break;
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         exact_stride = (b->stride <= HK_MAX_DESCRIPTOR_SIZE);
         break;
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         exact_stride = (b->stride == sizeof(struct hk_buffer_address));
         break;
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         exact_stride = (b->stride == sizeof(struct hk_storage_buffer_address));
         break;
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
         exact_stride = (b->stride == sizeof(uint64_t));
         break;
      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         exact_stride = (b->stride == 1);
         break;
      default:
         exact_stride = false;
         break;
      }
      if (!exact_stride) {
         if (spans != stack_spans)
            free(spans);
         return false;
      }

      const uint64_t s64 =
         (uint64_t)b->offset + (uint64_t)entry->array_element * b->stride;
      const uint64_t e64 = s64 + (uint64_t)entry->array_count * b->stride;
      if (e64 < s64 || e64 > layout->non_variable_descriptor_buffer_size) {
         if (spans != stack_spans)
            free(spans);
         return false;
      }
      spans[span_count++] =
         (struct hk_byte_span){.start = (uint32_t)s64, .end = (uint32_t)e64};
   }

   for (uint32_t i = 1; i < span_count; ++i) {
      const struct hk_byte_span key = spans[i];
      uint32_t j = i;
      while (j > 0 && spans[j - 1].start > key.start) {
         spans[j] = spans[j - 1];
         j--;
      }
      spans[j] = key;
   }

   uint32_t covered = 0;
   bool full = true;
   for (uint32_t i = 0; i < span_count; ++i) {
      if (spans[i].start > covered) {
         full = false;
         break;
      }
      if (spans[i].end > covered)
         covered = spans[i].end;
   }

   if (spans != stack_spans)
      free(spans);
   return full && covered == set_size;
}

VKAPI_ATTR VkResult VKAPI_CALL
hk_CreateDescriptorUpdateTemplate(
   VkDevice _device, const VkDescriptorUpdateTemplateCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkDescriptorUpdateTemplate *pDescriptorUpdateTemplate)
{
   VkResult result = vk_common_CreateDescriptorUpdateTemplate(
      _device, pCreateInfo, pAllocator, pDescriptorUpdateTemplate);
   if (result != VK_SUCCESS)
      return result;

   if (pCreateInfo &&
       pCreateInfo->templateType ==
          VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET &&
       pCreateInfo->descriptorSetLayout != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(hk_descriptor_set_layout, layout,
                     pCreateInfo->descriptorSetLayout);
      VK_FROM_HANDLE(vk_descriptor_update_template, template,
                     *pDescriptorUpdateTemplate);
      if (hk_template_check_full_cover(layout, template))
         template->driver_full_cover_layout_id = layout->layout_id;
   }

   return VK_SUCCESS;
}

static ALWAYS_INLINE bool
hk_descriptor_set_write_template(
   struct hk_descriptor_set *set,
   const struct vk_descriptor_update_template *template, const void *data,
   bool is_push, struct hk_desc_flush_batch *flush_batch, bool *push_dirty)
{
   if (!set || !set->layout || !template || !data)
      return false;

   const bool full_cover =
      !is_push && template->driver_full_cover_layout_id != 0 &&
      template->driver_full_cover_layout_id == set->layout->layout_id &&
      set->mapped_ptr != NULL && set->size > 0 &&
      set->size == align64(set->layout->non_variable_descriptor_buffer_size,
                           HK_MIN_UBO_ALIGNMENT);

   if (!is_push) {
      const uint32_t zlen =
         __atomic_load_n(&set->pending_zero_len, __ATOMIC_RELAXED);
      if (unlikely(zlen != 0)) {
         if (likely(full_cover)) {
            assert(zlen != HK_DESC_PENDING_ZERO_IN_PROGRESS);
            __atomic_store_n(&set->pending_zero_len, 0, __ATOMIC_RELAXED);
            const uint32_t clamped = MIN2(zlen, set->size);
            const uint8_t hole_count = set->layout->pad_hole_count;
            for (uint8_t h = 0; h < hole_count; ++h) {
               const uint32_t hoff = set->layout->pad_holes[h].offset;
               if (hoff >= clamped)
                  break;
               const uint32_t hlen =
                  MIN2(set->layout->pad_holes[h].size, clamped - hoff);
               memset((uint8_t *)set->mapped_ptr + hoff, 0, hlen);
            }
         } else {
            hk_descriptor_set_materialize_zero_exclusive(set);
         }
      }
   }

   const bool set_is_uab = !is_push && hk_descriptor_set_is_uab(set);
   bool active_uab_samp = false, active_uab_res = false;
   bool updated = false;
   bool did_bo_write = false;
   bool has_uncleaned = false;
   bool full_uncleaned_flush = full_cover;
   const bool track_dirty_flush =
      !is_push && flush_batch != NULL && set->cpu_cached &&
      set->mapped_ptr != NULL && !full_cover;
   uint32_t dirty_min = UINT32_MAX;
   uint32_t dirty_max = 0;

   if (!is_push && flush_batch && set->cpu_cached) {
      const uint64_t uspan =
         __atomic_load_n(&set->uncleaned_span, __ATOMIC_RELAXED);
      if (uspan) {
         has_uncleaned = true;
         if (!full_uncleaned_flush) {
            full_uncleaned_flush =
               !set->update_after_bind && set->size > 0 &&
               uspan == hk_desc_uncleaned_pack(0, set->size);
         }
      }
   }
   for (uint32_t i = 0; i < template->entry_count; i++) {
      const struct vk_descriptor_template_entry *entry = &template->entries[i];
      if (entry->array_count == 0 ||
          entry->binding >= set->layout->binding_count)
         continue;

      uint32_t span_off = 0, span_len = 0;
      uint8_t prev[512];
      bool track_span = false;
      const bool skip_push_entry =
         is_push &&
         (entry->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          entry->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
          (entry->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK &&
           set->layout->binding[entry->binding].stride != 1));
      if (push_dirty && !*push_dirty && !skip_push_entry) {
         if (hk_push_write_span(set->layout, entry->binding,
                                entry->array_element, entry->array_count,
                                entry->type, &span_off, &span_len) &&
             span_len <= sizeof(prev)) {
            if (span_len > 0) {
               memcpy(prev, (const uint8_t *)set->mapped_ptr + span_off,
                      span_len);
               track_span = true;
            }
         } else {
            *push_dirty = true;
         }
      }

      if (set->storage_backings &&
          entry->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
          entry->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
          ((uint64_t)entry->array_element + entry->array_count >
              set->layout->binding[entry->binding].array_size ||
           ordinary_storage_binding(set, entry->binding))) {
         hk_invalidate_storage_backings(set);
      }

      if (set_is_uab) {
         bool uab_samp = false, uab_res = false;
         const struct hk_descriptor_set_binding_layout *b =
            &set->layout->binding[entry->binding];
         hk_uab_desc_type_gens(entry->type, &uab_samp, &uab_res);
         hk_uab_desc_type_gens(b->type, &uab_samp, &uab_res);
         if ((uint64_t)entry->array_element + entry->array_count >
             b->array_size) {
            uab_samp = true;
            uab_res = true;
            if (set->layout->has_uab_cs_images) {
               hk_uab_cs_img_mark_unsafe(set);
               hk_uab_cs_storage_img_mark_unsafe(set);
            }
            if (set->layout->has_uab_vs_images)
               hk_uab_vs_img_mark_unsafe(set);
         }
         const bool begin_samp = uab_samp && !active_uab_samp;
         const bool begin_res = uab_res && !active_uab_res;
         if (begin_samp || begin_res) {
            hk_uab_write_begin((struct hk_device *)set->base.device, begin_samp,
                               begin_res);
            active_uab_samp |= begin_samp;
            active_uab_res |= begin_res;
         }
      }

      bool did_entry = true;
      uint32_t flush_count = entry->array_count;
      switch (entry->type) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         if (likely(entry->array_count == 1) &&
             likely(write_sampled_image_view_desc_single_fast(
                set,
                (const VkDescriptorImageInfo *)((const uint8_t *)data +
                                                entry->offset),
                entry->binding, entry->array_element, entry->type)))
            break;
         write_sampled_image_view_desc_array(
            set, (const uint8_t *)data + entry->offset, entry->stride,
            entry->binding, entry->array_element, entry->array_count,
            entry->type);
         break;

      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         write_storage_image_view_desc_array(
            set, (const uint8_t *)data + entry->offset, entry->stride,
            entry->binding, entry->array_element, entry->array_count);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         write_buffer_view_desc_array(
            set, (const uint8_t *)data + entry->offset, entry->stride,
            entry->binding, entry->array_element, entry->array_count,
            entry->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         if (likely(entry->array_count == 1)) {
            write_buffer_desc(
               set, (const void *)((const uint8_t *)data + entry->offset),
               entry->binding, entry->array_element,
               entry->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
         } else {
            write_buffer_desc_array(
               set, (const uint8_t *)data + entry->offset, entry->stride,
               entry->binding, entry->array_element, entry->array_count,
               entry->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
         }
         break;

      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         if (is_push) {
            did_entry = false;
            break;
         }
         write_dynamic_buffer_desc_array(
            set, (const uint8_t *)data + entry->offset, entry->stride,
            entry->binding, entry->array_element, entry->array_count,
            entry->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
         flush_count = 0;
         break;

      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
         write_accel_struct_desc_array(
            set, (const uint8_t *)data + entry->offset, entry->stride,
            entry->binding, entry->array_element, entry->array_count);
         break;

      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         if (set->layout->binding[entry->binding].stride != 1) {
            did_entry = false;
            break;
         }
         write_desc(set, entry->binding, entry->array_element,
                    (const uint8_t *)data + entry->offset, entry->array_count);
         break;

      default:
         did_entry = false;
         break;
      }

      if (track_span &&
          memcmp(prev, (const uint8_t *)set->mapped_ptr + span_off,
                 span_len) != 0)
         *push_dirty = true;

      if (did_entry) {
         if (likely(flush_count > 0)) {
            did_bo_write = true;
            if (track_dirty_flush && !full_uncleaned_flush) {
               const struct hk_descriptor_set_binding_layout *fb =
                  &set->layout->binding[entry->binding];
               const uint32_t fstride = fb->stride;
               if (likely(fstride > 0)) {
                  const uint64_t off64 =
                     (uint64_t)fb->offset +
                     (uint64_t)entry->array_element * fstride;
                  if (likely(off64 < set->size)) {
                     const uint32_t off = (uint32_t)off64;
                     const uint64_t fspan = (uint64_t)flush_count * fstride;
                     const uint32_t end =
                        off +
                        (uint32_t)MIN2((uint64_t)(set->size - off), fspan);
                     if (dirty_min == UINT32_MAX) {
                        dirty_min = off;
                        dirty_max = end;
                     } else if (likely((off <= dirty_max && end >= dirty_min) ||
                                       (off > dirty_max &&
                                        off - dirty_max <= 128u) ||
                                       (dirty_min > end &&
                                        dirty_min - end <= 128u))) {
                        dirty_min = MIN2(dirty_min, off);
                        dirty_max = MAX2(dirty_max, end);
                     } else {
                        hk_desc_flush_range(
                           flush_batch, set,
                           (uint8_t *)set->mapped_ptr + dirty_min,
                           dirty_max - dirty_min);
                        dirty_min = off;
                        dirty_max = end;
                     }
                  }
               }
            }
         }
         updated = true;
      }
   }

   if (!is_push && did_bo_write && flush_batch && set->cpu_cached) {
      if (full_cover) {
         if (unlikely(has_uncleaned))
            __atomic_store_n(&set->uncleaned_span, 0, __ATOMIC_RELAXED);
         hk_desc_flush_range(flush_batch, set, set->mapped_ptr, set->size);
      } else {
         if (dirty_min < dirty_max) {
            hk_desc_flush_range(flush_batch, set,
                                (uint8_t *)set->mapped_ptr + dirty_min,
                                dirty_max - dirty_min);
         }
         if (has_uncleaned)
            hk_desc_flush_uncleaned_into_batch(flush_batch, set);
      }
   }

   if (active_uab_samp || active_uab_res)
      hk_uab_write_end((struct hk_device *)set->base.device, active_uab_samp,
                       active_uab_res);

   return updated;
}

VKAPI_ATTR void VKAPI_CALL
hk_UpdateDescriptorSetWithTemplate(
   VkDevice device, VkDescriptorSet descriptorSet,
   VkDescriptorUpdateTemplate descriptorUpdateTemplate, const void *pData)
{
   VK_FROM_HANDLE(hk_descriptor_set, set, descriptorSet);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  descriptorUpdateTemplate);

   struct hk_desc_flush_batch flush_batch = {0};
   if (hk_descriptor_set_write_template(set, template, pData, false,
                                        &flush_batch, NULL)) {
      hk_desc_flush_finish(&flush_batch);
      p_atomic_inc(&set->update_seq);
   }
}

bool
hk_push_descriptor_set_update_template(
   struct hk_push_descriptor_set *push_set,
   struct hk_descriptor_set_layout *layout,
   const struct vk_descriptor_update_template *template, const void *data)
{
   struct hk_descriptor_set tmp_set;
   bool hash_changed = false;
   const struct hk_push_update_coverage want =
      hk_push_needed_coverage(push_set, layout, &hash_changed);
   const struct hk_push_update_coverage cov =
      hk_push_template_coverage(layout, want, template, data);
   if (!hk_push_descriptor_set_begin(push_set, layout, &tmp_set, hash_changed,
                                     cov))
      return false;

   hk_descriptor_set_write_template(&tmp_set, template, data, true, NULL,
                                    &push_set->data_dirty);
   hk_push_descriptor_set_commit(push_set, &tmp_set);
   return true;
}

/*
 * VK_EXT_descriptor_buffer. A descriptor written here is byte for byte what
 * vkUpdateDescriptorSets() writes for the same resource, so the shaders read
 * descriptor buffers exactly like pool sets: the writers above run on a
 * one-binding layout whose stride is the descriptor size of the type
 * (hk_descriptor_buffer_size()), over the caller's memory.
 */
static inline void
hk_get_descriptor_zero_tail(void *dst, size_t written, size_t dataSize)
{
   if (written < dataSize)
      memset((uint8_t *)dst + written, 0, dataSize - written);
}

static size_t
hk_get_sampled_descriptor_fallback(struct hk_device *dev,
                                   VkDescriptorType type,
                                   const VkDescriptorImageInfo *info,
                                   size_t dataSize, void *pDescriptor)
{
   const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
   const struct hk_sampled_image_descriptor_layout native =
      hk_sampled_image_descriptor_layout(generation);
   const unsigned tex_size = hk_texture_descriptor_size(generation);
   const bool direct_copy =
      native.texture == offsetof(struct hk_sampled_image_descriptor, tex) &&
      native.sampler == offsetof(struct hk_sampled_image_descriptor, sw) &&
      native.stride == sizeof(struct hk_sampled_image_descriptor);

   struct hk_descriptor_set_layout layout = {
      .descriptor_generation = generation,
      .native_sampler_indices = agx_chip_agx3_path(dev->dev.chip),
      .border_swizzle_from_image =
         agx_chip_has_border_color_swizzle_from_image(dev->dev.chip),
      .sampler_lod_bias_in_desc =
         !agx_chip_sampler_has_lod_bias(dev->dev.chip),
   };
   struct hk_descriptor_set_binding_layout binding = {
      .type = type,
      .array_size = 1,
      .stride = hk_descriptor_buffer_size(&dev->dev, type),
   };
   return write_sampled_image_view_desc_general(
      &layout, &binding, generation, native, tex_size, direct_copy, info, 0,
      type, pDescriptor, MIN2(dataSize, UINT32_MAX));
}

void
hk_get_descriptor(struct hk_device *dev,
                  const VkDescriptorGetInfoEXT *pDescriptorInfo,
                  size_t dataSize, void *pDescriptor,
                  bool track_desc_buffer_samplers)
{
   if (!dev || !pDescriptorInfo || !pDescriptor || dataSize == 0)
      return;

   const VkDescriptorType type = pDescriptorInfo->type;

   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: {
      const VkDescriptorAddressInfoEXT *info =
         pDescriptorInfo->data.pUniformBuffer;
      /* A null buffer is based at the zero page (hk_buffer_addr_range()). */
      struct hk_buffer_address desc = {
         .base_addr = AGX_ZERO_PAGE_ADDRESS,
      };
      if (info != NULL && info->address != 0 && info->range != 0) {
         hk_device_memory_note_qcopy_gpu_bound_addr(dev, info->address);
         desc = (struct hk_buffer_address){
            .base_addr = info->address,
            .size = (uint32_t)MIN2(info->range, (uint64_t)UINT32_MAX),
         };
      }
      if (likely(sizeof(desc) <= dataSize)) {
         memcpy(pDescriptor, &desc, sizeof(desc));
         hk_get_descriptor_zero_tail(pDescriptor, sizeof(desc), dataSize);
      } else {
         memset(pDescriptor, 0, dataSize);
      }
      return;
   }

   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      const VkDescriptorAddressInfoEXT *info =
         pDescriptorInfo->data.pStorageBuffer;
      /* A null buffer is based at the zero page (hk_buffer_addr_range()). */
      struct hk_storage_buffer_address desc = {
         .base.base_addr = AGX_ZERO_PAGE_ADDRESS,
      };
      if (info != NULL && info->address != 0 && info->range != 0) {
         hk_cover_address_write(dev, info->address, info->range);
         hk_device_memory_note_qcopy_gpu_bound_addr(dev, info->address);
         desc = (struct hk_storage_buffer_address){
            .base = {
               .base_addr = info->address,
               .size = (uint32_t)MIN2(info->range, (uint64_t)UINT32_MAX),
               .sparse_map_page = hk_sparse_map_page_at(dev, info->address),
            },
            .size64 = info->range,
         };
      }
      if (likely(sizeof(desc) <= dataSize)) {
         memcpy(pDescriptor, &desc, sizeof(desc));
         hk_get_descriptor_zero_tail(pDescriptor, sizeof(desc), dataSize);
      } else {
         memset(pDescriptor, 0, dataSize);
      }
      return;
   }

   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
      uint64_t addr = pDescriptorInfo->data.accelerationStructure;
      if (addr && dev->m5_native_as)
         addr = addr <= UINT64_MAX - 1023 ? ALIGN_POT(addr, UINT64_C(1024)) : 0;
      if (likely(sizeof(addr) <= dataSize)) {
         memcpy(pDescriptor, &addr, sizeof(addr));
         hk_get_descriptor_zero_tail(pDescriptor, sizeof(addr), dataSize);
      } else {
         memset(pDescriptor, 0, dataSize);
      }
      return;
   }

   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
      VkDescriptorImageInfo sampler_info;
      const VkDescriptorImageInfo *info;
      if (type == VK_DESCRIPTOR_TYPE_SAMPLER) {
         sampler_info = (VkDescriptorImageInfo){
            .sampler = pDescriptorInfo->data.pSampler
                          ? *pDescriptorInfo->data.pSampler
                          : VK_NULL_HANDLE,
         };
         info = &sampler_info;
      } else if (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
         info = pDescriptorInfo->data.pCombinedImageSampler;
      } else if (type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
         info = pDescriptorInfo->data.pSampledImage;
      } else {
         info = pDescriptorInfo->data.pInputAttachmentImage;
      }

      const struct hk_image_view *view =
         (type != VK_DESCRIPTOR_TYPE_SAMPLER && info &&
          info->imageView != VK_NULL_HANDLE)
            ? hk_image_view_from_handle(info->imageView)
            : NULL;
      const struct hk_sampler *sampler =
         ((type == VK_DESCRIPTOR_TYPE_SAMPLER ||
           type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) &&
          info && info->sampler != VK_NULL_HANDLE)
            ? hk_sampler_from_handle(info->sampler)
            : NULL;

      if (track_desc_buffer_samplers && sampler) {
         if (unlikely(sampler->minmax_flags)) {
            struct hk_physical_device *pdev = hk_device_physical(dev);
            if (!__atomic_exchange_n(&pdev->minmax_desc_buffer_used, 1u,
                                     __ATOMIC_ACQ_REL)) {
               __atomic_fetch_add(&pdev->minmax_desc_update_gen, 1u,
                                  __ATOMIC_ACQ_REL);
            }
         }
         const uint8_t border_flags =
            hk_sampler_border_flags(sampler, type, view);
         if (unlikely(border_flags)) {
            struct hk_physical_device *pdev = hk_device_physical(dev);
            const uint32_t prev = __atomic_fetch_or(
               &pdev->border_desc_buffer_used, border_flags, __ATOMIC_ACQ_REL);
            if ((prev & border_flags) != border_flags) {
               __atomic_fetch_add(&pdev->border_desc_update_gen, 1u,
                                  __ATOMIC_ACQ_REL);
            }
         }
      }

      if (view && view->vk.image) {
         const struct hk_image *img =
            container_of(view->vk.image, struct hk_image, vk);
         if (unlikely(img->alias_fd))
            hk_image_promote_alias_fd(dev, img);
      }

      const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
      size_t written = 0;
      if (likely(generation == 9 || generation == 10)) {
         struct hk_native_texture_descriptor null_tex;
         const struct hk_native_texture_descriptor *null_tex_ptr = NULL;
         if (type == VK_DESCRIPTOR_TYPE_SAMPLER &&
             hk_set_null_native_texture(generation, &null_tex))
            null_tex_ptr = &null_tex;

         if (likely(write_sampled_image_view_desc_agx3_single(
                generation, agx_chip_agx3_path(dev->dev.chip),
                agx_chip_has_border_color_swizzle_from_image(dev->dev.chip),
                view, sampler, type, null_tex_ptr, pDescriptor,
                MIN2(dataSize, UINT32_MAX), &written))) {
            hk_get_descriptor_zero_tail(pDescriptor, written, dataSize);
            return;
         }
      }

      written = hk_get_sampled_descriptor_fallback(dev, type, info, dataSize,
                                                   pDescriptor);
      hk_get_descriptor_zero_tail(pDescriptor, written, dataSize);
      return;
   }

   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
      const struct hk_image_view *view =
         (pDescriptorInfo->data.pStorageImage &&
          pDescriptorInfo->data.pStorageImage->imageView != VK_NULL_HANDLE)
            ? hk_image_view_from_handle(
                 pDescriptorInfo->data.pStorageImage->imageView)
            : NULL;
      if (view && view->vk.image) {
         struct hk_image *img =
            container_of(view->vk.image, struct hk_image, vk);
         if (unlikely(img->alias_fd))
            hk_image_promote_alias_fd(dev, img);
         if (unlikely(!(view->vk.create_flags &
                        VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA) &&
                      img->sparse_lazy_storage_ro &&
                      __atomic_load_n(&img->sparse_ro_only,
                                      __ATOMIC_ACQUIRE) != 0)) {
            hk_sparse_alias_promote_image_rw(dev, img);
         }
      }
      const unsigned generation = agx_chip_descriptor_generation(dev->dev.chip);
      const struct hk_storage_image_descriptor_layout native =
         hk_storage_image_descriptor_layout(generation);
      const unsigned tex_size = hk_texture_descriptor_size(generation);
      const unsigned pbe_size = hk_pbe_descriptor_size(generation);
      const bool is_agx3 = hk_descriptor_generation_is_agx3(generation);
      const uint32_t stride = hk_descriptor_buffer_size(&dev->dev, type);
      const uint32_t write_size = MIN2(stride, HK_MAX_DESCRIPTOR_SIZE);
      const struct hk_storage_desc_layout_info ctx = {
         .generation = generation,
         .native = native,
         .tex_size = tex_size,
         .pbe_size = pbe_size,
         .stride = stride,
         .write_size = write_size,
         .native_pbe_hw = hk_native_pbe_hardware_supported(generation),
         .native_pbe = hk_native_pbe_supported(generation),
         .is_agx3 = is_agx3,
         .full_agx3_record =
            write_size == HK_MAX_DESCRIPTOR_SIZE &&
            stride >= HK_MAX_DESCRIPTOR_SIZE &&
            native.texture == 0 && tex_size == 32 &&
            native.pbe == 32 && pbe_size == 32,
      };
      const size_t written = write_storage_image_view_desc_one(
         &ctx, view, pDescriptor, MIN2(dataSize, UINT32_MAX));
      hk_get_descriptor_zero_tail(pDescriptor, written, dataSize);
      return;
   }

   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
      const bool storage = (type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
      const VkDescriptorAddressInfoEXT *info =
         storage ? pDescriptorInfo->data.pStorageTexelBuffer
                 : pDescriptorInfo->data.pUniformTexelBuffer;
      const size_t record_size =
         agx_chip_agx3_path(dev->dev.chip)
            ? AGX_G17P_BUFFER_TEXTURE_DESCRIPTOR_SIZE
            : hk_storage_image_descriptor_layout(
                 agx_chip_descriptor_generation(dev->dev.chip))
                 .stride;
      if (likely(record_size <= dataSize)) {
         if (info && info->address != 0 && info->range != 0)
            hk_device_memory_note_qcopy_gpu_bound_addr(dev, info->address);
         if (storage && info)
            hk_cover_address_write(dev, info->address, info->range);
         hk_texel_buffer_descriptor(dev, info, storage, pDescriptor);
         hk_get_descriptor_zero_tail(pDescriptor, record_size, dataSize);
      } else {
         memset(pDescriptor, 0, dataSize);
      }
      return;
   }

   default:
      memset(pDescriptor, 0, dataSize);
      return;
   }
}

VKAPI_ATTR void VKAPI_CALL
hk_GetDescriptorEXT(VkDevice _device,
                    const VkDescriptorGetInfoEXT *pDescriptorInfo,
                    size_t dataSize, void *pDescriptor)
{
   VK_FROM_HANDLE(hk_device, dev, _device);
   hk_get_descriptor(dev, pDescriptorInfo, dataSize, pDescriptor, true);
}
