/* SPDX-License-Identifier: MIT */
#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xf86drm.h>

#include "hk_buffer.h"
#include "hk_entrypoints.h"
#include "hk_image.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_sparse_alias.h"

extern const agx_device_ops_t agx_device_drm_ops;

static unsigned calls, remaining, kernel_limit, fail_at;
static int fail_errno, vm_sticky_error;
static struct drm_asahi_gem_bind_op *next;

__typeof__(drmIoctl) __wrap_drmIoctl;
int
__wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   if (request == DRM_IOCTL_ASAHI_GET_PARAMS) {
      struct drm_asahi_get_params *p = arg;
      assert(p->param_group == DRM_ASAHI_PARAM_GROUP_VM_STATUS);
      struct drm_asahi_vm_status *st = (void *)(uintptr_t)p->pointer;
      st->error = vm_sticky_error;
      return 0;
   }

   const struct drm_asahi_vm_bind *bind = arg;
   assert(request == DRM_IOCTL_ASAHI_VM_BIND);
   assert(bind->stride == sizeof(*next));
   assert(remaining && bind->num_binds <= remaining);
   if (!next)
      next = (void *)(uintptr_t)bind->userptr;
   assert(bind->userptr == (uintptr_t)next);

   ++calls;
   if (calls == fail_at) {
      errno = fail_errno;
      return -1;
   }

   if (kernel_limit && bind->num_binds > kernel_limit) {
      errno = EINVAL;
      return -1;
   }

   next += bind->num_binds;
   remaining -= bind->num_binds;
   return 0;
}

static void
check_batches(enum agx_chip chip, unsigned count, unsigned limit,
              unsigned expected_calls, unsigned expected_second_calls)
{
   static struct drm_asahi_gem_bind_op ops[32768];
   struct agx_device dev = {.chip = chip};

   next = ops;
   remaining = count;
   kernel_limit = limit;
   calls = fail_at = 0;
   fail_errno = 0;
   vm_sticky_error = 0;
   assert(agx_device_drm_ops.bo_bind(&dev, ops, count) == 0);
   assert(!remaining && calls == expected_calls);

   /* Second identical bind uses cached cap when kernel enforced one. */
   next = ops;
   remaining = count;
   calls = 0;
   assert(agx_device_drm_ops.bo_bind(&dev, ops, count) == 0);
   assert(!remaining && calls == expected_second_calls);
}

static void
check_no_fallback_on_vm_error_or_enomem(void)
{
   static struct drm_asahi_gem_bind_op ops[4097];
   struct agx_device dev = {.chip = AGX_CHIP_G16G, .params = {.features = DRM_ASAHI_FEATURE_VM_STATUS}};

   /* Sticky VM error + EINVAL must not retry in chunks. */
   next = ops;
   remaining = ARRAY_SIZE(ops);
   kernel_limit = 4096;
   calls = fail_at = 0;
   vm_sticky_error = -EIO;
   assert(agx_device_drm_ops.bo_bind(&dev, ops, ARRAY_SIZE(ops)) == -1);
   assert(errno == EINVAL && calls == 1 && remaining == ARRAY_SIZE(ops));
   assert(dev.vm_bind_limit == 0);

   /* Non-EINVAL (e.g. ENOMEM) on oversized bind must not split. */
   next = ops;
   remaining = ARRAY_SIZE(ops);
   kernel_limit = 0;
   vm_sticky_error = 0;
   calls = 0;
   fail_at = 1;
   fail_errno = ENOMEM;
   assert(agx_device_drm_ops.bo_bind(&dev, ops, ARRAY_SIZE(ops)) == -1);
   assert(errno == ENOMEM && calls == 1 && remaining == ARRAY_SIZE(ops));
   assert(dev.vm_bind_limit == 0);
}

static void
check_partial_failure(void)
{
   static struct hk_instance instance;
   static struct hk_physical_device pdev;
   static struct hk_device dev;
   instance.vk.base.client_visible = true;
   list_inithead(&instance.vk.debug_utils.callbacks);
   list_inithead(&instance.vk.debug_report.callbacks);
   pdev.vk.instance = &instance.vk;
   dev.vk.physical = &pdev.vk;
   vk_object_base_init(&dev.vk, &dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   dev.vk.base.client_visible = true;
   dev.dev.chip = AGX_CHIP_G15S;
   dev.dev.ops = agx_device_drm_ops;
   dev.dev.sparse_ro_offset = 1ull << 38;

   /* Reusing one memory page prevents coalescing. Each page adds a
    * writable mapping and its read-only shadow (4098 ops total).
    */
   VkSparseMemoryBind binds[2049] = {0};
   struct agx_va va = {.addr = 0x10000};
   struct agx_bo bo = {.uapi_handle = 42}, fill = {0};
   dev.sparse_fill = &fill;
   struct hk_device_memory memory = {.bo = &bo};
   simple_mtx_init(&memory.shader_reach.lock, mtx_plain);
   struct {
      struct hk_sparse_buffer_map_header header;
      uint32_t bits[DIV_ROUND_UP(ARRAY_SIZE(binds), 32)];
   } map = {0};
   struct agx_bo map_bo = {.dev = &dev.dev, ._map = &map, .size = sizeof(map)};
   struct hk_buffer buffer = {.va = &va,
                              .sparse_map = &map_bo,
                              .sparse_map_entries = ARRAY_SIZE(binds)};
   vk_object_base_init(&dev.vk, &memory.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   vk_object_base_init(&dev.vk, &buffer.vk.base, VK_OBJECT_TYPE_BUFFER);
   for (unsigned i = 0; i < ARRAY_SIZE(binds); ++i) {
      binds[i].memory = hk_device_memory_to_handle(&memory);
      binds[i].resourceOffset = i * 0x4000;
      binds[i].size = 0x4000;
   }
   VkSparseBufferMemoryBindInfo info = {.buffer = hk_buffer_to_handle(&buffer),
                                        .bindCount = ARRAY_SIZE(binds),
                                        .pBinds = binds};
   struct vk_queue_submit submit = {.buffer_bind_count = 1,
                                    .buffer_binds = &info};

   /* Call 1: oversized single ioctl rejected with EINVAL.
    * Call 2: first 4096-op chunk succeeds.
    * Call 3: second 2-op chunk fails with ENOMEM -> AGX_BO_BIND_PARTIAL.
    */
   next = NULL;
   remaining = 2 * ARRAY_SIZE(binds);
   kernel_limit = 4096;
   vm_sticky_error = 0;
   calls = 0;
   fail_at = 3;
   fail_errno = ENOMEM;
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) ==
          VK_ERROR_DEVICE_LOST);
   assert(calls == 3 && remaining == 2);
   assert(vk_device_is_lost(&dev.vk));
   for (unsigned i = 0; i < ARRAY_SIZE(map.bits); ++i)
      assert(map.bits[i] == 0);
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) ==
          VK_ERROR_DEVICE_LOST);
   assert(calls == 3);

   /* Even a partially failed bind may have mapped this allocation. */
   assert(!hk_device_memory_writes_are_recorded(&memory, 0, 0x4000, false));
   simple_mtx_destroy(&memory.shader_reach.lock);
   vk_object_base_finish(&buffer.vk.base);
   vk_object_base_finish(&memory.vk.base);
   vk_object_base_finish(&dev.vk.base);
}

static struct {
   unsigned calls;
   unsigned total_ops;
   unsigned last_count;
   bool fail_next;
   int fail_errno;
   struct drm_asahi_gem_bind_op last_ops[1024];
} rec;

static void
rec_reset(void)
{
   memset(&rec, 0, sizeof(rec));
}

static int
rec_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
            unsigned count)
{
   (void)dev;
   rec.calls++;
   rec.total_ops += count;
   rec.last_count = count;
   const unsigned copy = MIN2(count, (unsigned)ARRAY_SIZE(rec.last_ops));
   if (copy)
      memcpy(rec.last_ops, ops, copy * sizeof(*ops));
   if (rec.fail_next) {
      rec.fail_next = false;
      errno = rec.fail_errno ? rec.fail_errno : ENOMEM;
      return -1;
   }
   return 0;
}

static void
init_rec_device(struct hk_instance *instance, struct hk_physical_device *pdev,
                struct hk_device *dev, struct agx_bo *fill, struct agx_bo *zero)
{
   memset(instance, 0, sizeof(*instance));
   memset(pdev, 0, sizeof(*pdev));
   memset(dev, 0, sizeof(*dev));
   instance->vk.base.client_visible = true;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.instance = &instance->vk;
   dev->vk.physical = &pdev->vk;
   vk_object_base_init(&dev->vk, &dev->vk.base, VK_OBJECT_TYPE_DEVICE);
   dev->vk.base.client_visible = true;
   dev->dev.chip = AGX_CHIP_G17S;
   dev->dev.params.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;
   dev->dev.sparse_ro_offset = UINT64_C(1) << 39;
   dev->dev.ops.bo_bind = rec_bo_bind;
   dev->sparse_fill = fill;
   dev->dev.zero_bo = zero;
   dev->host_alias.dynamic = true;
   simple_mtx_init(&dev->host_alias.lock, mtx_plain);
   simple_mtx_init(&dev->host_alias.cmd_lock, mtx_plain);
   list_inithead(&dev->host_alias.cmd_buffers);
   u_rwlock_init(&dev->host_alias.patch_lock);
   hk_sparse_alias_init(&dev->sparse_alias);
}

static void
fini_rec_device(struct hk_device *dev)
{
   hk_sparse_alias_fini(&dev->sparse_alias);
   u_rwlock_destroy(&dev->host_alias.patch_lock);
   simple_mtx_destroy(&dev->host_alias.cmd_lock);
   simple_mtx_destroy(&dev->host_alias.lock);
   vk_object_base_finish(&dev->vk.base);
}

static void
init_sparse_image(struct hk_device *dev, struct hk_image *image,
                  struct agx_va *va, uint64_t va_addr, struct agx_bo *map_bo,
                  uint32_t **sstt_out, unsigned w, unsigned h, unsigned levels,
                  bool tracked)
{
   memset(image, 0, sizeof(*image));
   vk_object_base_init(&dev->vk, &image->vk.base, VK_OBJECT_TYPE_IMAGE);
   image->vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   image->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   image->plane_count = 1;
   image->vk.create_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;

   struct ail_layout *layout = &image->planes[0].layout;
   *layout = (struct ail_layout){
      .width_px = w,
      .height_px = h,
      .depth_px = 1,
      .levels = levels,
      .sample_count_sa = 1,
      .sparse_residency = true,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   ail_make_miptree(layout);

   *va = (struct agx_va){.addr = va_addr, .size_B = layout->size_B};
   image->planes[0].va = va;
   image->planes[0].sparse_alias_tracked = tracked;

   *sstt_out = calloc(1, layout->sparse_table_size_B);
   assert(*sstt_out != NULL);
   *map_bo = (struct agx_bo){
      .dev = &dev->dev,
      ._map = *sstt_out,
      .size = layout->sparse_table_size_B,
   };
   image->planes[0].sparse_map = map_bo;
}

static void
check_cross_resource_single_batch(void)
{
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo fill = {.uapi_handle = 0xf111};
   struct agx_bo zero = {.uapi_handle = 0x2e00};
   init_rec_device(&instance, &pdev, &dev, &fill, &zero);

   enum {
      NUM_BUFS = 30,
      NUM_OPAQUE_IMGS = 15,
      NUM_TILED_IMGS = 15,
   };

   struct agx_bo backing_bo = {
      .dev = &dev.dev,
      .uapi_handle = 100,
      .size = 256 * AIL_PAGESIZE,
   };
   struct hk_device_memory mem = {.bo = &backing_bo};
   vk_object_base_init(&dev.vk, &mem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);

   struct agx_va buf_vas[NUM_BUFS];
   struct hk_buffer bufs[NUM_BUFS];
   struct {
      struct hk_sparse_buffer_map_header header;
      uint32_t bits[1];
   } buf_maps[NUM_BUFS];
   struct agx_bo buf_map_bos[NUM_BUFS];
   VkSparseMemoryBind buf_page_binds[NUM_BUFS];
   VkSparseBufferMemoryBindInfo buf_infos[NUM_BUFS];

   memset(bufs, 0, sizeof(bufs));
   memset(buf_maps, 0, sizeof(buf_maps));
   memset(buf_map_bos, 0, sizeof(buf_map_bos));
   memset(buf_page_binds, 0, sizeof(buf_page_binds));
   memset(buf_infos, 0, sizeof(buf_infos));

   for (unsigned i = 0; i < NUM_BUFS; ++i) {
      buf_vas[i] = (struct agx_va){
         .addr = UINT64_C(0x1000000) + i * UINT64_C(0x100000),
         .size_B = 4 * AIL_PAGESIZE,
      };
      buf_map_bos[i] = (struct agx_bo){
         .dev = &dev.dev,
         ._map = &buf_maps[i],
         .size = sizeof(buf_maps[i]),
      };
      vk_object_base_init(&dev.vk, &bufs[i].vk.base, VK_OBJECT_TYPE_BUFFER);
      bufs[i].va = &buf_vas[i];
      bufs[i].sparse_map = &buf_map_bos[i];
      bufs[i].sparse_map_entries = 4;
      bufs[i].vk.create_flags =
         VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
         VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
      if ((i & 1) == 0) {
         simple_mtx_init(&bufs[i].ro_shadow_lock, mtx_plain);
         bufs[i].ro_shadow_lock_init = true;
         bufs[i].sparse_alias_tracked = true;
      } else {
         bufs[i].ro_shadow_active = 1;
      }
      buf_page_binds[i] = (VkSparseMemoryBind){
         .resourceOffset = 0,
         .size = AIL_PAGESIZE,
         .memory = hk_device_memory_to_handle(&mem),
         .memoryOffset = i * AIL_PAGESIZE,
      };
      buf_infos[i] = (VkSparseBufferMemoryBindInfo){
         .buffer = hk_buffer_to_handle(&bufs[i]),
         .bindCount = 1,
         .pBinds = &buf_page_binds[i],
      };
   }

   struct hk_image imgs[NUM_OPAQUE_IMGS + NUM_TILED_IMGS];
   struct agx_va img_vas[NUM_OPAQUE_IMGS + NUM_TILED_IMGS];
   struct agx_bo img_map_bos[NUM_OPAQUE_IMGS + NUM_TILED_IMGS];
   uint32_t *img_sstts[NUM_OPAQUE_IMGS + NUM_TILED_IMGS];

   VkSparseMemoryBind opaque_binds[NUM_OPAQUE_IMGS];
   VkSparseImageOpaqueMemoryBindInfo opaque_infos[NUM_OPAQUE_IMGS];
   VkSparseImageMemoryBind tiled_binds[NUM_TILED_IMGS];
   VkSparseImageMemoryBindInfo tiled_infos[NUM_TILED_IMGS];
   memset(opaque_binds, 0, sizeof(opaque_binds));
   memset(opaque_infos, 0, sizeof(opaque_infos));
   memset(tiled_binds, 0, sizeof(tiled_binds));
   memset(tiled_infos, 0, sizeof(tiled_infos));

   for (unsigned i = 0; i < NUM_OPAQUE_IMGS; ++i) {
      init_sparse_image(&dev, &imgs[i], &img_vas[i],
                        UINT64_C(0x10000000) + i * UINT64_C(0x1000000),
                        &img_map_bos[i], &img_sstts[i], 256, 256, 9, true);
      const struct ail_layout *layout = &imgs[i].planes[0].layout;
      assert(layout->mip_tail_stride > 0);
      opaque_binds[i] = (VkSparseMemoryBind){
         .resourceOffset = HK_MIP_TAIL_START_OFFSET,
         .size = layout->mip_tail_stride,
         .memory = hk_device_memory_to_handle(&mem),
         .memoryOffset = (64 + i) * AIL_PAGESIZE,
      };
      opaque_infos[i] = (VkSparseImageOpaqueMemoryBindInfo){
         .image = hk_image_to_handle(&imgs[i]),
         .bindCount = 1,
         .pBinds = &opaque_binds[i],
      };
   }

   for (unsigned i = 0; i < NUM_TILED_IMGS; ++i) {
      /* Reuse imgs[0] for i == 0 so one image has BOTH opaque + tiled binds. */
      struct hk_image *img = (i == 0) ? &imgs[0] : &imgs[NUM_OPAQUE_IMGS + i];
      if (i > 0) {
         init_sparse_image(
            &dev, img, &img_vas[NUM_OPAQUE_IMGS + i],
            UINT64_C(0x30000000) + i * UINT64_C(0x1000000),
            &img_map_bos[NUM_OPAQUE_IMGS + i], &img_sstts[NUM_OPAQUE_IMGS + i],
            256, 256, 9, true);
      }
      const struct ail_tile tile = img->planes[0].layout.tilesize_el[0];
      tiled_binds[i] = (VkSparseImageMemoryBind){
         .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0},
         .offset = {0, 0, 0},
         .extent = {2 * tile.width_el, 2 * tile.height_el, 1},
         .memory = hk_device_memory_to_handle(&mem),
         .memoryOffset = (100 + i * 4) * AIL_PAGESIZE,
      };
      tiled_infos[i] = (VkSparseImageMemoryBindInfo){
         .image = hk_image_to_handle(img),
         .bindCount = 1,
         .pBinds = &tiled_binds[i],
      };
   }

   struct vk_queue_submit submit = {
      .buffer_bind_count = NUM_BUFS,
      .buffer_binds = buf_infos,
      .image_opaque_bind_count = NUM_OPAQUE_IMGS,
      .image_opaque_binds = opaque_infos,
      .image_bind_count = NUM_TILED_IMGS,
      .image_binds = tiled_infos,
   };

   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) == VK_SUCCESS);
   /* All 60 resources (30 buffers + 15 opaque + 15 tiled) collapse to 1 call,
    * with all RW ops followed by all RO shadow ops in strictly ascending VA
    * order so the kernel handles the whole batch in one disjoint run. */
   assert(rec.calls == 1);
   assert(rec.last_count > 64);
   for (unsigned i = 1; i < rec.last_count; ++i) {
      assert(rec.last_ops[i].addr >=
             rec.last_ops[i - 1].addr + rec.last_ops[i - 1].range);
   }
   assert(dev.sparse_alias.pending_unbind_txns == 0);
   assert(dev.sparse_alias.alias_events == 0);

   for (unsigned i = 0; i < NUM_BUFS; ++i)
      assert(buf_maps[i].bits[0] == 1u);

   for (unsigned i = 0; i < NUM_OPAQUE_IMGS; ++i) {
      const struct ail_layout *layout = &imgs[i].planes[0].layout;
      const uint64_t tail_page =
         ail_bytes_to_pages(layout->level_offsets_B[layout->mip_tail_first_lod]);
      const uint64_t idx = ail_page_to_sparse_index_el(layout, 0, tail_page);
      agx_unpack(stderr, img_sstts[i] + idx, SPARSE_BLOCK, block);
      assert(block.enabled);
   }

   for (unsigned i = 0; i < NUM_TILED_IMGS; ++i) {
      const unsigned img_idx = (i == 0) ? 0 : (NUM_OPAQUE_IMGS + i);
      const struct ail_layout *layout = &imgs[img_idx].planes[0].layout;
      const uint64_t idx = ail_page_to_sparse_index_el(layout, 0, 0);
      agx_unpack(stderr, img_sstts[img_idx] + idx, SPARSE_BLOCK, block);
      assert(block.enabled && block.address == imgs[img_idx].planes[0].va->addr);
   }

   for (unsigned i = 0; i < NUM_OPAQUE_IMGS + NUM_TILED_IMGS; ++i) {
      if (i == NUM_OPAQUE_IMGS)
         continue;
      hk_sparse_va_table_fini(&dev, &imgs[i].planes[0].sparse_va_table);
      free(img_sstts[i]);
      vk_object_base_finish(&imgs[i].vk.base);
   }
   for (unsigned i = 0; i < NUM_BUFS; ++i) {
      hk_sparse_va_table_fini(&dev, &bufs[i].sparse_va_table);
      if (bufs[i].ro_shadow_lock_init)
         simple_mtx_destroy(&bufs[i].ro_shadow_lock);
      vk_object_base_finish(&bufs[i].vk.base);
   }
   simple_mtx_destroy(&mem.shader_reach.lock);
   vk_object_base_finish(&mem.vk.base);
   fini_rec_device(&dev);
}

static void
check_tiled_image_disjoint_coalescing(void)
{
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo fill = {.uapi_handle = 0xf111};
   struct agx_bo zero = {.uapi_handle = 0x2e00};
   init_rec_device(&instance, &pdev, &dev, &fill, &zero);

   struct hk_image image;
   struct agx_va va;
   struct agx_bo map_bo;
   uint32_t *sstt = NULL;
   /* 512x512 RGBA8 = 4x4 standard tiles (8x8 HW tiles = 64 pages = 1 MiB). */
   init_sparse_image(&dev, &image, &va, UINT64_C(0x40000000), &map_bo, &sstt,
                     512, 512, 1, true);
   const struct ail_layout *layout = &image.planes[0].layout;
   const struct ail_tile tile = layout->tilesize_el[0];
   const unsigned std_w = 2 * tile.width_el;
   const unsigned std_h = 2 * tile.height_el;
   assert(512 / std_w == 4 && 512 / std_h == 4);

   /* 16 per-standard-tile unbinds in raster order (matches vkd3d-proton):
    * previously emitted 32 fragmented 32 KiB ops; must coalesce to 1 single
    * 1 MiB MAP_SCRATCH op. */
   VkSparseImageMemoryBind unbinds[16];
   memset(unbinds, 0, sizeof(unbinds));
   for (unsigned ty = 0; ty < 4; ++ty) {
      for (unsigned tx = 0; tx < 4; ++tx) {
         unbinds[ty * 4 + tx] = (VkSparseImageMemoryBind){
            .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0},
            .offset = {(int32_t)(tx * std_w), (int32_t)(ty * std_h), 0},
            .extent = {std_w, std_h, 1},
            .memory = VK_NULL_HANDLE,
         };
      }
   }
   VkSparseImageMemoryBindInfo info = {
      .image = hk_image_to_handle(&image),
      .bindCount = ARRAY_SIZE(unbinds),
      .pBinds = unbinds,
   };
   struct vk_queue_submit submit = {
      .image_bind_count = 1,
      .image_binds = &info,
   };

   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) == VK_SUCCESS);
   assert(rec.calls == 1);
   assert(rec.last_count == 1);
   assert(rec.last_ops[0].addr == va.addr);
   assert(rec.last_ops[0].range == 64 * AIL_PAGESIZE);
   assert(rec.last_ops[0].handle == fill.uapi_handle);

   /* Reverse-ordered partial 2x2 standard-tile sub-rect (4 tiles = 16 HW pages
    * spanning 4 HW rows of 4 pages each -> 4 coalesced 64 KiB ops in strictly
    * ascending VA order instead of 8 fragmented 32 KiB ops). */
   VkSparseImageMemoryBind rect_unbinds[4];
   memset(rect_unbinds, 0, sizeof(rect_unbinds));
   unsigned idx = 0;
   for (int ty = 1; ty >= 0; --ty) {
      for (int tx = 1; tx >= 0; --tx) {
         rect_unbinds[idx++] = (VkSparseImageMemoryBind){
            .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0},
            .offset = {(int32_t)(tx * std_w), (int32_t)(ty * std_h), 0},
            .extent = {std_w, std_h, 1},
            .memory = VK_NULL_HANDLE,
         };
      }
   }
   info.bindCount = ARRAY_SIZE(rect_unbinds);
   info.pBinds = rect_unbinds;

   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) == VK_SUCCESS);
   assert(rec.calls == 1);
   assert(rec.last_count == 4);
   for (unsigned r = 0; r < 4; ++r) {
      assert(rec.last_ops[r].addr == va.addr + r * 8 * AIL_PAGESIZE);
      assert(rec.last_ops[r].range == 4 * AIL_PAGESIZE);
   }

   /* Scattered non-NULL binds: ops are emitted in monotonically ascending VA
    * order and every SSTT entry matches its exact VA. */
   struct agx_bo backing_bo = {
      .dev = &dev.dev,
      .uapi_handle = 200,
      .size = 64 * AIL_PAGESIZE,
   };
   struct hk_device_memory mem = {.bo = &backing_bo};
   vk_object_base_init(&dev.vk, &mem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);

   for (unsigned i = 0; i < 4; ++i) {
      rect_unbinds[i].memory = hk_device_memory_to_handle(&mem);
      rect_unbinds[i].memoryOffset = i * 4 * AIL_PAGESIZE;
   }
   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) == VK_SUCCESS);
   assert(rec.calls == 1);
   assert(rec.last_count == 8);
   for (unsigned i = 1; i < rec.last_count; ++i) {
      assert(rec.last_ops[i].addr >=
             rec.last_ops[i - 1].addr + rec.last_ops[i - 1].range);
   }
   for (unsigned r = 0; r < 4; ++r) {
      for (unsigned c = 0; c < 4; ++c) {
         const uint64_t page = r * 8 + c;
         const uint64_t sidx = ail_page_to_sparse_index_el(layout, 0, page);
         agx_unpack(stderr, sstt + sidx, SPARSE_BLOCK, block);
         assert(block.enabled && block.address == va.addr + page * AIL_PAGESIZE);
      }
   }

   hk_sparse_va_table_fini(&dev, &image.planes[0].sparse_va_table);
   simple_mtx_destroy(&mem.shader_reach.lock);
   vk_object_base_finish(&mem.vk.base);
   free(sstt);
   vk_object_base_finish(&image.vk.base);
   fini_rec_device(&dev);
}

static void
check_overlapping_binds_preserve_order(void)
{
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo fill = {.uapi_handle = 0xf111};
   struct agx_bo zero = {.uapi_handle = 0x2e00};
   init_rec_device(&instance, &pdev, &dev, &fill, &zero);

   struct agx_bo bo_a = {.dev = &dev.dev, .uapi_handle = 301, .size = 16 * AIL_PAGESIZE};
   struct agx_bo bo_b = {.dev = &dev.dev, .uapi_handle = 302, .size = 16 * AIL_PAGESIZE};
   struct hk_device_memory mem_a = {.bo = &bo_a};
   struct hk_device_memory mem_b = {.bo = &bo_b};
   vk_object_base_init(&dev.vk, &mem_a.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   vk_object_base_init(&dev.vk, &mem_b.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   simple_mtx_init(&mem_a.shader_reach.lock, mtx_plain);
   simple_mtx_init(&mem_b.shader_reach.lock, mtx_plain);

   struct agx_va va = {.addr = UINT64_C(0x50000000), .size_B = 4 * AIL_PAGESIZE};
   struct {
      struct hk_sparse_buffer_map_header header;
      uint32_t bits[1];
   } map = {0};
   struct agx_bo map_bo = {.dev = &dev.dev, ._map = &map, .size = sizeof(map)};
   struct hk_buffer buf = {
      .va = &va,
      .sparse_map = &map_bo,
      .sparse_map_entries = 4,
   };
   vk_object_base_init(&dev.vk, &buf.vk.base, VK_OBJECT_TYPE_BUFFER);
   buf.vk.create_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
      VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;

   /* Overlapping buffer binds: last-write-wins order must NOT be reordered. */
   VkSparseMemoryBind binds[3] = {
      {.resourceOffset = 0,
       .size = 4 * AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem_a),
       .memoryOffset = 0},
      {.resourceOffset = AIL_PAGESIZE,
       .size = AIL_PAGESIZE,
       .memory = hk_device_memory_to_handle(&mem_b),
       .memoryOffset = 0},
      {.resourceOffset = 0,
       .size = AIL_PAGESIZE,
       .memory = VK_NULL_HANDLE,
       .memoryOffset = 0},
   };
   VkSparseBufferMemoryBindInfo info = {
      .buffer = hk_buffer_to_handle(&buf),
      .bindCount = ARRAY_SIZE(binds),
      .pBinds = binds,
   };
   struct vk_queue_submit submit = {
      .buffer_bind_count = 1,
      .buffer_binds = &info,
   };

   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) == VK_SUCCESS);
   assert(rec.calls == 1);
   assert(rec.last_count == 3);
   assert(rec.last_ops[0].handle == bo_a.uapi_handle &&
          rec.last_ops[0].addr == va.addr &&
          rec.last_ops[0].range == 4 * AIL_PAGESIZE);
   assert(rec.last_ops[1].handle == bo_b.uapi_handle &&
          rec.last_ops[1].addr == va.addr + AIL_PAGESIZE &&
          rec.last_ops[1].range == AIL_PAGESIZE);
   assert((rec.last_ops[2].flags & DRM_ASAHI_BIND_UNBIND) &&
          rec.last_ops[2].addr == va.addr &&
          rec.last_ops[2].range == AIL_PAGESIZE);
   /* Page 0 unbound, pages 1..3 resident -> 0b1110 == 0xe. */
   assert(map.bits[0] == 0xeu);

   /* Overlapping tiled image binds: map tile then unbind same tile in one info. */
   struct hk_image image;
   struct agx_va img_va;
   struct agx_bo img_map_bo;
   uint32_t *sstt = NULL;
   init_sparse_image(&dev, &image, &img_va, UINT64_C(0x60000000), &img_map_bo,
                     &sstt, 256, 256, 1, true);
   const struct ail_layout *layout = &image.planes[0].layout;
   const struct ail_tile tile = layout->tilesize_el[0];
   VkSparseImageMemoryBind ibinds[2] = {
      {.subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0},
       .offset = {0, 0, 0},
       .extent = {2 * tile.width_el, 2 * tile.height_el, 1},
       .memory = hk_device_memory_to_handle(&mem_a),
       .memoryOffset = 0},
      {.subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0},
       .offset = {0, 0, 0},
       .extent = {2 * tile.width_el, 2 * tile.height_el, 1},
       .memory = VK_NULL_HANDLE},
   };
   VkSparseImageMemoryBindInfo iinfo = {
      .image = hk_image_to_handle(&image),
      .bindCount = ARRAY_SIZE(ibinds),
      .pBinds = ibinds,
   };
   struct vk_queue_submit isubmit = {
      .image_bind_count = 1,
      .image_binds = &iinfo,
   };

   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &isubmit) == VK_SUCCESS);
   assert(rec.calls == 1);
   /* Bind (2 HW rows) followed by unbind (2 HW rows) in exact original order. */
   assert(rec.last_count == 4);
   assert(rec.last_ops[0].handle == bo_a.uapi_handle);
   assert(rec.last_ops[1].handle == bo_a.uapi_handle);
   assert(rec.last_ops[2].handle == fill.uapi_handle);
   assert(rec.last_ops[3].handle == fill.uapi_handle);
   const uint64_t sidx = ail_page_to_sparse_index_el(layout, 0, 0);
   agx_unpack(stderr, sstt + sidx, SPARSE_BLOCK, block);
   assert(!block.enabled);

   hk_sparse_va_table_fini(&dev, &image.planes[0].sparse_va_table);
   free(sstt);
   vk_object_base_finish(&image.vk.base);
   vk_object_base_finish(&buf.vk.base);
   simple_mtx_destroy(&mem_a.shader_reach.lock);
   simple_mtx_destroy(&mem_b.shader_reach.lock);
   vk_object_base_finish(&mem_a.vk.base);
   vk_object_base_finish(&mem_b.vk.base);
   fini_rec_device(&dev);
}

static void
check_duplicate_buffer_and_rollback(void)
{
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo fill = {.uapi_handle = 0xf111};
   struct agx_bo zero = {.uapi_handle = 0x2e00};
   init_rec_device(&instance, &pdev, &dev, &fill, &zero);

   struct agx_bo bo_a = {.dev = &dev.dev, .uapi_handle = 401, .size = 8 * AIL_PAGESIZE};
   struct agx_bo bo_b = {.dev = &dev.dev, .uapi_handle = 402, .size = 8 * AIL_PAGESIZE};
   struct hk_device_memory mem_a = {.bo = &bo_a};
   struct hk_device_memory mem_b = {.bo = &bo_b};
   vk_object_base_init(&dev.vk, &mem_a.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   vk_object_base_init(&dev.vk, &mem_b.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   simple_mtx_init(&mem_a.shader_reach.lock, mtx_plain);
   simple_mtx_init(&mem_b.shader_reach.lock, mtx_plain);

   struct agx_va vas[2] = {
      {.addr = UINT64_C(0x70000000), .size_B = 4 * AIL_PAGESIZE},
      {.addr = UINT64_C(0x71000000), .size_B = 4 * AIL_PAGESIZE},
   };
   struct {
      struct hk_sparse_buffer_map_header header;
      uint32_t bits[1];
   } maps[2];
   memset(maps, 0, sizeof(maps));
   struct agx_bo map_bos[2] = {
      {.dev = &dev.dev, ._map = &maps[0], .size = sizeof(maps[0])},
      {.dev = &dev.dev, ._map = &maps[1], .size = sizeof(maps[1])},
   };
   struct hk_buffer bufs[2];
   memset(bufs, 0, sizeof(bufs));
   for (unsigned i = 0; i < 2; ++i) {
      vk_object_base_init(&dev.vk, &bufs[i].vk.base, VK_OBJECT_TYPE_BUFFER);
      bufs[i].va = &vas[i];
      bufs[i].sparse_map = &map_bos[i];
      bufs[i].sparse_map_entries = 4;
      bufs[i].vk.create_flags =
         VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
         VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
      simple_mtx_init(&bufs[i].ro_shadow_lock, mtx_plain);
      bufs[i].ro_shadow_lock_init = true;
      bufs[i].sparse_alias_tracked = true;
   }

   struct hk_image image;
   struct agx_va img_va;
   struct agx_bo img_map_bo;
   uint32_t *sstt = NULL;
   init_sparse_image(&dev, &image, &img_va, UINT64_C(0x80000000), &img_map_bo,
                     &sstt, 256, 256, 1, true);
   const struct ail_layout *layout = &image.planes[0].layout;
   const struct ail_tile tile = layout->tilesize_el[0];

   /* Duplicate buf[0] in [buf[0], buf[1], buf[0]] + image:
    * Run 1 flushes [buf[0], buf[1]] (call 1), Run 2 flushes [buf[0], image]
    * (call 2). Must not deadlock on ro_shadow_lock and must raise alias_events
    * when buf[0] remaps to mem_b@0 (aliasing buf[1]). */
   VkSparseMemoryBind b0_first = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem_a),
      .memoryOffset = 0,
   };
   VkSparseMemoryBind b1_bind = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem_b),
      .memoryOffset = 0,
   };
   VkSparseMemoryBind b0_second = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem_b),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo b_infos[3] = {
      {.buffer = hk_buffer_to_handle(&bufs[0]), .bindCount = 1, .pBinds = &b0_first},
      {.buffer = hk_buffer_to_handle(&bufs[1]), .bindCount = 1, .pBinds = &b1_bind},
      {.buffer = hk_buffer_to_handle(&bufs[0]), .bindCount = 1, .pBinds = &b0_second},
   };
   VkSparseImageMemoryBind i_bind = {
      .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0},
      .offset = {0, 0, 0},
      .extent = {2 * tile.width_el, 2 * tile.height_el, 1},
      .memory = hk_device_memory_to_handle(&mem_a),
      .memoryOffset = AIL_PAGESIZE,
   };
   VkSparseImageMemoryBindInfo i_info = {
      .image = hk_image_to_handle(&image),
      .bindCount = 1,
      .pBinds = &i_bind,
   };
   struct vk_queue_submit submit = {
      .buffer_bind_count = ARRAY_SIZE(b_infos),
      .buffer_binds = b_infos,
      .image_bind_count = 1,
      .image_binds = &i_info,
   };

   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) == VK_SUCCESS);
   assert(rec.calls == 2);
   assert(maps[0].bits[0] == 1u && maps[1].bits[0] == 1u);
   assert(dev.sparse_alias.alias_events == 1);
   assert(dev.sparse_alias.pending_unbind_txns == 0);

   /* Cross-resource failure rollback: bo_bind() fails with ENOMEM on a combined
    * tracked-buffer + tracked-image batch -> maps/SSTT untouched, locks
    * released, sparse_overflow set, pending_unbind_txns balanced to 0. */
   VkSparseMemoryBind fail_buf_bind = {
      .resourceOffset = AIL_PAGESIZE,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(&mem_a),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo fail_binfo = {
      .buffer = hk_buffer_to_handle(&bufs[0]),
      .bindCount = 1,
      .pBinds = &fail_buf_bind,
   };
   VkSparseImageMemoryBind fail_img_bind = {
      .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0},
      .offset = {0, 0, 0},
      .extent = {2 * tile.width_el, 2 * tile.height_el, 1},
      .memory = VK_NULL_HANDLE,
   };
   VkSparseImageMemoryBindInfo fail_iinfo = {
      .image = hk_image_to_handle(&image),
      .bindCount = 1,
      .pBinds = &fail_img_bind,
   };
   struct vk_queue_submit fail_submit = {
      .buffer_bind_count = 1,
      .buffer_binds = &fail_binfo,
      .image_bind_count = 1,
      .image_binds = &fail_iinfo,
   };

   rec_reset();
   rec.fail_next = true;
   rec.fail_errno = ENOMEM;
   assert(hk_queue_submit_bind_sparse_memory(&dev, &fail_submit) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(rec.calls == 1);
   /* Page 1 must NOT be marked resident; image tile 0 must remain enabled. */
   assert(maps[0].bits[0] == 1u);
   const uint64_t sidx = ail_page_to_sparse_index_el(layout, 0, 0);
   agx_unpack(stderr, sstt + sidx, SPARSE_BLOCK, block);
   assert(block.enabled);
   assert(dev.sparse_alias.sparse_overflow);
   assert(dev.sparse_alias.pending_unbind_txns == 0);
   /* Verify ro_shadow_lock was unlocked cleanly on error. */
   simple_mtx_lock(&bufs[0].ro_shadow_lock);
   simple_mtx_unlock(&bufs[0].ro_shadow_lock);

   hk_sparse_va_table_fini(&dev, &image.planes[0].sparse_va_table);
   free(sstt);
   vk_object_base_finish(&image.vk.base);
   for (unsigned i = 0; i < 2; ++i) {
      hk_sparse_va_table_fini(&dev, &bufs[i].sparse_va_table);
      simple_mtx_destroy(&bufs[i].ro_shadow_lock);
      vk_object_base_finish(&bufs[i].vk.base);
   }
   simple_mtx_destroy(&mem_a.shader_reach.lock);
   simple_mtx_destroy(&mem_b.shader_reach.lock);
   vk_object_base_finish(&mem_a.vk.base);
   vk_object_base_finish(&mem_b.vk.base);
   fini_rec_device(&dev);
}

struct abba_thread_ctx {
   struct hk_device *dev;
   struct hk_buffer *first;
   struct hk_buffer *second;
   struct hk_device_memory *mem;
   pthread_barrier_t *start;
};

static int
noop_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
             unsigned count)
{
   (void)dev;
   (void)ops;
   (void)count;
   return 0;
}

static void *
abba_worker(void *arg)
{
   struct abba_thread_ctx *ctx = arg;
   VkSparseMemoryBind page = {
      .resourceOffset = 0,
      .size = AIL_PAGESIZE,
      .memory = hk_device_memory_to_handle(ctx->mem),
      .memoryOffset = 0,
   };
   VkSparseBufferMemoryBindInfo infos[2] = {
      {.buffer = hk_buffer_to_handle(ctx->first), .bindCount = 1, .pBinds = &page},
      {.buffer = hk_buffer_to_handle(ctx->second), .bindCount = 1, .pBinds = &page},
   };
   struct vk_queue_submit submit = {
      .buffer_bind_count = 2,
      .buffer_binds = infos,
   };

   pthread_barrier_wait(ctx->start);
   for (unsigned i = 0; i < 500; ++i) {
      page.memory = (i & 1) ? VK_NULL_HANDLE : hk_device_memory_to_handle(ctx->mem);
      assert(hk_queue_submit_bind_sparse_memory(ctx->dev, &submit) == VK_SUCCESS);
   }
   return NULL;
}

static void
check_abba_lock_order_concurrent(void)
{
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo fill = {.uapi_handle = 0xf111};
   struct agx_bo zero = {.uapi_handle = 0x2e00};
   init_rec_device(&instance, &pdev, &dev, &fill, &zero);
   dev.dev.ops.bo_bind = noop_bo_bind;

   struct agx_bo bo = {.dev = &dev.dev, .uapi_handle = 501, .size = 4 * AIL_PAGESIZE};
   struct hk_device_memory mem = {.bo = &bo};
   vk_object_base_init(&dev.vk, &mem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);

   struct agx_va vas[2] = {
      {.addr = UINT64_C(0x90000000), .size_B = 4 * AIL_PAGESIZE},
      {.addr = UINT64_C(0x91000000), .size_B = 4 * AIL_PAGESIZE},
   };
   struct hk_buffer bufs[2];
   memset(bufs, 0, sizeof(bufs));
   for (unsigned i = 0; i < 2; ++i) {
      vk_object_base_init(&dev.vk, &bufs[i].vk.base, VK_OBJECT_TYPE_BUFFER);
      bufs[i].va = &vas[i];
      bufs[i].vk.create_flags =
         VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
         VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
      simple_mtx_init(&bufs[i].ro_shadow_lock, mtx_plain);
      bufs[i].ro_shadow_lock_init = true;
      bufs[i].sparse_alias_tracked = true;
   }

   pthread_barrier_t start;
   assert(pthread_barrier_init(&start, NULL, 2) == 0);
   struct abba_thread_ctx ctx0 = {&dev, &bufs[0], &bufs[1], &mem, &start};
   struct abba_thread_ctx ctx1 = {&dev, &bufs[1], &bufs[0], &mem, &start};

   pthread_t t0, t1;
   assert(pthread_create(&t0, NULL, abba_worker, &ctx0) == 0);
   assert(pthread_create(&t1, NULL, abba_worker, &ctx1) == 0);
   assert(pthread_join(t0, NULL) == 0);
   assert(pthread_join(t1, NULL) == 0);
   pthread_barrier_destroy(&start);

   for (unsigned i = 0; i < 2; ++i) {
      hk_sparse_va_table_fini(&dev, &bufs[i].sparse_va_table);
      simple_mtx_destroy(&bufs[i].ro_shadow_lock);
      vk_object_base_finish(&bufs[i].vk.base);
   }
   simple_mtx_destroy(&mem.shader_reach.lock);
   vk_object_base_finish(&mem.vk.base);
   fini_rec_device(&dev);
}

static void
check_cross_resource_va_monotonic_and_ro_split(void)
{
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo fill = {.uapi_handle = 0xf111};
   struct agx_bo zero = {.uapi_handle = 0x2e00};
   init_rec_device(&instance, &pdev, &dev, &fill, &zero);

   enum {
      NUM_BUFS = 40,
      NUM_IMGS = 40,
   };

   struct agx_bo backing_bo = {
      .dev = &dev.dev,
      .uapi_handle = 600,
      .size = 512 * AIL_PAGESIZE,
   };
   struct hk_device_memory mem = {.bo = &backing_bo};
   vk_object_base_init(&dev.vk, &mem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);

   struct agx_va buf_vas[NUM_BUFS];
   struct hk_buffer bufs[NUM_BUFS];
   struct {
      struct hk_sparse_buffer_map_header header;
      uint32_t bits[1];
   } buf_maps[NUM_BUFS];
   struct agx_bo buf_map_bos[NUM_BUFS];
   VkSparseMemoryBind buf_page_binds[NUM_BUFS];
   VkSparseBufferMemoryBindInfo buf_infos[NUM_BUFS];
   memset(bufs, 0, sizeof(bufs));
   memset(buf_maps, 0, sizeof(buf_maps));
   memset(buf_map_bos, 0, sizeof(buf_map_bos));

   /* Submit buffers in descending VA order with dual-VA ro_shadow_active on
    * every buffer, mixed with interleaved tiled images in scrambled VA order. */
   for (unsigned i = 0; i < NUM_BUFS; ++i) {
      const unsigned rev = NUM_BUFS - 1 - i;
      buf_vas[i] = (struct agx_va){
         .addr = UINT64_C(0x40000000) + rev * UINT64_C(0x200000),
         .size_B = 4 * AIL_PAGESIZE,
      };
      buf_map_bos[i] = (struct agx_bo){
         .dev = &dev.dev,
         ._map = &buf_maps[i],
         .size = sizeof(buf_maps[i]),
      };
      vk_object_base_init(&dev.vk, &bufs[i].vk.base, VK_OBJECT_TYPE_BUFFER);
      bufs[i].va = &buf_vas[i];
      bufs[i].sparse_map = &buf_map_bos[i];
      bufs[i].sparse_map_entries = 4;
      bufs[i].vk.create_flags =
         VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
         VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
      bufs[i].ro_shadow_active = 1;
      buf_page_binds[i] = (VkSparseMemoryBind){
         .resourceOffset = 0,
         .size = AIL_PAGESIZE,
         .memory = hk_device_memory_to_handle(&mem),
         .memoryOffset = i * AIL_PAGESIZE,
      };
      buf_infos[i] = (VkSparseBufferMemoryBindInfo){
         .buffer = hk_buffer_to_handle(&bufs[i]),
         .bindCount = 1,
         .pBinds = &buf_page_binds[i],
      };
   }

   struct hk_image imgs[NUM_IMGS];
   struct agx_va img_vas[NUM_IMGS];
   struct agx_bo img_map_bos[NUM_IMGS];
   uint32_t *img_sstts[NUM_IMGS];
   VkSparseImageMemoryBind tiled_binds[NUM_IMGS];
   VkSparseImageMemoryBindInfo tiled_infos[NUM_IMGS];
   memset(tiled_binds, 0, sizeof(tiled_binds));
   memset(tiled_infos, 0, sizeof(tiled_infos));

   for (unsigned i = 0; i < NUM_IMGS; ++i) {
      /* Interleave image VAs both below and above buffer VAs in scrambled order. */
      const unsigned slot = (i * 17u + 9u) % NUM_IMGS;
      const uint64_t base =
         (slot & 1) ? UINT64_C(0x10000000) : UINT64_C(0x60000000);
      init_sparse_image(&dev, &imgs[i], &img_vas[i],
                        base + slot * UINT64_C(0x400000), &img_map_bos[i],
                        &img_sstts[i], 256, 256, 1, true);
      const struct ail_tile tile = imgs[i].planes[0].layout.tilesize_el[0];
      tiled_binds[i] = (VkSparseImageMemoryBind){
         .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0},
         .offset = {0, 0, 0},
         .extent = {2 * tile.width_el, 2 * tile.height_el, 1},
         .memory = hk_device_memory_to_handle(&mem),
         .memoryOffset = (64 + i * 4) * AIL_PAGESIZE,
      };
      tiled_infos[i] = (VkSparseImageMemoryBindInfo){
         .image = hk_image_to_handle(&imgs[i]),
         .bindCount = 1,
         .pBinds = &tiled_binds[i],
      };
   }

   struct vk_queue_submit submit = {
      .buffer_bind_count = NUM_BUFS,
      .buffer_binds = buf_infos,
      .image_bind_count = NUM_IMGS,
      .image_binds = tiled_infos,
   };

   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &submit) == VK_SUCCESS);
   assert(rec.calls == 1);
   /* 40 RW buf ops + 80 RW image ops + 40 RO shadow buf ops = 160 ops (> 64 cap). */
   assert(rec.last_count == NUM_BUFS * 2 + NUM_IMGS * 2);

   /* Entire batch must be strictly ascending in VA so kernel next_disjoint_run()
    * stays on its O(1) unlimited path (1 run, 1 BBM TLBI pass) instead of
    * fragmenting at DISJOINT_RUN_UNORDERED_CAP=64. */
   bool seen_ro = false;
   unsigned ro_ops_seen = 0;
   for (unsigned i = 0; i < rec.last_count; ++i) {
      const bool is_ro = rec.last_ops[i].addr >= dev.dev.sparse_ro_offset;
      if (is_ro) {
         seen_ro = true;
         ro_ops_seen++;
      } else {
         assert(!seen_ro);
      }
      if (i > 0) {
         assert(rec.last_ops[i].addr >=
                rec.last_ops[i - 1].addr + rec.last_ops[i - 1].range);
      }
   }
   assert(ro_ops_seen == NUM_BUFS);

   for (unsigned i = 0; i < NUM_BUFS; ++i)
      assert(buf_maps[i].bits[0] == 1u);
   for (unsigned i = 0; i < NUM_IMGS; ++i) {
      const struct ail_layout *layout = &imgs[i].planes[0].layout;
      const uint64_t idx = ail_page_to_sparse_index_el(layout, 0, 0);
      agx_unpack(stderr, img_sstts[i] + idx, SPARSE_BLOCK, block);
      assert(block.enabled && block.address == img_vas[i].addr);
   }

   /* Cross-entry overlapping image binds: two separate VkSparseImageMemoryBindInfo
    * entries targeting the same image tile (map then unbind) must detect the
    * overlap, preserve exact submission order, and leave the tile disabled. */
   const struct ail_tile tile0 = imgs[0].planes[0].layout.tilesize_el[0];
   VkSparseImageMemoryBind ov_map = {
      .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0},
      .offset = {0, 0, 0},
      .extent = {2 * tile0.width_el, 2 * tile0.height_el, 1},
      .memory = hk_device_memory_to_handle(&mem),
      .memoryOffset = 0,
   };
   VkSparseImageMemoryBind ov_unbind = ov_map;
   ov_unbind.memory = VK_NULL_HANDLE;
   VkSparseImageMemoryBindInfo ov_infos[2] = {
      {.image = hk_image_to_handle(&imgs[0]), .bindCount = 1, .pBinds = &ov_map},
      {.image = hk_image_to_handle(&imgs[0]), .bindCount = 1, .pBinds = &ov_unbind},
   };
   struct vk_queue_submit ov_submit = {
      .image_bind_count = 2,
      .image_binds = ov_infos,
   };

   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &ov_submit) == VK_SUCCESS);
   assert(rec.calls == 1);
   assert(rec.last_count == 4);
   assert(rec.last_ops[0].handle == backing_bo.uapi_handle);
   assert(rec.last_ops[1].handle == backing_bo.uapi_handle);
   assert(rec.last_ops[2].handle == fill.uapi_handle);
   assert(rec.last_ops[3].handle == fill.uapi_handle);
   {
      const struct ail_layout *layout = &imgs[0].planes[0].layout;
      const uint64_t idx = ail_page_to_sparse_index_el(layout, 0, 0);
      agx_unpack(stderr, img_sstts[0] + idx, SPARSE_BLOCK, block);
      assert(!block.enabled);
   }

   for (unsigned i = 0; i < NUM_IMGS; ++i) {
      hk_sparse_va_table_fini(&dev, &imgs[i].planes[0].sparse_va_table);
      free(img_sstts[i]);
      vk_object_base_finish(&imgs[i].vk.base);
   }
   for (unsigned i = 0; i < NUM_BUFS; ++i) {
      hk_sparse_va_table_fini(&dev, &bufs[i].sparse_va_table);
      vk_object_base_finish(&bufs[i].vk.base);
   }
   simple_mtx_destroy(&mem.shader_reach.lock);
   vk_object_base_finish(&mem.vk.base);
   fini_rec_device(&dev);
}

static void
check_msaa_1x4_and_depth_unbind(void)
{
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct agx_bo fill = {.uapi_handle = 0xf111};
   struct agx_bo zero = {.uapi_handle = 0x2e00};
   init_rec_device(&instance, &pdev, &dev, &fill, &zero);

   struct agx_aurora_v2_state sksm = {
      .info.sched_tier = DRM_AURORA_TIER_SKSM_HAL200,
   };
   dev.dev.params.features |= DRM_ASAHI_FEATURE_SOFT_FAULTS;
   dev.dev.aurora_v2 = &sksm;

   struct agx_bo backing_bo = {
      .dev = &dev.dev,
      .uapi_handle = 200,
      .size = 64 * AIL_PAGESIZE,
   };
   struct hk_device_memory mem = {.bo = &backing_bo};
   vk_object_base_init(&dev.vk, &mem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);

   /* 1. 2x MSAA 32-bit image: 64x32 hw tiles ganged 1x4 into a 64x128 standard
    *    block. Binding (64, 0) extent (64, 128) in a 128x128 image must map
    *    hardware tiles (1,0), (1,1), (1,2), (1,3) to mem_offset + 0/16K/32K/48K. */
   struct hk_image ms_img;
   struct agx_va ms_va;
   struct agx_bo ms_map_bo;
   uint32_t *ms_sstt = NULL;
   memset(&ms_img, 0, sizeof(ms_img));
   vk_object_base_init(&dev.vk, &ms_img.vk.base, VK_OBJECT_TYPE_IMAGE);
   ms_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   ms_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   ms_img.vk.samples = VK_SAMPLE_COUNT_2_BIT;
   ms_img.plane_count = 1;
   ms_img.vk.create_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
   ms_img.planes[0].layout = (struct ail_layout){
      .width_px = 128,
      .height_px = 128,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 2,
      .sparse_residency = true,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
   };
   ail_make_miptree(&ms_img.planes[0].layout);
   ms_va = (struct agx_va){
      .addr = UINT64_C(0x4000000),
      .size_B = ms_img.planes[0].layout.size_B,
   };
   ms_img.planes[0].va = &ms_va;
   ms_sstt = calloc(1, ms_img.planes[0].layout.sparse_table_size_B);
   assert(ms_sstt != NULL);
   ms_map_bo = (struct agx_bo){
      .dev = &dev.dev,
      ._map = ms_sstt,
      .size = ms_img.planes[0].layout.sparse_table_size_B,
   };
   ms_img.planes[0].sparse_map = &ms_map_bo;

   VkSparseImageMemoryBind ms_bind = {
      .subresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0},
      .offset = {64, 0, 0},
      .extent = {64, 128, 1},
      .memory = hk_device_memory_to_handle(&mem),
      .memoryOffset = 4 * AIL_PAGESIZE,
   };
   VkSparseImageMemoryBindInfo ms_info = {
      .image = hk_image_to_handle(&ms_img),
      .bindCount = 1,
      .pBinds = &ms_bind,
   };
   struct vk_queue_submit ms_submit = {
      .image_bind_count = 1,
      .image_binds = &ms_info,
   };
   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &ms_submit) == VK_SUCCESS);
   assert(rec.calls == 1);
   assert(rec.last_count == 4);
   for (unsigned row = 0; row < 4; ++row) {
      /* 2 hw tiles per row (width 128 / 64), column 1 -> page (row * 2 + 1). */
      const uint64_t expected_va = ms_va.addr + (row * 2 + 1) * AIL_PAGESIZE;
      assert(rec.last_ops[row].addr == expected_va);
      assert(rec.last_ops[row].range == AIL_PAGESIZE);
      assert(rec.last_ops[row].handle == backing_bo.uapi_handle);
      assert(rec.last_ops[row].offset == (4 + row) * AIL_PAGESIZE);
   }
   free(ms_sstt);
   vk_object_base_finish(&ms_img.vk.base);

   /* 2. Sparse D32_SFLOAT depth image on soft-fault drm/aurora SKSM: bind sets
    *    SSTT enabled, unbind emits DRM_ASAHI_BIND_UNBIND and clears SSTT. */
   struct hk_image d_img;
   struct agx_va d_va;
   struct agx_bo d_map_bo;
   uint32_t *d_sstt = NULL;
   memset(&d_img, 0, sizeof(d_img));
   vk_object_base_init(&dev.vk, &d_img.vk.base, VK_OBJECT_TYPE_IMAGE);
   d_img.vk.format = VK_FORMAT_D32_SFLOAT;
   d_img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   d_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   d_img.plane_count = 1;
   d_img.vk.create_flags =
      VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
   d_img.planes[0].layout = (struct ail_layout){
      .width_px = 128,
      .height_px = 128,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .sparse_residency = true,
      .tiling = AIL_TILING_GPU,
      .format = PIPE_FORMAT_Z32_FLOAT,
   };
   ail_make_miptree(&d_img.planes[0].layout);
   d_va = (struct agx_va){
      .addr = UINT64_C(0x5000000),
      .size_B = d_img.planes[0].layout.size_B,
   };
   d_img.planes[0].va = &d_va;
   d_sstt = calloc(1, d_img.planes[0].layout.sparse_table_size_B);
   assert(d_sstt != NULL);
   d_map_bo = (struct agx_bo){
      .dev = &dev.dev,
      ._map = d_sstt,
      .size = d_img.planes[0].layout.sparse_table_size_B,
   };
   d_img.planes[0].sparse_map = &d_map_bo;

   VkSparseImageMemoryBind d_bind = {
      .subresource = {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .mipLevel = 0},
      .offset = {0, 0, 0},
      .extent = {128, 128, 1},
      .memory = hk_device_memory_to_handle(&mem),
      .memoryOffset = 0,
   };
   VkSparseImageMemoryBindInfo d_info = {
      .image = hk_image_to_handle(&d_img),
      .bindCount = 1,
      .pBinds = &d_bind,
   };
   struct vk_queue_submit d_submit = {
      .image_bind_count = 1,
      .image_binds = &d_info,
   };

   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &d_submit) == VK_SUCCESS);
   assert(rec.calls == 1);
   assert(rec.last_count == 1);
   assert(rec.last_ops[0].handle == backing_bo.uapi_handle);
   assert(rec.last_ops[0].range == 4 * AIL_PAGESIZE);
   for (unsigned p = 0; p < 4; ++p) {
      const uint64_t idx =
         ail_page_to_sparse_index_el(&d_img.planes[0].layout, 0, p);
      agx_unpack(stderr, d_sstt + idx, SPARSE_BLOCK, block);
      assert(block.enabled);
   }

   d_bind.memory = VK_NULL_HANDLE;
   rec_reset();
   assert(hk_queue_submit_bind_sparse_memory(&dev, &d_submit) == VK_SUCCESS);
   assert(rec.calls == 1);
   assert(rec.last_count == 1);
   assert(rec.last_ops[0].flags == DRM_ASAHI_BIND_UNBIND);
   assert(rec.last_ops[0].handle == 0);
   assert(rec.last_ops[0].range == 4 * AIL_PAGESIZE);
   for (unsigned p = 0; p < 4; ++p) {
      const uint64_t idx =
         ail_page_to_sparse_index_el(&d_img.planes[0].layout, 0, p);
      agx_unpack(stderr, d_sstt + idx, SPARSE_BLOCK, block);
      assert(!block.enabled);
   }

   free(d_sstt);
   vk_object_base_finish(&d_img.vk.base);
   simple_mtx_destroy(&mem.shader_reach.lock);
   vk_object_base_finish(&mem.vk.base);
   fini_rec_device(&dev);
}

static void
check_sparse_residency_memory_reqs_bounds(void)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   assert(instance && pdev && dev);

   struct agx_bo fill = {.uapi_handle = 0xf111};
   struct agx_bo zero = {.uapi_handle = 0x2e00};
   init_rec_device(instance, pdev, dev, &fill, &zero);

   struct agx_bo backing_bo = {
      .dev = &dev->dev,
      .uapi_handle = 201,
      .size = 4096 * AIL_PAGESIZE,
   };
   struct hk_device_memory mem = {.bo = &backing_bo};
   vk_object_base_init(&dev->vk, &mem.vk.base, VK_OBJECT_TYPE_DEVICE_MEMORY);
   simple_mtx_init(&mem.shader_reach.lock, mtx_plain);

   const uint64_t sparse_block_B = 4u * AIL_PAGESIZE;
   const struct {
      const char *name;
      VkImageType type;
      VkFormat format;
      enum pipe_format pfmt;
      uint32_t width, height, depth, layers, levels, samples;
      uint64_t expected_min_size_B;
   } cases[] = {
      /* 192x256 R32_UINT (gran 128x128): AIL=192 KiB, 2x2 std blocks=256 KiB. */
      {"192x256_1x_r32u", VK_IMAGE_TYPE_2D, VK_FORMAT_R32_UINT,
       PIPE_FORMAT_R32_UINT, 192, 256, 1, 1, 1, 1, 4u * sparse_block_B},
      /* 128x64 2x MSAA R32_UINT (1x4 gang, gran 64x128): AIL=64 KiB, 2 std blocks=128 KiB. */
      {"128x64_2x_r32u_1x4gang", VK_IMAGE_TYPE_2D, VK_FORMAT_R32_UINT,
       PIPE_FORMAT_R32_UINT, 128, 64, 1, 1, 1, 2, 2u * sparse_block_B},
      /* 256x256 9-mip R32_UINT (gran 128x128): levels 0..2 = 4+1+1 blocks + 64 KiB tail = 448 KiB. */
      {"256x256_9mips_1x_r32u", VK_IMAGE_TYPE_2D, VK_FORMAT_R32_UINT,
       PIPE_FORMAT_R32_UINT, 256, 256, 1, 1, 9, 1, 7u * sparse_block_B},
      /* 192x256x3 3D R32_UINT (gran 128x128x1): AIL=576 KiB, 2*2*3=12 std blocks=768 KiB. */
      {"192x256x3_3d_r32u", VK_IMAGE_TYPE_3D, VK_FORMAT_R32_UINT,
       PIPE_FORMAT_R32_UINT, 192, 256, 3, 1, 1, 1, 12u * sparse_block_B},
      /* 192x256 3-layer 2D array R32_UINT (gran 128x128x1): 2*2*3=12 std blocks=768 KiB. */
      {"192x256_3layers_2d_r32u", VK_IMAGE_TYPE_2D, VK_FORMAT_R32_UINT,
       PIPE_FORMAT_R32_UINT, 192, 256, 1, 3, 1, 1, 12u * sparse_block_B},
   };

   unsigned failures = 0;
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      struct hk_image *img = calloc(1, sizeof(*img));
      assert(img != NULL);
      vk_object_base_init(&dev->vk, &img->vk.base, VK_OBJECT_TYPE_IMAGE);
      img->vk.image_type = cases[c].type;
      img->vk.format = cases[c].format;
      img->vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
      img->vk.tiling = VK_IMAGE_TILING_OPTIMAL;
      img->vk.samples = cases[c].samples;
      img->vk.mip_levels = cases[c].levels;
      img->vk.array_layers = cases[c].layers;
      img->vk.extent = (VkExtent3D){cases[c].width, cases[c].height, cases[c].depth};
      img->vk.create_flags =
         VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
      img->plane_count = 1;
      img->planes[0].layout = (struct ail_layout){
         .width_px = cases[c].width,
         .height_px = cases[c].height,
         .depth_px = MAX2(cases[c].depth, cases[c].layers),
         .levels = cases[c].levels,
         .sample_count_sa = cases[c].samples,
         .mipmapped_z = cases[c].type == VK_IMAGE_TYPE_3D,
         .sparse_residency = true,
         .tiling = AIL_TILING_GPU,
         .format = cases[c].pfmt,
      };
      ail_make_miptree(&img->planes[0].layout);

      struct agx_va va = {
         .addr = UINT64_C(0x6000000),
         .size_B = img->planes[0].layout.size_B,
      };
      img->planes[0].va = &va;
      uint32_t *sstt = calloc(1, img->planes[0].layout.sparse_table_size_B);
      assert(sstt != NULL);
      struct agx_bo map_bo = {
         .dev = &dev->dev,
         ._map = sstt,
         .size = img->planes[0].layout.sparse_table_size_B,
      };
      img->planes[0].sparse_map = &map_bo;

      VkImageMemoryRequirementsInfo2 req_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
         .image = hk_image_to_handle(img),
      };
      VkMemoryRequirements2 mem_reqs = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      };
      hk_GetImageMemoryRequirements2(hk_device_to_handle(dev), &req_info,
                                     &mem_reqs);

      VkImageSparseMemoryRequirementsInfo2 sparse_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_SPARSE_MEMORY_REQUIREMENTS_INFO_2,
         .image = hk_image_to_handle(img),
      };
      uint32_t sparse_count = 1;
      VkSparseImageMemoryRequirements2 sparse_reqs = {
         .sType = VK_STRUCTURE_TYPE_SPARSE_IMAGE_MEMORY_REQUIREMENTS_2,
      };
      hk_GetImageSparseMemoryRequirements2(hk_device_to_handle(dev),
                                           &sparse_info, &sparse_count,
                                           &sparse_reqs);
      assert(sparse_count == 1);

      const VkSparseImageMemoryRequirements *sr = &sparse_reqs.memoryRequirements;
      const VkExtent3D gran = sr->formatProperties.imageGranularity;
      assert(mem_reqs.memoryRequirements.alignment == sparse_block_B);
      assert(mem_reqs.memoryRequirements.size % sparse_block_B == 0);

      uint64_t running_offset = 0;
      for (uint32_t l = 0; l < sr->imageMipTailFirstLod; ++l) {
         const uint32_t w = u_minify(cases[c].width, l);
         const uint32_t h = u_minify(cases[c].height, l);
         const uint32_t d =
            cases[c].type == VK_IMAGE_TYPE_3D ? u_minify(cases[c].depth, l) : 1;
         const uint64_t level_blocks_per_layer =
            (uint64_t)DIV_ROUND_UP(w, gran.width) *
            DIV_ROUND_UP(h, gran.height) * DIV_ROUND_UP(d, gran.depth);

         for (uint32_t layer = 0; layer < cases[c].layers; ++layer) {
            VkSparseImageMemoryBind bind = {
               .subresource = {
                  .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                  .mipLevel = l,
                  .arrayLayer = layer,
               },
               .offset = {0, 0, 0},
               .extent = {w, h, d},
               .memory = hk_device_memory_to_handle(&mem),
               .memoryOffset = running_offset,
            };
            VkSparseImageMemoryBindInfo bind_info = {
               .image = hk_image_to_handle(img),
               .bindCount = 1,
               .pBinds = &bind,
            };
            struct vk_queue_submit submit = {
               .image_bind_count = 1,
               .image_binds = &bind_info,
            };

            rec_reset();
            assert(hk_queue_submit_bind_sparse_memory(dev, &submit) == VK_SUCCESS);
            assert(rec.calls >= 1);
            for (unsigned op = 0; op < rec.last_count; ++op) {
               const uint64_t end =
                  rec.last_ops[op].offset + rec.last_ops[op].range;
               if (end > mem_reqs.memoryRequirements.size) {
                  fprintf(stderr,
                          "FAIL [%s] level %u layer %u: emitted VM_BIND "
                          "bo_offset=%" PRIu64 " range=%" PRIu64
                          " exceeds VkMemoryRequirements.size=%" PRIu64 "\n",
                          cases[c].name, l, layer,
                          (uint64_t)rec.last_ops[op].offset,
                          (uint64_t)rec.last_ops[op].range,
                          (uint64_t)mem_reqs.memoryRequirements.size);
                  failures++;
                  break;
               }
            }
            running_offset += level_blocks_per_layer * sparse_block_B;
         }
      }

      const uint64_t total_required = running_offset + sr->imageMipTailSize;
      if (total_required > mem_reqs.memoryRequirements.size ||
          mem_reqs.memoryRequirements.size < cases[c].expected_min_size_B) {
         fprintf(stderr,
                 "FAIL [%s]: total sparse residency size %" PRIu64
                 " (blocks=%" PRIu64 " + miptail=%" PRIu64
                 ", expected>=%" PRIu64 ") exceeds VkMemoryRequirements.size %"
                 PRIu64 "\n",
                 cases[c].name, total_required, running_offset,
                 sr->imageMipTailSize, cases[c].expected_min_size_B,
                 mem_reqs.memoryRequirements.size);
         failures++;
      }

      free(sstt);
      vk_object_base_finish(&img->vk.base);
      free(img);
   }

   assert(failures == 0);
   simple_mtx_destroy(&mem.shader_reach.lock);
   vk_object_base_finish(&mem.vk.base);
   fini_rec_device(dev);
   free(dev);
   free(pdev);
   free(instance);
}

int
main(void)
{
   /* Kernels without the 4096 cap keep single-ioctl submission on all chips. */
   check_batches(AGX_CHIP_G16G, 32768, 0, 1, 1);
   check_batches(AGX_CHIP_G15G, 32768, 0, 1, 1);
   check_batches(AGX_CHIP_G17P, 32768, 0, 1, 1);
   check_batches(AGX_CHIP_G18G, 32768, 0, 1, 1);

   /* Kernels enforcing MAX_BINDS=4096 fall back to 4096-op chunks regardless of chip. */
   check_batches(AGX_CHIP_G16G, 4096, 4096, 1, 1);
   check_batches(AGX_CHIP_G16G, 4097, 4096, 3, 2);
   check_batches(AGX_CHIP_G16G, 32768, 4096, 9, 8);
   check_batches(AGX_CHIP_G15G, 32768, 4096, 9, 8);
   check_batches(AGX_CHIP_G15S, 32768, 4096, 9, 8);
   check_batches(AGX_CHIP_G15C, 32768, 4096, 9, 8);

   check_no_fallback_on_vm_error_or_enomem();
   check_partial_failure();
   check_cross_resource_single_batch();
   check_tiled_image_disjoint_coalescing();
   check_overlapping_binds_preserve_order();
   check_duplicate_buffer_and_rollback();
   check_abba_lock_order_concurrent();
   check_cross_resource_va_monotonic_and_ro_split();
   check_msaa_1x4_and_depth_unbind();
   check_sparse_residency_memory_reqs_bounds();
   return 0;
}
