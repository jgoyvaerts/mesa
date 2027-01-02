/* Copyright 2027 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

/* Unit tests for Gallium aurora GL_EXT_memory_object / GL_EXT_memory_object_fd:
 * - capabilities and device/driver UUID consistency
 * - invalid fd/handle/modifier/format/offset/alignment rejection with zero leaks
 * - producer content preservation (no BO zeroing or Gen9 metadata overwrite)
 * - AGX3 uncompressed external layout contract vs AGX2 compressed + fallback
 * - nonzero offsets for PIPE_BUFFER, linear 2D, tiled mipmapped 2D, and
 *   combined depth+stencil (PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
 * - shared-resource mip validity (agx_resource_valid for level > 0)
 *
 * Runs under the no-op DRM shim, so no GPU commands are executed.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/dma-buf.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/format/u_format.h"
#include "util/libsync.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,      \
                 #expr);                                                       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static int import_fd = -1;
static uint32_t import_handle;

int
drmIoctl(int fd, unsigned long request, void *arg)
{
   switch (request) {
   case DMA_BUF_IOCTL_EXPORT_SYNC_FILE:
      ((struct dma_buf_export_sync_file *)arg)->fd =
         open("/dev/null", O_RDWR | O_CLOEXEC);
      return 0;
   case SYNC_IOC_FILE_INFO:
      ((struct sync_file_info *)arg)->status = 1;
      return 0;
   case DMA_BUF_IOCTL_IMPORT_SYNC_FILE:
   case DMA_BUF_IOCTL_SYNC:
      return 0;
   default:
      break;
   }

   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret;
}

int
drmPrimeFDToHandle(int fd, int prime_fd, uint32_t *handle)
{
   (void)fd;
   if (prime_fd < 0 || prime_fd != import_fd) {
      errno = ENOENT;
      return -1;
   }

   *handle = import_handle;
   return 0;
}

static struct pipe_memory_object *
create_memobj_with_size(struct pipe_screen *screen, size_t size,
                        bool dedicated, uint8_t fill_byte)
{
   size = align64(size, AIL_PAGESIZE);

   struct drm_asahi_gem_create gem = {
      .size = size,
   };
   CHECK(!drmIoctl(agx_device(screen)->fd, DRM_IOCTL_ASAHI_GEM_CREATE, &gem));

   FILE *file = tmpfile();
   CHECK(file && !ftruncate(fileno(file), size));
   import_fd = fileno(file);
   import_handle = gem.handle;

   struct winsys_handle whandle = {
      .type = WINSYS_HANDLE_TYPE_FD,
      .handle = import_fd,
      .modifier = DRM_FORMAT_MOD_INVALID,
   };
   struct pipe_memory_object *pmemobj =
      screen->memobj_create_from_handle(screen, &whandle, dedicated);
   import_fd = -1;
   fclose(file);

   CHECK(pmemobj != NULL);
   CHECK(pmemobj->dedicated == dedicated);

   struct agx_memory_object *memobj = agx_memory_object(pmemobj);
   CHECK(memobj->bo != NULL);
   CHECK(memobj->bo->size == size);
   CHECK(p_atomic_read(&memobj->bo->refcnt) == 1);

   uint8_t *map = agx_bo_map(memobj->bo);
   CHECK(map != NULL);
   memset(map, fill_byte, size);

   return pmemobj;
}

static void
check_caps_and_uuids(struct pipe_screen *screen)
{
   CHECK(screen->caps.memobj);
   CHECK(screen->memobj_create_from_handle != NULL);
   CHECK(screen->memobj_destroy != NULL);
   CHECK(screen->resource_from_memobj != NULL);
   CHECK(screen->get_device_uuid != NULL);
   CHECK(screen->get_driver_uuid != NULL);

   uint8_t dev_uuid_screen[16] = {0}, dev_uuid_direct[16] = {0};
   uint8_t drv_uuid_screen[16] = {0}, drv_uuid_direct[16] = {0};
   screen->get_device_uuid(screen, (char *)dev_uuid_screen);
   agx_get_device_uuid(agx_device(screen), dev_uuid_direct);
   CHECK(memcmp(dev_uuid_screen, dev_uuid_direct, sizeof(dev_uuid_screen)) == 0);

   screen->get_driver_uuid(screen, (char *)drv_uuid_screen);
   agx_get_driver_uuid(drv_uuid_direct);
   CHECK(memcmp(drv_uuid_screen, drv_uuid_direct, sizeof(drv_uuid_screen)) == 0);
}

static void
check_invalid_inputs(struct pipe_screen *screen)
{
   /* Invalid fd, handle type, and modifier are rejected cleanly. */
   struct winsys_handle bad_fd = {
      .type = WINSYS_HANDLE_TYPE_FD,
      .handle = -1,
      .modifier = DRM_FORMAT_MOD_INVALID,
   };
   CHECK(screen->memobj_create_from_handle(screen, &bad_fd, true) == NULL);

   struct winsys_handle bad_type = {
      .type = WINSYS_HANDLE_TYPE_KMS,
      .handle = 0,
      .modifier = DRM_FORMAT_MOD_INVALID,
   };
   CHECK(screen->memobj_create_from_handle(screen, &bad_type, true) == NULL);

   struct winsys_handle bad_mod = {
      .type = WINSYS_HANDLE_TYPE_FD,
      .handle = 0,
      .modifier = DRM_FORMAT_MOD_LINEAR,
   };
   CHECK(screen->memobj_create_from_handle(screen, &bad_mod, true) == NULL);

   CHECK(screen->memobj_create_from_handle(screen, NULL, false) == NULL);
   screen->memobj_destroy(screen, NULL);

   struct pipe_memory_object *pmemobj =
      create_memobj_with_size(screen, 64 * 1024, false, 0x3C);
   struct agx_memory_object *memobj = agx_memory_object(pmemobj);

   CHECK(screen->resource_from_memobj(screen, NULL, pmemobj, 0) == NULL);

   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
   };
   CHECK(screen->resource_from_memobj(screen, &templ, NULL, 0) == NULL);

   /* Z24 formats are Gallium-emulated and must return NULL without asserting. */
   struct pipe_resource z24 = templ;
   z24.bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW;
   z24.format = PIPE_FORMAT_Z24X8_UNORM;
   CHECK(screen->resource_from_memobj(screen, &z24, pmemobj, 0) == NULL);
   z24.format = PIPE_FORMAT_Z24_UNORM_S8_UINT;
   CHECK(screen->resource_from_memobj(screen, &z24, pmemobj, 0) == NULL);

   /* OOB offset and arithmetic overflow are rejected without leaking BO refs. */
   CHECK(screen->resource_from_memobj(screen, &templ, pmemobj, 64 * 1024) ==
         NULL);
   CHECK(screen->resource_from_memobj(screen, &templ, pmemobj,
                                      UINT64_MAX - 127) == NULL);

   /* Unaligned texture offsets are rejected (128B tiled, 16B linear). */
   CHECK(screen->resource_from_memobj(screen, &templ, pmemobj, 64) == NULL);

   struct pipe_resource lin = templ;
   lin.bind |= PIPE_BIND_LINEAR;
   CHECK(screen->resource_from_memobj(screen, &lin, pmemobj, 8) == NULL);

   CHECK(p_atomic_read(&memobj->bo->refcnt) == 1);
   screen->memobj_destroy(screen, pmemobj);
}

static void
check_content_preservation_and_compression(struct pipe_screen *screen)
{
   const struct agx_device *dev = agx_device(screen);

   /* Verify that across all generations (AGX2 and AGX3), opaque-fd imports
    * always select uncompressed GPU_TILED regardless of dimensions, mipmaps,
    * or surplus BO size (matching Borealis hk_can_compress_create_info()).
    */
   static const struct {
      unsigned w, h, last_level;
   } cases[] = {
      { 32, 32, 0 },
      { 256, 256, 0 },
      { 256, 256, 8 },
      { 1920, 1080, 0 },
   };

   const size_t big_size = 16 * 1024 * 1024;
   struct pipe_memory_object *pmemobj =
      create_memobj_with_size(screen, big_size, false, 0x5A);
   struct agx_memory_object *memobj = agx_memory_object(pmemobj);

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = cases[i].w,
         .height0 = cases[i].h,
         .depth0 = 1,
         .array_size = 1,
         .last_level = cases[i].last_level,
         .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET |
                 PIPE_BIND_SHADER_IMAGE,
      };

      /* Suballocated at nonzero offset inside a large block. */
      const uint64_t off = 65536;
      struct pipe_resource *prsc =
         screen->resource_from_memobj(screen, &templ, pmemobj, off);
      CHECK(prsc != NULL);

      struct agx_resource *rsrc = agx_resource(prsc);
      CHECK(rsrc->bo == memobj->bo);
      CHECK(p_atomic_read(&memobj->bo->refcnt) == 2);
      CHECK(rsrc->base.is_shared);
      CHECK(agx_resource_is_shared(rsrc));
      CHECK(rsrc->bo_offset == off);
      CHECK(agx_map_gpu(rsrc) == rsrc->bo->va->addr + off);
      CHECK(rsrc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED);
      CHECK(!rsrc->layout.compressed);
      CHECK(rsrc->layout.writeable_image);

      /* Also check exact plain-sized dedicated BO (no compression metadata). */
      struct ail_layout plain = {
         .policy = ail_layout_policy_for_descriptor_generation(
            agx_chip_descriptor_generation(dev->chip)),
         .tiling = AIL_TILING_GPU,
         .compressed = false,
         .format = templ.format,
         .width_px = templ.width0,
         .height_px = templ.height0,
         .depth_px = 1,
         .sample_count_sa = 1,
         .levels = templ.last_level + 1,
         .writeable_image = true,
         .renderable = true,
      };
      ail_make_miptree(&plain);
      CHECK(rsrc->layout.size_B == plain.size_B);

      struct pipe_memory_object *tight =
         create_memobj_with_size(screen, plain.size_B, true, 0xA5);
      struct pipe_resource *ded =
         screen->resource_from_memobj(screen, &templ, tight, 0);
      CHECK(ded != NULL);
      CHECK(agx_resource(ded)->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED);
      CHECK(!agx_resource(ded)->layout.compressed);
      CHECK(agx_resource(ded)->layout.size_B == plain.size_B);

      pipe_resource_reference(&ded, NULL);
      screen->memobj_destroy(screen, tight);

      pipe_resource_reference(&prsc, NULL);
      CHECK(p_atomic_read(&memobj->bo->refcnt) == 1);
   }

   /* Producer bytes must remain untouched (no zeroing, no metadata init). */
   const uint8_t *map = agx_bo_map(memobj->bo);
   for (size_t i = 0; i < 65536 + 4096; ++i)
      CHECK(map[i] == 0x5A);

   screen->memobj_destroy(screen, pmemobj);
}

static void
check_nonzero_offsets_and_mips(struct pipe_screen *screen,
                               struct pipe_context *pctx)
{
   const size_t bo_size = 512 * 1024;
   struct pipe_memory_object *pmemobj =
      create_memobj_with_size(screen, bo_size, false, 0x11);
   struct agx_memory_object *memobj = agx_memory_object(pmemobj);
   uint8_t *bo_map = agx_bo_map(memobj->bo);

   /* 1. PIPE_BUFFER at nonzero byte offset (256B). */
   const uint64_t buf_off = 256;
   const unsigned buf_size = 1024;
   for (unsigned i = 0; i < buf_size; ++i)
      bo_map[buf_off + i] = (uint8_t)(0x40 + (i & 0x3f));

   struct pipe_resource buf_templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = buf_size,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_SHADER_BUFFER,
   };
   struct pipe_resource *buf =
      screen->resource_from_memobj(screen, &buf_templ, pmemobj, buf_off);
   CHECK(buf != NULL);

   struct agx_resource *buf_rsrc = agx_resource(buf);
   CHECK(buf_rsrc->bo_offset == buf_off);
   CHECK(buf_rsrc->base.is_shared);
   CHECK(agx_map_gpu(buf_rsrc) == buf_rsrc->bo->va->addr + buf_off);
   CHECK(agx_resource_valid(buf_rsrc, 0));
   CHECK(agx_valid_buffer_range_intersects(buf_rsrc, 0, buf_size));

   uint64_t param_off = 0;
   CHECK(screen->resource_get_param(screen, pctx, buf, 0, 0, 0,
                                    PIPE_RESOURCE_PARAM_OFFSET, 0, &param_off));
   CHECK(param_off == buf_off);

   /* CPU transfer map must read and write at buf_off, leaving BO[0..255] intact. */
   struct pipe_transfer *xfer = NULL;
   uint8_t *mapped = pipe_buffer_map(pctx, buf, PIPE_MAP_READ | PIPE_MAP_WRITE,
                                     &xfer);
   CHECK(mapped != NULL && xfer != NULL);
   CHECK(mapped == bo_map + buf_off);
   for (unsigned i = 0; i < buf_size; ++i)
      CHECK(mapped[i] == (uint8_t)(0x40 + (i & 0x3f)));
   mapped[0] = 0xEE;
   mapped[buf_size - 1] = 0xDD;
   pipe_buffer_unmap(pctx, xfer);

   CHECK(bo_map[0] == 0x11);
   CHECK(bo_map[buf_off] == 0xEE);
   CHECK(bo_map[buf_off + buf_size - 1] == 0xDD);

   /* 2. Linear 2D texture at nonzero offset (16 KiB). */
   const uint64_t lin_off = 16384;
   struct pipe_resource lin_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET |
              PIPE_BIND_LINEAR,
   };
   struct pipe_resource *lin =
      screen->resource_from_memobj(screen, &lin_templ, pmemobj, lin_off);
   CHECK(lin != NULL);

   struct agx_resource *lin_rsrc = agx_resource(lin);
   CHECK(lin_rsrc->modifier == DRM_FORMAT_MOD_LINEAR);
   CHECK(lin_rsrc->bo_offset == lin_off);
   CHECK(agx_map_gpu(lin_rsrc) == lin_rsrc->bo->va->addr + lin_off);

   bo_map[lin_off + 0] = 0x12;
   bo_map[lin_off + 1] = 0x34;
   bo_map[lin_off + 2] = 0x56;
   bo_map[lin_off + 3] = 0x78;

   struct pipe_box box = {
      .x = 0,
      .y = 0,
      .z = 0,
      .width = 4,
      .height = 4,
      .depth = 1,
   };
   uint8_t *lin_map = pctx->texture_map(pctx, lin, 0, PIPE_MAP_READ, &box, &xfer);
   CHECK(lin_map != NULL && xfer != NULL);
   CHECK(lin_map == bo_map + lin_off);
   CHECK(lin_map[0] == 0x12 && lin_map[1] == 0x34 &&
         lin_map[2] == 0x56 && lin_map[3] == 0x78);
   pctx->texture_unmap(pctx, xfer);

   /* 3. Tiled mipmapped 2D texture at nonzero offset (64 KiB). */
   const uint64_t mip_off = 65536;
   struct pipe_resource mip_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .last_level = 3,
      .bind = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *mip =
      screen->resource_from_memobj(screen, &mip_templ, pmemobj, mip_off);
   CHECK(mip != NULL);

   struct agx_resource *mip_rsrc = agx_resource(mip);
   CHECK(mip_rsrc->bo_offset == mip_off);
   CHECK(agx_map_gpu(mip_rsrc) == mip_rsrc->bo->va->addr + mip_off);

   /* Every mip level must report valid without tripping single-level asserts. */
   for (unsigned lvl = 0; lvl <= mip_templ.last_level; ++lvl) {
      CHECK(agx_resource_valid(mip_rsrc, lvl));
      CHECK(agx_map_texture_cpu(mip_rsrc, lvl, 0) ==
            bo_map + mip_off + ail_get_layer_level_B(&mip_rsrc->layout, 0, lvl));
   }

   pipe_resource_reference(&mip, NULL);
   pipe_resource_reference(&lin, NULL);
   pipe_resource_reference(&buf, NULL);
   CHECK(p_atomic_read(&memobj->bo->refcnt) == 1);
   screen->memobj_destroy(screen, pmemobj);
}

static void
check_combined_depth_stencil(struct pipe_screen *screen)
{
   const struct agx_device *dev = agx_device(screen);
   const bool is_agx3 = agx_gallium_descriptor_generation_is_agx3(
      agx_chip_descriptor_generation(dev->chip));

   struct pipe_resource ds_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
   };

   const uint64_t ds_off = 16384;
   struct pipe_memory_object *pmemobj =
      create_memobj_with_size(screen, 256 * 1024, false, 0x77);
   struct agx_memory_object *memobj = agx_memory_object(pmemobj);

   struct pipe_resource *ds =
      screen->resource_from_memobj(screen, &ds_templ, pmemobj, ds_off);
   CHECK(ds != NULL);
   CHECK(ds->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT);

   struct agx_resource *z_rsrc = agx_resource(ds);
   struct agx_resource *s_rsrc = z_rsrc->separate_stencil;
   CHECK(s_rsrc != NULL);
   CHECK(z_rsrc->layout.format == PIPE_FORMAT_Z32_FLOAT);
   CHECK(s_rsrc->layout.format == PIPE_FORMAT_S8_UINT);
   CHECK(z_rsrc->bo == memobj->bo);
   CHECK(s_rsrc->bo == memobj->bo);
   CHECK(p_atomic_read(&memobj->bo->refcnt) == 3);
   CHECK(z_rsrc->bo_offset == ds_off);
   CHECK(s_rsrc->bo_offset ==
         ds_off + align64(z_rsrc->layout.size_B, AIL_CACHELINE));
   CHECK(agx_map_gpu(z_rsrc) == memobj->bo->va->addr + z_rsrc->bo_offset);
   CHECK(agx_map_gpu(s_rsrc) == memobj->bo->va->addr + s_rsrc->bo_offset);

   if (is_agx3) {
      CHECK(!z_rsrc->layout.compressed);
      CHECK(!s_rsrc->layout.compressed);
   }

   /* Destroying the combined resource via screen->resource_destroy must drop
    * both depth and stencil BO references.
    */
   pipe_resource_reference(&ds, NULL);
   CHECK(p_atomic_read(&memobj->bo->refcnt) == 1);
   screen->memobj_destroy(screen, pmemobj);

   /* Failure path: 64x64 Z32_FLOAT uncompressed is exactly 16384 B (1 page),
    * so a 1-page BO fits the depth plane only and leaves 0 bytes for stencil.
    * Must fail cleanly and drop the depth BO reference without leaking.
    */
   struct pipe_memory_object *small =
      create_memobj_with_size(screen, AIL_PAGESIZE, true, 0x22);
   struct agx_memory_object *small_mem = agx_memory_object(small);
   struct pipe_resource *fail =
      screen->resource_from_memobj(screen, &ds_templ, small, 0);
   CHECK(fail == NULL);
   CHECK(p_atomic_read(&small_mem->bo->refcnt) == 1);
   screen->memobj_destroy(screen, small);
}

/* Single-mip layered depth/stencil imports must use page-aligned layers to
 * match Borealis (hk_image.c leaves layout.g18g false on all chips, including
 * G18G, where private Gallium allocations keep compact sub-page Z/S layers).
 */
static void
check_layered_depth_stencil(struct pipe_screen *screen)
{
   const uint64_t off = AIL_PAGESIZE;
   struct pipe_memory_object *pmemobj =
      create_memobj_with_size(screen, 256 * 1024, false, 0x66);
   struct agx_memory_object *memobj = agx_memory_object(pmemobj);
   uint8_t *bo_map = agx_bo_map(memobj->bo);

   /* 1. Single-mip 32x32 2-layer Z32_FLOAT: one level is 4096 B (< 16 KiB),
    *    so Borealis pads each layer to AIL_PAGESIZE (16384 B) -> 32768 B total.
    */
   struct pipe_resource z_templ = {
      .target = PIPE_TEXTURE_2D_ARRAY,
      .format = PIPE_FORMAT_Z32_FLOAT,
      .width0 = 32,
      .height0 = 32,
      .depth0 = 1,
      .array_size = 2,
      .last_level = 0,
      .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *z =
      screen->resource_from_memobj(screen, &z_templ, pmemobj, off);
   CHECK(z != NULL);

   struct agx_resource *z_rsrc = agx_resource(z);
   CHECK(!z_rsrc->layout.compressed);
   CHECK(z_rsrc->layout.levels == 1);
   CHECK(z_rsrc->layout.depth_px == 2);
   CHECK(z_rsrc->layout.layer_stride_B == AIL_PAGESIZE);
   CHECK(z_rsrc->layout.page_aligned_layers);
   CHECK(z_rsrc->layout.size_B == 2u * AIL_PAGESIZE);
   CHECK(ail_get_layer_level_B(&z_rsrc->layout, 0, 0) == 0);
   CHECK(ail_get_layer_level_B(&z_rsrc->layout, 1, 0) == AIL_PAGESIZE);
   CHECK(agx_map_texture_cpu(z_rsrc, 0, 0) == bo_map + off);
   CHECK(agx_map_texture_cpu(z_rsrc, 0, 1) == bo_map + off + AIL_PAGESIZE);
   CHECK(agx_map_texture_gpu(z_rsrc, 1) ==
         memobj->bo->va->addr + off + AIL_PAGESIZE);

   pipe_resource_reference(&z, NULL);
   CHECK(p_atomic_read(&memobj->bo->refcnt) == 1);

   /* 2. Single-mip 32x32 2-layer Z32_FLOAT_S8X24_UINT: both depth (Z32_FLOAT)
    *    and stencil (S8_UINT) planes must use AIL_PAGESIZE layer strides
    *    (32768 B each), placing stencil at off + 32768 B without overlapping
    *    depth layer 1.
    */
   struct pipe_resource ds_templ = z_templ;
   ds_templ.format = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;

   struct pipe_resource *ds =
      screen->resource_from_memobj(screen, &ds_templ, pmemobj, off);
   CHECK(ds != NULL);
   CHECK(ds->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT);

   z_rsrc = agx_resource(ds);
   struct agx_resource *s_rsrc = z_rsrc->separate_stencil;
   CHECK(s_rsrc != NULL);
   CHECK(!z_rsrc->layout.compressed && !s_rsrc->layout.compressed);
   CHECK(z_rsrc->layout.levels == 1 && s_rsrc->layout.levels == 1);
   CHECK(z_rsrc->layout.depth_px == 2 && s_rsrc->layout.depth_px == 2);
   CHECK(z_rsrc->layout.layer_stride_B == AIL_PAGESIZE);
   CHECK(z_rsrc->layout.page_aligned_layers);
   CHECK(z_rsrc->layout.size_B == 2u * AIL_PAGESIZE);
   CHECK(s_rsrc->layout.layer_stride_B == AIL_PAGESIZE);
   CHECK(s_rsrc->layout.page_aligned_layers);
   CHECK(s_rsrc->layout.size_B == 2u * AIL_PAGESIZE);
   CHECK(z_rsrc->bo_offset == off);
   CHECK(s_rsrc->bo_offset == off + 2u * AIL_PAGESIZE);
   CHECK(agx_map_gpu(z_rsrc) == memobj->bo->va->addr + off);
   CHECK(agx_map_gpu(s_rsrc) == memobj->bo->va->addr + off + 2u * AIL_PAGESIZE);
   CHECK(agx_map_texture_cpu(z_rsrc, 0, 1) == bo_map + off + AIL_PAGESIZE);
   CHECK(agx_map_texture_cpu(s_rsrc, 0, 0) == bo_map + off + 2u * AIL_PAGESIZE);
   CHECK(agx_map_texture_cpu(s_rsrc, 0, 1) == bo_map + off + 3u * AIL_PAGESIZE);
   CHECK(p_atomic_read(&memobj->bo->refcnt) == 3);

   pipe_resource_reference(&ds, NULL);
   CHECK(p_atomic_read(&memobj->bo->refcnt) == 1);
   screen->memobj_destroy(screen, pmemobj);

   /* Failure path: 2 pages (32 KiB) fits only the page-aligned 2-layer depth
    * plane and leaves 0 bytes for the 2-layer stencil plane (64 KiB required).
    * Compact G18G strides would have computed 8192 + 2048 = 10240 B and
    * accepted this undersized BO.
    */
   struct pipe_memory_object *small =
      create_memobj_with_size(screen, 2u * AIL_PAGESIZE, true, 0x33);
   struct agx_memory_object *small_mem = agx_memory_object(small);
   struct pipe_resource *fail =
      screen->resource_from_memobj(screen, &ds_templ, small, 0);
   CHECK(fail == NULL);
   CHECK(p_atomic_read(&small_mem->bo->refcnt) == 1);
   screen->memobj_destroy(screen, small);
}

static void
check_clear_buffer_bo_offset_alignment(struct pipe_screen *screen,
                                       struct pipe_context *pctx)
{
   struct agx_context *ctx = agx_context(pctx);
   pctx->flush(pctx, NULL, 0);

   struct pipe_memory_object *pmemobj =
      create_memobj_with_size(screen, AIL_PAGESIZE, false, 0x55);
   struct agx_memory_object *memobj = agx_memory_object(pmemobj);
   uint8_t *bo_map = agx_bo_map(memobj->bo);

   struct pipe_resource buf_templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 128,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_SHADER_BUFFER,
   };

   /* 1. bo_offset=4 with 16-byte clear value at offset=0, size=64: logical
    *    offset is 16-byte aligned, but GPU VA (va + 4) is only 4-byte aligned.
    *    Must not dispatch libagx_fill_uint4 to a misaligned 16B VA; must fall
    *    back to CPU u_default_clear_buffer() and write at bo_offset + offset.
    */
   struct pipe_resource *buf4 =
      screen->resource_from_memobj(screen, &buf_templ, pmemobj, 4);
   CHECK(buf4 != NULL);
   CHECK(agx_resource(buf4)->bo_offset == 4);

   const uint8_t pat16[16] = {
      0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
      0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
   };
   pctx->clear_buffer(pctx, buf4, 0, 64, pat16, sizeof(pat16));
   CHECK(!(ctx->batch && agx_batch_is_active(ctx->batch)));
   for (unsigned i = 0; i < 4; ++i)
      CHECK(bo_map[i] == 0x55);
   for (unsigned i = 0; i < 64; ++i)
      CHECK(bo_map[4 + i] == pat16[i % 16]);
   CHECK(bo_map[68] == 0x55);

   /* 2. bo_offset=2 with 4-byte clear value at offset=0, size=12 and size=64:
    *    GPU VA (va + 2) is neither 16-byte nor 4-byte aligned. Must fall back
    *    to CPU instead of dispatching libagx_fill / libagx_fill_uint4.
    */
   memset(bo_map, 0x66, 256);
   struct pipe_resource *buf2 =
      screen->resource_from_memobj(screen, &buf_templ, pmemobj, 2);
   CHECK(buf2 != NULL);
   CHECK(agx_resource(buf2)->bo_offset == 2);

   const uint8_t pat4[4] = {0xaa, 0xbb, 0xcc, 0xdd};
   pctx->clear_buffer(pctx, buf2, 0, 12, pat4, sizeof(pat4));
   CHECK(!(ctx->batch && agx_batch_is_active(ctx->batch)));
   CHECK(bo_map[0] == 0x66 && bo_map[1] == 0x66);
   for (unsigned i = 0; i < 12; ++i)
      CHECK(bo_map[2 + i] == pat4[i % 4]);
   CHECK(bo_map[14] == 0x66);

   memset(bo_map, 0x77, 256);
   pctx->clear_buffer(pctx, buf2, 0, 64, pat4, sizeof(pat4));
   CHECK(!(ctx->batch && agx_batch_is_active(ctx->batch)));
   CHECK(bo_map[0] == 0x77 && bo_map[1] == 0x77);
   for (unsigned i = 0; i < 64; ++i)
      CHECK(bo_map[2 + i] == pat4[i % 4]);
   CHECK(bo_map[66] == 0x77);

   /* 3. bo_offset=4 + logical offset=12 -> GPU VA (va + 16) IS 16-byte aligned:
    *    the GPU libagx_fill_uint4 fast path stays enabled when precompiled
    *    kernels are launchable.
    */
   pctx->clear_buffer(pctx, buf4, 12, 64, pat16, sizeof(pat16));
   CHECK(ctx->batch && agx_batch_is_active(ctx->batch));
   pctx->flush(pctx, NULL, 0);

   /* 4. size=0 must be a clean no-op without starting a batch or writing. */
   memset(bo_map, 0x88, 64);
   pctx->clear_buffer(pctx, buf4, 0, 0, pat4, sizeof(pat4));
   CHECK(!(ctx->batch && agx_batch_is_active(ctx->batch)));
   for (unsigned i = 0; i < 64; ++i)
      CHECK(bo_map[i] == 0x88);

   /* 5. Missing BO VA falls back cleanly without crashing in agx_map_gpu(). */
   struct agx_resource *rsrc4 = agx_resource(buf4);
   struct agx_va *saved_va = rsrc4->bo->va;
   rsrc4->bo->va = NULL;
   memset(bo_map, 0x99, 64);
   pctx->clear_buffer(pctx, buf4, 12, 16, pat16, sizeof(pat16));
   rsrc4->bo->va = saved_va;
   CHECK(!(ctx->batch && agx_batch_is_active(ctx->batch)));
   for (unsigned i = 0; i < 16; ++i)
      CHECK(bo_map[16 + i] == pat16[i]);

   pipe_resource_reference(&buf2, NULL);
   pipe_resource_reference(&buf4, NULL);
   CHECK(p_atomic_read(&memobj->bo->refcnt) == 1);
   screen->memobj_destroy(screen, pmemobj);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   driOptionCache info = {0}, cache = {0};
   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));

   struct pipe_screen_config config = {
      .options = &cache,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen != NULL);

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx != NULL);

   check_caps_and_uuids(screen);
   check_invalid_inputs(screen);
   check_content_preservation_and_compression(screen);
   check_nonzero_offsets_and_mips(screen, pctx);
   check_combined_depth_stencil(screen);
   check_layered_depth_stencil(screen);
   check_clear_buffer_bo_offset_alignment(screen, pctx);

   pctx->destroy(pctx);
   screen->destroy(screen);
   driDestroyOptionCache(&cache);
   driDestroyOptionInfo(&info);
   close(fd);

   fprintf(stderr, "agx memobj: ok\n");
   return 0;
}
