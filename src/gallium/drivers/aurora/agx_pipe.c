/*
 * Copyright 2010 Red Hat Inc.
 * Copyright 2014-2017 Broadcom
 * Copyright 2019-2020 Collabora, Ltd.
 * Copyright 2006 VMware, Inc.
 * SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <stdio.h>
#include <xf86drm.h>
#include <linux/dma-buf.h>
#include "aurora/compiler/agx_compile.h"
#include "aurora/layout/layout.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx3b_compression.h"
#include "aurora/lib/agx_depth_bias.h"
#include "aurora/lib/agx_zls_pixels.h"
#include "aurora/lib/decode.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "gallium/auxiliary/renderonly/renderonly.h"
#include "gallium/auxiliary/util/u_debug_cb.h"
#include "gallium/auxiliary/util/u_framebuffer.h"
#include "gallium/auxiliary/util/u_sample_positions.h"
#include "gallium/auxiliary/util/u_surface.h"
#include "gallium/auxiliary/util/u_transfer.h"
#include "gallium/auxiliary/util/u_transfer_helper.h"
#include "pipe/p_context.h"
#include "pipe/p_defines.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/bitscan.h"
#include "util/cache_ops.h"
#include "util/format/u_format.h"
#include "util/format/u_formats.h"
#include "util/half_float.h"
#include "util/macros.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/timespec.h"
#include "util/u_cpu_detect.h"
#include "util/u_debug.h"
#include "util/libsync.h"
#include "util/u_drm.h"
#include "util/u_gen_mipmap.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_process.h"
#include "util/u_resource.h"
#include "util/u_screen.h"
#include "util/u_upload_mgr.h"
#include "util/xmlconfig.h"
#include "agx_bg_eot.h"
#include "agx_bo.h"
#include "agx_device.h"
#include "agx_disk_cache.h"
#include "agx_fence.h"
#include "agx_helpers.h"
#include "agx_native_descriptor.h"
#include "agx_pack.h"
#include "agx_public.h"
#include "agx_state.h"
#include "agx_tilebuffer.h"
#include "libagx_shaders.h"
#include "shader_enums.h"

uint64_t agx_best_modifiers[] = {
   DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
   DRM_FORMAT_MOD_APPLE_GPU_TILED,
   DRM_FORMAT_MOD_APPLE_INTERCHANGE,
   DRM_FORMAT_MOD_LINEAR,
};

/* These limits are arbitrarily chosen and subject to change as
 * we discover more workloads with heavy shadowing.
 *
 * Maximum size of a shadowed object in bytes.
 * Hint: 1024x1024xRGBA8 = 4 MiB. Go higher for compression.
 */
#define MAX_SHADOW_BYTES (6 * 1024 * 1024)

/* Maximum cumulative size to shadow an object before we flush.
 * Allows shadowing a 4MiB + meta object 8 times with the logic
 * below (+1 shadow offset implied).
 */
#define MAX_TOTAL_SHADOW_BYTES (32 * 1024 * 1024)

void agx_init_state_functions(struct pipe_context *ctx);

/*
 * resource
 */

const static char *s_tiling[] = {
   [AIL_TILING_LINEAR] = "LINR",
   [AIL_TILING_GPU] = "GPU",
   [AIL_TILING_INTERCHANGE] = "INTR",
};

#define rsrc_debug(res, ...)                                                   \
   do {                                                                        \
      if (agx_device((res)->base.b.screen)->debug & AGX_DBG_RESOURCE)          \
         agx_msg(__VA_ARGS__);                                                 \
   } while (0)

static void
agx_resource_debug(struct agx_resource *res, const char *msg)
{
   if (!(agx_device(res->base.b.screen)->debug & AGX_DBG_RESOURCE))
      return;

   int ino = -1;
   if (res->bo->prime_fd >= 0) {
      struct stat sb;
      if (!fstat(res->bo->prime_fd, &sb))
         ino = sb.st_ino;
   }

   agx_msg(
      "%s%s %dx%dx%d %dL %d/%dM %dS M:%llx %s%s %s%s S:0x%llx LS:0x%llx CS:0x%llx "
      "Base=0x%llx Size=0x%llx Meta=0x%llx/0x%llx (%s) %s%s%s%s%s%sfd:%d(%d) B:%x H:%x/%x @ %p\n",
      msg ?: "", util_format_short_name(res->base.b.format), res->base.b.width0,
      res->base.b.height0, res->base.b.depth0, res->base.b.array_size,
      res->base.b.last_level, res->layout.levels, res->layout.sample_count_sa,
      (long long)res->modifier, s_tiling[res->layout.tiling],
      res->layout.compressed ? " COMP" : "",
      res->layout.mipmapped_z ? "MZ " : "",
      res->layout.page_aligned_layers ? "PL " : "",
      (long long)res->layout.linear_stride_B,
      (long long)res->layout.layer_stride_B,
      (long long)res->layout.compression_layer_stride_B,
      (long long)(res->bo->va->addr + res->bo_offset),
      (long long)res->layout.size_B,
      res->layout.metadata_offset_B
         ? ((long long)(res->bo->va->addr + res->bo_offset) +
            res->layout.metadata_offset_B)
         : 0,
      (long long)res->layout.metadata_offset_B, res->bo->label,
      res->bo->flags & AGX_BO_SHARED ? "SH " : "",
      res->bo->flags & AGX_BO_LOW_VA ? "LO " : "",
      res->bo->flags & AGX_BO_EXEC ? "EX " : "",
      res->bo->flags & AGX_BO_WRITEBACK ? "WB " : "",
      res->bo->flags & AGX_BO_SHAREABLE ? "SA " : "",
      res->bo->flags & AGX_BO_READONLY ? "RO " : "", res->bo->prime_fd, ino,
      res->base.b.bind, res->bo->handle, res->bo->uapi_handle, res);
}

static void
agx_resource_set_stencil(struct pipe_resource *prsrc,
                         struct pipe_resource *stencil)
{
   struct agx_resource *rsrc = agx_resource(prsrc);
   rsrc->separate_stencil = agx_resource(stencil);
   agx_resource_bump_desc_generation(rsrc);
}

static struct pipe_resource *
agx_resource_get_stencil(struct pipe_resource *prsrc)
{
   return (struct pipe_resource *)agx_resource(prsrc)->separate_stencil;
}

static void
agx_resource_setup(struct agx_device *dev, struct agx_resource *nresource)
{
   struct pipe_resource *templ = &nresource->base.b;

   nresource->layout = (struct ail_layout){
      .policy = ail_layout_policy_for_descriptor_generation(
         agx_chip_descriptor_generation(dev->chip)),
      .tiling = ail_drm_modifier_to_tiling(nresource->modifier),
      .compressed = ail_is_drm_modifier_compressed(nresource->modifier),
      .mipmapped_z = templ->target == PIPE_TEXTURE_3D,
      .format = templ->format,
      .width_px = templ->width0,
      .height_px = templ->height0,
      .depth_px = templ->depth0 * templ->array_size,
      .sample_count_sa = MAX2(templ->nr_samples, 1),
      .levels = templ->last_level + 1,
      .writeable_image = templ->bind & PIPE_BIND_SHADER_IMAGE,
      /* G18G keeps sample-dependent metadata tiles and compact Z/S layers. */
      .g18g = agx_chip_is_agx3d(dev->chip),

      /* Ostensibly this should be based on the bind, but Gallium bind flags are
       * notoriously unreliable. The only cost of setting this excessively is a
       * bit of extra memory use for layered textures, which isn't worth trying
       * to optimize.
       */
      .renderable = true,
   };
}

static void
agx_resource_set_damage_region(struct pipe_screen *screen,
                               struct pipe_resource *resource,
                               unsigned int nrects,
                               const struct pipe_box *rects)
{
   /* A valid Asahi render target is conservatively reloaded in full when a
    * batch starts. That is already the strongest implementation of
    * KHR_partial_update's preservation contract: pixels outside the supplied
    * region survive even when an application underestimates its damage.
    *
    * Keep the hint side-effect free until the command stream has a native
    * tile-enable map. Restricting the render area without one would skip the
    * stores needed to preserve untouched tiles across GBM buffer reuse.
    */
   (void)screen;
   (void)resource;
   (void)nrects;
   (void)rects;
}

static bool
agx_video_interchange_supported(const struct agx_device *dev,
                                enum pipe_format format)
{
   if (!dev->libagx_programs)
      return false;

   if (agx_video_interchange_ax12_format(format))
      return dev->libagx_programs[LIBAGX_AX12_DECODE_Y] &&
             dev->libagx_programs[LIBAGX_AX12_DECODE_UV];

   if (agx_video_interchange_ax03_format(format))
      return dev->libagx_programs[LIBAGX_AX03_DECODE_Y] &&
             dev->libagx_programs[LIBAGX_AX03_DECODE_UV];

   return false;
}

static struct pipe_resource *
agx_resource_from_video_interchange(struct pipe_screen *pscreen,
                                    const struct pipe_resource *templat,
                                    struct winsys_handle *whandle)
{
   struct agx_device *dev = agx_device(pscreen);

   if (util_format_get_num_planes(templat->format) > 1 ||
       (whandle->offset & 127) != 0)
      return NULL;

   if (templat->bind & (PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SHADER_IMAGE))
      return NULL;

   if (!agx_video_interchange_supported(dev, templat->format) ||
       templat->target != PIPE_TEXTURE_2D || templat->last_level != 0 ||
       templat->depth0 != 1 || templat->array_size > 1 ||
       templat->nr_samples > 1 || templat->width0 < 1 ||
       templat->height0 < 1 || templat->width0 > 16384 ||
       templat->height0 > 16384)
      return NULL;

   const bool is_ax12 = agx_video_interchange_ax12_format(templat->format);
   const bool uv = (templat->format == PIPE_FORMAT_R8G8_UNORM ||
                    templat->format == PIPE_FORMAT_R16G16_UNORM);
   const unsigned tile = uv ? 16 : 32;
   const uint32_t slot_B = agx_video_interchange_slot_B(is_ax12, uv);
   const uint32_t meta_B = uv ? 8 : 32;

   struct agx_resource *rsc = CALLOC_STRUCT(agx_resource);
   if (!rsc)
      return NULL;

   rsc->desc_generation = 1;
   rsc->modifier = DRM_FORMAT_MOD_APPLE_INTERCHANGE;

   struct pipe_resource *prsc = &rsc->base.b;
   *prsc = *templat;
   pipe_reference_init(&prsc->reference, 1);
   prsc->screen = pscreen;
   prsc->bind |= PIPE_BIND_SHARED;

   struct agx_interchange_video *iv = &rsc->interchange;
   iv->enabled = true;
   iv->is_ax12 = is_ax12;
   iv->uv = uv;
   iv->out_w = templat->width0;
   iv->out_h = templat->height0;
   iv->cols = DIV_ROUND_UP(iv->out_w, tile);
   iv->rows = DIV_ROUND_UP(iv->out_h, tile);
   iv->meta_cols = util_next_power_of_two(iv->cols);
   iv->meta_rows = util_next_power_of_two(iv->rows);
   iv->data_size_B = align64((uint64_t)iv->cols * iv->rows * slot_B, 128);
   iv->meta_size_B =
      align64((uint64_t)iv->meta_cols * iv->meta_rows * meta_B, 128);
   iv->src_offset_B = whandle->offset;
   /* Row pitch is nominal for AX12/AX03 (e.g. P030 dense pitch or P010 2*w);
    * store it for get_handle/GBM queries without rejecting on ail stride. */
   iv->pitch_B = whandle->stride;

   uint64_t plane_size_B, end_B;
   if (__builtin_add_overflow(iv->data_size_B, iv->meta_size_B,
                              &plane_size_B) ||
       __builtin_add_overflow(iv->src_offset_B, plane_size_B, &end_B)) {
      FREE(rsc);
      return NULL;
   }

   iv->src_bo = agx_bo_import(dev, whandle->handle);
   if (!iv->src_bo) {
      FREE(rsc);
      return NULL;
   }

   if (end_B > iv->src_bo->size) {
      agx_bo_unreference(dev, iv->src_bo);
      FREE(rsc);
      return NULL;
   }

   rsc->layout = (struct ail_layout){
      .policy = ail_layout_policy_for_descriptor_generation(
         agx_chip_descriptor_generation(dev->chip)),
      .tiling = AIL_TILING_LINEAR,
      .format = templat->format,
      .width_px = iv->out_w,
      .height_px = iv->out_h,
      .depth_px = 1,
      .levels = 1,
      .sample_count_sa = 1,
      .writeable_image = true,
   };
   ail_make_miptree(&rsc->layout);

   rsc->bo = agx_bo_create(dev, align64(rsc->layout.size_B, AIL_PAGESIZE),
                           AIL_PAGESIZE, AGX_BO_ZERO_ON_REUSE,
                           is_ax12 ? "AX12 shadow" : "AX03 shadow");
   if (!rsc->bo) {
      agx_bo_unreference(dev, iv->src_bo);
      FREE(rsc);
      return NULL;
   }

   threaded_resource_init(prsc, false);
   rsc->base.is_shared = true;
   BITSET_SET(rsc->data_valid, 0);

   agx_resource_debug(rsc, "Import (video interchange): ");
   return prsc;
}

static struct pipe_resource *
agx_resource_from_handle(struct pipe_screen *pscreen,
                         const struct pipe_resource *templat,
                         struct winsys_handle *whandle, unsigned usage)
{
   struct agx_device *dev = agx_device(pscreen);
   struct agx_resource *rsc;
   struct pipe_resource *prsc;

   assert(whandle->type == WINSYS_HANDLE_TYPE_FD);

   if (whandle->modifier == DRM_FORMAT_MOD_APPLE_INTERCHANGE &&
       agx_video_interchange_format(templat->format))
      return agx_resource_from_video_interchange(pscreen, templat, whandle);

   rsc = CALLOC_STRUCT(agx_resource);
   if (!rsc)
      return NULL;

   rsc->desc_generation = 1;

   rsc->modifier = whandle->modifier == DRM_FORMAT_MOD_INVALID
                      ? DRM_FORMAT_MOD_LINEAR
                      : whandle->modifier;

   /* We need strides to be aligned. ail asserts this, but we want to fail
    * gracefully so the app can handle the error.
    */
   if (rsc->modifier == DRM_FORMAT_MOD_LINEAR && (whandle->stride % 16) != 0) {
      FREE(rsc);
      return NULL;
   }

   if (rsc->modifier == DRM_FORMAT_MOD_APPLE_INTERCHANGE &&
       (!agx_gallium_dmabuf_modifier_supported(
           dev->chip, (dev->debug & AGX_DBG_NOCOMPRESS) != 0, rsc->modifier,
           templat->format) ||
        templat->target != PIPE_TEXTURE_2D || templat->last_level ||
        templat->depth0 != 1 || templat->array_size > 1 ||
        templat->nr_samples > 1 || templat->width0 < 16 ||
        templat->height0 < 16)) {
      FREE(rsc);
      return NULL;
   }

   /* On legacy G15 kernels, a compressed shared Z/S import cannot be
    * decompressed in place, and the kernel refuses compressed stencil and
    * layered or multisampled compressed depth (EOPNOTSUPP/ENOTSUPP). Reject
    * those layouts when bound for depth/stencil rendering. Single-sample,
    * single-layer depth-only imports and sample-only imports stay. */
   if (agx_dev_g15_legacy_zls_compression_restricted(dev) &&
       rsc->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED &&
       (templat->bind & PIPE_BIND_DEPTH_STENCIL) &&
       (util_format_has_stencil(util_format_description(templat->format)) ||
        templat->nr_samples > 1 || templat->array_size > 1)) {
      FREE(rsc);
      return NULL;
   }

   prsc = &rsc->base.b;

   *prsc = *templat;

   pipe_reference_init(&prsc->reference, 1);
   prsc->screen = pscreen;

   /* Set PIPE_BIND_SCANOUT for lazy on-demand creation of renderonly
    * scanout resource if agx_resource_get_handle is called for
    * WINSYS_HANDLE_TYPE_KMS on a kms-ro screen.
    */
   prsc->bind |= PIPE_BIND_SHARED | PIPE_BIND_SCANOUT;

   agx_resource_setup(dev, rsc);

   /* An import can never move to another BO, so binding it as a writable
    * shader image must not need the reallocation in agx_decompress(). That
    * would leave the dma-buf behind. An uncompressed layout can be written as
    * is, so mark it writeable up front, as the Vulkan driver marks every
    * uncompressed image.
    */
   rsc->layout.writeable_image = !rsc->layout.compressed;

   if (rsc->layout.tiling == AIL_TILING_LINEAR) {
      rsc->layout.linear_stride_B = whandle->stride;
      rsc->layout.level_offsets_B[0] = whandle->offset;
   } else if (whandle->stride != ail_get_wsi_stride_B(&rsc->layout, 0) ||
              whandle->offset != 0) {
      FREE(rsc);
      return NULL;
   }

   ail_make_miptree(&rsc->layout);

   /* Validate all modifier geometry before acquiring a BO reference.  A
    * rejected Wayland/X11 dma-buf import is routine during resize and format
    * renegotiation; importing first leaked one reference for every malformed
    * tiled stride or offset.
    */
   rsc->bo = agx_bo_import(dev, whandle->handle);
   /* Sometimes an import can fail e.g. on an invalid buffer fd, out of
    * memory space to mmap it etc.
    */
   if (!rsc->bo) {
      FREE(rsc);
      return NULL;
   }

   /* The modifier layout includes metadata and any external base offset. Do
    * not let a short dma-buf become a GPU out-of-bounds access. */
   if (rsc->layout.size_B > rsc->bo->size) {
      agx_bo_unreference(dev, rsc->bo);
      FREE(rsc);
      return NULL;
   }

   threaded_resource_init(prsc, false);
   rsc->base.is_shared = true;

   if (prsc->target == PIPE_BUFFER) {
      assert(rsc->layout.tiling == AIL_TILING_LINEAR);
      util_range_init(&rsc->valid_buffer_range);
   }

   agx_resource_debug(rsc, "Import: ");

   return prsc;
}

/* rsrc->layout describes the private linear copy, not the imported buffer. */
static uint32_t
agx_video_interchange_stride_B(const struct agx_resource *rsrc)
{
   assert(rsrc->interchange.enabled);

   return rsrc->interchange.pitch_B ? rsrc->interchange.pitch_B
                                    : ail_get_linear_stride_B(&rsrc->layout, 0);
}

static bool
agx_screen_bo_make_shared(struct agx_screen *screen, struct agx_bo *bo)
{
   /* agx_bo_make_shared() reads bo->writer and exports its syncobj. Hold
    * screen->destroy_lock across that export so agx_destroy_context() cannot
    * concurrently destroy or recycle the writer's batch syncobj. Lock order
    * (destroy_lock -> bo_map_lock) matches agx_destroy_context(). */
   u_rwlock_rdlock(&screen->destroy_lock);
   bool ok = agx_bo_make_shared(&screen->dev, bo);
   u_rwlock_rdunlock(&screen->destroy_lock);
   return ok;
}

static int
agx_screen_bo_export(struct agx_screen *screen, struct agx_bo *bo)
{
   u_rwlock_rdlock(&screen->destroy_lock);
   int fd = agx_bo_export(&screen->dev, bo);
   u_rwlock_rdunlock(&screen->destroy_lock);
   return fd;
}

static bool
agx_resource_get_handle(struct pipe_screen *pscreen, struct pipe_context *ctx,
                        struct pipe_resource *pt, struct winsys_handle *handle,
                        unsigned usage)
{
   struct agx_screen *screen = agx_screen(pscreen);
   struct agx_device *dev = &screen->dev;
   struct pipe_resource *cur = pt;

   if (ctx)
      agx_finish_late_resolve(agx_context(threaded_context_unwrap_sync(ctx)));

   /* Even though asahi doesn't support multi-planar formats, we
    * can get here through GBM, which does. Walk the list of planes
    * to find the right one.
    */
   for (int i = 0; i < handle->plane; i++) {
      cur = cur->next;
      if (!cur)
         return false;
   }

   struct agx_resource *rsrc = agx_resource(cur);
   agx_resource_mark_bound(rsrc);

   if (rsrc->interchange.enabled) {
      struct agx_bo *src_bo = rsrc->interchange.src_bo;

      if (handle->type == WINSYS_HANDLE_TYPE_KMS && dev->ro) {
         /* src_bo->handle is only valid on the render node. */
         if (!rsrc->scanout) {
            rsrc->scanout =
               renderonly_scanout_for_resource(&rsrc->base.b, dev->ro, NULL);
         }

         /* The planes of a frame share one scanout, so its stride may be that
          * of another plane. It is replaced below.
          */
         if (!renderonly_get_handle(rsrc->scanout, handle))
            return false;
      } else if (handle->type == WINSYS_HANDLE_TYPE_KMS) {
         if (!agx_screen_bo_make_shared(screen, src_bo))
            return false;
         handle->handle = src_bo->handle;
      } else if (handle->type == WINSYS_HANDLE_TYPE_FD) {
         int fd = agx_screen_bo_export(screen, src_bo);
         if (fd < 0)
            return false;
         handle->handle = fd;
      } else {
         return false;
      }

      handle->stride = agx_video_interchange_stride_B(rsrc);
      handle->size =
         rsrc->interchange.data_size_B + rsrc->interchange.meta_size_B;
      handle->offset = rsrc->interchange.src_offset_B;
      handle->format = rsrc->layout.format;
      handle->modifier = rsrc->modifier;
      return true;
   }

   if (handle->type == WINSYS_HANDLE_TYPE_KMS && dev->ro) {
      rsrc_debug(rsrc, "Get handle: %p (KMS RO)\n", rsrc);

      if (!rsrc->scanout && dev->ro && (rsrc->base.b.bind & PIPE_BIND_SCANOUT)) {
         rsrc->scanout =
            renderonly_scanout_for_resource(&rsrc->base.b, dev->ro, NULL);
      }

      if (!rsrc->scanout)
         return false;

      rsrc->base.is_shared = true;
      return renderonly_get_handle(rsrc->scanout, handle);
   } else if (handle->type == WINSYS_HANDLE_TYPE_KMS) {
      rsrc_debug(rsrc, "Get handle: %p (KMS)\n", rsrc);

      /* BO must be considered shared at this point. */
      if (!agx_screen_bo_make_shared(screen, rsrc->bo))
         return false;

      rsrc->base.is_shared = true;
      handle->handle = rsrc->bo->handle;
   } else if (handle->type == WINSYS_HANDLE_TYPE_FD) {
      int fd = agx_screen_bo_export(screen, rsrc->bo);

      if (fd < 0)
         return false;

      rsrc->base.is_shared = true;
      handle->handle = fd;
      if (dev->debug & AGX_DBG_RESOURCE) {
         struct stat sb;
         fstat(rsrc->bo->prime_fd, &sb);
         agx_msg("Get handle: %p (FD %d/%ld)\n", rsrc, fd, (long)sb.st_ino);
      }
   } else {
      /* Other handle types not supported */
      return false;
   }

   handle->stride = ail_get_wsi_stride_B(&rsrc->layout, 0);
   handle->size = rsrc->layout.size_B;
   handle->offset = rsrc->bo_offset + rsrc->layout.level_offsets_B[0];
   handle->format = rsrc->layout.format;
   handle->modifier = rsrc->modifier;

   /* The frontend passes its context, which may be a u_threaded_context. */
   if (ctx) {
      struct agx_context *actx = agx_context(threaded_context_unwrap_sync(ctx));
      agx_submit_pending(actx);
      agx_reap_completed_batches(actx);
   }

   return true;
}

static bool
agx_prefer_pbo_upload_draw(struct pipe_screen *screen, struct pipe_resource *dst)
{
   /* On A18 Pro the draw beats agx_image_copy_buffer() on large uploads, on
    * M4 Pro the two are close. The draw also covers compressed formats that
    * agx_image_copy_buffer() can only copy on the CPU.
    */
   return true;
}

static bool
agx_resource_get_param(struct pipe_screen *pscreen, struct pipe_context *pctx,
                       struct pipe_resource *prsc, unsigned plane,
                       unsigned layer, unsigned level,
                       enum pipe_resource_param param, unsigned usage,
                       uint64_t *value)
{
   struct agx_resource *rsrc =
      (struct agx_resource *)util_resource_at_index(prsc, plane);
   agx_resource_mark_bound(rsrc);

   switch (param) {
   case PIPE_RESOURCE_PARAM_STRIDE:
      *value = rsrc->interchange.enabled
                  ? agx_video_interchange_stride_B(rsrc)
                  : ail_get_wsi_stride_B(&rsrc->layout, level);
      return true;
   case PIPE_RESOURCE_PARAM_OFFSET:
      *value = rsrc->interchange.enabled
                  ? rsrc->interchange.src_offset_B
                  : rsrc->bo_offset + rsrc->layout.level_offsets_B[level];
      return true;
   case PIPE_RESOURCE_PARAM_MODIFIER:
      *value = rsrc->modifier;
      return true;
   case PIPE_RESOURCE_PARAM_NPLANES:
      /* We don't support multi-planar formats, but we should still handle
       * this case for GBM shared resources.
       */
      *value = util_resource_num(prsc);
      return true;
   default:
      return false;
   }
}

static bool
agx_is_2d(enum pipe_texture_target target)
{
   return (target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_RECT);
}

static bool
agx_linear_allowed(const struct agx_resource *pres)
{
   /* Mipmapping not allowed with linear */
   if (pres->base.b.last_level != 0)
      return false;

   /* Depth/stencil buffers must not be linear */
   if (pres->base.b.bind & PIPE_BIND_DEPTH_STENCIL)
      return false;

   /* Multisampling not allowed with linear */
   if (pres->base.b.nr_samples > 1)
      return false;

   /* Block compression not allowed with linear */
   if (util_format_is_compressed(pres->base.b.format))
      return false;

   switch (pres->base.b.target) {
   /* Buffers are always linear, even with image atomics */
   case PIPE_BUFFER:
      return true;

   /* Linear textures require specifying their strides explicitly, which only
    * works for 2D textures. Rectangle textures are a special case of 2D.
    *
    * 1D textures only exist in GLES and are lowered to 2D to bypass hardware
    * limitations.
    *
    * However, we don't want to support this case in the image atomic
    * implementation, so linear shader images are specially forbidden.
    */
   case PIPE_TEXTURE_1D:
   case PIPE_TEXTURE_1D_ARRAY:
   case PIPE_TEXTURE_2D:
   case PIPE_TEXTURE_2D_ARRAY:
   case PIPE_TEXTURE_RECT:
      if (pres->base.b.bind & PIPE_BIND_SHADER_IMAGE)
         return false;

      break;

   /* No other texture type can specify a stride */
   default:
      return false;
   }

   return true;
}

static bool
agx_twiddled_allowed(const struct agx_resource *pres)
{
   /* Certain binds force linear */
   if (pres->base.b.bind & (PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_LINEAR))
      return false;

   /* Buffers must be linear */
   if (pres->base.b.target == PIPE_BUFFER)
      return false;

   /* Anything else may be twiddled */
   return true;
}

/* G17P depth: a private, single-level Z32_FLOAT or Z16_UNORM depth buffer,
 * including the separated Z32_FLOAT plane of Z32F_S8 and Z24S8. Single-layer
 * 1x/2x/4x 2D targets and single-sample 2D arrays are admitted across chips
 * with agx_chip_gen9_depth_compression() (where layered ZLS, Gen9 compressed
 * 2D textures, and per-layer compressed 2D PBE paths are qualified), except on
 * legacy G15 kernels (without DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH),
 * which reject compressed depth whenever layers != 1 or samples != 1
 * (EOPNOTSUPP / ENOTSUPP) and therefore keep multisampled and multi-layer
 * depth plain.
 *
 * The width0/height0 >= 16 check is intentionally in pixels (stricter than
 * ail_can_compress(), which measures in samples at 2x/4x) so sub-16px
 * targets stay uncompressed where metadata overhead outweighs bandwidth
 * savings.
 */
static bool
agx_g17p_private_depth_compression_allowed(const struct agx_device *dev,
                                           const struct pipe_resource *templ)
{
   const bool legacy_g15_zls =
      agx_dev_g15_legacy_zls_compression_restricted(dev);
   const bool target_ok =
      (templ->target == PIPE_TEXTURE_2D && templ->array_size <= 1 &&
       (templ->nr_samples <= 1 ||
        (!legacy_g15_zls &&
         (templ->nr_samples == 2 || templ->nr_samples == 4)))) ||
      (templ->target == PIPE_TEXTURE_2D_ARRAY && templ->nr_samples <= 1 &&
       (legacy_g15_zls ? templ->array_size == 1 : templ->array_size >= 1));

   return agx_chip_gen9_depth_compression(dev->chip) &&
          target_ok && templ->depth0 == 1 && templ->last_level == 0 &&
          (templ->format == PIPE_FORMAT_Z32_FLOAT ||
           templ->format == PIPE_FORMAT_Z16_UNORM) &&
          templ->width0 >= 16 && templ->height0 >= 16 &&
          !(templ->bind & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DEPTH_STENCIL));
}

/* Minimum texel area for compressing upload-only private Gen9 colour textures,
 * matching Borealis's HK_G17P_MIP_PBE_MIN_TEXELS (1<<17) on dual-submission
 * chips and HK_CLASSIC_MIP_PBE_MIN_TEXELS (1<<20) on classic-submission chips.
 * Small upload-only textures (glyph caches, icon atlases) and DYNAMIC/STREAM
 * upload textures fall back to a linear staging BO plus full 3D VDM+ISP+PBE
 * render pass on every texture_subdata() when compressed instead of direct CPU
 * twiddling (~40x slower on M4 Max for a 130x130 R8 glyph cache). Render
 * targets and large static textures (>= cutoff) stay compressed.
 */
#define AGX_G17P_UPLOAD_COMPRESS_MIN_TEXELS    (1u << 17)
#define AGX_CLASSIC_UPLOAD_COMPRESS_MIN_TEXELS (1u << 20)

static uint64_t
agx_g17p_upload_compress_min_texels(const struct agx_device *dev)
{
   return agx_chip_submission_model(dev->chip) == AGX_SUBMISSION_MODEL_CLASSIC
             ? AGX_CLASSIC_UPLOAD_COMPRESS_MIN_TEXELS
             : AGX_G17P_UPLOAD_COMPRESS_MIN_TEXELS;
}

static bool
agx_g17p_upload_compression_worthwhile(const struct agx_device *dev,
                                       const struct pipe_resource *templ)
{
   if (templ->usage == PIPE_USAGE_DYNAMIC || templ->usage == PIPE_USAGE_STREAM)
      return false;

   if (templ->bind & PIPE_BIND_RENDER_TARGET)
      return true;

   return (uint64_t)templ->width0 * templ->height0 >=
          agx_g17p_upload_compress_min_texels(dev);
}

/* Chips with Gen9 descriptors (G15, G16G, G17P) compress private colour images
 * of the hardware-verified compressed PBE and texture shapes:
 *   - 1x single-layer 2D (single-level or mipmapped, up to 16 levels):
 *     <= 8-byte formats (agx_g17p_compression_color_format()) and 16-byte
 *     RGBA32 formats (agx_g17p_compression_color_format_16b());
 *   - 2x/4x multisample single-level, single-layer 2D: <= 8-byte formats;
 *   - 1x single-level 2D array and 3D: <= 8-byte formats.
 *
 * Nothing decompresses such an image in place: it is neither shared nor
 * scanned out, so a spilling MRT framebuffer, feedback loop, or shader-image
 * binding reallocates it uncompressed via agx_decompress().
 *
 * As with depth above, width0/height0 >= 16 is intentionally kept in pixels
 * rather than samples to leave tiny sub-16px 2x/4x targets uncompressed.
 */
static bool
agx_g17p_private_compression_shape_allowed(const struct agx_device *dev,
                                           const struct pipe_resource *templ)
{
   if (!agx_chip_gen9_color_compression(dev->chip) ||
       templ->width0 < 16 || templ->height0 < 16 ||
       (templ->bind & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET)))
      return false;

   const bool color_le8b = agx_g17p_compression_color_format(templ->format);
   const bool color_16b = agx_g17p_compression_color_format_16b(templ->format);
   if (!color_le8b && !color_16b)
      return false;

   const bool single_sample = templ->nr_samples <= 1;
   if (templ->target == PIPE_TEXTURE_2D) {
      if (templ->depth0 != 1 || templ->array_size > 1)
         return false;

      if (single_sample)
         return templ->last_level < 16;

      return color_le8b && templ->last_level == 0 &&
             (templ->nr_samples == 2 || templ->nr_samples == 4);
   }

   if (!color_le8b || !single_sample || templ->last_level != 0)
      return false;

   if (templ->target == PIPE_TEXTURE_2D_ARRAY)
      return templ->depth0 == 1 && templ->array_size >= 1;

   if (templ->target == PIPE_TEXTURE_3D)
      return templ->array_size <= 1 && templ->depth0 >= 1;

   return false;
}

/* Gen9 (AGX3B: G15/G16/G17P) and M5 (AGX3C) shared GPU_TILED_COMPRESSED colour
 * images, admitted only when explicit DRM modifiers are negotiated
 * (agx_select_modifier_from_list()). Prefer uncompressed GPU_TILED below
 * 65536 texels (256x256 equivalent) when an uncompressed fallback modifier is
 * also in the caller's list, so real Wayland window/compositor surfaces
 * compress while small shared pixmaps (e.g. 130x130 XWayland/glamor surfaces)
 * stay on the direct CPU twiddle upload fast path; honour explicit
 * compressed-only requests down to the 16x16 hardware minimum. Feedback loops,
 * spilled MRT targets, writable shader images, and incompatible-class views
 * decompress in place via libagx_agx3_decompress without swapping rsrc->bo.
 */
#define AGX_G17P_SHARED_COMPRESS_MIN_TEXELS (65536u)

static bool
agx_g17p_shared_compression_allowed(const struct agx_device *dev,
                                    const struct pipe_resource *templ,
                                    bool allow_small)
{
   return agx_gallium_shared_color_decompress_supported(dev->chip) &&
          templ->target == PIPE_TEXTURE_2D && templ->last_level == 0 &&
          templ->depth0 == 1 && templ->array_size == 1 &&
          templ->nr_samples <= 1 && templ->width0 >= 16 &&
          templ->height0 >= 16 &&
          (allow_small || (uint64_t)templ->width0 * templ->height0 >=
                             AGX_G17P_SHARED_COMPRESS_MIN_TEXELS) &&
          agx_g17p_compression_color_format(templ->format) &&
          !(templ->bind & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET |
                            PIPE_BIND_SHARED | PIPE_BIND_SCANOUT));
}

static bool
agx_g17p_private_compression_allowed(const struct agx_device *dev,
                                     const struct pipe_resource *templ)
{
   return agx_g17p_upload_compression_worthwhile(dev, templ) &&
          agx_g17p_private_compression_shape_allowed(dev, templ);
}

/* The colour formats the Gen10 compressed 2x/4x multisample PBE encodes
 * (agx_pbe_agx3_2d_multisample_pack(), matching hk_m5_msaa_color_compression_format()):
 * 4-byte (R32 UINT/FLOAT, RG16 FLOAT, RGB10A2 UNORM, RGBA8/BGRA8 UNORM/SNORM/sRGB)
 * and 8-byte RGBA16 (UNORM/SNORM/UINT/FLOAT).
 */
static bool
agx_gen10_msaa_compression_color_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_SNORM:
   case PIPE_FORMAT_R8G8B8X8_SRGB:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_SRGB:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_R10G10B10X2_UNORM:
   case PIPE_FORMAT_B10G10R10X2_UNORM:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_UNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16X16_FLOAT:
   case PIPE_FORMAT_R16G16B16X16_UINT:
      return true;
   default:
      return false;
   }
}

/* Gen10 (AGX3C and AGX3D) private colour compression matching the
 * hardware-verified Gen10 compressed PBE, texture, and AIL Gen10 shapes:
 *   - 1x single-layer 2D (single-level or mipmapped, up to 16 levels):
 *     <= 8-byte formats (including R11G11B10_FLOAT) and 16-byte RGBA32 formats;
 *   - 2x/4x multisample single-level, single-layer 2D, on AGX3C only:
 *     agx_gen10_msaa_compression_color_format();
 *   - 1x 2D arrays, cubemaps, and cube arrays (single-level or mipmapped, up
 *     to 16 levels): <= 8-byte formats;
 *   - 1x single-level 3D volumes: <= 8-byte formats excluding R11G11B10_FLOAT.
 *
 * Single-context workloads reallocate uncompressed through agx_decompress() on
 * a spilling MRT framebuffer, feedback loop, or shader-image binding;
 * cross-context M5 colour images marked cross_context_image decompress in
 * place via agx_resource_decompresses_in_place().
 */
static bool
agx_gen10_private_compression_allowed(const struct agx_device *dev,
                                      const struct pipe_resource *templ)
{
   if (!agx_chip_hal300_path(dev->chip) ||
       templ->width0 < 16 || templ->height0 < 16 ||
       (templ->bind & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET)))
      return false;

   const bool color_le8b = agx_g17p_compression_color_format(templ->format);
   const bool color_16b = agx_g17p_compression_color_format_16b(templ->format);
   const bool single_sample = templ->nr_samples <= 1;

   if (templ->target == PIPE_TEXTURE_2D) {
      if (templ->depth0 != 1 || templ->array_size > 1)
         return false;

      if (single_sample) {
         /* Keep Gen10/AGX3C 2D mip chains of the filtered-mipmap compute formats plain
          * until agx_sampled_mip_supported() writes Gen10 compression metadata,
          * so glGenerateMipmap stays in a single compute batch instead of
          * falling back to per-level render passes. */
         if (templ->last_level > 0 &&
             (templ->format == PIPE_FORMAT_R11G11B10_FLOAT ||
              templ->format == PIPE_FORMAT_R16_FLOAT ||
              templ->format == PIPE_FORMAT_R16G16_FLOAT ||
              templ->format == PIPE_FORMAT_R16G16B16A16_FLOAT ||
              templ->format == PIPE_FORMAT_R8G8B8A8_SNORM))
            return false;

         return (color_le8b || color_16b) && templ->last_level < 16;
      }

      /* G18G multisample rendering/blits keep MSAA storage uncompressed
       * (agx_g18_msaa4_storage()). */
      return !agx_chip_is_agx3d(dev->chip) && templ->last_level == 0 &&
             (templ->nr_samples == 2 || templ->nr_samples == 4) &&
             agx_gen10_msaa_compression_color_format(templ->format);
   }

   if (!single_sample || !color_le8b)
      return false;

   if (templ->target == PIPE_TEXTURE_2D_ARRAY)
      return templ->depth0 == 1 && templ->array_size >= 1 &&
             templ->last_level < 16;

   if (templ->target == PIPE_TEXTURE_CUBE ||
       templ->target == PIPE_TEXTURE_CUBE_ARRAY)
      return templ->depth0 == 1 && templ->width0 == templ->height0 &&
             templ->array_size >= 6 && (templ->array_size % 6) == 0 &&
             templ->last_level < 16;

   if (templ->target == PIPE_TEXTURE_3D)
      return templ->array_size <= 1 && templ->depth0 >= 1 &&
             templ->last_level == 0 &&
             templ->format != PIPE_FORMAT_R11G11B10_FLOAT;

   return false;
}

/* Gen10 (HAL300: M5 / AGX3C and M6 / AGX3D) private depth and stencil
 * compression:
 *   - 1x single-level 2D, 2D arrays, cubemaps, and cube arrays: Z32_FLOAT,
 *     Z16_UNORM, and S8_UINT (including both separated planes of Z32F_S8 and
 *     Z24S8);
 *   - 2x/4x single-level, single-layer 2D: Z32_FLOAT when the kernel reports
 *     DRM_ASAHI_FEATURE_M5_DEPTH_MSAA_COMPRESSION, plus S8_UINT when it also
 *     reports DRM_ASAHI_FEATURE_M5_STENCIL_MSAA_COMPRESSION.
 *
 * Borealis enforces the same gates in hk_m5_depth_compression_eligible() and
 * hk_m5_depth_msaa_compression_eligible().
 */
static bool
agx_gen10_private_depth_compression_allowed(const struct agx_device *dev,
                                            const struct pipe_resource *templ)
{
   if (!agx_chip_hal300_path(dev->chip) || templ->depth0 != 1 ||
       templ->last_level != 0 || templ->width0 < 16 || templ->height0 < 16 ||
       (templ->bind & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_DEPTH_STENCIL)))
      return false;

   const bool agx3d = agx_chip_is_agx3d(dev->chip);

   if (templ->nr_samples <= 1) {
      const bool format_ok = templ->format == PIPE_FORMAT_Z32_FLOAT ||
                             templ->format == PIPE_FORMAT_Z16_UNORM ||
                             templ->format == PIPE_FORMAT_S8_UINT;
      if (!format_ok)
         return false;

      /* On G18G, agx_g18_layered_d16_native() admits layered D16 renders only
       * when the depth layout is uncompressed, so keep multi-layer Z16_UNORM
       * plain. */
      if (agx3d && templ->format == PIPE_FORMAT_Z16_UNORM &&
          templ->array_size > 1)
         return false;

      if (templ->target == PIPE_TEXTURE_2D)
         return templ->array_size <= 1;
      if (templ->target == PIPE_TEXTURE_2D_ARRAY)
         return templ->array_size >= 1;
      if (templ->target == PIPE_TEXTURE_CUBE ||
          templ->target == PIPE_TEXTURE_CUBE_ARRAY)
         return templ->width0 == templ->height0 &&
                templ->array_size >= 6 && (templ->array_size % 6) == 0;
      return false;
   }

   /* Keep multisample depth/stencil plain on G18G until G18G multisample
    * compressed blit sources are supported. */
   if (agx3d || templ->target != PIPE_TEXTURE_2D || templ->array_size > 1 ||
       (templ->nr_samples != 2 && templ->nr_samples != 4) ||
       !(dev->params.features & DRM_ASAHI_FEATURE_M5_DEPTH_MSAA_COMPRESSION))
      return false;

   if (templ->format == PIPE_FORMAT_Z32_FLOAT)
      return true;

   return templ->format == PIPE_FORMAT_S8_UINT &&
          (dev->params.features &
           DRM_ASAHI_FEATURE_M5_STENCIL_MSAA_COMPRESSION);
}

static bool
agx_compression_allowed(const struct agx_resource *pres,
                        bool explicit_modifiers, bool allow_small_shared)
{
   const struct agx_device *dev = agx_device(pres->base.b.screen);
   const enum agx_descriptor_generation generation =
      agx_chip_descriptor_generation(dev->chip);

   /* Allow disabling compression for debugging */
   if (dev->debug & AGX_DBG_NOCOMPRESS) {
      rsrc_debug(pres, "No compression: disabled\n");
      return false;
   }

   /* Compression changes both the image allocation and every write
    * descriptor of it. AGX2 handles any compressed image, decompressing in
    * place where needed (agx_gallium_shared_compression_supported()). On AGX3,
    * Gen9 and M5 admit private images plus explicit-modifier single-level 2D
    * shared GPU_TILED_COMPRESSED colour images (decompressed in place via
    * libagx_agx3_decompress when needed), while G18G remains private-only.
    */
   if (agx_gallium_descriptor_generation_is_agx3(generation)) {
      if (!agx_g17p_private_compression_allowed(dev, &pres->base.b) &&
          !(explicit_modifiers &&
            agx_g17p_shared_compression_allowed(dev, &pres->base.b,
                                                allow_small_shared)) &&
          !agx_g17p_private_depth_compression_allowed(dev, &pres->base.b) &&
          !agx_gen10_private_compression_allowed(dev, &pres->base.b) &&
          !agx_gen10_private_depth_compression_allowed(dev, &pres->base.b)) {
         rsrc_debug(pres, "No compression: outside the AGX3 policy\n");
         return false;
      }
   } else if (!agx_gallium_shared_compression_supported(generation)) {
      rsrc_debug(pres, "No compression: no native PBE encoding\n");
      return false;
   }

   /* Limited to renderable */
   if (pres->base.b.bind &
       ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET |
         PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SHARED | PIPE_BIND_SCANOUT)) {
      rsrc_debug(pres, "No compression: not renderable\n");
      return false;
   }

   if (!ail_can_compress(pres->base.b.format, pres->base.b.width0,
                         pres->base.b.height0,
                         MAX2(pres->base.b.nr_samples, 1))) {
      rsrc_debug(pres, "No compression: incompatible layout\n");
      return false;
   }

   if (pres->base.b.format == PIPE_FORMAT_R9G9B9E5_FLOAT) {
      rsrc_debug(pres, "No compression: RGB9E5 copies need work\n");
      return false;
   }

   return true;
}

/* The compressed layout DCP scans out: one plain 32-bit 2D level. */
static bool
agx_interchange_allowed(const struct agx_resource *pres)
{
   struct agx_device *dev = agx_device(pres->base.b.screen);

   if (!agx_gallium_interchange_supported(dev->chip, pres->base.b.format) ||
       (dev->debug & AGX_DBG_NOCOMPRESS))
      return false;
   if (pres->base.b.target != PIPE_TEXTURE_2D || pres->base.b.last_level ||
       pres->base.b.array_size > 1 || pres->base.b.nr_samples > 1 ||
       pres->base.b.width0 < 16 || pres->base.b.height0 < 16)
      return false;
   if (pres->base.b.bind & (PIPE_BIND_SHADER_IMAGE | PIPE_BIND_LINEAR |
                            PIPE_BIND_DISPLAY_TARGET))
      return false;

   return true;
}

static uint64_t
agx_select_modifier_from_list(const struct agx_resource *pres,
                              const uint64_t *modifiers, int count)
{
   /* Apple DCP cannot scan out GPU-tiled layouts; when the caller requests
    * SCANOUT and passes a mixed modifier list (e.g. GBM_BO_USE_SCANOUT with
    * the full Wayland dmabuf modifier set), prefer compressed Interchange over
    * GPU_TILED* so the buffer is directly scannable without falling back to
    * LINEAR or forcing compositing. */
   if ((pres->base.b.bind & PIPE_BIND_SCANOUT) &&
       agx_interchange_allowed(pres) &&
       drm_find_modifier(DRM_FORMAT_MOD_APPLE_INTERCHANGE, modifiers, count))
      return DRM_FORMAT_MOD_APPLE_INTERCHANGE;

   const bool has_fallback =
      (agx_twiddled_allowed(pres) &&
       drm_find_modifier(DRM_FORMAT_MOD_APPLE_GPU_TILED, modifiers, count)) ||
      (agx_interchange_allowed(pres) &&
       drm_find_modifier(DRM_FORMAT_MOD_APPLE_INTERCHANGE, modifiers, count)) ||
      (agx_linear_allowed(pres) &&
       drm_find_modifier(DRM_FORMAT_MOD_LINEAR, modifiers, count));

   if (agx_twiddled_allowed(pres) &&
       agx_compression_allowed(pres, true, !has_fallback) &&
       drm_find_modifier(DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED, modifiers,
                         count))
      return DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED;

   if (agx_twiddled_allowed(pres) &&
       drm_find_modifier(DRM_FORMAT_MOD_APPLE_GPU_TILED, modifiers, count))
      return DRM_FORMAT_MOD_APPLE_GPU_TILED;

   /* Otherwise only wins against LINEAR, in a display list without GPU tiling. */
   if (agx_interchange_allowed(pres) &&
       drm_find_modifier(DRM_FORMAT_MOD_APPLE_INTERCHANGE, modifiers,
                         count))
      return DRM_FORMAT_MOD_APPLE_INTERCHANGE;

   if (agx_linear_allowed(pres) &&
       drm_find_modifier(DRM_FORMAT_MOD_LINEAR, modifiers, count))
      return DRM_FORMAT_MOD_LINEAR;

   /* We didn't find anything */
   return DRM_FORMAT_MOD_INVALID;
}

static uint64_t
agx_select_best_modifier(const struct agx_resource *pres)
{
   /* Prefer linear for staging resources, which should be as fast as possible
    * to write from the CPU.
    */
   if (agx_linear_allowed(pres) && pres->base.b.usage == PIPE_USAGE_STAGING)
      return DRM_FORMAT_MOD_LINEAR;

   /* For SCANOUT or SHARED resources with no explicit modifier selection, force
    * linear since we cannot expect consumers to correctly pass through the
    * modifier (unless linear is not allowed at all).
    */
   if (agx_linear_allowed(pres) &&
       pres->base.b.bind & (PIPE_BIND_SCANOUT | PIPE_BIND_SHARED)) {
      return DRM_FORMAT_MOD_LINEAR;
   }

   if (agx_twiddled_allowed(pres)) {
      if (agx_compression_allowed(pres, false, false))
         return DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED;
      else
         return DRM_FORMAT_MOD_APPLE_GPU_TILED;
   }

   if (agx_linear_allowed(pres))
      return DRM_FORMAT_MOD_LINEAR;
   else
      return DRM_FORMAT_MOD_INVALID;
}

static bool
agx_needs_gen9_compressed_meta_init(const struct agx_device *dev,
                                    const struct ail_layout *layout)
{
   return agx_chip_descriptor_generation(dev->chip) ==
             AGX_DESCRIPTOR_GENERATION_9 &&
          layout->compressed && layout->metadata_offset_B > 0 &&
          layout->size_B > layout->metadata_offset_B;
}

/* On Gen9 (G15/G16/G17P), zeroed compression metadata (0x00) does not decode
 * as zero; for 4-byte colour formats such as RGBA8, the texture unit decodes
 * 0x00 metadata as the #FF00FF error sentinel. Recycled BOs from the BO cache
 * can likewise hold 0x00 or mismatched-format metadata AND stale non-zero
 * compressed body bytes from a prior owner.
 *
 * Initialize the contiguous metadata region [metadata_offset_B .. size_B) of
 * every newly allocated or discarded Gen9 compressed resource to the format's
 * uncompressed subtile mode (ail_subtile_uncompressed_mode()). Callers also
 * pass AGX_BO_ZERO_ON_REUSE so recycled cached BOs have their body cleared
 * before reuse while fresh kernel-zeroed BOs skip redundant CPU body zeroing.
 * Untouched tiles then read clean zeros from the body buffer instead of
 * decoding invalid metadata or stale compressed bitstream bytes, while any
 * subsequent render-pass EOT store, fast clear, or compressed PBE upload
 * recompresses written tiles normally. Gen10 (M5/G18G) decodes zeroed
 * metadata as zero natively, so it needs no initialization.
 */
static void
agx_init_gen9_compressed_metadata(const struct agx_device *dev,
                                  const struct ail_layout *layout,
                                  struct agx_bo *bo)
{
   if (!agx_needs_gen9_compressed_meta_init(dev, layout) || !bo ||
       layout->size_B > bo->size)
      return;

   uint8_t *map = agx_bo_map(bo);
   if (!map)
      return;

   const size_t meta_size = (size_t)(layout->size_B - layout->metadata_offset_B);
   uint8_t *meta = map + layout->metadata_offset_B;
   memset(meta, ail_subtile_uncompressed_mode(layout->format), meta_size);
   if ((bo->flags & AGX_BO_WRITEBACK) && util_has_cache_ops())
      util_flush_range(meta, meta_size);
}

static struct pipe_resource *
agx_resource_create_with_modifiers_opt_bo(struct pipe_screen *screen,
                                          const struct pipe_resource *templ,
                                          const uint64_t *modifiers, int count,
                                          struct agx_bo *bo_attach,
                                          uint64_t offset)
{
   struct agx_device *dev = agx_device(screen);
   struct agx_resource *nresource;

   nresource = CALLOC_STRUCT(agx_resource);
   if (!nresource)
      return NULL;

   nresource->desc_generation = 1;
   nresource->create_context_seq =
      p_atomic_read(&agx_screen(screen)->context_seq);

   nresource->base.b = *templ;
   nresource->base.b.screen = screen;
   if (bo_attach)
      nresource->base.b.bind |= PIPE_BIND_SHARED;

   if (modifiers) {
      nresource->modifier =
         agx_select_modifier_from_list(nresource, modifiers, count);
   } else {
      nresource->modifier = agx_select_best_modifier(nresource);
   }

   /* There may not be a matching modifier, bail if so */
   if (nresource->modifier == DRM_FORMAT_MOD_INVALID) {
      FREE(nresource);
      return NULL;
   }

   if (!modifiers && nresource->modifier == DRM_FORMAT_MOD_APPLE_GPU_TILED &&
       !(dev->debug & AGX_DBG_NOCOMPRESS) &&
       !agx_g17p_upload_compression_worthwhile(dev, templ) &&
       agx_g17p_private_compression_shape_allowed(dev, templ) &&
       ail_can_compress(templ->format, templ->width0, templ->height0,
                        MAX2(templ->nr_samples, 1)) &&
       templ->format != PIPE_FORMAT_R9G9B9E5_FLOAT)
      nresource->upload_uncompressed = true;

   /* If there's only 1 layer and there's no compression, there's no harm in
    * inferring the shader image flag. Do so to avoid reallocation in case the
    * resource is later used as an image.
    */
   if (!ail_is_drm_modifier_compressed(nresource->modifier) &&
       templ->depth0 == 1) {

      nresource->base.b.bind |= PIPE_BIND_SHADER_IMAGE;
   }

   nresource->mipmapped = (templ->last_level > 0);

   assert(templ->format != PIPE_FORMAT_Z24X8_UNORM &&
          templ->format != PIPE_FORMAT_Z24_UNORM_S8_UINT &&
          "u_transfer_helper should have lowered");

   agx_resource_setup(dev, nresource);

   if (bo_attach) {
      /* Match Borealis (hk_image.c) and agx_resource_from_handle():
       * an imported BO cannot be reallocated uncompressed later, and setting
       * writeable_image = !compressed ensures matching ail_layout geometry
       * (including layered/3D textures). Borealis also leaves layout.g18g
       * false on all chips (hk_agx3b_zls.h requires page-aligned Z/S layers),
       * so clear g18g here to match single-mip layered depth/stencil strides
       * on G18G.
       */
      nresource->layout.writeable_image = !nresource->layout.compressed;
      nresource->layout.g18g = false;
      nresource->bo_offset = offset;
   }

   pipe_reference_init(&nresource->base.b.reference, 1);

   ail_make_miptree(&nresource->layout);

   /* appledrm sizes interchange metadata from power-of-two dimensions. */
   if (nresource->layout.tiling == AIL_TILING_INTERCHANGE) {
      uint64_t meta_B =
         (uint64_t)DIV_ROUND_UP(util_next_power_of_two(templ->width0), 16) *
         DIV_ROUND_UP(util_next_power_of_two(templ->height0), 16) * 8;

      nresource->layout.size_B =
         MAX2(nresource->layout.size_B,
              ALIGN_POT(nresource->layout.metadata_offset_B + meta_B, AIL_CACHELINE));
   }

   /* Fail Piglit's obnoxious allocations */
   if (nresource->layout.size_B >= (1ull << 32)) {
      FREE(nresource);
      return NULL;
   }

   /* Guess a label based on the bind */
   unsigned bind = nresource->base.b.bind;

   if (!bo_attach) {
      const char *label = (bind & PIPE_BIND_INDEX_BUFFER)     ? "Index buffer"
                          : (bind & PIPE_BIND_SCANOUT)        ? "Scanout"
                          : (bind & PIPE_BIND_DISPLAY_TARGET) ? "Display target"
                          : (bind & PIPE_BIND_SHARED)         ? "Shared resource"
                          : (bind & PIPE_BIND_RENDER_TARGET)  ? "Render target"
                          : (bind & PIPE_BIND_DEPTH_STENCIL)
                             ? "Depth/stencil buffer"
                          : (bind & PIPE_BIND_SAMPLER_VIEW)    ? "Texture"
                          : (bind & PIPE_BIND_VERTEX_BUFFER)   ? "Vertex buffer"
                          : (bind & PIPE_BIND_CONSTANT_BUFFER) ? "Constant buffer"
                          : (bind & PIPE_BIND_GLOBAL)          ? "Global memory"
                          : (bind & PIPE_BIND_SHADER_BUFFER)   ? "Shader buffer"
                          : (bind & PIPE_BIND_SHADER_IMAGE)    ? "Shader image"
                                                               : "Other resource";

      uint32_t create_flags = 0;

      /* Default to write-combine resources, but use writeback if that is expected
       * to be beneficial. OpenCL/compute global buffers (PIPE_BIND_GLOBAL) are
       * routinely read back and mapped by the host (clEnqueueReadBuffer,
       * clEnqueueMapBuffer), where uncached write-combine reads stall to ~50 MB/s.
       * Writes to writeback BOs are cleaned and invalidated with
       * agx_bo_sync_for_device() on transfer unmap/flush to avoid GPU L2 snoop
       * stalls.
       */
      if (nresource->base.b.usage == PIPE_USAGE_STAGING ||
          (nresource->base.b.flags & PIPE_RESOURCE_FLAG_MAP_COHERENT) ||
          (bind & PIPE_BIND_GLOBAL)) {

         create_flags |= AGX_BO_WRITEBACK;
      }

      /* Allow disabling write-combine to debug performance issues */
      if (dev->debug & AGX_DBG_NOWC) {
         create_flags |= AGX_BO_WRITEBACK;
      }

      /* Create buffers that might be shared with the SHAREABLE flag */
      if (bind & (PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SHARED))
         create_flags |= AGX_BO_SHAREABLE;

      /* Gen9 uncompressed metadata reads untouched tiles from the body buffer;
       * zero recycled cached BOs so stale compressed bytes cannot leak through,
       * while fresh kernel BOs remain zeroed without extra CPU work. */
      if (agx_needs_gen9_compressed_meta_init(dev, &nresource->layout))
         create_flags |= AGX_BO_ZERO_ON_REUSE;

      nresource->bo =
         agx_bo_create(dev, nresource->layout.size_B, 0, create_flags, label);

      if (!nresource->bo) {
         FREE(nresource);
         return NULL;
      }

      agx_init_gen9_compressed_metadata(dev, &nresource->layout, nresource->bo);
   } else {
      /* Validate offset alignment and BO bounds before attaching. Never zero
       * or reinitialize metadata on an imported BO: it may already hold
       * producer contents.
       */
      if (templ->target != PIPE_BUFFER) {
         const uint64_t align_B =
            nresource->layout.tiling == AIL_TILING_LINEAR ? 16u : AIL_CACHELINE;
         if ((offset & (align_B - 1)) != 0) {
            FREE(nresource);
            return NULL;
         }
      }

      uint64_t end_B = 0;
      if (!bo_attach->va || (bo_attach->flags & AGX_BO_READONLY) ||
          __builtin_add_overflow(offset, nresource->layout.size_B, &end_B) ||
          end_B > bo_attach->size || end_B > bo_attach->va->size_B) {
         FREE(nresource);
         return NULL;
      }

      nresource->bo = bo_attach;
      agx_bo_reference(nresource->bo);
   }

   threaded_resource_init(&nresource->base.b, false);
   if (bo_attach ||
       (bind & (PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SHARED)))
      nresource->base.is_shared = true;

   if (templ->target == PIPE_BUFFER) {
      assert(nresource->layout.tiling == AIL_TILING_LINEAR);
      util_range_init(&nresource->valid_buffer_range);
      if (bo_attach)
         agx_valid_buffer_range_set_full(nresource);
   }

   if (bo_attach)
      BITSET_SET_RANGE(nresource->data_valid, 0, templ->last_level);

   agx_resource_debug(nresource, bo_attach ? "Import (memobj): " : "New: ");
   return &nresource->base.b;
}

static struct pipe_resource *
agx_resource_create_with_modifiers(struct pipe_screen *screen,
                                   const struct pipe_resource *templ,
                                   const uint64_t *modifiers, int count)
{
   return agx_resource_create_with_modifiers_opt_bo(screen, templ, modifiers,
                                                    count, NULL, 0);
}

static struct pipe_resource *
agx_resource_from_user_memory(struct pipe_screen *screen,
                              const struct pipe_resource *templ,
                              void *user_memory)
{
   struct agx_device *dev = agx_device(screen);

   if (!user_memory || templ->target != PIPE_BUFFER || !templ->width0 ||
       templ->width0 >= (1ull << 32) || !agx_has_userptr(dev))
      return NULL;

   uint64_t host_page = AIL_PAGESIZE;
   os_get_page_size(&host_page);
   const size_t page_size = MAX2((size_t)AIL_PAGESIZE, (size_t)host_page);
   if (((uintptr_t)user_memory & (page_size - 1)) ||
       (templ->width0 & (page_size - 1)))
      return NULL;

   struct agx_resource *nresource = CALLOC_STRUCT(agx_resource);
   if (!nresource)
      return NULL;

   nresource->desc_generation = 1;
   nresource->create_context_seq =
      p_atomic_read(&agx_screen(screen)->context_seq);
   nresource->base.b = *templ;
   nresource->base.b.screen = screen;
   nresource->modifier = DRM_FORMAT_MOD_LINEAR;
   if (templ->depth0 == 1)
      nresource->base.b.bind |= PIPE_BIND_SHADER_IMAGE;

   agx_resource_setup(dev, nresource);
   pipe_reference_init(&nresource->base.b.reference, 1);
   ail_make_miptree(&nresource->layout);
   assert(nresource->layout.tiling == AIL_TILING_LINEAR);

   if (nresource->layout.size_B != templ->width0) {
      FREE(nresource);
      return NULL;
   }

   nresource->bo = agx_bo_import_host_ptr(dev, user_memory, templ->width0,
                                          page_size, AGX_HOST_PTR_ANY);
   if (!nresource->bo) {
      FREE(nresource);
      return NULL;
   }

   threaded_resource_init(&nresource->base.b, false);
   util_range_init(&nresource->valid_buffer_range);
   agx_valid_buffer_range_set_full(nresource);
   agx_resource_set_valid(nresource, 0);
   agx_bo_sync_for_device(nresource->bo, 0, templ->width0);

   agx_resource_debug(nresource, "From user memory: ");
   return &nresource->base.b;
}

static struct pipe_resource *
agx_resource_create(struct pipe_screen *screen,
                    const struct pipe_resource *templ)
{
   return agx_resource_create_with_modifiers(screen, templ, NULL, 0);
}

static void
agx_resource_destroy(struct pipe_screen *screen, struct pipe_resource *prsrc)
{
   struct agx_resource *rsrc = (struct agx_resource *)prsrc;
   struct agx_screen *agx_screen = (struct agx_screen *)screen;

   agx_resource_debug(rsrc, "Destroy: ");

   if (prsrc->target == PIPE_BUFFER)
      util_range_destroy(&rsrc->valid_buffer_range);

   if (rsrc->scanout)
      renderonly_scanout_destroy(rsrc->scanout, agx_screen->dev.ro);

   if (rsrc->interchange.src_bo)
      agx_bo_unreference(&agx_screen->dev, rsrc->interchange.src_bo);

   agx_bo_unreference(&agx_screen->dev, rsrc->bo);
   threaded_resource_deinit(&rsrc->base.b);
   FREE(rsrc);
}

static struct pipe_resource *
agx_resource_from_memobj(struct pipe_screen *pscreen,
                         const struct pipe_resource *tmpl,
                         struct pipe_memory_object *pmemobj, uint64_t offset)
{
   if (!pmemobj || !tmpl)
      return NULL;

   struct agx_memory_object *memobj = agx_memory_object(pmemobj);
   if (!memobj->bo)
      return NULL;

   /* We shouldn't get a scanout buffer here. */
   assert(!(tmpl->bind & PIPE_BIND_SCANOUT));

   /* Combined depth+stencil is split by agx_resource_from_memobj_wrapper();
    * Z24 formats are Gallium-emulated and have no Borealis external layout.
    */
   if (util_format_is_depth_and_stencil(tmpl->format) ||
       tmpl->format == PIPE_FORMAT_Z24X8_UNORM ||
       tmpl->format == PIPE_FORMAT_Z24_UNORM_S8_UINT)
      return NULL;

   /* Borealis Vulkan (hk_can_compress_create_info()) keeps every
    * VK_IMAGE_TILING_OPTIMAL shared image uncompressed across all generations,
    * sharing compressed layouts only through explicit DRM format modifiers.
    * Always import opaque-fd resources uncompressed so Gallium agrees with
    * Borealis regardless of usage flags, mutability, or suballocation size.
    */
   static const uint64_t modifiers[] = {
      DRM_FORMAT_MOD_APPLE_GPU_TILED,
      DRM_FORMAT_MOD_LINEAR,
   };

   return agx_resource_create_with_modifiers_opt_bo(
      pscreen, tmpl, modifiers, ARRAY_SIZE(modifiers), memobj->bo, offset);
}

/* Handle combined depth/stencil with memory objects, splitting into separate
 * depth and stencil resources matching Borealis Vulkan's plane layout.
 */
static struct pipe_resource *
agx_resource_from_memobj_wrapper(struct pipe_screen *pscreen,
                                 const struct pipe_resource *templ,
                                 struct pipe_memory_object *pmemobj,
                                 uint64_t offset)
{
   if (!pmemobj || !templ)
      return NULL;

   enum pipe_format format = templ->format;
   if (format == PIPE_FORMAT_Z24X8_UNORM ||
       format == PIPE_FORMAT_Z24_UNORM_S8_UINT)
      return NULL;

   /* Normal case, no special handling. */
   if (!util_format_is_depth_and_stencil(format))
      return agx_resource_from_memobj(pscreen, templ, pmemobj, offset);

   /* Combined depth+stencil: split into separate depth and stencil planes. */
   struct pipe_resource t = *templ;
   t.format = util_format_get_depth_only(format);
   struct pipe_resource *prsc =
      agx_resource_from_memobj(pscreen, &t, pmemobj, offset);
   if (!prsc)
      return NULL;

   /* Restore the external combined format on the parent resource. */
   prsc->format = format;

   /* Stencil plane follows depth plane aligned to HK_IMAGE_PLANE_ALIGN_B
    * (AIL_CACHELINE = 128 bytes) for non-sparse external images.
    */
   struct agx_resource *rsc = agx_resource(prsc);
   if (rsc->layout.size_B > UINT64_MAX - (AIL_CACHELINE - 1)) {
      agx_resource_destroy(pscreen, prsc);
      return NULL;
   }

   uint64_t aligned_depth_B = align64(rsc->layout.size_B, AIL_CACHELINE);
   uint64_t s_offset = 0;
   if (__builtin_add_overflow(offset, aligned_depth_B, &s_offset)) {
      agx_resource_destroy(pscreen, prsc);
      return NULL;
   }

   t.format = PIPE_FORMAT_S8_UINT;
   struct pipe_resource *stencil =
      agx_resource_from_memobj(pscreen, &t, pmemobj, s_offset);
   if (!stencil) {
      agx_resource_destroy(pscreen, prsc);
      return NULL;
   }

   agx_resource_set_stencil(prsc, stencil);
   return prsc;
}

static struct pipe_memory_object *
agx_memobj_create_from_handle(struct pipe_screen *pscreen,
                              struct winsys_handle *whandle, bool dedicated)
{
   if (!whandle || whandle->type != WINSYS_HANDLE_TYPE_FD ||
       whandle->modifier != DRM_FORMAT_MOD_INVALID)
      return NULL;

   struct agx_device *dev = agx_device(pscreen);
   struct agx_memory_object *memobj = CALLOC_STRUCT(agx_memory_object);
   if (!memobj)
      return NULL;

   struct agx_bo *bo = agx_bo_import(dev, whandle->handle);
   if (!bo) {
      FREE(memobj);
      return NULL;
   }

   memobj->b.dedicated = dedicated;
   memobj->bo = bo;

   return &memobj->b;
}

static void
agx_memobj_destroy(struct pipe_screen *pscreen,
                   struct pipe_memory_object *pmemobj)
{
   if (!pmemobj)
      return;

   struct agx_device *dev = agx_device(pscreen);
   struct agx_memory_object *memobj = agx_memory_object(pmemobj);

   if (memobj->bo)
      agx_bo_unreference(dev, memobj->bo);

   FREE(memobj);
}

void
agx_batch_track_image(struct agx_batch *batch, mesa_shader_stage stage,
                      const struct pipe_image_view *image, bool needs_pbe)
{
   struct agx_resource *rsrc = agx_resource(image->resource);

   const bool write =
      needs_pbe || (image->shader_access & PIPE_IMAGE_ACCESS_WRITE);
   if (stage != MESA_SHADER_FRAGMENT && stage != MESA_SHADER_COMPUTE &&
       (write || (image->access & PIPE_IMAGE_ACCESS_WRITE)))
      agx_batch_require_vtx_barriers(batch);

   if (write) {
      batch->incoherent_writes = true;

      if (rsrc->base.b.target == PIPE_BUFFER) {
         agx_batch_writes_storage_range(batch, rsrc, image->u.buf.offset,
                                        image->u.buf.size);
      } else {
         agx_batch_writes_storage(batch, rsrc, image->u.tex.level);
      }
   } else {
      agx_batch_reads_stage(batch, rsrc, stage);
   }
}

/*
 * transfer
 */

static void
agx_sync_bo_clamped(struct agx_bo *bo, size_t offset, size_t size)
{
   if (!bo || !size || offset >= bo->size)
      return;

   agx_bo_sync_for_device(bo, offset, MIN2(size, bo->size - offset));
}

static void
agx_transfer_flush_region(struct pipe_context *pipe,
                          struct pipe_transfer *transfer,
                          const struct pipe_box *box)
{
   struct agx_transfer *trans = agx_transfer(transfer);
   struct pipe_resource *prsrc = transfer->resource;

   if (!trans->staging.rsrc && (transfer->usage & PIPE_MAP_WRITE) &&
       prsrc->target == PIPE_BUFFER && transfer->box.x >= 0 && box->x >= 0 &&
       box->width > 0) {
      struct agx_resource *rsrc = agx_resource(prsrc);
      agx_sync_bo_clamped(rsrc->bo,
                          rsrc->bo_offset + rsrc->layout.level_offsets_B[0] +
                             (size_t)transfer->box.x + (size_t)box->x,
                          (size_t)box->width);
   }
}

/* Reallocate the backing buffer of a resource, returns true if successful */
static bool
agx_shadow(struct agx_context *ctx, struct agx_resource *rsrc, bool needs_copy)
{
   struct agx_device *dev = agx_device(ctx->base.screen);
   struct agx_bo *old = rsrc->bo;
   size_t size = rsrc->layout.size_B;
   unsigned flags = old->flags;

   /* Under u_threaded_context, PIPE_BUFFER storage replacement must go
    * exclusively through tc_invalidate_buffer / replace_buffer_storage so
    * app-thread TC_TRANSFER_MAP_THREADED_UNSYNC maps never race a driver-thread
    * BO swap.
    */
   if (ctx->tc && rsrc->base.b.target == PIPE_BUFFER)
      return false;

   if (dev->debug & AGX_DBG_NOSHADOW)
      return false;

   /* If a resource is (or could be) shared, pinned for cross-context in-place
    * decompression, or aliases user memory, shadowing would desync across
    * processes/contexts or break the host pointer alias.
    */
   if (agx_resource_is_shared(rsrc) ||
       p_atomic_read(&rsrc->cross_context_image) ||
       (old->flags & AGX_BO_HOST_PTR))
      return false;

   /* Do not shadow resources that are too large */
   if (size > MAX_SHADOW_BYTES && needs_copy)
      return false;

   /* Do not shadow resources too much */
   if (rsrc->shadowed_bytes >= MAX_TOTAL_SHADOW_BYTES && needs_copy)
      return false;

   rsrc->shadowed_bytes += size;

   /* If we need to copy, we reallocate the resource with cached-coherent
    * memory. This is a heuristic: it assumes that if the app needs a shadows
    * (with a copy) now, it will again need to shadow-and-copy the same resource
    * in the future. This accelerates the later copies, since otherwise the copy
    * involves reading uncached memory.
    */
   if (needs_copy) {
      flags |= AGX_BO_WRITEBACK;
      flags &= ~AGX_BO_ZERO_ON_REUSE;
   } else if (agx_needs_gen9_compressed_meta_init(dev, &rsrc->layout)) {
      flags |= AGX_BO_ZERO_ON_REUSE;
   }

   struct agx_bo *new_ = agx_bo_create(dev, size, 0, flags, old->label);

   /* If allocation failed, we can fallback on a flush gracefully*/
   if (new_ == NULL)
      return false;

   if (needs_copy) {
      perf_debug_ctx(ctx, "Shadowing %zu bytes on the CPU (%s)", size,
                     (old->flags & AGX_BO_WRITEBACK) ? "cached" : "uncached");
      agx_resource_debug(rsrc, "Shadowed: ");

      memcpy(agx_bo_map(new_), agx_bo_map(old), size);
      agx_bo_sync_for_device(new_, 0, size);
   } else {
      agx_init_gen9_compressed_metadata(dev, &rsrc->layout, new_);
   }

   /* Swap the pointers, dropping a reference */
   agx_bo_unreference(dev, rsrc->bo);
   rsrc->bo = new_;
   agx_resource_bump_desc_generation(rsrc);
   BITSET_ZERO(rsrc->invalidated_levels);

   /* Reemit descriptors using this resource */
   agx_dirty_all(ctx);
   return true;
}

static bool
agx_has_pending_server_wait(struct agx_context *ctx)
{
   if (ctx->in_sync_fd < 0)
      return false;

   if (!sync_wait(ctx->in_sync_fd, 0)) {
      close(ctx->in_sync_fd);
      ctx->in_sync_fd = -1;
      return false;
   }

   return true;
}

/*
 * glWaitSync only makes later GPU work wait (agx_get_in_sync). Whether a CPU
 * write to the BO has to be ordered after the fence as well, because the work
 * before it may still read the BO.
 *
 * Compositors wait for the fences of their clients in every frame, and then
 * upload textures that no one else uses. These must not wait. Other processes
 * and Vulkan are not recorded as users, so assume that they read a shared BO.
 */
static bool
agx_cpu_write_needs_server_wait(struct agx_context *ctx, struct agx_bo *bo)
{
   return ctx->in_sync_fd >= 0 &&
          (agx_bo_is_shared(bo) ||
           agx_bo_has_other_user(bo, ctx->bo_user)) &&
          agx_has_pending_server_wait(ctx);
}

static void
agx_sync_server_wait(struct agx_context *ctx, struct agx_bo *bo)
{
   if (!agx_cpu_write_needs_server_wait(ctx, bo))
      return;

   perf_debug_ctx(ctx, "CPU write waits for glWaitSync (%s)",
                  bo->label ? bo->label : "unlabelled");

   /* If this fails, leave the fence to the next submission. */
   if (sync_wait(ctx->in_sync_fd, -1)) {
      agx_msg("CPU wait on a server wait failed: %s\n", strerror(errno));
      return;
   }

   close(ctx->in_sync_fd);
   ctx->in_sync_fd = -1;
}

/*
 * Perform the required synchronization before a transfer_map operation can
 * complete. This may require syncing batches.
 */
/*
 * A writer or reader on another context is not in this context's tracking
 * tables. That is the window-system case: an EGL context renders a GBM surface
 * buffer and flushes it at eglSwapBuffers before gbm_bo_map() reads it through
 * the GBM device's own context, or a Wayland compositor samples a client's
 * shared dmabuf (attaching a DMA_BUF_SYNC_READ fence) before the client maps
 * it for CPU write. Wait for the syncobj the writing submission left on the BO
 * (agx_batch_submit records it for every BO a batch writes), and for the
 * implicit fences of an exported BO via DMA_BUF_IOCTL_SYNC using
 * DMA_BUF_SYNC_RW for CPU writes (waiting on both foreign writers and in-flight
 * foreign readers) and DMA_BUF_SYNC_READ for CPU reads (writers only). With
 * explicit sync, the fence of a server wait is all there is.
 */
static void
agx_sync_foreign_access(struct agx_context *ctx, struct agx_resource *rsrc,
                        bool write)
{
   struct agx_screen *screen = agx_screen(ctx->base.screen);
   struct agx_device *dev = agx_device(ctx->base.screen);
   struct agx_bo *bos[2] = {rsrc->bo,
                            rsrc->separate_stencil ? rsrc->separate_stencil->bo
                                                   : NULL};

   for (unsigned i = 0; i < ARRAY_SIZE(bos); ++i) {
      struct agx_bo *bo = bos[i];
      if (!bo)
         continue;

      const uint64_t initial_writer = p_atomic_read(&bo->writer);
      if (initial_writer &&
          agx_bo_writer_queue(initial_writer) != ctx->queue_id) {
         uint32_t wait_syncobj = 0;
         bool pooled = false;

         /* Hold screen->destroy_lock while cloning the foreign context's
          * batch syncobj into a private pooled handle so concurrent context
          * destruction cannot destroy or reuse the handle underneath the wait.
          * Release the lock before the potentially blocking wait. */
         u_rwlock_rdlock(&screen->destroy_lock);
         const uint64_t writer = p_atomic_read(&bo->writer);
         if (writer && agx_bo_writer_queue(writer) != ctx->queue_id) {
            uint32_t syncobj = agx_bo_writer_syncobj(writer);
            uint32_t tmp = 0;
            if (agx_acquire_submit_syncobj(screen, &tmp) == 0) {
               if (drmSyncobjTransfer(dev->fd, tmp, 0, syncobj, 0, 0) == 0) {
                  wait_syncobj = tmp;
                  pooled = true;
               } else {
                  agx_recycle_submit_syncobj(screen, tmp);
               }
            }
            if (!pooled) {
               agx_syncobj_wait_retry(dev->fd, &syncobj, 1, INT64_MAX,
                                      DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
            }
         }
         u_rwlock_rdunlock(&screen->destroy_lock);

         if (pooled) {
            agx_syncobj_wait_retry(dev->fd, &wait_syncobj, 1, INT64_MAX,
                                   DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
            agx_recycle_submit_syncobj(screen, wait_syncobj);
         }
      }

      const bool shared = agx_bo_is_shared(bo);
      if (shared && bo->prime_fd >= 0) {
         const uint64_t rw = write ? DMA_BUF_SYNC_RW : DMA_BUF_SYNC_READ;
         struct dma_buf_sync sync = {
            .flags = DMA_BUF_SYNC_START | rw,
         };
         if (!drmIoctl(bo->prime_fd, DMA_BUF_IOCTL_SYNC, &sync)) {
            sync.flags = DMA_BUF_SYNC_END | rw;
            drmIoctl(bo->prime_fd, DMA_BUF_IOCTL_SYNC, &sync);
         }
      }

      if (write && shared)
         agx_sync_server_wait(ctx, bo);
   }
}

static void
agx_replace_buffer_storage(struct pipe_context *pctx,
                           struct pipe_resource *pdst,
                           struct pipe_resource *psrc,
                           unsigned minimum_num_rebinds,
                           uint64_t rebind_mask, uint32_t delete_buffer_id)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_device *dev = agx_device(pctx->screen);
   struct agx_resource *dst = agx_resource(pdst);
   struct agx_resource *src = agx_resource(psrc);

   assert(pdst->target == PIPE_BUFFER && psrc->target == PIPE_BUFFER);

   agx_bo_reference(src->bo);
   agx_bo_unreference(dev, dst->bo);
   dst->bo = src->bo;
   dst->layout = src->layout;
   dst->modifier = src->modifier;
   dst->shadowed_bytes = 0;
   agx_resource_bump_desc_generation(dst);

   BITSET_SET(dst->data_valid, 0);
   agx_valid_buffer_range_add(dst, 0, pdst->width0);

   agx_dirty_all(ctx);
}

static bool
agx_retire_completed_readers(struct agx_context *ctx, struct agx_resource *rsrc)
{
   unsigned idx;
   BITSET_FOREACH_SET(idx, ctx->batches.active, AGX_MAX_BATCHES) {
      if (agx_batch_uses_bo(&ctx->batches.slots[idx], rsrc->bo))
         return false;
   }

   BITSET_FOREACH_SET(idx, ctx->batches.queued, AGX_MAX_BATCHES) {
      if (agx_batch_uses_bo(&ctx->batches.slots[idx], rsrc->bo))
         return false;
   }

   BITSET_DECLARE(submitted, AGX_MAX_BATCHES);
   BITSET_COPY(submitted, ctx->batches.submitted);
   BITSET_FOREACH_SET(idx, submitted, AGX_MAX_BATCHES) {
      struct agx_batch *batch = &ctx->batches.slots[idx];
      if (!BITSET_TEST(ctx->batches.submitted, idx) ||
          !agx_batch_uses_bo(batch, rsrc->bo))
         continue;
      if (!agx_poll_batch(ctx, batch))
         return false;
   }

   return true;
}

/* No batch of this context uses the resource anymore. Once the readers on
 * other contexts are done as well, the CPU may write to its BO. */
static void
agx_finish_reader_sync(struct agx_context *ctx, struct agx_resource *rsrc)
{
   agx_sync_server_wait(ctx, rsrc->bo);
   rsrc->shadowed_bytes = 0;
   BITSET_ZERO(rsrc->invalidated_levels);
}

static void
agx_prepare_for_map(struct agx_context *ctx, struct agx_resource *rsrc,
                    unsigned level,
                    unsigned usage, /* a combination of PIPE_MAP_x */
                    const struct pipe_box *box, bool staging_blit)
{
   /* GPU access does not require explicit syncs, as the batch tracking logic
    * will ensure correct ordering automatically.
    */
   if (staging_blit)
      return;

   /* Unsynchronized transfers may execute off the driver thread under
    * u_threaded_context; never touch driver-thread context state.
    */
   if (usage & (TC_TRANSFER_MAP_THREADED_UNSYNC | PIPE_MAP_THREAD_SAFE))
      return;

   if (usage & TC_TRANSFER_MAP_NO_INVALIDATE)
      usage &= ~PIPE_MAP_DISCARD_WHOLE_RESOURCE;

   const bool ignore_valid =
      (usage & TC_TRANSFER_MAP_NO_INFER_UNSYNCHRONIZED) != 0;

   /* Before the validity test: a write or read on another context need not
    * have marked the level valid here. */
   if (!(usage & PIPE_MAP_UNSYNCHRONIZED))
      agx_sync_foreign_access(ctx, rsrc, (usage & PIPE_MAP_WRITE) != 0);

   /* If the level has not been written, we may freely do CPU access (writes),
    * even if other levels are being written by the GPU. This lets us write some
    * mip levels on the CPU and some on the GPU, without stalling.
    *
    * Skip this shortcut for levels whose data_valid bit was cleared by
    * agx_invalidate_resource(), because an in-flight GPU batch may still be
    * reading or writing the BO.
    */
   if (!(ignore_valid && rsrc->base.b.target == PIPE_BUFFER) &&
       !agx_resource_valid(rsrc, level) &&
       !BITSET_TEST(rsrc->invalidated_levels, level))
      return;

   /* Upgrade DISCARD_RANGE to WHOLE_RESOURCE if the whole resource is
    * being mapped.
    */
   if ((usage & PIPE_MAP_DISCARD_RANGE) &&
       !(usage & TC_TRANSFER_MAP_NO_INVALIDATE) &&
       !(rsrc->base.b.flags & PIPE_RESOURCE_FLAG_MAP_PERSISTENT) &&
       rsrc->base.b.last_level == 0 &&
       util_texrange_covers_whole_level(&rsrc->base.b, 0, box->x, box->y,
                                        box->z, box->width, box->height,
                                        box->depth)) {

      usage |= PIPE_MAP_DISCARD_WHOLE_RESOURCE;
   }

   /* Shadowing doesn't work separate stencil or shared resources */
   if (rsrc->separate_stencil || agx_resource_is_shared(rsrc))
      usage &= ~PIPE_MAP_DISCARD_WHOLE_RESOURCE;

   /* If the access is unsynchronized, there's nothing to do */
   if (usage & PIPE_MAP_UNSYNCHRONIZED)
      return;

   /* If the range being accessed is uninitialized, we do not need to sync. */
   if (!ignore_valid && rsrc->base.b.target == PIPE_BUFFER &&
       !(rsrc->bo->flags & AGX_BO_SHARED) &&
       !agx_valid_buffer_range_intersects(rsrc, box->x, box->x + box->width))
      return;

   /* Everything after this needs the context, which is not safe for
    * unsynchronized transfers when we claim
    * pipe_caps.map_unsynchronized_thread_safe.
    */
   assert(!(usage & PIPE_MAP_UNSYNCHRONIZED));

   /* Reading or writing from the CPU requires syncing writers. */
   agx_sync_writer(ctx, rsrc, "Unsynchronized CPU transfer");

   /* Additionally, writing needs readers synced. */
   if (!(usage & PIPE_MAP_WRITE))
      return;

   /* If there are no readers, we're done. We check at the start to
    * avoid expensive shadowing paths or duplicated checks in this hapyp path.
    */
   if (!agx_any_batch_uses_resource(ctx, rsrc)) {
      agx_finish_reader_sync(ctx, rsrc);
      return;
   }

   const bool allow_shadow =
      !(ctx->tc && rsrc->base.b.target == PIPE_BUFFER) &&
      !(rsrc->base.b.flags & PIPE_RESOURCE_FLAG_MAP_PERSISTENT);
   const bool try_discard_shadow =
      allow_shadow && (usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE);
   const bool try_copy_shadow =
      allow_shadow &&
      !(usage & TC_TRANSFER_MAP_NO_INVALIDATE) &&
      rsrc->layout.size_B <= MAX_SHADOW_BYTES &&
      rsrc->shadowed_bytes < MAX_TOTAL_SHADOW_BYTES;

   /* If only submitted batches reference the resource, retire any that have
    * already completed on the GPU before allocating a shadow BO, copying
    * uncached memory on the CPU, and dirtying all context state. Active and
    * queued readers bail out immediately with zero syscalls. */
   if ((try_discard_shadow || try_copy_shadow) &&
       !(agx_device(ctx->base.screen)->debug & AGX_DBG_NOSHADOW) &&
       !agx_resource_is_shared(rsrc) &&
       agx_retire_completed_readers(ctx, rsrc)) {
      agx_finish_reader_sync(ctx, rsrc);
      return;
   }

   /* There are readers. Try to invalidate the resource to avoid a sync */
   if (try_discard_shadow && agx_shadow(ctx, rsrc, false))
      return;

   /* Or try to shadow it */
   if (allow_shadow &&
       !(rsrc->base.b.flags & PIPE_RESOURCE_FLAG_MAP_PERSISTENT) &&
       !(usage & TC_TRANSFER_MAP_NO_INVALIDATE) &&
       agx_shadow(ctx, rsrc, true))
      return;

   /* Otherwise, we need to sync */
   agx_sync_readers(ctx, rsrc, "Unsynchronized write");
   agx_finish_reader_sync(ctx, rsrc);
}

/*
 * Return a colour-renderable format compatible with a depth/stencil format, to
 * be used as an interchange format for depth/stencil blits. For
 * non-depth/stencil formats, returns the format itself, except when that format
 * would not round-trip so we return a compatible roundtrippable format.
 */
static enum pipe_format
agx_staging_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_Z16_UNORM:
      return PIPE_FORMAT_R16_UNORM;
   case PIPE_FORMAT_Z32_FLOAT:
      return PIPE_FORMAT_R32_FLOAT;
   case PIPE_FORMAT_S8_UINT:
      return PIPE_FORMAT_R8_UINT;
   default:
      /* Z24 and combined Z/S are lowered to one of the above formats by
       * u_transfer_helper. The caller needs to pass in the rsrc->layout.format
       * and not the rsrc->base.format to get the lowered physical format
       * (rather than the API logical format).
       */
      assert(!util_format_is_depth_or_stencil(format) &&
             "no other depth/stencil formats allowed for staging");

      /* However, snorm does not round trip, so don't use that for staging */
      return agx_snorm_copy_format(format);
   }
}

/* Most of the time we can do CPU-side transfers, but sometimes we need to use
 * the 3D pipe for this. Let's wrap u_blitter to blit to/from staging textures.
 * Code adapted from panfrost */

static struct agx_resource *
agx_alloc_staging(struct pipe_screen *screen, struct agx_resource *rsc,
                  unsigned level, const struct pipe_box *box)
{
   struct pipe_resource tmpl = rsc->base.b;

   tmpl.usage = PIPE_USAGE_STAGING;
   tmpl.width0 = box->width;
   tmpl.height0 = box->height;
   tmpl.depth0 = 1;

   /* We need a linear staging resource. We have linear 2D arrays, but not
    * linear 3D or cube textures. So switch to 2D arrays if needed.
    */
   switch (tmpl.target) {
   case PIPE_TEXTURE_2D_ARRAY:
   case PIPE_TEXTURE_CUBE:
   case PIPE_TEXTURE_CUBE_ARRAY:
   case PIPE_TEXTURE_3D:
      tmpl.target = PIPE_TEXTURE_2D_ARRAY;
      tmpl.array_size = box->depth;
      break;
   default:
      assert(tmpl.array_size == 1);
      assert(box->depth == 1);
      break;
   }

   tmpl.last_level = 0;

   /* Linear is incompatible with depth/stencil, so we convert */
   tmpl.format = agx_staging_format(rsc->layout.format);
   tmpl.bind =
      PIPE_BIND_LINEAR | PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;

   struct pipe_resource *pstaging = screen->resource_create(screen, &tmpl);
   if (!pstaging)
      return NULL;

   return agx_resource(pstaging);
}

static void
agx_blit_from_staging(struct pipe_context *pctx, struct agx_transfer *trans)
{
   struct pipe_resource *dst = trans->base.b.resource;
   struct pipe_blit_info blit = {0};

   blit.dst.resource = dst;
   blit.dst.format = agx_staging_format(agx_resource(dst)->layout.format);
   blit.dst.level = trans->base.b.level;
   blit.dst.box = trans->base.b.box;
   blit.src.resource = trans->staging.rsrc;
   blit.src.format = blit.dst.format;
   blit.src.level = 0;
   blit.src.box = trans->staging.box;
   blit.mask = util_format_get_mask(blit.src.format);
   blit.filter = PIPE_TEX_FILTER_NEAREST;

   agx_blit_render(pctx, &blit);
}

static void
agx_blit_to_staging(struct pipe_context *pctx, struct agx_transfer *trans)
{
   struct pipe_resource *src = trans->base.b.resource;
   struct pipe_blit_info blit = {0};

   blit.src.resource = src;
   blit.src.format = agx_staging_format(agx_resource(src)->layout.format);
   blit.src.level = trans->base.b.level;
   blit.src.box = trans->base.b.box;
   blit.dst.resource = trans->staging.rsrc;
   blit.dst.format = blit.src.format;
   blit.dst.level = 0;
   blit.dst.box = trans->staging.box;
   blit.mask = util_format_get_mask(blit.dst.format);
   blit.filter = PIPE_TEX_FILTER_NEAREST;

   agx_blit_render(pctx, &blit);
}

/*
 * glBufferSubData and glMapBufferRange(GL_MAP_INVALIDATE_RANGE_BIT) into a
 * buffer that unfinished batches use. Writing it on the CPU means waiting for
 * those batches, and buffers too large to shadow (a game's 128 MiB vertex
 * heap) have no other way out, so every such upload drained the GPU. Instead,
 * write a staging copy and copy it into place on the GPU at unmap, after the
 * batches already recorded and before any later one.
 */
static bool
agx_stage_buffer_write(struct agx_context *ctx, struct agx_resource *rsrc,
                       unsigned usage, const struct pipe_box *box)
{
   struct agx_device *dev = agx_device(ctx->base.screen);

   if (rsrc->base.b.target != PIPE_BUFFER ||
       (usage & (PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE)) !=
          (PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE) ||
       (usage & (PIPE_MAP_READ | PIPE_MAP_UNSYNCHRONIZED | PIPE_MAP_PERSISTENT |
                 PIPE_MAP_COHERENT | PIPE_MAP_DIRECTLY |
                 PIPE_MAP_DISCARD_WHOLE_RESOURCE |
                 TC_TRANSFER_MAP_THREADED_UNSYNC | PIPE_MAP_THREAD_SAFE)))
      return false;

   if ((agx_chip_g17_m5(dev->chip) &&
        !(agx_precomp_launchable(ctx, LIBAGX_COPY_UINT4) &&
          agx_precomp_launchable(ctx, LIBAGX_COPY_UCHAR))) ||
       (dev->debug & AGX_DBG_NOSHADOW))
      return false;

   if (rsrc->bo->flags & (AGX_BO_SHARED | AGX_BO_SHAREABLE | AGX_BO_READONLY))
      return false;

   /* A range nothing wrote yet can be written directly */
   if (!(usage & TC_TRANSFER_MAP_NO_INFER_UNSYNCHRONIZED) &&
       !agx_valid_buffer_range_intersects(rsrc, box->x, box->x + box->width))
      return false;

   /* The copy waits for the readers on other contexts, too. Without it, the CPU
    * would have to. */
   if (agx_cpu_write_needs_server_wait(ctx, rsrc->bo))
      return true;

   /* A whole-buffer write can rename the storage instead (when shadowing is
    * enabled; under TC, PIPE_BUFFER shadowing is disabled so stage instead).
    */
   if (!ctx->tc && box->x == 0 && box->width == rsrc->base.b.width0 &&
       !(rsrc->base.b.flags & PIPE_RESOURCE_FLAG_MAP_PERSISTENT) &&
       !(usage & TC_TRANSFER_MAP_NO_INVALIDATE))
      return false;

   /* Where agx_prepare_for_map can shadow, keep doing so: a CPU copy of a
    * small buffer adds no GPU work, while a copy between two frames' passes
    * would stop them overlapping. Stage only what would otherwise wait.
    */
   if (!ctx->tc && rsrc->layout.size_B <= MAX_SHADOW_BYTES &&
       rsrc->shadowed_bytes < MAX_TOTAL_SHADOW_BYTES &&
       !(rsrc->base.b.flags & PIPE_RESOURCE_FLAG_MAP_PERSISTENT) &&
       !(usage & TC_TRANSFER_MAP_NO_INVALIDATE))
      return false;

   /* Batches stay listed until a later sync retires them, so this can be
    * stale. That costs a copy, while asking the kernel would cost a call on
    * every upload.
    */
   return agx_any_batch_uses_resource(ctx, rsrc);
}

static struct agx_transfer *
agx_alloc_transfer(struct agx_context *ctx, unsigned usage)
{
   if (usage & PIPE_MAP_THREAD_SAFE)
      return CALLOC_STRUCT(agx_transfer);
   if (usage & TC_TRANSFER_MAP_THREADED_UNSYNC)
      return slab_zalloc(&ctx->transfer_pool_unsync);
   return slab_zalloc(&ctx->transfer_pool);
}

static void
agx_free_transfer_on_map_fail(struct agx_context *ctx,
                              struct agx_transfer *transfer, unsigned usage)
{
   if (usage & PIPE_MAP_THREAD_SAFE)
      FREE(transfer);
   else if (usage & TC_TRANSFER_MAP_THREADED_UNSYNC)
      slab_free(&ctx->transfer_pool_unsync, transfer);
   else
      slab_free(&ctx->transfer_pool, transfer);
}

/* st/mesa sets PIPE_BIND_RENDER_TARGET on every renderable GL texture
 * (including R8/RGBA8 glyph caches), so small upload-heavy GL textures start
 * compressed on Gen9. Once a small single-context private Gen9 2D colour
 * texture that has never been bound as a framebuffer attachment sees a
 * sustained run of repeat CPU writes to already-valid levels, decompress it
 * once permanently to uncompressed GPU_TILED so subsequent uploads take direct
 * CPU twiddling instead of a staging BO + render pass.
 *
 * A transition costs a GPU copy, submit, and CPU wait (~0.3 ms on M4, break-
 * even ~15-35 staged uploads), so require 24 repeat writes before switching
 * (leaving 2-4 strip static texture loads compressed). Cap the level-0
 * uncompressed footprint at 256 KiB so glyph/icon atlases (e.g. 130x130 R8,
 * 512x512 R8, 256x256 RGBA8) qualify while larger textures (e.g. 512x256
 * RGBA8, 512x512 RGBA8, 1000x1000 RGBA8/RGBA16F) retain compression and avoid
 * large CPU shadow copies.
 */
#define AGX_G17P_SMALL_UPLOAD_DECOMPRESS_THRESHOLD 24u
#define AGX_G17P_SMALL_UPLOAD_DECOMPRESS_MAX_BYTES (256u * 1024u)

static bool
agx_upload_needs_server_wait_staging(struct agx_context *ctx,
                                     const struct agx_resource *rsrc)
{
   if (!rsrc->upload_uncompressed)
      return false;

   /* If this context is the sole context on the screen and no other context
    * has existed since this private resource was created, no foreign context
    * can be sampling it, so a pending acquire fence on this context does not
    * need to force a staging blit. */
   struct pipe_screen *pscreen = ctx->base.screen;
   if (!agx_resource_is_shared(rsrc) &&
       p_atomic_read(&pscreen->num_contexts) == 1 &&
       p_atomic_read(&agx_screen(pscreen)->context_seq) ==
          rsrc->create_context_seq)
      return false;

   return agx_has_pending_server_wait(ctx);
}

/* Convert a brand-new, never-bound, empty private small 2D colour texture
 * from GPU_TILED_COMPRESSED to uncompressed GPU_TILED in place inside its
 * existing BO on its first synchronized full-level CPU upload.
 *
 * st/mesa sets PIPE_BIND_RENDER_TARGET on every renderable GL texture, so
 * fresh small upload-only textures (icons, ninepatches, Qt/KWin textures)
 * start compressed even though their first upload would otherwise allocate a
 * staging BO, build a 3D render batch, and submit via drmIoctl. Unlike
 * agx_maybe_decompress_small_upload(), converting before any valid data or
 * binding exists needs zero BO swap, zero GPU copy, and zero submits, so it
 * is safe in multi-context processes (e.g. KWin + QtQuick) and across all
 * compressed generations (AGX2, Gen9, Gen10).
 *
 * Returns true if the resource was converted in place on this upload.
 */
static bool
agx_try_uncompress_empty_small_upload(struct agx_context *ctx,
                                      struct agx_resource *rsrc, unsigned level,
                                      unsigned usage,
                                      const struct pipe_box *box)
{
   const struct pipe_resource *prsrc = &rsrc->base.b;
   struct agx_device *dev = agx_device(ctx->base.screen);

   if ((usage & (PIPE_MAP_UNSYNCHRONIZED | PIPE_MAP_READ |
                 PIPE_MAP_DIRECTLY)) ||
       !(usage & (PIPE_MAP_DISCARD_RANGE | PIPE_MAP_DISCARD_WHOLE_RESOURCE)) ||
       !(prsrc->bind & PIPE_BIND_SAMPLER_VIEW) ||
       level != 0 || prsrc->target != PIPE_TEXTURE_2D ||
       prsrc->last_level != 0 || prsrc->depth0 != 1 ||
       prsrc->array_size != 1 || prsrc->nr_samples > 1 ||
       util_format_is_depth_or_stencil(prsrc->format) ||
       util_format_is_compressed(prsrc->format) ||
       rsrc->modifier != DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED ||
       !rsrc->layout.compressed || rsrc->rendered_to ||
       agx_resource_is_shared(rsrc) || !rsrc->bo ||
       p_atomic_read(&rsrc->ever_bound) ||
       !BITSET_IS_EMPTY(rsrc->data_valid) ||
       !BITSET_IS_EMPTY(rsrc->invalidated_levels) ||
       p_atomic_read(&rsrc->bo->writer) ||
       agx_bo_has_other_user(rsrc->bo, ctx->bo_user) ||
       agx_any_batch_uses_resource(ctx, rsrc))
      return false;

   if (!util_texrange_covers_whole_level(prsrc, 0, box->x, box->y, box->z,
                                         box->width, box->height, box->depth))
      return false;

   const uint64_t level0_bytes =
      (uint64_t)prsrc->width0 * prsrc->height0 *
      util_format_get_blocksize(prsrc->format);
   if (level0_bytes > AGX_G17P_SMALL_UPLOAD_DECOMPRESS_MAX_BYTES)
      return false;

   struct ail_layout plain = {
      .policy = ail_layout_policy_for_descriptor_generation(
         agx_chip_descriptor_generation(dev->chip)),
      .tiling = AIL_TILING_GPU,
      .compressed = false,
      .mipmapped_z = false,
      .format = prsrc->format,
      .width_px = prsrc->width0,
      .height_px = prsrc->height0,
      .depth_px = 1,
      .sample_count_sa = 1,
      .levels = 1,
      .writeable_image = true,
      .g18g = agx_chip_is_agx3d(dev->chip),
      .renderable = true,
   };
   ail_make_miptree(&plain);

   if (plain.compressed || plain.size_B > rsrc->bo->size ||
       !ail_is_level_twiddled_uncompressed(&plain, 0))
      return false;

   rsrc->base.b.bind |= PIPE_BIND_SHADER_IMAGE;
   rsrc->layout = plain;
   p_atomic_set(&rsrc->modifier, DRM_FORMAT_MOD_APPLE_GPU_TILED);
   rsrc->upload_uncompressed = true;
   agx_resource_bump_desc_generation(rsrc);
   return true;
}

static void
agx_maybe_decompress_small_upload(struct agx_context *ctx,
                                  struct agx_resource *rsrc, unsigned level,
                                  unsigned usage)
{
   struct pipe_screen *pscreen = ctx->base.screen;
   const struct agx_device *dev = agx_device(pscreen);
   const struct pipe_resource *prsrc = &rsrc->base.b;

   if ((usage & PIPE_MAP_UNSYNCHRONIZED) ||
       !agx_chip_gen9_color_compression(dev->chip) ||
       prsrc->target != PIPE_TEXTURE_2D || prsrc->nr_samples > 1 ||
       util_format_is_depth_or_stencil(prsrc->format) ||
       !ail_is_level_logically_compressed(&rsrc->layout, level) ||
       rsrc->rendered_to || agx_resource_is_shared(rsrc))
      return;

   const uint64_t level0_bytes =
      (uint64_t)prsrc->width0 * prsrc->height0 *
      util_format_get_blocksize(prsrc->format);
   if (level0_bytes > AGX_G17P_SMALL_UPLOAD_DECOMPRESS_MAX_BYTES)
      return;

   /* Only swap rsrc->bo when this context is the sole context on the screen
    * and no other context has been created or destroyed since this resource
    * was allocated. Otherwise another context could hold an unsubmitted upload
    * in its per-context writer table or bind/sample the resource concurrently.
    */
   if (p_atomic_read(&pscreen->num_contexts) != 1 ||
       p_atomic_read(&agx_screen(pscreen)->context_seq) !=
          rsrc->create_context_seq)
      return;

   if (!agx_resource_valid(rsrc, level))
      return;

   if (rsrc->subdata_uploads < UINT8_MAX)
      rsrc->subdata_uploads++;

   if (rsrc->subdata_uploads >= AGX_G17P_SMALL_UPLOAD_DECOMPRESS_THRESHOLD &&
       !agx_has_pending_server_wait(ctx)) {
      agx_decompress(ctx, rsrc, "Small upload texture");
      if (!ail_is_level_logically_compressed(&rsrc->layout, level))
         rsrc->upload_uncompressed = true;
   }
}

static void *
agx_transfer_map(struct pipe_context *pctx, struct pipe_resource *resource,
                 unsigned level,
                 unsigned usage, /* a combination of PIPE_MAP_x */
                 const struct pipe_box *box,
                 struct pipe_transfer **out_transfer)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_resource *rsrc = agx_resource(resource);

   if (usage & TC_TRANSFER_MAP_THREADED_UNSYNC)
      usage |= PIPE_MAP_UNSYNCHRONIZED;

   const bool off_driver_thread =
      usage & (TC_TRANSFER_MAP_THREADED_UNSYNC | PIPE_MAP_THREAD_SAFE);

   /* Buffers cannot alias a resolve, and may be mapped off the driver thread */
   if (resource->target != PIPE_BUFFER && !off_driver_thread)
      agx_finish_late_resolve(ctx);

   if (!off_driver_thread && agx_stage_buffer_write(ctx, rsrc, usage, box)) {
      /* Match the destination's alignment within 16 bytes so the copy can
       * be vectorized.
       */
      unsigned misalign = box->x & 0xf;
      struct pipe_resource *staging = NULL;
      unsigned offset = 0;
      void *map = NULL;

      u_upload_alloc_ref(pctx->stream_uploader, 0, box->width + misalign, 16,
                         &offset, &staging, &map);
      if (staging) {
         agx_valid_buffer_range_add(rsrc, box->x, box->x + box->width);

         struct agx_transfer *transfer = agx_alloc_transfer(ctx, usage);
         if (!transfer) {
            pipe_resource_reference(&staging, NULL);
            return NULL;
         }
         transfer->base.b.level = level;
         transfer->base.b.usage = usage;
         transfer->base.b.box = *box;
         pipe_resource_reference(&transfer->base.b.resource, resource);
         u_box_1d(offset + misalign, box->width, &transfer->staging.box);
         transfer->staging.rsrc = staging;
         *out_transfer = &transfer->base.b;

         return (uint8_t *)map + misalign;
      }
   }

   /* Can't map tiled/compressed directly */
   if ((usage & PIPE_MAP_DIRECTLY) && rsrc->modifier != DRM_FORMAT_MOD_LINEAR)
      return NULL;

   /* Can't transfer out of bounds mip levels */
   if (level >= rsrc->layout.levels)
      return NULL;

   bool fresh_uncompressed = false;
   if (!off_driver_thread && !ctx->in_texture_subdata &&
       (usage & PIPE_MAP_WRITE)) {
      fresh_uncompressed = agx_try_uncompress_empty_small_upload(
         ctx, rsrc, level, usage, box);
      if (!fresh_uncompressed)
         agx_maybe_decompress_small_upload(ctx, rsrc, level, usage);
   }

   /* For compression, we use a staging blit as we do not implement AGX
    * compression in software. In some cases, we could use this path for
    * twiddled too, but we don't have a use case for that yet.
    */
   bool staging_blit = ail_is_level_logically_compressed(&rsrc->layout, level);
   /* A texture left uncompressed by the small/dynamic upload gate would have
    * used a GPU staging blit on the compressed path. While another context may
    * have accessed it and this context has an unsignalled server wait
    * (glWaitSync), keep using the staging blit so the GPU write waits on the
    * fence without overwriting texels a foreign context is still sampling.
    */
   if (!staging_blit && !fresh_uncompressed && !off_driver_thread &&
       (usage & PIPE_MAP_WRITE) && !(usage & PIPE_MAP_UNSYNCHRONIZED) &&
       resource->target != PIPE_BUFFER &&
       !util_format_is_depth_or_stencil(resource->format) &&
       agx_upload_needs_server_wait_staging(ctx, rsrc))
      staging_blit = true;

   if (rsrc->interchange.enabled) {
      if (usage & PIPE_MAP_WRITE)
         return NULL;

      if ((usage & PIPE_MAP_READ) &&
          !(usage & (TC_TRANSFER_MAP_THREADED_UNSYNC | PIPE_MAP_THREAD_SAFE |
                     PIPE_MAP_UNSYNCHRONIZED))) {
         struct agx_batch *batch = agx_get_compute_batch(ctx);
         if (batch) {
            agx_batch_init_state(batch);
            agx_decode_video_interchange(batch, rsrc, AGX_BARRIER_ALL);
         }
      }
   }

   agx_prepare_for_map(ctx, rsrc, level, usage, box, staging_blit);

   struct agx_device *dev = agx_device(pctx->screen);
   const bool trace_read = agx_chip_hal300_path(dev->chip) &&
                          (dev->debug & AGX_DBG_FAULTTRACE) &&
                          (usage & PIPE_MAP_READ);
   if (trace_read) {
      fprintf(stderr, "M5_READBACK va=%#llx size=%llu format=%s modifier=%#llx valid=%u staging=%u box=%d,%d,%d,%d stride=%u\n",
              (unsigned long long)rsrc->bo->va->addr,
              (unsigned long long)rsrc->bo->size,
              util_format_name(rsrc->layout.format),
              (unsigned long long)rsrc->modifier,
              agx_resource_valid(rsrc, level), staging_blit,
              box->x, box->y, box->width, box->height,
              util_format_get_stride(rsrc->layout.format, box->width));
      const uint8_t *raw = agx_bo_map(rsrc->bo);
      if (raw) {
         size_t nonzero = 0;
         for (size_t i = 0; i < rsrc->bo->size; ++i)
            nonzero += raw[i] != 0;
         fprintf(stderr, "M5_READBACK_RAW nonzero=%zu head=", nonzero);
         for (unsigned i = 0; i < MIN2(rsrc->bo->size, 32); ++i)
            fprintf(stderr, "%02x", raw[i]);
         fputc('\n', stderr);
      }
   }

   /* Track the written buffer range */
   if (resource->target == PIPE_BUFFER && !off_driver_thread &&
       (usage & (PIPE_MAP_DISCARD_WHOLE_RESOURCE | PIPE_MAP_WRITE))) {
      struct util_range *range = &rsrc->valid_buffer_range;

      simple_mtx_lock(&range->write_mutex);
      /* Note the ordering: DISCARD|WRITE is valid, so clear before adding. */
      if (usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE)
         util_range_set_empty(range);
      if (usage & PIPE_MAP_WRITE) {
         range->start = MIN2((unsigned)box->x, range->start);
         range->end = MAX2((unsigned)(box->x + box->width), range->end);
      }
      simple_mtx_unlock(&range->write_mutex);
   }

   struct pipe_resource *staging_rsrc = NULL;
   if (staging_blit) {
      /* Should never happen for buffers, and it's not safe */
      assert(resource->target != PIPE_BUFFER);

      struct agx_resource *staging =
         agx_alloc_staging(pctx->screen, rsrc, level, box);
      if (!staging)
         return NULL;

      staging_rsrc = &staging->base.b;
   }

   struct agx_transfer *transfer = agx_alloc_transfer(ctx, usage);
   if (!transfer) {
      pipe_resource_reference(&staging_rsrc, NULL);
      return NULL;
   }
   transfer->base.b.level = level;
   transfer->base.b.usage = usage;
   transfer->base.b.box = *box;

   pipe_resource_reference(&transfer->base.b.resource, resource);
   *out_transfer = &transfer->base.b;

   if (staging_blit) {
      struct agx_resource *staging = agx_resource(staging_rsrc);

      /* Staging resources have one LOD: level 0. Query the strides
       * on this LOD.
       */
      transfer->base.b.stride = ail_get_linear_stride_B(&staging->layout, 0);
      transfer->base.b.layer_stride = staging->layout.layer_stride_B;
      transfer->staging.rsrc = &staging->base.b;

      transfer->staging.box = *box;
      transfer->staging.box.x = 0;
      transfer->staging.box.y = 0;
      transfer->staging.box.z = 0;

      assert(transfer->staging.rsrc != NULL);

      if ((usage & PIPE_MAP_READ) && agx_resource_valid(rsrc, level)) {
         agx_blit_to_staging(pctx, transfer);
         agx_sync_writer(ctx, staging, "GPU read staging blit");
      }

      return agx_bo_map(staging->bo);
   }

   if (ail_is_level_twiddled_uncompressed(&rsrc->layout, level)) {
      /* Should never happen for buffers, and it's not safe */
      assert(resource->target != PIPE_BUFFER);

      transfer->base.b.stride =
         util_format_get_stride(rsrc->layout.format, box->width);

      transfer->base.b.layer_stride = util_format_get_2d_size(
         rsrc->layout.format, transfer->base.b.stride, box->height);

      transfer->map = calloc(transfer->base.b.layer_stride, box->depth);
      if (unlikely(!transfer->map)) {
         *out_transfer = NULL;
         pipe_resource_reference(&transfer->base.b.resource, NULL);
         agx_free_transfer_on_map_fail(ctx, transfer, usage);
         return NULL;
      }

      if ((usage & PIPE_MAP_READ) && agx_resource_valid(rsrc, level)) {
         for (unsigned z = 0; z < box->depth; ++z) {
            uint8_t *map = agx_map_texture_cpu(rsrc, level, box->z + z);
            uint8_t *dst =
               (uint8_t *)transfer->map + transfer->base.b.layer_stride * z;

            ail_detile(map, dst, &rsrc->layout, level, transfer->base.b.stride,
                       box->x, box->y, box->width, box->height);
            if (trace_read) {
               size_t nonzero = 0;
               for (size_t i = 0; i < transfer->base.b.layer_stride; ++i)
                  nonzero += dst[i] != 0;
               fprintf(stderr, "M5_READBACK_DETILED layer=%u nonzero=%zu head=",
                       z, nonzero);
               for (unsigned i = 0; i < MIN2(transfer->base.b.layer_stride, 32); ++i)
                  fprintf(stderr, "%02x", dst[i]);
               fputc('\n', stderr);
            }
         }
      }

      return transfer->map;
   } else {
      assert(rsrc->modifier == DRM_FORMAT_MOD_LINEAR ||
             (rsrc->interchange.enabled &&
              rsrc->layout.tiling == AIL_TILING_LINEAR));

      transfer->base.b.stride = ail_get_linear_stride_B(&rsrc->layout, level);
      transfer->base.b.layer_stride = rsrc->layout.layer_stride_B;

      /* Be conservative for direct writes */
      if (!off_driver_thread && (usage & PIPE_MAP_WRITE) &&
          (usage &
           (PIPE_MAP_DIRECTLY | PIPE_MAP_PERSISTENT | PIPE_MAP_COHERENT))) {
         agx_resource_set_valid(rsrc, level);
      }

      uint64_t offset =
         rsrc->bo_offset + rsrc->layout.level_offsets_B[0] +
         ail_get_linear_pixel_B(&rsrc->layout, level, box->x, box->y, box->z);

      return ((uint8_t *)agx_bo_map(rsrc->bo)) + offset;
   }
}

/* texture_subdata into a twiddled level: tile straight from the caller's
 * data. The generic path maps through a calloc'd copy of the box, fills it
 * and tiles that on unmap -- for a compositor uploading a 4K SHM frame per
 * commit, the extra 33 MB copy and its page faults cost as much as the
 * tiling. Depth/stencil and MSAA keep the transfer helper's handling. */
static void
agx_texture_subdata(struct pipe_context *pctx, struct pipe_resource *prsrc,
                    unsigned level, unsigned usage, const struct pipe_box *box,
                    const void *data, unsigned stride, uintptr_t layer_stride)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_resource *rsrc = agx_resource(prsrc);

   bool fresh_uncompressed = false;
   if (prsrc->target != PIPE_BUFFER && level < rsrc->layout.levels) {
      fresh_uncompressed = agx_try_uncompress_empty_small_upload(
         ctx, rsrc, level, usage | PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE,
         box);
      if (!fresh_uncompressed)
         agx_maybe_decompress_small_upload(ctx, rsrc, level, usage);
   }

   const bool server_wait_staging =
      !fresh_uncompressed && !(usage & PIPE_MAP_UNSYNCHRONIZED) &&
      agx_upload_needs_server_wait_staging(ctx, rsrc);

   if (prsrc->target == PIPE_BUFFER || level >= rsrc->layout.levels ||
       prsrc->nr_samples > 1 ||
       util_format_is_depth_or_stencil(prsrc->format) || server_wait_staging ||
       !ail_is_level_twiddled_uncompressed(&rsrc->layout, level)) {
      const bool prev = ctx->in_texture_subdata;
      ctx->in_texture_subdata = true;
      u_default_texture_subdata(pctx, prsrc, level, usage, box, data, stride,
                                layer_stride);
      ctx->in_texture_subdata = prev;
      return;
   }

   usage |= PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE;
   agx_finish_late_resolve(ctx);
   agx_prepare_for_map(ctx, rsrc, level, usage, box, false);

   for (unsigned z = 0; z < box->depth; ++z) {
      uint8_t *map = agx_map_texture_cpu(rsrc, level, box->z + z);

      ail_tile(map, (uint8_t *)data + layer_stride * z, &rsrc->layout, level,
               stride, box->x, box->y, box->width, box->height);
   }

   if (rsrc->bo->flags & AGX_BO_WRITEBACK) {
      const size_t level_size = ail_get_level_size_B(&rsrc->layout, level);
      for (unsigned z = 0; z < box->depth; ++z) {
         agx_sync_bo_clamped(rsrc->bo,
                             rsrc->bo_offset +
                                ail_get_layer_level_B(&rsrc->layout,
                                                      box->z + z, level),
                             level_size);
      }
   }

   agx_resource_set_valid(rsrc, level);
}

static void
agx_transfer_unmap(struct pipe_context *pctx, struct pipe_transfer *transfer)
{
   /* Gallium expects writeback here, so we tile */

   struct agx_transfer *trans = agx_transfer(transfer);
   struct pipe_resource *prsrc = transfer->resource;
   struct agx_resource *rsrc = (struct agx_resource *)prsrc;
   unsigned usage = transfer->usage;

   if (prsrc->target != PIPE_BUFFER &&
       !(usage & (TC_TRANSFER_MAP_THREADED_UNSYNC | PIPE_MAP_THREAD_SAFE)))
      agx_finish_late_resolve(agx_context(pctx));

   if (trans->staging.rsrc && prsrc->target == PIPE_BUFFER) {
      /* A staged buffer write, see agx_stage_buffer_write */
      if (trans->staging.box.x >= 0 && transfer->box.width > 0) {
         agx_sync_bo_clamped(agx_resource(trans->staging.rsrc)->bo,
                             (size_t)trans->staging.box.x,
                             (size_t)transfer->box.width);
      }
      agx_copy_buffer_range(pctx, prsrc, transfer->box.x, trans->staging.rsrc,
                            trans->staging.box.x, transfer->box.width);
   } else if (trans->staging.rsrc && (usage & PIPE_MAP_WRITE)) {
      assert(prsrc->target != PIPE_BUFFER);
      struct agx_bo *staging_bo = agx_resource(trans->staging.rsrc)->bo;
      agx_sync_bo_clamped(staging_bo, 0, staging_bo->size);
      agx_blit_from_staging(pctx, trans);
   } else if (trans->map && (usage & PIPE_MAP_WRITE)) {
      assert(
         ail_is_level_twiddled_uncompressed(&rsrc->layout, transfer->level));

      for (unsigned z = 0; z < transfer->box.depth; ++z) {
         uint8_t *map =
            agx_map_texture_cpu(rsrc, transfer->level, transfer->box.z + z);
         uint8_t *src = (uint8_t *)trans->map + transfer->layer_stride * z;

         ail_tile(map, src, &rsrc->layout, transfer->level, transfer->stride,
                  transfer->box.x, transfer->box.y, transfer->box.width,
                  transfer->box.height);
      }

      if (rsrc->bo->flags & AGX_BO_WRITEBACK) {
         const size_t level_size =
            ail_get_level_size_B(&rsrc->layout, transfer->level);
         for (unsigned z = 0; z < transfer->box.depth; ++z) {
            agx_sync_bo_clamped(rsrc->bo,
                                rsrc->bo_offset +
                                   ail_get_layer_level_B(&rsrc->layout,
                                                         transfer->box.z + z,
                                                         transfer->level),
                                level_size);
         }
      }
   } else if (!trans->staging.rsrc && !trans->map && (usage & PIPE_MAP_WRITE) &&
              !(usage & PIPE_MAP_FLUSH_EXPLICIT)) {
      if (prsrc->target == PIPE_BUFFER) {
         if (transfer->box.x >= 0 && transfer->box.width > 0) {
            agx_sync_bo_clamped(rsrc->bo,
                                rsrc->bo_offset +
                                   rsrc->layout.level_offsets_B[0] +
                                   (size_t)transfer->box.x,
                                (size_t)transfer->box.width);
         }
      } else if (transfer->box.depth > 0 && transfer->box.height > 0 &&
                 transfer->box.width > 0) {
         const uint64_t offset =
            rsrc->bo_offset + rsrc->layout.level_offsets_B[0] +
            ail_get_linear_pixel_B(&rsrc->layout, transfer->level,
                                   transfer->box.x, transfer->box.y,
                                   transfer->box.z);
         const size_t row_bytes =
            util_format_get_stride(rsrc->layout.format, transfer->box.width);
         const size_t span =
            (size_t)transfer->layer_stride * (transfer->box.depth - 1) +
            (size_t)transfer->stride * (transfer->box.height - 1) + row_bytes;
         agx_sync_bo_clamped(rsrc->bo, offset, span);
      }
   }

   if (prsrc->target == PIPE_BUFFER && (usage & PIPE_MAP_WRITE) &&
       (usage & (TC_TRANSFER_MAP_THREADED_UNSYNC | PIPE_MAP_THREAD_SAFE))) {
      agx_valid_buffer_range_add(rsrc, transfer->box.x,
                                 transfer->box.x + transfer->box.width);
   }

   /* The level we wrote is now initialized. We do this at the end so
    * blit_from_staging can avoid reloading existing contents.
    */
   if (usage & PIPE_MAP_WRITE) {
      if (usage & PIPE_MAP_THREAD_SAFE) {
         BITSET_WORD *word = &rsrc->data_valid[BITSET_BITWORD(transfer->level)];
         BITSET_WORD bit = BITSET_BIT(transfer->level);
         BITSET_WORD old = p_atomic_read(word);
         while (!(old & bit)) {
            BITSET_WORD cur = p_atomic_cmpxchg(word, old, old | bit);
            if (cur == old)
               break;
            old = cur;
         }
         /* Keep data_valid and invalidated_levels disjoint, as
          * agx_resource_set_valid() does. */
         BITSET_WORD *inv =
            &rsrc->invalidated_levels[BITSET_BITWORD(transfer->level)];
         BITSET_WORD inv_old = p_atomic_read(inv);
         while (inv_old & bit) {
            BITSET_WORD cur = p_atomic_cmpxchg(inv, inv_old, inv_old & ~bit);
            if (cur == inv_old)
               break;
            inv_old = cur;
         }
      } else {
         agx_resource_set_valid(rsrc, transfer->level);
      }
   }

   /* Free the transfer */
   free(trans->map);
   pipe_resource_reference(&trans->staging.rsrc, NULL);
   pipe_resource_reference(&transfer->resource, NULL);
   if (usage & PIPE_MAP_THREAD_SAFE)
      FREE(trans);
   else
      slab_free(&agx_context(pctx)->transfer_pool, trans);
}

/*
 * clear/copy
 */

/* A clear covers all layers of each attachment, but a render with depth or
 * stencil only has the layers of that attachment (agx_cmdbuf). Clear the colours
 * and depth/stencil apart if depth/stencil has fewer layers. */
static void
agx_clear_zs_apart(struct agx_context *ctx, unsigned buffers,
                   uint32_t color_clear_mask, uint8_t stencil_clear_mask,
                   const union pipe_color_union *color, double depth,
                   unsigned stencil)
{
   struct pipe_context *pctx = &ctx->base;
   struct pipe_framebuffer_state saved = {0};
   util_copy_framebuffer_state(&saved, &ctx->framebuffer);

   if (buffers & PIPE_CLEAR_COLOR) {
      struct pipe_framebuffer_state fb = saved;
      memset(&fb.zsbuf, 0, sizeof(fb.zsbuf));
      pctx->set_framebuffer_state(pctx, &fb);
      pctx->clear(pctx, buffers & PIPE_CLEAR_COLOR, color_clear_mask, 0, NULL,
                  color, 0.0, 0);
   }

   if (buffers & PIPE_CLEAR_DEPTHSTENCIL) {
      struct pipe_framebuffer_state fb = saved;
      fb.nr_cbufs = 0;
      memset(fb.cbufs, 0, sizeof(fb.cbufs));
      fb.layers = agx_fb_zs_layers(&saved);
      pctx->set_framebuffer_state(pctx, &fb);
      pctx->clear(pctx, buffers & PIPE_CLEAR_DEPTHSTENCIL, 0,
                  stencil_clear_mask, NULL, color, depth, stencil);
   }

   pctx->set_framebuffer_state(pctx, &saved);
   util_unreference_framebuffer_state(&saved);
}

static void
agx_clear(struct pipe_context *pctx, unsigned buffers,
          uint32_t color_clear_mask, uint8_t stencil_clear_mask,
          const struct pipe_scissor_state *scissor_state,
          const union pipe_color_union *color, double depth, unsigned stencil)
{
   struct agx_context *ctx = agx_context(pctx);

   agx_finish_late_resolve(ctx);

   /* Look before getting the batch: waiting for the query can submit it. */
   if (unlikely(!agx_render_condition_check(ctx)))
      return;

   /* G17G clears a layer at a time, as it draws (agx_g17g_bind_layer). */
   if (agx_chip_g17_m5(agx_device(pctx->screen)->chip) &&
       !ctx->g17g_layer_split &&
       util_framebuffer_get_num_layers(&ctx->framebuffer) > 1) {
      agx_g17g_layered_clear(ctx, buffers, color_clear_mask, stencil_clear_mask,
                             color, depth, stencil);
      return;
   }

   /* G17G clears a colour attachment at a time, as it draws, unless it keeps
    * them all in the tilebuffer (agx_g17g_mrt_resident): then the
    * background program clears every attachment in the one render. */
   if (agx_chip_g17_m5(agx_device(pctx->screen)->chip) &&
       ctx->framebuffer.nr_cbufs > 1 && !agx_g17g_mrt_resident(ctx)) {
      agx_g17g_split_mrt_clear(ctx, buffers, color_clear_mask,
                               stencil_clear_mask, color, depth, stencil);
      return;
   }

   if (unlikely(agx_fb_zs_has_fewer_layers(&ctx->framebuffer))) {
      agx_clear_zs_apart(ctx, buffers, color_clear_mask, stencil_clear_mask,
                         color, depth, stencil);
      return;
   }

   struct agx_batch *batch = agx_get_batch(ctx);
   if (unlikely(!batch))
      return;

   unsigned fastclear = buffers & ~(batch->draw | batch->load);
   struct agx_device *dev = agx_device(pctx->screen);
   if (agx_chip_native_agx3(dev->chip)) {
      agx_batch_init_state(batch);
      const struct agx_tilebuffer_layout *tib = &batch->tilebuffer_layout;
      /* A spilling multisample tilebuffer clears every target with the
       * draw, as Honeykrisp does: a background clear of the resident targets
       * would leave the draw's epilog to preserve them by reading the tile
       * back, a multisample eMRT shape the packer refuses. On G17P such a
       * tilebuffer is always wider than the uncovered-tile limit, which
       * already sends it there. */
      const bool clear_all =
         tib->nr_samples > 1 &&
         (agx_tilebuffer_spills(tib) ||
          (agx_chip_uncovered_tile_ms_defect(dev->chip) &&
           tib->sample_size_B > AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE));
      for (unsigned rt = 0; rt < PIPE_MAX_COLOR_BUFS; ++rt) {
         if (tib->spilled[rt] || clear_all)
            fastclear &= ~(PIPE_CLEAR_COLOR0 << rt);
      }
   }
   unsigned slowclear = buffers & ~fastclear;

   /* Initialize the batch before writing new clear values on all chips so
    * whole-batch clear absorption inside agx_batch_init_state() runs before
    * the caller's new clear values are stored (never overwriting V2 with V1). */
   if (fastclear)
      agx_batch_init_state(batch);

   assert(scissor_state == NULL &&
          "we don't support pipe_caps.clear_scissored");

   /* Fast clears configure the batch */
   for (unsigned rt = 0; rt < PIPE_MAX_COLOR_BUFS; ++rt) {
      if (!(fastclear & (PIPE_CLEAR_COLOR0 << rt)))
         continue;

      static_assert(sizeof(color->f) == 16, "mismatched structure");

      /* Clear colour must be clamped to properly handle signed ints. */
      union pipe_color_union clamped =
         util_clamp_color(batch->key.cbufs[rt].format, color);

      batch->clear_color[rt] = clamped;
      batch->uploaded_clear_color[rt] = agx_pool_upload_aligned(
         &batch->pool, clamped.f, sizeof(clamped.f), 16);
   }

   /* A batch resolving to a single-sample image reloads that image as its
    * background; a fast clear of the colour replaces it instead. Without
    * this, a clear of a multisampled window-system buffer was dropped and
    * the resolve wrote back the old image. */
   if (fastclear & PIPE_CLEAR_COLOR0)
      batch->g17p_resolve_reload = false;

   if (fastclear & PIPE_CLEAR_DEPTH)
      batch->clear_depth = depth;

   if (fastclear & PIPE_CLEAR_STENCIL)
      batch->clear_stencil = stencil;

   if (fastclear) {
      if (ctx->time_elapsed)
         agx_batch_add_timestamp_query(batch, ctx->time_elapsed);

      agx_batch_record_barriers(batch);
      if (batch->elided_load_mask) {
         /* A clear in the same batch can enable PROCESS_EMPTY_TILES; restore
          * any sub-rect elided colour reload before updating batch->clear so
          * tiles outside elided_tile_box still reload prior contents. */
         batch->load |= batch->elided_load_mask;
         batch->elided_load_mask = 0;
      }
      batch->clear |= fastclear;
      batch->resolve |= fastclear;
   }

   if (!ctx->blitter->running) {
      for (unsigned rt = 0; rt < batch->key.nr_cbufs; ++rt) {
         if ((buffers & (PIPE_CLEAR_COLOR0 << rt)) &&
             batch->key.cbufs[rt].texture)
            agx_resource(batch->key.cbufs[rt].texture)->rendered_to = true;
      }
   }

   /* Slow clears draw a fullscreen rectangle. The draw can submit the batch, so
    * the fast clears have to be complete, and batch can't be used after it. */
   if (slowclear) {
      agx_blitter_save(ctx, ctx->blitter, ASAHI_CLEAR);
      util_blitter_clear(
         ctx->blitter, ctx->framebuffer.width, ctx->framebuffer.height,
         util_framebuffer_get_num_layers(&ctx->framebuffer), slowclear, color,
         depth, stencil,
         util_framebuffer_get_num_samples(&ctx->framebuffer) > 1);
   }
}

static void
agx_clear_surface_fast(struct agx_context *ctx,
                       const struct pipe_framebuffer_state *fb,
                       unsigned buffers, const union pipe_color_union *color,
                       double depth, unsigned stencil)
{
   struct pipe_context *pctx = &ctx->base;
   struct pipe_framebuffer_state saved_fb = {0};
   util_copy_framebuffer_state(
      &saved_fb, ctx->zs_merge ? &ctx->zs_merge_real : &ctx->framebuffer);

   /* Render condition was already checked (or bypassed) by the caller; keep it
    * disabled across the inner agx_clear() so layered M5 clears and any
    * slowclear fallback stay atomic with that check. */
   struct pipe_query *saved_cond_query = ctx->cond_query;
   bool saved_cond_cond = ctx->cond_cond;
   enum pipe_render_cond_flag saved_cond_mode = ctx->cond_mode;
   ctx->cond_query = NULL;

   pctx->set_framebuffer_state(pctx, fb);
   agx_clear(pctx, buffers, 0, 0, NULL, color, depth, stencil);
   pctx->set_framebuffer_state(pctx, &saved_fb);

   ctx->cond_query = saved_cond_query;
   ctx->cond_cond = saved_cond_cond;
   ctx->cond_mode = saved_cond_mode;
   util_unreference_framebuffer_state(&saved_fb);
}

static void
agx_clear_render_target(struct pipe_context *pctx, struct pipe_surface *dst,
                        const union pipe_color_union *color, unsigned dstx,
                        unsigned dsty, unsigned width, unsigned height,
                        bool render_condition_enabled)
{
   if (!pctx || !dst || !dst->texture || !color || !width || !height)
      return;

   struct agx_context *ctx = agx_context(pctx);
   agx_finish_late_resolve(ctx);

   if (render_condition_enabled && !agx_render_condition_check(ctx))
      return;

   unsigned surf_w, surf_h;
   pipe_surface_size(dst, &surf_w, &surf_h);

   /* Clear colour must be clamped to properly handle signed/unsigned ints on
    * both fast clears and blitter sub-box clears. */
   union pipe_color_union clamped = util_clamp_color(dst->format, color);

   if (dstx == 0 && dsty == 0 && width >= surf_w && height >= surf_h) {
      struct pipe_framebuffer_state fb = {
         .width = surf_w,
         .height = surf_h,
         .nr_cbufs = 1,
         .cbufs = {*dst},
      };
      agx_clear_surface_fast(ctx, &fb, PIPE_CLEAR_COLOR0, &clamped, 0.0, 0);
      return;
   }

   /* On G17G, layered draws route through CPU swtnl; clear one layer at a
    * time so sub-box clears stay on the hardware vertex/tiler path. */
   if (agx_chip_g17_m5(agx_device(pctx->screen)->chip) &&
       dst->last_layer > dst->first_layer) {
      struct pipe_surface layer_dst = *dst;
      for (unsigned layer = dst->first_layer; layer <= dst->last_layer;
           ++layer) {
         layer_dst.first_layer = layer;
         layer_dst.last_layer = layer;
         agx_blitter_save(ctx, ctx->blitter,
                          ASAHI_SAVE_FRAMEBUFFER | ASAHI_SAVE_FRAGMENT_STATE |
                             ASAHI_SAVE_FRAGMENT_CONSTANT |
                             ASAHI_DISABLE_RENDER_COND);
         util_blitter_clear_render_target(ctx->blitter, &layer_dst, &clamped,
                                          dstx, dsty, width, height);
      }
      return;
   }

   agx_blitter_save(ctx, ctx->blitter,
                    ASAHI_SAVE_FRAMEBUFFER | ASAHI_SAVE_FRAGMENT_STATE |
                       ASAHI_SAVE_FRAGMENT_CONSTANT |
                       ASAHI_DISABLE_RENDER_COND);
   util_blitter_clear_render_target(ctx->blitter, dst, &clamped, dstx, dsty,
                                    width, height);
}

static void
agx_blitter_clear_depth_stencil(struct agx_context *ctx,
                                struct pipe_surface *dst, unsigned clear_flags,
                                double depth, unsigned stencil, unsigned dstx,
                                unsigned dsty, unsigned width, unsigned height)
{
   struct pipe_context *pctx = &ctx->base;
   void *saved_rast = ctx->rast;

   agx_blitter_save(ctx, ctx->blitter,
                    ASAHI_SAVE_FRAMEBUFFER | ASAHI_SAVE_FRAGMENT_STATE |
                       ASAHI_DISABLE_RENDER_COND);

   /* u_blitter uses clip_halfz = 0 with viewport scale_z = 1, translate_z = 0,
    * so the vertex shader remaps z via (z + 1) * 0.5 and agx_viewport_words()
    * undoes it via * 2 - 1. Adding 1.0f discards the bottom mantissa bits of
    * small Z24 values (e.g. 0x1c1d1e -> 0x1c1d1d). Force a clip_halfz = 1
    * rasterizer state during the blitter draw so z passes through unchanged. */
   ctx->force_clear_ds_rast = true;
   util_blitter_clear_depth_stencil(ctx->blitter, dst, clear_flags, depth,
                                    stencil, dstx, dsty, width, height);
   ctx->force_clear_ds_rast = false;
   pctx->bind_rasterizer_state(pctx, saved_rast);
}

static void
agx_clear_depth_stencil(struct pipe_context *pctx, struct pipe_surface *dst,
                        unsigned clear_flags, double depth, unsigned stencil,
                        unsigned dstx, unsigned dsty, unsigned width,
                        unsigned height, bool render_condition_enabled)
{
   if (!pctx || !dst || !dst->texture || !width || !height)
      return;

   const struct util_format_description *desc =
      util_format_description(dst->format);
   clear_flags &= PIPE_CLEAR_DEPTHSTENCIL;
   if (!util_format_has_depth(desc))
      clear_flags &= ~PIPE_CLEAR_DEPTH;
   if (!util_format_has_stencil(desc))
      clear_flags &= ~PIPE_CLEAR_STENCIL;
   if (!clear_flags)
      return;

   struct agx_context *ctx = agx_context(pctx);
   agx_finish_late_resolve(ctx);

   if (render_condition_enabled && !agx_render_condition_check(ctx))
      return;

   unsigned surf_w, surf_h;
   pipe_surface_size(dst, &surf_w, &surf_h);

   if (dstx == 0 && dsty == 0 && width >= surf_w && height >= surf_h) {
      static const union pipe_color_union unused_color = {0};
      struct pipe_framebuffer_state fb = {
         .width = surf_w,
         .height = surf_h,
         .zsbuf = *dst,
      };
      agx_clear_surface_fast(ctx, &fb, clear_flags, &unused_color, depth,
                             stencil);
      return;
   }

   if (agx_chip_g17_m5(agx_device(pctx->screen)->chip) &&
       dst->last_layer > dst->first_layer) {
      struct pipe_surface layer_dst = *dst;
      for (unsigned layer = dst->first_layer; layer <= dst->last_layer;
           ++layer) {
         layer_dst.first_layer = layer;
         layer_dst.last_layer = layer;
         agx_blitter_clear_depth_stencil(ctx, &layer_dst, clear_flags, depth,
                                         stencil, dstx, dsty, width, height);
      }
      return;
   }

   agx_blitter_clear_depth_stencil(ctx, dst, clear_flags, depth, stencil, dstx,
                                   dsty, width, height);
}

static bool
agx_clear_texture_gpu(struct pipe_context *pctx, struct pipe_resource *res,
                      unsigned level, const struct pipe_box *box,
                      const void *data)
{
   struct pipe_screen *screen = pctx->screen;
   struct agx_context *ctx = agx_context(pctx);

   if (res->target == PIPE_BUFFER || util_format_is_compressed(res->format))
      return false;

   struct pipe_surface tmpl;
   u_surface_default_template(&tmpl, res);
   tmpl.level = level;
   tmpl.first_layer = box->z;
   tmpl.last_layer = box->z + box->depth - 1;

   if (util_format_is_depth_or_stencil(res->format)) {
      if (res->target == PIPE_TEXTURE_3D ||
          !screen->is_format_supported(screen, tmpl.format, res->target,
                                       res->nr_samples,
                                       res->nr_storage_samples,
                                       PIPE_BIND_DEPTH_STENCIL))
         return false;

      float depth = 0.0f;
      uint8_t stencil = 0;
      unsigned clear_flags = 0;
      const struct util_format_description *desc =
         util_format_description(tmpl.format);

      if (util_format_has_depth(desc)) {
         clear_flags |= PIPE_CLEAR_DEPTH;
         util_format_unpack_z_float(tmpl.format, &depth, data, 1);
      }
      if (util_format_has_stencil(desc)) {
         clear_flags |= PIPE_CLEAR_STENCIL;
         util_format_unpack_s_8uint(tmpl.format, &stencil, data, 1);
      }
      if (!clear_flags)
         return false;

      /* Multi-layer ZLS on non-G18G requires page-aligned layer strides;
       * split per layer if an imported/compact layout is not aligned. */
      struct agx_resource *rsrc = agx_resource(res);
      const bool need_layer_split =
         tmpl.last_layer > tmpl.first_layer &&
         !agx_chip_is_agx3d(agx_device(screen)->chip) &&
         ((rsrc->layout.depth_px > 1 &&
           !util_is_aligned(rsrc->layout.layer_stride_B, AIL_PAGESIZE)) ||
          (rsrc->separate_stencil &&
           rsrc->separate_stencil->layout.depth_px > 1 &&
           !util_is_aligned(rsrc->separate_stencil->layout.layer_stride_B,
                            AIL_PAGESIZE)));

      if (need_layer_split) {
         struct pipe_surface layer_tmpl = tmpl;
         for (unsigned layer = tmpl.first_layer; layer <= tmpl.last_layer;
              ++layer) {
            layer_tmpl.first_layer = layer;
            layer_tmpl.last_layer = layer;
            agx_clear_depth_stencil(pctx, &layer_tmpl, clear_flags, depth,
                                    stencil, box->x, box->y, box->width,
                                    box->height, false);
         }
      } else {
         agx_clear_depth_stencil(pctx, &tmpl, clear_flags, depth, stencil,
                                 box->x, box->y, box->width, box->height,
                                 false);
      }
      return true;
   }

   /* Clear sRGB textures through their linear UNORM equivalent so raw sRGB
    * bytes from data round-trip bit-exactly and stay compression-compatible. */
   enum pipe_format fmt = util_format_linear(res->format);
   if (!screen->is_format_supported(screen, fmt, res->target, res->nr_samples,
                                    res->nr_storage_samples,
                                    PIPE_BIND_RENDER_TARGET)) {
      fmt = util_format_as_renderable(res->format);
      if (fmt == PIPE_FORMAT_NONE ||
          !screen->is_format_supported(screen, fmt, res->target,
                                       res->nr_samples,
                                       res->nr_storage_samples,
                                       PIPE_BIND_RENDER_TARGET))
         return false;
   }
   tmpl.format = fmt;

   const bool g17_m5 = agx_chip_g17_m5(agx_device(screen)->chip);
   bool split_layers = false;

   if (g17_m5 || tmpl.first_layer == tmpl.last_layer) {
      if (!agx_level_renderable(ctx, res, tmpl.format, level,
                                tmpl.first_layer) ||
          (tmpl.last_layer != tmpl.first_layer &&
           !agx_level_renderable(ctx, res, tmpl.format, level,
                                 tmpl.last_layer)))
         return false;
   } else if (!agx_surface_renderable(ctx, &tmpl)) {
      if (!agx_level_renderable(ctx, res, tmpl.format, level,
                                tmpl.first_layer) ||
          !agx_level_renderable(ctx, res, tmpl.format, level, tmpl.last_layer))
         return false;
      split_layers = true;
   }

   union pipe_color_union color;
   util_format_unpack_rgba(tmpl.format, color.ui, data, 1);

   if (split_layers) {
      struct pipe_surface layer_tmpl = tmpl;
      for (unsigned layer = tmpl.first_layer; layer <= tmpl.last_layer;
           ++layer) {
         layer_tmpl.first_layer = layer;
         layer_tmpl.last_layer = layer;
         agx_clear_render_target(pctx, &layer_tmpl, &color, box->x, box->y,
                                 box->width, box->height, false);
      }
   } else {
      agx_clear_render_target(pctx, &tmpl, &color, box->x, box->y, box->width,
                              box->height, false);
   }
   return true;
}

static void
agx_clear_texture(struct pipe_context *pctx, struct pipe_resource *res,
                  unsigned level, const struct pipe_box *box, const void *data)
{
   if (!pctx || !res || !box || !data)
      return;

   if (level > res->last_level || box->width <= 0 || box->height <= 0 ||
       box->depth <= 0)
      return;

   if (util_format_is_compressed(res->format)) {
      const unsigned blocksize = util_format_get_blocksize(res->format);
      if (blocksize == 0 || blocksize > sizeof(union util_color))
         return;

      struct pipe_transfer *xfer = NULL;
      uint8_t *dst_map = pipe_texture_map_3d(
         pctx, res, level, PIPE_MAP_WRITE, box->x, box->y, box->z, box->width,
         box->height, box->depth, &xfer);
      if (!dst_map)
         return;

      union util_color uc = {0};
      memcpy(&uc, data, blocksize);
      util_fill_box(dst_map, res->format, xfer->stride, xfer->layer_stride, 0,
                    0, 0, box->width, box->height, box->depth, &uc);
      pctx->texture_unmap(pctx, xfer);
      return;
   }

   if (!agx_clear_texture_gpu(pctx, res, level, box, data))
      util_clear_texture_sw(pctx, res, level, box, data);
}

/* False without memory for the new layout: rsrc keeps its old one, the same
 * state as a shared resource agx_decompress() refuses to reallocate. */
static bool
transition_resource(struct pipe_context *pctx, struct agx_resource *rsrc,
                    struct pipe_resource *templ)
{
   struct agx_resource *new_res =
      agx_resource(pctx->screen->resource_create(pctx->screen, templ));

   if (!new_res) {
      mesa_loge("aurora: no memory to reallocate a resource");
      return false;
   }
   assert(!(rsrc->base.b.bind & PIPE_BIND_SHARED) &&
          !agx_resource_is_shared_interchange(rsrc) &&
          (!agx_resource_decompresses_in_place(rsrc) ||
           (templ->bind & PIPE_BIND_SHARED)) &&
          "cannot swap BOs if shared");

   int level;
   BITSET_FOREACH_SET(level, rsrc->data_valid, PIPE_MAX_TEXTURE_LEVELS) {
      /* Copy each valid level */
      struct pipe_box box;
      u_box_3d(0, 0, 0, u_minify(rsrc->layout.width_px, level),
               u_minify(rsrc->layout.height_px, level),
               util_num_layers(&rsrc->base.b, level), &box);

      agx_resource_copy_region(pctx, &new_res->base.b, level, 0, 0, 0,
                               &rsrc->base.b, level, &box);
   }

   /* Flush the blits out, to make sure the old resource is no longer used */
   agx_flush_writer(agx_context(pctx), new_res, "flush_resource");

   /* Copy the bind flags and swap the BOs */
   struct agx_bo *old = rsrc->bo;
   rsrc->base.b.bind = new_res->base.b.bind;
   rsrc->layout = new_res->layout;
   if (!rsrc->layout.compressed)
      p_atomic_set(&rsrc->cross_context_image, false);
   p_atomic_set(&rsrc->modifier, new_res->modifier);
   rsrc->bo = new_res->bo;
   new_res->bo = old;
   agx_resource_bump_desc_generation(rsrc);

   /* Any sampler view or image already bound to a stage keeps pointing at rsrc,
    * so force descriptor re-upload after the BO/layout swap. */
   struct agx_context *ctx = agx_context(pctx);
   for (unsigned s = 0; s < MESA_SHADER_STAGES; ++s)
      ctx->stage[s].dirty |= AGX_STAGE_DIRTY_IMAGE;

   /* Free the new resource, which now owns the old BO */
   pipe_resource_reference((struct pipe_resource **)&new_res, NULL);
   return true;
}

void
agx_decompress(struct agx_context *ctx, struct agx_resource *rsrc,
               const char *reason)
{
   /* An unsubmitted blit in another context is tracked by that context's
    * writer table on the current BO handle. When multiple contexts exist on
    * this screen, pin private compressed resources to in-place decompression
    * whenever supported instead of swapping rsrc->bo through
    * transition_resource(), and bump desc_generation so cached sampler views
    * repack with uncompressed descriptors.
    */
   if (rsrc->layout.compressed && !agx_resource_is_shared(rsrc) &&
       p_atomic_read(&ctx->base.screen->num_contexts) > 1 &&
       !p_atomic_read(&rsrc->cross_context_image) &&
       agx_resource_can_decompress_in_place(rsrc)) {
      p_atomic_set(&rsrc->cross_context_image, true);
      agx_resource_bump_desc_generation(rsrc);
   }

   /* A shared compressed resource (Interchange or GPU-tiled, including
    * pre-feature G18G imports) or a private resource pinned by
    * cross_context_image cannot be reallocated to a new BO: swapping rsrc->bo
    * would detach it from peers or hide unsubmitted writes in sibling
    * contexts. Supported GPU-tiled images decompress in place in the batch
    * that uses them, while unsupported shared layouts fail closed.
    */
   if (agx_resource_is_shared(rsrc) ||
       agx_resource_decompresses_in_place(rsrc)) {
      perf_debug_ctx(
         ctx, "Refusing to reallocate compressed resource due to %s",
         reason);
      return;
   }

   if (rsrc->layout.compressed) {
      perf_debug_ctx(ctx, "Decompressing resource due to %s", reason);
   } else if (!rsrc->layout.writeable_image) {
      perf_debug_ctx(ctx, "Reallocating image due to %s", reason);
   }

   struct pipe_resource templ = rsrc->base.b;
   assert(!(templ.bind & PIPE_BIND_SHADER_IMAGE) && "currently compressed");
   templ.bind |= PIPE_BIND_SHADER_IMAGE /* forces off compression */;
   transition_resource(&ctx->base, rsrc, &templ);
}

static void
agx_flush_resource(struct pipe_context *pctx, struct pipe_resource *pres)
{
   struct agx_resource *rsrc = agx_resource(pres);
   agx_resource_mark_bound(rsrc);

   agx_finish_late_resolve(agx_context(pctx));

   /* Imported AVD Interchange planes keep their shared dma-buf in
    * rsrc->interchange.src_bo while rsrc->bo is a private linear decode
    * shadow. Skip transition_resource() on rsrc->bo, but still flush any
    * pending decode/writer work and submit pending batches.
    */
   if (rsrc->interchange.enabled) {
      struct agx_context *ctx = agx_context(pctx);
      agx_flush_writer(ctx, rsrc, "flush_resource");
      agx_submit_pending(ctx);
      agx_reap_completed_batches(ctx);
      return;
   }

   /* flush_resource is used to prepare resources for sharing, so if this is not
    * already a shareabe resource, make it so. Semaphore barriers can also pass
    * buffers or mipmapped/multisampled textures; flush their writer without
    * transitioning them to single-level shared surfaces.
    */
   struct agx_bo *old = rsrc->bo;
   if (!(old->flags & AGX_BO_SHAREABLE)) {
      if (pres->target == PIPE_BUFFER || rsrc->layout.levels != 1 ||
          rsrc->layout.sample_count_sa != 1) {
         struct agx_context *ctx = agx_context(pctx);
         agx_flush_writer(ctx, rsrc, "flush_resource");
         agx_submit_pending(ctx);
         agx_reap_completed_batches(ctx);
         return;
      }

      assert(rsrc->bo);
      assert(!(pres->bind & PIPE_BIND_SHARED));

      struct pipe_resource templ = *pres;
      templ.bind |= PIPE_BIND_SHARED;
      if (!transition_resource(pctx, rsrc, &templ))
         return;
   } else {
      /* Otherwise just claim it's already shared */
      pres->bind |= PIPE_BIND_SHARED;
      agx_flush_writer(agx_context(pctx), rsrc, "flush_resource");
   }
   rsrc->base.is_shared = true;

   /* Per-BO conflict tracking and shared-BO dma-buf fences already order any
    * subsequent batch touching rsrc; avoid bumping barrier_seqnum so disjoint
    * passes of the next frame can overlap this frame's present render. */
   struct agx_context *ctx = agx_context(pctx);
   agx_submit_pending(ctx);
   agx_reap_completed_batches(ctx);
}

/* Native G18 ZLS arrays use either 16-KiB pages (bit 0) or 128-byte
 * cachelines. The upper field stores units minus one. In particular, a
 * 128-byte layer is encoded as zero; it is not a missing array stride.
 * Witness: layered-zls native682, including sub-page Z32 and S8 arrays. */
static uint32_t
agx_zls_layer_stride(struct agx_device *dev, const struct ail_layout *layout,
                     bool single_layer)
{
   if (agx_chip_is_agx3d(dev->chip) && layout->policy == AIL_LAYOUT_POLICY_M5) {
      if (single_layer)
         return 0;

      uint64_t stride = layout->layer_stride_B;
      bool pages = util_is_aligned(stride, AIL_PAGESIZE);
      unsigned unit = pages ? AIL_PAGESIZE : AIL_CACHELINE;
      assert(stride && util_is_aligned(stride, unit));
      assert((stride / unit - 1) <= (UINT32_MAX >> 14));
      return ((stride / unit - 1) << 14) | pages;
   }

   assert((layout->depth_px == 1 ||
           util_is_aligned(layout->layer_stride_B, AIL_PAGESIZE)) &&
          "Page aligned Z/S layers");
   unsigned pages = layout->layer_stride_B / AIL_PAGESIZE;
   /* A sub-page single-layer depth/stencil buffer (such as a small Z16 or
    * Z32F texture) has pages == 0, so ((pages - 1) << 14) | 1 underflows to
    * 0xffffc001. The layer stride is unused for single-layer rendering, and
    * the AGX3/G18G kernel ZLS validation rejects 0xffffc001, so return 0
    * (matching Borealis). AGX2 keeps the existing underflowed word so G13/G14
    * command streams stay unchanged. */
   if (agx_chip_uses_indexed_sampler_path(dev->chip) && single_layer && pages == 0) {
      assert(layout->depth_px == 1);
      return 0;
   }
   return ((pages - 1) << 14) | 1;
}

static bool
agx_render_has_color_attachments(const struct pipe_framebuffer_state *fb,
                                 const struct agx_tilebuffer_layout *tib)
{
   if (tib->sample_size_B != 0)
      return true;

   for (unsigned i = 0; i < ARRAY_SIZE(tib->logical_format); ++i) {
      if (tib->logical_format[i] != PIPE_FORMAT_NONE)
         return true;
   }

   for (unsigned i = 0; i < fb->nr_cbufs; ++i) {
      if (fb->cbufs[i].texture)
         return true;
   }

   return false;
}

/* The depth and stencil planes that a batch loads, clears, draws or stores. */
static unsigned
agx_batch_used_zs(const struct agx_batch *batch)
{
   return (batch->load | batch->clear | batch->draw | batch->resolve) &
          PIPE_CLEAR_DEPTHSTENCIL;
}

static void
agx_apply_zls_depth_only(const struct agx_device *dev,
                         const struct agx_batch *batch,
                         const struct pipe_framebuffer_state *fb,
                         const struct agx_tilebuffer_layout *tib,
                         struct drm_asahi_cmd_render *c)
{
   /* Match Borealis hk_apply_zls_depth_only(): set ZLS_CONTROL bit 0 on
    * single-sample depth-only passes with no colour or stencil attachments
    * (tib=0B) and no graphics shader memory writes. */
   if (!agx_has_zls_depth_only(dev) ||
       tib->nr_samples != 1 || !c->depth.base || c->stencil.base ||
       batch->m5_shader_writes || agx_render_has_color_attachments(fb, tib))
      return;

   agx_unpack(NULL, &c->zls_ctrl, ZLS_CONTROL, zls);
   if (zls.z_load || zls.z_store) {
      zls.unknown_0 = true;
      agx_pack(&c->zls_ctrl, ZLS_CONTROL, cfg) {
         cfg = zls;
      }
   }
}

/* If the hardware splits a render and the first part processes the tiles
 * without geometry too, that part stores every attachment in each of them.
 * Whether the render still has everything after that.
 *
 * Depth and stencil have to be loaded or cleared. The planes that the batch
 * doesn't use are left out before this (agx_batch_used_zs()), but a blit over
 * all of depth drops its load too (agx_blit_elide_reload()). No tile is without
 * geometry then, so a clear of stencil in the same batch needs no flag.
 *
 * A color that is neither had undefined contents before the render, or the
 * first draw covers all of it. */
static bool
agx_empty_tiles_keep_attachments(const struct agx_device *dev,
                                 const struct agx_batch *batch,
                                 const struct agx_tilebuffer_layout *tib,
                                 const struct drm_asahi_cmd_render *c)
{
   const unsigned defined = batch->load | batch->clear;
   if ((c->depth.base && !(defined & PIPE_CLEAR_DEPTH)) ||
       (c->stencil.base && !(defined & PIPE_CLEAR_STENCIL)))
      return false;

   /* On some chips a tile without geometry can't load a wide multisample color
    * completely, and such a color stays in the tile here. */
   const bool loads_color = batch->load & ~batch->clear & PIPE_CLEAR_COLOR;
   return !loads_color || tib->nr_samples == 1 ||
          tib->sample_size_B <= AGX_G17P_MAX_UNCOVERED_TILE_BYTES_PER_SAMPLE ||
          !agx_chip_uncovered_tile_ms_reload_defect(
             dev->chip, dev->params.chip_id, tib->nr_samples);
}

static void
agx_cmdbuf(struct agx_device *dev, struct drm_asahi_cmd_render *c,
           struct agx_pool *pool, struct agx_batch *batch,
           struct pipe_framebuffer_state *framebuffer, uint64_t encoder_ptr,
           uint64_t scissor_ptr, uint64_t depth_bias_ptr,
           uint64_t visibility_result_ptr, struct asahi_bg_eot pipeline_clear,
           struct asahi_bg_eot pipeline_load,
           struct asahi_bg_eot pipeline_store,
           struct asahi_bg_eot pipeline_partial_store,
           bool clear_pipeline_textures, double clear_depth,
           unsigned clear_stencil, struct agx_tilebuffer_layout *tib)
{
   memset(c, 0, sizeof(*c));

   c->vdm_ctrl_stream_base = encoder_ptr;

   /* bit 0 specifies OpenGL clip behaviour. Since ARB_clip_control is
    * advertised, we don't set it and lower in the vertex shader.
    */
   c->ppp_ctrl = 0x202;

   c->width_px = framebuffer->width;
   c->height_px = framebuffer->height;

   c->isp_bgobjvals = 0x300;

   struct agx_resource *zres = NULL, *sres = NULL;
   struct pipe_surface *zsbuf = &framebuffer->zsbuf;

   c->layers = MAX2(util_framebuffer_get_num_layers(framebuffer), 1);

   if (framebuffer->zsbuf.texture) {
      agx_pack(&c->isp_zls_pixels, CR_ISP_ZLS_PIXELS, cfg) {
         cfg.x = c->width_px;
         cfg.y = c->height_px;
      }
   }

   if (zsbuf->texture) {
      struct agx_resource *zsres = agx_resource(zsbuf->texture);
      const struct util_format_description *desc =
         util_format_description(zsres->layout.format);

      assert(desc->format == PIPE_FORMAT_Z32_FLOAT ||
             desc->format == PIPE_FORMAT_Z16_UNORM ||
             desc->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT ||
             desc->format == PIPE_FORMAT_S8_UINT);

      if (util_format_has_depth(desc))
         zres = zsres;
      else
         sres = zsres;

      if (zsres->separate_stencil)
         sres = zsres->separate_stencil;

      /* If the hardware splits the render because the tiler heap is full, the
       * kernel stores every plane that has an address. A plane the batch
       * doesn't use isn't loaded either, so its contents would be lost. Leave
       * it out.
       */
      const unsigned used = agx_batch_used_zs(batch);
      if (!(used & PIPE_CLEAR_DEPTH))
         zres = NULL;
      if (!(used & PIPE_CLEAR_STENCIL))
         sres = NULL;

      unsigned level = zsbuf->level;
      unsigned first_layer = zsbuf->first_layer;

      /* The hardware steps through depth and stencil for every layer, past the
       * end of an attachment with fewer layers than the colours. GL renders to
       * as many layers as the smallest attachment has. */
      if (zres || sres)
         c->layers = MIN2(c->layers, agx_fb_zs_layers(framebuffer));
      const bool single_layer = c->layers == 1;

      if (zres) {
         c->depth.base = agx_map_texture_gpu(zres, first_layer) +
                         ail_get_level_offset_B(&zres->layout, level);

         c->depth.stride = agx_zls_layer_stride(dev, &zres->layout, single_layer);

         if (zres->layout.compressed) {
            c->depth.comp_base =
               agx_map_gpu(zres) + zres->layout.metadata_offset_B +
               (first_layer * zres->layout.compression_layer_stride_B) +
               zres->layout.level_offsets_compressed_B[level];

            /* Meta stride in cache lines */
            assert(util_is_aligned(zres->layout.compression_layer_stride_B,
                                   AIL_CACHELINE) &&
                   "Cacheline aligned Z meta layers");
            unsigned stride_lines =
               zres->layout.compression_layer_stride_B / AIL_CACHELINE;
            c->depth.comp_stride = (stride_lines - 1) << 14;
         }

         if (zres->base.b.format == PIPE_FORMAT_Z16_UNORM) {
            const float scale = 0xffff;
            c->isp_bgobjdepth =
               (uint16_t)(SATURATE(clear_depth) * scale + 0.5f);
         } else {
            c->isp_bgobjdepth = fui(clear_depth);
         }

         /* The bias of the draws counts on it, see agx_batch_depth_bias(). */
         if (agx_depth_bias_is_int(zres->layout.format))
            c->flags |= DRM_ASAHI_RENDER_DBIAS_IS_INT;
      }

      if (sres) {
         c->stencil.base = agx_map_texture_gpu(sres, first_layer) +
                           ail_get_level_offset_B(&sres->layout, level);

         c->stencil.stride = agx_zls_layer_stride(dev, &sres->layout, single_layer);

         if (sres->layout.compressed) {
            c->stencil.comp_base =
               agx_map_gpu(sres) + sres->layout.metadata_offset_B +
               (first_layer * sres->layout.compression_layer_stride_B) +
               sres->layout.level_offsets_compressed_B[level];

            /* Meta stride in cache lines */
            assert(util_is_aligned(sres->layout.compression_layer_stride_B,
                                   AIL_CACHELINE) &&
                   "Cacheline aligned S meta layers");
            unsigned stride_lines =
               sres->layout.compression_layer_stride_B / AIL_CACHELINE;
            c->stencil.comp_stride = (stride_lines - 1) << 14;
         }

         c->isp_bgobjvals |= clear_stencil;
      }
   }

   unsigned load = batch->load & ~batch->clear;

   struct agx_zls zls = {
      .z_store = batch->resolve & PIPE_CLEAR_DEPTH,
      .s_store = batch->resolve & PIPE_CLEAR_STENCIL,
      .z_load = load & PIPE_CLEAR_DEPTH,
      .s_load = load & PIPE_CLEAR_STENCIL,
   };

   agx_pack_zls_control((struct agx_zls_control_packed *)&c->zls_ctrl,
                        zres ? &zres->layout : NULL,
                        sres ? &sres->layout : NULL, &zls);
   agx_apply_zls_depth_only(dev, batch, framebuffer, tib, c);

   /* G17P treats an absent ZLS allocation as an inactive depth surface.  Its
    * native render command keeps the clear register at 1.0 in that state;
    * zero is only a real clear value when depth or stencil storage exists.
    * Honeykrisp submits M5 renders on the G17 runtime the same way
    * (hk_drm_g17p_depth_clear). */
   if ((agx_chip_uses_indexed_sampler_path(dev->chip) ||
        agx_m5_render_resources(dev)) && !zres &&
       !sres)
      c->isp_bgobjdepth = fui(1.0f);

   /* Neither AGX3 generation publishes the ISP's depth/stencil dimensions the
    * way AGX2 does, and the two do not agree with each other either, so take
    * the packing from the shared witness rather than the AGX2 struct. Every
    * AGX3 path (native AGX3 including G15/G16/G17P, HAL300 M5, and G18G)
    * shares agx_zls_pixels(), matching Honeykrisp. */
   if (agx_chip_agx3_path(dev->chip)) {
      c->isp_zls_pixels =
         agx_zls_pixels(dev->chip, c->width_px, c->height_px, c->depth.base,
                        c->depth.comp_base, c->stencil.base,
                        c->stencil.comp_base);
   }

   if ((dev->debug & AGX_DBG_NOCLUSTER) && !agx_chip_native_hal200(dev->chip))
      c->flags |= DRM_ASAHI_RENDER_NO_VERTEX_CLUSTERING;

   if (agx_chip_agx3bc_path(dev->chip) &&
       (dev->params.features & DRM_ASAHI_FEATURE_FEW_PRIMITIVES) &&
       !batch->prims_unknown && batch->known_prims <= 4)
      c->flags |= DRM_ASAHI_RENDER_FEW_PRIMITIVES;

   c->bg.rsrc_spec = (uint32_t)pipeline_clear.rsrc_spec;
   c->eot.rsrc_spec = (uint32_t)pipeline_store.rsrc_spec;
   c->partial_bg.rsrc_spec = (uint32_t)pipeline_load.rsrc_spec;
   c->partial_eot.rsrc_spec = (uint32_t)pipeline_partial_store.rsrc_spec;
   c->bg_rsrc_spec_hi = (uint32_t)(pipeline_clear.rsrc_spec >> 32);
   c->bg_eot_rsrc_spec_hi = (uint32_t)(pipeline_store.rsrc_spec >> 32);
   c->bg_partial_rsrc_spec_hi = (uint32_t)(pipeline_load.rsrc_spec >> 32);
   c->bg_eot_partial_rsrc_spec_hi =
      (uint32_t)(pipeline_partial_store.rsrc_spec >> 32);
   if (c->bg_rsrc_spec_hi || c->bg_eot_rsrc_spec_hi ||
       c->bg_partial_rsrc_spec_hi || c->bg_eot_partial_rsrc_spec_hi)
      c->flags |= DRM_ASAHI_RENDER_RSRC_SPEC_HI;

   /* XXX is this correct? */
   c->bg.usc = pipeline_clear.usc | (framebuffer->nr_cbufs >= 4 ? 8 : 4);
   c->eot.usc = pipeline_store.usc | 4;
   c->partial_bg.usc = pipeline_load.usc | 4;
   c->partial_eot.usc = pipeline_partial_store.usc | 4;

   agx_tilebuffer_set_drm_cmd(c, tib);

   /* The depth/stencil half of the render command is the part the M5 kernel
    * validates and the part no CTS failure can otherwise be read from. */
   if (dev->debug & AGX_DBG_FAULTTRACE) {
      fprintf(stderr,
              "M5_RENDER %ux%u cbufs=%u zs=%s zls=%#llx pixels=%#x "
              "clear=%#x depth=%#llx/%#llx stencil=%#llx/%#llx "
              "load=%#x clear_mask=%#x resolve=%#x\n",
              c->width_px, c->height_px, framebuffer->nr_cbufs,
              util_format_name(framebuffer->zsbuf.format),
              (unsigned long long)c->zls_ctrl, c->isp_zls_pixels,
              c->isp_bgobjdepth, (unsigned long long)c->depth.base,
              (unsigned long long)c->depth.comp_base,
              (unsigned long long)c->stencil.base,
              (unsigned long long)c->stencil.comp_base, batch->load,
              batch->clear, batch->resolve);
   }

   c->samples = tib->nr_samples;

   c->ppp_multisamplectl = batch->uniforms.ppp_multisamplectl;
   c->sample_size_B = tib->sample_size_B;

   float tan_60 = 1.732051f;
   c->isp_merge_upper_x = fui(tan_60 / framebuffer->width);
   c->isp_merge_upper_y = fui(tan_60 / framebuffer->height);

   c->isp_scissor_base = scissor_ptr;
   c->isp_dbias_base = depth_bias_ptr;
   c->isp_oclqry_base = visibility_result_ptr;

   if (batch->sampler_heap.bo &&
       !agx_stream_sampler_state(dev)) {
      c->sampler_heap = batch->sampler_heap.bo->va->addr;
      c->sampler_count = batch->sampler_heap.count;
   }

   /* If a tile is empty, we do not want to process it, as the redundant
    * roundtrip of memory-->tilebuffer-->memory wastes a tremendous amount of
    * memory bandwidth. Any draw marks a tile as non-empty, so we only need to
    * process empty tiles if the background+EOT programs have a side effect.
    * This is the case exactly when there is an attachment we are clearing (some
    * attachment A in clear and in resolve <==> non-empty intersection).
    *
    * This case matters a LOT for performance in workloads that split batches.
    */
   /* A direct resolve also writes a different image: loaded or cleared
    * samples in tiles without geometry must reach that destination even if
    * the multisample source attachment was subsequently invalidated. */
   if ((batch->clear & batch->resolve) || batch->agx2_late_resolve ||
       (agx_chip_native_agx3(dev->chip) && batch->key.resolve &&
        ((batch->load | batch->clear) & PIPE_CLEAR_COLOR0)))
      c->flags |= DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES;

   /* If the tiler heap runs out, the hardware renders in parts. All but the
    * last one store every attachment, and all but the first one load them. The
    * first part can skip tiles without geometry, whatever is set above. Then a
    * clear isn't in memory, and the next part finds older contents there:
    * depth, for example, that hides what it draws. This also goes for a clear
    * that the batch doesn't store. glInvalidateFramebuffer() and a buffer swap
    * drop the store of depth.
    *
    * With this flag the first part processes these tiles, but only if the
    * hardware does split the render. It doesn't reach a layer that is still
    * completely empty then, so a render with layers asks for both. */
   if (batch->clear &&
       (dev->params.features & DRM_ASAHI_FEATURE_SPLIT_EMPTY_TILES) &&
       agx_empty_tiles_keep_attachments(dev, batch, tib, c)) {
      assert(!batch->elided_load_mask && "restored by the clear");
      c->flags |= DRM_ASAHI_RENDER_SPLIT_EMPTY_TILES;
      if (c->layers > 1)
         c->flags |= DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES;
   }

   if (batch->vs_scratch) {
      c->flags |= DRM_ASAHI_RENDER_VERTEX_SCRATCH;
      c->vertex_helper.data = batch->ctx->scratch_vs.buf->va->addr;
      c->vertex_helper.cfg = batch->vs_preamble_scratch << 16;
      c->vertex_helper.binary = agx_helper_program(&batch->ctx->bg_eot);
   }
   if (batch->fs_scratch) {
      c->fragment_helper.data = batch->ctx->scratch_fs.buf->va->addr;
      c->fragment_helper.cfg = batch->fs_preamble_scratch << 16;
      c->fragment_helper.binary = agx_helper_program(&batch->ctx->bg_eot);
   }

   /* ASAHI_MESA_DEBUG=stats times every render (agx_batch_print_stats()). Once
    * a context uses PIPE_QUERY_TIMESTAMP, record frag_end on every render so a
    * glQueryCounter(GL_TIMESTAMP) issued after glFlush() can still fold the
    * flushed batch's GPU completion time. */
   const bool has_timestamps =
      __atomic_load_n(&batch->ctx->timestamps, __ATOMIC_ACQUIRE) != NULL;
   const bool stats = (dev->debug & AGX_DBG_STATS) && has_timestamps;
   if ((batch->timestamps.size > 0 && has_timestamps) || stats) {
      c->ts_vtx.start.handle = batch->ctx->timestamp_handle;
      c->ts_frag.end.handle = batch->ctx->timestamp_handle;
      c->ts_vtx.start.offset = agx_timestamp_offset(batch, vtx_start);
      c->ts_frag.end.offset = agx_timestamp_offset(batch, frag_end);
      batch->has_vdm_end_ts = true;
   } else if (p_atomic_read(&batch->ctx->uses_timestamp_queries) &&
              has_timestamps) {
      c->ts_frag.end.handle = batch->ctx->timestamp_handle;
      c->ts_frag.end.offset = agx_timestamp_offset(batch, frag_end);
      batch->has_vdm_end_ts = true;
   }
}

/*
 * context
 */
static void
agx_flush(struct pipe_context *pctx, struct pipe_fence_handle **fence,
          unsigned flags)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *screen = agx_screen(ctx->base.screen);

   agx_finish_late_resolve(ctx);

   agx_flush_all(ctx, "Gallium flush");

   /* Retire all already-completed batches and trim idle context buffers so
    * fence error statuses are observed promptly and finished frames return
    * encoders, pools, and referenced BOs to the BO cache on both async and
    * synchronous queues. */
   agx_reap_completed_batches(ctx);

   if ((flags & PIPE_FLUSH_END_OF_FRAME) &&
       unlikely(screen->dev.debug & AGX_DBG_PERF)) {
      perf_debug_ctx(ctx, "[Queue %u Frame %" PRIu64 "] draws=%" PRIu64
                          " vs_emits=%" PRIu64 " query_waits=%" PRIu64,
                     ctx->queue_id, ctx->perf.frame++, ctx->perf.draws,
                     ctx->perf.vs_emits, ctx->perf.query_waits);
      ctx->perf.draws = 0;
      ctx->perf.vs_emits = 0;
      ctx->perf.query_waits = 0;
   }

   if (!(flags & PIPE_FLUSH_DEFERRED) && ctx->flush_last_seqid) {
      /* Ensure other contexts in this screen serialize against the last
       * submission (and all prior submissions).
       */
      simple_mtx_lock(&screen->flush_seqid_lock);

      uint64_t val = p_atomic_read(&screen->flush_wait_seqid);
      uint64_t prev_gen = p_atomic_read(&screen->flush_pub_gen);
      uint64_t new_gen = prev_gen;
      bool published = false;

      if (ctx->flush_last_seqid != ctx->flush_my_seqid ||
          val < ctx->flush_last_seqid) {
         if (val < ctx->flush_last_seqid)
            p_atomic_set(&screen->flush_wait_seqid, ctx->flush_last_seqid);
         /* Advance flush_pub_gen even when flush_last_seqid <= val: a
          * context that reserved an older seqid and submitted late can
          * still chain its fence onto the timeline at val, so other
          * contexts must not treat an earlier retirement of val as
          * covering this publication.
          */
         new_gen = prev_gen + 1;
         p_atomic_set(&screen->flush_pub_gen, new_gen);
         published = true;
      }

      /* Note: it's possible for the max() logic above to be "wrong" due
       * to a race in agx_batch_submit causing out-of-order timeline point
       * updates, making the larger value not actually a later submission.
       * However, see the comment in agx_batch.c for why this doesn't matter
       * because this corner case is handled conservatively in the kernel.
       */

      simple_mtx_unlock(&screen->flush_seqid_lock);

      /* Optimization: Avoid serializing against our own queue by
       * recording the last seen foreign (seqid, pub_gen) when flushing,
       * and our own (flush_my_seqid, flush_my_gen). If we then try to
       * sync against our own (seqid, pub_gen) with no intervening foreign
       * publication, we'll instead sync against the last possible foreign
       * one. This is *not* just the `val` we got above, because another
       * context might flush with a seqid between `val` and
       * `flush_last_seqid` (which would not update `flush_wait_seqid` per
       * the logic above). This is somewhat conservative: it means that if
       * *any* foreign context flushes, then on next flush of this context
       * we will start waiting for *all* prior submits on *all* contexts
       * (even if unflushed) at that point, including any local submissions
       * prior to the latest one. That's probably fine, it creates a
       * one-time "wait for the second-previous batch" wait on this queue
       * but that still allows for at least the previous batch to pipeline
       * on the GPU and it's one-time until another foreign flush happens.
       * Phew.
       */
      if (published) {
         if (val &&
             (val != ctx->flush_my_seqid || prev_gen != ctx->flush_my_gen)) {
            ctx->flush_other_seqid = MAX2(val, ctx->flush_last_seqid - 1);
            ctx->flush_other_gen = prev_gen;
         }

         ctx->flush_my_seqid = ctx->flush_last_seqid;
         ctx->flush_my_gen = new_gen;
      }
   }

   /* At this point all pending work has been submitted. Since jobs are
    * started and completed sequentially from a UAPI perspective, and since
    * we submit all jobs with compute+render barriers on the prior job,
    * waiting on the last submitted job is sufficient to guarantee completion
    * of all GPU work thus far, so we can create a fence out of the latest
    * syncobj.
    *
    * See this page for more info on how the GPU/UAPI queueing works:
    * https://github.com/AsahiLinux/docs/wiki/SW:AGX-driver-notes#queues
    */

   if (fence) {
      if (flags & TC_FLUSH_ASYNC) {
         assert(*fence);
         agx_fence_populate(ctx, *fence);
      } else {
         struct pipe_fence_handle *f = agx_fence_create(ctx);
         pctx->screen->fence_reference(pctx->screen, fence, NULL);
         *fence = f;
      }
   }

   if (unlikely(screen->dev.debug & AGX_DBG_PERF)) {
      perf_debug_ctx(ctx, "Gallium flush: batches=%" PRIu64
                     " mixed=%" PRIu64 " submits=%" PRIu64
                     " submit_failures=%" PRIu64 "\n",
                     ctx->submit_perf.batches, ctx->submit_perf.mixed_batches,
                     ctx->submit_perf.submits, ctx->submit_perf.failures);
      memset(&ctx->submit_perf, 0, sizeof(ctx->submit_perf));
   }

   const int64_t now_ns = os_time_get_nano();
   if (ctx->upload_last_active_ns &&
       now_ns - ctx->upload_last_active_ns >= AGX_CONTEXT_UPLOAD_IDLE_NS)
      agx_context_trim_idle_upload(ctx, now_ns, AGX_CONTEXT_UPLOAD_IDLE_NS);
   ctx->upload_last_active_ns = now_ns;
}

bool
agx_context_trim_idle_upload(struct agx_context *ctx, int64_t now_ns,
                             int64_t idle_ns)
{
   if (ctx->submit_quarantined || p_atomic_read(&ctx->any_faults))
      return false;

   if (!BITSET_IS_EMPTY(ctx->batches.active) ||
       !BITSET_IS_EMPTY(ctx->batches.queued) ||
       !BITSET_IS_EMPTY(ctx->batches.submitted))
      return false;

   if (idle_ns > 0 && (now_ns < ctx->upload_last_active_ns ||
                       now_ns - ctx->upload_last_active_ns < idle_ns))
      return false;

   bool trimmed = false;
   if (ctx->stage_uniforms_cache) {
      free(ctx->stage_uniforms_cache);
      ctx->stage_uniforms_cache = NULL;
      trimmed = true;
   }
   if (ctx->base.stream_uploader) {
      u_upload_release(ctx->base.stream_uploader);
      trimmed = true;
   }
   return trimmed;
}

static void
agx_flush_compute(struct agx_context *ctx, struct agx_batch *batch,
                  struct drm_asahi_cmd_compute *cmdbuf)
{
   /* Finalize the encoder */
   struct agx_device *dev = agx_device(ctx->base.screen);
   if (agx_chip_native_agx3(dev->chip)) {
      uint8_t terminate[AGX3_CDM_STREAM_TERMINATE_SIZE];
      if (!agx3_cdm_stream_terminate_pack(dev->chip, terminate))
         UNREACHABLE("G17P CDM terminate must be grounded");
      memcpy(batch->cdm.current, terminate, sizeof(terminate));
      batch->cdm.current += sizeof(terminate);
   } else {
      agx_pack(batch->cdm.current, CDM_STREAM_TERMINATE, _)
         ;
   }

   agx_batch_add_bo(batch, batch->cdm.bo);

   if (batch->cs_scratch) {
      agx_batch_add_bo(batch, ctx->scratch_cs.buf);
      if (ctx->scratch_cs.blocks_bo)
         agx_batch_add_bo(batch, ctx->scratch_cs.blocks_bo);
   }

   *cmdbuf = (struct drm_asahi_cmd_compute){
      .cdm_ctrl_stream_base = batch->cdm.bo->va->addr,
      .cdm_ctrl_stream_end =
         batch->cdm.bo->va->addr +
         (batch->cdm.current - (uint8_t *)agx_bo_map(batch->cdm.bo)),
      .sampler_heap =
         batch->sampler_heap.bo ? batch->sampler_heap.bo->va->addr : 0,
      .sampler_count = batch->sampler_heap.count,
   };

   if (agx_stream_sampler_state(dev)) {
      cmdbuf->sampler_heap = 0;
      cmdbuf->sampler_count = 0;
   }

   if (batch->cs_scratch) {
      // The commented out lines *may* be related to subgroup-level preemption,
      // which we can't support without implementing threadgroup memory in the
      // helper. Disable them for now.

      // cmdbuf->iogpu_unk_40 = 0x1c;
      cmdbuf->helper.data = ctx->scratch_cs.buf->va->addr;
      cmdbuf->helper.cfg = batch->cs_preamble_scratch << 16;
      // cmdbuf->helper.cfg |= 0x40;
      cmdbuf->helper.binary = agx_helper_program(&batch->ctx->bg_eot);
   }

   const bool has_timestamps =
      __atomic_load_n(&ctx->timestamps, __ATOMIC_ACQUIRE) != NULL;
   const bool stats = (dev->debug & AGX_DBG_STATS) && has_timestamps;
   if ((batch->timestamps.size > 0 && has_timestamps) || stats) {
      cmdbuf->ts.start.handle = ctx->timestamp_handle;
      cmdbuf->ts.end.handle = ctx->timestamp_handle;
      cmdbuf->ts.start.offset = agx_timestamp_offset(batch, comp_start);
      /* Always write comp_end so GL_TIME_ELAPSED queries on compute-only
       * batches observe the real completion timestamp even without
       * AGX_DBG_STATS (agx_batch_submit/retire reads ts->comp_end). */
      cmdbuf->ts.end.offset = agx_timestamp_offset(batch, comp_end);
      batch->has_cdm_end_ts = true;
   } else if (p_atomic_read(&ctx->uses_timestamp_queries) && has_timestamps) {
      cmdbuf->ts.end.handle = ctx->timestamp_handle;
      cmdbuf->ts.end.offset = agx_timestamp_offset(batch, comp_end);
      batch->has_cdm_end_ts = true;
   }

   /* Declare query-free compute commands so drm/aurora can set
    * DRM_AURORA_COMPUTE_NO_QUERY_ACCESS / DRM_AURORA_KICK_NO_QUERY_ACCESS and
    * avoid stalling behind unrelated occlusion or query writes. Fail closed
    * whenever any query, timestamp, global buffer, or untracked access may
    * touch query memory. */
   if ((dev->params.features & DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS) &&
       !batch->query_access && !batch->barrier_untracked &&
       !batch->timestamps.size && !batch->has_cdm_end_ts &&
       !ctx->global_buffers.size)
      cmdbuf->flags |= DRM_ASAHI_COMPUTE_NO_QUERY_ACCESS;
}

static void
agx_flush_render(struct agx_context *ctx, struct agx_batch *batch,
                 struct drm_asahi_cmd_render *cmdbuf)
{
   struct agx_device *dev = agx_device(ctx->base.screen);

   if (batch->vs_scratch) {
      agx_batch_add_bo(batch, ctx->scratch_vs.buf);
      if (ctx->scratch_vs.blocks_bo)
         agx_batch_add_bo(batch, ctx->scratch_vs.blocks_bo);
   }
   if (batch->fs_scratch) {
      agx_batch_add_bo(batch, ctx->scratch_fs.buf);
      if (ctx->scratch_fs.blocks_bo)
         agx_batch_add_bo(batch, ctx->scratch_fs.blocks_bo);
   }

   assert(batch->initialized);

   /* Finalize the encoder */
   uint8_t stop[5 + 64] = {0x00, 0x00, 0x00, 0xc0, 0x00};
   memcpy(batch->vdm.current, stop, sizeof(stop));

   /* A colour whose load was elided isn't loaded in any tile, as only the tiles
    * in the scissor box are expected to be processed. That doesn't hold for a
    * render that uses a depth or stencil plane: if the tiler heap runs out, all
    * tiles can be stored half way (seen on M3 Pro and M5 Pro), and those outside
    * the box would lose their colour. Load it in that case. A plane that the
    * batch doesn't use isn't attached (see agx_cmdbuf()).
    */
   if (batch->elided_load_mask &&
       ((batch->clear & batch->resolve) || batch->key.resolve ||
        (batch->key.zsbuf.texture && agx_batch_used_zs(batch)))) {
      batch->load |= batch->elided_load_mask;
      batch->elided_load_mask = 0;
   }

   struct asahi_bg_eot pipeline_background =
      agx_build_bg_eot(batch, false, false);

   struct asahi_bg_eot pipeline_background_partial =
      agx_build_bg_eot(batch, false, true);

   /* A late resolve still stores and reloads the samples when the tiler heap
    * fills up, so its partial program always differs from the final one. */
   bool has_discarded_rt = batch->agx2_late_resolve;
   if (!agx_chip_hal300_path(dev->chip)) {
      for (unsigned rt = 0; rt < batch->key.nr_cbufs; ++rt) {
         const uint32_t rt_bit = PIPE_CLEAR_COLOR0 << rt;
         if (batch->key.cbufs[rt].texture &&
             !batch->tilebuffer_layout.spilled[rt] &&
             !(batch->resolve & rt_bit) &&
             ((batch->draw | batch->clear) & rt_bit) &&
             /* Without g17p_resolve_preserve the final program only writes
              * the resolve target. A partial render must also store the
              * samples, because the rest of the render reloads them. */
             !(rt == 0 && batch->key.resolve &&
               batch->g17p_resolve_preserve)) {
            has_discarded_rt = true;
            break;
         }
      }
   }

   struct asahi_bg_eot pipeline_store = agx_build_bg_eot(batch, true, false);
   struct asahi_bg_eot pipeline_partial_store =
      has_discarded_rt ? agx_build_bg_eot(batch, true, true) : pipeline_store;

   /* Record every distinct tile program the render submits. */
   if (agx_m5_render_resources(dev)) {
      const struct asahi_bg_eot *const tile_programs[] = {
         &pipeline_background, &pipeline_background_partial, &pipeline_store,
         &pipeline_partial_store,
      };
      agx_batch_set_m5_tile_program(batch, tile_programs,
                                    ARRAY_SIZE(tile_programs));
   }

   bool clear_pipeline_textures =
      agx_tilebuffer_spills(&batch->tilebuffer_layout);

   for (unsigned i = 0; i < batch->key.nr_cbufs; ++i) {
      const struct pipe_surface *surf = &batch->key.cbufs[i];

      clear_pipeline_textures |=
         surf->texture && !(batch->clear & (PIPE_CLEAR_COLOR0 << i));
   }

   /* Scissor and depth bias arrays are staged to dynamic arrays on the CPU. At
    * submit time, they're done growing and are uploaded to GPU memory attached
    * to the batch.
    *
    * A pass without draws has empty arrays. A zero-sized pool upload returns
    * the slab cursor, which is past the end of the slab when the slab is full,
    * and the kernel refuses a scissor base that is not mapped. Back an empty
    * scissor array with one zeroed record and leave an empty depth bias array
    * unset. The hardware reads neither without draws.
    */
   static const uint8_t empty_scissor[AGX_SCISSOR_LENGTH];
   uint64_t scissor =
      batch->scissor.size
         ? agx_pool_upload_aligned(&batch->pool, batch->scissor.data,
                                   batch->scissor.size, 64)
         : agx_pool_upload_aligned(&batch->pool, empty_scissor,
                                   sizeof(empty_scissor), 64);
   uint64_t zbias =
      batch->depth_bias.size
         ? agx_pool_upload_aligned(&batch->pool, batch->depth_bias.data,
                                   batch->depth_bias.size, 64)
         : 0;

   /* BO list for a given batch consists of:
    *  - BOs for the batch's pools
    *  - BOs for the encoder
    *  - BO for internal shaders
    *  - BOs added to the batch explicitly
    */
   agx_batch_add_bo(batch, batch->vdm.bo);

   agx_cmdbuf(
      dev, cmdbuf, &batch->pool, batch, &batch->key,
      batch->vdm.g17p_vdm_alias ? batch->vdm.g17p_vdm_alias
                                : batch->vdm.bo->va->addr,
      scissor, zbias, agx_get_occlusion_heap(batch), pipeline_background,
      pipeline_background_partial, pipeline_store, pipeline_partial_store,
      clear_pipeline_textures, batch->clear_depth, batch->clear_stencil,
      &batch->tilebuffer_layout);
}

static bool
agx_fast_clear_surface_eligible(const struct agx_batch *batch,
                                struct agx_resource *rsrc, unsigned level,
                                unsigned first_layer, unsigned last_layer,
                                enum pipe_format pack_fmt)
{
   const struct agx_device *dev = agx_device(batch->ctx->base.screen);

   if (!rsrc || rsrc->base.b.target == PIPE_BUFFER ||
       rsrc->base.b.target == PIPE_TEXTURE_3D ||
       !ail_is_level_logically_compressed(&rsrc->layout, level))
      return false;

   /* libagx_fast_clear targets GPU-tiled compressed layouts and packs
    * void-alpha channels (X8/X2) as zero via util_format_pack_rgba(). Keep
    * Interchange scanout and AGX3 shared compressed BOs on the VDM+PBE clear
    * path so display scanout gets PBE-encoded compression with opaque void
    * alpha. */
   if (rsrc->layout.tiling != AIL_TILING_GPU ||
       (agx_resource_is_shared(rsrc) &&
        !agx_gallium_shared_compression_supported(
           agx_chip_descriptor_generation(dev->chip))))
      return false;

   if (batch->key.width != u_minify(rsrc->base.b.width0, level) ||
       batch->key.height != u_minify(rsrc->base.b.height0, level))
      return false;

   if (first_layer > last_layer ||
       last_layer >= util_num_layers(&rsrc->base.b, level))
      return false;

   if (util_format_is_scaled(pack_fmt))
      return false;

   const unsigned blocksize_B = util_format_get_blocksize(pack_fmt);
   if (!util_is_power_of_two_nonzero(blocksize_B) || blocksize_B > 16 ||
       blocksize_B != util_format_get_blocksize(rsrc->layout.format))
      return false;

   if ((rsrc->layout.layer_stride_B % 16) != 0 ||
       (rsrc->layout.compression_layer_stride_B % 16) != 0 ||
       !util_is_power_of_two_nonzero(rsrc->layout.sample_count_sa) ||
       rsrc->layout.sample_count_sa > 4 ||
       !ail_metadata_tile(&rsrc->layout).height_el)
      return false;

   const enum libagx_program prog =
      LIBAGX_FAST_CLEAR(util_logbase2(blocksize_B),
                        util_logbase2(rsrc->layout.sample_count_sa));
   if (!agx_precomp_launchable(batch->ctx, prog))
      return false;

   return ail_metadata_width_tl(&rsrc->layout, level) > 0 &&
          ail_metadata_height_tl(&rsrc->layout, level) > 0;
}

static void
agx_emit_fast_clear_surface(struct agx_batch *batch, struct agx_resource *rsrc,
                            unsigned level, unsigned first_layer,
                            unsigned last_layer, enum pipe_format pack_fmt,
                            const void *clear_src)
{
   struct ail_layout *layout = &rsrc->layout;
   uint32_t c[4] = {0};
   util_format_pack_rgba(pack_fmt, c, clear_src, 1);

   const unsigned blocksize_B = util_format_get_blocksize(pack_fmt);
   uint8_t *bytes = (uint8_t *)c;
   for (unsigned i = blocksize_B; i < 16; ++i)
      bytes[i] = bytes[i % blocksize_B];

   const uint64_t base_addr = agx_map_gpu(rsrc);
   const uint64_t address =
      base_addr + ail_get_layer_level_B(layout, first_layer, level);
   const uint32_t layer_stride_uint4 = layout->layer_stride_B / 16;
   const uint32_t meta_layer_stride_tl =
      layout->compression_layer_stride_B / 8;
   const uint64_t meta_addr =
      base_addr + layout->metadata_offset_B +
      (first_layer * layout->compression_layer_stride_B) +
      layout->level_offsets_compressed_B[level];

   const uint32_t word = (uint32_t)ail_tile_mode_solid(pack_fmt);
   const struct agx_grid grid =
      agx_3d(ail_metadata_width_tl(layout, level),
             ail_metadata_height_tl(layout, level),
             last_layer - first_layer + 1);
   const struct ail_tile tilesize = layout->tilesize_el[level];

   libagx_fast_clear(batch, grid, AGX_BARRIER_ALL, meta_addr, address,
                     grid.count[0], grid.count[1], tilesize.width_el,
                     tilesize.height_el, meta_layer_stride_tl,
                     layer_stride_uint4,
                     util_logbase2(ail_metadata_tile(layout).height_el),
                     util_logbase2(blocksize_B),
                     util_logbase2(layout->sample_count_sa), c[0], c[1], c[2],
                     c[3], word, 0, 0);
   p_atomic_set(&rsrc->last_shared_decompress_seq, 0);
}

/* Convert a full-extent compressed clear-only render batch into a
 * metadata-only libagx_fast_clear() compute dispatch, avoiding a full 3D
 * VDM+ISP+PBE render pass. Gated on surface layout and
 * agx_precomp_launchable() rather than chip generation so any kernel that
 * agx_launch_precomp() would refuse falls back cleanly to VDM. */
bool
agx_try_fast_clear_batch(struct agx_context *ctx, struct agx_batch *batch)
{
   struct agx_device *dev = agx_device(ctx->base.screen);

   /* agx_batch_init_state() sets batch->load for any previously valid colour
    * target before agx_clear() records batch->clear. When there are no draws
    * and batch->resolve == batch->clear, every stored attachment is fully
    * overwritten by its clear, matching agx_flush_render()'s
    * `batch->load & ~batch->clear`. */
   if (batch->cdm.bo || !batch->vdm.bo || !batch->initialized ||
       batch->draws || batch->draw || batch->known_prims ||
       batch->prims_unknown || !batch->clear ||
       batch->resolve != batch->clear ||
       batch->key.resolve || batch->feedback || batch->native_rejected)
      return false;

   const uint32_t supported_mask =
      PIPE_CLEAR_COLOR | PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL;
   if (batch->clear & ~supported_mask)
      return false;

   for (unsigned rt = 0; rt < PIPE_MAX_COLOR_BUFS; ++rt) {
      if (!(batch->clear & (PIPE_CLEAR_COLOR0 << rt)))
         continue;

      const struct pipe_surface *surf = &batch->key.cbufs[rt];
      if (!surf->texture)
         return false;

      struct agx_resource *rsrc = agx_resource(surf->texture);
      if (util_format_linear(surf->format) !=
             util_format_linear(rsrc->layout.format) ||
          !agx_fast_clear_surface_eligible(batch, rsrc, surf->level,
                                           surf->first_layer, surf->last_layer,
                                           surf->format))
         return false;
   }

   if (batch->clear & PIPE_CLEAR_DEPTH) {
      const struct pipe_surface *surf = &batch->key.zsbuf;
      if (!surf->texture)
         return false;

      struct agx_resource *zres = agx_resource(surf->texture);
      enum pipe_format zfmt = PIPE_FORMAT_NONE;
      if (zres->layout.format == PIPE_FORMAT_Z32_FLOAT)
         zfmt = PIPE_FORMAT_R32_FLOAT;
      else if (zres->layout.format == PIPE_FORMAT_Z16_UNORM)
         zfmt = PIPE_FORMAT_R16_UNORM;
      else
         return false;

      if (!agx_fast_clear_surface_eligible(batch, zres, surf->level,
                                           surf->first_layer, surf->last_layer,
                                           zfmt))
         return false;
   }

   /* On G17P stencil is never compressed, so a batch that includes a stencil
    * clear falls back to VDM. On AGX2 (M1/M2), S8_UINT (including separate
    * stencil on Z32F_S8) can be compressed and packs as R8_UINT, matching
    * hk_clear_image(). */
   if (batch->clear & PIPE_CLEAR_STENCIL) {
      const struct pipe_surface *surf = &batch->key.zsbuf;
      if (!surf->texture)
         return false;

      struct agx_resource *zres = agx_resource(surf->texture);
      struct agx_resource *sres =
         zres->separate_stencil ? zres->separate_stencil : zres;
      if (sres->layout.format != PIPE_FORMAT_S8_UINT ||
          !agx_fast_clear_surface_eligible(batch, sres, surf->level,
                                           surf->first_layer, surf->last_layer,
                                           PIPE_FORMAT_R8_UINT))
         return false;
   }

   batch->cdm = agx_encoder_allocate(batch, dev);

   for (unsigned rt = 0; rt < PIPE_MAX_COLOR_BUFS; ++rt) {
      if (!(batch->clear & (PIPE_CLEAR_COLOR0 << rt)))
         continue;

      const struct pipe_surface *surf = &batch->key.cbufs[rt];
      agx_emit_fast_clear_surface(batch, agx_resource(surf->texture),
                                  surf->level, surf->first_layer,
                                  surf->last_layer, surf->format,
                                  &batch->clear_color[rt]);
   }

   if (batch->clear & PIPE_CLEAR_DEPTH) {
      const struct pipe_surface *surf = &batch->key.zsbuf;
      struct agx_resource *zres = agx_resource(surf->texture);
      const enum pipe_format zfmt =
         zres->layout.format == PIPE_FORMAT_Z32_FLOAT ? PIPE_FORMAT_R32_FLOAT
                                                      : PIPE_FORMAT_R16_UNORM;
      const float depth_f[4] = {(float)batch->clear_depth, 0.0f, 0.0f, 0.0f};
      agx_emit_fast_clear_surface(batch, zres, surf->level, surf->first_layer,
                                  surf->last_layer, zfmt, depth_f);
   }

   if (batch->clear & PIPE_CLEAR_STENCIL) {
      const struct pipe_surface *surf = &batch->key.zsbuf;
      struct agx_resource *zres = agx_resource(surf->texture);
      struct agx_resource *sres =
         zres->separate_stencil ? zres->separate_stencil : zres;
      const uint32_t stencil_u[4] = {batch->clear_stencil & 0xff, 0, 0, 0};
      agx_emit_fast_clear_surface(batch, sres, surf->level, surf->first_layer,
                                  surf->last_layer, PIPE_FORMAT_R8_UINT,
                                  stencil_u);
   }

   agx_encoder_cleanup(dev, &batch->vdm);
   memset(&batch->vdm, 0, sizeof(batch->vdm));
   return true;
}

void
agx_flush_batch(struct agx_context *ctx, struct agx_batch *batch)
{
   assert(agx_batch_is_active(batch));
   assert(!agx_batch_is_submitted(batch));

   struct drm_asahi_cmd_render render;
   struct drm_asahi_cmd_compute compute;
   bool has_vdm = false, has_cdm = false;

   /* After a GPU recovery failed this context's VM, every submission fails
    * and the reset is already reported through robustness. Drop the batch
    * instead of encoding it: a batch begun after the loss can be half built
    * (Zen reached agx_build_bg_eot with a 0-sample, 0 px tile layout, which
    * the native descriptor check aborts on). Retire it as a failed submit,
    * so the BOs it writes are released from the writer table.
    */
   if (unlikely(p_atomic_read(&ctx->any_faults))) {
      agx_batch_retire_faulted(ctx, batch);
      return;
   }

   agx_try_fast_clear_batch(ctx, batch);
   agx_m5_flush_tess(batch);

   if (unlikely(agx_batch_alloc_failed(batch))) {
      agx_batch_drop_alloc_failed(ctx, batch);
      return;
   }

   if (batch->cdm.bo) {
      agx_flush_compute(ctx, batch, &compute);
      has_cdm = true;
   }

   if (batch->vdm.bo && (batch->clear || batch->initialized)) {
      agx_flush_render(ctx, batch, &render);
      has_vdm = true;
   }

   if (!has_cdm && !has_vdm) {
      agx_batch_reset(ctx, batch);
      return;
   }

   agx_batch_queue_or_submit(ctx, batch, has_cdm ? &compute : NULL,
                             has_vdm ? &render : NULL);
}

static void
agx_destroy_context(struct pipe_context *pctx)
{
   struct agx_device *dev = agx_device(pctx->screen);
   struct agx_context *ctx = agx_context(pctx);
   struct agx_screen *screen = agx_screen(pctx->screen);

   agx_finish_late_resolve(ctx);

   p_atomic_inc(&screen->context_seq);
   p_atomic_dec(&pctx->screen->num_contexts);

   /* Batch state needs to be freed on completion, and we don't want to yank
    * buffers out from in-progress GPU jobs to avoid faults, so just wait until
    * everything in progress is actually done on context destroy. This will
    * ensure everything is cleaned up properly.
    */
   agx_sync_all(ctx, "destroy context");
   agx_xfb_cpu_destroy(ctx);
   agx_swtnl_destroy(ctx);
   agx_destroy_oq_heap_ctx(ctx);

   for (unsigned i = 0; i < LIBAGX_NUM_PROGRAMS; ++i)
      agx_g17p_compute_templates_free(&ctx->g17p_precomp_templates[i]);

   free(ctx->stage_uniforms_cache);
   ctx->stage_uniforms_cache = NULL;
   for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i) {
      free(ctx->batches.slots[i].stage_uniforms);
      ctx->batches.slots[i].stage_uniforms = NULL;
   }

   if (ctx->submit_quarantined) {
      slab_destroy_child(&ctx->transfer_pool);
      slab_destroy_child(&ctx->transfer_pool_unsync);
      simple_mtx_destroy(&ctx->oq_lock);
      simple_mtx_destroy(&ctx->xfb_cpu_lock);
      simple_mtx_destroy(&ctx->query_lock);
      return;
   }

   if (pctx->stream_uploader)
      u_upload_destroy(pctx->stream_uploader);

   if (ctx->clear_ds_rast) {
      if (ctx->rast == ctx->clear_ds_rast)
         pctx->bind_rasterizer_state(pctx, NULL);
      pctx->delete_rasterizer_state(pctx, ctx->clear_ds_rast);
   }

   if (ctx->blitter)
      util_blitter_destroy(ctx->blitter);

   util_unreference_framebuffer_state(&ctx->framebuffer);
   util_unreference_framebuffer_state(&ctx->zs_merge_real);

   agx_bg_eot_cleanup(&ctx->bg_eot);
   agx_destroy_meta_shaders(ctx);

   /* Lock around the syncobj destruction, to avoid racing
    * command submission in another context.
    **/
   u_rwlock_wrlock(&screen->destroy_lock);

   drmSyncobjDestroy(dev->fd, ctx->in_sync_obj);
   drmSyncobjDestroy(dev->fd, ctx->dummy_syncobj);
   if (ctx->last_submit_fence)
      drmSyncobjDestroy(dev->fd, ctx->last_submit_fence);
   if (ctx->in_sync_fd != -1)
      close(ctx->in_sync_fd);

   for (unsigned i = 0; i < AGX_MAX_BATCHES; ++i) {
      if (ctx->batches.slots[i].syncobj)
         drmSyncobjDestroy(dev->fd, ctx->batches.slots[i].syncobj);
   }

   if (ctx->timestamps) {
      dev->ops.bo_unbind_object(dev, ctx->timestamp_handle);
      agx_bo_unreference(dev, ctx->timestamps);
   }

   u_rwlock_wrunlock(&screen->destroy_lock);

   assert(ctx->heap_batch_refs == 0);
   pipe_resource_reference(&ctx->heap, NULL);

   agx_scratch_fini(&ctx->scratch_vs);
   agx_scratch_fini(&ctx->scratch_fs);
   agx_scratch_fini(&ctx->scratch_cs);

   if (ctx->queue_id != UINT32_MAX)
      agx_destroy_command_queue(dev, ctx->queue_id);
   for (unsigned i = 1; i < ARRAY_SIZE(ctx->sib.id); ++i) {
      if (ctx->sib.id[i] != UINT32_MAX)
         agx_destroy_command_queue(dev, ctx->sib.id[i]);
   }
   if (ctx->sib.anchor)
      drmSyncobjDestroy(dev->fd, ctx->sib.anchor);

   slab_destroy_child(&ctx->transfer_pool);
   slab_destroy_child(&ctx->transfer_pool_unsync);
   simple_mtx_destroy(&ctx->oq_lock);
   simple_mtx_destroy(&ctx->xfb_cpu_lock);
   simple_mtx_destroy(&ctx->query_lock);

   ralloc_free(ctx);
}

bool
agx_is_pipe_context(const struct pipe_context *pctx)
{
   return pctx && pctx->destroy == agx_destroy_context;
}

/* Whether @batch drew the source of a late resolve, recorded or decided. Any
 * further draw first submits it, or starts another batch. */
static bool
agx_batch_in_late_resolve(const struct agx_context *ctx,
                          const struct agx_batch *batch)
{
   return batch->agx2_late_resolve ||
          (ctx->late_resolve.src.resource && batch->key.nr_cbufs == 1 &&
           batch->key.cbufs[0].texture == ctx->late_resolve.src.resource);
}

static void
agx_invalidate_resource(struct pipe_context *pctx,
                        struct pipe_resource *resource)
{
   struct agx_context *ctx = agx_context(pctx);
   struct agx_resource *rsrc = agx_resource(resource);

   agx_late_resolve_invalidate(ctx, resource);

   /* Handle the glInvalidateFramebuffer case, including batches whose
    * ctx->batch pointer was cleared after attaching a direct MSAA resolve.
    * Targeting the resource's active writer batch (not only ctx->batch) is
    * safe because contents are undefined after invalidate, so any pending
    * writer may drop its store. */
   struct agx_batch *batch =
      rsrc->bo ? agx_writer_get(ctx, rsrc->bo->handle) : NULL;
   if (!batch || !agx_batch_is_active(batch) || !batch->initialized)
      batch = ctx->batch;

   /* A late resolve keeps its depth store: there is only one ZLS control for
    * the final and the partial renders, and a partial render may have to reload
    * the depth. */
   if (batch && batch->key.zsbuf.texture == resource &&
       !agx_batch_in_late_resolve(ctx, batch)) {
      batch->resolve &= ~PIPE_CLEAR_DEPTHSTENCIL;
      ctx->dirty |= AGX_DIRTY_ZS;
   }

   for (unsigned i = 0; batch && i < batch->key.nr_cbufs; ++i) {
      const struct pipe_surface *surf = &batch->key.cbufs[i];

      if (surf->texture == resource) {
         batch->resolve &= ~(PIPE_CLEAR_COLOR0 << i);
         ctx->dirty |= AGX_DIRTY_BLEND;

         /* Only blit-attached resolves detach ctx->batch so no later draw can
          * enter the batch. A DRI MSAA visual carries key.resolve on an active
          * ctx->batch and can keep taking draws after glInvalidateFramebuffer,
          * so it must keep g17p_resolve_preserve set. */
         if (i == 0 && batch->key.resolve && batch->g17p_resolve_blit_attached)
            batch->g17p_resolve_preserve = false;
      }
   }

   if (resource->target == PIPE_BUFFER)
      return;

   /* Drop valid-level tracking when no active batch is already writing the
    * resource, so the next render pass (for example a full-surface PBO upload)
    * can skip loading overwritten contents into the tilebuffer.
    *
    * When an active initialized batch is already writing the resource, a
    * subsequent draw in that same batch will not re-run agx_batch_init_state()
    * to re-mark data_valid; marking AGX_DIRTY_BLEND/ZS above ensures a later
    * draw in the same batch still re-enables end-of-tile store.
    *
    * A batch with a late resolve takes no more draws, so the next pass must
    * not load what was invalidated here. The samples are not even stored.
    */
   if (rsrc->bo) {
      struct agx_batch *writer = agx_writer_get(ctx, rsrc->bo->handle);
      if (!writer || !agx_batch_is_active(writer) ||
          agx_batch_in_late_resolve(ctx, writer)) {
         BITSET_OR(rsrc->invalidated_levels, rsrc->invalidated_levels,
                   rsrc->data_valid);
         BITSET_ZERO(rsrc->data_valid);
      }
   }

   if (rsrc->separate_stencil && rsrc->separate_stencil->bo) {
      struct agx_batch *swriter =
         agx_writer_get(ctx, rsrc->separate_stencil->bo->handle);
      if (!swriter || !agx_batch_is_active(swriter)) {
         BITSET_OR(rsrc->separate_stencil->invalidated_levels,
                   rsrc->separate_stencil->invalidated_levels,
                   rsrc->separate_stencil->data_valid);
         BITSET_ZERO(rsrc->separate_stencil->data_valid);
      }
   }
}

static enum pipe_reset_status
asahi_get_device_reset_status(struct pipe_context *pipe)
{
   struct agx_context *ctx = agx_context(pipe);

   if (p_atomic_read(&ctx->any_faults) ||
       agx_device_vm_failed(agx_device(pipe->screen)))
      return PIPE_GUILTY_CONTEXT_RESET;

   return (enum pipe_reset_status)p_atomic_read(&ctx->reset_status);
}

static void
asahi_set_device_reset_callback(struct pipe_context *pipe,
                                const struct pipe_device_reset_callback *cb)
{
   struct agx_context *ctx = agx_context(pipe);

   if (cb)
      ctx->reset = *cb;
   else
      memset(&ctx->reset, 0, sizeof(ctx->reset));
}

static void
asahi_clear_buffer(struct pipe_context *pipe, struct pipe_resource *resource,
                   unsigned offset, unsigned size, const void *clear_value,
                   int clear_value_size)
{
   assert(clear_value_size > 0);
   if (size == 0)
      return;
   struct agx_context *ctx = agx_context(pipe);
   struct agx_resource *rsrc = agx_resource(resource);
   agx_finish_late_resolve(ctx);
   if (clear_value_size <= 16 && util_is_power_of_two_nonzero(clear_value_size) &&
       rsrc->bo && rsrc->bo->va) {
      union pipe_color_union color;
      const uint64_t dst_addr = agx_map_gpu(rsrc) + offset;
      bool aligned_16 = util_is_aligned(dst_addr, 16) && util_is_aligned(size, 16);
      bool aligned_4 = util_is_aligned(dst_addr, 4) && util_is_aligned(size, 4);

      /* Splat out to 128-bit */
      uint8_t *bytes = (uint8_t *)color.ui;
      memcpy(bytes, clear_value, clear_value_size);
      for (unsigned i = clear_value_size; i < 16; ++i) {
         bytes[i] = bytes[i % clear_value_size];
      }

      /* Launch the precompiled fill kernels when supported on this chip;
       * otherwise fall back to u_default_clear_buffer(). */
      if (aligned_16 && agx_precomp_launchable(ctx, LIBAGX_FILL_UINT4)) {
         struct agx_batch *batch = agx_get_compute_batch_with_cdm_space(ctx, 1);
         if (unlikely(!batch))
            return;
         agx_batch_writes_range(batch, rsrc, offset, size);
         const uint32_t count_uint4 = size / 16;
         libagx_fill_uint4(batch,
                           agx_2d(agx_fill_uint4_threads_x(count_uint4), 1),
                           AGX_BARRIER_ALL, dst_addr, 16, count_uint4,
                           color.ui[0], color.ui[1], color.ui[2], color.ui[3]);
         return;
      } else if (aligned_4 && clear_value_size <= 4 &&
                 agx_precomp_launchable(ctx, LIBAGX_FILL)) {
         struct agx_batch *batch = agx_get_compute_batch_with_cdm_space(ctx, 1);
         if (unlikely(!batch))
            return;
         agx_batch_writes_range(batch, rsrc, offset, size);
         libagx_fill(batch, agx_1d(size / 4), AGX_BARRIER_ALL, dst_addr,
                     color.ui[0]);
         return;
      }
   }

   u_default_clear_buffer(pipe, resource, offset, size, clear_value,
                          clear_value_size);
}

static void
agx_set_debug_callback(struct pipe_context *pctx,
                       const struct util_debug_callback *cb)
{
   struct agx_screen *screen = agx_screen(pctx->screen);

   if (util_queue_is_initialized(&screen->shader_compiler_queue))
      util_queue_finish(&screen->shader_compiler_queue);

   u_default_set_debug_callback(pctx, cb);
}

bool
agx_ensure_timestamps(struct agx_context *ctx)
{
   if (likely(__atomic_load_n(&ctx->timestamps, __ATOMIC_ACQUIRE)))
      return true;

   struct pipe_screen *screen = ctx->base.screen;
   struct agx_device *dev = agx_device(screen);
   if (!screen->caps.query_timestamp && !screen->caps.query_time_elapsed)
      return false;

   simple_mtx_lock(&ctx->query_lock);
   if (__atomic_load_n(&ctx->timestamps, __ATOMIC_RELAXED)) {
      simple_mtx_unlock(&ctx->query_lock);
      return true;
   }

   size_t timestamps_size = sizeof(struct agx_timestamps) * AGX_MAX_BATCHES;
   /* The kernel requires that timestamp buffers are SHARED. */
   struct agx_bo *bo =
      agx_bo_create(dev, timestamps_size, 0,
                    AGX_BO_WRITEBACK | AGX_BO_SHARED, "Timestamp buffer");
   uint32_t handle = 0;
   if (!bo || agx_bind_timestamps(dev, bo, &handle)) {
      agx_bo_unreference(dev, bo);
      simple_mtx_unlock(&ctx->query_lock);
      return false;
   }

   /* Zero every slot before publishing so already-initialized batches cannot
    * observe recycled BO contents. */
   struct agx_timestamps *map = agx_bo_map(bo);
   if (map)
      memset(map, 0, timestamps_size);

   ctx->timestamp_handle = handle;
   __atomic_store_n(&ctx->timestamps, bo, __ATOMIC_RELEASE);
   simple_mtx_unlock(&ctx->query_lock);
   return true;
}

static struct pipe_context *
agx_create_context(struct pipe_screen *screen, void *priv, unsigned flags)
{
   struct agx_context *ctx = rzalloc(NULL, struct agx_context);
   int ret;

   if (!ctx)
      return NULL;

   struct pipe_context *pctx = &ctx->base;

   pctx->screen = screen;
   pctx->priv = priv;

   util_dynarray_init(&ctx->writer, ctx);
   util_dynarray_init(&ctx->global_buffers, ctx);
   util_dynarray_init(&ctx->pending.batches, ctx);

   /* PIPE_RESOURCE_FLAG_DRV_PRIV marks upload memory: each range is written
    * by whoever allocates it, before it is used, and never again. That lets
    * agx_fs_inline_uniforms compile in values from a constant buffer bound
    * there. u_threaded_context's uploaders are clones and keep the flag.
    */
   pctx->stream_uploader = u_upload_create(
      pctx, 1024 * 1024,
      PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER |
         PIPE_BIND_CONSTANT_BUFFER,
      PIPE_USAGE_STREAM, PIPE_RESOURCE_FLAG_DRV_PRIV);
   if (!pctx->stream_uploader) {
      ralloc_free(ctx);
      return NULL;
   }
   u_upload_set_initial_size(pctx->stream_uploader,
                             AGX_STREAM_UPLOAD_INITIAL_SIZE_B);
   pctx->const_uploader = pctx->stream_uploader;
   ctx->upload_last_active_ns = os_time_get_nano();

   struct agx_device *dev = agx_device(screen);
   enum drm_asahi_priority priority = DRM_ASAHI_PRIORITY_MEDIUM;

   if (flags & PIPE_CONTEXT_LOW_PRIORITY)
      priority = DRM_ASAHI_PRIORITY_LOW;
   else if (flags & (PIPE_CONTEXT_HIGH_PRIORITY | PIPE_CONTEXT_REALTIME_PRIORITY))
      priority = DRM_ASAHI_PRIORITY_HIGH;

   /* Kernel queues come from a device-wide pool shared by every client, and
    * many contexts never submit (share-group roots, probes). Create the
    * queue at the first submission (agx_batch_submit), as Borealis does.
    * HIGH needs backend support and CAP_SYS_NICE or DRM master, which only
    * creating a queue tells; settle it now so the reported priority is the
    * one the context gets, falling back to MEDIUM. The debug shared queue
    * keeps its creator's priority, so it is created here too.
    */
   ctx->queue_id = UINT32_MAX;
   if (priority == DRM_ASAHI_PRIORITY_HIGH ||
       (agx_device(screen)->debug & AGX_DBG_1QUEUE)) {
      ctx->queue_id = agx_create_async_command_queue(
         agx_device(screen), priority, &ctx->async_submit);
      if (ctx->queue_id == UINT32_MAX && priority == DRM_ASAHI_PRIORITY_HIGH) {
         priority = DRM_ASAHI_PRIORITY_MEDIUM;
         ctx->queue_id = agx_create_async_command_queue(
            agx_device(screen), priority, &ctx->async_submit);
      }
      if (ctx->queue_id == UINT32_MAX) {
         if (ctx->timestamps) {
            dev->ops.bo_unbind_object(dev, ctx->timestamp_handle);
            agx_bo_unreference(dev, ctx->timestamps);
         }
         u_upload_destroy(pctx->stream_uploader);
         ralloc_free(ctx);
         return NULL;
      }
   }
   if (agx_device(screen)->debug & AGX_DBG_1QUEUE)
      priority = agx_device(screen)->queue_priority;

   pctx->context_priority = priority == DRM_ASAHI_PRIORITY_LOW
                               ? PIPE_CONTEXT_PRIORITY_LOW
                               : priority == DRM_ASAHI_PRIORITY_HIGH
                                    ? PIPE_CONTEXT_PRIORITY_HIGH
                                    : PIPE_CONTEXT_PRIORITY_MEDIUM;
   ctx->virt_ring_idx = priority + 1;

   /* Sibling kernel queues are created on first use (agx_batch.c). Without
    * the private cumulative anchor that keeps completion ordered across
    * them, the context keeps to its own queue. Sibling 0 is the context's
    * own queue: UINT32_MAX until the first submission creates it, unless
    * created above. */
   ctx->sib.id[0] = ctx->queue_id;
   for (unsigned i = 1; i < ARRAY_SIZE(ctx->sib.id); ++i)
      ctx->sib.id[i] = UINT32_MAX;
   ctx->sib.count = 1;
   ctx->sib.priority = priority;
   const bool siblings = agx_sibling_compute_supported(agx_device(screen));
   if (siblings ||
       agx_kernel_compute_overlap_supported(agx_device(screen))) {
      uint64_t first_point = 1;
      if (!drmSyncobjCreate(agx_device(screen)->fd, 0, &ctx->sib.anchor) &&
          !drmSyncobjTimelineSignal(agx_device(screen)->fd, &ctx->sib.anchor,
                                    &first_point, 1)) {
         ctx->sib.anchor_point = ctx->sib.anchor_signalled = first_point;
         ctx->sib.count = siblings ? AGX_SIBLING_COMPUTE_QUEUES : 1;
      } else if (ctx->sib.anchor) {
         drmSyncobjDestroy(agx_device(screen)->fd, ctx->sib.anchor);
         ctx->sib.anchor = 0;
      }
   }

   slab_create_child(&ctx->transfer_pool, &agx_screen(screen)->transfer_pool);
   slab_create_child(&ctx->transfer_pool_unsync,
                     &agx_screen(screen)->transfer_pool);
   simple_mtx_init(&ctx->oq_lock, mtx_plain);
   simple_mtx_init(&ctx->xfb_cpu_lock, mtx_plain);
   simple_mtx_init(&ctx->query_lock, mtx_plain);

   /* Lazily allocate ctx->timestamps on first timer query; only allocate
    * eagerly when AGX_DBG_STATS profiles every batch. */
   if ((dev->debug & AGX_DBG_STATS) &&
       (screen->caps.query_timestamp || screen->caps.query_time_elapsed) &&
       !agx_ensure_timestamps(ctx)) {
      if (ctx->sib.anchor)
         drmSyncobjDestroy(dev->fd, ctx->sib.anchor);
      if (ctx->queue_id != UINT32_MAX)
         agx_destroy_command_queue(dev, ctx->queue_id);
      slab_destroy_child(&ctx->transfer_pool);
      slab_destroy_child(&ctx->transfer_pool_unsync);
      simple_mtx_destroy(&ctx->oq_lock);
      simple_mtx_destroy(&ctx->xfb_cpu_lock);
      simple_mtx_destroy(&ctx->query_lock);
      u_upload_destroy(pctx->stream_uploader);
      ralloc_free(ctx);
      return NULL;
   }

   pctx->destroy = agx_destroy_context;
   pctx->flush = agx_flush;
   pctx->clear = agx_clear;
   pctx->clear_render_target = agx_clear_render_target;
   pctx->clear_depth_stencil = agx_clear_depth_stencil;
   pctx->clear_texture = agx_clear_texture;
   pctx->resource_copy_region = agx_resource_copy_region;
   pctx->blit = agx_blit;
   if (screen->caps.generate_mipmap)
      pctx->generate_mipmap = agx_generate_mipmap;
   if (agx_chip_agx3bc_path(agx_device(screen)->chip))
      pctx->image_copy_buffer = agx_image_copy_buffer;
   pctx->flush_resource = agx_flush_resource;

   pctx->buffer_map = u_transfer_helper_transfer_map;
   pctx->buffer_unmap = u_transfer_helper_transfer_unmap;
   pctx->texture_map = u_transfer_helper_transfer_map;
   pctx->texture_unmap = u_transfer_helper_transfer_unmap;
   pctx->transfer_flush_region = u_transfer_helper_transfer_flush_region;

   pctx->buffer_subdata = u_default_buffer_subdata;
   pctx->clear_buffer = asahi_clear_buffer;
   pctx->texture_subdata = agx_texture_subdata;
   pctx->set_debug_callback = agx_set_debug_callback;
   pctx->get_sample_position = u_default_get_sample_position;
   pctx->invalidate_resource = agx_invalidate_resource;
   pctx->memory_barrier = agx_memory_barrier;

   pctx->create_fence_fd = agx_create_fence_fd;
   pctx->fence_server_sync = agx_fence_server_sync;
   pctx->fence_server_signal = agx_fence_server_signal;

   pctx->get_device_reset_status = asahi_get_device_reset_status;
   pctx->set_device_reset_callback = asahi_set_device_reset_callback;

   agx_init_state_functions(pctx);
   agx_init_query_functions(pctx);
   agx_init_streamout_functions(pctx);

   agx_bg_eot_init(&ctx->bg_eot, agx_device(screen));
   agx_init_meta_shaders(ctx);

   ctx->blitter = util_blitter_create(pctx);
   {
      struct pipe_rasterizer_state rs = {
         .cull_face = PIPE_FACE_NONE,
         .half_pixel_center = 1,
         .bottom_edge_rule = 1,
         .flatshade = 1,
         .depth_clip_near = 1,
         .depth_clip_far = 1,
         .clip_halfz = 1,
      };
      ctx->clear_ds_rast = pctx->create_rasterizer_state(pctx, &rs);
   }
   ctx->compute_blitter.blit_cs = asahi_blit_key_table_create(ctx);

   /* Sync object/FD used for NATIVE_FENCE_FD. */
   ctx->in_sync_fd = -1;
   ret = drmSyncobjCreate(agx_device(screen)->fd, 0, &ctx->in_sync_obj);
   assert(!ret);

   /* Dummy sync object used before any work has been submitted. */
   ret = drmSyncobjCreate(agx_device(screen)->fd, DRM_SYNCOBJ_CREATE_SIGNALED,
                          &ctx->dummy_syncobj);
   assert(!ret);
   ctx->syncobj = ctx->dummy_syncobj;

   /* By default all samples are enabled */
   ctx->sample_mask = ~0;

   /* The sampler descriptor's level-of-detail bias is an eleven-bit field in
    * 1/64 steps, and the hardware quantises the level it finally samples at to
    * 1/64 as well. Rounding the API bias into the descriptor therefore costs a
    * step the hardware was going to take anyway, and the two compound: a
    * sampler bias of 0.629921 and a shader bias of 1.889764 should sample at
    * 2.519685 and sampled at 2.500000, two steps low, which is what
    * KHR-GL30.texture_lod_bias.texture_lod_bias_all reports. Summing the two
    * biases in floating point first leaves the hardware's single step, so
    * every chip takes nir_lower_tex's software path and no descriptor carries
    * the bias. */
   ctx->support_lod_bias = !(flags & PIPE_CONTEXT_NO_LOD_BIAS);
   ctx->robust = (flags & PIPE_CONTEXT_ROBUST_BUFFER_ACCESS);

   agx_scratch_init(agx_device(screen), &ctx->scratch_vs);
   agx_scratch_init(agx_device(screen), &ctx->scratch_fs);
   agx_scratch_init(agx_device(screen), &ctx->scratch_cs);

   ctx->bo_user = p_atomic_inc_return(&agx_screen(screen)->context_seq);
   p_atomic_inc(&screen->num_contexts);
   ctx->last_screen_desc_gen =
      p_atomic_read(&agx_screen(screen)->desc_generation);
   ctx->last_shader_delete_gen =
      p_atomic_read(&agx_screen(screen)->shader_delete_gen);

   if (!(flags & PIPE_CONTEXT_PREFER_THREADED) ||
       (flags & PIPE_CONTEXT_COMPUTE_ONLY))
      return pctx;

   struct pipe_context *tc = threaded_context_create(
      pctx, &agx_screen(screen)->transfer_pool, agx_replace_buffer_storage,
      &(struct threaded_context_options){
         .create_fence = agx_fence_create_unflushed,
         .unsynchronized_get_device_reset_status = true,
         .inline_idle_flush = true,
      },
      &ctx->tc);

   if (tc && tc != pctx) {
      threaded_context_init_bytes_mapped_limit((struct threaded_context *)tc,
                                               16);
      ((struct threaded_context *)tc)->bytes_replaced_limit =
         ((struct threaded_context *)tc)->bytes_mapped_limit / 4;
   }

   return tc;
}

static const char *
agx_get_vendor(struct pipe_screen *pscreen)
{
   return "Mesa";
}

static const char *
agx_get_device_vendor(struct pipe_screen *pscreen)
{
   return "Apple";
}

static const char *
agx_get_name(struct pipe_screen *pscreen)
{
   struct agx_screen *screen = agx_screen(pscreen);

   if (screen->renderer_name[0])
      return screen->renderer_name;

   return screen->dev.name;
}

static void
agx_query_memory_info(struct pipe_screen *pscreen,
                      struct pipe_memory_info *info)
{
   struct agx_screen *screen = agx_screen(pscreen);
   uint64_t mem_kB =
      os_get_gpu_heap_size(screen->heap_memory_percent, NULL) / 1024;

   *info = (struct pipe_memory_info){
      .total_device_memory = mem_kB,
      .avail_device_memory = mem_kB,
   };
}

static void
agx_init_shader_caps(struct pipe_screen *pscreen)
{
   bool is_no16 = agx_device(pscreen)->debug & AGX_DBG_NO16;

   for (unsigned i = 0; i <= MESA_SHADER_COMPUTE; i++) {
      struct pipe_shader_caps *caps =
         (struct pipe_shader_caps *)&pscreen->shader_caps[i];

      caps->max_instructions = caps->max_alu_instructions =
         caps->max_tex_instructions = caps->max_tex_indirections = 16384;

      caps->max_control_flow_depth = 1024;

      caps->max_inputs = i == MESA_SHADER_VERTEX ? 16 : 32;

      /* For vertex, the spec min/max is 16. We need more to handle dmat3
       * correctly, though. The full 32 is undesirable since it would require
       * shenanigans to handle.
       */
      caps->max_outputs = i == MESA_SHADER_FRAGMENT ? 8
                          : i == MESA_SHADER_VERTEX ? 24
                                                    : 32;

      caps->max_temps = 256; /* GL_MAX_PROGRAM_TEMPORARIES_ARB */

      caps->max_const_buffer0_size = 16 * 1024 * sizeof(float);

      caps->max_const_buffers = 16;

      caps->cont_supported = true;

      caps->indirect_temp_addr = true;
      caps->indirect_const_addr = true;
      caps->integers = true;

      caps->fp16 = caps->glsl_16bit_consts = caps->fp16_derivatives = !is_no16;
      /* GLSL compiler is broken. Flip this on when Panfrost does. */
      caps->int16 = false;
      /* This cap is broken, see 9a38dab2d18 ("zink: disable
       * pipe_shader_caps.fp16_const_buffers") */
      caps->fp16_const_buffers = false;
      caps->glsl_16bit_load_dst = caps->fp16;

      /* G17P's Ioto path publishes a native 32-byte per-stage sampler table.
       * Slots 15+ are selected indirectly after accounting for the reserved
       * texel-fetch entry, so native graphics and compute can expose
       * Gallium's complete API table without the legacy heap. Geometry
       * shaders use the same table through their lowered compute programs. */
      if (agx_chip_agx3bc_path(agx_device(pscreen)->chip) &&
          (i == MESA_SHADER_VERTEX || i == MESA_SHADER_FRAGMENT ||
           i == MESA_SHADER_GEOMETRY || i == MESA_SHADER_COMPUTE))
         caps->max_texture_samplers = PIPE_MAX_SAMPLERS;
      /* TODO: Enable when fully baked */
      else if (strcmp(util_get_process_name(), "blender") == 0)
         caps->max_texture_samplers = PIPE_MAX_SAMPLERS;
      else if (strcmp(util_get_process_name(), "run") == 0)
         caps->max_texture_samplers = PIPE_MAX_SAMPLERS;
      else if (strcasestr(util_get_process_name(), "ryujinx") != NULL)
         caps->max_texture_samplers = PIPE_MAX_SAMPLERS;
      else
         caps->max_texture_samplers = 16;

      caps->max_sampler_views = PIPE_MAX_SHADER_SAMPLER_VIEWS;

      caps->supported_irs = (1 << PIPE_SHADER_IR_NIR);

      caps->max_shader_buffers = PIPE_MAX_SHADER_BUFFERS;

      caps->max_shader_images = PIPE_MAX_SHADER_IMAGES;
   }
}

static void
agx_init_compute_caps(struct pipe_screen *pscreen)
{
   struct pipe_compute_caps *caps =
      (struct pipe_compute_caps *)&pscreen->compute_caps;
   struct agx_screen *screen = agx_screen(pscreen);
   struct agx_device *dev = agx_device(pscreen);

   caps->address_bits = 64;

   caps->grid_dimension = 3;

   /* Keep grid[0] * max_threads_per_block (1024) within uint32_t so 1D global
    * thread counts in agx_launch_grid() never overflow while avoiding 64x grid
    * splitting in rusticl for large 1D dispatches. */
   caps->max_grid_size[0] = UINT32_MAX / 1024;
   caps->max_grid_size[1] = caps->max_grid_size[2] = 65535;

   caps->max_block_size[0] = caps->max_block_size[1] = caps->max_block_size[2] =
      1024;

   caps->max_threads_per_block = 1024;

   caps->max_global_size = caps->max_mem_alloc_size =
      os_get_gpu_heap_size(screen->heap_memory_percent, NULL);

   caps->max_local_size = 32768;

   caps->max_clock_frequency = dev->params.max_frequency_khz / 1000;

   caps->max_compute_units = agx_get_num_cores(dev);

   caps->subgroup_sizes = 32;
   caps->max_variable_threads_per_block = 1024;
   caps->max_subgroups = caps->max_variable_threads_per_block / 32;
}

/*
 * Whether the kernel binds a timestamp object: timer queries and the
 * per-context timestamp buffer need DRM_ASAHI_GEM_BIND_OBJECT with
 * DRM_ASAHI_BIND_OBJECT_USAGE_TIMESTAMPS. Asked of the kernel with a
 * throwaway binding rather than assumed.
 */
static bool
agx_kernel_binds_timestamps(struct agx_device *dev)
{
   struct agx_bo *bo =
      agx_bo_create(dev, sizeof(struct agx_timestamps) * AGX_MAX_BATCHES, 0,
                    AGX_BO_WRITEBACK | AGX_BO_SHARED, "Timestamp probe");
   if (!bo)
      return false;

   uint32_t handle = 0;
   const bool bound = agx_bind_timestamps(dev, bo, &handle) == 0;
   if (bound)
      dev->ops.bo_unbind_object(dev, handle);
   agx_bo_unreference(dev, bo);
   return bound;
}

static void
agx_init_screen_caps(struct pipe_screen *pscreen)
{
   struct pipe_caps *caps = (struct pipe_caps *)&pscreen->caps;
   struct agx_screen *screen = agx_screen(pscreen);

   u_init_pipe_screen_caps(pscreen, 1);

   /* kmsro and the shared DRI screen constructor (EGL, GLX, GBM) reject a
    * screen without graphics and fall back to another driver (in the end
    * software rendering).
    */
   caps->graphics = !agx_compute_only(agx_device(pscreen));

   /* G17G generates mipmaps on the CPU (agx_generate_mipmap_g17g); native
    * AGX3 generates uncompressed UNORM8x4 mipchains in one compute batch
    * (agx_generate_mipmap_agx3). Either falls back to util_gen_mipmap inside
    * agx_generate_mipmap. */
   caps->generate_mipmap = agx_chip_g17_m5(agx_device(pscreen)->chip) ||
                           agx_chip_native_agx3(agx_device(pscreen)->chip);

   /* Short renders can finish in bursts before the CPU sees a fence. */
   caps->adaptive_swap_throttle = true;
   caps->clip_halfz = true;
   caps->prefer_real_buffer_in_constbuf0 = true;
   caps->npot_textures = true;
   caps->shader_stencil_export = true;
   caps->mixed_color_depth_bits = true;
   caps->fragment_shader_texture_lod = true;
   caps->vertex_color_unclamped = true;
   caps->depth_clip_disable = true;
   caps->mixed_framebuffer_sizes = true;
   caps->fragment_shader_derivatives = true;
   caps->framebuffer_no_attachment = true;
   caps->shader_pack_half_float = true;
   caps->fs_fine_derivative = true;
   caps->glsl_tess_levels_as_inputs = true;
   caps->doubles = true;

   /* Every G18G stage, compute included, publishes its own native texture
    * and sampler tables (agx_upload_textures/agx_upload_samplers), so GL's
    * combined unit count is their sum, as GLES already reports. No stage
    * binds more than max_texture_samplers.
    */
   caps->combined_texture_units_all_stages =
      agx_chip_is_agx3d(agx_device(pscreen)->chip);

   caps->max_render_targets = caps->fbfetch = 8;
   caps->fbfetch_coherent = true;

   caps->max_dual_source_render_targets = 1;

   caps->occlusion_query = true;
   /* Timer queries are not optional for GL 3.3 (ARB_timer_query), which
    * gates every later desktop GL version, so on M6 (G18G), whose kernel
    * contract is still being written, and on the M5 Pro and M5 Max (G17S,
    * G17C), whose G17 runtime maps timestamp objects, follow
    * whether the kernel binds a timestamp object rather than assuming or
    * refusing it.
    */
   struct agx_device *dev = agx_device(pscreen);
   const bool timestamps =
      agx_chip_hal300_path(dev->chip) ? agx_kernel_binds_timestamps(dev) : true;
   caps->query_timestamp = timestamps;
   caps->query_time_elapsed = timestamps;
   caps->query_so_overflow = true;
   caps->query_memory_info = true;
   caps->primitive_restart = true;
   caps->primitive_restart_fixed_index = true;
   caps->polygon_stipple = true;
   caps->anisotropic_filter = true;
   caps->native_fence_fd = true;
   caps->fence_signal = true;
   caps->texture_barrier = true;

   /* Timer resolution is the length of a single tick in nanos */
   caps->timer_resolution = agx_gpu_timestamp_to_ns(agx_device(pscreen), 1);

   caps->shader_subgroup_size = 32;
   caps->shader_subgroup_supported_stages = BITFIELD_MASK(MESA_SHADER_STAGES);
   caps->shader_subgroup_supported_features =
      BITFIELD_MASK(PIPE_SHADER_SUBGROUP_FEATURE_MASK);
   caps->shader_subgroup_quad_all_stages = true;

   caps->sampler_view_target = true;
   caps->texture_swizzle = true;
   caps->blend_equation_separate = true;
   caps->indep_blend_enable = true;
   caps->indep_blend_func = true;
   caps->uma = true;
   caps->memobj = true;
   caps->texture_float_linear = true;
   caps->texture_half_float_linear = true;
   caps->texture_mirror_clamp_to_edge = true;
   caps->shader_array_components = true;
   caps->packed_uniforms = true;
   caps->quads_follow_provoking_vertex_convention = true;
   caps->vs_instanceid = true;
   caps->vertex_element_instance_divisor = true;
   caps->conditional_render = true;
   caps->conditional_render_inverted = true;
   caps->seamless_cube_map = true;
   caps->load_constbuf = true;
   caps->seamless_cube_map_per_texture = true;
   caps->texture_buffer_objects = true;
   caps->null_textures = true;
   caps->texture_multisample = true;
   caps->image_load_formatted = true;
   caps->image_store_formatted = true;
   caps->compute = true;
   caps->resource_from_user_memory_compute_only = agx_has_userptr(dev);
   caps->int64 = true;
   caps->sample_shading = true;
   caps->fs_sample_variables = true;
   caps->start_instance = true;
   caps->draw_parameters = true;
   caps->multi_draw_indirect = true;
   caps->multi_draw_indirect_params = true;
   caps->cull_distance = true;
   caps->gl_spirv = true;
   caps->polygon_offset_clamp = true;

   /* TODO: MSRTT */
   caps->surface_sample_count = false;

   caps->cube_map_array = true;

   caps->copy_between_compressed_and_plain_formats = true;

   caps->max_stream_output_buffers = PIPE_MAX_SO_BUFFERS;

   caps->max_stream_output_separate_components =
      caps->max_stream_output_interleaved_components = PIPE_MAX_SO_OUTPUTS;

   caps->stream_output_pause_resume = true;
   caps->stream_output_interleave_buffers = true;

   caps->max_texture_array_layers = 2048;

   caps->glsl_feature_level = caps->glsl_feature_level_compatibility = 460;
   caps->essl_feature_level = 320;

   /* Settings from iris, may need tuning */
   caps->max_vertex_streams = 4;
   caps->max_geometry_output_vertices = 256;
   caps->max_geometry_total_output_components = 1024;
   caps->max_gs_invocations = 32;
   caps->constant_buffer_offset_alignment = 16;

   caps->max_texel_buffer_elements = AGX_TEXTURE_BUFFER_MAX_SIZE;

   caps->texture_buffer_offset_alignment = 64;

   caps->vertex_input_alignment = PIPE_VERTEX_INPUT_ALIGNMENT_ELEMENT;

   caps->query_pipeline_statistics_single = true;

   caps->max_texture_2d_size = 16384;
   caps->max_texture_cube_levels = 15; /* Max 16384x16384 */
   caps->max_texture_3d_levels = 12;   /* Max 2048x2048x2048 */

   caps->fs_coord_origin_upper_left = true;
   caps->fs_coord_pixel_center_integer = true;
   caps->tgsi_texcoord = true;
   caps->fs_face_is_integer_sysval = true;
   caps->fs_position_is_sysval = true;

   caps->fs_coord_origin_lower_left = false;
   caps->fs_coord_pixel_center_half_integer = false;
   caps->fs_point_is_sysval = false;

   caps->max_vertex_element_src_offset = 0xffff;

   /* Enable blit-based texture transfers on AGX2 and Gen9 AGX3, whose PBE
    * encoders support mipmapped, layered, sRGB, and linear transfer targets.
    * Gen10 PBE currently rejects sRGB targets on all Gen10 parts, mipmapped
    * targets on non-G18 Gen10, and linear layered targets on G18, so a blit
    * transfer into those shapes would drop its render batch while reporting
    * success.
    *
    * The M5 profile (Gen10) renders every blit-transfer target through the
    * paths its mapped transfers already take, since those blit each staged
    * level of a tiled or compressed texture with u_blitter
    * (agx_blit_from_staging, agx_blit_to_staging): u_blitter blits a layer at
    * a time, a layered st/mesa PBO draw is split into layers
    * (agx_swtnl_applies), the end-of-tile PBE stores sRGB as the linear
    * format the shaders encoded, and a level of a mipmapped 2D texture is
    * stored as a one-level image (agx_batch_upload_pbe_internal).  Let
    * st/mesa upload from PBOs and convert formats on the GPU there instead
    * of copying every texel through a CPU staging map.
    */
   const enum agx_descriptor_generation desc_gen =
      agx_chip_descriptor_generation(dev->chip);
   caps->texture_transfer_modes =
      agx_gallium_descriptor_generation_is_agx2(desc_gen) ||
            desc_gen == AGX_DESCRIPTOR_GENERATION_9 ||
            agx_chip_g17_m5(dev->chip)
         ? PIPE_TEXTURE_TRANSFER_BLIT
         : PIPE_TEXTURE_TRANSFER_DEFAULT;

   caps->invalidate_pbo_upload_destination = true;

   caps->device_type = PIPE_DEVICE_TYPE_INTEGRATED_GPU;
   caps->endianness = PIPE_ENDIAN_LITTLE;

   caps->shader_group_vote = true;
   caps->shader_ballot = true;

   caps->max_texture_gather_components = 4;
   caps->min_texture_gather_offset = -8;
   caps->max_texture_gather_offset = 7;
   caps->draw_indirect = true;
   caps->texture_query_samples = true;
   caps->texture_query_lod = true;
   caps->texture_shadow_lod = true;

   caps->max_viewports = AGX_MAX_VIEWPORTS;

   caps->video_memory =
      os_get_gpu_heap_size(screen->heap_memory_percent, NULL) >> 20;

   caps->device_reset_status_query = true;
   caps->robust_buffer_access_behavior = true;

   caps->shader_buffer_offset_alignment = 4;

   caps->max_shader_patch_varyings = 32;
   /* Match the narrowest VS->FS stage varying limit, bounded by the chip's
    * user UVS word capacity, so GLES/WebGL frontends (such as ANGLE) can pack
    * the same varying budget that native VS/FS linking already allows.
    */
   caps->max_varyings = MIN3(
      pscreen->shader_caps[MESA_SHADER_VERTEX].max_outputs,
      pscreen->shader_caps[MESA_SHADER_FRAGMENT].max_inputs,
      agx_chip_max_uvs_user_words(agx_device(pscreen)->chip) / 4);

   caps->flatshade = false;
   caps->two_sided_color = false;
   caps->alpha_test = false;
   caps->clip_planes = 0;
   caps->nir_images_as_deref = false;

   caps->query_buffer_object = true;

   caps->texture_border_color_quirk =
      PIPE_QUIRK_TEXTURE_BORDER_COLOR_SWIZZLE_FREEDRENO;

   caps->supported_prim_modes = caps->supported_prim_modes_with_restart =
      BITFIELD_BIT(MESA_PRIM_POINTS) | BITFIELD_BIT(MESA_PRIM_LINES) |
      BITFIELD_BIT(MESA_PRIM_LINE_STRIP) | BITFIELD_BIT(MESA_PRIM_LINE_LOOP) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLES) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLE_FAN) |
      BITFIELD_BIT(MESA_PRIM_LINES_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_LINE_STRIP_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLES_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_PATCHES);

   caps->map_unsynchronized_thread_safe = true;

   caps->vs_layer_viewport = true;
   caps->tes_layer_viewport = true;

   caps->context_priority_mask =
      PIPE_CONTEXT_PRIORITY_LOW | PIPE_CONTEXT_PRIORITY_MEDIUM;

   /* A chip/HAL match cannot establish the caller's authorization. The probe
    * uses a private queue and immediately destroys it, without submitting work.
    * Recheck creation normally: credentials/master can change after this probe.
    */
   if (agx_probe_high_priority(agx_device(pscreen)))
      caps->context_priority_mask |= PIPE_CONTEXT_PRIORITY_HIGH;

   caps->min_line_width = caps->min_line_width_aa = caps->min_point_size =
      caps->min_point_size_aa = 1;

   caps->point_size_granularity = caps->line_width_granularity = 0.1;

   caps->max_line_width = caps->max_line_width_aa =
      16.0; /* Off-by-one fixed point 4:4 encoding */

   caps->max_point_size = caps->max_point_size_aa = 511.95f;

   caps->max_texture_anisotropy = 16.0;

   caps->max_texture_lod_bias = 16.0; /* arbitrary */

   /* Up to 16 bytes are accelerated */
   caps->hw_clear_buffer_sizes = 1 | 2 | 4 | 8 | 16;
}

static bool
agx_is_format_supported(struct pipe_screen *pscreen, enum pipe_format format,
                        enum pipe_texture_target target, unsigned sample_count,
                        unsigned storage_sample_count, unsigned usage)
{
   assert(target == PIPE_BUFFER || target == PIPE_TEXTURE_1D ||
          target == PIPE_TEXTURE_1D_ARRAY || target == PIPE_TEXTURE_2D ||
          target == PIPE_TEXTURE_2D_ARRAY || target == PIPE_TEXTURE_RECT ||
          target == PIPE_TEXTURE_3D || target == PIPE_TEXTURE_CUBE ||
          target == PIPE_TEXTURE_CUBE_ARRAY);

   if (sample_count > 1 && sample_count != 4 && sample_count != 2)
      return false;

   if (sample_count > 1 && (agx_device(pscreen)->debug & AGX_DBG_NOMSAA))
      return false;

   if (MAX2(sample_count, 1) != MAX2(storage_sample_count, 1))
      return false;

   if ((usage & PIPE_BIND_VERTEX_BUFFER) && !agx_vbo_supports_format(format))
      return false;

   /* For framebuffer_no_attachments, fake support for "none" images */
   if (format == PIPE_FORMAT_NONE)
      return true;

   if (usage & (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
                PIPE_BIND_SHADER_IMAGE)) {
      enum pipe_format tex_format = format;

      /* Mimic the fixup done in create_sampler_view and u_transfer_helper so we
       * advertise GL_OES_texture_stencil8. Alternatively, we could make mesa/st
       * less stupid?
       */
      if (tex_format == PIPE_FORMAT_X24S8_UINT)
         tex_format = PIPE_FORMAT_S8_UINT;

      struct ail_pixel_format_entry ent = ail_pixel_format[tex_format];

      if (!ail_is_valid_pixel_format(tex_format) ||
          tex_format == PIPE_FORMAT_R64_UINT ||
          tex_format == PIPE_FORMAT_R64_SINT)
         return false;

      /* RGB32, luminance/alpha/intensity emulated for texture buffers only */
      if ((ent.channels == AGX_CHANNELS_R32G32B32_EMULATED ||
           util_format_is_luminance(tex_format) ||
           util_format_is_alpha(tex_format) ||
           util_format_is_luminance_alpha(tex_format) ||
           util_format_is_intensity(tex_format)) &&
          target != PIPE_BUFFER)
         return false;

      /* XXX: sort out rgb9e5 rendering */
      if ((usage & PIPE_BIND_RENDER_TARGET) &&
          (!ent.renderable || (tex_format == PIPE_FORMAT_R9G9B9E5_FLOAT)))
         return false;
   }

   if (usage & PIPE_BIND_DEPTH_STENCIL) {
      switch (format) {
      /* natively supported */
      case PIPE_FORMAT_Z16_UNORM:
      case PIPE_FORMAT_Z32_FLOAT:
      case PIPE_FORMAT_S8_UINT:

      /* lowered by u_transfer_helper to one of the above */
      case PIPE_FORMAT_Z24X8_UNORM:
      case PIPE_FORMAT_Z24_UNORM_S8_UINT:
      case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
         break;

      default:
         return false;
      }
   }

   return true;
}

static bool
agx_dmabuf_modifier_external_only(struct pipe_screen *screen, uint64_t modifier,
                                  enum pipe_format format)
{
   if (modifier == DRM_FORMAT_MOD_APPLE_INTERCHANGE &&
       util_format_is_yuv(format) &&
       agx_video_interchange_format(format))
      return true;

   return agx_gallium_dmabuf_modifier_external_only(agx_device(screen)->chip,
                                                    modifier, format);
}

/* The modifiers of agx_best_modifiers the device can use for this format.
 * RGB Interchange is only offered where agx_interchange_allowed() could pick
 * it; video Interchange (AX12/AX03) is import-only (external_only = true for
 * multi-planar YUV formats).
 */
static bool
agx_dmabuf_modifier_usable(struct pipe_screen *screen, uint64_t modifier,
                           enum pipe_format format)
{
   const struct agx_device *dev = agx_device(screen);

   if (format == PIPE_FORMAT_P030)
      return modifier == DRM_FORMAT_MOD_APPLE_INTERCHANGE &&
             agx_video_interchange_supported(dev, format);

   if (modifier == DRM_FORMAT_MOD_APPLE_INTERCHANGE &&
       agx_video_interchange_format(format))
      return agx_video_interchange_supported(dev, format);

   return agx_gallium_dmabuf_modifier_supported(
      dev->chip, (dev->debug & AGX_DBG_NOCOMPRESS) != 0, modifier, format);
}

static void
agx_query_dmabuf_modifiers(struct pipe_screen *screen, enum pipe_format format,
                           int max, uint64_t *modifiers,
                           unsigned int *external_only, int *out_count)
{
   int n = 0;

   for (unsigned i = 0; i < ARRAY_SIZE(agx_best_modifiers); i++) {
      if (!agx_dmabuf_modifier_usable(screen, agx_best_modifiers[i], format))
         continue;

      if (max != 0) {
         if (n >= max)
            break;

         if (external_only)
            external_only[n] = agx_dmabuf_modifier_external_only(
               screen, agx_best_modifiers[i], format);

         modifiers[n] = agx_best_modifiers[i];
      }

      n++;
   }

   /* The count of modifiers, or the number copied */
   *out_count = n;
}

static bool
agx_is_dmabuf_modifier_supported(struct pipe_screen *screen, uint64_t modifier,
                                 enum pipe_format format, bool *external_only)
{
   for (unsigned i = 0; i < ARRAY_SIZE(agx_best_modifiers); ++i) {
      if (agx_best_modifiers[i] == modifier &&
          agx_dmabuf_modifier_usable(screen, modifier, format)) {
         if (external_only)
            *external_only =
               agx_dmabuf_modifier_external_only(screen, modifier, format);

         return true;
      }
   }

   if (external_only)
      *external_only = false;

   return false;
}

static void
agx_destroy_screen(struct pipe_screen *pscreen)
{
   struct agx_screen *screen = agx_screen(pscreen);

   /* Unknown completion cannot be repaired by tearing down userspace owners.
    * Quarantined contexts retain this screen and its device until exit.
    */
   if (p_atomic_read(&screen->submit_quarantined))
      return;

   if (util_queue_is_initialized(&screen->shader_compiler_queue))
      util_queue_destroy(&screen->shader_compiler_queue);

   const unsigned capacity = ARRAY_SIZE(screen->submit_syncobjs.handles);
   for (unsigned i = 0; i < capacity; ++i) {
      if (i < screen->submit_syncobjs.ready ||
          i >= capacity - screen->submit_syncobjs.returned)
         drmSyncobjDestroy(screen->dev.fd, screen->submit_syncobjs.handles[i]);
   }
   simple_mtx_destroy(&screen->submit_syncobjs.lock);
   drmSyncobjDestroy(screen->dev.fd, screen->flush_syncobj);

   if (screen->dev.ro)
      screen->dev.ro->destroy(screen->dev.ro);

   agx_bo_unreference(&screen->dev, screen->rodata);
   u_transfer_helper_destroy(pscreen->transfer_helper);
   slab_destroy_parent(&screen->transfer_pool);
   agx_close_device(&screen->dev);
   disk_cache_destroy(screen->disk_cache);
   ralloc_free(screen);
}

static enum pipe_format
agx_resource_get_internal_format(struct pipe_resource *prsrc)
{
   return agx_resource(prsrc)->layout.format;
}

static struct disk_cache *
agx_get_disk_shader_cache(struct pipe_screen *pscreen)
{
   return agx_screen(pscreen)->disk_cache;
}

static void
agx_set_max_shader_compiler_threads(struct pipe_screen *pscreen,
                                    unsigned max_threads)
{
   struct agx_screen *screen = agx_screen(pscreen);

   if (util_queue_is_initialized(&screen->shader_compiler_queue))
      util_queue_adjust_num_threads(&screen->shader_compiler_queue,
                                    max_threads);
}

static bool
agx_is_parallel_shader_compilation_finished(struct pipe_screen *pscreen,
                                            void *shader,
                                            mesa_shader_stage shader_type)
{
   struct agx_uncompiled_shader *so = shader;
   return !so || util_queue_fence_is_signalled(&so->ready);
}

static const struct u_transfer_vtbl transfer_vtbl = {
   .resource_create = agx_resource_create,
   .resource_destroy = agx_resource_destroy,
   .transfer_map = agx_transfer_map,
   .transfer_unmap = agx_transfer_unmap,
   .transfer_flush_region = agx_transfer_flush_region,
   .get_internal_format = agx_resource_get_internal_format,
   .set_stencil = agx_resource_set_stencil,
   .get_stencil = agx_resource_get_stencil,
};

static int
agx_screen_get_fd(struct pipe_screen *pscreen)
{
   return agx_device(pscreen)->fd;
}

static uint64_t
agx_get_timestamp(struct pipe_screen *pscreen)
{
   return agx_get_gpu_timestamp(agx_device(pscreen));
}

static void
agx_screen_get_device_uuid(struct pipe_screen *pscreen, char *uuid)
{
   agx_get_device_uuid(agx_device(pscreen), uuid);
}

static void
agx_screen_get_driver_uuid(struct pipe_screen *pscreen, char *uuid)
{
   agx_get_driver_uuid(uuid);
}

static const char *
agx_get_cl_cts_version(struct pipe_screen *pscreen)
{
   struct agx_device *dev = agx_device(pscreen);

   /* https://www.khronos.org/conformance/adopters/conformant-products/opencl#submission_433
    * https://www.khronos.org/conformance/adopters/conformant-products/opencl#submission_471
    */
   if (agx_chip_isa(dev->chip) == AGX_ISA_AGX2)
      return "v2026-03-25-00";

   return NULL;
}

struct pipe_screen *
agx_screen_create(int fd, struct renderonly *ro,
                  const struct pipe_screen_config *config)
{
   struct agx_screen *agx_screen;
   struct pipe_screen *screen;

   agx_screen = rzalloc(NULL, struct agx_screen);
   if (!agx_screen)
      return NULL;

   screen = &agx_screen->pscreen;

   /* parse driconf configuration now for device specific overrides */
   driParseConfigFiles(config->options, config->options_info,
                       &(driConfigFileParseParams) {
                          .driverName = AGX_DRM_DRIVER_NAME,
                          .driverNameAlias = AGX_DRM_DRIVER_NAME_LEGACY,
                       });

   agx_screen->dev.fd = fd;
   agx_screen->dev.ro = ro;
   u_rwlock_init(&agx_screen->destroy_lock);

   /* Try to open an AGX device */
   if (!agx_open_device(agx_screen, &agx_screen->dev)) {
      ralloc_free(agx_screen);
      return NULL;
   }

   /* Forward no16 flag from driconf. This must happen after opening the device,
    * since agx_open_device sets debug.
    * LEGACY-ASAHI(2027-02-28): accept asahi_* driconf names alongside aurora_*.
    */
   if (driQueryOptionb(config->options, "aurora_no_fp16") ||
       driQueryOptionb(config->options, "asahi_no_fp16"))
      agx_screen->dev.debug |= AGX_DBG_NO16;

   if (driQueryOptionb(config->options, "aurora_hide_apple_renderer") ||
       driQueryOptionb(config->options, "asahi_hide_apple_renderer")) {
      const struct agx_device *dev = &agx_screen->dev;
      snprintf(agx_screen->renderer_name, sizeof(agx_screen->renderer_name),
               "AGX G%u%c %02X", dev->params.gpu_generation,
               dev->params.gpu_variant, dev->params.gpu_revision + 0xA0);
   }

   int ret =
      drmSyncobjCreate(agx_device(screen)->fd, 0, &agx_screen->flush_syncobj);
   assert(!ret);

   simple_mtx_init(&agx_screen->submit_syncobjs.lock, mtx_plain);
   simple_mtx_init(&agx_screen->flush_seqid_lock, mtx_plain);
   slab_create_parent(&agx_screen->transfer_pool, sizeof(struct agx_transfer),
                      16);

   agx_screen->heap_memory_percent =
      driQueryOptionf(config->options, "heap_memory_percent");
   if (agx_screen->heap_memory_percent == OS_GPU_HEAP_SIZE_HEURISTIC)
      agx_screen->heap_memory_percent = 1.0f;

   screen->destroy = agx_destroy_screen;
   screen->get_screen_fd = agx_screen_get_fd;
   screen->get_name = agx_get_name;
   screen->get_vendor = agx_get_vendor;
   screen->get_device_vendor = agx_get_device_vendor;
   screen->get_device_uuid = agx_screen_get_device_uuid;
   screen->get_driver_uuid = agx_screen_get_driver_uuid;
   screen->is_format_supported = agx_is_format_supported;
   screen->query_dmabuf_modifiers = agx_query_dmabuf_modifiers;
   screen->query_memory_info = agx_query_memory_info;
   screen->is_dmabuf_modifier_supported = agx_is_dmabuf_modifier_supported;
   screen->context_create = agx_create_context;
   screen->resource_from_handle = agx_resource_from_handle;
   screen->resource_from_user_memory = agx_resource_from_user_memory;
   screen->resource_get_handle = agx_resource_get_handle;
   screen->resource_get_param = agx_resource_get_param;
   screen->prefer_pbo_upload_draw = agx_prefer_pbo_upload_draw;
   screen->resource_create_with_modifiers = agx_resource_create_with_modifiers;
   screen->set_damage_region = agx_resource_set_damage_region;
   screen->get_timestamp = agx_get_timestamp;
   screen->fence_reference = agx_fence_reference;
   screen->fence_finish = agx_fence_finish;
   screen->fence_get_fd = agx_fence_get_fd;
   screen->semaphore_create = agx_semaphore_create;
   screen->get_disk_shader_cache = agx_get_disk_shader_cache;
   screen->set_max_shader_compiler_threads =
      agx_set_max_shader_compiler_threads;
   screen->is_parallel_shader_compilation_finished =
      agx_is_parallel_shader_compilation_finished;
   screen->get_cl_cts_version = agx_get_cl_cts_version;

   /* GL_EXT_memory_object */
   screen->memobj_create_from_handle = agx_memobj_create_from_handle;
   screen->memobj_destroy = agx_memobj_destroy;
   screen->resource_from_memobj = agx_resource_from_memobj_wrapper;

   const enum agx_isa_encoding encoding =
      agx_chip_isa_encoding(agx_screen->dev.chip);
   for (unsigned i = 0; i <= MESA_SHADER_COMPUTE; i++)
      screen->nir_options[i] = agx_get_nir_options(encoding, i);

   /* G17G iterates no varying with a register coefficient index. Have
    * nir_lower_io_passes lower dynamically indexed fragment inputs. */
   if (agx_chip_g17_m5(agx_screen->dev.chip)) {
      agx_screen->fs_options = *screen->nir_options[MESA_SHADER_FRAGMENT];
      agx_screen->fs_options.support_indirect_inputs &=
         ~BITFIELD_BIT(MESA_SHADER_FRAGMENT);
      screen->nir_options[MESA_SHADER_FRAGMENT] = &agx_screen->fs_options;
   }

   screen->resource_create = u_transfer_helper_resource_create;
   screen->resource_destroy = u_transfer_helper_resource_destroy;
   screen->transfer_helper = u_transfer_helper_create(
      &transfer_vtbl,
      U_TRANSFER_HELPER_SEPARATE_Z32S8 | U_TRANSFER_HELPER_SEPARATE_STENCIL |
         U_TRANSFER_HELPER_MSAA_MAP | U_TRANSFER_HELPER_Z24_IN_Z32F);

   agx_init_shader_caps(screen);
   agx_init_compute_caps(screen);
   agx_init_screen_caps(screen);

   agx_disk_cache_init(agx_screen);

   const unsigned num_threads =
      CLAMP(util_get_cpu_caps()->nr_cpus, 1u, 32u);
   util_queue_init(&agx_screen->shader_compiler_queue, "agx_sh", 64,
                   num_threads,
                   UTIL_QUEUE_INIT_RESIZE_IF_FULL |
                      UTIL_QUEUE_INIT_SET_FULL_THREAD_AFFINITY,
                   NULL);

   /* TODO: Refactor readonly data? */
   {
      struct agx_bo *bo =
         agx_bo_create(&agx_screen->dev, 16384, 0, 0, "Rodata");
      if (!bo) {
         /* The caller keeps renderonly when screen creation fails. */
         agx_screen->dev.ro = NULL;
         agx_destroy_screen(screen);
         return NULL;
      }

      agx_pack_txf_sampler((struct agx_sampler_packed *)agx_bo_map(bo));

      agx_pack(&agx_screen->dev.txf_sampler, USC_SAMPLER, cfg) {
         cfg.start = 0;
         cfg.count = 1;
         cfg.buffer = bo->va->addr;
      }

      agx_screen->rodata = bo;
   }

   return screen;
}
